/* -------------------------------------------------------------------------
 * CSRGetDataWeighted AscendC kernel.
 *
 * Same tiled / run-grouped search as CSRGetData.  The matched entry position
 * j yields eid = data[j] (or j when `data` is absent), and the result is
 * weights[eid]; missing pairs get `filler`.
 *
 * P1 + P2:
 *   - rows/cols staged into UB in blocks, equal-row runs searched with the
 *     row segment resident in UB;
 *   - degree <= kTile: one vector compare per query;
 *   - larger rows: sortedness is detected in-kernel (verdict cached per row),
 *     sorted rows use lower_bound on UB or GM, unsorted rows a linear scan.
 * ------------------------------------------------------------------------- */
#include "kernel_operator.h"
#include "csr_get_data_weighted_tiling.h"
#include "csr_lookup_common.h"

using namespace AscendC;
using namespace csr_lookup;

namespace {

constexpr uint32_t kMetaPairs = 1024;
constexpr uint32_t kOutChunk = 2048;
constexpr uint32_t kPrefetchSlots = 4;         // singleton runs prefetched per batch
constexpr uint32_t kPrefetchSlotElems = 256;   // max row elements per prefetch slot
constexpr uint32_t kSlotBytes = 32;            // 32 B stride for indptr/weight slots
constexpr uint32_t kWeightGroup = 16;          // weight-gather group size

template <typename IdxT>
struct WeightedUbCaps {
    static constexpr uint32_t kRowBytes = (sizeof(IdxT) == sizeof(int32_t)) ? 48U * 1024U : 32U * 1024U;
    static constexpr uint32_t kDataBytes = kRowBytes;
    static constexpr uint32_t kWeightBytes = kRowBytes;
};

template <typename IdxT>
class CsrGetDataWeightedKernel {
 public:
    __aicore__ inline CsrGetDataWeightedKernel() {}

    __aicore__ inline void Init(
        GM_ADDR indptr, GM_ADDR indices, GM_ADDR rows, GM_ADDR cols, GM_ADDR weights,
        GM_ADDR data, GM_ADDR out, const CSRGetDataWeightedTilingData& t) {
        t_ = t;
        indptrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indptr), static_cast<uint64_t>(t.numRows + 1));
        indicesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indices), static_cast<uint64_t>(t.nnz));
        rowsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(rows), static_cast<uint64_t>(t.rowLen));
        colsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(cols), static_cast<uint64_t>(t.colLen));
        weightsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weights), static_cast<uint64_t>(t.nnz));
        if (t.hasData != 0) {
            dataGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(data), static_cast<uint64_t>(t.nnz));
        }
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out), static_cast<uint64_t>(t.outLen));

        pipe_.InitBuffer(metaRowsBuf_, kMetaPairs * sizeof(IdxT));
        pipe_.InitBuffer(metaColsBuf_, kMetaPairs * sizeof(IdxT));
        pipe_.InitBuffer(rowBuf_, WeightedUbCaps<IdxT>::kRowBytes);
        if (t.hasData != 0) {
            pipe_.InitBuffer(dataBuf_, WeightedUbCaps<IdxT>::kDataBytes);
        } else {
            pipe_.InitBuffer(weightBuf_, WeightedUbCaps<IdxT>::kWeightBytes);
        }
        pipe_.InitBuffer(maskBuf_, LookupTraits<IdxT>::kMaskBytes);
        if constexpr (sizeof(IdxT) == sizeof(int64_t)) {
            pipe_.InitBuffer(lowBuf_, LookupTraits<IdxT>::kTile * sizeof(int32_t));
            pipe_.InitBuffer(highBuf_, LookupTraits<IdxT>::kTile * sizeof(int32_t));
            pipe_.InitBuffer(lowMaskBuf_, LookupTraits<IdxT>::kMaskBytes);
            pipe_.InitBuffer(highMaskBuf_, LookupTraits<IdxT>::kMaskBytes);
        } else {
            pipe_.InitBuffer(detOffBuf_, LookupTraits<IdxT>::kTile * sizeof(int32_t));
            pipe_.InitBuffer(detWorkBuf_, LookupTraits<IdxT>::kTile * sizeof(int32_t));
        }
        pipe_.InitBuffer(outBuf_, kOutChunk * sizeof(float));
        constexpr uint32_t kPrefetchSlotBytes = kPrefetchSlotElems * sizeof(IdxT);
        constexpr uint32_t kPrefetchBytes = kPrefetchSlots * (kSlotBytes + 2U * kPrefetchSlotBytes);
        pipe_.InitBuffer(prefetchBuf_, kPrefetchBytes + kWeightGroup * kSlotBytes);

        metaRows_ = metaRowsBuf_.Get<IdxT>();
        metaCols_ = metaColsBuf_.Get<IdxT>();
        rowLocal_ = rowBuf_.Get<IdxT>();
        if (t.hasData != 0) {
            dataLocal_ = dataBuf_.Get<IdxT>();
        } else {
            weightsLocal_ = weightBuf_.Get<float>();
        }
        maskLocal_ = maskBuf_.Get<uint8_t>();
        if constexpr (sizeof(IdxT) == sizeof(int64_t)) {
            lowLocal_ = lowBuf_.Get<int32_t>();
            highLocal_ = highBuf_.Get<int32_t>();
            lowMaskLocal_ = lowMaskBuf_.Get<uint8_t>();
            highMaskLocal_ = highMaskBuf_.Get<uint8_t>();
        } else {
            detOff_ = detOffBuf_.Get<int32_t>();
            detWork_ = detWorkBuf_.Get<int32_t>();
        }
        outLocal_ = outBuf_.Get<float>();
        constexpr uint32_t kIndptrBytes = kPrefetchSlots * kSlotBytes;
        constexpr uint32_t kRowBase = kIndptrBytes;
        constexpr uint32_t kValueBase = kRowBase + kPrefetchSlots * kPrefetchSlotBytes;
        constexpr uint32_t kWeightBase = kPrefetchSlots * (kSlotBytes + 2U * kPrefetchSlotBytes);
        for (uint32_t s = 0; s < kPrefetchSlots; ++s) {
            prefetchIndptr_[s] =
                prefetchBuf_.GetWithOffset<IdxT>(kSlotBytes / sizeof(IdxT), s * kSlotBytes);
            prefetchRow_[s] =
                prefetchBuf_.GetWithOffset<IdxT>(kPrefetchSlotElems, kRowBase + s * kPrefetchSlotBytes);
            if (t.hasData != 0) {
                prefetchValue_[s] =
                    prefetchBuf_.GetWithOffset<IdxT>(kPrefetchSlotElems, kValueBase + s * kPrefetchSlotBytes);
            } else {
                prefetchWeightValue_[s] = prefetchBuf_.GetWithOffset<float>(
                    kPrefetchSlotElems * sizeof(IdxT) / sizeof(float),
                    kValueBase + s * kPrefetchSlotBytes);
            }
        }
        for (uint32_t s = 0; s < kWeightGroup; ++s) {
            prefetchWeightSlot_[s] =
                prefetchBuf_.GetWithOffset<float>(kSlotBytes / sizeof(float), kWeightBase + s * kSlotBytes);
        }

        rowCap_ = WeightedUbCaps<IdxT>::kRowBytes / sizeof(IdxT);
        if (t.hasData == 0) {
            const uint32_t weightCap = WeightedUbCaps<IdxT>::kWeightBytes / sizeof(float);
            if (weightCap < rowCap_) {
                rowCap_ = weightCap;
            }
        }
        dataCap_ = (t.hasData != 0) ? (WeightedUbCaps<IdxT>::kDataBytes / sizeof(IdxT)) : rowCap_;
        streamCap_ = (t.hasData != 0 && dataCap_ < rowCap_) ? dataCap_ : rowCap_;
    }

    __aicore__ inline void Process() {
        const int64_t blockNum = static_cast<int64_t>(GetBlockNum());
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        const int64_t pairBegin = t_.outLen * blockIdx / blockNum;
        const int64_t pairEnd = t_.outLen * (blockIdx + 1) / blockNum;
        outBase_ = pairBegin;
        outStage_ = 0;
        cacheValid_ = false;

        for (int64_t blockStart = pairBegin; blockStart < pairEnd; blockStart += kMetaPairs) {
            const int64_t remaining = pairEnd - blockStart;
            const uint32_t blockLen = static_cast<uint32_t>(
                remaining < static_cast<int64_t>(kMetaPairs) ? remaining : kMetaPairs);
            LoadMeta(blockStart, blockLen);

            uint32_t i = 0;
            while (i < blockLen) {
                const IdxT rowId = metaRows_.GetValue(i);
                uint32_t j = i + 1;
                while (j < blockLen && metaRows_.GetValue(j) == rowId) {
                    ++j;
                }
                if (j == i + 1) {
                    uint32_t b = 1;
                    while (b < kPrefetchSlots && i + b < blockLen) {
                        const IdxT nextRow = metaRows_.GetValue(i + b);
                        if (i + b + 1 < blockLen && metaRows_.GetValue(i + b + 1) == nextRow) {
                            break;
                        }
                        ++b;
                    }
                    if (b >= 2) {
                        ProcessSingletonBatch(blockStart, i, b);
                        i += b;
                        continue;
                    }
                }
                ProcessRun(rowId, blockStart + i, blockStart + j, i, j);
                i = j;
            }
        }
        FlushOut();
    }

 private:
    __aicore__ inline void LoadMeta(int64_t base, uint32_t len) {
        bool usedMte2 = false;
        bool usedVector = false;
        if (t_.rowStride != 0U) {
            const DataCopyExtParams copyParams{1, len * static_cast<uint32_t>(sizeof(IdxT)), 0, 0, 0};
            DataCopyPad(metaRows_, rowsGm_[static_cast<uint64_t>(base)], copyParams,
                        DataCopyPadExtParams<IdxT>{false, 0, 0, 0});
            usedMte2 = true;
        } else {
            FillConst(metaRows_, rowsGm_.GetValue(0), len);
            usedVector = true;
        }
        if (t_.colStride != 0U) {
            const DataCopyExtParams copyParams{1, len * static_cast<uint32_t>(sizeof(IdxT)), 0, 0, 0};
            DataCopyPad(metaCols_, colsGm_[static_cast<uint64_t>(base)], copyParams,
                        DataCopyPadExtParams<IdxT>{false, 0, 0, 0});
            usedMte2 = true;
        } else {
            FillConst(metaCols_, colsGm_.GetValue(0), len);
            usedVector = true;
        }
        if (usedMte2) {
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        if (usedVector) {
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
        }
    }

    __aicore__ inline void FillConst(const LocalTensor<IdxT>& dst, IdxT value, uint32_t len) {
        if constexpr (sizeof(IdxT) == sizeof(int32_t)) {
            Duplicate(dst, value, static_cast<int32_t>(len));
        } else {
            for (uint32_t i = 0; i < len; ++i) {
                dst.SetValue(i, value);
            }
        }
    }

    // Copy the row segment into UB; also stage data (hasData) or weights
    // (no data: eid is the stored position, so weights share the row range).
    __aicore__ inline bool EnsureRowCached(IdxT rowId, int64_t start, int64_t deg) {
        if (cacheValid_ && cachedRow_ == rowId && cachedStart_ == start && cachedLen_ == deg) {
            return true;
        }
        if (deg > static_cast<int64_t>(rowCap_)) {
            cacheValid_ = false;
            return false;
        }
        const uint32_t len = static_cast<uint32_t>(deg);
        const DataCopyExtParams copyParams{1, len * static_cast<uint32_t>(sizeof(IdxT)), 0, 0, 0};
        const DataCopyPadExtParams<IdxT> padParams{false, 0, 0, 0};
        DataCopyPad(rowLocal_, indicesGm_[static_cast<uint64_t>(start)], copyParams, padParams);
        if (t_.hasData != 0) {
            DataCopyPad(dataLocal_, dataGm_[static_cast<uint64_t>(start)], copyParams, padParams);
        } else {
            const DataCopyExtParams wParams{1, len * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            DataCopyPad(weightsLocal_, weightsGm_[static_cast<uint64_t>(start)], wParams,
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        cachedRow_ = rowId;
        cachedStart_ = start;
        cachedLen_ = deg;
        cacheValid_ = true;
        cachedSorted_ = 0;  // unknown until checked
        return true;
    }

    // Sortedness check over the UB-resident row (verdict cached with the row);
    // rows larger than the UB cache are streamed from GM.
    __aicore__ inline bool RowIsSorted(IdxT rowId, int64_t start, int64_t deg) {
        if (deg > static_cast<int64_t>(rowCap_)) {
            if (streamValid_ && streamRow_ == rowId) {
                return streamSorted_ > 0;
            }
            cacheValid_ = false;
            cachedSorted_ = 0;
            const bool sorted = CheckRowSortedGm<IdxT>(indicesGm_, rowLocal_, start, start + deg,
                                                       detOff_, detWork_, maskLocal_);
            streamValid_ = true;
            streamRow_ = rowId;
            streamSorted_ = sorted ? 1 : -1;
            return sorted;
        }
        if (!EnsureRowCached(rowId, start, deg)) {
            return false;
        }
        if (cachedSorted_ != 0) {
            return cachedSorted_ > 0;
        }
        const bool sorted = CheckRowSorted<IdxT>(rowLocal_, static_cast<uint32_t>(deg),
                                                 detOff_, detWork_, maskLocal_);
        cachedSorted_ = sorted ? 1 : -1;
        return sorted;
    }

    __aicore__ inline void ProcessRun(
        IdxT rowId, int64_t pairBegin, int64_t pairEnd, uint32_t localBegin, uint32_t localEnd) {
        (void)pairBegin;
        (void)pairEnd;
        const uint32_t runLen = localEnd - localBegin;
        int64_t start = 0;
        int64_t stop = 0;
        if (rowId < 0 || static_cast<int64_t>(rowId) >= t_.numRows) {
            EmitFiller(runLen);
            return;
        }
        start = static_cast<int64_t>(indptrGm_.GetValue(static_cast<uint64_t>(rowId)));
        stop = static_cast<int64_t>(indptrGm_.GetValue(static_cast<uint64_t>(rowId) + 1));
        ClampRange(t_.nnz, &start, &stop);
        const int64_t deg = stop - start;
        if (deg <= 0) {
            EmitFiller(runLen);
            return;
        }

        constexpr uint32_t kTile = LookupTraits<IdxT>::kTile;
        constexpr uint32_t kScalarMaxDeg = 8U;
        if (deg <= static_cast<int64_t>(kScalarMaxDeg)) {
            // Tiny rows: scalar sequential scan directly from GM, no DMA or
            // vector compare per query.
            EmitScalarSmallRow(localBegin, localEnd, start, static_cast<uint32_t>(deg));
            return;
        }
        const bool ubRow = deg <= static_cast<int64_t>(kTile);
        if (ubRow) {
            EnsureRowCached(rowId, start, deg);
        }
        constexpr uint32_t kSmallSortedRunMin = (sizeof(IdxT) == sizeof(int32_t)) ? 16U : 64U;
        constexpr uint32_t kMinDetectRun = (sizeof(IdxT) == sizeof(int32_t)) ? 2U : 64U;
        const uint32_t detectRunMin = ubRow ? kSmallSortedRunMin : kMinDetectRun;
        bool monotoneQueries = false;
        bool sorted = false;
        if (runLen >= detectRunMin) {
            monotoneQueries = IsMonotoneQueryRun(metaCols_, localBegin, localEnd);
            if (!ubRow || monotoneQueries) {
                sorted = RowIsSorted(rowId, start, deg);
            }
        }
        if (sorted && deg <= static_cast<int64_t>(rowCap_) && monotoneQueries) {
            EmitMonotoneRunUb(localBegin, localEnd, start, static_cast<uint32_t>(deg));
            return;
        }
        if (ubRow) {
            for (uint32_t q = localBegin; q < localEnd; ++q) {
                EmitFirstMatchUb(metaCols_.GetValue(q), start, static_cast<uint32_t>(deg));
            }
            return;
        }
        if (sorted) {
            if (deg <= static_cast<int64_t>(rowCap_)) {
                for (uint32_t q = localBegin; q < localEnd; ++q) {
                    EmitLowerBoundUb(metaCols_.GetValue(q), start, static_cast<uint32_t>(deg));
                }
            } else if (monotoneQueries) {
                EmitMonotoneStream(localBegin, localEnd, start, deg);
            } else {
                for (uint32_t q = localBegin; q < localEnd; ++q) {
                    EmitLowerBoundGm(metaCols_.GetValue(q), start, stop);
                }
            }
            return;
        }
        for (uint32_t q = localBegin; q < localEnd; ++q) {
            EmitLinearScan(metaCols_.GetValue(q), start, stop);
        }
    }

    __aicore__ inline float WeightOf(int64_t eid) {
        if (eid < 0 || eid >= t_.nnz) {
            return t_.filler;
        }
        return weightsGm_.GetValue(static_cast<uint64_t>(eid));
    }

    // Result for a match at absolute pos / relative position rel in the cache.
    __aicore__ inline float ResultAt(int64_t pos, uint32_t rel) {
        if (t_.hasData != 0) {
            return WeightOf(static_cast<int64_t>(dataLocal_.GetValue(rel)));
        }
        return weightsLocal_.GetValue(rel);
    }

    __aicore__ inline void EmitFirstMatchUb(IdxT colId, int64_t start, uint32_t deg) {
        BuildEqMask<IdxT>(rowLocal_, colId, maskLocal_, lowLocal_, highLocal_,
                          lowMaskLocal_, highMaskLocal_, deg);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const LocalTensor<uint64_t> words = maskLocal_.ReinterpretCast<uint64_t>();
        const uint32_t rel = FirstSetBit(words, deg);
        float result = t_.filler;
        if (rel < deg) {
            result = ResultAt(start + rel, rel);
        }
        PushResult(result);
    }

    __aicore__ inline void EmitLowerBoundUb(IdxT colId, int64_t start, uint32_t deg) {
        const uint32_t rel = LowerBoundUb(rowLocal_, 0, deg, colId);
        float result = t_.filler;
        if (rel < deg && rowLocal_.GetValue(rel) == colId) {
            result = ResultAt(start + rel, rel);
        }
        PushResult(result);
    }

    __aicore__ inline void EmitLowerBoundGm(IdxT colId, int64_t start, int64_t stop) {
        const int64_t pos = LowerBoundGm(indicesGm_, start, stop, colId);
        float result = t_.filler;
        if (pos < stop && indicesGm_.GetValue(static_cast<uint64_t>(pos)) == colId) {
            const int64_t eid = (t_.hasData != 0) ? static_cast<int64_t>(dataGm_.GetValue(static_cast<uint64_t>(pos)))
                                                  : pos;
            result = WeightOf(eid);
        }
        PushResult(result);
    }

    __aicore__ inline void EmitLinearScan(IdxT colId, int64_t start, int64_t stop) {
        constexpr uint32_t kTile = LookupTraits<IdxT>::kTile;
        cacheValid_ = false;
        cachedSorted_ = 0;
        for (int64_t base = start; base < stop; base += kTile) {
            const int64_t remaining = stop - base;
            const uint32_t len = static_cast<uint32_t>(
                remaining < static_cast<int64_t>(kTile) ? remaining : kTile);
            const DataCopyExtParams copyParams{1, len * static_cast<uint32_t>(sizeof(IdxT)), 0, 0, 0};
            DataCopyPad(rowLocal_, indicesGm_[static_cast<uint64_t>(base)], copyParams,
                        DataCopyPadExtParams<IdxT>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            BuildEqMask<IdxT>(rowLocal_, colId, maskLocal_, lowLocal_, highLocal_,
                              lowMaskLocal_, highMaskLocal_, len);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            const LocalTensor<uint64_t> words = maskLocal_.ReinterpretCast<uint64_t>();
            const uint32_t rel = FirstSetBit(words, len);
            if (rel < len) {
                const int64_t pos = base + rel;
                const int64_t eid = (t_.hasData != 0)
                                        ? static_cast<int64_t>(dataGm_.GetValue(static_cast<uint64_t>(pos)))
                                        : pos;
                PushResult(WeightOf(eid));
                return;
            }
        }
        PushResult(t_.filler);
    }

    // Scalar sequential scan for tiny rows (no DMA / vector compare).
    __aicore__ inline void EmitScalarSmallRow(
        uint32_t localBegin, uint32_t localEnd, int64_t start, uint32_t deg) {
        for (uint32_t q = localBegin; q < localEnd; ++q) {
            const IdxT col = metaCols_.GetValue(q);
            float result = t_.filler;
            for (uint32_t j = 0; j < deg; ++j) {
                const int64_t pos = start + static_cast<int64_t>(j);
                if (indicesGm_.GetValue(static_cast<uint64_t>(pos)) == col) {
                    if (t_.hasData != 0) {
                        result = WeightOf(static_cast<int64_t>(
                            dataGm_.GetValue(static_cast<uint64_t>(pos))));
                    } else {
                        result = weightsGm_.GetValue(static_cast<uint64_t>(pos));
                    }
                    break;
                }
            }
            PushResult(result);
        }
    }

    // Monotone lower bound over the UB-resident sorted row for a run whose
    // query columns are non-decreasing.
    __aicore__ inline void EmitMonotoneRunUb(
        uint32_t localBegin, uint32_t localEnd, int64_t start, uint32_t deg) {
        uint32_t pos = 0;
        if (t_.hasData != 0) {
            for (uint32_t q0 = localBegin; q0 < localEnd; q0 += kWeightGroup) {
                const uint32_t q1 = (q0 + kWeightGroup < localEnd) ? (q0 + kWeightGroup) : localEnd;
                float values[kWeightGroup];
                bool hit[kWeightGroup];
                bool anyCopy = false;
                uint32_t s = 0;
                for (uint32_t q = q0; q < q1; ++q, ++s) {
                    const IdxT col = metaCols_.GetValue(q);
                    pos = LowerBoundUbFrom(rowLocal_, pos, deg, col);
                    values[s] = t_.filler;
                    hit[s] = false;
                    if (pos < deg && rowLocal_.GetValue(pos) == col) {
                        const int64_t eid = static_cast<int64_t>(dataLocal_.GetValue(pos));
                        if (eid >= 0 && eid < t_.nnz) {
                            DataCopyPad(prefetchWeightSlot_[s], weightsGm_[static_cast<uint64_t>(eid)],
                                        DataCopyExtParams{1, 4U, 0, 0, 0},
                                        DataCopyPadExtParams<float>{false, 0, 0, 0});
                            hit[s] = true;
                            anyCopy = true;
                        }
                    }
                }
                if (anyCopy) {
                    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                }
                s = 0;
                for (uint32_t q = q0; q < q1; ++q, ++s) {
                    PushResult(hit[s] ? prefetchWeightSlot_[s].GetValue(0) : values[s]);
                }
            }
            return;
        }
        for (uint32_t q = localBegin; q < localEnd; ++q) {
            const IdxT col = metaCols_.GetValue(q);
            pos = LowerBoundUbFrom(rowLocal_, pos, deg, col);
            float result = t_.filler;
            if (pos < deg && rowLocal_.GetValue(pos) == col) {
                result = ResultAt(start + pos, pos);
            }
            PushResult(result);
        }
    }

    // Load one stream tile of indices and data/weights into UB.
    __aicore__ inline void LoadStreamTile(int64_t start, int64_t tileBase, uint32_t tileLen) {
        const DataCopyExtParams copyParams{1, tileLen * static_cast<uint32_t>(sizeof(IdxT)), 0, 0, 0};
        const DataCopyPadExtParams<IdxT> padParams{false, 0, 0, 0};
        DataCopyPad(rowLocal_, indicesGm_[static_cast<uint64_t>(start + tileBase)], copyParams,
                    padParams);
        if (t_.hasData != 0) {
            DataCopyPad(dataLocal_, dataGm_[static_cast<uint64_t>(start + tileBase)], copyParams,
                        padParams);
        } else {
            const DataCopyExtParams wParams{1, tileLen * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            DataCopyPad(weightsLocal_, weightsGm_[static_cast<uint64_t>(start + tileBase)], wParams,
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }

    // Stream a sorted row larger than the UB cache in streamCap_ tiles and
    // answer a monotone query run with a monotone lower bound per tile.
    __aicore__ inline void EmitMonotoneStream(
        uint32_t localBegin, uint32_t localEnd, int64_t start, int64_t deg) {
        const uint32_t tileCap = streamCap_;
        cacheValid_ = false;
        cachedSorted_ = 0;
        int64_t tileBase = 0;
        uint32_t tileLen = 0;
        uint32_t pos = 0;
        bool loaded = false;
        for (uint32_t q = localBegin; q < localEnd; ++q) {
            const IdxT col = metaCols_.GetValue(q);
            bool have = false;
            for (;;) {
                if (!loaded) {
                    if (tileBase >= deg) {
                        break;
                    }
                    const int64_t remaining = deg - tileBase;
                    tileLen = static_cast<uint32_t>(
                        remaining < static_cast<int64_t>(tileCap) ? remaining : tileCap);
                    LoadStreamTile(start, tileBase, tileLen);
                    loaded = true;
                    pos = 0;
                }
                const uint32_t lb = LowerBoundUbFrom(rowLocal_, pos, tileLen, col);
                if (lb < tileLen) {
                    pos = lb;
                    have = true;
                    break;
                }
                tileBase += static_cast<int64_t>(tileLen);
                loaded = false;
                pos = 0;
            }
            float result = t_.filler;
            if (have && rowLocal_.GetValue(pos) == col) {
                result = ResultAt(start + tileBase + static_cast<int64_t>(pos), pos);
            }
            PushResult(result);
        }
    }

    // Prefetch up to kPrefetchSlots consecutive singleton runs into additive
    // 32B-aligned slots: indptr first, then row/value segments, batch compare
    // with one V_S, and extract all batch results before any fallback run.
    __aicore__ inline void ProcessSingletonBatch(
        int64_t blockStart, uint32_t localBegin, uint32_t count) {
        constexpr uint32_t kScalarMaxDeg = 8U;
        IdxT rowIds[kPrefetchSlots];
        int64_t starts[kPrefetchSlots];
        int64_t stops[kPrefetchSlots];
        uint32_t degs[kPrefetchSlots];
        bool validRow[kPrefetchSlots];
        bool prefetched[kPrefetchSlots];
        bool fallback[kPrefetchSlots];
        float results[kPrefetchSlots];

        for (uint32_t s = 0; s < count; ++s) {
            const IdxT rowId = metaRows_.GetValue(localBegin + s);
            rowIds[s] = rowId;
            starts[s] = 0;
            stops[s] = 0;
            degs[s] = 0;
            validRow[s] = (rowId >= 0 && static_cast<int64_t>(rowId) < t_.numRows);
            prefetched[s] = false;
            fallback[s] = false;
            results[s] = t_.filler;
            if (validRow[s]) {
                const DataCopyExtParams indptrParams{
                    1, 2U * static_cast<uint32_t>(sizeof(IdxT)), 0, 0, 0};
                DataCopyPad(prefetchIndptr_[s], indptrGm_[static_cast<uint64_t>(rowId)], indptrParams,
                            DataCopyPadExtParams<IdxT>{false, 0, 0, 0});
            }
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        bool anyRowCopy = false;
        for (uint32_t s = 0; s < count; ++s) {
            if (!validRow[s]) {
                continue;
            }
            starts[s] = static_cast<int64_t>(prefetchIndptr_[s].GetValue(0));
            stops[s] = static_cast<int64_t>(prefetchIndptr_[s].GetValue(1));
            ClampRange(t_.nnz, &starts[s], &stops[s]);
            const int64_t deg = stops[s] - starts[s];
            if (deg <= 0) {
                continue;
            }
            if (deg <= static_cast<int64_t>(kPrefetchSlotElems)) {
                degs[s] = static_cast<uint32_t>(deg);
                prefetched[s] = true;
                const DataCopyExtParams rowParams{
                    1, degs[s] * static_cast<uint32_t>(sizeof(IdxT)), 0, 0, 0};
                DataCopyPad(prefetchRow_[s], indicesGm_[static_cast<uint64_t>(starts[s])], rowParams,
                            DataCopyPadExtParams<IdxT>{false, 0, 0, 0});
                if (t_.hasData != 0) {
                    DataCopyPad(prefetchValue_[s], dataGm_[static_cast<uint64_t>(starts[s])],
                                rowParams, DataCopyPadExtParams<IdxT>{false, 0, 0, 0});
                } else {
                    const DataCopyExtParams wParams{
                        1, degs[s] * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                    DataCopyPad(prefetchWeightValue_[s], weightsGm_[static_cast<uint64_t>(starts[s])],
                                wParams, DataCopyPadExtParams<float>{false, 0, 0, 0});
                }
                anyRowCopy = true;
            } else {
                fallback[s] = true;
            }
        }
        if (anyRowCopy) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }

        bool anyVector = false;
        for (uint32_t s = 0; s < count; ++s) {
            if (prefetched[s] && degs[s] > kScalarMaxDeg) {
                const IdxT col = metaCols_.GetValue(localBegin + s);
                const LocalTensor<uint8_t> maskSlot = maskLocal_[s * kSlotBytes];
                BuildEqMask<IdxT>(prefetchRow_[s], col, maskSlot, lowLocal_, highLocal_,
                                  lowMaskLocal_, highMaskLocal_, degs[s]);
                anyVector = true;
            }
        }
        if (anyVector) {
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
        }

        for (uint32_t s = 0; s < count; ++s) {
            if (!prefetched[s]) {
                continue;
            }
            const IdxT col = metaCols_.GetValue(localBegin + s);
            const uint32_t deg = degs[s];
            uint32_t rel = deg;
            if (deg <= kScalarMaxDeg) {
                for (uint32_t j = 0; j < deg; ++j) {
                    if (prefetchRow_[s].GetValue(j) == col) {
                        rel = j;
                        break;
                    }
                }
            } else {
                const LocalTensor<uint64_t> words =
                    maskLocal_[s * kSlotBytes].ReinterpretCast<uint64_t>();
                rel = FirstSetBit(words, deg);
            }
            if (rel < deg) {
                if (t_.hasData != 0) {
                    results[s] = WeightOf(static_cast<int64_t>(prefetchValue_[s].GetValue(rel)));
                } else {
                    results[s] = prefetchWeightValue_[s].GetValue(rel);
                }
            }
        }

        for (uint32_t s = 0; s < count; ++s) {
            if (fallback[s]) {
                const uint32_t li = localBegin + s;
                ProcessRun(rowIds[s], blockStart + li, blockStart + li + 1, li, li + 1);
            } else {
                PushResult(results[s]);
            }
        }
    }

    __aicore__ inline void PushResult(float value) {
        outLocal_.SetValue(outStage_, value);
        ++outStage_;
        if (outStage_ == kOutChunk) {
            FlushOut();
        }
    }

    __aicore__ inline void EmitFiller(uint32_t count) {
        for (uint32_t i = 0; i < count; ++i) {
            PushResult(t_.filler);
        }
    }

    __aicore__ inline void FlushOut() {
        if (outStage_ == 0) {
            return;
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        const DataCopyExtParams copyParams{1, outStage_ * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(outGm_[static_cast<uint64_t>(outBase_)], outLocal_, copyParams);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        outBase_ += outStage_;
        outStage_ = 0;
    }

    CSRGetDataWeightedTilingData t_{};
    TPipe pipe_;
    TBuf<TPosition::VECIN> metaRowsBuf_;
    TBuf<TPosition::VECIN> metaColsBuf_;
    TBuf<TPosition::VECIN> rowBuf_;
    TBuf<TPosition::VECIN> dataBuf_;
    TBuf<TPosition::VECIN> weightBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
    TBuf<TPosition::VECCALC> lowBuf_;
    TBuf<TPosition::VECCALC> highBuf_;
    TBuf<TPosition::VECCALC> lowMaskBuf_;
    TBuf<TPosition::VECCALC> highMaskBuf_;
    TBuf<TPosition::VECCALC> detOffBuf_;
    TBuf<TPosition::VECCALC> detWorkBuf_;
    TBuf<TPosition::VECOUT> outBuf_;
    TBuf<TPosition::VECIN> prefetchBuf_;

    LocalTensor<IdxT> metaRows_;
    LocalTensor<IdxT> metaCols_;
    LocalTensor<IdxT> rowLocal_;
    LocalTensor<IdxT> dataLocal_;
    LocalTensor<float> weightsLocal_;
    LocalTensor<uint8_t> maskLocal_;
    LocalTensor<int32_t> lowLocal_;
    LocalTensor<int32_t> highLocal_;
    LocalTensor<uint8_t> lowMaskLocal_;
    LocalTensor<uint8_t> highMaskLocal_;
    LocalTensor<int32_t> detOff_;
    LocalTensor<int32_t> detWork_;
    LocalTensor<float> outLocal_;
    LocalTensor<IdxT> prefetchIndptr_[kPrefetchSlots];
    LocalTensor<IdxT> prefetchRow_[kPrefetchSlots];
    LocalTensor<IdxT> prefetchValue_[kPrefetchSlots];
    LocalTensor<float> prefetchWeightValue_[kPrefetchSlots];
    LocalTensor<float> prefetchWeightSlot_[kWeightGroup];

    GlobalTensor<IdxT> indptrGm_;
    GlobalTensor<IdxT> indicesGm_;
    GlobalTensor<IdxT> rowsGm_;
    GlobalTensor<IdxT> colsGm_;
    GlobalTensor<float> weightsGm_;
    GlobalTensor<IdxT> dataGm_;
    GlobalTensor<float> outGm_;

    int64_t outBase_ = 0;
    uint32_t outStage_ = 0;
    uint32_t rowCap_ = 0;
    uint32_t dataCap_ = 0;
    uint32_t streamCap_ = 0;
    bool cacheValid_ = false;
    IdxT cachedRow_ = 0;
    int64_t cachedStart_ = 0;
    int64_t cachedLen_ = 0;
    int8_t cachedSorted_ = 0;  // 0 unknown, 1 sorted, -1 unsorted
    bool streamValid_ = false;
    IdxT streamRow_ = 0;
    int8_t streamSorted_ = 0;
};

}  // namespace

extern "C" __global__ __aicore__ void csr_get_data_weighted(
    GM_ADDR indptr, GM_ADDR indices, GM_ADDR rows, GM_ADDR cols, GM_ADDR weights,
    GM_ADDR data, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(CSRGetDataWeightedTilingData);
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    if (tilingData.idType == 0) {
        CsrGetDataWeightedKernel<int32_t> kernel;
        kernel.Init(indptr, indices, rows, cols, weights, data, out, tilingData);
        kernel.Process();
    } else {
        CsrGetDataWeightedKernel<int64_t> kernel;
        kernel.Init(indptr, indices, rows, cols, weights, data, out, tilingData);
        kernel.Process();
    }
}
