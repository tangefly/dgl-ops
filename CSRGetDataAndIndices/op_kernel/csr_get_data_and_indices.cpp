/* -------------------------------------------------------------------------
 * CSRGetDataAndIndices AscendC kernel.
 *
 * For every input (row, col) pair all matching entries of the CSR row are
 * returned, in input pair order and in stored-entry order inside a row.
 *
 * Implementation (P1 + P2):
 *   - rows/cols are staged into UB in blocks of kMetaPairs; consecutive
 *     equal row ids form a run so a row segment is copied at most once.
 *   - degree <= kTile: one vector Compares per query over the UB-resident
 *     row; matches are enumerated from the packed mask.
 *   - larger rows: sortedness is detected in-kernel (verdict cached per row);
 *     sorted rows use lower_bound + upper_bound and emit [lo, hi) as bulk
 *     vector / DMA chunks, unsorted rows use a kTile-element linear scan.
 *
 * The kernel runs two phases separated by SyncAll:
 *   1. every core publishes its match count (one isolated 128 B counter per
 *      core in the workspace);
 *   2. after the barrier each core computes its output offset as the prefix
 *      sum of the lower cores' counts and emits its matches.
 *
 * Output order matches the DGL CPU implementation; writes are clamped to
 * nnz elements per output buffer (duplicate input pairs are undefined in
 * DGL and cannot exceed the documented capacity).
 * ------------------------------------------------------------------------- */
#include "kernel_operator.h"
#include "csr_get_data_and_indices_tiling.h"
#include "csr_lookup_common.h"

using namespace AscendC;
using namespace csr_lookup;

namespace {

constexpr uint32_t kMetaPairs = 512;
constexpr uint32_t kFlush = 512;             // matches per staging flush
constexpr uint32_t kBatch = 8;               // small-row vector mask batch
constexpr uint32_t kScalarDeg = 8;           // scalar comparison fast path
constexpr uint32_t kDetChunk = 2048;         // int32 sortedness check chunk
constexpr uint64_t kCountStrideWords = 16;   // 128B per core counter

template <typename IdxT>
struct AndIndicesCaps {
    static constexpr uint32_t kRowBytes = (sizeof(IdxT) == sizeof(int32_t)) ? 128U * 1024U : 64U * 1024U;
    static constexpr uint32_t kDataBytes = LookupTraits<IdxT>::kTile * sizeof(IdxT);
};

template <typename IdxT>
class CsrGetDataAndIndicesKernel {
 public:
    __aicore__ inline CsrGetDataAndIndicesKernel() {}

    __aicore__ inline void Init(
        GM_ADDR indptr, GM_ADDR indices, GM_ADDR rows, GM_ADDR cols, GM_ADDR data,
        GM_ADDR out_rows, GM_ADDR out_cols, GM_ADDR out_data, GM_ADDR out_count,
        GM_ADDR workspace, const CSRGetDataAndIndicesTilingData& t) {
        t_ = t;
        indptrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indptr), static_cast<uint64_t>(t.numRows + 1));
        indicesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indices), static_cast<uint64_t>(t.nnz));
        rowsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(rows), static_cast<uint64_t>(t.rowLen));
        colsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(cols), static_cast<uint64_t>(t.colLen));
        if (t.hasData != 0) {
            dataGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(data), static_cast<uint64_t>(t.nnz));
        }
        outRowsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(out_rows), static_cast<uint64_t>(t.nnz));
        outColsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(out_cols), static_cast<uint64_t>(t.nnz));
        outDataGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(out_data), static_cast<uint64_t>(t.nnz));
        countOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(out_count), 1);
        const uint64_t blockNum = static_cast<uint64_t>(GetBlockNum());
        countsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(workspace),
                                  blockNum * kCountStrideWords);
        recordsGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int64_t*>(workspace) + blockNum * kCountStrideWords,
            static_cast<uint64_t>(t.outLen));

        pipe_.InitBuffer(metaRowsBuf_, kMetaPairs * sizeof(IdxT));
        pipe_.InitBuffer(metaColsBuf_, kMetaPairs * sizeof(IdxT));
        pipe_.InitBuffer(rowBuf_, AndIndicesCaps<IdxT>::kRowBytes);
        pipe_.InitBuffer(dataBuf_, AndIndicesCaps<IdxT>::kDataBytes);
        pipe_.InitBuffer(maskBuf_, kBatch * LookupTraits<IdxT>::kMaskBytes);
        pipe_.InitBuffer(recordBuf_, kMetaPairs * sizeof(int64_t));
        if constexpr (sizeof(IdxT) == sizeof(int64_t)) {
            pipe_.InitBuffer(lowBuf_, LookupTraits<IdxT>::kTile * sizeof(int32_t));
            pipe_.InitBuffer(highBuf_, LookupTraits<IdxT>::kTile * sizeof(int32_t));
            pipe_.InitBuffer(lowMaskBuf_, kBatch * LookupTraits<IdxT>::kMaskBytes);
            pipe_.InitBuffer(highMaskBuf_, kBatch * LookupTraits<IdxT>::kMaskBytes);
        } else {
            pipe_.InitBuffer(detOffBuf_, kDetChunk * sizeof(int32_t));
            pipe_.InitBuffer(detWorkBuf_, kDetChunk * sizeof(int32_t));
        }
        pipe_.InitBuffer(stageRowsBuf_, kFlush * sizeof(IdxT));
        pipe_.InitBuffer(stageColsBuf_, kFlush * sizeof(IdxT));
        pipe_.InitBuffer(stageDataBuf_, kFlush * sizeof(IdxT));

        metaRows_ = metaRowsBuf_.Get<IdxT>();
        metaCols_ = metaColsBuf_.Get<IdxT>();
        rowLocal_ = rowBuf_.Get<IdxT>();
        dataLocal_ = dataBuf_.Get<IdxT>();
        maskLocal_ = maskBuf_.Get<uint8_t>();
        recordLocal_ = recordBuf_.Get<int64_t>();
        if constexpr (sizeof(IdxT) == sizeof(int64_t)) {
            lowLocal_ = lowBuf_.Get<int32_t>();
            highLocal_ = highBuf_.Get<int32_t>();
            lowMaskLocal_ = lowMaskBuf_.Get<uint8_t>();
            highMaskLocal_ = highMaskBuf_.Get<uint8_t>();
        } else {
            detOff_ = detOffBuf_.Get<int32_t>();
            detWork_ = detWorkBuf_.Get<int32_t>();
        }
        stageRows_ = stageRowsBuf_.Get<IdxT>();
        stageCols_ = stageColsBuf_.Get<IdxT>();
        stageData_ = stageDataBuf_.Get<IdxT>();

        rowCap_ = AndIndicesCaps<IdxT>::kRowBytes / sizeof(IdxT);
    }

    __aicore__ inline void Process() {
        const int64_t blockNum = static_cast<int64_t>(GetBlockNum());
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        const int64_t pairBegin = t_.outLen * blockIdx / blockNum;
        const int64_t pairEnd = t_.outLen * (blockIdx + 1) / blockNum;

        // ---- Phase 1: count matches and record one result token per pair ----
        int64_t myCount = 0;
        cacheValid_ = false;
        splitValid_ = false;
        Phase1(pairBegin, pairEnd, &myCount);

        // ---- Phase 2: exclusive prefix sum over the per-core counts ------
        int64_t offset = 0;
        int64_t total = 0;
        if (blockNum > 1) {
            const uint64_t countSlot = static_cast<uint64_t>(blockIdx) * kCountStrideWords;
            countsGm_.SetValue(countSlot, myCount);
            DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(
                countsGm_[countSlot]);
            PipeBarrier<PIPE_ALL>();
            SyncAll();
            PipeBarrier<PIPE_ALL>();

            for (int64_t k = 0; k < blockNum; ++k) {
                const int64_t count = countsGm_.GetValue(static_cast<uint64_t>(k) * kCountStrideWords);
                if (k < blockIdx) {
                    offset += count;
                }
                total += count;
            }
        } else {
            total = myCount;
        }
        if (blockIdx == 0) {
            const int64_t reported = (total > t_.nnz) ? t_.nnz : total;
            countOutGm_.SetValue(0, reported);
            DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(
                countOutGm_[0]);
        }

        // ---- Phase 3: emit this core's matches using the recorded tokens ---
        PipeBarrier<PIPE_ALL>();
        slot_ = offset;
        stage_ = 0;
        cacheValid_ = false;
        splitValid_ = false;
        Phase2(pairBegin, pairEnd);
        FlushStage();
    }

 private:
    // ---- metadata / token staging ---------------------------------------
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

    __aicore__ inline void FlushTokens(int64_t blockStart, uint32_t blockLen) {
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        const DataCopyExtParams copyParams{1, blockLen * static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
        DataCopyPad(recordsGm_[static_cast<uint64_t>(blockStart)], recordLocal_, copyParams);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    __aicore__ inline void LoadTokens(int64_t blockStart, uint32_t blockLen) {
        const DataCopyExtParams copyParams{1, blockLen * static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
        DataCopyPad(recordLocal_, recordsGm_[static_cast<uint64_t>(blockStart)], copyParams,
                    DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }

    __aicore__ inline void MarkNoMatch(uint32_t localBegin, uint32_t localEnd) {
        for (uint32_t q = localBegin; q < localEnd; ++q) {
            recordLocal_.SetValue(q, static_cast<int64_t>(-1));
        }
    }

    __aicore__ inline void WriteToken(uint32_t q, int64_t cnt, int64_t pos) {
        int64_t token;
        if (cnt <= 0) {
            token = static_cast<int64_t>(-1);
        } else if (cnt == 1) {
            token = pos;
        } else {
            token = static_cast<int64_t>(-2);
        }
        recordLocal_.SetValue(q, token);
    }

    // ---- row segment caching --------------------------------------------
    __aicore__ inline bool EnsureRowCached(IdxT rowId, int64_t start, int64_t deg, bool needData) {
        if (cacheValid_ && cachedRow_ == rowId && cachedStart_ == start && cachedLen_ == deg &&
            (!needData || t_.hasData == 0 || cacheHasData_)) {
            return true;
        }
        if (deg > static_cast<int64_t>(rowCap_)) {
            cacheValid_ = false;
            splitValid_ = false;
            return false;
        }
        const uint32_t len = static_cast<uint32_t>(deg);
        const DataCopyExtParams copyParams{1, len * static_cast<uint32_t>(sizeof(IdxT)), 0, 0, 0};
        const DataCopyPadExtParams<IdxT> padParams{false, 0, 0, 0};
        DataCopyPad(rowLocal_, indicesGm_[static_cast<uint64_t>(start)], copyParams, padParams);
        if (needData && t_.hasData != 0) {
            DataCopyPad(dataLocal_, dataGm_[static_cast<uint64_t>(start)], copyParams, padParams);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        cachedRow_ = rowId;
        cachedStart_ = start;
        cachedLen_ = deg;
        cacheHasData_ = needData && (t_.hasData != 0);
        cacheValid_ = true;
        splitValid_ = false;
        cachedSorted_ = 0;  // unknown until checked
        return true;
    }

    __aicore__ inline void EnsureInt64Split(int64_t start, int64_t deg) {
        (void)start;
        if constexpr (sizeof(IdxT) == sizeof(int64_t)) {
            if (!splitValid_) {
                SplitInt64Halves<IdxT>(rowLocal_, lowLocal_, highLocal_,
                                       static_cast<uint32_t>(deg));
                splitValid_ = true;
            }
        }
    }

    // Sortedness check over the UB-resident row (verdict cached with the row);
    // rows larger than the UB cache are streamed from GM.
    __aicore__ inline bool RowIsSorted(IdxT rowId, int64_t start, int64_t deg) {
        if (deg > static_cast<int64_t>(rowCap_)) {
            if (streamValid_ && streamRow_ == rowId) {
                return streamSorted_ > 0;
            }
            cacheValid_ = false;
            splitValid_ = false;
            cachedSorted_ = 0;
            const bool sorted = CheckRowSortedGm<IdxT>(indicesGm_, rowLocal_, start, start + deg,
                                                       detOff_, detWork_, maskLocal_);
            streamValid_ = true;
            streamRow_ = rowId;
            streamSorted_ = sorted ? 1 : -1;
            return sorted;
        }
        if (!EnsureRowCached(rowId, start, deg, false)) {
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

    // ---- phase 1: count + record -----------------------------------------
    __aicore__ inline void Phase1(int64_t pairBegin, int64_t pairEnd, int64_t* myCount) {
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
                Phase1Run(rowId, i, j, myCount);
                i = j;
            }
            FlushTokens(blockStart, blockLen);
        }
    }

    __aicore__ inline void Phase1Run(IdxT rowId, uint32_t localBegin, uint32_t localEnd,
                                     int64_t* count) {
        if (rowId < static_cast<IdxT>(0) || static_cast<int64_t>(rowId) >= t_.numRows) {
            MarkNoMatch(localBegin, localEnd);
            return;
        }
        int64_t start = static_cast<int64_t>(indptrGm_.GetValue(static_cast<uint64_t>(rowId)));
        int64_t stop = static_cast<int64_t>(indptrGm_.GetValue(static_cast<uint64_t>(rowId) + 1));
        ClampRange(t_.nnz, &start, &stop);
        const int64_t deg = stop - start;
        if (deg <= 0) {
            MarkNoMatch(localBegin, localEnd);
            return;
        }
        const uint32_t runLen = localEnd - localBegin;
        if (deg <= static_cast<int64_t>(kScalarDeg)) {
            Phase1ScalarRun(rowId, start, static_cast<uint32_t>(deg), localBegin, localEnd, runLen, count);
            return;
        }
        constexpr uint32_t kTile = LookupTraits<IdxT>::kTile;
        if (deg <= static_cast<int64_t>(kTile)) {
            Phase1VectorRun(rowId, start, static_cast<uint32_t>(deg), localBegin, localEnd, count);
            return;
        }
        // Large row: automatically check whether the UB-resident row is
        // sorted; detection is only attempted for runs long enough to
        // amortise it.
        constexpr uint32_t kMinDetectRun = (sizeof(IdxT) == sizeof(int32_t)) ? 2U : 64U;
        if (runLen >= kMinDetectRun && RowIsSorted(rowId, start, deg)) {
            const bool cacheable = deg <= static_cast<int64_t>(rowCap_);
            const uint32_t deg32 = static_cast<uint32_t>(deg);
            for (uint32_t q = localBegin; q < localEnd; ++q) {
                const IdxT colId = metaCols_.GetValue(q);
                int64_t lo = 0;
                int64_t hi = 0;
                if (cacheable) {
                    lo = start + static_cast<int64_t>(LowerBoundUb(rowLocal_, 0, deg32, colId));
                    hi = start + static_cast<int64_t>(UpperBoundUb(rowLocal_, 0, deg32, colId));
                } else {
                    lo = LowerBoundGm(indicesGm_, start, stop, colId);
                    hi = UpperBoundGm(indicesGm_, start, stop, colId);
                }
                const int64_t cnt = hi - lo;
                *count += cnt;
                WriteToken(q, cnt, lo);
            }
            return;
        }
        // Unsorted large row (or too short a run to check): linear scan.
        for (uint32_t q = localBegin; q < localEnd; ++q) {
            const IdxT colId = metaCols_.GetValue(q);
            int64_t first = -1;
            const int64_t cnt = CountScanMatchesAndFirst(colId, start, stop, &first);
            *count += cnt;
            WriteToken(q, cnt, first);
        }
    }

    __aicore__ inline void Phase1ScalarRun(IdxT rowId, int64_t start, uint32_t deg,
                                           uint32_t localBegin, uint32_t localEnd, uint32_t runLen,
                                           int64_t* count) {
        const bool rowCached = cacheValid_ && cachedRow_ == rowId && cachedStart_ == start &&
                               cachedLen_ == static_cast<int64_t>(deg);
        const bool useUb = rowCached || (runLen > 1U);
        if (useUb) {
            EnsureRowCached(rowId, start, static_cast<int64_t>(deg), false);
        }
        for (uint32_t q = localBegin; q < localEnd; ++q) {
            const IdxT colId = metaCols_.GetValue(q);
            int64_t cnt = 0;
            int64_t first = -1;
            if (useUb) {
                for (uint32_t i = 0; i < deg; ++i) {
                    if (rowLocal_.GetValue(i) == colId) {
                        if (cnt == 0) {
                            first = start + static_cast<int64_t>(i);
                        }
                        ++cnt;
                    }
                }
            } else {
                for (uint32_t i = 0; i < deg; ++i) {
                    if (indicesGm_.GetValue(static_cast<uint64_t>(start) + i) == colId) {
                        if (cnt == 0) {
                            first = start + static_cast<int64_t>(i);
                        }
                        ++cnt;
                    }
                }
            }
            *count += cnt;
            WriteToken(q, cnt, first);
        }
    }

    __aicore__ inline void Phase1VectorRun(IdxT rowId, int64_t start, uint32_t deg,
                                           uint32_t localBegin, uint32_t localEnd, int64_t* count) {
        EnsureRowCached(rowId, start, static_cast<int64_t>(deg), false);
        EnsureInt64Split(start, static_cast<int64_t>(deg));
        const uint32_t cmpCount = (deg + 63U) & ~63U;
        const uint32_t maskBytes = LookupTraits<IdxT>::kMaskBytes;
        for (uint32_t b = localBegin; b < localEnd; b += kBatch) {
            const uint32_t remaining = localEnd - b;
            const uint32_t nb = (remaining < kBatch) ? remaining : kBatch;
            if constexpr (sizeof(IdxT) == sizeof(int32_t)) {
                for (uint32_t t = 0; t < nb; ++t) {
                    const IdxT colId = metaCols_.GetValue(b + t);
                    const LocalTensor<uint8_t> slot = maskLocal_[t * maskBytes];
                    Compares(slot, rowLocal_, colId, CMPMODE::EQ, cmpCount);
                }
            } else {
                for (uint32_t t = 0; t < nb; ++t) {
                    const IdxT colId = metaCols_.GetValue(b + t);
                    const uint64_t bits = static_cast<uint64_t>(colId);
                    const int32_t colLow = static_cast<int32_t>(static_cast<uint32_t>(bits));
                    const int32_t colHigh = static_cast<int32_t>(static_cast<uint32_t>(bits >> 32U));
                    const LocalTensor<uint8_t> lowSlot = lowMaskLocal_[t * maskBytes];
                    const LocalTensor<uint8_t> highSlot = highMaskLocal_[t * maskBytes];
                    Compares(lowSlot, lowLocal_, colLow, CMPMODE::EQ, cmpCount);
                    Compares(highSlot, highLocal_, colHigh, CMPMODE::EQ, cmpCount);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t t = 0; t < nb; ++t) {
                    const LocalTensor<uint8_t> slot = maskLocal_[t * maskBytes];
                    const LocalTensor<uint8_t> lowSlot = lowMaskLocal_[t * maskBytes];
                    const LocalTensor<uint8_t> highSlot = highMaskLocal_[t * maskBytes];
                    And(slot.ReinterpretCast<uint16_t>(),
                        lowSlot.ReinterpretCast<uint16_t>(),
                        highSlot.ReinterpretCast<uint16_t>(),
                        static_cast<int32_t>((cmpCount + 15U) >> 4));
                }
            }
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t t = 0; t < nb; ++t) {
                const LocalTensor<uint8_t> slot = maskLocal_[t * maskBytes];
                const LocalTensor<uint64_t> words = slot.ReinterpretCast<uint64_t>();
                uint32_t firstRel = deg;
                const uint32_t cnt = CountMaskBitsAndFirst(words, deg, &firstRel);
                *count += static_cast<int64_t>(cnt);
                const int64_t pos = (cnt == 1U) ? (start + static_cast<int64_t>(firstRel)) : 0;
                WriteToken(b + t, static_cast<int64_t>(cnt), pos);
            }
        }
    }

    // ---- phase 2: emit from tokens ---------------------------------------
    __aicore__ inline void Phase2(int64_t pairBegin, int64_t pairEnd) {
        for (int64_t blockStart = pairBegin; blockStart < pairEnd; blockStart += kMetaPairs) {
            const int64_t remaining = pairEnd - blockStart;
            const uint32_t blockLen = static_cast<uint32_t>(
                remaining < static_cast<int64_t>(kMetaPairs) ? remaining : kMetaPairs);
            LoadMeta(blockStart, blockLen);
            LoadTokens(blockStart, blockLen);
            for (uint32_t q = 0; q < blockLen; ++q) {
                const int64_t token = recordLocal_.GetValue(q);
                if (token == static_cast<int64_t>(-1)) {
                    continue;
                }
                const IdxT rowId = metaRows_.GetValue(q);
                const IdxT colId = metaCols_.GetValue(q);
                if (token >= 0) {
                    const int64_t pos = token;
                    const IdxT value = (t_.hasData != 0)
                        ? dataGm_.GetValue(static_cast<uint64_t>(pos))
                        : static_cast<IdxT>(pos);
                    Append(rowId, colId, value);
                } else {
                    EmitPairFallback(rowId, colId);
                }
            }
            FlushStage();
        }
    }

    __aicore__ inline void EmitPairFallback(IdxT rowId, IdxT colId) {
        if (rowId < static_cast<IdxT>(0) || static_cast<int64_t>(rowId) >= t_.numRows) {
            return;
        }
        int64_t start = static_cast<int64_t>(indptrGm_.GetValue(static_cast<uint64_t>(rowId)));
        int64_t stop = static_cast<int64_t>(indptrGm_.GetValue(static_cast<uint64_t>(rowId) + 1));
        ClampRange(t_.nnz, &start, &stop);
        const int64_t deg = stop - start;
        if (deg <= 0) {
            return;
        }
        if (deg <= static_cast<int64_t>(kScalarDeg)) {
            EmitScalarFallback(rowId, colId, start, static_cast<uint32_t>(deg));
            return;
        }
        constexpr uint32_t kTile = LookupTraits<IdxT>::kTile;
        if (deg <= static_cast<int64_t>(kTile)) {
            EmitVectorFallback(rowId, colId, start, static_cast<uint32_t>(deg));
            return;
        }
        if (RowIsSorted(rowId, start, deg)) {
            const bool cacheable = deg <= static_cast<int64_t>(rowCap_);
            const uint32_t deg32 = static_cast<uint32_t>(deg);
            int64_t lo = 0;
            int64_t hi = 0;
            if (cacheable) {
                lo = start + static_cast<int64_t>(LowerBoundUb(rowLocal_, 0, deg32, colId));
                hi = start + static_cast<int64_t>(UpperBoundUb(rowLocal_, 0, deg32, colId));
            } else {
                lo = LowerBoundGm(indicesGm_, start, stop, colId);
                hi = UpperBoundGm(indicesGm_, start, stop, colId);
            }
            const int64_t cnt = hi - lo;
            if (cnt > 0) {
                EmitRange(rowId, colId, lo, cnt);
            }
            return;
        }
        EmitScanMatches(rowId, colId, start, stop);
    }

    __aicore__ inline void EmitScalarFallback(IdxT rowId, IdxT colId, int64_t start, uint32_t deg) {
        const bool useUb = cacheValid_ && cachedRow_ == rowId && cachedStart_ == start &&
                           cachedLen_ == static_cast<int64_t>(deg);
        for (uint32_t i = 0; i < deg; ++i) {
            const bool match = useUb
                ? (rowLocal_.GetValue(i) == colId)
                : (indicesGm_.GetValue(static_cast<uint64_t>(start) + i) == colId);
            if (match) {
                const int64_t pos = start + static_cast<int64_t>(i);
                const IdxT value = (t_.hasData != 0)
                    ? dataGm_.GetValue(static_cast<uint64_t>(pos))
                    : static_cast<IdxT>(pos);
                Append(rowId, colId, value);
            }
        }
    }

    __aicore__ inline void EmitVectorFallback(IdxT rowId, IdxT colId, int64_t start, uint32_t deg) {
        EnsureRowCached(rowId, start, static_cast<int64_t>(deg), false);
        EnsureInt64Split(start, static_cast<int64_t>(deg));
        const uint32_t cmpCount = (deg + 63U) & ~63U;
        if constexpr (sizeof(IdxT) == sizeof(int32_t)) {
            Compares(maskLocal_, rowLocal_, colId, CMPMODE::EQ, cmpCount);
        } else {
            const uint64_t bits = static_cast<uint64_t>(colId);
            const int32_t colLow = static_cast<int32_t>(static_cast<uint32_t>(bits));
            const int32_t colHigh = static_cast<int32_t>(static_cast<uint32_t>(bits >> 32U));
            Compares(lowMaskLocal_, lowLocal_, colLow, CMPMODE::EQ, cmpCount);
            Compares(highMaskLocal_, highLocal_, colHigh, CMPMODE::EQ, cmpCount);
            PipeBarrier<PIPE_V>();
            And(maskLocal_.ReinterpretCast<uint16_t>(),
                lowMaskLocal_.ReinterpretCast<uint16_t>(),
                highMaskLocal_.ReinterpretCast<uint16_t>(),
                static_cast<int32_t>((cmpCount + 15U) >> 4));
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const LocalTensor<uint64_t> words = maskLocal_.ReinterpretCast<uint64_t>();
        const uint32_t wordCount = MaskWordCount(deg);
        for (uint32_t w = 0; w < wordCount; ++w) {
            uint64_t bits = MaskTailBits(words.GetValue(w), deg, w);
            while (bits != 0ULL) {
                const uint32_t bit = static_cast<uint32_t>(GetSFFValue<1>(bits));
                bits &= bits - 1ULL;
                const int64_t pos = start + static_cast<int64_t>(w << 6U) + static_cast<int64_t>(bit);
                const IdxT value = (t_.hasData != 0)
                    ? dataGm_.GetValue(static_cast<uint64_t>(pos))
                    : static_cast<IdxT>(pos);
                Append(rowId, colId, value);
            }
        }
    }

    // ---- small-row vector masks / scan helpers ---------------------------
    __aicore__ inline int64_t CountScanMatchesAndFirst(IdxT colId, int64_t start, int64_t stop,
                                                       int64_t* firstPos) {
        constexpr uint32_t kTile = LookupTraits<IdxT>::kTile;
        int64_t total = 0;
        int64_t first = -1;
        cacheValid_ = false;
        splitValid_ = false;
        for (int64_t base = start; base < stop; base += kTile) {
            const int64_t remaining = stop - base;
            const uint32_t len = static_cast<uint32_t>(
                remaining < static_cast<int64_t>(kTile) ? remaining : kTile);
            CopyTileAndBuildMask(colId, base, len);
            const LocalTensor<uint64_t> words = maskLocal_.ReinterpretCast<uint64_t>();
            uint32_t firstRel = len;
            const uint32_t cnt = CountMaskBitsAndFirst(words, len, &firstRel);
            if (first < 0 && cnt > 0) {
                first = base + static_cast<int64_t>(firstRel);
            }
            total += static_cast<int64_t>(cnt);
        }
        *firstPos = first;
        return total;
    }

    __aicore__ inline void EmitScanMatches(IdxT rowId, IdxT colId, int64_t start, int64_t stop) {
        constexpr uint32_t kTile = LookupTraits<IdxT>::kTile;
        cacheValid_ = false;
        splitValid_ = false;
        for (int64_t base = start; base < stop; base += kTile) {
            const int64_t remaining = stop - base;
            const uint32_t len = static_cast<uint32_t>(
                remaining < static_cast<int64_t>(kTile) ? remaining : kTile);
            CopyTileAndBuildMask(colId, base, len);
            const LocalTensor<uint64_t> words = maskLocal_.ReinterpretCast<uint64_t>();
            const uint32_t wordCount = MaskWordCount(len);
            for (uint32_t w = 0; w < wordCount; ++w) {
                uint64_t bits = MaskTailBits(words.GetValue(w), len, w);
                while (bits != 0ULL) {
                    const uint32_t bit = static_cast<uint32_t>(GetSFFValue<1>(bits));
                    bits &= bits - 1ULL;
                    const int64_t pos = base + static_cast<int64_t>(w << 6U) + static_cast<int64_t>(bit);
                    Append(rowId, colId, EntryValue(pos, 0));
                }
            }
        }
    }

    __aicore__ inline void CopyTileAndBuildMask(IdxT colId, int64_t base, uint32_t len) {
        cacheValid_ = false;  // rowLocal_ is used as the scan tile
        splitValid_ = false;
        cachedSorted_ = 0;
        const DataCopyExtParams copyParams{1, len * static_cast<uint32_t>(sizeof(IdxT)), 0, 0, 0};
        DataCopyPad(rowLocal_, indicesGm_[static_cast<uint64_t>(base)], copyParams,
                    DataCopyPadExtParams<IdxT>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        BuildEqMask<IdxT>(rowLocal_, colId, maskLocal_, lowLocal_, highLocal_,
                          lowMaskLocal_, highMaskLocal_, len);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }

    // Value written to out_data for a matched stored position.
    __aicore__ inline IdxT EntryValue(int64_t pos, int64_t rel) {
        if (t_.hasData != 0) {
            if (cacheValid_ && rel >= 0 && rel < cachedLen_) {
                return dataLocal_.GetValue(static_cast<uint32_t>(rel));
            }
            return dataGm_.GetValue(static_cast<uint64_t>(pos));
        }
        return static_cast<IdxT>(pos);
    }

    // ---- emit -------------------------------------------------------------
    __aicore__ inline void Append(IdxT rowId, IdxT colId, IdxT value) {
        if (slot_ >= t_.nnz) {
            return;
        }
        stageRows_.SetValue(stage_, rowId);
        stageCols_.SetValue(stage_, colId);
        stageData_.SetValue(stage_, value);
        ++stage_;
        ++slot_;
        if (stage_ == kFlush) {
            FlushStage();
        }
    }

    // Emit `cnt` consecutive stored entries [pos, pos + cnt) for one pair.
    __aicore__ inline void EmitRange(IdxT rowId, IdxT colId, int64_t pos, int64_t cnt) {
        int64_t remain = t_.nnz - slot_;
        if (remain <= 0) {
            return;
        }
        if (cnt > remain) {
            cnt = remain;
        }
        if (cnt <= 8) {
            for (int64_t i = 0; i < cnt; ++i) {
                Append(rowId, colId, EntryValue(pos + i, -1));
            }
            return;
        }
        // Bulk path: staging starts at an aligned offset so vector stores and
        // the GM->UB copy are allowed.
        if (stage_ != 0) {
            FlushStage();
        }
        if constexpr (sizeof(IdxT) == sizeof(int32_t)) {
            while (cnt > 0) {
                const uint32_t chunk = static_cast<uint32_t>(
                    cnt < static_cast<int64_t>(kFlush) ? cnt : static_cast<int64_t>(kFlush));
                Duplicate(stageRows_, rowId, static_cast<int32_t>(chunk));
                Duplicate(stageCols_, colId, static_cast<int32_t>(chunk));
                if (t_.hasData != 0) {
                    const DataCopyExtParams copyParams{1, chunk * static_cast<uint32_t>(sizeof(IdxT)), 0, 0, 0};
                    DataCopyPad(stageData_, dataGm_[static_cast<uint64_t>(pos)], copyParams,
                                DataCopyPadExtParams<IdxT>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                } else {
                    CreateVecIndex(stageData_, static_cast<IdxT>(pos), static_cast<uint32_t>(chunk));
                }
                stage_ = chunk;
                slot_ += chunk;
                pos += chunk;
                cnt -= chunk;
                FlushStage();
            }
        } else {
            for (int64_t i = 0; i < cnt; ++i) {
                Append(rowId, colId, EntryValue(pos + i, -1));
            }
        }
    }

    __aicore__ inline void FlushStage() {
        if (stage_ == 0) {
            return;
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        const DataCopyExtParams copyParams{1, stage_ * static_cast<uint32_t>(sizeof(IdxT)), 0, 0, 0};
        DataCopyPad(outRowsGm_[static_cast<uint64_t>(slot_ - stage_)], stageRows_, copyParams);
        DataCopyPad(outColsGm_[static_cast<uint64_t>(slot_ - stage_)], stageCols_, copyParams);
        DataCopyPad(outDataGm_[static_cast<uint64_t>(slot_ - stage_)], stageData_, copyParams);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        stage_ = 0;
    }

    CSRGetDataAndIndicesTilingData t_{};
    TPipe pipe_;
    TBuf<TPosition::VECIN> metaRowsBuf_;
    TBuf<TPosition::VECIN> metaColsBuf_;
    TBuf<TPosition::VECIN> rowBuf_;
    TBuf<TPosition::VECIN> dataBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
    TBuf<TPosition::VECCALC> recordBuf_;
    TBuf<TPosition::VECCALC> lowBuf_;
    TBuf<TPosition::VECCALC> highBuf_;
    TBuf<TPosition::VECCALC> lowMaskBuf_;
    TBuf<TPosition::VECCALC> highMaskBuf_;
    TBuf<TPosition::VECCALC> detOffBuf_;
    TBuf<TPosition::VECCALC> detWorkBuf_;
    TBuf<TPosition::VECOUT> stageRowsBuf_;
    TBuf<TPosition::VECOUT> stageColsBuf_;
    TBuf<TPosition::VECOUT> stageDataBuf_;

    LocalTensor<IdxT> metaRows_;
    LocalTensor<IdxT> metaCols_;
    LocalTensor<IdxT> rowLocal_;
    LocalTensor<IdxT> dataLocal_;
    LocalTensor<uint8_t> maskLocal_;
    LocalTensor<int64_t> recordLocal_;
    LocalTensor<int32_t> lowLocal_;
    LocalTensor<int32_t> highLocal_;
    LocalTensor<uint8_t> lowMaskLocal_;
    LocalTensor<uint8_t> highMaskLocal_;
    LocalTensor<int32_t> detOff_;
    LocalTensor<int32_t> detWork_;
    LocalTensor<IdxT> stageRows_;
    LocalTensor<IdxT> stageCols_;
    LocalTensor<IdxT> stageData_;

    GlobalTensor<IdxT> indptrGm_;
    GlobalTensor<IdxT> indicesGm_;
    GlobalTensor<IdxT> rowsGm_;
    GlobalTensor<IdxT> colsGm_;
    GlobalTensor<IdxT> dataGm_;
    GlobalTensor<IdxT> outRowsGm_;
    GlobalTensor<IdxT> outColsGm_;
    GlobalTensor<IdxT> outDataGm_;
    GlobalTensor<int64_t> countsGm_;
    GlobalTensor<int64_t> recordsGm_;
    GlobalTensor<int64_t> countOutGm_;

    int64_t slot_ = 0;
    uint32_t stage_ = 0;
    uint32_t rowCap_ = 0;
    bool cacheValid_ = false;
    bool cacheHasData_ = false;
    bool splitValid_ = false;
    IdxT cachedRow_ = 0;
    int64_t cachedStart_ = 0;
    int64_t cachedLen_ = 0;
    int8_t cachedSorted_ = 0;  // 0 unknown, 1 sorted, -1 unsorted
    bool streamValid_ = false;
    IdxT streamRow_ = 0;
    int8_t streamSorted_ = 0;
};

}  // namespace

extern "C" __global__ __aicore__ void csr_get_data_and_indices(
    GM_ADDR indptr, GM_ADDR indices, GM_ADDR rows, GM_ADDR cols, GM_ADDR data,
    GM_ADDR out_rows, GM_ADDR out_cols, GM_ADDR out_data, GM_ADDR out_count,
    GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(CSRGetDataAndIndicesTilingData);
    GET_TILING_DATA(tilingData, tiling);
    if (tilingData.idType == 0) {
        CsrGetDataAndIndicesKernel<int32_t> kernel;
        kernel.Init(indptr, indices, rows, cols, data, out_rows, out_cols, out_data,
                    out_count, workspace, tilingData);
        kernel.Process();
    } else {
        CsrGetDataAndIndicesKernel<int64_t> kernel;
        kernel.Init(indptr, indices, rows, cols, data, out_rows, out_cols, out_data,
                    out_count, workspace, tilingData);
        kernel.Process();
    }
}
