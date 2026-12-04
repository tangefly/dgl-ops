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

constexpr uint32_t kMetaPairs = 1024;
constexpr uint32_t kFlush = 1024;             // matches per staging flush
constexpr uint64_t kCountStrideWords = 16;    // 128B per core counter

template <typename IdxT>
struct AndIndicesCaps {
    static constexpr uint32_t kRowBytes = (sizeof(IdxT) == sizeof(int32_t)) ? 64U * 1024U : 32U * 1024U;
    static constexpr uint32_t kDataBytes = (sizeof(IdxT) == sizeof(int32_t)) ? 48U * 1024U : 32U * 1024U;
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
        countsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(workspace),
                                  static_cast<uint64_t>(GetBlockNum()) * kCountStrideWords);

        pipe_.InitBuffer(metaRowsBuf_, kMetaPairs * sizeof(IdxT));
        pipe_.InitBuffer(metaColsBuf_, kMetaPairs * sizeof(IdxT));
        pipe_.InitBuffer(rowBuf_, AndIndicesCaps<IdxT>::kRowBytes);
        if (t.hasData != 0) {
            pipe_.InitBuffer(dataBuf_, AndIndicesCaps<IdxT>::kDataBytes);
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
        pipe_.InitBuffer(stageRowsBuf_, kFlush * sizeof(IdxT));
        pipe_.InitBuffer(stageColsBuf_, kFlush * sizeof(IdxT));
        pipe_.InitBuffer(stageDataBuf_, kFlush * sizeof(IdxT));

        metaRows_ = metaRowsBuf_.Get<IdxT>();
        metaCols_ = metaColsBuf_.Get<IdxT>();
        rowLocal_ = rowBuf_.Get<IdxT>();
        if (t.hasData != 0) {
            dataLocal_ = dataBuf_.Get<IdxT>();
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

        // ---- Phase 1: count this core's matches -------------------------
        int64_t myCount = 0;
        cacheValid_ = false;
        IterateRange(pairBegin, pairEnd, true, &myCount);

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

        // ---- Phase 3: emit this core's matches ---------------------------
        slot_ = offset;
        stage_ = 0;
        cacheValid_ = false;
        IterateRange(pairBegin, pairEnd, false, nullptr);
        FlushStage();
    }

 private:
    // ---- metadata staging ------------------------------------------------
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

    // ---- row segment caching --------------------------------------------
    __aicore__ inline bool EnsureRowCached(IdxT rowId, int64_t start, int64_t deg, bool needData) {
        if (cacheValid_ && cachedRow_ == rowId && cachedStart_ == start && cachedLen_ == deg &&
            (!needData || t_.hasData == 0 || cacheHasData_)) {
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

    // ---- range iteration --------------------------------------------------
    __aicore__ inline void IterateRange(int64_t pairBegin, int64_t pairEnd, bool countOnly, int64_t* count) {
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
                ProcessRun(rowId, i, j, countOnly, count);
                i = j;
            }
        }
    }

    __aicore__ inline void ProcessRun(IdxT rowId, uint32_t localBegin, uint32_t localEnd,
                                      bool countOnly, int64_t* count) {
        const uint32_t runLen = localEnd - localBegin;
        int64_t start = 0;
        int64_t stop = 0;
        if (rowId < 0 || static_cast<int64_t>(rowId) >= t_.numRows) {
            return;
        }
        start = static_cast<int64_t>(indptrGm_.GetValue(static_cast<uint64_t>(rowId)));
        stop = static_cast<int64_t>(indptrGm_.GetValue(static_cast<uint64_t>(rowId) + 1));
        ClampRange(t_.nnz, &start, &stop);
        const int64_t deg = stop - start;
        if (deg <= 0) {
            return;
        }

        constexpr uint32_t kTile = LookupTraits<IdxT>::kTile;
        if (deg <= static_cast<int64_t>(kTile)) {
            EnsureRowCached(rowId, start, deg, true);
            for (uint32_t q = localBegin; q < localEnd; ++q) {
                const IdxT colId = metaCols_.GetValue(q);
                if (countOnly) {
                    *count += CountSmallMatch(colId, start, static_cast<uint32_t>(deg));
                } else {
                    EmitSmallMatches(rowId, colId, start, static_cast<uint32_t>(deg));
                }
            }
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
                    lo = start + LowerBoundUb(rowLocal_, 0, deg32, colId);
                    hi = start + UpperBoundUb(rowLocal_, 0, deg32, colId);
                } else {
                    lo = LowerBoundGm(indicesGm_, start, stop, colId);
                    hi = UpperBoundGm(indicesGm_, start, stop, colId);
                }
                const int64_t cnt = hi - lo;
                if (countOnly) {
                    *count += cnt;
                } else if (cnt > 0) {
                    EmitRange(rowId, colId, lo, cnt);
                }
            }
            return;
        }
        // Unsorted large row (or too short a run to check): linear scan.
        for (uint32_t q = localBegin; q < localEnd; ++q) {
            const IdxT colId = metaCols_.GetValue(q);
            if (countOnly) {
                *count += CountScanMatches(colId, start, stop);
            } else {
                EmitScanMatches(rowId, colId, start, stop);
            }
        }
    }

    // ---- small-row mask paths --------------------------------------------
    __aicore__ inline uint32_t BuildMaskAndSync(IdxT colId, uint32_t deg) {
        BuildEqMask<IdxT>(rowLocal_, colId, maskLocal_, lowLocal_, highLocal_,
                          lowMaskLocal_, highMaskLocal_, deg);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        return deg;
    }

    __aicore__ inline uint32_t CountSmallMatch(IdxT colId, int64_t start, uint32_t deg) {
        (void)start;
        BuildMaskAndSync(colId, deg);
        const LocalTensor<uint64_t> words = maskLocal_.ReinterpretCast<uint64_t>();
        return CountMaskBits(words, deg);
    }

    __aicore__ inline void EmitSmallMatches(IdxT rowId, IdxT colId, int64_t start, uint32_t deg) {
        BuildMaskAndSync(colId, deg);
        const LocalTensor<uint64_t> words = maskLocal_.ReinterpretCast<uint64_t>();
        const uint32_t wordCount = MaskWordCount(deg);
        for (uint32_t w = 0; w < wordCount; ++w) {
            uint64_t bits = MaskTailBits(words.GetValue(w), deg, w);
            while (bits != 0ULL) {
                const uint32_t bit = static_cast<uint32_t>(GetSFFValue<1>(bits));
                bits &= bits - 1ULL;
                const int64_t pos = start + static_cast<int64_t>(w << 6U) + static_cast<int64_t>(bit);
                Append(rowId, colId, EntryValue(pos, pos - start));
            }
        }
    }

    __aicore__ inline int64_t CountScanMatches(IdxT colId, int64_t start, int64_t stop) {
        constexpr uint32_t kTile = LookupTraits<IdxT>::kTile;
        int64_t total = 0;
        cacheValid_ = false;
        for (int64_t base = start; base < stop; base += kTile) {
            const int64_t remaining = stop - base;
            const uint32_t len = static_cast<uint32_t>(
                remaining < static_cast<int64_t>(kTile) ? remaining : kTile);
            CopyTileAndBuildMask(colId, base, len);
            const LocalTensor<uint64_t> words = maskLocal_.ReinterpretCast<uint64_t>();
            total += CountMaskBits(words, len);
        }
        return total;
    }

    __aicore__ inline void EmitScanMatches(IdxT rowId, IdxT colId, int64_t start, int64_t stop) {
        constexpr uint32_t kTile = LookupTraits<IdxT>::kTile;
        cacheValid_ = false;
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
    GlobalTensor<int64_t> countOutGm_;

    int64_t slot_ = 0;
    uint32_t stage_ = 0;
    uint32_t rowCap_ = 0;
    bool cacheValid_ = false;
    bool cacheHasData_ = false;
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
