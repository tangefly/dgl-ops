/* -------------------------------------------------------------------------
 * CSRGetDataAndIndices AscendC kernel (vectorized).
 *
 * Every input pair is scanned in tiles of kTile elements:
 *   - Compares(indices tile, colId, EQ) produces a packed bit mask;
 *   - int64 ids are split into low/high int32 halves with GatherMask;
 *   - the count phase sums GetBitCount over the mask words;
 *   - the scatter phase walks the mask with GetSFFValue and appends the
 *     matched (row, col, data) triples to a UB staging buffer, flushing it to
 *     GM with DataCopyPad.
 *
 * The single kernel runs two phases separated by SyncAll:
 *   1. every core publishes the number of matches in its contiguous pair
 *      chunk (one isolated 128B counter per core in the workspace);
 *   2. after the barrier each core computes its output offset as the prefix
 *      sum of the lower cores' counts and scatters its matches.
 *
 * Output order matches the DGL CPU implementation: pair order first, stored
 * entry order second.  Writes are clamped to nnz elements per output buffer
 * (DGL documents duplicate input pairs as undefined; without duplicates the
 * total match count cannot exceed nnz).
 * ------------------------------------------------------------------------- */
#include "kernel_operator.h"
#include "csr_get_data_and_indices_tiling.h"
#include "csr_lookup_common.h"

using namespace AscendC;
using namespace csr_lookup;

namespace {

constexpr uint32_t kFlush = 256;                              // matches per staging flush
constexpr uint64_t kCountStrideWords = 16;                    // 128B per core counter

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

        pipe_.InitBuffer(idxBuf_, kTile * sizeof(IdxT));
        pipe_.InitBuffer(dataTileBuf_, kTile * sizeof(IdxT));
        pipe_.InitBuffer(maskBuf_, kMaskBytes);
        if constexpr (sizeof(IdxT) == sizeof(int64_t)) {
            pipe_.InitBuffer(lowBuf_, kTile * sizeof(int32_t));
            pipe_.InitBuffer(highBuf_, kTile * sizeof(int32_t));
            pipe_.InitBuffer(lowMaskBuf_, kMaskBytes);
            pipe_.InitBuffer(highMaskBuf_, kMaskBytes);
        }
        pipe_.InitBuffer(stageRowsBuf_, kFlush * sizeof(IdxT));
        pipe_.InitBuffer(stageColsBuf_, kFlush * sizeof(IdxT));
        pipe_.InitBuffer(stageDataBuf_, kFlush * sizeof(IdxT));

        idxLocal_ = idxBuf_.Get<IdxT>();
        dataTileLocal_ = dataTileBuf_.Get<IdxT>();
        maskLocal_ = maskBuf_.Get<uint8_t>();
        if constexpr (sizeof(IdxT) == sizeof(int64_t)) {
            lowLocal_ = lowBuf_.Get<int32_t>();
            highLocal_ = highBuf_.Get<int32_t>();
            lowMaskLocal_ = lowMaskBuf_.Get<uint8_t>();
            highMaskLocal_ = highMaskBuf_.Get<uint8_t>();
        }
        stageRows_ = stageRowsBuf_.Get<IdxT>();
        stageCols_ = stageColsBuf_.Get<IdxT>();
        stageData_ = stageDataBuf_.Get<IdxT>();
    }

    __aicore__ inline void Process() {
        const int64_t blockNum = static_cast<int64_t>(GetBlockNum());
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        const int64_t pairBegin = t_.outLen * blockIdx / blockNum;
        const int64_t pairEnd = t_.outLen * (blockIdx + 1) / blockNum;

        // ---- Phase 1: count this core's matches -------------------------
        int64_t myCount = 0;
        for (int64_t i = pairBegin; i < pairEnd; ++i) {
            myCount += CountPair(i);
        }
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

        // ---- Phase 3: scatter this core's matches ------------------------
        slot_ = offset;
        stage_ = 0;
        for (int64_t i = pairBegin; i < pairEnd; ++i) {
            if (!ScatterPair(i)) {
                break;  // output buffers are full
            }
        }
        FlushStage();
    }

 private:
    __aicore__ inline bool PairBounds(int64_t i, IdxT* rowId, IdxT* colId, int64_t* start, int64_t* stop) {
        const uint64_t rPos = (t_.rowStride != 0) ? static_cast<uint64_t>(i) : 0;
        const uint64_t cPos = (t_.colStride != 0) ? static_cast<uint64_t>(i) : 0;
        *rowId = rowsGm_.GetValue(rPos);
        *colId = colsGm_.GetValue(cPos);
        if (*rowId < 0 || static_cast<int64_t>(*rowId) >= t_.numRows) {
            return false;
        }
        int64_t begin = static_cast<int64_t>(indptrGm_.GetValue(static_cast<uint64_t>(*rowId)));
        int64_t end = static_cast<int64_t>(indptrGm_.GetValue(static_cast<uint64_t>(*rowId) + 1));
        if (begin < 0) {
            begin = 0;
        }
        if (end > t_.nnz) {
            end = t_.nnz;
        }
        *start = begin;
        *stop = end;
        return true;
    }

    __aicore__ inline void CopyRowTile(int64_t base, uint32_t len) {
        const DataCopyExtParams copyParams{1, len * static_cast<uint32_t>(sizeof(IdxT)), 0, 0, 0};
        const DataCopyPadExtParams<IdxT> padParams{false, 0, 0, 0};
        DataCopyPad(idxLocal_, indicesGm_[static_cast<uint64_t>(base)], copyParams, padParams);
        if (t_.hasData != 0) {
            DataCopyPad(dataTileLocal_, dataGm_[static_cast<uint64_t>(base)], copyParams, padParams);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    __aicore__ inline int64_t CountPair(int64_t i) {
        IdxT rowId = 0;
        IdxT colId = 0;
        int64_t start = 0;
        int64_t stop = 0;
        if (!PairBounds(i, &rowId, &colId, &start, &stop)) {
            return 0;
        }
        int64_t count = 0;
        for (int64_t base = start; base < stop; base += kTile) {
            const int64_t remaining = stop - base;
            const uint32_t len = (remaining < static_cast<int64_t>(kTile))
                                     ? static_cast<uint32_t>(remaining)
                                     : kTile;
            CopyTile<IdxT>(idxLocal_, indicesGm_, base, len);
            BuildEqMask<IdxT>(idxLocal_, colId, maskLocal_, lowLocal_, highLocal_,
                              lowMaskLocal_, highMaskLocal_);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            ClearTailMask(len, maskLocal_);

            const LocalTensor<uint64_t> words = maskLocal_.ReinterpretCast<uint64_t>();
            const uint32_t wordCount = (len + 63U) / 64U;
            for (uint32_t word = 0; word < wordCount; ++word) {
                count += GetBitCount<1>(words.GetValue(word));
            }
            EndOfTile();
        }
        return count;
    }

    // Returns false when the shared output buffers are full.
    __aicore__ inline bool ScatterPair(int64_t i) {
        IdxT rowId = 0;
        IdxT colId = 0;
        int64_t start = 0;
        int64_t stop = 0;
        if (!PairBounds(i, &rowId, &colId, &start, &stop)) {
            return true;
        }
        for (int64_t base = start; base < stop; base += kTile) {
            const int64_t remaining = stop - base;
            const uint32_t len = (remaining < static_cast<int64_t>(kTile))
                                     ? static_cast<uint32_t>(remaining)
                                     : kTile;
            CopyRowTile(base, len);
            BuildEqMask<IdxT>(idxLocal_, colId, maskLocal_, lowLocal_, highLocal_,
                              lowMaskLocal_, highMaskLocal_);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            ClearTailMask(len, maskLocal_);

            const LocalTensor<uint64_t> words = maskLocal_.ReinterpretCast<uint64_t>();
            const uint32_t wordCount = (len + 63U) / 64U;
            bool full = false;
            for (uint32_t word = 0; word < wordCount && !full; ++word) {
                uint64_t bits = words.GetValue(word);
                while (bits != 0) {
                    const uint32_t bit = static_cast<uint32_t>(GetSFFValue<1>(bits));
                    bits &= bits - 1;
                    if (slot_ >= t_.nnz) {
                        full = true;
                        break;
                    }
                    const int64_t pos = base + static_cast<int64_t>(word) * 64 + static_cast<int64_t>(bit);
                    const IdxT value = (t_.hasData != 0)
                                           ? dataTileLocal_.GetValue(static_cast<uint32_t>(pos - base))
                                           : static_cast<IdxT>(pos);
                    Append(rowId, colId, value);
                }
            }
            EndOfTile();
            if (full) {
                return false;
            }
        }
        return true;
    }

    __aicore__ inline void Append(IdxT rowId, IdxT colId, IdxT value) {
        stageRows_.SetValue(stage_, rowId);
        stageCols_.SetValue(stage_, colId);
        stageData_.SetValue(stage_, value);
        ++stage_;
        if (stage_ == kFlush) {
            FlushStage();
        }
    }

    __aicore__ inline void FlushStage() {
        if (stage_ == 0) {
            return;
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        const DataCopyExtParams copyParams{1, stage_ * static_cast<uint32_t>(sizeof(IdxT)), 0, 0, 0};
        DataCopyPad(outRowsGm_[static_cast<uint64_t>(slot_)], stageRows_, copyParams);
        DataCopyPad(outColsGm_[static_cast<uint64_t>(slot_)], stageCols_, copyParams);
        DataCopyPad(outDataGm_[static_cast<uint64_t>(slot_)], stageData_, copyParams);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        slot_ += stage_;
        stage_ = 0;
    }

    CSRGetDataAndIndicesTilingData t_{};
    TPipe pipe_;
    TBuf<TPosition::VECIN> idxBuf_;
    TBuf<TPosition::VECIN> dataTileBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
    TBuf<TPosition::VECCALC> lowBuf_;
    TBuf<TPosition::VECCALC> highBuf_;
    TBuf<TPosition::VECCALC> lowMaskBuf_;
    TBuf<TPosition::VECCALC> highMaskBuf_;
    TBuf<TPosition::VECOUT> stageRowsBuf_;
    TBuf<TPosition::VECOUT> stageColsBuf_;
    TBuf<TPosition::VECOUT> stageDataBuf_;

    LocalTensor<IdxT> idxLocal_;
    LocalTensor<IdxT> dataTileLocal_;
    LocalTensor<uint8_t> maskLocal_;
    LocalTensor<int32_t> lowLocal_;
    LocalTensor<int32_t> highLocal_;
    LocalTensor<uint8_t> lowMaskLocal_;
    LocalTensor<uint8_t> highMaskLocal_;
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
