/* -------------------------------------------------------------------------
 * CSRGetDataWeighted AscendC kernel (vectorized first-match lookup).
 *
 * Same tile scan as CSRGetData.  The matched entry position j yields
 * eid = data[j] (or j when `data` is absent), and the result is
 * weights[eid]; missing pairs get `filler`.
 * ------------------------------------------------------------------------- */
#include "kernel_operator.h"
#include "csr_get_data_weighted_tiling.h"
#include "csr_lookup_common.h"

using namespace AscendC;
using namespace csr_lookup;

namespace {

constexpr uint32_t kOutChunk = 512;  // results staged in UB per MTE3 flush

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

        pipe_.InitBuffer(idxBuf_, kTile * sizeof(IdxT));
        pipe_.InitBuffer(outBuf_, kOutChunk * sizeof(float));
        pipe_.InitBuffer(maskBuf_, kMaskBytes);
        if constexpr (sizeof(IdxT) == sizeof(int64_t)) {
            pipe_.InitBuffer(lowBuf_, kTile * sizeof(int32_t));
            pipe_.InitBuffer(highBuf_, kTile * sizeof(int32_t));
            pipe_.InitBuffer(lowMaskBuf_, kMaskBytes);
            pipe_.InitBuffer(highMaskBuf_, kMaskBytes);
        }
        idxLocal_ = idxBuf_.Get<IdxT>();
        outLocal_ = outBuf_.Get<float>();
        maskLocal_ = maskBuf_.Get<uint8_t>();
        if constexpr (sizeof(IdxT) == sizeof(int64_t)) {
            lowLocal_ = lowBuf_.Get<int32_t>();
            highLocal_ = highBuf_.Get<int32_t>();
            lowMaskLocal_ = lowMaskBuf_.Get<uint8_t>();
            highMaskLocal_ = highMaskBuf_.Get<uint8_t>();
        }
    }

    __aicore__ inline void Process() {
        const int64_t blockNum = static_cast<int64_t>(GetBlockNum());
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        const int64_t pairBegin = t_.outLen * blockIdx / blockNum;
        const int64_t pairEnd = t_.outLen * (blockIdx + 1) / blockNum;
        outBase_ = pairBegin;
        outStage_ = 0;

        for (int64_t i = pairBegin; i < pairEnd; ++i) {
            const uint64_t rPos = (t_.rowStride != 0) ? static_cast<uint64_t>(i) : 0;
            const uint64_t cPos = (t_.colStride != 0) ? static_cast<uint64_t>(i) : 0;
            const IdxT rowId = rowsGm_.GetValue(rPos);
            const IdxT colId = colsGm_.GetValue(cPos);

            float result = t_.filler;
            if (rowId >= 0 && static_cast<int64_t>(rowId) < t_.numRows) {
                int64_t start = static_cast<int64_t>(indptrGm_.GetValue(static_cast<uint64_t>(rowId)));
                int64_t stop = static_cast<int64_t>(indptrGm_.GetValue(static_cast<uint64_t>(rowId) + 1));
                if (start < 0) {
                    start = 0;
                }
                if (stop > t_.nnz) {
                    stop = t_.nnz;
                }
                bool found = false;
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
                    int64_t matchPos = 0;
                    for (uint32_t word = 0; word < wordCount; ++word) {
                        const uint64_t bits = words.GetValue(word);
                        if (bits != 0) {
                            const uint32_t bit = static_cast<uint32_t>(GetSFFValue<1>(bits));
                            matchPos = base + static_cast<int64_t>(word) * 64 + static_cast<int64_t>(bit);
                            found = true;
                            break;
                        }
                    }
                    EndOfTile();
                    if (found) {
                        const int64_t eid = (t_.hasData != 0)
                                                ? static_cast<int64_t>(dataGm_.GetValue(static_cast<uint64_t>(matchPos)))
                                                : matchPos;
                        if (eid >= 0 && eid < t_.nnz) {
                            result = weightsGm_.GetValue(static_cast<uint64_t>(eid));
                        }
                        break;
                    }
                }
            }
            outLocal_.SetValue(outStage_, result);
            ++outStage_;
            if (outStage_ == kOutChunk) {
                FlushOut();
            }
        }
        FlushOut();
    }

 private:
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
    TBuf<TPosition::VECIN> idxBuf_;
    TBuf<TPosition::VECOUT> outBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
    TBuf<TPosition::VECCALC> lowBuf_;
    TBuf<TPosition::VECCALC> highBuf_;
    TBuf<TPosition::VECCALC> lowMaskBuf_;
    TBuf<TPosition::VECCALC> highMaskBuf_;

    LocalTensor<IdxT> idxLocal_;
    LocalTensor<float> outLocal_;
    LocalTensor<uint8_t> maskLocal_;
    LocalTensor<int32_t> lowLocal_;
    LocalTensor<int32_t> highLocal_;
    LocalTensor<uint8_t> lowMaskLocal_;
    LocalTensor<uint8_t> highMaskLocal_;

    GlobalTensor<IdxT> indptrGm_;
    GlobalTensor<IdxT> indicesGm_;
    GlobalTensor<IdxT> rowsGm_;
    GlobalTensor<IdxT> colsGm_;
    GlobalTensor<float> weightsGm_;
    GlobalTensor<IdxT> dataGm_;
    GlobalTensor<float> outGm_;

    int64_t outBase_ = 0;
    uint32_t outStage_ = 0;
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
