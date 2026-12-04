/* -------------------------------------------------------------------------
 * CSRGetDataWeighted AscendC kernel.
 *
 * Same row scan as CSRGetData, but the matched entry is used as an index into
 * the `weights` tensor.  The output is float32; missing pairs get `filler`.
 * ------------------------------------------------------------------------- */
#include "kernel_operator.h"
#include "csr_get_data_weighted_tiling.h"

using namespace AscendC;

namespace {

template <typename IdxT>
__aicore__ inline void RunCsrGetDataWeighted(
    GM_ADDR indptr, GM_ADDR indices, GM_ADDR rows, GM_ADDR cols, GM_ADDR weights,
    GM_ADDR data, GM_ADDR out, const CSRGetDataWeightedTilingData& t) {
    GlobalTensor<IdxT> indptrGm;
    GlobalTensor<IdxT> indicesGm;
    GlobalTensor<IdxT> rowsGm;
    GlobalTensor<IdxT> colsGm;
    GlobalTensor<IdxT> dataGm;
    GlobalTensor<float> weightsGm;
    GlobalTensor<float> outGm;

    indptrGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indptr), static_cast<uint64_t>(t.numRows + 1));
    indicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indices), static_cast<uint64_t>(t.nnz));
    rowsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(rows), static_cast<uint64_t>(t.rowLen));
    colsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(cols), static_cast<uint64_t>(t.colLen));
    weightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weights), static_cast<uint64_t>(t.nnz));
    if (t.hasData != 0) {
        dataGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(data), static_cast<uint64_t>(t.nnz));
    }
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out), static_cast<uint64_t>(t.outLen));

    const uint32_t blockNum = GetBlockNum();
    const uint32_t blockIdx = GetBlockIdx();
    const int64_t chunk = (t.outLen + static_cast<int64_t>(blockNum) - 1) / static_cast<int64_t>(blockNum);
    const int64_t begin = static_cast<int64_t>(blockIdx) * chunk;
    int64_t end = begin + chunk;
    if (end > t.outLen) {
        end = t.outLen;
    }

    for (int64_t i = begin; i < end; ++i) {
        const int64_t rPos = (t.rowStride != 0) ? i : 0;
        const int64_t cPos = (t.colStride != 0) ? i : 0;
        const IdxT rowId = rowsGm.GetValue(static_cast<uint64_t>(rPos));
        const IdxT colId = colsGm.GetValue(static_cast<uint64_t>(cPos));

        float result = t.filler;
        if (rowId >= 0 && static_cast<int64_t>(rowId) < t.numRows) {
            int64_t start = static_cast<int64_t>(indptrGm.GetValue(static_cast<uint64_t>(rowId)));
            int64_t stop = static_cast<int64_t>(indptrGm.GetValue(static_cast<uint64_t>(rowId) + 1));
            if (start < 0) {
                start = 0;
            }
            if (stop > t.nnz) {
                stop = t.nnz;
            }
            for (int64_t j = start; j < stop; ++j) {
                if (indicesGm.GetValue(static_cast<uint64_t>(j)) == colId) {
                    const int64_t eid = (t.hasData != 0)
                                            ? static_cast<int64_t>(dataGm.GetValue(static_cast<uint64_t>(j)))
                                            : j;
                    if (eid >= 0 && eid < t.nnz) {
                        result = weightsGm.GetValue(static_cast<uint64_t>(eid));
                    }
                    break;
                }
            }
        }
        outGm.SetValue(static_cast<uint64_t>(i), result);
    }
}

}  // namespace

extern "C" __global__ __aicore__ void csr_get_data_weighted(
    GM_ADDR indptr, GM_ADDR indices, GM_ADDR rows, GM_ADDR cols, GM_ADDR weights,
    GM_ADDR data, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(CSRGetDataWeightedTilingData);
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    if (tilingData.idType == 0) {
        RunCsrGetDataWeighted<int32_t>(indptr, indices, rows, cols, weights, data, out, tilingData);
    } else {
        RunCsrGetDataWeighted<int64_t>(indptr, indices, rows, cols, weights, data, out, tilingData);
    }
}
