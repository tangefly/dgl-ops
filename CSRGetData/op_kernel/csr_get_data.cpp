/* -------------------------------------------------------------------------
 * CSRGetData AscendC kernel.
 *
 * For every (rows[i], cols[i]) pair the row segment
 * indices[indptr[row] : indptr[row + 1]) is scanned linearly.  The first
 * matching column yields data[j] (or the entry position j when `data` is
 * absent); non-matching pairs get `filler`.  rows/cols broadcasting is
 * supported through rowStride/colStride (0 means "use element 0").
 * ------------------------------------------------------------------------- */
#include "kernel_operator.h"
#include "csr_get_data_tiling.h"

using namespace AscendC;

namespace {

template <typename IdxT>
__aicore__ inline void RunCsrGetData(
    GM_ADDR indptr, GM_ADDR indices, GM_ADDR rows, GM_ADDR cols, GM_ADDR data,
    GM_ADDR out, const CSRGetDataTilingData& t) {
    GlobalTensor<IdxT> indptrGm;
    GlobalTensor<IdxT> indicesGm;
    GlobalTensor<IdxT> rowsGm;
    GlobalTensor<IdxT> colsGm;
    GlobalTensor<IdxT> dataGm;
    GlobalTensor<IdxT> outGm;

    indptrGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indptr), static_cast<uint64_t>(t.numRows + 1));
    indicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indices), static_cast<uint64_t>(t.nnz));
    rowsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(rows), static_cast<uint64_t>(t.rowLen));
    colsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(cols), static_cast<uint64_t>(t.colLen));
    if (t.hasData != 0) {
        dataGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(data), static_cast<uint64_t>(t.nnz));
    }
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(out), static_cast<uint64_t>(t.outLen));

    const uint32_t blockNum = GetBlockNum();
    const uint32_t blockIdx = GetBlockIdx();
    const int64_t chunk = (t.outLen + static_cast<int64_t>(blockNum) - 1) / static_cast<int64_t>(blockNum);
    const int64_t begin = static_cast<int64_t>(blockIdx) * chunk;
    int64_t end = begin + chunk;
    if (end > t.outLen) {
        end = t.outLen;
    }

    const IdxT filler = static_cast<IdxT>(t.filler);
    for (int64_t i = begin; i < end; ++i) {
        const int64_t rPos = (t.rowStride != 0) ? i : 0;
        const int64_t cPos = (t.colStride != 0) ? i : 0;
        const IdxT rowId = rowsGm.GetValue(static_cast<uint64_t>(rPos));
        const IdxT colId = colsGm.GetValue(static_cast<uint64_t>(cPos));

        IdxT result = filler;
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
                    result = (t.hasData != 0) ? dataGm.GetValue(static_cast<uint64_t>(j))
                                              : static_cast<IdxT>(j);
                    break;
                }
            }
        }
        outGm.SetValue(static_cast<uint64_t>(i), result);
    }
}

}  // namespace

extern "C" __global__ __aicore__ void csr_get_data(
    GM_ADDR indptr, GM_ADDR indices, GM_ADDR rows, GM_ADDR cols, GM_ADDR data,
    GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(CSRGetDataTilingData);
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    if (tilingData.idType == 0) {
        RunCsrGetData<int32_t>(indptr, indices, rows, cols, data, out, tilingData);
    } else {
        RunCsrGetData<int64_t>(indptr, indices, rows, cols, data, out, tilingData);
    }
}
