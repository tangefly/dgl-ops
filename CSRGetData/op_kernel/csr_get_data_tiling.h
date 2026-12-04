/* -------------------------------------------------------------------------
 * CSRGetData tiling data shared by host tiling and AscendC kernel.
 *
 * Mirror of DGL's CSRGetData(csr, rows, cols):
 *   out[i] = data[eid] if (rows[i], cols[i]) exists in csr
 *          = filler    otherwise
 * When the optional `data` tensor is absent, the stored entry position (eid)
 * is returned instead of data[eid] (CSRHasData() == false).
 * ------------------------------------------------------------------------- */
#ifndef CSR_GET_DATA_TILING_H
#define CSR_GET_DATA_TILING_H

#include <cstdint>

struct CSRGetDataTilingData {
    int64_t numRows;     // CSR number of rows (indptr length - 1)
    int64_t nnz;         // number of stored entries (indices/data length)
    int64_t outLen;      // max(rows length, cols length)
    int64_t rowLen;      // rows tensor length
    int64_t colLen;      // cols tensor length
    int64_t filler;      // returned for (row, col) pairs with no entry
    uint32_t rowStride;  // 0 when rows is broadcast (length 1), else 1
    uint32_t colStride;  // 0 when cols is broadcast (length 1), else 1
    uint32_t hasData;    // 1 when the optional `data` tensor is present
    uint32_t idType;     // 0: int32, 1: int64
};

#endif  // CSR_GET_DATA_TILING_H
