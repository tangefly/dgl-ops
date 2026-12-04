/* -------------------------------------------------------------------------
 * CSRGetDataWeighted tiling data shared by host tiling and AscendC kernel.
 *
 * Mirror of DGL's weighted CSRGetData overload:
 *   out[i] = weights[eid] if (rows[i], cols[i]) exists in csr
 *          = filler       otherwise
 * eid is data[j] when the optional `data` tensor is present, otherwise j.
 * ------------------------------------------------------------------------- */
#ifndef CSR_GET_DATA_WEIGHTED_TILING_H
#define CSR_GET_DATA_WEIGHTED_TILING_H

#include <cstdint>

struct CSRGetDataWeightedTilingData {
    int64_t numRows;     // CSR number of rows (indptr length - 1)
    int64_t nnz;         // number of stored entries (indices/weights length)
    int64_t outLen;      // max(rows length, cols length)
    int64_t rowLen;      // rows tensor length
    int64_t colLen;      // cols tensor length
    float filler;        // returned for (row, col) pairs with no entry
    uint32_t rowStride;  // 0 when rows is broadcast (length 1), else 1
    uint32_t colStride;  // 0 when cols is broadcast (length 1), else 1
    uint32_t hasData;    // 1 when the optional `data` tensor is present
    uint32_t idType;     // 0: int32, 1: int64
};

#endif  // CSR_GET_DATA_WEIGHTED_TILING_H
