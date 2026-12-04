/* -------------------------------------------------------------------------
 * CSRGetDataAndIndices tiling data shared by host tiling and AscendC kernel.
 *
 * Mirror of DGL's CSRGetDataAndIndices(csr, rows, cols): for every input
 * (row, col) pair all matching entries in the CSR row are returned, in input
 * pair order and in stored-entry order inside a row.
 *
 * The operator is registered with static output shapes, so the three result
 * tensors have capacity nnz (the documented no-duplicate-pair contract makes
 * this a safe upper bound) and `out_count` reports the number of valid
 * elements.  Callers slice [0:out_count].
 * ------------------------------------------------------------------------- */
#ifndef CSR_GET_DATA_AND_INDICES_TILING_H
#define CSR_GET_DATA_AND_INDICES_TILING_H

#include <cstdint>

struct CSRGetDataAndIndicesTilingData {
    int64_t numRows;     // CSR number of rows (indptr length - 1)
    int64_t numCols;     // CSR number of columns
    int64_t nnz;         // number of stored entries (indices length)
    int64_t outLen;      // max(rows length, cols length)
    int64_t rowLen;      // rows tensor length
    int64_t colLen;      // cols tensor length
    uint32_t rowStride;  // 0 when rows is broadcast (length 1), else 1
    uint32_t colStride;  // 0 when cols is broadcast (length 1), else 1
    uint32_t hasData;    // 1 when the optional `data` tensor is present
    uint32_t idType;     // 0: int32, 1: int64
    uint32_t blockNum;   // number of launched AIV cores
    uint32_t reserved;
};

#endif  // CSR_GET_DATA_AND_INDICES_TILING_H
