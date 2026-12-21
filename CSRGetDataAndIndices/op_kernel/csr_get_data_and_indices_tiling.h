// Tiling data shared by CSRGetDataAndIndices host tiling and kernel.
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
