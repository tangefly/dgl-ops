/* -------------------------------------------------------------------------
 * CSRGetDataAndIndices AscendC kernel.
 *
 * Single-kernel, deterministic two-phase packing:
 *   1. every core counts the matches of its contiguous input-pair chunk and
 *      publishes the count in the workspace;
 *   2. after a cross-core SyncAll each core computes its output offset as the
 *      prefix sum of the lower-numbered cores' counts, then rescans its chunk
 *      and writes row / col / data triples into the shared output buffers.
 *
 * Output order is therefore the DGL CPU order: input-pair order first, stored
 * entry order second.  The scatter is clamped to nnz elements per output
 * (DGL documents duplicate input pairs as undefined; without duplicates the
 * total match count can never exceed nnz).
 * ------------------------------------------------------------------------- */
#include "kernel_operator.h"
#include "csr_get_data_and_indices_tiling.h"

using namespace AscendC;

namespace {

// One isolated cache line per core for the per-core match counters.
constexpr uint32_t kCountStrideWords = 16;  // 16 * 8B = 128B

template <typename IdxT>
__aicore__ inline void GetPairRange(
    const CSRGetDataAndIndicesTilingData& t, int64_t* begin, int64_t* end) {
    const uint32_t blockNum = GetBlockNum();
    const uint32_t blockIdx = GetBlockIdx();
    const int64_t chunk = (t.outLen + static_cast<int64_t>(blockNum) - 1) / static_cast<int64_t>(blockNum);
    *begin = static_cast<int64_t>(blockIdx) * chunk;
    *end = *begin + chunk;
    if (*end > t.outLen) {
        *end = t.outLen;
    }
}

template <typename IdxT>
__aicore__ inline int64_t CountMatches(
    const GlobalTensor<IdxT>& indptrGm, const GlobalTensor<IdxT>& indicesGm,
    const GlobalTensor<IdxT>& rowsGm, const GlobalTensor<IdxT>& colsGm,
    const CSRGetDataAndIndicesTilingData& t, int64_t begin, int64_t end) {
    int64_t count = 0;
    for (int64_t i = begin; i < end; ++i) {
        const int64_t rPos = (t.rowStride != 0) ? i : 0;
        const int64_t cPos = (t.colStride != 0) ? i : 0;
        const IdxT rowId = rowsGm.GetValue(static_cast<uint64_t>(rPos));
        const IdxT colId = colsGm.GetValue(static_cast<uint64_t>(cPos));
        if (rowId < 0 || static_cast<int64_t>(rowId) >= t.numRows) {
            continue;
        }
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
                ++count;
            }
        }
    }
    return count;
}

template <typename IdxT>
__aicore__ inline void ScatterMatches(
    const GlobalTensor<IdxT>& indptrGm, const GlobalTensor<IdxT>& indicesGm,
    const GlobalTensor<IdxT>& rowsGm, const GlobalTensor<IdxT>& colsGm,
    const GlobalTensor<IdxT>& dataGm, GlobalTensor<IdxT>& outRowsGm,
    GlobalTensor<IdxT>& outColsGm, GlobalTensor<IdxT>& outDataGm,
    const CSRGetDataAndIndicesTilingData& t, int64_t begin, int64_t end,
    int64_t slot, int64_t capacity) {
    for (int64_t i = begin; i < end; ++i) {
        const int64_t rPos = (t.rowStride != 0) ? i : 0;
        const int64_t cPos = (t.colStride != 0) ? i : 0;
        const IdxT rowId = rowsGm.GetValue(static_cast<uint64_t>(rPos));
        const IdxT colId = colsGm.GetValue(static_cast<uint64_t>(cPos));
        if (rowId < 0 || static_cast<int64_t>(rowId) >= t.numRows) {
            continue;
        }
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
                if (slot >= capacity) {
                    return;
                }
                outRowsGm.SetValue(static_cast<uint64_t>(slot), rowId);
                outColsGm.SetValue(static_cast<uint64_t>(slot), colId);
                outDataGm.SetValue(static_cast<uint64_t>(slot),
                                   (t.hasData != 0) ? dataGm.GetValue(static_cast<uint64_t>(j))
                                                    : static_cast<IdxT>(j));
                ++slot;
            }
        }
    }
}

template <typename IdxT>
__aicore__ inline void RunCsrGetDataAndIndices(
    GM_ADDR indptr, GM_ADDR indices, GM_ADDR rows, GM_ADDR cols, GM_ADDR data,
    GM_ADDR out_rows, GM_ADDR out_cols, GM_ADDR out_data, GM_ADDR out_count,
    GM_ADDR workspace, const CSRGetDataAndIndicesTilingData& t) {
    GlobalTensor<IdxT> indptrGm;
    GlobalTensor<IdxT> indicesGm;
    GlobalTensor<IdxT> rowsGm;
    GlobalTensor<IdxT> colsGm;
    GlobalTensor<IdxT> dataGm;
    GlobalTensor<IdxT> outRowsGm;
    GlobalTensor<IdxT> outColsGm;
    GlobalTensor<IdxT> outDataGm;
    GlobalTensor<int64_t> countsGm;
    GlobalTensor<int64_t> countOutGm;

    indptrGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indptr), static_cast<uint64_t>(t.numRows + 1));
    indicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indices), static_cast<uint64_t>(t.nnz));
    rowsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(rows), static_cast<uint64_t>(t.rowLen));
    colsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(cols), static_cast<uint64_t>(t.colLen));
    if (t.hasData != 0) {
        dataGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(data), static_cast<uint64_t>(t.nnz));
    }
    outRowsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(out_rows), static_cast<uint64_t>(t.nnz));
    outColsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(out_cols), static_cast<uint64_t>(t.nnz));
    outDataGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(out_data), static_cast<uint64_t>(t.nnz));
    countOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(out_count), 1);
    countsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(workspace),
                             static_cast<uint64_t>(GetBlockNum()) * kCountStrideWords);

    const uint32_t blockIdx = GetBlockIdx();
    int64_t begin = 0;
    int64_t end = 0;
    GetPairRange<IdxT>(t, &begin, &end);

    // Phase 1: count this core's matches and publish the count.
    const int64_t myCount = CountMatches<IdxT>(indptrGm, indicesGm, rowsGm, colsGm, t, begin, end);
    const uint64_t countSlot = static_cast<uint64_t>(blockIdx) * kCountStrideWords;
    countsGm.SetValue(countSlot, myCount);
    DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_ALL>(countsGm[countSlot]);
    PipeBarrier<PIPE_ALL>();

    // All cores must reach this point before any of them reads the counters.
    SyncAll();
    PipeBarrier<PIPE_ALL>();

    // Phase 2: exclusive prefix sum over the per-core counts.
    int64_t offset = 0;
    int64_t total = 0;
    for (uint32_t k = 0; k < GetBlockNum(); ++k) {
        const int64_t c = countsGm.GetValue(static_cast<uint64_t>(k) * kCountStrideWords);
        if (k < blockIdx) {
            offset += c;
        }
        total += c;
    }

    if (blockIdx == 0) {
        countOutGm.SetValue(0, total);
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(countOutGm[0]);
    }

    // Phase 3: rescatter the matches into the shared output buffers.
    ScatterMatches<IdxT>(indptrGm, indicesGm, rowsGm, colsGm, dataGm,
                         outRowsGm, outColsGm, outDataGm, t, begin, end,
                         offset, t.nnz);
}

}  // namespace

extern "C" __global__ __aicore__ void csr_get_data_and_indices(
    GM_ADDR indptr, GM_ADDR indices, GM_ADDR rows, GM_ADDR cols, GM_ADDR data,
    GM_ADDR out_rows, GM_ADDR out_cols, GM_ADDR out_data, GM_ADDR out_count,
    GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(CSRGetDataAndIndicesTilingData);
    GET_TILING_DATA(tilingData, tiling);
    if (tilingData.idType == 0) {
        RunCsrGetDataAndIndices<int32_t>(indptr, indices, rows, cols, data,
                                         out_rows, out_cols, out_data, out_count,
                                         workspace, tilingData);
    } else {
        RunCsrGetDataAndIndices<int64_t>(indptr, indices, rows, cols, data,
                                         out_rows, out_cols, out_data, out_count,
                                         workspace, tilingData);
    }
}
