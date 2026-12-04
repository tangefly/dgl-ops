/* -------------------------------------------------------------------------
 * Shared vectorized row-lookup helpers for CSRGetData / CSRGetDataWeighted.
 *
 * A row segment is processed in tiles of kTile elements:
 *   1. DataCopyPad the indices tile into UB;
 *   2. Compares(indices, colId, EQ) -> packed bit mask (1 bit per element);
 *      int64 ids are split into low/high int32 halves with GatherMask first;
 *   3. the mask is tail-cleared and scanned with GetSFFValue / GetBitCount.
 *
 * The mask layout is the standard AscendC compare layout: bit i of the tile
 * corresponds to element i (bit i/8 in byte i%8).
 * ------------------------------------------------------------------------- */
#ifndef CSR_LOOKUP_COMMON_H
#define CSR_LOOKUP_COMMON_H

#include "kernel_operator.h"

namespace csr_lookup {

using namespace AscendC;

constexpr uint32_t kTile = 512;                              // elements per tile
constexpr uint32_t kMaskBytes = kTile / 8;                   // packed mask bytes
constexpr uint32_t kMaskWords = kMaskBytes / sizeof(uint64_t);
constexpr uint32_t kSplitRepeats = kTile * sizeof(int64_t) / 256;  // 256B repeats

// Zero mask bits that correspond to elements >= len (stale UB tail).
__aicore__ inline void ClearTailMask(uint32_t len, const LocalTensor<uint8_t>& mask) {
    uint32_t firstInvalidByte = len / 8;
    const uint32_t validBits = len % 8;
    if (validBits != 0) {
        const uint8_t keep = static_cast<uint8_t>((1U << validBits) - 1U);
        mask.SetValue(firstInvalidByte, static_cast<uint8_t>(mask.GetValue(firstInvalidByte) & keep));
        ++firstInvalidByte;
    }
    for (uint32_t byte = firstInvalidByte; byte < kMaskBytes; ++byte) {
        mask.SetValue(byte, 0);
    }
}

// Build "indices[i] == colId" for the whole kTile tile.  The caller must
// tail-clear the mask afterwards (stale UB lanes may compare equal).
template <typename IdxT>
__aicore__ inline void BuildEqMask(
    const LocalTensor<IdxT>& idx, IdxT colId, const LocalTensor<uint8_t>& mask,
    const LocalTensor<int32_t>& low, const LocalTensor<int32_t>& high,
    const LocalTensor<uint8_t>& lowMask, const LocalTensor<uint8_t>& highMask) {
    if constexpr (sizeof(IdxT) == sizeof(int32_t)) {
        Compares(mask, idx, colId, CMPMODE::EQ, kTile);
    } else {
        uint64_t reservedCount = 0;
        const GatherMaskParams splitParams(1, static_cast<uint16_t>(kSplitRepeats), 8, 0);
        GatherMask(low, idx.template ReinterpretCast<int32_t>(), static_cast<uint8_t>(1), false, 0,
                   splitParams, reservedCount);
        GatherMask(high, idx.template ReinterpretCast<int32_t>(), static_cast<uint8_t>(2), false, 0,
                   splitParams, reservedCount);
        PipeBarrier<PIPE_V>();

        const uint64_t bits = static_cast<uint64_t>(colId);
        const int32_t colLow = static_cast<int32_t>(static_cast<uint32_t>(bits));
        const int32_t colHigh = static_cast<int32_t>(static_cast<uint32_t>(bits >> 32));
        Compares(lowMask, low, colLow, CMPMODE::EQ, kTile);
        Compares(highMask, high, colHigh, CMPMODE::EQ, kTile);
        PipeBarrier<PIPE_V>();

        And(mask.template ReinterpretCast<uint16_t>(),
            lowMask.template ReinterpretCast<uint16_t>(),
            highMask.template ReinterpretCast<uint16_t>(),
            static_cast<int32_t>(kMaskBytes / sizeof(uint16_t)));
    }
}

// Scalar-side completion of a tile: mask tail clear + bit scanning happen on
// the scalar pipe, so order them before the next tile's vector / MTE2 work.
__aicore__ inline void EndOfTile() {
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
}

// Copy `len` indices starting at `base` from GM into `idxLocal`.
template <typename IdxT>
__aicore__ inline void CopyTile(
    const LocalTensor<IdxT>& idxLocal, const GlobalTensor<IdxT>& indicesGm,
    int64_t base, uint32_t len) {
    const DataCopyExtParams copyParams{1, len * static_cast<uint32_t>(sizeof(IdxT)), 0, 0, 0};
    const DataCopyPadExtParams<IdxT> padParams{false, 0, 0, 0};
    DataCopyPad(idxLocal, indicesGm[static_cast<uint64_t>(base)], copyParams, padParams);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
}

}  // namespace csr_lookup

#endif  // CSR_LOOKUP_COMMON_H
