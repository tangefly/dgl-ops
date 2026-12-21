// Shared CSR row lookup helpers for int32/int64 ids:
// packed equality masks, sortedness checks, and binary search.
#ifndef CSR_LOOKUP_COMMON_H
#define CSR_LOOKUP_COMMON_H

#include "kernel_operator.h"

namespace csr_lookup {

using namespace AscendC;

template <typename IdxT>
struct LookupTraits {
    // 16 KB index tile.
    static constexpr uint32_t kTile = (sizeof(IdxT) == sizeof(int32_t)) ? 4096U : 2048U;
    static constexpr uint32_t kMaskBytes = kTile / 8U;
};

// Mask size in 64-bit words.
__aicore__ inline uint32_t MaskWordCount(uint32_t len) { return (len + 63U) >> 6; }

// Clear bits past `len` in the last mask word.
__aicore__ inline uint64_t MaskTailBits(uint64_t bits, uint32_t len, uint32_t word) {
    if (word + 1U != MaskWordCount(len)) {
        return bits;
    }
    const uint32_t tail = len & 63U;
    return (tail == 0U) ? bits : (bits & ((1ULL << tail) - 1ULL));
}

// Split int64 ids into low/high int32 halves.
template <typename IdxT>
__aicore__ inline void SplitInt64Halves(
    const LocalTensor<IdxT>& idx, const LocalTensor<int32_t>& low,
    const LocalTensor<int32_t>& high, uint32_t count) {
    if constexpr (sizeof(IdxT) == sizeof(int64_t)) {
        const uint32_t cmpCount = (count + 63U) & ~63U;
        uint64_t reserved = 0;
        const GatherMaskParams splitParams(
            1, static_cast<uint16_t>(cmpCount / 32U), 8, 0);
        GatherMask(low, idx.template ReinterpretCast<int32_t>(), static_cast<uint8_t>(1), false, 0,
                   splitParams, reserved);
        GatherMask(high, idx.template ReinterpretCast<int32_t>(), static_cast<uint8_t>(2), false, 0,
                   splitParams, reserved);
        PipeBarrier<PIPE_V>();
    }
}

// Build the packed equality mask for `count` elements.
template <typename IdxT>
__aicore__ inline void BuildEqMask(
    const LocalTensor<IdxT>& idx, IdxT colId, const LocalTensor<uint8_t>& mask,
    const LocalTensor<int32_t>& low, const LocalTensor<int32_t>& high,
    const LocalTensor<uint8_t>& lowMask, const LocalTensor<uint8_t>& highMask,
    uint32_t count) {
    // Compare whole 256 B repeats; callers mask tail lanes.
    const uint32_t cmpCount = (count + 63U) & ~63U;
    if constexpr (sizeof(IdxT) == sizeof(int32_t)) {
        Compares(mask, idx, colId, CMPMODE::EQ, cmpCount);
    } else {
        // Split int64 ids, compare both halves, and combine masks.
        SplitInt64Halves<IdxT>(idx, low, high, count);

        const uint64_t bits = static_cast<uint64_t>(colId);
        const int32_t colLow = static_cast<int32_t>(static_cast<uint32_t>(bits));
        const int32_t colHigh = static_cast<int32_t>(static_cast<uint32_t>(bits >> 32U));
        Compares(lowMask, low, colLow, CMPMODE::EQ, cmpCount);
        Compares(highMask, high, colHigh, CMPMODE::EQ, cmpCount);
        PipeBarrier<PIPE_V>();

        And(mask.template ReinterpretCast<uint16_t>(),
            lowMask.template ReinterpretCast<uint16_t>(),
            highMask.template ReinterpretCast<uint16_t>(),
            static_cast<int32_t>((cmpCount + 15U) >> 4));
    }
}

// First set bit in the mask; returns `len` if none.
__aicore__ inline uint32_t FirstSetBit(const LocalTensor<uint64_t>& words, uint32_t len) {
    const uint32_t wordCount = MaskWordCount(len);
    for (uint32_t w = 0; w < wordCount; ++w) {
        uint64_t bits = MaskTailBits(words.GetValue(w), len, w);
        if (bits != 0ULL) {
            return (w << 6U) + static_cast<uint32_t>(GetSFFValue<1>(bits));
        }
    }
    return len;
}

// Number of set bits in the mask up to `len`.
__aicore__ inline uint32_t CountMaskBits(const LocalTensor<uint64_t>& words, uint32_t len) {
    const uint32_t wordCount = MaskWordCount(len);
    uint32_t total = 0;
    for (uint32_t w = 0; w < wordCount; ++w) {
        total += static_cast<uint32_t>(GetBitCount<1>(MaskTailBits(words.GetValue(w), len, w)));
    }
    return total;
}

// Count set bits and record the first set position.
__aicore__ inline uint32_t CountMaskBitsAndFirst(
    const LocalTensor<uint64_t>& words, uint32_t len, uint32_t* first) {
    const uint32_t wordCount = MaskWordCount(len);
    uint32_t total = 0;
    uint32_t firstBit = len;
    for (uint32_t w = 0; w < wordCount; ++w) {
        const uint64_t bits = MaskTailBits(words.GetValue(w), len, w);
        if (bits != 0ULL) {
            if (firstBit == len) {
                firstBit = (w << 6U) + static_cast<uint32_t>(GetSFFValue<1>(bits));
            }
            total += static_cast<uint32_t>(GetBitCount<1>(bits));
        }
    }
    *first = firstBit;
    return total;
}

// Check adjacent pairs in a UB row; returns false if not non-decreasing.
template <typename IdxT>
__aicore__ inline bool CheckSortedRange(
    const LocalTensor<IdxT>& row, uint32_t base, uint32_t pairs,
    const LocalTensor<int32_t>& off, const LocalTensor<int32_t>& work,
    const LocalTensor<uint8_t>& mask) {
    if constexpr (sizeof(IdxT) == sizeof(int32_t)) {
        constexpr uint32_t kChunk = 2048U;
        const LocalTensor<uint64_t> words = mask.template ReinterpretCast<uint64_t>();
        for (uint32_t done = 0; done < pairs; done += kChunk) {
            const uint32_t cnt = ((pairs - done) < kChunk) ? (pairs - done) : kChunk;
            const uint32_t at = base + done;
            // Gather byte offsets for row[at + 1 + i].
            CreateVecIndex(off, 0, cnt);
            Muls(off, off, static_cast<int32_t>(sizeof(IdxT)), cnt);
            Adds(off, off, static_cast<int32_t>((at + 1U) * sizeof(IdxT)), cnt);
            Gather(work, row, off.template ReinterpretCast<uint32_t>(), 0, cnt);
            Sub(work, work, row[at], cnt);
            // Map negative differences to -1 and others to 0.
            Maxs(work, work, -1, cnt);
            Mins(work, work, 0, cnt);
            Compares(mask, work, -1, CMPMODE::EQ, cnt);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            if (FirstSetBit(words, cnt) < cnt) {
                return false;
            }
        }
        return true;
    } else {
        for (uint32_t i = 0; i < pairs; ++i) {
            if (row.GetValue(base + i) > row.GetValue(base + i + 1U)) {
                return false;
            }
        }
        return true;
    }
}

// Check a UB row for non-decreasing order.
template <typename IdxT>
__aicore__ inline bool CheckRowSorted(
    const LocalTensor<IdxT>& row, uint32_t deg,
    const LocalTensor<int32_t>& off, const LocalTensor<int32_t>& work,
    const LocalTensor<uint8_t>& mask) {
    if (deg < 2U) {
        return true;
    }
    return CheckSortedRange<IdxT>(row, 0, deg - 1U, off, work, mask);
}

// Check a GM row in kTile chunks.
template <typename IdxT>
__aicore__ inline bool CheckRowSortedGm(
    const GlobalTensor<IdxT>& g, const LocalTensor<IdxT>& tile,
    int64_t start, int64_t stop,
    const LocalTensor<int32_t>& off, const LocalTensor<int32_t>& work,
    const LocalTensor<uint8_t>& mask) {
    constexpr uint32_t kTile = LookupTraits<IdxT>::kTile;
    IdxT prevLast = 0;
    bool havePrev = false;
    for (int64_t base = start; base < stop; base += kTile) {
        const int64_t remaining = stop - base;
        const uint32_t len = static_cast<uint32_t>(
            remaining < static_cast<int64_t>(kTile) ? remaining : kTile);
        const DataCopyExtParams copyParams{1, len * static_cast<uint32_t>(sizeof(IdxT)), 0, 0, 0};
        DataCopyPad(tile, g[static_cast<uint64_t>(base)], copyParams,
                    DataCopyPadExtParams<IdxT>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if (havePrev && prevLast > tile.GetValue(0)) {
            return false;
        }
        if (len >= 2U && !CheckSortedRange<IdxT>(tile, 0, len - 1U, off, work, mask)) {
            return false;
        }
        prevLast = tile.GetValue(len - 1U);
        havePrev = true;
    }
    return true;
}

// First position in [start, stop) with row[pos] >= col.
template <typename IdxT>
__aicore__ inline uint32_t LowerBoundUb(
    const LocalTensor<IdxT>& row, uint32_t start, uint32_t stop, IdxT col) {
    while (start < stop) {
        const uint32_t mid = start + ((stop - start) >> 1U);
        if (row.GetValue(mid) < col) {
            start = mid + 1U;
        } else {
            stop = mid;
        }
    }
    return start;
}

// First position in [start, stop) with row[pos] > col.
template <typename IdxT>
__aicore__ inline uint32_t UpperBoundUb(
    const LocalTensor<IdxT>& row, uint32_t start, uint32_t stop, IdxT col) {
    while (start < stop) {
        const uint32_t mid = start + ((stop - start) >> 1U);
        if (row.GetValue(mid) <= col) {
            start = mid + 1U;
        } else {
            stop = mid;
        }
    }
    return start;
}

// First position on GM with g[pos] >= col.
template <typename IdxT>
__aicore__ inline int64_t LowerBoundGm(
    const GlobalTensor<IdxT>& g, int64_t start, int64_t stop, IdxT col) {
    while (start < stop) {
        const int64_t mid = start + ((stop - start) >> 1);
        if (g.GetValue(static_cast<uint64_t>(mid)) < col) {
            start = mid + 1;
        } else {
            stop = mid;
        }
    }
    return start;
}

template <typename IdxT>
__aicore__ inline int64_t UpperBoundGm(
    const GlobalTensor<IdxT>& g, int64_t start, int64_t stop, IdxT col) {
    while (start < stop) {
        const int64_t mid = start + ((stop - start) >> 1);
        if (g.GetValue(static_cast<uint64_t>(mid)) <= col) {
            start = mid + 1;
        } else {
            stop = mid;
        }
    }
    return start;
}

__aicore__ inline void ClampRange(int64_t nnz, int64_t* start, int64_t* stop) {
    if (*start < 0) {
        *start = 0;
    }
    if (*stop > nnz) {
        *stop = nnz;
    }
    if (*stop < *start) {
        *stop = *start;
    }
}

}  // namespace csr_lookup

#endif  // CSR_LOOKUP_COMMON_H
