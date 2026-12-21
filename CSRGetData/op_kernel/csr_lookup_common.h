/* -------------------------------------------------------------------------
 * Shared CSR row-lookup helpers for CSRGetData / CSRGetDataWeighted /
 * CSRGetDataAndIndices.
 *
 * Design notes (P1/P2 of the optimisation plan):
 *   - A row segment is compared in tiles of LookupTraits<IdxT>::kTile
 *     elements (16 KB per tile instead of the old 512-element tiles).
 *   - No scalar tail clearing is performed.  The packed compare mask only
 *     guarantees bits for the compared elements; callers mask the last word
 *     against `len` so stale bits beyond the row segment are ignored.
 *   - int64 ids are compared by splitting the tile into low/high int32
 *     halves (AscendC has no int64 vector compare); int32 ids use the
 *     native Compares(EQ).
 *   - Sorted rows are searched with lower_bound / upper_bound, both on a
 *     UB-resident row (scalar probe, no GM traffic) and directly on GM for
 *     rows that do not fit in UB.
 * ------------------------------------------------------------------------- */
#ifndef CSR_LOOKUP_COMMON_H
#define CSR_LOOKUP_COMMON_H

#include "kernel_operator.h"

namespace csr_lookup {

using namespace AscendC;

template <typename IdxT>
struct LookupTraits {
    // 16 KB per index tile.
    static constexpr uint32_t kTile = (sizeof(IdxT) == sizeof(int32_t)) ? 4096U : 2048U;
    static constexpr uint32_t kMaskBytes = kTile / 8U;
};

// Number of 64-bit words covering the packed mask of `len` elements.
__aicore__ inline uint32_t MaskWordCount(uint32_t len) { return (len + 63U) >> 6; }

// Keep only the mask bits that belong to positions < len inside the last word.
__aicore__ inline uint64_t MaskTailBits(uint64_t bits, uint32_t len, uint32_t word) {
    if (word + 1U != MaskWordCount(len)) {
        return bits;
    }
    const uint32_t tail = len & 63U;
    return (tail == 0U) ? bits : (bits & ((1ULL << tail) - 1ULL));
}

// Build the packed "idx[i] == colId" mask for `count` elements (count <= kTile).
template <typename IdxT>
__aicore__ inline void BuildEqMask(
    const LocalTensor<IdxT>& idx, IdxT colId, const LocalTensor<uint8_t>& mask,
    const LocalTensor<int32_t>& low, const LocalTensor<int32_t>& high,
    const LocalTensor<uint8_t>& lowMask, const LocalTensor<uint8_t>& highMask,
    uint32_t count) {
    // Compare whole 256 B repeats; lanes past `count` are stale but the
    // callers mask them out by position (CountMaskBits / FirstSetBit).
    const uint32_t cmpCount = (count + 63U) & ~63U;
    if constexpr (sizeof(IdxT) == sizeof(int32_t)) {
        Compares(mask, idx, colId, CMPMODE::EQ, cmpCount);
    } else {
        // The compare is done on int32 halves, so both halves of every int64
        // lane are split out with the built-in GatherMask patterns.
        uint64_t reserved = 0;
        const uint16_t splitRepeats = static_cast<uint16_t>((cmpCount + 31U) >> 5U);
        const GatherMaskParams splitParams(1, splitRepeats, 8, 0);
        GatherMask(low, idx.template ReinterpretCast<int32_t>(), static_cast<uint8_t>(1), false, 0,
                   splitParams, reserved);
        GatherMask(high, idx.template ReinterpretCast<int32_t>(), static_cast<uint8_t>(2), false, 0,
                   splitParams, reserved);
        PipeBarrier<PIPE_V>();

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

// First set bit of the packed EQ mask over `len` elements; `len` if none.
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

// Number of set bits of the packed EQ mask over `len` elements.
__aicore__ inline uint32_t CountMaskBits(const LocalTensor<uint64_t>& words, uint32_t len) {
    const uint32_t wordCount = MaskWordCount(len);
    uint32_t total = 0;
    for (uint32_t w = 0; w < wordCount; ++w) {
        total += static_cast<uint32_t>(GetBitCount<1>(MaskTailBits(words.GetValue(w), len, w)));
    }
    return total;
}

// Check pairs (row[base + i], row[base + i + 1]) for i in [0, pairs) inside a
// UB row buffer.  `base` must be 32 B aligned.  int32 ids use a vectorised
// adjacent difference; `off` / `work` are int32 scratch of at least 4096
// elements and `mask` is the packed compare mask (kMaskBytes bytes).
// int64 ids fall back to a scalar adjacent compare (no int64 vector ops).
template <typename IdxT>
__aicore__ inline bool CheckSortedRange(
    const LocalTensor<IdxT>& row, uint32_t base, uint32_t pairs,
    const LocalTensor<int32_t>& off, const LocalTensor<int32_t>& work,
    const LocalTensor<uint8_t>& mask) {
    if constexpr (sizeof(IdxT) == sizeof(int32_t)) {
        constexpr uint32_t kChunk = 4096U;
        const LocalTensor<uint64_t> words = mask.template ReinterpretCast<uint64_t>();
        for (uint32_t done = 0; done < pairs; done += kChunk) {
            const uint32_t cnt = ((pairs - done) < kChunk) ? (pairs - done) : kChunk;
            const uint32_t at = base + done;
            // work[i] = row[at + 1 + i] - row[at + i].  Gather offsets are in
            // bytes, so build (at + 1 + i) * sizeof(IdxT).
            CreateVecIndex(off, 0, cnt);
            Muls(off, off, static_cast<int32_t>(sizeof(IdxT)), cnt);
            Adds(off, off, static_cast<int32_t>((at + 1U) * sizeof(IdxT)), cnt);
            Gather(work, row, off.template ReinterpretCast<uint32_t>(), 0, cnt);
            Sub(work, work, row[at], cnt);
            // bad lanes (diff < 0) map to -1, all others to 0.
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

// Non-decreasing check over a UB-resident row [0, deg).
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

// Non-decreasing check over a GM row segment, streamed in kTile tiles.
// `tile` is a UB tile buffer of kTile elements; the caller must ensure the
// row does not already live in `tile` (this overwrites it).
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

// lower_bound on a UB-resident sorted row: first pos in [start, stop) with
// row[pos] >= col (stop exclusive).  Returns stop when all elements are < col.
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

// Lower bound on a sorted UB row starting at `from`: first pos in [from, len)
// with row[pos] >= col, or `len` when all remaining entries are smaller.
// Gallops forward from `from` so near-adjacent queries read few entries
// instead of restarting a full binary search.
template <typename IdxT>
__aicore__ inline uint32_t LowerBoundUbFrom(
    const LocalTensor<IdxT>& row, uint32_t from, uint32_t len, IdxT col) {
    if (from >= len) {
        return len;
    }
    if (row.GetValue(from) >= col) {
        return from;
    }
    uint32_t lo = from;
    uint32_t step = 1U;
    uint32_t hi = len;
    while (step < len - lo) {
        const uint32_t probe = lo + step;
        if (row.GetValue(probe) >= col) {
            hi = probe;
            break;
        }
        lo = probe;
        step <<= 1U;
    }
    uint32_t first = lo + 1U;
    uint32_t last = hi;
    while (first < last) {
        const uint32_t mid = first + ((last - first) >> 1U);
        if (row.GetValue(mid) < col) {
            first = mid + 1U;
        } else {
            last = mid;
        }
    }
    return first;
}

// Query-column monotonicity over metaCols_[begin, end) (UB scalar reads,
// no GM traffic).  Runs of length 1 are trivially monotone.
template <typename IdxT>
__aicore__ inline bool IsMonotoneQueryRun(
    const LocalTensor<IdxT>& cols, uint32_t begin, uint32_t end) {
    if (end - begin <= 1U) {
        return true;
    }
    IdxT prev = cols.GetValue(begin);
    for (uint32_t i = begin + 1U; i < end; ++i) {
        const IdxT cur = cols.GetValue(i);
        if (cur < prev) {
            return false;
        }
        prev = cur;
    }
    return true;
}

// upper_bound on a UB-resident sorted row: first pos with row[pos] > col.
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

// lower_bound directly on GM (row is too large to keep in UB).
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
