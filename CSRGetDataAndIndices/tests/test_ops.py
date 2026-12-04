"""Correctness tests for the CSRGetDataAndIndices Ascend op.

Reference follows DGL's CPU implementation (spmat_op_impl_csr.cc): iterate the
input pairs in order and append every matching stored entry, in stored order.
"""
import numpy as np
import torch
import torch_npu  # noqa: F401
import custom_ops_lib

DEV = torch.device("npu:0")
FAILED = 0


def make_csr(num_rows, num_cols, nnz, seed, sort_rows=True, dup_cols=False):
    rng = np.random.RandomState(seed)
    deg = np.zeros(num_rows, dtype=np.int64)
    for _ in range(nnz):
        deg[rng.randint(0, num_rows)] += 1
    indptr = np.zeros(num_rows + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(deg)
    indices = np.zeros(int(indptr[-1]), dtype=np.int64)
    for r in range(num_rows):
        s, e = indptr[r], indptr[r + 1]
        cols = rng.randint(0, num_cols, size=e - s)
        if dup_cols and e - s > 1:
            cols[1] = cols[0]
        if sort_rows:
            cols = np.sort(cols)
        indices[s:e] = cols
    return indptr, indices


def ref_and_indices(indptr, indices, rows, cols, data):
    indptr = indptr.tolist()
    indices = indices.tolist()
    rows = rows.tolist()
    cols = cols.tolist()
    rstride = 0 if (len(rows) == 1 and len(cols) != 1) else 1
    cstride = 0 if (len(cols) == 1 and len(rows) != 1) else 1
    n = max(len(rows), len(cols))
    rr, cc, dd = [], [], []
    for i in range(n):
        r = rows[i * rstride]
        c = cols[i * cstride]
        if not (0 <= r < len(indptr) - 1):
            continue
        for j in range(indptr[r], indptr[r + 1]):
            if indices[j] == c:
                rr.append(r)
                cc.append(c)
                dd.append(data[j] if data is not None else j)
    return rr, cc, dd


def to_dev(a, dtype):
    return torch.from_numpy(np.asarray(a)).to(dtype).to(DEV)


def check(name, got_lists, want):
    global FAILED
    rows, cols, data, count = got_lists
    count = int(count[0].item())
    got = [
        rows[:count].detach().cpu().numpy().tolist(),
        cols[:count].detach().cpu().numpy().tolist(),
        data[:count].detach().cpu().numpy().tolist(),
    ]
    want = [list(x) for x in want]
    ok = got == want
    if not ok:
        FAILED += 1
        detail = ""
        for k, label in enumerate(("rows", "cols", "data")):
            if got[k] != want[k]:
                detail = f" {label}: got[:8]={got[k][:8]} want[:8]={want[k][:8]} len={len(got[k])}/{len(want[k])}"
                break
        print(f"  FAIL [{name}]{detail}")
    else:
        print(f"  PASS [{name}]")


def run_sorted_flag(dtype):
    """Multi-tile rows: lower_bound ranges (sorted) and linear scan (unsorted)."""
    tag = str(dtype).split(".")[-1]
    rng = np.random.RandomState(1)
    # fully sorted CSR: 6000 elements with a duplicated column, 5000 sorted,
    # and an identity row
    row0 = np.sort(rng.randint(0, 30000, 6000))
    row0[100] = row0[99]
    row1 = np.sort(rng.randint(0, 30000, 5000))
    row2 = np.arange(6000, dtype=np.int64)
    indptr = np.array([0, 6000, 11000, 17000], dtype=np.int64)
    indices = np.concatenate([row0, row1, row2])
    nnz = len(indices)
    data_np = np.random.RandomState(7).permutation(nnz).astype(np.int64)

    # long runs of queries on the same row + misses
    rows = np.concatenate([np.zeros(96, dtype=np.int64),
                           np.ones(96, dtype=np.int64),
                           np.full(96, 2, dtype=np.int64)])
    cols = np.concatenate([
        row0[rng.randint(0, 6000, size=48)],
        row0[99:101].repeat(24),               # duplicated column, 24 queries
        row1[rng.randint(0, 5000, size=48)],
        row1[0:2].repeat(24),
        row2[rng.randint(0, 6000, size=48)],
        np.arange(48, dtype=np.int64) * 100,   # unique columns in a sorted row
    ]).astype(np.int64)

    indptr_t, indices_t = to_dev(indptr, dtype), to_dev(indices, dtype)
    rows_t, cols_t = to_dev(rows, dtype), to_dev(cols, dtype)

    for has_data in (True, False):
        data_t = to_dev(data_np, dtype) if has_data else None
        want = ref_and_indices(indptr, indices, rows, cols, data_np if has_data else None)
        got = custom_ops_lib.csr_get_data_and_indices(
            indptr_t, indices_t, rows_t, cols_t, data_t)
        check(f"and_indices/{tag}/data={has_data}", got, want)

    # unsorted multi-tile row: only the linear-scan path is valid
    row1u = rng.randint(0, 30000, 5000)
    row1u[1] = row1u[0]
    indices_u = np.concatenate([row0, row1u, row2])
    cols_u = np.concatenate([
        row0[rng.randint(0, 6000, size=48)],
        row1u[rng.randint(0, 5000, size=48)],
        row1u[0:2].repeat(24),
        row2[rng.randint(0, 6000, size=48)],
        np.arange(96, dtype=np.int64) * 100,
    ]).astype(np.int64)
    want = ref_and_indices(indptr, indices_u, rows, cols_u, data_np)
    got = custom_ops_lib.csr_get_data_and_indices(
        indptr_t, to_dev(indices_u, dtype), rows_t, to_dev(cols_u, dtype),
        to_dev(data_np, dtype))
    check(f"and_indices/{tag}/unsorted_multitile", got, want)


def run_dtype(dtype):
    tag = str(dtype).split(".")[-1]
    # multigraph with duplicated columns inside rows, unsorted
    indptr, indices = make_csr(64, 96, 1200, seed=123, sort_rows=False, dup_cols=True)
    nnz = indices.shape[0]
    data_np = np.random.RandomState(7).permutation(nnz).astype(np.int64)

    rng = np.random.RandomState(11)
    rows = rng.randint(0, 64, size=400)
    cols = rng.randint(0, 96, size=400)
    # pairs that are known to miss
    rows[:40] = rng.randint(0, 64, size=40)
    cols[:40] = 95

    indptr_t = to_dev(indptr, dtype)
    indices_t = to_dev(indices, dtype)

    for has_data in (True, False):
        data_t = to_dev(data_np, dtype) if has_data else None
        want = ref_and_indices(indptr, indices, rows, cols, data_np if has_data else None)
        got = custom_ops_lib.csr_get_data_and_indices(
            indptr_t, indices_t, to_dev(rows, dtype), to_dev(cols, dtype), data_t)
        check(f"and_indices/{tag}/data={has_data}", got, want)

    # broadcasting (distinct values => no duplicate pairs)
    r1 = np.array([3])
    c1 = np.array([1, 2, 3, 4, 95])
    want = ref_and_indices(indptr, indices, r1, c1, data_np)
    got = custom_ops_lib.csr_get_data_and_indices(
        indptr_t, indices_t, to_dev(r1, dtype), to_dev(c1, dtype), to_dev(data_np, dtype))
    check(f"and_indices/{tag}/broadcast_rows", got, want)

    want = ref_and_indices(indptr, indices, rows[:80], np.array([7]), data_np)
    got = custom_ops_lib.csr_get_data_and_indices(
        indptr_t, indices_t, to_dev(rows[:80], dtype), to_dev(np.array([7]), dtype),
        to_dev(data_np, dtype))
    check(f"and_indices/{tag}/broadcast_cols", got, want)

    # out-of-range rows are skipped
    bad_rows = np.array([-1, 64, -5, 0, 63], dtype=np.int64)
    bad_cols = np.array([0, 5, 7, 1, 95], dtype=np.int64)
    want = ref_and_indices(indptr, indices, bad_rows, bad_cols, data_np)
    got = custom_ops_lib.csr_get_data_and_indices(
        indptr_t, indices_t, to_dev(bad_rows, dtype), to_dev(bad_cols, dtype),
        to_dev(data_np, dtype))
    check(f"and_indices/{tag}/out_of_range", got, want)

    # a single pair against a very long row (multi-tile compare, > kTile)
    long_ip = np.array([0, 700, 1500], dtype=np.int64)
    long_ix = np.concatenate([
        np.arange(700, dtype=np.int64),
        np.arange(800, dtype=np.int64),
    ])
    long_data = np.arange(1500, dtype=np.int64)
    for c in (699, 700, 799, 150, 1499):
        want = ref_and_indices(long_ip, long_ix, np.array([0]), np.array([c]), long_data)
        got = custom_ops_lib.csr_get_data_and_indices(
            to_dev(long_ip, dtype), to_dev(long_ix, dtype),
            to_dev(np.array([0]), dtype), to_dev(np.array([c]), dtype),
            to_dev(long_data, dtype))
        check(f"and_indices/{tag}/longrow_c{c}", got, want)


def run_large_ids(dtype):
    """int64 ids beyond 2^32 exercise the low/high split compare."""
    if dtype != torch.int64:
        return
    base = 1 << 40
    nrows, deg = 8, 200
    indptr = np.arange(nrows + 1, dtype=np.int64) * deg
    indices = (base + np.sort(np.random.RandomState(2).randint(0, 10**6, nrows * deg))).astype(np.int64)
    data_np = np.arange(nrows * deg, dtype=np.int64) + base
    rows = np.repeat(np.arange(nrows, dtype=np.int64), 25)
    cols = base + np.random.RandomState(3).randint(0, 10**6, nrows * 25).astype(np.int64)
    want = ref_and_indices(indptr, indices, rows, cols, data_np)
    got = custom_ops_lib.csr_get_data_and_indices(
        to_dev(indptr, dtype), to_dev(indices, dtype), to_dev(rows, dtype),
        to_dev(cols, dtype), to_dev(data_np, dtype))
    check("and_indices/large_ids", got, want)

    # duplicate columns in a large-id sorted row: all stored duplicates returned
    indices[1] = indices[0]
    rows = np.array([0, 0], dtype=np.int64)
    cols = np.array([indices[0], indices[2]], dtype=np.int64)
    want = ref_and_indices(indptr, indices, rows, cols, data_np)
    got = custom_ops_lib.csr_get_data_and_indices(
        to_dev(indptr, dtype), to_dev(indices, dtype), to_dev(rows, dtype),
        to_dev(cols, dtype), to_dev(data_np, dtype))
    check("and_indices/large_ids/dup", got, want)


def main():
    print(f"npu available: {torch.npu.is_available()}")
    run_dtype(torch.int32)
    run_dtype(torch.int64)
    run_sorted_flag(torch.int32)
    run_sorted_flag(torch.int64)
    run_large_ids(torch.int64)
    print(f"\nResult: {'FAILED=' + str(FAILED) if FAILED else 'ALL PASS'}")
    raise SystemExit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
