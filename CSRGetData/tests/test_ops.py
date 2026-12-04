"""Correctness tests for the CSRGetData / CSRGetDataWeighted Ascend ops.

The reference follows DGL's CPU implementation (src/array/cpu/csr_get_data.cc):
sorted CSR rows use lower_bound (first equal element), unsorted rows scan the
row segment in stored order and take the first match.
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


def ref_get_data(indptr, indices, rows, cols, data, filler):
    indptr = indptr.tolist()
    indices = indices.tolist()
    rows = rows.tolist()
    cols = cols.tolist()
    row_stride = 0 if (len(rows) == 1 and len(cols) != 1) else 1
    col_stride = 0 if (len(cols) == 1 and len(rows) != 1) else 1
    n = max(len(rows), len(cols))
    out = []
    for i in range(n):
        r = rows[i * row_stride]
        c = cols[i * col_stride]
        v = filler
        if 0 <= r < len(indptr) - 1:
            for j in range(indptr[r], indptr[r + 1]):
                if indices[j] == c:
                    v = data[j] if data is not None else j
                    break
        out.append(v)
    return out


def ref_weighted(indptr, indices, rows, cols, weights, data, filler):
    indptr = indptr.tolist()
    indices = indices.tolist()
    rows = rows.tolist()
    cols = cols.tolist()
    n = max(len(rows), len(cols))
    row_stride = 0 if (len(rows) == 1 and len(cols) != 1) else 1
    col_stride = 0 if (len(cols) == 1 and len(rows) != 1) else 1
    out = []
    for i in range(n):
        r = rows[i * row_stride]
        c = cols[i * col_stride]
        v = filler
        if 0 <= r < len(indptr) - 1:
            for j in range(indptr[r], indptr[r + 1]):
                if indices[j] == c:
                    eid = data[j] if data is not None else j
                    v = float(weights[eid])
                    break
        out.append(v)
    return out


def to_dev(a, dtype):
    return torch.from_numpy(np.asarray(a)).to(dtype).to(DEV)


def check(name, got, want):
    global FAILED
    got = got.detach().cpu().numpy()
    want = np.asarray(want)
    if got.shape != want.shape or not np.array_equal(got, want):
        FAILED += 1
        diff = ""
        if got.size == want.size and got.size:
            bad = np.nonzero(got != want)[0][:8]
            diff = f" first bad idx={bad.tolist()} got={got[bad]} want={want[bad]}"
        print(f"  FAIL [{name}]{diff}")
    else:
        print(f"  PASS [{name}]")


def run_sorted_flag(dtype):
    """Multi-tile rows: lower_bound (sorted) and linear scan (unsorted)."""
    tag = str(dtype).split(".")[-1]
    # fully sorted CSR: 6000-element row with a duplicated column, a 5000
    # element row, and an identity row
    row0 = np.sort(np.random.RandomState(1).randint(0, 20000, 6000))
    row0[100] = row0[99]  # duplicated column
    row1 = np.sort(np.random.RandomState(2).randint(0, 20000, 5000))
    row2 = np.arange(6000, dtype=np.int64)
    indptr = np.array([0, 6000, 11000, 17000], dtype=np.int64)
    indices = np.concatenate([row0, row1, row2])
    nnz = len(indices)
    data_np = np.random.RandomState(7).permutation(nnz).astype(np.int64)

    rng = np.random.RandomState(11)
    rows = np.concatenate([np.zeros(64, dtype=np.int64),
                           np.ones(64, dtype=np.int64),
                           np.full(64, 2, dtype=np.int64)]).astype(np.int64)
    cols = np.concatenate([
        np.array([row0[0], row0[1], row0[99], row0[100], row0[-1]], dtype=np.int64),
        row0[rng.randint(0, 6000, size=59)],
        row1[rng.randint(0, 5000, size=56)],
        np.full(8, 19999, dtype=np.int64),
        row2[rng.randint(0, 6000, size=64)],
    ]).astype(np.int64)

    indptr_t, indices_t = to_dev(indptr, dtype), to_dev(indices, dtype)
    rows_t, cols_t = to_dev(rows, dtype), to_dev(cols, dtype)

    for has_data in (True, False):
        data_t = to_dev(data_np, dtype) if has_data else None
        want = ref_get_data(indptr, indices, rows, cols, data_np if has_data else None, -1)
        got = custom_ops_lib.csr_get_data(
            indptr_t, indices_t, rows_t, cols_t, data_t, -1)
        check(f"sorted/{tag}/data={has_data}", got, want)

        want_w = ref_weighted(indptr, indices, rows, cols, np.arange(nnz, dtype=np.float32),
                              data_np if has_data else None, -1.0)
        weights_t = to_dev(np.arange(nnz, dtype=np.float32), torch.float32)
        got_w = custom_ops_lib.csr_get_data_weighted(
            indptr_t, indices_t, rows_t, cols_t, weights_t, data_t, -1.0)
        check(f"sorted_weighted/{tag}/data={has_data}", got_w, want_w)

    # unsorted multi-tile row: only the linear-scan path is valid
    row1u = np.random.RandomState(2).randint(0, 20000, 5000)
    row1u[1] = row1u[0]
    indices_u = np.concatenate([row0, row1u, row2])
    cols_u = np.concatenate([
        row0[rng.randint(0, 6000, size=64)],
        row1u[rng.randint(0, 5000, size=56)],
        np.full(8, 19999, dtype=np.int64),
        row2[rng.randint(0, 6000, size=64)],
    ]).astype(np.int64)
    want = ref_get_data(indptr, indices_u, rows, cols_u, data_np, -1)
    got = custom_ops_lib.csr_get_data(
        indptr_t, to_dev(indices_u, dtype), rows_t, to_dev(cols_u, dtype),
        to_dev(data_np, dtype), -1)
    check(f"unsorted_multitile/{tag}", got, want)


def run_dtype(dtype):
    tag = str(dtype).split(".")[-1]
    indptr, indices = make_csr(64, 96, 900, seed=123)
    indptr_t = to_dev(indptr, dtype)
    indices_t = to_dev(indices, dtype)
    nnz = indices.shape[0]

    data_np = np.random.RandomState(7).permutation(nnz).astype(np.int64)
    weights_np = np.random.RandomState(9).rand(nnz).astype(np.float32) * 2 - 1

    rng = np.random.RandomState(11)
    rows = rng.randint(0, 64, size=500)
    cols = rng.randint(0, 96, size=500)
    # some guaranteed-missing pairs
    rows[:50] = rng.randint(0, 64, size=50)
    cols[:50] = 95

    for has_data in (True, False):
        data_t = to_dev(data_np, dtype) if has_data else None
        want = ref_get_data(indptr, indices, rows, cols, data_np if has_data else None, -1)
        got = custom_ops_lib.csr_get_data(
            indptr_t, indices_t, to_dev(rows, dtype), to_dev(cols, dtype),
            data_t, -1)
        check(f"get_data/{tag}/data={has_data}", got, want)

        want_w = ref_weighted(indptr, indices, rows, cols, weights_np,
                              data_np if has_data else None, -1.0)
        got_w = custom_ops_lib.csr_get_data_weighted(
            indptr_t, indices_t, to_dev(rows, dtype), to_dev(cols, dtype),
            to_dev(weights_np, torch.float32), data_t, -1.0)
        check(f"weighted/{tag}/data={has_data}", got_w, want_w)

    # broadcasting (sorted CSR)
    r1 = np.array([0])
    c1 = np.array([1, 2, 3, 4, 95])
    want = ref_get_data(indptr, indices, r1, c1, data_np, -1)
    got = custom_ops_lib.csr_get_data(
        indptr_t, indices_t, to_dev(r1, dtype), to_dev(c1, dtype),
        to_dev(data_np, dtype), -1)
    check(f"get_data/{tag}/broadcast_rows", got, want)

    want = ref_get_data(indptr, indices, rows[:100], np.array([7]), data_np, -1)
    got = custom_ops_lib.csr_get_data(
        indptr_t, indices_t, to_dev(rows[:100], dtype), to_dev(np.array([7]), dtype),
        to_dev(data_np, dtype), -1)
    check(f"get_data/{tag}/broadcast_cols", got, want)

    # unsorted rows + duplicated columns: first match in stored order
    iu, xu = make_csr(32, 48, 400, seed=321, sort_rows=False, dup_cols=True)
    ru = np.random.RandomState(5).randint(0, 32, size=300)
    cu = np.random.RandomState(6).randint(0, 48, size=300)
    want = ref_get_data(iu, xu, ru, cu, None, -1)
    got = custom_ops_lib.csr_get_data(
        to_dev(iu, dtype), to_dev(xu, dtype), to_dev(ru, dtype), to_dev(cu, dtype),
        None, -1)
    check(f"get_data/{tag}/unsorted_nodata", got, want)

    # out-of-range rows must yield filler (negative and >= num_rows)
    bad_rows = np.array([-1, 64, -5, 0, 63], dtype=np.int64)
    bad_cols = np.array([0, 5, 7, 1, 95], dtype=np.int64)
    want = ref_get_data(indptr, indices, bad_rows, bad_cols, data_np, -7)
    got = custom_ops_lib.csr_get_data(
        indptr_t, indices_t, to_dev(bad_rows, dtype), to_dev(bad_cols, dtype),
        to_dev(data_np, dtype), -7)
    check(f"get_data/{tag}/out_of_range", got, want)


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
    want = ref_get_data(indptr, indices, rows, cols, data_np, -1)
    got = custom_ops_lib.csr_get_data(
        to_dev(indptr, dtype), to_dev(indices, dtype), to_dev(rows, dtype),
        to_dev(cols, dtype), to_dev(data_np, dtype), -1)
    check("get_data/large_ids", got, want)

    # duplicate columns in a large-id sorted row
    indices[1] = indices[0]
    cols = np.array([indices[0], indices[0], indices[1]], dtype=np.int64)
    rows = np.zeros(3, dtype=np.int64)
    want = ref_get_data(indptr, indices, rows, cols, data_np, -1)
    got = custom_ops_lib.csr_get_data(
        to_dev(indptr, dtype), to_dev(indices, dtype), to_dev(rows, dtype),
        to_dev(cols, dtype), to_dev(data_np, dtype), -1)
    check("get_data/large_ids/dup", got, want)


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
