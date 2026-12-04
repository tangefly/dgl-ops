"""Correctness tests for the CSRGetData / CSRGetDataWeighted Ascend ops.

The reference follows DGL's CPU implementation (src/array/cpu/csr_get_data.cc):
scan the row segment in stored order and take the first column match.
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
                    if 0 <= eid < len(weights):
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
            indptr_t, indices_t, to_dev(rows, dtype), to_dev(cols, dtype), data_t, -1)
        check(f"get_data/{tag}/data={has_data}", got, want)

        want_w = ref_weighted(indptr, indices, rows, cols, weights_np,
                              data_np if has_data else None, -1.0)
        got_w = custom_ops_lib.csr_get_data_weighted(
            indptr_t, indices_t, to_dev(rows, dtype), to_dev(cols, dtype),
            to_dev(weights_np, torch.float32), data_t, -1.0)
        check(f"weighted/{tag}/data={has_data}", got_w, want_w)

    # broadcasting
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


def main():
    print(f"npu available: {torch.npu.is_available()}")
    run_dtype(torch.int32)
    run_dtype(torch.int64)
    print(f"\nResult: {'FAILED=' + str(FAILED) if FAILED else 'ALL PASS'}")
    raise SystemExit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
