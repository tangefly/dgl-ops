"""Micro-benchmark for CSRGetDataAndIndices on the NPU (power-law CSR)."""
import sys
import time

import numpy as np
import torch
import torch_npu  # noqa: F401
import custom_ops_lib

DEV = torch.device("npu:0")


def make_powerlaw_csr(num_rows, nnz, seed=0, zipf_s=1.3, max_deg=50000):
    rng = np.random.RandomState(seed)
    deg = rng.zipf(zipf_s, size=num_rows).astype(np.float64)
    deg = np.minimum(deg, max_deg)
    deg = np.maximum(1, np.floor(deg * nnz / deg.sum())).astype(np.int64)
    diff = nnz - int(deg.sum())
    if diff > 0:
        deg[rng.randint(0, num_rows, size=diff)] += 1
    elif diff < 0:
        idx = rng.permutation(num_rows)[: -diff]
        deg[idx] = np.maximum(1, deg[idx] - 1)
    indptr = np.zeros(num_rows + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(deg)
    nnz = int(indptr[-1])
    indices = np.empty(nnz, dtype=np.int64)
    for r in range(num_rows):
        s, e = indptr[r], indptr[r + 1]
        indices[s:e] = np.sort(rng.randint(0, num_rows, size=e - s))
    return indptr, indices, deg


def to_dev(a, dtype):
    return torch.from_numpy(np.asarray(a)).to(dtype).to(DEV)


def bench(fn, iters=3, warmup=1):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def main():
    num_rows = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    nnz = int(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000
    indptr, indices, deg = make_powerlaw_csr(num_rows, nnz)
    nnz = len(indices)
    print(f"graph rows={num_rows} nnz={nnz} avg_deg={nnz/num_rows:.1f} max_deg={deg.max()}")
    dt = torch.int32
    indptr_t, indices_t = to_dev(indptr, dt), to_dev(indices, dt)
    data_np = np.random.RandomState(7).permutation(nnz).astype(np.int32)
    data_t = to_dev(data_np, dt)

    rows_edge = np.repeat(np.arange(num_rows, dtype=np.int64), deg)
    cols_edge = indices.copy()
    perm = np.random.RandomState(3).permutation(nnz)
    cases = {
        "edges(row-major)": (rows_edge, cols_edge),
        "edges(shuffled)": (rows_edge[perm], cols_edge[perm]),
        "random-pairs": (np.random.RandomState(5).randint(0, num_rows, nnz),
                         np.random.RandomState(6).randint(0, num_rows, nnz)),
    }
    print(f"\n{'case':22s} {'outLen':>9s} {'ms':>10s} {'hits':>9s}")
    for name, (r, c) in cases.items():
        r_t, c_t = to_dev(r, dt), to_dev(c, dt)
        out = custom_ops_lib.csr_get_data_and_indices(indptr_t, indices_t, r_t, c_t, data_t)
        hits = int(out[3].cpu().item())
        ms = bench(lambda: custom_ops_lib.csr_get_data_and_indices(
            indptr_t, indices_t, r_t, c_t, data_t))
        print(f"{name:22s} {len(r):9d} {ms:10.3f} {hits:9d}")


if __name__ == "__main__":
    main()
