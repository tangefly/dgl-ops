"""Micro-benchmark for CSRGetData / CSRGetDataWeighted on the NPU.

Generates a power-law CSR (sorted rows) and measures three query patterns:
  - edges:      the graph's own edge list in row-major order (q_r == deg(r))
  - shuffled:   the same edge pairs in random order
  - random:     uniformly random (row, col) pairs (mostly misses)
  - hub:        many queries on the few highest-degree rows
"""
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
    # fix total to nnz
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
    num_cols = num_rows
    for r in range(num_rows):
        s, e = indptr[r], indptr[r + 1]
        indices[s:e] = np.sort(rng.randint(0, num_cols, size=e - s))
    return indptr, indices, deg, num_cols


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
    print(f"graph: rows={num_rows} nnz={nnz}")
    indptr, indices, deg, num_cols = make_powerlaw_csr(num_rows, nnz)
    nnz = len(indices)
    print(f"actual nnz={nnz}, avg_deg={nnz/num_rows:.1f}, "
          f"max_deg={deg.max()}, top10_deg_sum={np.sort(deg)[-10:].sum()}")
    dt = torch.int32
    indptr_t = to_dev(indptr, dt)
    indices_t = to_dev(indices, dt)
    data_np = np.random.RandomState(7).permutation(nnz).astype(np.int32)
    data_t = to_dev(data_np, dt)
    weights_t = to_dev(np.random.RandomState(9).rand(nnz).astype(np.float32), torch.float32)

    # Query sets ------------------------------------------------------------
    rows_edge = np.repeat(np.arange(num_rows, dtype=np.int64), deg)
    cols_edge = indices.copy()
    perm = np.random.RandomState(3).permutation(nnz)
    cases = {
        "edges(row-major)": (rows_edge, cols_edge),
        "edges(shuffled)": (rows_edge[perm], cols_edge[perm]),
        "random-pairs": (np.random.RandomState(5).randint(0, num_rows, nnz),
                         np.random.RandomState(6).randint(0, num_cols, nnz)),
    }
    top = np.argsort(deg)[-64:]
    hub_rows = np.repeat(top, 1024)
    hub_cols = np.concatenate([np.sort(np.random.RandomState(int(r) % 1000).randint(
        0, num_cols, size=1024)) for r in top])
    cases["hub(64rows x 1024)"] = (hub_rows, hub_cols)

    print(f"\n{'case':22s} {'outLen':>9s} {'get_data ms':>12s} {'weighted ms':>12s}")
    for name, (r, c) in cases.items():
        r_t = to_dev(r, dt)
        c_t = to_dev(c, dt)
        ms = bench(lambda: custom_ops_lib.csr_get_data(indptr_t, indices_t, r_t, c_t, data_t, -1))
        msw = bench(lambda: custom_ops_lib.csr_get_data_weighted(
            indptr_t, indices_t, r_t, c_t, weights_t, data_t, -1.0))
        print(f"{name:22s} {len(r):9d} {ms:12.3f} {msw:12.3f}")


if __name__ == "__main__":
    main()
