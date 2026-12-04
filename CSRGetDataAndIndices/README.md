# CSRGetDataAndIndices 算子工程

参考 `dgl-ascend` 的 `CSRGetDataAndIndices` 接口（`include/dgl/aten/csr.h`、
`src/array/cpu/spmat_op_impl_csr.cc`、`src/array/cuda/spmat_op_impl_csr.cu`）实现的
msopgen 注册算子工程。

对应 DGL 接口：

```text
std::vector<runtime::NDArray> CSRGetDataAndIndices(CSRMatrix, rows, cols)
```

返回 `{rows, cols, data}`：按输入 pair 顺序、pair 内按存储顺序，返回所有命中的
`(row, col, data)` 三元组。

## 输入输出

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `indptr` | required, int32/int64 | CSR 行偏移，长度 `num_rows + 1` |
| `indices` | required, int32/int64 | 列索引，长度 `nnz` |
| `rows` | required, int32/int64 | 查询行 |
| `cols` | required, int32/int64 | 查询列 |
| `data` | optional, int32/int64 | 每条存储项的 eid；缺失时用存储位置 |
| `out_rows` | 输出, 同 ids | 命中行，容量 `nnz` |
| `out_cols` | 输出, 同 ids | 命中列，容量 `nnz` |
| `out_data` | 输出, 同 ids | 命中 eid/data，容量 `nnz` |
| `out_count` | 输出, int64 | 有效元素个数（标量） |

与 DGL 接口的差异：注册算子的输出 shape 必须静态可推导，因此三个结果张量按
DGL 文档的"输入 pair 不重复"约定分配容量 `nnz`（无重复 pair 时总命中数不会超过
`nnz`），实际结果通过 `out_count` 给出，调用方取 `[0:out_count]` 即为 DGL 返回值。

广播规则与 DGL 一致：`row_len == col_len` 或其中一方为 1。

## 目录结构

```
CSRGetDataAndIndices/
├── CMakeLists.txt / CMakePresets.json / build.sh
├── op_host/
│   └── csr_get_data_and_indices.cpp   # OpDef + InferShape/InferDataType + Tiling
└── op_kernel/
    ├── csr_get_data_and_indices_tiling.h
    └── csr_get_data_and_indices.cpp   # AscendC kernel
```

## 构建

```bash
source /home/ma-user/work/env.sh
cd /home/ma-user/work/dpg-ops/CSRGetDataAndIndices
bash build.sh                        # 产物：build_out/custom_opp_hce_aarch64.run
```

安装后通过 `aclnnCSRGetDataAndIndices` 调用，头文件见
`<install>/vendors/customize/op_api/include/aclnn_csr_get_data_and_indices.h`。

## 实现说明

单 kernel 两阶段打包，保证输出顺序与 DGL CPU 实现一致：

1. 每个 core 统计自己那段输入 pair 的命中数，写入 workspace（每核独占 128B
   cache line），`DataCacheCleanAndInvalid` 刷出后执行跨核 `SyncAll`；
2. 各 core 读取并前缀求和得到输出偏移；
3. 重新扫描本段 pair，把命中三元组写入输出缓冲区；0 号 core 写 `out_count`。

`idType` 由 tiling 写入 TilingData，kernel 在 int32/int64 两个模板间运行时分派。
写出位置超过 `nnz` 时截断（DGL 文档约定重复输入 pair 为 undefined）。
