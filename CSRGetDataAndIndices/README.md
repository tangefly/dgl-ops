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

行是否有序由 kernel 在运行时自动检测，调用方无需额外传参。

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

## 实现说明（P1 流水化 + P2 sorted 快路径）

单 kernel 两阶段打包，保证输出顺序与 DGL CPU 实现一致：

1. 每个 core 统计自己那段输入 pair 的命中数，写入 workspace（每核独占 128B
   cache line），`DataCacheCleanAndInvalid(SINGLE_CACHE_LINE/CACHELINE_OUT)`
   刷出后执行跨核 `SyncAll`；
2. 各 core 读取并前缀求和得到输出偏移；0 号 core 写 `out_count`；
3. 重新遍历本段 pair 并写出命中三元组。

遍历方式（两阶段一致）：

- **元数据批量化**：每 1024 个 pair 把 `rows`/`cols` 搬入 UB；连续相同 row 的
  pair 归为一个 run，每个 run 只读一次 `indptr`、行段只搬一次。
- **小度行（deg ≤ kTile）**：行段常驻 UB，每个 query 一次 `Compares(EQ)` 生成
  打包掩码；计数阶段对掩码做位计数，写出阶段按位枚举命中位置。尾部无效位按
  位置过滤，不再逐字节标量清零。
- **大度行**：kernel 自动检测该行是否按列升序（检测结果随行缓存，只对足够长的
  run 触发）。有序时用 `lower_bound + upper_bound` 得到 `[lo, hi)`，命中数直接为
  `hi - lo`；写出阶段做**区间批量拷贝**：`out_rows/out_cols` 用 `Duplicate`
  生成常量，`out_data` 用一次 `DataCopyPad` 从 `dataGm[lo]` 搬入（无 `data` 时用
  `CreateVecIndex` 生成隐式 eid），不再逐条标量 Append。无序时按 kTile 分块
  线性扫描 + 位枚举。

工程要点（上板验证过的坑）：

- workspace 必须加 `PlatformAscendC::GetLibApiWorkSpaceSize()` 的系统预留，
  否则跨核 `SyncAll` 访问系统区会报 "invalid GM address"；
- `SetBlockDim > 1` 时需 `context->SetScheduleMode(1)` 让所有核同时驻留；
- 标量写 GM 的结果会留在 DCache，核间/回读不可见，统计量和输出都需 dcci 或
  改走 MTE3 批量写回。

`idType` 由 tiling 写入 TilingData，kernel 在 int32/int64 两个模板间运行时分派。
写出位置超过 `nnz` 时截断（DGL 文档约定重复输入 pair 为 undefined）。

### 实测（910B4，40 AIV，1.5 GHz；`tests/bench_ops.py`）

| 场景 | 规模 | 优化前 | 现在 |
| --- | --- | --- | --- |
| 全边表（行序） | 1.06M queries | 28.1 ms | 8.8 ms（3.2×） |
| 全边表（乱序） | 1.06M queries | 32.7 ms | 27.6 ms（1.2×） |
| 随机 pair | 1.06M queries | 31.5 ms | 22.1 ms（1.4×） |
| hub 行（64×32768 度，512 query/行） | 32K queries | 17.7 ms（线性路径） | **2.3 ms（自动检测路径，7.8×）** |

剩余瓶颈同样是单 query、不同 row 的随机访问（每 query 一次行段搬运 + 等待）。

## 测试

```bash
cd tests
bash run.sh     # 构建 op -> 安装到 tests/vendor -> 编译 torch 扩展 -> 跑 NPU 用例
```

覆盖 int32/int64、data 可选、行内重复列（多重边）、乱序 indices、rows/cols
广播、超过一块的长行（multi-tile）。
