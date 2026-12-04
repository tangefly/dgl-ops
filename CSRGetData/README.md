# CSRGetData 算子工程

参考 `dgl-ascend` 的 `CSRGetData` 接口（`include/dgl/aten/csr.h`、`src/array/cpu/csr_get_data.cc`、
`src/array/ascend/csr_get_data.cc` / `csr_get_data_kernel.cpp`）实现的 msopgen 注册算子工程。

本工程包含两个 op，对应 DGL 接口的两个重载：

| op | 对应 DGL 接口 | 输出 |
| --- | --- | --- |
| `CSRGetData` | `CSRGetData(csr, rows, cols)` | `out`，dtype 与 ids 一致 |
| `CSRGetDataWeighted` | `CSRGetData(csr, rows, cols, weights, filler)` | `out`，float32 |

## 输入输出

公共输入（均为 1-D，ids 全为 int32 或全为 int64）：

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `indptr` | required | CSR 行偏移，长度 `num_rows + 1` |
| `indices` | required | 列索引，长度 `nnz` |
| `rows` | required | 查询行，长度 `row_len` |
| `cols` | required | 查询列，长度 `col_len` |
| `data` | optional | 每条存储项的 eid；缺失时用存储位置 `j` 作为 eid |
| `weights` | required（仅 Weighted） | float32，长度 `nnz` |

属性：`filler`（CSRGetData 为 int，默认 -1；Weighted 为 float，默认 -1.0）。

广播规则与 DGL 一致：`row_len == col_len` 或其中一方为 1。输出长度
`out_len = max(row_len, col_len)`，第 i 个元素按 `rows[i]`/`cols[i]`（广播时取 0 号）
在该行内查找；找到则输出 `data[eid]`（或 eid；Weighted 为 `weights[eid]`），
否则输出 `filler`。

行是否有序由 kernel 在运行时自动检测（见下），调用方无需额外传参。

## 目录结构

```
CSRGetData/
├── CMakeLists.txt / CMakePresets.json / build.sh   # msopgen 工程构建
├── op_host/
│   ├── csr_get_data.cpp              # OpDef + InferShape/InferDataType + Tiling
│   └── csr_get_data_weighted.cpp
└── op_kernel/
    ├── csr_get_data_tiling.h         # host/kernel 共享 TilingData
    ├── csr_get_data.cpp              # AscendC kernel（int32/int64 运行时分派）
    ├── csr_get_data_weighted_tiling.h
    └── csr_get_data_weighted.cpp
```

## 构建

```bash
source /home/ma-user/work/env.sh   # CANN 9.2.2
cd /home/ma-user/work/dpg-ops/CSRGetData
bash build.sh                      # 产物：build_out/custom_opp_hce_aarch64.run
```

安装并使用 aclnn 接口：

```bash
./build_out/custom_opp_hce_aarch64.run --quiet --install-path=/tmp/csr_vendor
source /tmp/csr_vendor/vendors/customize/bin/set_env.bash
# aclnnCSRGetData / aclnnCSRGetDataWeighted，头文件见
# /tmp/csr_vendor/vendors/customize/op_api/include/aclnn_csr_get_data.h
```

## 实现说明（P1 流水化 + P2 sorted 快路径）

kernel 按输出元素切分到多个 AIV core，每核处理一段连续 pair：

1. **元数据批量化**：每 1024 个 pair 用 `DataCopyPad` 把 `rows`/`cols` 搬入 UB，
   pair 控制流只做 UB 标量读；把连续相同 row 的 pair 归为一个 **run**，每个 run
   只读一次 `indptr`、行段只搬一次。
2. **小度行（deg ≤ kTile，int32 4096 / int64 2048 元素）**：行段常驻 UB，
   每个 query 一次 `Compares(EQ)` 生成打包掩码，`GetSFFValue` 取首个命中。
   尾部无效位用位置掩码过滤（不再逐字节标量清零）。int64 用 `GatherMask`
   拆低/高 32 位比较后 `And`。
3. **大度行**：kernel 先自动检测该行是否按列升序（int32 用向量化相邻差分，
   int64 用 UB 标量比较；行段超出 UB 缓存时按 tile 流式检测），检测结果随行缓存。
   有序时走 `lower_bound` 二分（每 query O(log deg) 次探测；同一 run 内多个
   query 共享 UB 驻留行段，行段超缓存时直接在 GM 上二分），无序时按 kTile
   分块线性扫描。检测只对足够长的 run 触发（int32 ≥ 2 个 query、int64 ≥ 64 个），
   避免短 run 上白付检测成本；行段超 UB 缓存时按 tile 流式检测并做单行 memo。
5. **结果写出**：先写 UB 暂存区，再 `DataCopyPad`（MTE3）批量回写 GM。
   标量 `SetValue` 写 GM 会留在核内 DCache，直接写会导致回读不一致，因此统一走 MTE3。
6. `data` 缺失（`CSRHasData == false`）时返回存储位置作为隐式 eid，与 DGL
   CPU/CUDA 实现一致。Weighted 仅支持 float32（Ascend 无 float64）；eid 越界时
   输出 `filler`。`idType` 由 tiling 写入，kernel 在 int32/int64 模板间运行时分派。

### 实测（910B4，40 AIV，1.5 GHz；`tests/bench_ops.py`）

| 场景 | 规模 | 优化前 | 现在 |
| --- | --- | --- | --- |
| 全边表（行序） | 1.06M queries | 13.2 ms | 3.9 ms（3.4×） |
| 全边表（乱序） | 1.06M queries | 17.7 ms | 13.5 ms（1.3×） |
| 随机 pair | 1.06M queries | 15.9 ms | 11.6 ms（1.4×） |
| hub 行（64×1024 queries） | 65K queries | 0.90 ms | 0.27 ms（3.4×） |
| 全边表（行序） | 2.0M queries | 42.9 ms | 17.2 ms（2.5×） |
| 32K 行 × 32768 度 hub 扫描（有序） | 32K queries, 1.07G 次扫描 | 15.4 ms | **0.77 ms（20×）** |
| 同上但行内无序（线性路径对照） | — | — | 8.2 ms |

剩余瓶颈是「单 query、不同 row」的随机访问：每个 query 仍需一次行段 MTE2 搬运
与等待，延迟无法重叠。下一步可对连续的单 query run 做 2~4 槽批量预取，或把
`indptr` 元数据也纳入流水。`sorted=0` 的大度扫描仍未利用二分，属预期。

## 测试

```bash
cd tests
bash run.sh     # 构建 op -> 安装到 tests/vendor -> 编译 torch 扩展 -> 跑 NPU 用例
```

覆盖 int32/int64、data 可选、weighted、rows/cols 广播、乱序 indices、行内重复列。

