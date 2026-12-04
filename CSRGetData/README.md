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
在该行内线性查找；找到则输出 `data[eid]`（或 eid；Weighted 为 `weights[eid]`），
否则输出 `filler`。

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

## 实现说明（向量化版本）

- kernel 按输出元素切分到多个 AIV core，每核处理一段连续 pair；行内按 `kTile=512`
  元素分块（`op_kernel/csr_lookup_common.h`）：
  1. `DataCopyPad` 把 indices 块搬入 UB；
  2. `Compares(EQ)` 生成 1 bit/元素的打包掩码；int64 先用 `GatherMask` 内置
     pattern 1/2 拆成低/高 int32 分别比较再 `And`；
  3. 清零尾块无效位后，用 `GetSFFValue` 找第一个命中位置。
- 结果先写入 UB 暂存区，再 `DataCopyPad`（MTE3）批量写回 GM。标量 `SetValue` 写
  GM 会留在核内 DCache，直接写会导致回读不一致（实测非确定性丢结果），因此
  统一走 MTE3。
- `idType` 由 tiling 写入 TilingData，kernel 在 int32/int64 两个模板间运行时分派。
- `data` 缺失（`CSRHasData == false`）时返回存储位置作为隐式 eid，与 DGL CPU/CUDA
  实现一致；现有 dgl-ascend host 用 `indices` 顶替 `data`，本工程未沿用该处理。
- Weighted 仅支持 float32（Ascend 无 float64）；eid 越界时输出 `filler`。

## 测试

```bash
cd tests
bash run.sh     # 构建 op -> 安装到 tests/vendor -> 编译 torch 扩展 -> 跑 NPU 用例
```

覆盖 int32/int64、data 可选、weighted、rows/cols 广播、乱序 indices、行内重复列。

