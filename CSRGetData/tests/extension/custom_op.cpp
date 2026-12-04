#include <torch/extension.h>
#include <torch/csrc/autograd/custom_function.h>

#include <algorithm>

#include "../common/pytorch_npu_helper.hpp"

using namespace at;

static at::Tensor csr_get_data_impl_npu(
    const at::Tensor& indptr, const at::Tensor& indices,
    const at::Tensor& rows, const at::Tensor& cols,
    const c10::optional<at::Tensor>& data, int64_t filler) {
  const int64_t n = std::max<int64_t>(rows.numel(), cols.numel());
  at::Tensor out = at::empty({n}, indices.options());
  EXEC_NPU_CMD(aclnnCSRGetData, indptr, indices, rows, cols, data, filler, out);
  return out;
}

static at::Tensor csr_get_data_weighted_impl_npu(
    const at::Tensor& indptr, const at::Tensor& indices,
    const at::Tensor& rows, const at::Tensor& cols,
    const at::Tensor& weights, const c10::optional<at::Tensor>& data,
    double filler) {
  const int64_t n = std::max<int64_t>(rows.numel(), cols.numel());
  at::Tensor out = at::empty({n}, weights.options());
  EXEC_NPU_CMD(aclnnCSRGetDataWeighted, indptr, indices, rows, cols, weights,
               data, filler, out);
  return out;
}

TORCH_LIBRARY(myops, m) {
  m.def("csr_get_data(Tensor indptr, Tensor indices, Tensor rows, Tensor cols, Tensor? data, int filler) -> Tensor");
  m.def("csr_get_data_weighted(Tensor indptr, Tensor indices, Tensor rows, Tensor cols, Tensor weights, Tensor? data, float filler) -> Tensor");
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
  m.impl("csr_get_data", &csr_get_data_impl_npu);
  m.impl("csr_get_data_weighted", &csr_get_data_weighted_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("csr_get_data", &csr_get_data_impl_npu, "DGL CSRGetData on NPU");
  m.def("csr_get_data_weighted", &csr_get_data_weighted_impl_npu,
        "DGL CSRGetData (weighted) on NPU");
}
