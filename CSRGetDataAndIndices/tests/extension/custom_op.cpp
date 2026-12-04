#include <torch/extension.h>
#include <torch/csrc/autograd/custom_function.h>

#include <vector>

#include "../common/pytorch_npu_helper.hpp"

using namespace at;

static std::vector<at::Tensor> csr_get_data_and_indices_impl_npu(
    const at::Tensor& indptr, const at::Tensor& indices,
    const at::Tensor& rows, const at::Tensor& cols,
    const c10::optional<at::Tensor>& data) {
  const int64_t nnz = indices.numel();
  const auto options = indices.options();
  at::Tensor out_rows = at::empty({nnz}, options);
  at::Tensor out_cols = at::empty({nnz}, options);
  at::Tensor out_data = at::empty({nnz}, options);
  at::Tensor out_count = at::empty({1}, options.dtype(at::kLong));
  EXEC_NPU_CMD(aclnnCSRGetDataAndIndices, indptr, indices, rows, cols, data,
               out_rows, out_cols, out_data, out_count);
  return {out_rows, out_cols, out_data, out_count};
}

TORCH_LIBRARY(myops, m) {
  m.def("csr_get_data_and_indices(Tensor indptr, Tensor indices, Tensor rows, Tensor cols, Tensor? data) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
  m.impl("csr_get_data_and_indices", &csr_get_data_and_indices_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("csr_get_data_and_indices", &csr_get_data_and_indices_impl_npu,
        "DGL CSRGetDataAndIndices on NPU");
}
