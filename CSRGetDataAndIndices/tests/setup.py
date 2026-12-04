import os

import torch  # noqa: F401  (must be imported before torch_npu)
import torch_npu
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension
from torch_npu.utils.cpp_extension import NpuExtension

PYTORCH_NPU_INSTALL_PATH = os.path.dirname(os.path.abspath(torch_npu.__file__))

ext = NpuExtension(
    name="custom_ops_lib",
    sources=["./extension/custom_op.cpp"],
    extra_compile_args=[
        "-I" + os.path.join(PYTORCH_NPU_INSTALL_PATH, "include/third_party/acl/inc"),
    ],
)

setup(
    name="custom_ops_dgl_csr_indices",
    version="1.0",
    ext_modules=[ext],
    cmdclass={"build_ext": BuildExtension},
)
