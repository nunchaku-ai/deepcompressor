# -*- coding: utf-8 -*-
"""Deepcompressor Extension."""

import os
import sys

from torch.utils.cpp_extension import load

__all__ = ["_C"]

dirpath = os.path.dirname(__file__)

# The flag lists below are GCC syntax. MSVC ignores them with D9002 warnings, which would be
# harmless on its own, but CUDA >= 13 ships CCCL and CCCL refuses MSVC's traditional
# preprocessor outright, so the build stops before it starts:
#
#   cccl/cuda/std/__cccl/preprocessor.h(23): fatal error C1189: #error: MSVC/cl.exe with
#   traditional preprocessor is used ... Please switch to the standard conforming preprocessor
#   by passing `/Zc:preprocessor` to cl.exe.
#
# The flag has to reach cl.exe twice: directly for pybind.cpp, and through nvcc for quantize.cu,
# which is what -Xcompiler is for. The MSVC equivalents of the GCC flags are substituted at the
# same time -- `-fopenmp` in particular is not merely ignored noise, since silently dropping it
# builds the C++ side without OpenMP.
_MSVC = sys.platform == "win32"

_C = load(
    name="deepcompressor_C",
    sources=[f"{dirpath}/pybind.cpp", f"{dirpath}/quantize/quantize.cu"],
    extra_cflags=(
        ["/O2", "/std:c++20", "/Zc:preprocessor", "/openmp"]
        if _MSVC
        else ["-g", "-O3", "-fopenmp", "-lgomp", "-std=c++20"]
    ),
    extra_cuda_cflags=[
        *(["-Xcompiler", "/Zc:preprocessor"] if _MSVC else []),
        "-O3",
        "-std=c++20",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
        "-U__CUDA_NO_HALF2_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_OPERATORS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT162_OPERATORS__",
        "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "--use_fast_math",
        "--ptxas-options=--allow-expensive-optimizations=true",
        "--threads=8",
    ],
)
