"""Optional ahead of time build: pip install -e . --no-build-isolation

Without this step the kernels are compiled the first time manuinfer.ops is used.
"""

from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

SOURCES = ["ops.cpp", "layernorm.cu", "elementwise.cu", "flash_attn.cu", "paged_attn.cu", "sgemm.cu", "gemv.cu",
           "llama_ops.cu", "paged_prefill.cu"]

setup(
    name="manuinfer",
    version="0.1.0",
    packages=find_packages(include=["manuinfer"]),
    ext_modules=[
        CUDAExtension(
            name="manuinfer._C",
            sources=[f"csrc/{s}" for s in SOURCES],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "-lineinfo"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.10",
)
