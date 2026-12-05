import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx938")

setup(
    name="hcu_w4a8_ext",
    version="0.1.0",
    description="Custom gfx938 zero-spill HIP kernels for GLM-5.3 INT4 W4A8 PD serving",
    ext_modules=[
        CUDAExtension(
            name="hcu_w4a8_ext",
            sources=["csrc/hcu_w4a8_ext.cu"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3", "-std=c++17", "--offload-arch=gfx938"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
