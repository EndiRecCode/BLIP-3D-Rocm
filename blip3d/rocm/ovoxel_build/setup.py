"""Install only the isolated O-Voxel extraction hash dependency."""
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, IS_HIP_EXTENSION

if not IS_HIP_EXTENSION:
    raise RuntimeError("The isolated BLIP-3D O-Voxel extension must be built with ROCm PyTorch and hipcc")

setup(
    name="blip3d-ovoxel-hip",
    version="0.1.0",
    packages=["blip3d_ovoxel_hip", "blip3d_ovoxel_hip.convert"],
    package_data={"blip3d_ovoxel_hip": ["build-receipt.json"]},
    license_files=["LICENSE"],
    ext_modules=[CUDAExtension(
        name="blip3d_ovoxel_hip._C",
        sources=["src/hash/hash.cu", "bindings.cu"],
        extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "--offload-arch=gfx942"]},
    )],
    cmdclass={"build_ext": BuildExtension},
)
