# Raster probe for gfx942 (experimental)

Run this **before** trying to connect a native rasterizer to PBR export.
It tests the locally installed `nvdiffrast.torch`; it does not install a wheel,
download models, or select a backend in BLIP. The
[Lamothe wave64 candidate](https://github.com/Lamothe/nvdiffrast_rocm/commit/b1492bb4de2aff995918fa970f4e1cb8538dcf32)
is source to evaluate, not a build validated here on MI300X. Do not assume a
working Radeon wave32 build works on Instinct.

In the ROCm PyTorch environment with the candidate already installed, run:

```bash
python tools/rocm_nvdiffrast_probe.py
```

A successful run reports one JSON line with the actual GPU, HIP and Torch
versions, coverage counts, and numerical errors. Keep that line with the
candidate's source revision; local installs often have no recorded commit.
Exit 0 means the 66-triangle forward rasterization and interpolation test
passed against a CPU FP64 reference, not that BLIP meshes, PBR baking,
backward passes, or CUDA parity have been tested. Exit 1 indicates an
operation/comparison failure; exit 2 means prerequisites are missing or the
device is not gfx942. A native driver crash is not a pass.
