# Experimental FlashAttention-2 CK probe (MI300X)

This is a standalone dependency probe. It does **not** make BLIP-3D use FlashAttention. The portable inference path remains SDPA, and this does not change CUDA or the encoder. It uses no model weights.

## Build before the timed session

Use the project's isolated Linux ROCm Python environment, matched ROCm SDK with `hipcc` (point `ROCM_HOME` at it if needed), Git, and enough build time/disk. PyTorch must already be the ROCm build; do not let pip replace it. The source build can be much longer than a short probe. It uses upstream's pinned Composable Kernel submodule. The commit below's [setup code](https://github.com/Dao-AILab/flash-attention/blob/22c0358f4ba7999a15dbe27989ce163e5edb5693/setup.py#L312-L418) compiles CK Tile, including the dense and varlen forward kernels.

```bash
python -m pip install setuptools wheel packaging psutil ninja einops
BUILD_TARGET=rocm GPU_ARCHS=gfx942 PYTORCH_ROCM_ARCH=gfx942 \
FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTENTION_SKIP_CUDA_BUILD=FALSE \
FLASH_ATTENTION_TRITON_AMD_ENABLE=FALSE FLASH_ATTENTION_FORCE_CXX11_ABI=FALSE MAX_JOBS=4 \
python -m pip install --no-build-isolation --no-deps --force-reinstall --no-cache-dir \
  'flash-attn @ git+https://github.com/Dao-AILab/flash-attention.git@22c0358f4ba7999a15dbe27989ce163e5edb5693'
```

Install inside the intended Python environment, not globally. A source build completed on one PyTorch/ROCm combination is not proof of compatibility after changing that environment.

## Probe on the assigned GPU

```bash
FLASH_ATTENTION_TRITON_AMD_ENABLE=FALSE \
python tools/rocm_flash_attn_probe.py --report fa2-ck-mi300x.json
```

The check requires genuine HIP on `gfx942`, the exact source provenance installed above, and the compiled extension (upstream calls its HIP module `flash_attn_2_cuda`). It calls dense and ragged QKV-packed, KV-packed and separate Q/K/V operations on real GPU tensors in FP16 and BF16, using 12 heads of width 128, the released flow layout. It synchronizes and compares finite results against explicit FP32 math SDPA on identical inputs. It records per-case numerical error and fails on a missing dependency or mismatched output instead of falling back. Ragged cases use cumulative GPU int32 offsets and unequal query/key lengths per asset.

Keep the JSON on success or failure. A pass would prove these particular kernels executed correctly on that MI300X, not full inference, speedup, masked/causal attention, or 1024³ generation. CPU cannot pass; the probe does not alter settings or install anything. Do not select CK in the real model until the integration separately verifies the TRELLIS dispatch/masks against SDPA.
