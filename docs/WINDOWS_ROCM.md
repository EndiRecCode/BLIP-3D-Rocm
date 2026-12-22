# Inference on Windows + AMD ROCm

BLIP-3D inference runs on Windows with an AMD GPU through PyTorch-ROCm, without the CUDA-only extensions
(flash-attn, FlexGEMM, cumesh, nvdiffrast, the compiled `o_voxel`). Training still needs the Linux + CUDA setup.
Tested on the Radeon 8060S integrated GPU (Ryzen AI Max+ 395 "Strix Halo", gfx1151), Windows 11, ROCm 7.2.1.

## Install

```bat
git clone https://github.com/SalesforceAIResearch/BLIP-3D.git && cd BLIP-3D
bash tools/setup_third_party.sh
python -m venv .venv && .venv\Scripts\activate
set B=https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1
pip install %B%/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl %B%/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl ^
    %B%/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl %B%/rocm-7.2.1.tar.gz ^
    "%B%/torch-2.9.1%%2Brocm7.2.1-cp312-cp312-win_amd64.whl" "%B%/torchvision-0.24.1%%2Brocm7.2.1-cp312-cp312-win_amd64.whl"
pip install -r requirements-windows-rocm.txt
pip install --no-deps -e .
```

Then fill in `configs/paths.yaml` and download the weights as in the main README. Run with `tools/infer.py` as usual.

## What changes

`blip3d.utils.backend.setup()` switches to `blip3d/portable` when `flex_gemm` is not installed (or
`BLIP3D_PORTABLE=1`): PyTorch SDPA attention (a new `sdpa` sparse-attention backend in the TRELLIS.2 patch), unfused
modulation, `TORCHDYNAMO_DISABLE=1`, and plain-PyTorch stand-ins for the sparse convolution, sparse grid sampling and
`o_voxel` voxel hashmap. `tests/test_portable.py` checks them against dense PyTorch references.

Outputs differ from the CUDA path in three ways:

- **Mesh post-processing**: cumesh's `fill_holes` is skipped (logged as a warning), for `shape.obj` and `full.glb`.
- **GLB export** (`blip3d/portable/glb.py`): decimation with fast-simplification and UV unwrap with xatlas (no chart
  refinement), then the PBR volume is sampled per texel. There is no dual-contouring remesh or BVH re-projection.
- **Random numbers**: the HIP generator draws different noise from CUDA for the same seed.

### Optional small-hole repair

After inference, run the CPU tool on the exported geometry:

```sh
python tools/repair_shape.py out/shape.obj --out out/repair --repair --resolution 512
```

Use the generation resolution (512 or 1024) and a new output directory. Without
`--repair` the tool only writes topology statistics. With it, eligible small
openings are capped in a separate `shape.repaired.obj`; the original OBJ and
GLBs remain unchanged. The report lists boundary edges before and after repair.
Use the original OBJ for Shape-GT. This is not equivalent to CuMesh, does not
guarantee watertightness, and does not repair textured output.

## Results (Radeon 8060S, 512³ `--separate ss_ema shape_ema tex_ema`, seed 0)

Shape-GT v3 geometry on the first 20 cases of `blip3d-test200`, generated with `tools/bench.py` and scored with
`benchmark/scripts/score_shape_gt_v3.py` (mean, bootstrap 95% CI):

| | CD↓ | F@0.01↑ | F@0.05↑ | NC↑ | HD95↓ |
|---|---|---|---|---|---|
| This port (n = 20) | .0282 [.021, .037] | .603 [.519, .690] | .952 [.909, .983] | .715 [.666, .763] | .0426 [.030, .057] |
| Paper `sepC` (n = 200) | .0248 | .654 | .960 | .746 | .0395 |

The paper's means fall inside every interval. Median time per case is 225 s (generation and export, models
already loaded); a single `tools/infer.py` run including model loading takes about 6 minutes.

`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` (set by default) lets SDPA use AMD's AOTriton kernels on consumer GPUs;
without it, attention falls back to the much slower and more memory-hungry math kernel.
