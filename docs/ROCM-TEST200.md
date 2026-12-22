# BLIP-3D on MI300X: test200 geometry results

**200 of 200 official cases were scored and validated. No cases were excluded.**
This is the 512³ single-image BLIP-3D **sepC** run on an AMD Instinct MI300X
(`gfx942`), using the portable ROCm path and PyTorch SDPA.

| Shape-GT v3 metric | Mean | 95% case-bootstrap interval |
| --- | ---: | ---: |
| Chamfer-L1 ↓ | 0.024921 | [0.022938, 0.027011] |
| F-score @ 0.01 ↑ | 0.651541 | [0.626172, 0.676681] |
| F-score @ 0.02 ↑ | 0.831227 | [0.811438, 0.850637] |
| F-score @ 0.05 ↑ | 0.960789 | [0.951689, 0.969041] |
| F-score @ 0.10 ↑ | 0.992095 | [0.989084, 0.994677] |
| Normal consistency ↑ | 0.755037 | [0.739823, 0.770015] |
| HD95 ↓ | 0.039567 | [0.035912, 0.043496] |

[Per-case CSV](benchmarks/test200-mi300x/per-case.csv) in official manifest order.
Each case has equal weight. Intervals use 10,000 case resamples and the scorer's
percentile method and seed schedule: `20260818 + metric index`, with all 15
metric names sorted alphabetically. The intervals describe variation across
cases, not variation across GPU runs. Distances and F-score thresholds use the
reference units after scale alignment.

For context, [BLIP-3D paper Table 7(a)](https://arxiv.org/html/2612.04855#S5.SS1)
reports Chamfer-L1 0.0248, F@0.01 0.654, F@0.05 0.960, normal consistency 0.746
and HD95 0.0395 (200 cases, seed 0). These are published aggregate values, not
outputs from a matched CUDA control run.

## Run and scoring protocol

- **Code:** BLIP-3D ROCm `47bee8cb2bdd09ffa04c8f881a085dd4f3093dc2`;
  TRELLIS.2 `5565d240c4a494caaf9ece7a554542b76ffa36d3`.
- **Runtime:** Provider ROCm PyTorch on an AMD Instinct MI300X. The final
  50-case shard logged PyTorch `2.14.0+rocm10.1.0` and HIP `7.16.26385`;
  the retained score archives do not independently record the runtime for
  every shard.
- **Timing:** Median recorded wall time per case was **20.4 s** for input
  handling, inference and export in `bench.py`. This excludes CPU scoring,
  setup and downloads, and is not end-to-end session time.
- **Inputs and weights:** `weikaih/BLIP-3D-data` at
  `8a74e0bc2e01a46dfe152b15b4fc446973cc084a`, official test200 input
  renders; `weikaih/BLIP-3D` at `c91f200ef4623486a25b8c7d0863e6f6802bb234`.
  Generation used `tools/bench.py --mode image --separate ss_ema shape_ema tex_ema --model-name sepC --seed 0`
  with the pinned default sampler preset.
- **Geometry:** The scorer used the decoder-native, Z-up `shape.obj` before
  export remeshing, against `gt_shape.obj` (the decoded reference latent,
  not the original source mesh). The CPU run used Open3D CPU 0.19.0 and
  [Shape-GT v3](../benchmark/README.md#metrics) with
  [the exact sepC config](benchmarks/test200-mi300x/shape_gt_v3.json):
  100,000 surface samples per mesh, 24 vertical yaw starts at 15° increments,
  and rigid point-to-point ICP after centering and isotropic scaling. The
  yaw search does not test tilt or reflections.
- **Verification:** Eight retained result shards contained 200 distinct
  official IDs with passing per-case validation. All 15 metrics were finite
  for every case and the scorer configuration was identical across shards.
  The shards retained metrics, not the raw meshes; 180 cases also retained
  a SHA-256 digest of `shape.obj`.

This is a geometry-only result, not a paired comparison against the original
CUDA implementation. It does not evaluate 1024³, final GLB remeshing, UVs,
textures or PBR materials.
