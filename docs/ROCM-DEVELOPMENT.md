# ROCm developer notes

These are troubleshooting and reproduction tools, not prerequisites for the [quickstart](../README.md).

## What has been checked

- **On MI300X:** the portable path has generated 512³ assets from text, one image and four views. On the v1.1 weights at [revision](https://huggingface.co/weikaih/BLIP-3D) `49cecaf99d8e9f1b716429fa45a31712c41431d9`, text and two views generated 1024³ textured assets; two-view geometry-only also ran. The launcher still prepares the original 1024³ revision. These runs do not establish quality parity, universal GPU coverage or a fully integrated native exporter.
- **Mesh and materials:** the default portable exporter can keep large raw meshes. CuMesh remesh and UV plus HIP rasterization and PNG material baking were exercised separately; that workflow is not part of the default CLI export. External-mesh retexturing has not been validated. No separate normal texture is promised.
- **Geometry benchmark:** preserve the existing run at [`47bee8c`](https://github.com/EndiRecCode/BLIP-3D-Rocm/commit/47bee8cb2bdd09ffa04c8f881a085dd4f3093dc2). Use the same weights, official case IDs, settings, and CPU Shape-GT scorer. Score the decoder-native `shape.obj` before export remesh, not `full.glb`. Keep intermediate archives off the GPU host. The [complete MI300X run](ROCM-TEST200.md) validated all 200 cases; it does not measure final UV, PBR, or CUDA parity. See the [upstream benchmark protocol](https://github.com/SalesforceAIResearch/BLIP-3D/blob/main/benchmark/README.md).

## Working with an existing provider image

The quickstart creates a distinct ROCm 6.2.4 / PyTorch 2.6.0 environment. If your provider preinstalls a working newer ROCm PyTorch, do not overwrite it. The MI300X Ubuntu image used for the runs above already provided Python 3.12, PyTorch 2.14.0+rocm10.1.0, HIP 7.16, NumPy 2.5.3, torchvision, Pillow and PyYAML. The following is the dependency overlay used there, not a generic install recipe. Other images may need different packages.

```bash
bash tools/setup_third_party.sh --portable
DEPS="$PWD/.rocm-provider-deps"
python3 -m pip install --target "$DEPS" --no-deps \
  transformers==5.2.0 accelerate==1.7.0 safetensors==0.7.0 timm==1.0.24 \
  orjson==3.11.7 trimesh==4.11.2 scipy==1.17.0 huggingface_hub==1.20.1 \
  easydict==1.15 tokenizers==0.22.2 regex hf-xet click shellingham tqdm packaging fsspec psutil
python3 -m pip install --target "$DEPS" httpx typer
export PYTHONPATH="$DEPS" PYTHONNOUSERSITE=1
python3 tools/rocm.py preflight
```

If preflight succeeds, use `python3` for the `prepare` and `run` commands in the quickstart. On that provider image, SciPy 1.15.3 is not compatible with its NumPy 2.5.3; do not install the quickstart requirements over the provider's packages.

## Checks and probes

- [Replay and compare outputs](ROCM-VALIDATION.md) at fixed weights and latents.
- [Inspect boundaries and try conservative caps](ROCM-SHAPE-QA.md) without changing source geometry.
- [Group raw GLB objects](ROCM-RAW-GROUPING.md) without changing the triangle and texture buffers.
- [FlashAttention-2 probe](ROCM-FA2.md) and [HIP rasterizer probe](ROCM-RASTER-PROBE.md) are standalone experiments, not default backends. Third-party source and model licenses still apply.

With a working ROCm environment, run `python tools/rocm.py smoke --out ./rocm-smoke` for synthetic GPU fixtures. On CPU, use the CPU PyTorch environment and `python tools/rocm.py smoke --cpu --out ./cpu-smoke`. Neither smoke run loads released model weights. To check the CLI contract, run `python3 -B -m unittest discover -s tests -p test_rocm_runtime.py -v`.

## Optional: native HIP FlexGEMM and CuMesh (experimental)

The portable path remains the default. The options are independent and apply
only to the ROCm launcher; the NVIDIA path is unchanged. Before a timed run,
use its ROCm PyTorch venv, a ROCm SDK (hipcc), Git, a C++ toolchain, and the
Python build dependencies (setuptools, wheel, ninja). The build targets
MI300X/gfx942 and downloads pinned sources, not weights:

    bash tools/setup_third_party.sh --portable
    python tools/rocm.py native-setup --flexgemm --cumesh
    python tools/rocm.py preflight --sparse-conv flex_gemm --mesh-postprocess cumesh

Omit the other switch to install or enable either extension alone. The pins are
[FlexGEMM 92ea437](https://github.com/JeffreyXiang/FlexGEMM/commit/92ea43725d9b6acca1be156b3196c82d272842df)
and [AMD-Ecosystem CuMesh 1153341](https://github.com/AMD-Ecosystem/CuMesh/commit/11533412aaaa8f21f26d7e46d8a468562c41ff96).
Builds bypass pip's wheel cache. A matching source revision is not an ABI
check: after changing PyTorch or the ROCm SDK, rerun native-setup with --rebuild
and the desired switches. Preflight checks VCS installation metadata and runs
a no-weight GPU fixture per selected option. Native failures do not fall back
silently.

For a matched A/B export, keep the same latents, config and weights. Change
one backend per run so you can identify its effect:

    python tools/rocm.py run --paths /path/to/decoder-paths.yaml \
      --resume-latents /path/to/latents.safetensors --out ./portable-runs
    python tools/rocm.py run --paths /path/to/decoder-paths.yaml \
      --resume-latents /path/to/latents.safetensors --out ./flexgemm-runs --sparse-conv flex_gemm
    python tools/rocm.py run --paths /path/to/decoder-paths.yaml \
      --resume-latents /path/to/latents.safetensors --out ./cumesh-runs --mesh-postprocess cumesh

A replay tests FlexGEMM in the decoder. Check its effect on generation in a
separate matched full run; a replay does not execute the denoiser.

FlexGEMM replaces sparse convolution only. SDPA, dual-grid extraction and
PBR sampling/export remain portable. CuMesh only attempts to fill small loops
(perimeter at most 0.03) on the copy used by full.glb. The shape.glb and
shape.obj remain raw controls. There is no native O-Voxel remesh, UV or PBR
baking. CuMesh init/read must preserve vertices, face order and winding
exactly before repair, and repaired arrays must pass finite-value and index
checks. Large meshes the pin cannot initialize fail rather than falling back.
This does not guarantee watertightness or support for the million-face chair.

On completion, status.json reports native_executed and native-backends.json
contains evidence from the actual inference/export worker, not preflight.
Pinned dependencies and CPU routing tests do not establish an MI300X build,
chair pass, or numerical CUDA parity.

## Optional: native O-Voxel mesh extraction (experimental)

The extractor is a third, independent ROCm switch. It changes how the decoder
constructs raw triangles; it does not fill holes, decimate, remesh, change UV,
or change PBR export. The default extractor, NVIDIA export, and notebook are
unmodified. For the first comparison, leave the sparse convolution and mesh
postprocessing switches at their portable defaults:

    bash tools/setup_third_party.sh --portable
    python tools/rocm.py native-setup --ovoxel
    python tools/rocm.py preflight --mesh-extractor o_voxel
    python tools/rocm.py run --paths /path/to/decoder-paths.yaml \
      --resume-latents /path/to/latents.safetensors --out ./ovoxel-runs --mesh-extractor o_voxel

Compare with an otherwise identical replay without the extractor switch.
Native setup needs ROCm PyTorch, hipcc and the pinned TRELLIS.2 Git submodule.
It builds just O-Voxel's original AMD-hipified GPU hash insert/lookup and calls
the pinned upstream flexible dual-grid extraction function. The isolated wheel
does not install or import upstream O-Voxel postprocess, nvdiffrast, CuMesh,
or CPU voxelization. Only the default HIP stream is supported by this pin.
Native launch errors and absent workload evidence fail explicitly, without a
portable fallback. Use native-setup --ovoxel --rebuild after changing PyTorch,
the ROCm SDK, or the build recipe.

Preflight compares actual HIP extraction against the portable function on
synthetic inputs with identical coordinates and split weights, including an
open boundary. The checks compare vertex positions and oriented face rows,
not just counts. On a completed run, native-backends.json records the actual
workload rather than preflight. This is not a GPU verification until a real
MI300X passes preflight and the weight-backed comparison.
