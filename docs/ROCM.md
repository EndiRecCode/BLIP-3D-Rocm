# BLIP-3D on ROCm

This is an experimental inference path for **one AMD Instinct MI300X (gfx942)** on Linux.
It uses ROCm PyTorch for inference and mesh decoding. Material export includes GPU sampling
and CPU work for the atlases and GLB serialization. It does not install a driver or build the
upstream NVIDIA extensions. Training, the Gradio app, unified inference, and other GPUs
are outside this guide.

## Models and evidence

[Salesforce's upstream repository](https://github.com/SalesforceAIResearch/BLIP-3D) and its
[model card](https://huggingface.co/weikaih/BLIP-3D#checkpoints) publish both model profiles:

| Model | Checkpoints | Evidence on this fork |
| --- | --- | --- |
| 512³ | `ss_ema`, `shape_ema`, `tex_ema` | An earlier MI300X VF run on `d4562a4` reached exit code 0 and wrote latents and non-empty GLBs. That establishes file production on that run, not acceptable visual quality or verification of this revision. Real meshes can be large and show geometry or material artifacts. |
| 1024³ cascade | `ss_ema`, `shape_ema`, `shape_1024_ema`, `tex_1024_ema` | The experimental ROCm command selects the official cascade. Argument/cache-selection tests are not full inference: a checkpoint-backed 1024³ run on AMD remains unverified. |

512³ and 1024³ refer to the model's 3D resolution, **not** to the GLB texture atlas.
Preflight executes a small matrix multiply on the GPU; it does not generate an asset.
A spot VRAM reading before or after a job is neither peak memory nor a utilization trace.

## 1. Prepare outside the session

Use a compatible Linux x86-64 host or provider image with Python 3.12 and Git.
The AMD driver and access to `/dev/kfd` and `/dev/dri` must already be available; check
[AMD's ROCm 6.2.4 matrix](https://rocm.docs.amd.com/en/docs-6.2.4/compatibility/compatibility-matrix.html).
The isolated environment uses the ROCm 6.2.4 builds of
[PyTorch 2.6.0](https://download.pytorch.org/whl/rocm6.2.4/torch/) and
[torchvision 0.21.0](https://download.pytorch.org/whl/rocm6.2.4/torchvision/).
Other direct dependencies are in [`requirements-rocm-infer.txt`](../requirements-rocm-infer.txt).

From a checkout containing this guide, prepare an environment and fill a cache on
storage you can access from the next instance:

```bash
STORE=/mnt/persistent/blip3d  # Replace with your verified mount.
python3.12 -m venv .venv-rocm &&
  source .venv-rocm/bin/activate &&
  bash tools/setup_rocm.sh &&
  python tools/rocm.py prepare --cache "$STORE/models"
```

- If `venv` fails with missing `ensurepip`, get venv support for Python 3.12 through your
  distribution or use a prepared image. A half-created environment without `pip` cannot be reused.
- An optional `BLIP3D_WHEELHOUSE=/path/to/wheels` uses compatible local wheels. You still
  need the pinned TRELLIS.2 checkout; the portable setup initializes it without the nested
  NVIDIA build dependencies.
- The pinned 512³ weights alone require about 27.7 GB (25.8 GiB). Allow extra disk for the
  environment, cache staging, temporary files, and outputs. No weights are committed. If
  copying a Hugging Face cache, preserve both its snapshot links and the blobs they point to.

## 2. Check the GPU, then generate one asset

On a fresh instance, use your prepared image or recreate the environment from the same
checkout. Copy the model cache, not a venv from a different path. The offline prepare
call checks that cache and rewrites the manifest for the current paths.

```bash
# From the repository directory, after mounting the cache and output storage.
STORE=/mnt/persistent/blip3d  # Replace with your verified mount.
source .venv-rocm/bin/activate &&
  python tools/rocm.py preflight &&
  python tools/rocm.py prepare --offline --cache "$STORE/models" &&
  python tools/rocm.py run --seed 0 \
    --paths "$STORE/models/blip3d-paths.yaml" \
    --out "$STORE/runs" --text "a red wooden chair"
```

For an image run, replace the text flag with `--image /path/to/your/object.png`. Use one to
four RGBA views with a transparent background; all views must show the same object. There is
no automatic background removal. Keep the input and seed for comparisons.

The offline launcher prints `Run directory:` before generation. In that directory:

- **`run.log`** contains progress and errors. An `[alive]` line means the child process did
  not exit; it is not GPU utilization.
- **`stages.jsonl`** records stage wall time and process-local PyTorch allocator readings for
  GPU and mixed stages. Allocated and reserved peaks are not total VRAM use or utilization;
  see [PyTorch's HIP notes](https://docs.pytorch.org/docs/2.6/notes/hip.html#memory-management).
- **`status.json`** tracks the phase. Exit 0 and `status: "ok"` with `phase: "complete"` mean both
  GLBs passed the launcher's structural checks. The `full_glb` summary records size, triangles,
  texture/mesh counts, normals and alpha modes. Its position record count is not a count of
  distinct geometric vertices. This is not a visual check. Hard shutdown may leave no final status.

The process budget does not know the provider's clock. The optional `--minutes` is an
advanced cap for leaving time to copy files out, not a required input.

### Experimental 1024³ cascade

Choose the same profile when preparing and generating. If the cache is complete,
add `--offline` to the preparation command.

```bash
python tools/rocm.py prepare --cache "$STORE/models" --resolution 1024 &&
  python tools/rocm.py run --resolution 1024 \
    --paths "$STORE/models/blip3d-paths.yaml" \
    --out "$STORE/runs" --text "a red wooden chair"
```

The cache can hold both profiles. Preparing one profile does not validate the other's weights.
Get the 512³ workflow working before attempting 1024³.

## 3. Preserve results before the session ends

Write directly to persistent storage if available, and verify that another session can read
the path. If disk is session-local, copy finished files out as they appear, starting with
**`latents.safetensors`**. Do not rely on a download or archive finishing after the timer.
The launcher does not upload anything for you.

The atomic latent file is written **after sampling, before decoding**. Save it before the
session ends; without it, you cannot resume interrupted sampling. With the ROCm environment
active, valid decoder weights, and `STORE` set as above:

```bash
# Use the actual file saved from the earlier Run directory.
CHECKPOINT=/path/to/saved/latents.safetensors
python tools/rocm.py prepare --cache "$STORE/models" --decoders-only --offline &&
  python tools/rocm.py run \
    --paths "$STORE/models/blip3d-decoder-paths.yaml" \
    --out "$STORE/runs" --resume-latents "$CHECKPOINT"
```

Resume needs only decoder weights and does not repeat sampling. Remove `--offline` from
`prepare` only if you intend to acquire missing decoder weights. Omit `--resolution`:
resume reads it from the saved checkpoint. Keep any available `shape.glb`, `shape.obj`,
`full.glb` and logs. A file caught mid-write may be incomplete.

## 4. Check shape and material separately

1. Open a copy of **`shape.glb`** or **`shape.obj`** with a neutral opaque material. Orbit
   the mesh and look for missing parts, holes, sheets, or isolated islands. A defect here
   is in the geometry; changing transparency alone won't fix it.
2. Open **`full.glb`** in the same viewer. If only it looks broken, compare a copy with
   alpha ignored (glTF `alphaMode=OPAQUE`). If gaps disappear, texture alpha or transparency
   sorting may be involved. This diagnosis does not make forcing opacity appropriate for
   translucent materials.
3. For an asset that won't open, try the local
   [Khronos glTF Validator](https://github.com/KhronosGroup/glTF-Validator#command-line-tool-usage).
   Compare triangle counts and texture sizes before loading a large GLB on a low-memory device.
   A structurally valid GLB can still look wrong.

The portable exporter does not use the NVIDIA CuMesh/O-Voxel remesh and UV bake.
Do not assume the same topology, shading, file size, or speed as the upstream NVIDIA path.
For a repro, give the commit, model profile, seed, device/HIP/PyTorch versions, and whether the
issue appears in `shape.glb`, `full.glb`, or both. Remove private paths and credentials from logs.

## CPU and GPU smoke checks

For a HIP smoke on the target machine, use a fresh output directory:

```bash
SMOKE_ROOT=$(mktemp -d)
python tools/rocm.py preflight &&
  python tools/rocm.py smoke --out "$SMOKE_ROOT/hip"
```

Without a GPU, run the CPU smoke in an isolated Python 3.12 environment:

```bash
SMOKE_ROOT=$(mktemp -d)
python3.12 -m venv .venv-cpu &&
  source .venv-cpu/bin/activate &&
  bash tools/setup_third_party.sh --portable &&
  python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.6.0' 'torchvision==0.21.0' &&
  python -m pip install -r requirements-rocm-infer.txt &&
  python tools/rocm.py smoke --cpu --out "$SMOKE_ROOT/cpu" &&
  python -m unittest discover -s tests
```

These fixtures exercise portable kernels and small GLBs with synthetic inputs and tiny test
weights. They are not checkpoint-backed asset generation, an AMD benchmark, or quality proof.
There is no automatic CPU fallback for full-model `run`.

## Credits and terms

BLIP-3D is by Weikai Huang and the [upstream authors](../README.md#-citation). The
[code license](../LICENSE.txt) and [released BLIP-3D weights](https://huggingface.co/weikaih/BLIP-3D#license)
are CC BY-NC 4.0. TRELLIS.2 and other code retain their own licenses; see
[Third-Party Notices](../THIRD_PARTY_NOTICES.md). Obtain external encoders, decoders, and other
weights from their providers and follow their terms.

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
