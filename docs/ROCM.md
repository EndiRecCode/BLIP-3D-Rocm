# BLIP-3D on Linux ROCm (experimental inference fork)

The target is **one AMD Instinct MI300X (gfx942)**. The headless CLI uses ROCm PyTorch for model inference; material assembly and glTF serialization finish on CPU. There are no CUDA extension builds, no fake GPU architecture override, and no changes to your driver. The reference implementation prioritizes portability over performance. **No full-checkpoint generation or timing on MI300X is claimed.**

## What to prepare before a one-hour session

Use an existing HIP-capable host/container with Linux, Python 3.12, git, and ROCm-compatible kernel driver/device access. For a container the operator must expose `/dev/kfd` and `/dev/dri`; installing a wheel does not give access to a GPU. Build the environment **before** spending session time (for example in a reusable image). PyTorch's [official 2.6.0 wheel matrix](https://docs.pytorch.org/get-started/previous-versions/) includes our pinned ROCm 6.2.4 build; compatibility of the provider's image/driver is not yet known. Do not install this venv into an existing production environment.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
bash tools/setup_rocm.sh
# On a machine with network and persistent disk; HF access must be available/licensed:
python tools/rocm.py prepare --cache /mnt/persistent/blip3d-models
```

The preparer downloads only the **512** SS/shape/texture towers, both TRELLIS.2 VAE decoders, v1 sparse structure decoder and the paired Qwen/DINO encoders. Their eight pinned safetensors total **27,692,665,330 bytes** (27.69 GB / 25.79 GiB); add headroom for metadata, Python, cache transfers, output and staging. At 100 Mb/s even the ideal weights-only transfer takes ~37 minutes. Preparing the cache and the environment offline is often the difference between getting a result and losing the hour. Repo revisions are embedded in `tools/rocm.py`; no mutable model branch is used. No weights come with this fork. If copying the HF directory, preserve symlinks **and** its blobs. After mounting it on the session machine, run `prepare --offline` to validate the files/processor and regenerate the YAML with current absolute paths. For a preassembled wheelhouse pass `BLIP3D_WHEELHOUSE=/path/to/wheels` to setup; the pinned TRELLIS gitlink/submodule still has to be present locally or fetched. Package pins are at the direct dependency level, not a fully hashed transitive lock.

## On the session machine

```sh
source .venv/bin/activate
python tools/rocm.py prepare --offline --cache /mnt/persistent/blip3d-models
python tools/rocm.py preflight
python tools/rocm.py smoke --out /mnt/persistent/blip3d-smoke-01
python tools/rocm.py run --minutes 40 \
  --paths /mnt/persistent/blip3d-models/blip3d-paths.yaml \
  --out /mnt/persistent/blip3d-outputs --text "a red wooden chair"
# or substitute: --image transparent-rgba.png
```

Choose **your own mounted persistent output directory**. A directory named persistent is not necessarily backed by storage! Check recovery off the instance **before** a real run. No automatic third-party upload or provision of a machine is performed. Use a fresh directory for each smoke. For a real run, a unique subdirectory is made, `run.log` is written there continuously, and `shape.obj`, `full.glb`, and `shape.glb` go straight there as generated. A hard termination mid-write can leave partial files; an `ok` status is written only after both GLBs pass structure checks. Hard provider shutdown may prevent any final status. Once sampling finishes, the full run also saves `latents.safetensors` atomically **before decoding**. If the session ends during GLB baking, on the next machine reuse `run --resume-latents /mnt/persistent/previous-run/latents.safetensors` in place of `--text ...`; the new run needs only the decoders and does not repeat sampling. There is no checkpoint between denoising steps and no guarantee that an asset finishes within an hour. Set `--minutes` from remaining wall time, leave a buffer, and inspect `run.log` if a child times out. The timer starts at invoking `run`, includes the preflight, and terminates the process group on expiry; it does **not** know the provider's timer. Never count a smoke fixture as model output.

## What changed and what differs

- For HIP the eval entry point automatically selects PyTorch SDPA and a separate sparse attention backend. Packed samples/windows are isolated, and the math fallback chunks queries instead of allocating one full quadratic score matrix. Torch uses the `cuda` device API on ROCm; blanket replacement with a `hip` device is incorrect.
- The portable submanifold convolution loads the original `[out, kx, ky, kz, in]` checkpoint layout and uses integer coordinate lookup plus PyTorch GEMM; no spconv, FlexGEMM, custom Triton, xformers, FlashAttention package, CuMesh, O-Voxel extension, or nvdiffrast is needed by the 512 CLI path. FDG meshing respects predicted edge flags and diagonal weights.
- The portable exporter uses the original decoded faces (no CuMesh hole fill, decimation or remeshing) and samples voxel materials at their vertices. A per-face tile atlas carries base color, alpha, roughness and metallic as embedded PNGs in a GLB. **Not the original 2048² UV bake.** Very large meshes can yield larger files; sharp fine textures, smooth shading, sparse-boundary material values, and transparency ordering can differ from the NVIDIA renderer. The geometry-only OBJ and GLB remain separate.
- Keep the standard NVIDIA instructions and kernels for CUDA. This port targets the released **512 separate-tower CLI**; the training pipeline, UI, multi-GPU, 1024 cascade and unified mode have not been validated. Upstream and all model/dependency licenses still apply. Salesforce's license is not a blanket commercial-use grant. No donor HIP source, donor binaries, model weights or credentials are redistributed.

## Verification, without overstating it

`python tools/rocm.py smoke --cpu --out /tmp/blip-fixture-01` is an explicit **CPU** test of the portable kernels. It compares sparse convolution against dense PyTorch on asymmetric coordinates with two batches; checks packed SDPA against independent inputs; tests exact quad/diagonal lookup at boundaries; executes tiny real dense and sparse transformer blocks, shape and texture decoders with test weights, and writes and parses actual textured GLBs via `Pipeline.export`. The smoke fixtures are small quads, not evidence of full-model generation or AMD driver performance. Run the same command **without** `--cpu` on MI300X, then run a real input and verify the saved `full.glb` in a viewer. Only that last test validates a checkpoint-backed asset on the target.
