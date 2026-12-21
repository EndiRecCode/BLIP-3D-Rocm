# BLIP-3D ROCm guide

Start with the [512³ quickstart](../README.md#make-your-first-glb). Run the commands below from the repository folder with the same environment active (`source .venv-rocm/bin/activate`) and `STORE` set to your work directory.

## More input and output options

- **Several views:** replace `--image object.png` with `--image front.png back.png`. Use two to four images of the same object. Camera parameters aren't required.
- **1024³:** add `--resolution 1024` to **both** `prepare` and `run`. This takes extra disk space. `prepare` currently pins the original v1.0 at 1024³. Separately, we tested v1.1 on MI300X with text and two views; that is not a full coverage or parity claim. `512³` and `1024³` refer to the model's 3D resolution, not the texture size.

## Offline runs and recovery

If the model cache is complete, use `prepare --offline --cache "$STORE/models"` to verify it and regenerate its path file after moving the cache. If you copy a Hugging Face cache, preserve both its snapshots and their linked blobs.

Keep `latents.safetensors` as soon as it appears in the run folder, along with any finished GLBs and logs. The latent file is written after sampling, before export. It lets you retry export without repeating generation. The launcher does not upload files for you.

```bash
python tools/rocm.py prepare --decoders-only --offline --cache "$STORE/models" &&
python tools/rocm.py run --paths "$STORE/models/blip3d-decoder-paths.yaml" \
  --out "$STORE/runs" --resume-latents /path/to/latents.safetensors
```

Remove `--offline` if decoder weights are missing and you want to download them. For a replay, omit `--resolution`: it is read from the latent file.

## If something goes wrong

| Symptom | What to check |
| --- | --- |
| Can't create the environment | Install Python 3.12's `venv` support on your host, or use an image with it. If using a provider image without `venv`, see [developer notes](ROCM-DEVELOPMENT.md#working-with-an-existing-provider-image). |
| Preflight can't see the GPU | Check that the host exposes the MI300X and the container can access `/dev/kfd` and `/dev/dri`. A passing preflight checks the device and a small calculation, not model generation. |
| Weights won't download | Check free space and network access. If Hugging Face gives a permissions error, check access to the named model and sign in with `hf auth login` if needed. No account is needed for an already complete offline cache. |
| No GLB appeared | Read `run.log` in the printed run folder. If the session is temporary, save the logs and any latent file before it stops. |
| The object looks broken | Open `shape.glb` first. If it has the same gaps, the trouble is in the mesh. If only `full.glb` looks wrong, material transparency or the viewer may be involved. The default exporter does not reproduce upstream remesh and UV baking. |

For a bug report, include the commit, GPU and PyTorch/HIP versions, model resolution, and whether the problem is in `shape.glb`, `full.glb`, or both. Remove credentials and private paths from logs.

[Developer checks and experimental backends](ROCM-DEVELOPMENT.md)
