# BLIP-3D on AMD MI300X

Turn an image or a text prompt into a textured GLB. This is an experimental inference fork for **one AMD Instinct MI300X (gfx942) on Linux**. The 512³ model has run on real MI300X hardware. It does not need NVIDIA CUDA extensions.

## Make your first GLB

You need a working AMD driver with GPU access, Git, and Python 3.12 with `venv`. The setup script installs ROCm PyTorch **in a new virtual environment**. It does not replace the system Python, PyTorch, or driver.

```bash
git clone --branch rocm-mi300x https://github.com/EndiRecCode/BLIP-3D-Rocm.git &&
cd BLIP-3D-Rocm &&
python3.12 -m venv .venv-rocm &&
source .venv-rocm/bin/activate &&
bash tools/setup_rocm.sh &&
python tools/rocm.py preflight
```

If preflight passes, put an image named `object.png` in the repository folder. A plain or transparent background works best; the fork does not remove backgrounds.

The 512³ model cache needs about **26 GiB**, plus space for the environment and outputs. If the machine resets between sessions, replace `$HOME/blip3d-work` with storage you know will survive, or copy your results out before the session ends.

```bash
STORE="$HOME/blip3d-work"
python tools/rocm.py prepare --cache "$STORE/models" &&
python tools/rocm.py run --paths "$STORE/models/blip3d-paths.yaml" \
  --out "$STORE/runs" --image object.png
```

Open `full.glb` in the printed run folder for the textured model, or `shape.glb` for geometry only. To start from text, replace `--image object.png` with `--text "a red wooden chair"`.

**Limits:** The default export can have open edges and large files. NVIDIA quality or speed parity, other AMD GPUs, training, and the Gradio app are not verified here.

[More modes, offline use and troubleshooting](docs/ROCM.md) · [Developer notes](docs/ROCM-DEVELOPMENT.md) · [test200 geometry results](docs/ROCM-TEST200.md)

BLIP-3D is by Weikai Huang and the [upstream authors](https://github.com/SalesforceAIResearch/BLIP-3D). The [code](LICENSE.txt) and [model weights](https://huggingface.co/weikaih/BLIP-3D) are CC BY-NC 4.0. [Third-party notices](THIRD_PARTY_NOTICES.md) apply separately.
