# Inference on Linux with AMD MI300X

Use the existing portable inference backend. Start in an environment that already has
working ROCm builds of PyTorch and torchvision. Skip the CUDA installation steps in the
README, including `pip install -e .`, which can replace the provider's torch.

## Setup

From the repository root, run:

```sh
bash tools/setup_third_party.sh
python -m pip install --target "$PWD/.rocm-deps" --no-deps \
  accelerate==1.7.0 annotated-doc==0.0.7 annotated-types==0.8.0 anyio==4.16.0 \
  certifi==2026.11.20 click==8.5.1 easydict==1.15 fast-simplification==0.2.0 \
  fsspec==2026.9.0 h11==0.16.0 hf-xet==1.8.2 httpcore==1.0.9 httpx==0.29.0 \
  huggingface_hub==1.20.1 idna==3.22 markdown-it-py==4.4.0 mdurl==0.1.2 \
  opencv-python-headless==4.10.0.84 orjson==3.11.7 packaging==26.4 plyfile==1.1.3 \
  psutil==7.2.2 pydantic==2.14.4 pydantic_core==2.50.5 Pygments==2.21.0 \
  regex==2026.12.19 rich==15.0.0 safetensors==0.7.0 scipy==1.17.0 shellingham==1.5.4 \
  timm==1.0.24 tokenizers==0.22.2 tqdm==4.70.2 transformers==5.2.0 trimesh==4.11.2 \
  typer==0.29.5 typing-inspection==0.4.5 typing_extensions==4.16.0 xatlas==0.0.11 zstandard==0.25.0
export PYTHONPATH="$PWD/.rocm-deps"
export BLIP3D_PORTABLE=1
python -c 'import torch; assert torch.version.hip and torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

These additional packages are for the tested provider image, not a standalone
installation. That image already has Python 3.12.3, NumPy 2.5.3, Pillow 12.3.0,
PyYAML 6.0.3 and the ROCm torch/torchvision builds listed below.

Copy `configs/paths.example.yaml` to `configs/paths.yaml` and fill in the
inference paths described in the README. Set `runs` to the BLIP-3D weight
snapshot directory containing `ss_ema/`, `shape_ema/`, `tex_ema/`, and
`shape_1024_ema/` for the examples below. The `ss_decoder` path is a checkpoint
prefix, without `.json` or `.safetensors`. Download the weights and encoder
snapshots before running offline.

## Check inference

```sh
python tools/infer.py --image photo.png --out out/512 \
  --separate ss_ema shape_ema tex_ema --resolution 512 --seed 0
python tools/infer.py --image photo.png --out out/1024 \
  --cascade-1024 ss_ema shape_ema shape_1024_ema none --resolution 1024 --seed 0
```

Use an RGBA input. Expect `shape.obj` and `shape.glb` in both outputs, and
`full.glb` in the 512³ output. With pytest already installed, the GPU unit tests
can be run using `PYTHONPATH="$PWD:$PYTHONPATH" BLIP3D_TEST_DEVICE=cuda python -m pytest -q tests/test_portable.py`.
PyTorch uses the `cuda` device name on ROCm as well.

Checked on MI300X VF (gfx942), torch `2.14.0+rocm10.1.0`, torchvision
`0.29.0a0+rocm10.1.0` and HIP `7.16.26385` at BLIP-3D commit `d23044c`.
Five portable unit tests passed on both CPU and GPU. One image produced 512³
`full.glb` with embedded base-color and metallic-roughness textures, and 1024³
geometry. This does not validate 1024³ textures, training or CUDA quality parity.
The [portable export limitations](WINDOWS_ROCM.md#what-changes) also apply here.

For geometry-only post-processing, see the [optional small-hole repair](WINDOWS_ROCM.md#optional-small-hole-repair).
