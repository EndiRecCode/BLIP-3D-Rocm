# BLIP-3D ROCm

BLIP-3D turns a text prompt or one to four images into a 3D mesh with materials. This fork
provides a headless, experimental path for **one AMD Instinct MI300X (gfx942) on Linux**,
without building CUDA extensions. Start at **512³**: an earlier MI300X run wrote GLBs, but
that does not establish visual quality. Upstream publishes a **1024³** cascade; a complete
1024³ run on AMD has not been verified here.

## Your first run

Use an existing ROCm-capable Linux host with **Python 3.12 (including venv)** and Git.
Get those system tools from your distribution or provider image; the script installs ROCm
PyTorch wheels into a dedicated environment, not the AMD driver. It also initializes and
patches the pinned TRELLIS.2 submodule.

Clone the public [`rocm-mi300x`](https://github.com/EndiRecCode/BLIP-3D-Rocm/tree/rocm-mi300x)
branch, not the upstream `main`. If reviewing unmerged changes, use that existing checkout
instead of cloning the public branch again.

```bash
git clone --branch rocm-mi300x https://github.com/EndiRecCode/BLIP-3D-Rocm.git &&
  cd BLIP-3D-Rocm &&
  python3.12 -m venv .venv-rocm &&
  source .venv-rocm/bin/activate &&
  bash tools/setup_rocm.sh
```

Choose storage that survives your session. Below, `$HOME/blip3d-work` is suitable only on
persistent disk; on an hourly instance replace it with a verified mount. Cache the weights
(~27.7 GB for 512³) ahead of the session if possible.

```bash
STORE="$HOME/blip3d-work"  # Change this on an ephemeral instance.
# Add --offline to prepare if the cache is already complete.
python tools/rocm.py preflight &&
  python tools/rocm.py prepare --cache "$STORE/models" &&
  python tools/rocm.py run \
    --paths "$STORE/models/blip3d-paths.yaml" \
    --out "$STORE/runs" --text "a red wooden chair"
```

Preflight finds the AMD device and runs a small calculation on it. It does not load or
test the BLIP-3D model.

For image input, use `--image object.png` instead of `--text …`; the object needs a transparent
RGBA background. Open **`shape.glb`** for the shape and **`full.glb`** for the textured asset
in the printed run directory. If the run fails, check `run.log`. Save `latents.safetensors`
off the instance as soon as it appears so you can retry export without sampling again.

[ROCm guide: cache, recovery, troubleshooting and verification](docs/ROCM.md)
· [Compare ROCm exports](docs/ROCM-VALIDATION.md)
· [Inspect mesh boundaries](docs/ROCM-SHAPE-QA.md)
· [Group raw GLB objects](docs/ROCM-RAW-GROUPING.md)
· [License](LICENSE.txt) · [Third-party notices](THIRD_PARTY_NOTICES.md)

---

The demo and benchmarks below are upstream results, not ROCm validation. This fork's
exports can still be large or show rendering artifacts.

<a href="https://weikaih04.github.io/blip3d/assets/video/blip3d_demo.mp4"><img src="assets/teaser_video.webp" alt="Watch BLIP-3D Demo Video"></a>

# BLIP-3D: Fully Open Recipe and Data for Unified Text-to-3D and Image-to-3D Generation

<p>
<a href="https://weikaih04.github.io/blip3d/"><img src="https://img.shields.io/badge/Project-Page-2f5bea?logo=googlechrome&logoColor=white" alt="Project Page"></a>
<a href="https://huggingface.co/spaces/weikaih/BLIP-3D"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-Space-ff9d00" alt="Live Demo"></a>
<a href="https://arxiv.org/abs/2612.04855"><img src="https://img.shields.io/badge/arXiv-2612.04855-b31b1b.svg" alt="arXiv"></a>
<a href="https://huggingface.co/papers/2612.04855"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Paper-2612.04855-ffd21e" alt="HF Paper"></a>
<a href="https://huggingface.co/weikaih/BLIP-3D"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-BLIP--3D-ffd21e" alt="Model"></a>
<a href="https://huggingface.co/datasets/weikaih/BLIP-3D-data"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-BLIP--3D--data-ffd21e" alt="Dataset"></a>
<a href="https://huggingface.co/collections/weikaih/blip-3d-6b0f63cc734f543f1bf202f4"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Collection-BLIP--3D-blue" alt="Collection"></a>
<a href="LICENSE.txt"><img src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey" alt="License"></a>
</p>

<sub>Docs: <a href="docs/TRAIN.md">Training</a> · <a href="docs/EVAL.md">Evaluation</a> · <a href="data_toolkit/README.md">Data Toolkit</a> · <a href="benchmark/README.md">Benchmark</a></sub>

[Weikai Huang](https://weikaih04.github.io/)<sup>1,4</sup>, [An Yan](https://zzxslp.github.io/)<sup>4</sup>, [Luyu Yang](https://luluyuyuyang.github.io/)<sup>4</sup>, [Jieyu Zhang](https://jieyuz2.github.io/)<sup>1</sup>, [Ziqi Ma](https://ziqi-ma.github.io/)<sup>2</sup>, [Sijun Li](https://openreview.net/profile?id=~Sijun_Li2)<sup>1</sup>, [Jared Darlington](https://jareddarlington.github.io/)<sup>1</sup>, [Hongqiao Chen](https://scholar.google.com/citations?user=X5X-Ub0AAAAJ)<sup>2</sup>, Bohao Chen<sup>1</sup>, [Chenhao Zheng](https://hellomuffin.github.io/)<sup>1,4</sup>, [Letian Zhang](https://letian-zhang.github.io/)<sup>4</sup>, [Silvio Savarese](https://profiles.stanford.edu/silvio-savarese)<sup>4</sup>, [Georgia Gkioxari](https://georgiagkioxari.com/)<sup>2</sup>, [Zhongzheng Ren](https://jason718.github.io/)<sup>3</sup>, [Ranjay Krishna](https://ranjaykrishna.com/)<sup>1</sup>, [Zeyuan Chen](https://zeyuan-chen.com/)<sup>4</sup>, [Ran Xu](https://www.salesforce.com/blog/author/ran-xu/)<sup>4</sup>

<sup>1</sup>University of Washington &nbsp;·&nbsp; <sup>2</sup>Caltech &nbsp;·&nbsp; <sup>3</sup>UNC-Chapel Hill &nbsp;·&nbsp; <sup>4</sup>Salesforce AI Research

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logos/uw_dark.png">
    <img src="assets/logos/uw.png" alt="University of Washington" height="28" />
  </picture>&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/logos/caltech.png" alt="Caltech" height="24" />&nbsp;&nbsp;&nbsp;&nbsp;
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logos/unc_dark.png">
    <img src="assets/logos/unc.png" alt="UNC-Chapel Hill" height="28" />
  </picture>&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/logos/salesforce.png" alt="Salesforce AI Research" height="32" />
</p>

**BLIP-3D** is a single 3D generative model that turns a **text prompt**, a **single image**, or **two to four
unposed images** into a 3D asset with full PBR materials. It conditions the O-Voxel sparse-structure, geometry and
PBR material flows on a frozen Qwen3-VL-2B and DINOv3 encoder pair through a trained connector. Code, pretrained
checkpoints, training/evaluation datasets, and an interactive demo are all released — try it directly on our
[**Hugging Face Space**](https://huggingface.co/spaces/weikaih/BLIP-3D).


## ✨ Features

### 1. One Model, Three Kinds of Input
Text-to-3D, image-to-3D and multi-image-to-3D share the same weights and the same sampler. Multi-image input needs
no camera poses.

### 2. Full PBR Assets
Every generation exports a textured mesh with base color, metallic and roughness (`full.glb`), plus the untextured
geometry (`shape.glb`, `shape.obj`).

### 3. Open Recipe
The three training stages (connector warm-up, per-flow fine-tuning, unified model) are released as configs, with
the data format and the hyperparameters documented in [docs/TRAIN.md](docs/TRAIN.md).

### 4. New Data
BLIP-3D is trained on 1.92M assets, including two new collections: **BLIP3D-Real** (646K real assets with
multi-granularity captions and per-part material descriptions) and **BLIP3D-Synthetic** (482K synthetic assets for
concepts that real collections lack).


## 🗺️ Roadmap

- [x] Paper
- [x] Inference code (text, single image, multi-image)
- [x] Training code and configs
- [x] Benchmark runner
- [x] Data toolkit: conversion, quality filtering, captioning, synthetic data ([data_toolkit/](data_toolkit/README.md))
- [x] Throughput tooling ([docs/PERFORMANCE.md](docs/PERFORMANCE.md))
- [x] Pretrained checkpoints ([weikaih/BLIP-3D](https://huggingface.co/weikaih/BLIP-3D))
- [x] BLIP3D-Real and BLIP3D-Synthetic data ([weikaih/BLIP-3D-data](https://huggingface.co/datasets/weikaih/BLIP-3D-data))
- [x] blip3d-test200 / val200 benchmark ([data](https://huggingface.co/datasets/weikaih/BLIP-3D-data/tree/main/benchmark)) and scoring code ([benchmark/](benchmark/README.md))
- [x] Interactive Gradio demo ([Hugging Face Space](https://huggingface.co/spaces/weikaih/BLIP-3D) & local `app.py`)
- [x] Project page ([weikaih04.github.io/blip3d](https://weikaih04.github.io/blip3d/))
- [x] 1024³ cascaded checkpoint high-resolution 3D asset generation ([`shape_1024_ema/` & `tex_1024_ema/`](https://huggingface.co/weikaih/BLIP-3D))


## 🎮 Interactive Demo

Try BLIP-3D directly in the browser on [**Hugging Face Spaces**](https://huggingface.co/spaces/weikaih/BLIP-3D) (image, multi-view, and text to 3D with interactive PBR viewer and GLB export), or launch the same Gradio demo locally after installation:

```sh
python app.py --separate SS_CKPT SHAPE_CKPT TEX_CKPT
```


## 🛠️ Installation

### Prerequisites
- **System**: The code is tested on **Linux** only.
- **Hardware**: An NVIDIA GPU. The code has been run on NVIDIA H200 GPUs.
- **Software**:
  - The [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit-archive) 12.4 is needed to compile the extensions.
  - [Conda](https://docs.anaconda.com/miniconda/install/#quick-command-line-install) is recommended for managing dependencies.
  - Python 3.12 (3.11+; Pillow 13 dropped 3.10).

### Installation Steps
1. Clone the repo. TRELLIS.2 is an upstream submodule under `third_party/`; our changes to it are applied as a patch:
    ```sh
    git clone https://github.com/SalesforceAIResearch/BLIP-3D.git
    cd BLIP-3D
    bash tools/setup_third_party.sh   # submodule checkout + third_party/patches/trellis2-blip3d.patch
    ```

2. Create the environment and install the core dependencies (pinned in `requirements.txt`):
    ```sh
    conda create -n blip3d python=3.12 && conda activate blip3d
    pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
    pip install -e .
    ```

3. Install the compiled extensions, built against torch 2.6 / CUDA 12.4 as in TRELLIS.2. Its
   [setup script](third_party/TRELLIS.2/setup.sh) installs most of them:
    - `flash-attn` 2.7.3 (training additionally uses FlashAttention-3 from its `hopper/` directory)
    - `flex_gemm`, `cumesh`, `spconv-cu124`, `nvdiffrast`
    - `o_voxel`: `pip install --no-deps --no-build-isolation -e third_party/TRELLIS.2/o-voxel` (`--no-deps` keeps the pinned numpy; its runtime deps are in `requirements.txt`)

4. Tell the code where things live. Package code contains no absolute paths; everything is read from one file:
    ```sh
    cp configs/paths.example.yaml configs/paths.yaml
    ```
    | Key | What it points to |
    | :--- | :--- |
    | `hf_cache` | `HF_HOME` holding the pinned Qwen3-VL-2B and DINOv3 snapshots |
    | `trellis2_ckpt` | the released [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) (decoders, flow initialisation) |
    | `ss_decoder` | the TRELLIS (v1) sparse-structure decoder |
    | `runs` | training outputs; relative checkpoint paths resolve here |
    | `data_root`, `manifests` | training data and manifests (training only) |
    | `uni3d_ckpt`, `voxel_table` | ROAD teacher and voxel-balance table (training only) |


## 📦 Pretrained Weights

Pretrained checkpoints are on the Hugging Face Hub: [**weikaih/BLIP-3D**](https://huggingface.co/weikaih/BLIP-3D).

| Model | Input | Flows | Folders | Link |
| :--- | :--- | :--- | :--- | :--- |
| **BLIP-3D (512³)** | text, image, multi-image | structure 64³ → shape 512³ → material 512³ | `ss_ema/`, `shape_ema/`, `tex_ema/` | [weikaih/BLIP-3D](https://huggingface.co/weikaih/BLIP-3D) |
| **BLIP-3D (1024³)** | text, image, multi-image | structure 64³ → shape 512³ → shape 1024³ → material 1024³ | `ss_ema/`, `shape_ema/`, `shape_1024_ema/`, `tex_1024_ema/` | [weikaih/BLIP-3D](https://huggingface.co/weikaih/BLIP-3D) |


## 🚀 Usage

All three kinds of input go through the same script and the same pipeline. `--separate` runs the 512³ three-flow cascade; `--cascade-1024` runs the 1024³ cascade (`ss_ema` → `shape_ema` → `shape_1024_ema` → `tex_1024_ema`); `--unified CKPT` runs the single unified model instead.

### 1. Text to 3D

```sh
# 512³ cascade
python tools/infer.py --text "a red wooden chair" --out out/chair --separate SS_CKPT SHAPE_CKPT TEX_CKPT

# 1024³ cascade
python tools/infer.py --text "a red wooden chair" --out out/chair_1024 --cascade-1024 SS_CKPT SHAPE_CKPT SHAPE_1024_CKPT TEX_1024_CKPT
```

### 2. Image to 3D

```sh
python tools/infer.py --image photo.png --out out/x --cascade-1024 SS_CKPT SHAPE_CKPT SHAPE_1024_CKPT TEX_1024_CKPT
```

The image must be RGBA with the object on a transparent background. Background removal is not built in.

### 3. Multi-Image to 3D

```sh
python tools/infer.py --image a.png b.png c.png --out out/y --cascade-1024 SS_CKPT SHAPE_CKPT SHAPE_1024_CKPT TEX_1024_CKPT
```

Two to four views of the same object, in any order and without camera poses.

### Options

* `--text` / `--image`: the prompt, or one to four RGBA images.
* `--out`: output directory.
* `--separate SS SHAPE TEX` / `--cascade-1024 SS SHAPE SHAPE_1024 TEX_1024` / `--unified CKPT`: which model to run (`TEX_1024=none` for geometry only).
* `--resolution` / `--max-num-tokens` / `--hr-dino-size`: 1024³ cascade resolution (default `1024`), sparse token budget (default `49152`), and single-image high-res DINO input size (default `1024`).
* `--mode`: sampler of the unified model, `refine` (default), `joint` or `interleave`.
* `--seed`: sampling seed (default 0).

Sampler settings are chosen from the input type (`blip3d/infer/presets.py`); every stage runs 24 steps:

| Stage | Image input (cfg, rescale, interval) | Text input (cfg, rescale, interval) |
|---|---|---|
| Sparse structure | 7.5, 0.7, [0.6, 1.0] | 10.0, 0.7, [0.6, 1.0] |
| Shape | 3.0, 0.7, [0.6, 1.0] | 3.0, 0.7, [0.6, 1.0] |
| Texture | 2.0, 0.7, [0.9, 1.0] | 3.0, 0.7, [0.9, 1.0] |

In the 1024³ cascade the 512³ shape stage keeps cfg 7.5 / rescale 0.5; the 1024³ shape stage uses the values above.

The released TRELLIS.2 settings (`RELEASED_SS`, `RELEASED_SHAPE`, `RELEASED_TEX`, 12 steps) stay in the same file for
reproducing earlier numbers.

Upon execution, the script writes:
 - `full.glb`: the PBR asset (base color, metallic, roughness).
 - `shape.glb`, `shape.obj`: the geometry without material.

### Minimal Example

```python
from blip3d.utils import backend; backend.setup("eval")
from blip3d.infer.pipeline import Pipeline

# 1. Load the pipeline
pipe = Pipeline.separate(ss_ckpt, shape_ckpt, tex_ckpt)        # or Pipeline.unified(ckpt, mode="refine")

# 2. Build the condition: text, one image, or several images
cond = pipe.prep_text("a red wooden chair")
# cond = pipe.prep_render("photo.png")
# cond = pipe.prep_renders(["a.png", "b.png", "c.png"])

# 3. Generate and export
lat = pipe.generate(cond, seed=0)
pipe.export(lat, "out/chair")                                  # full.glb, shape.glb, shape.obj
```


## 🧩 Method

<p align="center"><img src="assets/architecture.jpg" width="70%"></p>

Frozen Qwen3-VL and DINOv3 encoders and a trained connector turn text or one or more images into condition tokens.
Three DiTs read them by cross-attention and denoise structure, geometry and material one after another, and frozen
O-Voxel VAE decoders produce the asset.

## 📊 Results

**Text-to-3D.** Colors, counts, parts and materials land on the intended components (shaded render and normal map, seed 0).

<p align="center"><img src="assets/text_to_3d.jpg" width="100%"></p>

**Image-to-3D.** Per method: normal map, shaded render, base color, metallic, roughness.

<p align="center"><img src="assets/image_to_3d.jpg" width="100%"></p>

**Multi-view.** Four unposed views let the model follow the real back of the object.

<p align="center"><img src="assets/multiview.jpg" width="70%"></p>

Image-to-3D on blip3d-test200 (200 held-out assets, scored against the reference asset):

| Method | CD ↓ | F@0.01 ↑ | F@0.05 ↑ | LPIPS ↓ | PSNR ↑ |
|---|---|---|---|---|---|
| **BLIP-3D (1024³, v1.1)** | .0251 | **.654** | **.960** | **.155** | **16.14** |
| **BLIP-3D (512³)** | **.0248** | **.654** | **.960** | .165 | 16.04 |
| TRELLIS.2 | .0284 | .624 | .948 | .191 | 15.18 |
| Hunyuan3D 2.1 | .0328 | .584 | .931 | .212 | 13.88 |

The 1024³ row uses the v1.1 weights (Dec 20, 2026; shape 60k / material 58k steps) with the default presets; the Release v1 weights are at revision [`v1.0-1024`](https://huggingface.co/weikaih/BLIP-3D/tree/v1.0-1024). The full tables, the text-to-3D and multi-view comparisons and the analysis are in the [paper](https://arxiv.org/abs/2612.04855).

## 📚 Data

<p align="center"><img src="assets/data.jpg" width="49%"> <img src="assets/data_gallery.jpg" width="49%"></p>

BLIP-3D is trained on 1.92M assets. Two collections are new: **BLIP3D-Real**, 646K real assets from Sketchfab and
Software Heritage, filtered, cleaned and captioned at several granularities with per-part material descriptions, and
**BLIP3D-Synthetic**, 482K synthetic assets for concepts that real collections lack.

### Released Training Data

The processed training data is on the Hugging Face Hub:
[**weikaih/BLIP-3D-data**](https://huggingface.co/datasets/weikaih/BLIP-3D-data) (gated; access is granted
automatically after accepting the terms). It contains O-Voxel latents for **1,433,828** real assets plus the **481,995** BLIP3D-Synthetic assets (sparse structure
64³ + shape 512³) and PBR material latents for **1,031,447** of them, together with quality scores, captions and the
training / evaluation splits (about 875 GB). No original meshes are redistributed.

| Source | Geometry latents | Material latents |
| :--- | ---: | ---: |
| **BLIP3D-Real-Sketchfab** (`SketchfabV1/`) 🆕 | 349,393 | 286,160 |
| **BLIP3D-Real-SWH** (`SWH/`) 🆕 | 296,935 | 207,418 |
| **BLIP3D-Synthetic** (`Synthetic/`, with generated source images) 🆕 | 481,995 | 481,993 |
| TexVerse (`TexVerse/`, re-processed) | 494,287 | 386,955 |
| Objaverse-XL GitHub (`ObjaverseXL_github/`) | 227,687 | 107,931 |
| Objaverse-XL Sketchfab (`ObjaverseXL_sketchfab/`) | 55,264 | 34,319 |
| HSSD / ABO / Toys4k | 10,262 | 8,664 |

Each source is a folder with tar shards per latent type (`ss_latents/`, `shape_latents/`, `pbr_latents/`; one
`<sha256>.npz` per asset) and an `index.parquet` mapping every asset to its shards and scores:

```python
from huggingface_hub import hf_hub_download
import pandas as pd, tarfile, numpy as np, io

repo = "weikaih/BLIP-3D-data"
idx = pd.read_parquet(hf_hub_download(repo, "TexVerse/index.parquet", repo_type="dataset"))
row = idx.iloc[0]
shard = hf_hub_download(repo, f"TexVerse/{row.ss_shard}", repo_type="dataset")
with tarfile.open(shard) as t:
    z = np.load(io.BytesIO(t.extractfile(f"{row.sha256}.npz").read()))
```

> ⚠️ All files are derived from third-party assets. Copyright of each source asset remains with its original
> author(s) and is governed by that asset's license; the data is provided for non-commercial research use.
> The synthetic assets are generated by us. Conditioning renders of the real assets will be added later.

## 🏋️ Training

We provide the full training code and the configs of every stage. The complete reference (hyperparameters, data
format, checkpoint contents) is [docs/TRAIN.md](docs/TRAIN.md).

### 1. Data Preparation

Training reads precomputed O-Voxel latents and conditioning renders, listed in JSONL manifests with one asset per
line (`sha256`, `captions`, `ss_latent_64`, `shape_latent_512`, `pbr_latent_512`, `renders_dir`).

> 📂 The [data toolkit](data_toolkit/README.md) turns a folder of meshes into latents, renders, quality scores,
> captions and the manifest, on one machine or a cluster. The manifest fields and the task mixture
> (`configs/data/*.yaml`) are described in [docs/TRAIN.md](docs/TRAIN.md#data).

### 2. Running Training

Every run is one YAML file in `configs/train/`, launched with `tools/train.py` under `torchrun` on every node:

```sh
torchrun --nnodes 4 --nproc_per_node 8 --node_rank $RANK --master_addr $HOST --master_port 29500 \
    tools/train.py configs/train/s2_ss.yaml
```

* `config`: the training config.
* `--set key.sub=value ...`: override any config field, e.g. `--set compute.per_gpu_bs=4 compute.nodes=2`.
* `--dry-run`: build the model and the data and run no step. Use it to check paths and manifests first.

Training resumes automatically from the latest checkpoint in the output directory. All stages use an effective
batch of 256: `compute.nodes × 8 × compute.per_gpu_bs` must divide 256, and gradient accumulation makes up the rest.

To see where a step spends its time and what each optimisation buys on your hardware, run
`python tools/throughput.py configs/train/s2_shape.yaml`; see [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

### Stage 1: Connector Warm-up

The O-Voxel flows stay frozen and only the connector is trained, once per flow (26k steps, LR 1e-4):

```sh
torchrun ... tools/train.py configs/train/s1_ss.yaml      # sparse structure
torchrun ... tools/train.py configs/train/s1_shape.yaml   # shape
torchrun ... tools/train.py configs/train/s1_tex.yaml     # material
```

### Stage 2: Full Fine-tuning

Everything is trained, starting from the Stage 1 EMA at 20k steps (106k steps, LR 2e-5):

```sh
torchrun ... tools/train.py configs/train/s2_ss.yaml
torchrun ... tools/train.py configs/train/s2_shape.yaml
torchrun ... tools/train.py configs/train/s2_tex.yaml
```

The sparse-structure flow with the ROAD loss needs about 135 GB per GPU at batch 8, so its config runs at batch 4
on four nodes.

### Stage 3: Unified Model

The three Stage 2 models are joined into one and trained together (32k steps, LR 2e-5):

```sh
torchrun ... tools/train.py configs/train/s3_unify.yaml
```


## 📏 Evaluation

`tools/bench.py` reads a benchmark manifest and writes one asset per case; `tools/readout.py` gives a quick
sparse-structure score for following a training run. Manifest format and all options are in
[docs/EVAL.md](docs/EVAL.md).

```sh
# image-to-3D with the three flows
python tools/bench.py --manifest test200.jsonl --output out/image --mode image --separate SS_CKPT SHAPE_CKPT TEX_CKPT

# text-to-3D with the unified model
python tools/bench.py --manifest test200.jsonl --output out/text --mode text --unified UNIFIED_CKPT

# sparse-structure readout of a checkpoint
python tools/readout.py SS_CKPT --n 24 --out readout.json
```

Scoring (Shape-GT, Texture-GT, HY3D-Bench and standardized E2E metrics) is in [benchmark/](benchmark/README.md);
the inputs and reference assets of blip3d-test200 and blip3d-val200 are in
[weikaih/BLIP-3D-data](https://huggingface.co/datasets/weikaih/BLIP-3D-data/tree/main/benchmark).

```sh
bash benchmark/setup.sh
bash benchmark/score_test200.sh --data BLIP-3D-data/benchmark/test200 --results runs/test200 \
    --model blip3d=out/image:zup --gpus 0,1   # env/python options: benchmark/README.md
```


## ⚖️ License

BLIP-3D project code is released under the [Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](LICENSE.txt). The pinned TRELLIS.2 submodule and
vendored ROAD/Uni3D code retain their own licenses and notices; see [Third-Party Notices](THIRD_PARTY_NOTICES.md).
External encoder and teacher weights are obtained from their original providers.


## 📜 Citation

```bibtex
@article{huang2026blip3d,
  title   = {BLIP-3D: Fully Open Recipe and Data for Unified Text-to-3D and Image-to-3D Generation},
  author  = {Huang, Weikai and Yan, An and Yang, Luyu and Zhang, Jieyu and Ma, Ziqi and Li, Sijun and
             Darlington, Jared and Chen, Hongqiao and Chen, Bohao and Zheng, Chenhao and Zhang, Letian and
             Savarese, Silvio and Gkioxari, Georgia and Ren, Zhongzheng and Krishna, Ranjay and Chen, Zeyuan and Xu, Ran},
  journal = {arXiv preprint arXiv:2612.04855},
  year    = {2026}
}
```
