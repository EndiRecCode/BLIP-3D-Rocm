# Copyright (c) 2026, Salesforce, Inc.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""BLIP-3D demo: image, multi-image or text to a PBR-textured 3D asset.

    python app.py --separate SS_CKPT SHAPE_CKPT TEX_CKPT [--port 7860] [--share]

The result is shown in an interactive <model-viewer> lit by HDRI environments (neon, studio, forest, sunset,
courtyard; AgX tone mapping) and offered as a GLB.
"""
from __future__ import annotations

import argparse
import html
import os
import shutil
import tempfile
import threading
import time
import uuid

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import numpy as np
from PIL import Image

from blip3d.utils import backend

backend.setup("eval")

import gradio as gr  # noqa: E402
import torch  # noqa: E402

from blip3d.cond import prep as P  # noqa: E402
from dataclasses import replace  # noqa: E402

from blip3d.infer.cascade import run_cascade, run_cascade_1024  # noqa: E402
from blip3d.infer.export import decode  # noqa: E402
from blip3d.infer.pipeline import Pipeline  # noqa: E402
from blip3d.infer.presets import preset_for  # noqa: E402
from blip3d.models.flows import load_tower  # noqa: E402

MAX_SEED = 2**31 - 1
OUT_ROOT = os.path.join(tempfile.gettempdir(), "blip3d_demo")
EXAMPLE_PROMPTS = [
    "a retro film camera with a leather strap and chrome dials",
    "a carved wooden owl with large amber eyes and detailed feathers",
    "an antique gramophone with a large brass horn and a walnut cabinet",
    "a chrome espresso machine with wooden handles and a brass pressure gauge",
    "a vintage mint-green typewriter with round ivory keys",
    "a wooden treasure chest with iron bands, overflowing with gold coins",
    "a wooden pirate ship with white sails and a carved figurehead",
    "a worn brown leather hiking boot with red laces",
]
_IMG_EXTS = (".png", ".jpg", ".jpeg", ".webp")
DEFAULT_EXPORT = (200_000, 2048, True)

PIPE: Pipeline | None = None
# Training renders: 1024 px, object long side ~53% of the frame (val200 median; p10-p90 0.40-0.59).
# Qwen reads the full frame, so the demo matches that framing; DINO alpha-crops either way.
FILL, PREP_SIZE = 0.55, 1024


class Notice(Exception):
    """A message for the user (missing input, model loading), shown as a toast, not as an error on the outputs."""
REMBG = None
LOCK = threading.Lock()


# ── inputs ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def _rembg(img: Image.Image) -> Image.Image:
    global REMBG
    if REMBG is None:
        from transformers import AutoModelForImageSegmentation
        REMBG = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).cuda().eval()
    from torchvision import transforms
    tf = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    rgb = img.convert("RGB")
    with torch.no_grad():
        p = next(REMBG.parameters())  # BiRefNet may load in fp16 (config dtype): match its device and dtype
        pred = REMBG(tf(rgb).unsqueeze(0).to(p.device, p.dtype))[-1].float().sigmoid()[0, 0].cpu()
    mask = transforms.ToPILImage()(pred).resize(rgb.size)
    out = rgb.copy()
    out.putalpha(mask)
    return out


def preprocess(img: Image.Image | None) -> Image.Image | None:
    """RGBA, object centred on a square canvas (the framing of the training renders). Keeps a given alpha."""
    if img is None:
        return None
    if max(img.size) > 1024:
        s = 1024 / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.Resampling.LANCZOS)
    a = np.array(img.convert("RGBA"))[..., 3]
    img = img.convert("RGBA") if (img.mode == "RGBA" and (a < 255).any()) else _rembg(img)
    a = np.array(img)[..., 3]
    ys, xs = np.nonzero(a > 0.8 * 255)
    if len(xs) == 0:
        raise Notice("No object found in the image.")
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = int(max(x1 - x0, y1 - y0) / FILL)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(img.crop((x0, y0, x1 + 1, y1 + 1)), (side // 2 - (cx - x0), side // 2 - (cy - y0)))
    return canvas.resize((PREP_SIZE, PREP_SIZE), Image.Resampling.LANCZOS)


# ── viewer ──────────────────────────────────────────────────────────────────────────────────────────────────────────
EMPTY_VIEWER = """
<div class="viewer empty"><div class="hint">
  <svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.2"
       stroke-linejoin="round"><path d="M12 2 3 7v10l9 5 9-5V7z"/><path d="m3 7 9 5 9-5M12 12v10"/></svg>
  <p>Your 3D asset will appear here</p></div></div>"""


def viewer_html(glb: str) -> str:
    src = "/gradio_api/file=" + html.escape(glb)
    env = lambda k: "/gradio_api/file=" + html.escape(os.path.join(ENV_DIR, f"{k}.hdr"))
    btns = "".join(f'<button class="env-btn{" on" if i == 0 else ""}" onclick="b3dEnv(this, \'{env(k)}\')">{k}</button>'
                   for i, k in enumerate(HDRIS))
    return f"""
<div class="viewer lit">
  <model-viewer src="{src}" camera-controls auto-rotate auto-rotate-delay="1500" rotation-per-second="20deg"
     environment-image="{env(HDRIS[0])}" tone-mapping="agx" exposure="1.0" shadow-intensity="0.75" shadow-softness="0.85"
     interaction-prompt="none" loading="eager" camera-orbit="35deg 72deg auto"
     style="width:100%;height:100%;background:radial-gradient(ellipse 85% 65% at 50% 42%, rgba(255,255,255,0.03) 0%, rgba(0,0,0,0) 70%), linear-gradient(105deg, #0b2329 0%, #090b0f 48%, #26120c 100%)">
  </model-viewer>
  <div class="env-row">{btns}</div>
</div>"""


# Default "neon" HDRI matches the BLIP-3D teaser / demo-video softbox stage (teal-left, warm-right, top softbox,
# lilac rim, front fill), followed by TRELLIS.2's studio / forest / sunset / courtyard HDRIs.
HDRIS = ("neon", "studio", "forest", "sunset", "courtyard")
ENV_DIR = os.path.join(OUT_ROOT, "env")


def _build_neon_hdr(studio_bgr: np.ndarray) -> np.ndarray:
    """Synthesize a linear float32 equirectangular HDRI matching BLIP-3D's Cycles demo stage (blender_stage.py):
    studio.exr * 0.55 on the upper hemisphere, dark glossy floor below, teal-to-warm horizon wall, and the four
    sharp rectangular Cycles Area lights (key, rim_cool, rim_warm, fill) for crisp metallic PBR reflections."""
    h, w = studio_bgr.shape[:2]
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    v = (np.arange(h, dtype=np.float32) + 0.5) / h
    phi = (u - 0.5) * (2.0 * np.pi)
    theta = (0.5 - v) * np.pi
    ct = np.cos(theta)[:, None]
    dx = ct * np.sin(phi)[None, :]
    dy = np.sin(theta)[:, None] * np.ones((1, w), dtype=np.float32)
    dz = ct * np.cos(phi)[None, :]

    # Base studio.exr * 0.50 (blender_stage.py --hdri_strength 0.55), darkened on the lower glossy floor
    floor_atten = np.clip((dy + 0.14) / 0.18, 0.18, 1.0)
    hdr = studio_bgr.astype(np.float32) * (0.50 * floor_atten[..., None])

    # Subtle teal-left to warm-right horizon wall glow (blender_stage.py wall emission)
    wall_y = np.clip(1.0 - np.abs(dy - 0.08) / 0.28, 0.0, 1.0)
    wall_y = wall_y * wall_y * (3.0 - 2.0 * wall_y)
    wx = np.clip(dx * 1.1 + 0.5, 0.0, 1.0)
    wm = wall_y * np.where(dz < 0.0, 1.35, 0.55)
    hdr[..., 0] += wm * (0.150 * (1.0 - wx) + 0.026 * wx)  # BGR order for OpenCV
    hdr[..., 1] += wm * (0.135 * (1.0 - wx) + 0.055 * wx)
    hdr[..., 2] += wm * (0.016 * (1.0 - wx) + 0.180 * wx)

    # Exact 4 rectangular Cycles Area lights from blender_stage.py (Blender Z-up -> glTF Y-up: x, z, -y)
    origin = np.array([0.0, 0.7, 0.0], dtype=np.float32)
    lights = [
        ((-3.2, -4.0, 4.6), 620.0, 3.5, (1.00, 0.96, 0.90)),  # key
        ((-3.6,  3.4, 3.0), 520.0, 2.0, (0.55, 0.90, 1.00)),  # rim_cool
        (( 3.8,  3.2, 2.6), 520.0, 2.0, (1.00, 0.62, 0.40)),  # rim_warm
        (( 4.0, -3.0, 1.6), 130.0, 4.0, (1.00, 1.00, 1.00)),  # fill
    ]
    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    for (bx, by, bz), energy, size, (cr, cg, cb) in lights:
        P = np.array([bx, bz, -by], dtype=np.float32)
        N = origin - P
        N = N / np.linalg.norm(N)
        U = np.cross(up_ref, N)
        U = U / np.linalg.norm(U)
        V = np.cross(N, U)
        denom = dx * N[0] + dy * N[1] + dz * N[2]
        num = float(np.dot(P - origin, N))
        valid = denom < -1e-5
        t = np.where(valid, num / np.where(valid, denom, -1.0), -1.0)
        hx = origin[0] + t * dx - P[0]
        hy = origin[1] + t * dy - P[1]
        hz = origin[2] + t * dz - P[2]
        hu = hx * U[0] + hy * U[1] + hz * U[2]
        hv = hx * V[0] + hy * V[1] + hz * V[2]
        half = 0.5 * size
        feather = 0.06 * half
        eu = np.clip((half - np.abs(hu)) / feather, 0.0, 1.0)
        ev = np.clip((half - np.abs(hv)) / feather, 0.0, 1.0)
        eu = eu * eu * (3.0 - 2.0 * eu)
        ev = ev * ev * (3.0 - 2.0 * ev)
        mask = np.where(t > 0.0, eu * ev, 0.0)
        rad = (energy * 0.35) / (np.pi * size * size)
        hdr[..., 0] += mask * rad * cb
        hdr[..., 1] += mask * rad * cg
        hdr[..., 2] += mask * rad * cr
    return hdr


def _prepare_envs():
    import cv2
    import trellis2
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(trellis2.__file__))), "assets", "hdri")
    os.makedirs(ENV_DIR, exist_ok=True)
    studio_im = cv2.imread(os.path.join(src, "studio.exr"), cv2.IMREAD_UNCHANGED)
    studio = studio_im[..., :3] if studio_im is not None else np.full((512, 1024, 3), 0.12, dtype=np.float32)
    cv2.imwrite(os.path.join(ENV_DIR, "neon.hdr"), _build_neon_hdr(studio))
    for k in HDRIS:
        if k == "neon":
            continue
        cv2.imwrite(os.path.join(ENV_DIR, f"{k}.hdr"), cv2.imread(os.path.join(src, f"{k}.exr"), cv2.IMREAD_UNCHANGED)[..., :3])


# ── generation ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _preset(modality: str, knobs):
    """The default preset of this input type with the user's steps / guidance per stage (intervals stay fixed)."""
    p = preset_for(modality)
    (ss_n, ss_w, sh_n, sh_w, tx_n, tx_w) = knobs
    return replace(p, ss=replace(p.ss, steps=int(ss_n), cfg=float(ss_w)),
                   shape=replace(p.shape, steps=int(sh_n), cfg=float(sh_w)),
                   tex=replace(p.tex, steps=int(tx_n), cfg=float(tx_w)))


def _export_glb_split(mesh, path: str, alpha_thresh: int = 200, min_frac: float = 0.003, min_faces: int = 64) -> str:
    """Export a single-material Trimesh as a glTF 2.0 GLB with zero-overhead OPAQUE/BLEND primitive splitting.

    BLIP-3D predicts per-texel PBR alpha (for glass, car windows, hair cards, etc.). Setting BLEND on the whole mesh
    disables depthWrite in WebGL/Three.js (<model-viewer>), causing interior/far-side triangles to overwrite the outer
    shell. Instead, we keep opaque faces (mean sampled alpha >= alpha_thresh) in primitive 0 (OPAQUE, depthWrite=True)
    and move only genuinely translucent faces to primitive 1 (BLEND, doubleSided=True), sharing the exact same vertex
    buffers and WebP PBR textures (~500 bytes overhead).
    """
    import json
    import struct

    mat = getattr(getattr(mesh, "visual", None), "material", None)
    tex_im = getattr(mat, "baseColorTexture", None) if mat is not None else None
    if mat is None or tex_im is None:
        mesh.export(path, extension_webp=True)
        return path

    tex = np.asarray(tex_im)
    if tex.ndim != 3 or tex.shape[2] < 4:
        mat.alphaMode = "OPAQUE"
        mesh.export(path, extension_webp=True)
        return path

    f = np.asarray(mesh.faces, dtype=np.int32)
    uv = np.asarray(mesh.visual.uv, dtype=np.float32)
    th, tw = tex.shape[:2]
    f_uvs = uv[f]
    pts = np.concatenate([f_uvs, f_uvs.mean(axis=1, keepdims=True)], axis=1)  # 3 verts + centroid per face
    tu = np.clip((pts[..., 0] % 1.0) * (tw - 1), 0, tw - 1).astype(np.int32)
    tv = np.clip(((1.0 - pts[..., 1]) % 1.0) * (th - 1), 0, th - 1).astype(np.int32)
    is_trans = tex[tv, tu, 3].mean(axis=1) < alpha_thresh
    n_trans, n_total = int(is_trans.sum()), len(f)

    if n_trans < max(min_faces, int(min_frac * n_total)):
        mat.alphaMode = "OPAQUE"
        mesh.export(path, extension_webp=True)
        return path
    if n_trans == n_total:
        mat.alphaMode = "BLEND"
        mat.doubleSided = True
        mesh.export(path, extension_webp=True)
        return path

    mat.alphaMode = "OPAQUE"
    glb_bytes = mesh.export(file_type="glb", extension_webp=True)
    magic, _, _ = struct.unpack_from("<III", glb_bytes, 0)
    j_len, j_type = struct.unpack_from("<II", glb_bytes, 12)
    if magic != 0x46546C67 or j_type != 0x4E4F534A:
        with open(path, "wb") as fp:
            fp.write(glb_bytes)
        return path
    gltf = json.loads(glb_bytes[20:20 + j_len].decode("utf-8"))
    b_off = 20 + j_len
    b_len, _ = struct.unpack_from("<II", glb_bytes, b_off)
    bin_data = bytearray(glb_bytes[b_off + 8:b_off + 8 + b_len])
    while len(bin_data) % 4 != 0:
        bin_data.append(0)

    prim0 = gltf["meshes"][0]["primitives"][0]
    orig_idx_acc = gltf["accessors"][prim0["indices"]]
    comp_type = orig_idx_acc["componentType"]
    dtype = np.uint32 if comp_type == 5125 else np.uint16
    op_faces = np.ascontiguousarray(f[~is_trans], dtype=dtype).reshape(-1)
    tr_faces = np.ascontiguousarray(f[is_trans], dtype=dtype).reshape(-1)
    op_bytes, tr_bytes = op_faces.tobytes(), tr_faces.tobytes()

    orig_bv = gltf["bufferViews"][orig_idx_acc["bufferView"]]
    base_off = orig_bv["byteOffset"]
    if len(op_bytes) + len(tr_bytes) <= orig_bv["byteLength"] and (base_off + len(op_bytes)) % 4 == 0:
        bin_data[base_off:base_off + len(op_bytes)] = op_bytes
        tr_off = base_off + len(op_bytes)
        bin_data[tr_off:tr_off + len(tr_bytes)] = tr_bytes
        orig_bv["byteLength"] = len(op_bytes)
    else:
        bin_data[base_off:base_off + len(op_bytes)] = op_bytes
        orig_bv["byteLength"] = len(op_bytes)
        while len(bin_data) % 4 != 0:
            bin_data.append(0)
        tr_off = len(bin_data)
        bin_data.extend(tr_bytes)
        while len(bin_data) % 4 != 0:
            bin_data.append(0)

    orig_idx_acc["count"] = int(op_faces.size)
    orig_idx_acc["min"] = [int(op_faces.min())]
    orig_idx_acc["max"] = [int(op_faces.max())]

    tr_bv_idx = len(gltf["bufferViews"])
    gltf["bufferViews"].append({"buffer": 0, "byteOffset": tr_off, "byteLength": len(tr_bytes), "target": 34963})
    tr_acc_idx = len(gltf["accessors"])
    gltf["accessors"].append({
        "bufferView": tr_bv_idx, "componentType": comp_type, "count": int(tr_faces.size),
        "type": "SCALAR", "min": [int(tr_faces.min())], "max": [int(tr_faces.max())],
    })

    mat0 = gltf["materials"][0]
    mat0["alphaMode"] = "OPAQUE"
    mat1 = json.loads(json.dumps(mat0))
    mat1["alphaMode"] = "BLEND"
    mat1["doubleSided"] = True
    mat1["name"] = "translucent"
    mat1_idx = len(gltf["materials"])
    gltf["materials"].append(mat1)
    gltf["meshes"][0]["primitives"].append({
        "attributes": dict(prim0["attributes"]), "indices": tr_acc_idx,
        "material": mat1_idx, "mode": prim0.get("mode", 4),
    })
    gltf["buffers"][0]["byteLength"] = len(bin_data)

    j_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(j_bytes) % 4 != 0:
        j_bytes += b" "
    total_len = 12 + 8 + len(j_bytes) + 8 + len(bin_data)
    with open(path, "wb") as fp:
        fp.write(struct.pack("<III", 0x46546C67, 2, total_len))
        fp.write(struct.pack("<II", len(j_bytes), 0x4E4F534A))
        fp.write(j_bytes)
        fp.write(struct.pack("<II", len(bin_data), 0x004E4942))
        fp.write(bin_data)
    return path


def _export(mw, path: str, faces: int, tex: int, remesh: bool) -> str:
    """GLB for the viewer. remesh=True as in the TRELLIS.2 demo: the decoded surface is open in places (~1e5 boundary
    edges after plain decimation, 0 after the dual-contouring remesh), at the price of rounding off the thinnest strands."""
    import o_voxel
    glb = o_voxel.postprocess.to_glb(
        vertices=mw.vertices, faces=mw.faces, attr_volume=mw.attrs, coords=mw.coords, attr_layout=mw.layout,
        voxel_size=mw.voxel_size, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], decimation_target=int(faces),
        texture_size=int(tex), remesh=bool(remesh), remesh_band=1, remesh_project=0, verbose=False)
    return _export_glb_split(glb, path)


def _prune_outputs(max_keep: int = 24):
    """Keep disk usage bounded on long-running Spaces without touching the shared HDRI env folder."""
    try:
        entries = [os.path.join(OUT_ROOT, n) for n in os.listdir(OUT_ROOT) if n != "env"]
        dirs = [p for p in entries if os.path.isdir(p)]
        if len(dirs) > max_keep:
            dirs.sort(key=os.path.getmtime)
            for p in dirs[:-max_keep]:
                shutil.rmtree(p, ignore_errors=True)
    except OSError:
        pass


def _run(prep, seed: int, req: gr.Request | None, knobs=None, export=DEFAULT_EXPORT,
         resolution: str = "512³", prep_1024=None):
    if PIPE is None:
        raise Notice("The model is still loading. Try again in a minute.")
    use_1024 = str(resolution).startswith("1024")
    if use_1024 and ("shape_1024" not in PIPE.towers or "tex_1024" not in PIPE.towers):
        raise Notice("1024³ checkpoints are not loaded on this server. Switch to 512³.")
    _prune_outputs()
    d = os.path.join(OUT_ROOT, uuid.uuid4().hex[:12])
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    with LOCK:
        preset = preset_for(prep["modality"]) if knobs is None else _preset(prep["modality"], knobs)
        record = PIPE.encoder.encode([prep])[0]
        if use_1024:
            rec_hr = PIPE.encoder.encode([prep_1024])[0] if prep_1024 is not None else record
            lat = run_cascade_1024(PIPE.towers, PIPE.dec, PIPE.stats, record, rec_hr, preset,
                                   seed=int(seed), resolution=1024)
        else:
            lat = run_cascade(PIPE.towers, PIPE.dec, PIPE.stats, record, preset, seed=int(seed))
        if lat.coords.shape[0] == 0:
            raise Notice("The model produced an empty structure. Try another seed.")
        mw = decode(PIPE.dec.shape, PIPE.dec.tex, lat)
        glb = _export(mw, os.path.join(d, "asset.glb"), *export)
        n_faces = int(mw.faces.shape[0]); del mw
        torch.cuda.empty_cache()
    secs = time.time() - t0
    tag = "1024³" if use_1024 else "512³"
    status = f"Generated ({tag}) in {secs:.0f} s · seed {int(seed)} · {min(n_faces, int(export[0])):,} faces, {int(export[1])} px textures"
    return viewer_html(glb), gr.update(value=glb, interactive=True), status


def gen_image(img, seed, randomize, request: gr.Request, knobs=None, export=DEFAULT_EXPORT, resolution: str = "512³"):
    if img is None:
        raise Notice("Upload an image first.")
    seed = np.random.randint(0, MAX_SEED) if randomize else seed
    prep = P.prep_render(img, qwen_path=PIPE.qwen)
    prep_1024 = P.prep_render(img, qwen_path=PIPE.qwen, dino_size=1024) if str(resolution).startswith("1024") else None
    return (*_run(prep, seed, request, knobs, export, resolution=resolution, prep_1024=prep_1024), seed)


def _is_prepped_rgba(img: Image.Image) -> bool:
    return img.size == (PREP_SIZE, PREP_SIZE) and img.mode == "RGBA" and bool((np.array(img)[..., 3] < 255).any())


def _gallery_path(g):
    if isinstance(g, (tuple, list)):
        g = g[0]
    if isinstance(g, dict):
        g = g.get("path") or (g.get("image") or {}).get("path") or g.get("url")
    return g


def _discover_examples(examples_dir: str | None):
    """Return (image_paths, multiview_sets) from either a structured folder (`image/`, `multiview/<name>/`)
    or a flat folder of images."""
    if not examples_dir or not os.path.isdir(examples_dir):
        return [], []
    img_root = os.path.join(examples_dir, "image")
    if os.path.isdir(img_root):
        img_ex = sorted(os.path.join(img_root, f) for f in os.listdir(img_root)
                        if f.lower().endswith(_IMG_EXTS) and not f.startswith("."))[:12]
    else:
        img_ex = sorted(os.path.join(examples_dir, f) for f in os.listdir(examples_dir)
                        if os.path.isfile(os.path.join(examples_dir, f)) and f.lower().endswith(_IMG_EXTS))[:12]
    mv_ex = []
    mv_root = os.path.join(examples_dir, "multiview")
    if os.path.isdir(mv_root):
        for sub in sorted(os.listdir(mv_root)):
            sd = os.path.join(mv_root, sub)
            if not os.path.isdir(sd):
                continue
            views = sorted(os.path.join(sd, f) for f in os.listdir(sd)
                           if f.lower().endswith(_IMG_EXTS) and not f.startswith("thumb"))
            if 2 <= len(views) <= 4:
                thumb = os.path.join(sd, "thumb.png")
                mv_ex.append((thumb if os.path.isfile(thumb) else views[0], views))
    return img_ex, mv_ex


def gen_multi(gallery, seed, randomize, request: gr.Request, knobs=None, export=DEFAULT_EXPORT, resolution: str = "512³"):
    imgs = []
    for g in (gallery or []):
        im = Image.open(_gallery_path(g))
        imgs.append(im if _is_prepped_rgba(im) else preprocess(im))
    if not 2 <= len(imgs) <= 4:
        raise Notice("Upload two to four views of the same object.")
    seed = np.random.randint(0, MAX_SEED) if randomize else seed
    prep = P.prep_renders(imgs, qwen_path=PIPE.qwen)
    return (*_run(prep, seed, request, knobs, export, resolution=resolution), seed)


def gen_text(prompt, seed, randomize, request: gr.Request, knobs=None, export=DEFAULT_EXPORT, resolution: str = "512³"):
    if not prompt or not prompt.strip():
        raise Notice("Write a prompt first.")
    seed = np.random.randint(0, MAX_SEED) if randomize else seed
    prep = P.prep_text(prompt.strip(), qwen_path=PIPE.qwen, template=0)
    return (*_run(prep, seed, request, knobs, export, resolution=resolution), seed)


# ── page ────────────────────────────────────────────────────────────────────────────────────────────────────────────
HEAD = """
<script type="module" src="https://cdn.jsdelivr.net/npm/@google/model-viewer@3.5.0/dist/model-viewer.min.js"></script>
<script>
document.documentElement.classList.add('dark');
document.addEventListener('DOMContentLoaded', () => document.body.classList.add('dark'));
function b3dEnv(btn, url) {
  const box = btn.closest('.viewer'); box.querySelector('model-viewer').environmentImage = url;
  box.querySelectorAll('.env-btn').forEach(b => b.classList.toggle('on', b === btn));
}
</script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Tilt+Neon&family=Inter+Tight:wght@400;500;600&family=JetBrains+Mono:wght@400&display=swap" rel="stylesheet">
"""

CSS = """
:root, .dark {
  --ink:#f1f4f9; --muted:#98a3b8; --line:rgba(255,255,255,0.10);
  --panel:rgba(16,20,29,0.84); --panel-solid:#10141d; --ground:#07090d;
  --teal:#38d9e8; --coral:#ff7b54; --accent:#38d9e8;
  --body-background-fill:#07090d !important;
  --background-fill-primary:#10141d !important;
  --background-fill-secondary:#0b0e15 !important;
  --block-background-fill:rgba(16,20,29,0.84) !important;
  --block-border-color:rgba(255,255,255,0.10) !important;
  --body-text-color:#f1f4f9 !important;
  --body-text-color-subdued:#98a3b8 !important;
  --block-label-text-color:#cbd5e1 !important;
  --input-background-fill:#0b0e15 !important;
  --input-border-color:rgba(255,255,255,0.14) !important;
  --border-color-primary:rgba(255,255,255,0.10) !important;
}
html, body, .gradio-container {
  background:
    radial-gradient(60% 45% at 12% 8%, rgba(56, 217, 232, 0.13), transparent 65%),
    radial-gradient(55% 45% at 88% 12%, rgba(255, 123, 84, 0.11), transparent 65%),
    radial-gradient(50% 40% at 50% 65%, rgba(120, 100, 255, 0.06), transparent 70%),
    #07090d !important;
  background-attachment: fixed !important;
  color: var(--ink) !important;
  font-family: 'Inter Tight', system-ui, sans-serif !important;
}
.gradio-container { max-width: 1240px !important; margin: 0 auto !important; padding: 28px 20px 40px !important; }
footer { display: none !important; }
#hdr { display:flex; align-items:baseline; justify-content:space-between; gap:16px; flex-wrap:wrap;
       padding: 4px 2px 22px; border-bottom: 1px solid var(--line); margin-bottom: 22px; }
#hdr h1 { font-family: 'Tilt Neon', 'Inter Tight', sans-serif; font-size: 32px; font-weight: 400;
          letter-spacing: 0.02em; margin: 0; }
#hdr .neon-blip { color: #ffe3f3; text-shadow: 0 0 6px rgba(255, 68, 172, 0.9), 0 0 18px rgba(255, 68, 172, 0.55); }
#hdr .neon-3d { color: #ddfaff; text-shadow: 0 0 6px rgba(44, 224, 255, 0.9), 0 0 18px rgba(44, 224, 255, 0.55); }
#hdr p { color: var(--muted); margin: 6px 0 0; font-size: 14.5px; }
#hdr .links a { color: var(--muted); font-size: 13.5px; text-decoration: none; margin-left: 18px; transition: color .18s; }
#hdr .links a:hover { color: var(--teal); }
.card { background: var(--panel) !important; border: 1px solid var(--line) !important; border-radius: 16px !important;
        padding: 18px !important; box-shadow: 0 12px 40px rgba(0,0,0,0.35) !important; backdrop-filter: blur(12px); }
#gen { background: linear-gradient(135deg, #38d9e8 0%, #6ea8ff 52%, #ff7b54 100%) !important;
       color: #07090d !important; border: none !important; border-radius: 10px !important;
       font-weight: 600 !important; font-size: 15px !important; height: 46px;
       box-shadow: 0 0 22px rgba(56, 217, 232, 0.28) !important; }
#gen:hover { filter: brightness(1.08); }
.viewer { height: 560px; border-radius: 12px; overflow: hidden; border: 1px solid var(--line);
          background: radial-gradient(ellipse 85% 65% at 50% 42%, rgba(255,255,255,0.035) 0%, rgba(0,0,0,0) 70%),
                      linear-gradient(108deg, #0a2228 0%, #090b10 48%, #25120c 100%); }
.viewer.empty { display:flex; align-items:center; justify-content:center; color: var(--muted); }
.viewer .hint { text-align:center; } .viewer .hint p { margin-top: 10px; font-size: 14px; }
#note p { font-size: 12.5px; color: var(--muted); margin: 2px 0 0; }
#status { font-family: 'JetBrains Mono', monospace; font-size: 12.5px; color: var(--muted); min-height: 20px; }
#status textarea, #status input { background: transparent !important; border: none !important; box-shadow:none !important;
       font-family: 'JetBrains Mono', monospace !important; font-size: 12.5px !important; color: var(--muted) !important; padding: 0 !important; }
.tab-nav button { font-weight: 500 !important; color: var(--muted) !important; }
.tab-nav button.selected { color: var(--ink) !important; border-color: var(--teal) !important; }
.viewer.lit { position: relative; background: #000; }
.env-row { position: absolute; left: 0; right: 0; bottom: 14px; display: flex; gap: 8px; justify-content: center; }
.env-btn { font: 500 12.5px 'Inter Tight', sans-serif; text-transform: capitalize; color: #cfd2d8; background: rgba(255,255,255,.08);
           border: 1px solid rgba(255,255,255,.18); border-radius: 999px; padding: 4px 12px; cursor: pointer; }
.env-btn:hover { background: rgba(255,255,255,.16); } .env-btn.on { color: #000; background: #fff; border-color: #fff; }
.gallery-item img, .samples img { background: radial-gradient(circle, #222836 0%, #141822 100%); border-radius: 6px; }
#mv-gal .grid-wrap { padding: 38px 8px 8px !important; scrollbar-width: thin; scrollbar-color: #3a3f4b transparent; }
#mv-gal .grid-container { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; gap: 8px !important; }
#mv-gal .thumbnail-item { aspect-ratio: 1 / 1; }
@media (max-width: 820px) { .viewer { height: 400px; } }
"""


def _theme():
    return gr.themes.Base(primary_hue="blue", neutral_hue="slate", radius_size="lg",
                          font=[gr.themes.GoogleFont("Inter Tight"), "system-ui", "sans-serif"])


def build(examples_dir: str | None, *, has_1024: bool = False):
    img_ex, mv_ex = _discover_examples(examples_dir)
    img_examples = mv_ds = None
    with gr.Blocks(title="BLIP-3D", analytics_enabled=False) as demo:  # gradio 6: theme/css/head go to launch()
        gr.HTML("""<div id="hdr"><div><h1><span class="neon-blip">BLIP</span><span class="neon-3d">-3D</span></h1>
          <p>One model for 512³ &amp; 1024³ image, multi-image and text to 3D, with full PBR materials.</p></div>
          <div class="links"><a href="https://weikaih04.github.io/blip3d/" target="_blank">Project</a>
          <a href="https://arxiv.org/abs/2612.04855" target="_blank">Paper</a>
          <a href="https://github.com/SalesforceAIResearch/BLIP-3D" target="_blank">Code</a>
          <a href="https://huggingface.co/datasets/weikaih/BLIP-3D-data" target="_blank">Data</a></div></div>""")
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_classes="card"):
                mode = gr.State("image")
                with gr.Tabs() as tabs:
                    with gr.Tab("Image", id="image") as t_img:
                        img = gr.Image(label="Input image", type="pil", image_mode="RGBA", height=320,
                                       sources=["upload", "clipboard"])
                        if img_ex:
                            img_examples = gr.Examples(img_ex, inputs=[img], examples_per_page=12, label="Examples")
                    with gr.Tab("Multi-view", id="multi") as t_mv:
                        gal = gr.Gallery(label="2 to 4 views, any order, no camera poses", type="filepath",
                                         columns=2, rows=2, height=340, object_fit="contain",
                                         elem_id="mv-gal", interactive=True)
                        if mv_ex:
                            mv_ds = gr.Dataset(
                                label="Examples",
                                components=[gr.Image(render=False, type="filepath")],
                                samples=[[thumb] for thumb, _ in mv_ex],
                                type="index",
                                layout="gallery",
                                samples_per_page=12,
                            )
                    with gr.Tab("Text", id="text") as t_txt:
                        txt = gr.Textbox(label="Prompt", lines=4, placeholder="Describe one object…")
                        txt_examples = gr.Examples([[p] for p in EXAMPLE_PROMPTS], inputs=[txt], label="Examples")
                res = gr.Radio(["512³", "1024³"], value="1024³" if has_1024 else "512³",
                               label="Resolution", visible=has_1024)
                with gr.Accordion("Settings", open=False):
                    with gr.Row():
                        seed = gr.Slider(0, MAX_SEED, value=0, step=1, label="Seed")
                        rnd = gr.Checkbox(value=False, label="Random seed")
                    knobs = []
                    for stage, key in (("Structure", "ss"), ("Geometry", "shape"), ("Material", "tex")):
                        d = getattr(preset_for("i1"), key)
                        with gr.Row():
                            knobs.append(gr.Slider(4, 50, value=d.steps, step=1, label=f"{stage} · steps"))
                            knobs.append(gr.Slider(0, 15, value=d.cfg, step=0.5, label=f"{stage} · guidance"))
                    with gr.Row():
                        faces = gr.Slider(100_000, 1_000_000, value=DEFAULT_EXPORT[0], step=50_000, label="Export · mesh faces")
                        texres = gr.Radio([1024, 2048, 4096], value=DEFAULT_EXPORT[1], label="Export · texture size")
                        remesh = gr.Checkbox(DEFAULT_EXPORT[2], label="Remesh (closes holes; off keeps the thinnest parts but leaves holes)")
                    gr.Markdown("Defaults follow the input type. Guidance windows stay fixed.", elem_id="note")
                go = gr.Button("Generate", elem_id="gen")
            with gr.Column(scale=7, elem_classes="card"):
                view = gr.HTML(EMPTY_VIEWER)
                with gr.Row():
                    status = gr.Textbox(show_label=False, interactive=False, elem_id="status", container=False, scale=4)
                    dl = gr.DownloadButton("Download GLB", interactive=False, size="sm", scale=1, variant="secondary")

        def on_upload(i):
            try:
                return preprocess(i)
            except Notice as e:
                gr.Warning(str(e))
                return gr.update()

        img.upload(on_upload, inputs=[img], outputs=[img])
        if img_examples is not None:
            img_examples.dataset.select(lambda: (0, False), outputs=[seed, rnd])
        if mv_ds is not None:
            def _pick_mv(ev: gr.SelectData):
                return mv_ex[int(ev.index)][1], 0, False
            mv_ds.select(_pick_mv, outputs=[gal, seed, rnd])
        txt_examples.dataset.select(lambda: (0, False), outputs=[seed, rnd])

        def defaults(m):
            p = preset_for("t" if m == "text" else "i1")
            return [m] + [v for st in (p.ss, p.shape, p.tex) for v in (st.steps, st.cfg)]

        t_img.select(lambda: defaults("image"), outputs=[mode, *knobs])
        t_mv.select(lambda: defaults("multi"), outputs=[mode, *knobs])
        t_txt.select(lambda: defaults("text"), outputs=[mode, *knobs])

        def dispatch(m, i, g, t, res_val, s, r, k1, k2, k3, k4, k5, k6, nf, tr, rm, request: gr.Request):
            kn, ex = (k1, k2, k3, k4, k5, k6), (nf, tr, rm)
            try:
                if PIPE is None:
                    raise Notice("The model is still loading. Try again in a minute.")
                if m == "image":
                    return gen_image(i if (i is None or _is_prepped_rgba(i)) else preprocess(i), s, r, request, kn, ex, res_val)
                if m == "multi":
                    return gen_multi(g, s, r, request, kn, ex, res_val)
                return gen_text(t, s, r, request, kn, ex, res_val)
            except Notice as e:
                gr.Warning(str(e))
                return gr.update(), gr.update(), str(e), gr.update()

        demo.load(lambda: "Model is loading, a few minutes after a restart" if PIPE is None else "Ready",
                  outputs=status)
        go.click(lambda rv: (f"Generating ({rv})… about 1–2 minutes" if str(rv).startswith("1024") else "Generating… about a minute",
                             gr.update(interactive=False)), inputs=[res], outputs=[status, dl]).then(
            dispatch, inputs=[mode, img, gal, txt, res, seed, rnd, *knobs, faces, texres, remesh], outputs=[view, dl, status, seed],
            concurrency_limit=1)
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--separate", nargs=3, metavar=("SS", "SHAPE", "TEX"), required=True)
    ap.add_argument("--cascade-1024", nargs=2, metavar=("SHAPE_1024", "TEX_1024"), default=None,
                    help="optional 1024³ shape & texture checkpoints to enable the 1024³ resolution toggle")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--examples", default=None, help="folder of example images")
    a = ap.parse_args()
    global PIPE
    shutil.rmtree(OUT_ROOT, ignore_errors=True)
    os.makedirs(OUT_ROOT, exist_ok=True)
    _prepare_envs()
    # Start the server before loading the weights: gradio gives its server thread 5 s to come up, which a process
    # busy loading ~10 GB from a network filesystem can miss.
    demo = build(a.examples, has_1024=bool(a.cascade_1024)).queue(max_size=20)
    demo.launch(server_name="0.0.0.0", server_port=a.port, share=a.share, allowed_paths=[OUT_ROOT] + ([os.path.abspath(a.examples)] if a.examples else []), footer_links=["gradio", "settings"],
                theme=_theme(), css=CSS, head=HEAD, prevent_thread_lock=True)
    PIPE = Pipeline.separate(*a.separate)
    if a.cascade_1024:
        PIPE.towers["shape_1024"] = load_tower("shape", a.cascade_1024[0], device=PIPE.device, layout="released", resolution=1024)
        PIPE.towers["tex_1024"] = load_tower("tex", a.cascade_1024[1], device=PIPE.device, layout="released", resolution=1024)
    print("MODEL_READY", flush=True)
    demo.block_thread()


if __name__ == "__main__":
    main()
