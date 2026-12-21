#!/usr/bin/env python3
"""MI300-series/gfx942 smoke test for an installed nvdiffrast HIP fork.

Run: python tools/rocm_nvdiffrast_probe.py
No weights, downloads, installs, or changes to the BLIP exporter. Exit 0: tested
fixture passed; 1: GPU operation or comparison failed; 2: prerequisites missing.
"""
import json
from importlib import metadata
import sys

import numpy as np


HEIGHT, WIDTH = 128, 160
TOL = 1e-3


def fixture():
    """Two overlapping depth layers + 64 asymmetric near triangles, no clipping."""
    pixels = [[(6, 9), (133, 18), (54, 118)], [(22, 16), (154, 34), (93, 120)]]
    depth = [-0.16, 0.48]  # Submit the foreground first, not last.
    for row in range(8):
        for col in range(8):
            x, y = 2 + 19 * col, 2 + 15 * row
            pixels.append([(x + 1, y), (x + 14 - row % 3, y + 2),
                           (x + 2 + col % 4, y + 12 - col % 2)])
            depth.append(-0.74)
    n = len(pixels)
    ndc_xy = np.asarray(pixels, dtype=np.float64) * (2 / np.array([WIDTH, HEIGHT])) - 1
    w = np.array([0.75, 1.75, 1.1])
    pos = np.ones((n, 3, 4))
    pos[..., :2] = ndc_xy
    pos[..., 2] = np.asarray(depth)[:, None] + np.array([-0.04, 0.07, 0.02])
    pos *= w[None, :, None]
    tri = np.arange(n * 3, dtype=np.int32).reshape(n, 3)
    attr = np.random.default_rng(42).uniform(-1, 1, (n * 3, 3))
    return pos.reshape(-1, 4).astype(np.float32), tri, attr.astype(np.float32)


def reference(pos, tri, attr, height=HEIGHT, width=WIDTH):
    """FP64, bottom-up pixel centers. Ignore a narrow band along triangle edges."""
    p = pos.astype(np.float64)
    ndc = p[:, :3] / p[:, 3:4]
    y, x = np.indices((height, width))
    xy = np.stack(((x + 0.5) * 2 / width - 1, (y + 0.5) * 2 / height - 1), -1)
    rast = np.zeros((height, width, 4))
    out = np.zeros((height, width, attr.shape[-1]))
    depth = np.full((height, width), np.inf)
    safe = np.ones((height, width), dtype=bool)
    for i, t in enumerate(tri):
        a, b, c = ndc[t, :2]
        # Affine weights first (coverage/depth), then perspective correction for attributes.
        uv = (xy - c) @ np.linalg.inv(np.stack((a - c, b - c)))
        lam = np.concatenate((uv, 1 - uv.sum(-1, keepdims=True)), axis=-1)
        edge = lam.min(-1)
        safe &= np.abs(edge) > 0.02
        z = lam @ ndc[t, 2]
        take = (edge >= 0) & (z < depth)
        depth[take] = z[take]
        weights = lam[take] / p[t, 3]
        weights /= weights.sum(axis=-1, keepdims=True)
        rast[take, :2] = weights[:, :2]
        rast[take, 2] = z[take]
        rast[take, 3] = i + 1
        out[take] = weights @ attr[t]
    return rast, out, safe


def compare(actual_rast, actual_attr, expected):
    rast, attr, safe = expected
    fg = safe & (rast[..., 3] > 0)
    if actual_rast.shape != rast.shape or actual_attr.shape != attr.shape:
        raise ValueError("unexpected raster/interpolated attribute dimensions")
    if not (np.isfinite(actual_rast).all() and np.isfinite(actual_attr).all()):
        raise ValueError("nonfinite GPU output")
    id_errors = np.count_nonzero(actual_rast[..., 3][safe] != rast[..., 3][safe])
    geo_err = float(np.max(np.abs(actual_rast[fg, :3] - rast[fg, :3])))
    attr_err = float(np.max(np.abs(actual_attr[fg] - attr[fg])))
    if id_errors or max(geo_err, attr_err) > TOL:
        raise ValueError(f"{id_errors} wrong triangle IDs; raster max error {geo_err:.6g}, "
                         f"interpolation max error {attr_err:.6g} (limit {TOL})")
    return dict(checked_foreground=int(fg.sum()), checked_background=int((safe & ~fg).sum()),
                visible_triangles=int(np.unique(rast[..., 3][fg]).size),
                raster_max_abs=geo_err, interpolation_max_abs=attr_err)


class Unavailable(RuntimeError):
    pass


def run(report):
    try:
        import torch
    except ImportError as e:
        raise Unavailable("requires a ROCm PyTorch build") from e
    if not torch.version.hip or not torch.cuda.is_available():
        raise Unavailable("requires a visible ROCm GPU, not CPU or NVIDIA CUDA")
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "").split(":")[0]
    report.update(device=props.name, arch=arch, hip=torch.version.hip, torch=str(torch.__version__))
    if arch != "gfx942":
        raise Unavailable(f"this wave64 probe targets gfx942, found {arch or 'unknown'}")
    try:
        import nvdiffrast.torch as dr
    except ImportError as e:
        raise Unavailable(f"cannot import the installed nvdiffrast HIP extension: {e}") from e
    try:
        dist = metadata.distribution("nvdiffrast")
        report["nvdiffrast"] = dist.version
        origin = json.loads(dist.read_text("direct_url.json") or "{}")
        report["source_commit_reported_by_pip"] = origin.get("vcs_info", {}).get("commit_id")
    except metadata.PackageNotFoundError:
        report["source_commit_reported_by_pip"] = None

    pos, tri, attr = fixture()
    expected = reference(pos, tri, attr)
    with torch.inference_mode():
        ctx = dr.RasterizeCudaContext(device=device)
        pos_t, tri_t, attr_t = (torch.as_tensor(a, device=device) for a in (pos, tri, attr))
        rast, _ = dr.rasterize(ctx, pos_t[None], tri_t, (HEIGHT, WIDTH), grad_db=False)
        out, _ = dr.interpolate(attr_t[None], rast, tri_t)
        if rast.device != device or out.device != device or rast.shape[0] != 1 or out.shape[0] != 1:
            raise ValueError("expected one raster and attribute image on the selected GPU")
        torch.cuda.synchronize(device)
        report.update(compare(rast[0].cpu().numpy(), out[0].cpu().numpy(), expected))


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    report = {"probe": "nvdiffrast.rasterize+interpolate"}
    try:
        run(report)
        code, report["status"] = 0, "pass"
    except Exception as e:
        code = 2 if isinstance(e, Unavailable) else 1
        report.update(status="unavailable" if code == 2 else "fail", error=str(e))
    print(json.dumps(report, allow_nan=False, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main())
