# Copyright (c) 2026, Salesforce, Inc.
# SPDX-License-Identifier: CC-BY-NC-4.0
#
# Licensed under the Creative Commons Attribution-NonCommercial 4.0
# International License (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
#     https://creativecommons.org/licenses/by-nc/4.0/legalcode
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""``o_voxel.postprocess.to_glb`` without cumesh / nvdiffrast: same output (a UV-textured ``trimesh.Trimesh`` with a
glTF PBR material, Y-up).

clean + decimate (fast-simplification) -> UV atlas (xatlas) -> rasterise triangles in UV space (PyTorch)
-> sample the sparse PBR volume at each texel's 3D position, nearest voxel where it falls outside -> inpaint gutters.
Unlike upstream there is no narrow-band dual-contouring remesh and no BVH re-projection onto the full-resolution mesh.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from .sparse_ops import grid_sample_3d


@torch.no_grad()
def rasterize_uv(uv: torch.Tensor, faces: torch.Tensor, res: int, budget: int = 1 << 24):
    """Face id (res, res) int64 (-1 = empty) and barycentrics (res, res, 3) at texel centres; row r <-> v."""
    dev = uv.device
    P = uv[faces.long()] * res                                         # (F, 3, 2)
    lo = torch.ceil(P.min(1).values - 0.5).clamp(0, res - 1).long()
    hi = torch.floor(P.max(1).values - 0.5).clamp(0, res - 1).long()
    wh = (hi - lo + 1).clamp_min(0)
    area = wh[:, 0] * wh[:, 1]
    keep = (area > 0).nonzero(as_tuple=True)[0]
    keep = keep[torch.argsort(area[keep])]                              # similar box sizes share a chunk
    fid = torch.full((res, res), -1, dtype=torch.int64, device=dev)
    bary = torch.zeros((res, res, 3), dtype=torch.float32, device=dev)
    i, n = 0, keep.numel()
    while i < n:
        j = min(n, i + 65536)
        while True:                                                     # keep chunk * padded box within budget
            idx = keep[i:j]
            mw, mh = (int(t) for t in wh[idx].max(0).values.tolist())
            if (j - i) * mw * mh <= budget or j == i + 1:
                break
            j = i + (j - i) // 2
        gx = lo[idx, 0, None, None] + torch.arange(mw, device=dev)[None, None, :]   # (K, 1, mw)
        gy = lo[idx, 1, None, None] + torch.arange(mh, device=dev)[None, :, None]   # (K, mh, 1)
        inbox = (gx <= hi[idx, 0, None, None]) & (gy <= hi[idx, 1, None, None])
        cx, cy = gx.float() + 0.5, gy.float() + 0.5
        p = P[idx]
        x0, y0, x1, y1, x2, y2 = (p[:, a, b, None, None] for a in range(3) for b in range(2))
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        den = torch.where(den.abs() < 1e-12, torch.full_like(den, 1e-12), den)
        w0 = ((y1 - y2) * (cx - x2) + (x2 - x1) * (cy - y2)) / den
        w1 = ((y2 - y0) * (cx - x2) + (x0 - x2) * (cy - y2)) / den
        w2 = 1 - w0 - w1
        k, r, c = (inbox & (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)).nonzero(as_tuple=True)
        rows, cols = gy.expand(-1, mh, mw)[k, r, c], gx.expand(-1, mh, mw)[k, r, c]
        fid[rows, cols] = idx[k]
        bary[rows, cols] = torch.stack([w.expand(-1, mh, mw)[k, r, c] for w in (w0, w1, w2)], -1).clamp(0, 1)
        i = j
    return fid, bary


def _clean(v, f):
    import trimesh
    m = trimesh.Trimesh(vertices=v, faces=f, process=True)
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    return m


def _drop_specks(m, min_frac: float = 1e-3):
    """Remove disconnected pieces with < min_frac of the faces (upstream: remove_small_connected_components)."""
    import trimesh
    labels = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(m.faces))
    good = np.bincount(labels)[labels] >= max(16, int(min_frac * len(m.faces)))
    if not good.all():
        m.update_faces(good)
        m.remove_unreferenced_vertices()
    return m


def to_glb(vertices: torch.Tensor, faces: torch.Tensor, attr_volume: torch.Tensor, coords: torch.Tensor,
           attr_layout: Dict[str, slice], aabb, voxel_size=None, grid_size=None, decimation_target: int = 1_000_000,
           texture_size: int = 2048, verbose: bool = False, **_unused):
    import cv2
    import fast_simplification
    import trimesh
    import xatlas
    from PIL import Image
    from scipy.spatial import cKDTree

    dev = attr_volume.device
    aabb = torch.as_tensor(np.asarray(aabb, dtype=np.float32), device=dev)
    if voxel_size is not None:
        vs = torch.as_tensor(np.broadcast_to(np.asarray(voxel_size, dtype=np.float32), (3,)).copy(), device=dev)
        grid = ((aabb[1] - aabb[0]) / vs).round().int()
    else:
        grid = torch.as_tensor(np.broadcast_to(np.asarray(grid_size), (3,)).copy(), device=dev).int()
        vs = (aabb[1] - aabb[0]) / grid

    # geometry: clean, decimate, consistent outward winding
    m = _drop_specks(_clean(vertices.detach().float().cpu().numpy(), faces.detach().cpu().numpy().astype(np.int64)))
    if len(m.faces) > decimation_target:
        pv, pf = fast_simplification.simplify(m.vertices.astype(np.float32), m.faces.astype(np.int32),
                                              1.0 - decimation_target / len(m.faces))
        m = _drop_specks(_clean(pv, pf))            # decimation can leave thousands of tiny islands
    trimesh.repair.fix_normals(m, multibody=True)

    # UV atlas
    atlas = xatlas.Atlas()
    atlas.add_mesh(m.vertices.astype(np.float32), m.faces.astype(np.uint32), m.vertex_normals.astype(np.float32))
    po = xatlas.PackOptions()
    po.resolution, po.padding, po.bilinear = texture_size, 2, True
    co = xatlas.ChartOptions()
    co.max_iterations = 0                          # chart refinement can run for hours on intricate meshes
    atlas.generate(co, po)
    vmap, out_f, out_uv = atlas[0]
    out_v = m.vertices[vmap].astype(np.float32)
    out_n = m.vertex_normals[vmap].astype(np.float32)

    # bake: texel -> 3D position -> sparse PBR volume
    f_t = torch.from_numpy(out_f.astype(np.int64)).to(dev)
    fid, bary = rasterize_uv(torch.from_numpy(out_uv.astype(np.float32)).to(dev), f_t, texture_size)
    mask_t = fid >= 0
    pos = (torch.from_numpy(out_v).to(dev)[f_t[fid[mask_t]]] * bary[mask_t].unsqueeze(-1)).sum(1)
    q = ((pos - aabb[0]) / vs).reshape(1, -1, 3)
    vox = coords.int()
    vox4 = torch.cat([torch.zeros_like(vox[:, :1]), vox], dim=-1)
    shape = torch.Size([1, attr_volume.shape[1], *grid.tolist()])
    vals = grid_sample_3d(attr_volume.float(), vox4, shape, q)[0]
    hit = grid_sample_3d(torch.ones_like(attr_volume[:, :1]).float(), vox4, shape, q)[0, :, 0] > 0.5
    miss = (~hit).nonzero(as_tuple=True)[0]
    if miss.numel():                               # texels off the voxel band (decimation drift): nearest voxel
        _, nn = cKDTree(vox.cpu().numpy().astype(np.float32) + 0.5).query(q[0, miss].cpu().numpy(), k=1, workers=-1)
        vals[miss] = attr_volume.float()[torch.from_numpy(nn).to(dev)]
    attrs = torch.zeros(texture_size, texture_size, attr_volume.shape[1], device=dev)
    attrs[mask_t] = vals
    if verbose:
        print(f"[to_glb] {len(out_f)} faces, {int(mask_t.sum())} texels ({miss.numel()} via nearest voxel)")

    # material, as upstream
    mask, a = mask_t.cpu().numpy(), attrs.cpu().numpy()
    inv = (~mask).astype(np.uint8)

    def channel(name, radius):
        x = np.ascontiguousarray(np.clip(a[..., attr_layout[name]] * 255, 0, 255).astype(np.uint8))
        x = cv2.inpaint(x, inv, radius, cv2.INPAINT_TELEA)
        return x if x.ndim == 3 else x[..., None]

    alpha_raw = np.clip(a[..., attr_layout["alpha"]] * 255, 0, 255)
    alpha_mode = "BLEND" if (alpha_raw[mask] < 230).mean() > 0.005 else "OPAQUE"
    base_color, metallic, roughness, alpha = (channel("base_color", 3), channel("metallic", 1),
                                              channel("roughness", 1), channel("alpha", 1))
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(np.concatenate([base_color, alpha], -1)),
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
        metallicRoughnessTexture=Image.fromarray(np.concatenate([np.zeros_like(metallic), roughness, metallic], -1)),
        metallicFactor=1.0, roughnessFactor=1.0, alphaMode=alpha_mode, doubleSided=True)

    out_v[:, 1], out_v[:, 2] = out_v[:, 2], -out_v[:, 1].copy()      # Z-up decoder frame -> glTF Y-up
    out_n[:, 1], out_n[:, 2] = out_n[:, 2], -out_n[:, 1].copy()
    uv = out_uv.astype(np.float32).copy()
    uv[:, 1] = 1 - uv[:, 1]
    return trimesh.Trimesh(vertices=out_v, faces=out_f, vertex_normals=out_n, process=False,
                           visual=trimesh.visual.TextureVisuals(uv=uv, material=material))
