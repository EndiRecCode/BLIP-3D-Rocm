# Modified for the ROCm inference port; see docs/ROCM.md.
# Copyright (c) 2026, Salesforce, Inc.
# SPDX-License-Identifier: Apache-2
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Latents -> mesh -> GLB. Decimation 200k, texture 2048, webp, remesh band 1; no pre-simplify (v12)."""
from __future__ import annotations

import logging
from copy import copy
from dataclasses import dataclass, field
from typing import Dict

import torch

from ..utils.backend import uses_portable_mesh

log = logging.getLogger(__name__)
PBR_LAYOUT = {"base_color": slice(0, 3), "metallic": slice(3, 4), "roughness": slice(4, 5), "alpha": slice(5, 6)}


@dataclass
class Latents:
    coords: torch.Tensor          # (N, 4) int32, batch column 0
    shape_raw: torch.Tensor       # (N, 32) de-normalised shape latent
    tex_raw: torch.Tensor         # (N, 32) de-normalised pbr latent
    info: Dict = field(default_factory=dict)
    resolution: int = 512


@torch.no_grad()
def decode(shape_dec, tex_dec, lat: Latents):
    from trellis2.modules import sparse as sp
    from trellis2.representations import MeshWithVoxel
    res = int(lat.resolution)
    shape_dec.set_resolution(res)
    meshes, subs = shape_dec(sp.SparseTensor(lat.shape_raw.float(), lat.coords.to(lat.shape_raw.device)), return_subs=True)
    mesh = meshes[0]
    try:
        if not uses_portable_mesh() and sp.config.CONV != "portable":
            mesh.fill_holes()
    except Exception as e:                       # v12 swallowed this silently; keep going but say so
        log.warning("fill_holes failed: %s", e)
        lat.info["fill_holes_failed"] = repr(e)
    if tex_dec is None or lat.tex_raw.numel() == 0:
        return mesh
    vox = tex_dec(sp.SparseTensor(lat.tex_raw.float(), lat.coords.to(lat.tex_raw.device)), guide_subs=subs) * 0.5 + 0.5
    return MeshWithVoxel(mesh.vertices, mesh.faces, origin=[-0.5, -0.5, -0.5], voxel_size=1 / res,
                         coords=vox.coords[:, 1:], attrs=vox.feats,
                         voxel_shape=torch.Size([*vox.shape, *vox.spatial_shape]), layout=PBR_LAYOUT)


def _export_glb_split(mesh, path: str, alpha_thresh: int = 200, min_frac: float = 0.003, min_faces: int = 64) -> str:
    """Export single-material Trimesh as a glTF 2.0 GLB with zero-overhead OPAQUE/BLEND primitive splitting."""
    import json
    import struct
    import numpy as np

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
    pts = np.concatenate([f_uvs, f_uvs.mean(axis=1, keepdims=True)], axis=1)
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


def export_glb(mw, path: str, decimation: int = 200_000, texture: int = 2048) -> str:
    from trellis2.modules.sparse import config
    if uses_portable_mesh() or config.CONV == "portable":
        from blip3d.rocm.material import export
        if torch.version.hip:
            from blip3d.rocm.native import choices_from_env, fill_holes
            if choices_from_env()[1] == "cumesh":
                # shape.glb and shape.obj have already been written from raw mesh.
                repaired = copy(mw)
                repaired.vertices, repaired.faces = fill_holes(mw.vertices, mw.faces)
                mw = repaired
        return export(mw, path)
    import o_voxel
    glb = o_voxel.postprocess.to_glb(
        vertices=mw.vertices, faces=mw.faces, attr_volume=mw.attrs, coords=mw.coords, attr_layout=mw.layout,
        voxel_size=mw.voxel_size, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], decimation_target=decimation,
        texture_size=texture, remesh=True, remesh_band=1, remesh_project=0, verbose=False)
    return _export_glb_split(glb, path)


def export_shape_obj(mw, path: str) -> str:
    """Decoder-native Y-up geometry (no axis swap), as the Shape-GT track expects."""
    import trimesh
    trimesh.Trimesh(vertices=mw.vertices.detach().cpu().numpy(), faces=mw.faces.detach().cpu().numpy(),
                    process=False).export(path)
    return path
