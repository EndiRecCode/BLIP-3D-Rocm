"""Portable per-face PBR atlas; no compiled meshing or rasterization backend."""
import itertools
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image


_TILE = 4
_PER_SIDE = 256
_FACE_PAGE = _PER_SIDE**2
_ALPHA_MODES = ("OPAQUE", "MASK", "BLEND")


def _layout_columns(layout, count):
    names = ("base_color", "alpha", "roughness", "metallic")
    widths = (3, 1, 1, 1)
    columns = np.arange(count)
    out = {}
    for key, width in zip(names, widths):
        indices = np.atleast_1d(columns[layout[key]])
        if indices.ndim != 1 or len(indices) != width:
            raise ValueError(f"{key} must select {width} PBR channel(s)")
        out[key] = indices
    return out


def _to_glb_axes(vectors):
    out = np.asarray(vectors)[..., [0, 2, 1]].copy()
    out[..., 2] *= -1
    return out


def alpha_face_modes(faces, alpha_bytes):
    """Classify by bytes actually stored, never by a near-opaque tolerance.

    Mixed zero/255 corners are BLEND, not MASK: bilinear filtering and the
    per-tile interpolation can produce fractional alpha even at binary
    corners. Only all-zero faces are safely masked without a visual cutout.
    """
    faces = np.asarray(faces)
    alpha_bytes = np.asarray(alpha_bytes)
    if alpha_bytes.dtype != np.uint8 or alpha_bytes.ndim != 1:
        raise ValueError("alpha must be one uint8 coverage value per source vertex")
    modes = np.empty(len(faces), dtype=np.uint8)
    for begin in range(0, len(faces), _FACE_PAGE):
        batch = faces[begin:begin + _FACE_PAGE]
        alpha = alpha_bytes[batch]
        modes[begin:begin + len(batch)] = np.where(
            np.all(alpha == 255, axis=1), 0,
            np.where(np.all(alpha == 0, axis=1), 1, 2),
        )
    return modes


def _tile_page(values, columns, per_side=_PER_SIDE):
    """Return original texel content and texel-center UVs in glTF orientation."""
    n = len(values)
    if not 0 < n <= per_side**2:
        raise ValueError("invalid atlas page size")
    width = min(per_side, max(1, math.ceil(math.sqrt(n))))
    height = math.ceil(n / width)
    ix, iy = np.arange(n) % width, np.arange(n) // width
    shape = (height * _TILE, width * _TILE)
    rgba = np.zeros((*shape, 4), dtype=np.uint8)
    mr = np.zeros((*shape, 3), dtype=np.uint8)
    for y, x in itertools.product(range(_TILE), repeat=2):
        b, c = np.clip([x - 1, y - 1], 0, 1).astype(np.float32)
        if b + c > 1:
            b, c = 0.5, 0.5
        rgba8 = np.rint(255 * ((1 - b - c) * values[:, 0] + b * values[:, 1] + c * values[:, 2])).astype(np.uint8)
        row, col = iy * _TILE + y, ix * _TILE + x
        rgba[row, col, :3] = rgba8[:, columns["base_color"]]
        rgba[row, col, 3:4] = rgba8[:, columns["alpha"]]
        mr[row, col, 1:2] = rgba8[:, columns["roughness"]]
        mr[row, col, 2:3] = rgba8[:, columns["metallic"]]
    uv_top_left = np.stack([ix * _TILE, iy * _TILE], axis=1)[:, None, :] + np.array(
        [[1.5, 1.5], [2.5, 1.5], [1.5, 2.5]]
    )
    uv_top_left /= [shape[1], shape[0]]
    return rgba, mr, uv_top_left.reshape(-1, 2)


def append_pbr_primitive(scene, *, name, positions, faces, normals, uv_top_left,
                         rgba, metallic_roughness, alpha_mode, double_sided=True):
    """Append indexed glTF-axis geometry with straight RGBA and linear G/B maps.

    UV input is glTF top-left; Trimesh accepts bottom-left then flips on write.
    Samples in RGBA RGB are already in the same transfer as the original atlas.
    """
    import trimesh

    if alpha_mode not in _ALPHA_MODES:
        raise ValueError("unknown alpha mode")
    # Keep double-sided for raw surfaces unless caller has justified culling.
    params = dict(
        baseColorTexture=rgba if isinstance(rgba, Image.Image) else Image.fromarray(rgba),
        metallicRoughnessTexture=(metallic_roughness if isinstance(metallic_roughness, Image.Image)
                                  else Image.fromarray(metallic_roughness)),
        metallicFactor=1.0,
        roughnessFactor=1.0,
        alphaMode=alpha_mode,
        doubleSided=double_sided,
    )
    if alpha_mode == "MASK":
        params["alphaCutoff"] = 0.5
    uv = np.array(uv_top_left, dtype=np.float64, copy=True)
    uv[:, 1] = 1 - uv[:, 1]
    material = trimesh.visual.material.PBRMaterial(**params)
    mesh = trimesh.Trimesh(
        vertices=positions, faces=faces, vertex_normals=normals, process=False,
        visual=trimesh.visual.TextureVisuals(uv=uv, material=material),
    )
    scene.add_geometry(mesh, geom_name=name)


def _flat_page_normals(triangles):
    n = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(n, axis=1)
    good = np.isfinite(length) & (length > np.finfo(n.dtype).tiny)
    n[good] /= length[good, None]
    # Degenerate source faces are kept, but glTF still requires legal unit
    # normals. The direction is immaterial for a zero-area triangle.
    n[~good] = (0, 1, 0)
    return np.repeat(n, 3, axis=0)


def export_arrays(positions, faces, attrs, layout, path, *, corner_normals=None,
                  double_sided=True):
    """Export the unchanged raw triangles from native axes without torch.

    With no supplied smooth/hard fan normals, bounded per-page flat normals
    avoid allocating a full expanded topology. Vertex/corner UV isolation
    and source triangles are deliberately unchanged by this export.
    """
    import trimesh

    xyz = np.asarray(positions, dtype=np.float32)
    tri = np.asarray(faces)
    values = np.asarray(attrs, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("positions must be a finite Nx3 array")
    if tri.ndim != 2 or tri.shape[1] != 3 or not len(tri) or not np.issubdtype(tri.dtype, np.integer):
        raise ValueError("faces must contain integer triangles")
    if tri.min() < 0 or tri.max() >= len(xyz):
        raise ValueError("triangle references a missing vertex")
    if values.ndim != 2 or len(values) != len(xyz) or not values.size or not np.isfinite(values).all():
        raise ValueError("material must have finite samples for every source vertex")
    if values.min() < 0 or values.max() > 1:
        values = np.clip(values, 0, 1)
    columns = _layout_columns(layout, values.shape[1])
    if corner_normals is not None:
        corner_normals = np.asarray(corner_normals, dtype=np.float32)
        if corner_normals.shape != (len(tri), 3, 3):
            raise ValueError("corner normals must have shape (faces, 3, 3) in native axes")
    alpha = np.rint(255 * values[:, columns["alpha"][0]]).astype(np.uint8)
    modes = alpha_face_modes(tri, alpha)
    verts = _to_glb_axes(xyz)
    scene = trimesh.Scene()
    for begin in range(0, len(tri), _FACE_PAGE):
        page = tri[begin:begin + _FACE_PAGE]
        rgba, mr, uv = _tile_page(values[page], columns)
        # One texture pair per ORIGINAL page, not another pair per alpha mode.
        rgba, mr = Image.fromarray(rgba), Image.fromarray(mr)
        page_modes = modes[begin:begin + len(page)]
        page_uv = uv.reshape(-1, 3, 2)
        for mode_id, mode in enumerate(_ALPHA_MODES):
            ids = np.flatnonzero(page_modes == mode_id)
            if not len(ids):
                continue
            triangles = verts[page[ids]]
            if corner_normals is None:
                normals = _flat_page_normals(triangles)
            else:
                normals = _to_glb_axes(corner_normals[begin + ids]).reshape(-1, 3)
                length = np.linalg.norm(normals, axis=1)
                if not np.isfinite(length).all() or not np.allclose(length, 1, atol=1e-4):
                    raise ValueError("corner normals must be finite unit vectors")
            append_pbr_primitive(
                scene, name=f"surface_{begin}_{mode.lower()}",
                positions=triangles.reshape(-1, 3),
                faces=np.arange(3 * len(ids), dtype=np.int32).reshape(-1, 3),
                normals=normals, uv_top_left=page_uv[ids].reshape(-1, 2),
                rgba=rgba, metallic_roughness=mr, alpha_mode=mode,
                double_sided=double_sided,
            )

    return export_pbr_scene(scene, path, linear_no_mips=True)


def deduplicate_glb_textures(tree, *, linear_no_mips=False):
    """Reuse identical embedded images and texture objects in our PNG-only GLB."""
    images = tree.get("images", [])
    textures = tree.get("textures", [])
    kept_images, image_ids, image_map = [], {}, []
    for image in images:
        # Trimesh has already deduplicated the actual PNG bytes as bufferViews.
        # Do not unify arbitrary external images or extension-driven payloads.
        key = (image.get("bufferView"), image.get("mimeType"))
        if key[0] is not None and key in image_ids:
            image_map.append(image_ids[key])
        else:
            image_map.append(len(kept_images))
            if key[0] is not None:
                image_ids[key] = len(kept_images)
            kept_images.append(image)
    sampler = None
    if linear_no_mips and textures:
        # Linear at the base level only. Sampling a generated mip pyramid
        # can blend neighboring UV charts/coverage beyond our explicit gutters.
        samplers = tree.setdefault("samplers", [])
        sampler = len(samplers)
        samplers.append(dict(magFilter=9729, minFilter=9729, wrapS=33071, wrapT=33071))
    kept_textures, texture_ids, texture_map = [], {}, []
    for old in textures:
        texture = dict(old)
        texture["source"] = image_map[texture["source"]]
        if sampler is not None:
            texture["sampler"] = sampler
        key = json.dumps(texture, sort_keys=True, separators=(",", ":"))
        if key not in texture_ids:
            texture_ids[key] = len(kept_textures)
            kept_textures.append(texture)
        texture_map.append(texture_ids[key])
    for material in tree.get("materials", []):
        pbr = material.get("pbrMetallicRoughness", {})
        for container, fields in (
            (pbr, ("baseColorTexture", "metallicRoughnessTexture")),
            (material, ("normalTexture", "occlusionTexture", "emissiveTexture")),
        ):
            for field in fields:
                if field in container:
                    ref = container[field]
                    ref["index"] = texture_map[ref["index"]]
    if images:
        tree["images"] = kept_images
    if textures:
        tree["textures"] = kept_textures


def export_pbr_scene(scene, path, *, linear_no_mips=False):
    """Write a standard embedded-texture GLB atomically, accepting mixed materials."""
    from trimesh.exchange.gltf import export_glb

    # Generate before opening the final destination. If encoding or the disk
    # fails, don't leave a partial/overwritten GLB and never touch saved latents.
    parent = Path(path).parent
    with tempfile.NamedTemporaryFile(dir=parent, prefix=".blip-glb-", delete=False) as handle:
        temp = handle.name
        try:
            glb = export_glb(
                scene, include_normals=True,
                tree_postprocessor=lambda tree: deduplicate_glb_textures(
                    tree, linear_no_mips=linear_no_mips,
                ),
            )
            handle.write(glb)
            handle.close()
            os.replace(temp, path)
        finally:
            Path(temp).unlink(missing_ok=True)
    return path


def export(mw, path, *, corner_normals=None, double_sided=True):
    """Sample source vertices and export the portable raw PBR fallback GLB."""
    from .ops import Index, sample_material
    from .mesh import clean_surface, corner_normals as native_corner_normals

    if not mw.faces.numel() or not mw.attrs.numel():
        raise ValueError("cannot export a textured mesh without faces and voxel materials")
    native = mw.vertices.detach().cpu().numpy()
    faces = mw.faces.detach().cpu().numpy()
    if corner_normals is None:
        native, faces = clean_surface(native, faces, compact=False)
        corner_normals = native_corner_normals(native, faces)
    idx = Index(mw.coords, mw.voxel_shape[-3:])
    colors = [
        sample_material(mw, v, idx).detach().clamp(0, 1).cpu().numpy()
        for v in mw.vertices.split(32768)
    ]
    attrs = np.concatenate(colors)
    del colors
    return export_arrays(
        native, faces,
        attrs, mw.layout, path, corner_normals=corner_normals,
        double_sided=double_sided,
    )
