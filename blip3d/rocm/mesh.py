"""CPU topology operations shared by portable exporters; no renderer or torch import."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Surface:
    positions: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    source_vertices: np.ndarray


def _arrays(positions, faces):
    xyz = np.asarray(positions, dtype=np.float32)
    tri = np.asarray(faces)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("positions must be a finite Nx3 array")
    if tri.ndim != 2 or tri.shape[1] != 3 or not np.issubdtype(tri.dtype, np.integer):
        raise ValueError("faces must be an integer Mx3 triangle array")
    if tri.size == 0:
        raise ValueError("no faces to export")
    if tri.min() < 0 or tri.max() >= len(xyz):
        raise ValueError("triangle references a missing vertex")
    if max(len(xyz), tri.size) > np.iinfo(np.int32).max:
        raise ValueError("mesh is too large for portable CPU topology")
    return np.ascontiguousarray(xyz), np.ascontiguousarray(tri, dtype=np.int32)


def _oriented_areas(xyz, tri):
    oriented = np.empty((len(tri), 3), dtype=np.float32)
    # Avoid a single full-size (faces x corners x xyz) gather on large 1024 assets.
    for i in range(0, len(tri), 262_144):
        a, b, c = np.moveaxis(xyz[tri[i:i + 262_144]], 1, 0)
        oriented[i:i + len(a)] = np.cross(b - a, c - a)
    return oriented


def clean_surface(positions, faces, *, compact=True):
    """Remove zero-area faces and optionally unused vertices; preserve winding and coincident sheets."""
    xyz, tri = _arrays(positions, faces)
    nz = np.any(_oriented_areas(xyz, tri) != 0, axis=1)
    if not nz.any():
        raise ValueError("no non-degenerate triangles to export")
    if not nz.all():
        tri = tri[nz]
    if not compact:
        return xyz, tri
    used = np.zeros(len(xyz), dtype=bool)
    used[tri.reshape(-1)] = True
    if used.all():
        return xyz, tri
    remap = np.cumsum(used, dtype=np.int32) - 1
    return xyz[used], remap[tri]


def split_normals(positions, faces, *, crease_degrees=60.0):
    """Area-weighted normals per connected smooth fan, split at hard/non-manifold edges.

    Connectivity is by source vertex *indices*, not coincident positions, so touching
    shells, disconnected surfaces and UV input will not be arbitrarily welded.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    xyz, tri = _arrays(positions, faces)
    if not 0 < crease_degrees < 180:
        raise ValueError("crease angle must be between zero and 180 degrees")
    cells = tri.reshape(-1)
    n = len(cells)
    oriented = _oriented_areas(xyz, tri)
    lengths = np.linalg.norm(oriented, axis=1)
    if not np.isfinite(lengths).all() or not (lengths > 0).all():
        raise ValueError("clean degenerate or invalid triangles before computing normals")

    # Each source triangle contributes directed edges corner i -> its next corner.
    # Pack the undirected pair as uint64 solely to sort/group indices, not to weld.
    first = np.arange(n, dtype=np.int32)
    nxt = first - first % 3 + (first + 1) % 3
    other = cells[nxt]
    lower = np.minimum(cells, other).astype(np.uint64)
    keys = (lower << np.uint64(32)) | np.maximum(cells, other).astype(np.uint64)
    del lower, other, first
    order = np.argsort(keys)
    ordered_keys = keys[order]
    del keys
    same = ordered_keys[:-1] == ordered_keys[1:]
    pairs = same.copy()
    pairs[1:] &= ~same[:-1]
    pairs[:-1] &= ~same[1:]
    a, b = order[:-1][pairs], order[1:][pairs]
    del order, ordered_keys, pairs, same
    # Pair only opposite directed uses of a manifold edge. An inconsistent winding
    # seam is kept hard rather than averaging oppositely oriented face normals.
    dot = np.einsum("ij,ij->i", oriented[a // 3], oriented[b // 3])
    threshold = np.cos(np.deg2rad(crease_degrees))
    good = (cells[a] == cells[nxt[b]]) & (dot >= threshold * lengths[a // 3] * lengths[b // 3])
    a, b = a[good], b[good]
    del good, dot
    src = np.concatenate((a, nxt[a]))
    dst = np.concatenate((nxt[b], b))
    del nxt, a, b
    graph = coo_matrix((np.ones(len(src), dtype=np.int8), (src, dst)), shape=(n, n)).tocsr()
    del src, dst
    groups, labels = connected_components(graph, directed=False, return_labels=True)
    del graph

    origins = np.empty(groups, dtype=np.int32)
    origins[labels] = cells  # All corners in a component share one exact source index.
    normal = np.zeros((groups, 3), dtype=np.float32)
    for k in range(3):
        np.add.at(normal, labels[k::3], oriented)
    magnitudes = np.linalg.norm(normal, axis=1)
    zero = magnitudes <= np.finfo(np.float32).tiny
    if zero.any():
        # A long smooth fan can theoretically cancel; choose a legal incident normal.
        incident = np.empty(groups, dtype=np.int32)
        incident[labels] = np.arange(n, dtype=np.int32) // 3
        normal[zero] = oriented[incident[zero]]
        magnitudes[zero] = lengths[incident[zero]]
    normal /= magnitudes[:, None]
    return Surface(xyz[origins], labels.reshape(-1, 3), normal, origins)


def corner_normals(positions, faces, *, crease_degrees=60.0):
    """Return one valid native-XYZ normal per original face corner."""
    surface = split_normals(positions, faces, crease_degrees=crease_degrees)
    return surface.normals[surface.faces]


def to_glb_axes(vectors):
    """Convert native XYZ to the existing GLB convention, a determinant +1 rotation."""
    out = np.asarray(vectors)[..., [0, 2, 1]].copy()
    out[..., 2] *= -1
    return out
