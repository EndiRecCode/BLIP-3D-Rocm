"""Conservative, opt-in CPU caps for untextured FDG geometry. No weld, remesh or decimation."""
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EdgeTable:
    keys: np.ndarray
    counts: np.ndarray
    first_direction: np.ndarray
    conflicted: np.ndarray


def _validate(positions, faces):
    v, f = np.asarray(positions), np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3 or v.dtype.kind != "f" or not len(v) or not np.isfinite(v).all():
        raise ValueError("positions must be a non-empty, finite floating point Nx3 array")
    if (f.ndim != 2 or f.shape[1] != 3 or f.dtype.kind not in "iu" or not len(f)
            or f.min() < 0 or f.max() >= len(v) or len(v) > np.iinfo(np.int32).max):
        raise ValueError("faces must be non-empty triangles with valid vertex indices")
    if any((f[:, i] == f[:, (i+1) % 3]).any() for i in range(3)):
        raise ValueError("repeated vertex index in face; diagnose or clean the input first")
    return v, f.astype(np.int32, copy=False)


def _edges(faces):
    # 31 bits per index + direction. Direction 1 is lo->hi; this is not a weld.
    packed = np.empty(faces.size, dtype=np.uint64)
    for i in range(3):
        a, b = faces[:, i], faces[:, (i+1) % 3]
        packed[i::3] = np.minimum(a, b).astype(np.uint64) << np.uint64(32)
        packed[i::3] |= np.maximum(a, b).astype(np.uint64) << np.uint64(1)
        packed[i::3] |= a < b
    packed.sort()
    grouped = packed >> np.uint64(1)
    starts = np.r_[0, np.flatnonzero(grouped[1:] != grouped[:-1]) + 1]
    count = np.diff(np.r_[starts, len(packed)])
    pairs = count == 2
    conflicted = np.zeros(len(starts), dtype=bool)
    conflicted[pairs] = packed[starts[pairs]] == packed[starts[pairs]+1]
    return EdgeTable(grouped[starts], count, (packed[starts] & 1).astype(bool), conflicted)


def _endpoints(keys):
    return np.column_stack((keys >> np.uint64(31), keys & ((1 << 31)-1))).astype(np.int32)


def _summary(positions, faces, edges):
    return dict(vertices=len(positions), triangles=len(faces),
                boundary_edges=int(np.count_nonzero(edges.counts == 1)),
                nonmanifold_edges=int(np.count_nonzero(edges.counts > 2)),
                winding_conflicts=int(np.count_nonzero(edges.conflicted)))


def topology_stats(positions, faces):
    """Report index topology; boundary edges and vertex-only contacts are not hole counts."""
    v, f = _validate(positions, faces)
    return _summary(v, f, _edges(f))


def _boundary_components(out, incoming):
    live = set(out) | set(incoming)
    for start in sorted(live):
        if start not in live:
            continue
        live.remove(start)
        area, queue = {start}, [start]
        while queue:
            node = queue.pop()
            for other in (*out.get(node, ()), *incoming.get(node, ())):
                if other in live:
                    live.remove(other)
                    area.add(other)
                    queue.append(other)
        yield start, area


def _single_link(graph, before, after):
    """A boundary vertex has a single face fan: its link is one simple path."""
    if before not in graph or after not in graph:
        return False
    if any(len(ns) != (1 if node in (before, after) else 2) or len(set(ns)) != len(ns)
           for node, ns in graph.items()):
        return False
    seen, node, prev = set(), before, None
    while node not in seen:
        seen.add(node)
        if node == after:
            return len(seen) == len(graph)
        candidates = [i for i in graph[node] if i != prev]
        if len(candidates) != 1:
            return False
        prev, node = node, candidates[0]
    return False


def _project_cap(v, ring, max_diameter, max_nonplanarity, max_perimeter):
    pts = v[ring].astype(np.float64)
    if max_perimeter is not None and np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1).sum() >= max_perimeter:
        return None, "perimeter"
    ctr = pts - pts.mean(axis=0)
    delta = ctr[:, None] - ctr[None, :]
    diameter = np.linalg.norm(delta, axis=-1).max()
    if not 0 < diameter <= max_diameter:
        return None, "diameter"
    _, s, axes = np.linalg.svd(ctr, full_matrices=False)
    if s[1] < diameter * 1e-8 or np.abs(ctr @ axes[2]).max() > diameter * max_nonplanarity:
        return None, "degenerate_or_nonplanar"

    # Existing wound edges follow ring; fan in reverse direction. Every other
    # vertex must lie strictly inside the same half-plane of each polygon edge.
    # This rejects concave, self-intersecting, collinear, repeated-place loops.
    q = ctr @ axes[:2].T
    e = np.roll(q, -1, axis=0) - q
    a = q[None, :, :] - q[:, None, :]
    turns = e[:, None, 0] * a[..., 1] - e[:, None, 1] * a[..., 0]
    i = np.arange(len(q))
    mask = (i[:, None] != i) & ((i[:, None]+1) % len(q) != i)
    sign = turns[mask]
    eps = diameter**2 * 1e-8
    if not ((sign > eps).all() or (sign < -eps).all()):
        return None, "nonconvex_or_crossing"
    return np.array([[ring[0], ring[i+1], ring[i]] for i in range(1, len(ring)-1)], dtype=np.int32), None


def cap_small_boundaries(positions, faces, *, max_diameter, max_edges=8, max_nonplanarity=0.025,
                         max_perimeter=None):
    """Append small planar caps only when a consistently wound simple manifold rim is proven.

    Positions and original face rows are unchanged. Limits are explicit world coordinates.
    This cannot distinguish every intentional opening from a defect, or certify intersection-
    free global geometry. The suggested output is diagnostic untextured geometry, not a GLB
    material or watertightness repair.
    """
    if not np.isfinite(max_diameter) or max_diameter <= 0:
        raise ValueError("max_diameter must be positive and finite")
    if max_perimeter is not None and (not np.isfinite(max_perimeter) or max_perimeter <= 0):
        raise ValueError("max_perimeter must be positive and finite")
    if not isinstance(max_edges, int) or not 3 <= max_edges <= 16:
        raise ValueError("max_edges must be an integer in [3, 16]")
    if not 0 <= max_nonplanarity <= 0.05:
        raise ValueError("max_nonplanarity must be in [0, 0.05]")
    v, f = _validate(positions, faces)
    e = _edges(f)
    border = e.counts == 1
    ends = _endpoints(e.keys[border])
    directed = np.where(e.first_direction[border, None], ends, ends[:, ::-1])
    out, incoming = defaultdict(list), defaultdict(list)
    for a, b in directed.tolist():
        out[a].append(b)
        incoming[b].append(a)
    unsafe = set(_endpoints(e.keys[(e.counts > 2) | e.conflicted]).ravel().tolist())

    # Enumerate candidates cheaply before looking at incident triangles.
    reason, good = Counter(), []
    for root, comp in _boundary_components(out, incoming):
        if len(comp) > max_edges:
            reason["too_many_vertices"] += 1
            continue
        if len(comp) < 3 or comp & unsafe or any(len(out[i]) != 1 or len(incoming[i]) != 1 for i in comp):
            reason["unsafe_rim"] += 1
            continue
        ring, p = [root], out[root][0]
        while p != root:
            ring.append(p)
            p = out[p][0]
        cap, issue = _project_cap(v, ring, max_diameter, max_nonplanarity, max_perimeter)
        if issue:
            reason[issue] += 1
            continue
        # A fan chord already present in the mesh would create a nonmanifold edge.
        chord = np.array([(min(root, x) << 31) | max(root, x) for x in ring[2:-1]], dtype=np.uint64)
        where = np.searchsorted(e.keys, chord).clip(max=len(e.keys)-1)
        if (e.keys[where] == chord).any():
            reason["existing_chord"] += 1
            continue
        good.append((ring, cap))

    lookup = np.zeros(len(v), dtype=bool)
    for ring, _ in good:
        lookup[ring] = True
    links = defaultdict(lambda: defaultdict(list))
    for k in range(3):
        for a, b, c in f[lookup[f[:, k]]][:, [k, (k+1)%3, (k+2)%3]].tolist():
            links[a][b].append(c)
            links[a][c].append(b)

    add, closed_edges = [], 0
    for ring, cap in good:
        if not all(_single_link(links[i], ring[k-1], ring[(k+1) % len(ring)]) for k, i in enumerate(ring)):
            reason["disconnected_vertex_fan"] += 1
            continue
        xyz = v[cap].astype(np.float64)
        target_n = np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0]).sum(0)
        # Do not cap the back of a one-sided disk or a locally flipped seam.
        compatible = True
        for a, b in zip(ring, ring[1:]+ring[:1]):
            va, vb, vc = v[[a, b, links[a][b][0]]].astype(np.float64)
            n = np.cross(vb-va, vc-va)
            denom = np.linalg.norm(n)*np.linalg.norm(target_n)
            if denom == 0 or n @ target_n < -1e-7*denom:
                compatible = False
                break
        if not compatible:
            reason["normal_conflict"] += 1
            continue
        add.append(cap)
        closed_edges += len(ring)

    added = np.concatenate(add) if add else np.empty((0, 3), dtype=np.int32)
    before = _summary(v, f, e)
    after = before.copy()
    if len(added):
        # Disjoint rings, no existing chords, opposite boundary orientation.
        # Those invariants imply unchanged nonmanifold/winding counts.
        after["triangles"] += len(added)
        after["boundary_edges"] -= closed_edges
    return added, dict(before=before, after=after, loops_capped=len(add), added_triangles=len(added),
                       skipped_components=dict(sorted(reason.items())))
