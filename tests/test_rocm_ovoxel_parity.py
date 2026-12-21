"""Portable extraction vs pinned O-Voxel CPU control.

Executes the original two reference functions with only their two native hash
calls implemented by a Python dictionary. This does not test either GPU's
kernels, decoder weights, repair, Remesh, or materials.
"""

import ast
from collections import Counter
import hashlib
from pathlib import Path
from typing import Union
import unittest

import numpy as np
import torch

from blip3d.rocm.ops import dual_mesh


REFERENCE = (Path(__file__).resolve().parents[1]
             / "third_party/TRELLIS.2/o-voxel/o_voxel/convert/flexible_dual_grid.py")
# Microsoft TRELLIS.2 submodule revision: 5565d240c4a494caaf9ece7a554542b76ffa36d3.
REFERENCE_SHA256 = "112bd474d580f279ac196129f7989df6fdafa7ed7e08c350f2b386553e73e17d"


class CpuHash:
    """Reference hash contract: coordinate -> insertion row, or uint32 max."""

    def hashmap_insert_3d_idx_as_val_cuda(self, keys, values, coords, w, h, d):
        self.rows = {tuple(c): i for i, c in enumerate(coords.tolist())}

    def hashmap_lookup_3d_cuda(self, keys, values, coords, w, h, d):
        out = [
            self.rows.get((b, x, y, z), 0xffffffff)
            if 0 <= x < w and 0 <= y < h and 0 <= z < d else 0xffffffff
            for b, x, y, z in coords.tolist()
        ]
        return torch.tensor(out, dtype=torch.uint32, device=coords.device)


def load_reference():
    if not REFERENCE.is_file():
        raise FileNotFoundError("Run bash tools/setup_third_party.sh --portable to install pinned TRELLIS.2")
    # Read as text so CRLF checkouts match the pinned source's normalized bytes.
    source = REFERENCE.read_text(encoding="utf-8")
    if hashlib.sha256(source.encode()).hexdigest() != REFERENCE_SHA256:
        raise ValueError("Pinned O-Voxel reference changed; review its contract and update the test reference")
    names = {"_init_hashmap", "flexible_dual_grid_to_mesh"}
    functions = [node for node in ast.parse(source).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in functions} != names:
        raise ValueError("Missing O-Voxel extraction reference")
    namespace = {"torch": torch, "np": np, "Union": Union, "_C": CpuHash()}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(REFERENCE), "exec"), namespace)
    return namespace["flexible_dual_grid_to_mesh"]


def cube_fixture(remove_corner=False):
    coords = torch.cartesian_prod(*(torch.arange(2, dtype=torch.int32) for _ in range(3)))
    if remove_corner:
        coords = coords[:-1]
    # One quad on each of the two faces perpendicular to every axis.
    flags = torch.stack([coords[:, [i for i in range(3) if i != axis]].eq(0).all(dim=1)
                         for axis in range(3)], dim=1)
    return coords, flags


def count_open_edges(faces):
    counts = Counter(tuple(sorted((u, v))) for a, b, c in faces.tolist()
                     for u, v in ((a, b), (b, c), (c, a)))
    return sum(count == 1 for count in counts.values())


class OVoxelExtractionParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = staticmethod(load_reference())

    def compare_paths(self, coords, flags, dims, offsets=None, weights=None):
        args = (
            coords,
            torch.full_like(coords, .5, dtype=torch.float32) if offsets is None else offsets,
            flags,
            torch.ones((len(coords), 1)) if weights is None else weights,
            [[-.5, -1.5, 1.], [.5, 2.5, 3.]],
        )
        expected_vertices, expected_faces = self.reference(*args, grid_size=dims)
        actual_vertices, actual_faces = dual_mesh(*args, grid_size=dims)
        # Equality is on original row order and winding, not sorted vertex sets.
        torch.testing.assert_close(actual_vertices, expected_vertices, rtol=0, atol=0)
        torch.testing.assert_close(actual_faces, expected_faces, rtol=0, atol=0)
        return actual_faces

    def test_exact_winding_and_both_choices_of_diagonal(self):
        coords, _ = cube_fixture()
        flags = torch.zeros_like(coords, dtype=torch.bool)
        flags[0] = True
        tied = self.compare_paths(coords, flags, (2, 2, 2))
        torch.testing.assert_close(tied, torch.tensor([
            [0, 1, 2], [2, 1, 3], [0, 4, 1], [1, 4, 5], [0, 2, 4], [4, 2, 6],
        ], dtype=torch.int32))
        weights = torch.ones((8, 1))
        weights[0] = 2.
        other = self.compare_paths(coords, flags, (2, 2, 2), weights=weights)
        torch.testing.assert_close(other, torch.tensor([
            [0, 1, 3], [0, 3, 2], [0, 4, 5], [0, 5, 1], [0, 2, 6], [0, 6, 4],
        ], dtype=torch.int32))

    def test_missing_corner_leaves_an_open_boundary(self):
        coords, flags = cube_fixture()
        closed = self.compare_paths(coords, flags, (2, 2, 2))
        self.assertEqual((len(closed), count_open_edges(closed)), (12, 0))

        coords, flags = cube_fixture(remove_corner=True)
        opened = self.compare_paths(coords, flags, (2, 2, 2))
        self.assertEqual((len(opened), count_open_edges(opened)), (6, 6))

    def test_asymmetric_sparse_grid_and_empty_flags(self):
        dims = (6, 5, 4)
        rng = torch.Generator().manual_seed(7)
        coords = torch.cartesian_prod(*(torch.arange(d, dtype=torch.int32) for d in dims))
        coords = coords[torch.randperm(len(coords), generator=rng)[:80]]
        offsets = torch.rand(coords.shape, generator=rng)
        weights = torch.rand((len(coords), 1), generator=rng) + .1
        flags = torch.rand((len(coords), 3), generator=rng) > .3
        self.assertGreater(len(self.compare_paths(coords, flags, dims, offsets, weights)), 0)
        empty = self.compare_paths(coords, torch.zeros_like(flags), dims, offsets, weights)
        self.assertEqual(empty.shape, (0, 3))

    def test_chunk_boundary_preserves_order(self):
        dims = (27, 29, 30)
        coords = torch.cartesian_prod(*(torch.arange(d, dtype=torch.int32) for d in dims))
        flags = torch.ones_like(coords, dtype=torch.bool)
        self.assertGreater(flags.numel(), 65536)
        faces = self.compare_paths(coords, flags, dims)
        x, y, z = dims
        self.assertEqual(len(faces), 2 * (x*(y-1)*(z-1) + (x-1)*y*(z-1) + (x-1)*(y-1)*z))


if __name__ == "__main__":
    unittest.main()
