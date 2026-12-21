"""Regression fixtures for the portable PBR sampler; CPU only, no weights."""
import itertools
import math
from types import SimpleNamespace
import unittest

import torch

from blip3d.rocm.ops import Index, sample_material


class MaterialSampling(unittest.TestCase):
    def test_exact_centres_and_barycentre_in_world_units(self):
        coords = torch.tensor([[2, 1, 0], [1, 1, 0]], dtype=torch.int32)
        attrs = torch.tensor([[.9, .1, .2, .8, .25, .6], [.05, .6, .8, .3, .9, 1.]])
        origin = torch.tensor([-4., 3., 7.])
        voxel_size = torch.tensor([.125, .25, .5])
        grid_points = torch.tensor([[2.5, 1.5, .5], [1.5, 1.5, .5], [2., 1.5, .5]])
        mw = SimpleNamespace(origin=origin, voxel_size=voxel_size, attrs=attrs)
        out = sample_material(mw, origin + grid_points * voxel_size, Index(coords, (4, 3, 2)))
        torch.testing.assert_close(out, torch.cat([attrs, attrs.mean(0, keepdim=True)]))

    def test_sparse_renormalization_and_denominator_floor(self):
        attrs = torch.tensor([[.5, 1.]])
        coords = torch.tensor([[0, 0, 0]], dtype=torch.int32)
        mw = SimpleNamespace(origin=torch.zeros(3), voxel_size=1., attrs=attrs)
        eps = 2 ** -14
        points = torch.tensor([
            [.25, .25, .25], [1.5 - 2 ** -12] * 3, [1.5 - eps] * 3,
            [1.5] * 3, [-.5] * 3, [3.] * 3,
        ])
        out = sample_material(mw, points, Index(coords, (2, 2, 2)))
        expected = torch.cat([attrs, attrs, attrs * (eps ** 3 / 1e-12), torch.zeros((3, 2))])
        torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)

    def test_asymmetric_sparse_grid_matches_scalar_reference(self):
        rng = torch.Generator().manual_seed(7)
        dims = (4, 3, 2)
        coords = torch.tensor(list(itertools.product(*(range(n) for n in dims))), dtype=torch.int32)
        coords = coords[torch.randperm(len(coords), generator=rng)[:11]]
        attrs = torch.rand((len(coords), 6), generator=rng)
        points = torch.rand((300, 3), generator=rng) * torch.tensor(dims).add(2) - 1
        mw = SimpleNamespace(origin=torch.zeros(3), voxel_size=1., attrs=attrs)

        # Sum over all occupied cells using the scalar tent kernel. This is
        # independent of the production lookup, floor and fractional weights.
        centres = [tuple(x + .5 for x in c) for c in coords.tolist()]
        expected = []
        for point in points.tolist():
            weights = [math.prod(max(0., 1. - abs(p - c)) for p, c in zip(point, centre))
                       for centre in centres]
            weights = attrs.new_tensor(weights)
            expected.append(weights @ attrs / weights.sum().clamp_min(1e-12))
        actual = sample_material(mw, points, Index(coords, dims))
        torch.testing.assert_close(actual, torch.stack(expected), atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
