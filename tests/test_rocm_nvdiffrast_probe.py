"""These tests check the probe's oracle and failure paths, not ROCm hardware."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from tools import rocm_nvdiffrast_probe as probe


class ReferenceTests(unittest.TestCase):
    def test_pixel_center_and_perspective_correction(self):
        # Pixel (1,1) of a 4x4 image has affine weights (1/4, 3/8, 3/8).
        pos = np.array([[-1., -1., -.5, 1.], [2., -2., .5, 2.], [-4., 4., 2., 4.]])
        rast, attr, safe = probe.reference(pos, [[0, 1, 2]], np.eye(3), 4, 4)
        self.assertTrue(safe[1, 1] and safe[3, 3])
        self.assertEqual(rast[3, 3, 3], 0)
        np.testing.assert_allclose(rast[1, 1], [8/17, 6/17, 5/32, 1])
        np.testing.assert_allclose(attr[1, 1], [8/17, 6/17, 3/17])

    def test_nearer_triangle_wins_independent_of_draw_order(self):
        pos = np.array([[-1., -1., -.5, 1.], [1., -1., -.5, 1.], [-1., 1., -.5, 1.]])
        far = pos.copy()
        far[:, 2] += 1
        verts = np.vstack([pos, far])
        attrs = np.repeat([[1.], [2.]], repeats=3, axis=0)
        faces = [[0, 1, 2], [3, 4, 5]]
        for order, expected_id in [(faces, 1), (faces[::-1], 2)]:
            rast, inter, _ = probe.reference(verts, order, attrs, 8, 8)
            self.assertEqual(rast[2, 2, 3], expected_id)
            self.assertAlmostEqual(inter[2, 2, 0], 1)

    def test_fixture_covers_more_than_one_wave_and_detects_corruption(self):
        pos, tri, attr = probe.fixture()
        rast, out, safe = expected = probe.reference(pos, tri, attr)
        stats = probe.compare(rast, out, expected)
        self.assertEqual(stats["visible_triangles"], len(tri))
        self.assertGreater(len(tri), 64)
        self.assertGreater(stats["checked_foreground"], 5000)
        self.assertGreater(stats["checked_background"], 5000)
        for mask in [safe & (rast[..., 3] == 0), safe & (rast[..., 3] > 32)]:
            bad = rast.copy()
            bad[mask, 3] += 1
            with self.assertRaisesRegex(ValueError, "wrong triangle IDs"):
                probe.compare(bad, out, expected)
        for delta in [0.1, float("nan")]:
            with self.assertRaises(ValueError):
                probe.compare(rast, out + delta, expected)

    def test_cli_never_treats_no_gpu_as_a_pass(self):
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
        p = subprocess.run([sys.executable, str(root / "tools/rocm_nvdiffrast_probe.py")],
                           capture_output=True, text=True, env=env, timeout=60, check=False)
        self.assertEqual(p.returncode, 2, p.stderr + p.stdout)
        self.assertEqual(json.loads(p.stdout)["status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
