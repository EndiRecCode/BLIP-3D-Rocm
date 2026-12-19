"""Independent synthetic checks for the CPU topology used before PBR packing."""

import unittest

import numpy as np

from blip3d.rocm.mesh import clean_surface, corner_normals, split_normals, to_glb_axes


class MeshTopology(unittest.TestCase):
    def test_smooth_fan_and_hard_edge(self):
        fold = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, .5)], dtype=np.float32)
        faces = np.array([(0, 1, 2), (1, 3, 2)])
        smooth = split_normals(fold, faces)
        self.assertEqual(len(smooth.positions), 4)
        cn = corner_normals(fold, faces)
        np.testing.assert_allclose(cn[0, 1], cn[1, 0], atol=1e-7)
        np.testing.assert_allclose(cn[0, 2], cn[1, 2], atol=1e-7)
        self.assertGreater(float(cn[0, 1, 2]), .9)
        hard = split_normals(fold, faces, crease_degrees=30)
        self.assertEqual(len(hard.positions), 6)
        np.testing.assert_allclose(np.linalg.norm(hard.normals, axis=1), 1, atol=1e-6)
        self.assertLess(float(hard.normals[hard.faces[0, 1]] @ hard.normals[hard.faces[1, 0]]), .9)

    def test_cube_does_not_merge_sharp_corner_normals(self):
        v = np.array([(0, 0, 0),(1, 0, 0),(1, 1, 0),(0, 1, 0),
                      (0, 0, 1),(1, 0, 1),(1, 1, 1),(0, 1, 1)])
        f = np.array([(0, 2, 1),(0, 3, 2),(4, 5, 6),(4, 6, 7),
                      (0, 1, 5),(0, 5, 4),(1, 2, 6),(1, 6, 5),
                      (2, 3, 7),(2, 7, 6),(3, 0, 4),(3, 4, 7)])
        mesh = split_normals(v, f)
        self.assertEqual(len(mesh.positions), 24)
        np.testing.assert_array_equal(mesh.positions[mesh.faces], v[f])
        self.assertEqual(len(np.unique(mesh.normals[mesh.source_vertices == 0], axis=0)), 3)

    def test_boundary_and_nonmanifold_are_not_welded(self):
        vertices = np.array([(0,0,0),(1,0,0),(0,1,0),(0,-1,0),
                             (.1,-1,.1),(0,0,0),(1,0,0),(0,1,0)])
        faces = np.array([(0,1,2),(1,0,3),(1,0,4),(5,6,7)])
        s = split_normals(vertices, faces)
        self.assertEqual(len(s.positions), 12)
        np.testing.assert_array_equal(s.positions[s.faces], vertices[faces].astype(np.float32))

    def test_cleanup_keeps_reversed_faces_and_original_axis_transform(self):
        pos = np.array([(0,0,0),(1,0,0),(0,1,0),(2,2,2)])
        faces = np.array([(0,1,2),(0,2,1),(0,0,1)])
        v, f = clean_surface(pos, faces)
        np.testing.assert_array_equal(f, faces[:2])
        self.assertEqual(len(v), 3)
        basis = np.eye(3)
        self.assertAlmostEqual(np.linalg.det(to_glb_axes(basis)), 1.0)
        np.testing.assert_array_equal(to_glb_axes(np.array([[0,1,0]])), [[0,0,-1]])

    def test_malformed_faces_are_not_silently_truncated(self):
        v = np.array([(0,0,0),(1,0,0),(0,1,0)])
        with self.assertRaisesRegex(ValueError, "missing vertex"):
            clean_surface(v, [(0,1,3)])
        with self.assertRaisesRegex(ValueError, "non-degenerate"):
            clean_surface(v, [(0,0,1)])


if __name__ == "__main__":
    unittest.main()
