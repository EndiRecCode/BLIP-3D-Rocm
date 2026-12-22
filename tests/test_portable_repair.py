"""Offline behavior checks for the opt-in shape.obj repair CLI and topology contract."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from blip3d.portable.repair import cap_small_boundaries, topology_stats
from tools.repair_shape import load_shape

CLI = Path(__file__).resolve().parents[1] / "tools/repair_shape.py"


def open_box():
    v = np.array([(0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(0,1,1)], dtype=float)
    f = np.array([(0,2,1),(0,3,2),(0,1,5),(0,5,4),(1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)])
    return v, f


class ConservativeRepair(unittest.TestCase):
    def checked(self, v, f, **kw):
        cap, r = cap_small_boundaries(v, f, **kw)
        after = np.concatenate((f, cap))
        self.assertEqual(r["before"], topology_stats(v, f))
        self.assertEqual(r["after"], topology_stats(v, after))
        return cap, r

    def test_planar_open_rim_is_capped_with_opposite_winding(self):
        v, f = open_box()
        untouched = f.copy()
        cap, r = self.checked(v, f, max_diameter=1.5)
        self.assertEqual((r["loops_capped"], len(cap)), (1, 2))
        np.testing.assert_array_equal(f, untouched)
        self.assertEqual(r["before"]["boundary_edges"], 4)
        self.assertEqual(r["after"]["boundary_edges"], 0)
        self.assertEqual(r["after"]["winding_conflicts"], 0)
        cap2, r2 = self.checked(v, np.concatenate((f, cap)), max_diameter=1.5)
        self.assertEqual((len(cap2), r2["loops_capped"]), (0, 0))

    def test_large_warped_and_flipped_rims_are_not_capped(self):
        v, f = open_box()
        self.assertEqual(self.checked(v, f, max_diameter=1.1)[1]["skipped_components"], {"diameter": 1})
        v[4, 2] += .35
        self.assertEqual(self.checked(v, f, max_diameter=2)[1]["skipped_components"], {"degenerate_or_nonplanar": 1})
        v, f = open_box()
        f[3] = f[3, ::-1]
        cap, r = self.checked(v, f, max_diameter=2)
        self.assertEqual(len(cap), 0)
        self.assertGreater(r["before"]["winding_conflicts"], 0)

    def test_perimeter_limit_is_strict(self):
        v, f = open_box()
        cap, report = self.checked(v, f, max_diameter=2, max_perimeter=4)
        self.assertEqual(len(cap), 0)
        self.assertEqual(report["skipped_components"], {"perimeter": 1})
        cap, _ = self.checked(v, f, max_diameter=2, max_perimeter=4.01)
        self.assertEqual(len(cap), 2)

    def test_small_hole_closes_but_wide_opening_is_left_alone(self):
        v, f = open_box()
        for res in (512, 1024):
            small = v / res
            large = 12 * small + [0.2, 0, 0]
            merged = np.concatenate((small, large))
            faces = np.concatenate((f, f + len(v)))
            original_v, original_f = merged.copy(), faces.copy()
            cap, report = self.checked(merged, faces, max_diameter=2 / res, max_perimeter=0.03)
            self.assertEqual((len(cap), report["loops_capped"]), (2, 1))
            self.assertEqual((report["before"]["boundary_edges"], report["after"]["boundary_edges"]), (8, 4))
            self.assertEqual(report["after"]["nonmanifold_edges"], 0)
            self.assertLess(cap.max(), len(v))
            np.testing.assert_array_equal(merged, original_v)
            np.testing.assert_array_equal(faces, original_f)

    def test_vertex_only_contact_with_separate_closed_shell_rejected(self):
        v, f = open_box()
        v = np.vstack((v, [[-2,0,1],[0,-2,1],[0,0,3]]))
        f = np.vstack((f, [[4,8,9],[4,10,8],[4,9,10],[8,10,9]]))
        cap, r = self.checked(v, f, max_diameter=1.5)
        self.assertEqual(len(cap), 0)
        self.assertEqual(r["skipped_components"], {"disconnected_vertex_fan": 1})
        self.assertEqual(r["before"]["nonmanifold_edges"], 0)

    def test_disconnected_triangle_does_not_get_a_duplicate_reverse_face(self):
        v = np.array([(0.,0.,0.),(.1,0.,0.),(0.,.1,0.)])
        f = np.array([(0,1,2)])
        cap, r = self.checked(v, f, max_diameter=1)
        self.assertFalse(len(cap))
        self.assertEqual(r["skipped_components"], {"normal_conflict": 1})

    def test_cli_stats_by_default_then_opt_in_keeps_original_and_appends_faces(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            v, f = open_box()
            v /= 1024
            data = "# Shape API fixture\n"+"\n".join(
                [f"v {a:.12g} {b:.12g} {c:.12g}" for a,b,c in v]+[f"f {a+1} {b+1} {c+1}" for a,b,c in f])
            src = path/"shape.obj"
            src.write_bytes(data.encode("ascii"))
            args = [sys.executable, str(CLI), str(src)]
            stats, caps = path/"info", path/"caps"
            subprocess.run([*args, "--out", str(stats)], capture_output=True, check=True, timeout=30)
            self.assertEqual([x.name for x in stats.iterdir()], ["report.json"])
            self.assertEqual(json.loads((stats/"report.json").read_text())["mode"], "stats_only")
            subprocess.run([*args, "--out", str(caps), "--repair", "--resolution", "1024"],
                           capture_output=True, check=True, timeout=30)
            repaired = caps/"shape.repaired.obj"
            self.assertTrue(repaired.read_bytes().startswith(src.read_bytes()+b"\n"))
            before = src.read_bytes()
            with repaired.open("rb") as stream:
                v2, f2, _ = load_shape(stream)
            report = json.loads((caps/"report.json").read_text())
            self.assertEqual(topology_stats(v2, f2), report["after"])
            self.assertEqual(report["after"]["boundary_edges"], 0)
            np.testing.assert_array_equal(v2, v)
            np.testing.assert_array_equal(f2[:len(f)], f)
            attempt = subprocess.run([*args, "--out", str(caps), "--repair", "--resolution", "1024"],
                                     capture_output=True, timeout=30)
            self.assertNotEqual(attempt.returncode, 0)
            self.assertEqual(src.read_bytes(), before)

    def test_textured_objs_refused_without_output(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            src = path/"shape.obj"
            src.write_text("mtllib tex.mtl\nv 0 0 0\n")
            target = path/"out"
            p = subprocess.run([sys.executable, str(CLI), str(src), "--out", str(target)],
                               capture_output=True, timeout=30)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn(b"plain triangular faces", p.stderr)
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
