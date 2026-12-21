"""Use the actual portable writer and compare to the grouped result byte for byte."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import trimesh

from blip3d.rocm import material
from test_rocm_material import fixture, glb, LAYOUT

CLI = Path(__file__).resolve().parents[1] / "tools/rocm_group_raw_glb.py"


def write_glb(path, doc, bin_data):
    j = json.dumps(doc, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, len(j)+len(bin_data)+28, len(j), b"JSON")
                     + j + struct.pack("<I4s", len(bin_data), b"BIN\0") + bin_data)


class GroupRaw(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.src, self.dst = self.root/"full.glb", self.root/"group.glb"
        xyz, tri, attrs = fixture()
        with patch.object(material, "_FACE_PAGE", 2):
            material.export_arrays(xyz, tri, attrs, LAYOUT, self.src)

    def cli(self, src=None, dst=None):
        return subprocess.run([sys.executable, str(CLI), str(src or self.src), "--out", str(dst or self.dst)],
                              capture_output=True, timeout=30)

    def test_group_actual_multiple_page_pbr_output_without_changing_buffer_or_primitives(self):
        original = self.src.read_bytes()
        before, data = glb(self.src)
        p = self.cli()
        self.assertEqual(p.returncode, 0, p.stderr)
        out, bin_data = glb(self.dst)
        self.assertEqual(len(out["nodes"]), 1)
        self.assertEqual(len(out["meshes"]), 1)
        self.assertGreater(len(before["meshes"]), 3)
        self.assertEqual(out["meshes"][0]["primitives"], [x for m in before["meshes"] for x in m["primitives"]])
        self.assertEqual(bin_data, data)
        for k in ("accessors", "bufferViews", "textures", "images", "materials", "samplers", "scenes"):
            self.assertEqual(out[k], before[k])
        a = trimesh.load(str(self.src), force="scene", process=False)
        b = trimesh.load(str(self.dst), force="scene", process=False)
        self.assertEqual(a.to_geometry().bounds.tolist(), b.to_geometry().bounds.tolist())
        self.assertEqual(a.to_geometry().faces.size, b.to_geometry().faces.size)
        report = json.loads(p.stdout)
        self.assertEqual(report["triangles"], 6)
        self.assertEqual(report["bin_sha256"], hashlib.sha256(data).hexdigest())
        rerun = self.root/"group2.glb"
        self.assertEqual(self.cli(dst=rerun).returncode, 0)
        self.assertEqual(rerun.read_bytes(), self.dst.read_bytes())
        self.assertEqual(self.src.read_bytes(), original)

    def test_reject_unsupported_transform_and_malformed_references(self):
        for kind in ("matrix", "instance", "extensions", "image_ref", "animation", "accessor_range"):
            with self.subTest(kind=kind):
                before, data = glb(self.src)
                if kind == "matrix":
                    before["nodes"][1]["matrix"] = [1,0,0,0,0,1,0,0,0,0,1,0,1,0,0,1]
                elif kind == "instance":
                    before["nodes"][2]["mesh"] = before["nodes"][1]["mesh"]
                elif kind == "extensions":
                    before["meshes"][0]["primitives"][0]["extensions"] = {}
                elif kind == "image_ref":
                    before["textures"][0]["source"] = len(before["images"])
                elif kind == "animation":
                    before["animations"] = []
                else:
                    before["accessors"][0]["byteOffset"] = len(data)
                mutated = self.root/"mutated.glb"
                write_glb(mutated, before, data)
                p = self.cli(src=mutated)
                self.assertNotEqual(p.returncode, 0)
                self.assertIn(b"not grouped", p.stderr)
                self.assertFalse(self.dst.exists())
                self.assertEqual(len(list(self.root.glob(".blip-group-*"))), 0)

    def test_no_in_place_or_overwrite_and_reject_truncated_bin(self):
        original = self.src.read_bytes()
        self.assertNotEqual(self.cli(dst=self.src).returncode, 0)
        self.assertEqual(self.src.read_bytes(), original)
        self.dst.write_bytes(b"keep")
        self.assertNotEqual(self.cli().returncode, 0)
        self.assertEqual(self.dst.read_bytes(), b"keep")
        bad = self.root/"truncated.glb"
        bad.write_bytes(original[:-4])
        sibling = self.root/"new.glb"
        self.assertNotEqual(self.cli(src=bad, dst=sibling).returncode, 0)
        self.assertFalse(sibling.exists())


if __name__ == "__main__":
    unittest.main()
