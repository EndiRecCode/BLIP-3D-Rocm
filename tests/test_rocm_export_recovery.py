"""Shape recovery remains usable when the material stage fails."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import trimesh

from blip3d.infer import pipeline
from blip3d.infer.export import Latents


class ExportRecovery(unittest.TestCase):
    def test_shape_and_prior_checkpoint_survive_bake_failure(self):
        mesh = SimpleNamespace(
            vertices=torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
            faces=torch.tensor([[0, 1, 2]], dtype=torch.int32),
            attrs=torch.ones((3, 6)),
        )
        lat = Latents(torch.zeros((3, 4), dtype=torch.int32), torch.zeros((3, 1)),
                      torch.ones((3, 6)), resolution=512)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "latents.safetensors").write_bytes(b"prior verified checkpoint")

            def bake_fail(_mesh, target):
                self.assertEqual(Path(target).name, "full.glb")
                self.assertEqual(set(p.name for p in out.iterdir()),
                                 {"shape.glb", "shape.obj", "latents.safetensors"})
                raise RuntimeError("controlled PBR failure")

            with patch.object(pipeline, "decode", return_value=mesh), \
                    patch.object(pipeline, "export_glb", side_effect=bake_fail):
                with self.assertRaisesRegex(RuntimeError, "controlled PBR failure"):
                    pipeline.export_decoded(SimpleNamespace(shape=None, tex=None), lat, tmp)

            model = trimesh.load(str(out / "shape.glb"), force="mesh", process=False)
            self.assertEqual(len(model.faces), 1)
            self.assertIn("f 1 2 3", (out / "shape.obj").read_text())
            self.assertEqual((out / "latents.safetensors").read_bytes(),
                             b"prior verified checkpoint")
            self.assertFalse((out / "full.glb").exists())
            self.assertEqual(lat.info["n_faces"], 1)

    def test_shape_write_failure_does_not_replace_previous_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "shape.obj"
            p.write_bytes(b"existing")
            def fail(temp):
                Path(temp).write_bytes(b"incomplete")
                raise OSError("synthetic disk failure")
            with self.assertRaisesRegex(OSError, "synthetic disk failure"):
                pipeline._publish_shape(p, fail)
            self.assertEqual(p.read_bytes(), b"existing")
            self.assertEqual(list(p.parent.iterdir()), [p])


if __name__ == "__main__":
    unittest.main()
