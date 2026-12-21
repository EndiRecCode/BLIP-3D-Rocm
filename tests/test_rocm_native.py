"""CPU checks for optional HIP routing and fail-closed readback. No GPU verdict."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from blip3d.rocm import native


class NativeOptions(unittest.TestCase):
    def test_select_independently_and_reject_bad_choice(self):
        for conv, mesh, packages in (
            ("portable", "portable", []), ("flex_gemm", "portable", ["flex_gemm"]),
            ("portable", "cumesh", ["cumesh"]), ("flex_gemm", "cumesh", ["flex_gemm", "cumesh"]),
        ):
            with self.subTest(conv=conv, mesh=mesh), patch.dict(
                os.environ, {native.SPARSE_ENV: conv, native.MESH_ENV: mesh}
            ):
                self.assertEqual(native.choices_from_env(), (conv, mesh))
                self.assertEqual(native.selected(conv, mesh), packages)
        with patch.dict(os.environ, {native.SPARSE_ENV: "wrong"}):
            with self.assertRaisesRegex(ValueError, "invalid ROCm backend"):
                native.choices_from_env()

    def test_install_has_strict_revision_and_no_dependency_upgrade(self):
        for name, (url, commit) in native.SOURCES.items():
            command = native.install_command(name)
            self.assertIn("--no-build-isolation", command)
            self.assertIn("--no-deps", command)
            self.assertIn("--no-cache-dir", command)
            self.assertEqual(command[-1], f"{name} @ git+{url}@{commit}")
            mock = Mock()
            mock.read_text.return_value = json.dumps(dict(url=url, vcs_info=dict(vcs="git", commit_id=commit)))
            with patch.object(native.metadata, "distribution", return_value=mock):
                native.require_pinned(name)
                mock.read_text.return_value = json.dumps(dict(url=url, vcs_info=dict(vcs="git", commit_id="a"*40)))
                with self.assertRaisesRegex(RuntimeError, native.SETUP_FLAGS[name]):
                    native.require_pinned(name)

    def test_rebuild_ignores_already_installed_pin(self):
        cpp = SimpleNamespace(ROCM_HOME="/not-a-real-sdk", IS_HIP_EXTENSION=True)
        with patch.object(torch.version, "hip", "mock-for-build-routing"), \
             patch.dict(sys.modules, {"torch.utils.cpp_extension": cpp}), \
             patch.object(native.Path, "is_file", return_value=True), \
             patch.object(native, "require_pinned") as pinned, \
             patch.object(native.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run:
            native.install(["flex_gemm"])
            run.assert_not_called()
            native.install(["flex_gemm"], rebuild=True)
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0], native.install_command("flex_gemm"))
            self.assertEqual(run.call_args.kwargs["env"]["GPU_ARCHS"], "gfx942")
            self.assertEqual(pinned.call_count, 2)

    def test_cpu_setup_does_not_invoke_pip(self):
        with patch.object(torch.version, "hip", None), patch.object(native.subprocess, "run") as process:
            with self.assertRaisesRegex(RuntimeError, "requires the ROCm PyTorch"):
                native.install(["flex_gemm"])
            process.assert_not_called()

    def test_workload_evidence_is_required_and_cpu_not_attested(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / native.NATIVE_REPORT
            self.assertEqual(native.verify_use(path, []), {})
            with self.assertRaisesRegex(RuntimeError, "No fallback accepted"):
                native.verify_use(path, ["flex_gemm"])
            native.record_use("flex_gemm", torch.ones(3))  # no observer (e.g. preflight)
            with native.observe_use(path), self.assertRaisesRegex(RuntimeError, "without a HIP tensor"):
                native.record_use("flex_gemm", torch.ones(3))
            self.assertFalse(path.exists())
            path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "No fallback accepted"):
                native.verify_use(path, ["flex_gemm"])

    def test_native_flex_keeps_portable_decoder_and_attention(self):
        # Simulate only backend selection and imports on CPU. No native probe.
        code = """
import os, sys, torch
from blip3d.rocm import native
from blip3d.utils import backend
torch.version.hip = 'mock-for-routing'
os.environ[native.SPARSE_ENV] = 'flex_gemm'
os.environ[native.MESH_ENV] = 'portable'
sys.modules['cumesh'] = None
sys.modules['o_voxel'] = None
backend.setup('eval')
from trellis2.modules import sparse as sp
from trellis2.models.sc_vaes.fdg_vae import flexible_dual_grid_to_mesh
from blip3d.rocm.ops import dual_mesh
assert backend.uses_portable_mesh() and flexible_dual_grid_to_mesh is dual_mesh
assert sp.config.CONV == 'flex_gemm' and sp.config.ATTN == 'sdpa'
"""
        subprocess.run([sys.executable, "-B", "-c", code], check=True)

    def test_cumesh_only_replaces_full_export_mesh(self):
        from blip3d.infer import export as infer_export
        v = torch.zeros(3, 3)
        f = torch.tensor([[0, 1, 2]], dtype=torch.int32)
        raw = SimpleNamespace(vertices=v, faces=f, attrs=object())
        patched_v = torch.ones_like(v)
        with patch.object(infer_export, "uses_portable_mesh", return_value=True), \
             patch.object(torch.version, "hip", "mock-for-routing"), \
             patch.dict(sys.modules, {"trellis2.modules.sparse": SimpleNamespace(
                 config=SimpleNamespace(CONV="flex_gemm")), "o_voxel": None}), \
             patch.dict(os.environ, {native.SPARSE_ENV: "flex_gemm", native.MESH_ENV: "cumesh"}), \
             patch.object(native, "fill_holes", return_value=(patched_v, f)) as fill, \
             patch("blip3d.rocm.material.export", return_value="full.glb") as writer:
            self.assertEqual(infer_export.export_glb(raw, "full.glb"), "full.glb")
        fill.assert_called_once_with(v, f)
        mesh = writer.call_args.args[0]
        self.assertIsNot(mesh, raw)
        self.assertIs(raw.vertices, v)
        self.assertIs(mesh.vertices, patched_v)
        self.assertIs(mesh.attrs, raw.attrs)

    def test_nvidia_export_is_still_the_original_o_voxel_route(self):
        from blip3d.infer import export as infer_export
        raw = SimpleNamespace(vertices=object(), faces=object(), attrs=object(),
                              coords=object(), layout=object(), voxel_size=object())
        original = Mock()
        o_voxel = SimpleNamespace(postprocess=SimpleNamespace(to_glb=original))
        with patch.object(infer_export, "uses_portable_mesh", return_value=False), \
             patch.object(torch.version, "hip", None), \
             patch.dict(sys.modules, {"trellis2.modules.sparse": SimpleNamespace(
                 config=SimpleNamespace(CONV="flex_gemm")), "o_voxel": o_voxel}), \
             patch.dict(os.environ, {native.SPARSE_ENV: "flex_gemm", native.MESH_ENV: "cumesh"}), \
             patch.object(infer_export, "_export_glb_split", return_value="original.glb"):
            self.assertEqual(infer_export.export_glb(raw, "full.glb"), "original.glb")
        self.assertEqual(original.call_count, 1)
        self.assertTrue(original.call_args.kwargs["remesh"])
        self.assertEqual(original.call_args.kwargs["decimation_target"], 200_000)


class CheckedCuMesh(unittest.TestCase):
    def setUp(self):
        self.v = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        self.f = torch.tensor([[0, 1, 2]], dtype=torch.int32)
        self.mesh = Mock()

    def test_preserved_init_calls_hole_fill_and_validates_repaired_mesh(self):
        repaired_f = torch.cat([self.f, self.f[:, [0, 2, 1]]])
        self.mesh.read.side_effect = [(self.v.clone(), self.f.clone()), (self.v, repaired_f)]
        sync = Mock()
        v, f = native._fill_mesh(torch, self.mesh, self.v, self.f, sync)
        self.mesh.fill_holes.assert_called_once_with(max_hole_perimeter=.03)
        self.assertEqual(sync.call_count, 4)
        torch.testing.assert_close(v, self.v)
        torch.testing.assert_close(f, repaired_f)

    def test_init_corruption_stops_before_hole_fill(self):
        for output in ((self.v, self.f[:, [0, 2, 1]]),
                       (self.v + 1., self.f),
                       (self.v.clone().fill_(float("nan")), self.f),
                       (self.v, self.f[:, :0]),
                       (self.v, self.f + 5),
                       (self.v, self.f.long())):
            with self.subTest(output=output):
                self.mesh.reset_mock()
                self.mesh.read.return_value = output
                with self.assertRaisesRegex(RuntimeError, "CuMesh init/read"):
                    native._fill_mesh(torch, self.mesh, self.v, self.f, lambda: None)
                self.mesh.fill_holes.assert_not_called()

    def test_invalid_repaired_indices_fail_not_fallback(self):
        self.mesh.read.side_effect = [(self.v, self.f), (self.v, self.f + 5)]
        with self.assertRaisesRegex(RuntimeError, "CuMesh fill_holes/read"):
            native._fill_mesh(torch, self.mesh, self.v, self.f, lambda: None)
