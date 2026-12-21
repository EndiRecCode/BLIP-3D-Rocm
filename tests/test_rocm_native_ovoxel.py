"""Contract checks for the optional O-Voxel extraction HIP build; CPU only."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from blip3d.rocm import native, ops, ovoxel
from blip3d.utils import backend

ROOT = Path(__file__).resolve().parents[1]


class NativeOVoxelBuild(unittest.TestCase):
    def test_scaffold_reads_pinned_sources_and_omits_postprocess(self):
        with tempfile.TemporaryDirectory() as d:
            build = Path(d)
            ovoxel._stage_build(build, ROOT / "third_party/TRELLIS.2", torch)
            for _, (destination, digest) in ovoxel.FILES.items():
                self.assertEqual(ovoxel._digest((build / destination).read_bytes()), digest)
            self.assertFalse((build / "o_voxel").exists())
            self.assertFalse(any(build.rglob("postprocess.py")))
            self.assertFalse(any(build.rglob("rasterize.cu")))
            self.assertFalse(any(build.rglob("flexible_dual_grid.cpp")))
            receipt = (build / ovoxel.PACKAGE / "build-receipt.json")
            self.assertEqual(json.loads(receipt.read_text()), ovoxel._receipt(torch))
            fake_dist = SimpleNamespace(locate_file=lambda p: build / p)
            with patch.object(ovoxel.metadata, "distribution", return_value=fake_dist):
                self.assertIs(ovoxel.require_pinned(), fake_dist)
                receipt.write_text("{}")
                with self.assertRaisesRegex(RuntimeError, "--ovoxel --rebuild"):
                    ovoxel.require_pinned()
            for flag in ("--no-deps", "--no-cache-dir", "--no-build-isolation"):
                self.assertIn(flag, ovoxel._pip_command(build))

    def test_reject_modified_source_blob_before_packaging(self):
        with tempfile.TemporaryDirectory() as d, patch.object(ovoxel.subprocess, "run") as git:
            git.return_value = SimpleNamespace(returncode=0, stdout=b"not the pinned blob")
            with self.assertRaisesRegex(RuntimeError, "source digest mismatch"):
                ovoxel._stage_build(Path(d), Path(d), torch)

    def test_setup_only_calls_hip_extension_with_two_sources(self):
        recipe = ovoxel.TEMPLATES / "setup.py"
        extension = Mock()
        sdk = SimpleNamespace(BuildExtension=object(), CUDAExtension=extension, IS_HIP_EXTENSION=False)
        with patch.dict(sys.modules, {"torch.utils.cpp_extension": sdk}), patch("setuptools.setup") as setup:
            with self.assertRaisesRegex(RuntimeError, "must be built with ROCm"):
                runpy.run_path(str(recipe))
            extension.assert_not_called()
            setup.assert_not_called()
            sdk.IS_HIP_EXTENSION = True
            runpy.run_path(str(recipe))
            kwargs = extension.call_args.kwargs
            self.assertEqual(kwargs["sources"], ["src/hash/hash.cu", "bindings.cu"])
            self.assertEqual(kwargs["name"], "blip3d_ovoxel_hip._C")
            flags = kwargs["extra_compile_args"]["nvcc"]
            self.assertIn("--offload-arch=gfx942", flags)
            self.assertNotIn("-gencode", " ".join(flags))
            self.assertEqual(setup.call_args.kwargs["name"], ovoxel.DIST)

    def test_torch_hipifier_translates_the_pinned_binding_and_hash_boundaries(self):
        # This is the real Torch hipification text pass, not a compiler or GPU test.
        from torch.utils.hipify import hipify_python
        with tempfile.TemporaryDirectory() as d:
            build = Path(d)
            ovoxel._stage_build(build, ROOT / "third_party/TRELLIS.2", torch)
            sources = [str(build / relative) for relative in ("src/hash/hash.cu", "bindings.cu")]
            outputs = hipify_python.hipify(
                project_directory=d, output_directory=d, includes=[str(build / "*")],
                extra_files=sources, is_pytorch_extension=True, hipify_extra_files_only=True,
                show_progress=False,
            )
            hash_source, binding = [Path(outputs[s].hipified_path).read_text() for s in sources]
            self.assertIn("<hip/hip_runtime.h>", hash_source)
            self.assertIn("hipGetLastError()", binding)
            for name in ("hashmap_insert_3d_idx_as_val_cuda", "hashmap_lookup_3d_cuda"):
                self.assertIn(name, hash_source)
                self.assertIn(name, binding)
            self.assertIn("if (!coords.size(0)) return", binding)


class NativeOVoxelDispatch(unittest.TestCase):
    def test_independent_selection_and_option_validation(self):
        with patch.dict(os.environ, {native.EXTRACTOR_ENV: "o_voxel"}):
            self.assertEqual(native.extractor_from_env(), "o_voxel")
            self.assertEqual(native.selected("portable", "portable", native.extractor_from_env()), ["o_voxel"])
            self.assertEqual(native.selected("flex_gemm", "cumesh", "o_voxel"), ["flex_gemm", "cumesh", "o_voxel"])
        with patch.dict(os.environ, {native.EXTRACTOR_ENV: "wrong"}):
            with self.assertRaisesRegex(ValueError, "invalid ROCm mesh extractor"):
                native.extractor_from_env()

    def test_opt_in_extraction_has_no_failure_fallback(self):
        args = (object(), object(), object(), object(), object())
        with patch.object(backend, "rocm_mesh_extractor", return_value="portable"), \
             patch.object(ops, "_portable_dual_mesh", return_value="portable") as portable, \
             patch.object(ovoxel, "extract") as extract:
            self.assertEqual(ops.dual_mesh(*args, grid_size=512), "portable")
            portable.assert_called_once()
            extract.assert_not_called()
        with patch.object(backend, "rocm_mesh_extractor", return_value="o_voxel"), \
             patch.object(ops, "_portable_dual_mesh") as portable, \
             patch.object(ovoxel, "extract", side_effect=RuntimeError("hash failure")):
            with self.assertRaisesRegex(RuntimeError, "hash failure"):
                ops.dual_mesh(*args, grid_size=512)
            portable.assert_not_called()

    def test_non_hip_request_is_not_treated_as_native_execution(self):
        coords = torch.zeros((1, 3), dtype=torch.int32)
        with patch.object(ovoxel, "_extractor") as load:
            with self.assertRaisesRegex(RuntimeError, "requires real ROCm tensors"):
                ovoxel.extract(coords, coords, coords, coords, aabb=[[0, 0, 0], [1, 1, 1]], grid_size=2)
            load.assert_not_called()

    def test_selected_extractor_is_frozen_and_cuda_ignores_hip_options(self):
        code = """
import os, sys, torch
from blip3d.rocm import native
from blip3d.utils import backend
torch.version.hip = 'mock-for-routing' if sys.argv[1] == 'hip' else None
os.environ[native.EXTRACTOR_ENV] = 'o_voxel'
backend.setup('eval')
if torch.version.hip:
    assert backend.uses_portable_mesh()
    assert backend.rocm_mesh_extractor() == 'o_voxel'
    assert os.environ['SPARSE_CONV_BACKEND'] == 'portable'
    os.environ[native.EXTRACTOR_ENV] = 'portable'
    try:
        backend.setup('eval')
    except RuntimeError as exc:
        assert 'cannot switch' in str(exc)
    else:
        raise AssertionError('HIP backend changed after setup')
else:
    assert not backend.uses_portable_mesh()
    assert backend.rocm_mesh_extractor() == 'portable'
    assert os.environ['SPARSE_CONV_BACKEND'] == 'flex_gemm'
assert 'o_voxel' not in sys.modules
assert 'blip3d_ovoxel_hip' not in sys.modules
"""
        for target in ("hip", "cuda"):
            subprocess.run([sys.executable, "-B", "-c", code, target], check=True)

    def test_decoder_must_be_wired_to_the_actual_extractor_dispatcher(self):
        ovoxel.require_decoder_dispatch(ops.dual_mesh)
        for missing in (None, ops._portable_dual_mesh):
            with self.assertRaisesRegex(RuntimeError, "decoder is not wired"):
                ovoxel.require_decoder_dispatch(missing)

    def test_native_receipt_requires_pin_and_reference_fingerprint(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / native.NATIVE_REPORT
            row = {
                "commit": ovoxel.PIN, "operation": native.OPERATIONS["o_voxel"],
                "device": "cuda:0", "hip_runtime": "fixture",
                "extraction_source": ovoxel.FILES["o-voxel/o_voxel/convert/flexible_dual_grid.py"][1],
            }
            path.write_text(json.dumps({"o_voxel": row}))
            self.assertEqual(native.verify_use(path, ["o_voxel"]), {"o_voxel": row})
            row["extraction_source"] = "wrong"
            path.write_text(json.dumps({"o_voxel": row}))
            with self.assertRaisesRegex(RuntimeError, "No fallback accepted"):
                native.verify_use(path, ["o_voxel"])
