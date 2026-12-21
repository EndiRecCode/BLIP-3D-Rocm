"""Offline portable integration test: python -m unittest discover -s tests"""
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]


class PortableExport(unittest.TestCase):
    def test_real_glb_materials_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"smoke"
            subprocess.run([sys.executable,"tools/rocm.py","smoke","--cpu","--out",str(out)],cwd=ROOT,check=True)
            data=(out/"full.glb").read_bytes()
            n=struct.unpack_from("<I",data,12)[0]
            doc=json.loads(data[20:20+n]); binary=data[28+n:]
            primitives=[prim for mesh in doc["meshes"] for prim in mesh["primitives"]]
            materials=[doc["materials"][prim["material"]] for prim in primitives]
            self.assertEqual({m["alphaMode"] for m in materials},{"OPAQUE","BLEND"})
            self.assertTrue(all("NORMAL" in prim["attributes"] for prim in primitives))
            self.assertEqual(len(doc["images"]),2)
            material=next(m for m in materials if m["alphaMode"]=="BLEND")
            def pixels(field):
                tid=material["pbrMetallicRoughness"][field]["index"]
                im=doc["images"][doc["textures"][tid]["source"]]
                v=doc["bufferViews"][im["bufferView"]]; i=v.get("byteOffset",0)
                return np.array(Image.open(io.BytesIO(binary[i:i+v["byteLength"]])))
            rgba=pixels("baseColorTexture")
            np.testing.assert_equal(rgba[1,1],[255,0,0,255]); np.testing.assert_equal(rgba[1,2],[0,255,0,153])
            mr=pixels("metallicRoughnessTexture")
            np.testing.assert_allclose(mr[1,1],[0,230,26],atol=1)
            self.assertTrue((out/"tiny-model/full.glb").is_file())
            self.assertTrue((out/"fixture-latents.safetensors").is_file())

    def test_no_gpu_no_false_success(self):
        import torch
        if torch.cuda.is_available() and torch.version.hip: self.skipTest("needs a no-HIP host")
        with tempfile.TemporaryDirectory() as tmp:
            paths=Path(tmp)/"paths.yaml"
            paths.write_text("{}\n")
            runs=Path(tmp)/"runs"
            p=subprocess.run([sys.executable,"tools/rocm.py","run","--out",str(runs),"--paths",str(paths),
                              "--text","test","--minutes","1"],cwd=ROOT,capture_output=True)
            self.assertNotEqual(p.returncode,0)
            out,=runs.iterdir()
            self.assertEqual(json.loads((out/"status.json").read_bytes())["status"],"failed")
            expected = "No visible ROCm GPU" if torch.version.hip else "installed build has no HIP runtime"
            self.assertIn(expected,(out/"run.log").read_text())
            self.assertFalse((out/"full.glb").exists())

    def test_cuda_defaults_unchanged(self):
        # Run in a separate process: backend selection is deliberately immutable once imported.
        import torch
        if torch.version.hip: self.skipTest("automatic HIP selection is correct on this host")
        code=("from blip3d.utils.backend import setup; setup('eval'); "
              "from trellis2.modules.sparse import config; "
              "assert config.CONV=='flex_gemm' and config.ATTN=='flash_attn'")
        env=dict(os.environ)
        for key in ("BLIP3D_TEST_PORTABLE","SPARSE_CONV_BACKEND","SPARSE_ATTN_BACKEND"): env.pop(key,None)
        subprocess.run([sys.executable,"-c",code],cwd=ROOT,env=env,check=True)
