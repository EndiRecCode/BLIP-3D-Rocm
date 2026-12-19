"""Portable raw exporter tests; all fields are compact synthetic CPU fixtures."""
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from blip3d.rocm.material import alpha_face_modes, export_arrays


LAYOUT = dict(base_color=slice(0, 3), metallic=slice(3, 4), roughness=slice(4, 5), alpha=slice(5, 6))


def glb(path):
    payload = Path(path).read_bytes()
    magic, version, length = struct.unpack_from("<4sII", payload)
    assert (magic, version, length) == (b"glTF", 2, len(payload))
    size, what = struct.unpack_from("<I4s", payload, 12)
    assert what == b"JSON"
    doc = json.loads(payload[20:20 + size])
    bsize, what = struct.unpack_from("<I4s", payload, 20 + size)
    assert what == b"BIN\0" and 28 + size + bsize == length
    return doc, payload[28 + size:]


def accessor(doc, buf, idx):
    ac = doc["accessors"][idx]
    bv = doc["bufferViews"][ac["bufferView"]]
    dtype = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[ac["componentType"]]
    width = {"SCALAR":1, "VEC2":2, "VEC3":3, "VEC4":4}[ac["type"]]
    item = np.dtype(dtype).itemsize
    return np.ndarray(
        (ac["count"], width), dtype=dtype, buffer=buf,
        offset=bv.get("byteOffset", 0) + ac.get("byteOffset", 0),
        strides=(bv.get("byteStride", width * item), item),
    )


def image(doc, buf, index):
    entry = doc["images"][doc["textures"][index]["source"]]
    assert entry["mimeType"] == "image/png"
    bv = doc["bufferViews"][entry["bufferView"]]
    base = bv.get("byteOffset", 0)
    return np.asarray(Image.open(io.BytesIO(buf[base:base + bv["byteLength"]])))


def fixture():
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    offsets = np.array([[0, 0, 0], [2, 0, 1], [4, 0, 0], [6, 0, 1], [8, 0, 0], [10, 0, 0]], dtype=np.float32)
    xyz = (verts + offsets[:, None, :]).reshape(-1, 3)
    tri = np.arange(len(xyz), dtype=np.int32).reshape(-1, 3)
    tri[-1, 2] = tri[-1, 1]  # Kept in raw; unit placeholder normals still valid.
    attrs = np.zeros((len(xyz), 6), dtype=np.float32)
    attrs[:, :3] = np.tile(np.array([[.9, .1, .2],[.25, .6, .9],[.05, .75, .5]]), (6, 1))
    attrs[:, 3:5] = np.tile(np.array([[.6, .2],[.2, .5],[.9, .3]]), (6, 1))
    attrs[:, 5] = np.array([1, 1, 1, 0, 0, 0, 0, 1, 0, .985, .985, .985,
                             .999, .999, .999, 1, 1, 1])
    return xyz, tri, attrs


def rotated(xyz):
    return xyz[..., [0, 2, 1]] * [1, 1, -1]


class RawPBR(unittest.TestCase):
    def test_exact_alpha_rules(self):
        _, f, attrs = fixture()
        a = np.rint(attrs[:, 5] * 255).astype(np.uint8)
        np.testing.assert_array_equal(alpha_face_modes(f, a), [0,1,2,2,0,0])

    def test_glb_faces_normals_texture_sharing_channel_orientation_and_determinism(self):
        xyz, source, attrs = fixture()
        with tempfile.TemporaryDirectory() as d:
            first, second = Path(d) / "one.glb", Path(d) / "two.glb"
            self.assertEqual(export_arrays(xyz, source, attrs, LAYOUT, first), first)
            export_arrays(xyz, source, attrs, LAYOUT, second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            doc, buf = glb(first)

        self.assertEqual(len(doc["images"]), 2, "one PNG pair per raw page after alpha split")
        self.assertEqual(len(doc["textures"]), 2)
        mapping = {}
        for m in doc["meshes"]:
            for primitive in m["primitives"]:
                mat = doc["materials"][primitive["material"]]
                mode = mat["alphaMode"]
                self.assertEqual(mat.get("alphaCutoff"), .5 if mode == "MASK" else None)
                self.assertTrue(mat["doubleSided"], "cannot infer that the open raw surface is one-sided")
                pbr = mat["pbrMetallicRoughness"]
                rgba = image(doc, buf, pbr["baseColorTexture"]["index"])
                mr = image(doc, buf, pbr["metallicRoughnessTexture"]["index"])
                channels = primitive["attributes"]
                face_rows = accessor(doc, buf, primitive["indices"]).reshape(-1,3)
                positions = accessor(doc, buf, channels["POSITION"])
                normals = accessor(doc, buf, channels["NORMAL"])
                uv = accessor(doc, buf, channels["TEXCOORD_0"])
                np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-6)
                np.testing.assert_allclose(np.mod(uv[:,0] * rgba.shape[1],1), .5, atol=1e-5)
                np.testing.assert_allclose(np.mod(uv[:,1] * rgba.shape[0],1), .5, atol=1e-5)
                for local in face_rows:
                    observed = positions[local]
                    matching = np.flatnonzero(np.equal(rotated(xyz[source]),observed).all(axis=(1,2)))
                    self.assertEqual(len(matching),1, "exact face positions and winding retained")
                    original = matching[0]
                    self.assertNotIn(original, mapping)
                    mapping[original]=mode
                    xy = np.floor(uv[local] * (rgba.shape[1], rgba.shape[0])).astype(int)
                    expected = np.rint(255*attrs[source[original]]).astype(np.uint8)
                    np.testing.assert_array_equal(rgba[xy[:,1],xy[:,0]], expected[:,[0,1,2,5]])
                    np.testing.assert_array_equal(mr[xy[:,1],xy[:,0],1:3], expected[:,[4,3]])
                    a,b,c = observed
                    face_n = np.cross(b-a,c-a)
                    if np.linalg.norm(face_n):
                        np.testing.assert_allclose(normals[local] @ face_n / np.linalg.norm(face_n), 1.0, atol=1e-6)
        self.assertEqual(mapping,{0:"OPAQUE",1:"MASK",2:"BLEND",3:"BLEND",4:"OPAQUE",5:"OPAQUE"})

    def test_supplied_native_corner_normal_orientation(self):
        xyz, faces, attrs = fixture()
        n = np.broadcast_to(np.array([.6,.0,.8], dtype=np.float32), (len(faces),3,3)).copy()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "n.glb"
            export_arrays(xyz, faces, attrs, LAYOUT, path, corner_normals=n, double_sided=False)
            doc, buf = glb(path)
            self.assertTrue(all(not mat.get("doubleSided") for mat in doc["materials"]))
            for mesh in doc["meshes"]:
                for prim in mesh["primitives"]:
                    vals = accessor(doc,buf,prim["attributes"]["NORMAL"])
                    np.testing.assert_allclose(vals, np.tile([.6,.8,0],(len(vals),1)), atol=1e-6)

    def test_encoder_failure_preserves_existing_glb(self):
        xyz, faces, attrs = fixture()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "keep.glb"
            path.write_bytes(b"old valid export placeholder")
            with patch("trimesh.exchange.gltf.export_glb",side_effect=RuntimeError("test encoder refusal")):
                with self.assertRaisesRegex(RuntimeError, "test encoder"):
                    export_arrays(xyz, faces, attrs, LAYOUT, path)
            self.assertEqual(list(Path(d).iterdir()),[path])
            self.assertEqual(path.read_bytes(),b"old valid export placeholder")


if __name__ == "__main__":
    unittest.main()
