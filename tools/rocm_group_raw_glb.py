#!/usr/bin/env python3
"""Group BLIP-3D's raw portable GLB into one mesh; copy the BIN chunk unchanged."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile


MAX_JSON = 64 * 1024 * 1024
IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _index(i, items, what):
    _require(type(i) is int and 0 <= i < len(items), f"invalid {what} index")
    return items[i]


def _known(obj, keys, what):
    _require(isinstance(obj, dict) and set(obj) <= set(keys.split()), f"unsupported {what} fields")


def _identity_node(node, allowed):
    _known(node, allowed + " matrix", "node")
    _require(node.get("matrix", IDENTITY) == IDENTITY, "non-identity node transform")
    _require(isinstance(node.get("name", ""), str), "invalid node name")


def _no_extensions(obj):
    stack = [obj]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            _require("extensions" not in item and "uri" not in item, "extensions and external/data URIs are unsupported")
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)


def group_tree(doc, bin_size):
    """Supported scene: one root, one identity leaf per mesh, raw triangle primitives."""
    _known(doc, "scene scenes asset accessors meshes nodes buffers bufferViews images textures materials samplers", "glTF")
    _no_extensions(doc)
    asset = doc["asset"]
    _require(asset.get("version") == "2.0", "expected glTF 2.0 asset")
    _require(len(doc["scenes"]) == 1 and type(doc.get("scene", 0)) is int and doc.get("scene", 0) == 0,
             "expected one scene")
    scene = doc["scenes"][0]
    _known(scene, "nodes name", "scene")
    _require(scene.get("nodes") == [0] and type(scene["nodes"][0]) is int, "expected one scene root at node 0")

    meshes, nodes = doc["meshes"], doc["nodes"]
    _require(len(meshes) > 0 and len(nodes) == len(meshes) + 1, "expected one root and one leaf per mesh")
    root = nodes[0]
    _identity_node(root, "name children")
    children = root["children"]
    _require(isinstance(children, list) and all(type(i) is int for i in children)
             and sorted(children) == list(range(1, len(nodes))), "expected unique leaf nodes directly under root")
    refs = []
    for i in children:
        n = nodes[i]
        _identity_node(n, "name mesh")
        refs.append(n["mesh"])
    _require(all(type(i) is int for i in refs) and sorted(refs) == list(range(len(meshes))),
             "source meshes must be referenced once each")

    buffers, views = doc["buffers"], doc["bufferViews"]
    _require(len(buffers) == 1, "expected one embedded buffer")
    _known(buffers[0], "byteLength", "buffer")
    length = buffers[0]["byteLength"]
    _require(type(length) is int and 0 < length <= bin_size <= length+3, "BIN and buffer size differ")
    for v in views:
        _known(v, "buffer byteOffset byteLength byteStride target name", "buffer view")
        off, size = v.get("byteOffset", 0), v["byteLength"]
        _require(type(v["buffer"]) is int and v["buffer"] == 0 and type(off) is int and type(size) is int
                 and off >= 0 and size > 0 and off+size <= length, "invalid embedded buffer view")
    for a in doc["accessors"]:
        _known(a, "bufferView byteOffset componentType count type min max normalized name", "accessor")
        v = _index(a["bufferView"], views, "accessor buffer view")
        element = {5121: 1, 5123: 2, 5125: 4, 5126: 4}.get(a["componentType"])
        width = {"SCALAR":1, "VEC2":2, "VEC3":3, "VEC4":4}.get(a["type"])
        n, off = a["count"], a.get("byteOffset", 0)
        _require(element and width and type(n) is int and n > 0 and type(off) is int and off >= 0,
                 "invalid raw accessor dimensions")
        stride = v.get("byteStride", element * width)
        _require(type(stride) is int and stride >= element*width and stride % element == 0
                 and (off + v.get("byteOffset", 0)) % element == 0
                 and off+(n-1)*stride+element*width <= v["byteLength"], "invalid raw accessor range")
    for im in doc.get("images", []):
        _known(im, "bufferView mimeType name", "image")
        _index(im["bufferView"], views, "image buffer view")
        _require(im["mimeType"] in ("image/png", "image/jpeg"), "unsupported embedded image type")
    for t in doc.get("textures", []):
        _known(t, "source sampler name", "texture")
        _index(t["source"], doc.get("images", []), "image")
        if "sampler" in t:
            _index(t["sampler"], doc.get("samplers", []), "sampler")
    for m in doc.get("materials", []):
        pbr = m.get("pbrMetallicRoughness", {})
        for owner, fields in (
            (pbr, ("baseColorTexture", "metallicRoughnessTexture")),
            (m, ("emissiveTexture", "normalTexture", "occlusionTexture")),
        ):
            for field in fields:
                if field in owner:
                    _index(owner[field]["index"], doc.get("textures", []), "material texture")

    accessors = doc["accessors"]
    primitives = []
    triangles = 0
    for i in refs:   # Preserve original scene traversal and primitive order.
        m = meshes[i]
        _known(m, "name primitives extras", "mesh")
        _require(m.get("extras", {}) == {} and m["primitives"], "non-empty primitive list and empty mesh metadata required")
        for prim in m["primitives"]:
            _known(prim, "attributes indices mode material", "primitive")
            _require(prim.get("mode", 4) == 4, "only triangle primitives supported")
            attr = prim["attributes"]
            _require("POSITION" in attr and set(attr) <= {"POSITION", "NORMAL", "TEXCOORD_0"},
                     "only raw positions/normals/UVs supported")
            position = _index(attr["POSITION"], accessors, "position")
            for semantic, accessor_id in attr.items():
                a = _index(accessor_id, accessors, "attribute")
                _require(a["componentType"] == 5126 and a["count"] == position["count"]
                         and a["type"] == ("VEC2" if semantic == "TEXCOORD_0" else "VEC3"),
                         "incompatible raw attribute")
            ind = _index(prim["indices"], accessors, "indices")
            _require(ind["componentType"] in (5121, 5123, 5125) and ind["type"] == "SCALAR"
                     and ind["count"] % 3 == 0, "expected unsigned triangle indices")
            low, high = ind.get("min", [None]), ind.get("max", [None])
            _require(len(low) == 1 and len(high) == 1 and type(low[0]) is int and type(high[0]) is int
                     and 0 <= low[0] <= high[0] < position["count"], "invalid triangle index bounds")
            if "material" in prim:
                _index(prim["material"], doc.get("materials", []), "material")
            triangles += ind["count"] // 3
            primitives.append(prim)
    grouped = {**doc, "meshes": [{"name": "BLIP-3D Raw Surface", "primitives": primitives}],
               "nodes": [{"name": "BLIP-3D Raw Surface", "mesh": 0}]}
    return grouped, dict(nodes_before=len(nodes), nodes_after=1, meshes_before=len(meshes), meshes_after=1,
                         primitives=len(primitives), triangles=triangles, bin_bytes=bin_size)


def _read(stream, n):
    data = stream.read(n)
    _require(len(data) == n, "truncated GLB")
    return data


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        _require(key not in out, "duplicate JSON key")
        out[key] = value
    return out


def _invalid_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def group_file(src, dst):
    """No in-place updates. Use a hard link in the destination directory as atomic no-clobber."""
    src, dst = Path(src), Path(dst)
    _require(src.suffix.lower() == dst.suffix.lower() == ".glb", "use separate .glb input and output")
    _require(not os.path.lexists(dst), "destination already exists; choose a fresh path")
    with src.open("rb") as stream:
        magic, version, total = struct.unpack("<4sII", _read(stream, 12))
        _require(magic == b"glTF" and version == 2 and total == os.fstat(stream.fileno()).st_size,
                 "invalid GLB 2.0 header")
        size, tag = struct.unpack("<I4s", _read(stream, 8))
        _require(tag == b"JSON" and 0 < size <= MAX_JSON and size % 4 == 0, "invalid/too large JSON chunk")
        doc = json.loads(_read(stream, size), object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant)
        bin_size, tag = struct.unpack("<I4s", _read(stream, 8))
        _require(tag == b"BIN\0" and bin_size % 4 == 0 and stream.tell()+bin_size == total,
                 "expected exactly one embedded BIN chunk")
        grouped, report = group_tree(doc, bin_size)
        payload = json.dumps(grouped, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        payload += b" " * (-len(payload) % 4)
        digest = hashlib.sha256()
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=dst.parent, prefix=".blip-group-", delete=False) as handle:
                temp = Path(handle.name)
                handle.write(struct.pack("<4sIII4s", b"glTF", 2, len(payload)+bin_size+28, len(payload), b"JSON"))
                handle.write(payload)
                handle.write(struct.pack("<I4s", bin_size, b"BIN\0"))
                left = bin_size
                while left:
                    data = _read(stream, min(left, 1 << 20))
                    digest.update(data)
                    handle.write(data)
                    left -= len(data)
                handle.flush()
            os.link(temp, dst)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
        return dict(report, bin_sha256=digest.hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", help="raw portable full.glb")
    p.add_argument("--out", required=True, help="different, new .glb path; parent directory must exist")
    a = p.parse_args()
    try:
        report = group_file(a.source, a.out)
    except (ValueError, KeyError, TypeError, RecursionError, AttributeError, OSError, struct.error) as e:
        p.error(f"not grouped: {e}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
