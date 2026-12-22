# Copyright (c) 2026, Salesforce, Inc.
# SPDX-License-Identifier: CC-BY-NC-4.0
#
# Licensed under the Creative Commons Attribution-NonCommercial 4.0
# International License (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
#     https://creativecommons.org/licenses/by-nc/4.0/legalcode
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Inference without the CUDA-only extensions (Windows, AMD ROCm), in plain PyTorch.

:func:`install` registers stand-ins under the names TRELLIS.2 imports:

* ``flex_gemm.ops.spconv`` / ``flex_gemm.ops.grid_sample``: submanifold sparse conv and sparse trilinear sampling
  (:mod:`.sparse_ops`), following FlexGEMM's own torch reference semantics.
* ``o_voxel._C``: the voxel hashmap used by the shape decoder's mesh extraction; other ops raise.
* ``cumesh``, ``nvdiffrast``: importable, raise ``NotImplementedError`` on use. ``fill_holes`` is skipped (logged) and
  the GLB bake is :func:`.glb.to_glb`.
"""
from __future__ import annotations

import sys
import types


class _Missing:
    def __init__(self, name: str):
        self._name = name

    def __getattr__(self, attr):
        return _Missing(f"{self._name}.{attr}")

    def __call__(self, *a, **k):
        raise NotImplementedError(f"{self._name} needs a CUDA extension that blip3d.portable does not provide")


class _StubModule(types.ModuleType):
    def __getattr__(self, attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        return _Missing(f"{self.__name__}.{attr}")


def _module(name: str, **attrs) -> types.ModuleType:
    mod = _StubModule(name)
    mod.__path__ = []          # importable as a package, so `import a.b` works
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


def install() -> None:
    """Register the stand-ins. Call before anything imports ``trellis2`` or ``o_voxel``."""
    from . import sparse_ops as ops
    spconv = _module("flex_gemm.ops.spconv", sparse_submanifold_conv3d=ops.sparse_submanifold_conv3d,
                     set_algorithm=lambda *a: None, set_hashmap_ratio=lambda *a: None)
    grid_sample = _module("flex_gemm.ops.grid_sample", grid_sample_3d=ops.grid_sample_3d)
    _module("flex_gemm", ops=_module("flex_gemm.ops", spconv=spconv, grid_sample=grid_sample))
    _module("o_voxel._C", hashmap_insert_3d_idx_as_val_cuda=ops.hashmap_insert,
            hashmap_insert_3d_idx_as_val_cpu=ops.hashmap_insert,
            hashmap_lookup_3d_cuda=ops.hashmap_lookup, hashmap_lookup_3d_cpu=ops.hashmap_lookup)
    _module("cumesh")
    _module("nvdiffrast", torch=_module("nvdiffrast.torch"))
