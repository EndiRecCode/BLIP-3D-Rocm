# Modified for the ROCm inference port; see docs/ROCM.md.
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

"""Kernel / attention backend selection. Call :func:`setup` once, BEFORE anything imports ``trellis2``.

TRELLIS.2 reads its backends from the environment at import time (``trellis2/modules/attention/config.py``,
``trellis2/modules/sparse/config.py``), so they cannot be changed afterwards. v12 used:

* training   dense ``ATTN_BACKEND=flash_attn_3``; sparse attention follows it (FA3); fused modulate kernels on.
* evaluation ``ATTN_BACKEND=flash_attn`` (FA2) for dense and sparse attention — every v12 benchmark and demo
  entry point set this before importing trellis2, so goldens are recorded with it.

Sparse convolution is ``flex_gemm`` in both.
"""
from __future__ import annotations

import os
import sys
import warnings
from typing import Literal, Optional

from .paths import REPO_ROOT

TRELLIS2_ROOT = REPO_ROOT / "third_party" / "TRELLIS.2"

_PURPOSE = {
    "train": {"ATTN_BACKEND": "flash_attn_3", "FUSED_MODULATE": "1", "SPARSE_CONV_BACKEND": "flex_gemm"},
    "eval": {"ATTN_BACKEND": "flash_attn", "FUSED_MODULATE": "1", "SPARSE_CONV_BACKEND": "flex_gemm"},
}
_done: Optional[tuple] = None
_portable_mesh = False
_mesh_extractor = "portable"


def uses_portable_mesh() -> bool:
    """ROCm outer path; independent of the sparse convolution implementation."""
    return _portable_mesh


def rocm_mesh_extractor() -> str:
    """Immutable extraction choice captured during setup, independent of export."""
    return _mesh_extractor


def setup(purpose: Literal["train", "eval"], attn: Optional[str] = None) -> None:
    """Put TRELLIS.2 on ``sys.path`` and fix the backends. Idempotent for the same arguments."""
    global _done, _portable_mesh, _mesh_extractor
    import torch
    portable = bool(torch.version.hip) or os.environ.get("BLIP3D_TEST_PORTABLE") == "1"
    if torch.version.hip:
        from ..rocm.native import choices_from_env, extractor_from_env
        conv, mesh = choices_from_env()
        extractor = extractor_from_env()
    else:
        conv = mesh = extractor = "portable"
    key = (purpose, attn, portable, conv, mesh, extractor)
    if _done is not None:
        if _done != key:
            raise RuntimeError(f"backend already set up as {_done!r}; cannot switch to {key!r} in the same process")
        return
    if "trellis2" in sys.modules:
        raise RuntimeError("trellis2 was imported before blip3d.utils.backend.setup(); its backends are already fixed")
    if portable and not (TRELLIS2_ROOT / "trellis2/modules/sparse/conv/conv_portable.py").is_file():
        raise RuntimeError("missing portable adapters: bash tools/setup_third_party.sh --portable")
    if conv == "flex_gemm":
        fdg = TRELLIS2_ROOT / "trellis2/models/sc_vaes/fdg_vae.py"
        if not fdg.is_file() or "uses_portable_mesh()" not in fdg.read_text(encoding="utf-8"):
            raise RuntimeError("missing native ROCm adapters: run bash tools/setup_third_party.sh --portable")
    if portable and purpose != "eval":
        raise NotImplementedError("the ROCm reference backend is inference-only")
    env = dict(_PURPOSE[purpose])
    if portable:
        if attn not in (None, "sdpa"):
            raise ValueError("ROCm inference requires sdpa")
        env.update(ATTN_BACKEND="sdpa", SPARSE_ATTN_BACKEND="sdpa",
                   SPARSE_CONV_BACKEND=conv, FUSED_MODULATE="0")
    if attn is not None:
        env["ATTN_BACKEND"] = attn
    for k, v in env.items():
        os.environ[k] = v
    # JIT-built ops (DeepSpeed fused_adam, the ROAD matcher) need the env's ninja / nvcc even when python is
    # called by absolute path without activating the env
    env_bin = os.path.join(sys.prefix, "bin")
    if env_bin not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = env_bin + os.pathsep + os.environ.get("PATH", "")
    if str(TRELLIS2_ROOT) not in sys.path:
        sys.path.insert(0, str(TRELLIS2_ROOT))
    # nvdiffrast JIT-compiles a CUDA extension on first import; point it at the conda env's headers.
    inc = os.path.join(sys.prefix, "targets", "x86_64-linux", "include")
    if not portable and os.path.isdir(inc):
        os.environ.setdefault("CUDA_HOME", sys.prefix)
        os.environ["CPATH"] = inc + ":" + os.environ.get("CPATH", "")
    _check_user_site()
    _portable_mesh = portable
    _mesh_extractor = extractor
    _done = key


def _check_user_site() -> None:
    """~/.local site-packages shadowed the env's numpy 1.26.4 with 2.2.6 for every v12 run; refuse silently mixing."""
    if os.environ.get("PYTHONNOUSERSITE") != "1":
        import site
        user = site.getusersitepackages()
        if user in sys.path and os.path.isdir(os.path.join(user, "numpy")):
            warnings.warn(f"numpy in {user} shadows the environment's numpy; run with PYTHONNOUSERSITE=1",
                          RuntimeWarning, stacklevel=3)
