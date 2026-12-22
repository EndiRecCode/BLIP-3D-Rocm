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

Without the compiled extensions (no ``flex_gemm``, e.g. Windows + AMD ROCm), or with ``BLIP3D_PORTABLE=1``, inference
runs on :mod:`blip3d.portable` instead: PyTorch SDPA attention, unfused modulation, no ``torch.compile``.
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
_done: Optional[str] = None


def setup(purpose: Literal["train", "eval"], attn: Optional[str] = None) -> None:
    """Put TRELLIS.2 on ``sys.path`` and fix the backends. Idempotent for the same arguments."""
    global _done
    key = f"{purpose}:{attn}"
    if _done is not None:
        if _done != key:
            raise RuntimeError(f"backend already set up as {_done!r}; cannot switch to {key!r} in the same process")
        return
    if "trellis2" in sys.modules:
        raise RuntimeError("trellis2 was imported before blip3d.utils.backend.setup(); its backends are already fixed")
    env = dict(_PURPOSE[purpose])
    if portable():
        env.update(ATTN_BACKEND="sdpa", FUSED_MODULATE="0")   # flash-attn and the fused kernels need CUDA / Triton
        os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")        # no Triton for torch.compile
        os.environ.setdefault("USE_HUB_KERNELS", "NO")           # transformers' hub kernels are CUDA builds
        os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")   # flash SDPA on consumer AMD GPUs
        sys.path.insert(0, str(TRELLIS2_ROOT / "o-voxel"))    # o_voxel's Python code, without its compiled _C
        from blip3d import portable as _portable
        _portable.install()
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
    if os.path.isdir(inc):
        os.environ.setdefault("CUDA_HOME", sys.prefix)
        os.environ["CPATH"] = inc + ":" + os.environ.get("CPATH", "")
    _check_user_site()
    _done = key


def portable() -> bool:
    """True when inference should use :mod:`blip3d.portable` (``BLIP3D_PORTABLE``, default: no ``flex_gemm``)."""
    env = os.environ.get("BLIP3D_PORTABLE")
    if env is None:
        import importlib.util
        # decided once: after install() the stand-in flex_gemm module is registered
        os.environ["BLIP3D_PORTABLE"] = env = "0" if importlib.util.find_spec("flex_gemm") else "1"
    return env == "1"


def _check_user_site() -> None:
    """~/.local site-packages shadowed the env's numpy 1.26.4 with 2.2.6 for every v12 run; refuse silently mixing."""
    if os.environ.get("PYTHONNOUSERSITE") != "1":
        import site
        user = site.getusersitepackages()
        if user in sys.path and os.path.isdir(os.path.join(user, "numpy")):
            warnings.warn(f"numpy in {user} shadows the environment's numpy; run with PYTHONNOUSERSITE=1",
                          RuntimeWarning, stacklevel=3)
