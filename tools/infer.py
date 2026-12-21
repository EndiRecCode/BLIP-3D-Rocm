#!/usr/bin/env python
# Copyright (c) 2026, Salesforce, Inc.
# Modified in the ROCm inference fork; see docs/ROCM.md.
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
"""Generate one asset from an image (or 2-4 images) or a text prompt.

    python tools/infer.py --text "a red wooden chair" --out out/chair
    python tools/infer.py --image a.png [b.png ...] --out out/x --unified <unified ckpt>
Pass either --separate (three tower checkpoints) or --unified. Images are RGBA renders or photos with alpha (the DINO
framing crops to alpha; Qwen sees the full frame, as in training).
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from blip3d.utils import backend  # noqa: E402

backend.setup("eval")

from blip3d.infer.pipeline import Pipeline  # noqa: E402
from blip3d.rocm.observability import report_to, stage  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--text")
    src.add_argument("--image", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-latents", help="atomically save the generated latents before mesh decoding")
    ap.add_argument("--stage-log", help=argparse.SUPPRESS)
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument("--separate", nargs=3, metavar=("SS", "SHAPE", "TEX"))
    m.add_argument("--unified")
    m.add_argument("--cascade-1024", nargs=4, metavar=("SS", "SHAPE", "SHAPE_1024", "TEX_1024"),
                   help="cascaded 1024³; TEX_1024 = 'none' for geometry only")
    ap.add_argument("--resolution", type=int, default=1024)
    ap.add_argument("--max-num-tokens", type=int, default=49152)
    ap.add_argument("--hr-dino-size", type=int, default=1024, help="single-image DINO size for the 1024 stages")
    ap.add_argument("--mode", choices=["refine", "joint", "interleave"], default="refine")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.stage_log:
        import torch
        if not (torch.version.hip and torch.cuda.is_available()):
            ap.error("stage logging requires ROCm PyTorch and a visible GPU")
        cuda = torch.cuda
    else:
        cuda = None
    from blip3d.rocm.native import REPORT_ENV, observe_use
    with report_to(a.stage_log, cuda), observe_use(os.environ.get(REPORT_ENV)):
        infer(a)


def infer(a):
    prep_hr = None
    with stage("load_models", "mixed"):
        if a.cascade_1024:
            ss, shape, shape_hr, tex_hr = a.cascade_1024
            pipe = Pipeline.cascade_1024(ss, shape, shape_hr, None if tex_hr.lower() in ("none", "-", "") else tex_hr)
        elif a.unified:
            pipe = Pipeline.unified(a.unified, mode=a.mode)
        else:
            pipe = Pipeline.separate(*a.separate)
    with stage("prepare_input", "cpu"):
        if a.text is not None:
            prep = pipe.prep_text(a.text)
        elif len(a.image) == 1:
            prep = pipe.prep_render(a.image[0])
            if a.cascade_1024 and a.hr_dino_size != 512:
                prep_hr = pipe.prep_render(a.image[0], dino_size=a.hr_dino_size)
        else:
            prep = pipe.prep_renders(a.image)
    if a.cascade_1024:
        lat = pipe.generate(prep, seed=a.seed, prep_1024=prep_hr, resolution=a.resolution,
                            max_num_tokens=a.max_num_tokens)
    else:
        lat = pipe.generate(prep, seed=a.seed)
    if lat.info.get("empty"):
        raise SystemExit("empty sparse structure (no voxels): try another seed")
    if a.save_latents:
        from blip3d.rocm.recovery import write_latents
        with stage("write_checkpoint", "host_io"):
            write_latents(lat, a.save_latents)
        print(f"Saved sampled latents ({lat.resolution}): {a.save_latents}", flush=True)
    print(pipe.export(lat, a.out))


if __name__ == "__main__":
    main()
