# Copyright (c) 2026, Salesforce, Inc.
# SPDX-License-Identifier: Apache-2
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Frozen sampler presets. No module-level mutable parameter tables: a run picks a preset, may derive a
new one with ``dataclasses.replace``, and records it next to its outputs."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Literal, Optional, Tuple

import torch


@dataclass(frozen=True)
class StageParams:
    steps: int
    cfg: float
    rescale: float
    interval: Tuple[float, float]
    rescale_t: float


RELEASED_SS = StageParams(12, 7.5, 0.7, (0.6, 1.0), 5.0)
RELEASED_SHAPE = StageParams(12, 7.5, 0.5, (0.6, 1.0), 3.0)
RELEASED_TEX = StageParams(12, 1.0, 0.0, (0.6, 0.9), 3.0)
# text path: SS 24 steps / cfg 10; tex uses high-noise CFG window [0.9, 1.0], cfg 3.0 / rescale 0.7 (1024 Release v1).
TEXT_SS = replace(RELEASED_SS, steps=24, cfg=10.0)
TEXT_TEX = StageParams(24, 3.0, 0.7, (0.9, 1.0), 5.0)
# image path texture: high-noise CFG window [0.9, 1.0], cfg 2.0 / rescale 0.7 (balanced brightness & PBR saturation).
# RELEASED_TEX is kept for reproducing earlier numbers.
IMAGE_TEX = StageParams(24, 2.0, 0.7, (0.9, 1.0), 5.0)
# 24 steps for every stage (2026-11-24, user decision for a uniform sampler): on val200 image (experiments/sampler_e2e
# C/E/F) SS 24 and shape 24 do not change Chamfer / F-score significantly; shape 24 makes the median normal consistency
# slightly worse (p<0.001) and adds ~10-15 s per asset. RELEASED_SS / RELEASED_SHAPE stay for reproducing earlier numbers.
IMAGE_SS = replace(RELEASED_SS, steps=24)
SHAPE_24 = replace(RELEASED_SHAPE, steps=24)


@dataclass(frozen=True)
class Preset:
    ss: StageParams
    shape: StageParams
    tex: StageParams
    alpha: float = 32.0                   # unified joint loop: tex time t_x = alpha t / (1 + (alpha-1) t)
    max_voxels: Optional[int] = None      # v12: cascade None, unified 8192 (random subsample, reported)
    cond_dtype: torch.dtype = torch.float32   # v12 evaluated the connectors in fp32

    def as_dict(self):
        d = asdict(self)
        d["cond_dtype"] = str(self.cond_dtype)
        return d


IMAGE = Preset(IMAGE_SS, SHAPE_24, IMAGE_TEX)
TEXT = Preset(TEXT_SS, SHAPE_24, TEXT_TEX)


def preset_for(modality: Literal["i1", "im", "t"], *, unified: bool = False) -> Preset:
    p = TEXT if modality == "t" else IMAGE
    return replace(p, max_voxels=8192) if unified else p


# The lag schedule the unified model was trained on (12 nodes, SS rescale_t 5, slat rescale_t 3). Interleave inference
# pairs SS and slat nodes on THIS grid regardless of the preset's SS steps.
TRAIN_LAG_GRID = dict(steps=12, ss_rescale_t=5.0, slat_rescale_t=3.0)
