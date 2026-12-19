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

"""Separate-tower cascade (the v12 product path): SS -> occupancy -> shape -> tex, each tower with its own connector."""
from __future__ import annotations

from typing import Dict, Optional

import torch

from ..cond.assemble import cond_uncond
from ..models.decoders import Decoders, LatentStats
from ..models.flows import Tower
from .export import Latents
from ..rocm.observability import stage
from .presets import CASCADE_1024_SHAPE_512, Preset
from .stages import occ_to_coords, sample_shape, sample_ss_released, sample_tex, upsample_shape_coords


def _cu(tower: Tower, record, preset: Preset):
    return cond_uncond(tower.connector, tower.views, record, dtype=preset.cond_dtype)


@torch.no_grad()
def run_cascade(towers: Dict[str, Tower], dec: Decoders, stats: LatentStats, record, preset: Preset,
                seed: int = 0) -> Latents:
    """All three stages use ``seed`` (v12). Empty structure -> ``info['empty']`` and no slat stages."""
    with stage("sparse_structure"):
        c, u = _cu(towers["ss"], record, preset)
        z = sample_ss_released(towers["ss"].flow, c, u, preset.ss, seed)
        coords, info = occ_to_coords(dec.ss, z, max_voxels=preset.max_voxels)
    info["preset"] = preset.as_dict()
    if info["empty"]:
        return Latents(coords, torch.empty(0, 32), torch.empty(0, 32), info)
    with stage("shape_512"):
        c, u = _cu(towers["shape"], record, preset)
        shape_raw = sample_shape(towers["shape"].flow, c, u, coords, preset.shape, seed).feats.float() * stats.shape_std + stats.shape_mean
    with stage("texture_512"):
        tex_raw = tex_on_shape(towers["tex"], stats, record, preset, coords, shape_raw, seed)
    return Latents(coords, shape_raw, tex_raw, info)


@torch.no_grad()
def run_cascade_1024(towers: Dict[str, Tower], dec: Decoders, stats: LatentStats, record_512, record_1024,
                     preset: Preset, seed: int = 0, *, resolution: int = 1024,
                     max_num_tokens: int = 49152) -> Latents:
    """Cascaded 1024³ path: SS -> 32³ shape_512 -> shape_dec.upsample(4) -> 64³ shape_1024 -> optional tex_1024."""
    with stage("sparse_structure"):
        c, u = _cu(towers["ss"], record_512, preset)
        z = sample_ss_released(towers["ss"].flow, c, u, preset.ss, seed)
        coords_lr, info = occ_to_coords(dec.ss, z, max_voxels=preset.max_voxels)
    info["preset"] = preset.as_dict()
    if info["empty"]:
        return Latents(coords_lr, torch.empty(0, 32), torch.empty(0, 32), info, resolution=resolution)
    with stage("shape_512"):
        c, u = _cu(towers["shape"], record_512, preset)
        shape_lr = sample_shape(towers["shape"].flow, c, u, coords_lr, CASCADE_1024_SHAPE_512, seed).feats.float() * stats.shape_std + stats.shape_mean
    with stage("upsample_structure"):
        coords_hr, hr_res = upsample_shape_coords(dec.shape, coords_lr, shape_lr, lr_resolution=512,
                                                  resolution=resolution, max_num_tokens=max_num_tokens)
    info["voxels_lr"] = int(coords_lr.shape[0])
    info["voxels_hr"] = int(coords_hr.shape[0])
    info["resolution"] = hr_res
    with stage("shape_1024"):
        c_hr, u_hr = _cu(towers["shape_1024"], record_1024, preset)
        shape_hr = sample_shape(towers["shape_1024"].flow, c_hr, u_hr, coords_hr, preset.shape, seed).feats.float() * stats.shape_std + stats.shape_mean
    if "tex_1024" in towers and towers["tex_1024"] is not None:
        with stage("texture_1024"):
            tex_hr = tex_on_shape(towers["tex_1024"], stats, record_1024, preset, coords_hr, shape_hr, seed)
    else:
        tex_hr = torch.empty(0, 32, device=shape_hr.device)
    return Latents(coords_hr, shape_hr, tex_hr, info, resolution=hr_res)


@torch.no_grad()
def tex_on_shape(tex: Tower, stats: LatentStats, record, preset: Preset, coords, shape_raw, seed: int = 0) -> torch.Tensor:
    """Tex tower on a given geometry (the cascade's last stage, and the controlled-texture track on GT shape)."""
    c, u = _cu(tex, record, preset)
    tex_n = sample_tex(tex.flow, c, u, coords, (shape_raw - stats.tex_shape_mean) / stats.tex_shape_std, preset.tex, seed)
    return tex_n * stats.tex_std + stats.tex_mean
