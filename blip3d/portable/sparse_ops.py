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

"""Sparse voxel ops in plain PyTorch: stand-ins for FlexGEMM and the o_voxel hashmap (see :mod:`blip3d.portable`).

Voxel lookups use a sorted key array + ``searchsorted`` instead of a GPU hash table. Coords are ``(N, 4)`` int
``[batch, x, y, z]``; a lookup returns the inserted row index, or -1 for a miss.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch


def _keys(coords: torch.Tensor, W: int, H: int, D: int) -> torch.Tensor:
    c = coords.long()
    key = ((c[:, 0] * W + c[:, 1]) * H + c[:, 2]) * D + c[:, 3]
    out = (c[:, 1] < 0) | (c[:, 1] >= W) | (c[:, 2] < 0) | (c[:, 2] >= H) | (c[:, 3] < 0) | (c[:, 3] >= D)
    return key.masked_fill(out, -1)


class VoxelMap:
    def __init__(self, coords: torch.Tensor, W: int, H: int, D: int):
        self.dims = (int(W), int(H), int(D))
        self.keys, self.order = torch.sort(_keys(coords, *self.dims))

    def lookup(self, coords: torch.Tensor) -> torch.Tensor:
        q = _keys(coords, *self.dims)
        if self.keys.numel() == 0:
            return torch.full_like(q, -1)
        pos = torch.searchsorted(self.keys, q).clamp_(max=self.keys.numel() - 1)
        hit = (self.keys[pos] == q) & (q >= 0)
        return torch.where(hit, self.order[pos], torch.full_like(q, -1))


# --- FlexGEMM: flex_gemm.ops.spconv.sparse_submanifold_conv3d -------------------------------------------------------

def _neighbor_map(coords: torch.Tensor, shape, kernel_size, dilation) -> torch.Tensor:
    """(N, K) neighbour row per kernel offset (-1 = inactive). Offsets as FlexGEMM: meshgrid(x, y, z, 'ij')."""
    vmap = VoxelMap(coords, *shape[-3:])
    ax = [torch.arange(-(k // 2) * d, k // 2 * d + 1, d) for k, d in zip(kernel_size, dilation)]
    offsets = torch.stack(torch.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3).to(coords.device)
    c = coords.long()
    out = torch.empty((c.shape[0], offsets.shape[0]), dtype=torch.int32, device=coords.device)
    for k, off in enumerate(offsets):
        nc = c.clone()
        nc[:, 1:] += off
        out[:, k] = vmap.lookup(nc)
    return out


@torch.no_grad()
def sparse_submanifold_conv3d(feats: torch.Tensor, coords: torch.Tensor, shape, weight: torch.Tensor,
                              bias: Optional[torch.Tensor] = None, neighbor_cache: Optional[torch.Tensor] = None,
                              dilation: Tuple[int, int, int] = (1, 1, 1)):
    """``weight`` is (Co, K0, K1, K2, Ci). One gathered matmul per kernel offset (no N*K*Ci im2col buffer)."""
    Co, K0, K1, K2, Ci = weight.shape
    if neighbor_cache is None:
        neighbor_cache = _neighbor_map(coords, shape, (K0, K1, K2), tuple(dilation))
    w = weight.reshape(Co, -1, Ci).to(feats.dtype)
    out = torch.zeros((feats.shape[0], Co), dtype=feats.dtype, device=feats.device)
    if bias is not None:
        out += bias.to(feats.dtype)
    for k in range(w.shape[1]):
        nb = neighbor_cache[:, k]
        valid = nb >= 0
        if bool(valid.all()):                      # centre tap and fully occupied neighbourhoods
            out += feats[nb.long()] @ w[:, k].t()
        elif bool(valid.any()):
            rows = valid.nonzero(as_tuple=True)[0]
            out.index_add_(0, rows, feats[nb[rows].long()] @ w[:, k].t())
    return out, neighbor_cache


# --- FlexGEMM: flex_gemm.ops.grid_sample.grid_sample_3d -------------------------------------------------------------

_CORNERS = torch.tensor([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)])


@torch.no_grad()
def grid_sample_3d(feats: torch.Tensor, coords: torch.Tensor, shape, grid: torch.Tensor, mode: str = "trilinear",
                   chunk: int = 1 << 20) -> torch.Tensor:
    """Sample a sparse volume at ``grid`` (B, L, 3), in voxel units with voxel centres at i + 0.5. Trilinear weights
    of missing voxels are dropped and the rest renormalised (FlexGEMM's convention)."""
    assert mode in ("nearest", "trilinear")
    vmap = VoxelMap(coords, *shape[-3:])
    B, L = grid.shape[:2]
    out = torch.zeros((B, L, feats.shape[1]), dtype=feats.dtype, device=feats.device)
    corners = _CORNERS.to(grid.device)
    for b in range(B):
        for s in range(0, L, chunk):
            q = grid[b, s:s + chunk].float()
            bcol = torch.full((q.shape[0], 1), b, dtype=torch.long, device=q.device)
            if mode == "nearest":
                idx = vmap.lookup(torch.cat([bcol, q.floor().long()], 1))
                out[b, s:s + q.shape[0]] = feats[idx.clamp_min(0)] * (idx >= 0).unsqueeze(1)
                continue
            nb = (q - 0.5).floor().long().unsqueeze(1) + corners                       # (M, 8, 3)
            w = (1 - (q.unsqueeze(1) - nb - 0.5).abs()).clamp_min(0).prod(-1)           # (M, 8)
            idx = vmap.lookup(torch.cat([bcol.repeat_interleave(8, 0), nb.reshape(-1, 3)], 1)).view(-1, 8)
            w = w * (idx >= 0)
            f = (feats[idx.clamp_min(0)].float() * w.unsqueeze(-1)).sum(1)
            out[b, s:s + q.shape[0]] = (f / w.sum(1, keepdim=True).clamp_min(1e-12)).to(feats.dtype)
    return out


# --- o_voxel._C hashmap (flexible_dual_grid_to_mesh) ----------------------------------------------------------------

_MAPS = {}


def hashmap_insert(hashmap_keys, hashmap_vals, coords, W, H, D):
    _MAPS.clear()                                  # the decoder keeps one live map at a time
    _MAPS[hashmap_keys.data_ptr()] = VoxelMap(coords, W, H, D)


def hashmap_lookup(hashmap_keys, hashmap_vals, query, W, H, D):
    """Misses return 0xffffffff like the uint32 kernel, so the caller's ``.int() != 0xffffffff`` test is unchanged."""
    idx = _MAPS[hashmap_keys.data_ptr()].lookup(query)
    return torch.where(idx >= 0, idx, torch.full_like(idx, 0xffffffff))
