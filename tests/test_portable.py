# Copyright (c) 2026, Salesforce, Inc.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""blip3d.portable against dense PyTorch references (CPU; also runs on a GPU with BLIP3D_TEST_DEVICE=cuda)."""
import os

import torch
import torch.nn.functional as F

from blip3d.portable import sparse_ops

DEV = os.environ.get("BLIP3D_TEST_DEVICE", "cpu")


def _sparse_volume(R=12, C=5, p=0.3, seed=0):
    g = torch.Generator().manual_seed(seed)
    occ = torch.rand(R, R, R, generator=g) < p
    xyz = occ.nonzero()
    coords = torch.cat([torch.zeros_like(xyz[:, :1]), xyz], 1).int().to(DEV)
    feats = torch.randn(len(xyz), C, generator=g).to(DEV)
    dense = torch.zeros(1, C, R, R, R, device=DEV)
    dense[0, :, xyz[:, 0], xyz[:, 1], xyz[:, 2]] = feats.t()
    return coords, feats, dense, occ.to(DEV)


def test_submanifold_conv_matches_dense_conv3d():
    R, Ci, Co = 12, 5, 7
    coords, feats, dense, _ = _sparse_volume(R, Ci)
    weight = torch.randn(Co, 3, 3, 3, Ci, device=DEV)          # FlexGEMM layout (Co, K0, K1, K2, Ci)
    bias = torch.randn(Co, device=DEV)
    out, cache = sparse_ops.sparse_submanifold_conv3d(feats, coords, torch.Size([1, Ci, R, R, R]), weight, bias)
    ref = F.conv3d(dense, weight.permute(0, 4, 1, 2, 3), bias, padding=1)
    x, y, z = coords[:, 1].long(), coords[:, 2].long(), coords[:, 3].long()
    torch.testing.assert_close(out, ref[0, :, x, y, z].t(), rtol=1e-4, atol=1e-4)
    out2, _ = sparse_ops.sparse_submanifold_conv3d(feats, coords, torch.Size([1, Ci, R, R, R]), weight, bias, cache)
    torch.testing.assert_close(out2, out)                     # cached neighbour map gives the same result


def test_grid_sample_matches_dense_trilinear_inside_occupied_cells():
    R, C = 12, 5
    coords, feats, dense, occ = _sparse_volume(R, C, p=0.6)
    q = torch.rand(1, 4000, 3, generator=torch.Generator().manual_seed(1)).to(DEV) * (R - 1) + 0.5
    out = sparse_ops.grid_sample_3d(feats, coords, torch.Size([1, C, R, R, R]), q)
    # dense reference: align_corners=True maps voxel centre i + 0.5 to index i; grid order is (z, y, x)
    g = ((q - 0.5) / (R - 1) * 2 - 1).flip(-1).view(1, 1, 1, -1, 3)
    ref = F.grid_sample(dense, g, mode="bilinear", align_corners=True)[0, :, 0, 0].t()
    base = (q[0] - 0.5).floor().long()
    corners = base.unsqueeze(1) + sparse_ops._CORNERS.to(DEV)
    full = occ[corners[..., 0], corners[..., 1], corners[..., 2]].all(1)  # all 8 neighbours active: no renormalising
    assert full.sum() > 100
    torch.testing.assert_close(out[0, full], ref[full], rtol=1e-4, atol=1e-5)


def test_o_voxel_hashmap_lookup():
    coords, *_ = _sparse_volume()
    keys = torch.empty(1, device=DEV)
    sparse_ops.hashmap_insert(keys, None, coords, 12, 12, 12)
    idx = sparse_ops.hashmap_lookup(keys, None, coords.flip(0), 12, 12, 12)
    assert torch.equal(idx, torch.arange(len(coords) - 1, -1, -1, device=DEV))
    miss = sparse_ops.hashmap_lookup(keys, None, torch.tensor([[0, -1, 0, 0], [0, 99, 0, 0]], device=DEV), 12, 12, 12)
    assert (miss.int() == -1).all()                           # 0xffffffff, as the uint32 kernel after .int()


def test_sdpa_sparse_attention_matches_per_sequence_softmax():
    os.environ["BLIP3D_PORTABLE"] = "1"
    from blip3d.utils import backend
    backend.setup("eval")
    from trellis2.modules.sparse import VarLenTensor
    from trellis2.modules.sparse.attention import sparse_scaled_dot_product_attention
    g = torch.Generator().manual_seed(0)
    lq, lk, H, C = [5, 9, 3], [7, 4, 11], 2, 8
    q = VarLenTensor.from_tensor_list([torch.randn(n, H, C, generator=g).to(DEV) for n in lq])
    kv = VarLenTensor.from_tensor_list([torch.randn(n, 2, H, C, generator=g).to(DEV) for n in lk])
    out = sparse_scaled_dot_product_attention(q, kv).feats
    ref, qo, ko = [], 0, 0
    for a, b in zip(lq, lk):
        qi, ki, vi = q.feats[qo:qo + a], kv.feats[ko:ko + b, 0], kv.feats[ko:ko + b, 1]
        w = torch.einsum("qhc,khc->hqk", qi, ki).div(C ** 0.5).softmax(-1)
        ref.append(torch.einsum("hqk,khc->qhc", w, vi))
        qo, ko = qo + a, ko + b
    torch.testing.assert_close(out, torch.cat(ref), rtol=1e-4, atol=1e-5)


def test_install_registers_importable_stubs():
    import sys
    from blip3d import portable
    portable.install()
    from flex_gemm.ops.spconv import sparse_submanifold_conv3d
    import cumesh
    import nvdiffrast.torch as dr
    assert sparse_submanifold_conv3d is sparse_ops.sparse_submanifold_conv3d
    for fn in (cumesh.CuMesh, dr.rasterize, sys.modules["o_voxel._C"].textured_mesh_to_volumetric_attr_cpu):
        try:
            fn()
        except NotImplementedError:
            continue
        raise AssertionError(f"{fn} should raise NotImplementedError")
