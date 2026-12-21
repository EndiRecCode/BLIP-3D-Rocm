"""Inference reference operators. Keep tensors on the caller's device (ROCm or test CPU)."""
import itertools

import torch
from torch.nn import functional as F


def ragged_sdpa(q, k, v, q_lengths, k_lengths):
    """Separate packed samples: neither padding nor attention across asset/window boundaries."""
    if len(q_lengths) != len(k_lengths):
        raise ValueError("ragged layouts have different batch sizes")
    result = []
    for a, b, c in zip(q.split(q_lengths), k.split(k_lengths), v.split(k_lengths)):
        if not len(a):
            continue
        if not len(b):
            raise ValueError("non-empty query with empty conditioning sequence")
        b, c = (t.transpose(0, 1).unsqueeze(0) for t in (b, c))
        if a.is_cuda:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            try:
                # Avoid chunking on supported shapes: gfx942 normally has fused SDPA.
                # Do not permit automatic dispatch to an unbounded math score matrix.
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                    y = F.scaled_dot_product_attention(a.transpose(0, 1).unsqueeze(0), b, c)
                result.append(y[0].transpose(0, 1))
                continue
            except RuntimeError as e:
                if not any(t in str(e).lower() for t in ("no available kernel", "no viable backend",
                                                           "not compiled with", "no suitable kernel")):
                    raise
        # Bound the score matrix if SDPA's fused kernel is unavailable for this dtype.
        chunk = max(1, min(1024, (8 << 20) // (a.shape[1] * b.shape[-2])))
        for rows in a.split(chunk):
            z = F.scaled_dot_product_attention(rows.transpose(0, 1).unsqueeze(0), b, c)
            result.append(z[0].transpose(0, 1))
    return torch.cat(result, dim=0) if result else q.new_empty((0, q.shape[1], v.shape[-1]))


class Index:
    """Sorted mixed-radix keys, with explicit bounds (no cross-row or cross-batch alias)."""
    def __init__(self, coords, shape):
        self.shape = tuple(map(int, shape))
        strides = [1]
        for d in reversed(self.shape[1:]):
            strides.append(strides[-1] * d)
        self.strides = torch.tensor(strides[::-1], dtype=torch.long, device=coords.device)
        self.limits = torch.tensor(self.shape, device=coords.device)
        self.keys, self.ids = ((coords.long() * self.strides).sum(-1)).sort()
    def lookup(self, coords):
        if not self.keys.numel():
            return torch.zeros(coords.shape[:-1], device=coords.device, dtype=torch.long), torch.zeros(
                coords.shape[:-1], device=coords.device, dtype=torch.bool)
        keys = (coords.long() * self.strides).sum(-1)
        pos = torch.searchsorted(self.keys, keys).clamp_max(len(self.keys) - 1)
        valid = (self.keys[pos] == keys) & ((coords >= 0) & (coords < self.limits)).all(-1)
        return self.ids[pos], valid


def positions(kernel, dilation):
    return itertools.product(*(range(-(k//2)*d, (k//2)*d + 1, d) for k, d in zip(kernel, dilation)))


def sparse_conv_init(self, ci, co, kernel_size, stride=1, dilation=1, padding=None, bias=True, indice_key=None):
    def triple(x): return (x, x, x) if isinstance(x, int) else tuple(x)
    self.kernel_size, self.dilation = triple(kernel_size), triple(dilation)
    if triple(stride) != (1, 1, 1) or padding is not None or any(k % 2 != 1 for k in self.kernel_size):
        raise NotImplementedError("portable submanifold convolution needs odd kernels and unit stride")
    # Released checkpoint layout is [Co, Kx, Ky, Kz, Ci], NOT Conv3d's [Co, Ci, ...].
    self.in_channels, self.out_channels = ci, co
    self.weight = torch.nn.Parameter(torch.empty(co, *self.kernel_size, ci))
    fan_in = ci * self.kernel_size[0] * self.kernel_size[1] * self.kernel_size[2]
    r = fan_in ** -0.5
    torch.nn.init.uniform_(self.weight, -r, r)
    self.bias = torch.nn.Parameter(torch.empty(co).uniform_(-r, r)) if bias else None


def sparse_conv_forward(self, x):
    # Cache sorted keys on identical spatial layouts, not an N x kernel-volume dense map.
    index = x.get_spatial_cache("portable_coord_index")
    if index is None:
        index = Index(x.coords, (x.shape[0], *x.spatial_shape))
        x.register_spatial_cache("portable_coord_index", index)
    ci, co = self.in_channels, self.out_channels
    weights = self.weight.reshape(co, -1, ci)
    offsets = list(positions(self.kernel_size, self.dilation))
    result = x.feats.new_empty((len(x.feats), co))
    for begin in range(0, len(x.coords), 16384):
        c = x.coords[begin:begin+16384]
        acc = torch.zeros((len(c), co), device=c.device, dtype=torch.float32)
        for i, off in enumerate(offsets):
            if off == (0, 0, 0):
                acc += F.linear(x.feats[begin:begin+len(c)], weights[:, i]).float()
                continue
            ids, good = index.lookup(c + c.new_tensor((0, *off)))
            rows = good.nonzero(as_tuple=True)[0]
            if rows.numel():
                acc[rows] += F.linear(x.feats[ids[rows]], weights[:, i]).float()
        if self.bias is not None:
            acc += self.bias.float()
        result[begin:begin+len(c)] = acc
    return x.replace(result)


def dual_mesh(coords, dual_vertices, intersected_flag, split_weight, aabb, voxel_size=None, grid_size=None, train=False):
    from blip3d.utils.backend import rocm_mesh_extractor
    if rocm_mesh_extractor() == "o_voxel":
        from .ovoxel import extract
    else:
        extract = _portable_dual_mesh
    return extract(coords, dual_vertices, intersected_flag, split_weight, aabb,
                   voxel_size=voxel_size, grid_size=grid_size, train=train)


def _portable_dual_mesh(coords, dual_vertices, intersected_flag, split_weight, aabb,
                        voxel_size=None, grid_size=None, train=False):
    """Inference topology and learned diagonal choice of TRELLIS.2 flexible dual grid."""
    if train or split_weight is None or grid_size is None or voxel_size is not None:
        raise NotImplementedError("portable dual mesh supports the BLIP-3D inference decoder contract only")
    size = (grid_size,)*3 if isinstance(grid_size, int) else tuple(grid_size)
    box = dual_vertices.new_tensor(aabb, dtype=torch.float32)
    vertices = (coords.float() + dual_vertices) * ((box[1]-box[0])/box.new_tensor(size)) + box[0]
    offsets = coords.new_tensor([[[0,0,0],[0,0,1],[0,1,1],[0,1,0]],
                                 [[0,0,0],[1,0,0],[1,0,1],[0,0,1]],
                                 [[0,0,0],[0,1,0],[1,1,0],[1,0,0]]])
    source, axes = intersected_flag.nonzero(as_tuple=True)
    idx = Index(coords, size)
    faces = []
    for i in range(0, len(source), 65536):
        q, valid = idx.lookup(coords[source[i:i+65536], None] + offsets[axes[i:i+65536]])
        q = q[valid.all(-1)]
        w = split_weight.reshape(-1)[q]
        use02 = (w[:,0]*w[:,2] > w[:,1]*w[:,3]).unsqueeze(-1)
        faces.append(torch.where(use02, q[:,[0,1,2,0,2,3]], q[:,[0,1,3,3,1,2]]).reshape(-1,3).int())
    return vertices, (torch.cat(faces) if faces else coords.new_empty((0,3), dtype=torch.int))


def sample_material(mw, points, index):
    """Sample sparse PBR values at voxel centres, skipping missing neighbours."""
    # The upstream FlexGEMM trilinear grid uses centres at i + 0.5.
    g = (points - mw.origin) / mw.voxel_size - 0.5
    lo = g.floor().int()
    frac = g - lo
    attrs = torch.zeros((len(points), mw.attrs.shape[-1]), device=points.device, dtype=torch.float32)
    den = torch.zeros_like(attrs[:, :1])
    for off in itertools.product((0,1), repeat=3):
        delta = lo.new_tensor(off)
        ids, ok = index.lookup(lo + delta)
        weights = torch.where(delta.bool(), frac, 1-frac).prod(-1, keepdim=True) * ok[:,None]
        attrs += weights * mw.attrs[ids].float()
        den += weights
    return attrs / den.clamp_min(1e-12)
