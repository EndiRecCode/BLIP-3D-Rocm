#!/usr/bin/env python3
"""Verify the pinned FlashAttention 2 CK Tile build on an actual MI300X. No installs or weights."""
import argparse
from importlib import import_module, machinery, metadata
from itertools import accumulate
import json
from pathlib import Path
import sys


COMMIT = "22c0358f4ba7999a15dbe27989ce163e5edb5693"
SOURCE = "https://github.com/Dao-AILab/flash-attention.git"
VERSION = "2.7.3"
HEADS = 12
HEAD_DIM = 128
TOLERANCE = {"torch.float16": (0.004, 0.006), "torch.bfloat16": (0.01, 0.02)}


def hip_device(torch):
    if not torch.version.hip:
        raise RuntimeError("real ROCm PyTorch required; no HIP runtime (CPU/CUDA is not a pass)")
    if not torch.cuda.is_available():
        raise RuntimeError("no visible HIP GPU (check /dev/kfd and GPU assignment)")
    dev = torch.device("cuda", torch.cuda.current_device())
    prop = torch.cuda.get_device_properties(dev)
    arch = getattr(prop, "gcnArchName", "").split(":")[0]
    if arch != "gfx942":
        raise RuntimeError(f"expected a real MI300X (gfx942), detected {arch or 'unknown'}")
    return dev, arch, prop.name


def require_pinned_ck():
    try:
        dist = metadata.distribution("flash-attn")
        origin = json.loads(dist.read_text("direct_url.json") or "{}")
        vcs = origin["vcs_info"]
        if (dist.version.split("+", 1)[0] != VERSION or vcs["vcs"] != "git"
                or vcs["commit_id"] != COMMIT or origin["url"] not in (SOURCE, SOURCE[:-4])):
            raise ValueError("unexpected source or version")
    except (metadata.PackageNotFoundError, KeyError, TypeError, ValueError):
        raise RuntimeError(f"pinned flash-attn {VERSION} CK source {COMMIT} not installed; see docs/ROCM-FA2.md") from None
    iface = import_module("flash_attn.flash_attn_interface")
    compiled = getattr(iface, "flash_attn_gpu", None)
    if (getattr(compiled, "__name__", None) != "flash_attn_2_cuda"
            or not any(str(getattr(compiled, "__file__", "")).endswith(s) for s in machinery.EXTENSION_SUFFIXES)):
        raise RuntimeError("compiled CK extension is not active (Triton does not count)")
    # The misleading module name is also used by the upstream HIP build.
    # Architecture and numerical execution below establish that it actually works on HIP.
    return import_module("flash_attn")


def dense_math(torch, q, k, v):
    """Unmasked, noncausal FP32 SDPA; force the math backend (never a fused FA kernel)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention
    with sdpa_kernel(SDPBackend.MATH):
        return scaled_dot_product_attention(q.float().transpose(1, 2), k.float().transpose(1, 2),
                                            v.float().transpose(1, 2), dropout_p=0.0, is_causal=False).transpose(1, 2)


def prefix_lengths(torch, lengths, dev):
    if not lengths or not all(type(n) is int and n > 0 for n in lengths) or sum(lengths) >= 1 << 31:
        raise ValueError("probe expects nonempty, positive-length sequences with int32 offsets")
    return torch.tensor([0, *accumulate(lengths)], dtype=torch.int32, device=dev)


def ragged_math(torch, q, k, v, lens_q, lens_k):
    """Unpack by independent per-asset chunks before calling FP32 math SDPA."""
    if len(lens_q) != len(lens_k) or sum(lens_q) != len(q) or sum(lens_k) != len(k) or len(k) != len(v):
        raise ValueError("ragged lengths do not match tensor records")
    return torch.cat([dense_math(torch, a[None], b[None], c[None])[0]
                      for a, b, c in zip(q.split(lens_q), k.split(lens_k), v.split(lens_k))], 0)


def make_cases(torch, flash, dtype, device):
    # Generate both reference and CK inputs from *identical already rounded*
    # tensors; a random seed alone is not a CUDA/HIP numerical parity test.
    gen = torch.Generator(device="cpu").manual_seed(41629)

    def rand(*shape):
        return (torch.randn((*shape, HEADS, HEAD_DIM), generator=gen, dtype=torch.float32)*0.45
                ).to(device=device, dtype=dtype)

    for packing in ("qkvpacked", "kvpacked", "separate"):
        q = rand(2, 37)
        k = rand(2, 37 if packing == "qkvpacked" else 129)
        v = rand(2, k.size(1))
        v[1] += 1.75  # A wrong batch boundary is visible even if shapes look right.
        ref = dense_math(torch, q, k, v)
        if packing == "qkvpacked":
            actual = flash.flash_attn_qkvpacked_func(torch.stack((q, k, v), 2), dropout_p=0.0, causal=False)
        elif packing == "kvpacked":
            actual = flash.flash_attn_kvpacked_func(q, torch.stack((k, v), 2), dropout_p=0.0, causal=False)
        else:
            actual = flash.flash_attn_func(q, k, v, dropout_p=0.0, causal=False)
        yield f"dense_{packing}", actual, ref

    for packing in ("qkvpacked", "kvpacked", "separate"):
        lq = (1, 5, 65, 129)
        lk = lq if packing == "qkvpacked" else (73, 2, 131, 7)
        q, k, v = rand(sum(lq)), rand(sum(lk)), rand(sum(lk))
        for i, x in enumerate(v.split(lk)):
            x += i * 0.5
        cq, ck = prefix_lengths(torch, lq, device), prefix_lengths(torch, lk, device)
        ref = ragged_math(torch, q, k, v, lq, lk)
        if packing == "qkvpacked":
            actual = flash.flash_attn_varlen_qkvpacked_func(torch.stack((q, k, v), 1), cq, max(lq),
                                                           dropout_p=0.0, causal=False)
        elif packing == "kvpacked":
            actual = flash.flash_attn_varlen_kvpacked_func(q, torch.stack((k, v), 1), cq, ck,
                                                          max(lq), max(lk), dropout_p=0.0, causal=False)
        else:
            actual = flash.flash_attn_varlen_func(q, k, v, cq, ck, max(lq), max(lk),
                                                dropout_p=0.0, causal=False)
        yield f"ragged_{packing}", actual, ref


def compare(torch, name, actual, reference, dtype, device):
    if actual.device != device or actual.dtype != dtype or actual.shape != reference.shape or actual.numel() == 0:
        raise RuntimeError(f"{name}: wrong result shape, dtype or device")
    if not torch.isfinite(actual).all().item() or not torch.isfinite(reference).all().item():
        raise RuntimeError(f"{name}: nonfinite attention output")
    atol, rtol = TOLERANCE[str(dtype)]
    try:
        torch.testing.assert_close(actual.float(), reference, rtol=rtol, atol=atol)
    except AssertionError as exc:
        raise RuntimeError(f"{name} {dtype}: CK diverged from SDPA math reference\n{exc}") from exc
    return dict(case=name, dtype=str(dtype), shape=list(actual.shape), atol=atol, rtol=rtol,
                max_abs=float((actual.float()-reference).abs().max().item()))


def probe():
    try:
        import torch
    except ModuleNotFoundError as e:
        if e.name == "torch":
            raise RuntimeError("ROCm PyTorch is not installed; no HIP smoke ran") from None
        raise
    device, arch, name = hip_device(torch)
    flash = require_pinned_ck()
    rows = []
    with torch.inference_mode(), torch.cuda.device(device):
        for dtype in (torch.float16, torch.bfloat16):
            for case, actual, reference in make_cases(torch, flash, dtype, device):
                torch.cuda.synchronize(device)
                rows.append(compare(torch, case, actual, reference, dtype, device))
    if len(rows) != 12:
        raise RuntimeError("incomplete FlashAttention smoke")
    return dict(status="passed", scope="standalone CK ops vs FP32 SDPA math (not BLIP-3D inference)",
                flash_attention_commit=COMMIT, torch=str(torch.__version__), hip=str(torch.version.hip),
                gpu=name, arch=arch, head_dim=HEAD_DIM, heads=HEADS, cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="write JSON to a new file, including failures")
    args = parser.parse_args()
    if args.report and (args.report.exists() or args.report.is_symlink()):
        parser.error("report already exists; choose a fresh filename")
    try:
        report = probe()
    except (RuntimeError, ValueError, ImportError, OSError, TypeError, AttributeError) as e:
        report = dict(status="failed", flash_attention_commit=COMMIT, error=str(e))
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.report:
        with args.report.open("x", encoding="utf-8") as file:
            file.write(payload+"\n")
    print(payload)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
