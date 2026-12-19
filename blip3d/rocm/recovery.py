"""Post-sampling checkpoint for ephemeral sessions; no executable pickle data."""
from pathlib import Path
import os
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from blip3d.infer.export import Latents


def write_latents(lat, path):
    target=Path(path)
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=".blip-latents-",dir=target.parent,delete=False) as f:
        name=f.name
    try:
        tensors={k:getattr(lat,k).detach().cpu().contiguous() for k in ("coords","shape_raw","tex_raw")}
        save_file(tensors,name,metadata={"format":"blip3d-sample-v1","resolution":str(int(lat.resolution))})
        with open(name,"rb") as f: os.fsync(f.fileno())
        os.replace(name,target)
    finally:
        Path(name).unlink(missing_ok=True)


def read_latents(path, device):
    with safe_open(str(path),framework="pt",device="cpu") as f:
        meta=f.metadata() or {}
        if meta.get("format")!="blip3d-sample-v1" or set(f.keys())!={"coords","shape_raw","tex_raw"}:
            raise ValueError("not a BLIP-3D post-sampling checkpoint")
        res=int(meta["resolution"])
        cc,sh,tx=(f.get_tensor(k) for k in ("coords","shape_raw","tex_raw"))
    if (not 0<res<=2048 or cc.ndim!=2 or cc.size(1)!=4 or cc.dtype not in (torch.int32,torch.int64)
            or not len(cc) or sh.ndim!=2 or len(sh)!=len(cc) or not sh.is_floating_point()
            or (tx.numel() and (tx.ndim!=2 or len(tx)!=len(cc) or not tx.is_floating_point()))):
        raise ValueError("invalid latent dimensions, dtype or resolution")
    return Latents(cc.to(device),sh.to(device),tx.to(device),{},res)
