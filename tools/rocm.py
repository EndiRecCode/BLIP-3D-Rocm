#!/usr/bin/env python3
"""MI300X session launcher. By default it never downloads from, or uploads to, a service."""
import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BLIP = ("weikaih/BLIP-3D", "c91f200ef4623486a25b8c7d0863e6f6802bb234")
TRELLIS = ("microsoft/TRELLIS.2-4B","af44b45f2e35a493886929c6d786e563ec68364d")
SS = ("microsoft/TRELLIS-image-large","25e0d31ffbebe4b5a97464dd851910efc3002d96")
QWEN = ("Qwen/Qwen3-VL-2B-Instruct","89644892e4d85e24eaac8bacfd4f463576704203")
DINO = ("camenduru/dinov3-vitl16-pretrain-lvd1689m","3c276edd87d6f6e569ff0c4400e086807d0f3881")
TOWERS=("ss_ema","shape_ema","tex_ema")


def prepare(path, offline):
    from huggingface_hub import snapshot_download
    import yaml
    path=Path(path).expanduser().resolve()
    hub=path/"hub"
    def get(spec, patterns):
        return Path(snapshot_download(spec[0],revision=spec[1],cache_dir=str(hub),
                    allow_patterns=patterns,local_files_only=offline))
    # Only inference files; skip all training and optional 1024-stage weights.
    blip=get(BLIP,[f"{s}/{f}" for s in TOWERS for f in ("config.json","model.safetensors")])
    decs=("shape_dec_next_dc_f16c32_fp16","tex_dec_next_dc_f16c32_fp16")
    dec=get(TRELLIS,[f"ckpts/{d}.{e}" for d in decs for e in ("json","safetensors")])
    ss="ckpts/ss_dec_conv3d_16l8_fp16"
    sroot=get(SS,[f"{ss}.{e}" for e in ("json","safetensors")])
    inc=["*.safetensors","*.json","*.txt","*.jinja","*.model","*.tiktoken"]
    q,d=get(QWEN,inc),get(DINO,inc)
    required=[blip/s/f for s in TOWERS for f in ("config.json","model.safetensors")]
    required += [dec/f"ckpts/{s}.{e}" for s in decs for e in ("json","safetensors")]
    required += [sroot/f"{ss}.{e}" for e in ("json","safetensors")]
    for enc in (q,d):
        required.append(enc/"config.json")
        index=enc/"model.safetensors.index.json"
        required += ([enc/name for name in set(json.loads(index.read_text())["weight_map"].values())]
                     if index.is_file() else [enc/"model.safetensors"])
    for f in required:
        if not f.is_file() or f.stat().st_size == 0:
            raise ValueError(f"incomplete cache: missing or empty {f}")
    from transformers import AutoProcessor
    AutoProcessor.from_pretrained(str(q),local_files_only=True)
    out=path/"blip3d-paths.yaml"
    tmp=out.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(dict(data_root="",manifests="",runs=str(blip),hf_cache=str(path),
        trellis2_ckpt=str(dec),ss_decoder=str(sroot/ss))))
    tmp.replace(out)
    return out


def preflight():
    import torch
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("ROCm PyTorch and a visible GPU are required (check /dev/kfd and /dev/dri).")
    prop=torch.cuda.get_device_properties(0)
    arch=getattr(prop,"gcnArchName","").split(":")[0]
    if arch!="gfx942":
        raise RuntimeError(f"expected gfx942 (MI300X); detected {arch or 'unknown'}")
    # Import genuine decoder and projection types, then do an actual device GEMM and synchronization.
    from blip3d.utils import backend
    backend.setup("eval")
    from trellis2.models.sc_vaes.fdg_vae import FlexiDualGridVaeDecoder
    from trellis2.modules.sparse import config
    from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor
    from transformers import AutoModelForImageTextToText, AutoProcessor
    if config.CONV!="portable" or config.ATTN!="sdpa":
        raise RuntimeError("portable TRELLIS patch not active: run bash tools/setup_third_party.sh --portable")
    x=torch.ones(32,32,device="cuda",dtype=torch.bfloat16)
    if not (x@x == 32).all().item(): raise RuntimeError("GPU bfloat16 GEMM failed")
    print(f"{prop.name}; {arch}; HIP {torch.version.hip}; torch {torch.__version__}",flush=True)


def validate_glb(path,material=True):
    with Path(path).open("rb") as f:
        header=f.read(20)
        if len(header)!=20: raise ValueError("short GLB")
        magic,ver,total,jlen,jtype=struct.unpack("<4s4I",header)
        if (magic,ver,jtype)!=(b"glTF",2,0x4e4f534a) or total!=os.fstat(f.fileno()).st_size:
            raise ValueError(f"invalid GLB header: {path}")
        doc=json.loads(f.read(jlen))
        payload=f.read(8)
        if len(payload)!=8: raise ValueError("missing BIN chunk")
        size,typ=struct.unpack("<II",payload)
        if typ!=0x004e4942 or not size or f.tell()+size!=total: raise ValueError("invalid BIN chunk")
    primitives=[p for m in doc.get("meshes",[]) for p in m.get("primitives",[])]
    if not primitives or any("POSITION" not in p["attributes"] or
        doc["accessors"][p["attributes"]["POSITION"]]["count"]<3 for p in primitives):
        raise ValueError("no usable triangles")
    if material:
        for p in primitives:
            mat=doc["materials"][p["material"]]["pbrMetallicRoughness"]
            if "TEXCOORD_0" not in p["attributes"]: raise ValueError("missing UV")
            for k in ("baseColorTexture","metallicRoughnessTexture"):
                tex=doc["textures"][mat[k]["index"]]
                if "bufferView" not in doc["images"][tex["source"]]: raise ValueError("missing embedded texture")
    return doc


def run(args):
    begin=time.monotonic()
    if not 0<args.minutes<60: raise ValueError("--minutes must fit inside the remaining session")
    root=Path(args.out).expanduser().resolve()
    root.mkdir(parents=True,exist_ok=True)
    out=root/(datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:6])
    out.mkdir()
    print(f"Run directory: {out}",flush=True)
    log=out/"run.log"
    env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONUNBUFFERED="1",
             BLIP3D_PATHS=str(Path(args.paths).resolve()))
    def execute(command):
        budget=args.minutes*60-(time.monotonic()-begin)
        if budget<=0: raise TimeoutError("session budget exhausted")
        with log.open("ab", buffering=0) as stream:
            p=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                rc=p.wait(timeout=budget)
            except BaseException:
                try: os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError: pass
                try: p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGKILL); p.wait()
                raise
            if rc: raise RuntimeError(f"command exited {rc}; see {log}")
    status="failed"
    try:
        execute([sys.executable,__file__,"preflight"])
        if not Path(env["BLIP3D_PATHS"]).is_file(): raise ValueError("missing --paths; run prepare beforehand")
        if args.resume_latents:
            execute([sys.executable, __file__, "_export", str(Path(args.resume_latents).resolve()), str(out)])
        else:
            src=["--text",args.text] if args.text else ["--image",*(str(Path(p).resolve()) for p in args.image)]
            execute([sys.executable,str(ROOT/"tools/infer.py"),*src,"--out",str(out),"--separate",*TOWERS,
                     "--seed",str(args.seed),"--save-latents",str(out/"latents.safetensors")])
        validate_glb(out/"full.glb")
        validate_glb(out/"shape.glb",False)
        status="ok"
    finally:
        (out/"status.json").write_text(json.dumps({"status":status,"seconds":round(time.monotonic()-begin,2)},indent=2))
    print(out/"full.glb")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="cmd",required=True)
    pp=sub.add_parser("prepare",help="explicitly download only the pinned 512 weights, outside a timed session")
    pp.add_argument("--cache",required=True); pp.add_argument("--offline",action="store_true")
    sub.add_parser("preflight",help="fail fast unless a real gfx942 GPU can execute PyTorch ops")
    s=sub.add_parser("smoke",help="real CPU/ROCm kernel and GLB checks with synthetic inputs (no checkpoints)")
    s.add_argument("--cpu",action="store_true",help="explicitly use CPU; NOT a HIP validation")
    s.add_argument("--out",required=True)
    r=sub.add_parser("run",help="one actual offline asset, outputs written straight to caller-selected storage")
    r.add_argument("--out",required=True); r.add_argument("--paths",required=True)
    r.add_argument("--minutes",type=float,default=48); r.add_argument("--seed",type=int,default=0)
    src=r.add_mutually_exclusive_group(required=True); src.add_argument("--text"); src.add_argument("--image",nargs="+")
    src.add_argument("--resume-latents", help="resume after sampling; loads only decoders")
    ep=sub.add_parser("_export", help=argparse.SUPPRESS)
    ep.add_argument("latents"); ep.add_argument("out")
    a=ap.parse_args()
    if a.cmd=="prepare": print(prepare(a.cache,a.offline))
    elif a.cmd=="preflight": preflight()
    elif a.cmd=="smoke":
        if a.cpu: os.environ["BLIP3D_TEST_PORTABLE"]="1"
        else: preflight()
        from blip3d.rocm.smoke import smoke
        path=Path(a.out).expanduser().resolve()
        path.mkdir(parents=True,exist_ok=False)
        smoke("cpu" if a.cpu else "cuda",path)
        validate_glb(path/"full.glb")
        validate_glb(path/"shape.glb",False)
        print(f"synthetic {'CPU' if a.cpu else 'HIP'} smoke passed; {path}",flush=True)
    elif a.cmd=="_export":
        preflight()
        from blip3d.rocm.recovery import read_latents
        from blip3d.infer.pipeline import export_decoded
        from blip3d.models.decoders import load_decoders
        from blip3d.utils.paths import get_paths
        cfg=get_paths()
        print(export_decoded(load_decoders(cfg.trellis2_ckpt,cfg.ss_decoder),read_latents(a.latents,"cuda"),a.out))
    else:
        if a.image and len(a.image)>4: ap.error("provide at most four images")
        run(a)


if __name__=="__main__":
    try: main()
    except (RuntimeError,TimeoutError,ValueError,OSError,subprocess.TimeoutExpired) as e:
        sys.exit(str(e))
