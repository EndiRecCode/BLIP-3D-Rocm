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
TOWERS_1024=("ss_ema","shape_ema","shape_1024_ema","tex_1024_ema")


def inference_towers(resolution):
    return {512: TOWERS, 1024: TOWERS_1024}[resolution]


def prepare(path, offline, resolution=512, decoders_only=False):
    from huggingface_hub import snapshot_download
    import yaml
    path=Path(path).expanduser().resolve()
    hub=path/"hub"
    def get(spec, patterns):
        return Path(snapshot_download(spec[0],revision=spec[1],cache_dir=str(hub),
                    allow_patterns=patterns,local_files_only=offline))
    decs=("shape_dec_next_dc_f16c32_fp16","tex_dec_next_dc_f16c32_fp16")
    dec=get(TRELLIS,[f"ckpts/{d}.{e}" for d in decs for e in ("json","safetensors")])
    ss="ckpts/ss_dec_conv3d_16l8_fp16"
    sroot=get(SS,[f"{ss}.{e}" for e in ("json","safetensors")])
    required=[dec/f"ckpts/{s}.{e}" for s in decs for e in ("json","safetensors")]
    required += [sroot/f"{ss}.{e}" for e in ("json","safetensors")]
    blip = ""
    if not decoders_only:
        # Download exactly the requested published inference path, never training weights.
        towers=inference_towers(resolution)
        blip=get(BLIP,[f"{s}/{f}" for s in towers for f in ("config.json","model.safetensors")])
        required += [blip/s/f for s in towers for f in ("config.json","model.safetensors")]
        inc=["*.safetensors","*.json","*.txt","*.jinja","*.model","*.tiktoken"]
        q,d=get(QWEN,inc),get(DINO,inc)
        for enc in (q,d):
            required.append(enc/"config.json")
            index=enc/"model.safetensors.index.json"
            required += ([enc/name for name in set(json.loads(index.read_text())["weight_map"].values())]
                         if index.is_file() else [enc/"model.safetensors"])
    for f in required:
        if not f.is_file() or f.stat().st_size == 0:
            raise ValueError(f"incomplete cache: missing or empty {f}")
    if not decoders_only:
        from transformers import AutoProcessor
        AutoProcessor.from_pretrained(str(q),local_files_only=True)
    out=path/("blip3d-decoder-paths.yaml" if decoders_only else "blip3d-paths.yaml")
    tmp=out.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(dict(data_root="",manifests="",runs=str(blip),hf_cache=str(path),
        trellis2_ckpt=str(dec),ss_decoder=str(sroot/ss))))
    tmp.replace(out)
    return out


def preflight():
    try:
        import torch
    except ModuleNotFoundError as e:
        if e.name!="torch":
            raise
        raise RuntimeError("PyTorch is missing. Install the pinned ROCm PyTorch build (see docs/ROCM.md).") from None
    if not torch.version.hip:
        raise RuntimeError("ROCm PyTorch is required; the installed build has no HIP runtime.")
    if not torch.cuda.is_available():
        raise RuntimeError("No visible ROCm GPU. Check /dev/kfd, /dev/dri, and device permissions.")
    prop=torch.cuda.get_device_properties(0)
    arch=getattr(prop,"gcnArchName","").split(":")[0]
    if arch!="gfx942":
        raise RuntimeError(f"expected gfx942 (MI300X); detected {arch or 'unknown'}")
    # Import genuine decoder and projection types, then do an actual device GEMM and synchronization.
    from blip3d.rocm import native
    conv, mesh = native.choices_from_env()
    extractor = native.extractor_from_env()
    for name in native.selected(conv, mesh, extractor):
        native.require_pinned(name)
    from blip3d.utils import backend
    backend.setup("eval")
    from trellis2.models.sc_vaes.fdg_vae import FlexiDualGridVaeDecoder
    from trellis2.modules.sparse import config
    from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor
    from transformers import AutoModelForImageTextToText, AutoProcessor
    if config.CONV != conv or config.ATTN != "sdpa":
        raise RuntimeError("requested ROCm backends not active: run bash tools/setup_third_party.sh --portable")
    x=torch.ones(32,32,device="cuda",dtype=torch.bfloat16)
    if not (x@x == 32).all().item(): raise RuntimeError("GPU bfloat16 GEMM failed")
    torch.cuda.synchronize()
    print(f"{prop.name}; {arch}; HIP {torch.version.hip}; torch {torch.__version__}",flush=True)
    if native.selected(conv, mesh):
        native.probe(conv, mesh)
    if extractor == "o_voxel":
        if backend.rocm_mesh_extractor() != extractor:
            raise RuntimeError("native O-Voxel extraction is not active")
        from trellis2.models.sc_vaes import fdg_vae
        from blip3d.rocm.ovoxel import probe as probe_ovoxel, require_decoder_dispatch
        require_decoder_dispatch(getattr(fdg_vae, "flexible_dual_grid_to_mesh", None))
        probe_ovoxel()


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


def glb_summary(doc, size_bytes):
    """Count stored mesh primitives/records from JSON, without reading the BIN payload."""
    meshes=doc.get("meshes", [])
    accessors=doc["accessors"]
    materials=doc.get("materials", [])
    positions, alpha=set(), set()
    triangles=normals=primitives=0
    for mesh in meshes:
        for p in mesh.get("primitives", []):
            primitives+=1
            attrs=p["attributes"]
            positions.add(attrs["POSITION"])
            normals+=int("NORMAL" in attrs)
            n=accessors[p.get("indices",attrs["POSITION"])]["count"]
            mode=p.get("mode",4)
            if mode==4:
                triangles+=n//3
            elif mode in (5,6):
                triangles+=max(0,n-2)
            alpha.add(materials[p["material"]].get("alphaMode","OPAQUE") if "material" in p else "OPAQUE")
    return dict(size_bytes=size_bytes, triangles=triangles,
                position_records=sum(accessors[i]["count"] for i in positions),
                mesh_count=len(meshes), texture_count=len(doc.get("textures", [])),
                primitive_count=primitives, primitives_with_normals=normals, alpha_modes=sorted(alpha))


def infer_command(args, out):
    resolution=args.resolution or 512
    source=[f"--text={args.text}"] if args.text is not None else ["--image",*(str(Path(p).resolve()) for p in args.image)]
    tower_flags=(
        ["--separate",*inference_towers(512)] if resolution==512 else
        ["--cascade-1024",*inference_towers(1024),"--resolution","1024"]
    )
    return [sys.executable,"-u",str(ROOT/"tools/infer.py"),*source,"--out",str(out),
            *tower_flags,"--seed",str(args.seed),"--save-latents",str(out/"latents.safetensors"),
            "--stage-log",str(out/"stages.jsonl")]


def check_run_inputs(args, paths):
    if not paths.is_file():
        raise ValueError("missing --paths; run prepare beforehand")
    if args.resume_latents is not None:
        latents=Path(args.resume_latents).expanduser().resolve()
        if not latents.is_file() or latents.stat().st_size==0:
            raise ValueError(f"missing or empty --resume-latents checkpoint: {latents}")
        return latents
    if args.resolution!=1024:
        return None
    try:
        import yaml
    except ModuleNotFoundError as e:
        if e.name!="yaml":
            raise
        raise RuntimeError("PyYAML is missing. Install the portable dependencies (see docs/ROCM.md).") from None
    try:
        config=yaml.safe_load(paths.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ValueError(f"invalid --paths YAML: {paths}") from e
    runs=config.get("runs") if isinstance(config,dict) else None
    if not isinstance(runs,str) or not runs.strip():
        raise ValueError(f"1024 needs a nonempty 'runs' directory in {paths}; use the manifest from prepare --resolution 1024")
    root=ROOT/runs  # the inference worker resolves relative checkpoint paths from ROOT
    missing=[]
    for tower in inference_towers(1024):
        for name in ("config.json","model.safetensors"):
            file=root/tower/name
            if not file.is_file() or file.stat().st_size==0:
                missing.append(f"{tower}/{name}")
    if missing:
        raise ValueError(f"1024 checkpoint cache incomplete under {root}: {', '.join(missing)}; "
                         "verify the cache with prepare --resolution 1024 --offline")
    return None


def run(args):
    from blip3d.rocm import native
    begin=time.monotonic()
    if not 0<args.minutes<60: raise ValueError("--minutes must fit inside the remaining session")
    root=Path(args.out).expanduser().resolve()
    root.mkdir(parents=True,exist_ok=True)
    out=root/(datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:6])
    out.mkdir()
    print(f"Run directory: {out}",flush=True)
    log=out/"run.log"
    status_path=out/"status.json"
    checkpoint=out/"latents.safetensors"
    resuming=args.resume_latents is not None
    conv = getattr(args, "sparse_conv", "portable")
    mesh = getattr(args, "mesh_postprocess", "portable")
    extractor = getattr(args, "mesh_extractor", "portable")
    names = native.selected(conv, mesh, extractor)
    evidence_path = out/native.NATIVE_REPORT
    state=dict(status="running", mode="resume" if resuming else "generate",
               requested_resolution=None if resuming else args.resolution or 512, pid=os.getpid(),
               backends=dict(sparse_conv=conv, mesh_extractor=extractor, mesh_postprocess=mesh, pbr="portable"))

    def report(phase, **updates):
        state.update(updates, phase=phase, seconds=round(time.monotonic()-begin, 2),
                     updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
        if checkpoint.is_file():
            state["recoverable_checkpoint"]=checkpoint.name
        tmp=status_path.with_suffix(".partial")
        tmp.write_text(json.dumps(state,indent=2),encoding="utf-8")
        tmp.replace(status_path)

    env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONUNBUFFERED="1",
             BLIP3D_PATHS=str(Path(args.paths).resolve()))
    env.update({native.SPARSE_ENV: conv, native.MESH_ENV: mesh, native.EXTRACTOR_ENV: extractor})
    env.pop(native.REPORT_ENV, None)
    if names:
        env[native.REPORT_ENV] = str(evidence_path)

    def execute(command, phase):
        report(phase)
        with log.open("ab", buffering=0) as stream:
            p=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while True:
                    budget=args.minutes*60-(time.monotonic()-begin)
                    if budget<=0:
                        raise TimeoutError("inference process budget exhausted")
                    try:
                        rc=p.wait(timeout=min(15,budget))
                    except subprocess.TimeoutExpired:
                        if time.monotonic()-begin >= args.minutes*60:
                            raise TimeoutError("inference process budget exhausted") from None
                        report(phase)
                        stream.write(f"[alive] {phase}, {state['seconds']} s; process running (not GPU utilization)\n".encode())
                    else:
                        break
            except BaseException:
                try: os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError: pass
                try: p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    try: os.killpg(p.pid,signal.SIGKILL)
                    except ProcessLookupError: pass
                    p.wait()
                raise
            if rc: raise RuntimeError(f"command exited {rc}; see {log}")

    report("starting")
    try:
        resume=check_run_inputs(args,Path(env["BLIP3D_PATHS"]))
        execute([sys.executable,"-u",__file__,"preflight","--sparse-conv",conv,
                 "--mesh-postprocess",mesh,"--mesh-extractor",extractor],"preflight")
        if resume is not None:
            execute([sys.executable,"-u",__file__,"_export",str(resume),
                     str(out),"--stage-log",str(out/"stages.jsonl")],"resume_export")
        else:
            execute(infer_command(args,out),"inference")
        report("validating")
        executed = native.verify_use(evidence_path, names)
        full=out/"full.glb"
        glb=glb_summary(validate_glb(full),full.stat().st_size)
        validate_glb(out/"shape.glb",False)
    except BaseException as e:
        report(state["phase"],status="failed",error=str(e))
        raise
    else:
        report("complete",status="ok",full_glb=glb,native_executed=executed,
               artifacts=[name for name in ("full.glb","shape.glb","shape.obj",native.NATIVE_REPORT)
                          if (out/name).is_file()])
    print(out/"full.glb",flush=True)


def _native_options(parser):
    parser.add_argument("--sparse-conv", choices=("portable", "flex_gemm"), default="portable",
                        help="opt in to pinned native HIP FlexGEMM sparse convolution")
    parser.add_argument("--mesh-extractor", choices=("portable", "o_voxel"), default="portable",
                        help="opt in to the pinned O-Voxel HIP hash backend for raw mesh extraction")
    parser.add_argument("--mesh-postprocess", choices=("portable", "cumesh"), default="portable",
                        help="opt in to pinned HIP CuMesh hole fill before portable PBR (full.glb only)")


def main():
    from blip3d.rocm import native
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="cmd",required=True)
    pp=sub.add_parser("prepare",help="explicitly prepare pinned 512 or 1024 weights outside a timed session")
    pp.add_argument("--cache",required=True); pp.add_argument("--offline",action="store_true")
    pp_weights=pp.add_mutually_exclusive_group()
    pp_weights.add_argument("--resolution",type=int,choices=(512,1024),default=512)
    pp_weights.add_argument("--decoders-only",action="store_true",help="only what --resume-latents needs")
    pf=sub.add_parser("preflight",help="verify the GPU and any explicitly selected native HIP backends")
    _native_options(pf)
    ns=sub.add_parser("native-setup",help="build pinned opt-in extensions for gfx942 in this ROCm venv")
    ns.add_argument("--flexgemm", action="store_true")
    ns.add_argument("--cumesh", action="store_true")
    ns.add_argument("--ovoxel", action="store_true")
    ns.add_argument("--rebuild", action="store_true", help="recompile even when the pinned source is installed")
    s=sub.add_parser("smoke",help="real CPU/ROCm kernel and GLB checks with synthetic inputs (no checkpoints)")
    s.add_argument("--cpu",action="store_true",help="explicitly use CPU; NOT a HIP validation")
    s.add_argument("--out",required=True)
    r=sub.add_parser("run",help="one actual offline asset, outputs written straight to caller-selected storage")
    _native_options(r)
    r.add_argument("--out",required=True); r.add_argument("--paths",required=True)
    r.add_argument("--minutes",type=float,default=48); r.add_argument("--seed",type=int,default=0)
    r.add_argument("--resolution",type=int,choices=(512,1024),help="generation only (default: 512)")
    src=r.add_mutually_exclusive_group(required=True); src.add_argument("--text"); src.add_argument("--image",nargs="+")
    src.add_argument("--resume-latents", help="resume after sampling; loads only decoders")
    ep=sub.add_parser("_export", help=argparse.SUPPRESS)
    ep.add_argument("latents"); ep.add_argument("out")
    ep.add_argument("--stage-log",help=argparse.SUPPRESS)
    a=ap.parse_args()
    if a.cmd=="prepare": print(prepare(a.cache,a.offline,a.resolution,a.decoders_only))
    elif a.cmd=="native-setup":
        packages = [name for name, enabled in (("flex_gemm", a.flexgemm), ("cumesh", a.cumesh),
                                                  ("o_voxel", a.ovoxel)) if enabled]
        if not packages:
            ns.error("select at least one of --flexgemm, --cumesh, --ovoxel")
        native.install(packages, rebuild=a.rebuild)
    elif a.cmd=="preflight":
        os.environ.update({native.SPARSE_ENV: a.sparse_conv, native.MESH_ENV: a.mesh_postprocess,
                           native.EXTRACTOR_ENV: a.mesh_extractor})
        preflight()
    elif a.cmd=="smoke":
        os.environ.update({native.SPARSE_ENV: "portable", native.MESH_ENV: "portable",
                           native.EXTRACTOR_ENV: "portable"})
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
        import torch
        from blip3d.rocm.observability import report_to, stage
        with report_to(a.stage_log,torch.cuda), native.observe_use(os.environ.get(native.REPORT_ENV)):
            with stage("load_decoders", "mixed"):
                dec=load_decoders(cfg.trellis2_ckpt,cfg.ss_decoder)
            with stage("read_checkpoint", "mixed"):
                lat=read_latents(a.latents,"cuda")
            print(f"Resuming sampled {lat.resolution} checkpoint; no sampling",flush=True)
            print(export_decoded(dec,lat,a.out),flush=True)
    else:
        if a.image and len(a.image)>4: ap.error("provide at most four images")
        if a.resume_latents is not None and a.resolution is not None:
            ap.error("--resume-latents uses the saved resolution; omit --resolution")
        run(a)


if __name__=="__main__":
    try: main()
    except (RuntimeError,TimeoutError,ValueError,OSError,subprocess.TimeoutExpired) as e:
        sys.exit(str(e))
