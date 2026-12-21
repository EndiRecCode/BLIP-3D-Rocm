"""Isolated optional HIP build of the pinned O-Voxel extraction hash kernels."""
from functools import lru_cache
import hashlib
from importlib import import_module, metadata
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import FunctionType

PIN = "5565d240c4a494caaf9ece7a554542b76ffa36d3"
PACKAGE = "blip3d_ovoxel_hip"
DIST = "blip3d-ovoxel-hip"
ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = Path(__file__).with_name("ovoxel_build")
# Read these exact Git blobs, not a possibly modified working copy.
FILES = {
    "LICENSE": ("LICENSE", "d9a1b1e30d633d5732ea18e3cba9538d293ebc53e1a9e4e96ab739e0c5c4f1cb"),
    "o-voxel/src/hash/api.h": ("src/hash/api.h", "0d60a6a53e60ae35f41171149a356ef8042098e58e3023c8cb4a59ca7708981a"),
    "o-voxel/src/hash/hash.cu": ("src/hash/hash.cu", "f21661e9218c8a76d6680ee08899a0207c909ca757dec7bf2a9e0868ef5dcc73"),
    "o-voxel/src/hash/hash.cuh": ("src/hash/hash.cuh", "c68b22c33377feaa46df1042cb94277d20366f51a9d5b621f858a02fcfe933b4"),
    "o-voxel/o_voxel/convert/flexible_dual_grid.py": (
        f"{PACKAGE}/convert/flexible_dual_grid.py", "112bd474d580f279ac196129f7989df6fdafa7ed7e08c350f2b386553e73e17d"),
}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _receipt(torch):
    return {
        "trellis_commit": PIN,
        "architecture": "gfx942",
        "torch": str(torch.__version__),
        "hip": str(torch.version.hip),
        "source_sha256": {name: digest for name, (_, digest) in FILES.items()},
        "recipe_sha256": {name: _digest((TEMPLATES / name).read_bytes()) for name in ("setup.py", "bindings.cu")},
    }


def _stage_build(build, trellis, torch):
    for source, (destination, digest) in FILES.items():
        p = subprocess.run(["git", "-C", str(trellis), "show", f"{PIN}:{source}"], capture_output=True)
        if p.returncode:
            raise RuntimeError("Pinned TRELLIS.2 source is missing; run bash tools/setup_third_party.sh --portable")
        if _digest(p.stdout) != digest:
            raise RuntimeError(f"Pinned O-Voxel source digest mismatch: {source}")
        target = build / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(p.stdout)
    for name in ("setup.py", "bindings.cu"):
        (build / name).write_bytes((TEMPLATES / name).read_bytes())
    # Do not import Microsoft o_voxel.__init__, convert.__init__, or postprocess.
    for package in (PACKAGE, f"{PACKAGE}/convert"):
        (build / package / "__init__.py").write_text('"""Isolated O-Voxel extraction package."""\n', encoding="utf-8")
    (build / PACKAGE / "build-receipt.json").write_text(json.dumps(_receipt(torch), sort_keys=True), encoding="utf-8")


def _pip_command(build):
    return [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps",
            "--force-reinstall", "--no-cache-dir", str(build)]


def install(env):
    import torch
    with tempfile.TemporaryDirectory(prefix="blip-ovoxel-hip-") as directory:
        build = Path(directory)
        _stage_build(build, ROOT / "third_party/TRELLIS.2", torch)
        process = subprocess.run(_pip_command(build), env=env)
        if process.returncode:
            raise RuntimeError(f"Native O-Voxel HIP build failed ({process.returncode}); see pip build output")


def require_pinned():
    import torch
    try:
        distribution = metadata.distribution(DIST)
        receipt_path = Path(distribution.locate_file(f"{PACKAGE}/build-receipt.json"))
        if json.loads(receipt_path.read_text(encoding="utf-8")) != _receipt(torch):
            raise ValueError("source or ABI receipt mismatch")
        filename, digest = FILES["o-voxel/o_voxel/convert/flexible_dual_grid.py"]
        if _digest(Path(distribution.locate_file(filename)).read_bytes()) != digest:
            raise ValueError("installed extractor does not match pinned source")
    except (metadata.PackageNotFoundError, OSError, TypeError, ValueError):
        raise RuntimeError("Pinned O-Voxel HIP build is missing or stale; "
                           "run python tools/rocm.py native-setup --ovoxel --rebuild in this ROCm venv") from None
    return distribution


@lru_cache(maxsize=8)
def _extractor(device):
    dist = require_pinned()
    try:
        module = import_module(f"{PACKAGE}.convert.flexible_dual_grid")
        compiled = import_module(f"{PACKAGE}._C")
    except ImportError as e:
        raise RuntimeError("O-Voxel HIP extension failed to load; rebuild it in this ROCm venv") from e
    installed = Path(dist.locate_file(PACKAGE)).resolve()
    if not (Path(module.__file__).resolve().is_relative_to(installed)
            and Path(compiled.__file__).resolve().is_relative_to(installed)):
        raise RuntimeError("O-Voxel HIP runtime package is shadowed by another installation")
    # Upstream stores tensors on function attributes. Preserve its code and
    # isolate that cache per HIP device by giving each function its own globals.
    original = module.flexible_dual_grid_to_mesh
    globals_by_device = dict(original.__globals__)
    function = FunctionType(original.__code__, globals_by_device, original.__name__, original.__defaults__)
    globals_by_device[original.__name__] = function
    return function


def extract(coords, dual_vertices, intersected_flag, split_weight, aabb, voxel_size=None, grid_size=None, train=False):
    import torch
    if not torch.version.hip or not coords.is_cuda:
        raise RuntimeError("Native O-Voxel extraction requires real ROCm tensors")
    if train or split_weight is None or grid_size is None or voxel_size is not None:
        raise NotImplementedError("native O-Voxel supports the BLIP-3D inference decoder contract only")
    size = (grid_size,) * 3 if isinstance(grid_size, int) else tuple(grid_size)
    # Pinned source computes the grid volume in int32; reject ambiguous wrap.
    if len(size) != 3 or any(not isinstance(d, int) or d <= 0 for d in size) or math.prod(size) >= 2**31:
        raise ValueError("Native O-Voxel requires three positive grid dimensions with int32 volume")
    if (coords.ndim != 2 or coords.shape[1] != 3 or coords.dtype not in (torch.int32, torch.int64)
        or dual_vertices.shape != coords.shape or intersected_flag.shape != coords.shape
        or intersected_flag.dtype != torch.bool or split_weight.numel() != len(coords)
        or any(x.device != coords.device for x in (dual_vertices, intersected_flag, split_weight))):
        raise ValueError("Invalid native O-Voxel decoder arrays")
    if ((coords < 0) | (coords >= coords.new_tensor(size))).any().item():
        raise ValueError("Native O-Voxel received a coordinate outside the declared grid")

    from .native import record_use
    device = coords.device
    with torch.cuda.device(device):
        # The unmodified upstream kernels launch on the HIP default stream.
        if torch.cuda.current_stream(device) != torch.cuda.default_stream(device):
            raise RuntimeError("Native O-Voxel supports only the default HIP stream")
        vertices, faces = _extractor(device)(
            coords.int(), dual_vertices, intersected_flag, split_weight.reshape(-1, 1), aabb,
            grid_size=size, train=False,
        )
        if (vertices.shape != coords.shape or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype != torch.int32
            or vertices.device != device or faces.device != device or not torch.isfinite(vertices).all().item()):
            raise RuntimeError("Native O-Voxel returned invalid mesh arrays")
        if faces.numel() and not torch.all((faces >= 0) & (faces < len(vertices))).item():
            raise RuntimeError("Native O-Voxel returned an out-of-range face index")
        # No successful native event for an empty mesh that never launched hash insert.
        if len(coords):
            record_use("o_voxel", vertices, input_voxels=len(coords), output_faces=len(faces),
                       extraction_source=FILES["o-voxel/o_voxel/convert/flexible_dual_grid.py"][1])
    return vertices, faces


def require_decoder_dispatch(decoder_extract):
    from .ops import dual_mesh
    if decoder_extract is not dual_mesh:
        raise RuntimeError("TRELLIS.2 decoder is not wired to the ROCm extraction dispatcher; "
                           "run bash tools/setup_third_party.sh --portable")


def probe():
    """Compare the real pinned HIP path with portable extraction on identical inputs."""
    import torch
    from .ops import _portable_dual_mesh

    device = torch.device("cuda")
    coords = torch.cartesian_prod(*(torch.arange(2, dtype=torch.int32, device=device) for _ in range(3)))
    aabb = [[-.5, -1., 1.], [.5, 1., 4.]]
    for count, triangles, flag_all in ((8, 12, True), (7, 6, True), (8, 0, False), (0, 0, False)):
        c = coords[:count]
        offsets = torch.full((len(c), 3), .25, device=device)
        flags = torch.stack([c[:, [i for i in range(3) if i != axis]].eq(0).all(dim=1)
                             for axis in range(3)], dim=1)
        if not flag_all:
            flags.zero_()
        weights = torch.ones((len(c), 1), device=device)
        if count:
            weights[0] = 2.
        args = (c, offsets, flags, weights, aabb)
        expected = _portable_dual_mesh(*args, grid_size=(2, 2, 2))
        actual = extract(*args, grid_size=(2, 2, 2))
        torch.cuda.synchronize(device)
        if len(actual[1]) != triangles or any(not torch.equal(p, q) for p, q in zip(expected, actual)):
            raise RuntimeError("Native O-Voxel HIP smoke disagreed with portable vertices or oriented triangles")
    print("Native O-Voxel HIP extraction smoke matched portable output (synthetic fixtures)", flush=True)
