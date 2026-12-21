"""Experimental native ROCm extensions with explicit selection and execution evidence."""
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys

SPARSE_ENV = "BLIP3D_ROCM_SPARSE_CONV"
MESH_ENV = "BLIP3D_ROCM_MESH_POSTPROCESS"
EXTRACTOR_ENV = "BLIP3D_ROCM_MESH_EXTRACTOR"
REPORT_ENV = "BLIP3D_ROCM_NATIVE_REPORT"
NATIVE_REPORT = "native-backends.json"

# FlexGEMM #18 was merged upstream; CuMesh #36 remains a separately pinned fork.
SOURCES = {
    "flex_gemm": ("https://github.com/JeffreyXiang/FlexGEMM.git", "92ea43725d9b6acca1be156b3196c82d272842df"),
    "cumesh": ("https://github.com/AMD-Ecosystem/CuMesh.git", "11533412aaaa8f21f26d7e46d8a468562c41ff96"),
}
OPERATIONS = {"flex_gemm": "sparse_submanifold_conv3d", "cumesh": "init_read_fill_holes",
              "o_voxel": "flexible_dual_grid_to_mesh"}
SETUP_FLAGS = {"flex_gemm": "--flexgemm", "cumesh": "--cumesh", "o_voxel": "--ovoxel"}
HOLE_PERIMETER = 3e-2
_REPORT = ContextVar("blip3d_native_execution", default=None)


def choices_from_env():
    conv = os.environ.get(SPARSE_ENV, "portable")
    mesh = os.environ.get(MESH_ENV, "portable")
    if conv not in {"portable", "flex_gemm"} or mesh not in {"portable", "cumesh"}:
        raise ValueError("invalid ROCm backend selection; use tools/rocm.py run --help")
    return conv, mesh


def extractor_from_env():
    extractor = os.environ.get(EXTRACTOR_ENV, "portable")
    if extractor not in {"portable", "o_voxel"}:
        raise ValueError("invalid ROCm mesh extractor; use tools/rocm.py run --help")
    return extractor


def selected(conv, mesh, extractor="portable"):
    return [name for name in (conv, mesh, extractor) if name != "portable"]


def commit_for(name):
    if name == "o_voxel":
        from .ovoxel import PIN
        return PIN
    return SOURCES[name][1]


def install_command(name):
    url, revision = SOURCES[name]
    return [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps",
            "--force-reinstall", "--no-cache-dir", f"{name} @ git+{url}@{revision}"]


def require_pinned(name):
    if name == "o_voxel":
        from .ovoxel import require_pinned as require_ovoxel
        require_ovoxel()
        return
    url, revision = SOURCES[name]
    try:
        direct = metadata.distribution(name).read_text("direct_url.json")
        origin = json.loads(direct or "{}")
        vcs = origin["vcs_info"]
        if origin["url"] != url or vcs["vcs"] != "git" or vcs["commit_id"] != revision:
            raise ValueError("source mismatch")
    except (metadata.PackageNotFoundError, KeyError, TypeError, ValueError):
        raise RuntimeError(f"Pinned {name} is missing: run python tools/rocm.py native-setup {SETUP_FLAGS[name]} "
                           "in this ROCm Python environment.") from None


def install(names, *, rebuild=False):
    import torch
    if not torch.version.hip:
        raise RuntimeError("native-setup requires the ROCm PyTorch build; no packages were installed")
    from torch.utils.cpp_extension import ROCM_HOME, IS_HIP_EXTENSION
    if not ROCM_HOME or not IS_HIP_EXTENSION or not (Path(ROCM_HOME) / "bin/hipcc").is_file():
        raise RuntimeError("ROCm SDK with hipcc is required; set ROCM_HOME in this venv before native-setup")
    # Keep compilation outside offline inference; preserve the installed torch ABI.
    env = dict(os.environ, BUILD_TARGET="rocm", GPU_ARCHS="gfx942", PYTORCH_ROCM_ARCH="gfx942")
    env.setdefault("MAX_JOBS", "4")
    for name in names:
        if not rebuild:
            try:
                require_pinned(name)
            except RuntimeError:
                pass
            else:
                print(f"{name}: pinned source already installed; use --rebuild after changing PyTorch or ROCm",
                      flush=True)
                continue
        if name == "o_voxel":
            from .ovoxel import install as install_ovoxel
            install_ovoxel(env)
        else:
            proc = subprocess.run(install_command(name), env=env)
            if proc.returncode:
                raise RuntimeError(f"{name} HIP installation failed ({proc.returncode}); see pip build output")
        require_pinned(name)
        print(f"{name}: pinned source {commit_for(name)} installed; run preflight on MI300X", flush=True)


@contextmanager
def observe_use(path):
    if not path:
        yield
        return
    token = _REPORT.set((Path(path), {}))
    try:
        yield
    finally:
        _REPORT.reset(token)


def record_use(name, result, **details):
    """Emit only after a real workload op returns and synchronizes on HIP."""
    report = _REPORT.get()
    if report is None:
        return
    path, rows = report
    if name in rows:
        return
    import torch
    if not torch.version.hip or not result.is_cuda:
        raise RuntimeError(f"refusing to report {name} as native without a HIP tensor")
    torch.cuda.synchronize(result.device)
    row = dict(commit=commit_for(name), operation=OPERATIONS[name], device=str(result.device),
               hip_runtime=str(torch.version.hip), **details)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps({**rows, name: row}, indent=2), encoding="utf-8")
    tmp.replace(path)
    rows[name] = row


def verify_use(path, names):
    if not names:
        return {}
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        for name in names:
            row = rows[name]
            if (row["commit"] != commit_for(name) or row["operation"] != OPERATIONS[name]
                    or not row["device"].startswith("cuda:") or not row["hip_runtime"]):
                raise ValueError(name)
            if name == "o_voxel":
                from .ovoxel import FILES
                if row["extraction_source"] != FILES["o-voxel/o_voxel/convert/flexible_dual_grid.py"][1]:
                    raise ValueError(name)
        return {name: rows[name] for name in names}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        raise RuntimeError("Requested HIP backend did not produce workload evidence; "
                           f"expected {', '.join(names)} in {path.name}. No fallback accepted.") from None


def _validate_mesh(torch, vertices, faces, device, stage):
    message = f"CuMesh {stage}: expected finite float32 vertices and valid nonempty int32 triangles"
    if (not isinstance(vertices, torch.Tensor) or not isinstance(faces, torch.Tensor)
        or vertices.device != device or faces.device != device
        or vertices.dtype != torch.float32 or faces.dtype != torch.int32
        or vertices.ndim != 2 or faces.ndim != 2 or vertices.shape[1:] != (3,) or faces.shape[1:] != (3,)
        or not len(vertices) or not len(faces)):
        raise RuntimeError(message)
    lo, hi = torch.aminmax(faces)
    if lo.item() < 0 or hi.item() >= len(vertices) or not torch.isfinite(vertices).all().item():
        raise RuntimeError(message)


def _fill_mesh(torch, mesh, vertices, faces, synchronize):
    """Check both reads. Do not repair a copy that CuMesh failed to initialize."""
    _validate_mesh(torch, vertices, faces, vertices.device, "input")
    mesh.init(vertices, faces)
    synchronize()
    init_v, init_f = mesh.read()
    synchronize()
    _validate_mesh(torch, init_v, init_f, vertices.device, "init/read")
    if not torch.equal(vertices, init_v) or not torch.equal(faces, init_f):
        raise RuntimeError("CuMesh init/read did not preserve the input mesh; refusing hole fill")
    del init_v, init_f
    mesh.fill_holes(max_hole_perimeter=HOLE_PERIMETER)
    synchronize()
    repaired_v, repaired_f = mesh.read()
    synchronize()
    _validate_mesh(torch, repaired_v, repaired_f, vertices.device, "fill_holes/read")
    return repaired_v, repaired_f


def fill_holes(vertices, faces):
    import torch
    if not torch.version.hip or not vertices.is_cuda or not faces.is_cuda:
        raise RuntimeError("CuMesh opt-in requires real ROCm tensors")
    from cumesh import CuMesh
    # Copy to preserve the raw geometry even if a native extension is faulty.
    v = vertices.detach().to(dtype=torch.float32, copy=True, memory_format=torch.contiguous_format)
    f = faces.detach().to(dtype=torch.int32, copy=True, memory_format=torch.contiguous_format)
    with torch.cuda.device(v.device):
        repaired_v, repaired_f = _fill_mesh(torch, CuMesh(), v, f, lambda: torch.cuda.synchronize(v.device))
    record_use("cumesh", repaired_v, input_faces=len(f), output_faces=len(repaired_f),
               max_hole_perimeter=HOLE_PERIMETER)
    return repaired_v, repaired_f


def probe(conv, mesh):
    """Tiny no-weight smoke. Its executions must not count as workload evidence."""
    import torch
    if conv == "flex_gemm":
        from trellis2.modules import sparse as sp
        device = torch.device("cuda")
        coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]],
                              device=device, dtype=torch.int32)
        values = torch.arange(64, device=device, dtype=torch.float16).reshape(4, 16) / 32
        with torch.no_grad():
            layer = sp.SparseConv3d(16, 16, 3, bias=False).to(device=device, dtype=values.dtype)
            layer.weight.zero_()
            layer.weight[:, 1, 1, 1, :].copy_(torch.eye(16, device=device, dtype=values.dtype))
            out = layer(sp.SparseTensor(values, coords))
        torch.cuda.synchronize()
        if not torch.equal(out.coords, coords) or not torch.equal(out.feats, values):
            raise RuntimeError("native FlexGEMM smoke produced incorrect submanifold convolution output")
        print("Native HIP FlexGEMM synthetic convolution passed", flush=True)
    if mesh == "cumesh":
        vertices = torch.tensor([[0., 0., 0.], [.004, 0., 0.], [0., .004, 0.], [0., 0., .004]],
                                device="cuda", dtype=torch.float32)
        faces = torch.tensor([[0, 2, 1], [0, 1, 3], [0, 3, 2]], device="cuda", dtype=torch.int32)
        _, output = fill_holes(vertices, faces)
        if len(output) != 4:
            raise RuntimeError(f"native CuMesh smoke expected a closed tetrahedron with 4 faces, got {len(output)}")
        print("Native HIP CuMesh synthetic init/read and hole-fill passed", flush=True)
