#!/usr/bin/env python3
"""Inspect or optionally cap small rims on an untextured BLIP-3D shape.obj. No GPU."""
import argparse
from array import array
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from blip3d.portable.repair import cap_small_boundaries, topology_stats


def load_shape(stream, mirror=None):
    """Read only the geometry-only triangle OBJ dialect emitted by BLIP-3D."""
    v, f = array("d"), array("i")
    last_ended = True
    for number, line in enumerate(stream, 1):
        if mirror is not None:
            mirror.write(line)
        last_ended = line.endswith(b"\n")
        part = line.partition(b"#")[0].split()
        if not part or part[0] in (b"o", b"g", b"s"):
            continue
        try:
            if part[0] == b"v" and len(part) == 4:
                v.extend(map(float, part[1:]))
            elif part[0] == b"f" and len(part) == 4:
                xyz = tuple(map(int, part[1:]))
                if any(i <= 0 for i in xyz):
                    raise ValueError("only positive vertex indices supported")
                f.extend(i-1 for i in xyz)
            else:
                raise ValueError("expected positions and plain triangular faces")
        except (OverflowError, ValueError) as e:
            raise ValueError(f"shape.obj line {number}: {e}") from e
    return (np.frombuffer(v, dtype=np.float64).reshape(-1, 3),
            np.frombuffer(f, dtype=np.int32).reshape(-1, 3), last_ended)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shape", type=Path, help="original geometry-only shape.obj; never modified")
    p.add_argument("--out", type=Path, required=True, help="new directory for report.json and any repaired OBJ")
    p.add_argument("--repair", action="store_true", help="opt in; the default measures only")
    p.add_argument("--resolution", type=int, choices=(512, 1024), help="original generation resolution; required for --repair")
    p.add_argument("--max-diameter-voxels", type=float, default=2.0, help="cap diameter limit, 0 < limit <= 4")
    a = p.parse_args()
    if a.shape.suffix.lower() != ".obj":
        p.error("use the geometry-only shape.obj, not shape.glb or full.glb")
    if a.repair and not a.resolution:
        p.error("--repair requires the original --resolution")
    if not 0 < a.max_diameter_voxels <= 4:
        p.error("--max-diameter-voxels must be > 0 and <= 4")
    try:
        # Keep original coordinates, precision, comments, and face index order.
        # The temporary file is internal to our new directory; report is written last.
        with a.shape.open("rb") as source:
            a.out.mkdir(parents=True, exist_ok=False)
            try:
                if a.repair:
                    temp = a.out / "shape.pending.obj"
                    with temp.open("xb") as mirror:
                        v, f, last = load_shape(source, mirror)
                        cap, report = cap_small_boundaries(v, f, max_diameter=a.max_diameter_voxels/a.resolution,
                                                           max_perimeter=0.03)
                        if len(cap):
                            if not last:
                                mirror.write(b"\n")
                            for i, j, k in cap:
                                mirror.write(f"f {int(i)+1} {int(j)+1} {int(k)+1}\n".encode("ascii"))
                    if len(cap):
                        temp.rename(a.out / "shape.repaired.obj")
                    else:
                        temp.unlink()
                    report.update(mode="opt_in_caps", resolution=a.resolution,
                                  max_diameter_voxels=a.max_diameter_voxels, max_perimeter=0.03,
                                  output="shape.repaired.obj" if len(cap) else None)
                else:
                    v, f, _ = load_shape(source)
                    report = dict(mode="stats_only", before=topology_stats(v, f))
                (a.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            except Exception:
                # The directory may become visible while running; remove only known
                # files owned by this invocation and never delete another person's files.
                for name in ("shape.pending.obj",):
                    (a.out / name).unlink(missing_ok=True)
                if not any(a.out.iterdir()):
                    a.out.rmdir()
                raise
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
