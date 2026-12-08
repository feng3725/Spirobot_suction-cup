"""Write 3D-printable tilt wedges for the single-cup angle sweep.

Each wedge is an 80 x 80 mm block whose top face is tilted by the given
angle about the y axis. The thin end is 5 mm high. Stick a smooth test plate
(e.g. 3 mm cast acrylic, 70 x 70 mm) on the top face with thin double-sided
tape, so every angle uses the same test surface. The 0 deg wedge is a flat
5 mm plate, so the stack height starts the same way for every angle.

Usage:
    python calibration/make_tilt_wedges.py --angles 0 5 10 15 20 25 30 35 40 50 60
Output: calibration/fixtures/tilt_wedge_<angle>deg.stl (millimetres)
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import trimesh


def wedge(angle_deg: float, size: float = 80.0, base: float = 5.0) -> trimesh.Trimesh:
    h2 = base + size * math.tan(math.radians(angle_deg))
    # side profile in x-z, extruded along y
    prof = [(0, 0), (size, 0), (size, h2), (0, base)]
    v = [(x, y, z) for y in (0.0, size) for x, z in prof]
    f = [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]]          # the two side faces
    for i in range(4):
        j = (i + 1) % 4
        f += [[i, i + 4, j + 4], [i, j + 4, j]]
    m = trimesh.Trimesh(np.array(v), np.array(f), process=True)
    m.fix_normals()
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--angles", type=float, nargs="+",
                    default=[0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60])
    ap.add_argument("--out", default=str(Path(__file__).with_name("fixtures")))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for a in args.angles:
        m = wedge(a)
        assert m.is_watertight, a
        p = out / f"tilt_wedge_{a:g}deg.stl"
        m.export(p)
        print(f"{p}  height {m.extents[2]:.1f} mm, volume {m.volume / 1000:.0f} cm^3")


if __name__ == "__main__":
    main()
