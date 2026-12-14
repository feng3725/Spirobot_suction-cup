"""Cup table for building the arm, for a layout in layouts/recommended.json.

One line per cup: the unit, the row, the unit thickness and the width of the
flat inner face at the cup centre, the face length, the cup diameter, the
cup centre's distance from the distal and proximal ends of the inner face and
from the arm's mid-plane (signed; two rows), and the protrusion above the
face. "Distal" = towards the tip.

The numbers follow the simulation model: unit thickness proportional to unit
size, with the cone cuts applied per unit (as the OpenSpiRobs MuJoCo export
does). A printed arm is extruded at constant thickness and then cut by cone1,
so its thickness tapers linearly along the arm. The two agree when cone1 is
the "proportional cone1" printed below; with a smaller cone1 the printed
distal units are thicker than in the model. Check the flat-face width on the
real units before fixing the cups.

Usage:
    python experiments/cup_table.py --layout t60
    python experiments/cup_table.py --layout t60d --csv cups_t60d.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build_robot import face_halfwidth, load_info  # noqa: E402
from opt_flat import layout_of  # noqa: E402
from suckers import plan_cups  # noqa: E402

HEAD = ["unit", "row", "unit_thickness_mm", "flat_face_width_mm", "face_length_mm", "cup_diameter_mm",
        "centre_from_distal_end_mm", "centre_from_proximal_end_mm", "centre_from_mid_plane_mm",
        "protrusion_mm", "tube_2mm_fits"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", default="t60")
    ap.add_argument("--file", default=str(ROOT / "layouts/recommended.json"))
    ap.add_argument("--csv", default=None, help="also write the table as CSV")
    args = ap.parse_args()
    L = json.loads(Path(args.file).read_text())[args.layout]
    info_p = ROOT / L["robot"] / "robot_info.json"
    if not info_p.exists():
        sys.exit(f"{info_p} not found; build the arm first: {L['build']}")
    info = load_info(info_p)
    p = L["params"]
    lay = layout_of(p)
    cups, skipped = plan_cups(info, lay)
    t1 = math.tan(math.radians(info.cone1_deg / 2))
    # cone1 at which a constant-thickness extrusion tapers exactly like the model
    prop = 2 * math.degrees(math.atan(info.thickness * (1 - 1 / info.scale) / (2 * info.unit_height)))
    rows_txt = "one row" if lay.rows == 1 else f"two rows, x_frac {lay.x_frac:.2f}"
    print(f"layout '{args.layout}': {L['arm']}")
    print(f"  source: {L['source']}")
    print(f"  build: {L['build']}")
    print(f"  k {p['size_ratio']:.3f}, p {p['size_exponent']:.2f}, protrusion {p['lip_ratio']:.3f} x d, "
          f"position {p['z_frac']:.2f} along the face, units 1-{int(p['max_link'])}, {rows_txt}")
    print(f"  cone1 {info.cone1_deg:g} deg, cone2 {info.cone2_deg:g} deg; proportional cone1 for this "
          f"thickness {prop:.2f} deg")
    rows = []
    for c in sorted(cups, key=lambda c: (c.link, c.pos_m[0])):
        s = info.scale ** -(c.link - 1)
        z0, z1 = info.face_z0 * s, info.face_z1 * s
        zc = c.pos_m[2] * 1e3
        thick = s * info.thickness - 2 * zc * t1
        width = 2 * face_halfwidth(info, zc, s)
        rows.append([c.link, c.row + 1, round(thick, 2), round(width, 2), round(z1 - z0, 2),
                     round(c.diameter_mm, 2), round(z1 - zc, 2), round(zc - z0, 2), round(c.pos_m[0] * 1e3, 2),
                     round(lay.lip_ratio * c.diameter_mm, 2), "yes" if thick >= 6.0 else "no"])
    print("  " + " | ".join(HEAD))
    for r in rows:
        print("  " + " | ".join(str(x) for x in r))
    for s in skipped:
        print(f"  unit {s['link']}: cup {s['diameter_mm']:.2f} mm does not fit (max {s['max_mm']:.2f} mm)")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(HEAD)
            w.writerows(rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
