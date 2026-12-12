"""Cup table for building the arm, for a layout in layouts/recommended.json.

Per unit: unit thickness, length of the flat inner face, cup diameter, the
cup centre's distance from the distal and proximal ends of the inner face,
and the protrusion above the face. "Distal" = towards the tip.

Usage:
    python experiments/cup_table.py --layout std
    python experiments/cup_table.py --layout wide --csv cups_wide.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build_robot import load_info  # noqa: E402
from suckers import SuckerLayout, plan_cups  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", default="std")
    ap.add_argument("--file", default=str(ROOT / "layouts/recommended.json"))
    ap.add_argument("--csv", default=None, help="also write the table as CSV")
    args = ap.parse_args()
    L = json.loads(Path(args.file).read_text())[args.layout]
    info_p = ROOT / L["robot"] / "robot_info.json"
    if not info_p.exists():
        sys.exit(f"{info_p} not found; build the arm first: {L['build']}")
    info = load_info(info_p)
    p = L["params"]
    lay = SuckerLayout(size_ratio=p["size_ratio"], size_exponent=p["size_exponent"], spacing=1, coverage=1.0,
                       rows=1, lip_ratio=p["lip_ratio"], z_frac=p["z_frac"], max_link=int(p["max_link"]))
    cups, skipped = plan_cups(info, lay)
    print(f"layout '{args.layout}': {L['arm']}")
    print(f"  source: {L['source']}")
    print(f"  k {p['size_ratio']:.3f}, p {p['size_exponent']:.2f}, protrusion {p['lip_ratio']:.3f} x d, "
          f"position {p['z_frac']:.2f} along the face, units 1-{int(p['max_link'])}")
    head = ["unit", "unit_thickness_mm", "face_length_mm", "cup_diameter_mm", "centre_from_distal_end_mm",
            "centre_from_proximal_end_mm", "protrusion_mm", "tube_2mm_fits"]
    rows = []
    for c in sorted(cups, key=lambda c: c.link):
        s = info.scale ** -(c.link - 1)
        t = info.thickness * s
        z0, z1 = info.face_z0 * s, info.face_z1 * s
        zc = c.pos_m[2] * 1e3
        rows.append([c.link, round(t, 2), round(z1 - z0, 2), round(c.diameter_mm, 2), round(z1 - zc, 2),
                     round(zc - z0, 2), round(lay.lip_ratio * c.diameter_mm, 2), "yes" if t >= 6.0 else "no"])
    print("  " + " | ".join(head))
    for r in rows:
        print("  " + " | ".join(str(x) for x in r))
    for s in skipped:
        print(f"  unit {s['link']}: cup {s['diameter_mm']:.2f} mm does not fit (max {s['max_mm']:.2f} mm)")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
