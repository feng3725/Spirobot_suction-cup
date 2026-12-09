"""Flat objects that the arm cannot wrap: plates attached by cups on the base links.

Scenario: a thin plate (acrylic-like, 1200 kg/m^3) lies against the inner
faces of the large base links, tilted to follow the taper of the straight
arm. The tendon stays slack. After release a 2 N press pushes the plate onto
the arm for the settle phase (as if the arm were pressed onto a plate lying
on a table), then it is removed and a rising pull is applied:
    normal  away from the arm (+y)
    shear   along the arm (+-z)
    random  random direction with a component away from the arm
Pull-off = force at 10 mm slip. Without cups the plate is held only by
friction under zero normal load, so it comes off at about 0 N.

Arm friction 0.3 (PLA-like), plate friction 0.3-0.6.

Usage:
    python experiment_flat.py --n 192
"""
from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from build_robot import load_info
from calibration import CupForceModel
from optimize import RANDOM_TEST, evaluate_many
from suckers import SuckerLayout, plan_cups

ROBOT = "build/robot"
FLAT_TEST = replace(RANDOM_TEST, wrap_ctrl=0.0, press_n=2.0, obj_gap_mm=0.5, max_force=20.0,
                    arm_friction=0.3)
FLUSH = dict(size_exponent=1.0, spacing=1, coverage=1.0, rows=1)
A = "calibration/active/active_vacuum.json"
P = "calibration/fem_lit/fem_full.json"
# The straight arm's inner faces form a sawtooth (each face parallel to the
# axis, stepping inward), so a plate rests on the distal corners of the faces
# and misses centre cups by about 1 mm: cups need to sit distally and/or
# protrude a little.
DESIGNS = {
    "no cups": (None, None),
    "active centre flush": (dict(size_ratio=0.15, max_link=8), A),
    "active distal flush": (dict(size_ratio=0.15, max_link=8, z_frac=0.9), A),
    "active centre lip.1": (dict(size_ratio=0.15, max_link=8, lip_ratio=0.1), A),
    "active distal lip.1": (dict(size_ratio=0.15, max_link=8, z_frac=0.9, lip_ratio=0.1), A),
    "active distal lip.1 L12": (dict(size_ratio=0.15, max_link=12, z_frac=0.9, lip_ratio=0.1), A),
    "active centre lip.05": (dict(size_ratio=0.15, max_link=8, lip_ratio=0.05), A),
    "active centre lip.2": (dict(size_ratio=0.15, max_link=8, lip_ratio=0.2), A),
    "passive distal lip.1": (dict(size_ratio=0.15, max_link=8, z_frac=0.9, lip_ratio=0.1), P),
}


def taper_angle(info) -> float:
    zs, ys, z = [], [], 0.0
    for i in range(6):
        s = info.scale ** -i
        zs.append(z + 0.5 * (info.face_z0 + info.face_z1) * s)
        ys.append(info.face_y * s)
        z += info.unit_height * s
    slope = np.polyfit(zs, ys, 1)[0]
    return float(math.atan(-slope))


def plates(n: int, seed: int, info) -> list:
    rng = np.random.default_rng(seed)
    phi = taper_angle(info)
    out = []
    for i in range(n):
        L = rng.uniform(60, 150)
        W = rng.uniform(40, 120)
        T = rng.uniform(2, 6)
        mass = 1200 * L * W * T * 1e-9 * 1e3
        lo, hi = L / 2 + 5, max(L / 2 + 5, 245 - L / 2)
        k = rng.choice(3, p=[0.4, 0.4, 0.2])
        if k == 0:
            direction, cls = [0.0, 1.0, 0.0], "normal"
        elif k == 1:
            direction, cls = [0.0, 0.0, float(rng.choice([-1.0, 1.0]))], "shear"
        else:
            v = rng.normal(size=3)
            v[1] = abs(v[1])
            direction, cls = [float(x) for x in v / np.linalg.norm(v)], "random"
        obj = {"kind": "box", "size_mm": [W, T, L], "name": f"plate_{i}",
               "mass_g": round(mass, 2), "friction": round(float(rng.uniform(0.3, 0.6)), 3),
               "quat": [math.cos(phi / 2), math.sin(phi / 2), 0.0, 0.0],
               "x_offset_mm": round(float(rng.uniform(-10, 10)), 2)}
        out.append({"id": f"plate{seed}_{i}", "object": obj, "direction": direction, "class": cls,
                    "obj_height_mm": round(float(rng.uniform(lo, hi)), 2)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=192)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--designs", nargs="+", default=list(DESIGNS))
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="build/flat")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "xml").mkdir(parents=True, exist_ok=True)
    info = load_info(ROBOT + "/robot_info.json")
    scen = plates(args.n, args.seed, info)
    print(f"plate tilt to follow the arm taper: {math.degrees(taper_angle(info)):.2f} deg")

    jobs = []
    for name in args.designs:
        lay, cal = DESIGNS[name]
        lay = None if lay is None else {"lip_ratio": 0.02, **lay}
        jobs.append(dict(number=f"flat_{len(jobs)}", layout=None if lay is None else asdict(SuckerLayout(**FLUSH, **lay)),
                         robot_dir=ROBOT, work_dir=str(out / "xml"), test=asdict(FLAT_TEST), scenarios=scen,
                         calibration=None if cal is None else asdict(CupForceModel.load(cal)), keep_xml=False,
                         objective="mean", success_n=1.0))
    with ProcessPoolExecutor(args.workers) as pool:
        res = evaluate_many(pool, jobs)

    cls = [s["class"] for s in scen]
    print(f"\n{args.n} plates (60-150 x 40-120 x 2-6 mm), 2 N press, pull-off in N")
    print(f"  {'design':<22} {'cups':>4} {'held>=1N':>8} {'mean':>6} {'median':>6} "
          f"{'normal':>7} {'shear':>7} {'random':>7} {'touching':>8}")
    rows = []
    for name, r in zip(args.designs, res):
        lay, _ = DESIGNS[name]
        ncups = 0 if lay is None else len(plan_cups(info, SuckerLayout(**FLUSH, **{"lip_ratio": 0.02, **lay}))[0])
        F = np.array([x["pulloff_n"] for x in r["scenarios"]])
        by = {c: float(np.mean([f for f, k in zip(F, cls) if k == c])) for c in ("normal", "shear", "random")}
        touch = float(np.mean([x["cups_in_contact"] for x in r["scenarios"]]))
        rows.append(dict(design=name, n_cups=ncups, success=float((F >= 1).mean()), mean=float(F.mean()),
                         median=float(np.median(F)), by_direction=by, touching=touch, scenarios=r["scenarios"]))
        print(f"  {name:<22} {ncups:>4} {(F >= 1).mean():>8.2f} {F.mean():>6.2f} {np.median(F):>6.2f} "
              f"{by['normal']:>7.2f} {by['shear']:>7.2f} {by['random']:>7.2f} {touch:>8.2f}")
    (out / "results.json").write_text(json.dumps({"scenarios": scen, "results": rows}, indent=1))


if __name__ == "__main__":
    main()
