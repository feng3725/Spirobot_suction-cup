"""How much does the cup benefit depend on tilt tolerance?

Takes the FEM-only calibration (calibration/fem_lit/fem_full.json) and
replaces its angle factor by the same FEM shape stretched so that the cup
fails at theta_zero: g(0) = 1, g(theta_zero / 2) = 0.478 (FEM ratio at
15 of 30 deg), g(theta_zero) = 0. theta_zero = 90 means no tilt derating.
F0 and the curvature factor are kept.

Runs the given layouts on the 256 held-out scenarios and reports the paired
difference to the arm without cups (reused from build/flush_femfull, same
scenarios). Usage:
    python experiment_tilt_tolerance.py --zeros 30 45 60 90 --layouts flush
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

from calibration import CupForceModel
from optimize import REFERENCE, RANDOM_TEST, evaluate_many, layout_from_params, transform
from scenarios import sample

LAYOUTS = {
    "flush": {**REFERENCE, "lip_ratio": 0.02},
    "protruding": dict(REFERENCE),
}


def model_for(theta_zero: float, base: CupForceModel) -> dict:
    if theta_zero >= 90:
        ang, fac = [0.0], [1.0]
    else:
        ang, fac = [0.0, theta_zero / 2, theta_zero], [1.0, 0.885 / 1.850, 0.0]
    m = replace(base, angle_deg=ang, angle_factor=fac,
                source=f"{base.source}; angle factor stretched to zero at {theta_zero:g} deg")
    return asdict(m)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zeros", type=float, nargs="+", default=[30, 45, 60, 90])
    ap.add_argument("--layouts", nargs="+", default=["flush"], choices=list(LAYOUTS))
    ap.add_argument("--base", default="calibration/fem_lit/fem_full.json")
    ap.add_argument("--nocups", default="build/flush_femfull/results.json")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="build/tilt_tolerance")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "xml").mkdir(parents=True, exist_ok=True)
    base = CupForceModel.load(args.base)
    scen = sample(args.n, args.seed, "test")
    nocups = json.loads(Path(args.nocups).read_text())["no_cups"]["scenarios"]
    assert [s["id"] for s in scen] == [x["id"] for x in nocups], "no-cup baseline is for other scenarios"
    y0 = transform([x["pulloff_n"] for x in nocups], "log")

    keys, jobs = [], []
    for lay in args.layouts:
        for z in args.zeros:
            keys.append((lay, z))
            jobs.append(dict(number=f"tt_{lay}_{z:g}", layout=asdict(layout_from_params(LAYOUTS[lay], 30.0)),
                             robot_dir="build/robot", work_dir=str(out / "xml"), test=asdict(RANDOM_TEST),
                             scenarios=scen, calibration=model_for(z, base), keep_xml=False,
                             objective="log", success_n=1.0))
    with ProcessPoolExecutor(args.workers) as pool:
        res = evaluate_many(pool, jobs)

    rows = []
    print(f"{args.n} held-out scenarios, paired difference to no cups (log objective, mean +- SE)\n")
    print(f"  {'layout':<11} {'zero at':>7} {'vs no cups':>16} {'meanF':>6} {'>=1N':>5} {'touching':>8} {'factor':>6}")
    for (lay, z), r in zip(keys, res):
        F = np.array([x["pulloff_n"] for x in r["scenarios"]])
        d = transform(F, "log") - y0
        se = d.std(ddof=1) / math.sqrt(len(d))
        fac = [x["cup_force_factor"] for x in r["scenarios"] if x["cup_force_factor"] is not None]
        row = dict(layout=lay, theta_zero=z, diff=float(d.mean()), se=float(se), mean_f=float(F.mean()),
                   success=float((F >= 1).mean()),
                   touching=float(np.mean([x["cups_in_contact"] for x in r["scenarios"]])),
                   median_factor=float(np.median(fac)) if fac else None)
        rows.append(row)
        mf = f"{row['median_factor']:.2f}" if fac else "-"
        print(f"  {lay:<11} {z:>6g}° {d.mean():+8.3f} +- {se:.3f} {F.mean():>6.2f} {row['success']:>5.2f} "
              f"{row['touching']:>8.2f} {mf:>6}")
    (out / f"results_{'_'.join(args.layouts)}.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
