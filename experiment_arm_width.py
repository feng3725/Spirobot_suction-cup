"""Wrapping ability of the arm itself (no cups): standard vs wider arm.

Same 256 held-out wrapping scenarios for every arm, so the comparison is
paired per scenario. Run at the default arm friction (1.0, as in all earlier
wrapping results) and at a PLA-like 0.3.

Usage:
    python experiment_arm_width.py --arms build/robot build/robot_t30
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
from optimize import RANDOM_TEST, evaluate_many, transform
from scenarios import sample


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="+", default=["build/robot", "build/robot_t30"])
    ap.add_argument("--frictions", type=float, nargs="+", default=[1.0, 0.3])
    ap.add_argument("--wrap-ctrl", type=float, nargs="+", default=None,
                    help="tendon ctrl per arm (x 50 N); default 0.6 for all")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="build/arm_width")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scen = sample(args.n, args.seed, "test")

    keys, jobs = [], []
    for mu in args.frictions:
        for ai, arm in enumerate(args.arms):
            u = RANDOM_TEST.wrap_ctrl if args.wrap_ctrl is None else args.wrap_ctrl[ai]
            keys.append((mu, arm))
            jobs.append(dict(number=f"aw_{len(jobs)}", layout=None, robot_dir=arm, work_dir=str(out),
                             test=asdict(replace(RANDOM_TEST, arm_friction=mu, wrap_ctrl=u)), scenarios=scen,
                             calibration=None, keep_xml=True, objective="log", success_n=1.0))
    with ProcessPoolExecutor(args.workers) as pool:
        res = dict(zip(keys, evaluate_many(pool, jobs)))

    rows = []
    for mu in args.frictions:
        ref = args.arms[0]
        y0 = transform([x["pulloff_n"] for x in res[(mu, ref)]["scenarios"]], "log")
        print(f"\narm friction {mu:g}, {args.n} held-out scenarios, no cups")
        print(f"  {'arm':<18} {'thickness':>9} {'held':>7} {'>=1N':>5} {'mean F':>7} {'median':>7} "
              f"{'x':>6} {'away':>6} {'random':>6} {'vs ' + Path(ref).name:>18}")
        for arm in args.arms:
            info = load_info(f"{arm}/robot_info.json")
            sc = res[(mu, arm)]["scenarios"]
            F = np.array([x["pulloff_n"] for x in sc])
            d = transform(F, "log") - y0
            by = {c: float(np.mean([x["pulloff_n"] for x in sc if x["direction_class"] == c]))
                  for c in ("x", "away", "random")}
            held = sum(x["link_contacts"] > 0 for x in sc)
            pv = f"{d.mean():+.3f} +- {d.std(ddof=1) / math.sqrt(len(d)):.3f}" if arm != ref else "0"
            print(f"  {Path(arm).name:<18} {info.thickness:>7.1f}mm {held:>3}/{len(sc)} {(F >= 1).mean():>5.2f} "
                  f"{F.mean():>7.2f} {np.median(F):>7.2f} {by['x']:>6.2f} {by['away']:>6.2f} {by['random']:>6.2f} {pv:>18}")
            rows.append(dict(arm=arm, arm_friction=mu, thickness_mm=info.thickness, held=held,
                             success=float((F >= 1).mean()), mean_f=float(F.mean()), by=by,
                             vs_first=[float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))],
                             scenarios=sc))
    (out / "results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
