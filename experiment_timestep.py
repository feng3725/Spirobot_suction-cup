"""Timestep convergence of wrapping with torsion-compliant joints.

The torsion sweep (experiment_torsion.py, timestep 0.2 ms) was not monotonic
(ratio 100 worse than ratio 30), and halving the timestep changed single
results a lot. This reruns a subset of the same scenarios at several
timesteps and arms. Final wrapping conditions (arm friction 0.7, gravity,
30 N tendon), no cups.

Usage: python experiment_timestep.py --n 48 --dts 2e-4 1e-4 5e-5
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

from optimize import RANDOM_TEST, evaluate_many, transform
from scenarios import sample

ARMS = {"t60": "build/robot_t60_tors", "r1.4": "build/torsion/std_r1.4", "r10": "build/torsion/std_r10",
        "r100": "build/torsion/std_r100", "rigid": "build/robot"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--dts", type=float, nargs="+", default=[2e-4, 1e-4, 5e-5])
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="build/timestep/wrap.json")
    args = ap.parse_args()
    scen = sample(256, 1001, "test")[: args.n]
    base = replace(RANDOM_TEST, arm_friction=0.7, gravity=9.81, wrap_ctrl=0.6)
    keys, jobs = [], []
    for a in args.arms:
        for dt in args.dts:
            keys.append((a, dt))
            jobs.append(dict(number=f"dt_{a}_{dt:g}", layout=None, robot_dir=ARMS[a], work_dir="build/timestep",
                             test=asdict(replace(base, timestep=dt)), scenarios=scen, calibration=None,
                             keep_xml=True, objective="log", success_n=1.0))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        res = dict(zip(keys, evaluate_many(pool, jobs)))
    F = {k: np.array([x["pulloff_n"] for x in r["scenarios"]]) for k, r in res.items()}
    y = {k: transform(v, "log") for k, v in F.items()}
    dmin = min(args.dts)
    print(f"{args.n} wrapping scenarios; mean pull-off (N), held, and paired log difference to the smallest timestep")
    out = {}
    for a in args.arms:
        for dt in args.dts:
            f = F[(a, dt)]
            d = y[(a, dt)] - y[(a, dmin)]
            held = sum(x["link_contacts"] > 0 for x in res[(a, dt)]["scenarios"])
            out[f"{a} {dt:g}"] = dict(mean_f=float(f.mean()), held=held, obj=float(y[(a, dt)].mean()),
                                      vs_smallest=[float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))],
                                      pulloff=f.tolist())
            ref = "" if dt == dmin else f"{d.mean():+.3f} +- {d.std(ddof=1) / math.sqrt(len(d)):.3f}"
            print(f"  {a:<6} dt {dt * 1e3:5.3f} ms: mean {f.mean():5.2f} N  held {held:>2}/{args.n}  "
                  f"obj {y[(a, dt)].mean():+.3f}  {ref}")
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
