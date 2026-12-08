"""Does cup protrusion cost hold? Same held-out scenarios, four arms:

    no_cups          arm without cups
    protruding       reference layout, cups stick out lip_ratio = 0.25 * d (as before)
    protruding_dead  same geometry, adhesion 0 -> pure geometric effect of the cups
    flush            reference layout, cup contact surface 0.02 * d above the face

All use the calibration given by --calibration (except protruding_dead, which
has no adhesion), the RANDOM_TEST settings of optimize.py and the held-out
test-pool draw (--n, --seed), so every comparison is paired per scenario.

Usage:
    python experiment_flush.py --calibration calibration/SYNTHETIC_example.json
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

from optimize import REFERENCE, RANDOM_TEST, evaluate_many, layout_from_params, load_calibration, transform
from scenarios import sample


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibration", default="calibration/SYNTHETIC_example.json")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--flush-lip", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--robot-dir", default="build/robot")
    ap.add_argument("--out", default="build/flush")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "xml").mkdir(parents=True, exist_ok=True)
    _, cal = load_calibration(args.calibration)
    scen = sample(args.n, args.seed, "test")
    ref = layout_from_params(REFERENCE, 30.0)
    arms = {
        "no_cups": (None, cal),
        "protruding": (asdict(ref), cal),
        "protruding_dead": (asdict(replace(ref, pressure_kpa=0.0)), None),
        "flush": (asdict(replace(ref, lip_ratio=args.flush_lip)), cal),
    }
    jobs = [dict(number=f"flush_{k}", layout=lay, robot_dir=args.robot_dir, work_dir=str(out / "xml"),
                 test=asdict(RANDOM_TEST), scenarios=scen, calibration=c, keep_xml=False,
                 objective="log", success_n=1.0) for k, (lay, c) in arms.items()]
    with ProcessPoolExecutor(args.workers) as pool:
        res = dict(zip(arms, evaluate_many(pool, jobs)))
    (out / "results.json").write_text(json.dumps(res, indent=2))

    y = {k: transform([x["pulloff_n"] for x in r["scenarios"]], "log") for k, r in res.items()}
    touched = np.array([x["cups_in_contact"] > 0 for x in res["protruding"]["scenarios"]])

    def paired(a, b, mask=None):
        d = y[a] - y[b]
        d = d if mask is None else d[mask]
        return f"{d.mean():+.3f} +- {d.std(ddof=1) / math.sqrt(len(d)):.3f} (n={len(d)})"

    print(f"{args.n} held-out scenarios, log objective, paired differences (mean +- SE)\n")
    for k, r in res.items():
        F = np.array([x["pulloff_n"] for x in r["scenarios"]])
        touch = np.mean([x["cups_in_contact"] for x in r["scenarios"]])
        print(f"  {k:<16} obj {y[k].mean():+.3f}  meanF {F.mean():.2f} N  >=1N {np.mean(F >= 1):.2f}  "
              f"cups touching {touch:.2f}")
    print()
    for a in ("protruding", "protruding_dead", "flush"):
        print(f"  {a:<16} - no_cups : {paired(a, 'no_cups')}")
    print(f"  flush            - protruding : {paired('flush', 'protruding')}")
    print(f"  protruding       - protruding_dead : {paired('protruding', 'protruding_dead')}  (adhesion alone)")
    print("\n  split by whether a protruding cup touched after release (indicative only):")
    for a in ("protruding", "protruding_dead", "flush"):
        print(f"  {a:<16} - no_cups : touched {paired(a, 'no_cups', touched)}   "
              f"not touched {paired(a, 'no_cups', ~touched)}")


if __name__ == "__main__":
    main()
