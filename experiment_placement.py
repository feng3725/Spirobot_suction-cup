"""Cup placement on the inner face: centre vs edge rows, centre vs distal end.

contact_map.py showed that most arm-object force on the inner face sits on
ONE long edge of the face (the object is tilted across the thin unit) and
towards the distal end of each face. This compares flush, self-similar
layouts (p = 1, every unit, lip 0.02) that differ only in where the cups sit,
on the 256 held-out scenarios, paired against the arm without cups
(baseline reused from build/flush_femfull, same scenarios).

Usage:
    python experiment_placement.py --calibration calibration/fem_lit/fem_full.json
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
from optimize import RANDOM_TEST, cup_area_mm2, evaluate_many, load_calibration, transform
from scenarios import sample
from suckers import SuckerLayout, plan_cups

BASE = dict(size_exponent=1.0, spacing=1, coverage=1.0, lip_ratio=0.02)
LAYOUTS = {
    "centre k.15": dict(size_ratio=0.15, rows=1),
    "centre k.099": dict(size_ratio=0.099, rows=1),
    "centre k.099 distal": dict(size_ratio=0.099, rows=1, z_frac=0.85),
    "2 rows mid k.07": dict(size_ratio=0.07, rows=2, stagger=False, x_frac=0.5),
    "2 rows edge k.07": dict(size_ratio=0.07, rows=2, stagger=False, x_frac=1.0),
    "2 rows edge distal": dict(size_ratio=0.07, rows=2, stagger=False, x_frac=1.0, z_frac=0.85),
    "2 rows mid k.15": dict(size_ratio=0.15, rows=2, stagger=False, x_frac=0.5),
    "centre k.15 links1-12": dict(size_ratio=0.15, rows=1, max_link=12),
    "centre k.15 links1-8": dict(size_ratio=0.15, rows=1, max_link=8),
    "centre k.15 links1-8 lip.1": dict(size_ratio=0.15, rows=1, max_link=8, lip_ratio=0.1),
    "centre k.15 links1-8 lip.05": dict(size_ratio=0.15, rows=1, max_link=8, lip_ratio=0.05),
    "2 rows edge k.15": dict(size_ratio=0.15, rows=2, stagger=False, x_frac=1.0),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibration", default="calibration/fem_lit/fem_full.json")
    ap.add_argument("--layouts", nargs="+", default=list(LAYOUTS))
    ap.add_argument("--nocups", default="build/flush_femfull/results.json",
                    help="saved no-cup baseline for the same scenarios, or 'run' to simulate it")
    ap.add_argument("--robot-dir", default="build/robot")
    ap.add_argument("--friction", type=float, nargs=2, default=None, help="object friction range (default 0.5 1.0)")
    ap.add_argument("--wrap-ctrl", type=float, default=None, help="tendon ctrl (x 50 N), default 0.6")
    ap.add_argument("--arm-friction", type=float, default=None, help="arm link friction (default 1.0)")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="build/placement")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "xml").mkdir(parents=True, exist_ok=True)
    _, cal = load_calibration(args.calibration)
    info = load_info(f"{args.robot_dir}/robot_info.json")
    from scenarios import ScenarioRanges
    ranges = ScenarioRanges() if args.friction is None else ScenarioRanges(friction=tuple(args.friction))
    scen = sample(args.n, args.seed, "test", ranges)
    test = RANDOM_TEST if args.wrap_ctrl is None else replace(RANDOM_TEST, wrap_ctrl=args.wrap_ctrl)
    if args.arm_friction is not None:
        test = replace(test, arm_friction=args.arm_friction)

    lays = {k: SuckerLayout(**{**BASE, **LAYOUTS[k]}) for k in args.layouts}
    jobs = [dict(number=f"pl_{i}", layout=asdict(l), robot_dir=args.robot_dir, work_dir=str(out / "xml"),
                 test=asdict(test), scenarios=scen, calibration=cal, keep_xml=False,
                 objective="log", success_n=1.0) for i, l in enumerate(lays.values())]
    if args.nocups == "run":
        jobs.append(dict(number="pl_nocups", layout=None, robot_dir=args.robot_dir, work_dir=str(out / "xml"),
                         test=asdict(test), scenarios=scen, calibration=cal, keep_xml=False,
                         objective="log", success_n=1.0))
    with ProcessPoolExecutor(args.workers) as pool:
        res = evaluate_many(pool, jobs)
    if args.nocups == "run":
        nocups = res.pop()["scenarios"]
    else:
        nocups = json.loads(Path(args.nocups).read_text())["no_cups"]["scenarios"]
        assert [s["id"] for s in scen] == [x["id"] for x in nocups]
    y0 = transform([x["pulloff_n"] for x in nocups], "log")
    F0 = np.array([x["pulloff_n"] for x in nocups])
    print(f"no cups: meanF {F0.mean():.2f} N, >=1N {(F0 >= 1).mean():.2f}, "
          f"held {sum(x['link_contacts'] > 0 for x in nocups)}/{len(nocups)}")

    rows = []
    print(f"{args.n} held-out scenarios, paired difference to no cups (log objective, mean +- SE)\n")
    print(f"  {'layout':<20} {'cups':>4} {'area':>5} {'vs no cups':>16} {'meanF':>6} {'>=1N':>5} {'touching':>8}")
    for (name, lay), r in zip(lays.items(), res):
        cups, _ = plan_cups(info, lay)
        F = np.array([x["pulloff_n"] for x in r["scenarios"]])
        d = transform(F, "log") - y0
        se = d.std(ddof=1) / math.sqrt(len(d))
        touch = float(np.mean([x["cups_in_contact"] for x in r["scenarios"]]))
        rows.append(dict(layout=name, params=asdict(lay), n_cups=len(cups), area_mm2=cup_area_mm2(cups),
                         diff=float(d.mean()), se=float(se), mean_f=float(F.mean()),
                         success=float((F >= 1).mean()), touching=touch, scenarios=r["scenarios"]))
        print(f"  {name:<20} {len(cups):>4} {cup_area_mm2(cups):>5.0f} {d.mean():+8.3f} +- {se:.3f} "
              f"{F.mean():>6.2f} {(F >= 1).mean():>5.2f} {touch:>8.2f}")
    rows.append(dict(layout="no cups", mean_f=float(F0.mean()), success=float((F0 >= 1).mean()), scenarios=nocups))
    (out / "results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
