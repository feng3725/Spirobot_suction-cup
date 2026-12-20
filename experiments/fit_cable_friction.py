"""Cable friction in the guide holes, from the folded-cable bench (stage 0, step 4).

CSV columns (templates/cable_friction.csv):
    specimen_id, liner, cable, bend_deg, passes, phase, t_in_n, t_out_n, rep, temp_c, notes
bend_deg: total bend of the specimen's joints that one pass of the cable runs
through (sum of the joint angles). passes: 2 for the folded cable (in through
hole 1, around the end pulley, back through hole 2). phase: load (the input
end is pulled) or unload (it is slowly released).

Capstan equation: while the cable slides, the tension is higher on the side
it slides towards, ln(T_high / T_low) = mu * passes * bend + c. The intercept
c is the loss of the end pulley and of the straight holes (the bend_deg = 0
rows). Fitted per specimen, liner and phase by least squares.

Output: mu and what it means for the full arm. The simulation reads it as
TestConfig.capstan_mu (pulloff_test.py, capstan.py). Simulated effect on the
0.6 arm (docs/history.md, 2026-12-18): free curl at 90 N 544 -> 501 / 423 deg
and tip/motor tension 0.51 / 0.28 at mu 0.08 / 0.18; wrapping pull-off -0.30 /
-0.78 in log; plates unaffected.

Usage: python experiments/fit_cable_friction.py data/cable_friction.csv
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    args = ap.parse_args()
    groups = defaultdict(list)
    with open(args.csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("t_in_n") or not r.get("t_out_n"):
                continue
            t_in, t_out = float(r["t_in_n"]), float(r["t_out_n"])
            phase = (r.get("phase") or "load").strip()
            if phase == "load" and t_out > t_in or phase == "unload" and t_in > t_out:
                print(f"  warning: {r.get('specimen_id')} {phase} bend {r.get('bend_deg')}: the higher tension is on the "
                      f"wrong side for this phase (check the phase or the gauges)")
            x = float(r.get("passes") or 2) * math.radians(float(r["bend_deg"]))
            groups[(r.get("specimen_id", ""), r.get("liner", ""), phase)].append((x, math.log(max(t_in, t_out) / min(t_in, t_out))))
    if not groups:
        raise SystemExit("no rows with t_in_n and t_out_n")
    print("specimen | liner | phase | n | mu (+- SE) | intercept c (pulley, straight holes) | tip/motor tension of the full "
          "arm at 400 / 500 / 544 deg of curl")
    for (spec, liner, phase), rows in sorted(groups.items()):
        x, y = np.array(rows).T
        if len(set(np.round(x, 9))) < 2:
            print(f"  {spec} | {liner} | {phase} | {len(x)} | need at least two bend angles")
            continue
        A = np.vstack([x, np.ones_like(x)]).T
        (mu, c), res, *_ = np.linalg.lstsq(A, y, rcond=None)
        dof = len(x) - 2
        s2 = float(res[0]) / dof if dof > 0 and len(res) else float("nan")
        se = math.sqrt(s2 * np.linalg.inv(A.T @ A)[0, 0]) if dof > 0 else float("nan")
        full = " / ".join(f"{math.exp(-mu * math.radians(a)):.2f}" for a in (400, 500, 544))
        print(f"  {spec} | {liner} | {phase} | {len(x)} | {mu:.3f} +- {se:.3f} | {c:+.3f} | {full}")
    print("\nsimulation: TestConfig(capstan_mu=<mu>) in pulloff_test.py; for plates the counter-tension cable uses the same")


if __name__ == "__main__":
    main()
