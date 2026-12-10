"""Alignment strategies for picking plates under arm-plate misalignment.

Strategies (best layout from the plate optimisation, FEM active cups):
    rigid        no correction (the earlier protocol)
    wrist k      passive compliant wrist: plate/table may rotate about the joint
                 axis with stiffness k (N*m/rad, range +-15 deg)
    retry        rigid, but a vacuum pressure sensor tells how many cups sealed
                 after the press. If fewer than `need` cups sealed, retract and
                 try again rotated by +3, -3, +6, -6 deg (relative to the first
                 attempt), up to 5 attempts; keep the first attempt that seals.
Misalignment error: -9 ... +9 deg about the joint axis.

Usage: python experiment_align.py --n 96
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from build_robot import load_info
from calibration import CupForceModel
from flat_grasp import FlatConfig, plates, run_flat, tilted
from opt_flat import layout_of
from suckers import add_suckers

ROBOT = "build/robot"
CAL = "calibration/active/active_fem.json"
XML = "build/align/best.xml"
RETRY = [0, 3, -3, 6, -6]
_M = {}


def one(t):
    if "m" not in _M:
        _M["m"] = CupForceModel.load(CAL)
        _M["i"] = load_info(ROBOT + "/robot_info.json")
    sc = tilted(t["sc"], t["err"])
    return run_flat(XML, _M["i"], sc, _M["m"], fc=FlatConfig(wrist_k=t["k"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--errors", type=float, nargs="+", default=[-9, -6, -3, 0, 3, 6, 9])
    ap.add_argument("--wrist", type=float, nargs="+", default=[0.02, 0.1, 0.5])
    ap.add_argument("--need", type=int, default=3, help="sealed cups that count as a good attempt")
    args = ap.parse_args()
    Path("build/align").mkdir(parents=True, exist_ok=True)
    info = load_info(ROBOT + "/robot_info.json")
    C = json.loads(Path("build/opt_flat_search/candidates.json").read_text())
    add_suckers(ROBOT + "/robot.xml", info, layout_of(C["old #40 (GP s0)"]), XML)
    scen = plates(args.n, 7, info)

    keys, tasks = [], []
    for err in args.errors:
        for k in [0.0] + args.wrist:
            for i, s in enumerate(scen):
                keys.append(("wrist", k, err, i, 0))
                tasks.append(dict(sc=s, err=err, k=k))
        for c in RETRY[1:]:
            for i, s in enumerate(scen):
                keys.append(("retry", 0.0, err, i, c))
                tasks.append(dict(sc=s, err=err + c, k=0.0))
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        res = dict(zip(keys, ex.map(one, tasks, chunksize=4)))

    table = {}
    for err in args.errors:
        row = {}
        for k in [0.0] + args.wrist:
            rr = [res[("wrist", k, err, i, 0)] for i in range(len(scen))]
            row["rigid" if k == 0 else f"wrist {k:g}"] = rr
        picked, att = [], []
        for i in range(len(scen)):
            tries = [res[("wrist", 0.0, err, i, 0)]] + [res[("retry", 0.0, err, i, c)] for c in RETRY[1:]]
            chosen = next((j for j, r in enumerate(tries) if r["cups_pressed"] >= args.need), len(tries) - 1)
            picked.append(tries[chosen])
            att.append(chosen + 1)
        row["retry"] = picked
        table[err] = (row, float(np.mean(att)))

    names = list(table[args.errors[0]][0])
    print(f"{args.n} plates, best layout; picked share / mean pull-off (N)")
    print(f"  {'error':>6} " + " ".join(f"{n:>14}" for n in names) + "   retry attempts")
    out = {}
    for err, (row, att) in table.items():
        cells = []
        for n in names:
            rr = row[n]
            pk = np.mean([r["picked"] for r in rr])
            mf = np.mean([r["pulloff_n"] for r in rr])
            cells.append(f"{pk:5.2f} / {mf:5.2f}")
            out.setdefault(n, {})[err] = dict(picked=float(pk), mean_f=float(mf))
        print(f"  {err:>+5g}° " + " ".join(f"{c:>14}" for c in cells) + f"   {att:.2f}")
    Path("build/align/results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
