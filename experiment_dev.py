"""Development runs on the validation plates (seed 7) before the final test.

A: arm gravity. The arm sags towards the table under its own weight; a
   constant pull on tendon 2 (the side away from the plate) can hold it
   straight. Picked / pull-off measured relative to the sealed cups.
B: the plate strategy with all realism switches (rim check, shared vacuum
   line with 0.15 mm orifices, arm gravity with the counter-tension from A,
   relative metric): compliant wrist that locks when 2 cups have SEALED, plus
   retries (+3, -3, +6, -6 deg) when fewer than 3 cups sealed. Pull directions
   rotate with the plate.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from build_robot import load_info
from calibration import CupForceModel
from flat_grasp import FlatConfig, plates, run_flat, tilted

CAL = "calibration/active/active_fem.json"
BEST = "build/align/best.xml"
NET = dict(mode="shared", orifice_mm=0.15)
RETRY = [0, 3, -3, 6, -6]
_M: dict = {}


def one(t):
    if not _M:
        _M.update(i=load_info("build/robot/robot_info.json"), c=CupForceModel.load(CAL))
    return run_flat(t["xml"], _M["i"], tilted(t["sc"], t["err"]), _M["c"], fc=FlatConfig(**t["fc"]))


def stats(rows):
    F = np.array([r["pulloff_n"] for r in rows])
    return (f"picked {np.mean([r['picked'] for r in rows]):.2f}  >=1N {np.mean(F >= 1):.2f}  mean {F.mean():.2f} N  "
            f"sealed {np.mean([r['cups_sealed'] for r in rows]):.1f}")


def main() -> None:
    info = load_info("build/robot/robot_info.json")
    scen = plates(96, 7, info)
    out = {}
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 4))) as ex:
        print("A: arm gravity and counter-tension on tendon 2 (aligned, rigid, 96 plates)")
        cfgs = {"no gravity": dict(relative=True)}
        for t in (0.0, 3.0, 6.0, 10.0):
            cfgs[f"gravity, counter {t:g} N"] = dict(relative=True, arm_gravity=True, counter_tendon_n=t)
        tasks = [dict(xml=BEST, sc=s, err=0, fc=fc) for fc in cfgs.values() for s in scen]
        res = list(ex.map(one, tasks, chunksize=4))
        best_t, best_p = 0.0, -1.0
        for i, name in enumerate(cfgs):
            rows = res[i * 96:(i + 1) * 96]
            out[name] = rows
            print(f"  {name:<24} {stats(rows)}")
            p = np.mean([r["picked"] for r in rows])
            if name.startswith("gravity") and p > best_p:
                best_p, best_t = p, float(name.split()[2])
        print(f"  -> counter-tension {best_t:g} N used in B")

        full = dict(relative=True, arm_gravity=True, counter_tendon_n=best_t, rim_check=True, network=NET)
        print("B: all switches, 96 plates; picked / mean pull-off (N) / attempts")
        for label, fc in (("rigid, single try", dict(full)),
                          ("wrist lock@2 sealed + retry", dict(full, wrist_k=0.02, lock_after_cups=2))):
            tries_per = RETRY if "retry" in label else [0]
            for err in (-6, 0, 6):
                tasks = [dict(xml=BEST, sc=s, err=err + r, fc=fc) for r in tries_per for s in scen]
                rr = list(ex.map(one, tasks, chunksize=4))
                tries = [rr[j * 96:(j + 1) * 96] for j in range(len(tries_per))]
                pk, mf, at = [], [], []
                for s in range(96):
                    tr = [t[s] for t in tries]
                    c = next((j for j, q in enumerate(tr) if q["cups_sealed"] >= 3), len(tr) - 1)
                    pk.append(tr[c]["picked"]); mf.append(tr[c]["pulloff_n"]); at.append(c + 1)
                out[f"{label} {err:+d}"] = dict(picked=float(np.mean(pk)), mean_f=float(np.mean(mf)),
                                                attempts=float(np.mean(at)))
                print(f"  {label:<28} {err:+d} deg: {np.mean(pk):.2f} / {np.mean(mf):.2f} N / {np.mean(at):.2f}",
                      flush=True)
    out["counter_tendon_n"] = best_t
    Path("build/checks").mkdir(parents=True, exist_ok=True)
    Path("build/checks/dev.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
