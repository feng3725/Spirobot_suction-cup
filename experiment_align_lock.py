"""Compliant wrist that locks once cups touch the plate, with and without retry.
Same plates, layout and errors as experiment_align.py."""
import os, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from build_robot import load_info
from calibration import CupForceModel
from flat_grasp import FlatConfig, plates, run_flat, tilted

XML = "build/align/best.xml"; RETRY = [0, 3, -3, 6, -6]; ERR = [-9, -6, -3, 0, 3, 6, 9]
CFG = {"wrist": dict(wrist_k=0.02), "wrist, lock@1": dict(wrist_k=0.02, lock_after_cups=1),
       "wrist, lock@2": dict(wrist_k=0.02, lock_after_cups=2)}
_M = {}

def one(t):
    if not _M:
        _M.update(m=CupForceModel.load("calibration/active/active_fem.json"), i=load_info("build/robot/robot_info.json"))
    return run_flat(XML, _M["i"], tilted(t["sc"], t["err"]), _M["m"], fc=FlatConfig(**CFG[t["cfg"]]))

if __name__ == "__main__":
    info = load_info("build/robot/robot_info.json"); scen = plates(96, 7, info); n = len(scen)
    tasks = [dict(sc=s, err=e + c, cfg=k) for k in CFG for e in ERR for c in RETRY for s in scen]
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        res = list(ex.map(one, tasks, chunksize=4))
    out, i = {}, 0
    for k in CFG:
        for e in ERR:
            tries = [res[i + j * n: i + (j + 1) * n] for j in range(len(RETRY))]; i += len(RETRY) * n
            single = tries[0]
            pk, mf, att = [], [], []
            for s in range(n):
                tr = [t[s] for t in tries]
                c = next((j for j, r in enumerate(tr) if r["cups_pressed"] >= 3), len(tr) - 1)
                pk.append(tr[c]["picked"]); mf.append(tr[c]["pulloff_n"]); att.append(c + 1)
            out.setdefault(k, {})[e] = dict(single=[float(np.mean([r["picked"] for r in single])),
                                                    float(np.mean([r["pulloff_n"] for r in single]))],
                                            retry=[float(np.mean(pk)), float(np.mean(mf)), float(np.mean(att))])
    Path("build/align/lock.json").write_text(json.dumps(out, indent=1))
    for mode in ("single", "retry"):
        print(f"\n{mode}: picked / mean pull-off (N)" + (" / attempts" if mode == "retry" else ""))
        print("  error  " + "".join(f"{k:>24}" for k in CFG))
        for e in ERR:
            print(f"  {e:+3d}°  " + "".join(f"{' / '.join(f'{v:.2f}' for v in out[k][e][mode]):>24}" for k in CFG))
        print("  mean   " + "".join(f"{np.mean([out[k][e][mode][0] for e in ERR]):>24.2f}" for k in CFG))
