"""Plate pick-up vs misalignment between plate and arm (flat_grasp.py protocol)."""
import math, os, sys, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, optuna
from build_robot import load_info
from flat_grasp import plates
from opt_flat import evaluate, layout_of, REFERENCE, stats

CAL = "calibration/active/active_fem.json"
best = optuna.load_study(study_name="flat", storage="sqlite:///build/opt_flat/study.db").trials[40].params
alt = optuna.load_study(study_name="flat_fem", storage="sqlite:///build/opt_flat_fem/study.db").trials[52].params
lays = {"best (distal, lip .039)": layout_of(best), "alt (proximal, lip .097)": layout_of(alt),
        "reference": layout_of(REFERENCE)}
info = load_info("build/robot/robot_info.json")
out = {}
with ProcessPoolExecutor(os.cpu_count()) as pool:
    for err in [-6, -3, 0, 3, 6]:
        r = evaluate(pool, lays, plates(96, 7, info, err), CAL, Path("build/opt_flat_fem/xml"))
        out[err] = {k: stats(v) for k, v in r.items()}
        print(f"tilt error {err:+d} deg: " + " | ".join(
            f"{k}: picked {s['picked']:.2f} mean {s['mean_f']:.2f} N" for k, s in out[err].items()), flush=True)
Path("build/flat_align.json").write_text(json.dumps(out, indent=1))
