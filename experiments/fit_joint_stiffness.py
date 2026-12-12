"""Joint bending and torsion stiffness from a joint_stiffness.csv (see experiments/templates).

For every (arm, joint, mode, tendon pretension) a line through the origin is
fitted to |torque| against |angle| (loading rows only; --all also uses the
unloading rows). Printed: k in N*mm/rad, the torsion/bending ratio k_t/k_b
per joint, the size-scaling exponent n of the bending stiffness (k ~ size^n;
the simulation uses n = 2) and the simulation settings that follow: bending
stiffness of joint 1 in N*m/rad (build_robot.py --joint-stiffness) and the
torsion ratio (experiment_checks.add_torsion).

Usage:
    python experiments/fit_joint_stiffness.py data.csv [--robot build/robot] [--requirement 10]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
N_PER_GRAM = 9.81e-3


def read(path: str, use_all: bool):
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f), start=2):
            if not any((v or "").strip() for v in r.values()):
                continue
            if (r.get("loading") or "load").strip().lower() != "load" and not use_all:
                continue
            try:
                angle = math.radians(float(r["angle_deg"]))
                tq = (r.get("torque_nmm") or "").strip()
                tq = float(tq) if tq else float(r["mass_g"]) * N_PER_GRAM * float(r["lever_mm"])
                mode = r["mode"].strip().lower()
                key = ((r.get("arm_id") or "").strip(), int(r["joint"]), mode,
                       float(r.get("tendon_pretension_n") or 0))
            except (KeyError, ValueError) as e:
                sys.exit(f"{path}:{i}: {e}; need joint, mode, angle_deg and torque_nmm (or mass_g and lever_mm)")
            if mode not in ("bend", "twist"):
                sys.exit(f"{path}:{i}: mode must be bend or twist")
            out.append((key, abs(tq), abs(angle)))
    return out


def fit_k(pts):
    tq = np.array([p[0] for p in pts])
    th = np.array([p[1] for p in pts])
    k = float((tq * th).sum() / (th * th).sum())
    r2 = 1 - float(((tq - k * th) ** 2).sum() / max((tq ** 2).sum(), 1e-12))
    return k, r2, len(pts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--robot", default=str(ROOT / "build/robot"), help="for the unit scale factor")
    ap.add_argument("--all", action="store_true", help="also fit the unloading rows")
    ap.add_argument("--requirement", type=float, default=None, help="required k_t/k_b from the simulation")
    args = ap.parse_args()

    groups = defaultdict(list)
    for key, tq, th in read(args.csv, args.all):
        groups[key].append((tq, th))
    fits = {k: fit_k(p) for k, p in groups.items() if any(x[1] > 0 for x in p)}
    if not fits:
        sys.exit("no loaded rows with a non-zero angle")

    gamma = 1.0968
    info_p = Path(args.robot) / "robot_info.json"
    if info_p.exists():
        from build_robot import load_info
        gamma = load_info(info_p).scale
    else:
        print(f"note: {info_p} not found, using unit scale factor {gamma}")

    print(f"{'arm':<10} {'joint':>5} {'mode':<6} {'tension N':>9} {'k (N*mm/rad)':>13} {'R^2':>6} {'points':>6}")
    for k in sorted(fits):
        kk, r2, n = fits[k]
        print(f"{k[0]:<10} {k[1]:>5} {k[2]:<6} {k[3]:>9g} {kk:>13.1f} {r2:>6.3f} {n:>6}")

    result = {"fits": [dict(arm=k[0], joint=k[1], mode=k[2], tension_n=k[3], k_nmm_per_rad=v[0], r2=v[1], n=v[2])
                       for k, v in fits.items()], "arms": {}}
    for arm in sorted({k[0] for k in fits}):
        bend = {k[1]: v[0] for k, v in fits.items() if k[0] == arm and k[2] == "bend" and k[3] == 0}
        twist = {(k[1], k[3]): v[0] for k, v in fits.items() if k[0] == arm and k[2] == "twist"}
        ratios = {f"joint {j}, tension {t:g} N": kt / bend[j] for (j, t), kt in sorted(twist.items()) if j in bend}
        print(f"\narm {arm or '-'}:")
        for name, r in ratios.items():
            ok = ""
            if args.requirement:
                ok = "  meets the requirement" if r >= args.requirement else f"  below the required {args.requirement:g}"
            print(f"  k_t/k_b {name}: {r:.2f}{ok}")
        exp = k1 = None
        if len(bend) >= 2:
            js = sorted(bend)
            s = np.array([gamma ** -(j - 1) for j in js])
            exp, logk1 = np.polyfit(np.log(s), np.log([bend[j] for j in js]), 1)
            k1 = math.exp(logk1)
            print(f"  bending stiffness ~ size^{exp:.2f} (simulation: size^2); joint 1 (fit) {k1:.1f} N*mm/rad")
        elif bend:
            j = min(bend)
            k1 = bend[j] * gamma ** (2 * (j - 1))
            print(f"  one joint only: joint 1 extrapolated with size^2: {k1:.1f} N*mm/rad")
        if k1:
            print(f"  simulation: build_robot.py --joint-stiffness {k1 / 1000:.4g}   (N*m/rad; default 5)")
        result["arms"][arm] = dict(ratios=ratios, scaling_exponent=exp, joint1_bend_nmm_per_rad=k1)
    out = Path(args.csv).with_suffix(".fit.json")
    out.write_text(json.dumps(result, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
