"""How stiff in torsion must the arm be? Wrapping against torsion stiffness.

Every joint gets a second hinge about the arm axis whose stiffness is `ratio`
times the joint's bending stiffness (experiment_checks.add_torsion). For a
thin elastic strip, ratio = 4G/E = 2/(1+nu), about 1.4 for TPU (nu 0.45).
ratio inf = rigid in torsion (the model used before 2026-12-10).

Wrapping in the final conditions: arm friction 0.7 (TPU), gravity on (the
ground is removed), no cups, tendon 30 N (standard arm) or 45 N (wider,
1.5x stiffer arm). 256 held-out scenarios (test pool, seed 1001; the final
test seed 2027 is not used). Every ratio is paired against the same arm rigid
in torsion. "recovered" = the share of the gap between ratio 1.4 and rigid
(mean log pull-off) that a ratio closes.

Timestep: 0.05 ms. With torsion joints, 0.2 ms (the default elsewhere) is not
converged for wrapping (experiment_timestep.py: -0.17 to -0.33 in log
pull-off against 0.025 ms; 0.05 ms is within +-0.04).

Results are cached per ratio in build/torsion/cache, so the sweep can be
run in several calls; each call prints the table of everything cached.

Usage:
    python experiment_torsion.py --arm std --ratios 1.4          # also runs rigid
    python experiment_torsion.py --arm std --ratios 3 10
    python experiment_torsion.py --arm std --ratios 30 100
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

from experiment_checks import add_torsion
from optimize import RANDOM_TEST, evaluate_many, transform
from scenarios import sample

ARMS = {"std": ("build/robot", 0.6), "wide": ("build/robot_t30_k15", 0.9)}
OUT = Path("build/torsion")


def arm_dir(arm: str, ratio: float) -> str:
    src = ARMS[arm][0]
    if math.isinf(ratio):
        return src
    dst = OUT / f"{arm}_r{ratio:g}"
    if not (dst / "robot.xml").exists():
        add_torsion(src, str(dst), ratio)
    return str(dst)


def cache_path(arm: str, ratio: float, dt: float, n: int, seed: int) -> Path:
    lab = "rigid" if math.isinf(ratio) else f"r{ratio:g}"
    return OUT / "cache" / f"{arm}_{lab}_dt{dt:g}_n{n}_s{seed}.json"


def crossing(ratios, frac, level):
    """Smallest ratio at which `frac` reaches `level` (linear in log ratio)."""
    pts = [(math.log10(r), f) for r, f in zip(ratios, frac) if not math.isinf(r)]
    if pts and pts[0][1] >= level:
        return 10 ** pts[0][0]
    for (x0, f0), (x1, f1) in zip(pts, pts[1:]):
        if f0 < level <= f1:
            return 10 ** (x0 + (level - f0) / (f1 - f0) * (x1 - x0))
    return None  # only reached by the rigid arm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=list(ARMS), default="std")
    ap.add_argument("--ratios", type=float, nargs="*", default=[])
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--timestep", type=float, default=5e-5)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    key = dict(arm=args.arm, dt=args.timestep, n=args.n, seed=args.seed)
    todo = [r for r in sorted(set(args.ratios) | {math.inf}) if not cache_path(ratio=r, **key).exists()]
    if todo:
        scen = sample(args.n, args.seed, "test")
        test = replace(RANDOM_TEST, arm_friction=0.7, gravity=9.81, wrap_ctrl=ARMS[args.arm][1],
                       timestep=args.timestep)
        jobs = [dict(number=f"tors_{args.arm}_{i}", layout=None, robot_dir=arm_dir(args.arm, r), work_dir=str(OUT),
                     test=asdict(test), scenarios=scen, calibration=None, keep_xml=True, objective="log",
                     success_n=1.0) for i, r in enumerate(todo)]
        with ProcessPoolExecutor(args.workers) as pool:
            for r, res in zip(todo, evaluate_many(pool, jobs)):
                cache_path(ratio=r, **key).write_text(json.dumps(res["scenarios"]))

    cached = {}
    for p in (OUT / "cache").glob(f"{args.arm}_*_dt{args.timestep:g}_n{args.n}_s{args.seed}.json"):
        lab = p.name.split("_")[1]
        cached[math.inf if lab == "rigid" else float(lab[1:])] = json.loads(p.read_text())
    ratios = sorted(cached)
    F = [np.array([x["pulloff_n"] for x in cached[r]]) for r in ratios]
    y = [transform(f, "log") for f in F]
    i14 = next((i for i, r in enumerate(ratios) if abs(r - 1.4) < 1e-9), 0)
    gap = float((y[-1] - y[i14]).mean())
    frac = [float((yi - y[i14]).mean() / gap) if gap else float("nan") for yi in y]
    se = lambda v: float(v.std(ddof=1) / math.sqrt(len(v)))  # noqa: E731

    print(f"{args.arm} arm, {args.n} held-out wrapping scenarios, no cups, arm friction 0.7, gravity, "
          f"tendon {ARMS[args.arm][1] * 50:g} N, timestep {args.timestep * 1e3:g} ms")
    print(f"  {'k_t/k_b':>8} {'held':>7} {'>=1N':>5} {'mean F':>7} {'x':>6} {'away':>6} {'random':>6} "
          f"{'vs rigid (log)':>17} {'recovered':>9}")
    rows = []
    for r, f, yi, fr in zip(ratios, F, y, frac):
        sc = cached[r]
        by = {c: float(np.mean([x["pulloff_n"] for x in sc if x["direction_class"] == c]))
              for c in ("x", "away", "random")}
        held = sum(x["link_contacts"] > 0 for x in sc)
        d = yi - y[-1]
        rows.append(dict(ratio=None if math.isinf(r) else r, held=held, success=float((f >= 1).mean()),
                         mean_f=float(f.mean()), by=by, vs_rigid=[float(d.mean()), se(d)], recovered=fr,
                         pulloff=f.tolist()))
        lab = "rigid" if math.isinf(r) else f"{r:g}"
        pv = "0" if math.isinf(r) else f"{d.mean():+.3f} +- {se(d):.3f}"
        print(f"  {lab:>8} {held:>3}/{len(sc)} {(f >= 1).mean():>5.2f} {f.mean():>7.2f} {by['x']:>6.2f} "
              f"{by['away']:>6.2f} {by['random']:>6.2f} {pv:>17} {fr:>9.2f}")
    thr = {lv: crossing(ratios, frac, lv) for lv in (0.5, 0.8, 0.9)}
    for lv, r in thr.items():
        print(f"  {int(lv * 100)} % of the gap closed at k_t/k_b = " + ("only when rigid" if r is None else f"{r:.1f}"))
    (OUT / f"{args.arm}_dt{args.timestep:g}.json").write_text(json.dumps(dict(**key, rows=rows, thresholds=thr),
                                                                           indent=1))


if __name__ == "__main__":
    main()
