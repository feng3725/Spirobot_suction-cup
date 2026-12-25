"""How stiff in torsion must the arm be? Wrapping against torsion stiffness.

Every joint gets a second hinge about the arm axis whose stiffness is `ratio`
times the joint's bending stiffness (experiment_checks.add_torsion). For a
long thin elastic strip, ratio = 4G/E = 2/(1+nu), about 1.4 for TPU (nu 0.45).
The design tool's joint is a short ligament, not a long strip: a linear FEM of
it (fem/hinge_stiffness.py, 2026-12-24) gives 3.3 for the thin arm and 17.7
for t60 (16.0 for t60d), which is why 17.7 is in the t60 sweep.
ratio inf = rigid in torsion (the model used before 2026-12-10).

Wrapping in the final conditions: arm friction 0.7 (TPU), gravity on (the
ground is removed), no cups, tendon 30 N (thin arm, 0.2), 45 N (wider, 1.5x
stiffer arm) or 90 N (t60: tool-default thickness 0.6, cone1 5 deg, cone2 0,
3x stiffer). 256 held-out scenarios (test pool, seed 1001; the final
test seed 2027 is not used). Every ratio is paired against the same arm rigid
in torsion. "recovered" = the share of the gap between ratio 1.4 and rigid
(mean log pull-off) that a ratio closes.

Timestep: 0.05 ms. With torsion joints, 0.2 ms (the default elsewhere) is not
converged for wrapping (experiment_timestep.py: -0.17 to -0.33 in log
pull-off against 0.025 ms; 0.05 ms is within +-0.04).

Pull cap: the wrapping pull stops at 10 N (RANDOM_TEST.max_force) and
reports 10 N. The arms that are stiff in torsion reach it often (t60 rigid:
29 % of the runs, 67 % of the sideways pulls), which hides most of the
difference between ratio 10 and rigid. Always report the sweep with
--cap 40: it reruns only the runs that reached 10 N, with a 40 N cap (the
runs are deterministic, so everything up to 10 N is identical), and saves
<cache>_cap40.json per ratio. With 40 N, 1-4 % of the runs still reach the
cap; counting them as 100 N changes the comparisons by at most 0.03 in log.

Results are cached per ratio in build/torsion/cache, so the sweep can be
run in several calls; each call prints the table of everything cached.

Usage:
    python experiment_torsion.py --arm std --ratios 1.4          # also runs rigid
    python experiment_torsion.py --arm std --ratios 3 10
    python experiment_torsion.py --arm std --ratios 30 100
    python experiment_torsion.py --arm t60 --ratios 1.4          # likewise 3, 10, 30, 100 (one per call)
    python experiment_torsion.py --arm t60 --cap 40 --chunk 16 --budget 1150   # repeat until the table prints
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from experiment_checks import add_torsion
from optimize import RANDOM_TEST, evaluate_many, transform
from scenarios import sample

# arm -> (robot dir rigid in torsion, tendon ctrl while wrapping)
ARMS = {"std": ("build/robot", 0.6), "wide": ("build/robot_t30_k15", 0.9), "t60": ("build/robot_t60", 0.6)}
OUT = Path("build/torsion")


def tendon_n(arm: str) -> float:
    """Wrapping tendon force (N) = ctrl x |gear| of the arm's tendon actuator."""
    gear = ET.parse(Path(ARMS[arm][0]) / "robot.xml").getroot().find("actuator")[0].get("gear")
    return ARMS[arm][1] * abs(float(gear.split()[0]))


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


def run_ratio(pool, arm: str, ratio: float, scen: list, test, key: dict, chunk: int) -> None:
    """Run one ratio in chunks of `chunk` scenarios. Every finished chunk is
    saved, so an interrupted call resumes where it stopped. Each scenario is an
    independent run, so the result does not depend on the chunking."""
    final = cache_path(ratio=ratio, **key)
    lab = "rigid" if math.isinf(ratio) else f"{ratio:g}"
    parts = []
    for c0 in range(0, len(scen), chunk):
        p = final.with_name(f"{final.stem}_part{c0}.json")
        if not p.exists():
            t0 = time.time()
            job = dict(number=f"tors_{arm}_{c0}", layout=None, robot_dir=arm_dir(arm, ratio), work_dir=str(OUT),
                       test=asdict(test), scenarios=scen[c0:c0 + chunk], calibration=None, keep_xml=True,
                       objective="log", success_n=1.0)
            p.write_text(json.dumps(evaluate_many(pool, [job])[0]["scenarios"]))
            print(f"  ratio {lab}: scenarios {c0}-{min(c0 + chunk, len(scen)) - 1} done in {time.time() - t0:.0f} s",
                  flush=True)
        parts.append(p)
    final.write_text(json.dumps([x for p in parts for x in json.loads(p.read_text())]))
    for p in parts:
        p.unlink()


CAP = RANDOM_TEST.max_force     # 10 N: the wrapping pull stops here and reports the cap


def cap_file(p: Path, cap: float) -> Path:
    return p if cap == CAP else p.with_name(f"{p.stem}_cap{cap:g}.json")


def uncap_store(arm: str, key: dict, to: float) -> Path:
    """Finished reruns of run_uncap: {"<ratio label>/<scenario index>": result row}."""
    return OUT / "cache" / f"uncap_{arm}_dt{key['dt']:g}_n{key['n']}_s{key['seed']}_cap{to:g}.json"


def run_uncap(pool, arm: str, key: dict, test, chunk: int, budget_s: float) -> bool:
    """Rerun every cached run of this arm that reached the 10 N pull cap, with
    the cap test.max_force. Runs are deterministic, so wrap, release and the
    pull up to 10 N are identical; the other runs keep their values. The reruns
    of all ratios are pooled and done in chunks of `chunk`, saved after each
    chunk (uncap_store); a chunk is only started if it is expected to end within
    budget_s of the start of the call. When all are done, <cache>_cap<N>.json
    is written per ratio. Returns False if the budget stopped it."""
    to = test.max_force
    src = {}
    for p in sorted((OUT / "cache").glob(f"{arm}_*_dt{key['dt']:g}_n{key['n']}_s{key['seed']}.json")):
        lab = p.name.split("_")[1]
        src[lab] = (p, math.inf if lab == "rigid" else float(lab[1:]), json.loads(p.read_text()))
    if all(cap_file(p, to).exists() for p, _, _ in src.values()):
        return True
    todo = [(lab, i) for lab, (_, _, rows) in src.items() for i, x in enumerate(rows) if x["pulloff_n"] >= CAP - 1e-3]
    store = uncap_store(arm, key, to)
    done = json.loads(store.read_text()) if store.exists() else {}
    rest = [(lab, i) for lab, i in todo if f"{lab}/{i}" not in done]
    scen = sample(key["n"], key["seed"], "test")
    t_start, last = time.time(), 0.0
    for k in range(0, len(rest), chunk):
        if budget_s > 0 and time.time() - t_start + last > budget_s:
            print(f"  time budget reached: {len(todo) - len(rest) + k} of {len(todo)} capped runs done; "
                  f"call again to continue", flush=True)
            return False
        t0 = time.time()
        sub = rest[k:k + chunk]
        labs = list(dict.fromkeys(lab for lab, _ in sub))
        jobs = [dict(number=f"uncap_{arm}_{lab}_{k}", layout=None, robot_dir=arm_dir(arm, src[lab][1]),
                     work_dir=str(OUT), test=asdict(test), scenarios=[scen[i] for l2, i in sub if l2 == lab],
                     calibration=None, keep_xml=True, objective="log", success_n=1.0) for lab in labs]
        for lab, r in zip(labs, evaluate_many(pool, jobs)):
            for i, x in zip([i for l2, i in sub if l2 == lab], r["scenarios"]):
                done[f"{lab}/{i}"] = x
        store.write_text(json.dumps(done))
        last = time.time() - t0
        print(f"  {arm}: {len(todo) - len(rest) + k + len(sub)} of {len(todo)} capped runs rerun with a "
              f"{to:g} N cap ({last:.0f} s for {len(sub)})", flush=True)
    new = {lab: list(rows) for lab, (_, _, rows) in src.items()}
    for lab, i in todo:
        x, old = done[f"{lab}/{i}"], src[lab][2][i]
        if x["id"] != old["id"] or x["pulloff_n"] < CAP - 2e-3:
            raise RuntimeError(f"rerun of {lab} scenario {i} differs from the cached run below the 10 N cap")
        new[lab][i] = x
    for lab, (p, _, _) in src.items():
        cap_file(p, to).write_text(json.dumps(new[lab]))
    store.unlink()
    return True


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
    ap.add_argument("--chunk", type=int, default=64, help="scenarios (or reruns) per saved chunk (resumable)")
    ap.add_argument("--cap", type=float, default=CAP,
                    help="pull cap (N); default 10 = the cached runs. A higher cap reruns the runs that reached 10 N")
    ap.add_argument("--budget", type=float, default=0.0,
                    help="--cap: only start a chunk that is expected to end within this many seconds (0 = no limit)")
    args = ap.parse_args()
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    key = dict(arm=args.arm, dt=args.timestep, n=args.n, seed=args.seed)
    todo = [r for r in sorted(set(args.ratios) | {math.inf}) if not cache_path(ratio=r, **key).exists()]
    test = replace(RANDOM_TEST, arm_friction=0.7, gravity=9.81, wrap_ctrl=ARMS[args.arm][1], timestep=args.timestep)
    if todo:
        scen = sample(args.n, args.seed, "test")
        with ProcessPoolExecutor(args.workers) as pool:
            for r in todo:
                run_ratio(pool, args.arm, r, scen, test, key, args.chunk)
    if args.cap != CAP:
        with ProcessPoolExecutor(args.workers) as pool:
            if not run_uncap(pool, args.arm, key, replace(test, max_force=args.cap), args.chunk, args.budget):
                return

    cached = {}
    for p in (OUT / "cache").glob(f"{args.arm}_*_dt{args.timestep:g}_n{args.n}_s{args.seed}.json"):
        lab = p.name.split("_")[1]
        cached[math.inf if lab == "rigid" else float(lab[1:])] = json.loads(cap_file(p, args.cap).read_text())
    ratios = sorted(cached)
    F = [np.array([x["pulloff_n"] for x in cached[r]]) for r in ratios]
    y = [transform(f, "log") for f in F]
    i14 = next((i for i, r in enumerate(ratios) if abs(r - 1.4) < 1e-9), 0)
    gap = float((y[-1] - y[i14]).mean())
    frac = [float((yi - y[i14]).mean() / gap) if gap else float("nan") for yi in y]
    se = lambda v: float(v.std(ddof=1) / math.sqrt(len(v)))  # noqa: E731

    print(f"{args.arm} arm, {args.n} held-out wrapping scenarios, no cups, arm friction 0.7, gravity, "
          f"tendon {tendon_n(args.arm):g} N, timestep {args.timestep * 1e3:g} ms, pull cap {args.cap:g} N")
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
              f"{by['away']:>6.2f} {by['random']:>6.2f} {pv:>17} {fr:>9.2f}   at cap {np.mean(f >= args.cap - 1e-3):.2f}")
    thr = {lv: crossing(ratios, frac, lv) for lv in (0.5, 0.8, 0.9)}
    for lv, r in thr.items():
        print(f"  {int(lv * 100)} % of the gap closed at k_t/k_b = " + ("only when rigid" if r is None else f"{r:.1f}"))
    tag = "" if args.cap == CAP else f"_cap{args.cap:g}"
    (OUT / f"{args.arm}_dt{args.timestep:g}{tag}.json").write_text(
        json.dumps(dict(**key, cap=args.cap, rows=rows, thresholds=thr), indent=1))


if __name__ == "__main__":
    main()
