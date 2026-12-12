"""Final test of the recommended designs on fresh scenarios (seed 2027).

Everything that was chosen during development (layouts, wrist, lock and retry
rules, orifice size, counter-tension) was chosen on the validation sets
(plates seed 7, wrapping seed 1001). This script runs the final designs once
on new draws with every realism switch on:
- active cups, FEM calibration v2 (angle factor 1 up to 15 deg, 0 at 20 deg)
- shared vacuum line with 0.15 mm orifices per cup (4 L/min pump, 60 kPa)
- rim-on-plate check, arm gravity with counter-tension on tendon 2
- slip measured relative to the sealed cups
- joints compliant in torsion (1.4x bending stiffness)
- arm friction 0.7 (TPU)
- press held 0.6 s so the largest cups evacuate through the orifice

Parts (each fits in one sandbox command):
  dev_wide    tune the wide arm's counter-tension on the DEV plates (seed 7)
  plates_std  standard arm + layout #40, errors -6..+6 deg
  plates_wide wider arm + layout #41, errors -6, 0, +6 deg
  wrap        wrapping, 256 scenarios, both arms with and without cups
  report      print the summary tables from the saved results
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
import optuna

from build_robot import load_info
from calibration import CupForceModel
from flat_grasp import FlatConfig, plates, run_flat, tilted
from opt_flat import layout_of
from optimize import RANDOM_TEST, evaluate_many, transform
from scenarios import sample
from suckers import add_suckers

OUT = Path("build/final")
SEED = 2027
CAL = "calibration/active/active_fem_v2.json"
STD, WIDE = "build/robot_tors", "build/robot_t30_k15_tors"
NET = dict(mode="shared", orifice_mm=0.15)
RETRY = [0, 3, -3, 6, -6]
TPU_MU = 0.7
_M: dict = {}


def make_calibration() -> None:
    base = CupForceModel.load("calibration/active/active_fem.json")
    replace(base, angle_deg=[0.0, 15.0, 20.0], angle_factor=[1.0, 1.0, 0.0],
            source=("Active vacuum FEM (dp 60 kPa, ideal pump, no leakage): F0 from axisym FEM; angle factor "
                    "from 3D FEM, d = 8 mm: seals with F >= F(0 deg) at 10 and 15 deg (preload 0.53 and 1.0 N), "
                    "no seal at 20 deg (1.0 N); linear 15-20 deg. Flat seal unaffected by preload 0.1-1 N. "
                    "Not measured."),
            report={"warnings": ["FEM only; F above F(0 deg) at 10-15 deg capped at 1.0"]}).save(CAL)


def layouts():
    """std = #40 and wide = #41 (the designs of the 2026-12-10 final test); any
    further entry in layouts/recommended.json (e.g. std_v2) is added, on the
    standard or wider torsion arm according to its name."""
    best = json.loads(Path("build/opt_flat_search/candidates.json").read_text())["old #40 (GP s0)"]
    wide = optuna.load_study(study_name="flat_t30", storage="sqlite:///build/opt_flat_t30/study.db").trials[41].params
    out = {"std": (STD, best), "wide": (WIDE, wide)}
    rec = Path("layouts/recommended.json")
    if rec.exists():
        for k, v in json.loads(rec.read_text()).items():
            if k not in out:
                out[k] = (WIDE if k.startswith("wide") else STD, v["params"])
    return out


def xml_for(arm: str) -> str:
    robot, params = layouts()[arm]
    out = f"{robot}/final_cups_{arm}.xml"
    add_suckers(f"{robot}/robot.xml", load_info(f"{robot}/robot_info.json"), layout_of(params), out)
    return out


def flat_cfg(counter: float, **kw) -> dict:
    return dict(rim_check=True, network=NET, arm_gravity=True, counter_tendon_n=counter, relative=True,
                press_hold_s=0.6, keep_ground=False, **kw)


def _one(t):
    if t["robot"] not in _M:
        _M[t["robot"]] = load_info(t["robot"] + "/robot_info.json")
    if "cal" not in _M:
        _M["cal"] = CupForceModel.load(CAL)
    test = replace(RANDOM_TEST, wrap_ctrl=0.0, arm_friction=TPU_MU, max_force=20.0)
    return run_flat(t["xml"], _M[t["robot"]], tilted(t["sc"], t["err"]), _M["cal"], test=test,
                    fc=FlatConfig(**t["fc"]))


def run_retry(pool, xml, robot, scen, errors, fc, need=(3, 2)):
    """All retry attempts for every plate and error; select by sealed-cup count."""
    tasks = [dict(xml=xml, robot=robot, sc=s, err=e + r, fc=fc) for e in errors for r in RETRY for s in scen]
    res = list(pool.map(_one, tasks, chunksize=4))
    n, i, out = len(scen), 0, {}
    for e in errors:
        tries = [res[i + j * n:i + (j + 1) * n] for j in range(len(RETRY))]
        i += len(RETRY) * n
        out[e] = {"tries": tries}
        for k in need:
            chosen = []
            for s in range(n):
                tr = [t[s] for t in tries]
                c = next((j for j, q in enumerate(tr) if q["cups_sealed"] >= k), len(tr) - 1)
                chosen.append(dict(tr[c], attempts=c + 1))
            out[e][f"need{k}"] = chosen
    return out


def summarize(rows):
    F = np.array([r["pulloff_n"] for r in rows])
    mv = np.array([r["moved_rel_mm"] for r in rows])
    return dict(picked=float(np.mean([r["picked"] for r in rows])), held1=float(np.mean(F >= 1)),
                mean_f=float(F.mean()), attempts=float(np.mean([r.get("attempts", 1) for r in rows])),
                picked_3mm=float(np.mean(mv < 3)), picked_10mm=float(np.mean(mv < 10)))


def part_dev_wide(pool):
    xml = xml_for("wide")
    scen = plates(96, 7, load_info(WIDE + "/robot_info.json"))
    best, rows = None, {}
    for c in (3.0, 4.5, 6.0):
        r = list(pool.map(_one, [dict(xml=xml, robot=WIDE, sc=s, err=0, fc=flat_cfg(c)) for s in scen], chunksize=4))
        s = summarize(r)
        rows[c] = s
        print(f"  wide, counter-tension {c:g} N: picked {s['picked']:.2f}, mean {s['mean_f']:.2f} N")
        if best is None or s["picked"] > rows[best]["picked"]:
            best = c
    print(f"  -> wide arm counter-tension {best:g} N")
    (OUT / "dev_wide.json").write_text(json.dumps(dict(rows=rows, chosen=best), indent=1))


def part_plates(pool, arm, errors, counter, baseline: bool):
    robot = layouts()[arm][0]
    xml = xml_for(arm)
    scen = plates(192, SEED, load_info(robot + "/robot_info.json"))
    res = {"strategy": {}}
    if baseline:
        single = list(pool.map(_one, [dict(xml=xml, robot=robot, sc=s, err=0, fc=flat_cfg(counter))
                                      for s in scen], chunksize=4))
        nocup = list(pool.map(_one, [dict(xml=f"{robot}/robot.xml", robot=robot, sc=s, err=0, fc=flat_cfg(counter))
                                     for s in scen], chunksize=4))
        res.update(rigid_single_0=summarize(single), no_cups_0=summarize(nocup))
    retry = run_retry(pool, xml, robot, scen, errors, flat_cfg(counter, wrist_k=0.02, lock_after_cups=2))
    res["strategy"] = {str(e): {k: summarize(v) for k, v in d.items() if k.startswith("need")}
                       for e, d in retry.items()}
    tag = "_".join(f"{e:+d}" for e in errors)
    (OUT / f"plates_{arm}_{tag}.json").write_text(json.dumps(res, indent=1))
    report_plates(arm, res)


def merged(arm):
    res = {"strategy": {}}
    for p in sorted(OUT.glob(f"plates_{arm}_[+-]*.json")):
        r = json.loads(p.read_text())
        res["strategy"].update(r["strategy"])
        res.update({k: v for k, v in r.items() if k != "strategy"})
    res["strategy"] = dict(sorted(res["strategy"].items(), key=lambda kv: float(kv[0])))
    return res


def report_plates(arm, res):
    print(f"\nplates, {arm} arm, 192 new plates (seed {SEED}); picked / >=1 N / mean pull-off / attempts")
    for k in ("no_cups_0", "rigid_single_0"):
        if k not in res:
            continue
        s = res[k]
        print(f"  {k:<26} {s['picked']:.2f} / {s['held1']:.2f} / {s['mean_f']:.2f} N")
    for need in ("need3", "need2"):
        print(f"  wrist lock@2 + retry while sealed < {need[-1]}:")
        for e, d in res["strategy"].items():
            s = d[need]
            print(f"    {float(e):+3.0f} deg: {s['picked']:.2f} / {s['held1']:.2f} / {s['mean_f']:.2f} N / "
                  f"{s['attempts']:.2f}   (picked if slip < 3 / 10 mm: {s['picked_3mm']:.2f} / {s['picked_10mm']:.2f})")


def wrap_case(name: str):
    """'<layout>_nocups' or '<layout>_cups' -> (robot dir, tendon ctrl, layout key or None)."""
    key, kind = name.rsplit("_", 1)
    if kind not in ("cups", "nocups"):
        raise ValueError(f"wrap case {name!r}: use <layout>_cups or <layout>_nocups")
    wide = key.startswith("wide")
    return (WIDE if wide else STD), (0.9 if wide else 0.6), (None if kind == "nocups" else key)


def part_wrap_cached(pool, cases, dt: float, n: int = 256):
    """Wrapping in the final conditions at timestep dt. Every case is cached in
    build/final/wrap_cache, so the cases can be run over several calls; the
    report covers every cached case at this dt."""
    cdir = OUT / "wrap_cache"
    cdir.mkdir(exist_ok=True)
    path = lambda c: cdir / f"{c}_dt{dt:g}_n{n}.json"  # noqa: E731
    todo = [c for c in cases if not path(c).exists()]
    if todo:
        scen = sample(n, SEED, "test")
        cal = asdict(CupForceModel.load(CAL))
        lay = layouts()
        jobs = []
        for c in todo:
            robot, u, key = wrap_case(c)
            t = replace(RANDOM_TEST, arm_friction=TPU_MU, gravity=9.81, timestep=dt, wrap_ctrl=u)
            jobs.append(dict(number=f"final_wrap_{c}", layout=None if key is None else asdict(layout_of(lay[key][1])),
                             robot_dir=robot, work_dir=str(OUT), test=asdict(t), scenarios=scen,
                             calibration=None if key is None else cal, keep_xml=key is None,
                             objective="log", success_n=1.0))
        for c, r in zip(todo, evaluate_many(pool, jobs)):
            path(c).write_text(json.dumps(r["scenarios"]))
    report_wrap_cached(dt, n)


def report_wrap_cached(dt: float, n: int = 256):
    cdir = OUT / "wrap_cache"
    res = {p.name.split(f"_dt{dt:g}_")[0]: json.loads(p.read_text())
           for p in sorted(cdir.glob(f"*_dt{dt:g}_n{n}.json"))}
    if not res:
        return
    F = {c: np.array([x["pulloff_n"] for x in s]) for c, s in res.items()}
    y = {c: transform(f, "log") for c, f in F.items()}
    se = lambda v: v.std(ddof=1) / math.sqrt(len(v))  # noqa: E731
    order = sorted(res, key=lambda c: (c.startswith("wide"), c.rsplit("_", 1)[0], c.endswith("_cups")))
    print(f"\nwrapping, {n} new scenarios (seed {SEED}), gravity, torsion 1.4x, arm friction {TPU_MU}, "
          f"timestep {dt * 1e3:g} ms")
    print(f"  {'case':<16} {'held':>7} {'>=1N':>5} {'mean F':>7}   paired (log pull-off)")
    out = {}
    for c in order:
        held = sum(x["link_contacts"] > 0 for x in res[c])
        key, kind = c.rsplit("_", 1)
        arm = "wide" if key.startswith("wide") else "std"
        notes = []
        base = f"{arm}_nocups"
        if kind == "cups" and base in y:
            d = y[c] - y[base]
            notes.append(f"vs {base} {d.mean():+.3f} +- {se(d):.3f}")
        if c == "wide_nocups" and "std_nocups" in y:
            d = y[c] - y["std_nocups"]
            notes.append(f"vs std_nocups {d.mean():+.3f} +- {se(d):.3f}")
        if kind == "cups" and key != arm and f"{arm}_cups" in y:
            d = y[c] - y[f"{arm}_cups"]
            notes.append(f"vs {arm}_cups {d.mean():+.3f} +- {se(d):.3f}")
        out[c] = dict(held=held, success=float((F[c] >= 1).mean()), mean_f=float(F[c].mean()), paired=notes)
        print(f"  {c:<16} {held:>3}/{n} {(F[c] >= 1).mean():>5.2f} {F[c].mean():>7.2f}   " + ";  ".join(notes))
    (OUT / f"wrap_dt{dt:g}.json").write_text(json.dumps(out, indent=1))


def part_wrap(pool):
    scen = sample(256, SEED, "test")
    cal = asdict(CupForceModel.load(CAL))
    std = replace(RANDOM_TEST, arm_friction=TPU_MU, gravity=9.81)
    wide = replace(std, wrap_ctrl=0.9)
    lay = {k: asdict(layout_of(v[1])) for k, v in layouts().items()}
    cases = [("standard 30 N, no cups", STD, std, None), ("standard 30 N, cups #40", STD, std, lay["std"]),
             ("wide 45 N, no cups", WIDE, wide, None), ("wide 45 N, cups #41", WIDE, wide, lay["wide"])]
    jobs = [dict(number=f"final_{i}", layout=l, robot_dir=r, work_dir=str(OUT), test=asdict(t), scenarios=scen,
                 calibration=None if l is None else cal, keep_xml=False, objective="log", success_n=1.0)
            for i, (_, r, t, l) in enumerate(cases)]
    res = evaluate_many(pool, jobs)
    y = [transform([x["pulloff_n"] for x in r["scenarios"]], "log") for r in res]
    out = {}
    print(f"\nwrapping, 256 new scenarios (seed {SEED}), gravity, torsion 1.4x, arm friction {TPU_MU}")
    print(f"  {'case':<26} {'held':>7} {'>=1N':>5} {'mean F':>7}   paired vs")
    for i, ((name, *_), r) in enumerate(zip(cases, res)):
        F = np.array([x["pulloff_n"] for x in r["scenarios"]])
        ref = 0 if i < 2 else 2
        d0, d1 = y[i] - y[0], y[i] - y[ref]
        se = lambda v: v.std(ddof=1) / math.sqrt(len(v))  # noqa: E731
        held = sum(x["link_contacts"] > 0 for x in r["scenarios"])
        out[name] = dict(held=held, success=float((F >= 1).mean()), mean_f=float(F.mean()),
                         vs_standard=[float(d0.mean()), float(se(d0)) if i else 0.0],
                         vs_same_arm_no_cups=[float(d1.mean()), float(se(d1)) if i != ref else 0.0])
        extra = ""
        if i:
            extra += f"standard no cups {d0.mean():+.3f} +- {se(d0):.3f}"
        if i % 2:
            extra += f";  same arm no cups {d1.mean():+.3f} +- {se(d1):.3f}"
        print(f"  {name:<26} {held:>3}/256 {(F >= 1).mean():>5.2f} {F.mean():>7.2f}   {extra}")
    (OUT / "wrap.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["dev_wide", "plates_std", "plates_wide", "plates", "wrap", "wrap_cached",
                                     "report"])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--errors", type=int, nargs="+", default=None)
    ap.add_argument("--baseline", action="store_true", help="also run no-cups and rigid single try at 0 deg")
    ap.add_argument("--arm", default="std", help="plates: layout key (std, wide, std_v2, ...)")
    ap.add_argument("--cases", nargs="*", default=[], help="wrap_cached: e.g. std_nocups std_cups std_v2_cups")
    ap.add_argument("--wrap-dt", type=float, default=5e-5, help="wrap_cached: timestep (s)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not Path(CAL).exists():
        make_calibration()
    if args.part == "report":
        for arm in layouts():
            if list(OUT.glob(f"plates_{arm}_[+-]*.json")):
                report_plates(arm, merged(arm))
        for dt in sorted({float(p.name.split("_dt")[1].split("_n")[0])
                          for p in (OUT / "wrap_cache").glob("*.json")} if (OUT / "wrap_cache").exists() else []):
            report_wrap_cached(dt)
        return
    with ProcessPoolExecutor(args.workers) as pool:
        if args.part == "dev_wide":
            part_dev_wide(pool)
        elif args.part == "plates_std":
            part_plates(pool, "std", args.errors or [-6, -3, 0, 3, 6], 3.0, args.baseline)
        elif args.part == "plates_wide":
            c = json.loads((OUT / "dev_wide.json").read_text())["chosen"]
            part_plates(pool, "wide", args.errors or [-6, 0, 6], c, args.baseline)
        elif args.part == "plates":
            c = 3.0 if not args.arm.startswith("wide") else json.loads((OUT / "dev_wide.json").read_text())["chosen"]
            part_plates(pool, args.arm, args.errors or [-6, -3, 0, 3, 6], c, args.baseline)
        elif args.part == "wrap_cached":
            part_wrap_cached(pool, args.cases, args.wrap_dt)
        else:
            part_wrap(pool)


if __name__ == "__main__":
    main()
