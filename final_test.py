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

Arms (ARMS): std = thin arm (0.2 x base width), wide = 0.3, t60 / t60d = tool
default 0.6 with cone1 5 deg and cone2 0 / 15 deg, t60k5 = the 0.6 geometry
with the thin arm's joint stiffness and tendon force (control). Layout keys
are std, wide (#41), and every key of layouts/recommended.json; the prefix
of a key selects its arm.

Parts (each fits in one sandbox command):
  dev         tune an arm's counter-tension on the DEV plates (seed 7):
              dev --arm t60 --values 3 6 9 12 [--params JSON]
  plates      final plate test of a layout: plates --arm t60 --errors 0 --baseline
              [--max-force 40]: pull cap (default 20 N as in the 2026-12 runs;
              other caps are saved as plates_<arm>_cap<N>_<errors>.json)
  uncap       rerun only the plates that reached the cap, with a higher one:
              uncap --arm t60 --max-force 40 --to 100
  wrap_cached wrapping at 0.05 ms, cached per case:
              wrap_cached --cases t60_nocups t60_cups t60_passive ...
              [--chunk 64 --budget 1000]: save every 64 scenarios and stop
              before the time budget; call again to resume
              (<layout>_cups, <layout>_nocups, <arm>_passive)
  report      print the summary tables from the saved results
  dev_wide, plates_std, plates_wide, wrap: the 2026-12-10 runs, kept so they
              can be reproduced (wrap uses the unconverged 0.2 ms timestep)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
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
T60, T60D = "build/robot_t60_tors", "build/robot_t60d_tors"
# arm prefix of a layout key -> (torsion-compliant robot dir, wrapping tendon ctrl)
# std: 0.2 thickness, k 5, 50 N gear -> 30 N; wide: 0.3, k 7.5 -> 45 N;
# t60 / t60d: 0.6 (tool default), cone1 5 deg, cone2 0 / 15 deg, k 15, 150 N gear -> 90 N
ARMS = {"std": (STD, 0.6), "wide": (WIDE, 0.9), "t60": (T60, 0.6), "t60d": (T60D, 0.6),
        # 0.6 geometry with the thin arm's joint stiffness (5) and tendon (50 N gear -> 30 N):
        # separates the effect of the geometry from that of the 3x tendon force
        "t60k5": ("build/robot_t60k5_tors", 0.6)}
PASSIVE_CAL = "calibration/fem_lit/fem_full.json"


def arm_of(key: str) -> str:
    return key.split("_")[0]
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
                out[k] = (ARMS[arm_of(k)][0], v["params"])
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
    test = replace(RANDOM_TEST, wrap_ctrl=0.0, arm_friction=TPU_MU, max_force=t.get("max_force", 20.0))
    return run_flat(t["xml"], _M[t["robot"]], tilted(t["sc"], t["err"]), _M["cal"], test=test,
                    fc=FlatConfig(**t["fc"]))


def run_retry(pool, xml, robot, scen, errors, fc, need=(3, 2), max_force=20.0):
    """Retry attempts (rotations RETRY) for every plate and error. For each k in
    `need`, the attempt used is the first with at least k sealed cups (else the
    last one). Attempts are run lazily: rotation j only for plates whose earlier
    attempts all sealed fewer than max(need) cups. Every attempt is an
    independent run, so this gives the same result as running all of them."""
    kmax, n = max(need), len(scen)
    tries = {e: [[] for _ in range(n)] for e in errors}
    todo = {e: list(range(n)) for e in errors}
    for r in RETRY:
        keys = [(e, s) for e in errors for s in todo[e]]
        if not keys:
            break
        res = list(pool.map(_one, [dict(xml=xml, robot=robot, sc=scen[s], err=e + r, fc=fc, max_force=max_force)
                                   for e, s in keys], chunksize=1))
        for (e, s), q in zip(keys, res):
            tries[e][s].append(q)
        todo = {e: [s for s in todo[e] if tries[e][s][-1]["cups_sealed"] < kmax] for e in errors}
    out = {}
    for e in errors:
        out[e] = {}
        for k in need:
            chosen = []
            for tr in tries[e]:
                c = next((j for j, q in enumerate(tr) if q["cups_sealed"] >= k), len(tr) - 1)
                chosen.append(dict(tr[c], attempts=c + 1))
            out[e][f"need{k}"] = chosen
    return out


def plate_rows(rows) -> list:
    """Compact per-plate record of the chosen attempt."""
    return [dict(picked=r["picked"], pulloff_n=r["pulloff_n"], attempts=r.get("attempts", 1),
                 cups_sealed=r["cups_sealed"], moved_rel_mm=r["moved_rel_mm"]) for r in rows]


def summarize(rows):
    F = np.array([r["pulloff_n"] for r in rows])
    mv = np.array([r["moved_rel_mm"] for r in rows])
    return dict(picked=float(np.mean([r["picked"] for r in rows])), held1=float(np.mean(F >= 1)),
                mean_f=float(F.mean()), attempts=float(np.mean([r.get("attempts", 1) for r in rows])),
                picked_3mm=float(np.mean(mv < 3)), picked_10mm=float(np.mean(mv < 10)))


def part_dev_wide(pool):
    part_dev(pool, "wide", (3.0, 4.5, 6.0))


def part_dev(pool, arm: str, values, params: dict | None = None):
    """Counter-tension on tendon 2 for an arm, on the 96 DEV plates (seed 7),
    rigid single try, aligned. Chosen by picked share, ties by mean pull-off.
    Uses the arm's layout from layouts(), or `params` (e.g. before a layout
    exists for that arm). Saves build/final/dev_<arm>.json."""
    robot = ARMS[arm][0]
    if params is None:
        xml = xml_for(arm)
    else:
        xml = f"{robot}/dev_cups.xml"
        add_suckers(f"{robot}/robot.xml", load_info(f"{robot}/robot_info.json"), layout_of(params), xml)
    scen = plates(96, 7, load_info(robot + "/robot_info.json"))
    best, rows = None, {}
    for c in values:
        r = list(pool.map(_one, [dict(xml=xml, robot=robot, sc=s, err=0, fc=flat_cfg(c)) for s in scen], chunksize=4))
        s = summarize(r)
        rows[c] = s
        print(f"  {arm}, counter-tension {c:g} N: picked {s['picked']:.2f}, mean {s['mean_f']:.2f} N", flush=True)
        if best is None or (s["picked"], s["mean_f"]) > (rows[best]["picked"], rows[best]["mean_f"]):
            best = c
    print(f"  -> {arm} arm counter-tension {best:g} N")
    (OUT / f"dev_{arm}.json").write_text(json.dumps(dict(rows=rows, chosen=best, params=params), indent=1))


def counter_for(arm_key: str) -> float:
    p = OUT / f"dev_{arm_of(arm_key)}.json"
    return json.loads(p.read_text())["chosen"] if p.exists() else 3.0


def cap_tag(max_force: float) -> str:
    """File-name tag of a pull cap; the 2026-12 runs (20 N) have none."""
    return "" if max_force == 20.0 else f"cap{max_force:g}_"


def part_plates(pool, arm, errors, counter, baseline: bool, max_force: float = 20.0):
    robot = layouts()[arm][0]
    xml = xml_for(arm)
    scen = plates(192, SEED, load_info(robot + "/robot_info.json"))
    res = {"strategy": {}, "max_force_n": max_force}
    if baseline:
        single = list(pool.map(_one, [dict(xml=xml, robot=robot, sc=s, err=0, fc=flat_cfg(counter),
                                           max_force=max_force) for s in scen], chunksize=1))
        nocup = list(pool.map(_one, [dict(xml=f"{robot}/robot.xml", robot=robot, sc=s, err=0, fc=flat_cfg(counter))
                                     for s in scen], chunksize=4))
        res.update(rigid_single_0=summarize(single), no_cups_0=summarize(nocup))
        res["per_plate_rigid_single_0"] = [r["pulloff_n"] for r in single]
        res["plates_rigid_single_0"] = plate_rows(single)
    retry = run_retry(pool, xml, robot, scen, errors, flat_cfg(counter, wrist_k=0.02, lock_after_cups=2),
                      max_force=max_force)
    res["strategy"] = {str(e): {k: summarize(v) for k, v in d.items() if k.startswith("need")}
                       for e, d in retry.items()}
    res["per_plate_strategy"] = {str(e): {k: [r["pulloff_n"] for r in v] for k, v in d.items() if k.startswith("need")}
                                 for e, d in retry.items()}
    res["plates_strategy"] = {str(e): {k: plate_rows(v) for k, v in d.items() if k.startswith("need")}
                              for e, d in retry.items()}
    res["counter_tendon_n"] = counter
    tag = "_".join(f"{e:+d}" for e in errors)
    (OUT / f"plates_{arm}_{cap_tag(max_force)}{tag}.json").write_text(json.dumps(res, indent=1))
    report_plates(arm, merged(arm, max_force), max_force)


def part_uncap(pool, arm, counter, max_force: float, to: float):
    """Rerun only the plates that reached the pull cap `max_force` (the chosen
    attempt, from the per-plate records of part_plates) with the cap `to`.
    Runs are deterministic, so press, lift and the pull up to the old cap are
    identical; the other plates keep their values. Saves
    plates_<arm>_uncap<to>.json with the corrected per-plate pull-offs."""
    robot = layouts()[arm][0]
    xml = xml_for(arm)
    scen = plates(192, SEED, load_info(robot + "/robot_info.json"))
    res = {"strategy": {}, "rigid": None}
    for p in sorted(OUT.glob(f"plates_{arm}_{cap_tag(max_force)}[+-]*.json")):
        r = json.loads(p.read_text())
        res["rigid"] = r.get("plates_rigid_single_0", res["rigid"])
        res["strategy"].update(r["plates_strategy"])
    jobs = {}
    if res["rigid"] is not None:
        for i, q in enumerate(res["rigid"]):
            if q["pulloff_n"] >= max_force - 1e-6:
                jobs[("rigid", 0, i)] = dict(xml=xml, robot=robot, sc=scen[i], err=0, fc=flat_cfg(counter),
                                             max_force=to)
    for e, d in res["strategy"].items():
        for need, rows in d.items():
            for i, q in enumerate(rows):
                if q["pulloff_n"] >= max_force - 1e-6:
                    rot = RETRY[q["attempts"] - 1]
                    jobs.setdefault((e, rot, i), dict(xml=xml, robot=robot, sc=scen[i], err=float(e) + rot,
                                                      fc=flat_cfg(counter, wrist_k=0.02, lock_after_cups=2),
                                                      max_force=to))
    keys = list(jobs)
    new = dict(zip(keys, pool.map(_one, [jobs[k] for k in keys], chunksize=1)))

    def fix(rows, key):
        out = []
        for i, q in enumerate(rows):
            k = key(i, q)
            if k in new:
                if new[k]["cups_sealed"] != q["cups_sealed"] or new[k]["picked"] != q["picked"]:
                    raise RuntimeError(f"rerun of {k} differs before the pull")
                q = dict(q, pulloff_n=new[k]["pulloff_n"])
            out.append(q)
        return out

    def stat(rows):
        F = np.array([q["pulloff_n"] for q in rows])
        return dict(picked=float(np.mean([q["picked"] for q in rows])), mean_f=float(F.mean()),
                    median_f=float(np.median(F)), p90_f=float(np.quantile(F, 0.9)), max_f=float(F.max()),
                    capped=float(np.mean(F >= to - 1e-6)), rerun=0)

    out = {"max_force_n": to, "from_cap_n": max_force, "strategy": {}}
    if res["rigid"] is not None:
        rows = fix(res["rigid"], lambda i, q: ("rigid", 0, i))
        out["rigid_single_0"] = dict(stat(rows), rerun=sum(k[0] == "rigid" for k in keys))
        out["per_plate_rigid_single_0"] = [q["pulloff_n"] for q in rows]
    for e, d in res["strategy"].items():
        out["strategy"][e] = {}
        for need, rows in d.items():
            fixed = fix(rows, lambda i, q: (e, RETRY[q["attempts"] - 1], i))
            out["strategy"][e][need] = dict(stat(fixed), per_plate=[q["pulloff_n"] for q in fixed])
    (OUT / f"plates_{arm}_uncap{to:g}.json").write_text(json.dumps(out, indent=1))
    print(f"plates, {arm} arm: {len(keys)} runs that reached {max_force:g} N rerun with cap {to:g} N")
    print("  case                 picked  mean    median  p90     max     still capped")
    if "rigid_single_0" in out:
        s = out["rigid_single_0"]
        print(f"  rigid single, 0 deg  {s['picked']:.2f}    {s['mean_f']:5.2f}   {s['median_f']:5.2f}   "
              f"{s['p90_f']:5.2f}   {s['max_f']:5.2f}   {s['capped']:.2f}")
    for e, d in sorted(out["strategy"].items(), key=lambda kv: float(kv[0])):
        for need in sorted(d):
            s = d[need]
            print(f"  {need}, {float(e):+3.0f} deg      {s['picked']:.2f}    {s['mean_f']:5.2f}   {s['median_f']:5.2f}   "
                  f"{s['p90_f']:5.2f}   {s['max_f']:5.2f}   {s['capped']:.2f}")


def merged(arm, max_force: float = 20.0):
    res = {"strategy": {}, "per_plate_strategy": {}}
    for p in sorted(OUT.glob(f"plates_{arm}_{cap_tag(max_force)}[+-]*.json")):
        r = json.loads(p.read_text())
        res["strategy"].update(r["strategy"])
        res["per_plate_strategy"].update(r.get("per_plate_strategy", {}))
        res.update({k: v for k, v in r.items() if k not in ("strategy", "per_plate_strategy", "plates_strategy")})
    res["strategy"] = dict(sorted(res["strategy"].items(), key=lambda kv: float(kv[0])))
    return res


def report_plates(arm, res, max_force: float = 20.0):
    def capped(f):
        return f"   capped {np.mean(np.asarray(f) >= max_force - 1e-6):.2f}" if f else ""
    print(f"\nplates, {arm} arm, 192 new plates (seed {SEED}), pull cap {max_force:g} N; "
          f"picked / >=1 N / mean pull-off / attempts")
    for k in ("no_cups_0", "rigid_single_0"):
        if k not in res:
            continue
        s = res[k]
        cp = capped(res.get("per_plate_rigid_single_0")) if k == "rigid_single_0" else ""
        print(f"  {k:<26} {s['picked']:.2f} / {s['held1']:.2f} / {s['mean_f']:.2f} N{cp}")
    for need in ("need3", "need2"):
        print(f"  wrist lock@2 + retry while sealed < {need[-1]}:")
        for e, d in res["strategy"].items():
            s = d[need]
            cp = capped(res["per_plate_strategy"].get(e, {}).get(need))
            print(f"    {float(e):+3.0f} deg: {s['picked']:.2f} / {s['held1']:.2f} / {s['mean_f']:.2f} N / "
                  f"{s['attempts']:.2f}   (picked if slip < 3 / 10 mm: {s['picked_3mm']:.2f} / "
                  f"{s['picked_10mm']:.2f}){cp}")


def wrap_case(name: str):
    """'<layout>_nocups', '<layout>_cups' or '<arm>_passive' -> (robot dir, tendon ctrl, kind, key).

    <layout> is a key of layouts() (std, wide_v2, t60, ...); its prefix selects
    the arm (ARMS). passive = flush self-similar passive cups (k 0.15, p 1,
    every unit, lip 0.02) with the FEM + literature passive calibration."""
    key, kind = name.rsplit("_", 1)
    if kind not in ("cups", "nocups", "passive"):
        raise ValueError(f"wrap case {name!r}: use <layout>_cups, <layout>_nocups or <arm>_passive")
    robot, u = ARMS[arm_of(key)]
    return robot, u, kind, key


def part_wrap_cached(pool, cases, dt: float, n: int = 256, chunk: int = 0, budget_s: float = 0.0):
    """Wrapping in the final conditions at timestep dt. Every case is cached in
    build/final/wrap_cache, so the cases can be run over several calls; the
    report covers every cached case at this dt.

    chunk > 0: each case runs in chunks of `chunk` scenarios, and every
    finished chunk is saved (<case>_dt.._n.._part<first>.json), so an
    interrupted call resumes. Each scenario is an independent run, so the
    result does not depend on the chunking. budget_s > 0: a chunk is only
    started if it is expected (from the previous chunk) to end within
    budget_s of the start of the call; call again to continue."""
    cdir = OUT / "wrap_cache"
    cdir.mkdir(exist_ok=True)
    path = lambda c: cdir / f"{c}_dt{dt:g}_n{n}.json"  # noqa: E731
    todo = [c for c in cases if not path(c).exists()]
    if todo:
        from optimize import REFERENCE as WRAP_REF, layout_from_params
        scen = sample(n, SEED, "test")
        cal = asdict(CupForceModel.load(CAL))
        pcal = asdict(CupForceModel.load(PASSIVE_CAL))
        lay = layouts()
        size = chunk if chunk > 0 else n
        t_start, last = time.time(), 0.0
        for c in todo:
            robot, u, kind, key = wrap_case(c)
            t = replace(RANDOM_TEST, arm_friction=TPU_MU, gravity=9.81, timestep=dt, wrap_ctrl=u)
            if kind == "cups":
                layout, cc = asdict(layout_of(lay[key][1])), cal
            elif kind == "passive":
                layout, cc = asdict(layout_from_params({**WRAP_REF, "lip_ratio": 0.02}, 30.0)), pcal
            else:
                layout, cc = None, None
            job = dict(layout=layout, robot_dir=robot, work_dir=str(OUT), test=asdict(t), calibration=cc,
                       keep_xml=layout is None, objective="log", success_n=1.0)
            parts = [path(c).with_name(f"{path(c).stem}_part{c0}.json") for c0 in range(0, n, size)]
            for c0, p in zip(range(0, n, size), parts):
                if p.exists():
                    continue
                if budget_s > 0 and time.time() - t_start + last > budget_s:
                    done = sum(q.exists() for q in parts)
                    print(f"  {c}: time budget reached, {done}/{len(parts)} chunks saved; call again to continue")
                    return
                t0 = time.time()
                r = evaluate_many(pool, [dict(job, number=f"final_wrap_{c}_{c0}", scenarios=scen[c0:c0 + size])])
                p.write_text(json.dumps(r[0]["scenarios"]))
                last = time.time() - t0
                print(f"  {c}: scenarios {c0}-{min(c0 + size, n) - 1} done in {last:.0f} s", flush=True)
            path(c).write_text(json.dumps([x for p in parts for x in json.loads(p.read_text())]))
            for p in parts:
                p.unlink()
    report_wrap_cached(dt, n)


# paired comparisons printed for no-cup arms: case -> reference cases
NOCUP_REFS = {"wide_nocups": ["std_nocups"], "t60_nocups": ["std_nocups", "wide_nocups"],
              "t60d_nocups": ["std_nocups", "t60_nocups"], "t60k5_nocups": ["std_nocups", "t60_nocups"]}


def report_wrap_cached(dt: float, n: int = 256):
    cdir = OUT / "wrap_cache"
    res = {p.name.split(f"_dt{dt:g}_")[0]: json.loads(p.read_text())
           for p in sorted(cdir.glob(f"*_dt{dt:g}_n{n}.json"))}
    if not res:
        return
    F = {c: np.array([x["pulloff_n"] for x in s]) for c, s in res.items()}
    y = {c: transform(f, "log") for c, f in F.items()}
    se = lambda v: v.std(ddof=1) / math.sqrt(len(v))  # noqa: E731
    arm_rank = {a: i for i, a in enumerate(ARMS)}
    kind_rank = {"nocups": 0, "cups": 1, "passive": 2}
    order = sorted(res, key=lambda c: (arm_rank.get(arm_of(c), 9), kind_rank[c.rsplit("_", 1)[1]], c))
    print(f"\nwrapping, {n} new scenarios (seed {SEED}), gravity, torsion 1.4x, arm friction {TPU_MU}, "
          f"timestep {dt * 1e3:g} ms")
    print(f"  {'case':<16} {'held':>7} {'>=1N':>5} {'mean F':>7}   paired (log pull-off)")
    out = {}
    for c in order:
        held = sum(x["link_contacts"] > 0 for x in res[c])
        key, kind = c.rsplit("_", 1)
        arm = arm_of(key)
        refs = []
        if kind in ("cups", "passive"):
            refs.append(f"{arm}_nocups")
            if key != arm:
                refs.append(f"{arm}_cups")   # a re-optimised layout against the arm's earlier one
        refs += NOCUP_REFS.get(c, [])
        notes = []
        for ref in refs:
            if ref in y and ref != c:
                d = y[c] - y[ref]
                notes.append(f"vs {ref} {d.mean():+.3f} +- {se(d):.3f}")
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
    ap.add_argument("part", choices=["dev_wide", "dev", "plates_std", "plates_wide", "plates", "uncap", "wrap",
                                     "wrap_cached", "report"])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--errors", type=int, nargs="+", default=None)
    ap.add_argument("--baseline", action="store_true", help="also run no-cups and rigid single try at 0 deg")
    ap.add_argument("--arm", default="std", help="plates / dev: layout key (std, wide_v2, t60, ...) or arm (dev)")
    ap.add_argument("--values", type=float, nargs="+", default=[3.0, 6.0, 9.0, 12.0],
                    help="dev: counter-tensions to try (N)")
    ap.add_argument("--params", default=None, help="dev: JSON layout params to use instead of the arm's layout")
    ap.add_argument("--cases", nargs="*", default=[], help="wrap_cached: e.g. std_nocups std_cups std_v2_cups")
    ap.add_argument("--wrap-dt", type=float, default=5e-5, help="wrap_cached: timestep (s)")
    ap.add_argument("--chunk", type=int, default=0, help="wrap_cached: scenarios per saved chunk (0 = whole case)")
    ap.add_argument("--budget", type=float, default=0.0,
                    help="wrap_cached: stop before a chunk that would end after this many seconds (0 = no limit)")
    ap.add_argument("--max-force", type=float, default=20.0,
                    help="plates: pull cap (N); 20 = the 2026-12 runs, other caps are saved separately")
    ap.add_argument("--to", type=float, default=100.0, help="uncap: new cap for the plates that reached --max-force")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not Path(CAL).exists():
        make_calibration()
    if args.part == "report":
        for arm in layouts():
            caps = sorted({20.0} | {float(p.name.split("_cap")[1].split("_")[0])
                                    for p in OUT.glob(f"plates_{arm}_cap*_[+-]*.json")})
            for cap in caps:
                if list(OUT.glob(f"plates_{arm}_{cap_tag(cap)}[+-]*.json")):
                    report_plates(arm, merged(arm, cap), cap)
        for dt in sorted({float(p.name.split("_dt")[1].split("_n")[0])
                          for p in (OUT / "wrap_cache").glob("*.json")} if (OUT / "wrap_cache").exists() else []):
            report_wrap_cached(dt)
        return
    with ProcessPoolExecutor(args.workers) as pool:
        if args.part == "dev_wide":
            part_dev_wide(pool)
        elif args.part == "dev":
            part_dev(pool, arm_of(args.arm), args.values, json.loads(args.params) if args.params else None)
        elif args.part == "plates_std":
            part_plates(pool, "std", args.errors or [-6, -3, 0, 3, 6], 3.0, args.baseline)
        elif args.part == "plates_wide":
            c = json.loads((OUT / "dev_wide.json").read_text())["chosen"]
            part_plates(pool, "wide", args.errors or [-6, 0, 6], c, args.baseline)
        elif args.part == "plates":
            # counter-tension tuned per arm on the DEV plates (dev_<arm>.json); 3 N if not tuned
            part_plates(pool, args.arm, args.errors or [-6, -3, 0, 3, 6], counter_for(args.arm), args.baseline,
                        args.max_force)
        elif args.part == "uncap":
            part_uncap(pool, args.arm, counter_for(args.arm), args.max_force, args.to)
        elif args.part == "wrap_cached":
            part_wrap_cached(pool, args.cases, args.wrap_dt, chunk=args.chunk, budget_s=args.budget)
        else:
            part_wrap(pool)


if __name__ == "__main__":
    main()
