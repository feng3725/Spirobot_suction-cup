"""Robustness checks requested in the review of 2026-12-18.

The review asked how far the plate results fall when the simplifications of
the model meet real parts: the seal window of real surfaces, shear peeling
the lip, a real sensor that counts sealed cups from one flow meter or
pressure gauge, the time a cup needs to evacuate through its orifice,
orifice tolerance and clogging, a wrist lock with delay and free play, cable
friction in the holes, the tool's real thickness taper, and the plate
timestep. Every check is one variant of the final plate conditions
(final_test.flat_cfg, wrist that locks at 2 sealed cups, retries at
+3/-3/+6/-6 deg while fewer than 2 have sealed).

Plates: the DEVELOPMENT plates (seed 7, first --n plates) at a fixed
misalignment of -6, 0 and +6 deg. Nothing here is chosen on the final-test
plates (seed 2027). The pull stops at 20 N (pick rates do not depend on it).
Results are cached per (arm, variant) in build/review, so the suite can be
run over several calls; --budget stops before a variant that would not fit.

The base variant also runs the retry rule "fewer than 3 sealed" (need3), for
choosing the retry threshold on development data (rule fixed in advance:
the higher mean pick rate over -6/0/+6 deg; ties, within 0.01, by the mean
log pull-off).

Wrapping part: capstan friction and the tool taper on the 256 development
wrapping scenarios (seed 1001, 0.05 ms, 40 N cap), paired against the cached
torsion-sweep run of the same arm (build/torsion/cache, k_t/k_b 1.4).

Usage:
    python experiment_review.py plates --arm t60 --variants base ang10 ... [--budget 1200]
    python experiment_review.py wrap --cases capstan008 capstan018 taper [--budget 1200]
    python experiment_review.py report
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

import final_test as ft
from build_robot import load_info
from calibration import CupForceModel
from flat_grasp import FlatConfig, plates, run_flat, tilted
from opt_flat import layout_of
from optimize import RANDOM_TEST, evaluate_many, transform
from scenarios import sample
from suckers import add_suckers

OUT = Path("build/review")
ERRORS = (-6, 0, 6)
CAP_N = 20.0
DEV_SEED = 7

# arm -> (layout key in layouts/recommended.json, robot dir); t60tt = the
# t60 layout on the arm with the tool's thickness taper
ARMS = {"t60": ("t60", ft.T60), "t60d_v2": ("t60d_v2", ft.T60D), "t60tt": ("t60", "build/robot_t60tt_tors")}

DYN = dict(vac_dynamics=True)
STACK = dict(vac_dynamics=True, sensor="flow", sensor_noise=0.05, lock_delay_s=0.1, lock_backlash_deg=1.0,
             lock_k=5.0, seal_slip_mm=1.0, orifice_tol_mm=0.02, lip_frac_range=(0.0, 0.05))
# name -> dict(fc: FlatConfig overrides, test: TestConfig overrides, cal: calibration change, label)
VARIANTS = {
    "base": dict(label="final conditions (reference)"),
    "ang15": dict(cal=dict(angle=(10.0, 15.0)), label="seal window: full force to 10 deg, none at 15 deg"),
    "ang10": dict(cal=dict(angle=(5.0, 10.0)), label="seal window: full force to 5 deg, none at 10 deg"),
    "ang6": dict(cal=dict(angle=(3.0, 6.0)), label="seal window: full force to 3 deg, none at 6 deg"),
    "force_third": dict(cal=dict(scale=1 / 3), label="cup force 1/3 of the FEM"),
    "slip2": dict(fc=dict(seal_slip_mm=2.0), label="seal lost once the lip has slid 2 mm"),
    "slip1": dict(fc=dict(seal_slip_mm=1.0), label="seal lost once the lip has slid 1 mm"),
    "slip03": dict(fc=dict(seal_slip_mm=0.3), label="seal lost once the lip has slid 0.3 mm"),
    "dyn": dict(fc=DYN, label="gas dynamics: cups evacuate through their orifices"),
    "flow": dict(fc=dict(DYN, sensor="flow", sensor_noise=0.03), label="count from the flow meter, noise 0.03 L/min"),
    "flow_noisy": dict(fc=dict(DYN, sensor="flow", sensor_noise=0.1), label="count from the flow meter, noise 0.1 L/min"),
    "pressure": dict(fc=dict(DYN, sensor="pressure", sensor_noise=0.5), label="count from the manifold vacuum, noise 0.5 kPa"),
    "lock": dict(fc=dict(lock_delay_s=0.1, lock_backlash_deg=2.0, lock_k=5.0),
                 label="lock 0.1 s late, 2 deg free play, 5 N*m/rad"),
    "dead2": dict(fc=dict(DYN, dead_cups=2), label="2 clogged orifices"),
    "tol": dict(fc=dict(DYN, orifice_tol_mm=0.02, lip_frac_range=(0.0, 0.05)),
                label="orifice diameter +-0.02 mm, lip leak 0-5 %"),
    "valve": dict(fc=dict(DYN, valve=True), label="self-sealing valves (open on contact) instead of orifices"),
    "press03": dict(fc=dict(DYN, press_hold_s=0.3), label="press held 0.3 s, 0.15 mm orifices"),
    "press03_27g": dict(fc=dict(DYN, press_hold_s=0.3), net=dict(orifice_mm=0.21),
                        label="press held 0.3 s, 0.21 mm orifices (27G)"),
    "press03_valve": dict(fc=dict(DYN, press_hold_s=0.3, valve=True), label="press held 0.3 s, valves"),
    "stack": dict(fc=STACK, label="all together: gas dynamics, flow count 0.05 L/min noise, lock 0.1 s / 1 deg / "
                                  "5 N*m/rad, seal lost after 1 mm lip slip, orifice +-0.02 mm, lip leak 0-5 %"),
    "stack_noslip": dict(fc=dict(STACK, seal_slip_mm=0.0), label="all together except the lip-slip seal loss"),
    "capstan018": dict(test=dict(capstan_mu=0.18, capstan_every=5), label="cable friction mu 0.18 (counter-tension)"),
    "dt005": dict(test=dict(timestep=5e-5), label="timestep 0.05 ms instead of 0.2 ms"),
}
# the same variants with both retry rules ("fewer than 3" is the rule chosen for
# t60 on the development plates, see report)
for _k in ("stack", "ang6", "force_third"):
    VARIANTS[_k + "_r3"] = dict(VARIANTS[_k], rules=(3, 2), label=VARIANTS[_k]["label"] + "; both retry rules")


def calibration(change: dict | None) -> CupForceModel:
    cal = CupForceModel.load(ft.CAL)
    if not change:
        return cal
    if "angle" in change:
        full, zero = change["angle"]
        cal = replace(cal, angle_deg=[0.0, full, zero], angle_factor=[1.0, 1.0, 0.0])
    if "scale" in change:
        cal = replace(cal, a=cal.a * change["scale"])
    return cal


_W: dict = {}


def _task(t: dict) -> dict:
    key = json.dumps(t["cal"], sort_keys=True)
    if key not in _W:
        _W[key] = calibration(t["cal"])
    if t["robot"] not in _W:
        _W[t["robot"]] = load_info(t["robot"] + "/robot_info.json")
    test = replace(RANDOM_TEST, wrap_ctrl=0.0, arm_friction=ft.TPU_MU, max_force=CAP_N, **t["test"])
    return run_flat(t["xml"], _W[t["robot"]], tilted(t["sc"], t["err"]), _W[key], test=test,
                    fc=FlatConfig(**t["fc"]))


def variant_setup(arm: str, name: str):
    key, robot = ARMS[arm]
    v = VARIANTS[name]
    counter = ft.counter_for(key)
    net = dict(ft.NET, **v.get("net", {}))
    fc = dict(ft.flat_cfg(counter, wrist_k=0.02, lock_after_cups=2), network=net)
    fc.update(v.get("fc", {}))
    xml = f"{robot}/review_{key}.xml"
    if not Path(xml).exists():
        add_suckers(f"{robot}/robot.xml", load_info(f"{robot}/robot_info.json"), layout_of(ft.layouts()[key][1]), xml)
    return robot, xml, fc, v.get("test", {}), v.get("cal")


def run_variant(pool, arm: str, name: str, n: int) -> dict:
    robot, xml, fc, test, cal = variant_setup(arm, name)
    scen = plates(n, DEV_SEED, load_info(robot + "/robot_info.json"))
    need = VARIANTS[name].get("rules", (3, 2) if name == "base" else (2,))
    kmax = max(need)
    tries = {e: [[] for _ in scen] for e in ERRORS}
    todo = {e: list(range(len(scen))) for e in ERRORS}
    for r in ft.RETRY:
        keys = [(e, s) for e in ERRORS for s in todo[e]]
        if not keys:
            break
        res = list(pool.map(_task, [dict(xml=xml, robot=robot, sc=scen[s], err=e + r, fc=fc, test=test, cal=cal)
                                    for e, s in keys], chunksize=1))
        for (e, s), q in zip(keys, res):
            tries[e][s].append(q)
        todo = {e: [s for s in todo[e] if tries[e][s][-1]["cups_sealed"] < kmax] for e in ERRORS}
    out = {}
    for e in ERRORS:
        out[str(e)] = {}
        for k in need:
            rows = []
            for tr in tries[e]:
                c = next((j for j, q in enumerate(tr) if q["cups_sealed"] >= k), len(tr) - 1)
                q = tr[c]
                rows.append(dict(picked=q["picked"], pulloff_n=q["pulloff_n"], attempts=c + 1,
                                 sealed=q["cups_sealed"], sealed_true=q.get("cups_sealed_true"),
                                 moved_rel_mm=q["moved_rel_mm"], peeled=q.get("cups_peeled", 0),
                                 lock_s=q.get("wrist_locked_s")))
            out[str(e)][f"need{k}"] = rows
    return out


def summary(rows) -> dict:
    F = np.array([r["pulloff_n"] for r in rows])
    return dict(picked=float(np.mean([r["picked"] for r in rows])), mean_f=float(F.mean()),
                log=float(np.mean(np.log(F + 0.1))), attempts=float(np.mean([r["attempts"] for r in rows])))


def part_plates(pool, arm: str, names, n: int, budget: float):
    OUT.mkdir(parents=True, exist_ok=True)
    t_start, last = time.time(), 0.0
    for name in names:
        path = OUT / f"plates_{arm}_{name}_n{n}.json"
        if path.exists():
            continue
        if budget > 0 and time.time() - t_start + 1.1 * last > budget:
            print(f"  time budget reached before {name}; call again to continue", flush=True)
            return
        t0 = time.time()
        res = run_variant(pool, arm, name, n)
        last = time.time() - t0
        path.write_text(json.dumps(dict(arm=arm, variant=name, label=VARIANTS[name]["label"], n=n,
                                        seconds=round(last), res=res)))
        s = {e: summary(res[str(e)]["need2"]) for e in ERRORS}
        print(f"  {arm} {name:<14} picked " + " / ".join(f"{s[e]['picked']:.2f}" for e in ERRORS) +
              "  mean " + " / ".join(f"{s[e]['mean_f']:.1f}" for e in ERRORS) + f" N  ({last:.0f} s)", flush=True)


def report_plates():
    files = sorted(OUT.glob("plates_*_n*.json"))
    if not files:
        return
    data = {}
    for p in files:
        d = json.loads(p.read_text())
        data[(d["arm"], d["variant"], d["n"])] = d
    print("\nplates, development plates (seed 7), wrist lock at 2 + retry while fewer than 2 sealed, 20 N cap")
    print("  picked at -6 / 0 / +6 deg; mean pull-off; paired vs base (log pull-off, all three errors pooled)")
    for (arm, name, n), d in sorted(data.items(), key=lambda kv: (kv[0][0], list(VARIANTS).index(kv[0][1]))):
        s = {e: summary(d["res"][str(e)]["need2"]) for e in ERRORS}
        line = (f"  {arm:<8} {name:<14} " + " / ".join(f"{s[e]['picked']:.2f}" for e in ERRORS) +
                f"   {np.mean([s[e]['mean_f'] for e in ERRORS]):5.2f} N")
        b = data.get((arm, "base", n))
        if b is not None and name != "base":
            y = np.concatenate([np.log(np.array([r["pulloff_n"] for r in d["res"][str(e)]["need2"]]) + 0.1)
                                - np.log(np.array([r["pulloff_n"] for r in b["res"][str(e)]["need2"]]) + 0.1)
                                for e in ERRORS])
            dp = np.mean([s[e]["picked"] for e in ERRORS]) - np.mean([summary(b["res"][str(e)]["need2"])["picked"]
                                                                      for e in ERRORS])
            line += f"   picked {dp:+.2f}, log {y.mean():+.3f} +- {y.std(ddof=1) / math.sqrt(len(y)):.3f}"
        print(line + f"   [{d['label']}]")
        if b is not None and name != "base" and "need3" in d["res"]["0"]:
            s3 = {e: summary(d["res"][str(e)]["need3"]) for e in ERRORS}
            y3 = np.concatenate([np.log(np.array([r["pulloff_n"] for r in d["res"][str(e)]["need3"]]) + 0.1)
                                 - np.log(np.array([r["pulloff_n"] for r in b["res"][str(e)]["need3"]]) + 0.1)
                                 for e in ERRORS])
            dp3 = np.mean([s3[e]["picked"] for e in ERRORS]) - np.mean([summary(b["res"][str(e)]["need3"])["picked"]
                                                                        for e in ERRORS])
            print(f"      retry while sealed < 3: picked " + " / ".join(f"{s3[e]['picked']:.2f}" for e in ERRORS)
                  + f"   {np.mean([s3[e]['mean_f'] for e in ERRORS]):5.2f} N   picked {dp3:+.2f}, log {y3.mean():+.3f} +- "
                  f"{y3.std(ddof=1) / math.sqrt(len(y3)):.3f} vs base with the same rule")
        if name == "base":
            for k in ("need3", "need2"):
                sk = {e: summary(d["res"][str(e)][k]) for e in ERRORS}
                print(f"      retry while sealed < {k[-1]}: picked " + " / ".join(f"{sk[e]['picked']:.2f}" for e in ERRORS)
                      + f", mean {np.mean([sk[e]['picked'] for e in ERRORS]):.3f}; mean log "
                      f"{np.mean([sk[e]['log'] for e in ERRORS]):.3f}; attempts "
                      + " / ".join(f"{sk[e]['attempts']:.2f}" for e in ERRORS))


# ---------------------------------------------------------------- wrapping
WRAP = {"capstan008": dict(robot=ft.T60, test=dict(capstan_mu=0.08), ref="t60_r1.4", n=128,
                           label="cable friction mu 0.08"),
        "capstan018": dict(robot=ft.T60, test=dict(capstan_mu=0.18), ref="t60_r1.4", n=128,
                           label="cable friction mu 0.18"),
        "taper": dict(robot="build/robot_t60tt_tors", test={}, ref="t60_r1.4", n=256,
                      label="the design tool's thickness taper (distal units up to 70 % wider and stiffer)")}
WRAP_N, WRAP_SEED, WRAP_DT, WRAP_CAP = 256, 1001, 5e-5, 40.0


def part_wrap(pool, cases, chunk: int, budget: float):
    OUT.mkdir(parents=True, exist_ok=True)
    scen = sample(WRAP_N, WRAP_SEED, "test")
    t_start, last = time.time(), 0.0
    for c in cases:
        final = OUT / f"wrap_{c}.json"
        if final.exists():
            continue
        w = WRAP[c]
        t = replace(RANDOM_TEST, arm_friction=ft.TPU_MU, gravity=9.81, wrap_ctrl=0.6, timestep=WRAP_DT,
                    max_force=WRAP_CAP, **w["test"])
        n = w["n"]
        parts = [OUT / f"wrap_{c}_part{k}.json" for k in range(0, n, chunk)]
        for k, p in zip(range(0, n, chunk), parts):
            if p.exists():
                continue
            if budget > 0 and time.time() - t_start + 1.1 * last > budget:
                print(f"  {c}: time budget reached, {sum(q.exists() for q in parts)}/{len(parts)} chunks; call again")
                return
            t0 = time.time()
            r = evaluate_many(pool, [dict(number=f"review_{c}_{k}", layout=None, robot_dir=w["robot"], work_dir=str(OUT),
                                          test=asdict(t), scenarios=scen[k:min(k + chunk, n)], calibration=None, keep_xml=True,
                                          objective="log", success_n=1.0)])[0]["scenarios"]
            p.write_text(json.dumps(r))
            last = time.time() - t0
            print(f"  {c}: scenarios {k}-{k + len(r) - 1} done in {last:.0f} s", flush=True)
        final.write_text(json.dumps([x for p in parts for x in json.loads(p.read_text())]))
        for p in parts:
            p.unlink()


def report_wrap():
    rows = [(c, OUT / f"wrap_{c}.json") for c in WRAP if (OUT / f"wrap_{c}.json").exists()]
    if not rows:
        return
    print(f"\nwrapping, development scenarios (seed {WRAP_SEED}), no cups, 0.05 ms, 40 N cap; paired vs the "
          f"cached run of the same arm without the change")
    for c, p in rows:
        w = WRAP[c]
        r = json.loads(p.read_text())
        ref = json.loads((Path("build/torsion/cache") / f"{w['ref']}_dt5e-05_n256_s1001_cap40.json").read_text())[:len(r)]
        assert [x["id"] for x in r] == [x["id"] for x in ref]
        F, F0 = np.array([x["pulloff_n"] for x in r]), np.array([x["pulloff_n"] for x in ref])
        d = transform(F, "log") - transform(F0, "log")
        held, held0 = sum(x["link_contacts"] > 0 for x in r), sum(x["link_contacts"] > 0 for x in ref)
        cls = np.array([x["direction_class"] for x in r])
        tip = [x.get("capstan_tip_ratio") for x in r if x.get("capstan_tip_ratio") is not None]
        tip_txt = f", tip/base cable tension median {np.median(tip):.2f}" if tip else ""
        print(f"  {c:<11} n {len(r)}, held {held}/{held0}, mean {F.mean():.2f} N (ref {F0.mean():.2f} N), sideways "
              f"{F[cls == 'x'].mean():.2f} / {F0[cls == 'x'].mean():.2f} N, vs ref {d.mean():+.3f} +- "
              f"{d.std(ddof=1) / math.sqrt(len(d)):.3f}{tip_txt}   [{w['label']}]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["plates", "wrap", "report"])
    ap.add_argument("--arm", default="t60", choices=list(ARMS))
    ap.add_argument("--variants", nargs="*", default=["base"])
    ap.add_argument("--cases", nargs="*", default=list(WRAP))
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--budget", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    if args.part == "report":
        report_plates()
        report_wrap()
        return
    with ProcessPoolExecutor(args.workers) as pool:
        if args.part == "plates":
            part_plates(pool, args.arm, args.variants, args.n, args.budget)
        else:
            part_wrap(pool, args.cases, args.chunk, args.budget)


if __name__ == "__main__":
    main()
