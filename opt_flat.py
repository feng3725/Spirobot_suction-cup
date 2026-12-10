"""Optimise active cups for picking plates (flat_grasp.py protocol).

Design variables (one row, one cup per link on links 1..max_link):
    size_ratio     0.05-0.20  cup diameter on link 1 / base width (0.20 = full link thickness)
    size_exponent  0-1.5      cup diameter scales with unit size^p
    lip_ratio      0.02-0.3   protrusion / diameter (log scale)
    z_frac         0-1        position along the inner face (0 proximal, 1 distal)
    max_link       2-12       last link with a cup (a 2 mm vacuum tube fits up to link 12)

Objective (maximised): mean of log(pull-off + 0.1 N) over --n-train plates
(fixed draw shared by all trials); a plate that is not picked counts as 0 N.
Validation: the best --validate-top layouts, the hand-set reference
(k 0.15, p 1, lip 0.1, links 1-8) and no cups on --n-val other plates.
--wrap-check: also run the best layout and the reference on the 256 held-out
wrapping scenarios, against the saved no-cup baseline.

Usage:
    python opt_flat.py --trials 24 --no-validate
    python opt_flat.py --trials 48            # resume, then validate
    python opt_flat.py --trials 48 --wrap-check
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import optuna

from build_robot import load_info
from flat_grasp import plates, run_task
from suckers import SuckerLayout, add_suckers, plan_cups

ROBOT = "build/robot"
BOUNDS = dict(k_max=0.20, p_max=1.5)
REFERENCE = dict(size_ratio=0.15, size_exponent=1.0, lip_ratio=0.1, z_frac=0.5, max_link=8)


def layout_of(p: dict) -> SuckerLayout:
    return SuckerLayout(size_ratio=p["size_ratio"], size_exponent=p["size_exponent"], spacing=1,
                        coverage=1.0, rows=1, lip_ratio=p["lip_ratio"], z_frac=p["z_frac"],
                        max_link=int(p["max_link"]))


def suggest(t: optuna.Trial) -> dict:
    return dict(size_ratio=t.suggest_float("size_ratio", 0.05, BOUNDS["k_max"]),
                size_exponent=t.suggest_float("size_exponent", 0.0, BOUNDS["p_max"]),
                lip_ratio=t.suggest_float("lip_ratio", 0.02, 0.3, log=True),
                z_frac=t.suggest_float("z_frac", 0.0, 1.0),
                max_link=t.suggest_int("max_link", 2, 12))


def evaluate(pool, layouts: dict, scen: list, cal: str, work: Path) -> dict:
    info = load_info(ROBOT + "/robot_info.json")
    xmls = {}
    for name, lay in layouts.items():
        if lay is None:
            xmls[name] = ROBOT + "/robot.xml"
        else:
            xmls[name] = str(work / f"{name}.xml")
            add_suckers(ROBOT + "/robot.xml", info, lay, xmls[name])
    tasks, owner = [], []
    for name in layouts:
        for s in scen:
            tasks.append(dict(xml=xmls[name], robot_dir=ROBOT, scenario=s,
                              calibration=None if layouts[name] is None else cal))
            owner.append(name)
    res = list(pool.map(run_task, tasks, chunksize=1))
    out = {name: [r for r, o in zip(res, owner) if o == name] for name in layouts}
    for name, lay in layouts.items():
        if lay is not None:
            Path(xmls[name]).unlink(missing_ok=True)
    return out


def stats(rows: list) -> dict:
    F = np.array([r["pulloff_n"] for r in rows])
    y = np.log(F + 0.1)
    by = {c: float(np.mean([r["pulloff_n"] for r in rows if r["class"] == c] or [np.nan]))
          for c in ("normal", "shear", "random")}
    return dict(obj=float(y.mean()), se=float(y.std(ddof=1) / math.sqrt(len(y))),
                picked=float(np.mean([r["picked"] for r in rows])), held1=float((F >= 1).mean()),
                mean_f=float(F.mean()), by=by,
                cups_attached=float(np.mean([r["cups_attached"] for r in rows])))


def fmt(p: dict) -> str:
    return (f"k={p['size_ratio']:.3f} p={p['size_exponent']:.2f} lip={p['lip_ratio']:.3f} "
            f"z={p['z_frac']:.2f} links=1-{int(p['max_link'])}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=48)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--n-train", type=int, default=96)
    ap.add_argument("--train-seed", type=int, default=11)
    ap.add_argument("--n-val", type=int, default=192)
    ap.add_argument("--val-seed", type=int, default=7)
    ap.add_argument("--calibration", default="calibration/active/active_vacuum.json")
    ap.add_argument("--out", default="build/opt_flat")
    ap.add_argument("--validate-top", type=int, default=3)
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--wrap-check", action="store_true")
    ap.add_argument("--robot-dir", default="build/robot")
    ap.add_argument("--k-max", type=float, default=0.20)
    ap.add_argument("--p-max", type=float, default=1.5)
    ap.add_argument("--study-name", default="flat")
    ap.add_argument("--enqueue", default=None, help="JSON dict of extra start params")
    ap.add_argument("--sampler", choices=["gp", "cmaes"], default="gp")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    global ROBOT
    ROBOT = args.robot_dir
    BOUNDS.update(k_max=args.k_max, p_max=args.p_max)
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    out = Path(args.out)
    work = out / "xml"
    work.mkdir(parents=True, exist_ok=True)
    info = load_info(ROBOT + "/robot_info.json")
    train = plates(args.n_train, args.train_seed, info)
    study = optuna.create_study(study_name=args.study_name, storage=f"sqlite:///{(out / 'study.db').resolve()}",
                                direction="maximize", load_if_exists=True,
                                sampler=(optuna.samplers.GPSampler(seed=args.seed, n_startup_trials=10)
                                         if args.sampler == "gp" else
                                         optuna.samplers.CmaEsSampler(seed=args.seed, x0={k: float(v) for k, v in REFERENCE.items()},
                                                                      sigma0=0.3, popsize=args.batch, n_startup_trials=0)))
    if not study.trials:
        study.enqueue_trial(REFERENCE)
        if args.enqueue:
            study.enqueue_trial(json.loads(args.enqueue))
    done = sum(t.state.is_finished() for t in study.trials)
    t0 = time.time()

    with ProcessPoolExecutor(args.workers) as pool:
        while done < args.trials:
            asked = [study.ask() for _ in range(min(args.batch, args.trials - done))]
            params = {f"t{t.number}": suggest(t) for t in asked}
            lays = {k: layout_of(p) for k, p in params.items()}
            ok = {k: l for k, l in lays.items() if plan_cups(info, l)[0]}
            res = evaluate(pool, ok, train, args.calibration, work) if ok else {}
            for t in asked:
                k = f"t{t.number}"
                if k not in res:
                    t.set_user_attr("n_cups", 0)
                    study.tell(t, math.log(0.1))
                else:
                    st = stats(res[k])
                    t.set_user_attr("stats", st)
                    t.set_user_attr("n_cups", len(plan_cups(info, lays[k])[0]))
                    study.tell(t, st["obj"])
                    print(f"  #{t.number:<3} obj {st['obj']:+.3f}  picked {st['picked']:.2f}  "
                          f"mean {st['mean_f']:.2f} N  cups {t.user_attrs['n_cups']:>2}  {fmt(params[k])}")
                done += 1
            best = study.best_trial
            print(f"-- {done}/{args.trials} trials, {time.time() - t0:.0f} s, best #{best.number} {best.value:+.3f}")

        if args.no_validate:
            return
        ranked = sorted([t for t in study.trials if t.user_attrs.get("stats")], key=lambda t: -t.value)
        picks = [t for t in ranked if t.number != 0][: args.validate_top]
        val = plates(args.n_val, args.val_seed, info)
        lays = {f"#{t.number}": layout_of(t.params) for t in picks}
        lays["reference"] = layout_of(REFERENCE)
        lays["no cups"] = None
        res = evaluate(pool, lays, val, args.calibration, work)
        ref_y = np.log(np.array([r["pulloff_n"] for r in res["reference"]]) + 0.1)
        print(f"\nvalidation on {args.n_val} other plates (pull-off N; obj = mean log(F+0.1); "
              f"'vs ref' paired):")
        print(f"  {'layout':<10} {'train':>6} {'obj':>7} {'vs ref':>15} {'picked':>6} {'>=1N':>5} "
              f"{'mean':>5} {'normal':>6} {'shear':>6} {'random':>6} {'cups':>4}")
        summary = []
        for name in lays:
            st = stats(res[name])
            y = np.log(np.array([r["pulloff_n"] for r in res[name]]) + 0.1)
            dd = y - ref_y
            tr = next((t for t in picks if f"#{t.number}" == name), None)
            trs = f"{tr.value:+.3f}" if tr else ("+%.3f" % study.trials[0].value if name == "reference" else "-")
            ncup = 0 if lays[name] is None else len(plan_cups(info, lays[name])[0])
            print(f"  {name:<10} {trs:>6} {st['obj']:+7.3f} {dd.mean():+7.3f} +- {dd.std(ddof=1) / math.sqrt(len(dd)):.3f} "
                  f"{st['picked']:>6.2f} {st['held1']:>5.2f} {st['mean_f']:>5.2f} {st['by']['normal']:>6.2f} "
                  f"{st['by']['shear']:>6.2f} {st['by']['random']:>6.2f} {ncup:>4}  "
                  f"{fmt(tr.params) if tr else (fmt(REFERENCE) if name == 'reference' else '')}")
            summary.append(dict(name=name, params=tr.params if tr else (REFERENCE if name == "reference" else None),
                                stats=st, vs_ref=[float(dd.mean()), float(dd.std(ddof=1) / math.sqrt(len(dd)))]))
        (out / "validation.json").write_text(json.dumps(summary, indent=1))

        if args.wrap_check and picks:
            from dataclasses import asdict as _a
            from optimize import RANDOM_TEST, evaluate_many, transform
            from scenarios import sample
            from calibration import CupForceModel
            scen = sample(256, 1001, "test")
            cal = _a(CupForceModel.load(args.calibration))
            if Path(ROBOT).resolve() == Path("build/robot").resolve():
                base = json.loads(Path("build/flush_femfull/results.json").read_text())["no_cups"]["scenarios"]
            else:  # other arm: simulate its own no-cup baseline
                base = evaluate_many(pool, [dict(number="wrap_nocups", layout=None, robot_dir=ROBOT,
                                                 work_dir=str(work), test=_a(RANDOM_TEST), scenarios=scen,
                                                 calibration=cal, keep_xml=True, objective="log",
                                                 success_n=1.0)])[0]["scenarios"]
            y0 = transform([x["pulloff_n"] for x in base], "log")
            cands = {"best": layout_of(picks[0].params), "reference": layout_of(REFERENCE)}
            jobs = [dict(number=f"wrap_{k}", layout=_a(l), robot_dir=ROBOT, work_dir=str(work),
                         test=_a(RANDOM_TEST), scenarios=scen, calibration=cal, keep_xml=False,
                         objective="log", success_n=1.0) for k, l in cands.items()]
            print("\nwrapping check (256 held-out scenarios, paired vs no cups):")
            for k, r in zip(cands, evaluate_many(pool, jobs)):
                dd = transform([x["pulloff_n"] for x in r["scenarios"]], "log") - y0
                print(f"  {k:<10} {dd.mean():+.3f} +- {dd.std(ddof=1) / math.sqrt(len(dd)):.3f}")


if __name__ == "__main__":
    main()
