"""Optimise the suction-cup layout with Bayesian optimisation or CMA-ES.

Design variables (SuckerLayout fields):
    size_ratio     float  cup diameter on link1 / base width
    size_exponent  float  0 = uniform size, 1 = proportional to the unit
    spacing        int    a cup on every n-th unit, counted from the tip
    coverage       float  fraction of units with cups, counted from the tip
    row_mode       int    0 = one row, 1 = two staggered rows, 2 = two full rows
    lip_ratio      float  cup protrusion above the inner face / cup diameter
                          (0.02 = nearly flush, 0.5 = half a diameter; log scale)

Objective (maximised, --objective), over the training scenarios' pull-off
forces F from pulloff_test.run_test (a run that holds to max_force counts as
max_force):
- log (default): mean of log(F + 0.1 N). Pull-off forces on random objects
  span 0.03-10 N, and a plain mean is dominated by the few strongest grasps;
  in a pilot the log mean separated layouts about as well as a success rate
  while staying continuous.
- mean: plain mean.
- success: fraction of scenarios with F >= --success-n.

Scenario modes (--scenarios):
- random (default): --n-train scenarios drawn by scenarios.py from the train
  object pool (EGAD + YCB meshes and primitives, random size, mass,
  orientation, height, x offset and pull direction). Held-out validation
  draws --n-val scenarios from the disjoint test object pool with another
  seed. By default every ask/tell batch draws a FRESH set of --n-train
  scenarios (seed derived from --train-seed and the batch number), and the
  arm without cups is run on the same set inside the batch. The objective is
  the layout's value minus the no-cup value on those scenarios, which cancels
  batch-to-batch differences in scenario difficulty. Fresh draws stop the
  optimiser from fitting which cups happen to touch in one fixed draw (with a
  fixed 48-scenario set, all top layouts lost to the reference on held-out
  objects). --fixed-scenarios restores one shared draw for all trials.
- cylinders: the earlier fixed set (two cylinders x two directions) with
  --replicates jittered heights. Kept for comparison; it overfits.

Cup forces (--calibration):
- a calibration JSON or CSV (calibration.py): F0(d) sets each cup's base
  pull-off force and the angle/curvature factors derate it during the run.
- none: the old placeholder F = pressure_kpa * area, no derating.

Constraint: --min-area-fraction * budget <= total cup area <= budget
(default budget: the self-similar reference layout, size_ratio 0.15,
exponent 1, every unit; default minimum 50 %). The minimum keeps the search
on "how to distribute the cups": without it the GP drifted to tiny cups that
behave like no cups and win by noise. Layouts outside the range, or with no
cup that fits, are not simulated.

Choosing the winner: a single 192-scenario evaluation has noise of about
+-0.07, so the best observed value is mostly luck. After the trials, the top
--reeval-top layouts plus the two references are re-evaluated on
--reeval-draws fresh training draws (each against no cups on the same draw),
and the layouts passed to held-out validation are the best by the mean over
all their evaluations.
- gp (Optuna GPSampler): constraint via Trial.set_constraint, objective 0.
- cmaes (Optuna CmaEsSampler): penalty that grows with the overshoot.

After the search, the best --validate-top layouts, the reference layout and
the arm without cups are re-run on the held-out scenarios and reported as
mean +- standard error, plus the paired difference to the reference (same
scenarios, so scenario-to-scenario spread cancels). Re-running the command on
a finished study only repeats this validation.

Usage:
    python optimize.py --sampler gp --trials 64 --calibration calibration.json
    python optimize.py --sampler cmaes --trials 96 --calibration data.csv
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import optuna

from build_robot import build, load_info
from calibration import CupForceModel, describe
from calibration import fit as fit_calibration
from pulloff_test import TestConfig, run_test
from scenarios import sample as sample_scenarios
from suckers import SuckerLayout, add_suckers, plan_cups

HERE = Path(__file__).resolve().parent
REFERENCE = dict(size_ratio=0.15, size_exponent=1.0, spacing=1, coverage=1.0, row_mode=0, lip_ratio=0.25)
# same layout with nearly flush cups (experiment_flush.py: +0.083 +- 0.040 over no cups)
FLUSH_REFERENCE = {**REFERENCE, "lip_ratio": 0.02}

# cylinders mode: 15 N tendon (at 50 N the wrap friction dominates).
# random mode: 30 N tendon. At 15 N only 5 of 24 random objects were held at
# all after release; at 30 N, 15 of 24. A 5 N/s ramp keeps runs short.
CYL_TEST = TestConfig(wrap_ctrl=0.3, max_force=10.0)
RANDOM_TEST = TestConfig(wrap_ctrl=0.6, max_force=10.0, force_rate=5.0)
CYL_TRAIN = [
    dict(obj_radius_mm=30.0, obj_height_mm=300.0, direction="x"),
    dict(obj_radius_mm=30.0, obj_height_mm=300.0, direction="away"),
    dict(obj_radius_mm=20.0, obj_height_mm=330.0, direction="x"),
    dict(obj_radius_mm=20.0, obj_height_mm=330.0, direction="away"),
]
CYL_VAL = [
    dict(obj_radius_mm=30.0, obj_height_mm=280.0, direction="x"),
    dict(obj_radius_mm=30.0, obj_height_mm=320.0, direction="away"),
    dict(obj_radius_mm=25.0, obj_height_mm=310.0, direction="x"),
    dict(obj_radius_mm=25.0, obj_height_mm=310.0, direction="away"),
]


def jittered(scenarios: list, jitter_mm: float, replicates: int) -> list:
    if replicates <= 1 or jitter_mm <= 0:
        return list(scenarios)
    offs = [-jitter_mm + 2 * jitter_mm * i / (replicates - 1) for i in range(replicates)]
    return [{**sc, "obj_height_mm": sc["obj_height_mm"] + o} for sc in scenarios for o in offs]


def layout_from_params(p: dict, pressure_kpa: float) -> SuckerLayout:
    rows, stagger = {0: (1, False), 1: (2, True), 2: (2, False)}[int(p["row_mode"])]
    return SuckerLayout(size_ratio=p["size_ratio"], size_exponent=p["size_exponent"],
                        spacing=int(p["spacing"]), coverage=p["coverage"],
                        rows=rows, stagger=stagger, pressure_kpa=pressure_kpa,
                        lip_ratio=p.get("lip_ratio", 0.25))


def cup_area_mm2(cups) -> float:
    return sum(math.pi * c.diameter_mm ** 2 / 4.0 for c in cups)


def suggest(trial: optuna.Trial) -> dict:
    return dict(
        size_ratio=trial.suggest_float("size_ratio", 0.03, 0.25),
        size_exponent=trial.suggest_float("size_exponent", 0.0, 1.5),
        spacing=trial.suggest_int("spacing", 1, 4),
        coverage=trial.suggest_float("coverage", 0.2, 1.0),
        row_mode=trial.suggest_int("row_mode", 0, 2),
        lip_ratio=trial.suggest_float("lip_ratio", 0.02, 0.5, log=True),
    )


def direction_class(sc: dict) -> str:
    d = sc["direction"]
    if isinstance(d, str):
        return d
    return "x" if abs(abs(d[0]) - 1.0) < 1e-9 else "random"


# ------------------------------------------------------------ worker side
_MODEL_CACHE: dict = {}


def _force_model(cal):
    if cal is None:
        return None
    key = json.dumps(cal, sort_keys=True) if isinstance(cal, dict) else str(cal)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = CupForceModel(**cal) if isinstance(cal, dict) else CupForceModel.load(cal)
    return _MODEL_CACHE[key]


def run_one(task: dict) -> dict:
    """One scenario for one layout (worker process)."""
    info = load_info(task["robot_dir"] + "/robot_info.json")
    model = _force_model(task["calibration"])
    sc = task["scenario"]
    base = TestConfig(**task["test"])
    if "object" in sc:
        cfg = replace(base, obj_height_mm=sc["obj_height_mm"])
        r = run_test(task["xml"], info, cfg, obj=sc["object"], force_model=model,
                     direction=sc["direction"])
    else:
        r = run_test(task["xml"], info, replace(base, **sc), force_model=model)
    val = r["max_force_n"] if r["held_to_max"] else r["pulloff_n"]
    return {"id": sc.get("id"), "object": r["object"], "direction_class": direction_class(sc),
            "pulloff_n": val, "cups_in_contact": r["cups_in_contact_released"],
            "link_contacts": r["link_contacts_released"],
            "cup_force_factor": r["cup_force_factor_released"],
            "settled_after_s": r["settled_after_s"]}


def prepare_xml(job: dict) -> tuple[str, dict]:
    info = load_info(job["robot_dir"] + "/robot_info.json")
    if job["layout"] is None:
        return job["robot_dir"] + "/robot.xml", {"n_cups": 0, "skipped": []}
    model = _force_model(job["calibration"])
    out_xml = Path(job["work_dir"]) / f"trial_{job['number']}.xml"
    rep = add_suckers(job["robot_dir"] + "/robot.xml", info, SuckerLayout(**job["layout"]), out_xml,
                      force_fn=None if model is None else (lambda d: float(model.f0(d))))
    return str(out_xml), rep


def evaluate_many(pool, jobs: list[dict]) -> list[dict]:
    """Evaluate several layouts; every (layout, scenario) pair is one task."""
    prepared = [prepare_xml(j) for j in jobs]
    tasks, owner = [], []
    for k, (j, (xml, _)) in enumerate(zip(jobs, prepared)):
        for sc in j["scenarios"]:
            tasks.append(dict(xml=xml, scenario=sc, robot_dir=j["robot_dir"], test=j["test"],
                              calibration=j["calibration"]))
            owner.append(k)
    t0 = time.time()
    results = list(pool.map(run_one, tasks, chunksize=1))
    out = []
    for k, (j, (xml, rep)) in enumerate(zip(jobs, prepared)):
        rows = [r for r, o in zip(results, owner) if o == k]
        if j["layout"] is not None and not j.get("keep_xml"):
            Path(xml).unlink(missing_ok=True)
        out.append({"number": j["number"], "scenarios": rows, "n_cups": rep["n_cups"],
                    "n_skipped": len(rep["skipped"]), "seconds": round(time.time() - t0, 1),
                    "mean_pulloff_n": sum(r["pulloff_n"] for r in rows) / len(rows),
                    "objective": objective_value(rows, j.get("objective", "mean"), j.get("success_n", 1.0))})
    return out


def transform(F, objective: str, success_n: float = 1.0):
    F = np.asarray(F, float)
    if objective == "log":
        return np.log(F + 0.1)
    if objective == "success":
        return (F >= success_n).astype(float)
    return F


def objective_value(rows, objective: str, success_n: float = 1.0) -> float:
    return float(np.mean(transform([r["pulloff_n"] for r in rows], objective, success_n)))


# ------------------------------------------------------------ driver side
def make_sampler(name: str, seed: int, popsize: int | None):
    if name == "gp":
        return optuna.samplers.GPSampler(seed=seed, n_startup_trials=10)
    if name == "cmaes":
        x0 = {k: float(v) for k, v in REFERENCE.items()}
        return optuna.samplers.CmaEsSampler(seed=seed, x0=x0, popsize=popsize, n_startup_trials=0)
    raise ValueError(name)


def load_calibration(arg: str | None):
    if arg is None or arg.lower() == "none":
        return None, None
    p = Path(arg)
    model = fit_calibration(p) if p.suffix.lower() == ".csv" else CupForceModel.load(p)
    return model, asdict(model)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sampler", choices=["gp", "cmaes"], default="gp")
    ap.add_argument("--trials", type=int, default=64)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--popsize", type=int, default=None, help="CMA-ES population (default: workers)")
    ap.add_argument("--batch", type=int, default=None, help="layouts per ask/tell batch (default: popsize or workers)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calibration", default=None, help="calibration .json/.csv, or none (placeholder)")
    ap.add_argument("--pressure-kpa", type=float, default=30.0, help="placeholder when no calibration")
    ap.add_argument("--min-area-fraction", type=float, default=0.5,
                    help="minimum total cup area as a fraction of the budget")
    ap.add_argument("--reeval-top", type=int, default=6)
    ap.add_argument("--reeval-draws", type=int, default=2,
                    help="fresh draws for re-evaluating the top layouts (0 = off)")
    ap.add_argument("--area-budget-mm2", type=float, default=None,
                    help="default: total area of the self-similar reference layout")
    ap.add_argument("--scenarios", choices=["random", "cylinders"], default="random")
    ap.add_argument("--objective", choices=["log", "mean", "success"], default="log")
    ap.add_argument("--success-n", type=float, default=1.0, help="threshold for --objective success")
    ap.add_argument("--wrap-ctrl", type=float, default=None, help="override tendon ctrl (x 50 N)")
    ap.add_argument("--n-train", type=int, default=192)
    ap.add_argument("--n-val", type=int, default=256)
    ap.add_argument("--fixed-scenarios", action="store_true",
                    help="random mode: one shared training draw instead of a fresh draw per batch")
    ap.add_argument("--train-seed", type=int, default=1)
    ap.add_argument("--val-seed", type=int, default=1001)
    ap.add_argument("--replicates", type=int, default=3, help="cylinders mode: heights per scenario")
    ap.add_argument("--jitter-mm", type=float, default=10.0, help="cylinders mode: height spread (+-)")
    ap.add_argument("--val-replicates", type=int, default=5, help="cylinders mode: heights per held-out scenario")
    ap.add_argument("--robot-dir", default="build/robot")
    ap.add_argument("--out", default="build/opt")
    ap.add_argument("--study-name", default=None)
    ap.add_argument("--storage", default=None, help="default: sqlite:///<out>/study.db")
    ap.add_argument("--validate-top", type=int, default=3)
    ap.add_argument("--no-validate", action="store_true",
                    help="stop after the trials (resume later with a higher --trials)")
    args = ap.parse_args()

    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "xml"
    work.mkdir(exist_ok=True)
    robot_dir = Path(args.robot_dir)
    if not (robot_dir / "robot_info.json").exists():
        build(robot_dir)
    info = load_info(robot_dir / "robot_info.json")

    model, cal = load_calibration(args.calibration)
    if model is None:
        print(f"cup forces: placeholder {args.pressure_kpa:g} kPa x area, no derating (uncalibrated)")
    else:
        print("cup forces from calibration:\n  " + describe(model).replace("\n", "\n  "))
        if "SYNTHETIC" in (model.source or "").upper():
            print("  WARNING: synthetic calibration data, for pipeline testing only")

    if args.scenarios == "random":
        train = sample_scenarios(args.n_train, args.train_seed, "train")
        val = sample_scenarios(args.n_val, args.val_seed, "test")
        test_cfg = RANDOM_TEST
    else:
        train = jittered(CYL_TRAIN, args.jitter_mm, args.replicates)
        val = jittered(CYL_VAL, args.jitter_mm, args.val_replicates)
        test_cfg = CYL_TEST
    if args.wrap_ctrl is not None:
        test_cfg = replace(test_cfg, wrap_ctrl=args.wrap_ctrl)

    ref_layout = layout_from_params(REFERENCE, args.pressure_kpa)
    budget = args.area_budget_mm2 or cup_area_mm2(plan_cups(info, ref_layout)[0])
    popsize = args.popsize or args.workers
    batch = args.batch or (popsize if args.sampler == "cmaes" else args.workers)
    resample = args.scenarios == "random" and not args.fixed_scenarios
    tag = "resample" if resample else args.scenarios
    name = args.study_name or f"cups_{args.sampler}_{tag}_{args.objective}_seed{args.seed}"
    storage = args.storage or f"sqlite:///{(out / 'study.db').resolve()}"
    study = optuna.create_study(study_name=name, storage=storage, direction="maximize",
                                sampler=make_sampler(args.sampler, args.seed, popsize),
                                load_if_exists=True)
    for k, v in dict(area_budget_mm2=budget, scenarios=train, test_config=asdict(test_cfg),
                     objective=args.objective, success_n=args.success_n,
                     calibration=cal, pressure_kpa=args.pressure_kpa).items():
        study.set_user_attr(k, v)
    if len(study.trials) == 0:
        study.enqueue_trial(REFERENCE)        # trial 0 = reference layout
        study.enqueue_trial(FLUSH_REFERENCE)  # trial 1 = same, flush cups

    def job(number, layout, scenarios, keep=False):
        return dict(number=number, layout=layout, robot_dir=str(robot_dir), work_dir=str(work),
                    test=asdict(test_cfg), scenarios=scenarios, calibration=cal, keep_xml=keep,
                    objective=args.objective, success_n=args.success_n)

    print(f"study {name}: sampler={args.sampler}, scenarios={args.scenarios} ({len(train)} train, "
          f"{len(val)} held-out{', fresh draw per batch, relative to no cups' if resample else ''}), "
          f"objective={args.objective}, tendon {test_cfg.wrap_ctrl * 50:g} N, "
          f"area budget {budget:.0f} mm^2, {args.workers} workers")
    log = out / f"{name}_trials.jsonl"
    done = len([t for t in study.trials if t.state.is_finished()])
    t_start = time.time()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        nocups = study.user_attrs.get("nocups_result")
        if resample:
            nocups = {"objective": float("nan"), "scenarios": []}
        elif nocups is None:  # cached in the study, so resumed runs skip it
            nocups = evaluate_many(pool, [job("nocups", None, train)])[0]
            study.set_user_attr("nocups_result", nocups)
            study.set_user_attr("nocups_objective", nocups["objective"])
        if not resample:
            print(f"no cups: obj {nocups['objective']:.3f}  {_summary(nocups)}")

        while done < args.trials:
            n = min(batch, args.trials - done)
            asked, jobs = [], []
            batch_no = int(study.user_attrs.get("n_batches", 0))
            if resample:
                train_b = sample_scenarios(args.n_train, args.train_seed * 100000 + batch_no, "train")
            else:
                train_b = train
            for _ in range(n):
                trial = study.ask()
                params = suggest(trial)
                layout = layout_from_params(params, args.pressure_kpa)
                cups, _ = plan_cups(info, layout)
                area = cup_area_mm2(cups)
                under = (args.min_area_fraction * budget - area) / budget
                over = max((area - budget) / budget, under) if cups else 1.0
                trial.set_user_attr("area_mm2", area)
                trial.set_user_attr("n_cups", len(cups))
                trial.set_user_attr("constraint", over)
                trial.set_user_attr("layout", asdict(layout))
                if args.sampler == "gp":
                    trial.set_constraint("area_over_budget", over)
                if not cups or over > 0:
                    if args.sampler == "gp":
                        pen = -1.0 if resample else 0.0
                    else:
                        pen = -10.0 * (max(over, 0.0) + (0 if cups else 1))
                    trial.set_user_attr("simulated", False)
                    study.tell(trial, pen)
                    done += 1
                    print(f"  #{trial.number:<4} infeasible: area {area:7.0f} mm^2, {len(cups)} cups")
                    continue
                asked.append(trial)
                jobs.append(job(trial.number, asdict(layout), train_b))
            if jobs and resample:
                jobs.append(job(f"nocups_b{batch_no}", None, train_b))
            results = evaluate_many(pool, jobs) if jobs else []
            base_obj = 0.0
            if resample and results:
                base = results.pop()
                base_obj = base["objective"]
                print(f"  batch {batch_no}: {len(train_b)} fresh scenarios, no cups obj {base_obj:.3f}  "
                      f"{_summary(base)}")
            study.set_user_attr("n_batches", batch_no + 1)
            for trial, res in zip(asked, results):
                raw = res["objective"]
                res["objective"] = raw - base_obj
                trial.set_user_attr("simulated", True)
                trial.set_user_attr("batch", batch_no)
                trial.set_user_attr("raw_objective", raw)
                trial.set_user_attr("scenarios", res["scenarios"])
                study.tell(trial, res["objective"])
                done += 1
                with open(log, "a", encoding="utf-8") as f:
                    f.write(json.dumps({**res, "params": trial.params,
                                        "area_mm2": trial.user_attrs["area_mm2"]}) + "\n")
                print(f"  #{trial.number:<4} obj {res['objective']:.3f}  {_summary(res)}  "
                      f"cups {res['n_cups']:>2}  area {trial.user_attrs['area_mm2']:6.0f}  "
                      f"{_fmt(trial.params)}")
            feas = _feasible(study)
            if feas:
                b = max(feas, key=lambda t: t.value)
                print(f"-- {done}/{args.trials} trials, {time.time() - t_start:.0f} s, "
                      f"best #{b.number} {b.value:.3f}")

        # ---------------------------------------------------- re-evaluation
        scores = {t.number: [t.value] for t in _feasible(study)}
        if args.reeval_draws > 0 and resample and scores and done >= args.trials:
            cand = study.user_attrs.get("reeval_candidates")
            if cand is None:
                top = sorted(_feasible(study), key=lambda t: t.value, reverse=True)[: args.reeval_top]
                cand = [t.number for t in top]
                cand += [n for n in (0, 1) if n in scores and n not in cand]
                study.set_user_attr("reeval_candidates", cand)
            values = study.user_attrs.get("reeval_values", {})
            for r in range(int(study.user_attrs.get("reeval_done", 0)), args.reeval_draws):
                sc = sample_scenarios(args.n_train, args.train_seed * 100000 + 50000 + r, "train")
                jobs = [job(f"re{r}_{n}", study.trials[n].user_attrs["layout"], sc) for n in cand]
                jobs.append(job(f"re{r}_nocups", None, sc))
                t0 = time.time()
                res = evaluate_many(pool, jobs)
                base = res.pop()["objective"]
                for n, rr in zip(cand, res):
                    values.setdefault(str(n), []).append(rr["objective"] - base)
                study.set_user_attr("reeval_values", values)
                study.set_user_attr("reeval_done", r + 1)
                print(f"  re-evaluation draw {r + 1}/{args.reeval_draws}: {len(cand)} layouts, "
                      f"no cups obj {base:.3f}, {time.time() - t0:.0f} s")
            print("\nre-evaluated candidates (relative to no cups; first value = training trial):")
            for n in cand:
                v = scores[n] + values.get(str(n), [])
                scores[n] = v
                print(f"  #{n:<4} mean {np.mean(v):+.3f}  [{' '.join(f'{x:+.3f}' for x in v)}]  "
                      f"{_fmt(study.trials[n].params)}")
            scores = {n: scores[n] for n in cand}

        if args.no_validate:
            print(f"stopped after {done} trials (--no-validate)")
            return

        # ---------------------------------------------------- validation
        feas = sorted([t for t in _feasible(study) if t.number in scores],
                      key=lambda t: float(np.mean(scores[t.number])), reverse=True)
        feas = [t for t in feas if t.number not in (0, 1)] or feas
        ref = next((t for t in study.trials if t.number == 0 and t.user_attrs.get("simulated")), None)
        picks = feas[: args.validate_top]
        for t in study.trials:  # always validate the reference and the flush reference
            if (t.number in (0, 1) and t.user_attrs.get("simulated")
                    and t.params.get("lip_ratio", 0.25) == (REFERENCE if t.number == 0 else FLUSH_REFERENCE)["lip_ratio"]
                    and t.number not in [q.number for q in picks]):
                picks.append(t)
        jobs = [job(f"val{t.number}", t.user_attrs["layout"], val, keep=True) for t in picks]
        jobs.append(job("val_nocups", None, val))
        vals = evaluate_many(pool, jobs) if picks else []

    summary = {"study": name, "sampler": args.sampler, "scenario_mode": args.scenarios,
               "objective": args.objective, "test_config": asdict(test_cfg),
               "area_budget_mm2": budget, "calibration": cal, "n_trials": len(study.trials),
               "validation_scenarios": val, "results": []}
    ref_val = next((v for t, v in zip(picks + [None], vals) if t is not None and t.number == 0), None)
    classes = sorted({direction_class(s) for s in val})
    print(f"\nheld-out validation: {len(val)} scenarios. obj = {args.objective} objective "
          f"(mean +- standard error); 'vs ref' = paired difference to the reference layout; "
          f"columns per pull direction = mean pull-off (N); succ = share >= {args.success_n:g} N")
    print(f"  {'layout':<10} {'train':>6} {'held-out obj':>16} {'vs ref':>16} {'meanF':>6} {'succ':>5} "
          + " ".join(f"{c:>7}" for c in classes) + f" {'cups':>5}")
    for t, v in zip(picks + [None], vals):
        label = ("no cups" if t is None else "reference" if t.number == 0
                 else "flush ref" if t.number == 1 and t.params.get("lip_ratio") == FLUSH_REFERENCE["lip_ratio"]
                 else f"#{t.number}")
        train_s = "-" if t is None else f"{np.mean(scores.get(t.number, [t.value])):.3f}"
        F = np.array([x["pulloff_n"] for x in v["scenarios"]])
        y = transform(F, args.objective, args.success_n)
        v["sem"] = float(y.std(ddof=1) / math.sqrt(len(y))) if len(y) > 1 else float("nan")
        if ref_val is not None:
            yr = transform([x["pulloff_n"] for x in ref_val["scenarios"]], args.objective, args.success_n)
            dy = y - yr
            v["paired_vs_ref"] = [float(dy.mean()), float(dy.std(ddof=1) / math.sqrt(len(dy)))]
            pv = f"{dy.mean():+7.3f} +- {v['paired_vs_ref'][1]:.3f}"
        else:
            pv = "-"
        by = {c: statistics.mean(x["pulloff_n"] for x in v["scenarios"] if x["direction_class"] == c)
              for c in classes}
        cups_touch = statistics.mean(x["cups_in_contact"] for x in v["scenarios"])
        succ = float((F >= args.success_n).mean())
        print(f"  {label:<10} {train_s:>6} {v['objective']:>8.3f} +- {v['sem']:.3f} {pv:>16} "
              f"{F.mean():>6.2f} {succ:>5.2f} " + " ".join(f"{by[c]:>7.2f}" for c in classes)
              + f" {cups_touch:>5.1f}   {'' if t is None else _fmt(t.params)}")
        summary["results"].append({"label": label, "params": None if t is None else t.params,
                                   "train_objective": None if t is None else t.value,
                                   "validation": v})
    (out / f"{name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nwrote {out / (name + '_summary.json')}, trial log {log}, study {storage}")


def _summary(res: dict) -> str:
    sc = res["scenarios"]
    held = sum(1 for x in sc if x["link_contacts"] + x["cups_in_contact"] > 0)
    touch = statistics.mean(x["cups_in_contact"] for x in sc)
    return f"[held {held}/{len(sc)}, cups touching {touch:.1f}]"


def _feasible(study):
    return [t for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE and t.user_attrs.get("simulated")]


def _fmt(p: dict) -> str:
    return (f"k={p['size_ratio']:.3f} p={p['size_exponent']:.2f} sp={p['spacing']} "
            f"cov={p['coverage']:.2f} rows={p['row_mode']} lip={p.get('lip_ratio', 0.25):.3f}")


if __name__ == "__main__":
    main()
