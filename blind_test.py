"""Blind repeat of the final plate test on new plates (pre-registered).

Why: the retry threshold of t60 ("fewer than 3 sealed cups") was chosen on the
development plates (seed 7) on 2026-12-18, but both thresholds had been run on
the final-test plates (seed 2027) on 2026-12-14, and their results were known
when the selection rule was written. The seed-2027 numbers of t60 and t60d_v2
are therefore not a blind test. This script repeats the final plate test on
plates that have never been used, with every setting and the analysis fixed
before the run (docs/blind_test.md). The commit that adds this file was pushed
before any of these plates was simulated.

Fixed settings (not changed after the run):
  plates      192, flat_grasp.plates(192, 2028, ...); errors -6, 0, +6 deg
  conditions  final_test.flat_cfg (the final conditions), timestep 0.2 ms, pull
              cap 40 N; the runs that reach 40 N are rerun with a 100 N cap
  t60         layout t60, counter-tension 9 N, retry while fewer than 3 cups sealed
  t60d_v2     layout t60d_v2, counter-tension 6 N, retry while fewer than 2 sealed
  strategy    compliant wrist (0.02 N*m/rad, +-15 deg) that locks at 2 sealed
              cups; attempts at 0, +3, -3, +6, -6 deg relative to the first press
  baselines   no cups and the rigid single try, both aligned
Both thresholds are recorded (they come from the same attempts). The arm's own
threshold gives the result; the other one is reported as secondary.

Analysis (fixed; docs/blind_test.md). `report` prints and saves:
  (a) every number above for seed 2028, next to seed 2027 (build/final);
  (b) the primary check: the mean pick rate over the three errors with the
      arm's own threshold, seed 2028 minus seed 2027, with a 95 % percentile
      interval from a bootstrap over plates (10 000 resamples per seed,
      independent; a plate keeps its three errors; generator seed 0);
  (c) the same for the mean of log(pull-off + 0.1 N), 40 N cap.

Runs are cached per chunk in build/blind_s2028; every file records the commit
of the code that produced it. `run` can be repeated until it prints "done";
--budget stops it before a chunk that would not fit in the time left.

Usage:
    python blind_test.py run --arm t60 --budget 1200        # repeat until "done"
    python blind_test.py run --arm t60d_v2 --budget 1200
    python blind_test.py report
    python blind_test.py run --arm t60 --smoke              # pipeline test: 4 development plates (seed 7)
    python blind_test.py report --smoke
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import final_test as ft
from build_robot import load_info
from flat_grasp import plates

SEED, N = 2028, 192
SMOKE_SEED, SMOKE_N = 7, 4          # development plates, only for testing the pipeline
ERRORS = (-6, 0, 6)
CAP_N, UNCAP_N = 40.0, 100.0
RULES = (3, 2)                      # retry while fewer than k cups have sealed
# layout key -> (counter-tension on tendon 2 in N, the arm's own retry threshold k)
ARMS = {"t60": (9.0, 3), "t60d_v2": (6.0, 2)}
BOOT, BOOT_SEED = 10_000, 0
OLD = Path("build/final")           # final test on seed 2027 (final_test.py)


def out_dir(smoke: bool) -> Path:
    return Path("build/blind_smoke" if smoke else f"build/blind_s{SEED}")


def code_state() -> dict:
    """Commit of the code, and whether tracked code, layouts or calibrations differ from it."""
    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
    return dict(commit=git("rev-parse", "HEAD"),
                modified=bool(git("status", "--porcelain", "--", "*.py", "layouts", "calibration")))


def compact(r: dict) -> dict:
    return dict(id=r["id"], cls=r["class"], picked=bool(r["picked"]), pulloff_n=r["pulloff_n"],
                sealed=r["cups_sealed"], moved_rel_mm=r["moved_rel_mm"])


class Runner:
    """Runs chunks of plate tasks in the pool and caches each chunk in a file."""

    def __init__(self, pool, out: Path, key: str, seed: int, n: int, budget: float):
        self.pool, self.out, self.key, self.seed, self.n, self.budget = pool, out, key, seed, n, budget
        self.t0, self.longest = time.time(), 0.0

    def chunk(self, name: str, tasks: dict):
        """Run (or load) one chunk {key: task}. Returns {str(key): row}, or None
        if the time budget does not leave room for it."""
        p = self.out / f"{self.key}_{name}.json"
        if p.exists():
            return json.loads(p.read_text())["rows"]
        if self.budget > 0 and time.time() - self.t0 + 1.2 * self.longest > self.budget:
            return None
        t1 = time.time()
        keys = list(tasks)
        res = list(self.pool.map(ft._one, [tasks[k] for k in keys], chunksize=1)) if keys else []
        rows = {str(k): compact(r) for k, r in zip(keys, res)}
        p.write_text(json.dumps(dict(code=code_state(), seed=self.seed, n=self.n, arm=self.key, part=name,
                                     finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), rows=rows)))
        dt = time.time() - t1
        self.longest = max(self.longest, dt)
        print(f"  {self.key} {name}: {len(keys)} runs in {dt:.0f} s", flush=True)
        return rows


def choose(tr: list, k: int) -> int:
    """Attempt used with threshold k: the first with at least k sealed cups, else the last."""
    return next((j for j, r in enumerate(tr) if r["sealed"] >= k), len(tr) - 1)


def attempts(R: Runner, e: int, n: int, make):
    """Lazy retries, as final_test.run_retry: attempt j only for the plates whose
    earlier attempts all sealed fewer than max(RULES) cups. One chunk per attempt."""
    kmax = max(RULES)
    tries = [[] for _ in range(n)]
    for j in range(len(ft.RETRY)):
        todo = [s for s in range(n) if len(tries[s]) == j and (j == 0 or tries[s][-1]["sealed"] < kmax)]
        rows = R.chunk(f"e{e:+d}_a{j}", {s: make(s, j) for s in todo})
        if rows is None:
            return None
        for s, r in rows.items():
            tries[int(s)].append(r)
    return tries


def run_arm(pool, key: str, smoke: bool, budget: float) -> bool:
    seed, n = (SMOKE_SEED, SMOKE_N) if smoke else (SEED, N)
    out = out_dir(smoke)
    out.mkdir(parents=True, exist_ok=True)
    counter, _ = ARMS[key]
    if ft.counter_for(key) != counter:
        raise SystemExit(f"{key}: the counter-tension in build/final/dev_*.json is not the fixed {counter:g} N")
    robot = ft.layouts()[key][0]
    xml = ft.xml_for(key)
    scen = plates(n, seed, load_info(robot + "/robot_info.json"))
    R = Runner(pool, out, key, seed, n, budget)
    plain = ft.flat_cfg(counter)
    strat = ft.flat_cfg(counter, wrist_k=0.02, lock_after_cups=2)

    def task(s, err, fc, x=xml, cap=CAP_N):
        return dict(xml=x, robot=robot, sc=scen[s], err=err, fc=fc, max_force=cap)

    if R.chunk("nocups", {s: task(s, 0, plain, x=f"{robot}/robot.xml") for s in range(n)}) is None:
        return False
    single = R.chunk("single", {s: task(s, 0, plain) for s in range(n)})
    if single is None:
        return False
    tries = {}
    for e in ERRORS:
        tries[e] = attempts(R, e, n, lambda s, j, e=e: task(s, e + ft.RETRY[j], strat))
        if tries[e] is None:
            return False
    jobs, ref = {}, {}
    for s, r in single.items():
        if r["pulloff_n"] >= CAP_N - 1e-6:
            jobs[f"single:{s}"] = task(int(s), 0, plain, cap=UNCAP_N)
            ref[f"single:{s}"] = r
    for e in ERRORS:
        for k in RULES:
            for s, tr in enumerate(tries[e]):
                j = choose(tr, k)
                if tr[j]["pulloff_n"] >= CAP_N - 1e-6:
                    jobs.setdefault(f"e{e:+d}_a{j}:{s}", task(s, e + ft.RETRY[j], strat, cap=UNCAP_N))
                    ref[f"e{e:+d}_a{j}:{s}"] = tr[j]
    up = R.chunk("uncap", jobs)
    if up is None:
        return False
    for k, r in up.items():          # runs are deterministic: up to 40 N the reruns must be identical
        if (r["sealed"], r["picked"]) != (ref[k]["sealed"], ref[k]["picked"]) or r["pulloff_n"] < CAP_N - 1e-3:
            raise RuntimeError(f"{key}: the 100 N rerun {k} differs from its 40 N run")
    print(f"  {key}: done")
    return True


# ------------------------------------------------------------------ report
def toward_base(seed: int, n: int, key: str) -> np.ndarray:
    robot = ft.layouts()[key][0]
    scen = plates(n, seed, load_info(robot + "/robot_info.json"))
    return np.array([s["class"] == "shear" and s["direction"][2] < 0 for s in scen])


def new_results(key: str, smoke: bool):
    seed, n = (SMOKE_SEED, SMOKE_N) if smoke else (SEED, N)
    out = out_dir(smoke)
    files, commits = {}, set()

    def load(name):
        p = out / f"{key}_{name}.json"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: run `python blind_test.py run --arm {key}` until it prints done")
        d = json.loads(p.read_text())
        commits.add((d["code"]["commit"][:7], d["code"]["modified"]))
        files[name] = d["finished"]
        return d["rows"]

    nocups = load("nocups")
    single = load("single")
    up = load("uncap") if (out / f"{key}_uncap.json").exists() else None
    if up is None:
        raise FileNotFoundError(f"{key}: the 100 N reruns are missing")
    res = {"nocups": [dict(picked=nocups[str(s)]["picked"], f40=nocups[str(s)]["pulloff_n"]) for s in range(n)]}
    res["single"] = []
    for s in range(n):
        r = single[str(s)]
        res["single"].append(dict(picked=r["picked"], f40=r["pulloff_n"],
                                  f100=up.get(f"single:{s}", r)["pulloff_n"]))
    res["strategy"] = {}
    for e in ERRORS:
        tries = [[] for _ in range(n)]
        j = 0
        while (out / f"{key}_e{e:+d}_a{j}.json").exists():
            for s, r in load(f"e{e:+d}_a{j}").items():
                tries[int(s)].append(r)
            j += 1
        res["strategy"][e] = {}
        for k in RULES:
            rows = []
            for s, tr in enumerate(tries):
                c = choose(tr, k)
                r = tr[c]
                rows.append(dict(picked=r["picked"], f40=r["pulloff_n"],
                                 f100=up.get(f"e{e:+d}_a{c}:{s}", r)["pulloff_n"], attempts=c + 1,
                                 moved=r["moved_rel_mm"]))
            res["strategy"][e][k] = rows
    return res, toward_base(seed, n, key), sorted(commits), files


def old_results(key: str):
    a = json.loads((OLD / f"plates_{key}_cap40_+0.json").read_text())
    b = json.loads((OLD / f"plates_{key}_cap40_-6_+6.json").read_text())
    u = json.loads((OLD / f"plates_{key}_uncap100.json").read_text())
    n = len(a["plates_rigid_single_0"])
    res = {"nocups_picked": a["no_cups_0"]["picked"]}
    res["single"] = [dict(picked=r["picked"], f40=r["pulloff_n"], f100=f)
                     for r, f in zip(a["plates_rigid_single_0"], u["per_plate_rigid_single_0"])]
    res["strategy"] = {}
    for e in ERRORS:
        src = a if e == 0 else b
        res["strategy"][e] = {}
        for k in RULES:
            rows = src["plates_strategy"][str(e)][f"need{k}"]
            f100 = u["strategy"][str(e)][f"need{k}"]["per_plate"]
            res["strategy"][e][k] = [dict(picked=r["picked"], f40=r["pulloff_n"], f100=f, attempts=r["attempts"],
                                          moved=r["moved_rel_mm"]) for r, f in zip(rows, f100)]
    return res, toward_base(ft.SEED, n, key)


def single_stats(rows, base) -> dict:
    p = np.array([r["picked"] for r in rows], float)
    f40 = np.array([r["f40"] for r in rows])
    f100 = np.array([r["f100"] for r in rows])
    return dict(picked=float(p.mean()), held1=float((f40 >= 1).mean()), mean40=float(f40.mean()),
                at_cap40=float((f40 >= CAP_N - 1e-6).mean()), mean100=float(f100.mean()),
                median100=float(np.median(f100)), p90_100=float(np.quantile(f100, 0.9)),
                at_cap100=float((f100 >= UNCAP_N - 1e-6).mean()),
                mean100_no_base_shear=float(f100[~base].mean()), median100_no_base_shear=float(np.median(f100[~base])))


def strat_stats(rows) -> dict:
    p = np.array([r["picked"] for r in rows], float)
    f40 = np.array([r["f40"] for r in rows])
    mv = np.array([r["moved"] for r in rows])
    return dict(picked=float(p.mean()), mean40=float(f40.mean()), mean100=float(np.mean([r["f100"] for r in rows])),
                attempts=float(np.mean([r["attempts"] for r in rows])), held1=float((f40 >= 1).mean()),
                picked_3mm=float(np.mean(mv < 3)), picked_10mm=float(np.mean(mv < 10)))


def boot(new: np.ndarray, old: np.ndarray, rng) -> list:
    """new, old: (errors, plates). Mean over all entries, new minus old, and a 95 %
    percentile interval; plates are resampled, a plate keeps its errors."""
    m_new = new[:, rng.integers(0, new.shape[1], (BOOT, new.shape[1]))].mean(axis=(0, 2))
    m_old = old[:, rng.integers(0, old.shape[1], (BOOT, old.shape[1]))].mean(axis=(0, 2))
    d = m_new - m_old
    return [float(new.mean() - old.mean()), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]


def report(smoke: bool):
    rng = np.random.default_rng(BOOT_SEED)
    seed = SMOKE_SEED if smoke else SEED
    out = {"seed": seed, "seed_old": ft.SEED, "arms": {}}
    for key, (counter, rule) in ARMS.items():
        try:
            new, base_new, commits, files = new_results(key, smoke)
        except FileNotFoundError as exc:
            print(f"{key}: {exc}")
            continue
        old, base_old = old_results(key)
        other = [k for k in RULES if k != rule][0]
        A = {"counter_n": counter, "rule": rule, "code": commits, "chunks_finished": [min(files.values()), max(files.values())]}
        A["nocups_picked"] = [float(np.mean([r["picked"] for r in new["nocups"]])), old["nocups_picked"]]
        A["single"] = [single_stats(new["single"], base_new), single_stats(old["single"], base_old)]
        A["strategy"] = {str(e): {str(k): [strat_stats(new["strategy"][e][k]), strat_stats(old["strategy"][e][k])]
                                  for k in RULES} for e in ERRORS}
        pick = lambda r, k: np.array([[x["picked"] for x in r["strategy"][e][k]] for e in ERRORS], float)  # noqa: E731
        logf = lambda r, k: np.array([[math.log(x["f40"] + 0.1) for x in r["strategy"][e][k]] for e in ERRORS])  # noqa: E731
        A["primary_mean_pick_diff"] = boot(pick(new, rule), pick(old, rule), rng)
        A["mean_log_pulloff_diff"] = boot(logf(new, rule), logf(old, rule), rng)
        A["mean_pick"] = [float(pick(new, rule).mean()), float(pick(old, rule).mean())]
        A["other_rule"] = other
        A["other_rule_mean_pick"] = [float(pick(new, other).mean()), float(pick(old, other).mean())]
        out["arms"][key] = A

        n_new, n_old = len(new["single"]), len(old["single"])
        print(f"\n{key}: layout {key}, counter-tension {counter:g} N, retry while fewer than {rule} cups have sealed")
        print(f"  code {', '.join(c + (' (modified)' if m else '') for c, m in commits)}; chunks finished "
              f"{A['chunks_finished'][0]} .. {A['chunks_finished'][1]}")
        print(f"  {'':<28} {'seed ' + str(seed) + f' ({n_new} plates)':<44} seed {ft.SEED} ({n_old} plates)")
        print(f"  {'no cups, aligned: picked':<28} {A['nocups_picked'][0]:<44.2f} {A['nocups_picked'][1]:.2f}")
        for lab, f in (("single try, aligned", lambda s: f"picked {s['picked']:.2f}, >= 1 N {s['held1']:.2f}, "
                                                          f"mean {s['mean40']:.2f} N (at 40 N {s['at_cap40']:.2f})"),
                       ("  with a 100 N cap", lambda s: f"mean {s['mean100']:.2f}, median {s['median100']:.2f}, "
                                                        f"p90 {s['p90_100']:.2f} N"),
                       ("  without shear to the base", lambda s: f"mean {s['mean100_no_base_shear']:.2f}, median "
                                                                 f"{s['median100_no_base_shear']:.2f} N")):
            print(f"  {lab:<28} {f(A['single'][0]):<44} {f(A['single'][1])}")
        for k in (rule, other):
            tag = "" if k == rule else f" (fewer than {k}; secondary, not used for any choice)"
            print(f"  strategy, retry while fewer than {k} sealed{tag}: picked / mean (40 N cap) / attempts")
            for e in ERRORS:
                s_new, s_old = A["strategy"][str(e)][str(k)]
                fmt = lambda s: f"{s['picked']:.2f} / {s['mean40']:5.2f} N / {s['attempts']:.2f}"  # noqa: E731
                print(f"    {e:+d} deg{'':<21} {fmt(s_new):<44} {fmt(s_old)}")
        d, lo, hi = A["primary_mean_pick_diff"]
        print(f"  PRIMARY: mean pick rate over -6/0/+6 deg: seed {seed} {A['mean_pick'][0]:.3f}, seed {ft.SEED} "
              f"{A['mean_pick'][1]:.3f}; difference {d:+.3f}, 95 % interval [{lo:+.3f}, {hi:+.3f}]")
        d, lo, hi = A["mean_log_pulloff_diff"]
        print(f"  mean log(pull-off + 0.1 N) over the errors, difference {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    (out_dir(smoke) / "report.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["run", "report"])
    ap.add_argument("--arm", choices=list(ARMS), default="t60")
    ap.add_argument("--smoke", action="store_true", help="4 development plates (seed 7), separate output")
    ap.add_argument("--budget", type=float, default=0.0, help="run: stop before a chunk that would end after this (s)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    if args.part == "report":
        report(args.smoke)
        return
    with ProcessPoolExecutor(args.workers) as pool:
        if not run_arm(pool, args.arm, args.smoke, args.budget):
            print(f"  {args.arm}: time budget reached; call again to continue")


if __name__ == "__main__":
    main()
