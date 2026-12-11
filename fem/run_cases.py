"""Run a queue of FEM cases in chunks that fit the sandbox's 25-minute limit.

Each call starts or resumes up to --parallel cases, gives each a time budget
that ends before --deadline-min, starts queued cases when slots free up and
there is still enough time, and returns. Call again until all cases report
"finished". 3D cases resume from their checkpoint; axisymmetric cases are
short and simply run once (skipped when their summary exists).

Usage:
    python run_cases.py lowpre            # the low-preload active-cup set
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
OUT3D = "results/active/tilt3d"
OUTAX = "results/active/lowpre"
MESH = ["--ns", "16", "--nt", "6", "--nph", "8"]

SETS = {
    # (kind, label, args)
    # Active cup (dp 60 kPa), d = 8 mm. Preload factor 0.2 = 1.02 N (the
    # earlier baseline); in the plate grasps each cup gets only about
    # 0.2-1.3 N, i.e. a factor of about 0.02-0.25 depending on cup size.
    "lowpre": [
        ("ax", "pf0.1_flat", ["--d", "8", "--preload-factor", "0.1"]),
        ("ax", "pf0.05_flat", ["--d", "8", "--preload-factor", "0.05"]),
        ("ax", "pf0.02_flat", ["--d", "8", "--preload-factor", "0.02"]),
        ("3d", "pf0.2_th20", ["--d", "8", "--theta", "20", "--preload-factor", "0.2"]),
        ("3d", "pf0.1_th10", ["--d", "8", "--theta", "10", "--preload-factor", "0.1"]),
        # 20 deg already fails at pf 0.2, so 25 deg (pf 0.2) and 20 deg (pf 0.1)
        # were dropped; check instead whether 15 deg still seals at half preload.
        ("3d", "pf0.1_th15", ["--d", "8", "--theta", "15", "--preload-factor", "0.1"]),
    ],
}


def case_dir_3d(args) -> Path | None:
    d = float(args[args.index("--d") + 1])
    th = float(args[args.index("--theta") + 1])
    pf = float(args[args.index("--preload-factor") + 1])
    name = f"d{d:g}_th{th:g}_pf{pf:g}_m16x6x8_dp60kPa"
    return HERE / OUT3D / name


def status(kind, label, args) -> str:
    if kind == "ax":
        return "finished" if (HERE / OUTAX / f"{label}_summary.json").exists() else "new"
    p = case_dir_3d(args) / "status.json"
    if not p.exists():
        return "new"
    return json.loads(p.read_text()).get("status", "unknown")


def command(kind, label, args, budget_min, threads):
    if kind == "ax":
        (HERE / OUTAX).mkdir(parents=True, exist_ok=True)
        return [PY, "suction_cup_axisym.py", *args, "--active-dp", "60",
                "--summary", f"{OUTAX}/{label}_summary.json"]
    cmd = [PY, "suction_cup_3d.py", *args, *MESH, "--active-dp", "60", "--out", OUT3D,
           "--time-budget-min", f"{budget_min:.1f}", "--threads", str(threads)]
    if status(kind, label, args) != "new":
        cmd.append("--resume")
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", choices=list(SETS))
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--deadline-min", type=float, default=20.0)
    args = ap.parse_args()
    t0 = time.time()
    left = lambda: args.deadline_min - (time.time() - t0) / 60  # noqa: E731
    queue = [c for c in SETS[args.set] if status(*c) != "finished"]
    (HERE / OUT3D / "logs").mkdir(parents=True, exist_ok=True)
    running = []
    while queue or running:
        while queue and len(running) < args.parallel and left() > 6:
            kind, label, cargs = queue.pop(0)
            budget = left() - 2.5
            log = open(HERE / OUT3D / "logs" / f"lowpre_{label}.log", "a")
            p = subprocess.Popen(command(kind, label, cargs, budget, args.threads), cwd=HERE,
                                 stdout=log, stderr=subprocess.STDOUT)
            running.append((p, kind, label, cargs, log))
            print(f"[{(time.time() - t0) / 60:5.1f} min] start {label} (budget {budget:.1f} min)", flush=True)
        if not running:
            break
        time.sleep(5)
        for r in list(running):
            if r[0].poll() is not None:
                r[4].close()
                running.remove(r)
                print(f"[{(time.time() - t0) / 60:5.1f} min] {r[2]} -> {status(r[1], r[2], r[3])}", flush=True)
    for c in SETS[args.set]:
        print(f"  {c[1]:<14} {status(*c)}")


if __name__ == "__main__":
    main()
