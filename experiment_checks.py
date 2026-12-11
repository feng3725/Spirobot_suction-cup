"""Sensitivity checks from the project review (2026-12-10).

Suites:
  plates    plate pick-up (aligned, rigid, 192 validation plates, seed 7):
            ideal vacuum vs a shared vacuum line with per-cup orifices of
            several sizes, the rim-on-plate check, and arm gravity
  torsion   the two-cable arm's elastic layer is soft in torsion (about
            1.4x its bending stiffness for a thin strip, 4G/E with nu 0.45),
            but the simulated hinges are rigid in torsion. Adds a torsion
            hinge to every joint and reruns wrapping (256 held-out
            scenarios) and plates
  wrapgrav  wrapping with gravity on arm and object, standard arm (30 N)
            vs the wider, 1.5x stiffer arm (45 N)
Arm friction for wrapping: 0.7 (SpiRobs are printed in TPU, whose friction
is much higher than the 0.3 used earlier as a PLA-like value).

Usage: python experiment_checks.py plates|torsion|wrapgrav [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from build_robot import load_info
from calibration import CupForceModel
from flat_grasp import FlatConfig, plates, run_flat
from optimize import RANDOM_TEST, evaluate_many, transform
from scenarios import sample
from suckers import add_suckers
from vacuum import VacuumNetwork

OUT = Path("build/checks")
CAL = "calibration/active/active_fem.json"
BEST = "build/align/best.xml"
REF = "build/check4/ref.xml"
TPU_MU = 0.7
_M: dict = {}


def _run(t):
    key = t["robot_dir"]
    if key not in _M:
        _M[key] = load_info(key + "/robot_info.json")
    if "cal" not in _M:
        _M["cal"] = CupForceModel.load(CAL)
    return run_flat(t["xml"], _M[key], t["sc"], _M["cal"], fc=FlatConfig(**t["fc"]))


def plate_stats(rows):
    F = np.array([r["pulloff_n"] for r in rows])
    dp = [r["dp_press_kpa"] for r in rows if r["dp_press_kpa"] is not None]
    return dict(picked=float(np.mean([r["picked"] for r in rows])), held1=float(np.mean(F >= 1)),
                mean_f=float(F.mean()), sealed=float(np.mean([r["cups_sealed"] for r in rows])),
                dp_press=float(np.mean(dp)) if dp else None)


def run_plate_configs(pool, configs: dict, robot_dir="build/robot", n=192, seed=7) -> dict:
    info = load_info(robot_dir + "/robot_info.json")
    scen = plates(n, seed, info)
    tasks, owner = [], []
    for name, (xml, fc) in configs.items():
        for s in scen:
            tasks.append(dict(xml=xml, robot_dir=robot_dir, sc=s, fc=fc))
            owner.append(name)
    res = list(pool.map(_run, tasks, chunksize=4))
    return {name: [r for r, o in zip(res, owner) if o == name] for name in configs}


def suite_plates(pool):
    net = lambda **kw: dict(network=dict(mode="shared", **kw))  # noqa: E731
    configs = {
        "best, ideal vacuum (earlier)": (BEST, {}),
        "reference, ideal vacuum": (REF, {}),
        "best, rim check": (BEST, dict(rim_check=True)),
        "reference, rim check": (REF, dict(rim_check=True)),
        "best, arm gravity": (BEST, dict(arm_gravity=True)),
        "best, shared line, tube only": (BEST, net(orifice_mm=0.0)),
        "best, shared, orifice 0.4": (BEST, net(orifice_mm=0.4)),
        "best, shared, orifice 0.25": (BEST, net(orifice_mm=0.25)),
        "best, shared, orifice 0.15": (BEST, net(orifice_mm=0.15)),
        "best, shared, orifice 0.1": (BEST, net(orifice_mm=0.1)),
        "best, shared, orifice 0.25, 8 L/min": (BEST, net(orifice_mm=0.25, pump_q_lpm=8.0)),
    }
    res = run_plate_configs(pool, configs)
    print("plates, aligned, rigid, 192 plates: picked / >=1 N / mean pull-off / sealed cups / manifold vacuum at press")
    out = {}
    for k, rows in res.items():
        s = plate_stats(rows)
        out[k] = s
        dp = "-" if s["dp_press"] is None else f"{s['dp_press']:.0f} kPa"
        print(f"  {k:<38} {s['picked']:.2f} / {s['held1']:.2f} / {s['mean_f']:.2f} N / {s['sealed']:.1f} / {dp}")
    print("evacuation time of one sealed cup + 0.3 m of 1 mm tube to 60 kPa (manifold at target):")
    for o in (0.4, 0.25, 0.15, 0.1):
        v = VacuumNetwork(mode="shared", orifice_mm=o)
        print(f"  orifice {o} mm: 16.7 mm cup {v.evacuation_time_s(16.7):.2f} s, 4.2 mm cup {v.evacuation_time_s(4.2):.2f} s;"
              f" one open cup leaks {v.leak_lps(60) * 60:.2f} L/min")
    (OUT / "plates.json").write_text(json.dumps(dict(stats=out, rows=res), indent=1))


def add_torsion(src: str, dst: str, ratio: float = 1.4) -> None:
    src, dst = Path(src), Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in ("robot.xml", "robot_info.json", "baselink.stl"):
        shutil.copy(src / f, dst / f)
    tree = ET.parse(dst / "robot.xml")
    n = 0
    for body in tree.getroot().iter("body"):
        if not (body.get("name") or "").startswith("link"):
            continue
        kids = list(body)
        for i, j in enumerate(kids):
            if j.tag == "joint" and j.get("axis") == "1 0 0":
                t = ET.Element("joint", type="hinge", axis="0 0 1",
                               stiffness=f"{ratio * float(j.get('stiffness')):.6g}",
                               damping=j.get("damping"), range="-0.5236 0.5236")
                body.insert(i + 1, t)
                n += 1
                break
    tree.write(dst / "robot.xml", encoding="unicode")
    print(f"added {n} torsion joints (stiffness {ratio}x bending) -> {dst}")


def wrap_jobs(robot_dirs: dict, test, scen):
    return [dict(number=f"chk_{i}", layout=None, robot_dir=rd, work_dir=str(OUT), test=asdict(t),
                 scenarios=scen, calibration=None, keep_xml=True, objective="log", success_n=1.0)
            for i, (rd, t) in enumerate(zip(robot_dirs.values(), test))]


def report_wrap(names, res, ref_name):
    y0 = transform([x["pulloff_n"] for x in res[names.index(ref_name)]["scenarios"]], "log")
    print(f"  {'arm':<34} {'held':>7} {'>=1N':>5} {'mean F':>7} {'x':>6} {'away':>6} {'random':>6} {'vs ' + ref_name:>24}")
    out = {}
    for name, r in zip(names, res):
        sc = r["scenarios"]
        F = np.array([x["pulloff_n"] for x in sc])
        d = transform(F, "log") - y0
        by = {c: float(np.mean([x["pulloff_n"] for x in sc if x["direction_class"] == c])) for c in ("x", "away", "random")}
        held = sum(x["link_contacts"] > 0 for x in sc)
        out[name] = dict(held=held, success=float((F >= 1).mean()), mean_f=float(F.mean()), by=by,
                         vs_ref=[float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))])
        pv = "0" if name == ref_name else f"{d.mean():+.3f} +- {d.std(ddof=1) / math.sqrt(len(d)):.3f}"
        print(f"  {name:<34} {held:>3}/{len(sc)} {(F >= 1).mean():>5.2f} {F.mean():>7.2f} {by['x']:>6.2f} "
              f"{by['away']:>6.2f} {by['random']:>6.2f} {pv:>24}")
    return out


def suite_torsion(pool):
    add_torsion("build/robot", "build/robot_tors")
    info = load_info("build/robot/robot_info.json")
    from opt_flat import layout_of
    best_params = json.loads(Path("build/opt_flat_search/candidates.json").read_text())["old #40 (GP s0)"]
    add_suckers("build/robot_tors/robot.xml", info, layout_of(best_params), "build/robot_tors/best.xml")
    scen = sample(256, 1001, "test")
    t = replace(RANDOM_TEST, arm_friction=TPU_MU)
    dirs = {"standard, rigid in torsion": "build/robot", "standard, torsion 1.4x": "build/robot_tors"}
    res = evaluate_many(pool, wrap_jobs(dirs, [t, t], scen))
    print(f"wrapping, no cups, arm friction {TPU_MU}, 256 held-out scenarios:")
    w = report_wrap(list(dirs), res, "standard, rigid in torsion")
    pr = run_plate_configs(pool, {"best, rigid in torsion": (BEST, {}),
                                  "best, torsion 1.4x": ("build/robot_tors/best.xml", {})})
    print("plates, aligned, rigid, 192 plates: picked / >=1 N / mean pull-off")
    p = {}
    for k, rows in pr.items():
        s = plate_stats(rows)
        p[k] = s
        print(f"  {k:<30} {s['picked']:.2f} / {s['held1']:.2f} / {s['mean_f']:.2f} N")
    (OUT / "torsion.json").write_text(json.dumps(dict(wrap=w, plates=p), indent=1))


def suite_wrapgrav(pool):
    """Standard vs wider arm, both with torsion compliance, with and without gravity."""
    if not Path("build/robot_tors/robot.xml").exists():
        add_torsion("build/robot", "build/robot_tors")
    if not Path("build/robot_t30_k15_tors/robot.xml").exists():
        add_torsion("build/robot_t30_k15", "build/robot_t30_k15_tors")
    scen = sample(256, 1001, "test")
    std = replace(RANDOM_TEST, arm_friction=TPU_MU)
    wide = replace(std, wrap_ctrl=0.9)
    cases = {"standard 30 N, g = 0": ("build/robot_tors", std),
             "wide 1.5x stiff 45 N, g = 0": ("build/robot_t30_k15_tors", wide),
             "standard 30 N, gravity": ("build/robot_tors", replace(std, gravity=9.81)),
             "wide 1.5x stiff 45 N, gravity": ("build/robot_t30_k15_tors", replace(wide, gravity=9.81))}
    res = evaluate_many(pool, wrap_jobs({k: v[0] for k, v in cases.items()}, [v[1] for v in cases.values()], scen))
    print(f"wrapping, no cups, torsion 1.4x, arm friction {TPU_MU}, 256 held-out scenarios:")
    out = report_wrap(list(cases), res, "standard 30 N, g = 0")
    (OUT / "wrapgrav.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite", choices=["plates", "torsion", "wrapgrav"])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        {"plates": suite_plates, "torsion": suite_torsion, "wrapgrav": suite_wrapgrav}[args.suite](pool)


if __name__ == "__main__":
    main()
