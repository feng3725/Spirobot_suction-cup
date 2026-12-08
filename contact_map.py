"""Where does the arm touch the object? Contact map on the links.

Runs the arm WITHOUT cups on held-out scenarios (RANDOM_TEST settings of
optimize.py) and records every arm-object contact at two moments:
    released  after release and settling (the grasp that holds the object)
    peak      the last snapshot (every 50 steps) before the object slips

Each contact point is transformed into its link's frame and scaled back to
base-unit size (link i is the base unit scaled by s_i = gamma^-(i-1)), so all
links share one geometry. The link is a hexagonal prism: hexagon in the y-z
plane (joint axis at y = 0, z = 0 and z = unit height), extruded along x.
Faces:
    inner_face   flat +y face (where the cups sit), z in [face_z0, face_z1]
    inner_lower  sloped +y face from the lower joint to the inner face
    inner_upper  sloped +y face from the inner face to the upper joint
    outer_*      the same on -y (back of the arm)
    side         the two x faces (thickness direction)
A contact is "edge" if it lies within tol of two faces.

Usage:
    python contact_map.py --n 256
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import mujoco
import numpy as np

from build_robot import load_info
from optimize import RANDOM_TEST
from pulloff_test import TestConfig, run_test
from scenarios import sample

ROBOT = "build/robot"


def faces(info):
    """Outward half-planes of the base-unit prism: (name, normal(3), offset)."""
    fy, z0, z1, H = info.face_y, info.face_z0, info.face_z1, info.unit_height
    t = info.thickness / 2
    out = [("side", np.array([1.0, 0, 0]), t), ("side", np.array([-1.0, 0, 0]), t)]
    # hexagon in (y, z), counter-clockwise
    hexa = [(0.0, 0.0), (fy, z0), (fy, z1), (0.0, H), (-fy, z1), (-fy, z0)]
    names = ["inner_lower", "inner_face", "inner_upper", "outer_upper", "outer_face", "outer_lower"]
    cy = 0.0
    cz = H / 2
    for (y0, za), (y1, zb), nm in zip(hexa, hexa[1:] + hexa[:1], names):
        n = np.array([0.0, zb - za, -(y1 - y0)])
        n /= np.linalg.norm(n)
        if n[1] * (cy - y0) + n[2] * (cz - za) > 0:
            n = -n
        out.append((nm, n, float(n[1] * y0 + n[2] * za)))
    return out


def classify(p, fcs, tol):
    dist = sorted(((float(n @ p - o), nm) for nm, n, o in fcs), reverse=True)
    (d1, n1), (d2, n2) = dist[0], dist[1]
    edge = (d1 - d2) < tol and n1 != n2
    return n1, edge, d1


def run_one(task):
    info = load_info(ROBOT + "/robot_info.json")
    sc = task["scenario"]
    cfg = replace(TestConfig(**task["test"]), obj_height_mm=sc["obj_height_mm"])
    snaps = {}

    def probe(m, d, phase, f):
        obj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object")
        rows = []
        fr = np.zeros(6)
        for i, c in enumerate(d.contact[: d.ncon]):
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if obj not in (b1, b2):
                continue
            lb = b2 if b1 == obj else b1
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, lb) or ""
            if not name.startswith("link"):
                continue
            link = int(name[4:])
            s = info.scale ** -(link - 1)
            R = d.xmat[lb].reshape(3, 3)
            pl = R.T @ (c.pos - d.xpos[lb]) * 1e3 / s
            mujoco.mj_contactForce(m, d, i, fr)
            rows.append((link, pl.tolist(), float(abs(fr[0]))))
        snaps["released" if phase == "released" else "peak"] = rows

    r = run_test(ROBOT + "/robot.xml", info, cfg, obj=sc["object"], direction=sc["direction"], probe=probe)
    return {"id": sc["id"], "object": sc["object"]["name"],
            "pulloff_n": r["max_force_n"] if r["held_to_max"] else r["pulloff_n"],
            "released": snaps.get("released", []), "peak": snaps.get("peak", [])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--pool", default="test")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--tol-mm", type=float, default=1.5, help="edge tolerance in base-unit mm")
    ap.add_argument("--out", default="build/contact_map")
    ap.add_argument("--reuse", action="store_true", help="re-analyse saved raw.json")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info = load_info(ROBOT + "/robot_info.json")

    if args.reuse:
        res = json.loads((out / "raw.json").read_text())
    else:
        scen = sample(args.n, args.seed, args.pool)
        tasks = [dict(scenario=s, test=asdict(RANDOM_TEST)) for s in scen]
        with ProcessPoolExecutor(args.workers) as ex:
            res = list(ex.map(run_one, tasks, chunksize=1))
        (out / "raw.json").write_text(json.dumps(res))

    fcs = faces(info)
    fy, z0, z1, t = info.face_y, info.face_z0, info.face_z1, info.thickness
    zc = 0.5 * (z0 + z1)
    cup_r = 0.15 * info.base_width / 2  # flush reference cup radius on the base unit
    report = {}
    for phase in ("released", "peak"):
        n_sc = sum(1 for r in res if r[phase])
        region_n, region_f = Counter(), Counter()
        link_f = defaultdict(float)
        face_pts = []
        tot_f = 0.0
        for r in res:
            for link, p, f in r[phase]:
                p = np.array(p)
                nm, edge, _ = classify(p, fcs, args.tol_mm)
                key = nm + (" (edge)" if edge else "")
                region_n[key] += 1
                region_f[key] += f
                link_f[link] += f
                tot_f += f
                if nm == "inner_face":
                    face_pts.append((p[0], p[2], f))
        fp = np.array(face_pts) if face_pts else np.zeros((0, 3))
        in_cup = ((fp[:, 0] ** 2 + (fp[:, 1] - zc) ** 2) <= cup_r ** 2) if len(fp) else np.array([])
        rep = {
            "scenarios_with_contact": n_sc,
            "contacts": int(sum(region_n.values())),
            "region_share_force": {k: v / tot_f for k, v in region_f.most_common()},
            "region_share_count": {k: v / sum(region_n.values()) for k, v in region_n.most_common()},
            "link_share_force": {k: link_f[k] / tot_f for k in sorted(link_f)},
            "inner_face_force_in_cup_footprint": float(fp[in_cup, 2].sum() / max(fp[:, 2].sum(), 1e-12)) if len(fp) else None,
        }
        if len(fp):
            zn = (fp[:, 1] - z0) / (z1 - z0)        # 0 = lower end of inner face, 1 = upper
            xn = fp[:, 0] / (t / 2)                  # -1..1 across the thickness
            w = fp[:, 2] / fp[:, 2].sum()
            rep["inner_face_z_hist"] = np.histogram(zn, bins=5, range=(0, 1), weights=w)[0].round(3).tolist()
            rep["inner_face_x_hist"] = np.histogram(xn, bins=5, range=(-1, 1), weights=w)[0].round(3).tolist()
        report[phase] = rep

        print(f"\n== {phase}: {n_sc}/{len(res)} scenarios with arm-object contact, {rep['contacts']} contacts")
        print("  share of contact normal force by region:")
        for k, v in rep["region_share_force"].items():
            print(f"    {k:<22} {v:6.1%}   (count {rep['region_share_count'][k]:5.1%})")
        ls = rep["link_share_force"]
        print("  share of force by link (1 = base, 24 = tip):")
        print("    " + "  ".join(f"{k}:{v:.0%}" for k, v in ls.items() if v >= 0.005))
        if len(fp):
            print(f"  inner face: force in the flush-ref cup footprint {rep['inner_face_force_in_cup_footprint']:.1%}")
            print(f"  inner face, along z (lower -> upper end, 5 bins): {rep['inner_face_z_hist']}")
            print(f"  inner face, across x (side -> side, 5 bins):     {rep['inner_face_x_hist']}")
    (out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
