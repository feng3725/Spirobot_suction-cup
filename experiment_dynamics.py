"""Dynamics and inertia of the arms.

The paper cuts the units' cross-section partly "to reduce the inertia, which,
in turn, provides higher flexibility for the tip motions". All other tests in
this study are quasi-static. Parts:

modes   Natural frequencies and modal damping ratios of the straight arm
        (gravity off, tendons slack): generalised eigenproblem K v = w^2 M v,
        M = mj_fullM at the straight pose, K and C the diagonal joint
        stiffness and damping (the elastic layer). A mode is a bending or a
        torsion mode by the share of its strain energy in the bending (hinge
        about x) or torsion (hinge about z) joints.
step    Curl and release of the free arm, standing vertically (base at the
        bottom, gravity on, no ground) as in the wrapping tests. Tendon 1 is
        ramped in 20 ms to the wrapping force (ctrl of final_test.ARMS),
        held 2.5 s, ramped to 0 in 20 ms, and the arm is left for 2.5 s.
        Curl angle = sum of the bending joint angles. Reported: final curl
        angle, time to 90 % of it, overshoot, time after which it stays
        within 2 %, peak tip speed; after the release, the time until the
        curl angle is below 10 % of the curled value.
shake   A picked plate while the arm base accelerates. The plate is pressed
        on and lifted as in the final plate test (rigid single try,
        aligned, counter-tension of the arm). The table is then taken out of
        collision and the base makes one acceleration pulse of amplitude A:
        ramp up in 20 ms, hold 200 ms, ramp down in 20 ms, then 0.3 s at
        rest. In the base frame this is a uniform inertial force m*A on every
        link, cup and the plate (xfrc_applied, added to their weight).
        Failure: the plate slips 10 mm relative to its sealed cups. Every
        pulse starts from the same lifted state (mj_setState), and the
        largest level that survives is found by bisection over LEVELS
        (1 ... 192 m/s^2), assuming that a plate that comes off at A also
        comes off at any larger A. Directions (plate frame): normal (the
        inertial force pulls the plate off the arm, as in a fast lift), tip
        (along the arm towards the tip), lateral (across the arm, out of the
        bending plane). The static pull-off in the same direction (force
        ramp 5 N/s on the plate only, cap 100 N) gives A_static =
        F_static / m_plate, the acceleration at which the plate would come
        off if only its own inertia loaded the cups. Surviving much less
        than A_static means the arm's own inertia (sag, bending, twist)
        peels the plate off.

Usage:
    python experiment_dynamics.py modes
    python experiment_dynamics.py step [--dt 2e-4]
    python experiment_dynamics.py shake --arm t60 [--n 96] [--dt 2e-4]
    python experiment_dynamics.py report
"""
from __future__ import annotations

import argparse
import json
import math
import os
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import scipy.linalg

from build_robot import load_info
from calibration import CupForceModel
from final_test import ARMS as FT_ARMS, CAL, SEED, TPU_MU, counter_for, flat_cfg, layouts, xml_for
from flat_grasp import FlatConfig, plates, run_flat
from optimize import RANDOM_TEST
from scene_objects import _rot

OUT = Path("build/dynamics")
# bare arms (torsion 1.4x, no cups) -> (robot dir, wrapping tendon ctrl)
BARE = {"thin": FT_ARMS["std"], "wide": FT_ARMS["wide"], "t60": FT_ARMS["t60"], "t60d": FT_ARMS["t60d"],
        "t60k5": FT_ARMS["t60k5"]}
# shake: arm name -> layout key (final_test.layouts / layouts/recommended.json)
SHAKE = {"thin": "std", "t60": "t60", "t60d": "t60d_v2"}
LEVELS = [1.0, 2.0, 3.5, 5.0, 7.5, 11.0, 17.0, 25.0, 38.0, 57.0, 85.0, 128.0, 192.0]   # m/s^2
PULSE = (0.02, 0.2, 0.02, 0.3)    # ramp up, hold, ramp down, rest (s)
DIRS = ("normal", "tip", "lateral")
FAIL_MM = 10.0


def arm_mass_g(robot_dir: str) -> float:
    m = mujoco.MjModel.from_xml_path(f"{robot_dir}/robot.xml")
    return 1e3 * float(m.body_mass[1:].sum())


def gear_n(robot_dir: str) -> float:
    m = mujoco.MjModel.from_xml_path(f"{robot_dir}/robot.xml")
    return abs(float(m.actuator_gear[0, 0]))


# ---------------------------------------------------------------- modes
def modes(robot_dir: str) -> list:
    m = mujoco.MjModel.from_xml_path(f"{robot_dir}/robot.xml")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)          # MuJoCo 4.x signature (m, d, dst)
    K = np.zeros(m.nv)
    bend = np.zeros(m.nv, bool)
    for j in range(m.njnt):
        dof = m.jnt_dofadr[j]
        K[dof] = m.jnt_stiffness[j]
        bend[dof] = abs(m.jnt_axis[j][0]) > 0.5
    C = m.dof_damping.copy()
    w2, V = scipy.linalg.eigh(np.diag(K), M)      # V is M-orthonormal
    out = []
    for i in range(len(w2)):
        v, w = V[:, i], math.sqrt(max(float(w2[i]), 0.0))
        e = K * v ** 2
        share = float(e[bend].sum() / e.sum())
        out.append(dict(f_hz=w / (2 * math.pi), zeta=float(v @ (C * v)) / (2 * w),
                        kind="bending" if share > 0.5 else "torsion", bend_share=share))
    return out


# ---------------------------------------------------------------- step
def free_arm(robot_dir: str, dt: float, gravity: float = 9.81) -> mujoco.MjModel:
    """The arm alone with the options of the wrapping tests (pulloff_test.make_scene)."""
    path = Path(robot_dir).resolve() / "robot.xml"
    root = ET.parse(path).getroot()
    root.find("compiler").set("meshdir", str(path.parent))
    opt = root.find("option")
    opt.set("timestep", f"{dt:g}")
    opt.set("integrator", "implicitfast")
    opt.set("cone", "elliptic")
    opt.set("gravity", f"0 0 {-gravity:g}")
    for g in root.iter("geom"):
        if g.get("name") == "ground":
            g.set("contype", "0")
            g.set("conaffinity", "0")
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.geom_solref[:] = [0.001, 1.0]
    m.opt.noslip_iterations = 5
    for g in range(m.ngeom):
        if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "").startswith("link"):
            m.geom_friction[g, 0] = TPU_MU
    return m


def step_task(t: dict) -> dict:
    robot_dir, ctrl, dt = t["robot"], t["ctrl"], t["dt"]
    m = free_arm(robot_dir, dt)
    d = mujoco.MjData(m)
    a1 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "act1")
    qb = np.array([m.jnt_qposadr[j] for j in range(m.njnt) if abs(m.jnt_axis[j][0]) > 0.5])
    tip = m.nbody - 1
    every = max(1, int(round(1e-3 / dt)))
    n_ramp, n_hold = int(round(0.02 / dt)), int(round(t["hold"] / dt))
    rec = {"t": [], "theta": [], "v_tip": [], "at_limit": []}
    v6 = np.zeros(6)
    k = 0

    def run(n, u):
        nonlocal k
        for i in range(n):
            d.ctrl[a1] = u(i)
            mujoco.mj_step(m, d)
            k += 1
            if k % every == 0:
                if not np.all(np.isfinite(d.qpos)):
                    raise RuntimeError("simulation diverged")
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, tip, v6, 0)
                q = d.qpos[qb]
                rec["t"].append(k * dt)
                rec["theta"].append(float(q.sum()))
                rec["v_tip"].append(float(np.linalg.norm(v6[3:])))
                rec["at_limit"].append(int(np.sum(np.abs(q) > math.radians(29.0))))

    run(n_ramp, lambda i: ctrl * (i + 1) / n_ramp)
    run(n_hold, lambda i: ctrl)
    t_rel = k * dt
    run(n_ramp, lambda i: ctrl * (1 - (i + 1) / n_ramp))
    run(n_hold, lambda i: 0.0)
    T, th, vt = (np.array(rec[x]) for x in ("t", "theta", "v_tip"))
    hold = T <= t_rel
    final = float(th[hold & (T > t_rel - 0.2)].mean())
    x = th / final
    xh, Th = x[hold], T[hold]
    out_h = np.nonzero(np.abs(xh - 1) > 0.02)[0]
    xr, Tr = x[~hold], T[~hold] - t_rel
    out_r = np.nonzero(np.abs(xr) > 0.02)[0]
    i90 = np.nonzero(xh >= 0.9)[0]
    i10 = np.nonzero(xr <= 0.1)[0]
    return dict(arm=t["arm"], dt=dt, tendon_n=ctrl * gear_n(robot_dir), mass_g=arm_mass_g(robot_dir),
                curl_deg=math.degrees(abs(final)), joints_at_limit=int(np.array(rec["at_limit"])[hold][-1]),
                t90_s=float(Th[i90[0]]) if len(i90) else None, overshoot=float(xh.max() - 1),
                settle2_s=float(Th[out_h[-1]]) if len(out_h) else 0.0, v_tip_peak=float(vt[hold].max()),
                release_t10_s=float(Tr[i10[0]]) if len(i10) else None,
                release_undershoot=float(-min(0.0, xr.min())),
                release_settle2_s=float(Tr[out_r[-1]]) if len(out_r) else 0.0,
                v_tip_peak_release=float(vt[~hold].max()))


# ---------------------------------------------------------------- shake
def profile(t: float) -> float:
    up, hold, down, _ = PULSE
    if t < up:
        return t / up
    if t < up + hold:
        return 1.0
    if t < up + hold + down:
        return (up + hold + down - t) / down
    return 0.0


def shake_hook(u, levels=LEVELS, fail_mm=FAIL_MM):
    u = np.asarray(u, float)

    def hook(m, d, step, ctx):
        dt = m.opt.timestep
        tg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_g")
        if tg >= 0:   # the table has been lowered; take it out of the way
            m.geom_contype[tg] = 0
            m.geom_conaffinity[tg] = 0
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(m.nbody)]
        idx = np.array([b for b in range(1, m.nbody) if names[b].startswith(("link", "cup")) or b == ctx["obj"]])
        base = d.xfrc_applied[idx, :3].copy()     # weights (arm gravity, plate weight)
        per = np.outer(m.body_mass[idx], u)
        tip = max((b for b in range(m.nbody) if names[b].startswith("link")), key=lambda b: int(names[b][4:]))
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        snap = np.empty(mujoco.mj_stateSize(m, spec))
        mujoco.mj_getState(m, d, snap, spec)
        p0 = ctx["anchor"](ctx["cup_bodies"]).copy()
        tip0 = d.xpos[tip].copy()
        n = int(round(sum(PULSE) / dt))
        tested = {}

        def restore():
            # cup forces live in the model (geom_adhesion), not in the state:
            # recompute contacts and cup forces for the restored state
            mujoco.mj_setState(m, d, snap, spec)
            mujoco.mj_forward(m, d)
            if ctx["derate"] is not None:
                ctx["derate"]()

        def survives(i: int) -> bool:
            A = levels[i]
            restore()
            smax = tmax = 0.0
            for k in range(n):
                d.xfrc_applied[idx, :3] = base + per * (A * profile(k * dt))
                step()
                if k % 10 == 0:
                    if not np.all(np.isfinite(d.qpos)):
                        raise RuntimeError("simulation diverged")
                    s = 1e3 * float(np.linalg.norm(ctx["anchor"](ctx["cup_bodies"]) - p0))
                    smax = max(smax, s)
                    tmax = max(tmax, 1e3 * float(np.linalg.norm(d.xpos[tip] - tip0)))
                    if s > fail_mm:
                        break
            tested[A] = dict(a=A, max_slip_mm=round(smax, 2), max_tip_mm=round(tmax, 1),
                             sealed=int(ctx["state"]["n"]))
            return smax <= fail_mm

        lo, hi = -1, len(levels)          # levels[lo] survives, levels[hi] fails
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if survives(mid):
                lo = mid
            else:
                hi = mid
        restore()
        return {"shake": dict(survived_a=levels[lo] if lo >= 0 else 0.0,
                              fail_a=levels[hi] if hi < len(levels) else None,
                              levels=[tested[a] for a in sorted(tested)])}
    return hook


_C: dict = {}


def shake_task(t: dict) -> dict:
    if t["robot"] not in _C:
        _C[t["robot"]] = load_info(t["robot"] + "/robot_info.json")
    if "cal" not in _C:
        _C["cal"] = CupForceModel.load(CAL)
    sc = t["sc"]
    R = _rot(sc["object"]["quat"])
    u = {"normal": R[:, 1], "tip": R[:, 2], "lateral": R[:, 0]}[t["dir"]]
    test = replace(RANDOM_TEST, wrap_ctrl=0.0, arm_friction=TPU_MU, max_force=100.0, timestep=t["dt"])
    fc = FlatConfig(**t["fc"])
    base = dict(id=sc["id"], dir=t["dir"], mass_g=sc["object"]["mass_g"])
    if t["mode"] == "static":
        r = run_flat(t["xml"], _C[t["robot"]], dict(sc, direction=[float(v) for v in u]), _C["cal"], test=test, fc=fc)
        return dict(base, picked=r["picked"], static_n=r["pulloff_n"], sealed=r["cups_sealed_lift"])
    r = run_flat(t["xml"], _C[t["robot"]], sc, _C["cal"], test=test, fc=fc, after_lift=shake_hook(u))
    return dict(base, picked=r["picked"], sealed=r["cups_sealed_lift"], **(r.get("shake") or {}))


def part_shake(pool, arm: str, n: int, dt: float):
    key = SHAKE[arm]
    robot = layouts()[key][0]
    xml = xml_for(key)
    scen = plates(n, SEED, load_info(robot + "/robot_info.json"))
    fc = flat_cfg(counter_for(key))
    tasks = [dict(xml=xml, robot=robot, sc=s, dir=dr, mode=mode, fc=fc, dt=dt)
             for mode in ("shake", "static") for dr in DIRS for s in scen]
    res = list(pool.map(shake_task, tasks, chunksize=1))
    k = len(DIRS) * n
    rows = [dict(sh, static_n=st["static_n"], static_picked=st["picked"]) for sh, st in zip(res[:k], res[k:])]
    out = dict(arm=arm, layout=key, n=n, dt=dt, levels=LEVELS, pulse=PULSE, counter_n=fc["counter_tendon_n"],
               rows=rows)
    path = OUT / f"shake_{arm}_dt{dt:g}_n{n}.json"
    path.write_text(json.dumps(out, indent=1))
    report_shake(out)


SURVIVE_AT = (2.0, 5.0, 11.0, 25.0, 57.0)


def report_shake(out: dict):
    print(f"\nshake, {out['arm']} arm (layout {out['layout']}), {out['n']} plates (seed {SEED}), "
          f"timestep {out['dt'] * 1e3:g} ms; pulse {out.get('pulse', PULSE)} s; levels {out['levels'][0]:g}-"
          f"{out['levels'][-1]:g} m/s^2")
    print(f"  {'direction':<8} {'picked':>6}  survive >= " + " / ".join(f"{a:g}" for a in SURVIVE_AT)
          + f" m/s^2   median survived   median A_static   median tip motion at the survived level")
    for dr in DIRS:
        rs = [r for r in out["rows"] if r["dir"] == dr and r["picked"]]
        if not rs:
            continue
        surv = np.array([r["survived_a"] for r in rs])
        shares = " / ".join(f"{np.mean(surv >= a - 1e-6):.2f}" for a in SURVIVE_AT)
        a_st = np.array([r["static_n"] / (r["mass_g"] * 1e-3) for r in rs])
        tipm = [next((x["max_tip_mm"] for x in r["levels"] if x["a"] == r["survived_a"]), 0.0) for r in rs]
        print(f"  {dr:<8} {len(rs):>6}  {shares:<34} {np.median(surv):>8.1f} m/s^2   {np.median(a_st):>8.0f} m/s^2"
              f"   {np.median(tipm):>6.1f} mm")


# ---------------------------------------------------------------- report
def report():
    p = OUT / "modes.json"
    if p.exists():
        res = json.loads(p.read_text())
        print("\nmodes of the straight arm (gravity off, tendons slack): frequency Hz (damping ratio)")
        for arm, r in res.items():
            b = [x for x in r["modes"] if x["kind"] == "bending"][:3]
            t = [x for x in r["modes"] if x["kind"] == "torsion"][:2]
            fmt = lambda xs: ", ".join(f"{x['f_hz']:.2f} ({x['zeta']:.2f})" for x in xs)  # noqa: E731
            print(f"  {arm:<6} {r['mass_g']:>5.0f} g   bending {fmt(b)}   torsion {fmt(t)}")
    for p in sorted(OUT.glob("step_dt*.json")):
        res = json.loads(p.read_text())
        print(f"\nstep response, {p.stem}: tendon ramped to the wrapping force in 20 ms, vertical arm, gravity on")
        print(f"  {'arm':<6} {'mass':>6} {'tendon':>6} {'curl':>6} {'limits':>6} {'t90':>6} {'over':>6} "
              f"{'settle':>6} {'v_tip':>6} | release: {'t10':>6} {'under':>6} {'settle':>6} {'v_tip':>6}")
        for r in res:
            f = lambda v, s="{:.3f}": "-" if v is None else s.format(v)  # noqa: E731
            print(f"  {r['arm']:<6} {r['mass_g']:>5.0f}g {r['tendon_n']:>5.0f}N {r['curl_deg']:>5.0f}d "
                  f"{r['joints_at_limit']:>6} {f(r['t90_s']):>6} {r['overshoot']:>6.3f} {r['settle2_s']:>6.3f} "
                  f"{r['v_tip_peak']:>5.2f}  |          {f(r['release_t10_s']):>6} {r['release_undershoot']:>6.3f} "
                  f"{r['release_settle2_s']:>6.3f} {r['v_tip_peak_release']:>6.2f}")
    for p in sorted(OUT.glob("shake_*.json")):
        report_shake(json.loads(p.read_text()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["modes", "step", "shake", "report"])
    ap.add_argument("--arm", default="t60", help="shake: " + ", ".join(SHAKE))
    ap.add_argument("--arms", nargs="+", default=list(BARE), help="step / modes")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--dt", type=float, default=2e-4)
    ap.add_argument("--hold", type=float, default=2.5)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.part == "modes":
        res = {a: dict(mass_g=arm_mass_g(BARE[a][0]), modes=modes(BARE[a][0])) for a in args.arms}
        (OUT / "modes.json").write_text(json.dumps(res, indent=1))
        report()
        return
    if args.part == "report":
        report()
        return
    with ProcessPoolExecutor(args.workers) as pool:
        if args.part == "step":
            tasks = [dict(arm=a, robot=BARE[a][0], ctrl=BARE[a][1], dt=args.dt, hold=args.hold) for a in args.arms]
            res = list(pool.map(step_task, tasks))
            (OUT / f"step_dt{args.dt:g}.json").write_text(json.dumps(res, indent=1))
            report()
        else:
            part_shake(pool, args.arm, args.n, args.dt)


if __name__ == "__main__":
    main()
