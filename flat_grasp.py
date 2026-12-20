"""Pick a flat plate off a table by pressing the arm onto it.

Replaces the earlier "2 N external force" press (experiment_flat.py).

Scene: the arm is fixed (tendons slack). The plate lies on a table; both are
tilted to follow the taper of the straight arm, so the plate faces the inner
faces of the base links. Gravity acts on the plate only, pointing from the
arm towards the table (as when the arm comes down onto a table from above);
it is applied as a force m*g on the plate so the light arm does not sag.
The table moves on a slide joint along the plate normal, driven by a
position actuator whose force is limited to press_n + plate weight. By
relativity this is the arm pressing down onto the plate with press_n.

Phases:
1. settle 0.1 s (plate resting on the table, 5 mm from the arm)
2. approach: the table moves towards the arm at 50 mm/s by gap + 4 mm;
   once the plate touches the arm the actuator force saturates, so the arm
   is pressed with press_n
3. hold the press 0.3 s
4. lift: the table retracts 20 mm at 50 mm/s, then 0.5 s hold. The plate now
   hangs on the cups under its own weight. "picked" = it moved < 5 mm.
5. pull: an extra force rising at 5 N/s (on top of the weight) in the
   scenario direction; pull-off = extra force at 10 mm slip (0 if not picked)

Cup forces are derated per contact (angle, curvature) as in pulloff_test.py.

Optional realism switches (FlatConfig, all off by default so earlier results
reproduce):
- rim_check: a touching cup only seals if rays cast along its axis from
  rim_points points on its rim all hit the plate (catches cups hanging over
  a plate edge).
- network: a vacuum.VacuumNetwork. Cups that have not sealed leak through
  their restrictor into the shared manifold; every sealed cup's force is
  scaled by the cup force at the resulting manifold vacuum.
- arm_gravity: the links and cups get their weight along the plate normal
  (the arm lies horizontally above the table).
"cups_sealed" counts touching cups that hold a non-zero force; the wrist lock
uses it (a vacuum sensor sees seals, not contacts).

Switches added on 2026-12-18 (FlatConfig, all off by default): gas dynamics of
the supply (vac_dynamics, valve, orifice_tol_mm, lip_frac_range, dead_cups), a
seal count from the flow meter or the manifold vacuum with noise (sensor), an
imperfect wrist lock (lock_delay_s, lock_backlash_deg), seal loss after lip
slip (seal_slip_mm); cable friction on the counter-tension cable through
TestConfig.capstan_mu (capstan.py).
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np

import zlib

from calibration import CupForceModel
from optimize import RANDOM_TEST
from pulloff_test import make_scene
from scene_objects import _rot
from vacuum import VacuumDynamics, VacuumNetwork, cup_volume_l, force_ratio

OBJECT_GROUP = 4   # geom group of the plate, used to restrict rim rays

TABLE_BIT = 4
BASE_TEST = replace(RANDOM_TEST, wrap_ctrl=0.0, arm_friction=0.3, max_force=20.0)


@dataclass
class FlatConfig:
    gap_mm: float = 5.0
    approach_mm_s: float = 50.0
    overshoot_mm: float = 4.0
    press_hold_s: float = 0.3
    retract_mm: float = 20.0
    lift_hold_s: float = 0.5
    attach_tol_mm: float = 5.0
    g: float = 9.81
    table_kp: float = 3000.0
    table_damping: float = 30.0
    table_mass_kg: float = 0.5
    # Passive compliant wrist: the table may rotate about the joint axis (x)
    # around a pivot behind the plate centre, with this stiffness (N*m/rad).
    # 0 = rigid. Stands in for a compliant wrist on the real arm.
    wrist_k: float = 0.0
    wrist_range_deg: float = 15.0
    # Lock the wrist once this many cups touch the plate (0 = never). Locking
    # = the wrist spring becomes lock_k and its rest angle the current angle,
    # like a brake engaged when the vacuum sensor reports a seal.
    lock_after_cups: int = 0
    lock_k: float = 50.0
    rim_check: bool = False
    rim_points: int = 12
    network: VacuumNetwork | dict | None = None
    arm_gravity: bool = False
    # Measure "picked" (lift) and slip (pull) relative to the cups that had
    # sealed, instead of in the world frame. In the world frame, bending of
    # the soft arm under the plate weight or the pull counts as slip.
    relative: bool = False
    # Constant pull on tendon 2 (the side away from the plate), in newtons, to
    # bend the arm back against its own sag. 0 = both tendons slack.
    counter_tendon_n: float = 0.0
    # The arm base is fixed, so the ground plane is not needed. With it, a
    # plate pulled down along the arm can come to rest on the ground and look
    # held. True keeps it (earlier runs).
    keep_ground: bool = True
    # ---- realism switches added 2026-12-18 (all off by default) ----
    # Gas dynamics of the supply (vacuum.VacuumDynamics; needs a "shared"
    # network): every cup's own vacuum rises through its orifice after it
    # seals, and its force follows that vacuum instead of the steady manifold
    # value. tube from the cup to the orifice block at the arm base; manifold
    # volume behind the orifices.
    vac_dynamics: bool = False
    manifold_l: float = 0.01
    valve: bool = False                  # self-sealing valves instead of orifices (vac_dynamics)
    valve_open_on: str = "contact"       # "contact": opens when the cup is pressed on (Kessens type);
                                         # "seal": only once sealed (upper bound, like per-cup switched lines)
    orifice_tol_mm: float = 0.0          # per-cup orifice diameter uniform in +- tol (vac_dynamics)
    lip_frac_range: tuple | None = None  # per-cup lip leak, uniform in this range x orifice conductance
    dead_cups: int = 0                   # cups with a clogged restrictor (random per plate)
    # Seal count used by the wrist lock and the retry rule: "ideal" (every
    # cup that holds force, the earlier model), "flow" (from the flow meter:
    # N - Q / q_open) or "pressure" (from the manifold vacuum and the steady
    # curve dp(n)). The gas signals need vac_dynamics. Noise: AR(1) with
    # time constant sensor_tau_s, after a first-order filter of the same
    # time constant; a count counts from k - 0.5 on.
    sensor: str = "ideal"
    sensor_noise: float = 0.0            # L/min ("flow") or kPa ("pressure"), filtered signal
    sensor_tau_s: float = 0.05
    # Imperfect lock: delay from the trigger to the engagement, free play
    # (dead zone) around the angle at engagement; lock_k is the stiffness
    # outside the free play.
    lock_delay_s: float = 0.0
    lock_backlash_deg: float = 0.0
    # Shear-induced loss of seal: from the lift on, a sealed cup whose lip has
    # slid more than seal_slip_mm over the plate (tangential displacement of
    # the plate relative to the cup since the lift, or since the cup sealed)
    # loses its seal for the rest of the run (0 = off). Stands in for the lip
    # lifting on one side under shear, which the rigid one-point cup cannot
    # show. (A criterion on the cup contact's shear/normal force ratio was
    # tried first and dropped: most of the suction reaction goes through the
    # unit faces, so the cup contact carries ~1 N and the ratio trips on
    # contact transients.)
    seal_slip_mm: float = 0.0
    seed: int = 0                        # for the random per-plate choices above

    def __post_init__(self):
        if isinstance(self.network, dict):
            self.network = VacuumNetwork(**self.network)
        if self.lip_frac_range is not None:
            self.lip_frac_range = tuple(self.lip_frac_range)


def face_y_fn(info):
    bases, z0 = [], 0.0
    for i in range(info.num_units):
        s = info.scale ** -i
        bases.append((z0, s))
        z0 += info.unit_height * s * 1e-3

    def f(z):
        s = next((s for zb, s in reversed(bases) if z >= zb), 1.0)
        return info.face_y * s * 1e-3
    return f


def taper_angle(info) -> float:
    zs, ys, z = [], [], 0.0
    for i in range(6):
        s = info.scale ** -i
        zs.append(z + 0.5 * (info.face_z0 + info.face_z1) * s)
        ys.append(info.face_y * s)
        z += info.unit_height * s
    return float(math.atan(-np.polyfit(zs, ys, 1)[0]))


def plates(n: int, seed: int, info, tilt_err_deg: float = 0.0) -> list:
    """Random plates and pull directions (world vectors).

    tilt_err_deg: the plate (and table) is rotated this much more than the arm
    taper about the joint axis, i.e. the arm meets the plate misaligned.
    Positive = the plate's distal end leans towards the arm."""
    rng = np.random.default_rng(seed)
    phi = taper_angle(info) + math.radians(tilt_err_deg)
    quat = [math.cos(phi / 2), math.sin(phi / 2), 0.0, 0.0]
    R = _rot(quat)
    out = []
    for i in range(n):
        L, W, T = rng.uniform(60, 150), rng.uniform(40, 120), rng.uniform(2, 6)
        mass = 1200 * L * W * T * 1e-9 * 1e3
        lo, hi = L / 2 + 5, max(L / 2 + 5, 245 - L / 2)
        k = rng.choice(3, p=[0.4, 0.4, 0.2])
        if k == 0:
            v, cls = np.array([0.0, 1.0, 0.0]), "normal"
        elif k == 1:
            v, cls = np.array([0.0, 0.0, float(rng.choice([-1.0, 1.0]))]), "shear"
        else:
            v = rng.normal(size=3)
            v[1] = abs(v[1])
            v, cls = v / np.linalg.norm(v), "random"
        obj = {"kind": "box", "size_mm": [W, T, L], "name": f"plate_{i}", "mass_g": round(mass, 2),
               "friction": round(float(rng.uniform(0.3, 0.6)), 3), "quat": quat,
               "x_offset_mm": round(float(rng.uniform(-10, 10)), 2)}
        out.append({"id": f"plate{seed}_{i}", "object": obj, "class": cls,
                    "direction": [float(x) for x in R @ v],
                    "press_n": round(float(rng.uniform(1.0, 4.0)), 2),
                    "obj_height_mm": round(float(rng.uniform(lo, hi)), 2)})
    return out


def run_flat(robot_xml, info, sc: dict, force_model: CupForceModel | None = None,
             test=BASE_TEST, fc: FlatConfig = FlatConfig(), probe=None, after_lift=None) -> dict:
    """One press-lift-pull run. Optional hooks (both None by default):
    probe(m, d, phase, f, ctx) is called every 50 steps of the pull;
    after_lift(m, d, step, ctx) replaces the pull once the plate is picked and
    returns a dict that is added to the result (the pull-off is then 0).
    ctx: dict with the plate body id, plate normal n, plate weight, the bodies
    of the sealed cups, an anchor() function (plate position relative to those
    bodies) and the current number of sealed cups."""
    spec = sc["object"]
    R = _rot(spec["quat"])
    n = R[:, 1]                                   # plate normal, away from the arm
    mass = spec["mass_g"] * 1e-3
    weight = mass * fc.g
    f_act = sc["press_n"] + weight
    T = spec["size_mm"][1] * 1e-3
    cfg = replace(test, obj_height_mm=sc["obj_height_mm"], obj_gap_mm=fc.gap_mm)

    def extra(root, pos):
        for g in root.iter("geom"):
            if g.get("name") == "ground" and not fc.keep_ground:
                g.set("contype", "0")
                g.set("conaffinity", "0")
            if (g.get("name") or "").startswith("object_g"):
                c = int(g.get("contype")) | TABLE_BIT
                g.set("contype", str(c))
                g.set("conaffinity", str(c))
                g.set("group", str(OBJECT_GROUP))
        tpos = np.asarray(pos) + n * (T / 2 + 0.005)
        tb = ET.SubElement(root.find("worldbody"), "body", name="table",
                           pos=" ".join(f"{v:.9g}" for v in tpos),
                           quat=" ".join(f"{v:.9g}" for v in spec["quat"]))
        ET.SubElement(tb, "joint", name="table_slide", type="slide", axis="0 1 0",
                      damping=f"{fc.table_damping:g}")
        if fc.wrist_k > 0:
            ET.SubElement(tb, "joint", name="table_wrist", type="hinge", axis="1 0 0",
                          stiffness=f"{fc.wrist_k:g}", damping=f"{0.05 * fc.wrist_k:g}",
                          range=f"{-math.radians(fc.wrist_range_deg):.6g} {math.radians(fc.wrist_range_deg):.6g}")
        hx = spec["size_mm"][0] * 5e-4 + 0.02
        hz = spec["size_mm"][2] * 5e-4 + 0.02
        ET.SubElement(tb, "geom", name="table_g", type="box", size=f"{hx:.6g} 0.005 {hz:.6g}",
                      mass=f"{fc.table_mass_kg:g}", contype=str(TABLE_BIT), conaffinity=str(TABLE_BIT),
                      condim="3", friction="0.8 0.005 0.0001", rgba=".6 .5 .4 1")
        act = root.find("actuator")
        if act is None:
            act = ET.SubElement(root, "actuator")
        ET.SubElement(act, "position", name="table_act", joint="table_slide", kp=f"{fc.table_kp:g}",
                      ctrlrange="-0.1 0.1", forcelimited="true", forcerange=f"{-f_act:.6g} {f_act:.6g}")

    m = make_scene(robot_xml, cfg, face_y_fn(info), spec, extra=extra)
    d = mujoco.MjData(m)
    dt = m.opt.timestep
    obj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object")
    tact = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "table_act")
    obj_geoms = {i for i in range(m.ngeom) if m.geom_bodyid[i] == obj}
    cup_geoms = sorted(i for i in range(m.ngeom)
                       if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").endswith("_c"))
    cup_d = {g: 2e3 * m.geom_size[g, 0] for g in cup_geoms}
    if force_model is not None:
        for g in cup_geoms:
            m.geom_adhesion[g] = force_model.f0(cup_d[g])

    def cup_contacts():
        out = {}
        for c in d.contact[: d.ncon]:
            if c.geom1 in obj_geoms and c.geom2 in cup_geoms:
                out.setdefault(c.geom2, c)
            elif c.geom2 in obj_geoms and c.geom1 in cup_geoms:
                out.setdefault(c.geom1, c)
        return out

    cup_body = {g: m.geom_bodyid[g] for g in cup_geoms}
    cup_lip = {}
    for g in cup_geoms:
        vis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM,
                                mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)[:-2] + "_v")
        cup_lip[g] = 2 * float(m.geom_size[vis, 1]) if vis >= 0 else 0.0
    gmask = np.zeros(6, dtype=np.uint8)
    gmask[OBJECT_GROUP] = 1
    gid = np.zeros(1, dtype=np.int32)
    state = {"n": 0, "dp": None, "seen": {}}

    def anchor(bodies) -> np.ndarray:
        """Plate position relative to the mean position of the given cup bodies."""
        if not bodies:
            return d.xpos[obj].copy()
        return d.xpos[obj] - np.mean([d.xpos[b] for b in bodies], axis=0)

    def rim_on_object(g) -> bool:
        b = cup_body[g]
        Rb = d.xmat[b].reshape(3, 3)
        ax, e1, e2 = Rb[:, 1].copy(), Rb[:, 0], Rb[:, 2]
        r = cup_d[g] * 5e-4
        reach = 0.002 + cup_lip[g] + r * math.tan(math.radians(30)) + 0.0005
        for k in range(fc.rim_points):
            phi = 2 * math.pi * k / fc.rim_points
            p = d.xpos[b] + r * (math.cos(phi) * e1 + math.sin(phi) * e2) - 0.002 * ax
            dist = mujoco.mj_ray(m, d, p, ax, gmask, 1, -1, gid)
            if not 0 <= dist <= reach:
                return False
        return True

    # ---- realism switches (FlatConfig, 2026-12-18); all off = the earlier model
    rng = np.random.default_rng(zlib.crc32(f"{fc.seed}:{sc['id']}".encode()))
    n_cups = len(cup_geoms)
    dead = set()
    if fc.dead_cups > 0 and n_cups:
        dead = {cup_geoms[i] for i in rng.choice(n_cups, min(fc.dead_cups, n_cups), replace=False)}
    dyn = None
    if fc.vac_dynamics and n_cups:
        if fc.network is None or fc.network.mode != "shared":
            raise ValueError("vac_dynamics needs a shared vacuum network")
        mujoco.mj_forward(m, d)
        tube = [float(d.xpos[cup_body[g]][2]) + 0.05 for g in cup_geoms]   # along the arm to the base, + 5 cm
        c_scale = None
        if fc.orifice_tol_mm > 0:
            d0 = fc.network.orifice_mm
            c_scale = ((d0 + rng.uniform(-fc.orifice_tol_mm, fc.orifice_tol_mm, n_cups)) / d0) ** 2
        lip = None if fc.lip_frac_range is None else rng.uniform(*fc.lip_frac_range, n_cups)
        dyn = VacuumDynamics(fc.network, [cup_volume_l(cup_d[g], t, fc.network.tube_id_mm)
                                          for g, t in zip(cup_geoms, tube)],
                             manifold_l=fc.manifold_l, valve=fc.valve, lip_frac=lip,
                             clogged=[g in dead for g in cup_geoms], c_scale=c_scale)
    elif fc.sensor != "ideal":
        raise ValueError(f"sensor {fc.sensor!r} needs vac_dynamics")
    if fc.sensor == "pressure":
        dp_curve = np.array([fc.network.manifold_dp(n_cups - k, k) for k in range(n_cups + 1)])
        n_reg = int(np.argmax(dp_curve >= fc.network.target_dp_kpa - 1e-6)) if dp_curve[-1] >= \
            fc.network.target_dp_kpa - 1e-6 else n_cups
    peel = {"on": False, "cups": set(), "ref": {}}
    sens = {"t": None, "filt": None, "noise": 0.0, "est": 0.0}

    def sensor_count(n_true: int) -> int:
        if fc.sensor == "ideal":
            return n_true
        sig = dyn.q_meter * 60.0 if fc.sensor == "flow" else dyn.manifold_dp_kpa()
        h = 0.0 if sens["t"] is None else max(0.0, d.time - sens["t"])
        sens["t"] = d.time
        a = math.exp(-h / fc.sensor_tau_s) if fc.sensor_tau_s > 0 else 0.0
        sens["filt"] = sig if sens["filt"] is None else a * sens["filt"] + (1 - a) * sig
        if fc.sensor_noise > 0:
            sens["noise"] = a * sens["noise"] + math.sqrt(1 - a * a) * fc.sensor_noise * rng.standard_normal()
        meas = sens["filt"] + sens["noise"]
        if fc.sensor == "flow":
            est = n_cups - meas / (dyn.q_open_nominal() * 60.0)
        else:
            est = float(np.interp(meas, dp_curve[: n_reg + 1], np.arange(n_reg + 1)))
        sens["est"] = est
        return int(min(n_cups, max(0, math.floor(est + 0.5))))

    def derate():
        seen = {}
        pressed = set()
        for ci in range(d.ncon):
            c = d.contact[ci]
            if c.geom1 in obj_geoms and c.geom2 in cup_geoms:
                g = c.geom2
            elif c.geom2 in obj_geoms and c.geom1 in cup_geoms:
                g = c.geom1
            else:
                continue
            if c.dist < 0:
                pressed.add(g)
            if g in seen:
                continue
            axis = d.xmat[cup_body[g]].reshape(3, 3)[:, 1]
            theta = math.degrees(math.acos(min(1.0, abs(float(axis @ c.frame[:3])))))
            f = float(force_model.force(cup_d[g], theta, 0.0))  # plates are flat
            if f > 0 and fc.rim_check and not rim_on_object(g):
                f = 0.0
            if f > 0 and g in dead and dyn is None:
                f = 0.0
            if f > 0 and peel["on"] and fc.seal_slip_mm > 0:
                if g not in peel["cups"]:
                    Rp = d.xmat[obj].reshape(3, 3)
                    rel = Rp.T @ (d.xpos[cup_body[g]] - d.xpos[obj])     # cup position in the plate frame
                    ref = peel["ref"].setdefault(g, rel)
                    if math.hypot(rel[0] - ref[0], rel[2] - ref[2]) > fc.seal_slip_mm * 1e-3:
                        peel["cups"].add(g)
                if g in peel["cups"]:
                    f = 0.0
            seen[g] = f
        n_sealed = sum(1 for f in seen.values() if f > 0)
        if dyn is not None:
            sealed = np.array([seen.get(g, 0.0) > 0 for g in cup_geoms])
            if fc.valve and fc.valve_open_on == "seal":
                touching = sealed
            else:
                touching = np.array([g in pressed for g in cup_geoms])
            h = 0.0 if state.get("t_vac") is None else max(0.0, d.time - state["t_vac"])
            state["t_vac"] = d.time
            dyn.advance(h, sealed, touching, sub_dt=max(h, 1e-4))
            dpc = dyn.cup_dp_kpa()
            state["dp"] = dyn.manifold_dp_kpa()
            state["n_true"] = n_sealed
            state["n"] = sensor_count(n_sealed)
            state["seen"] = seen
            for i, g in enumerate(cup_geoms):
                fg = seen.get(g, 0.0)
                m.geom_adhesion[g] = fg * force_ratio(dpc[i]) if fg > 0 else 0.0
            return seen
        ratio = 1.0
        if fc.network is not None:
            dp = fc.network.manifold_dp(len(cup_geoms) - n_sealed, n_sealed)
            ratio = force_ratio(dp)          # calibration is at 60 kPa
            state["dp"] = dp
        state["n"] = n_sealed
        state["n_true"] = n_sealed
        state["seen"] = seen
        for g in cup_geoms:
            m.geom_adhesion[g] = seen.get(g, force_model.f0(cup_d[g])) * ratio
        return seen

    cap2 = None
    if fc.counter_tendon_n > 0:
        a2 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "act2")
        if cfg.capstan_mu > 0:
            from capstan import Capstan
            cap2 = Capstan(m, "tendon2", cfg.capstan_mu, cfg.capstan_delta_mm * 1e-3)
            cap_every = max(1, int(cfg.capstan_every))
        else:
            d.ctrl[a2] = fc.counter_tendon_n / abs(float(m.actuator_gear[a2, 0]))
    if fc.arm_gravity:
        for b in range(1, m.nbody):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if nm.startswith("link") or nm.startswith("cup"):
                d.xfrc_applied[b, :3] = m.body_mass[b] * fc.g * n

    step_no = [0]
    wj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "table_wrist")
    locked = [None]
    trig = [None]
    play = {"q": None}                    # engaged lock with free play: angle at engagement

    def step():
        if force_model is not None and step_no[0] % 10 == 0:
            derate()
        if wj >= 0 and fc.lock_after_cups > 0 and locked[0] is None and step_no[0] % 10 == 0:
            if trig[0] is None and state["n"] >= fc.lock_after_cups:
                trig[0] = step_no[0] * dt
            if trig[0] is not None and step_no[0] * dt >= trig[0] + fc.lock_delay_s - 1e-12:
                qa = m.jnt_qposadr[wj]
                if fc.lock_backlash_deg > 0:
                    play["q"] = float(d.qpos[qa])
                else:
                    m.qpos_spring[qa] = d.qpos[qa]
                    m.jnt_stiffness[wj] = fc.lock_k
                    m.dof_damping[m.jnt_dofadr[wj]] = 0.05 * fc.lock_k
                locked[0] = step_no[0] * dt
        if cap2 is not None and step_no[0] % cap_every == 0:
            cap2.apply(m, d, fc.counter_tendon_n)
        if play["q"] is not None:
            qa, va = m.jnt_qposadr[wj], m.jnt_dofadr[wj]
            e = float(d.qpos[qa]) - play["q"]
            b = math.radians(fc.lock_backlash_deg)
            d.qfrc_applied[va] = (-fc.lock_k * (e - math.copysign(b, e)) - 0.05 * fc.lock_k * float(d.qvel[va])
                                  if abs(e) > b else 0.0)
        step_no[0] += 1
        mujoco.mj_step(m, d)

    d.xfrc_applied[obj, :3] = weight * n
    for _ in range(int(0.1 / dt)):
        step()
    v = fc.approach_mm_s * 1e-3
    dist = (fc.gap_mm + fc.overshoot_mm) * 1e-3
    k_ap = int(dist / v / dt)
    for k in range(k_ap):
        d.ctrl[tact] = -v * dt * (k + 1)
        step()
    for _ in range(int(fc.press_hold_s / dt)):
        step()
    cups_pressed = len(cup_contacts())
    cups_sealed, dp_press = state["n"], state["dp"]   # from the last derate (<= 2 ms old)
    sealed_true_press = state.get("n_true", cups_sealed)
    est_press = sens["est"] if fc.sensor != "ideal" else None
    peel["on"] = True
    press_force = -float(d.actuator_force[tact]) - weight
    p_press = d.xpos[obj].copy()
    b_press = [cup_body[g] for g, f in state["seen"].items() if f > 0]
    a_press = anchor(b_press)
    c0 = float(d.ctrl[tact])
    k_re = int((dist + fc.retract_mm * 1e-3) / v / dt)
    for k in range(k_re):
        d.ctrl[tact] = c0 + v * dt * (k + 1)
        step()
    for _ in range(int(fc.lift_hold_s / dt)):
        step()
    moved = 1e3 * float(np.linalg.norm(d.xpos[obj] - p_press))
    moved_rel = 1e3 * float(np.linalg.norm(anchor(b_press) - a_press))
    picked = (moved_rel if fc.relative else moved) < fc.attach_tol_mm
    held = derate() if force_model is not None else {}
    cups_attached = len(cup_contacts())
    cups_sealed_lift, dp_lift = state["n"], state["dp"]
    factor = (float(np.mean([held[g] / force_model.f0(cup_d[g]) for g in held]))
              if held else None)

    pull = 0.0
    arm_defl = 0.0
    extra_out = {}
    if picked:
        u = np.asarray(sc["direction"], float)
        b_pull = [cup_body[g] for g, f in held.items() if f > 0] if fc.relative else []
        ctx = dict(obj=obj, n=n, weight=weight, cup_bodies=b_pull, anchor=anchor, state=state,
                   cup_geoms=cup_geoms, obj_geoms=obj_geoms, direction=u,
                   derate=derate if force_model is not None else None)
        if after_lift is not None:
            extra_out = after_lift(m, d, step, ctx)
        else:
            p0 = anchor(b_pull)
            w0 = d.xpos[obj].copy()
            f = 0.0
            k = 0
            while f < cfg.max_force:
                f += cfg.force_rate * dt
                d.xfrc_applied[obj, :3] = weight * n + f * u
                step()
                k += 1
                if probe is not None and k % 50 == 0:
                    probe(m, d, "pull", f, ctx)
                if not np.all(np.isfinite(d.qpos)):
                    raise RuntimeError("simulation diverged")
                if 1e3 * np.linalg.norm(anchor(b_pull) - p0) > cfg.slip_mm:
                    break
            pull = f
            arm_defl = 1e3 * float(np.linalg.norm(d.xpos[obj] - w0))
    return {**extra_out, "id": sc["id"], "class": sc["class"], "picked": bool(picked), "pulloff_n": round(pull, 3),
            "moved_mm": round(moved, 2), "moved_rel_mm": round(moved_rel, 2),
            "plate_travel_at_slip_mm": round(arm_defl, 2),
            "cups_pressed": cups_pressed, "cups_attached": cups_attached,
            "press_force_n": round(press_force, 3), "wrist_locked_s": locked[0], "weight_n": round(weight, 3),
            "cups_sealed": cups_sealed, "cups_sealed_lift": cups_sealed_lift,
            "dp_press_kpa": None if dp_press is None else round(dp_press, 2),
            "dp_lift_kpa": None if dp_lift is None else round(dp_lift, 2),
            "cup_force_factor": None if factor is None else round(factor, 3),
            "cups_sealed_true": sealed_true_press, "count_estimate": None if est_press is None else round(est_press, 2),
            "lock_trigger_s": trig[0], "cups_peeled": len(peel["cups"]), "dead_cups": len(dead)}


_CACHE: dict = {}


def run_task(t: dict) -> dict:
    """Worker entry: t = dict(xml, robot_dir, scenario, calibration path or None).

    Optional keys: fc (FlatConfig fields), test (TestConfig fields that override
    BASE_TEST), err (misalignment in degrees, applied with tilted())."""
    from build_robot import load_info
    info = load_info(t["robot_dir"] + "/robot_info.json")
    cal = t.get("calibration")
    if cal is not None and cal not in _CACHE:
        _CACHE[cal] = CupForceModel.load(cal)
    sc = tilted(t["scenario"], t["err"]) if t.get("err") else t["scenario"]
    test = replace(BASE_TEST, **t["test"]) if t.get("test") else BASE_TEST
    fc = FlatConfig(**t["fc"]) if t.get("fc") else FlatConfig()
    return run_flat(t["xml"], info, sc, None if cal is None else _CACHE[cal], test=test, fc=fc)


def tilted(sc: dict, delta_deg: float, rotate_direction: bool = True) -> dict:
    """Copy of a plate scenario with plate and table rotated by delta about x.

    The pull direction is defined relative to the plate (normal / along the
    arm / random), so it is rotated with the plate. rotate_direction=False
    reproduces the earlier runs, which left it fixed in the world."""
    q = sc["object"]["quat"]
    a = 2 * math.atan2(q[1], q[0]) + math.radians(delta_deg)
    obj = {**sc["object"], "quat": [math.cos(a / 2), math.sin(a / 2), 0.0, 0.0]}
    out = {**sc, "object": obj}
    if rotate_direction:
        c, s = math.cos(math.radians(delta_deg)), math.sin(math.radians(delta_deg))
        u = sc["direction"]
        out["direction"] = [u[0], c * u[1] - s * u[2], s * u[1] + c * u[2]]
    return out
