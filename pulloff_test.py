"""Wrap-then-pull test for a SpiRob with or without suction cups.

Procedure (gravity off by default, so only the arm holds the object):
1. Hold the object kinematically in place (its pose and velocity are reset
   after every step, so contacts cannot push it away).
2. Ramp tendon1 to `wrap_ctrl` (arm curls towards +y around the object),
   then hold. Active cups are switched on at the same time.
3. Release the object and let the system settle.
4. Apply an external force on the object that rises at `force_rate` N/s in
   the pull direction. The pull-off force is the applied force at the moment
   the object has moved `slip_mm` from where it was released.

By default the object is a cylinder whose axis is along x (normal to the
bending plane); run_test also accepts any object spec from scene_objects.py
(primitives or EGAD/YCB meshes).

With a CupForceModel (calibration.py), every cup's pull-off force is updated
every `derate_every` steps from the angle between the cup axis and the contact
normal and from the object's local radius of curvature at the contact.

Pull directions: "x" = along the cylinder axis (out of the wrap sideways),
"away" = in the bending plane, from the base of the arm through the object
centre, "y"/"-y"/"z"/"-z" = world axes, or an explicit [x, y, z] vector.

Usage:
    python pulloff_test.py --compare
    python pulloff_test.py --robot-xml build/robot/robot_cups.xml --direction x
"""
from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np

from build_robot import build, load_info
from scene_objects import CurvatureLookup, _rot, add_object, default_cylinder, surface_points
from suckers import CUP_GROUP_BIT, SuckerLayout, add_suckers, plan_cups


@dataclass
class TestConfig:
    obj_radius_mm: float = 30.0
    obj_length_mm: float = 60.0
    obj_mass_g: float = 50.0
    obj_friction: float = 0.8
    obj_height_mm: float = 300.0   # object centre height (z) while held
    obj_gap_mm: float = 2.0        # clearance to the straight arm's +y face
    wrap_ctrl: float = 1.0         # tendon1 ctrl while wrapping (x tendon_gear N)
    wrap_time: float = 3.0
    settle_time: float = 2.0       # max settle time after release
    settle_speed_mm_s: float = 1.0 # settled when object speed stays below this
    force_rate: float = 2.0        # N/s
    max_force: float = 40.0        # N, stop and report ">= max"
    slip_mm: float = 10.0
    direction: str = "x"
    timestep: float = 0.0002
    # Contact time constant (s). MuJoCo's default 0.02 is far too soft for
    # these sub-gram distal links under 50 N of tendon force: the arm tunnels
    # straight through the object. Must be >= 2 * timestep.
    contact_timeconst: float = 0.001
    noslip_iterations: float = 5   # removes contact chatter of the caged object
    gravity: float = 0.0
    derate_every: float = 10       # steps between cup-force updates (with a force model)
    # Sliding friction of the arm links. MuJoCo uses the MAX of the two geoms'
    # friction, and link geoms default to 1.0, so with the default the object
    # friction (0.5-1.0) never matters and every arm contact has mu = 1.
    arm_friction: float = 1.0
    # Optional press after release: a force of press_n N along press_dir acts on
    # the object during the settle phase (at least 0.3 s) and is removed before
    # the pull. Used for flat objects that the arm cannot wrap.
    press_n: float = 0.0
    press_dir: tuple = (0.0, -1.0, 0.0)
    # Capstan friction of the cables in their holes (capstan.py); 0 = off (the
    # tendon actuator, one tension along the cable). With mu > 0 the cable
    # forces are applied by capstan.Capstan every capstan_every steps.
    capstan_mu: float = 0.0
    capstan_delta_mm: float = 0.5
    capstan_every: float = 10


def make_scene(robot_xml: str | Path, cfg: TestConfig, face_y_at, obj: dict | None = None,
               extra=None) -> mujoco.MjModel:
    """extra(root, obj_pos) may add bodies/actuators to the XML before compiling."""
    robot_xml = Path(robot_xml).resolve()
    root = ET.parse(robot_xml).getroot()
    comp = root.find("compiler")
    if comp.get("meshdir") is None:
        comp.set("meshdir", str(robot_xml.parent))
    opt = root.find("option")
    opt.set("timestep", f"{cfg.timestep:g}")
    opt.set("integrator", "implicitfast")
    opt.set("cone", "elliptic")
    opt.set("gravity", "0 0 0" if cfg.gravity == 0 else f"0 0 {-cfg.gravity:g}")
    # Larger arena: a scenario with several hundred contacts overflowed the
    # 16 MB default once (mj_stackAlloc). The size does not change results.
    if root.find("size") is None:
        ET.SubElement(root, "size", memory="64M")

    if obj is None:
        obj = default_cylinder(cfg.obj_radius_mm, cfg.obj_length_mm, cfg.obj_mass_g, cfg.obj_friction)
    # place the object just clear of the straight arm's +y face
    z = cfg.obj_height_mm * 1e-3
    x = obj.get("x_offset_mm", 0.0) * 1e-3
    pts = surface_points(obj) @ _rot(obj.get("quat", [1, 0, 0, 0])).T
    y = max(face_y_at(z + pz) - py for py, pz in zip(pts[:, 1], pts[:, 2])) + cfg.obj_gap_mm * 1e-3
    add_object(root, obj, (x, y, z), contype=1 | CUP_GROUP_BIT)
    if extra is not None:
        extra(root, (x, y, z))
    if cfg.gravity != 0:
        # With gravity a dropped object would land on the ground plane and be
        # counted as held (the arm base stands on it). The fixed base does not
        # need the ground, so remove it from collisions.
        for g in root.iter("geom"):
            if g.get("name") == "ground":
                g.set("contype", "0")
                g.set("conaffinity", "0")
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if cfg.contact_timeconst < 2 * cfg.timestep:
        raise ValueError("contact_timeconst must be >= 2 * timestep")
    m.geom_solref[:] = [cfg.contact_timeconst, 1.0]
    m.opt.noslip_iterations = int(cfg.noslip_iterations)
    for g in range(m.ngeom):
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        if bname.startswith("link"):  # link shells only; cups are bodies named cup*
            m.geom_friction[g, 0] = cfg.arm_friction
    return m


def _direction(name, obj_pos: np.ndarray) -> np.ndarray:
    if not isinstance(name, str):
        v = np.asarray(name, float)
        return v / np.linalg.norm(v)
    axes = {"x": (1, 0, 0), "y": (0, 1, 0), "-y": (0, -1, 0), "z": (0, 0, 1), "-z": (0, 0, -1)}
    if name in axes:
        return np.array(axes[name], float)
    if name == "away":
        v = obj_pos.copy()
        v[0] = 0.0
        return v / np.linalg.norm(v)
    raise ValueError(f"unknown direction {name!r}")


def run_test(robot_xml: str | Path, info, cfg: TestConfig, obj: dict | None = None,
             force_model=None, direction=None, probe=None) -> dict:
    """One wrap-release-pull run. `direction` overrides cfg.direction."""
    direction = cfg.direction if direction is None else direction
    # +y face of the straight arm at height z: link i spans z from its base,
    # and its face sits at face_y * s_i.
    bases, z0 = [], 0.0
    for i in range(info.num_units):
        s = info.scale ** -i
        bases.append((z0, s))
        z0 += info.unit_height * s * 1e-3

    def face_y_at(z: float) -> float:
        s = next((s for zb, s in reversed(bases) if z >= zb), 1.0)
        return info.face_y * s * 1e-3

    spec = obj if obj is not None else default_cylinder(cfg.obj_radius_mm, cfg.obj_length_mm,
                                                        cfg.obj_mass_g, cfg.obj_friction)
    m = make_scene(robot_xml, cfg, face_y_at, spec)
    d = mujoco.MjData(m)
    obj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object")
    t1 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "act1")
    vac = [i for i in range(m.nu) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "").endswith("_vac")]
    cup_geoms = {i for i in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").endswith("_c")}
    obj_geoms = {i for i in range(m.ngeom) if m.geom_bodyid[i] == obj}

    def contacts():
        cups, links = set(), 0
        for c in d.contact[: d.ncon]:
            if c.geom1 in obj_geoms:
                other = c.geom2
            elif c.geom2 in obj_geoms:
                other = c.geom1
            else:
                continue
            if other in cup_geoms:
                cups.add(other)
            else:
                links += 1
        return len(cups), links

    # cup-force derating from the calibration model
    cup_list = sorted(cup_geoms)
    cup_d_mm = {g: 2e3 * m.geom_size[g, 0] for g in cup_list}
    curv = CurvatureLookup(spec) if force_model is not None else None
    if force_model is not None:
        for g in cup_list:
            m.geom_adhesion[g] = force_model.f0(cup_d_mm[g])
    factors: dict = {}

    def derate():
        seen = {}
        R_obj = d.xmat[obj].reshape(3, 3)
        for c in d.contact[: d.ncon]:
            if c.geom1 in cup_geoms and c.geom2 in obj_geoms:
                g = c.geom1
            elif c.geom2 in cup_geoms and c.geom1 in obj_geoms:
                g = c.geom2
            else:
                continue
            axis = d.xmat[m.geom_bodyid[g]].reshape(3, 3)[:, 1]   # cup body +y
            cosang = abs(float(np.dot(axis, c.frame[:3])))
            theta = float(np.degrees(np.arccos(min(1.0, cosang))))
            rad = curv.radius(R_obj.T @ (c.pos - d.xpos[obj]))
            x = 0.0 if not np.isfinite(rad) or rad == 0 else cup_d_mm[g] * 1e-3 / rad
            f = float(force_model.force(cup_d_mm[g], theta, x))
            seen[g] = min(seen.get(g, f), f)
        for g in cup_list:
            m.geom_adhesion[g] = seen.get(g, force_model.f0(cup_d_mm[g]))
        factors.clear()
        factors.update({g: seen[g] / force_model.f0(cup_d_mm[g]) for g in seen})

    every = max(1, int(cfg.derate_every))
    step_no = [0]
    cap, tension = None, [0.0]
    if cfg.capstan_mu > 0:
        from capstan import Capstan
        cap = Capstan(m, "tendon1", cfg.capstan_mu, cfg.capstan_delta_mm * 1e-3)
        gear1 = abs(float(m.actuator_gear[t1, 0]))
        cap_every = max(1, int(cfg.capstan_every))

    def step():
        if force_model is not None and step_no[0] % every == 0:
            derate()
        if cap is not None and step_no[0] % cap_every == 0:
            cap.apply(m, d, tension[0])
        step_no[0] += 1
        mujoco.mj_step(m, d)

    # 1-2: wrap while the object is held kinematically
    jnt = m.body_jntadr[obj]
    qa, va = m.jnt_qposadr[jnt], m.jnt_dofadr[jnt]
    q_hold = d.qpos[qa:qa + 7].copy()
    n_wrap = int(cfg.wrap_time / m.opt.timestep)
    for k in range(n_wrap):
        if cap is None:
            d.ctrl[t1] = cfg.wrap_ctrl * min(1.0, k / (0.5 * n_wrap))
        else:
            tension[0] = cfg.wrap_ctrl * min(1.0, k / (0.5 * n_wrap)) * gear1
        d.ctrl[vac] = 1.0
        step()
        d.qpos[qa:qa + 7] = q_hold
        d.qvel[va:va + 6] = 0.0
    mujoco.mj_forward(m, d)
    cups_wrapped, links_wrapped = contacts()
    tip_ratio = None if cap is None or cap.tension is None else float(cap.tension[-1] / max(tension[0], 1e-9))

    # 3: release and settle until the object is still for 0.1 s
    still_needed = int(0.1 / m.opt.timestep)
    still, settled_after = 0, None
    if cfg.press_n > 0:
        d.xfrc_applied[obj, :3] = cfg.press_n * np.asarray(cfg.press_dir, float)
    min_settle = int(0.3 / m.opt.timestep) if cfg.press_n > 0 else 0
    for k in range(int(cfg.settle_time / m.opt.timestep)):
        step()
        if k < min_settle:
            continue
        speed = 1e3 * np.linalg.norm(d.qvel[va:va + 3])
        still = still + 1 if speed < cfg.settle_speed_mm_s else 0
        if still >= still_needed:
            settled_after = round((k + 1) * m.opt.timestep, 3)
            break
    p0 = d.xpos[obj].copy()
    settle_drift = 1e3 * np.linalg.norm(p0 - m.body_pos[obj])
    d.xfrc_applied[obj, :] = 0.0
    cups_held, links_held = contacts()
    if force_model is not None:
        derate()
    held_factors = list(factors.values())
    if probe is not None:
        probe(m, d, "released", 0.0)

    # 4: ramp the pull force
    u = _direction(direction, p0)
    f, failed = 0.0, False
    dt = m.opt.timestep
    while f < cfg.max_force:
        f += cfg.force_rate * dt
        d.xfrc_applied[obj, :3] = f * u
        step()
        if probe is not None and step_no[0] % 50 == 0:
            probe(m, d, "pull", f)
        if not np.all(np.isfinite(d.qpos)):
            raise RuntimeError("simulation diverged; reduce timestep")
        if 1e3 * np.linalg.norm(d.xpos[obj] - p0) > cfg.slip_mm:
            failed = True
            break

    return {
        "robot_xml": str(robot_xml),
        "direction": direction if isinstance(direction, str) else [round(float(v), 4) for v in u],
        "object": spec.get("name", spec["kind"]),
        "cup_force_factor_released": (round(float(np.mean(held_factors)), 3)
                                      if held_factors else None),
        "pulloff_n": round(f, 3) if failed else None,
        "held_to_max": not failed,
        "max_force_n": cfg.max_force,
        "cups_in_contact_wrapped": cups_wrapped,
        "link_contacts_wrapped": links_wrapped,
        "cups_in_contact_released": cups_held,
        "link_contacts_released": links_held,
        "settle_drift_mm": round(float(settle_drift), 2),
        "settled_after_s": settled_after,   # None = still moving at settle_time
        "object_pos_mm": [round(float(v), 1) for v in 1e3 * p0],
        "capstan_tip_ratio": None if tip_ratio is None else round(tip_ratio, 4),
    }


def compare(build_dir: Path, cfg: TestConfig, pressure_kpa: float) -> list:
    """Baseline vs uniform vs self-similar cups at (about) equal total cup area.

    Uniform cups do not fit on the small distal units, so the uniform diameter
    is chosen so that the cups that do fit have the same total area as the
    self-similar layout (closest match on a 0.05 mm grid).
    """
    xml, info = build(build_dir)
    selfsim = SuckerLayout(size_ratio=0.15, size_exponent=1.0, pressure_kpa=pressure_kpa)
    rep_s = add_suckers(xml, info, selfsim, build_dir / "selfsim.xml")
    target = sum(c["diameter_mm"] ** 2 for c in rep_s["cups"])
    best = None
    for i in range(1, int(info.base_width * 20)):
        d_mm = i * 0.05
        lay = SuckerLayout(size_ratio=d_mm / info.base_width, size_exponent=0.0,
                           pressure_kpa=pressure_kpa)
        cups, _ = plan_cups(info, lay)
        err = abs(sum(c.diameter_mm ** 2 for c in cups) - target)
        if cups and (best is None or err < best[0]):
            best = (err, lay)
    uniform = best[1]
    rep_u = add_suckers(xml, info, uniform, build_dir / "uniform.xml")
    cases = [("no_cups", xml, None), ("uniform", build_dir / "uniform.xml", rep_u),
             ("self_similar", build_dir / "selfsim.xml", rep_s)]
    rows = []
    for name, path, rep in cases:
        r = run_test(path, info, cfg)
        r.update(case=name, n_cups=rep["n_cups"] if rep else 0,
                 n_skipped=len(rep["skipped"]) if rep else 0,
                 total_cup_pulloff_n=round(rep["total_pulloff_n"], 2) if rep else 0.0)
        rows.append(r)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot-dir", default="build/robot")
    ap.add_argument("--robot-xml", default=None, help="test one model instead of --compare")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--pressure-kpa", type=float, default=30.0)
    ap.add_argument("--json", default=None, help="write results here")
    for name, f in TestConfig.__dataclass_fields__.items():
        typ = {"float": float, "str": str}[f.type]
        ap.add_argument(f"--{name.replace('_', '-')}", type=typ, default=f.default)
    args = ap.parse_args()
    cfg = TestConfig(**{k: getattr(args, k) for k in TestConfig.__dataclass_fields__})

    robot_dir = Path(args.robot_dir)
    if args.compare or not args.robot_xml:
        rows = compare(robot_dir, cfg, args.pressure_kpa)
    else:
        rows = [run_test(args.robot_xml, load_info(robot_dir / "robot_info.json"), cfg)]

    print(f"direction={cfg.direction}  object R={cfg.obj_radius_mm} mm at z={cfg.obj_height_mm} mm")
    print(f"{'case':<13}{'cups':>5}{'skip':>5}{'cupF(N)':>9}{'cups@hold':>10}{'links@hold':>11}"
          f"{'settled(s)':>11}{'pull-off(N)':>13}")
    for r in rows:
        po = f">={r['max_force_n']:g}" if r["held_to_max"] else f"{r['pulloff_n']:.2f}"
        print(f"{r.get('case', '-'):<13}{r.get('n_cups', '-'):>5}{r.get('n_skipped', '-'):>5}"
              f"{r.get('total_cup_pulloff_n', 0):>9}{r['cups_in_contact_released']:>10}"
              f"{r['link_contacts_released']:>11}{str(r['settled_after_s']):>11}{po:>13}")
    if args.json:
        Path(args.json).write_text(json.dumps({"config": asdict(cfg), "results": rows}, indent=2))


if __name__ == "__main__":
    main()
