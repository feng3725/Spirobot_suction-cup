"""Sanity check of the single-cup contact model used in suckers.py.

A fixed cup (sphere contact geom with `adhesion=F` and a small `gap`, as
suckers.py builds it) touches a plate that can only translate. Gravity is
off. A force ramp pulls the plate
- normally away from the cup: expected break at about F,
- tangentially, while a normal preload P presses the plate on the cup:
  expected slip at about mu * (P + F).
The measured values overshoot slightly because failure is detected only after
the plate has moved `slip_mm`.

Finding behind the preload case (MuJoCo 4.1.0): a contact with zero
penetration is generated with dim = 1, i.e. frictionless. Adhesion then
still resists normal separation, but adds no shear resistance. Shear
resistance appears only while the cup is pressed on the object, which is the
case inside a tendon-driven wrap.

Run with the same solver settings as pulloff_test.py.
"""
from __future__ import annotations

import argparse

import mujoco
import numpy as np

from pulloff_test import TestConfig

XML = """
<mujoco>
  <option timestep="{dt}" integrator="implicitfast" cone="elliptic" gravity="0 0 0"
          noslip_iterations="{noslip}"/>
  <worldbody>
    <body name="cup" pos="0 0 0">
      <geom name="cup_c" type="sphere" size="{r}" pos="0 0 {zc}" adhesion="{F}" gap="{gap}"
            friction="{mu} 0.005 0.0001" condim="3" solref="{tc} 1"/>
    </body>
    <body name="plate" pos="0 0 0.0024">
      <!-- translation only: a plate balanced on one contact point would
           otherwise tip over under a tangential pull -->
      <joint type="slide" axis="1 0 0"/>
      <joint type="slide" axis="0 1 0"/>
      <joint type="slide" axis="0 0 1"/>
      <geom type="box" size="0.03 0.03 0.0025" mass="0.05" condim="3"
            friction="{mu} 0.005 0.0001" solref="{tc} 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def pull(F: float, mu: float, d_mm: float, gap_ratio: float, direction, preload: float,
         cfg: TestConfig, rate: float = 2.0, slip_mm: float = 2.0) -> float:
    r = d_mm * 5e-4
    xml = XML.format(dt=cfg.timestep, noslip=int(cfg.noslip_iterations), r=r, zc=-r,
                     F=F, gap=gap_ratio * d_mm * 1e-3, mu=mu, tc=cfg.contact_timeconst)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    plate = m.body("plate").id
    d.xfrc_applied[plate, 2] = -preload
    for _ in range(int(0.2 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    p0 = d.xpos[plate].copy()
    u = np.asarray(direction, float)
    f = 0.0
    while f < 5 * (F + preload) + 1:
        f += rate * m.opt.timestep
        d.xfrc_applied[plate, :3] = f * u + np.array([0.0, 0.0, -preload])
        mujoco.mj_step(m, d)
        if np.linalg.norm(d.xpos[plate] - p0) > slip_mm * 1e-3:
            return f
    return float("nan")


def main() -> None:
    from suckers import SuckerLayout

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", type=float, default=2.0, help="cup pull-off force F (N)")
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--preload", type=float, default=0.5, help="normal preload for the shear case (N)")
    ap.add_argument("--diameter-mm", type=float, default=10.0)
    args = ap.parse_args()
    cfg = TestConfig()
    gap = SuckerLayout().gap_ratio
    cases = [
        ("normal pull-off, no preload", (0, 0, 1), 0.0, args.force),
        ("shear, no preload", (1, 0, 0), 0.0, None),
        (f"shear, preload {args.preload} N", (1, 0, 0), args.preload, args.mu * (args.preload + args.force)),
    ]
    for name, u, pre, expected in cases:
        f = pull(args.force, args.mu, args.diameter_mm, gap, u, pre, cfg)
        ref = f"{expected:6.3f} N" if expected is not None else \
            f"unreliable (contact flips between frictionless and mu*F={args.mu * args.force:.3f} N)"
        print(f"{name:<28} measured {f:6.3f} N   model value {ref}")


if __name__ == "__main__":
    main()
