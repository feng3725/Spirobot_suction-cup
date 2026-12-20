"""Capstan friction of a cable in its guide holes (2026-12-18).

MuJoCo's spatial tendon carries one tension along its whole length. A real
cable that is pulled through 47 hole edges loses tension at every edge where
it changes direction (capstan equation): while the cable slides towards the
motor, T_distal = T_proximal * exp(-mu * alpha) at an edge with a direction
change alpha; while it slides away from the motor (an external load
uncurls the arm against a force-controlled motor), T_distal = T_proximal *
exp(+mu * alpha). At rest the ratio keeps the value of the last sliding
(stick), anywhere between these bounds.

Model. The tendon's sites are the hole edges; site 0 is the motor end (on the
fixed base unit, no friction), the last site the anchor at the tip. The wrap
angle at a joint is the angle between the hole axes of its two units (about
the joint angle), split between the hole exit and the next entry (see
wrap_angles). For each interior site k, s_k = ln(T_k / T_(k-1)) is a state:
    ds_k = cable length that slid through site k towards the motor
           (= decrease of the geometric cable length distal of site k),
    s_k <- clip(s_k - mu * alpha_k * ds_k / delta, -mu * alpha_k, +mu * alpha_k).
So a slide of delta switches an edge from free to fully engaged friction
(an elastoplastic regularisation of Coulomb friction, like the presliding
displacement of the cable; delta = 0.5 mm by default). Segment tensions
T_k = T_in * exp(s_1 + ... + s_k), and every site gets the net pull of its two
segments, T_k u_k - T_(k-1) u_(k-1), as a point force (mj_applyFT). With
mu = 0 this is exactly the force of MuJoCo's tendon actuator.

The forces are recomputed every `every` steps and held in qfrc_applied in
between, on the arm's degrees of freedom only.
"""
from __future__ import annotations

import mujoco
import numpy as np


class Capstan:
    def __init__(self, m: mujoco.MjModel, tendon: str, mu: float, delta_m: float = 5e-4):
        t = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TENDON, tendon)
        if t < 0:
            raise ValueError(f"no tendon {tendon!r}")
        adr, num = int(m.tendon_adr[t]), int(m.tendon_num[t])
        types = [int(m.wrap_type[adr + k]) for k in range(num)]
        if any(ty != int(mujoco.mjtWrap.mjWRAP_SITE) for ty in types):
            raise ValueError("capstan model supports site-only spatial tendons")
        self.sites = np.array([int(m.wrap_objid[adr + k]) for k in range(num)])
        self.bodies = [int(m.site_bodyid[s]) for s in self.sites]
        self.mu = float(mu)
        self.delta = float(delta_m)
        self.s = np.zeros(len(self.sites) - 2)      # interior sites 1..S-2
        self.l_prev = None
        dofs = []
        for j in range(m.njnt):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.jnt_bodyid[j])) or ""
            if name.startswith("link"):
                dofs.append(int(m.jnt_dofadr[j]))
        self.dofs = np.array(sorted(dofs))
        self._q = np.zeros(m.nv)
        self.tension = None

    def wrap_angles(self, d: mujoco.MjData):
        """Friction wrap angle at every interior site. The sites alternate
        between the two ends of each unit's hole, so the segments alternate
        between hole (even) and gap (odd). The wrap at a joint is the angle
        between the hole axes of the two units, split equally between the
        hole exit and the next hole entry. (The direction changes of the short
        gap segment itself are not used: near a closed joint the two hole
        openings are offset by up to 2 mm and that segment turns almost
        perpendicular to the cable, which would count up to 150 deg per joint
        instead of the joint angle.)"""
        p = d.site_xpos[self.sites]
        seg = p[1:] - p[:-1]
        ln = np.maximum(np.linalg.norm(seg, axis=1), 1e-12)
        u = seg / ln[:, None]
        hole = u[0::2]
        theta = np.arccos(np.clip(np.sum(hole[:-1] * hole[1:], axis=1), -1.0, 1.0))
        alpha = np.repeat(theta / 2, 2)[: len(self.sites) - 2]
        return p, u, ln, alpha

    def qfrc(self, m: mujoco.MjModel, d: mujoco.MjData, t_in: float) -> np.ndarray:
        """Update the friction state from the motion since the last call and
        return the cable's generalized force for input tension t_in (N).
        Uses the kinematics in d (after mj_step they belong to the previous
        step, consistently for the points and the Jacobians)."""
        if self.l_prev is None:
            mujoco.mj_forward(m, d)       # before the first step the kinematics are not computed
        p, u, ln, alpha = self.wrap_angles(d)
        l_dist = np.cumsum(ln[::-1])[::-1][1:]      # cable length distal of interior site k
        bound = self.mu * alpha
        if self.l_prev is not None and self.mu > 0:
            ds = self.l_prev - l_dist
            self.s = np.clip(self.s - bound * ds / self.delta, -bound, bound)
        else:
            self.s = np.clip(self.s, -bound, bound)
        self.l_prev = l_dist
        tension = t_in * np.exp(np.concatenate(([0.0], np.cumsum(self.s))))
        self.tension = tension
        f = np.zeros((len(self.sites), 3))
        f[:-1] += tension[:, None] * u
        f[1:] -= tension[:, None] * u
        q = self._q
        q[:] = 0.0
        zero = np.zeros(3)
        for k in range(1, len(self.sites)):          # site 0 is on the fixed base
            mujoco.mj_applyFT(m, d, f[k], zero, p[k], self.bodies[k], q)
        return q

    def apply(self, m: mujoco.MjModel, d: mujoco.MjData, t_in: float) -> None:
        q = self.qfrc(m, d, t_in)
        d.qfrc_applied[self.dofs] = q[self.dofs]
