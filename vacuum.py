"""Lumped steady-state model of the vacuum supply for an array of active cups.

All cups hang on one manifold that a pump evacuates. Each cup is connected
through a restrictor: either a dedicated orifice of diameter `orifice_mm`, or,
with `orifice_mm = 0`, just its tube (inner diameter `tube_id_mm`). A cup that
has not sealed (not touching, or touching but tilted/over an edge) lets
ambient air flow in through its restrictor; a sealed cup leaks only
`sealed_leak_frac` of that.

Flow through a restrictor, ISO 6358 form (critical pressure ratio b):
    q = C * p1 * sqrt(1 - ((p2/p1 - b) / (1 - b))^2)   for p2/p1 > b
    q = C * p1                                          for p2/p1 <= b (choked)
with q in L/s (free air), p1 = ambient, p2 = manifold pressure, both in bar,
and sonic conductance C = 0.155 * cd * d^2 L/(s*bar) (d in mm): a 1 mm hole
with cd 0.6 passes about 5.6 L/min when choked.

Pump: free-air flow Q(dp) = q_max * (1 - dp / dp_max). A regulator caps the
manifold vacuum at `target_dp_kpa`. The steady-state manifold vacuum solves
Q_pump(dp) = total leak(dp); sealed cups see that vacuum.

mode "ideal" reproduces the earlier assumption: every sealed cup at the
target vacuum, regardless of the other cups.

VacuumDynamics (below) adds the time behaviour: every cup's own pressure,
the manifold volume, the flow meter between manifold and pump, orifice
tolerance, clogged orifices, leaking lips and self-sealing valves.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

P_AMB_KPA = 101.325

# Active-cup FEM, d = 8 mm: pull-off at dp 40 / 60 / 80 kPa = 0.949 / 1.253 / 1.555 N.
# Ratio to dp = 60 kPa; F(0) = 0.
_DP_KPA = [0.0, 40.0, 60.0, 80.0]
_DP_RATIO = [0.0, 0.949 / 1.253, 1.0, 1.555 / 1.253]


def force_ratio(dp_kpa: float) -> float:
    """Cup pull-off at vacuum dp relative to the calibration value at 60 kPa."""
    if dp_kpa <= 0:
        return 0.0
    for (x0, y0), (x1, y1) in zip(zip(_DP_KPA, _DP_RATIO), zip(_DP_KPA[1:], _DP_RATIO[1:])):
        if dp_kpa <= x1:
            return y0 + (y1 - y0) * (dp_kpa - x0) / (x1 - x0)
    return _DP_RATIO[-1]


@dataclass
class VacuumNetwork:
    mode: str = "ideal"            # "ideal" or "shared"
    pump_q_lpm: float = 4.0        # free-air flow at zero vacuum, L/min
    pump_dp_max_kpa: float = 80.0  # vacuum at zero flow
    target_dp_kpa: float = 60.0    # regulator setpoint
    orifice_mm: float = 0.0        # per-cup restrictor; 0 = tube only
    tube_id_mm: float = 1.0
    cd: float = 0.6
    b: float = 0.5
    sealed_leak_frac: float = 0.02

    def conductance(self) -> float:
        dmin = self.orifice_mm if self.orifice_mm > 0 else self.tube_id_mm
        return 0.155 * self.cd * dmin ** 2

    def leak_lps(self, dp_kpa: float) -> float:
        """Free-air flow into one open cup at manifold vacuum dp (L/s)."""
        p1 = P_AMB_KPA / 100.0
        p2 = (P_AMB_KPA - dp_kpa) / 100.0
        r = p2 / p1
        if r <= self.b:
            return self.conductance() * p1
        return self.conductance() * p1 * math.sqrt(max(0.0, 1 - ((r - self.b) / (1 - self.b)) ** 2))

    def pump_lps(self, dp_kpa: float) -> float:
        return max(0.0, self.pump_q_lpm / 60.0 * (1 - dp_kpa / self.pump_dp_max_kpa))

    def manifold_dp(self, n_open: int, n_sealed: int) -> float:
        """Steady-state manifold vacuum (kPa below ambient)."""
        if self.mode == "ideal":
            return self.target_dp_kpa
        n_eff = n_open + self.sealed_leak_frac * n_sealed

        def balance(dp):
            return self.pump_lps(dp) - n_eff * self.leak_lps(dp)

        if balance(self.target_dp_kpa) >= 0:
            return self.target_dp_kpa
        lo, hi = 0.0, self.target_dp_kpa
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if balance(mid) > 0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def evacuation_time_s(self, cup_d_mm: float, tube_len_m: float = 0.3, dp_kpa: float = 60.0) -> float:
        """Time to pull one sealed cup (conical cavity, 30 deg wall, plus its tube)
        from ambient to dp through its restrictor, manifold held at the target.

        Approximates the whole pull-down as choked flow. This underestimates the
        end of the pull-down, where the flow becomes subsonic; see
        evacuation_profile() for the full ISO 6358 flow (kept for the earlier
        numbers)."""
        r = cup_d_mm / 2
        v_l = (math.pi / 3 * r ** 3 * math.tan(math.radians(30)) +
               math.pi * (self.tube_id_mm / 2) ** 2 * tube_len_m * 1e3) * 1e-6   # litres
        p_end = (P_AMB_KPA - dp_kpa) / P_AMB_KPA
        # choked while the cup pressure is above manifold/b; approximate the whole
        # pull-down as choked: dp_cup/dt = -C * p_cup * p_std / V
        return v_l / (self.conductance() * P_AMB_KPA / 100.0) * math.log(1 / p_end)


# --------------------------------------------------------------------------
# Dynamic model (2026-12-18): cup and manifold pressures as states.
#
# Pressures are absolute, in bar; flows are free air in L/s (ISO 6358 form as
# above, upstream pressure p_up, downstream p_dn). A volume V (L) at constant
# temperature changes its pressure by q * dt / V bar for q L/s of free air.
# Implicit Euler for every pressure (the ISO flow has an infinite slope at
# p_dn -> p_up, which makes explicit steps unstable); each implicit equation is
# monotone in its unknown and is solved by bisection.

P_AMB_BAR = P_AMB_KPA / 100.0


def iso_q(C, p_up, p_dn, b: float):
    """Free-air flow (L/s) from p_up to p_dn through sonic conductance C
    (L/(s*bar)); negative when p_dn > p_up. Arrays broadcast."""
    C, p_up, p_dn = np.broadcast_arrays(np.asarray(C, float), np.asarray(p_up, float), np.asarray(p_dn, float))
    hi, lo = np.maximum(p_up, p_dn), np.minimum(p_up, p_dn)
    r = lo / np.maximum(hi, 1e-12)
    phi = np.where(r <= b, 1.0, np.sqrt(np.clip(1.0 - ((r - b) / (1.0 - b)) ** 2, 0.0, None)))
    q = C * hi * phi
    return np.where(p_up >= p_dn, q, -q)


def _iso_q_fast(C, p_up, p_dn, b: float):
    """iso_q for arrays that already have matching shapes (no broadcasting checks)."""
    hi = np.maximum(p_up, p_dn)
    r = np.minimum(p_up, p_dn) / hi
    x = (r - b) / (1.0 - b)
    phi = np.where(r <= b, 1.0, np.sqrt(np.maximum(1.0 - x * x, 0.0)))
    return np.where(p_up >= p_dn, 1.0, -1.0) * C * hi * phi


def _bisect(fun, lo, hi, iters: int = 40):
    """Root of a function increasing in x on [lo, hi] (arrays: elementwise)."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        pos = fun(mid) > 0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    return 0.5 * (lo + hi)


def cup_volume_l(cup_d_mm: float, tube_len_m: float, tube_id_mm: float = 1.0, dead_ml: float = 0.05) -> float:
    """Conical cup cavity (30 deg wall) + tube to the manifold + a small dead volume, litres."""
    r = cup_d_mm / 2
    return (math.pi / 3 * r ** 3 * math.tan(math.radians(30))
            + math.pi * (tube_id_mm / 2) ** 2 * tube_len_m * 1e3) * 1e-6 + dead_ml * 1e-3


class VacuumDynamics:
    """Cups on one manifold, with per-cup pressures and a manifold volume.

    Per cup, every step gets two masks: touching (the cup is on the plate) and
    sealed (touching, rim on the plate, tilt inside the seal window).
    - Orifice design: every cup has its orifice (conductance scaled by c_scale,
      e.g. for diameter tolerance). An unsealed cup draws ambient air through
      it; a sealed cup is a closed volume that the manifold pulls down through
      it, with a lip leak of lip_frac x its orifice conductance.
    - valve=True: ideal self-sealing valves that open on contact (Kessens type)
      instead of orifices: closed (valve_closed_frac x tube conductance) while
      not touching, the full tube conductance while touching. A cup that
      touches without sealing then leaks through the whole tube.
    - clogged cups have no connection at all.
    The pump (curve and regulator of the network) evacuates the manifold; the
    flow meter sits between manifold and pump and reads the pump-side flow."""

    def __init__(self, net: VacuumNetwork, vol_l, manifold_l: float = 0.01, valve: bool = False,
                 valve_closed_frac: float = 0.0, clogged=None, c_scale=None, lip_frac=None):
        self.net = net
        self.vol = np.asarray(vol_l, float)
        n = len(self.vol)
        self.vm = float(manifold_l)
        self.valve = bool(valve)
        self.c_or = net.conductance() * (np.ones(n) if c_scale is None else np.asarray(c_scale, float))
        self.c_tube = 0.155 * net.cd * net.tube_id_mm ** 2
        self.c_closed = valve_closed_frac * self.c_tube
        self.clogged = np.zeros(n, bool) if clogged is None else np.asarray(clogged, bool)
        lip = net.sealed_leak_frac if lip_frac is None else lip_frac
        self.lip = np.broadcast_to(np.asarray(lip, float), (n,)).copy()
        self.p_t = P_AMB_BAR - net.target_dp_kpa / 100.0          # regulator setpoint (abs)
        self.p_min = P_AMB_BAR - net.pump_dp_max_kpa / 100.0      # pump ultimate pressure (abs)
        self.pc = np.full(n, P_AMB_BAR)
        self.sealed = np.zeros(n, bool)
        self.touching = np.zeros(n, bool)
        self.reset_open()

    # -- conductances: c_path connects the cup cavity (or the ambient, when
    #    unsealed) to the manifold; c_lip connects a sealed cavity to ambient
    def _c_path(self, touching, sealed):
        if self.valve:
            c = np.where(touching | sealed, self.c_tube, self.c_closed)
        else:
            c = self.c_or
        return np.where(self.clogged, 0.0, c)

    def _c_lip(self):
        # lip leak of a sealed cup, as a fraction of its orifice conductance; with
        # valves, of the nominal orifice (the leak is a property of the lip, so it
        # must not scale with the 45x larger tube conductance)
        base = self.net.conductance() if self.valve else self.c_or
        return np.where(self.clogged, 0.0, self.lip * base)

    def _pump(self, pm):
        dp = (P_AMB_BAR - pm) * 100.0
        return max(0.0, self.net.pump_q_lpm / 60.0 * (1 - dp / self.net.pump_dp_max_kpa))

    def _q_in(self, pm) -> float:
        """Total free-air flow into the manifold at manifold pressure pm (L/s)."""
        c = self._c_path(self.touching, self.sealed)
        up = np.where(self.sealed, self.pc, P_AMB_BAR)
        return float(np.sum(_iso_q_fast(c, up, pm, self.net.b)))

    def _solve_pm(self, pm0: float, h: float) -> float:
        """Implicit manifold step (h = 0: steady state), by bisection on a
        function that increases in the new manifold pressure x."""
        c = self._c_path(self.touching, self.sealed)
        up = np.where(self.sealed, self.pc, P_AMB_BAR)
        cu = [(float(ci) * float(ui), float(ui)) for ci, ui in zip(c, up) if ci > 0]
        b, sqrt = self.net.b, math.sqrt
        k_p, dp_max = self.net.pump_q_lpm / 60.0, self.net.pump_dp_max_kpa

        def q_net(x):           # inflow minus pump flow at manifold pressure x
            q = 0.0
            for cui, ui in cu:
                if ui > x:
                    r = x / ui
                    q += cui if r <= b else cui * sqrt(max(0.0, 1.0 - ((r - b) / (1.0 - b)) ** 2))
            return q - max(0.0, k_p * (1.0 - (P_AMB_BAR - x) * 100.0 / dp_max))

        lo, hi = self.p_min, P_AMB_BAR
        dyn = self.vm > 0 and h > 0
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            val = (mid - pm0 - h / self.vm * q_net(mid)) if dyn else -q_net(mid)
            if val > 0:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    def reset_open(self):
        """All cups open and not touching, steady state (vacuum on)."""
        self.sealed[:] = False
        self.touching[:] = False
        self.pc[:] = P_AMB_BAR
        self.pm = max(self._solve_pm(P_AMB_BAR, 0.0), self.p_t)
        self.q_meter = self._q_in(self.pm)

    def advance(self, dt: float, sealed, touching=None, sub_dt: float = 1e-3):
        """Integrate over dt with the given masks (constant over dt)."""
        sealed = np.asarray(sealed, bool)
        touching = sealed.copy() if touching is None else (np.asarray(touching, bool) | sealed)
        self.pc = np.where(sealed & self.sealed, self.pc, P_AMB_BAR)   # newly sealed cups start at ambient
        self.sealed, self.touching = sealed, touching
        if dt <= 0:
            return
        k = max(1, int(math.ceil(dt / sub_dt - 1e-9)))
        h = dt / k
        b = self.net.b
        c = self._c_path(touching, sealed)
        c_lip = self._c_lip()
        for _ in range(k):
            pm = self._solve_pm(self.pm, h)
            if pm < self.p_t:     # the regulator holds the setpoint; the pump takes just the inflow
                pm = self.p_t
                self.q_meter = self._q_in(pm)
            else:
                self.q_meter = self._pump(pm)
            self.pm = pm
            if sealed.any():
                # per sealed cup: x - pc0 + h/V (q_out(x) - q_lip(x)) = 0, increasing in x
                sq = math.sqrt
                pc_new = self.pc.copy()
                for i in np.flatnonzero(sealed):
                    pc0, ci, cl, hv = float(self.pc[i]), float(c[i]), float(c_lip[i]), h / float(self.vol[i])
                    lo, hi = self.p_min, P_AMB_BAR
                    for _ in range(20):
                        x = 0.5 * (lo + hi)
                        if x > pm:                       # out through the restrictor to the manifold
                            r = pm / x
                            q_out = ci * x * (1.0 if r <= b else sq(max(0.0, 1.0 - ((r - b) / (1.0 - b)) ** 2)))
                        else:
                            q_out = 0.0                  # (a cup below the manifold pressure: no back-flow modelled)
                        r = x / P_AMB_BAR                # in through the lip leak from ambient
                        q_lip = cl * P_AMB_BAR * (1.0 if r <= b else sq(max(0.0, 1.0 - ((r - b) / (1.0 - b)) ** 2)))
                        if x - pc0 + hv * (q_out - q_lip) > 0:
                            hi = x
                        else:
                            lo = x
                    pc_new[i] = 0.5 * (lo + hi)
                self.pc = np.where(sealed, pc_new, P_AMB_BAR)

    def cup_dp_kpa(self) -> np.ndarray:
        return np.where(self.sealed, (P_AMB_BAR - self.pc) * 100.0, 0.0)

    def manifold_dp_kpa(self) -> float:
        return (P_AMB_BAR - self.pm) * 100.0

    def q_open_nominal(self, pm=None) -> float:
        """Flow through one nominal open orifice at manifold pressure pm (what a
        controller computes from the restrictor calibration), L/s."""
        pm = self.pm if pm is None else pm
        return float(iso_q(self.net.conductance(), P_AMB_BAR, pm, self.net.b))


def evacuation_profile(net: VacuumNetwork, cup_d_mm: float, tube_len_m: float = 0.3, valve: bool = False,
                       dt: float = 1e-3, t_end: float = 3.0, levels=(0.5, 0.9, 0.95)) -> dict:
    """One sealed cup pulled down with the manifold held at the target vacuum
    (full ISO 6358 flow, choked and subsonic; no lip leak). Returns the times
    (s) at which the cup reaches the given fractions of the target vacuum."""
    dyn = VacuumDynamics(replace(net, pump_q_lpm=1e6), [cup_volume_l(cup_d_mm, tube_len_m, net.tube_id_mm)],
                         manifold_l=0.0, valve=valve, lip_frac=0.0)
    out, t = {}, 0.0
    while t < t_end - 1e-12 and len(out) < len(levels):
        dyn.advance(dt, [True])
        t += dt
        frac = dyn.cup_dp_kpa()[0] / net.target_dp_kpa
        for lv in levels:
            if lv not in out and frac >= lv:
                out[lv] = round(t, 4)
    return out
