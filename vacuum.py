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
"""
from __future__ import annotations

import math
from dataclasses import dataclass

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
        from ambient to dp through its restrictor, manifold held at the target."""
        r = cup_d_mm / 2
        v_l = (math.pi / 3 * r ** 3 * math.tan(math.radians(30)) +
               math.pi * (self.tube_id_mm / 2) ** 2 * tube_len_m * 1e3) * 1e-6   # litres
        p_end = (P_AMB_KPA - dp_kpa) / P_AMB_KPA
        # choked while the cup pressure is above manifold/b; approximate the whole
        # pull-down as choked: dp_cup/dt = -C * p_cup * p_std / V
        return v_l / (self.conductance() * P_AMB_KPA / 100.0) * math.log(1 / p_end)
