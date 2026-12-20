"""Model predictions for the stage-0 bench (experiments/README.md, section 0).

Vacuum (vacuum.py): one manifold with --ports ports, each behind a --orifice
mm restrictor. --cups real cups (diameters in mm); the other ports stay open
(open needles stand in for open cups, so 4 cups + 10 needles = the 14 ports of
t60). Prints the steady manifold vacuum and the pump-side flow for 0..len(cups)
sealed cups, the step per sealed cup, and the pull-down after one or two cups
seal (full ISO 6358 flow, choked and subsonic).

Cable: tension ratio T_out / T_in = exp(-mu * passes * bend) of the folded
cable (input end through hole 1, around the end pulley, back through hole 2)
for the bench's bend angles, without the pulley's own loss.

Every number here is a model prediction with assumed parameters (pump curve
4 L/min free flow, 80 kPa at zero flow, regulator 60 kPa, orifice discharge
coefficient 0.6, critical pressure ratio 0.5, sealed lip leak 2 % of an open
orifice). The bench measures them.

Usage:
    python experiments/predict_bench.py
    python experiments/predict_bench.py --ports 12 --orifice 0.21 --tube 0.5
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vacuum import VacuumDynamics, VacuumNetwork, cup_volume_l, evacuation_profile  # noqa: E402


def steady(net, vols, k):
    dyn = VacuumDynamics(net, vols)
    sealed = np.zeros(len(vols), bool)
    sealed[:k] = True
    for _ in range(50):
        dyn.advance(0.1, sealed)
    return dyn.manifold_dp_kpa(), dyn.q_meter * 60.0


def step_response(net, vols, k, t_end=1.5, dt=0.005):
    """All ports open and steady; at t = 0 the first k cups seal. Times (s) to
    50 / 90 % of the final manifold step and of the sealed cups' final vacuum."""
    dyn = VacuumDynamics(net, vols)
    dp0, q0 = dyn.manifold_dp_kpa(), dyn.q_meter * 60
    sealed = np.zeros(len(vols), bool)
    sealed[:k] = True
    t, tr = 0.0, []
    while t < t_end - 1e-12:
        dyn.advance(dt, sealed)
        t += dt
        tr.append((t, dyn.manifold_dp_kpa(), dyn.q_meter * 60, dyn.cup_dp_kpa()[:k].min()))
    tr = np.array(tr)
    dp1, cup1 = tr[-1, 1], tr[-1, 3]

    def first(col, target):
        idx = np.flatnonzero(tr[:, col] >= target)
        return float(tr[idx[0], 0]) if len(idx) else None
    return dict(dp0=dp0, dp1=dp1, q0=q0, q1=float(tr[-1, 2]),
                m50=first(1, dp0 + 0.5 * (dp1 - dp0)), m90=first(1, dp0 + 0.9 * (dp1 - dp0)),
                c90=first(3, 0.9 * cup1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ports", type=int, default=14)
    ap.add_argument("--cups", type=float, nargs="+", default=[22.6, 22.6, 20.6, 20.6])
    ap.add_argument("--orifice", type=float, default=0.15)
    ap.add_argument("--pump", type=float, default=4.0, help="pump free-air flow, L/min")
    ap.add_argument("--tube", type=float, default=0.3, help="tube length cup -> orifice, m (1 mm inner diameter)")
    ap.add_argument("--mu", type=float, nargs="+", default=[0.08, 0.18])
    ap.add_argument("--bends", type=float, nargs="+", default=[0, 15, 30, 45, 60])
    ap.add_argument("--passes", type=int, default=2)
    args = ap.parse_args()

    net = VacuumNetwork(mode="shared", orifice_mm=args.orifice, pump_q_lpm=args.pump)
    vols = [cup_volume_l(d, args.tube, net.tube_id_mm) for d in args.cups]
    vols += [cup_volume_l(1.0, args.tube, net.tube_id_mm)] * (args.ports - len(args.cups))
    print(f"orifice {args.orifice} mm, {args.ports} ports ({len(args.cups)} cups, {args.ports - len(args.cups)} open needles), "
          f"pump {args.pump} L/min, regulator {net.target_dp_kpa:g} kPa, tubes {args.tube} m")
    print(f"one open port at 60 kPa: {net.leak_lps(60) * 60:.3f} L/min")
    print("\nsteady state: sealed cups | manifold vacuum (kPa) | step (kPa) | pump-side flow (L/min) | step (L/min)")
    prev = None
    for k in range(len(args.cups) + 1):
        dp, q = steady(net, vols, k)
        st = "" if prev is None else f"{dp - prev[0]:+6.2f}    | {q - prev[1]:+7.3f}"
        print(f"  {k:>2} | {dp:6.2f} | {st or '     -    |    -'} | {q:6.3f}")
        prev = (dp, q)
    print("  (with orifices the steady values depend only on how many ports are open, not on which cups seal)")

    print("\nafter sealing at t = 0 (from all open): manifold to 50 / 90 % of its step; sealed cups to 90 % of their final vacuum")
    for k in (1, 2):
        r = step_response(net, vols, k)
        print(f"  {k} cup(s) ({', '.join(f'{d:g}' for d in args.cups[:k])} mm): manifold {r['dp0']:.1f} -> {r['dp1']:.1f} kPa, "
              f"t50 {r['m50']:.3f} s, t90 {r['m90']:.3f} s; flow {r['q0']:.3f} -> {r['q1']:.3f} L/min; cups t90 {r['c90']:.3f} s")
    print("\none sealed cup, manifold held at 60 kPa: time to 50 / 90 / 95 % of 60 kPa in the cup")
    for d in sorted(set(args.cups), reverse=True):
        e = evacuation_profile(net, d, args.tube)
        print(f"  {d:g} mm: " + " / ".join(f"{e.get(lv, float('nan')):.3f}" for lv in (0.5, 0.9, 0.95)) + " s")

    print(f"\nfolded cable, {args.passes} passes: T_out / T_in = exp(-mu * {args.passes} * bend) (end pulley loss not included)")
    print("  bend (deg) | " + " | ".join(f"mu {mu:g}" for mu in args.mu))
    for b in args.bends:
        print(f"  {b:>10g} | " + " | ".join(f"{math.exp(-mu * args.passes * math.radians(b)):.3f}" for mu in args.mu))


if __name__ == "__main__":
    main()
