"""Fit the active-cup model from an active_cup.csv (see experiments/templates).

- Normal pulls at the nominal vacuum (default 60 +- 5 kPa) are fitted with
  calibration.fit (F = F0(d) * g_angle * g_curv) and saved as JSON, which the
  simulation reads with --calibration.
- Also printed: the force ratio at other vacuum levels (FEM: 40 kPa 0.76,
  80 kPa 1.24), the preload effect at each angle, the shear/normal ratio (the
  simulation's cup friction coefficient is 1.0), cups that did not reach 90 %
  of the set vacuum, and the FEM prediction for comparison.

Usage:
    python experiments/fit_active_cup.py data.csv --out calibration/active/active_measured.json
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from calibration import CupForceModel, describe, fit  # noqa: E402

FEM = ROOT / "calibration/active/active_fem_v2.json"
FEM_DP = {40: 0.949 / 1.253, 60: 1.0, 80: 1.555 / 1.253}


def num(v, default=None):
    v = (v or "").strip()
    return float(v) if v else default


def mean_sd(v):
    v = np.asarray(v, float)
    return f"{v.mean():.3f} +- {v.std(ddof=1) if len(v) > 1 else 0:.3f} (n={len(v)})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--out", default="calibration/active/active_measured.json")
    ap.add_argument("--vacuum", type=float, default=60.0, help="nominal vacuum used for the fit (kPa)")
    ap.add_argument("--tol", type=float, default=5.0)
    args = ap.parse_args()

    with open(args.csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = [r for r in reader if any((v or "").strip() for v in r.values())]
    if not rows:
        sys.exit(f"{args.csv}: no data rows")

    pull = lambda r: (r.get("pull") or "normal").strip().lower()  # noqa: E731
    vac = lambda r: num(r.get("vacuum_kpa"), args.vacuum)  # noqa: E731
    flat = lambda r: (r.get("surface_radius_mm") or "").strip().lower() in ("", "0", "inf", "flat")  # noqa: E731
    ang = lambda r: num(r.get("angle_deg"), 0.0)  # noqa: E731
    F = lambda r: num(r.get("pulloff_n"), 0.0)  # noqa: E731
    d = lambda r: num(r.get("diameter_mm"))  # noqa: E731

    nominal = [r for r in rows if pull(r) == "normal" and abs(vac(r) - args.vacuum) <= args.tol]
    if not nominal:
        sys.exit(f"no normal pulls at {args.vacuum:g} +- {args.tol:g} kPa")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    nom_csv = out.with_suffix(".nominal.csv")
    with open(nom_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(nominal)
    m = fit(nom_csv)
    m.source = f"measured active cups: {args.csv} (normal pulls at {args.vacuum:g} kPa)"
    m.save(out)
    print(describe(m))
    print(f"wrote {out} (fitted rows: {nom_csv})")
    if FEM.exists():
        fem = CupForceModel.load(FEM)
        print("\nF0 at 0 deg, measured fit / FEM: "
              + ", ".join(f"{x:g} mm {m.f0(x):.2f} / {fem.f0(x):.2f} N" for x in (4, 8, 12, 16)))
        print("angle factor, measured / FEM: "
              + ", ".join(f"{a:g} deg {m.g_angle(a):.2f} / {fem.g_angle(a):.2f}" for a in (0, 10, 15, 17.5, 20, 25)))

    bad = [r for r in rows if num(r.get("sealed_kpa")) is not None and num(r.get("sealed_kpa")) < 0.9 * vac(r)
           and F(r) > 0]
    if bad:
        print(f"\n{len(bad)} rows with force > 0 but sealed vacuum below 90 % of the set value "
              f"(partial seals; check the cup and restrictor):")
        for r in bad[:10]:
            print(f"  cup {r.get('cup_id')}, d {d(r):g} mm, {ang(r):g} deg: sealed {r.get('sealed_kpa')} of {vac(r):g} kPa")

    g = defaultdict(list)
    for r in rows:
        if pull(r) == "normal" and ang(r) <= 2 and flat(r):
            g[(d(r), round(vac(r)))].append(F(r))
    ratios = defaultdict(list)
    for (dd, v), vals in g.items():
        ref = g.get((dd, round(args.vacuum)))
        if ref and v != round(args.vacuum):
            ratios[v].append(np.mean(vals) / np.mean(ref))
    if ratios:
        print(f"\nvacuum level, force relative to {args.vacuum:g} kPa (0 deg, flat, mean over diameters):")
        for v in sorted(ratios):
            fem_r = FEM_DP.get(v)
            print(f"  {v:g} kPa: measured {np.mean(ratios[v]):.2f}" + (f", FEM {fem_r:.2f}" if fem_r else ""))

    pre = defaultdict(list)
    for r in nominal:
        if num(r.get("preload_n")) is not None and flat(r):
            pre[(round(ang(r) * 2) / 2, d(r), num(r.get("preload_n")))].append(F(r))
    if len({k[2] for k in pre}) > 1:
        print("\npreload effect (normal pulls at the nominal vacuum):")
        for k in sorted(pre):
            print(f"  {k[0]:g} deg, d {k[1]:g} mm, preload {k[2]:g} N: {mean_sd(pre[k])}")

    shear = defaultdict(list)
    normal0 = defaultdict(list)
    for r in rows:
        if abs(vac(r) - args.vacuum) <= args.tol and ang(r) <= 2 and flat(r):
            (shear if pull(r) == "shear" else normal0)[d(r)].append(F(r))
    for dd in sorted(shear):
        if normal0.get(dd):
            print(f"\nshear / normal pull-off at {dd:g} mm: {np.mean(shear[dd]) / np.mean(normal0[dd]):.2f} "
                  f"(the simulation uses cup friction 1.0, so about 1.0 when not pressed)")


if __name__ == "__main__":
    main()
