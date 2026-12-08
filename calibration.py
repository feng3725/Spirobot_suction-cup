"""Single-cup calibration: CSV -> fitted pull-off model F(d, angle, curvature).

CSV columns (one row per measurement; repeats are averaged):
    diameter_mm        cup diameter                                   required
    pulloff_n          measured normal pull-off force                 required
    angle_deg          tilt between cup axis and surface normal       optional, default 0
    surface_radius_mm  radius of curvature of the test surface        optional, blank/0/inf = flat
                       (positive = convex, e.g. a cylinder or sphere)
    notes              free text                                      optional

Model (multiplicative, each factor fitted from its own sweep):
    F(d, theta, x) = F0(d) * g_angle(theta) * g_curv(x),   x = d / R_surface
    F0(d)     power law a * d^n, fitted on flat, aligned rows (theta <= 2 deg).
              With a single diameter, n = 2 (force proportional to area) is
              assumed and reported.
    g_angle   piecewise-linear table from flat rows: mean F / F0(d) per angle,
              forced to 1 at 0 deg and made non-increasing.
    g_curv    the same for aligned rows on curved surfaces, as a function of
              the dimensionless curvature x = d / R. Concave contacts use
              g_curv(|x|).
    Outside the measured range the table holds its last value, so measure
    each sweep up to the point where the cup no longer holds.

Usage:
    python calibration.py fit data.csv --out calibration.json
    python calibration.py template calibration/TEMPLATE.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

ALIGNED_DEG = 2.0
COLUMNS = ["diameter_mm", "angle_deg", "surface_radius_mm", "pulloff_n", "notes"]


@dataclass
class CupForceModel:
    a: float                      # F0 = a * d_mm^n  (N)
    n: float
    angle_deg: List[float] = field(default_factory=lambda: [0.0])
    angle_factor: List[float] = field(default_factory=lambda: [1.0])
    curv_x: List[float] = field(default_factory=lambda: [0.0])
    curv_factor: List[float] = field(default_factory=lambda: [1.0])
    source: str = ""
    report: dict = field(default_factory=dict)

    # -------------------------------------------------------------- eval
    def f0(self, d_mm):
        return self.a * np.power(d_mm, self.n)

    def g_angle(self, theta_deg):
        return np.interp(theta_deg, self.angle_deg, self.angle_factor)

    def g_curv(self, x):
        return np.interp(np.abs(x), self.curv_x, self.curv_factor)

    def force(self, d_mm, theta_deg=0.0, x=0.0):
        return self.f0(d_mm) * self.g_angle(theta_deg) * self.g_curv(x)

    # -------------------------------------------------------------- io
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CupForceModel":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def placeholder(cls, pressure_kpa: float = 30.0) -> "CupForceModel":
        """F = pressure * area, no angle or curvature derating."""
        return cls(a=pressure_kpa * 1e3 * math.pi / 4 * 1e-6, n=2.0,
                   source=f"placeholder {pressure_kpa:g} kPa (uncalibrated)")


# ------------------------------------------------------------------ fit
def _read(path: Path) -> List[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f), start=2):
            if not any((v or "").strip() for v in r.values()):
                continue
            try:
                d = float(r["diameter_mm"])
                F = float(r["pulloff_n"])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"{path}:{i}: diameter_mm and pulloff_n must be numbers")
            ang = float(r.get("angle_deg") or 0.0)
            rad_s = (r.get("surface_radius_mm") or "").strip().lower()
            rad = math.inf if rad_s in ("", "0", "inf", "flat") else float(rad_s)
            if d <= 0 or F < 0 or ang < 0:
                raise ValueError(f"{path}:{i}: need diameter > 0, pulloff >= 0, angle >= 0")
            rows.append(dict(d=d, F=F, ang=ang, x=0.0 if math.isinf(rad) else d / rad, line=i))
    if not rows:
        raise ValueError(f"{path}: no data rows")
    return rows


def _table(keys: np.ndarray, ratios: np.ndarray):
    """Mean ratio per key, starting at (0, 1), non-increasing."""
    uk = np.unique(np.round(keys, 6))
    vals = [float(np.mean(ratios[np.isclose(keys, k, atol=1e-6)])) for k in uk]
    xs, ys = [0.0], [1.0]
    for k, v in zip(uk, vals):
        if k <= 1e-9:
            continue
        xs.append(float(k))
        ys.append(float(min(ys[-1], max(0.0, v))))
    return xs, ys, dict(zip(map(float, uk), vals))


def fit(path: str | Path) -> CupForceModel:
    path = Path(path)
    rows = _read(path)
    d = np.array([r["d"] for r in rows])
    F = np.array([r["F"] for r in rows])
    ang = np.array([r["ang"] for r in rows])
    x = np.array([r["x"] for r in rows])
    base = (ang <= ALIGNED_DEG) & (x == 0) & (F > 0)
    if not base.any():
        raise ValueError("need flat, aligned rows (angle <= 2 deg, flat surface) to fit F0(d)")

    warnings = []
    ud = np.unique(d[base])
    if len(ud) >= 2:
        n, loga = np.polyfit(np.log(d[base]), np.log(F[base]), 1)
        a = float(np.exp(loga))
        pred = np.log(a) + n * np.log(d[base])
        ss = np.sum((np.log(F[base]) - pred) ** 2)
        st = np.sum((np.log(F[base]) - np.log(F[base]).mean()) ** 2)
        r2 = float(1 - ss / st) if st > 0 else 1.0
    else:
        n = 2.0
        a = float(np.mean(F[base]) / ud[0] ** 2)
        r2 = None
        warnings.append(f"only one diameter ({ud[0]:g} mm): assumed F0 proportional to d^2")
    model = CupForceModel(a=a, n=float(n), source=str(path))

    # angle sweep: flat rows, any angle
    flat = x == 0
    ax, ay, a_raw = _table(ang[flat], F[flat] / model.f0(d[flat]))
    # curvature sweep: aligned rows on curved surfaces
    cm = (ang <= ALIGNED_DEG) & (x != 0)
    if cm.any():
        cx, cy, c_raw = _table(np.abs(x[cm]), F[cm] / model.f0(d[cm]))
    else:
        cx, cy, c_raw = [0.0], [1.0], {}
        warnings.append("no curved-surface rows: no curvature derating")
    if len(ax) == 1:
        warnings.append("no tilted rows: no angle derating")
    mixed = (ang > ALIGNED_DEG) & (x != 0)
    model.angle_deg, model.angle_factor = ax, ay
    model.curv_x, model.curv_factor = cx, cy

    check = None
    if mixed.any():
        pred = model.force(d[mixed], ang[mixed], x[mixed])
        check = {"n_rows": int(mixed.sum()),
                 "median_rel_error": float(np.median(np.abs(pred - F[mixed]) / np.maximum(F[mixed], 1e-9)))}
    model.report = {
        "rows": len(rows), "aligned_flat_rows": int(base.sum()),
        "diameters_mm": [float(v) for v in ud], "power_law_r2_log": r2,
        "angle_raw_ratio": a_raw, "curvature_raw_ratio": c_raw,
        "combined_angle_curvature_check": check, "warnings": warnings,
    }
    return model


def describe(m: CupForceModel) -> str:
    lines = [f"source: {m.source}",
             f"F0(d) = {m.a:.4g} * d_mm^{m.n:.3f} N   "
             f"(d=5 mm: {m.f0(5):.3f} N, d=10 mm: {m.f0(10):.3f} N)",
             "angle factor:     " + ", ".join(f"{a:g} deg -> {g:.2f}" for a, g in zip(m.angle_deg, m.angle_factor)),
             "curvature factor: " + ", ".join(f"d/R={c:.2f} -> {g:.2f}" for c, g in zip(m.curv_x, m.curv_factor))]
    rep = m.report or {}
    if rep.get("power_law_r2_log") is not None:
        lines.append(f"power-law fit R^2 (log): {rep['power_law_r2_log']:.3f}")
    if rep.get("combined_angle_curvature_check"):
        c = rep["combined_angle_curvature_check"]
        lines.append(f"multiplicative model on {c['n_rows']} tilted+curved rows: "
                     f"median relative error {c['median_rel_error']:.0%}")
    for w in rep.get("warnings", []):
        lines.append(f"WARNING: {w}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("csv")
    f.add_argument("--out", default="calibration.json")
    t = sub.add_parser("template")
    t.add_argument("path")
    s = sub.add_parser("show")
    s.add_argument("json")
    args = ap.parse_args()
    if args.cmd == "fit":
        m = fit(args.csv)
        m.save(args.out)
        print(describe(m))
        print(f"wrote {args.out}")
    elif args.cmd == "template":
        Path(args.path).parent.mkdir(parents=True, exist_ok=True)
        with open(args.path, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(COLUMNS)
        print(f"wrote {args.path}")
    else:
        print(describe(CupForceModel.load(args.json)))


if __name__ == "__main__":
    main()
