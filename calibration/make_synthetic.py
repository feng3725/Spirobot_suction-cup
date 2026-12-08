"""Write SYNTHETIC_example.csv: made-up data for testing the pipeline only.

The numbers come from an invented ground truth, not from any experiment:
    F0 = 0.03 * d^2.1 N, angle factor 1 -> 0 between 0 and 40 deg,
    curvature factor 1 -> 0.2 between d/R = 0 and 0.8, 8 % noise.
Replace this file with your own measurements (same columns).
"""
import csv
import math
import random
from pathlib import Path

random.seed(1)
F0 = lambda d: 0.03 * d ** 2.1  # noqa: E731
g_ang = lambda t: max(0.0, 1 - (t / 40.0) ** 2)  # noqa: E731
g_cur = lambda x: max(0.2, 1 - x)  # noqa: E731
rows = []
for d in (4, 6, 8, 12, 16):                      # diameter sweep, flat, aligned
    rows += [(d, 0, "", F0(d)) for _ in range(3)]
for t in (10, 20, 30, 40):                       # angle sweep at d = 10 mm
    rows += [(10, t, "", F0(10) * g_ang(t)) for _ in range(3)]
for R in (50, 25, 15, 10):                       # curvature sweep at d = 8 mm
    rows += [(8, 0, R, F0(8) * g_cur(8 / R)) for _ in range(3)]
for t, R in ((20, 25), (10, 15)):                # a few combined rows
    rows += [(8, t, R, F0(8) * g_ang(t) * g_cur(8 / R)) for _ in range(3)]
out = Path(__file__).with_name("SYNTHETIC_example.csv")
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["diameter_mm", "angle_deg", "surface_radius_mm", "pulloff_n", "notes"])
    for d, t, R, F in rows:
        w.writerow([d, t, R, f"{F * (1 + random.gauss(0, 0.08)):.4f}", "SYNTHETIC - not measured"])
print(f"wrote {out} ({len(rows)} rows)")
