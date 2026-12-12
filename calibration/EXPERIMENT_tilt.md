> **Superseded (2026-12-11).** This plan is for the passive cups, which the simulation dropped from the design. The protocol for the active-cup design (arm stiffness, active cup calibration, plate validation) is `experiments/README.md`; its section B3 is the tilt test for active cups.

# Single-cup tilt experiment

**Goal:** measure how the pull-off force of one passive cup falls with the
tilt angle θ between the cup axis and the surface normal. This gives the
factor `g_angle(θ)` in `calibration.py`.

In the simulation, the angle factor is the largest unknown. In the earlier
runs with the synthetic factor (force 0 at 40°), cups that touched the object
kept a median of only 27 % of their force, and whether cups helped at all
depended on it.

## What you need

- **Cups.** Use the same material, shape and fabrication as the cups planned for the arm. Make at least 3 cups of the main size, d = 8 mm, which is mid-range on the arm. If you can, also make 3 cups of d = 4 mm, to check that the factor does not depend on size.
- **Force measurement.** A universal testing machine with a 10–50 N load cell is best. Otherwise, a digital force gauge (resolution 0.01 N) on a motorised or screw-driven vertical stage. Do not pull by hand: the pull rate changes the result.
- **Tilt wedges.** Print them with `python calibration/make_tilt_wedges.py`, which writes STLs to `calibration/fixtures/` for 0, 5, 10, 15, 20, 25, 30, 35, 40, 50 and 60°.
  - Each wedge is 80 × 80 mm, with a 5 mm thin end.
  - Print in PLA or PETG at about 15 % infill; the 50° and 60° wedges are large.
  - Check every printed angle with a protractor or an inclinometer app, and use the **measured** angle in the CSV.
- **Test surface.** One smooth plate, for example 3 mm cast acrylic cut to 70 × 70 mm. Fix it to each wedge with thin double-sided tape and clean it with isopropanol before each cup.
- **Cup holder.** A rigid stalk that clamps the cup on the machine axis.

## Set-up

1. Clamp the wedge on the machine base. The machine pulls vertically, so the cup axis is vertical and the surface is tilted by θ.
2. Align the cup centre over the centre of the test plate.
3. Before testing, decide the preload and keep it the same for the whole series. Use what the arm can actually press with: for an 8 mm cup on this arm, about 0.5–1 N. Write it down.

The force is measured along the cup axis, which is the machine axis. The
simulation applies the derated force along the contact normal. Below about
30° the difference is small: cos 30° = 0.87. If you can also tilt the pull
direction, measure a few angles with the pull along the surface normal too,
and note this in `notes`.

## Procedure (for each cup, each angle)

1. **Approach** at 1 mm/s until the force reaches the preload.
2. **Hold** at the preload for 5 s.
3. **Pull** up at a constant 1 mm/s, keeping this rate for the whole series.
4. **Record** the peak tensile force, which is the pull-off force.
5. **If the cup does not seal**, meaning it shows no tensile force above the noise (about 0.02 N), record `pulloff_n = 0`. These zeros matter, because they show where the curve ends.
6. **Repeat 3 times** per cup and angle. Shuffle the order of the angles; do not always go from 0° up. This keeps wear or slow material changes from looking like an angle effect.
7. **Stop increasing the angle** once all three cups give 0 at two angles in a row.

Minimum programme: 3 cups × 8–11 angles × 3 repeats ≈ 70–100 pulls for
d = 8 mm. At about 1 min per pull, plan on 2 hours per diameter.

## Recording

Add one row per pull to a copy of `calibration/TEMPLATE.csv`:

```
diameter_mm,angle_deg,surface_radius_mm,pulloff_n,notes
8,0,,0.62,"cup A, rep 1, preload 0.8 N, 1 mm/s, acrylic"
8,0,,0.58,"cup A, rep 2, ..."
8,10.3,,0.55,"cup A, rep 1, wedge 10 deg measured 10.3"
...
8,40.1,,0,"cup C, rep 3, no seal"
```

- Leave `surface_radius_mm` empty for a flat surface.
- Put the cup ID, repeat number, preload, pull rate and surface material in `notes`.
- Also add the 0° rows to the diameter data. They are your own measurement of F0(8 mm), and they replace the literature-scaled value.

## Using the data

```bash
python calibration.py fit my_tilt.csv --out calibration/measured.json
python experiment_flush.py --calibration calibration/measured.json   # quick check, about 7 min
python optimize.py --calibration calibration/measured.json ...       # full study
```

With tilt rows only, the fit prints "no curved-surface rows: no curvature
derating". The curvature sweep comes next and uses the same procedure on
cylinders of radius 50, 25, 15 and 10 mm instead of wedges.

Send me the CSV and I will check it before fitting: look for outliers, cup-to-cup
spread, and whether the factor depends on the diameter.
