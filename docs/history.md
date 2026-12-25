# Development log (chronological)

This file is the full log of the study, in the order the work was done. Many
early statements were later corrected; the current results are in
`../README.md`. Main corrections:

- Early wrapping and plate numbers used rigid-in-torsion joints, arm friction
  1.0 (later 0.3, finally 0.7 for TPU), no gravity, an ideal vacuum supply,
  and slip measured in the world frame. The final test (README) has all of
  these fixed; torsion compliance in particular lowers wrapping forces a lot.
- The "gravity" rows of the 2026-12-10 wrapping check (`experiment_checks.py
  wrapgrav`, held 250/256) are wrong: dropped objects came to rest on the
  ground plane and counted as held. Ground collisions are now removed when
  gravity is on.
- `calibration/active/active_vacuum.json` (assumed) and `active_fem.json`
  (failure at 30 deg) are superseded by `active_fem_v2.json` (FEM: seals up
  to 15 deg, fails at 20 deg).
- The wrist lock and the retry rule first counted cups in contact; they now
  count cups that have sealed.
- Wrapping runs before 2026-12-11 used a 0.2 ms timestep, which is not
  converged once the joints are compliant in torsion (absolute wrapping
  forces about 15–30 % low). The final wrapping tests were rerun at 0.05 ms.
- "Standard arm" in this log means unit thickness 0.2 × base width (the GUI
  minimum, taken from a test case of the upstream repository). The design
  tool's default is 0.6 × base width. From 2026-12-12 the 0.2 arm is called
  the thin arm.
- The torsion sweeps (thin arm 2026-12-11, `t60` 2026-12-16) stopped the
  wrapping pull at 10 N, the usual cap of the wrapping test. Arms that are
  stiff in torsion reached it in up to 30 % of the runs, so their pull-off was
  underestimated and the gap to rigid looked closed from k_t/k_b = 10 on
  (`t60`). With a 40 N cap (2026-12-18) the requirement is k_t/k_b ≥ 30 on
  both arms, not ≥ 10 on the 0.6 arm. The final wrapping tests (k_t/k_b = 1.4)
  never reached 10 N and are not affected.
- The 2026-12-10 statement that the unit exported "with cone2 = 0" equals the
  simplified unit is wrong: that export also had cone1 = 0, because an empty
  command-line argument was read as 0. The simplified unit is the unit with
  cone1 = cone2 = 0. The "real" units with the default cuts (cone1 clamped to
  2.07° on the thin arm, cone2 15°) were exported correctly.

---

## Original README (kept as written)

These scripts add suction cups to the two-cable SpiRob model from
[OpenSpiRobs](https://github.com/ZhanchiWang/Open-Spiral-Robots), run
wrap-then-pull tests on primitives and real object meshes (EGAD, YCB), and
optimise the cup layout. The upstream repository is not modified.

Tested with Python 3.11, MuJoCo 4.1.0 and Optuna 5.1.0.

```bash
python -m venv .venv && . .venv/bin/activate
pip install mujoco numpy scipy optuna cmaes torch greenlet trimesh coacd rtree
cd spirob-suckers
python build_robot.py --out build/robot                  # SpiRob model (STL + XML)
python calibration.py fit my_cups.csv --out calibration.json   # your single-cup data
python objects.py fetch                                  # EGAD + YCB meshes (~290 MB, ~18 min)
python optimize.py --sampler gp --trials 48 --calibration calibration.json
```

## Files

| File | Purpose |
|---|---|
| `build_robot.py` | Builds the SpiRob model headlessly, without PySide6/VTK/CadQuery. It uses the same `ast` approach as `web/tests/fixtures/gen_fixtures.py`. |
| `suckers.py` | Adds cups to `robot.xml` according to a `SuckerLayout`. |
| `calibration.py` | Fits the single-cup model `F(d, angle, curvature)` from a CSV of measurements. |
| `calibration/` | `TEMPLATE.csv` (empty, with the column headers), plus `SYNTHETIC_example.csv/.json` and the script that generated them. **The synthetic data is invented and is only for testing the pipeline.** |
| `objects.py` | Downloads the EGAD evaluation set and a YCB subset, then normalises each mesh, makes a convex decomposition (CoACD) and estimates local surface curvature. |
| `scene_objects.py` | Object specs (primitives or meshes): builds the MuJoCo body and looks up curvature. |
| `scenarios.py` | Draws random scenarios (object, size, mass, pose, height, pull direction) from disjoint train and test object pools. |
| `pulloff_test.py` | One wrap, release, settle and force-ramp run, with optional per-step cup derating. Also the three-way cylinder comparison (`--compare`). |
| `check_adhesion.py` | Checks the single-cup contact model in MuJoCo. |
| `experiment_flush.py` | Paired comparison of flush, protruding and adhesion-free cups on the held-out scenarios. |
| `optimize.py` | Bayesian optimisation (Optuna `GPSampler`) or CMA-ES (`CmaEsSampler`), followed by held-out validation. |

## Cup calibration (`calibration.py`)

**CSV format.** One row per measurement; repeats are averaged. `calibration/TEMPLATE.csv` has the headers.

| Column | Meaning |
|---|---|
| `diameter_mm` | Cup diameter (required). |
| `pulloff_n` | Measured normal pull-off force (required). |
| `angle_deg` | Tilt between the cup axis and the surface normal (default 0). |
| `surface_radius_mm` | Radius of the test surface. Blank, 0 or `inf` means flat; positive means convex. |
| `notes` | Free text. |

**Model.** `F = F0(d) · g_angle(θ) · g_curv(d/R)`, with each factor fitted from its own sweep:
- `F0(d) = a · d^n`, fitted on flat, aligned rows (θ ≤ 2°). With a single diameter, n = 2 (force proportional to area) is assumed and a warning is printed.
- `g_angle` and `g_curv` are piecewise-linear tables: the measured ratio to `F0`, starting at 1 and made non-increasing. Outside the measured range they hold the last value.
- If the CSV contains rows that are both tilted and curved, the fit report gives the median error of the multiplicative assumption on those rows.

**Measurements needed.** Use the same cup material, test-surface material and preload as on the robot.
1. Diameter sweep: flat surface, aligned, at least 3 diameters covering the range the layout uses (about 1.5–16 mm on this arm), at least 3 repeats each.
2. Angle sweep at one diameter: 0°, 10°, 20°, … until the cup no longer holds.
3. Curvature sweep at one diameter: aligned on cylinders or spheres of several radii, up to d/R ≈ 0.8 or until the cup fails.
4. A few combined tilted-and-curved rows, to check the multiplicative assumption.

**Use in simulation.**
- Each cup starts with `geom_adhesion = F0(d)`.
- Every 10 steps (2 ms), each cup touching the object is derated. The angle is measured between the cup body's +y axis and the contact normal. The curvature comes from the object's local radius at the contact point: the radius for cylinders and spheres, flat for box faces, and a sphere fit for meshes.
- Without `--calibration`, the old uncalibrated value of 30 kPa × area is used, with no derating.

Fitting the synthetic file recovers its invented ground truth: a = 0.033 and n = 2.05, against a true 0.03 and 2.1.

### Calibration sources (status 2026-12-07)

| Source | What it gives | Files |
|---|---|---|
| Literature | One usable passive cup in air: Iwasaki et al. 2020, 10 mm Ecoflex 00-30, 0.9 N. No usable tilt or curvature data was found. | `calibration/literature/` |
| FEM (axisymmetric, flat, aligned) | Shape of F0(d), which is exactly ∝ d² by construction; sensitivity to friction, modulus and wall shape. | `fem/` (see `fem/README.md`) |
| FEM + literature | F0 = 0.009 · d² N (FEM d² shape, scaled so 10 mm = 0.9 N). That is about 4× weaker than the synthetic F0 used in the optimisation runs above. | `calibration/fem_lit/fem_lit_noderate.json` (no derating), `fem_lit_synthetic_derate.json` (real-ish F0, **synthetic** angle/curvature factors) |
| Experiment | Tilt factor g_angle, then the curvature factor. | plan: `calibration/EXPERIMENT_tilt.md`, wedges: `calibration/make_tilt_wedges.py` |

| FEM sphere (axisymmetric) | Curvature factor: about 1.0 up to d/R ≈ 0.5, then a step to about 0.58 (solver-branch dependent position). | `fem/fem_sphere_curvature_sweep.csv`, `fem/results/sphere/` |
| FEM 3D tilt (d = 8 mm) | Angle factor: 1.0 at 0°, 0.48 at 15° (uncertain about 2.3×, depends on whether µm rim gaps leak), 0 at 30° (no seal at the baseline preload). | `fem/suction_cup_3d.py`, `fem/fem_tilt3d_sweep.csv` |
| FEM-only model | F0 from FEM + literature, angle and curvature factors from FEM. | `calibration/fem_lit/fem_full.json` |

### Flush vs protruding, rerun with the new calibrations (256 held-out scenarios)

| Calibration | flush − no cups | protruding − no cups | flush − protruding |
|---|---|---|---|
| synthetic (old, F0 about 4× too strong) | +0.083 ± 0.040 | −0.018 ± 0.048 | +0.102 ± 0.054 |
| FEM + literature F0, no derating | +0.081 ± 0.043 | −0.016 ± 0.048 | +0.097 ± 0.051 |
| FEM + literature F0, synthetic derating | +0.046 ± 0.040 | −0.035 ± 0.050 | +0.081 ± 0.048 |
| FEM-only model (`fem_full.json`) | +0.055 ± 0.036 | −0.090 ± 0.050 | +0.145 ± 0.049 |

- "Flush beats protruding" holds under every calibration (about 2–3 SE).
- "Flush beats no cups" is +0.05 to +0.08, about 1.2–2 SE. With the weaker, realistic F0 it is no longer clearly significant.
- With the FEM angle factor, protruding cups are worse than no cups (−0.090 ± 0.050): their contacts are tilted, keep almost no suction, and only change the wrap.

All optimisation results above used the fully synthetic calibration. They need rerunning once measured tilt data exists.

## Objects and random scenarios

**Objects.**
- 49 EGAD evaluation objects ([EGAD](https://dougsm.github.io/egad/), 7 shape-complexity × 7 grasp-difficulty levels; code licensed BSD-3, check the dataset page for the data licence).
- 17 YCB objects ([YCB](http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/), Google 16k scans, CC BY 4.0).
- Objects are split by a fixed name hash into a train pool (41 objects) and a test pool (24). YCB objects larger than 125 mm are left out, which drops the banana.

**Each scenario draws:**
- An object: 20 % primitives (cylinder, sphere, box), 80 % meshes.
- A size: EGAD and primitives get a largest extent of 45–90 mm; YCB objects get their real size × 0.85–1.15.
- A density of 300–900 kg/m³, with mass clipped to 10–300 g.
- Friction 0.5–1.0, a uniformly random orientation, a height of 270–360 mm and an x offset of ±10 mm.
- A pull direction: ±x (40 %), away from the arm (30 %) or a random unit vector (30 %).

**Placement.** The object starts 2 mm clear of the straight arm's inner face, taking its rotated shape into account. Before this change, the cylinder centre was placed 1.1 mm closer to the arm. That 1.1 mm alone changes the reference cylinder result from 1.11 N to 0.38 N, which shows how sensitive single runs are.

## Layout optimisation (`optimize.py`)

**Search space.** `size_ratio` 0.03–0.25, `size_exponent` 0–1.5, `spacing` 1–4, `coverage` 0.2–1.0, `row_mode` (0 = one row, 1 = two staggered rows, 2 = two full rows), `lip_ratio` 0.02–0.5 (cup protrusion / diameter, log scale). Trial 0 is the reference layout (lip 0.25), trial 1 the same layout with flush cups (lip 0.02); both are always validated.

**Constraint.** Total cup area must lie between `--min-area-fraction` (default 50 %) of the budget and the budget, which is the reference layout's area (k = 0.15, p = 1, every unit): 725 mm².

**Choosing the winner.** After the trials, the top `--reeval-top` (6) layouts and both references are re-evaluated on `--reeval-draws` (2) fresh draws; validation takes the best by the mean over all evaluations. GP receives it through `Trial.set_constraint`; CMA-ES receives a penalty.

**Random mode (default).**
- Every ask/tell batch draws 192 fresh scenarios from the train pool. The arm without cups runs on the same draw inside the batch, and the objective is the layout's value minus the no-cup value. This cancels batch-to-batch difficulty (the no-cup value varied from −0.30 to −0.03 between draws).
- `--fixed-scenarios` restores one shared draw for all trials (the earlier setup, which overfitted).
- Validation uses 256 scenarios from the test pool, so the objects are ones the optimiser never saw.
- Tendon force is 30 N. At 15 N, only 5 of 24 random objects were held at all after release; at 30 N, 15 of 24 were.
- The force ramp is 5 N/s, capped at 10 N.

**Objective (`--objective`).**
- `log` (default): the mean of log(F + 0.1 N). Pull-off forces on random objects range from 0.03 to 10 N, and a plain mean is dominated by the few strongest grasps. In a 48-scenario pilot, `log` and `success` separated layouts by about the same number of standard errors, but `log` is continuous.
- `mean` and `success` (share of runs with F ≥ `--success-n`) are also available.

**Validation report.** For each layout it gives the held-out objective ± SE and the **paired** difference to the reference layout on the same scenarios, which cancels the scenario-to-scenario spread. It also gives the mean force, success rate, force by pull direction and the mean number of cups touching.

**Running long studies.** Long runs should be split into chunks, because background processes do not survive in this sandbox:

```bash
python optimize.py --trials 16 --no-validate --calibration calibration.json   # 2 batches, ~15-20 min on 8 cores
python optimize.py --trials 32 --no-validate --calibration calibration.json   # resumes
python optimize.py --trials 32 --calibration calibration.json                 # validation only, ~8 min
```

`--scenarios cylinders` reproduces the earlier fixed-cylinder setup.

### Results: GP, 32 trials, fresh 192 scenarios per batch, SYNTHETIC calibration (2026-12-07)

Cup forces come from invented data, so these numbers test the method, not real cups.

Held-out validation, 256 scenarios on unseen objects (log objective, paired difference to the reference layout):

| Layout | Train (vs no cups) | Held-out obj ± SE | Paired vs reference | Cups touching |
|---|---|---|---|---|
| reference (k 0.15, p 1.0, every unit) | −0.026 | 0.010 ± 0.091 | 0 | 1.3 |
| no cups | 0 | 0.029 ± 0.091 | +0.018 ± 0.048 | 0 |
| GP #27 (k 0.03, 20 % coverage, 0 mm² of cups) | +0.067 | 0.018 ± 0.092 | +0.008 ± 0.047 | 0.0 |
| GP #5 (k 0.245, every 2nd unit) | +0.050 | 0.022 ± 0.090 | +0.011 ± 0.054 | 0.4 |
| GP #4 (k 0.05, every 4th unit, 2 rows) | +0.029 | 0.039 ± 0.092 | +0.028 ± 0.046 | 0.1 |

What these results show:
- **The overfitting is gone.** Training and held-out values now agree within about one SE, and the paired SE is 0.05, roughly half the earlier 0.06–0.13.
- **No layout differs measurably from no cups.** All differences are within ±0.03, below one SE. The earlier "reference beats no cups by 0.095" was noise.
- **The optimiser drifted towards near-empty layouts.** #27 has 0 mm² of cup area and scored +0.067 in training. That value is pure noise and sets the noise floor of a single 192-scenario trial at about ±0.07.
- **Two cup effects cancel.** Split by whether any reference cup touched the object after release, the paired difference reference − no cups is +0.18 ± 0.06 where cups touched (127 of 256 scenarios) and −0.22 ± 0.07 where none touched. The split uses an outcome of the reference run, so it is indicative only. The likely mechanism is that the protruding cup contact spheres change how the arm wraps, which costs hold when no cup ends up sealing.
- **Derating removes most cup force.** Where cups touch, the median remaining force factor is 0.27, and 46 % of contacts keep less than 20 %, mostly from tilt.

The layout statistics are no longer the bottleneck. Cups help only in the half of grasps where they touch, and they cost hold in the rest.

### Flush vs protruding cups (`experiment_flush.py`, SYNTHETIC calibration)

The same 256 held-out scenarios, run with four versions of the arm: no cups; the reference layout with cups protruding 0.25 d (as before); the same geometry with adhesion 0 (geometry only); and the reference layout with cups nearly flush (0.02 d).

| Comparison (log objective, paired) | Difference ± SE |
|---|---|
| protruding − no cups | −0.018 ± 0.048 |
| protruding, adhesion 0 − no cups (geometry only) | −0.024 ± 0.047 |
| protruding − protruding, adhesion 0 (adhesion only) | +0.006 ± 0.044 |
| **flush − no cups** | **+0.083 ± 0.040** |
| flush − protruding | +0.102 ± 0.054 |

- The geometry of the protrusion alone costs little and is not significant, so the earlier guess (the cups change how the arm wraps) is not supported.
- Protruding cups add essentially nothing through adhesion. Their contacts are tilted: the median remaining force factor is 0.27.
- Flush cups touch less often (44 of 256 scenarios, against 127), but stay better aligned (median factor 0.46) and give the first cup gain above about 2 SE: success rate (≥ 1 N) 0.59 against 0.55, mean force 2.68 N against 2.52 N.
- The earlier split by "cup touched or not" was biased, because it was selected on the protruding run's own outcome. Use the overall paired differences above.
- `lip_ratio` is now a design variable in `optimize.py` (see below).

### Results: GP with `lip_ratio`, 32 trials, SYNTHETIC calibration (2026-12-07)

Held-out validation on the same 256 scenarios, paired against the reference layout:

| Layout | Train (vs no cups) | Held-out obj ± SE | Paired vs reference | ≥ 1 N |
|---|---|---|---|---|
| **flush ref (k 0.15, p 1, every unit, lip 0.02)** | +0.029 | **0.112 ± 0.091** | **+0.102 ± 0.054** | 0.59 |
| no cups | 0 | 0.029 ± 0.091 | +0.018 ± 0.048 | 0.55 |
| reference (lip 0.25) | −0.026 | 0.010 ± 0.091 | 0 | 0.52 |
| GP #6 (k 0.056, staggered rows, lip 0.076) | +0.061 | −0.004 ± 0.092 | −0.015 ± 0.051 | 0.54 |
| GP #25 (k 0.03, 2 rows, lip 0.02) | +0.081 | −0.011 ± 0.092 | −0.022 ± 0.055 | 0.54 |
| GP #30 (k 0.03, staggered rows, lip 0.02) | +0.051 | −0.030 ± 0.092 | −0.041 ± 0.054 | 0.53 |

- **The optimiser learned to keep cups flush.** Most of its best trials have lip ≈ 0.02.
- **It did not find the best layout, the hand-made flush reference did.** The flush reference scored only +0.029 in its single training evaluation, while noise-favoured trials reached +0.08. With one noisy evaluation per trial (noise about ±0.07) and the "best observed value" rule, the final pick is mostly chosen by noise.
- **The GP drifted to tiny cups** (k 0.03, 18–88 mm² of 725 mm²). Such layouts behave like no cups, and there are many of them, so one of them always gets a lucky score.
- Possible fixes: choose the winner by the GP posterior mean or by re-evaluating the top candidates on fresh draws, and set a minimum cup area so the search compares ways of distributing the cups, not whether to have them.

### Results: minimum area 50 % + re-evaluation of the top 6, SYNTHETIC calibration (2026-12-07)

52 trials (24 simulated, 24 rejected by the area limits, 4 lost to an interrupted run), then the top 6 plus both references re-evaluated on 2 fresh 192-scenario draws, then the best 3 by mean over 3 evaluations validated on the same 256 held-out scenarios. About 1.5 h on 8 cores, run in chunks of one batch or one draw (≤ 11 min each).

| Layout | Selection score (mean of 3) | Held-out obj ± SE | Paired vs reference |
|---|---|---|---|
| flush ref (k 0.15, p 1, lip 0.02) | +0.002 | 0.112 ± 0.091 | +0.102 ± 0.054 |
| GP #49 (k 0.115, p 0, lip 0.5) | +0.056 | 0.097 ± 0.093 | +0.087 ± 0.049 |
| GP #18 (k 0.097, p 0, lip 0.5) | +0.058 | 0.072 ± 0.093 | +0.061 ± 0.055 |
| GP #40 (k 0.113, p 0.37, lip 0.2) | +0.061 | 0.042 ± 0.092 | +0.031 ± 0.054 |
| no cups | 0 | 0.029 ± 0.091 | +0.018 ± 0.048 |
| reference (lip 0.25) | −0.004 | 0.010 ± 0.091 | 0 |

- **The minimum area worked.** Winners use 418–529 mm² of cups instead of 18–88 mm², and all three beat the reference on unseen objects.
- **The selection still cannot rank the top layouts.** The flush reference ranked last by selection score (single draws −0.055 to +0.032) but is best held-out. Three 192-scenario evaluations give an SE of about 0.03, while the top layouts differ by about 0.03–0.06. The train and test object pools may also favour different layouts.
- **Two different designs reach a similar gain over no cups (about +0.07 to +0.08):** self-similar flush cups, and uniform cups (p = 0, d ≈ 8–9 mm) that protrude half a diameter. Under the synthetic calibration they cannot be separated.
- With invented cup forces, further optimisation has little value. Real single-cup data is now the main open item.

### Results: full optimisation with the FEM-only calibration (`fem_full.json`, 2026-12-08)

51 trials (23 simulated, 28 rejected by the area limits), top 6 + both references re-evaluated on 2 fresh draws, best 3 validated on 256 held-out scenarios.

| Layout | Selection score | Held-out vs no cups (paired) | Cups placed | Cups touching |
|---|---|---|---|---|
| **flush ref (k 0.15, p 1, every unit, lip 0.02)** | −0.006 | **+0.055 ± 0.036** | 24 on links 1–24, 1.5–12.6 mm | 0.3 |
| GP #32 (k 0.134, p 0.31, lip 0.02) | +0.022 | +0.035 ± 0.031 | 7 on links 1–7, 9.5–11.3 mm | 0.0 |
| GP #41 (k 0.131, p 0.09, lip 0.075) | +0.039 | −0.011 ± 0.034 | 6 on links 1–6 | 0.0 |
| GP #36 (k 0.145, p 0, lip 0.02) | +0.048 | −0.049 ± 0.039 | 4 on links 1–4, 12.2 mm | 0.0 |
| reference (lip 0.25) | −0.036 | −0.090 ± 0.050 | 24 on links 1–24 | 1.3 |

- **The optimiser did not find a useful layout.** Its winners have near-uniform cups (p ≈ 0–0.3) that only fit on the 4–7 base units and never touch the object. Their scores are noise plus small mass/geometry effects.
- **The best layout is still the hand-set flush, self-similar one**, but it beats no cups by only about 1.5 SE.
- **Why:** with realistic F0 (0.009·d² N) and the FEM tilt factor (0 at 30°), cups that touch keep little force, so total cup benefit is small compared with the selection noise (about ±0.03 after re-evaluation). The search cannot separate layouts whose true differences are smaller than that.
- **What would change it:** measured tilt data (if real cups tolerate more tilt than the FEM, cups matter more), a stronger cup design, or restricting the search to self-similar layouts (p ≥ 0.8) so cups actually reach the distal, wrapping units.

### Tilt tolerance sweep (`experiment_tilt_tolerance.py`, 2026-12-08)

FEM-only calibration, with the FEM angle-factor shape stretched so that cups fail at 30°, 45°, 60°, or not at all (90°). Same 256 held-out scenarios, paired against no cups.

| Cups fail at | flush − no cups | protruding − no cups | median force factor (flush / protruding) |
|---|---|---|---|
| 30° (FEM) | +0.055 ± 0.036 | −0.090 ± 0.050 | 0.49 / 0.24 |
| 45° | +0.051 ± 0.044 | −0.040 ± 0.050 | 0.54 / 0.40 |
| 60° | +0.059 ± 0.040 | −0.051 ± 0.045 | 0.53 / 0.45 |
| never (no tilt derating) | +0.041 ± 0.040 | −0.004 ± 0.047 | 0.99 / 0.58 |

- **Tilt tolerance is not the bottleneck.** Flush cups give about +0.05 whatever the tilt tolerance; protruding cups never beat no cups even with no tilt derating.
- Earlier, a 4× stronger F0 (synthetic) gave only +0.083. So neither cup strength nor tilt tolerance moves the result much.
- **The bottleneck is contact:** flush cups touch the object in only about 0.3 cups per grasp on average. Most of the hold comes from link friction, and the cups rarely sit where the arm presses on the object.

### Where the arm touches the object (`contact_map.py`, 2026-12-08)

Arm without cups, 256 held-out scenarios, contact force share averaged per grasp (after release):

| Where on the unit | Share |
|---|---|
| Inner face plane, object touching **one long edge only** (tilted across the thin unit) | 47 % |
| Inner face plane, line contact across the face | 15 % |
| Side faces, back half | 16 % |
| Sloped faces at the joints | 12 % |
| Back of the arm (−y) | 11 % |

- Along each inner face, force concentrates towards the distal end (41 % in the last fifth).
- MuJoCo reports a line contact across a flat face as its two end points (checked with a cylinder on a plate), so "edge" counts include real line contacts; the split above separates them by checking for a paired point on the other edge.

### Cup placement and arm shape (`experiment_placement.py`, FEM-only calibration)

Paired difference to no cups on the same 256 held-out scenarios:

| Design | vs no cups | Grasps with a cup touching | Median force left on touching cups |
|---|---|---|---|
| centre, k 0.15 (flush ref) | +0.055 ± 0.036 | 38 | 0.49 |
| centre, k 0.099 (same area as below) | +0.039 ± 0.033 | 31 | 0.60 |
| centre, k 0.099, distal end of face | +0.039 ± 0.047 | 49 | 0.35 |
| 2 rows at ±t/4, k 0.07 | +0.016 ± 0.043 | 41 | 0.66 |
| 2 rows at the face edges, k 0.07 | −0.028 ± 0.043 | 43 | 0.62 |
| 2 rows at the edges, distal | −0.030 ± 0.044 | 63 | 0.38 |
| **arm 2× thicker** (thickness 0.4 × base width): centre k 0.15 | −0.035 ± 0.026 | – | – |
| arm 2× thicker: 2 rows ±t/4 / edges, k 0.15 | −0.003 / −0.017 ± 0.033 | – | – |
| **arm friction 0.3, objects 0.15–0.5**: centre k 0.15 | −0.004 ± 0.018 | – | – |

- Moving cups to the edges or the distal end makes them touch more often (up to 63 of 256 grasps), but those contacts are tilted and keep little force. No placement gives a measurable gain.
- The 2× thicker arm grasps much better by itself (success ≥ 1 N rises from 0.55 to about 0.75), but cups still add nothing.
- **Modelling issue found:** MuJoCo uses the larger of the two friction coefficients, and the arm links had the default μ = 1.0, so the object friction range (0.5–1.0) never mattered. With a PLA-like arm (μ 0.3) grasps get much weaker (held 90/256, mean 1.09 N), and cups still add nothing (−0.004 ± 0.018). `TestConfig.arm_friction` now sets it; earlier results all used μ = 1.0.
- **Why cups do not matter here:** the cups sitting where the arm presses (mid and distal units) are small (about 1.5–4.5 mm with k 0.15), so their realistic pull-off force is 0.02–0.2 N, against arm holds of about 1–3 N. The 4× stronger synthetic F0 gave only +0.08.
- A layout optimisation over these variables would only search noise, so it was not run.

### Active vacuum cups on the base links, and flat plates (`experiment_flat.py`, 2026-12-08)

**Active cup model (assumed, not measured):** F0 = 60 kPa × 0.8 × rim area = 0.0377·d² N, 4.2× the passive FEM+literature value; angle factor = FEM shape stretched to fail at 45° (the pump makes up for small leaks); curvature factor from the FEM. File: `calibration/active/active_vacuum.json`.

**Where a tube fits:** a 2 mm OD tube needs about 6 mm of link thickness (links 1–12), a 4 mm tube about 9 mm (links 1–7/8). `SuckerLayout.max_link` limits cups to those links.

**Wrapping (256 held-out scenarios, vs no cups):** active cups do not help (links 1–12: +0.040 ± 0.029; links 1–8: +0.029 ± 0.030; links 1–8 with lip 0.1: +0.049 ± 0.028), because the base links rarely touch wrapped objects.

**Flat plates** (192 plates, 60–150 × 40–120 × 2–6 mm, acrylic density, friction 0.3–0.6, arm friction 0.3; plate tilted to follow the arm taper, pressed on with 2 N, then pulled normal / along the arm / random):

| Design (k 0.15, one cup per link, links 1–8 unless noted) | Held ≥ 1 N | Mean pull-off | Normal | Shear | Cups touching |
|---|---|---|---|---|---|
| no cups | 0.00 | 0.23 N | 0.22 | 0.25 | 0 |
| active, flush (lip 0.02) | 0.02 | 0.26 N | 0.27 | 0.27 | 0.03 |
| active, lip 0.05 | 0.06 | 0.39 N | 0.42 | 0.42 | 0.30 |
| **active, lip 0.1** | **0.64** | **3.20 N** | 2.82 | 4.44 | 3.10 |
| active, lip 0.1, distal on the face | 0.61 | 3.07 N | 2.63 | 4.39 | 2.93 |
| active, lip 0.1, links 1–12 | 0.61 | 3.09 N | 2.63 | 4.40 | 2.93 |
| active, lip 0.2 | 0.40 | 2.12 N | 1.17 | 3.56 | 1.98 |
| passive (FEM), lip 0.1, distal | 0.23 | 0.61 N | 0.53 | 0.81 | 1.71 |

- **This is where cups add a capability:** without cups the arm cannot hold a plate at all (0 of 192 at ≥ 1 N); active cups on links 1–8 hold 64 % of plates at ≥ 1 N, about 14× the mean pull-off.
- **Lip height has an optimum near 0.1 d (about 1.3 mm on link 1).** The straight arm's inner faces form a sawtooth (each face parallel to the axis, stepping inward along the taper), so a plate rests on the face corners and misses flush cups. Too much lip (0.2) makes cups tilt and lifts the plate off the other cups.
- **Lip 0.1 does not hurt wrapping** with active cups on links 1–8 (+0.049 ± 0.028), unlike the 0.25 lip on all links earlier.
- Passive cups also help plates (23 % held), but about 5× less than active.
- Adding cups on links 9–12 changes nothing for plates: the plates sit on links 1–7.
- **Caveats:** the active cup force and its tilt tolerance are assumptions; the link geometry is the plain extrusion without cone cuts or the elastic layer, which sets the sawtooth and therefore the best lip height; the 2 N press stands in for pressing the arm onto a plate on a table.

### Picking plates off a table (`flat_grasp.py`) and layout optimisation (`opt_flat.py`, 2026-12-08)

**Protocol** (replaces the 2 N external press): the plate lies on a table, both tilted to follow the arm taper. Gravity acts on the plate towards the table. The table is driven along the plate normal by a force-limited position actuator (= the arm pressing down with 1–4 N, random per plate), then retracts 20 mm. "Picked" = the plate stays on the arm under its own weight (moved < 5 mm); then an extra pull (normal / along the arm / random) gives the pull-off. Arm friction 0.3, active vacuum cups (assumed model), one cup per link.

**Optimisation:** GP, 64 trials on 96 training plates (about 12 min), then validation on 192 other plates and a wrapping check on the 256 held-out wrapping scenarios.

| Layout | Picked | Held ≥ 1 N | Mean pull-off | Normal / shear / random | vs reference (log, paired) | Wrapping vs no cups |
|---|---|---|---|---|---|---|
| **GP #40: k 0.20, p 1.5, lip 0.039, distal end of face (z 1.0), links 1–11** | **0.91** | 0.91 | **6.07 N** | 5.25 / 7.38 / 5.54 | **+0.697 ± 0.082** | +0.038 ± 0.033 |
| GP #32 (same, links 1–10) | 0.90 | 0.90 | 5.95 N | 5.20 / 7.33 / 5.14 | +0.665 ± 0.079 | – |
| reference: k 0.15, p 1, lip 0.1, centre, links 1–8 | 0.85 | 0.78 | 3.56 N | 3.19 / 4.39 / 2.85 | 0 | +0.049 ± 0.028 |
| no cups | 0.00 | 0.00 | 0 | – | −3.00 ± 0.10 | 0 |

Best layout, cup diameter / lip per link: L1 16.7/0.65 mm, L2 14.6/0.57, L3 12.7/0.50, L4 11.1/0.43, L5 9.7/0.38, L6 8.4/0.33, L7 7.4/0.29, L8 6.4/0.25, L9 5.6/0.22, L10 4.9/0.19, L11 4.3/0.17 mm.

- **The optimiser found a clearly better layout than the hand-set one:** 1.7× the mean pull-off, more plates picked, and the gain holds on unseen plates (+0.70 ± 0.08, about 8 SE).
- **What it learned:** cups as large as the link allows (k 0.20 = full link thickness on link 1), at the **distal end** of each inner face, where the plate touches the sawtooth of faces, with a **small** lip (about 0.04 d, 0.2–0.65 mm). The distal position makes the earlier, larger lip (0.1) unnecessary.
- **Wrapping is not hurt** (+0.038 ± 0.033, same as the reference).
- Cups on links 9–12 add little (links 1–10, 1–11 and 1–12 are within 0.03 of each other), so links 1–10 is a practical choice if tubing is hard.
- **Caveats:** three variables ended at their search bounds (k at the largest cup that fits, p = 1.5, z = 1), so the true optimum may lie slightly beyond (for example, cups larger than the link thickness would need a wider link). The cup force is the assumed active model, and the sawtooth comes from the simplified link geometry; real printed links will change the best lip and position, so test them physically.

### Active cup from FEM, and a wider arm (2026-12-09)

**Active vacuum FEM** (`fem/` `--active-dp`, pump holds 60 kPa below ambient, ideal pump, no leakage):
- Flat, aligned: F0 = 0.0196·d² N (exact d² scaling; 8 mm 1.25 N, 42 % of dp·πd²/4). About half the earlier assumed 0.0377·d². dp 40 / 80 kPa at 8 mm: 0.95 / 1.56 N; μ 0.4 MPa: 1.56 N.
- 3D tilt, d = 8 mm, 1 N preload: 0° 1.27 N, 15° 1.57 N, 30° and 45° no seal (the rim never closes a ring at 1 N preload; the coarse 20×4×8 mesh agrees).
- Calibration `calibration/active/active_fem.json`: F0 from the FEM, angle factor 1 up to 15° (the 15° gain is capped), linear to 0 at 30°, curvature factor from the passive sphere FEM. The failure angle between 15° and 30° is not resolved.

**Plates, standard arm, FEM active calibration** (validation on 192 unseen plates, paired vs the hand-set reference):

| Layout | Picked | Mean pull-off | vs reference |
|---|---|---|---|
| previous best (k 0.20, p 1.5, lip 0.039, distal, links 1–11) | 0.89 | 4.17 N | +0.645 ± 0.071 |
| new GP best #52 (k 0.187, p 1.5, lip 0.097, proximal, links 1–7) | 0.88 | 3.27 N | +0.332 ± 0.079 |
| reference (k 0.15, p 1, lip 0.1, centre, links 1–8) | 0.84 | 2.38 N | 0 |

The rerun GP (64 trials) did not rediscover the previous optimum, which is still the best design under the FEM calibration. The search space has two separate good regions (distal + small lip, proximal + larger lip).

**Wider arm** (`build_robot.py --thickness-ratio 0.3`, link 1 is 25 mm thick instead of 17 mm; k up to 0.27, p up to 3; previous best enqueued as a start point):

| Layout | Picked | Mean pull-off | vs reference (same arm) | Wrapping vs no cups (same arm) |
|---|---|---|---|---|
| **GP #41: k 0.27, p 1.92, lip 0.039, z 0.87, links 1–12** | 0.90 | **6.06 N** | +1.19 ± 0.10 | – |
| GP #49: k 0.267, p 1.72, lip 0.038, z 0.73, links 1–12 | 0.89 | 5.98 N | +1.17 ± 0.10 | −0.037 ± 0.037 |
| reference | 0.77 | 2.30 N | 0 | −0.032 ± 0.030 |

- A 50 % thicker arm lets cups about 1.35× larger in diameter, which gives about 1.45× the mean pull-off of the best standard-arm design (6.0 vs 4.2 N).
- The optimum moved from p 1.5 to about 1.7–1.9: cups shrink faster towards the tip, which keeps the large base cups.
- k is again at its bound (the cup fills the link); more grip needs still wider links or two cups per link.
- Cups do not change wrapping on the wider arm. How the thicker arm itself wraps compared with the standard arm was not checked here (an earlier 0.4 thickness arm wrapped better than the standard one).

### Wrapping of the arm itself: standard vs wider arm (`experiment_arm_width.py`, 2026-12-09)

No cups, same 256 held-out wrapping scenarios, 30 N tendon, paired against the standard arm:

| Arm friction | Arm (link 1 thickness) | Held | ≥ 1 N | Mean pull-off | vs standard (log, paired) |
|---|---|---|---|---|---|
| 1.0 | standard (16.7 mm) | 164/256 | 0.55 | 2.52 N | 0 |
| 1.0 | wider, thickness ratio 0.3 (25.1 mm) | 191/256 | 0.66 | 2.90 N | +0.296 ± 0.062 |
| 0.3 | standard | 143/256 | 0.49 | 2.11 N | 0 |
| 0.3 | wider | 174/256 | 0.60 | 2.49 N | +0.318 ± 0.059 |

- The wider arm wraps better at both frictions (about 5 SE), in every pull direction. It holds more objects because a thicker unit gives a wider contact band, so tilted objects slip off less easily.
- **Caveat:** the simulated joint stiffness does not depend on unit thickness (the same `xml_generator.py` stiffness is used). A real printed arm that is 1.5× thicker has a stiffer elastic layer and needs more tendon force to curl the same way. Check the bending stiffness of a printed wide arm, or scale the tendon force, before relying on this.

### Robustness checks (2026-12-10)

**1. Real link geometry (cone cuts).** `tools_export_baselink.ts` exports the upstream base link with the web tool's OpenCascade (wasm; CadQuery needs libGL, which this sandbox lacks). Copy it to `Open-Spiral-Robots/web/` and run `npx tsx export_baselink.ts <thickness_ratio> out.stl [cone1] [cone2]`.
- With the default cone2 = 15°, the inner side is not a flat face but a **sharp ridge** (y 30.3 → 28.3 mm on link 1, against a 41.9 mm flat face in the simplified link). The link has 39 % of the volume.
- With cone2 = 0 the exported link is identical to the simplified one (same volume, 48 175 mm³), so all earlier results describe a **cone2 = 0** design.
- Wrapping, no cups, arm μ 0.3, paired vs the simplified standard arm: real standard arm −0.32 ± 0.08, real wide arm −0.12 ± 0.07 (simplified wide arm +0.32 ± 0.06). The wide arm still beats the standard arm with real geometry.
- Plates on real (ridged) standard links, best layout: picked 0.24, mean 1.04 N (vs 0.91 and 4.24 N on flat faces). **Cups need a flat inner face: use cone2 = 0, at least on the cup-carrying base links.** Whether cone2 is needed for clearance when the arm curls was not checked (the simulation does not show link-link interference).

**2. Joint stiffness of the wide arm.** The elastic layer's bending stiffness scales roughly linearly with the extrusion thickness, so a 1.5× thicker arm is about 1.5× stiffer (joint stiffness 7.5 instead of 5). Wrapping, no cups, arm μ 0.3, paired vs the standard arm:

| Arm | Tendon | Held | ≥ 1 N | Mean | vs standard |
|---|---|---|---|---|---|
| wide, same stiffness | 30 N | 174 | 0.60 | 2.49 N | +0.318 ± 0.059 |
| wide, 1.5× stiffness | 30 N | 138 | 0.39 | 1.39 N | −0.142 ± 0.065 |
| wide, 1.5× stiffness | 45 N | 170 | 0.65 | 2.92 N | +0.431 ± 0.063 |

The wide arm is better only if the tendon force is raised in proportion to its stiffness (1.5× here).

**3. Misalignment between arm and plate.** The table protocol had the plate aligned exactly with the arm taper. Rotating plate and table by ±3°/±6° about the joint axis (96 plates, FEM active calibration):

| Tilt error | −6° | −3° | 0° | +3° | +6° |
|---|---|---|---|---|---|
| best layout: picked / mean | 0.58 / 0.55 N | 0.44 / 0.45 N | 0.91 / 4.24 N | 0.41 / 2.18 N | 0.01 / 0.02 N |
| alt layout (proximal, lip 0.097) | 0.04 / 0.04 | 0.01 / 0.00 | 0.89 / 3.24 | 0.39 / 1.67 | 0.03 / 0.02 |
| reference | 0.22 / 0.17 | 0.12 / 0.12 | 0.85 / 2.38 | 0.41 / 0.75 | 0.02 / 0.01 |

- **Plate pick-up is very sensitive to alignment:** ±3° roughly halves success. The best (distal, small lip) layout is the most tolerant, and stays best at every angle.
- Compliant cup necks (ball joint up to 10–20°, `SuckerLayout.neck_deg`) did not help; a soft neck hurt.
- Softer arm joints (stiffness 1.0 or 0.2 instead of 5) let the arm conform at +6° (0.08–0.14 picked) but lose more at 0° (0.60 / 0.40 picked).
- **Implication:** the real arm needs an alignment strategy for plates (sensing or a passive alignment step), or a geometry with a flat, continuous contact band on the base links.

### Global search with more seeds and CMA-ES (2026-12-10)

`opt_flat.py --sampler {gp,cmaes} --seed N`, 64 trials each, FEM active calibration, standard arm (flat inner faces = cone2 0). All winners validated on the same 192 plates, paired against the earlier best (#40):

| Run | Winner | Picked | Mean pull-off | vs #40 |
|---|---|---|---|---|
| GP seed 0 (earlier) | #40: k 0.20, p 1.5, lip 0.039, z 1.0, links 1–11 | 0.89 | 4.17 N | 0 |
| CMA-ES seed 1 | #29: k 0.186, p 1.08, lip 0.062, z 0.48, links 1–10 | 0.91 | 4.07 N | +0.036 ± 0.045 |
| CMA-ES seed 0 | #15: k 0.183, p 1.09, lip 0.065, z 0.41, links 1–11 | 0.90 | 3.99 N | −0.001 ± 0.039 |
| CMA-ES seed 0 | #54: k 0.185, p 0.94, lip 0.030, z 0.90, links 1–9 | 0.87 | 3.83 N | −0.098 ± 0.041 |
| GP seed 1 | #24: k 0.139, p 0.45, lip 0.096, z 0.20, links 1–8 | 0.89 | 3.04 N | −0.331 ± 0.045 |
| GP, FEM calibration | #52 | 0.88 | 3.27 N | −0.313 ± 0.059 |

- Nothing beats #40 by more than 1 SE. #40, CMA #29 and CMA #15 form one plateau (about 4.0–4.2 N): **large cups (k ≈ 0.18–0.20), p ≈ 1–1.5, small lip (0.04–0.065 d), links 1–10/11.** On this plateau, z (position along the face) and lip trade off: distal + 0.04 d, or centre + 0.06 d.
- GP seeds land in different, worse regions; CMA-ES started at the reference reached the plateau in both seeds.

### Alignment strategies for plates (`experiment_align.py`, best layout #40, 96 plates)

Misalignment between plate and arm about the joint axis. Picked share / mean pull-off:

| Error | rigid (earlier) | compliant wrist k 0.02 N·m/rad | retry with seal sensing | wrist 0.02 + retry |
|---|---|---|---|---|
| −9° | 0.23 / 0.18 N | 0.62 / 1.08 | 0.02 / 0.01 | **0.84 / 3.49** |
| −6° | 0.58 / 0.58 | 0.81 / 3.15 | 0.73 / 3.41 | **0.94 / 3.87** |
| −3° | 0.44 / 0.50 | 0.91 / 4.17 | 0.76 / 3.43 | 0.90 / 3.90 |
| 0° | 0.91 / 4.24 | 0.72 / 3.75 | 0.86 / 3.61 | 0.77 / 3.67 |
| +3° | 0.41 / 2.18 | 0.93 / 4.40 | 0.83 / 3.74 | 0.92 / 4.36 |
| +6° | 0.01 / 0.02 | 0.71 / 2.87 | 0.90 / 4.36 | **0.91 / 4.36** |
| +9° | 0.01 / 0.02 | 0.25 / 0.61 | 0.41 / 2.18 | **0.96 / 4.46** |

- **Compliant wrist** (the plate/table may rotate about the joint axis, ±15°, stiffness 0.02 N·m/rad; stiffer wrists 0.1 and 0.5 help less): fixes ±3° completely, most of ±6°.
- **Retry with seal sensing** (a vacuum pressure sensor counts sealed cups; if fewer than 3, retract and retry rotated by +3, −3, +6, −6°): helps on the + side, fails at −9° because the ±6° retry grid does not reach far enough.
- **Wrist + retry** gives 0.77–0.96 picked from −9° to +9°, 2–4 attempts on average. Mean over the 7 errors: rigid 0.37 picked, wrist 0.71, retry 0.65, **wrist + retry 0.89**.
- With the wrist, the aligned case gets worse (0.91 → 0.72–0.77): the free rotation lets the plate rock during the press. A wrist that locks once the cups have sealed, or a stiffer wrist with a larger range, may avoid this; not tested.
- The wrist here is modelled on the table side (relative motion is the same); on the robot it would be a compliant mount at the arm base.

### Wrist that locks once cups touch (`experiment_align_lock.py`, 2026-12-10)

`FlatConfig.lock_after_cups = N`: when N cups touch the plate, the wrist spring becomes 50 N·m/rad with its rest angle at the current angle (a brake triggered by the vacuum sensor). Same 96 plates and errors as above, picked / mean pull-off:

| Error | wrist (free) | wrist, lock at 1 cup | **wrist, lock at 2 cups** | free + retry | **lock at 2 + retry** |
|---|---|---|---|---|---|
| −9° | 0.62 / 1.08 | 0.54 / 0.50 | 0.62 / 1.08 | 0.84 / 3.49 | 0.84 / 3.51 |
| −6° | 0.81 / 3.15 | 0.58 / 0.58 | 0.81 / 3.17 | 0.94 / 3.87 | 0.94 / 3.89 |
| −3° | 0.91 / 4.17 | 0.47 / 0.61 | 0.94 / 4.27 | 0.90 / 3.90 | 0.93 / 4.01 |
| 0° | 0.72 / 3.75 | 0.91 / 4.25 | **0.91 / 4.25** | 0.77 / 3.67 | **0.92 / 4.08** |
| +3° | 0.93 / 4.40 | 0.57 / 2.83 | 0.95 / 4.46 | 0.92 / 4.36 | 0.95 / 4.41 |
| +6° | 0.71 / 2.87 | 0.43 / 1.59 | 0.71 / 2.87 | 0.91 / 4.36 | 0.97 / 4.48 |
| +9° | 0.25 / 0.61 | 0.22 / 0.51 | 0.25 / 0.61 | 0.96 / 4.46 | 0.98 / 4.51 |
| mean picked | 0.71 | 0.53 | **0.74** | 0.89 | **0.93** |

- The aligned-case loss came from plates that stayed on the cups but slid 5–7 mm while the free wrist rocked (more than the 5 mm "picked" limit). Locking stops that.
- **Lock at 2 cups** recovers the aligned case fully (0.72 → 0.91, same as the rigid arm) and loses nothing at any other angle.
- **Lock at 1 cup** locks too early, before the plate has turned into place, and is worse than no lock.
- **Recommended plate strategy: compliant wrist (≈ 0.02 N·m/rad, ±15°) that locks when 2 cups report a seal, plus retry at +3, −3, +6, −6° if fewer than 3 cups seal.** 0.84–0.98 picked over −9…+9°, mean 0.93 (rigid arm 0.37), 1.9–4.2 attempts.

## Modelling decisions and what was verified

- **Tendon sign.** In MuJoCo, positive tendon-actuator force lengthens the tendon. The upstream export (`ctrlrange -1 1, gear 50`) therefore pushes the cable for positive ctrl; this made the joints exceed their 30° limits, reaching 88°. `build_robot.py` uses `gear = -50, ctrlrange 0 1`, so ctrl = 1 means a 50 N pull.
- **Contact stiffness.** With MuJoCo's default `solref` (0.02 s), the arm tunnels through objects, penetrating up to 28 mm. The tests use a 0.2 ms timestep, a 1 ms contact time constant and 5 noslip iterations.
- **Adhesion (`check_adhesion.py`).**
  - The normal pull-off is 2.08 N for F = 2 N.
  - With a 0.5 N preload, the shear limit is 2.55 N against μ(P+F) = 2.5 N.
  - A contact with zero penetration becomes frictionless (`dim = 1`), so cups that are not pressed add no shear resistance.
  - A `gap` of 2 % of the cup diameter keeps the contact alive while the object separates.
  - Changing `geom_adhesion` at runtime takes effect immediately: setting it from 2 N to 0.5 N gave a 0.595 N pull-off.
- **Meshes.** Meshes use a CoACD convex decomposition with up to 12 parts. Mass is split across the parts by convex-hull volume.
- **Not modelled.** Cup compliance and leakage over time are not modelled, and the factors in the multiplicative calibration model do not interact.

### Timestep convergence and the torsion requirement (2026-12-11)

**Timestep.** The first torsion sweep (0.2 ms) was not monotonic: ratio 100 came out worse than ratio 30. Halving the timestep changed single results a lot. `experiment_timestep.py` reran 48 wrapping scenarios (final conditions, no cups) at several timesteps. Paired log pull-off difference to 0.025 ms:

| Arm | 0.05 ms | 0.1 ms | 0.2 ms |
|---|---|---|---|
| torsion 1.4× | −0.044 ± 0.054 | −0.249 ± 0.107 | −0.283 ± 0.118 |
| torsion 10× | −0.033 ± 0.076 | −0.052 ± 0.124 | −0.328 ± 0.135 |
| rigid in torsion | +0.010 ± 0.027 | −0.067 ± 0.090 | −0.174 ± 0.129 |

- Wrapping is converged at 0.05 ms but not at 0.2 ms, where pull-off is underestimated by 0.17–0.33 in log and scatters more. From here on, wrapping runs use 0.05 ms.
- **All earlier wrapping numbers used 0.2 ms.** Paired comparisons at the same timestep are less affected, but not immune. The final wrapping test was rerun at 0.05 ms (see README).
- Plates are much less sensitive. With layout #40, final conditions and 48 plates, 0.2 ms against 0.05 ms gives −0.077 ± 0.070 (picked 0.94 vs 0.96). Plates stay at 0.2 ms.

**Torsion sweep** (`experiment_torsion.py`, standard arm, final wrapping conditions, 256 held-out scenarios, seed 1001, no cups, 0.05 ms):

| k_t/k_b | 1.4 | 3 | 10 | 30 | 100 | rigid |
|---|---|---|---|---|---|---|
| held | 108 | 123 | 125 | 132 | 133 | 141 |
| ≥ 1 N | 0.31 | 0.39 | 0.42 | 0.44 | 0.43 | 0.47 |
| mean pull-off | 0.52 N | 0.70 N | 1.13 N | 1.80 N | 2.03 N | 2.05 N |
| sideways (x) pulls | 0.55 N | 0.88 N | 1.84 N | 3.40 N | 3.98 N | 3.95 N |
| vs rigid (log, paired) | −0.69 ± 0.10 | −0.48 ± 0.08 | −0.31 ± 0.08 | −0.12 ± 0.07 | −0.08 ± 0.06 | 0 |
| share of the gap closed | 0 | 0.31 | 0.55 | 0.82 | 0.89 | 1 |

- Half of the torsion loss is recovered at k_t/k_b ≈ 8 and 80 % at ≈ 27. At 100 the arm is not significantly different from rigid.
- Between 3 and 30, every 10× in the ratio adds about 0.35 in log pull-off.
- The loss is almost all in sideways pulls. Pulls in the bending plane barely change.

### Layout re-optimisation under the final modelling conditions (2026-12-11)

`opt_flat.py --final` uses the conditions of the final test: torsion joints (1.4×), shared vacuum line with 0.15 mm orifices, rim check, arm gravity with 3 N counter-tension, slip relative to the sealed cups, TPU friction 0.7, and a 0.6 s press. It adds a compliant wrist that locks at 2 sealed cups (single try, no retry), and gives every training plate a fixed misalignment drawn uniformly from ±6°. Training uses 96 plates (seed 11), validation 192 plates (seed 7) with their own misalignments. The previous best layouts were enqueued as start points. Decision rule, fixed before validation: adopt a new layout only if it beats the old one on the validation plates by more than 2 SE (paired).

**Standard arm** (study `final_std`, 56 trials, p up to 2.5). The GP found nothing better than the three enqueued layouts.

| Layout | Train | Validation vs #40 | Picked | Mean pull-off |
|---|---|---|---|---|
| #40 (k 0.20, p 1.5, lip 0.039, distal, units 1–11) | +1.116 | 0 | 0.98 | 4.20 N |
| CMA #29 (k 0.186, p 1.08, lip 0.062, z 0.48, units 1–10) | +1.209 | −0.040 ± 0.048 | 0.97 | 4.07 N |
| CMA #15 (k 0.183, p 1.09, lip 0.065, z 0.41, units 1–11) | +1.091 | −0.099 ± 0.050 | 0.96 | 3.79 N |
| GP #47 | +0.891 | −0.367 ± 0.066 | 0.93 | 3.34 N |

→ **#40 stays.**

**Wider arm** (study `final_wide`, 56 trials, k up to 0.27, p up to 3). Eight trials were lost to an interrupted command and marked failed.

| Layout | Train | Validation vs #41 | Picked | Mean pull-off |
|---|---|---|---|---|
| **GP #51 (k 0.27, p 1.53, lip 0.036, distal, units 1–12)** | +1.815 | **+0.264 ± 0.039** | 0.96 | 7.36 N |
| GP #33 (k 0.27, p 1.44, lip 0.032, distal, units 1–11) | +1.716 | +0.255 ± 0.054 | 0.95 | 7.57 N |
| GP #49 (k 0.27, p 1.70, lip 0.035, distal, units 1–12) | +1.737 | +0.176 ± 0.037 | 0.96 | 6.81 N |
| #41 (k 0.27, p 1.92, lip 0.039, z 0.87, units 1–12) | +1.638 | 0 | 0.95 | 6.01 N |

→ **#51 replaces #41** (`layouts/recommended.json`, key `wide_v2`). Compared with #41, the cups shrink more slowly towards the tip (p 1.53 instead of 1.92) and sit at the very distal end of each face.

### Final test of #51 and wrapping rerun at 0.05 ms (2026-12-11)

**Plates, wider arm, layout #51**: 192 final-test plates (seed 2027), same settings as the earlier final test of #41. Picked / ≥ 1 N / mean pull-off / attempts:

| | #41 (earlier) | #51 |
|---|---|---|
| no cups | 0.00 | 0.00 |
| rigid single try, aligned | 0.95 / 0.94 / 6.36 N | 0.96 / 0.95 / 7.46 N |
| strategy, −6° | 0.84 / 0.82 / 5.15 N / 2.14 | 0.85 / 0.84 / 6.55 N / 2.01 |
| strategy, 0° | 0.94 / 0.91 / 6.13 N / 1.97 | 0.97 / 0.93 / 7.31 N / 1.91 |
| strategy, +6° | 0.95 / 0.92 / 5.74 N / 2.04 | 0.98 / 0.94 / 7.18 N / 2.02 |

The strategy rows use retries while fewer than 2 cups have sealed.

**Wrapping, final test rerun at 0.05 ms** (`final_test.py wrap_cached`, 256 scenarios, seed 2027). The 0.2 ms values from 2026-12-10 are in brackets.

| Case | Held | ≥ 1 N | Mean pull-off | Paired (log) |
|---|---|---|---|---|
| standard, no cups | 113 [96] | 0.35 [0.29] | 0.52 N [0.44] | – |
| standard, cups #40 | 116 [99] | 0.35 | 0.54 N | vs no cups +0.028 ± 0.020 [+0.030 ± 0.029] |
| wider, no cups | 134 [123] | 0.50 [0.45] | 0.89 N [0.82] | vs standard +0.376 ± 0.060 [+0.418 ± 0.058] |
| wider, cups #51 | 135 | 0.50 | 0.92 N | vs no cups +0.018 ± 0.020 [#41: −0.054 ± 0.032] |
| standard, passive flush cups | 113 | – | 0.52 N | vs no cups −0.004 ± 0.019 [+0.043 ± 0.030] |

The conclusions do not change: cups do not hurt wrapping, the wider arm wraps better, and passive cups do nothing. The absolute wrapping forces were about 15 % low at 0.2 ms.

### Rerun on the 0.6 arm, the design tool's default (2026-12-12 to 2026-12-14)

**Why.** The arm used so far (thickness 0.2 × base width) is the GUI minimum, not the design tool's default of 0.6, and the "real unit" export with cone2 = 0 also had cone1 = 0 (see the header of this file). The main comparisons were rerun on the 0.6 arm with the default cone1 of 5°: wrapping, plates, and the plate layout optimisation. From here on the 0.2 arm is called the thin arm.

**Model changes**
- `build_robot.py --cone1-deg / --cone2-deg` applies the tool's cone cuts analytically. The cut unit is the convex hull of 12 vertices, and its volume matches the OpenCascade export (`tools/export_baselink.ts`) to 0.000 % (cone1 only) and 0.025 % (both cuts). `face_halfwidth()` gives the half-width of the flat inner face at any point (s·t/2 − z·tan(cone1/2) − s·face_y·tan(cone2)). `suckers.plan_cups` now checks the cup against it; without cuts the cup plans are identical to the earlier code (checked for 15 layout and arm combinations).
- `tools/export_baselink.ts`: an empty argument now keeps the tool's default. Before, it became 0, which is how the cone1 = 0 export happened.
- Joint stiffness 3× (15 on the base joint) and tendon gear 150 N, both in proportion to the thickness, so the 0.6 arm curls like the thin arm without load. Torsion springs of 1.4× the bending stiffness as before (`experiment_checks.add_torsion`).
- `opt_flat.py --rows-max 2` adds two full rows (`rows`, `x_frac`; x_frac 0 = the rows touch at the mid-plane).
- `pulloff_test.py` sets `<size memory="64M"/>`. The 0.6 arm stopped with `mj_stackAlloc: out of memory`; results of the other arms are unchanged.

**Arms.** `t60`: cone2 = 0, 569 g, flat inner face 47.5 mm wide on unit 1. `t60d`: cone2 = 15° (the tool default and the paper's hexagonal cross-section), 451 g; the bevels leave a flat band of 25.1 mm on unit 1, room for one row. `t60k5`: the `t60` geometry with the thin arm's joint stiffness (5) and tendon force (30 N), a control that separates geometry from force. Thin arm 199 g, wider arm 298 g.

**Timestep.** `t60` wrapping, 48 scenarios, final conditions: 0.05 ms against 0.025 ms −0.017 ± 0.075. 0.05 ms is converged on this arm too.

**Counter-tension on tendon 2** (`final_test.py dev`; 96 development plates, seed 7; aligned, rigid single try; layout #51 in one row). Picked / mean pull-off:

| Counter-tension | 3 N | 4.5 N | 6 N | 9 N | 12 N |
|---|---|---|---|---|---|
| `t60` | 0.50 / 3.29 N | – | 0.93 / 7.23 N | **0.99 / 7.70 N** | 0.71 / 5.88 N |
| `t60d` | 0.80 / 5.76 N | 0.96 / 7.38 N | **0.99 / 7.97 N** | 0.89 / 6.36 N | 0.49 / 3.02 N |

Chosen: 9 N for `t60`, 6 N for `t60d` (thin and wider arm: 3 N). The heavier `t60` needs the most. As on the thin arm, the pick rate falls on both sides of the optimum (sag below it, the arm bent away from the plate above it).

**Layout optimisation on `t60`** (study `final_t60`): `opt_flat.py --final --robot-dir build/robot_t60_tors --k-max 0.27 --p-max 3 --rows-max 2 --counter-n 9 --calibration calibration/active/active_fem_v2.json --study-name final_t60 --out build/opt_flat_final_t60 --trials 48`, GP seed 0. Start points: the reference, #51 in one row, the thin arm's #40, and #51 in two rows (units 1–12 with x_frac 1; units 1–7 with x_frac 1 and 0.5). Training: 96 plates (seed 11); validation: 192 development plates (seed 7); each plate has a fixed misalignment drawn from ±6°; wrist locks at 2 sealed cups; single try. Validation, paired against #51 in one row (trial 1):

| Trial | Layout | Train | Validation vs trial 1 | Picked | Mean pull-off | Pulls capped at 20 N |
|---|---|---|---|---|---|---|
| **40** | two rows, k 0.27, p 1.01, lip 0.034, z 0.33, units 1–7, x_frac 0.006 (14 cups) | 2.141 | **+0.241 ± 0.104** | 0.92 | 11.15 N | 19 % |
| 31 | two rows, k 0.27, p 1.04, lip 0.037, z 1, units 1–8, x_frac 0.71 (16 cups) | 2.151 | +0.238 ± 0.100 | 0.93 | 10.87 N | 15 % |
| 34 | two rows, k 0.27, p 1.28, lip 0.037, z 1, units 1–8, x_frac 0.85 | 2.068 | +0.126 ± 0.093 | 0.93 | 9.79 N | 14 % |
| 5 | #51 in two rows, units 1–7, x_frac 0.5 | 2.036 | +0.080 ± 0.092 | 0.93 | 9.50 N | 12 % |
| 1 | #51, one row, units 1–12 (12 cups) | 1.756 | 0 | 0.97 | 7.10 N | 3 % |
| reference | k 0.15, p 1, lip 0.1, z 0.5, units 1–8 | – | −1.811 ± 0.101 | 0.71 | 1.93 N | 0 |

- 9 of the 10 best training trials use two rows, and every one of them has k at its upper bound 0.27. With two rows the unit-1 cup (22.6 mm) about fills the length of the inner face (22.8 mm), so larger cups would not fit anyway.
- Trial 40 is adopted by the rule fixed in advance (> 2 SE on validation; it is 2.3 SE). Trial 31 is equivalent. `layouts/recommended.json`, key `t60`.
- Two rows hold more (11.2 vs 7.1 N) but pick slightly fewer plates in a single try with misalignment (0.92 vs 0.97). The log objective counts both; a not-picked plate counts as 0 N.
- The 20 N cap of the pull test clips 12–19 % of the two-row pulls. This compresses the differences between strong layouts.

**`t60d`** was not optimised separately. It uses #51 in one row (two rows of 22.6 mm cups do not fit on the 25 mm band), with the cup table `experiments/cup_table.py --layout t60d`.

**Plates, final test** (192 plates, seed 2027, final conditions). Picked / ≥ 1 N / mean pull-off / mean attempts:

| | `t60`, counter-tension 9 N | `t60d`, 6 N |
|---|---|---|
| no cups | 0.00 | 0.00 |
| rigid single try, aligned | 1.00 / 0.99 / 15.21 N | 0.99 / 0.98 / 7.63 N |
| retry while sealed < 2, −6° | 0.98 / 0.91 / 9.12 N / 1.17 | 0.86 / 0.86 / 7.23 N / 1.82 |
| retry while sealed < 2, 0° | 1.00 / 0.99 / 15.14 N / 1.06 | 1.00 / 0.99 / 7.66 N / 1.64 |
| retry while sealed < 2, +6° | 0.91 / 0.90 / 11.30 N / 1.20 | 0.99 / 0.99 / 7.57 N / 1.94 |
| retry while sealed < 3, −6° | 0.86 / 0.85 / 13.56 N / 3.07 | 0.67 / 0.66 / 5.73 N / 3.04 |
| retry while sealed < 3, 0° | 1.00 / 0.99 / 15.09 N / 1.71 | 0.97 / 0.95 / 7.52 N / 2.87 |
| retry while sealed < 3, +6° | 1.00 / 0.99 / 13.19 N / 2.10 | 0.99 / 0.98 / 7.73 N / 3.39 |
| pulls capped at 20 N (rigid, aligned) | 35 % | 4 % |

All strategy rows use the compliant wrist that locks at 2 sealed cups.
- `t60` needs almost no retries (1.06–1.20 attempts): with 14 large cups, 2 usually seal at the first press.
- On `t60` the two retry thresholds trade places at ±6°. "Sealed < 2" is better at −6° (0.98 vs 0.86) and worse at +6° (0.91 vs 1.00). On `t60d`, as on the thin arm, "sealed < 2" is better.
- With "sealed < 2" at ±6°, some `t60` plates slip 3–10 mm while lifted. Picked if slip < 3 / 5 / 10 mm: −6° 0.83 / 0.98 / 0.98, +6° 0.88 / 0.91 / 0.97. On the other arms the threshold changes the pick rate by ≤ 0.03.

**Wrapping, final test** (256 scenarios, seed 2027, gravity, torsion 1.4×, arm friction 0.7, 0.05 ms; wrapping tendon force 90 N on `t60` and `t60d`, 30 N on `t60k5`):

| Case | Held | ≥ 1 N | Mean pull-off | Paired (log pull-off) |
|---|---|---|---|---|
| thin, no cups | 113 | 0.35 | 0.52 N | – |
| wider, no cups | 134 | 0.50 | 0.89 N | +0.376 ± 0.060 vs thin |
| `t60`, no cups | 185 | 0.71 | 2.48 N | +1.407 ± 0.095 vs thin; +1.031 ± 0.086 vs wider |
| `t60`, cups `t60` | 182 | 0.70 | 2.48 N | −0.036 ± 0.034 vs no cups |
| `t60`, passive flush cups | 184 | 0.71 | 2.45 N | −0.019 ± 0.029 vs no cups |
| `t60d`, no cups | 152 | 0.59 | 1.91 N | +0.925 ± 0.083 vs thin; −0.482 ± 0.087 vs `t60` |
| `t60d`, cups `t60d` | 151 | 0.58 | 1.92 N | −0.010 ± 0.027 vs no cups |
| `t60k5`, no cups | 138 | 0.46 | 0.74 N | +0.319 ± 0.063 vs thin; −1.088 ± 0.084 vs `t60` |

- **`t60` against `t60k5`: −1.088 ± 0.084 ≈ ln(1/3).** The two arms have the same geometry; `t60` has 3× the joint stiffness (bending and torsion) and 3× the tendon force, and holds 3× more. Wrapping pull-off scales with the tendon force when the stiffness scales with it. The 0.6 geometry alone (`t60k5` against the thin arm, same stiffness and force) gives 1.38×. So most of the 0.6 arm's wrapping gain depends on the assumed stiffness scaling and on a 90 N drive.
- Cups do not change wrapping on the 0.6 arms either, active or passive.
- cone2 = 15° costs wrapping force (−0.482 ± 0.087 against `t60`).

**Corrections to earlier statements**
- "Cups need a flat inner face: use cone2 = 0" (2026-12-10) holds for the thin arm only, where the default cut leaves a ridge. On the 0.6 arm the default cut leaves a flat band of 24–26 mm on unit 1, and `t60d` picks plates about as well as `t60` with one row of cups.
- The thin arm's layout #40 also needs cone1 = 0. With the tool's cone1 (clamped to 2.07° at thickness 0.2), unit 1 is about 15.5 mm wide at the cup, less than the 16.7 mm cup.
- The thin arm is no longer the recommended arm. Its plate pick rates are similar to those of the 0.6 arm, but it holds 2–5× less in both modes.

**Thickness taper.** In the model every unit is a scaled copy of the base unit, so the unit thickness is proportional to unit size. In the design tool cone1 tapers one extrusion along the whole arm, and 5° is less than the taper that keeps the thickness proportional (5.52° at thickness 0.6, 1.84° at 0.2). A printed `t60` is therefore thicker towards the tip than the model: unit 7 +7 %, unit 12 +17 %, unit 24 +70 %. The thicker distal units and their stiffer elastic layer are not modelled. `cup_table.py` lists the modelled face widths; the protocol asks to measure the real ones.

**Documents.** `experiments/README.md` was rewritten in Chinese for the 0.6 arm (cone2 choice in C0, counter-tension 9 / 6 N, B0 cup sizes 4–22 mm, B1 criterion "≥ 50 kPa with 4 of 14 ports sealed", force gauge 50–100 N, load cells 0–200 N). `experiments/cup_table.py` handles rows, flat-face width, distance from the mid-plane and the cone1 taper; its default layout is `t60`.

### Follow-ups on the 0.6 arm: pull cap, `t60d` layout, torsion, dynamics (2026-12-14 to 2026-12-17)

**Code changes**
- `final_test.py`: `--max-force` sets the pull cap of the plate tests (default 20 N as before; other caps are saved as `plates_<arm>_cap<N>_<errors>.json`). `uncap` reruns only the runs that reached a cap with a higher one; the runs are deterministic, so press, lift and the pull up to the old cap are identical, and the rerun checks that the sealed-cup count and the picked flag match. The retry attempts are now run lazily: rotation j only for plates whose earlier attempts all sealed fewer than 3 cups. Checked on 40 plates at −6° on `t60`: identical per-plate results for both retry rules. The per-plate records (picked, pull-off, attempts, sealed cups, slip) are saved.
- `flat_grasp.run_flat`: optional hooks `probe` (called during the pull) and `after_lift` (replaces the pull once the plate is picked). Default behaviour unchanged.
- `experiment_torsion.py`: arm `t60` (90 N tendon), and each ratio runs in saved chunks of `--chunk` scenarios, so an interrupted call resumes. Two commands were interrupted from outside during this work; one of them (ratios 30 and 100 together, about 46 min) was also longer than the 25-min limit per command.
- New `experiment_dynamics.py` (modes, step, shake).
- `final_test.py wrap_cached --chunk N --budget S`: each wrapping case runs in chunks of N scenarios that are saved as they finish, and a chunk is only started if it is expected to end within S seconds of the start of the call. Long cases then take several calls that each end cleanly, instead of one call that is killed by the time limit.

**Pull cap on plates.** 192 final-test plates, aligned single try, pull cap 20 / 40 / 100 N. Picked / mean pull-off / share of pulls at the cap:

| Arm, layout | 20 N cap | 40 N cap | 100 N cap (only the runs that reached 40 N rerun) |
|---|---|---|---|
| thin, #40 | 1.00 / 4.70 N | 1.00 / 5.12 N / 1 % | – |
| wider, #51 | 0.96 / 7.46 N | 0.96 / 8.08 N / 2 % | – |
| `t60` | 1.00 / 15.21 N / 35 % | 1.00 / 17.63 N / 4 % | 1.00 / 18.97 N (median 16.55, 90th percentile 28.66) / 1 % |
| `t60d_v2` | – | 1.00 / 10.37 N / 3 % | 1.00 / 11.26 N (median 9.48, 90th percentile 15.75) / 0 % |

`t60` with the strategy, 40 N cap, "sealed < 2" / "sealed < 3": −6° 10.17 / 15.99 N, 0° 17.51 / 17.46 N, +6° 12.17 / 14.75 N. Pick rates do not depend on the cap.

`t60`, 100 N cap, aligned single try, by pull direction (mean pull-off): normal 17.2 N, random 14.2 N, shear towards the tip 18.6 N, shear towards the base 31.9 N (7 of 29 above 40 N). The pulls above 40 N are shear pulls towards the base. Contact forces in one of them (plate 55, 100 N): the link-1 shell pushes on the plate's proximal end face with the whole pull force, the cups carry less than 1 N along the pull. The plate's edge catches on the step where the next, larger unit begins. This is real geometry (the units are stepped), but it is the arm's shape that holds the plate, not the cups.

**Layout search on `t60d`** (study `final_t60d`), same final conditions as `final_t60`, counter-tension 6 N:

```bash
python opt_flat.py --final --robot-dir build/robot_t60d_tors --k-max 0.27 --p-max 3 --rows-max 2 --counter-n 6 \
  --calibration calibration/active/active_fem_v2.json --study-name final_t60d --out build/opt_flat_final_t60d \
  --trials 24 --no-validate --enqueue '[{"size_ratio": 0.27, "size_exponent": 1.5318639477446672, "lip_ratio": 0.03641517005822525, "z_frac": 1.0, "max_link": 12, "rows": 1, "x_frac": 0.5}, {"size_ratio": 0.2, "size_exponent": 1.5, "lip_ratio": 0.038730235306111985, "z_frac": 1.0, "max_link": 11, "rows": 1, "x_frac": 0.5}, {"size_ratio": 0.14, "size_exponent": 1.0, "lip_ratio": 0.034, "z_frac": 0.33, "max_link": 7, "rows": 2, "x_frac": 0.0}, {"size_ratio": 0.27, "size_exponent": 1.0, "lip_ratio": 0.036, "z_frac": 1.0, "max_link": 12, "rows": 1, "x_frac": 0.5}, {"size_ratio": 0.27, "size_exponent": 1.5318639477446672, "lip_ratio": 0.03641517005822525, "z_frac": 0.5, "max_link": 12, "rows": 1, "x_frac": 0.5}]'
# same options without --enqueue: --trials 48 --no-validate, then --trials 48 --validate-extra 1
```

Start points: the reference (trial 0), #51 (1), #40 (2), a two-row layout scaled to the band (3), #51 with cups proportional to unit size (4), #51 at the middle of the face (5). Validation on 192 development plates (seed 7), paired against #51 (trial 1):

| Trial | Layout | Train | Validation vs #51 | Picked | Mean pull-off |
|---|---|---|---|---|---|
| **4** | k 0.27, p 1.00, lip 0.036, distal, units 1–12, one row | 2.053 | **+0.247 ± 0.022** | 0.99 | 9.53 N |
| 41 | k 0.27, p 1.20, lip 0.037, distal, units 1–12 | 1.976 | +0.151 ± 0.018 | 0.99 | 8.71 N |
| 40 | k 0.27, p 1.19, lip 0.037, distal, units 1–12 | 1.975 | +0.152 ± 0.018 | 0.99 | 8.71 N |
| 1 | #51 | 1.692 | 0 | 0.99 | 7.62 N |
| reference | k 0.15, p 1, lip 0.1, centre, units 1–8 | 0.237 | −1.680 ± 0.094 | 0.78 | 2.14 N |

- The winner is a start point that I set by hand, not a GP proposal. The GP moved towards it (p 1.15–1.21) but did not reach p 1.0. Between trials 16 and 29 it sampled a corner of the space (p 0, so the 22.6 mm cup fits only on unit 1) that wasted 14 trials.
- Two rows do not work on the 25 mm band (trial 3: 0.22 picked; trials 6–8 and 15 below 0.62).
- Adopted as `t60d_v2` (> 2 SE). With p 1.0 every cup is about as long as its face (22.6 mm on unit 1 to 8.2 mm on unit 12).

Final test of `t60d_v2` (192 plates, seed 2027, 40 N cap). Picked / ≥ 1 N / mean pull-off / attempts:

| | `t60d_v2` | `t60d` with #51 (20 N cap) |
|---|---|---|
| no cups | 0.00 | 0.00 |
| rigid single try, aligned | 1.00 / 0.99 / 10.37 N | 0.99 / 0.98 / 7.63 N |
| retry while sealed < 2, −6° / 0° / +6° | 0.87 / 1.00 / 0.99; 9.87 / 10.37 / 9.67 N; 1.78 / 1.66 / 1.96 | 0.86 / 1.00 / 0.99; 7.23 / 7.66 / 7.57 N |
| retry while sealed < 3, −6° / 0° / +6° | 0.67 / 0.97 / 0.99; 7.79 / 10.15 / 10.40 N | 0.67 / 0.97 / 0.99; 5.73 / 7.52 / 7.73 N |

Paired against #51 on the same plates, with the new results clipped at 20 N (identical to a 20 N run, since the runs are deterministic): aligned +0.271 ± 0.026; "sealed < 2" −6° / 0° / +6° +0.212 ± 0.017 / +0.240 ± 0.014 / +0.188 ± 0.019. Pick rates are unchanged; the force rises by about 25 %.

Wrapping with `t60d_v2` cups (2026-12-17; 256 final-test scenarios, seed 2027, 0.05 ms; `final_test.py wrap_cached --cases t60d_v2_cups --chunk 64 --budget 1150`, two calls of 17 and 6 min): held 150/256, ≥ 1 N 0.57, mean 1.93 N; against `t60d` without cups −0.026 ± 0.033, against #51 −0.015 ± 0.035. The larger distal cups touch more often (cups touching per held object 0.97 against 0.77 with #51; at least one cup on 49 % against 36 % of the held objects), but the pull-off does not change. `t60` cups touch 0.07 per held object, because its cups sit on units 1–7, which wrapped objects rarely reach. Before the run, 8 scenarios of `t60d_cups` were rerun as a chunk and matched the cached results exactly.

**Torsion sweep on `t60`** (`experiment_torsion.py --arm t60`, 256 development scenarios, seed 1001, no cups, 90 N tendon, 0.05 ms):

| k_t/k_b | 1.4 | 3 | 10 | 30 | 100 | rigid |
|---|---|---|---|---|---|---|
| held | 178 | 192 | 201 | 198 | 200 | 209 |
| ≥ 1 N | 0.68 | 0.74 | 0.77 | 0.75 | 0.77 | 0.80 |
| mean pull-off | 2.46 N | 3.17 N | 4.58 N | 4.70 N | 4.80 N | 4.85 N |
| sideways (x) pulls | 2.59 N | 3.96 N | 6.91 N | 7.23 N | 7.40 N | 7.42 N |
| vs rigid (log, paired) | −0.735 ± 0.102 | −0.447 ± 0.096 | −0.126 ± 0.083 | −0.152 ± 0.071 | −0.111 ± 0.072 | 0 |
| share of the gap closed | 0 | 0.39 | 0.83 | 0.79 | 0.85 | 1 |

- Half of the loss is recovered at k_t/k_b ≈ 4.0 and 80 % at ≈ 9.2 (thin arm: ≈ 8 and ≈ 27). Requirement for the 0.6 arm: ≥ 10.
- Above 10 the gap to rigid stays at −0.11 to −0.15 and does not shrink. Split by outcome: the rigid arm catches 3–4 % more of the objects after the release (at 100: 17 objects held only by the rigid arm, 8 only by the torsion arm). When both hold, the paired difference is −0.03 to +0.04. The thin arm shows the same pattern at 100 (17 against 9). Because it does not shrink from 10 to 100, this residual is probably not an effect of the torsion compliance, but its cause was not found.
- Ratio 1000, 70 in-plane scenarios: mean 1.52 N against 2.13 N at 100 and 2.44 N rigid; 22 objects that the rigid arm holds come off, many at 0.01 N, including spheres that every other version holds at 3.3 N. The highest mode of this arm is 80 kHz (25 kHz at 100, 3 kHz at 1.4), so the 0.05 ms step no longer resolves the torsion springs. The ratio-1000 run is not used.

**Dynamics** (`experiment_dynamics.py`; bare arms with torsion 1.4×):

Modes of the straight arm (gravity off, tendons slack), frequency (damping ratio):

| Arm | Mass | Bending modes 1–3 | Torsion modes 1–2 |
|---|---|---|---|
| thin | 199 g | 3.24 (0.52), 10.0 (2.3), 21.3 (5.8) Hz | 41.6 (4.5), 79.8 (10.7) Hz |
| wider | 298 g | 3.24, 10.0, 21.3 Hz | 40.4, 77.6 Hz |
| `t60` | 569 g | 3.31 (0.53), 10.3 (2.4), 21.8 (5.9) Hz | 37.0 (4.0), 70.9 (9.5) Hz |
| `t60d` | 451 g | 3.73 (0.60), 11.6 (2.7), 24.6 (6.7) Hz | 46.6 (5.0), 89.5 (12.0) Hz |
| `t60k5` | 569 g | 1.91 (0.31), 5.9 (1.4), 12.6 (3.4) Hz | 21.3 (2.3), 40.9 (5.5) Hz |

Stiffness and mass both scale about 3× from the thin arm to `t60`, so their frequencies match. `t60d` has the same stiffness as `t60` and 21 % less mass: 13 % higher frequencies. All modes above the first are overdamped with the upstream damping.

Curl and release (vertical arm, gravity on, no ground; tendon 1 ramped to the wrapping force in 20 ms, held 2.5 s, ramped to 0 in 20 ms; 0.05 ms timestep):

| Arm | Tendon | Curl (sum of joint angles) | 90 % of the curl | Overshoot | Within 2 % after | Peak tip speed | Release: below 10 % after |
|---|---|---|---|---|---|---|---|
| thin | 30 N | 544° | 0.133 s | 0.1 % | 0.169 s | 7.69 m/s | 0.361 s |
| wider | 45 N | 544° | 0.133 s | 0 | 0.169 s | 7.71 m/s | 0.363 s |
| `t60` | 90 N | 544° | 0.133 s | 0 | 0.172 s | 7.84 m/s | 0.366 s |
| `t60d` | 90 N | 543° | 0.133 s | 0 | 0.180 s | 8.48 m/s | 0.365 s |
| `t60k5` | 30 N | 554° | 0.153 s | 3.4 % | 0.288 s | 5.52 m/s | 0.275 s |

With damping and stiffness in the same ratio at every joint, the curl is set by that ratio, not by the mass: all arms with scaled damping curl alike, and `t60d` is only 8 % faster at the tip. `t60k5` (3× the mass per stiffness) overshoots. Since the damping is the uncalibrated upstream default, the inertia benefit of the hexagonal cross-section cannot be judged from this; it needs the measured damping (protocol A2, step test).

Plate held during base acceleration pulses (96 final-test plates, seed 2027; aligned single try with the arm's counter-tension; then the table is taken out of collision and the base makes one pulse: 20 ms ramp, 200 ms hold, 20 ms ramp down, 0.3 s rest; applied as an inertial force m·A on every link, cup and the plate; failure = 10 mm slip relative to the sealed cups; the largest surviving level of 1, 2, 3.5, 5, 7.5, 11, 17, 25, 38, 57, 85, 128, 192 m/s² by bisection from the same lifted state). Share of plates that stay on, by pulse direction in the plate frame:

| Arm, layout | Direction | 2 / 5 / 11 / 25 / 57 m/s² | Median limit | Median static pull-off / plate mass | Median tip motion at the limit |
|---|---|---|---|---|---|
| thin, `std` | normal | 1.00 / 1.00 / 0.85 / 0.17 / 0.04 | 11 m/s² | 91 m/s² | 63 mm |
| | along the arm | 1.00 / 0.96 / 0.94 / 0.92 / 0.75 | 57 m/s² | 99 m/s² | 18 mm |
| | across the arm | 0.96 / 0.95 / 0.94 / 0.90 / 0.62 | 57 m/s² | 92 m/s² | 2 mm |
| `t60d`, `t60d_v2` | normal | 1.00 / 1.00 / 0.97 / 0.32 / 0.09 | 17 m/s² | 236 m/s² | 69 mm |
| | along the arm | 1.00 / 0.98 / 0.97 / 0.97 / 0.97 | 192 m/s² | 271 m/s² | 25 mm |
| | across the arm | 1.00 / 0.97 / 0.97 / 0.97 / 0.97 | 192 m/s² | 229 m/s² | 3 mm |
| `t60`, `t60` | normal | 1.00 / 1.00 / 0.98 / 0.59 / 0.08 | 25 m/s² | 462 m/s² | 92 mm |
| | along the arm | 1.00 / 0.99 / 0.97 / 0.97 / 0.97 | 192 m/s² | 460 m/s² | 17 mm |
| | across the arm | 1.00 / 0.98 / 0.97 / 0.97 / 0.97 | 192 m/s² | 401 m/s² | 13 mm |

- The normal direction (the plate pulled off the arm, as in a fast lift) is critical. The plates come off at 5–12 % of the acceleration at which the cups would let go if only the plate's inertia loaded them. The arm bends under its own inertia and peels the plate off: the moving part of the arm (all units but the fixed unit 1) weighs 151 g (thin), 342 g (`t60d`) and 431 g (`t60`), against a median plate of 31 g (10–90 %: 19–71 g).
- `t60` is the most tolerant despite the highest mass, because its cups hold the most. `t60d`'s lower mass does not make up for its weaker grip.
- About 3 % of the plates slip off at 2–5 m/s² in every direction: plates that were only just held.
- Not modelled: the vacuum tubes, air drag, the carrier robot's own compliance; the counter-tension stays constant during the pulse.

### Check of the simulation (2026-12-18)

A review of the state after the push to GitHub. The checks marked "one-off script" were run as inline Python and are not commands in the repository; their results are in `build/` (not tracked).

**Reproducibility from GitHub.** A fresh clone of `feng3725/Spirobot_suction-cup` (with the upstream repository next to it and the object meshes from `objects.py fetch`) rebuilds the four 0.6 arm models (`robot_t60`, `robot_t60d` and their torsion versions) byte for byte. Plate runs (6 plates each of `t60` and `t60d_v2`, 40 N cap) and wrapping runs (8 scenarios each of `t60_nocups` and `t60d_v2_cups`) give pull-offs identical to the saved ones. One defect: `final_test.py` could not start in a clone, because `layouts()` read `std` (#40) and `wide` (#41) from optimisation studies in the untracked `build/`. It now reads every layout from `layouts/recommended.json`, which holds identical values (checked: same keys, order, robot directories and parameters).

**Counter-tension with the final layouts** (one-off script). The 9 N (`t60`) and 6 N (`t60d`) were tuned with layout #51. Rechecked with the final layouts, 96 development plates (seed 7), aligned single try, 40 N cap. Picked / mean pull-off:

| Counter-tension | 4.5 N | 6 N | 7.5 N | 9 N | 10.5 N | 12 N |
|---|---|---|---|---|---|---|
| `t60` | – | 0.97 / 17.34 N | 0.99 / 16.88 N | **0.99 / 17.64 N** | 0.86 / 14.32 N | 0.68 / 11.53 N |
| `t60d_v2` | 0.99 / 10.61 N | **0.99 / 10.71 N** | 0.99 / 9.84 N | – | – | – |

The values in use remain the best.

**Timestep of the dynamic plate test** (one-off script). Normal direction, 96 plates, 0.05 ms against the 0.2 ms used: `t60` the same share of plates at every level (1.00 / 1.00 / 0.98 / 0.59 / 0.08 at 2 / 5 / 11 / 25 / 57 m/s²); thin arm 0.85 → 0.88 at 11 m/s², the rest the same. Per plate, 96–97 % reach the same level and the rest differ by one level. Converged at 0.2 ms.

**Pull cap of the wrapping test.** The wrapping pull stops at 10 N (`RANDOM_TEST.max_force`) and reports 10 N. No run of the final wrapping tests (k_t/k_b = 1.4) reached it (highest 8.3 N), and the timestep checks reached it in at most 8 % of the runs. The torsion sweeps did: share of the 256 runs at 10 N for `t60` 1.4 / 3 / 10 / 30 / 100 / rigid: 0.00 / 0.01 / 0.23 / 0.30 / 0.30 / 0.29 (sideways pulls up to 0.68); thin arm up to 0.09. `experiment_torsion.py --cap 40` reran the runs at the cap with a 40 N cap (289 runs for `t60`, 53 for the thin arm, in chunks saved as they finish; every rerun matched the cached run up to 10 N).

| k_t/k_b | 1.4 | 3 | 10 | 30 | 100 | rigid |
|---|---|---|---|---|---|---|
| `t60`, mean pull-off (10 N cap → 40 N cap) | 2.46 → 2.46 N | 3.17 → 3.21 N | 4.58 → 5.19 N | 4.70 → 7.50 N | 4.80 → 8.30 N | 4.85 → 8.63 N |
| `t60`, sideways pulls, 40 N cap | 2.59 N | 3.96 N | 8.34 N | 13.84 N | 15.60 N | 16.38 N |
| `t60`, vs rigid (log, paired), 40 N cap | −0.951 ± 0.111 | −0.660 ± 0.104 | −0.293 ± 0.088 | −0.186 ± 0.075 | −0.117 ± 0.077 | 0 |
| `t60`, share of the gap closed | 0 | 0.31 | 0.69 | 0.80 | 0.88 | 1 |
| thin, mean pull-off (10 N cap → 40 N cap) | 0.52 → 0.52 N | 0.70 → 0.70 N | 1.13 → 1.13 N | 1.80 → 1.92 N | 2.03 → 2.74 N | 2.05 → 3.13 N |
| thin, sideways pulls, 40 N cap | 0.55 N | 0.88 N | 1.84 N | 3.70 N | 5.70 N | 6.56 N |
| thin, vs rigid (log, paired), 40 N cap | −0.751 ± 0.102 | −0.534 ± 0.088 | −0.369 ± 0.083 | −0.170 ± 0.069 | −0.090 ± 0.062 | 0 |
| thin, share of the gap closed | 0 | 0.29 | 0.51 | 0.77 | 0.88 | 1 |

- Half of the loss is recovered at k_t/k_b ≈ 5.5 (`t60`) and ≈ 9.6 (thin), 80 % at ≈ 29 and ≈ 41. The 2026-12-16 conclusion "≥ 10 is enough on the 0.6 arm" was an artefact of the cap; the requirement is ≥ 30 on both arms, and ≥ 100 behaves as rigid.
- The "residual gap at 10–100 that does not shrink" (2026-12-16) was also mostly the cap: with 40 N the gap shrinks steadily. The held counts (201 / 198 / 200 against 209 rigid) do not depend on the cap.
- With 40 N, 1–4 % of the runs still reach the cap. Counting them as 100 N changes the comparisons with rigid by at most −0.03 and the shares closed by at most 0.02.
- Rigid against 1.4, the mean wrapping force differs by 3.5× on `t60` and 6× on the thin arm (earlier, with the cap: 2× and 4×).

**Timestep at high torsion stiffness** (one-off script). `t60` at k_t/k_b = 100, 48 scenarios, 40 N cap: 0.05 ms against 0.025 ms +0.008 ± 0.191 in log pull-off, mean pull-off 7.87 against 6.96 N, held 34 against 35. No bias, but 12 of the 48 single runs differ by more than 0.5 in log: single runs at high torsion stiffness are sensitive to small numerical differences, and only averages over many scenarios are meaningful. The paired comparisons of the sweep (same timestep, 256 scenarios) include this scatter in their SE.

**Not changed by the check:** the final wrapping and plate tests, the layout choices, the dynamic test. The layout searches used a 20 N cap, which the two-row `t60` layouts reached in 12–19 % of the validation pulls; this can only have understated their advantage over one row, so the choice of `t60` is not affected.

### External review: model extensions and robustness checks (2026-12-18 to 2026-12-20)

An external review of the repository raised five groups of concerns: the one-point cup contact (no moment capacity, no shear-induced seal loss, the 100 N "step" pulls), sensing and the wrist lock (one manifold cannot count sealed cups; a lock that jumps from 0.02 to 50 N·m/rad is hard to build), the FEM seal window and the steady vacuum model (micron-gap sensitivity at 15°, subsonic tail of the pull-down, clogging and orifice tolerance), the real arm (cone1 taper, self-collision without cone2, cable friction in the holes), and method (0.2 ms timestep for plates, the retry threshold chosen on the final-test plates, no self-sealing-valve baseline). It also proposed a one-day bench with 3 units and 4 cups. Everything below is simulation.

**New model parts** (all off by default; with the defaults, 16 `t60` plates reproduce the saved final-test results exactly, aligned and at −6° with both retry rules)
- `vacuum.VacuumDynamics`: every cup's pressure and the manifold pressure as states (implicit Euler, ISO 6358 flow choked and subsonic), a manifold volume (10 mL), tubes from each cup to the orifice block at the arm base (length = height of the cup above the base + 5 cm), a pump-side flow meter, per-cup orifice tolerance, clogged orifices, lip leaks, and self-sealing valves that open on contact. Steady states match the line model (`manifold_dp`) within 0.01 kPa. `evacuation_profile()`: a 22.6 mm cup with 0.3 m of tube reaches 50 / 90 / 95 % of 60 kPa after 0.195 / 0.456 / 0.518 s (the old choked-flow estimate: 0.469 s to 100 %); 13 mm: 0.077 / 0.179 / 0.203 s.
- `FlatConfig` (flat_grasp.py): `vac_dynamics` (each sealed cup's force follows its own vacuum), `valve`, `orifice_tol_mm`, `lip_frac_range`, `dead_cups`, `sensor` ("ideal" | "flow": count = N − Q / q_open | "pressure": count from the steady curve dp(n)) with `sensor_noise` (AR(1) noise after a 50 ms first-order filter), `lock_delay_s`, `lock_backlash_deg` (a dead band ±b around the engagement angle, then `lock_k`), `seal_slip_mm`, `seed`.
- `capstan.py`: cable friction in the holes. One state per hole edge, s_k = ln(T_k / T_(k−1)), driven by the cable sliding through it and clipped to ±μ·α_k (elastoplastic regularisation of Coulomb friction over 0.5 mm of slide). The forces replace the tendon actuator and are applied at the sites with `mj_applyFT`; with μ = 0 they equal the actuator's generalized force to 1e-14. `TestConfig.capstan_mu` for wrapping (tendon 1) and for the plates' counter-tension (tendon 2).
- `build_robot.py --tool-taper 1`: the design tool's thickness, one straight cone1 taper from the base, instead of self-similar units. Each unit's mesh is widened along the extrusion (unit 7 ×1.073, unit 12 ×1.173, unit 24 ×1.725) and the joints' bending and torsion stiffness and damping are scaled by the width of the elastic layer at the joint. The layer's bending stiffness is linear in its width (k ~ E·w·h³/l, with w along the joint axis and h, the layer thickness in the bending plane, unchanged); the review's "∝ thickness³, 4.9× at unit 24" applies to h, which the taper does not change. Arm mass 593 g instead of 569 g.
- `experiment_review.py`: the robustness suite below; `experiments/predict_bench.py` and `experiments/fit_cable_friction.py` for the bench.

**Two attempts that were discarded** (files in `build/review/discarded/`)
- Seal loss from shear was first a force criterion: a cup loses its seal when its contact's tangential force exceeds 0.5 or 0.25 × its normal force. Both thresholds gave identical results (−6°: 0.58 picked). A trace of one plate showed why: most of the suction reaction goes through the unit faces, so the cup contact carries only about 1 N, and the ratio trips on contact transients (two samples out of 42). Replaced by a geometric criterion, the lip sliding more than `seal_slip_mm` over the plate.
- The first capstan model took the wrap angle at each site from the direction change of the cable between consecutive sites. Near a closed joint the two hole openings are offset by up to 2 mm, the short gap segment turns almost perpendicular to the cable, and the summed wrap reached 1245° at 25° per joint (23 × 25° = 575°). The wrap at a joint is now the angle between the two units' hole axes, split between the hole exit and the next entry; it equals the joint angle exactly (checked at 0–29.5°). The wrapping results barely changed (μ 0.08: −0.29 → −0.30; μ 0.18: −0.78 → −0.78), the free curl did (tip tension at μ 0.08: 0.35 → 0.51).
- The first valve runs used a lip leak of 2 % of the tube conductance, 45× more than with orifices, because the leak was scaled with the restrictor. The lip leak is now 2 % of the nominal orifice in both designs; the valve results changed from −0.08 to +0.05.

**Plates: robustness suite** (`experiment_review.py plates`; 96 development plates, seed 7, at −6 / 0 / +6°, wrist lock at 2 sealed cups and retries, 20 N cap). Picked at −6 / 0 / +6°; paired difference in log pull-off against the reference of the same arm and rule, all errors pooled:

| Change | `t60`, retry while < 3 sealed | `t60`, retry while < 2 | `t60d_v2`, retry while < 2 |
|---|---|---|---|
| reference: final conditions | 0.93 / 0.99 / 0.99; 14.3 N | 0.98 / 0.99 / 0.95; 12.2 N | 0.95 / 0.99 / 0.99; 9.2 N |
| seal window: full force to 10°, none at 15° | – | 0.98 / 0.99 / 0.95; +0.000 ± 0.000 | – |
| seal window: full force to 5°, none at 10° | – | 0.98 / 0.99 / 0.92; −0.088 ± 0.027 | 0.95 / 0.99 / 0.99; −0.024 ± 0.004 |
| seal window: full force to 3°, none at 6° | 0.91 / 0.98 / 0.93; −1.105 ± 0.043 | 0.97 / 0.96 / 0.47; −1.565 ± 0.095 | 0.96 / 0.98 / 0.94; −1.010 ± 0.033 |
| cup force 1/3 of the FEM | 0.88 / 0.99 / 0.98; −0.957 ± 0.041 | 0.89 / 0.99 / 0.76; −1.232 ± 0.068 | 0.96 / 0.99 / 0.99; −0.933 ± 0.023 |
| seal lost after 2 / 1 / 0.3 mm of lip slip | – | 0.98 / 0.99 / 0.92, −0.057 ± 0.020; 0.90 / 0.97 / 0.92, −0.154 ± 0.035; 0.60 / 0.97 / 0.92, −0.616 ± 0.064 | 1 mm: 0.94 / 0.98 / 0.98; −0.067 ± 0.015 |
| gas dynamics (0.15 mm orifices) | – | 0.98 / 0.99 / 0.95; −0.031 ± 0.015 | – |
| … press held 0.3 s | – | 0.98 / 0.99 / 0.95; −0.028 ± 0.016 | – |
| … press 0.3 s, 0.21 mm orifices | – | 0.97 / 0.99 / 0.89; −0.428 ± 0.043 | – |
| … valves that open on contact | – | 0.98 / 0.99 / 0.95; +0.045 ± 0.009 | – |
| … valves, press 0.3 s | – | 0.98 / 0.99 / 0.95; +0.037 ± 0.006 | – |
| … orifice ±0.02 mm, lip leak 0–5 % | – | 0.98 / 0.99 / 0.95; −0.033 ± 0.015 | – |
| … 2 clogged orifices | – | 0.98 / 0.99 / 0.91; −0.206 ± 0.038 | – |
| count from the flow meter, noise 0.03 / 0.1 L/min | – | 0.94 / 0.99 / 0.92, +0.085 ± 0.066; 0.91 / 0.98 / 0.95, +0.011 ± 0.077 | – |
| count from the manifold vacuum, noise 0.5 kPa | – | 0.92 / 0.99 / 0.94; +0.065 ± 0.075 | – |
| lock 0.1 s late, ±2° dead band, 5 N·m/rad | – | 0.91 / 0.99 / 0.95; +0.090 ± 0.058 | – |
| cable friction μ 0.18 (counter-tension) | – | 0.98 / 0.99 / 0.95; +0.004 ± 0.002 | – |
| tool's thickness taper (`t60tt`) | 0.94 / 0.99 / 0.99; +0.021 ± 0.019 | 0.97 / 0.99 / 0.97; +0.043 ± 0.026 | – |
| timestep 0.05 ms | – | 0.98 / 0.99 / 0.94; −0.019 ± 0.014 | – |
| all together without lip slip | – | 0.94 / 0.99 / 0.93; +0.077 ± 0.072 | – |
| all together (gas dynamics, flow count 0.05 L/min, lock 0.1 s / ±1° / 5 N·m/rad, lip slip 1 mm, orifice ±0.02 mm, lip leak 0–5 %) | 0.88 / 0.96 / 0.93; −0.255 ± 0.066 | 0.91 / 0.94 / 0.88; −0.081 ± 0.086 | 0.83 / 0.95 / 0.95; −0.318 ± 0.067 |

- A sensor-based count raises the force slightly (+0.07 to +0.09, not significant): the count lags behind the true seal state, so the wrist locks later, when more cups have sealed.
- Larger orifices let 10–14 open cups pull the 14-port manifold down to 22–33 kPa (0.21 mm) instead of 45–54 kPa. Faster evacuation does not make up for it.
- With valves that open on contact, a cup that is pressed on but not sealed leaks through its whole tube (5.6 L/min when choked, more than the pump), but on flat plates the pressed cups almost always seal.

**Retry threshold on the development plates.** The rule was written in the docstring of `experiment_review.py` before the runs: the higher mean pick rate over −6 / 0 / +6°; within 0.01, the higher mean log pull-off.
- `t60`: "fewer than 3" 0.93 / 0.99 / 0.99 (mean 0.969), log 2.440, 2.85 / 1.51 / 1.77 attempts; "fewer than 2" 0.98 / 0.99 / 0.95 (0.972), log 2.178, 1.07 / 1.03 / 1.12 attempts. Tie → **"fewer than 3"**.
- `t60d_v2`: 0.73 / 0.99 / 0.99 (0.903) against 0.95 / 0.99 / 0.99 (0.976) → **"fewer than 2"**.
- Final-test results with the chosen rules (192 plates, seed 2027, 40 N cap; already run for both rules on 2026-12-14): `t60` 0.86 / 1.00 / 1.00, 16.0 / 17.5 / 14.8 N, 3.07 / 1.71 / 2.10 attempts; `t60d_v2` 0.87 / 1.00 / 0.99, 9.9 / 10.4 / 9.7 N. The README reported `t60` with "fewer than 2" before (0.98 / 1.00 / 0.91).
- "Fewer than 3" also makes `t60` much more tolerant of a narrow seal window and weak cups (table above). The thin and wider arms keep the rule chosen on the final test.

**Cup-limited pull-off.** The final-test pulls above 40 N are shear pulls towards the base, held by the unit step. Without the 29 plates pulled that way: `t60` mean 16.68 N (median 16.54 N), `t60d_v2` 9.23 N (9.33 N), aligned single try, 100 N cap.

**Wrapping** (`experiment_review.py wrap`; development scenarios, seed 1001, no cups, k_t/k_b 1.4, 0.05 ms, 40 N cap; paired against the cached torsion-sweep run):

| Change | Scenarios | Held | Mean pull-off | Sideways pulls | vs reference (log) |
|---|---|---|---|---|---|
| cable friction μ 0.08 | 128 | 80 / 91 | 2.28 / 2.51 N | 1.86 / 2.50 N | −0.302 ± 0.108 |
| cable friction μ 0.18 | 128 | 64 / 91 | 1.76 / 2.51 N | 1.04 / 2.50 N | −0.784 ± 0.152 |
| tool's thickness taper (`t60tt`) | 256 | 185 / 178 | 2.32 / 2.46 N | 2.66 / 2.59 N | +0.040 ± 0.084 |

Free curl of `t60` (vertical, gravity, 90 N ramped over 1.5 s and held 1.5 s; one-off script, `build/review/check_free_curl_capstan.json`): μ 0 / 0.08 / 0.18 give a total curl of 544° / 501° / 423° and a tip tension of 1.00 / 0.51 / 0.28 of the motor's. The capstan model takes the wrap at each joint as the joint angle; pinching of the cable between offset hole openings near closed joints is not modelled.

**Self-collision at full curl** (one-off script; MuJoCo convex mesh collision with the parent–child filter off, exact for these convex units; `build/review/check_unit_collision.json`, `check_lip_collision.json`). With every bending joint at the same angle from 25° to 30°: adjacent units of `t60` (cone2 0), `t60d` (cone2 15°) and `t60tt` never overlap (max 0.00 mm). Their faces close flush at the 30° limit, and non-adjacent units first touch there. So cone2 = 0 does not make the units collide earlier. The cup lips (0.44–0.81 mm high), made solid, touch other units and cups only at 30° on every joint (up to 0.8 mm overlap), not at 29.5°. A free curl at 90 N reaches 12.8–28.7° (joint 1 to 21).

**Bench predictions** (`experiments/predict_bench.py`, 14 ports with 4 cups and 10 open needles, 0.15 mm, 4 L/min, tubes 0.3 m): one open port 0.127 L/min at 60 kPa; manifold 44.6 / 47.0 / 49.4 / 51.9 / 54.4 kPa and pump-side flow 1.768 / 1.652 / 1.531 / 1.407 / 1.283 L/min for 0–4 sealed cups (steps 2.3–2.5 kPa and 0.116–0.125 L/min, independent of cup size). After one 22.6 mm cup seals, the cup reaches 90 % of its final vacuum after 0.38 s and the manifold step 90 % after 0.64 s.

**Where this differs from the review.** The review was written from an earlier state of the repository and has a few points that the data do not support:
- "k_t/k_b = 10 recovers 80 % of the loss, mean 4.58 N": those were the torsion results with the 10 N pull cap. With 40 N, 10 recovers 69 % (5.19 N); 80 % needs about 29 (corrected 2026-12-18).
- "Counter-tension ±3 N off the optimum costs about 30 points": that was with layout #51. With the final `t60` layout, −3 N (6 N) costs 0.02 and +3 N (12 N) 0.31: only too much is critical.
- "Use 27G (0.21 mm) needles to evacuate faster": the larger orifice lowers the manifold to 22–33 kPa and costs 35 % of the force.
- "Stiffness ∝ thickness³ at the tapered tip (4.9×)": the taper widens the layer along the joint axis, so its stiffness grows linearly (1.7×); no effect on plates or wrapping in the model.
- "The separable force model fails for curvature plus tilt": the plate results do not use the curvature factor (flat plates); only wrapping does, where cups do not matter.
- "Pressure step per sealed cup ≥ 3 kPa": the model predicts 2.4 kPa for 14 ports, and noise up to 0.5 kPa did not cost pick rate; the bench criterion is set from the model (≥ 1.5 kPa).
- "Two 3-unit specimens take about 110 g of filament": units 1–3 have a solid volume of 322 cm³, so two specimens at 20–30 % infill take about 300–400 g.
- "Plate pick-up may fall a lot from 98 %": in the model, all the realistic imperfections together cost 0.05–0.07 in pick rate. Larger losses need a seal window of about 6° or less, cups at a third of the FEM force, or seal loss after less than 1 mm of lip slip.

### Blind repeat of the final plate test (2026-12-20)

The retry thresholds of `t60` and `t60d_v2` were chosen on the development plates on 2026-12-18, but both had already been run on the final-test plates (seed 2027) and the results were known when the selection rule was written. `blind_test.py` repeated the final plate test of both arms on 192 new plates (seed 2028, never used before), with every setting and the analysis fixed in `docs/blind_test.md` and pushed to GitHub (commit a58d9d7, 13:54 UTC) before the first of these plates was simulated. Before the push, the pipeline was tested on 4 development plates (seed 7): attempts, pick flags and sealed counts were identical to the review suite's runs of the same plates, and pull-offs identical below its 20 N cap.

Primary check, mean pick rate over −6 / 0 / +6° with the arm's own threshold, seed 2028 minus seed 2027 (95 % bootstrap interval): `t60` 0.957 against 0.953, +0.003 [−0.019, +0.026]; `t60d_v2` 0.965 against 0.955, +0.010 [−0.010, +0.033]. The seed-2027 numbers were not optimistic. Per error, seed 2028: `t60` 0.87 / 1.00 / 1.00, 16.3 / 17.8 / 15.3 N (40 N cap), 3.25 / 1.71 / 2.05 attempts; `t60d_v2` 0.90 / 1.00 / 1.00, 9.9 / 10.2 / 9.8 N, 1.68 / 1.56 / 1.82 attempts. Aligned single try: `t60` 0.99 / 17.8 N (100 N cap: mean 19.6, median 16.4 N; without the shear pulls towards the base 16.4 N), `t60d_v2` 0.98 / 10.1 N (11.4 / 9.1 N; 8.8 N). All numbers: `docs/blind_test.md`. They replace the seed-2027 numbers of these two arms in the README and the protocol; the seed-2027 numbers remain in this log (2026-12-14 and 2026-12-18 sections). The thin and wider arms were not repeated.

### Joint torsion stiffness by FEM (2026-12-24)

The torsion ratio of every wrapping result so far, k_t/k_b = 1.4, was the formula for a long thin strip (4G/E), never a computation of the design tool's joint. `fem/hinge_stiffness.py` computes it: five units of the default design with the tool's elastic layer and the V notches between the units, one isotropic material (ν 0.45), quadratic tetrahedra, unit 0 clamped and a couple on unit 4. The joint is a short ligament (4.2 mm thick at the root, as wide as the unit), which twists like a plate clamped at both ends, so its torsion stiffness grows with its width: k_t/k_b = 3.30 on the thin arm, 17.70 on `t60`, 16.04 on `t60d` (same for the 2nd and 3rd joint; mesh converged to 1 %; ν 0.48: 3.20 and 17.1; the tool's straight thickness taper: 4.3–4.9 and 18.1–18.4). About 10–15 % of the torsion compliance is in the units themselves. A straight bar reproduces beam theory to 0.3–1 %.

`experiment_torsion.py --arm t60 --ratios 17.7 --cap 40` (256 development scenarios): held 196/256, mean 6.33 N (in-plane 11.00 N, away 2.11 N, random 3.82 N), −0.277 ± 0.076 against rigid in log, 71 % of the log gap closed; between the 10 and 30 points (5.19 and 7.50 N). The thin arm's 3.3 is next to its 3 point (0.70 N). So the final test's wrapping numbers (1.4) are pessimistic by about 2.6× in mean force on `t60` if a printed joint reaches the FEM ratio; plates are almost unaffected by torsion. The requirement k_t/k_b ≥ 30 stands; the tool's joint is 1.7× short of it on `t60`.

The FEM also shows that self-similar joints scale as γ^−3 in bending stiffness, while the export scales them as γ^−2, which is what the tool's straight thickness taper gives. The models' bending stiffness corresponds to E ≈ 230 MPa; eSUN publishes no modulus for eTPU-95A, so the bench (A1) has to measure it.

