# SpiRob + suction cups: a simulation study

Suction cups on a logarithmic-spiral soft arm (SpiRobs, Wang, Freris and Wei,
*Device* 2024; toolkit [OpenSpiRobs](https://github.com/ZhanchiWang/Open-Spiral-Robots)),
studied in MuJoCo with FEM-calibrated cup models. The arm geometry and the
MuJoCo model generator are reused from OpenSpiRobs; the upstream repository
is not modified.

**Status: simulation only. No number here has been measured on hardware.**
The experiment protocol for the missing measurements is in
`experiments/README.md` (in Chinese). The full chronological log, including
results that were later corrected, is in `docs/history.md`. Related work and
novelty: `docs/related_work.md`.

## Arms

All arms are the two-cable SpiRob with the design tool's default spiral (24
units). They differ in the unit thickness (extrusion depth / base width), in
the tool's two cone cuts, and in joint stiffness and tendon force.

| Key | Arm | Thickness | cone1 / cone2 | Base-joint stiffness / tendon force | Mass |
|---|---|---|---|---|---|
| `std` | thin arm (called "standard arm" in the log before 2026-12-12) | 0.2 (GUI minimum) | 0 / 0 | 5 N·m/rad (upstream default) / 30 N | 199 g |
| `wide` | wider arm | 0.3 | 0 / 0 | 7.5 / 45 N | 298 g |
| **`t60`** | **0.6 arm with flat inner faces** | **0.6 (tool default)** | **5° / 0** | **15 / 90 N** | **569 g** |
| `t60d` | 0.6 arm with the tool's default cuts (the paper's hexagonal cross-section) | 0.6 | 5° / 15° | 15 / 90 N | 451 g |
| `t60k5` | control: `t60` geometry with the thin arm's stiffness and tendon force | 0.6 | 5° / 0 | 5 / 30 N | 569 g |

The joint stiffness is taken proportional to the thickness, because the
elastic layer spans the full thickness. The tendon force is scaled with it, so
all arms curl alike without load. Neither value is calibrated
(`experiments/README.md`, A1–A2). Every joint also has a torsion spring of
1.4× its bending stiffness (result 6).

## Main results

Final test on fresh scenarios (seed 2027) that were not used for any design
choice, with every realism option on: active cups calibrated by FEM, a shared
vacuum line with per-cup orifices, cups that only seal if their whole rim is
on the plate, arm gravity, joints compliant in torsion (k_t/k_b = 1.4, the
estimate for a full-width elastic layer), TPU-like arm friction (0.7), and slip
measured relative to the sealed cups.

- Wrapping: 256 objects (primitives and EGAD/YCB meshes), pull-off force after
  the arm has wrapped the object; dropped objects count as 0 N. Timestep
  0.05 ms.
- Plates: 192 plates (60–150 × 40–120 × 2–6 mm, up to about 1.3 N weight),
  pressed onto the horizontal arm from a table with 1–4 N, lifted, then
  pulled. "Picked" means the plate stayed on the cups and slipped less than
  5 mm. Timestep 0.2 ms (see "Checks").

1. **The design tool's default thickness (0.6) gives the best arm.** Wrapping,
   no cups:

   | Arm | Held | ≥ 1 N | Mean pull-off | Paired difference in log pull-off |
   |---|---|---|---|---|
   | thin | 113/256 | 0.35 | 0.52 N | – |
   | wider | 134/256 | 0.50 | 0.89 N | +0.376 ± 0.060 vs thin |
   | **`t60`** | **185/256** | **0.71** | **2.48 N** | **+1.407 ± 0.095 vs thin**; +1.031 ± 0.086 vs wider |
   | `t60d` | 152/256 | 0.59 | 1.91 N | +0.925 ± 0.083 vs thin; −0.482 ± 0.087 vs `t60` |
   | `t60k5` (control) | 138/256 | 0.46 | 0.74 N | +0.319 ± 0.063 vs thin; −1.088 ± 0.084 vs `t60` |

   Most of the gain comes from the 3× tendon force and joint stiffness, not
   from the shape. `t60` and `t60k5` have the same geometry, and `t60` holds
   3.0× more (−1.088 ≈ ln 1/3): wrapping pull-off scales with the tendon force
   when the joint stiffness scales with it. The 0.6 geometry alone gives 1.38×
   (`t60k5` against the thin arm). The wrapping gain therefore depends on a
   drive that can pull about 90 N and on the real arm being as stiff as
   assumed.

2. **Active vacuum cups on the base units let the arm pick plates off a
   table.** No arm picks a single plate without cups (0 of 192).

   | Arm, layout | Cups | Single try, aligned: picked / mean pull-off | With the strategy (result 3), −6° / 0° / +6° error: picked (mean tries) | Mean pull-off with the strategy |
   |---|---|---|---|---|
   | thin, `std` (#40) | 11 | 1.00 / 4.70 N | 0.92 / 1.00 / 1.00 (1.5–1.8) | 3.6–4.7 N |
   | wider, `wide_v2` (#51) | 12 | 0.96 / 7.46 N | 0.85 / 0.97 / 0.98 (1.9–2.0) | 6.6–7.3 N |
   | **`t60`, two rows** | **14** | **1.00 / ≥ 15.2 N** | **0.98 / 1.00 / 0.91 (1.1–1.2)** | **9.1–15.1 N** |
   | `t60d`, one row (= #51) | 12 | 0.99 / 7.63 N | 0.86 / 1.00 / 0.99 (1.6–1.9) | 7.2–7.7 N |

   Pick rates are similar on all arms; `t60` holds 2–3× more force. The pull
   test stops at 20 N, and 35 % of the `t60` plates reached that cap in the
   aligned single try (`t60d` 4 %), so the `t60` means are lower bounds. The
   force beyond the plate weight is margin against real cups being weaker than
   the FEM (the passive FEM was 3× too strong against one measured cup).

3. **Plate pick-up needs an alignment strategy.** Without one, ±3° of
   misalignment halves the success rate and +6° gives almost none (thin arm,
   development tests). The strategy: a compliant wrist at the arm base (about
   0.02 N·m/rad, ±15°) that locks once 2 cups have sealed, plus retries rotated
   by +3°, −3°, +6°, −6° while fewer than 2 cups have sealed. A counter-tension
   on tendon 2 holds the horizontal arm straight against its weight. It must be
   tuned for each arm: 3 N on the thin arm, 9 N on `t60`, 6 N on `t60d`. On
   `t60`, 3 / 6 / 9 / 12 N gave 0.50 / 0.93 / 0.99 / 0.71 picked (96
   development plates).

4. **On the 0.6 arm, the cone2 cut is a trade-off, not an obstacle.** On the
   thin arm the default 15° cut leaves a ridge instead of a flat face, and cups
   cannot seal on it (plates picked 0.89 → 0.24). On the 0.6 arm it leaves a
   flat band 24–26 mm wide on unit 1, enough for one row of cups
   (`t60d`). Against `t60`, `t60d` picks as many plates at 0°, more at +6°
   (0.99 vs 0.91) and fewer at −6° (0.86 vs 0.98), holds about half the force
   on plates, and wraps less (−0.482 ± 0.087). It is 21 % lighter. The paper
   cuts the cross-section partly to reduce inertia, which the quasi-static
   tests here cannot show.

5. **Cups do not change wrapping.** Passive flush cups give no gain (paired
   against no cups: thin arm −0.004 ± 0.019, `t60` −0.019 ± 0.029). In
   development tests on the thin arm, no cup size, position, protrusion or
   tilt tolerance helped, and neither did a 4× stronger cup or removing the
   tilt derating. The arm touches objects mostly on the edges of its units, at
   angles at which cups do not seal. The plate layouts do not hurt wrapping:
   thin +0.028 ± 0.020, wider +0.018 ± 0.020, `t60` −0.036 ± 0.034, `t60d`
   −0.010 ± 0.027.

6. **Wrapping needs joints that are much stiffer in torsion than a thin
   elastic layer** (thin arm, `experiment_torsion.py`). At k_t/k_b = 1.4 the
   thin arm holds a mean 0.52 N; rigid in torsion it holds 2.05 N, and sideways
   pulls 3.95 N instead of 0.55 N. Half of the loss is recovered at
   k_t/k_b ≈ 8, 80 % at ≈ 27, and at 100 the arm is as good as rigid. Plates
   are almost unaffected. The sweep was not repeated on the 0.6 arm. All
   wrapping numbers above assume the pessimistic 1.4.

## Recommended design (from the simulation)

| Item | Choice |
|---|---|
| Arm | two-cable SpiRob with the design tool's defaults: unit thickness 0.6 × base width, cone1 5°. cone2 = 0 (`t60`) is stronger in both modes; the default cone2 = 15° (`t60d`) is lighter and takes one row of cups. Tendon force about 90 N, so size the motor and cable for at least 100 N |
| Joint torsion stiffness | k_t/k_b ≥ 30 (≥ 100 behaves as rigid; from the thin-arm sweep). A full-width thin elastic layer gives about 1.4. Splitting it into two strips near the side faces gives roughly 12 (c/ℓ)² (c = strip distance from the arm axis, ℓ = free strip length; thin-beam estimate) without changing the curling stiffness |
| Cups, `t60` | 14 cups in two rows on units 1–7, the rows touching at the mid-plane; diameter 0.27 × base width on unit 1 (22.6 mm, about the length of the inner face), shrinking in proportion to unit size (exponent 1.01) to 13.0 mm on unit 7; protrusion 0.034 × diameter (0.44–0.77 mm) |
| Cups, `t60d` | 12 cups in one row on units 1–12 (the wider arm's #51): 22.6 mm on unit 1, shrinking with unit size^1.53 to 4.8 mm on unit 12, at the distal end of each face; protrusion 0.036 × diameter (0.17–0.82 mm) |
| Vacuum | one manifold, pump about 4 L/min free air, regulated to 60 kPa; a **0.15 mm orifice per cup** (one open cup then leaks 0.13 L/min; with 4 of 14 cups sealed the manifold holds 54 kPa); hold the press at least 0.6 s, as simulated (the 22.6 mm cup needs about 0.47 s to evacuate) |
| Plate grasp | compliant wrist that locks when 2 cups seal; retries as in result 3; counter-tension on tendon 2 of 9 N (`t60`) or 6 N (`t60d`), set on the real arm so that the inner faces of units 1–8 lie on one line |

Layouts for the other arms: `std` (#40) on the thin arm, which also needs
cone1 = 0 (with the tool's cone1, unit 1 is 15.5 mm wide at the cup, less than
the 16.7 mm cup), and `wide_v2` (#51) on the wider arm.

Per-unit cup tables (diameter, position on the face, protrusion, flat-face
width): `python experiments/cup_table.py --layout t60` (or `t60d`, `std`,
`wide_v2`). The layouts are stored in `layouts/recommended.json`.

The model's unit thickness is proportional to unit size. A printed arm with
cone1 5° is thicker towards the tip than that (unit 7 +7 %, unit 12 +17 %,
unit 24 +70 %; a proportional taper would be 5.52°), so measure the real face
widths before fitting the cups.

## Checks behind these choices (development data)

| Question | Result |
|---|---|
| Cup force 1/3 of the FEM value (thin arm; the passive FEM overestimated a measured cup 3×) | plates still picked: 0.84 aligned, 0.90–0.93 with the strategy; mean pull-off halves (4.17 → 1.98 N) |
| Shared vacuum line without restrictors (thin arm) | no plate picked; 0.4 mm orifices 0.62; 0.25 mm 0.87; 0.15 mm 0.89 (= ideal) |
| Vacuum line with more cups (line model, 4 L/min pump) | 4 sealed of 12 cups: 59 kPa; of 14: 54 kPa; of 24: 32 kPa (54 kPa with an 8 L/min pump) |
| Cups hanging over a plate edge (thin arm) | small effect (mean pull-off 4.17 → 3.84 N) |
| Arm gravity and counter-tension (96 development plates) | thin arm: sag drops pick-up to 0.78, 3 N restores 0.98, 6 N or more bends the arm away. `t60`: see result 3. `t60d`: 3 / 4.5 / 6 / 9 / 12 N give 0.80 / 0.96 / 0.99 / 0.89 / 0.49 picked |
| Torsion stiffness sweep (thin arm, `experiment_torsion.py`, 256 scenarios, 0.05 ms) | k_t/k_b 1.4 / 3 / 10 / 30 / 100 / rigid: mean pull-off 0.52 / 0.70 / 1.13 / 1.80 / 2.03 / 2.05 N; vs rigid −0.69 / −0.48 / −0.31 / −0.12 / −0.08 (SE 0.06–0.10) |
| Timestep (`experiment_timestep.py`) | with torsion joints, wrapping at 0.2 ms is not converged (−0.17 to −0.33 in log pull-off against 0.025 ms); 0.05 ms is within ±0.04 on the thin arm and −0.017 ± 0.075 on `t60`. Plates at 0.2 ms: −0.08 ± 0.07 (thin arm) |
| Layout search on `t60` (`opt_flat.py --final --rows-max 2`, 48 trials) | 9 of the 10 best trials use two rows, all with the cup size at its upper bound (0.27 × base width, which on two rows is the face length). Trial 40 beat #51 in one row by +0.241 ± 0.104 on 192 development plates (2.3 SE; adopted by the rule "> 2 SE"): mean pull-off 11.2 vs 7.1 N, but single-try pick rate under a random ±6° error 0.92 vs 0.97 |
| Re-optimisation under the final conditions (`opt_flat.py --final`) | thin arm: #40 stays (best rival −0.040 ± 0.048); wider arm: #51 beats the earlier #41 by +0.264 ± 0.039 on 192 development plates. `t60d` was not optimised separately |
| Active cup at low preload (FEM) | flat seal unaffected from 0.1 N to 1 N preload; seals up to 15°, fails at 20° (`fem/README.md`) |
| Global search (thin arm; GP and CMA-ES, several seeds) | nothing beats layout #40 by more than 1 SE |
| Picked threshold 3 / 5 / 10 mm slip (final test) | thin, wider and `t60d`: pick rates change by ≤ 0.03. `t60` at ±6° with the strategy: 0.83–0.88 / 0.91–0.98 / 0.97–0.98, so some plates slip 3–10 mm while lifted |

## Main uncertainties (what must be measured)

The procedures are in `experiments/README.md`.

1. **Joint stiffness and tendon force of the 0.6 arm.** The model takes the
   bending stiffness of the thin arm from the upstream default (5 N·m/rad,
   uncalibrated) and triples it for the 0.6 arm. Wrapping pull-off scales with
   the tendon force at a fixed curl, so this sets both the motor size and the
   predicted wrapping force (A1, A2).
2. **Torsion stiffness of a printed joint (k_t/k_b).** On the thin arm,
   wrapping forces depend on it by up to 4×. If it is above about 30 the effect
   is small. Between 3 and 30 it must be known to about ±30 % (an error of 2×
   shifts the predicted wrapping force by about 30 %). The requirement was
   derived on the thin arm only.
3. **One active cup:** pull-off against diameter (up to 22.6 mm), tilt
   (0–30°), preload and vacuum level, on the plate materials of interest. The
   FEM gives the shape; the passive FEM was 3× too strong against the one
   measured cup.
4. **The orifices and the manifold:** leak of an open cup through the real
   restrictor, and the manifold vacuum with 10 of 14 cups open.
5. **The real units:** width and flatness of the inner faces (the cone1 taper
   makes the distal units thicker than modelled), and whether units without
   the cone2 cut collide when the arm curls fully (not checked in the
   simulation).
6. **Leakage** on rough or porous surfaces (not modelled).
7. **The retry threshold.** "Fewer than 2 sealed cups" and "fewer than 3" were
   both specified in advance and both run in the final test. On the thin arm
   and `t60d`, "fewer than 2" is better at −6° (0.92 vs 0.74; 0.86 vs 0.67). On
   `t60` the two trade places at ±6° (−6°: 0.98 vs 0.86; +6°: 0.91 vs 1.00).
   Choosing the rule after seeing these results makes the reported pick rates
   slightly optimistic.
8. **Dynamics.** All tests are quasi-static. The 0.6 arm is 2.9× heavier than
   the thin arm (569 g, `t60d` 451 g, thin 199 g), which matters for fast tip
   motions.

## Code

| File | Purpose |
|---|---|
| `build_robot.py` | SpiRob MuJoCo model from OpenSpiRobs code, headless; thickness, joint stiffness, tendon gear and the tool's cone cuts (`--cone1-deg`, `--cone2-deg`, applied analytically) |
| `suckers.py` | cup layouts (`SuckerLayout`): size, scaling, rows, position, protrusion, units, compliant neck; cups are fitted to the flat part of each inner face |
| `calibration.py` | single-cup force model F(d, angle, curvature) from CSV; `calibration/` holds the fitted models |
| `vacuum.py` | shared vacuum line: pump curve, per-cup orifices, leak of unsealed cups |
| `pulloff_test.py` | wrapping: wrap, release, settle, force ramp |
| `flat_grasp.py` | plates: table press, lift, pull; wrist, lock, rim check, vacuum line, arm gravity |
| `objects.py`, `scene_objects.py`, `scenarios.py` | EGAD/YCB meshes, object specs, random scenarios (train/test object pools) |
| `optimize.py`, `opt_flat.py` | layout optimisation (Optuna GP / CMA-ES) for wrapping and plates; `opt_flat.py --final` uses the final conditions, `--rows-max 2` adds two-row layouts |
| `final_test.py` | final test of the recommended designs (this README's main results) |
| `experiment_torsion.py`, `experiment_timestep.py` | torsion requirement; timestep convergence |
| `experiment_*.py` (others) | the development experiments (see `docs/history.md`) |
| `layouts/recommended.json` | the recommended layouts: `t60`, `t60d`, `std` (#40), `wide_v2` (#51); `wide` is the earlier #41 |
| `experiments/` | experiment protocol, CSV templates, `fit_joint_stiffness.py`, `fit_active_cup.py`, `cup_table.py` |
| `fem/` | axisymmetric and 3D single-cup FEM (passive and active), `fem/README.md` |
| `tools/export_baselink.ts` | exports the real (cone-cut) upstream unit through the web tool's OpenCascade, used to check the analytic cuts |

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python objects.py fetch                                                  # EGAD + YCB (~290 MB)
# thin and wider arms
python build_robot.py --out build/robot
python build_robot.py --out build/robot_t30_k15 --thickness-ratio 0.3 --joint-stiffness 7.5 --joint-damping 0.3
python experiment_checks.py torsion                                      # also builds build/robot_tors
python experiment_checks.py wrapgrav                                     # builds build/robot_t30_k15_tors
# 0.6 arms
python build_robot.py --out build/robot_t60 --thickness-ratio 0.6 --cone1-deg 5 --cone2-deg 0 --joint-stiffness 15 --joint-damping 0.6 --tendon-gear 150
python build_robot.py --out build/robot_t60d --thickness-ratio 0.6 --cone1-deg 5 --cone2-deg 15 --joint-stiffness 15 --joint-damping 0.6 --tendon-gear 150
python build_robot.py --out build/robot_t60k5 --thickness-ratio 0.6 --cone1-deg 5 --joint-stiffness 5 --joint-damping 0.2
python -c "from experiment_checks import add_torsion as t; [t(f'build/robot_{a}', f'build/robot_{a}_tors') for a in ('t60', 't60d', 't60k5')]"
# torsion sweep and timestep (thin arm; t60 timestep)
python experiment_torsion.py --arm std --ratios 1.4                      # cached per ratio
python experiment_torsion.py --arm std --ratios 3 10
python experiment_torsion.py --arm std --ratios 30 100
python experiment_timestep.py --arms t60 --dts 5e-5 2.5e-5 --out build/timestep/wrap_t60.json
# counter-tension on development plates (each part fits in 25 min on 8 cores)
python final_test.py dev_wide
python final_test.py dev --arm t60 --params '{"size_ratio": 0.27, "size_exponent": 1.532, "lip_ratio": 0.036, "z_frac": 1.0, "max_link": 12}'
python final_test.py dev --arm t60d --values 3 4.5 6 9 12
# plates, final test
python final_test.py plates_std --errors -6 -3 0 --baseline
python final_test.py plates_std --errors 3 6
python final_test.py plates --arm wide_v2 --errors -6 0 --baseline
python final_test.py plates --arm wide_v2 --errors 6
python final_test.py plates --arm t60 --errors 0 --baseline              # likewise --errors -6, --errors 6
python final_test.py plates --arm t60d --errors 0 --baseline             # likewise --errors -6, --errors 6
# wrapping, final test at 0.05 ms, one case per call
python final_test.py wrap_cached --cases std_nocups                      # also std_cups, wide_nocups, wide_v2_cups,
                                                                         # t60_nocups, t60_cups, t60_passive,
                                                                         # t60d_nocups, t60d_cups, t60k5_nocups
python final_test.py report
python experiments/cup_table.py --layout t60
```

The final test reads `std` and `wide` from the optimisation studies in
`build/` (`opt_flat_search`, `opt_flat_t30`) and every other layout from
`layouts/recommended.json`. How the studies were run is in `docs/history.md`.
FEM: separate environment, `pip install -r fem/requirements.txt`, then
`python fem/run_cases.py lowpre` (repeat until all cases are finished).

Tested with Python 3.11, MuJoCo 4.1.0, Optuna 5.1.0.
