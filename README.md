# SpiRob + suction cups: a simulation study

Suction cups on a logarithmic-spiral soft arm (SpiRobs, Wang, Freris and Wei,
*Device* 2024; toolkit [OpenSpiRobs](https://github.com/ZhanchiWang/Open-Spiral-Robots)),
studied in MuJoCo with FEM-calibrated cup models. The arm geometry and the
MuJoCo model generator are reused from OpenSpiRobs; the upstream repository
is not modified.

**Status: simulation only. No number here has been measured on hardware.**
The full chronological log, including results that were later corrected, is
in `docs/history.md`. Related work and novelty: `docs/related_work.md`.

## Main results

Final test on fresh scenarios (seed 2027) that were not used for any design
choice, with every realism option on: active cups calibrated by FEM, a shared
vacuum line with per-cup orifices, cups that only seal if their whole rim is
on the plate, arm gravity, joints compliant in torsion, TPU-like arm friction
(0.7), and slip measured relative to the sealed cups.

1. **Passive cups do not help wrapping.** In development tests no cup size,
   position, protrusion or tilt tolerance gave a measurable gain, and a 4×
   stronger cup or no tilt derating did not change that. The arm touches
   objects mostly on the edges of its thin units, at angles at which cups do
   not seal. Final test (256 scenarios, flush self-similar cups, standard
   arm): +0.043 ± 0.030 in log pull-off against no cups, 0.32 cups touching
   per grasp.
2. **Active vacuum cups on the base units let the arm pick plates off a
   table**, which it cannot do without cups (0 of 192 plates):

   | Arm and layout | Single try, aligned | With alignment strategy, −6° / −3° / 0° / +3° / +6° error | Mean pull-off |
   |---|---|---|---|
   | standard arm, layout #40 | 1.00 picked, 4.70 N | 0.92 / 0.97 / 1.00 / 1.00 / 1.00 (1.4–1.8 tries) | 3.6–4.7 N |
   | wider arm, layout #41 | 0.95 picked, 6.36 N | 0.84 / – / 0.94 / – / 0.95 (2.0–2.1 tries) | 5.2–6.1 N |

   192 plates (60–150 × 40–120 × 2–6 mm, up to about 1.3 N weight), pressed
   on with 1–4 N.
3. **Plate pick-up needs an alignment strategy.** Without one, ±3° of
   misalignment halves the success rate and +6° gives almost none (development
   tests). The strategy above: a compliant wrist at the arm base (about
   0.02 N·m/rad, ±15°) that locks once 2 cups have sealed, plus retries rotated
   by +3°, −3°, +6°, −6° while fewer than 2 cups have sealed.
4. **Cups do not hurt wrapping.** Final test, 256 wrapping scenarios, paired
   against the same arm without cups: standard arm +0.030 ± 0.029, wider arm
   −0.054 ± 0.032 (log pull-off).
5. **The wider arm wraps better**, if its tendon force is raised with its
   stiffness (45 N instead of 30 N): +0.418 ± 0.058 against the standard arm,
   mean pull-off 0.82 N against 0.44 N. On plates it holds more force but
   tolerates misalignment slightly less.

## Recommended design (from the simulation)

| Item | Choice |
|---|---|
| Arm | two-cable SpiRob; wider units (thickness 0.3 × base width) if wrapping matters, with about 1.5× tendon force |
| Units carrying cups | flat inner faces (cone2 cut = 0); the default 15° cone2 cut leaves a ridge on which cups cannot seal (plates picked 0.89 → 0.24) |
| Cups, standard arm (#40) | one per unit on units 1–11; diameter 0.20 × base width on unit 1 (16.7 mm), shrinking with unit size^1.5 to 4.2 mm on unit 11; at the distal end of each inner face; protrusion 0.039 × diameter (0.2–0.65 mm) |
| Cups, wider arm (#41) | units 1–12; 0.27 × base width on unit 1, shrinking with unit size^1.92; position 0.87 along the face; protrusion 0.039 × diameter |
| Vacuum | one manifold, pump about 4 L/min free air, regulated to 60 kPa; a **0.15 mm orifice per cup** (one open cup then leaks 0.13 L/min); press at least 0.6 s (the largest cup needs about 0.25 s to evacuate) |
| Plate grasp | compliant wrist that locks when 2 cups seal; retries as above; about 3 N on the opposite tendon to hold the horizontal arm straight against its weight |

## Checks behind these choices (development data)

| Question | Result |
|---|---|
| Cup force 1/3 of the FEM value (the passive FEM overestimated a measured cup 3×) | plates still picked: 0.84 aligned, 0.90–0.93 with the strategy; mean pull-off halves (4.17 → 1.98 N) |
| Shared vacuum line without restrictors | no plate picked; 0.4 mm orifices 0.62; 0.25 mm 0.87; 0.15 mm 0.89 (= ideal) |
| Cups hanging over a plate edge | small effect (mean pull-off 4.17 → 3.84 N) |
| Arm gravity | sag drops pick-up to 0.78; 3 N counter-tension restores 0.98; 6 N or more bends the arm away |
| Torsion compliance of the elastic layer (1.4× bending stiffness, thin-strip estimate) | wrapping much weaker (−0.51 ± 0.09; sideways pulls 4.1 → 0.7 N); plates unaffected |
| Active cup at low preload (FEM) | flat seal unaffected from 0.1 N to 1 N preload; seals up to 15°, fails at 20° (`fem/README.md`) |
| Global search (GP and CMA-ES, several seeds) | nothing beats layout #40 by more than 1 SE |
| Picked threshold 3 / 5 / 10 mm slip | final pick rates change by ≤ 0.03 |

## Main uncertainties (what must be measured)

1. **Torsion and bending stiffness of a printed arm.** Wrapping forces depend
   strongly on the assumed torsion stiffness, and the bending stiffness (joint
   stiffness 5 N·m/rad from the upstream default) is not calibrated.
2. **One active cup:** pull-off against diameter, tilt (0–30°), preload and
   vacuum level, on the plate materials of interest. The FEM gives the
   shape; the passive FEM was 3× too strong against the one measured cup.
3. **The inner-face geometry of the real units** (cone cuts), which sets the
   best cup position and protrusion.
4. **Leakage** on rough or porous surfaces (not modelled).
5. The retry rule "fewer than 2 sealed cups" was chosen over "fewer than 3"
   after both were run in the final test (both were specified in advance;
   "fewer than 3" gives 0.74–1.00 standard arm). Treat the "fewer than 2"
   numbers as slightly optimistic.

## Code

| File | Purpose |
|---|---|
| `build_robot.py` | SpiRob MuJoCo model from OpenSpiRobs code, headless |
| `suckers.py` | cup layouts (`SuckerLayout`): size, scaling, rows, position, protrusion, units, compliant neck |
| `calibration.py` | single-cup force model F(d, angle, curvature) from CSV; `calibration/` holds the fitted models |
| `vacuum.py` | shared vacuum line: pump curve, per-cup orifices, leak of unsealed cups |
| `pulloff_test.py` | wrapping: wrap, release, settle, force ramp |
| `flat_grasp.py` | plates: table press, lift, pull; wrist, lock, rim check, vacuum line, arm gravity |
| `objects.py`, `scene_objects.py`, `scenarios.py` | EGAD/YCB meshes, object specs, random scenarios (train/test object pools) |
| `optimize.py`, `opt_flat.py` | layout optimisation (Optuna GP / CMA-ES) for wrapping and plates |
| `final_test.py` | final test of the recommended designs (this README's main table) |
| `experiment_*.py` | the development experiments (see `docs/history.md`) |
| `fem/` | axisymmetric and 3D single-cup FEM (passive and active), `fem/README.md` |
| `tools/export_baselink.ts` | exports the real (cone-cut) upstream unit through the web tool's OpenCascade |

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python build_robot.py --out build/robot                                  # standard arm
python build_robot.py --out build/robot_t30_k15 --thickness-ratio 0.3 --joint-stiffness 7.5 --joint-damping 0.3
python objects.py fetch                                                  # EGAD + YCB (~290 MB)
python experiment_checks.py torsion                                      # also builds build/robot_tors
python experiment_checks.py wrapgrav                                     # builds build/robot_t30_k15_tors
python final_test.py dev_wide                                            # each part fits in 25 min on 8 cores
python final_test.py plates_std --errors -6 -3 0 --baseline
python final_test.py plates_std --errors 3 6
python final_test.py plates_wide --errors -6 0 --baseline
python final_test.py plates_wide --errors 6
python final_test.py wrap
python final_test.py report
```

The final test needs the optimised layouts from `opt_flat.py` (studies in
`build/opt_flat*`, see `docs/history.md`). FEM: separate environment,
`pip install -r fem/requirements.txt`, then `python fem/run_cases.py lowpre`
(repeat until all cases are finished).

Tested with Python 3.11, MuJoCo 4.1.0, Optuna 5.1.0.
