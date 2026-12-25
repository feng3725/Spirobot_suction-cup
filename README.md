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
| `t60tt` | `t60` with the design tool's straight thickness taper (result 8 only) | 0.6, distal units up to 1.7× wider | 5° / 0 | 15 / 90 N | 593 g |

The joint stiffness is taken proportional to the thickness, because the
elastic layer spans the full thickness. The tendon force is scaled with it, so
all arms curl alike without load. Neither value is calibrated
(`experiments/README.md`, A1–A2). Every joint also has a torsion spring of
1.4× its bending stiffness (result 6). A linear FEM of the design tool's joint
(`fem/hinge_stiffness.py`, isotropic TPU) gives 3.3× on the thin arm and 17.7×
on `t60`, so 1.4 is pessimistic unless printing makes the joint much softer in
torsion. The masses are those of solid units at
1000 kg/m³; a printed arm at 20–30 % infill weighs about 0.5–0.6× as much.

## Main results

Final test on fresh scenarios (seed 2027) that were not used for any design
choice, with every realism option on: active cups calibrated by FEM, a shared
vacuum line with per-cup orifices, cups that only seal if their whole rim is
on the plate, arm gravity, joints compliant in torsion (k_t/k_b = 1.4;
pessimistic, the FEM of the tool's joint gives 3.3 to 17.7, result 6), TPU-like arm friction (0.7), and slip
measured relative to the sealed cups. Further switches (gas dynamics of the
supply, a real seal-count sensor, an imperfect wrist lock, seal loss when the
lip slides, cable friction in the holes, the tool's thickness taper) were
added after an external review and are tested one by one in result 8.
The plate results of `t60` and `t60d_v2` come from a blind repeat on 192 new
plates (seed 2028, `docs/blind_test.md`): the analysis was pushed to GitHub
before any of those plates was simulated. All other results use seed 2027.

- Wrapping: 256 objects (primitives and EGAD/YCB meshes), pull-off force after
  the arm has wrapped the object; dropped objects count as 0 N. Timestep
  0.05 ms.
- Plates: 192 plates (60–150 × 40–120 × 2–6 mm, up to about 1.3 N weight),
  pressed onto the horizontal arm from a table with 1–4 N, lifted, then
  pulled with a force rising at 5 N/s until the plate slips 10 mm. "Picked"
  means the plate stayed on the cups and slipped less than 5 mm. The pull
  stops at 40 N (20 N in the runs before 2026-12-14); runs that reached
  40 N were repeated with a 100 N cap. Timestep 0.2 ms (see "Checks").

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

   The holding force is small against the cable force: 2.5 N on average for
   90 N (6.3 N at the FEM torsion ratio 17.7 and 8.6 N with joints rigid in
   torsion, result 6). The elastic layer takes
   almost all of the cable torque: at joint 1 of the free curl, 90 N × 36 mm =
   3.3 N·m against 15 N·m/rad × 0.22 rad = 3.4 N·m. Cable friction in the
   holes, left out here, lowers the force further (result 8).

2. **Active vacuum cups on the base units let the arm pick plates off a
   table.** No arm picks a single plate without cups (0 of 192).

   | Arm, layout | Cups | Single try, aligned: picked / mean pull-off (40 N cap) | With the strategy (result 3), −6° / 0° / +6° error: picked (mean tries) | Mean pull-off with the strategy, −6° / 0° / +6° |
   |---|---|---|---|---|
   | thin, `std` (#40) | 11 | 1.00 / 5.1 N | 0.92 / 1.00 / 1.00 (1.5–1.8) | – / 5.1 N / – |
   | wider, `wide_v2` (#51) | 12 | 0.96 / 8.1 N | 0.85 / 0.97 / 0.98 (1.9–2.0) | – / 8.0 N / – |
   | **`t60`, two rows** | **14** | **0.99 / 17.8 N** | **0.87 / 1.00 / 1.00 (1.71–3.25)** | **16.3 / 17.8 / 15.3 N** |
   | `t60d`, one row (`t60d_v2`) | 12 | 0.98 / 10.1 N | 0.90 / 1.00 / 1.00 (1.6–1.8) | 9.9 / 10.2 / 9.8 N |

   `t60` and `t60d_v2`: blind repeat on 192 new plates (seed 2028,
   `docs/blind_test.md`); on seed 2027 they gave 1.00 / 17.6 N with
   0.86 / 1.00 / 1.00 and 1.00 / 10.4 N with 0.87 / 1.00 / 0.99. Thin and wider
   arms: seed 2027.

   Retry rule (result 3): `t60` retries while fewer than 3 cups have sealed,
   the other arms while fewer than 2. With "fewer than 2", `t60` picks
   0.97 / 0.99 / 0.90 on the same plates (seed 2027: 0.98 / 1.00 / 0.91), but
   that rule was not the one chosen on the development plates.

   Pick rates are similar on all arms; `t60` holds about 3.5× the force of the
   thin arm and 1.8× that of `t60d`. With the 40 N cap, 1–6 % of the pulls
   reach the cap. With a 100 N cap, the aligned single try gives a mean of
   19.6 N (median 16.4 N, 90th percentile 29.0 N) on `t60` and 11.4 N (median
   9.1 N) on `t60d`. Pulls above 40 N are shear pulls towards the base, in
   which the plate's edge catches on the step to the next, larger unit; the
   arm's shape holds these plates, not the cups. Without the shear pulls
   towards the base (33 of the 192 plates), the means are 16.4 N on `t60` and
   8.8 N on `t60d` (medians 16.0 and 8.8 N); these are the forces the cups
   set. The force beyond the plate weight is
   margin against real cups being weaker than the FEM (the passive FEM was 3×
   too strong against one measured cup). The ±6° strategy means of the thin
   and wider arms were only run with a 20 N cap (3.6–4.7 N and 6.6–7.3 N).

3. **Plate pick-up needs an alignment strategy.** Without one, ±3° of
   misalignment halves the success rate and +6° gives almost none (thin arm,
   development tests). The strategy: a compliant wrist at the arm base (about
   0.02 N·m/rad, ±15°) that locks once 2 cups have sealed, plus retries rotated
   by +3°, −3°, +6°, −6° while too few cups have sealed: fewer than 3 on `t60`,
   fewer than 2 on `t60d` and on the thinner arms. The threshold was chosen on
   96 development plates at −6 / 0 / +6° by a rule written down before the runs
   (higher mean pick rate; within 0.01, the higher mean log pull-off). On `t60`
   both thresholds pick 0.97 and "fewer than 3" holds more (14.3 against
   12.2 N); it is also more tolerant of weak cups and a narrow seal window
   (result 8). On `t60d`, "fewer than 2" picks 0.98 against 0.90. Before
   2026-12-18 the threshold was chosen after both had been run on the
   final-test plates; the thin and wider arms keep that choice. Because the
   seed-2027 results of both thresholds were already known when the rule was
   written, `t60` and `t60d_v2` were repeated blind on new plates (seed 2028).
   The mean pick rate over −6 / 0 / +6° changed by +0.003 (95 % interval
   −0.019 to +0.026) on `t60` and +0.010 (−0.010 to +0.033) on `t60d_v2`: the
   seed-2027 numbers were not optimistic. A
   counter-tension on tendon 2 holds the horizontal arm straight against its
   weight. It must be tuned for each arm: 3 N on the thin arm, 9 N on `t60`,
   6 N on `t60d`. With the final `t60` layout, 6 / 7.5 / 9 / 10.5 / 12 N give
   0.97 / 0.99 / 0.99 / 0.86 / 0.68 picked (96 development plates, aligned): too
   much counter-tension is the risk, not too little.

4. **On the 0.6 arm, the cone2 cut is a trade-off, not an obstacle.** On the
   thin arm the default 15° cut leaves a ridge instead of a flat face, and cups
   cannot seal on it (plates picked 0.89 → 0.24). On the 0.6 arm it leaves a
   flat band 24–26 mm wide on unit 1, enough for one row of cups
   (`t60d`). With its own layout (`t60d_v2`), `t60d` picks as many plates as
   `t60` (0.90 / 1.00 / 1.00 against 0.87 / 1.00 / 1.00 at −6 / 0 / +6°). It
   holds 0.6× the force on plates (10.1 vs 17.8 N) and wraps less
   (−0.482 ± 0.087). It is 21 % lighter, but in the dynamic test (result 7) the
   lower mass does not make up for the weaker grip.

5. **Cups do not change wrapping.** Passive flush cups give no gain (paired
   against no cups: thin arm −0.004 ± 0.019, `t60` −0.019 ± 0.029). In
   development tests on the thin arm, no cup size, position, protrusion or
   tilt tolerance helped, and neither did a 4× stronger cup or removing the
   tilt derating. The arm touches objects mostly on the edges of its units, at
   angles at which cups do not seal. The plate layouts do not hurt wrapping:
   thin +0.028 ± 0.020, wider +0.018 ± 0.020, `t60` −0.036 ± 0.034, `t60d`
   with #51 −0.010 ± 0.027, `t60d` with `t60d_v2` −0.026 ± 0.033. The larger
   distal cups of `t60d_v2` touch more often (at least one cup on 49 % of the
   held objects, #51 on 36 %), but do not change the pull-off (against #51
   −0.015 ± 0.035).

6. **Wrapping needs joints that are much stiffer in torsion than a thin
   elastic layer, on both arms** (`experiment_torsion.py`, 256 development
   scenarios, no cups, pull cap 40 N). Mean pull-off against k_t/k_b:

   | k_t/k_b | 1.4 | 3 | 10 | 30 | 100 | rigid | half the loss recovered at | 80 % at |
   |---|---|---|---|---|---|---|---|---|
   | thin arm | 0.52 N | 0.70 N | 1.13 N | 1.92 N | 2.74 N | 3.13 N | ≈ 10 | ≈ 41 |
   | `t60` | 2.46 N | 3.21 N | 5.19 N | 7.50 N | 8.30 N | 8.63 N | ≈ 5.5 | ≈ 29 |

   The loss is mostly in sideways pulls (out of the bending plane): `t60` holds
   2.59 N sideways at 1.4 and 16.4 N rigid. Plates are almost unaffected by
   torsion (thin arm).

   The 1.4 came from the formula for a long thin strip, 4G/E. The design
   tool's joint is a short ligament under a V notch (4.2 mm thick at the root,
   as wide as the unit), and a linear FEM of it (`fem/hinge_stiffness.py`:
   five units, the full-width elastic layer and the notches, one isotropic
   material, ν 0.45) gives k_t/k_b = 3.3 on the thin arm, 17.7 on `t60` and
   16.0 on `t60d`. At 17.7, `t60` holds 196/256 with a mean of 6.33 N
   (−0.28 ± 0.08 against rigid in log pull-off); the thin arm at 3.3 is close
   to the 3 column. All wrapping numbers in results 1 and 5 assume 1.4; at
   the FEM ratio `t60` wraps 2.6× as strongly (6.3 against 2.5 N), at 30 3×,
   rigid 3.5×. Whether a printed joint reaches the FEM ratio has to be
   measured (A1). The first version of this sweep stopped the pull at the
   wrapping test's usual 10 N, which the stiff arms reached in up to 30 % of
   the runs. It showed `t60` close to rigid from k_t/k_b = 10 on, which was
   wrong (corrected 2026-12-18, see `docs/history.md`).

7. **Fast moves with a plate: the arm's own inertia, not the plate's, pulls
   the plate off** (`experiment_dynamics.py`, 96 plates). After an aligned
   single-try pick, the arm base makes one acceleration pulse (20 ms ramp,
   200 ms hold). Pulses that pull the plate off along its normal, as in a fast
   lift, are the critical case:

   | Arm, layout | Arm mass | Plates kept at 11 m/s² (≈ 1.1 g) | at 25 m/s² | Median limit | Static pull-off / plate mass |
   |---|---|---|---|---|---|
   | thin, `std` | 199 g | 0.85 | 0.17 | 11 m/s² | 91 m/s² |
   | `t60d`, `t60d_v2` | 451 g | 0.97 | 0.32 | 17 m/s² | 236 m/s² |
   | `t60`, `t60` | 569 g | 0.98 | 0.59 | 25 m/s² | 462 m/s² |

   The plates come off at 5–12 % of the acceleration their cups could take if
   only the plate's inertia loaded them. The soft arm bends under its own
   inertia (tip motion 60–90 mm) and peels the plate off. Pulses along the arm
   or across it are not critical on the 0.6 arms (0.97 of the plates stay on at
   57 m/s²; thin arm 0.75 and 0.62). The heavier `t60` still does best,
   because its cups hold more. Curling is not faster on the lighter `t60d`:
   with the upstream joint damping (uncalibrated) the curl is damping-dominated
   and reaches 90 % in 0.13 s on every arm. The first bending mode of the
   straight arm is 3.3 Hz on `t60` and 3.7 Hz on `t60d`.

8. **The plate grasp tolerates most of the model's simplifications; it is
   sensitive to the seal window, the cup force and lip slip**
   (`experiment_review.py`, added after an external review on 2026-12-18).
   Each row changes one thing in the final plate conditions. 96 development
   plates (seed 7) at −6 / 0 / +6° misalignment, 20 N cap. Entries: picked at
   −6 / 0 / +6°; paired difference in log pull-off against the reference with
   the same rule (all errors pooled; SE 0.01–0.10; −0.69 = half the force).

   | Change | `t60`, retry while < 3 sealed | `t60`, retry while < 2 | `t60d_v2`, retry while < 2 |
   |---|---|---|---|
   | reference: final conditions | 0.93 / 0.99 / 0.99; 14.3 N | 0.98 / 0.99 / 0.95; 12.2 N | 0.95 / 0.99 / 0.99; 9.2 N |
   | seal window: full force to 10°, none at 15° (FEM: seals at 15°, not at 20°) | – | 0.98 / 0.99 / 0.95; +0.00 | – |
   | seal window: full force to 5°, none at 10° | – | 0.98 / 0.99 / 0.92; −0.09 | 0.95 / 0.99 / 0.99; −0.02 |
   | seal window: full force to 3°, none at 6° | 0.91 / 0.98 / 0.93; −1.10 | 0.97 / 0.96 / 0.47; −1.56 | 0.96 / 0.98 / 0.94; −1.01 |
   | cup force 1/3 of the FEM | 0.88 / 0.99 / 0.98; −0.96 | 0.89 / 0.99 / 0.76; −1.23 | 0.96 / 0.99 / 0.99; −0.93 |
   | seal lost once the lip has slid 2 mm on the plate | – | 0.98 / 0.99 / 0.92; −0.06 | – |
   | … 1 mm | – | 0.90 / 0.97 / 0.92; −0.15 | 0.94 / 0.98 / 0.98; −0.07 |
   | … 0.3 mm | – | 0.60 / 0.97 / 0.92; −0.62 | – |
   | gas dynamics: each cup evacuates through its 0.15 mm orifice | – | 0.98 / 0.99 / 0.95; −0.03 | – |
   | gas dynamics, press held 0.3 s instead of 0.6 s | – | 0.98 / 0.99 / 0.95; −0.03 | – |
   | gas dynamics, press 0.3 s, 0.21 mm orifices (27G) | – | 0.97 / 0.99 / 0.89; −0.43 | – |
   | gas dynamics, self-sealing valves (open on contact) instead of orifices | – | 0.98 / 0.99 / 0.95; +0.05 | – |
   | gas dynamics, orifice diameter ±0.02 mm, lip leak 0–5 % | – | 0.98 / 0.99 / 0.95; −0.03 | – |
   | gas dynamics, 2 clogged orifices | – | 0.98 / 0.99 / 0.91; −0.21 | – |
   | seal count from the pump-side flow meter, noise 0.03 L/min | – | 0.94 / 0.99 / 0.92; +0.08 | – |
   | … noise 0.1 L/min | – | 0.91 / 0.98 / 0.95; +0.01 | – |
   | seal count from the manifold vacuum, noise 0.5 kPa | – | 0.92 / 0.99 / 0.94; +0.07 | – |
   | wrist lock 0.1 s late, ±2° dead band, 5 N·m/rad instead of 50 | – | 0.91 / 0.99 / 0.95; +0.09 | – |
   | cable friction μ 0.18 on the counter-tension cable | – | 0.98 / 0.99 / 0.95; +0.00 | – |
   | the tool's thickness taper (`t60tt`) | 0.94 / 0.99 / 0.99; +0.02 | 0.97 / 0.99 / 0.97; +0.04 | – |
   | timestep 0.05 ms instead of 0.2 ms | – | 0.98 / 0.99 / 0.94; −0.02 | – |
   | everything realistic together, without the lip-slip loss | – | 0.94 / 0.99 / 0.93; +0.08 | – |
   | everything together: gas dynamics, flow-meter count (0.05 L/min noise), lock 0.1 s / ±1° / 5 N·m/rad, lip-slip loss at 1 mm, orifice ±0.02 mm, lip leak 0–5 % | 0.88 / 0.96 / 0.93; −0.26 | 0.91 / 0.94 / 0.88; −0.08 | 0.83 / 0.95 / 0.95; −0.32 |

   - The pick rate only drops far with a narrow seal window or weak cups:
     with no seal beyond 6°, or a third of the FEM force, `t60` with
     "fewer than 2" falls to 0.47–0.76 at +6°: the strategy then stops at the
     first attempt with two sealed cups, even when they hold little. With
     "fewer than 3" (the rule chosen for
     `t60`), and on `t60d_v2`, 0.88–0.98 are still picked; the force falls to
     about a third.
   - Seal loss from lip slip matters below about 1 mm of slip (0.3 mm: 0.60
     picked at −6°).
   - The points the review doubted most work in the model with realistic
     imperfections: counting sealed cups from one flow meter or the manifold
     vacuum (with orifices, every sealed cup lowers the flow by 0.12 L/min and
     raises the vacuum by 2.4 kPa, whatever its size), a lock that is 10×
     softer, 0.1 s late and has a ±2° dead band, the time the cups need to
     evacuate through 0.15 mm orifices, ±0.02 mm orifice tolerance, two
     clogged orifices. All of them together cost 0.02 in pick rate (`t60`),
     and 0.05–0.07 with the lip-slip loss.
   - Larger orifices are worse: with 0.21 mm, 14 orifices of which 10–14 are
     open hold the manifold at only 22–33 kPa. Valves that open on contact
     are not better than orifices in this model.
   - Wrapping with cable friction in the holes (`capstan.py`, 128 development
     scenarios, k_t/k_b 1.4, paired against no friction): μ 0.08
     −0.30 ± 0.11 (mean 2.28 against 2.51 N, held 80 against 91), μ 0.18
     −0.78 ± 0.15 (1.76 N, held 64). In a free curl at 90 N the cable tension
     at the tip is 0.51 / 0.28 of the motor's and the curl 501° / 423° instead
     of 544°. The plates are not affected (the arm is nearly straight).
   - The tool's thickness taper does not change wrapping either
     (+0.04 ± 0.08, 256 scenarios).

## Recommended design (from the simulation)

| Item | Choice |
|---|---|
| Arm | two-cable SpiRob with the design tool's defaults: unit thickness 0.6 × base width, cone1 5°. cone2 = 0 (`t60`) is stronger in both modes; the default cone2 = 15° (`t60d`) is lighter and takes one row of cups. Tendon force about 90 N, so size the motor and cable for at least 100 N. Low-friction cable holes (for example PTFE-lined): a friction coefficient of 0.08 / 0.18 in the holes costs about a quarter / half of the wrapping force (result 8) |
| Joint torsion stiffness | k_t/k_b ≥ 30 (on `t60` the mean wrapping force is then 13 % below rigid; ≥ 100 behaves as rigid). By FEM (`fem/hinge_stiffness.py`, isotropic material) the design tool's own joint gives 17.7 on `t60` (16.0 on `t60d`, 3.3 on the thin arm), 1.7× short of 30; at 17.7 the mean wrapping force is 27 % below rigid. Splitting the layer into two strips near the side faces would raise the ratio further (thin-beam estimate 12 (c/ℓ)², c = strip distance from the arm axis, ℓ = free strip length); the FEM has not checked that |
| Cups, `t60` | 14 cups in two rows on units 1–7, the rows touching at the mid-plane; diameter 0.27 × base width on unit 1 (22.6 mm, about the length of the inner face), shrinking in proportion to unit size (exponent 1.01) to 13.0 mm on unit 7; protrusion 0.034 × diameter (0.44–0.77 mm) |
| Cups, `t60d` (`t60d_v2`) | 12 cups in one row on units 1–12: 22.6 mm on unit 1, shrinking in proportion to unit size to 8.2 mm on unit 12, so every cup is about as long as its face; protrusion 0.036 × diameter (0.29–0.81 mm) |
| Vacuum | one manifold, pump about 4 L/min free air, regulated to 60 kPa; a **0.15 mm orifice per cup** (one open cup then leaks 0.13 L/min; with 4 of 14 cups sealed the manifold holds 54 kPa); not larger (0.21 mm: 22–33 kPa). Press 0.3–0.6 s (the 22.6 mm cup reaches 90 % of 60 kPa after 0.46 s; with the gas dynamics, a 0.3 s press costs 3 % of the force) |
| Plate grasp | compliant wrist that locks when 2 cups seal; retries as in result 3 (`t60` while fewer than 3 cups have sealed, `t60d` fewer than 2); counter-tension on tendon 2 of 9 N (`t60`) or 6 N (`t60d`), set on the real arm so that the inner faces of units 1–8 lie on one line. Count the sealed cups from the pump-side flow (each sealed cup −0.12 L/min) or the manifold vacuum (+2.4 kPa); after a 50 ms filter, noise up to 0.1 L/min or 0.5 kPa cost no pick rate in the model, but the signal of a newly sealed cup takes about 0.6 s to settle. The lock may be 5 N·m/rad, 0.1 s late and have a ±2° dead band (result 8). While carrying a plate, keep accelerations along the plate normal below about 1 g (result 7) |

Layouts for the other arms: `std` (#40) on the thin arm, which also needs
cone1 = 0 (with the tool's cone1, unit 1 is 15.5 mm wide at the cup, less than
the 16.7 mm cup), and `wide_v2` (#51) on the wider arm.

Per-unit cup tables (diameter, position on the face, protrusion, flat-face
width): `python experiments/cup_table.py --layout t60` (or `t60d_v2`, `std`,
`wide_v2`). The layouts are stored in `layouts/recommended.json`; `t60d` there
is the earlier one-row layout (#51) of the cone2 = 15° arm.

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
| Arm gravity and counter-tension (96 development plates) | thin arm: sag drops pick-up to 0.78, 3 N restores 0.98, 6 N or more bends the arm away. `t60`: see result 3. `t60d`: 3 / 4.5 / 6 / 9 / 12 N give 0.80 / 0.96 / 0.99 / 0.89 / 0.49 picked. These values were tuned with layout #51; rechecked with the final layouts (40 N cap): `t60` 6 / 7.5 / 9 / 10.5 / 12 N give 0.97 / 0.99 / 0.99 / 0.86 / 0.68 picked (9 N has the highest mean, 17.6 N), `t60d_v2` 4.5 / 6 / 7.5 N give 0.99 each (6 N highest mean, 10.7 N) |
| Torsion stiffness sweep (`experiment_torsion.py --cap 40`, 256 scenarios, 0.05 ms) | k_t/k_b 1.4 / 3 / 10 / 30 / 100 against rigid, log pull-off: thin arm −0.75 / −0.53 / −0.37 / −0.17 / −0.09, `t60` −0.95 / −0.66 / −0.29 / −0.19 / −0.12 (SE 0.06–0.11), and −0.28 ± 0.08 at 17.7, the FEM ratio of the tool's joint (2026-12-24). 1–4 % of the runs still reach 40 N; counting them as 100 N changes these by at most −0.03. With the usual 10 N cap, `t60` rigid reached the cap in 29 % of the runs (67 % of the sideways pulls). At 1000 (`t60`, 70 scenarios) the simulation is not reliable: the arm drops objects that every other version holds |
| Joint stiffness (FEM, `fem/hinge_stiffness.py`, 5 units, P2 tetrahedra) | k_t/k_b thin arm 3.30, `t60` 17.70, `t60d` 16.04 (self-similar units, the same for the 2nd and 3rd joint); with the tool's straight thickness taper 4.27 → 4.94 (thin) and 18.1 → 18.4 (`t60`) from joint 2 to 3; ν 0.48 instead of 0.45: 3.20 and 17.1. Out-of-plane bending (about the other cross-section axis) is 4.3× (thin) and 32× (`t60`) the curling stiffness. About 90 % of the torsion compliance is in the ligament, 10–15 % in the units themselves (FEM with the notches filled). Mesh: 3.27 / 3.29 / 3.30 at 126k / 215k / 315k dofs; a straight bar reproduces beam theory to 0.3–1 % |
| Pull cap on plates (`final_test.py plates --max-force 40`, `uncap --to 100`; seed 2027) | aligned single try, mean pull-off with a 20 / 40 / 100 N cap: `t60` 15.2 / 17.6 / 19.0 N, `t60d_v2` – / 10.4 / 11.3 N, thin 4.7 / 5.1 / – N. Runs are deterministic: up to the old cap, press, lift and pull are identical |
| Layout search on `t60d` (`opt_flat.py --final --rows-max 2`, 48 trials) | best: a start point, #51 with cups proportional to unit size (p 1.0 instead of 1.53); +0.247 ± 0.022 against #51 on 192 development plates, mean pull-off 9.5 vs 7.6 N, picked 0.99 both. The GP's best (p 1.19) gave +0.15. Two rows do not fit on the 25 mm band (picked 0.22). Final test, paired against #51 on the same plates: +0.19 to +0.27 at every error with the "sealed < 2" rule |
| Timestep (`experiment_timestep.py`) | with torsion joints, wrapping at 0.2 ms is not converged (−0.17 to −0.33 in log pull-off against 0.025 ms); 0.05 ms is within ±0.04 on the thin arm and −0.017 ± 0.075 on `t60`. `t60` at k_t/k_b = 100 (48 scenarios, 40 N cap): +0.008 ± 0.191; no bias, but single runs scatter (12 of 48 differ by more than 0.5 in log), so only averages over many scenarios are meaningful there. Plates at 0.2 ms: −0.08 ± 0.07 (thin arm). Dynamic plate test at 0.2 ms against 0.05 ms (96 plates): the same share of plates stays on at every level, ±0.03 |
| Layout search on `t60` (`opt_flat.py --final --rows-max 2`, 48 trials) | 9 of the 10 best trials use two rows, all with the cup size at its upper bound (0.27 × base width, which on two rows is the face length). Trial 40 beat #51 in one row by +0.241 ± 0.104 on 192 development plates (2.3 SE; adopted by the rule "> 2 SE"): mean pull-off 11.2 vs 7.1 N, but single-try pick rate under a random ±6° error 0.92 vs 0.97 |
| Re-optimisation under the final conditions (`opt_flat.py --final`) | thin arm: #40 stays (best rival −0.040 ± 0.048); wider arm: #51 beats the earlier #41 by +0.264 ± 0.039 on 192 development plates |
| Dynamics (`experiment_dynamics.py`) | straight-arm modes (gravity off): first bending mode thin 3.24, `t60` 3.31, `t60d` 3.73 Hz; first torsion mode 41.6 / 37.0 / 46.6 Hz. Curl with the wrapping tendon force ramped in 20 ms: 90 % in 0.133 s, peak tip speed 7.7 / 7.8 / 8.5 m/s; release to 10 % of the curl in 0.36 s on all three |
| Active cup at low preload (FEM) | flat seal unaffected from 0.1 N to 1 N preload; seals up to 15°, fails at 20° (`fem/README.md`) |
| Units colliding at full curl (MuJoCo mesh collision with the parent–child filter off; units are convex, so this is exact) | adjacent units of `t60`, `t60d` and `t60tt` do not overlap at any joint angle up to the 30° limit, where their faces close flush; cone2 = 0 does not make them touch earlier. The cup lips (0.4–0.8 mm high) reach other units only when every joint is at 30°, which the arm does not reach at 90 N (joints 12.8–28.7° in a free curl) |
| Gas dynamics of the supply (`vacuum.VacuumDynamics`) | steady states identical to the line model (±0.01 kPa). A 22.6 mm cup reaches 50 / 90 / 95 % of 60 kPa after 0.20 / 0.46 / 0.52 s (the choked-flow estimate used before: 0.47 s to 100 %). The manifold step of one newly sealed cup reaches 90 % after 0.64 s (`experiments/predict_bench.py`) |
| Retry threshold on the development plates (rule fixed before the runs) | `t60`: "fewer than 3" 0.93 / 0.99 / 0.99, 14.3 N, 1.5–2.9 tries; "fewer than 2" 0.98 / 0.99 / 0.95, 12.2 N, 1.0–1.1 tries; tie in pick rate → "fewer than 3". `t60d_v2`: 0.73 / 0.99 / 0.99 against 0.95 / 0.99 / 0.99 → "fewer than 2" |
| Global search (thin arm; GP and CMA-ES, several seeds) | nothing beats layout #40 by more than 1 SE |
| Picked threshold 3 / 5 / 10 mm slip (final test) | thin, wider and `t60d`: pick rates change by ≤ 0.03. `t60` at ±6° with "fewer than 2": 0.83–0.88 / 0.91–0.98 / 0.97–0.98, so some plates slip 3–10 mm while lifted; with "fewer than 3": ≤ 0.01 |

## Main uncertainties (what must be measured)

The procedures are in `experiments/README.md`.

1. **Joint stiffness, damping and tendon force of the 0.6 arm.** The model
   takes the bending stiffness and damping of the thin arm from the upstream
   defaults (5 N·m/rad and 0.2 N·m·s/rad, uncalibrated) and triples both for
   the 0.6 arm. Wrapping pull-off scales with the tendon force at a fixed curl,
   so the stiffness sets both the motor size and the predicted wrapping force.
   The damping sets the curl speed and part of the dynamic result (A1, A2).
2. **Torsion stiffness of a printed joint (k_t/k_b).** The mean wrapping force
   depends on it by 3.5× on the 0.6 arm and 6× on the thin arm (rigid against
   1.4). On the 0.6 arm it is 13 % below rigid at 30 and 4 % at 100. Between 3
   and 30, every 10× in the ratio multiplies the predicted mean wrapping force
   by about 2.3 (thin arm 2.7), so an error of 2× in the measured ratio shifts
   the prediction by about 30 %. The FEM of the tool's joint predicts 17.7 on
   `t60` and 3.3 on the thin arm for an isotropic material; a printed joint may
   be softer in torsion (weak bonds between the printed layers), so the bench
   value is what counts.
3. **One active cup:** pull-off against diameter (up to 22.6 mm), tilt
   (0–30°), preload and vacuum level, on the plate materials of interest. The
   FEM gives the shape; the passive FEM was 3× too strong against the one
   measured cup. The seal window and the force are what the plate result
   depends on most (result 8). The FEM's 15° seal depends on how a
   micron-scale gap at the rim is treated (`fem/README.md`); rough surfaces may
   seal over a much smaller window.
4. **The orifices and the manifold:** leak of an open cup through the real
   restrictor, the step per sealed cup in flow and manifold vacuum, and the
   noise of that signal (the seal count of the wrist lock and the retries
   depends on it).
5. **The real units:** width and flatness of the inner faces (the cone1 taper
   makes the distal units wider than in the main model; `t60tt` shows no
   effect), and the closure of printed units at full curl (in the model they
   close flush at 30°, without earlier contact).
6. **Leakage** on rough or porous surfaces (lip leaks of 0–5 % of an open
   orifice were tested; porous materials not).
7. **Cable friction in the guide holes.** Left out of the main results; a
   friction coefficient of 0.08 / 0.18 costs about a quarter / half of the mean
   wrapping force (result 8). The capstan model (`capstan.py`) counts the joint
   angle as the wrap angle at each joint; near closed joints the hole openings are offset by up to 2 mm,
   which may pinch the cable and add friction that is not modelled.
8. **The one-point cup model.** Each cup is one contact point with an
   adhesion force. It has no moment capacity of its own and does not peel
   progressively; the lip-slip rule of result 8 stands in for peeling under
   shear. The separable force model F0(d)·g(θ)·g(d/R) does not enter the plate
   results (flat plates, g(d/R) = 1); wrapping uses it, but cups do not change
   wrapping.
9. **Arm mass.** The units are modelled solid at 1000 kg/m³. A printed arm
   at 20–30 % infill is about half as heavy, so it sags less (the
   counter-tension must be set on the real arm) and has less inertia in the
   dynamic test.
10. **Dynamics.** The dynamic test (result 7) moves the arm base with given
   accelerations; it does not model a real carrier robot, air drag or the
   vacuum tubes. Its results depend on the uncalibrated bending stiffness and
   damping (item 1). Plate swing on the cups and cup fatigue are not modelled.

## Code

| File | Purpose |
|---|---|
| `build_robot.py` | SpiRob MuJoCo model from OpenSpiRobs code, headless; thickness, joint stiffness, tendon gear and the tool's cone cuts (`--cone1-deg`, `--cone2-deg`, applied analytically); `--tool-taper 1` for the tool's straight thickness taper |
| `suckers.py` | cup layouts (`SuckerLayout`): size, scaling, rows, position, protrusion, units, compliant neck; cups are fitted to the flat part of each inner face |
| `calibration.py` | single-cup force model F(d, angle, curvature) from CSV; `calibration/` holds the fitted models |
| `vacuum.py` | shared vacuum line: pump curve, per-cup orifices, leak of unsealed cups; `VacuumDynamics`: cup and manifold pressures over time, flow meter, orifice tolerance, clogging, lip leaks, self-sealing valves |
| `capstan.py` | cable friction in the guide holes (capstan equation at every hole, stick–slip state); `TestConfig.capstan_mu` |
| `pulloff_test.py` | wrapping: wrap, release, settle, force ramp |
| `flat_grasp.py` | plates: table press, lift, pull; wrist, lock, rim check, vacuum line, arm gravity; optional gas dynamics, seal count from a sensor, imperfect lock, lip-slip seal loss, clogged orifices (`FlatConfig`) |
| `objects.py`, `scene_objects.py`, `scenarios.py` | EGAD/YCB meshes, object specs, random scenarios (train/test object pools) |
| `optimize.py`, `opt_flat.py` | layout optimisation (Optuna GP / CMA-ES) for wrapping and plates; `opt_flat.py --final` uses the final conditions, `--rows-max 2` adds two-row layouts |
| `final_test.py` | final test of the recommended designs (this README's main results); `--max-force` sets the pull cap, `uncap` reruns the capped plates with a higher one, `wrap_cached --chunk --budget` runs wrapping in resumable chunks |
| `blind_test.py` | blind repeat of the final plate test of `t60` and `t60d_v2` on new plates (seed 2028), pre-registered in `docs/blind_test.md`, resumable |
| `experiment_torsion.py`, `experiment_timestep.py` | torsion requirement (thin arm and `t60`, resumable in chunks); timestep convergence |
| `experiment_dynamics.py` | modes, curl and release, plate held during base acceleration pulses |
| `experiment_review.py` | robustness checks of the 2026-12-18 review (result 8), resumable |
| `experiment_*.py` (others) | the development experiments (see `docs/history.md`) |
| `layouts/recommended.json` | the recommended layouts: `t60`, `t60d_v2`, `std` (#40), `wide_v2` (#51); `t60d` (#51 on the cone2 = 15° arm) and `wide` (#41) are earlier ones |
| `experiments/` | experiment protocol (stage 0: a one-day bench with 3 units and 4 cups), CSV templates, `fit_joint_stiffness.py`, `fit_active_cup.py`, `fit_cable_friction.py`, `predict_bench.py` (model predictions for the bench), `cup_table.py` |
| `fem/` | axisymmetric and 3D single-cup FEM (passive and active); `hinge_stiffness.py`: torsion and bending stiffness of one joint; `fem/README.md` |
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
# torsion sweep and timestep
python experiment_torsion.py --arm std --ratios 1.4                      # cached per ratio
python experiment_torsion.py --arm std --ratios 3 10
python experiment_torsion.py --arm std --ratios 30 100
python experiment_torsion.py --arm t60 --ratios 1.4                      # one ratio is ~23 min on 8 cores;
python experiment_torsion.py --arm t60 --ratios 3                        # chunks are saved, so an interrupted
python experiment_torsion.py --arm t60 --ratios 10                       # call resumes
python experiment_torsion.py --arm t60 --ratios 30
python experiment_torsion.py --arm t60 --ratios 100
python experiment_torsion.py --arm std --cap 40 --chunk 16 --budget 1150 # rerun the runs at the 10 N cap with 40 N;
python experiment_torsion.py --arm t60 --cap 40 --chunk 16 --budget 1150 # repeat each until the table prints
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
python final_test.py plates --arm t60 --errors 0 --baseline              # 20 N cap; likewise --errors -6, --errors 6
python final_test.py plates --arm t60d --errors 0 --baseline             # likewise --errors -6, --errors 6
python final_test.py plates --arm t60 --errors 0 --baseline --max-force 40
python final_test.py plates --arm t60 --errors -6 6 --max-force 40
python final_test.py uncap --arm t60 --max-force 40 --to 100
python final_test.py plates --arm std --errors 0 --baseline --max-force 40
python final_test.py plates --arm wide_v2 --errors 0 --baseline --max-force 40
# t60d layout search (start points and commands in docs/history.md), then its final test
python final_test.py plates --arm t60d_v2 --errors 0 --baseline --max-force 40
python final_test.py plates --arm t60d_v2 --errors -6 6 --max-force 40
python final_test.py uncap --arm t60d_v2 --max-force 40 --to 100
# dynamics
python experiment_dynamics.py modes
python experiment_dynamics.py step --dt 5e-5
python experiment_dynamics.py shake --arm t60                            # also --arm t60d, --arm thin
# wrapping, final test at 0.05 ms, one case per call
python final_test.py wrap_cached --cases std_nocups                      # also std_cups, wide_nocups, wide_v2_cups,
                                                                         # t60_nocups, t60_cups, t60_passive,
                                                                         # t60d_nocups, t60d_cups, t60k5_nocups
python final_test.py wrap_cached --cases t60d_v2_cups --chunk 64 --budget 1150   # resumable; call again until done
python final_test.py report
python experiments/cup_table.py --layout t60
# review checks (2026-12-18); each call stops before its time budget, repeat until it has run every variant
python build_robot.py --out build/robot_t60tt --thickness-ratio 0.6 --cone1-deg 5 --cone2-deg 0 --joint-stiffness 15 --joint-damping 0.6 --tendon-gear 150 --tool-taper 1
python -c "from experiment_checks import add_torsion as t; t('build/robot_t60tt', 'build/robot_t60tt_tors')"
python experiment_review.py plates --arm t60 --budget 1200 --variants base ang15 ang10 ang6 force_third slip2 slip1 slip03 \
    dyn press03 press03_27g valve press03_valve tol dead2 flow flow_noisy pressure lock capstan018 dt005 stack_noslip stack \
    ang6_r3 force_third_r3 stack_r3
python experiment_review.py plates --arm t60d_v2 --budget 1200 --variants base ang10 ang6 force_third slip1 stack
python experiment_review.py plates --arm t60tt --variants base
python experiment_review.py wrap --cases taper capstan008 capstan018 --budget 1200   # needs the torsion cache (--cap 40)
python experiment_review.py report
python experiments/predict_bench.py
# blind repeat of the final plate test (pre-registered, docs/blind_test.md); repeat each run until it prints "done"
python blind_test.py run --arm t60 --budget 1200
python blind_test.py run --arm t60d_v2 --budget 1200
python blind_test.py report
```

The final test reads all layouts from `layouts/recommended.json`. The
optimisation studies that produced them are not in the repository (they are in
`build/`, which is not tracked); how they were run is in `docs/history.md`.
The simulation results in `build/` are not tracked either, so checking a
number means rerunning its command. The commands above were checked from a
fresh clone on 2026-12-18: the arm models are rebuilt byte for byte, and
plate and wrapping runs give results identical to the saved ones.
FEM: separate environment, `pip install -r fem/requirements.txt`, then
`python fem/run_cases.py lowpre` (repeat until all cases are finished).
Joint stiffness: `python fem/hinge_stiffness.py --check-bar`, then
`python fem/hinge_stiffness.py --case std t60 t60d` (about 70 s per case; gmsh
needs libGLU, on a headless machine use the gmsh "nox" SDK, see the script).

Tested with Python 3.11, MuJoCo 4.1.0, Optuna 5.1.0.
