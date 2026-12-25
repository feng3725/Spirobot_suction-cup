# Single passive suction cup: axisymmetric FEM

`suction_cup_axisym.py` simulates one passive suction cup on a rigid, flat
substrate, with the cup axis normal to the substrate. The cup is pressed down
(air is expelled), sealed, and then pulled up under displacement control
until the seal is lost. The output is the peak pull-off force F0(d).

The flat, aligned case and an aligned cup on top of a rigid convex sphere
(`--sphere-radius`, see "Curved substrate (sphere on axis)") are covered.
Tilt, cylinders and concave surfaces need a 3D contact model, which is not
built (see "Extending to tilt and curvature").

## Install and run

No commercial solver is needed. The model is custom code using JAX (for the
exact tangent by automatic differentiation) and SciPy (sparse solves).

```bash
python -m venv /projects/sandbox/.venv-fem && . /projects/sandbox/.venv-fem/bin/activate
pip install "jax[cpu]==0.10.2" scipy==1.17.1 numpy
cd spirob-suckers/fem
python suction_cup_axisym.py --d 8                    # one case, about 4 min
python suction_cup_axisym.py --d 2 4 6 8 12 16 --jobs 6 \
    --csv fem_flat_diameter_sweep.csv --traces results/traces --summary results/sweep_summary.json
```

Main options: `--d` (rim diameter, mm), `--td` (wall thickness / d),
`--mu` (shear modulus, MPa), `--nu`, `--cone` (wall angle to the substrate,
degrees), `--preload-factor` (preload as a fraction of p_amb·πd²/4),
`--mu-f` (rim friction coefficient, 0 = frictionless, `inf` = no slip),
`--vd-frac` (dead air volume / cavity volume), `--ns`/`--nt` (mesh).

## Model

- **Geometry:** a conical elastomer shell. Rim outer diameter d, wall thickness t = 0.1 d, wall at 30° to the substrate, flat-cut rim. A rigid stalk is bonded to the top out to 0.15 d and is moved vertically.
- **Material:** compressible neo-Hookean, μ = 0.2 MPa (a Dragon Skin 10 class silicone), ν = 0.45.
- **Elements:** axisymmetric 6-node triangles, total Lagrangian formulation, full Newton iteration.
- **Contact:** rigid plane with penalty contact. Radial Coulomb friction μ_f = 0.5 at the rim, with stick/slip.
- **Air:** the cavity is open during preload and sealed at maximum preload. During the pull its pressure follows an isothermal ideal gas: p = p_amb (V0 + Vd)/(V + Vd), with a dead volume Vd = 1 % of the undeformed cavity. The cavity extends out to the outermost contact node, which is the seal.
- **Detachment:** the run ends when no inner-surface or rim node is in contact (`seal_lost`), when the Newton iteration fails (`no_convergence`), or when the maximum displacement is reached (`max_displacement`).

**Not modelled:** leakage through surface roughness or along the rim, cup
viscoelasticity, the time to failure under a constant load, and surface
adhesion other than suction.

## Results: diameter sweep (baseline parameters)

| d (mm) | F0 (N) | F0 / (p_amb·πd²/4) | Seal radius at peak / rim radius | Cavity pressure at peak |
|---|---|---|---|---|
| 2 | 0.111 | 0.350 | 0.59 | 1.0 kPa |
| 4 | 0.445 | 0.350 | 0.59 | 1.0 kPa |
| 6 | 1.002 | 0.350 | 0.59 | 1.0 kPa |
| 8 | 1.782 | 0.350 | 0.59 | 1.0 kPa |
| 12 | 4.009 | 0.350 | 0.59 | 1.0 kPa |
| 16 | 7.126 | 0.350 | 0.59 | 1.0 kPa |

Fit: F0 = 0.0278 · d^2.000 N (R² = 1.000 on a log scale). One case takes
about 4–7 min at the default mesh (6050 degrees of freedom).

## Checks

- **Force balance.** At every peak, (p_amb − p_cav) · π r_seal² reproduces F0 to within 0.1 %. The force is therefore the suction acting on the sealed area, with nothing hidden in contact or friction forces.
- **Physical bound.** F0 is 35 % of the bound p_amb·πd²/4. The cavity reaches near-vacuum (1 kPa), and the seal shrinks to 59 % of the rim radius before it opens. That is plausible for a perfectly sealing cup.
- **Exact d² scaling is built in.** With fixed material, fixed shape ratios and fixed ambient pressure, this problem has no length scale, so the solution is self-similar and F0 ∝ d² must hold exactly (d = 16 mm vs 8 mm: ratio 4.000). **The sweep checks the code; it gives no independent information about the size exponent.** A real exponent different from 2 would come from things not modelled here, such as leakage, roughness relative to cup size, or wall thickness not scaling with d.
- **Mesh convergence (d = 8 mm).** 60×12 elements give 1.782 N, 90×18 give 1.725 N (−3.2 %). The default mesh overestimates F0 by about 3 %.

## Sensitivity (d = 8 mm, one parameter changed at a time)

| Change | F0 (N) | vs baseline | Status |
|---|---|---|---|
| baseline | 1.782 | — | seal_lost |
| μ 0.1 MPa | 1.480 | −17 % | seal_lost |
| μ 0.4 MPa | 2.172 | +22 % | seal_lost |
| ν 0.48 | 1.848 | +4 % | seal_lost |
| t/d 0.05 | 1.448 | −19 % | seal_lost |
| t/d 0.15 | ≥ 1.931 | ≥ +8 % | max_displacement |
| cone 20° | ≥ 1.368 | — | max_displacement |
| cone 45° | 2.029 | +14 % | seal_lost |
| μ_f 0 (frictionless) | ≥ 1.404 | — | no_convergence |
| μ_f 1.0 | 1.900 | +7 % | seal_lost |
| μ_f ∞ (no slip) | ≥ 3.748 | — | max_displacement |
| preload factor 0.05 | 1.766 | −1 % | seal_lost |
| preload factor 0.5 | 1.781 | 0 % | seal_lost |
| dead volume 0.1 % | 1.811 | +2 % | seal_lost |
| dead volume 10 % | 1.781 | 0 % | seal_lost |

A "≥" value is the force at which the run stopped before the seal opened, so
the true peak is at least that. The cases marked `max_displacement` need a
longer pull to find their peak.

**What matters:** rim friction is the largest factor. Going from frictionless
to no slip at least doubles F0, because friction stops the rim from sliding
inwards and keeps the sealed area large. Modulus, wall thickness and cone angle
change F0 by 15–25 %. Preload and dead air volume barely matter in this
leak-free model.

## Comparison with the experiment (Iwasaki et al. 2020)

- The literature value is 0.9 N for a 10 mm Ecoflex 00-30 cup in air (see `../calibration/literature/README.md`).
- The FEM baseline at d = 10 mm gives 2.78 N, which is 3.1× higher.
- With an Ecoflex 00-30 stiffness (μ ≈ 0.023 MPa), the FEM gives 0.81 N at the point where the solver stopped converging (`no_convergence`). The true peak is therefore probably somewhat above 0.81 N, close to the measured 0.9 N.
- This agreement is encouraging but not a validation. The cup shape in the FEM is not Iwasaki's cup, and the soft-material run did not end with a clean seal loss.
- The same soft material with t/d = 0.2 did not converge during the pull.

## Curved substrate (sphere on axis)

`--sphere-radius R` (mm, default `inf` = the flat plane above, whose code path
is unchanged) puts the cup on top of a rigid convex sphere, centred on the cup
axis at (r, z) = (0, −R), with its top at z = 0.

```bash
python suction_cup_axisym.py --case 8,inf --case 8,40 --case 8,20 --case 4,10 --jobs 4 \
    --traces results/sphere/traces --summary results/sphere/batchN_summary.json
python _work/compile_sphere_sweep.py     # -> fem_sphere_curvature_sweep.csv, results/sphere/sphere_sweep_summary.json
```

`--case D,R` (repeatable) runs explicit (diameter, radius) pairs. Without it, all
combinations of `--d` and `--sphere-radius` are run. `--max-pull-factor` sets
the maximum pull (default 4 × inner cup height). No run reached it.

**What changes on the sphere.**
- **Contact:** penalty on the signed gap g = |x − c| − R, with the force along the sphere normal (x − c)/|x − c|.
- **Friction:** the same regularised Coulomb law, applied along the meridional tangent of the sphere. The slip coordinate is the arc length s = R·atan2(r, z + R), which reduces to s = r on the plane. The tangent stiffness is exact, including curvature terms.
- **Cavity:** bounded by the inner cup surface and the spherical cap out to the seal node (r_k, z_k), with V = V_curve + π r_k² (z_k + h) − π h² (3R − h)/3, where h = R − √(R² − r_k²). The cap bulges into the cavity, so its volume is subtracted.
- **Start position:** the stress-free cup is first shifted rigidly down until it touches the sphere. This only saves load steps.
- **Unchanged:** gas law, preload procedure, detachment criteria and all defaults (d = 8, t/d = 0.1, cone 30°, μ = 0.2 MPa, ν = 0.45, μ_f = 0.5, preload factor 0.2, Vd 1 %).

**Code checks** (`_work/test_sphere_impl.py`):
- **Flat path:** with R = inf, the gradient, tangent and energy are bit-identical to the original script (kept as `_work/suction_cup_axisym_flat_orig.py`).
- **Derivatives on the sphere:** the gradient and tangent agree with finite differences to within 4e-10 (frozen anchors) and 4e-9 (stick/slip mix).
- **Cavity volume:** agrees with direct numerical integration to within 3e-11 for R = 8, 20 and 10⁴ mm.

### Results (d = 8 mm, baseline parameters)

| d/R | R (mm) | F (N) | F / F_flat | Status | Seal radius at peak / rim radius | Cavity pressure at peak | Peak state frozen? | Max F over Coulomb-admissible steps (N) |
|---|---|---|---|---|---|---|---|---|
| 0 (flat) | ∞ | 1.7816 | 1.000 | seal_lost | 0.594 | 1.00 kPa | yes | 1.670 |
| 0.0008 | 10000 | 1.7817 | 1.000 | seal_lost | 0.595 | 1.00 kPa | yes | 1.670 |
| 0.2 | 40 | 1.7837 | 1.001 | seal_lost | 0.590 | 0.89 kPa | yes | 1.657 |
| 0.3 | 26.67 | 1.7628 | 0.989 | seal_lost | 0.584 | 0.88 kPa | yes | 1.639 |
| 0.4 | 20 | 1.7369 | 0.975 | seal_lost | 0.577 | 0.89 kPa | yes | 1.632 |
| 0.5 | 16 | 1.8365 | 1.031 | seal_lost | 0.590 | 0.92 kPa | yes | 1.624 |
| 0.55 | 14.55 | 1.0322 | 0.579 | seal_lost | 0.583 | 2.93 kPa | no | 1.032 |
| 0.6 | 13.33 | 1.0330 | 0.580 | seal_lost | 0.580 | 2.94 kPa | no | 1.033 |
| 0.8 | 10 | 1.0360 | 0.582 | seal_lost | 0.569 | 2.95 kPa | no | 1.036 |
| 1.0 | 8 | 1.0384 | 0.583 | seal_lost | 0.558 | 2.94 kPa | no | 1.038 |
| 1.2 | 6.67 | 1.0405 | 0.584 | seal_lost | 0.548 | 2.84 kPa | no | 1.041 |
| 1.6 | 5 | 1.0401 | 0.584 | seal_lost | 0.532 | 2.77 kPa | no | 1.040 |
| 2.0 | 4 | 1.0320 | 0.579 | seal_lost | 0.506 | 2.66 kPa | no | 1.032 |
| 0.4 (d = 4) | 10 | 0.4342 | 0.975 | seal_lost | 0.577 | 0.89 kPa | yes | 0.408 |

F_flat = 1.7816 N, scaled with d² for the d = 4 row. Every run ends with
`seal_lost`, so none of the values is a lower bound. Full data:
`results/sphere/sphere_sweep_summary.json`. Traces:
`results/sphere/traces/trace_d{d}_R{R}_muf0.5.csv`, which include the suction
force, the substrate force, a fallback flag and the friction excess per step.

**What the curve shows.** It is a step, not a smooth derating.
- **First force maximum:** every pull, flat or curved, passes through one at F ≈ 1.02–1.04 N (δ ≈ 0.36–0.44 mm). At that point the vacuum has pulled the cup wall onto the substrate over a wide band (42–44 contact nodes), and the substrate carries 0.24–0.84 N of the suction load (more on flatter substrates).
- **The dip after it:** as the pull continues, the band peels off and the force dips to about 0.97 N.
- **d/R ≤ 0.5:** the outer rim touches down again, and the force climbs to a second, higher peak of 1.74–1.84 N.
- **d/R ≥ 0.55:** the seal is lost during the dip, because the sphere curves away from the rim and the rim cannot touch down again. F stays at the first maximum, 0.58 × F_flat, and is almost independent of R from d/R = 0.55 to 2.
- **The step lies between d/R = 0.5 and 0.55.** Because it is a snap-through branch selection, its exact position is probably sensitive to the mesh, the load step and the friction model. Treat it as "about 0.5", not as a sharp number.
- **Values below the step** (0.97–1.03 at d/R = 0.2–0.5) scatter by a few percent with no clear trend. They come from the second-peak branch, which is affected by the fallback issue described below.

### Checks

- **Regression with R = inf.** F = 1.781569 N, identical to `results/sweep_summary.json` (1.7815690669 N, 0.0000 % difference, same Newton iteration count). With R = 10⁴ mm, F = 1.781709 N (+0.008 %).
- **Dimensional scaling.** F(d = 8, R = 20) / F(d = 4, R = 10) = 4.000000, with the same Newton iteration counts (396/3276).
- **Force balance.** The projected sealed area on a sphere is π r_seal², where r_seal is the radial coordinate of the seal node. Lifting all cup nodes by dz changes the cavity volume by π r_k² dz. This holds because the cap term depends on r_k only and V_curve is translation-invariant. The full balance F = (p_amb − p_cav)·π r_seal² − F_sub,z, where F_sub,z is the vertical substrate force on the cup (normal plus friction), closes to within 5e-8 N in every case.
- **Suction term alone, flat and R = 10⁴:** (p_amb − p_cav)·π r_seal² matches F to within 0.04 %, as before.
- **Suction term alone, sphere with d/R ≤ 0.5:** it is 1.5–4.2 % below F, because friction at the rim pulls the cup down by 0.03–0.08 N.
- **Suction term alone, sphere with d/R ≥ 0.55:** it is 23–63 % above F (1.27–1.68 N against 1.03–1.04 N). At these peaks the sphere carries 0.24–0.65 N through the wall-contact band inside the seal. On a curved substrate, F = Δp·π r_seal² therefore does not hold. The suction load is shared between the stalk and the wall resting on the ball.
- **Runtime.** Each case takes 150–660 s wall time at the default mesh (6050 degrees of freedom), with 7–8 cases running in parallel on 8 cores that were shared with another job. The second-peak cases are the slow ones. The three batches took 15.3, 11.0 and 9.2 min. Batch 1 was rerun in batches 2 and 3 with extra diagnostics and gave identical forces.

### Problems and limitations

- **Pre-existing solver issue: the peaks above 1.7 N, including the flat F0 = 1.7816 N, are frozen-friction fallback states.**
  - In the last 21–27 load steps of these pulls (from δ ≈ 2.6–2.8 mm on), the Coulomb Newton iteration fails. The step is then accepted at the equilibrium with frozen tangential springs, which the solver uses only as a fallback.
  - At the peak, those springs carry 0.47–0.53 N more tangential force than the Coulomb limit μ_f·f_n allows (0.12 N at d = 4). This holds the rim out and keeps the sealed area large.
  - Over the Coulomb-admissible steps only, the maximum is 1.62–1.67 N (0.91–0.94 × F_flat). On the d/R ≥ 0.55 branch no fallback occurs, so those values are clean.
  - The flat baseline behaves the same way. It went unnoticed before, because on a plane the friction has no vertical component and the force balance still closed.
  - The ratios on the second-peak branch (d/R ≤ 0.5) therefore compare like with like, but their absolute values are uncertain by about 6–12 %.
- **Lumped cavity.** The cavity is one gas volume out to the outermost contact node. Around the dip the contact is sometimes split into 2 bands (up to 5 for the flat case), which would trap an annular pocket of air. The model merges that pocket into the main cavity.
- **Convex sphere on the axis only.** A cylinder, a tilted cup or a concave surface is not axisymmetric and needs a 3D model.
- **Not modelled:** leakage (the seal is perfect), substrate compliance, roughness and viscoelasticity.
- **Mesh:** only the default 60×12 mesh was run. The flat mesh study suggests F is about 3 % too high. The position of the step was not checked for mesh sensitivity.

### Calibration fit

`python calibration.py fit fem/fem_sphere_curvature_sweep.csv --out fem/results/sphere/curv_fit.json`
(run from `spirob-suckers` with `/projects/sandbox/.venv`) gives F0 = 0.02784·d² N,
assumed d² because there is only one flat diameter. It gives this curvature factor:

| d/R | 0 | 0.0008 | 0.2 | 0.3 | 0.4 | 0.5 | 0.55 | 0.6 | 0.8 | 1.0 | 1.2 | 1.6 | 2.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g_curv | 1.00 | 1.00 | 1.00 | 0.99 | 0.97 | 0.97 | 0.58 | 0.58 | 0.58 | 0.58 | 0.58 | 0.58 | 0.58 |

`calibration.py` forces the table to be non-increasing. The raw ratio 1.031 at
d/R = 0.5 is therefore clipped to 0.97, and 0.584 at d/R = 1.2 is clipped to 0.579.

## Extending to tilt and curvature

- **Tilt or a cylindrical surface breaks the axial symmetry.** A 3D model would be needed: shell or solid elements, 3D frictional contact, and the cavity volume as an integral over a non-planar seal. With the current approach that is about 30–100× more degrees of freedom, and many hours per case on 8 cores.
- **Not practical in this sandbox.** Commands are limited to 25 minutes each, and background processes do not survive.
- **The sphere-on-axis case stays axisymmetric** and is now built (see "Curved substrate (sphere on axis)").
- **For tilt, use the experiment.** It is cheaper and more reliable (`../calibration/EXPERIMENT_tilt.md`).

## Files

- `suction_cup_axisym.py`: the model.
- `fem_flat_diameter_sweep.csv`: the diameter sweep, in calibration CSV format.
- `results/sweep_summary.json`, `results/traces/`: per-case summary and force-displacement traces.
- `results/sensitivity/`: sensitivity runs.
- `results/check/`: the mesh check and the 10 mm comparison runs.
- `results/calibration_fit_check.json`: `calibration.py` fit of the sweep.
- `fem_sphere_curvature_sweep.csv`: the sphere sweep (with the flat d = 8 row), in calibration CSV format.
- `results/sphere/`: sphere summaries (`sphere_sweep_summary.json`, `batch*_summary.json`, `batch*.log`), traces, and `curv_fit.json` (calibration fit).
- `_work/`: scratch logs of mesh and friction convergence tests; `test_sphere_impl.py` (sphere unit checks), `compile_sphere_sweep.py` (builds the sphere CSV and summary), `suction_cup_axisym_flat_orig.py` (pre-sphere script, for the regression check).

## 3D model: tilted substrate

`suction_cup_3d.py` is a 3D half model of the same cup on a rigid plane tilted
by θ. The cup axis and the stalk stay vertical and the stalk moves along the
cup axis, as in the planned wedge experiment. It supersedes the "not
practical" estimate in "Extending to tilt and curvature" for the tilt case:
one case takes 15–55 min on 2 cores, and it runs in resumable chunks.

### Formulation

Everything not listed here is the same as the axisymmetric model (same
parameters, preload rule, penalty factor, gas law and step control).

- **Mesh.** The meridional (s, τ) grid of the axisymmetric model is swept over 0 ≤ φ ≤ π. Elements are 27-node hexahedra with a 3×3×3 Gauss rule. The row at the axis is collapsed into degenerate hexes that share the axis nodes. The model is a half model: u_y = 0 on the mirror plane y = 0, which contains the axis and the tilt direction. Reported forces are for the full cup (2 × half model).
- **Plane.** The plane is tilted about the y axis and touches the undeformed rim at the single point (r_o, 0, 0). Its normal is n = (−sin θ, 0, cos θ). On the far side (−x) the rim starts 2 r_o sin θ above the plane: 2.1 mm at 15° and 4.0 mm at 30°.
- **Contact.** Node-to-plane penalty, with reference tributary areas from the 9-node faces. Coulomb friction μ_f = 0.5 acts in the 2D tangent plane: tangential penalty spring to an anchor, radial return map (stick/slip), and the non-symmetric tangent. The contact surface is the inner surface plus the flat rim face.
- **Seal ring.** The gap of the interpolated (9-node) contact surface is sampled on a grid 4× finer than the element faces. The cavity counts as sealed when one connected contact patch (8-neighbour) closes a ring around the axis. The ring test uses every meridian column from φ = 0 to π; the mirror image closes the other half. A gap below the seal tolerance counts as contact. The default tolerance is p_amb/k = 0.41 µm at d = 8 mm, which is the penalty penetration at ambient pressure and therefore the resolution of the contact model itself. `--seal-tol` overrides it (0 = strict).
- **Cavity.** The cavity is open during the preload. It is sealed at maximum preload if the ring is closed there; otherwise the case ends as `no_seal` with pull-off 0. Per face column, the cavity extends from the axis to the outermost face row touched by the ring patch. It is closed by a ruled "skirt" from that edge straight down to the plane. Its volume comes from the divergence theorem, with the origin on both the plane and the mirror plane, so that those two patches contribute nothing: V = ⅓[Σ_faces ∫(x−p0)·(x_ξ×x_η) + Σ_edges ∫ h (x−p0)·(x_ξ×n)], h = n·(x−p0). The gas law and the conservative follower-load energy are the same as in the axisymmetric code. The dense rank-one part of the gas Hessian is handled with Sherman–Morrison.
- **Seal loss.** The run ends (`seal_lost`) as soon as no connected contact patch closes the ring. The pull-off force is the peak tensile stalk force during the sealed pull, and 0 if the stalk force never became tensile.
- **Solver.** Newton with the exact tangent: JAX for the pointwise stress and tangent, then element assembly by einsum. The linear solver is PARDISO (`pypardiso`, installed into `.venv-fem`), with a SuperLU fallback. A linear-extrapolation predictor is used from the previous step.
- **Checks** (`--selftest`). The undeformed half-cavity volume is within 0.005 % of the analytic cone (4.1788 vs 4.1790 mm³). A partial seal mask agrees to 0.005 % with the analytic value. The volume is unchanged when p0 moves along the plane, for a staircase mask and random displacements, at θ = 0° and 20°. The volume gradient matches finite differences. At every reported peak, the contact z force plus the gas z force equals the stalk force (0°: −0.0014 + 1.8512 = 1.8498 N; 15°: −0.661 + 1.546 = 0.885 N).

### Mesh and dofs

The production mesh is `--ns 16 --nt 6 --nph 8`: 16 elements along the wall, 6 through the thickness and 8 around the half circumference. That is 768 hexes, 21 255 dofs (20 163 free), and about 1.1 s per Newton iteration on 2 threads. The axisymmetric mesh study below shows that the result is controlled by the number of elements through the thickness, not along the wall.

| axisym mesh (ns × nt) | 20×2 | 24×3 | 20×4 | 16×6 | 20×6 | 24×6 | 20×8 | 60×12 | 90×18 |
|---|---|---|---|---|---|---|---|---|---|
| F0 (N) | ≥2.338 | 2.205 | 2.022 | 1.932 | 1.935 | 1.938 | 1.877 | 1.782 | 1.725 |

These runs are in `results/tilt3d/axisym_coarse/`. The 20×2 run ended at `max_displacement`.

### Validation at θ = 0

| model | mesh | dofs | F (N) | vs axisym, same meridional mesh | vs axisym 60×12 (1.782) | vs axisym 90×18 (1.725) |
|---|---|---|---|---|---|---|
| 3D | 20×4×8 | 18 387 | 2.051 | +1.4 % (2.022) | +15 % | +19 % |
| 3D (production) | 16×6×8 | 21 255 | 1.850 | −4.3 % (1.932) | +3.8 % | +7.3 % |

At the same meridional mesh, the 3D model reproduces the axisymmetric one within 1.4–4.3 %. The −4.3 % comes from the timing of the final snap: the 3D seal opens at r_seal = 2.43 mm, the axisymmetric one at 2.48 mm, and (2.43/2.48)² = 0.96. The production mesh is +4 % / +7 % above the two fine axisymmetric meshes. The 20×4×8 run used an earlier node-only ring test, which is equivalent at 0°.

### Results (d = 8 mm, production mesh, default seal tolerance)

| θ | preload (N) | pull-off F (N) | F / F(0°) | ring closed at preload? | full rim in contact? | status | runtime / chunks |
|---|---|---|---|---|---|---|---|
| 0° | 1.048 | 1.850 | 1.00 | yes | yes | finished, seal_lost | 2558 s / 2 |
| 15° | 1.028 | 0.885 | 0.48 | yes | yes | finished, seal_lost | 864 s / 1 |
| 30° | 1.050 | 0 (cannot seal) | 0 | no: 2 of 17 meridian columns have no contact at all | no | finished, no_seal | 1184 s / 1 |
| 30°, 3× preload | 3.094 | 0 | 0 | yes, but around the apex only (seal radius 0.4–2.0 mm) | no | finished, seal_lost | 3301 s / 3 |

The 0°, 15° and 30° baseline-preload rows are in `fem_tilt3d_sweep.csv` (calibration format).

- **15°.** The cup seals with the whole rim in contact. During the pull, the near (high) side stays pressed, and at the peak the contact still pushes with 0.66 N. The seal opens first at the far-side rim corner, at d = −0.29 mm, still below the starting height. At the peak, p_cav = 12.6 kPa and the seal radius is 1.68–2.85 mm. The stalk also carries a lateral force of −0.19 N.
- **30° at the baseline preload.** The near-side wall folds, and the inner surface near the apex touches the plane. On the far side only the rim inner corner reaches it. The two contact patches are not connected, so air can escape between them.
- **30° closing preload.** The first closed ring appears between 2.04 and 2.15 N of preload, which is about 2× the baseline. It is a ring of inner-surface contact around the apex, not at the rim. Up to 3.09 N the rim never comes into full contact.
- **30° at 3× preload.** The ring closes, but the cavity is tiny (V0 = 0.014 mm³). The ring opens about 0.18 mm into the unloading, while the stalk is still compressive (−1.70 N). No suction force develops, so the pull-off is 0.

### Sensitivity

| case | F (N) | note |
|---|---|---|
| 15°, nph = 12 (31 239 dofs), strict tolerance | 0.886 | vs 0.885 at nph = 8: the mesh is converged around the circumference |
| 15°, seal tolerance 0 (strict) | 0.885 | same as the default 0.41 µm |
| 15°, seal tolerance 2 µm | 1.998 | finished, seal_lost; 1.08 × F(0°, 2 µm) |
| 15°, seal tolerance 10 µm | ≥ 2.95 | paused; at this tolerance the "seal" reaches 4.2 mm, outside the rim, so it is not physical |
| 0°, seal tolerance 0 / 2 µm | 1.850 / ≥ 1.851 | the 2 µm run ended `no_convergence` at the final snap |
| 30°, 3× preload, strict | 0 | peak stalk force −1.58 N |

**The 15° result depends on how a micron-scale gap is treated.** At the far side, the inner surface and the rim face are both in contact, separated by a ridge at the rim corner that lifts only 0.1–10 µm. Strictly, the seal opens through a channel of about 1 µm and F = 0.89 N. If gaps below 2 µm are counted as sealed, the pull-off is 2.0 N, about the same as flat. A first-order estimate for a 1 µm channel (h³ law) fills the cavity in roughly 10 s, so a fast pull test could fall anywhere between the two values. The model contains no leakage physics and cannot decide this. The tilt experiment can (`../calibration/EXPERIMENT_tilt.md`).

During development, an earlier ring test ("every column touches its neighbour", contact nodes only) accepted two overlapping but separate patches as a seal and gave 1.97 N at 15°. That test is wrong, because overlapping, disconnected arcs leave a leak channel between them. Its runs are kept in `results/tilt3d/superseded_ringrule_v1/`.

### Limitations

- Coarse meridional mesh: +4 % at 0° vs axisym 60×12, +7 % vs 90×18.
- The 15° value changes by 2.3× with the seal tolerance (see above).
- No leakage model.
- The stalk is rigidly clamped: no tilt or lateral compliance.
- Quasi-static elastic material: no viscoelasticity.
- The seal is only formed at maximum preload. If the ring closes later during unloading, the cavity does not re-seal. This could matter at 30°, where the ring opens and closes as the preload changes.
- The seal mask has face-row granularity (the axisymmetric code uses node granularity).
- d = 4 mm needs no new run. The problem has no length scale, and the default seal tolerance (p_amb/k ∝ t) scales with the cup, so F(4 mm) = F(8 mm)/4 exactly. A fixed tolerance in µm would break this.

### Run, continue, extend

Each call runs until `--time-budget-min` is used up, saves the case and exits with status `paused`. Call it again with `--resume` until `status.json` reports `finished`. Use a budget of about 16 min so that one call stays under the 25 min command limit (start-up plus the last load step can take a few minutes).

```bash
cd spirob-suckers/fem; P=/projects/sandbox/.venv-fem/bin/python
$P suction_cup_3d.py --selftest
$P suction_cup_3d.py --d 8 --theta 15 --ns 16 --nt 6 --nph 8 --out results/tilt3d --time-budget-min 16 --threads 2
$P suction_cup_3d.py --d 8 --theta 15 --ns 16 --nt 6 --nph 8 --out results/tilt3d --time-budget-min 16 --threads 2 --resume
$P suction_cup_3d.py --out results/tilt3d --collect fem_tilt3d_sweep.csv   # rebuild cases.csv and the calibration CSV
```

- **Options.** `--preload` (N) or `--preload-factor`, `--seal-tol` (mm), `--probe` (if the ring is open at the preload, keep pressing to find the closing preload; implemented but not exercised in these runs, where the closing preload was read from the 3× preload trace), `--n-press`/`--n-pull`/`--max-pull-factor`, `--tag`.
- **Parallel runs.** Four cases at 2 threads each fit the 8 cores.
- **More angles.** Use `--theta 5`, `10`, `20`, `25`. The window between 15° (seals) and 30° (does not) is the most informative.
- **d = 4 mm.** Run `--d 4` only as a check of the d² scaling.
- **Files.**
  - `results/tilt3d/<case>/`: `status.json` (live), `summary.json` (when finished), `trace.csv`, `run.log`, and `checkpoint.npz`. The trace has the force, lateral force, cavity pressure, volume, ring flags, seal radius range, and the contact and suction z forces. The checkpoint holds U, the friction anchors, the committed positions, the predictor, U at the peak, and the JSON state with the history.
  - `results/tilt3d/cases.csv`: all cases.
  - `results/tilt3d/axisym_coarse/`: the axisymmetric mesh study.

## Active cup at low preload and the failure angle (2026-12-10)

In the plate grasps each cup is pressed with only about 0.2–1.3 N, below the
1 N preload used for the 8 mm cup above (preload factor 0.2), so the active
cup was rerun at lower preload. Cases are queued and resumed by
`run_cases.py lowpre` (chunks of at most 21 minutes). d = 8 mm, dp 60 kPa,
production mesh (3D: 16×6×8).

| Case | Preload | Pull-off | End |
|---|---|---|---|
| flat (axisym), factor 0.2 | 1.05 N | 1.253 N | seal_lost |
| flat (axisym), factor 0.1 | 0.53 N | 1.240 N | seal_lost |
| flat (axisym), factor 0.05 | 0.27 N | 1.231 N | seal_lost |
| flat (axisym), factor 0.02 | 0.11 N | 1.240 N | seal_lost |
| 3D 0°, factor 0.2 | 1.05 N | 1.266 N | seal_lost |
| 3D 10°, factor 0.1 | 0.53 N | 1.693 N | seal_lost |
| 3D 15°, factor 0.2 | 1.03 N | 1.575 N | seal_lost |
| 3D 15°, factor 0.1 | 0.53 N | ≥ 1.842 N | no_convergence (lower bound) |
| 3D 20°, factor 0.2 | 1.05 N | 0 | no_seal |
| 3D 30° / 45°, factor 0.2 | 1.05 N | 0 | no_seal |

- **Preload does not limit the active cup in this model.** On a flat surface the pull-off is the same from 0.11 N to 1.05 N preload, and at 10–15° half the preload still seals.
- **The failure angle lies between 15° and 20°.** At 20° the rim does not close a ring at 1 N preload. A 25° case was started and dropped once 20° had failed.
- At 10–15° the force is higher than at 0°. The tilted rim seals on a larger area at the low side; this is not a robust effect to design on, so the calibration caps the angle factor at 1.0.
- Calibration `calibration/active/active_fem_v2.json`: angle factor 1.0 up to 15°, linear to 0 at 20°. It replaces `active_fem.json` (which went linearly from 15° to 0 at 30°) in the final test.
- Still not modelled: leakage through surface roughness, and preload below 0.1 N.

## Joint torsion and bending stiffness (`hinge_stiffness.py`, 2026-12-24)

The MuJoCo arms model each joint as a hinge with a torsion spring k_t = ratio × k_b
(`experiment_checks.add_torsion`). The ratio used in the final test, 1.4, is the
long-thin-strip value 4G/E. This script computes the ratio of the design tool's
actual joint.

- **Geometry:** five units of the default design (the hexagon of `build_robot.py`,
  unit k scaled by γ^−k, γ = 1.0968), the tool's elastic layer (a wedge band
  |y| < m (L − z − x0), 2.08 mm half-thickness at the first joint) and the V notches
  between the units, which end on the band. The extrusion half-width follows the
  cone cuts of `build_robot.py` (self-similar units) or the tool's straight
  thickness taper (`--taper tool`).
- **Model:** one isotropic linear-elastic material (E = 1 MPa, ν = 0.45; the ratios
  do not depend on E), quadratic tetrahedra (scikit-fem), a quarter model
  (x ≥ 0, y ≥ 0) with the symmetry conditions of each load case. Unit 0 is clamped,
  unit 4 carries a distributed couple; the rotation of each unit is its
  least-squares rigid rotation. The stiffness of joint k is the moment over the
  rotation of unit k+1 relative to unit k, so it includes the twist of the units
  themselves, as the rigid MuJoCo links require.
- **Mesh:** gmsh 2-D profile refined at the notch roots (`--hmin`), extruded in
  `--nx` layers.

| Arm | k_t/k_b | k_y/k_b (out-of-plane bending) | k_b, joint 2, per MPa |
|---|---|---|---|
| thin (0.2) | 3.30 | 4.27 | 17.9 N·mm/rad |
| `t60` (0.6, cone1 5°) | 17.70 | 32.3 | 55.0 N·mm/rad |
| `t60d` (0.6, cone1 5°, cone2 15°) | 16.04 | 29.2 | 53.5 N·mm/rad |
| thin, tool's straight taper | 4.27 (joint 2) / 4.94 (joint 3) | 5.6 / 6.6 | 21.1 N·mm/rad |
| `t60`, tool's straight taper | 18.13 / 18.40 | 33.3 / 34.0 | 55.8 N·mm/rad |

**Checks.** Mesh: thin arm 3.27 / 3.29 / 3.30 at 126k / 215k / 315k dofs; `t60`
17.70 with 8 and 12 layers. A straight bar (16 × 8 mm, `--check-bar`) reproduces
beam theory for both bendings and Saint-Venant torsion to 0.3–1 %. ν = 0.48
lowers the ratios by 3 % (3.20, 17.1). With the notches filled (`--fill`) the
joints become 7–10× stiffer in torsion and 380–600× in bending, so the units
take 10–15 % of the torsion compliance of a joint and almost none of the
bending.

**What it means.** The ligament under the notch is short, so it twists more like
a plate clamped at both ends than like a long strip, and its torsion stiffness
grows with its width. The wider 0.6 units therefore gain far more than the thin
ones. At 17.7, `t60` wraps with a mean pull-off of 6.33 N against 2.46 N at 1.4
and 8.63 N rigid (`experiment_torsion.py`, 256 scenarios, 40 N cap). For
self-similar units k_b scales with γ^−3 from joint to joint (the export uses
γ^−2, which matches the tool's straight taper). The models' bending stiffness
(5 N·m/rad × γ^−2 at joint 2 of the thin arm, 3× that for `t60`) corresponds to
E ≈ 230 MPa in this FEM; eSUN gives no modulus for eTPU-95A, so the bench (A1)
has to settle the absolute value.

**Limitations.** Linear elasticity and an isotropic material. A printed joint is
anisotropic (weaker between layers), which can lower the torsion stiffness. The
cables, their tension and contact between the units are not modelled (the
protocol's "torsion with tensioned cables" test covers that). The two-strip
layer of the README's requirements table has not been modelled.

```bash
python fem/hinge_stiffness.py --check-bar
python fem/hinge_stiffness.py --case std t60 t60d                       # about 70 s per case
python fem/hinge_stiffness.py --case std t60 --taper tool
python fem/hinge_stiffness.py --case std --hmin 0.15 --nx 10            # mesh check
python fem/hinge_stiffness.py --case std t60 t60d --fill                # notches filled
python fem/hinge_stiffness.py --case std t60 --nu 0.48
```

Results: `results/hinge_stiffness.json` (one entry per case and mesh).

