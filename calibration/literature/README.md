# Literature data for the single-cup pull-off model

Goal: published pull-off forces of small passive elastomer suction cups (1.5-16 mm, mainly in air) to calibrate
`F(d, angle, curvature) = F0(d) * g_angle(theta) * g_curv(d/R)` in `calibration.py`.

Files in this directory:

| file | content |
|---|---|
| `literature_data.csv` | every row found with a stated pull-off force and a known cup diameter (10 rows, mixed designs and media) |
| `literature_fit.json` | fit of all rows (for reference only, see below why it is misleading) |
| `literature_subset_air_iwasaki.csv` | recommended consistent subset: 1 row (Iwasaki et al. 2020, 10 mm Ecoflex cup, air) |
| `literature_subset_fit.json` | fit of the recommended subset |

All rows are flat, aligned (angle 0, blank `surface_radius_mm`). No value was digitized from a plot; every
force is stated in text or in a table. The one figure reading is a geometric dimension: the 10 mm Iwasaki
diameter comes from the 5 mm radius label on the Fig. 2a schematic.

## Sources checked

| # | citation | URL | what was measured | cup size, material | usable? why |
|---|---|---|---|---|---|
| 1 | Tiwari & Persson, *Physics of suction cups in air and in water*, Soft Matter 2019 (arXiv 1905.09042) | https://arxiv.org/abs/1905.09042 | failure time under a constant dead-weight load, air and water, sandblasted PMMA of varying roughness | about 40 mm, soft PVC (commercial) | No. Loads are imposed and the output is time to failure, so there is no peak pull-off force. The cup is also far outside 1.5-16 mm. Its theory is useful for modelling leakage and roughness. |
| 2 | Goshtasbi & Sadeghi, *A bioinspired stiffness tunable sucker for passive adaptation...*, Front. Robot. AI 2023 (arXiv 2210.14818, PMC9941350) | https://pmc.ncbi.nlm.nih.gov/articles/PMC9941350/ | force needed to make the cup adapt to surfaces inclined 15-90 deg, plus bending stiffness | about 20 mm, Ecoflex 00-10 / Dragon Skin 10 pad on a granular stalk, **active vacuum (-60 kPa)** | No. It is an active cup, and it reports adaptation force (0.33-1.81 N), not pull-off force vs angle. |
| 3 | Lee et al., *Deformation Driven Suction Cups: A Mechanics-Based Approach to Wearable Electronics* (arXiv 2508.11838) | https://arxiv.org/html/2508.11838v2 | pull-off **stress** vs dome geometry and substrate stiffness (Si wafer to Ecoflex gel). Fig. 3E shows size invariance for R = 0.3-2 mm | R = 0.3-2 mm (d = 0.6-4 mm), Sylgard 184 dome cups, passive (compress then release), air | Not in the CSV. Values exist only as stress in figures, and the area used to normalize stress is described only as "projected contact area" (the model uses pi(a+R)^2). Converting back to force would be guesswork. Qualitative findings: pull-off stress stays roughly constant over R = 0.3-2 mm, which supports n = 2. On soft substrates, wide cups lose 15-82 % of their rigid-substrate stress (stated in text). |
| 4 | Li, Rogers & Huang, *Analytical modeling for suction cup designs for skin-interfaced wearable devices*, PNAS 2026 | https://rogersgroup.northwestern.edu/files/2026/pnassuction.pdf | analytical model plus FEA of the pressure difference and contact radius | model parameters only (e.g. R1 = 1 mm) | No. It contains no experimental pull-off forces. |
| 5 | Cui et al., *A Biomimetic Flexible Sliding Suction Cup Suitable for Curved Surfaces*, Biomimetics 2025 10(3) 137 | https://www.mdpi.com/2313-7673/10/3/137 | sliding wall-climbing cup with active low-pressure chamber | 160 mm chamber / 320 mm lip | No. It is an active cup at 10-20x our size, with no passive pull-off vs curvature data. |
| 6 | *Octopus-Inspired Modular Two-Segment Pneumatic Soft Manipulator with Passive Suction Cups*, Biomimetics 2026 11(8) 558 | https://www.mdpi.com/2313-7673/11/8/558 | FEA of TPU cups and qualitative grasp demos | 30 mm, 3D-printed TPU, passive | No. The authors state that no controlled pull-off, holding-time or curvature test was performed. |
| 7 | Iwasaki et al., *Autonomous and reversible adhesion using elastomeric suction cups for in-vivo medical treatments*, IEEE RA-L 5(2) 2020 | https://eprints.whiterose.ac.uk/id/eprint/155481/ | adhesion (pull-off) force vs preload for 4 cup shapes on acrylic. Flipped-edge cup in dry, moist, water and oil | 10 mm diameter (Fig. 2a), Ecoflex 00-30, passive | **Yes (2 rows).** In air the flipped-edge cup reaches a saturated maximum of 0.9 N (text). Underwater, with low-preload coil activation, it reaches 0.38 N (text). The Sphere shape gives 0.4 N, but its diameter is not stated, so it is not recorded. |
| 8 | Ge et al., *A Pressing Attachment Approach for a Wall-Climbing Robot Utilizing Passive Suction Cups*, Robotics 2020 9(2) 26 | https://www.mdpi.com/2218-6581/9/2/26 | detachment force vs pressing force (2-15 N) on a resin plate, in air | 45 mm (Rm = 22.5 mm, Table 1), silicone, passive | **Yes (1 row)**, but out of range: 100 N at 11 N preload (text). That equals about 63 kPa over the full disc area, close to ideal vacuum. The Fig. 7 preload sweep (87-101 N) was not digitized. |
| 9 | Mazzolai et al., *Octopus-inspired soft arm with suction cups...*, Adv. Intell. Syst. 2019 1:1900041 | https://d-nb.info/1263500676/34 | holding force of the whole arm with active fluidic cups, air/water/oil | cups 9-14 mm, silicone | Not as a primary source. The forces are whole-arm forces with active cups. The passive (type C) data are only in the SI. The 14 mm / 3.1 N value in row 5 comes from the review in source 10. |
| 10 | van Veggel et al., *Classification and Evaluation of Octopus-Inspired Suction Cups for Soft Continuum Robots*, Adv. Sci. 2024 2400806 | https://pmc.ncbi.nlm.nih.gov/articles/PMC11321698/ | review. The Fig. 8 table lists diameter, preload, force and force/area for about 50 designs. Fig. 10 covers curved/rough adhesion only as yes/no | 3-100 mm, mixed | **Yes, as a secondary source (7 rows).** The rows are the "contact-driven (passive)" entries (Hou 2012, Mazzolai 2019c, Sandoval 2019, Wang 2022, Xi 2019) plus two Tramacere entries that the review classes as fluidic. The primary papers are paywalled and were not checked. The medium is often unclear. |
| 11 | Ditsche & Summers, *Learning from Northern clingfish...*, Phil. Trans. B 2019 (PMC6745484) | https://pmc.ncbi.nlm.nih.gov/articles/PMC6745484/ | tenacity (kPa) on substrates from smooth to 269 um grain, **in water** | 65 mm reference cup (8 MPa silicone) and bioinspired variants | Not in the CSV, because only pressures are given: the reference cup reaches a median of 65-66 kPa on smooth/slightly rough surfaces, bioinspired cups 52-69 kPa. It is also water and 4x our largest cup. |
| 12 | Wang et al., *SpiRobs* (2024), `Open-Spiral-Robots/related-papers/` | local PDF | no suction cups | none | No. The paper leaves suckers to future work. |
| - | also checked but not usable from snippets or abstracts: Xie et al. 2020 Soft Robot. (tapered arm, vacuum-actuated suckers); Sholl et al. 2019 (DEA-actuated); Yue et al. 2022 RA-L (contact-triggered, 30 mm, curvature success-rate only); Hou et al. 2012 and Tramacere 2012/2015 full texts (paywalled) | | | | |

## Rows per sweep

| sweep | rows | detail |
|---|---|---|
| diameter (flat, aligned) | 10 rows, 9 distinct diameters (8-45 mm) | only 2 primary in-air rows (10 mm and 45 mm), each a different design; 7 rows are secondary (review) and mostly water or unspecified |
| angle (tilt) | **0** | no passive-cup pull-off vs tilt data found |
| curvature (d/R) | **0** | no passive-cup pull-off vs cylinder/sphere radius data found |

## What is missing

- **Tilt dependence:** I found no published pull-off force vs misalignment angle for passive elastomer cups.
  Source 2 measures the force needed to *adapt* to inclined surfaces, not the force to pull off from them, and it uses an active cup.
- **Curvature dependence:** I found no published pull-off force vs substrate radius for small passive cups. The van Veggel review
  scores curved-surface adhesion only as yes/no. It cites Yue et al. 2022, where attachment success on cylinders goes from 0 to 100 %
  as the substrate diameter changes from 1/2 to 1/3 of the cup diameter. That paper measures an active cup and reports success rate, not force.
- **Diameter sweep within one consistent design in 1.5-16 mm, in air:** none found as forces. The closest is source 3
  (d = 0.6-4 mm, Sylgard), which reports stress only and finds it roughly size-independent.
- **Cups below 8 mm:** no force values. The only data at that scale are stresses in source 3.
- TPU (3D-printed) passive cups: no quantitative pull-off data (source 6 explicitly did not test).

## Most suitable source

For 1.5-16 mm passive cups in air, **Iwasaki et al. 2020** is the most suitable single source. It measures a 10 mm molded
Ecoflex 00-30 cup on smooth acrylic in air, with a preload sweep. At the stated saturated maximum of 0.9 N, the force over the
full disc area is about 11.5 kPa. That is far below vacuum and plausible for a very soft, small cup. With one diameter the fit
has to assume F proportional to d^2. Source 3 gives independent qualitative support for that assumption: pull-off stress stays
roughly constant for R = 0.3-2 mm.

Ge et al. 2020 (45 mm, about 63 kPa) is a stiffer commercial cup and lies outside the range. If it were combined with Iwasaki,
the 2-point exponent would be n = ln(100/0.9)/ln(4.5), about 3.1. That number reflects the different designs, not size scaling,
so the two should not be fitted together.

### Fit output: all rows (`literature_data.csv`), NOT recommended

The fit mixes 7 designs, air and water, primary and secondary values.

```
source: calibration/literature/literature_data.csv
F0(d) = 0.006661 * d_mm^2.292 N   (d=5 mm: 0.267 N, d=10 mm: 1.306 N)
angle factor:     0 deg -> 1.00
curvature factor: d/R=0.00 -> 1.00
power-law fit R^2 (log): 0.742
WARNING: no curved-surface rows: no curvature derating
WARNING: no tilted rows: no angle derating
wrote calibration/literature/literature_fit.json
```

### Fit output: recommended subset (`literature_subset_air_iwasaki.csv`)

```
source: calibration/literature/literature_subset_air_iwasaki.csv
F0(d) = 0.009 * d_mm^2.000 N   (d=5 mm: 0.225 N, d=10 mm: 0.900 N)
angle factor:     0 deg -> 1.00
curvature factor: d/R=0.00 -> 1.00
WARNING: only one diameter (10 mm): assumed F0 proportional to d^2
WARNING: no curved-surface rows: no curvature derating
WARNING: no tilted rows: no angle derating
wrote calibration/literature/literature_subset_fit.json
```

`g_angle` and `g_curv` remain identity functions. They need our own pull-off tests (e.g. `pulloff_test.py` /
`calibration/TEMPLATE.csv`) or a source not found here.

Content from the sources was paraphrased for compliance with licensing restrictions.
