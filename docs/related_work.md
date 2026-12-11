# Related work and novelty analysis

Project: suction cups on a SpiRob arm (planar, two cables, 24 rigid 3D-printed units joined by an elastic layer). **All project results are from MuJoCo simulation, not hardware.** In this file, "units" are the arm segments (called links in `README.md` and the code).

Literature checked in December 2026 with 29 searches and page fetches. Every source carries a verification tag:

- **[A]** abstract or full text opened.
- **[M]** only bibliographic metadata opened (title, authors, venue, DOI), not the abstract.
- **[P]** only the institution's press release opened, not the paper.
- **[S]** seen only as a search-result snippet; the page was not opened or was blocked. Treat as unverified.

Numbers in brackets such as [2] refer to the source list in section 8.

## 1. Closest works

| # | Citation | Year | Link | What they did | Closest to | How this project differs |
|---|---|---|---|---|---|---|
| 1 | Wang, Freris, Wei, *SpiRobs: logarithmic spiral-shaped robots for versatile grasping across scales*, Device [A, via arXiv] | 2024 | [DOI](https://doi.org/10.1016/j.device.2024.100646), [arXiv 2303.09861](https://arxiv.org/abs/2303.09861) | Cable-driven arms shaped as a logarithmic spiral; octopus-inspired wrapping strategy that adapts to object size and shape; grasps objects spanning over two orders of magnitude in size and up to 260 times self-weight; mm-scale gripper, 1 m arm and multi-arm arrays. No suction in the abstract. | Platform, D | Grasps only by wrapping and friction. This project adds cups and studies unit width. |
| 2 | Xie, Domel, An, Green, Gong, Wang, Knubben, Weaver, Bertoldi, Wen, *Octopus arm-inspired tapered soft actuators with suckers for improved grasping*, Soft Robotics 7(5):639-648 [A] | 2020 | [DOI](https://doi.org/10.1089/soro.2019.0082) | Conical pneumatic silicone actuators with vacuum-actuated suckers (Beihang, Harvard, Festo). Tapered actuators with suckers grip harder and need more force to detach from flat and curved surfaces than cylindrical ones; they pick and place varied objects and retrieve them through narrow openings. Press coverage says one pressure valve and one vacuum valve let the arm attach, wrap, carry and release [S]. | A, B | Continuous soft body with active vacuum along the arm. The abstract compares taper angles (all with suckers), not suckers against no suckers. This project: discrete rigid units, passive and active cups, paired cups-vs-no-cups tests on random objects, layout optimisation. |
| 3 | Mazzolai et al. (IIT), *Octopus-inspired soft arm with suction cups for enhanced grasping tasks in confined environments*, Adv. Intell. Syst. **[S, not verified]** | 2019 | [open PDF](https://d-nb.info/1263500676/34) | Per snippets: conical soft arm with suction cups that grasps varied objects in air, water and oil and retrieves items from a 70 mm pipe at up to 18 bar. The PDF could not be parsed and the publisher page returned 403. | A, B | Cup actuation and any cups-vs-no-cups comparison not checked. |
| 4 | Xie, Yuan, Liu, ..., Laschi, Wen, *Octopus-inspired sensorized soft arm for environmental interaction* (E-SOAM), Sci. Robot. 8(84) eadh7852 [A] | 2023 | [DOI](https://doi.org/10.1126/scirobotics.adh7852) | Soft arm driven by a bend-elongation propagation model; the distal part acts as a gripper and senses bending, suction and temperature with stretchable liquid-metal circuits; reach-grasp-withdraw up to 1.5 arm lengths, in air and underwater; teleoperated with a suction-feedback glove (Beihang, NUS). | B, C | Suction is the distal gripping mode and is sensed. No proximal cups, no plate pick-up study, no cups-vs-no-cups wrap comparison. |
| 5 | Del Dottore et al. (IIT, Mazzolai group), *Peripheral control enabled by distributed sensing in an octopus-inspired soft robotic arm for autonomous underwater grasping*, Nature Machine Intelligence [P] | 2026 | [press release](https://www.eurekalert.org/news-releases/1131194) | Silicone suction cups with internal LEDs and optical sensing estimate contact force size and direction; a decentralised controller triggers adhesion at individual cups and coordinates bending, twisting and wrapping; cup number and placement are modular; works in air and underwater. Earlier IIT work optimised cable routing inside the arm; ASME coverage calls it tendon-driven [S]. | A, B, C | The closest system: a cable-driven arm combining wrapping with actively engaged, sensorised cups. The press release reports no discrete-unit design, cup layout optimisation or plate pick-up. |
| 6 | *Embodied Snap: octopus-inspired distributed reach-and-attach with a speed-limited soft arm*, arXiv 2609.22926 [A] | 2026 | [arXiv](https://arxiv.org/abs/2609.22926) | Three-section tendon-driven soft arm with passive suction. Slow servo preloading plus fast elastic release reaches tip speeds of about 1.6 m/s so the passive cup attaches; a learned section-wise policy sets preload, aim, slack and release timing; 73 ± 4 % simulated attachment at 5 cm tolerance; 9 of 18 open-loop hardware trials retrieved the object. Authors' affiliation is not on the abstract page (NUS per project notes, not checked). | A, C | One passive cup engaged by contact speed and aim; no wrapping. Supports A: passive cups need a deliberate, well-aimed preload. |
| 7 | Ningbo University authors, *Octopus-inspired modular two-segment pneumatic soft manipulator with passive suction cups*, Biomimetics 11(8):558 [A] | 2026 | [MDPI](https://www.mdpi.com/2313-7673/11/8/558) | Cylindrical proximal and tapered distal pneumatic segments, passive TPU cup array at the distal end (no vacuum source; seal by pressing, air expulsion and lip recovery); FEM of arm bending and cup deformation, piecewise constant-curvature model; passive holding shown on a glass bottle and a tape roll. | A | Continuous pneumatic body, distal cups only, demonstrations without a cups-vs-no-cups force comparison in the abstract. |
| 8 | van Veggel, Wiertlewski, Doubrovski, Kooijman, Shahabi, Mazzolai, Scharff, *Classification and evaluation of octopus-inspired suction cups for soft continuum robots*, Adv. Sci. 11(30) e2400806, review [A] | 2024 | [DOI](https://doi.org/10.1002/advs.202400806), [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11321698/) | Reviews 47 suction-cup works. The introduction gives oblique approach, difficult object geometry and the low preload a soft arm can apply as reasons cups seal poorly on continuum arms; the review names sensorised cups and their integration into soft arms as the two main open problems. | A | States the mechanism qualitatively; this project measures it for one arm (contact locations, cup touch rate, force share). |
| 9 | Hao, Biswas, Hawkes, Wang, Zhu, Wen, Visell, *A multimodal, enveloping soft gripper: shape conformation, bioinspired adhesion, and expansion-driven suction*, IEEE T-RO [A, arXiv] | 2020 | [arXiv 1912.06753](https://arxiv.org/abs/1912.06753), [IEEE](https://ieeexplore.ieee.org/document/9200339) | Fingerless accordion gripper on one fluidic port: envelops objects, a gecko-like inner skin adds friction, an added lip seals and gives suction on flat-surfaced objects, and expansion grips openings. | B | Establishes envelope plus suction for flat objects in one gripper. Here the suction sits on the proximal units of a wrapping arm and must not change wrapping. |
| 10 | Datta, Jin, Lin, Cao, *Morphology-specific closed-loop control of logarithmic-spiral continuum arms via online Jacobian error compensation*, arXiv 2606.26188 [A] | 2026 | [arXiv](https://arxiv.org/abs/2606.26188) | MuJoCo segmented tendon model of logarithmic-spiral arms; analytical Jacobian from spiral kinematics with Broyden and Kalman online correction; reach-wrap-release, whole-arm grasping, multi-arm handling; simulation only. | Platform, D | Control only, no suction. Shows that simulation-only spiral-arm papers in MuJoCo are being published. |
| 11 | Mahler et al., *Dex-Net 3.0: computing robust robot vacuum suction grasp targets in point clouds using a new analytic model and deep learning*, ICRA [A] | 2018 | [arXiv 1709.06670](https://arxiv.org/abs/1709.06670) | Compliant suction contact model scoring seal quality and wrench resistance; grasp robustness to perturbations of gripper and object pose; learned planner; 98, 82 and 58 % success on basic, typical and adversarial objects. | C | Single cup; the planner chooses where to place it. Here the target is fixed (plate on a table) and a row of cups must seal together. |
| 12 | Lee et al., *Haptic search with the Smart Suction Cup on adversarial objects*, IEEE T-RO [A] | 2023 | [arXiv 2309.07360](https://arxiv.org/abs/2309.07360), [DOI](https://doi.org/10.1109/TRO.2023.3331063) | Cup with internal flow measurement (no electronics on the cup) used as a tactile sensor; flow-guided haptic search raises bin-picking success up to 2.5 times over vision alone; flow predicts the corrective direction under large pose errors. | C, supply design | Flow-based seal sensing that steers re-grasps is prior art. Here a seal count triggers a fixed retry grid and a wrist lock across several cups. |
| 13 | *A bioinspired stiffness tunable sucker for passive adaptation and firm attachment to angular substrates*, arXiv 2210.14818 (submitted by A. Sadeghi) [A] | 2022 | [arXiv](https://arxiv.org/abs/2210.14818) | Suction pad on a granular-jamming stalk: compliant while conforming, stiffened by the same vacuum once attached, without sensors; conforms to surfaces tilted up to 85° with under 0.5 N. | C | Same "compliant until sealed, then stiff" idea for one cup. Here it is one compliant joint at the arm base, locked by a count of sealed cups; per-cup compliant necks did not help in this simulation. |
| 14 | *Compliant suction gripper with seamless deployment and retraction for robust picking against depth and tilt errors*, arXiv 2211.16090 (submitted by Y. Yoo), IEEE RA-L [A] | 2022/2023 | [arXiv](https://arxiv.org/abs/2211.16090), [DOI](https://doi.org/10.1109/LRA.2023.3238903) [S] | A spring-loaded body extends and conforms until the cup seals, then the shared vacuum retracts it; picks objects up to 79 mm away and tilted up to 60° without extra sensing. | C | Single-cup tilt tolerance from vacuum-coupled compliance. Here several cups on rigid units must align at once. |
| 15 | Kessens (advisor Desai), *A self-sealing suction technology for versatile grasping*, PhD thesis, Univ. Maryland [A]; earlier Kessens and Desai, ICRA 2010 [S] | 2018 (2010) | [thesis](https://drum.lib.umd.edu/items/8ee8b6af-0c3e-4f29-bae7-c6f5969d3952/full), [ICRA 2010 PDF](http://vigir.missouri.edu/~gdesouza/Research/Conference_CDs/IEEE_ICRA_2010/data/papers/1679.pdf) | A valve in each cup keeps the port closed until contact force lifts it through a lever; cups that miss the object stay closed, so any subset can grip from one central vacuum without sensors or powered valves. | Supply design, B | The established fix for leaking unsealed cups on a shared line; the planned leak model should include it as a baseline. |

## 2. Analysis per finding

### Finding A: passive cups do not add holding force to wrapping grasps

**Prior art.** Positive results for suckers on soft arms exist, but most use active vacuum: Xie 2020 [2], E-SOAM [4], IIT 2026 [5]. Passive cups on soft arms appear in the Ningbo two-segment arm [7] (distal cups pressed onto a bottle and a tape roll) and in Embodied Snap [6] (one tip cup that attaches only with fast, well-aimed contact). The review [8] gives oblique contact, difficult geometry and the low preload a soft arm can apply as reasons cups seal poorly on continuum arms, which is the mechanism behind Finding A.

**Did suckers improve wrapping in prior work?** None of the abstracts I opened reports a controlled test in which suckers raise the holding force of a wrapping grasp compared with the same arm without suckers. Xie 2020 [2] compares taper angles, all with suckers, and reports detachment from surfaces; I did not check whether its full text has a no-sucker control. E-SOAM [4] uses suction as its distal gripping mode. IIT 2026 [5] gives no numbers in the press release. The Ningbo arm [7] shows demonstrations only. Mazzolai 2019 [3] is unverified. Finding A therefore contradicts a common assumption (the octopus analogy) rather than a measured prior result.

**Why the conclusion can differ from prior work.**
- Body conformity. Continuous silicone or pneumatic arms deform around the object, so cup faces meet it flush. On the SpiRob, 47 % of contact force falls on one long edge of a thin unit, tilted across it, and only about 0.3 cups touch the object per grasp.
- Cup size relative to the arm. The thin mid and distal units fit only 1.5-4.5 mm cups (about 0.02-0.2 N each) against 1-3 N of frictional hold. Octopus-like arms carry cups that are large compared with the arm diameter.
- Actuation. Active vacuum does not rely on preload to empty the cup, and IIT [5] engages cups only where touch is sensed.
- Protocol. Prior work shows chosen objects; this project draws random EGAD and YCB objects and uses paired statistics, which reports average effects rather than best cases.

**What is new.** A paired, controlled null result for passive cups on a discrete-unit spiral arm, explained by a contact-location map and cup touch rates, and shown to hold across cup size, position, protrusion and tilt tolerance. I found no earlier negative result of this kind.

**Likely reviewer objections.**
- Simulation only; the cup model is FEM- and literature-calibrated; cup compliance and leakage are not modelled; MuJoCo reports a line contact as two end points.
- Real SpiRob units are printed in TPU (per the IROS 2026 tutorial page [17]) and may conform locally, which a rigid-unit model ignores; the unit geometry is simplified (flat inner faces, cone2 = 0).
- The result may be specific to SpiRob's thin units and a 30 N tendon; a reviewer may ask whether a grasp that presses the cups on before wrapping was tried.
- "No measurable gain" needs a stated detectable effect size. For flush cups the paired point estimates are +0.04 to +0.06 in mean log(F + 0.1 N), about 1-1.5 standard errors, so a small real gain is not excluded; report an equivalence bound or use a larger sample.

### Finding B: active cups on the base units let the arm pick plates off a table

**Prior art.** Suction for flat objects that cannot be enveloped is covered by Hao et al. [9] (enveloping gripper with a sealing lip) and by soft arms with vacuum suckers that hold flat surfaces [2], plus cup-plus-wrapping coordination in IIT 2026 [5]. Finger-and-suction hybrids also exist, for example a hybrid phalanx with suction lift on articulated fingers [27, S] and an octopus-inspired gripper with suckers [20, M]. Prior octopus arms place cups along the arm [2, 5] or at the distal end [4, 6, 7].

**What is new.**
- Cups only on the proximal units of a tapered discrete-unit arm, placed where a vacuum tube fits, so the arm's base works as a suction pad while wrapping is unchanged (checked with paired wrapping tests).
- Layout optimisation (GP Bayesian optimisation and CMA-ES, validated on unseen plates) with design rules: cups as large as the unit allows, near the distal end of each inner face, with a very small protrusion. The protrusion is set by the sawtooth of the tapered units' inner faces, a geometric effect that only exists on discrete tapered units. I found no prior cup-layout optimisation along a tapered segmented arm.
- A quantified capability gain: 0 % to about 90 % plate pick-up in simulation.

**Likely reviewer objections.**
- The capability gain is expected, and the 0 % baseline is weak because a planar wrapping arm cannot pinch a plate lying on a table. Stronger baselines: one large cup at the base or tip, cups along the whole arm, a standard suction gripper.
- The active cup force comes from an FEM with an ideal pump and no leakage; the failure tilt (between 15° and 30°) is not resolved.
- Cup size ended at its search bound, so "as large as possible" is not surprising.
- The sawtooth rule assumes flat inner faces (cone2 = 0). With the real ridged unit (cone2 = 15°) the best layout picks only 24 % of plates, so the rule requires changing the unit; check that this does not hurt curling.
- Plates were pre-tilted to match the taper (Finding C addresses part of this); the shared vacuum line is not yet modelled; no hardware.

### Finding C: misalignment sensitivity, compliant wrist that locks after two seals, seal-triggered retries

**Prior art.** Pose sensitivity of suction seals is well known and is the basis of suction grasp planning (Dex-Net 3.0 [11]). Per-cup compliance that tolerates tilt: the jammed-stalk sucker [13], the spring-deploying gripper [14], gimbal-mounted self-sealing cups on the FLEXotendon glove [23, S]. Compliant-then-stiff after attachment: [13] (vacuum jamming) and [14] (vacuum-driven retraction). Flow-based seal sensing that steers corrective motion: the Smart Suction Cup [12]. Intrinsic contact sensing from motor current on a Spirob [16] is an alternative sensor.

**What is new.**
- How sharply a row of cups on rigid units loses success with misalignment (±3° halves it), a multi-cup counterpart to single-cup tilt tolerance.
- In this simulation, per-cup compliant necks did not help, while one compliant joint at the arm base did. This contrasts with the per-cup approach of [13, 14].
- A lock trigger based on the number of sealed cups: two is right, one locks before the plate has turned into place. Combined with retries at ±3° and ±6°, pick-up stays at 84-98 % over ±9°.

**Likely reviewer objections.**
- Compliance followed by locking, and sensing-triggered retries, are known ideas [12-14]; the contribution is the integration and the multi-cup trigger.
- Counting sealed cups on one shared vacuum line needs per-cup sensing or per-cup flow restriction (section 4); the simulation counts touching cups directly.
- Only one misalignment axis (rotation about the joint axis), no lateral offset or roll; the wrist is modelled on the table side; the brake is ideal.
- Retries cost 1.9-4.2 attempts; compare with flow-guided haptic search [12] or vision-based alignment.
- The wrist's effect on wrapping grasps is not reported in `README.md`; check it.

### Finding D: a wider arm wraps better and holds plates more strongly

**Prior art.** SpiRobs [1] presents geometry as a scalable design principle, and the IROS 2026 tutorial [17] covers parameterisation, discretisation and stiffness design, but I found no published quantitative study of unit width against holding force. Xie 2020 [2] reports an analogous geometry trade-off for tapered soft actuators: a larger taper angle gives less bending curvature and more force. Datta et al. [10] model tapered compliance in MuJoCo but do not vary width.

**What is new.** A paired simulation comparison showing that units 1.5 times thicker wrap better and hold plates harder (larger cups fit), and that the advantage only holds when the tendon force scales with the higher bending stiffness.

**Likely reviewer objections.**
- Expected from mechanics: a wider contact band, more cup area, more force needed. A fair comparison should match curl or motor torque, or report holding force per newton of tendon force.
- The 1.5 times joint stiffness is assumed, not measured. With the real ridged units both arms lose holding force, although the wide arm still beats the standard one.
- Weight, tip sag, curl radius and smallest graspable object are not compared.

## 3. Logarithmic-spiral robots after SpiRobs

- Multi-dynamics model of a Spirob, arXiv 2511.18088 (Nov 2025, v2 May 2026, submitted by Ke Wu) [16, A]: couples motor electrical, winch and continuum dynamics; detects contact and estimates object size from motor current and angle, transferred from simulation to hardware. No suction.
- Closed-loop control of logarithmic-spiral arms, arXiv 2606.26188 (June 2026, Case Western) [10, A]: MuJoCo, simulation only. No suction.
- SpiRobs Toolkit tutorial at IROS 2026 (27 Sept 2026, Pittsburgh; Z. Wang, USTC; K. Wu and C. Stefanini, MBZUAI) [17, A]: design and TPU printing, two- or three-cable actuation, learning-based control, an ideation workshop. No suction mentioned.
- Seen only in search results, not opened: *Grasping by spiraling: reproducing elephant movements with rigid-soft robot synergy*, arXiv 2504.01507 [18, S]; *Contact-aware predictive control of a logarithmic-spiral soft gripper*, MDPI Robotics 15, article 153 (2026) [19, S].

**Has anyone put suction cups on a SpiRob-type arm?** I found no such work. The SpiRobs abstract, the three follow-ups I opened, and a targeted search for spiral robots with suction cups, suckers or adhesion show none. This is a search-limited result: I did not read full texts, and [18] and [19] were not opened.

## 4. Multi-cup vacuum supply (input for the shared-line leakage model)

- **Shared manifold, no restriction.** Industrial articles explain that when a load does not cover all cups on one manifold, the uncovered cups leak and the vacuum level of the whole gripper drops until it can no longer hold the load [24, 25, S; the page returned 403].
- **Self-closing valves per cup.** The titles and snippets of the same industrial sources point to valves that shut the ports of unsealed cups [24, 25, S]; I could not read their full text. A patent describes acquiring at low flow and then sending a high-flow pulse that shuts ball valves in all unsealed cups [26, S].
- **Contact-opened valves.** Kessens' self-sealing cups [15, A] keep each port closed until contact lifts the valve, so one central vacuum serves any subset of cups without sensors.
- **Leak isolation in octopus-inspired arrays.** An octopus-inspired suction cup array (IEEE RA-L 2023) reportedly confines leaks to individual cups and still grips grooved, curved or perforated objects with several cups unsealed [22, S, not opened]. Song et al. 2021, *Adaptive self-sealing suction-based soft robotic gripper* [21, M] may be relevant; abstract not opened.
- **Flow as a sensor.** The Smart Suction Cup [12, A] infers contact state from internal flow. With a fixed orifice in each cup, the line flow or pressure would also indicate how many cups are open, which is what Finding C's seal count needs.
- **Fixed orifices per cup.** A standard pneumatic technique; I opened no source for it.
- I found no soft or continuum arm paper that models a shared line with per-cup restrictors or valves.

Suggested model variants: no restriction, one fixed orifice per cup, one self-closing valve per cup. For each, report how many unsealed cups the line tolerates before sealed cups drop below the force needed, and whether a single line-pressure sensor can count sealed cups.

## 5. Draft novelty statement

To our knowledge, this is the first study of suction cups on a logarithmic-spiral (SpiRob-type) arm built from discrete units; all results come from MuJoCo simulation with FEM-calibrated cup models. In paired tests on randomly drawn EGAD and YCB objects, passive cups on the inner faces do not measurably raise the holding force of wrapping grasps, and we trace this to where a segmented arm touches objects: mostly on the edges of thin units, at angles at which cups rarely seal. A few active vacuum cups confined to the large proximal units, where a vacuum tube fits, instead let the arm pick thin plates off a table (0 % without cups, about 90 % with them) without changing its wrapping performance, and layout optimisation shows that the stepped profile of the tapered units' inner faces sets the best cup position and protrusion. Plate pick-up is very sensitive to misalignment; one compliant joint at the arm base that locks once two cups seal, combined with seal-triggered retries, restores about 90 % success over ±9°. Units 1.5 times wider improve both wrapping and plate holding, provided the tendon force is scaled with the higher bending stiffness.

## 6. Claims not to make

- First soft or continuum arm with suction cups or suckers. Covered by [2], [3], [4], [5], [6], [7].
- First arm or gripper that combines wrapping or enveloping with suction, or first "dual-mode" wrap-and-suction device. Covered by [2] (attach then wrap, per press coverage [S]), [5] and [9].
- Suction lets a soft gripper or arm lift flat objects. Covered by [2] and [9].
- Passive suckers do not work on soft arms (in general). [6] and [7] show passive attachment in their setups; Finding A covers one discrete-unit geometry in simulation.
- Prior work showed that suckers improve wrapping grasps. None of the abstracts checked shows this with a controlled comparison; cite them only for what they measured.
- First to address suction misalignment, or first compliance that stiffens after attachment. Covered by [11], [13], [14].
- First to use seal or flow sensing to correct suction grasps. Covered by [12].
- A new valve or leak-tolerant multi-cup supply. Covered by [15], [24]-[26] and probably [22].
- First closed-loop control, MuJoCo model or contact sensing for spiral arms. Covered by [10] and [16]; OpenSpiRobs [28] already exports MuJoCo models.
- Any wording that implies hardware validation of pick-up rates or forces.
- Bayesian optimisation or CMA-ES layout search as a methodological contribution; the methods are generic.

## 7. Gaps found (no prior work found in this bounded search)

- Suction cups of any kind on SpiRob-type (logarithmic-spiral, discrete-unit) arms.
- A controlled cups-vs-no-cups comparison of wrapping-grasp holding force on any soft or continuum arm, with random object sets; and any reported null result.
- Where whole-arm wrapping contacts fall on a segmented arm (edges against faces) and what that implies for cup placement.
- Cup layout optimisation (size, position along the face, protrusion, which units) on a tapered segmented arm, and the effect of a stepped (sawtooth) inner profile on cup protrusion.
- Picking thin plates off a flat support with an arm's proximal cups while keeping its wrapping function.
- Misalignment tolerance of several cups on rigid units, and lock triggers based on the number of sealed cups (single-cup versions exist [13, 14]).
- Shared vacuum lines with per-cup restrictors or valves on a soft or continuum arm, and counting sealed cups from line pressure.
- The effect of unit width on SpiRob holding force with stiffness-matched actuation.

## 8. Sources and verification status

1. Wang, Freris, Wei, SpiRobs, Device 2024. https://doi.org/10.1016/j.device.2024.100646 (DOI from project notes, page not opened); https://arxiv.org/abs/2303.09861 [A]
2. Xie et al., Soft Robotics 7(5):639-648, 2020. https://doi.org/10.1089/soro.2019.0082 ; abstract read through Europe PMC (PMID 32096693) [A]. Attach-wrap-carry-release description: https://techxplore.com/news/2020-02-octopus-inspired-robot-wide-range.pdf [S]
3. Mazzolai et al., Adv. Intell. Syst. 2019. https://d-nb.info/1263500676/34 ; https://www.advancedsciencenews.com/mimicking-the-motions-of-the-multitalented-octopus/ [S, not verified]
4. Xie et al., Sci. Robot. 8(84) eadh7852, 2023. https://doi.org/10.1126/scirobotics.adh7852 ; abstract through Europe PMC (PMID 38019929) [A]
5. Del Dottore et al., Nature Machine Intelligence, 2026 (published 12 May 2026). https://www.eurekalert.org/news-releases/1131194 [P]; https://www.asme.org/topics-resources/content/octopus-inspired-robot-gets-a-better-grip [S]
6. Embodied Snap, arXiv 2609.22926, Sept 2026. https://arxiv.org/abs/2609.22926 [A]
7. Octopus-inspired two-segment pneumatic manipulator with passive suction cups, Biomimetics 11(8):558, Aug 2026. https://www.mdpi.com/2313-7673/11/8/558 [A]
8. van Veggel et al., Adv. Sci. 11(30) e2400806, 2024. https://doi.org/10.1002/advs.202400806 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC11321698/ [A]
9. Hao et al., multimodal enveloping soft gripper. https://arxiv.org/abs/1912.06753 [A]; https://ieeexplore.ieee.org/document/9200339 [S]
10. Datta, Jin, Lin, Cao, arXiv 2606.26188, June 2026. https://arxiv.org/abs/2606.26188 [A]
11. Mahler et al., Dex-Net 3.0, ICRA 2018. https://arxiv.org/abs/1709.06670 [A]
12. Lee et al., Smart Suction Cup haptic search, IEEE T-RO. https://arxiv.org/abs/2309.07360 [A]; https://doi.org/10.1109/TRO.2023.3331063
13. Stiffness-tunable sucker, arXiv 2210.14818, 2022. https://arxiv.org/abs/2210.14818 [A]; venue not checked
14. Compliant suction gripper with deployment and retraction, arXiv 2211.16090. https://arxiv.org/abs/2211.16090 [A]; RA-L DOI https://doi.org/10.1109/LRA.2023.3238903 [S]
15. Kessens, self-sealing suction technology, PhD thesis, Univ. Maryland, 2018. https://drum.lib.umd.edu/items/8ee8b6af-0c3e-4f29-bae7-c6f5969d3952/full [A]; Kessens and Desai, ICRA 2010: http://vigir.missouri.edu/~gdesouza/Research/Conference_CDs/IEEE_ICRA_2010/data/papers/1679.pdf [S]
16. Unified multi-dynamics framework for tendon-driven continuum robots (Spirob), arXiv 2511.18088. https://arxiv.org/abs/2511.18088 [A]
17. SpiRobs Toolkit tutorial, IROS 2026. https://sites.google.com/view/spirobs-toolkit [A]
18. Grasping by spiraling: elephant movements with rigid-soft robot synergy, arXiv 2504.01507. https://arxiv.org/abs/2504.01507 [S]
19. Contact-aware predictive control of a logarithmic-spiral soft gripper, MDPI Robotics 15:153, 2026. https://mdpi-res.com/d_attachment/robotics/robotics-15-00153/article_deploy/robotics-15-00153.pdf [S]
20. Wu et al., glowing sucker octopus-inspired soft gripper, Adv. Sci. 9(17) e2104382, 2022. https://doi.org/10.1002/advs.202104382 [M]
21. Song, Drotlef, Son, Koivikko, Sitti, adaptive self-sealing suction-based soft robotic gripper, Adv. Sci. 8(17) e2100641, 2021. https://doi.org/10.1002/advs.202100641 [M]
22. Octopus-inspired suction cup array for versatile grasping operations, IEEE RA-L 2023. https://ieeexplore.ieee.org/document/10087352 [S; page opened but returned no readable content]
23. Self-sealing suction cups on the FLEXotendon Glove-II exoskeleton. https://ieeexplore.ieee.org/document/8957292 [S]
24. Self-closing valves, Fluid Power Journal. https://fluidpowerjournal.com/self-closing-valves/ [S; page returned 403]
25. Vacuforce white paper on self-closing valves. https://vacuforce.com/whitepapers/Vacuforce_Learn_Vacuum_Edition_35.pdf [S]
26. Spring loaded suction cup array gripper, US10279456B2. https://patents.google.com/patent/US10279456B2/en [S]
27. Bioinspired hybrid robotic gripper for multi-mode robust grasping, IEEE 2023. https://ieeexplore.ieee.org/document/10247645 [S]
28. OpenSpiRobs toolkit. https://github.com/ZhanchiWang/Open-Spiral-Robots (local copy of the README read)

Content from these sources was paraphrased for compliance with licensing restrictions; no passage longer than 30 words is quoted.
