# Draft issue for ZhanchiWang/Open-Spiral-Robots (not filed)

Filing it through the GitHub API was refused (HTTP 403), so it has to be
posted by hand on https://github.com/ZhanchiWang/Open-Spiral-Robots/issues.
Copy the title and the body below.

**Title:** MuJoCo export: positive tendon control pushes the cable (actuator sign)

**Body:**

`design-tool/xml_generator.py` writes each cable as a `<motor>` on a spatial
tendon with `gear="50"` and, by default, `ctrlrange="-1 1"` (the
`tendon_configs` defaults `gear` 50, `ctrl_lo` -1, `ctrl_hi` 1, lines 57-59).
The comment above the motor (line 350) says "positive = shorten tendon". In MuJoCo a positive actuator force on a
tendon acts to lengthen it, so a positive control value pushes the cable.

How to see it (two-cable default design, hinge joints, limits ±30°):

1. Export the XML and set `ctrl[0] = 1` (tendon 1). Tendon 1 gets 188 mm
   longer and the joints rotate past their ±30° limits, up to 89°.
2. Set `ctrl[0] = -1`. Tendon 1 gets 148 mm shorter, the arm curls towards
   it and the joints approach −30°, which is the expected cable-pulling
   behaviour.

Possible fixes: write `gear="-50"` with `ctrlrange="0 1"` (a cable can only
pull), or keep the gear and document that negative control pulls. The
`tendon_configs` "ctrl_lo / ctrl_hi" defaults would need the same change.

Tested with MuJoCo 4.1.0 on the repository as of 2026-12-07, and again on
2026-12-23 at commit 731eba4 (main), with the default design, gravity off
and the exported actuators, 3 s per run.
