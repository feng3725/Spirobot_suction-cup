# Draft issue for ZhanchiWang/Open-Spiral-Robots (not filed)

**Title:** MuJoCo export: positive tendon control pushes the cable (actuator sign)

**Body:**

`design-tool/xml_generator.py` writes each cable as a `<motor>` on a spatial
tendon with `gear="50"` and, by default, `ctrlrange="-1 1"`. The comment above
it says "positive = shorten tendon". In MuJoCo a positive actuator force on a
tendon acts to lengthen it, so a positive control value pushes the cable.

How to see it (two-cable default design, hinge joints, limits ±30°):

1. Export the XML and set `ctrl[0] = 1` (tendon 1). The joints rotate past
   their ±30° limits, up to about 88°.
2. Set `ctrl[0] = -1`. The arm curls towards tendon 1 and the joints approach
   −30°, which is the expected cable-pulling behaviour.

Possible fixes: write `gear="-50"` with `ctrlrange="0 1"` (a cable can only
pull), or keep the gear and document that negative control pulls. The
`tendon_configs` "ctrl_lo / ctrl_hi" defaults would need the same change.

Tested with MuJoCo 4.1.0 and the repository as of 2026-12-07.
