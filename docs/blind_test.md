# Blind repeat of the final plate test (pre-registration)

Written and pushed on 2026-12-20, before any of the plates below was
simulated. The results will be appended under "Results"; nothing above that
heading is changed after the run. The git history shows the order: the commit
that adds this file and `blind_test.py` comes before the results.

## Why

The final plate test of `t60` and `t60d_v2` (`README.md`, result 2) used 192
plates of seed 2027. Both retry thresholds ("retry while fewer than 2 / fewer
than 3 cups have sealed") were run on those plates on 2026-12-14. On
2026-12-18 the threshold of each arm was chosen on the development plates
(seed 7) by a rule written down before those development runs. But the
seed-2027 results of both thresholds were already known when the rule was
written. So the reported seed-2027 numbers are not a blind test of the chosen
settings.

## What is run

`blind_test.py`, not changed after this commit:

- 192 new plates, `flat_grasp.plates(192, 2028, ...)`. Seed 2028 has not been
  used before: it appears in no script and no result file (checked with
  `git grep` and in `build/`).
- The final conditions of `final_test.py` (`flat_cfg`): active cups with the
  FEM calibration v2, a shared vacuum line with 0.15 mm orifices, rim check,
  arm gravity, joints with torsion springs of 1.4× their bending stiffness,
  arm friction 0.7, slip measured relative to the sealed cups, a 0.6 s press,
  timestep 0.2 ms. The pull stops at 40 N; the runs that reach 40 N are rerun
  with a 100 N cap.
- `t60`: layout `t60`, counter-tension 9 N, retry while fewer than 3 cups have
  sealed.
- `t60d_v2`: layout `t60d_v2`, counter-tension 6 N, retry while fewer than 2
  cups have sealed.
- Strategy: compliant wrist (0.02 N·m/rad, ±15°) that locks once 2 cups have
  sealed; attempts at 0, +3, −3, +6, −6° relative to the first press;
  misalignment −6, 0, +6°.
- Baselines: no cups and the rigid single try, both aligned.
- Both retry thresholds are recorded (they come from the same attempts). The
  other threshold is reported as secondary and is not used for any choice.

The layouts, counter-tensions and retry thresholds are not changed because of
these results.

## Analysis

1. The results replace the seed-2027 numbers of `t60` and `t60d_v2` as the
   final plate test in `README.md` and in the protocol
   (`experiments/README.md`), whatever they are. The seed-2027 numbers stay in
   `docs/history.md`.
2. Selection-bias check (primary). For each arm: the mean pick rate over −6, 0
   and +6° with its own retry threshold, seed 2028 minus seed 2027, with a
   95 % percentile interval from a bootstrap over plates (10 000 resamples per
   seed, independent; a plate keeps its three errors; generator seed 0). If the
   whole interval lies below zero, the seed-2027 pick rates were optimistic,
   and the README says so.
3. Also reported, without a test: the pick rate, mean pull-off (40 N cap) and
   number of attempts at each error; the aligned single try with the 40 N and
   the 100 N cap, and its mean without the shear pulls towards the base; the
   no-cups baseline; the other retry threshold; the mean of
   log(pull-off + 0.1 N) over the three errors against seed 2027, with a
   bootstrap interval as in 2.

Commands:

```bash
python blind_test.py run --arm t60 --budget 1200        # repeat until it prints "done"
python blind_test.py run --arm t60d_v2 --budget 1200
python blind_test.py report
```

## Results
