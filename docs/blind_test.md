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

Added after the run. The pre-registration above (commit a58d9d7) was pushed to
GitHub at 13:54:15 UTC on 2026-12-20 (GitHub records it as the creation of the
branch `blind-test`). The first chunk (no cups, 48 s) finished at 13:55:13, so
it started after the push; the last chunk finished at 15:03:11. Every result
file records commit a58d9d7 and no change to the tracked code, layouts or
calibrations. `blind_test.py` is unchanged.

**Primary check: mean pick rate over −6 / 0 / +6° with the arm's own retry threshold**

| Arm | Seed 2028 (blind) | Seed 2027 | Difference, 95 % bootstrap interval |
|---|---|---|---|
| `t60`, retry while fewer than 3 sealed | 0.957 | 0.953 | +0.003 [−0.019, +0.026] |
| `t60d_v2`, retry while fewer than 2 sealed | 0.965 | 0.955 | +0.010 [−0.010, +0.033] |

Neither interval lies below zero: the seed-2027 pick rates were not
optimistic. Mean of log(pull-off + 0.1 N) over the three errors, seed 2028
minus seed 2027: `t60` +0.018 [−0.163, +0.195], `t60d_v2` +0.023
[−0.148, +0.195].

**All numbers.** 192 plates per seed; picked / mean pull-off with the 40 N cap / mean attempts.

| | `t60`, seed 2028 | `t60`, seed 2027 | `t60d_v2`, seed 2028 | `t60d_v2`, seed 2027 |
|---|---|---|---|---|
| no cups, aligned: picked | 0.00 | 0.00 | 0.00 | 0.00 |
| rigid single try, aligned | 0.99 (190/192) / 17.77 N | 1.00 / 17.63 N | 0.98 (189/192) / 10.14 N | 1.00 / 10.37 N |
| … with the 100 N cap: mean / median / 90th percentile | 19.61 / 16.39 / 28.99 N | 18.97 / 16.55 / 28.66 N | 11.36 / 9.09 / 15.96 N | 11.26 / 9.48 / 15.75 N |
| … without the shear pulls towards the base: mean / median | 16.37 / 15.96 N (159 plates) | 16.68 / 16.54 N (163 plates) | 8.76 / 8.75 N | 9.23 / 9.33 N |
| own threshold, −6° | 0.87 / 16.26 N / 3.25 | 0.86 / 15.99 N / 3.07 | 0.90 / 9.88 N / 1.68 | 0.87 / 9.87 N / 1.78 |
| own threshold, 0° | 1.00 / 17.79 N / 1.71 | 1.00 / 17.46 N / 1.71 | 1.00 / 10.16 N / 1.56 | 1.00 / 10.37 N / 1.66 |
| own threshold, +6° | 1.00 / 15.30 N / 2.05 | 1.00 / 14.75 N / 2.10 | 1.00 / 9.82 N / 1.82 | 0.99 / 9.67 N / 1.96 |
| other threshold (secondary), −6° | 0.97 / 9.57 N / 1.11 | 0.98 / 10.17 N / 1.17 | 0.68 / 6.98 N / 3.26 | 0.67 / 7.79 N / 3.02 |
| other threshold (secondary), 0° | 0.99 / 17.67 N / 1.06 | 1.00 / 17.51 N / 1.06 | 0.97 / 9.98 N / 3.24 | 0.97 / 10.15 N / 2.93 |
| other threshold (secondary), +6° | 0.90 / 12.87 N / 1.18 | 0.91 / 12.17 N / 1.20 | 1.00 / 10.41 N / 3.78 | 0.99 / 10.40 N / 3.47 |

The other threshold is "fewer than 2" for `t60` and "fewer than 3" for
`t60d_v2`. With the 40 N cap, 3–6 % of the pulls reached the cap; with
100 N, 1.6 % (`t60`) and 0.5 % (`t60d_v2`) of the aligned single tries still
did. 33 of the new plates are pulled in shear towards the base (seed 2027: 29).

Following item 1 of the analysis, these numbers replace the seed-2027 numbers
of `t60` and `t60d_v2` in `README.md` (result 2 and the text that cites it)
and in the protocol's C0 table. The layouts, counter-tensions and retry
thresholds are unchanged.
