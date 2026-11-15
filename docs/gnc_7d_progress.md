# Phase 7d progress

Branch `phase7d-gnc-fdir`, from the closed 7c (6582c3d). Resume rule: on "continue", check that the
last commit on the branch matches the "Done" list below, then carry on with "In progress".

## Done

- Design note `docs/gnc_7d_design.md`, revision 1 written and reviewed (delegated to Claude,
  2026-11-15): revision 2, decisions in section 15.

## In progress

- Committed and tested (full suite 529): the 7d code of step 1-3 (0edfb54, 8289bdb and the next commit):
  view sweep, field, generator and fit tools; degraded measurement (rendered and generator) with its
  qualification tool `gnc/degraded_qualify.py`; disagreement flag with the CW EKF as arbiter; flip
  hypothesis; NIS window; thruster isolation with latch valves; attitude knowledge; torque observer;
  inertia and misalignment dispersions; MEKF replay inputs in the 7d logs and the refit tool
  `gnc/tune_7d.py` (replay checked against the live filter: NEES 4.26 / 4.26, attitude 1.17 / 1.17 deg);
  `gnc/nav_diagnostics.py` and `gnc/summary.py` split out (500-line rule); C++ filter (GNC-SW-01).
- Running: the view sweep (48 000 frames, started 05:18 UTC, `results/gnc/view_sweep.log`), then the
  scratchpad chain `chain_7d.sh` (log `results/gnc/chain_7d.log`): field build, fit, validation,
  degraded qualification, and, if it passes and the tree is clean, the rendered tuning runs 7000-7005.

## Next

1. View sweep (about 2 h), field build, fit and validation.
2. Degraded-mode qualification on the sweep frames with 4-5 confident keypoints.
3. Wire `fdir_nav` and the degraded mode into `gnc/navigation.py`; NIS divergence and thruster faults
   in `gnc/fdir.py`; `gnc/attitude_knowledge.py`; tests per rule.
4. Rendered tuning 7000-7005, replay tuning, tag `phase7d-tuning`.
5. Monte Carlo (10000-10849) and rendered verification (7500-7519, 7600-7603) from the clean tag.
6. PERF-01 with the C++ filter; `docs/gnc_7d_results.md`, end-of-7d review; Phase 7 report and animation.
