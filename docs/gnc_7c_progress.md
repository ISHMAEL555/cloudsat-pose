# Phase 7c progress

Branch `phase7c-gnc-vision`, from the closed 7b (ab05ae3, reviewed baseline tag `phase7b-reviewed`).
Resume rule: on "continue", check that the last commit on the branch matches the "Done" list below,
then carry on with "In progress".

## Done

- 7b closed: end-of-7b review (delegated to Claude) recorded at the top of `docs/gnc_7b_results.md`,
  its changes verified on fresh seeds.
- Design note `docs/gnc_7c_design.md`, revision 1, with measured inputs: render cost (GPU denoising
  0.18 s per frame, image-equivalent to the training renderer), perception against range (pose lost
  beyond about 55 m with the frozen weights), Sun motion and eclipse geometry.

- Review of the note (delegated to Claude, 2026-11-14): revision 2, decisions in section 11
  (A: from 30 m; renderer approved with GNC-SW-03; start range by rule, capped at 40 m).

- Steps 1 and 2: `gnc/lighting.py` (Sun in N from beta and phase, cylindrical eclipse, back-lit
  cone, sunlit start window), `gnc/perception.py` (cached Blender scene and YOLO model per process,
  the training data's image path, frozen PnP, back-lit R, per-stage timing), `configs/gnc/perception.yaml`,
  `gnc/perception_bench.py`, navigation and sim wiring (`measurements: rendered`), 7c scenarios and
  their synthetic twins, `gnc/error_model_7c.py` (estimators checked on the 7b generator).
  Results: GNC-SW-03 passes (keypoint difference 0.015 px median, 0.2 allowed); the 200-frame range
  sweep sets the start range rule to 35 m (40 m: 5.5% gross), scenarios start at 30 m; a rendered
  40 s run costs 0.29 s per step, GNC-PERF-01 17 ms mean, 34 ms worst. Finding: back-lit on the
  V-bar from behind happens only just after eclipse exit, so the back-lit scenario is back-lit in
  INIT and the approach (16-775 s), not at HOLD entry. Full suite 457 passed (rendered tests local).

- Step 3: tuning runs 6000-6005 and twins, rule split (note 12, 12.1), CW EKF re-tuned by replay,
  lock-out restart from the MEKF position (12.2); tagged `phase7c-tuning` (e723f5d).
- Step 4: held-out campaign from the clean tag (2026-11-14 13:08 to 2026-11-15 03:21 UTC): 28 rendered
  runs and 28 synthetic twins, full seed plan (cost rule not triggered).
- Step 5: `docs/gnc_7c_results.md` with the end-of-7c review (delegated to Claude): 21 of 24 rendered
  runs reached HOLD, 0 violations, 3 false aborts (two 35-38 s spin-0 dropouts, one PnP flip run);
  NAV-02 (spin 2), NAV-03, NAV-04, NAV-05 and the false-abort rate fail on rendered data; the measured
  error model (tau 11-30 s, 87-98% correlated) goes to 7d. Architecture diagram updated.

## In progress

- Single-process timing run (seed 6400, spin 2, worktree ../cloudsat-pose-7c) for PERF-01's worst
  frame without four renders sharing the PC; its result goes into the timing section of the results.

## Next

1. Close 7c with the timing result; tag `phase7c-reviewed`.
2. 7d on its own branch: design note first (FDIR from the 7c failures, measured error model for the
   Monte Carlo, degraded measurement with 4-5 keypoints, C++ filter), review delegated.

## Automated chain (unattended, scratchpad chain_7c.sh)

- Tuning runs finished (spin 0: 6000-6002; spin 2: 6003-6005 rerun under the split vision-loss rule, the first set kept as evidence); analysis branch merged (rule split abb7432); CW EKF re-tuned on the rendered tuning runs by
  the 7b rule (`results/figures/gnc_7c/tuning_cw_table.md`), written as a `nav:` override into every 7c
  scenario; error-model table of the tuning runs in `results/figures/gnc_7c/error_model_tuning.md`.
  Tagged `phase7c-tuning`. Held-out campaign (6100-6119, 6200-6203, 6300-6303, then synthetic twins)
  launched from a clean tree; log `results/gnc/heldout_7c.log`.
