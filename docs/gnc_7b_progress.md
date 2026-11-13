# Phase 7b progress

Branch `phase7b-gnc-filter`, from the 7a baseline 68dd884. Resume rule: on "continue", check that
the last commit on the branch matches the "Done" list below, then carry on with "In progress".

## Done

- Design note `docs/gnc_7b_design.md`, revision 1, with the measured error model from the Phase 4
  val set (per-axis, range, lighting, orientation dependence) and the Phase 5/6 sequences.
- Revision 2: the review (delegated to Claude on 2026-11-13), decisions 1 to 8 recorded in
  section 10 with the findings (MEKF known input, pre-guard output, R partition, back-lit R,
  long fault in its own scenario, quiet window, range bias not observable).

- Step 1: `configs/gnc/errors.yaml`, `gnc/measurement_model.py`, `tests/test_measurement_model.py`
  (15 tests). Finding: sampled like val (10-40 m, anywhere in the frame) the generator gives
  boresight 1.55%, lateral 0.33 / 0.26%, attitude 2.63 deg against the table's 1.72 / 0.35 / 0.27 /
  3.21; on the boresight at 13 m the lateral fraction is 0.19%, because val's lateral error carries
  the range error times the off-axis angle. `gnc/config.py` loads errors.yaml and nav.yaml.

  Correction: the step-1 commit message says "395 passed"; that run stopped at the first failure
  (an uncommitted CW EKF test). The first complete run over step 1 gave 401 passed.
- Steps 2 and 3: `gnc/cw_ekf.py` (9 states, exact CW, Gauss-Markov position error, 3-dof gate) with
  `tests/test_cw_ekf.py` (6 tests incl. a 400-run NEES check); optional known acceleration in
  `filter/mekf.py` and `filter/mekf_gm.py`, zero by default, covariance untouched (2 tests).
  Full suite 403 passed.

- Step 4: `gnc/navigation.py` (MEKF with the known input incl. rotating-frame terms, CW EKF with
  the range-bias consider state, guard, restart, pre-start fallback), `configs/gnc/nav.yaml`
  (MEKF constants read from configs/final.yaml), sim wiring (scenario `navigation: filter`), log
  columns for the offline replay, navigation summary; `tests/test_navigation.py` (7 tests incl.
  the vision-loss abort on the 15th rejected frame). Note rev 2.1 (section 10.1): consider state
  instead of R inflation, 15-frame burst as a fault scenario. Full suite 411 passed; the 7a
  regression reproduces (draw order kept).

## In progress

- Step 5: `gnc/pulses.py`, `vehicle.yaml` t_min, the quiet window; the thruster-only pointing check.

## Next

5. `gnc/pulses.py`, `vehicle.yaml` t_min, the quiet window; the thruster-only pointing check.
6. `gnc/consistency.py` (NEES, NIS).
7. Monte Carlo seed sets, per-run error series, 7b scenario files.
8. Tuning on seeds 1000-1019, tagged commit.
9. Held-out runs 2000-2049, forced back-lit 3000-3019, f_o sweep, fault scenarios, results page,
   7a comparison, architecture diagram.
