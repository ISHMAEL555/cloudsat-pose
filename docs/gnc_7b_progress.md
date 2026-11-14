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

- Step 5: `gnc/pulses.py` (accumulator, quiet window), `vehicle.yaml` t_min 20 ms (applied per
  scenario, `min_on_time: true`), `gnc.yaml` quiet window 10 s from 60 s into HOLD, the mode
  manager remembers a calibration (7a never meets it). Thruster-only pointing check: nominal with
  pulses and perfect nav 0.45 deg max (0.14 deg steady limit cycle); filters in the loop, tuning
  seed 1000, 0.28 deg (spin 0) and 0.27 deg (spin 2) against 2 deg: **pass, 7b continues**.
- Step 6: `gnc/consistency.py` (ensemble NEES / NIS, Clopper-Pearson), `gnc/tune_7b.py` (offline
  replay of the CW EKF, exact to 1e-9, selection rule fixed in its docstring), `gnc/plots_7b.py`,
  Monte Carlo driver keeps the nav summary and runs BLAS single-threaded, the 7b scenario files.
  First look (seed 1000): along-track velocity error 41 mm/s p99.7 in the first 100 s at 100 m,
  under 2.3 mm/s after 300 s; spin rate 0.39 deg/s RMS (NAV-03 fails as predicted). Full suite
  424 passed.

- Decision 7: the Euler-propagation MEKF built (`filter/mekf_gm.propagate_euler`, off by default)
  and run as a shadow beside the frozen filter; abort velocity errors and fault timing in the
  summary; `gnc/report_7b.py` aggregates the requirement rows.
- Steps 7 and 8: 40 tuning runs (seeds 1000-1019, spin 0 and 2, commit 873260b, clean). CW EKF
  lock-out found (fraction 0.8, tau >= 10 s: one early rejection, then every frame rejected) and
  fixed with a lock-out guard (restart after 20 MEKF-accepted frames fail the CW gate), also in
  the replay. Grid of 48 by replay; the rule chose q_v 1e-9, fraction 0.6, tau 10 s: mean NEES 5.0
  (15.8 with the rev 2 values), 0 CW restarts. Along-track velocity p99.7 pooled 22.7 mm/s for
  every candidate (22-29), not a tuning matter (cause found later: the CW EKF's convergence in its
  first 200 s, see step 9; first attributed to the orientation field, which the f_o sweep refuted). Table in
  `results/figures/gnc_7b/tuning_table.md`. Full suite 430 passed. Tagged `phase7b-tuning`.

- Step 9a: held-out campaign at the tag (350 runs: spin 0 and 2 x 50, back-lit 20, f_o sweep 150,
  aborts 40, faults 40). Findings: (1) guidance used an infeasible QP iterate (2e9 m/s^2) when a
  back-lit velocity estimate exceeded the hard 0.15 m/s speed bound, and warm-started from it: 2 runs
  of ~470, one lost the target; (2) back-lit frames with the nominal R make the MEKF gate reject 22% of
  clean frames: 10 of 20 back-lit runs abort on vision loss; (3) the quiet window equals the 10 s
  calibration time: 15 of 19 HOLD aborts calibrated; (4) NAV-06 pooled fails from the CW EKF's
  convergence in its first 200 s (66 mm/s p99.7 in the first 100 s, <= 2.2 mm/s after 200 s, tuning
  seeds replay); the f_o sweep shows the field adds only 25 -> 30 mm/s. Every held-out run is flagged
  dirty: analysis files were edited during the campaign; the simulated code equals the tag.
- Step 9b: fixes for (1) soft speed bound and solver-status check with cold retry and fallback,
  (3) 10.5 s quiet window, and an option (off) for (2): lighting-aware R. 7a regression unchanged.
  Full suite 434 passed. Tagged `phase7b-fixes`.

- Step 9c: confirmation on fresh seeds (160 runs at 42bfcb1, clean): no QP failure, 19 of 19 HOLD
  aborts calibrated, lighting-aware R takes back-lit from 12 to 20 of 20 reaching HOLD.
- Step 10: 7b regression (`scenario_7b_regression.yaml`, `tests/test_sim_7b.py`), figures in
  `results/figures/gnc_7b/`, results page `docs/gnc_7b_results.md`, design note rev 2.2
  (section 10.2), CI test list extended.

- End-of-7b review (delegated to Claude, 2026-11-14): D1 Euler MEKF operational (q_omega 6e-7 chosen on
  tuning seeds by `gnc/tune_7b_mekf.py`), D2 navigation convergence gate in INIT, D3 back-lit R to
  the filters, D4 NAV-04 partial accepted, D5 fixes accepted. Commit 05aaac2, tag `phase7b-reviewed`,
  verified on fresh seeds 5000-5049 / 5100-5119 (140 runs): NAV-06 passes (1.0-1.4 mm/s), NAV-02
  passes, 119 of 120 guided runs reach HOLD; NAV-03 fails by 2-56%. Recorded at the top of
  `docs/gnc_7b_results.md`.

## In progress

- Nothing: **7b is closed.** 7c (vision in the loop) starts on branch `phase7c-gnc-vision`.

## Earlier plan (kept for the record)

1. Held-out runs 2000-2049, forced back-lit 3000-3019, f_o sweep, fault scenarios, results page,
   7a comparison, architecture diagram.
