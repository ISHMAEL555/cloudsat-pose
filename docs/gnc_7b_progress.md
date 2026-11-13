# Phase 7b progress

Branch `phase7b-gnc-filter`, from the 7a baseline 68dd884. Resume rule: on "continue", check that
the last commit on the branch matches the "Done" list below, then carry on with "In progress".

## Done

- Design note `docs/gnc_7b_design.md`, revision 1, with the measured error model from the Phase 4
  val set (per-axis, range, lighting, orientation dependence) and the Phase 5/6 sequences.

## In progress

- Waiting for the review of the design note. No code until it is approved.

## Next

1. `configs/gnc/errors.yaml` and `gnc/measurement_model.py` with tests.
2. `gnc/cw_ekf.py` with tests.
3. `gnc/navigation.py` with both filters and the guard.
4. `gnc/pulses.py`, `vehicle.yaml` t_min.
5. `gnc/consistency.py` (NEES, NIS).
6. Monte Carlo seed sets, per-run error series.
7. Tuning on seeds 1000-1019, tagged commit.
8. Held-out runs 2000-2049 and the forced back-lit set, results page, 7a comparison.
