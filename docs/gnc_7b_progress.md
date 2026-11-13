# Phase 7b progress

Branch `phase7b-gnc-filter`, from the 7a baseline 68dd884. Resume rule: on "continue", check that
the last commit on the branch matches the "Done" list below, then carry on with "In progress".

## Done

- Design note `docs/gnc_7b_design.md`, revision 1, with the measured error model from the Phase 4
  val set (per-axis, range, lighting, orientation dependence) and the Phase 5/6 sequences.
- Revision 2: the review (delegated to Claude on 2026-11-13), decisions 1 to 8 recorded in
  section 10 with the findings (MEKF known input, pre-guard output, R partition, back-lit R,
  long fault in its own scenario, quiet window, range bias not observable).

## In progress

- Step 1: `configs/gnc/errors.yaml` and `gnc/measurement_model.py` with tests.

## Next

2. `gnc/cw_ekf.py` with tests.
3. Optional known acceleration input in `filter/mekf.py` and `filter/mekf_gm.py` (default zero).
4. `gnc/navigation.py` with both filters and the guard; `configs/gnc/nav.yaml`; sim wiring.
5. `gnc/pulses.py`, `vehicle.yaml` t_min, the quiet window; the thruster-only pointing check.
6. `gnc/consistency.py` (NEES, NIS).
7. Monte Carlo seed sets, per-run error series, 7b scenario files.
8. Tuning on seeds 1000-1019, tagged commit.
9. Held-out runs 2000-2049, forced back-lit 3000-3019, f_o sweep, fault scenarios, results page,
   7a comparison, architecture diagram.
