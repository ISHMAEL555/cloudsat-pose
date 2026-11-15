# Phase 7d progress

Branch `phase7d-gnc-fdir`, from the closed 7c (6582c3d). Resume rule: on "continue", check that the
last commit on the branch matches the "Done" list below, then carry on with "In progress".

## Done

- Design note `docs/gnc_7d_design.md`, revision 1 written and reviewed (delegated to Claude,
  2026-11-15): revision 2, decisions in section 15.

## In progress

- Step 1: `gnc/view_sweep.py` (rendering sweep, tests), `gnc/view_field.py` (field and generator,
  tests), `gnc/view_field_fit.py` (fit on the 7c tuning runs, validation on the 7c held-out runs).
  The sweep starts when the 7c PERF-01 timing runs have finished (they must not share the PC).
- Written ahead, not yet committed: `gnc/pnp_degraded.py` (4.2, 4.3), `gnc/fdir_nav.py` (4.1),
  `cpp/nav/` with `gnc/export_nav_case.py` and `tests/test_cpp_filter.py` (GNC-SW-01: C++ against
  Python 1.4e-14 relative at worst on a 600-step case, gate decisions identical).

## Next

1. View sweep (about 2 h), field build, fit and validation.
2. Degraded-mode qualification on the sweep frames with 4-5 confident keypoints.
3. Wire `fdir_nav` and the degraded mode into `gnc/navigation.py`; NIS divergence and thruster faults
   in `gnc/fdir.py`; `gnc/attitude_knowledge.py`; tests per rule.
4. Rendered tuning 7000-7005, replay tuning, tag `phase7d-tuning`.
5. Monte Carlo (10000-10849) and rendered verification (7500-7519, 7600-7603) from the clean tag.
6. PERF-01 with the C++ filter; `docs/gnc_7d_results.md`, end-of-7d review; Phase 7 report and animation.
