# Phase 7d progress

Branch `phase7d-gnc-fdir`, from the closed 7c (6582c3d). Resume rule: on "continue", check that the
last commit on the branch matches the "Done" list below, then carry on with "In progress".

## Done

- Design note `docs/gnc_7d_design.md`, revision 1 written and reviewed (delegated to Claude,
  2026-11-15): revision 2, decisions in section 15.

## In progress

- Committed (full suite 533 on the dev branch, merged as 3ae0eed): the 7d code (0edfb54, 8289bdb, 2dd214d,
  06c1704); report_7d, Monte Carlo scenario generator, random abort trigger, generator revision 4
  (note 17: field validation fails on dropout lengths at spin 0 and back-lit; rows marked not validated).
- Degraded measurement qualified (987 frames, NEES 2.84, boresight 2.0%).
- Rendered tuning 7000-7005 done (06c1704): 4 of 6 HOLD, 7003 and 7005 abort on measurement rejection.
  Note revision 5 (section 18): guarded MEKF restart, no rejection abort with it, NIS window on accepted
  frames; `tests/test_guarded_restart.py`.
- MEKF refit replay `gnc/tune_7d.py` (parallel), log `results/gnc/tune_7d.log`.

## Next

1. Refit values into the 7d scenarios' `nav.mekf.overrides`; full suite; commit.
2. Rendered tuning reruns of 7000-7005 with revision 5 and the refit (`tuning_7d_r5_*`), from a clean
   tree; synthetic tuning 7010-7049 on the field (`make_7d_mc_scenarios` first).
3. NIS bound from the reruns and the synthetic tuning (smallest bound with no trigger); tag `phase7d-tuning`.
4. Monte Carlo (10000-10849) and rendered verification (7500-7519, 7600-7603) from the clean tag.
5. PERF-01 with the C++ filter; `docs/gnc_7d_results.md`, end-of-7d review; Phase 7 report and animation.
