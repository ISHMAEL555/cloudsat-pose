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
- Revision 5 (b7395c8, note 18): guarded MEKF restart, no rejection abort with it, NIS window on accepted
  frames, MEKF refit tau 3 s / f 0.8. Reruns `tuning_7d_r5_*` (chain_7d_r5, 15 Nov): rendered 6/6 HOLD;
  synthetic spin 0 10/10, spin 2 10/10, back-lit 9/10, stuck-on 4/5, stuck-off 1/5 HOLD.
- Long-fault Monte Carlo set, NIS-bound tool, long-fault report row (2e74ff8, merged).
- Revision 6 (note 19), found on the synthetic tuning runs: the misalignment term in the thruster
  monitor (5 false isolations), abort on thruster isolation (eleven thrusters cannot hold: one pure force
  direction and one torque sign lost), unknown thrust dragging both filters (limitation, proposal only).
  The ten fault seeds rerun from the working tree: every isolation correct, every run a safe abort.

## Next

1. Synthetic tuning with revision 6 (`tuning_7d_r6_syn_*`, 7010-7054 incl. the long-fault set), from the
   clean commit; the rendered reruns `tuning_7d_r5_*` stand (note 19, finding 1).
2. NIS bound from `tuning_7d_r5_spin0/2` and the r6 synthetic sets (`python -m gnc.nis_bound_7d`), into
   the 7d scenarios' fdir override, `make_7d_mc_scenarios`; full suite; commit; tag `phase7d-tuning`.
3. Monte Carlo (10000-10849) and rendered verification (7500-7519, 7600-7603) from the clean tag
   (scratchpad `heldout_7d.sh`).
4. PERF-01 with the C++ filter; `docs/gnc_7d_results.md`, end-of-7d review; Phase 7 report and animation.
