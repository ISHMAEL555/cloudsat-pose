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
- Synthetic tuning with revision 6 (`tuning_7d_r6_syn_*`, 5fe2b6e): 30/30 nominal HOLD; faults all safe
  aborts; long fault 5/5 HOLD, none adopted. NIS bound 13.7 into the 7d scenarios.

- Tag `phase7d-tuning` (d55c86c). Held-out Monte Carlo 10000-10849 run from it (16 Nov 08:25-10:37 UTC,
  `mc_7d_*`): FDIR-03 fails in every nominal set, two keep-out entries, CTL-01 above 2 deg in 218 of 468
  HOLD runs (note 20 table). Kept as revision 6's result. The rendered stage was stopped at 10:41, unread.
- Revision 7 (note 20): fix 1, degraded frames count for vision loss (d924d9b, a bug against 4.2); fix 2,
  the abort burn's attitude chosen by a linear program when a thruster is valved off (this commit).

## Next

1. Synthetic tuning rerun with revision 7 (scratchpad `chain_7d_r7.sh`, `tuning_7d_r7_syn_*`), NIS-bound
   rule on it; tag `phase7d-tuning-r7`.
2. Held-out campaign from that tag (scratchpad `heldout_7d_r7.sh`): Monte Carlo 11000-11849
   (`mc_7d_r7_*`), then the rendered verification 7500-7519, 7600-7603.
3. PERF-01 with the C++ filter; `docs/gnc_7d_results.md` (revisions 6 and 7), end-of-7d review; Phase 7
   report and animation.
