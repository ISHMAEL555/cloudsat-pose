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
  the abort burn's attitude chosen by a linear program when a thruster is valved off (a249e32).

- Tuning regression with revision 7 (45/45 same outcome, NIS bound 13.7, 46def55); tag `phase7d-tuning-r7`.
- Held-out campaign from that tag (16 Nov 11:26 to 17 Nov 00:12 UTC): Monte Carlo 11000-11849 (`mc_7d_r7_*`),
  rendered 7500-7519 and 7600-7603 (`heldout_7d_*`). Rendered 24/24 HOLD, no abort. Monte Carlo:
  FDIR-03 fails in every nominal set (class B), keep-out entry 11003, CTL-01 fails.
- C++/Python filter timing merged (0b809c9); `docs/gnc_7d_results.md` with the end-of-7d review
  (decision: 7d closed as measured, revision 8 proposed); design note section 21.

- PERF-01 single-process runs (seeds 7700 CPU, 7701 GPU, from 0b809c9) and the C++ filter timing:
  worst frame 145 ms on the CPU (fails as written, Python navigation), C++ filters 10.8 us mean.
- 7d closed by the end-of-7d review (8b0b44e, `docs/gnc_7d_results.md`).
- Phase 7 report `docs/gnc_phase7_report.md`, animation `results/figures/gnc_7d/approach_7510.gif`, README and
  architecture updated (85ae5a8). Tag `phase7d-reviewed`.

## Next

Phase 7 is complete. Open: merging `phase7d-gnc-fdir` to main and pushing (owner's decision); revision 8
(`docs/gnc_7d_results.md`) if a later phase takes it up.
