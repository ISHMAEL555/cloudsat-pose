# Phase 7e progress (revision 8)

Branch `phase7e-gnc-r8`, from `main` at 3942840. Design note: `docs/gnc_7e_design.md`. Times in UTC.

## Done

- 17 Nov: diagnosis of the revision-7 Monte Carlo (`gnc/restart_diagnosis_7e.py`); design note
  revision 1 with the delegated review (section 11). Commit c6854b9.
- 17 Nov: the restart variants R7 / V1 / V2 (note 3), `--nav-override`. Commit 632415d.
- 17 Nov 08:03: tuning campaign V1, V2-50, V2-150 on 11000-11499 started from the worktree
  `../cloudsat-pose-7e` at 632415d (log `results/gnc/tune_7e.log`).
- 17 Nov: variant A (accelerometer input while thrusters fire, note 3.4); the abort stall rule and the
  delivered delta-v booking (note 12.1, which replaces 4.1 after a traced rerun of 11569); the C++
  backend (`cpp/nav/capi.cpp`, `gnc/cpp_nav.py`, `nav.backend`), equal to numpy to 2e-13 in the loop.
  Design note revision 2 (section 12).
- 17 Nov 11:15: first V2-50 runs (incomplete code, kept as record): 14 aborts in 500. Chain stopped
  before V2-150. Note revision 3 (section 13): the streak rule in the MEKF search. Commits f37d81c
  (stall rule, delivered booking, variant A, C++ backend) and a7fb1a4 (search streak; suite 639).
- 17 Nov 11:44: V2-50 and V2-150 rerun from the worktree at a7fb1a4 (`tune_7e_v2s_*`); stopped at 12:34 on two
  defects (note 13), results not used. Commit d0d311f.
- 17 Nov 12:56-15:53: V2-50 and V2-150 rerun at d0d311f (`tune_7e_v2f_*`). Selection (note 14): **V2-150**,
  7 aborts not scripted and 4 GUI-02 failures in 500.
- 17 Nov 15:55-17:15: variant A against V2-150 (`tune_7e_a_*`). It fixes stuck-off (50/50 isolated, no corridor run)
  but fails the rule on spin 0 (GUI-02 3 -> 19): not adopted, campaign stopped (note 14).
- 17 Nov: frozen 7e scenarios (`gnc/make_7e_scenarios.py`, scenario `gnc:` block in `gnc/config.py`).
- 17 Nov 17:28-17:38: regression 7010-7054, 43/45 same, 7046/7047 better by the intended mechanism. Commit 93b9698,
  tag `phase7e-tuning`.
- 17 Nov 17:38 to 18 Nov: held-out chain from the worktree at the tag (`results/gnc/chain_7e.log`). Monte Carlo done
  19:54: FDIR-03 passes in all nominal sets (1/200, 1/200, 1/100), no keep-out entry in 850.
- 18 Nov: note 15, the HOLD timer cut aborts short (40 held-out runs). Fixed in 1f81f64. The affected sets are rerun
  into `*_r2` after the rendered stage (`scratchpad rerun_7e_r2.sh`, prefix check).

- 18 Nov 11:50: rendered stage done (24 runs): 23 reach HOLD, 7809 aborts on vision loss; GUI-02 over in 7804
  (0.51 m) and 7807 (0.64 m). No keep-out or corridor violation.
- 18 Nov 11:50-13:50: note-15 reruns from the worktree at 1f81f64 (`mc_7e_abort_r2`, `mc_7e_fault_stuck_off_r2`,
  `heldout_7e_spin0_r2`). Prefix check: all 251 runs equal their first run up to its last row; 41 run longer.
  With the reruns: FDIR-05 75 of 83 (the 8 others end on the stall rule), all 210 other aborts deliver; NAV-07
  120 restarts, p99 6.8 mm/s, max 11.6 (5 over 5 mm/s).
- 18 Nov 13:51: tests/test_sim_7c.py on the idle PC: 3 passed (the PERF bound included).
- 18 Nov 13:55-15:38: PERF-01 (7702 CPU hold, 7703 GPU spin 2, C++ backend, one process, worktree at 1f81f64):
  worst frame 91.2 / 94.1 ms, passes.
- 18 Nov: requirement rows (`gnc.report_7d` over the 7e sets, `results/gnc/requirements_7e.json`), results and the
  end-of-7e review (`docs/gnc_7e_results.md`). 7e closed as measured: FDIR-03 and PERF-01 pass; NAV-07, FDIR-05 and
  stuck-off FDIR-04 fail (decisions 4-6).

## Next

Nothing in 7e. Proposals for later are in the results' "Proposed next". Merging to `main` and pushing wait for the owner.
