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

## Next

1. Regression on 7010-7054 with the 7e scenarios; tag `phase7e-tuning`.
2. Held-out Monte Carlo 13000-13849, rendered 7800-7819 and 7900-7903, PERF-01 on 7702 and 7703 with the
   C++ backend.
3. Results and the end-of-7e review.
