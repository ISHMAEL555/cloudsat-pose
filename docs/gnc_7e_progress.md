# Phase 7e progress (revision 8)

Branch `phase7e-gnc-r8`, from `main` at 3942840. Design note: `docs/gnc_7e_design.md`. Times in UTC.

## Done

- 17 Nov: diagnosis of the revision-7 Monte Carlo (`gnc/restart_diagnosis_7e.py`); design note
  revision 1 with the delegated review (section 11).

## Next

1. `cw_ekf.restart_position` and the restart variants R7, V1, V2-50, V2-150 in `gnc/fdir_nav.py`, with
   the streak limit and the "navigation inconsistency" abort (note 3).
2. The accelerometer input for variant A (note 3.4).
3. `allocation.burn_capability` and the abort choice by capability; the delivered delta-v booking
   (note 4).
4. The C++ C interface, `gnc/cpp_nav.py` and the backend switch (note 5).
5. Tuning on 11000-11849 by the selection rules; tau_m; regression on 7010-7054; tag `phase7e-tuning`.
6. Held-out Monte Carlo 13000-13849, rendered 7800-7819 and 7900-7903, PERF-01 on 7702 and 7703.
7. Results and the end-of-7e review.
