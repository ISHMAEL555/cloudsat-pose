# Abort burn delta-v frame fix: held-out campaign

Written 2026-12-03, before any held-out run. Branch `fix-abort-delta-v-frame`, from `main` at fd77775.

## 1. The change

The abort burn summed the accelerometer's delta-v in the rotating body frame and turned the sum into H with
the latest attitude only. It now turns each step's increment into H with that step's attitude
(commit 287543a, `gnc/abort.py`, `tests/test_abort_frame.py`).

On the read seeds of the 7f held-out set (14500-14599 and 14650-14849), judged against truth:

| | old code | fix |
|---|---|---|
| fault aborts (93): stalled / over 5 mm/s | 10 / 26 | 0 / 10 |
| fault aborts: median / p95 / worst, mm/s | 2.2 / 43.0 / 48.7 | 1.84 / 6.26 / 7.74 |
| scripted aborts (200): stalled / over 5 mm/s | 0 / 0 | 0 / 0 |

These runs found the bug and checked the fix, so they are not evidence for it.

## 2. Measure

Per axis, largest of the three: |v_end - v_trigger - dv_cmd| against truth, which a run's summary gives as
`|post_burn_v_error_H_m_s + v_error_at_trigger_H_m_s|`. The onboard figure is `burn_residual_m_s`.

## 3. Runs

Two arms on the same new seeds, from two clean worktrees: **base** = fd77775 (the 7f flight code),
**fix** = tag `abort-fix-r1`. Scenarios `scenario_7f_*`, unchanged.

| Set | Seeds |
|---|---|
| `mc_7f_fault_stuck_off` (50) | 15500-15549 |
| `mc_7f_fault_stuck_on` (50) | 15550-15599 |
| `mc_7f_abort` (200) | 15650-15849 |

The nominal, long-fault and rendered sets are not run. The change acts only inside an active abort burn, so
a run without an abort is the same run in both arms.

## 4. Criteria, fixed before the runs

| ID | Criterion (fix arm unless stated) | Expected |
|---|---|---|
| ABF-01 | the arms agree up to the trigger: same runs abort, same `abort_entered_s`, same `v_error_at_trigger_H_m_s` | all pairs |
| ABF-02 | stalled fault burns: at most 2, and fewer than in base | 0 |
| ABF-03 | every burn that ends unstalled has an onboard residual of at most 5 mm/s per axis | all |
| ABF-04 | fault aborts over 5 mm/s against truth: fewer than in base | about 11% (4-18%); base about 28% |
| ABF-05 | scripted aborts: none over 5 mm/s against truth | none |
| ABF-06 | no keep-out entry | none |

**Adopt the fix** if ABF-01 to ABF-06 hold. A burn that starts and never ends is counted and reported.

**GNC-FDIR-05 against truth is expected to fail** in both arms. The burns that wait about 37 s for the
reorientation collect accelerometer noise and bias over that time; the fix does not address it.

## 5. Limits

- Truth, guidance and filters share the CW model.
- The accelerometer model is the one in `configs/gnc/vehicle.yaml`.
- Synthetic (view-field) measurements only.

## 6. Results (2026-12-03, 14:36-15:56 IST)

base fd77775, fix 6a4af57 (tag `abort-fix-r1`); 300 runs per arm, every run's provenance clean.
`gnc.report_abort_delivery`; copies of both arms and the report in `results/gnc/abort_fix/` (not in git).

| ID | Result | Verdict |
|---|---|---|
| ABF-01 | no pair differs before the burn | **pass** |
| ABF-02 | stalled fault burns: base 9, fix 1 (expected 0) | **pass** |
| ABF-03 | unstalled burns over 5 mm/s onboard: 0 | **pass** |
| ABF-04 | fault aborts over 5 mm/s against truth: base 26 of 91 (28.6%), fix 10 of 91 (11.0%) | **pass** |
| ABF-05 | scripted aborts over 5 mm/s against truth: 0 of 200 (worst 4.26) | **pass** |
| ABF-06 | keep-out entries: 0 in both arms | **pass** |

All six hold, so by section 4 the fix is adopted.

| Fault aborts against truth (91) | base | fix |
|---|---|---|
| median / p95 / worst, mm/s | 1.99 / 43.8 / 47.5 | 1.47 / 5.75 / 7.27 |
| waited about 37 s (35): over 5 mm/s / median / worst | 26 / 6.89 / 47.5 | 10 / 3.79 / 7.27 |
| no wait (56): over 5 mm/s / median / worst | 0 / 1.38 / 2.64 | 0 / 1.11 / 2.64 |

- Paired: 17 burns go from over 5 mm/s to within it, and one goes the other way (15536, 4.65 to 6.65).
- The stalled fix burn is 15587 (stuck on, turned away): onboard residual 3.8 mm/s, truth 5.8. In base it
  stalls with 14.1 and 10.4.
- Burn onboard, as the burn estimates it: all 91 end within 5 mm/s.
- **GNC-FDIR-05 against truth fails:** 81 of 91, as expected (section 4). All 10 misses waited.
- Final modes, abort reasons and corridor figures (3 runs, at most 0.22 m) are the same in both arms.
  Closest approach in the fault aborts: base 9.74 m, fix 9.78 m.
