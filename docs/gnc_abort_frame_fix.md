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
