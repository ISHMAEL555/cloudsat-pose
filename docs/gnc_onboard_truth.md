# Removing truth from the onboard logic

Written 2026-12-03, before the tests and the code. Branch `remove-onboard-truth`, from `main` at 8cfe3fc.

## 1. Where onboard logic reads truth

| Onboard function | Reads from truth today | Replaced by |
|---|---|---|
| Keep-out abort trigger (`mode_manager.update`) | the true distance to the target | the estimated distance, \|rho_H\| of the navigation estimate, against the same 7 m |
| Thruster monitor (`sim.monitor_thrusters`) | the true body rate at both ends of the step | the estimate's rate, which is the gyro's (`gnc.attitude_knowledge`: bias and angle random walk) |
| Thruster monitor, controller, abort burn | mass and inertia of the truth model | the vehicle's configured mass and inertia (`configs/gnc/vehicle.yaml`) |

The gyro's rate at the end of a step arrives with the next step's navigation, so the monitor now runs there,
after navigation and before the mode manager. That is the same instant as before.

The configured mass and inertia equal the truth model's, so that row changes no number today. It matters as
soon as the truth is dispersed.

Not changed: sensor models (they make measurements from truth), logs, summaries and requirement checks
(GNC-GUI-01 is still measured on the truth), and runs with `navigation: truth` or without the
attitude-knowledge model, whose estimate is the truth by their scenario's definition.

## 2. Decisions

- **No margin on the estimated keep-out radius.** A margin would be a new parameter with nothing to fix it.
- **No switch to restore the old behaviour.** Old results reproduce from their tags.

## 3. Criteria, fixed before the runs

| ID | Criterion |
|---|---|
| OBT-01 | the keep-out abort fires on an estimate inside 7 m with the truth outside, and not on the reverse (test) |
| OBT-02 | the thruster monitor gets the estimate's rate and the configured mass and inertia (test) |
| OBT-03 | the controller and the abort burn get the configured mass (test) |
| OBT-04 | the full test suite passes, including the frozen baselines |
| OBT-05 | nominal runs (14000-14499): no thruster isolation, and no keep-out abort |
| OBT-06 | stuck-on runs (15550-15599): all 50 isolated. Stuck-off runs (15500-15549): isolated count within 2 of the baseline's 41 |
| OBT-07 | all read runs: no more true keep-out entries than the baseline (0) |

Baselines: the 7f held-out logs for the nominal sets, and the abort-fix arm of
`docs/gnc_abort_frame_fix.md` for the fault and scripted-abort sets. The gyro noise at the monitor is about
2e-4 N m in the 1 s window, against its sigma of 5e-3 N m, so I expect almost no change.

These runs use read seeds: they are a regression. A held-out campaign is a separate step.

## 4. Limits

- With the trigger on the estimate, **a wrong estimate can let a true keep-out breach pass without an abort**.
  That is what an onboard system would do; the old trigger hid it. No held-out run has fired this trigger.
- An independent safety monitor is not part of this change.

## 5. Results of the regression, 2026-12-03

All 800 runs have clean provenance at 6303a15. **OBT-01 to OBT-07 pass.**

| ID | Result |
|---|---|
| OBT-01 to OBT-03 | pass (`tests/test_onboard_truth.py`; the four tests failed before the change) |
| OBT-04 | pass: 669 tests |
| OBT-05 | pass: 500 nominal runs, no thruster detection or isolation, no keep-out abort |
| OBT-06 | pass: stuck-on 50 of 50 isolated; stuck-off 41 isolated, baseline 41 |
| OBT-07 | pass: no true keep-out entry |

Compared field by field (wall-clock timings left out), 796 runs equal their baseline. The other four:

- **Backlit seed 14419** aborts on vision loss and differs from the 7f log, which predates the abort frame
  fix. Rerun at 6a4af57 (the fix, without this change) it equals the new run, so the difference is the fix's.
- **Stuck-off seeds 15516, 15528 and 15541** isolate the same thruster 0.4 s earlier, 0.1 s earlier and 1.1 s
  later. The abort starts with the isolation, so these runs differ from there on; the closest approach moves by
  18 mm at most. The monitor's only changed input value is the body rate (the configured mass and inertia equal
  the truth's). I did not diagnose why the shift reaches 1.1 s in 15541.

Over the 91 fault aborts, delivery against truth is as in the baseline: 10 over 5 mm/s, worst 7.27 mm/s, 1
stalled. The median is 1.44 mm/s (baseline 1.47). The 200 scripted aborts equal their baseline.

The keep-out trigger fired in none of the 800 runs, so only the OBT-01 test exercises it.

## 6. Held-out campaign

Written 2026-12-04, before any run on these seeds. The simulated code is that of 6303a15.

Two arms on the same new seeds, from two clean worktrees: **base** = `main` at 8cfe3fc, **new** = tag
`onboard-truth-r1`. Scenarios `scenario_7f_*`, unchanged; 850 runs per arm.

| Set | Seeds |
|---|---|
| `mc_7f_spin0` (200) | 16000-16199 |
| `mc_7f_spin2` (200) | 16200-16399 |
| `mc_7f_backlit` (100) | 16400-16499 |
| `mc_7f_fault_stuck_off` (50) | 16500-16549 |
| `mc_7f_fault_stuck_on` (50) | 16550-16599 |
| `mc_7f_fault_long` (50) | 16600-16649 |
| `mc_7f_abort` (200) | 16650-16849 |

| ID | Criterion (new arm unless stated) | Expected |
|---|---|---|
| OBH-01 | 850 runs per arm, one commit per arm, every provenance clean | yes |
| OBH-02 | the five sets without a thruster fault (750 runs): no thruster detection, no keep-out breach abort | none |
| OBH-03 | the same sets: every pair equal on all summary fields but the wall-clock timings | all equal |
| OBH-04 | stuck-on: isolated within 5 s in at least as many runs as base. Stuck-off: isolated count within 2 of base. Wrong-thruster isolations: no more than base | a few stuck-off runs isolate at slightly other times |
| OBH-05 | true keep-out entries: in no set more than base | none in either arm |
| OBH-06 | aborts over 5 mm/s against truth: fault aborts at most base + 2, scripted aborts no more than base | as base |

**Adopt the change** if OBH-01 to OBH-06 hold. GNC-FDIR-05 against truth is expected to fail in both arms, as
in `docs/gnc_abort_frame_fix.md`; this change does not address it. `gnc.report_onboard_truth` computes the table.

## 7. Held-out results (2026-12-04, 11:42-16:16 IST)

base 8cfe3fc, new 87c7506 (tag `onboard-truth-r1`); 850 runs per arm, every run's provenance clean. The report
is `results/gnc/onboard_truth_heldout.json` in the new arm's worktree (not in git).

| ID | Result | Verdict |
|---|---|---|
| OBH-01 | 850 runs per arm, one commit each, no dirty run | **pass** |
| OBH-02 | 750 runs without a thruster fault: no detection, no keep-out breach abort | **pass** |
| OBH-03 | the same 750 pairs equal on all summary fields but the timings | **pass** |
| OBH-04 | stuck-on isolated within 5 s: 50 and 50; stuck-off isolated: 38 and 38; wrong thruster: none | **pass** |
| OBH-05 | true keep-out entries: none in either arm | **pass** |
| OBH-06 | aborts over 5 mm/s against truth: fault 6 of 89 in both; scripted 0 of 200 in both | **pass** |

All six hold, so by section 6 the change is adopted.

- 849 of the 850 pairs are equal. Stuck-off seed 16529 isolates 0.4 s earlier; its closest approach moves by 3 mm.
- Delivery against truth is the same in both arms: fault aborts median 1.63, p95 5.16, worst 7.16 mm/s,
  3 stalled; scripted aborts worst 3.07 mm/s. **GNC-FDIR-05 against truth still fails** in 6 fault aborts.
- **Stuck-off handling is unchanged and incomplete:** of the 50 runs, 12 do not isolate the thruster; 7 end in
  APPROACH (neither HOLD nor abort, which GNC-FDIR-04 requires), 4 in HOLD and 1 aborts on vision loss.
  The closest approach is 8.13 m, outside the 7 m keep-out radius.
- The keep-out trigger fired in no run, so the limit of section 4 stays untested outside OBT-01.
