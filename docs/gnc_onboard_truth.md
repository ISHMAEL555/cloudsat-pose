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
