# Long-window thruster monitor: design note

Written 2026-12-04, before any code. Branch `long-window-monitor`, from `diagnose-stuck-off`.
Background: `docs/gnc_stuck_off_diagnosis.md`.

## 1. Requirement

**GNC-FDIR-07 (new).** A stuck-off thruster that the 1 s monitor misses is isolated and valved off by a monitor
with a longer window, and the run then aborts without a keep-out entry. No thruster is isolated in a run
without a thruster fault.

GNC-FDIR-04 keeps its wording and its 5 s clock, which belong to the 1 s monitor.

## 2. Decisions

| ID | Decision | Reason |
|---|---|---|
| LWM-D1 | A second `fdir.ThrusterMonitor` beside the 1 s one, with the same rule: detect on one window, isolate on the next | it is the rule the replay measured; no new algorithm |
| LWM-D2 | An isolation by either monitor aborts, **also in HOLD** | owner's decision, 2026-12-04: eleven thrusters cannot hold attitude and position |
| LWM-D3 | The long monitor is fed in INIT, APPROACH and HOLD, **not in ABORT** | an isolation there would change the allocator in the middle of a burn, whose attitude was chosen at its start |
| LWM-D4 | The first isolation wins; after it neither monitor runs | one thruster fault is the design case |
| LWM-D5 | The long window has its own sigmas. Force: sqrt((m b)^2 + sigma_F^2 / n), with m b = 150 kg x 1e-4 m/s^2 = 0.015 N for the accelerometer bias and n the window in seconds. Torque: sigma_tau / sqrt(n) | bias does not average down; a constant gyro bias cancels in the rate difference |
| LWM-D6 | Off unless a scenario sets it (`gnc.fdir.thrusters.long_window_steps`); new scenarios are copies of the 7f ones with that block | old scenarios and frozen baselines stay what they were |

| Window | `long_sigma_force_n` | `long_sigma_torque_nm` |
|---|---|---|
| 10 s (100 steps) | 0.0242 | 0.00158 |
| 60 s (600 steps) | 0.0169 | 0.00065 |

On the diagnosis runs these sigmas give the same counts as plain 1/sqrt(n) scaling (isolation there rests on
torque).

## 3. Changes

- `gnc/sim.py`: `build` makes the long monitor when configured; `monitor_thrusters` feeds both and applies
  whichever isolates. The summary gains `thruster_fault_long_window: true` only for a long-window isolation.
- `gnc/record_monitor.py` (new): runs seeds and saves the monitor's inputs, for tuning.
- `gnc/tune_long_window.py` (new): replays candidates on saved inputs and applies the rule of section 4.
- `gnc/report_long_window.py` (new): the held-out comparison.
- `configs/gnc/scenario_lwm_mc_*.yaml` (new).
- `gnc/fdir.py` is not changed.

## 4. Tuning

Until a long monitor isolates, it changes nothing in the loop. So a replay of inputs recorded without it gives
its first isolation **exactly**, not only open loop. What follows the isolation comes from the held-out runs.

| Tuning set (7f scenarios) | Seeds |
|---|---|
| stuck off (100) | 17000-17099 |
| stuck on (50) | 17100-17149 |
| spin 0 (100), spin 2 (100) | 17150-17249, 17250-17349 |
| backlit (50), long fault (50), scripted abort (50) | 17350-17399, 17400-17449, 17450-17499 |

Candidates: window 10 s or 60 s, threshold 6, 7 or 8 sigma. Rule, fixed now:

1. Eligible: no long-window isolation in the 350 runs without a thruster fault, no wrong thruster in the fault
   sets, and the largest fault-free statistic (outside ABORT, including before the onsets) at least 1 sigma
   under the threshold.
2. Among the eligible, the most stuck-off runs correctly isolated.
3. Candidates within 2 runs of the best: the shorter median delay.
4. None eligible: stop and report.

## 5. Verification

Tests first (failing), then code. Held-out: two arms on seeds 18000-18849, 850 runs each, **base** = the 7f
scenarios and **new** = the `lwm` scenarios, both at one tagged commit; layout as in
`docs/gnc_onboard_truth.md`, section 6 (spin 0 18000-18199, spin 2 18200-18399, backlit 18400-18499, stuck off
18500-18549, stuck on 18550-18599, long fault 18600-18649, scripted abort 18650-18849).

| ID | Criterion (new arm unless stated) | Expected |
|---|---|---|
| LWM-01 | the full test suite passes, frozen baselines included | yes |
| LWM-02 | tests: a bursty stuck-off fault the 1 s window misses is isolated; no isolation on fault-free noise with the full accelerometer bias; the long monitor is not fed in ABORT; the first isolation wins; without the config key there is no long monitor | yes |
| LWM-03 | 850 runs per arm, every provenance clean, one commit | yes |
| LWM-04 | the 750 runs without a thruster fault: no isolation, and each pair equal on all summary fields but the timings | all equal |
| LWM-05 | stuck off: at least 45 of 50 isolated and more than base; no wrong thruster; at most 1 run ends in APPROACH | about 48; none |
| LWM-06 | stuck on: 50 of 50 isolated within 5 s; pairs equal | yes |
| LWM-07 | no keep-out entry; in no set more corridor violations than base | none |
| LWM-08 | fault aborts: every burn that does not stall ends within 5 mm/s onboard; at most 20% over 5 mm/s against truth | about 10% |

**Adopt** if LWM-01 to LWM-08 hold. Reported beside them, not as criteria: runs that reach HOLD in base and
abort in new (expected about 4 in 50, the price of LWM-D2), isolation delays, stalled burns, closest approach.

## 6. Risks and limits

- **An abort from an offset position.** A stalled run can sit up to 5 m from the hold point with a position
  estimate biased by up to 1.3 m. The abort envelope was sized for velocity knowledge; only LWM-07 checks this.
- **Late faults stay.** A fault shortly before the end of a run, or a thruster hardly commanded at all, can
  still be missed.
- **False alarm rate.** No isolation in 750 runs bounds it at 0.4% per run (95%), on this accelerometer and gyro
  model only.
- Truth, guidance and filters share the CW model; the thrust magnitude is not dispersed.
- Not part of this change: the MPC's missing disturbance state, and a timeout for a stalled approach.

## 7. Tuning results (2026-12-04)

Suite at 3b6c4fb: 683 passed. 500 runs recorded at 3b6c4fb, every provenance clean (350 without a thruster
fault, 100 stuck off, 50 stuck on). The table is `results/gnc/lwm_tune.json` in the campaign worktree (not in
git).

| Window | Threshold | Stuck off correct (of 100) | Median delay, s | False | Wrong | Largest fault-free statistic, sigma |
|---|---|---|---|---|---|---|
| 10 s | 6 | **99** | **201.5** | 0 | 0 | 3.93 |
| 10 s | 7 | 94 | 210.4 | 0 | 0 | 3.93 |
| 10 s | 8 | 89 | 224.7 | 0 | 0 | 3.93 |
| 60 s | 6 | 100 | 201.9 | 0 | 0 | 3.72 |
| 60 s | 7 | 100 | 212.1 | 0 | 0 | 3.72 |
| 60 s | 8 | 98 | 214.1 | 0 | 0 | 3.72 |

All six are eligible. The best isolates 100; within 2 of it, the shortest median delay is **10 s at 6 sigma**
(rule 3), so that is the choice. The counts are isolations by either monitor, the 1 s one included. The
`lwm` scenarios are written with it by `gnc/make_lwm_scenarios.py`.
