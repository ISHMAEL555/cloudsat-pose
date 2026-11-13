# Phase 7a results: ideal closed loop

**The closed loop takes the chaser from 100 m to the 13 m hold with no corridor or keep-out
violation, holds to 0.43 m and 1.6 cm/s, points the camera to within 1.4 deg, and spends 0.42 m/s;
the two scripted aborts burn for 8.4 s and 6.5 s and stay outside the keep-out sphere for two orbits.**
All of this is with perfect navigation, which is what 7a is. Design: `docs/gnc_7a_design.md`;
architecture: `docs/gnc_architecture.md`; runs: `results/gnc/<name>/` (configs, seed, git state, log,
summary) from `gnc/run_7a.py`; figures from `gnc/plots_7a.py`.

## The nominal run

`configs/gnc/scenario_7a.yaml`, seed 0, commit of this page. The MPC tracks the glideslope reference
(constant 0.1 m/s leg, then exponential arrival with tau = 200 s), HOLD is entered at 1441 s after
the 30 s dwell, and the run ends 300 s later.

![trajectory](../results/figures/gnc_7a/trajectory.png)

![range and range rate](../results/figures/gnc_7a/range_rate.png)

![pointing, thrust and delta-v](../results/figures/gnc_7a/pointing_thrust_dv.png)

![MPC solve time and slack](../results/figures/gnc_7a/mpc.png)

Reading the plots:

- **The trajectory stays on the V-bar.** The lateral excursions are below 1 cm; the corridor and the
  keep-out are never close. In 7a this says the MPC's constraints do not interfere with a nominal
  approach; the constraints are only exercised when something disperses the state (7b, 7d).
- **The hold error is the HOLD entry transient.** At the mode change the reference becomes the fixed
  hold point and the MPC is reset, which gives a 0.016 m/s nudge and 0.43 m of overshoot before it
  settles. This is inside the 0.5 m box but with little margin; it is a tuning item for 7b (keep the
  warm start across the mode change) rather than a design one.
- **Pointing error.** 1.39 deg at t = 0 from the 5 deg initial attitude error about a random axis,
  then below 0.01 deg: the target direction turns at n plus v / range, both tiny.
- **Delta-v.** 0.376 m/s translational against the 0.4 m/s ideal estimate of the design note;
  0.042 m/s for attitude control and allocation overhead. The design note's 0.3 m/s placeholder for
  the attitude line is replaced by 0.1 m/s (2.4 times the measured value).
- **MPC.** 2 to 14 ms per solve with two re-linearisation passes; slack stays at the solver's zero.

## The abort cases

Scripted triggers (`scenario_7a_abort_approach.yaml`: at 30 m during the approach, closing at
0.085 m/s; `scenario_7a_abort_hold.yaml`: 60 s into HOLD). The burn is closed on the accelerometer's
measured delta-v (design note, section 9.1) and ends when every axis is within 1 mm/s.

![abort during the approach](../results/figures/gnc_7a/abort_approach.png)

![abort in HOLD](../results/figures/gnc_7a/abort_hold.png)

| Case | Trigger to first thrust | Burn delta-v | Burn time | Residual per axis | Min distance, 2 orbits (closed form from the post-burn state) |
|---|---|---|---|---|---|
| Approach, 30 m | 0.0 s (same control step) | 0.084 m/s | 8.4 s | 0.47 mm/s | 28.4 m |
| HOLD | 0.0 s | 0.065 m/s | 6.5 s | 0.96 mm/s | 12.3 m |

After the burn the simulated drift matches the CW closed form to better than 1 mm over 120 s (the
attitude couples leave a net force at the allocation's 1e-7 N residual), so the two-orbit
closed-form check of the design note applies to the simulated state.

**Finding on the accelerometer calibration.** The design assumed a zero-specific-force calibration
whenever the thrusters have been off for 10 s. In this loop they never are: the MPC commands a force
every second and the attitude controller every 0.1 s, so `burn_calibrated` is false in both cases.
The budget therefore uses the 1e-4 m/s² bias value as an uncalibrated in-run bias, which is still
inside the tactical-grade class the design assumed; a quiet window in HOLD would be cheap if 7b
wants the calibration credit.

## Requirements verified in 7a

| ID | Requirement | Measured | Margin | Result |
|---|---|---|---|---|
| GNC-GUI-01 | zero corridor or keep-out violations | 0 of 17 415 control steps (nominal) and 0 in both abort runs | - | pass (one run; the Clopper-Pearson bound waits for 7d) |
| GNC-GUI-02 | hold error <= 0.5 m, speed <= 0.02 m/s | 0.43 m, 0.016 m/s | 14%, 18% | pass, small margin (entry transient) |
| GNC-GUI-03 | delta-v trans <= 1.5, att <= 0.1 (was 0.3 placeholder), abort <= 0.15, total <= 3 m/s | 0.376, 0.042, 0.084, 0.42 (0.50 with the HOLD abort) | 4x, 2.4x, 1.8x, 6x | pass |
| GNC-GUI-04 | all 11 keypoints in frame at the hold, worst case | 1.51 deg (20 px) margin at 13 m, analytic | 20 px | pass (analytic; rendered check in 7c) |
| GNC-CTL-01 | pointing error <= 2 deg in APPROACH and HOLD | 1.39 deg max (t = 0), 0.01 deg after settling | 0.6 deg | pass |
| GNC-CTL-02 | allocation reproduces admissible wrenches, minimum fuel | 1e-6 N, total thrust equal to the LP minimum to 2e-3 N | - | pass (`tests/test_allocation.py`) |
| GNC-FDIR-01 | abort burn starts <= 2 s after the trigger | keep-out and scripted: same control step (<= 0.1 s) | 1.9 s | pass for the 7a triggers; vision loss and NIS in 7d |
| GNC-FDIR-02 | abort outside the keep-out for two orbits, drift away, with the error cube | 10.75 m minimum, 255 m/orbit smallest drift away, 0.111 m/s, 11.1 s; without the accelerometer 0.30 m | 3.75 m | pass (`tests/test_abort.py`); the no-accelerometer case fails as predicted |
| GNC-PERF-02 | guidance + control + allocation <= 50 ms per 10 Hz step, PC | 0.58 ms mean (0.25 guidance, 0.11 pointing, 0.04 control, 0.18 allocation), 14 ms worst MPC solve | 85x | pass; measured on the WSL PC, Raspberry Pi in 7d |
| GNC-SW-02 | fixed-seed regression reproduces the stored summary | `tests/reference/gnc_7a_reference.json`, 1e-6 | - | pass |

Per-stage latency of the nominal run (mean / max, ms): navigation 0.03 / 0.6, guidance 0.25 / 14.1
(1 Hz, counted per 10 Hz step), pointing 0.11 / 1.6, control 0.04 / 0.7, allocation 0.18 / 2.0,
truth integration 2.1 / 15.2. The whole 29 min run takes 49 s of wall time.

## Limits of 7a

- Perfect navigation. Every number above is an upper bound on what 7b and 7c can achieve, not a
  prediction; the constraints and the abort sizing are what the later phases are measured against.
- One nominal run and two abort runs. No dispersion yet, so the hold margin of 14% is one sample.
- The accelerometer calibration credit is not available in this loop (above).
- The corridor and keep-out constraints are not exercised on the nominal V-bar approach; they are
  exercised only in the unit tests (`tests/test_guidance.py`) until 7d disperses the start.
- GNC-GUI-04 is analytic; the detector has not seen a 13 m frame.
