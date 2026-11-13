# Phase 7a results: ideal closed loop

**The closed loop acquires the target attitude in 23 s, takes the chaser from 100 m to the 13 m
hold with no corridor or keep-out violation, holds to 0.43 m and 1.6 cm/s at entry and 1.2 mm and
0.06 mm/s in steady state, points the camera to within 0.41 deg throughout APPROACH and HOLD, and
spends 0.42 m/s; the two scripted aborts burn for 8.5 s and 6.6 s and stay outside the keep-out
sphere for two orbits; 20 dispersed seeds all reach HOLD with no violation and pointing below
0.40 deg.** All of this is with perfect navigation, which is what 7a is.
Design: `docs/gnc_7a_design.md`;
architecture: `docs/gnc_architecture.md`; runs: `results/gnc/<name>/` (configs, seed, git state, log,
summary) from `gnc/run_7a.py`; figures from `gnc/plots_7a.py`.

## The nominal run

`configs/gnc/scenario_7a.yaml`, seed 0, commit of this page. INIT is the attitude acquisition:
APPROACH starts once the pointing error has been below 1 deg for 10 s, at 22.9 s here from the 5 deg
initial error. The MPC then tracks the glideslope reference (constant 0.1 m/s leg, then exponential
arrival with tau = 200 s), HOLD is entered at 1464 s after the 30 s dwell, and the run ends 300 s
later.

![trajectory](../results/figures/gnc_7a/trajectory.png)

![range and range rate](../results/figures/gnc_7a/range_rate.png)

![pointing, thrust and delta-v](../results/figures/gnc_7a/pointing_thrust_dv.png)

![MPC solve time and slack](../results/figures/gnc_7a/mpc.png)

Reading the plots:

- **The trajectory stays on the V-bar.** The lateral excursions are below 1 cm; the corridor and the
  keep-out are never close. In 7a this says the MPC's constraints do not interfere with a nominal
  approach; the constraints are only exercised when something disperses the state (7b, 7d).
- **Hold error, entry against steady state** (split at 120 s after HOLD entry, `evaluation` in
  `gnc.yaml`): entry 0.43 m and 1.6 cm/s, steady state 1.2 mm and 0.06 mm/s. The entry figure is
  not a transient of the controller: HOLD is entered 30 s after the chaser crosses the 0.5 m box,
  and on the glideslope with tau = 200 s it has only moved from 0.50 to 0.43 m in those 30 s. The
  1.6 cm/s is the MPC closing that remaining 0.43 m once the reference switches to the fixed hold
  point. The review asked for the warm-start reset at HOLD entry to be removed; it was, and the
  numbers did not change to 1e-6, so the reset was never the cause (the first results page said it
  was; that was wrong). To shrink the entry figure, the dwell would have to start deeper in the box
  or the glideslope end faster; both are 7b tuning.
- **Pointing error.** In INIT, 1.39 deg at t = 0 from the 5 deg initial attitude error about a
  random axis (reported, not a requirement). In APPROACH and HOLD, where GNC-CTL-01 applies, the
  maximum is 0.41 deg, the tail of the acquisition just after the gate opens, and the steady state
  from 100 s is 0.002 deg: the target direction turns at n plus v / range, both tiny.
- **Delta-v.** 0.376 m/s translational against the 0.4 m/s ideal estimate of the design note;
  0.042 m/s for attitude control and allocation overhead (0.044 to 0.065 over the 20 seeds). The
  design note's 0.3 m/s placeholder for the attitude line is replaced by a **provisional 0.1 m/s**
  until 7b, where thruster minimum on-time and disturbances will raise it.
- **Allocator against the minimum-fuel LP.** Over 2000 admissible wrenches with the 1e-7 fuel
  penalty, the allocator's total thrust minus the LP minimum (`scipy.optimize.linprog`, HiGHS) is
  between -0.0006 and 0.0000 mN, mean -0.0002 mN; the wrench is reproduced to 2.5e-7 N. The gap is
  zero at the solver tolerance (the small negative values come from the 2.5e-7 N wrench slack).
- **MPC.** 2 to 14 ms per solve with two re-linearisation passes; slack stays at the solver's zero.

## The abort cases

Scripted triggers (`scenario_7a_abort_approach.yaml`: at 30 m during the approach, closing at
0.085 m/s; `scenario_7a_abort_hold.yaml`: 60 s into HOLD). The burn is closed on the accelerometer's
measured delta-v (design note, section 9.1) and ends when every axis is within 1 mm/s.

![abort during the approach](../results/figures/gnc_7a/abort_approach.png)

![abort in HOLD](../results/figures/gnc_7a/abort_hold.png)

| Case | Trigger to first thrust | Burn delta-v | Burn time | Residual per axis | Min distance, 2 orbits (closed form from the post-burn state) |
|---|---|---|---|---|---|
| Approach, 30 m | 0.0 s (same control step) | 0.085 m/s | 8.5 s | 0.53 mm/s | 28.5 m |
| HOLD | 0.0 s | 0.066 m/s | 6.6 s | 0.31 mm/s | 12.3 m |

After the burn the simulated drift matches the CW closed form to better than 1 mm over 120 s (the
attitude couples leave a net force at the allocation's 1e-7 N residual), so the two-orbit
closed-form check of the design note applies to the simulated state.

**Finding on the accelerometer calibration.** The design assumed a zero-specific-force calibration
whenever the thrusters have been off for 10 s. In this loop they never are: the MPC commands a force
every second and the attitude controller every 0.1 s, so `burn_calibrated` is false in both cases.
The budget therefore uses the 1e-4 m/s² bias value as an uncalibrated in-run bias, which is still
inside the tactical-grade class the design assumed; a quiet window in HOLD would be cheap if 7b
wants the calibration credit.

## Twenty dispersed seeds

`configs/gnc/scenario_7a_dispersed.yaml`, seeds 1 to 20 (seed 0 stays the frozen nominal), via
`gnc/monte_carlo.py`. This is a check, not the Phase 7 campaign. What each seed draws:

| Quantity | Range | Note |
|---|---|---|
| Initial position, H | uniform within +/- (3, 5, 3) m about (0, -100, 0) | the corridor at 100 m is +/- 17.6 m |
| Initial velocity, H | uniform within +/- 0.01 m/s per axis | |
| Initial attitude error | 5 deg about a uniformly random axis | fixed magnitude; the axis decides how much of it is boresight error |
| Target tumble | 1 deg/s about a random direction away from the principal axes | as the Phase 2 sequences |
| Accelerometer errors | bias, scale, misalignment, lever within the configured bounds | only matter in an abort |

Not dispersed: tumble rate, Sun, thruster errors, mass and inertia (7d).

| Measure | min | median | max |
|---|---|---|---|
| final mode | HOLD, 20 of 20 | | |
| APPROACH entered (acquisition) | 22.9 s | 31.3 s | 33.3 s |
| HOLD entered | 1436 s | 1474 s | 1514 s |
| corridor or keep-out violations | 0 | 0 | 0 |
| hold error, entry / steady | 0.430 / 0.0012 m | 0.430 / 0.0012 m | 0.430 / 0.0012 m |
| hold speed, entry / steady | 1.63 / 0.006 cm/s | 1.63 / 0.006 cm/s | 1.63 / 0.006 cm/s |
| pointing error in INIT (reported) | 1.45 deg | 4.64 deg | 5.00 deg |
| pointing error in APPROACH and HOLD (GNC-CTL-01) | 0.17 deg | 0.23 deg | 0.39 deg |
| pointing error, steady from 100 s | 0.002 deg | 0.007 deg | 0.011 deg |
| delta-v trans / att / total | 0.360 / 0.046 / 0.412 m/s | 0.377 / 0.053 / 0.430 m/s | 0.392 / 0.064 / 0.445 m/s |
| MPC solve, worst | 10.5 ms | 12.2 ms | 19.0 ms |
| MPC slack, worst | 1e-30 | 1e-30 | 8e-8 m |

The hold entry figures are identical across seeds because they are set by the glideslope and the
30 s entry rule, not by the dispersion. Before the acquisition gate was added (first review of this
page), APPROACH started at t = 0 and the 5 deg initial error put the pointing above 2 deg for 5 to
18 s in 18 of the 20 seeds; with the gate the worst pointing in APPROACH and HOLD is 0.39 deg and
the approach starts 23 to 33 s later, which costs nothing else.

## Known limits added in review

- **Thruster minimum on-time is not modelled.** The allocator commands continuous thrust from 0 to
  1 N and reports on-times, but nothing quantises them; a 1 N thruster with a 10 ms minimum pulse
  at 10 Hz would make the smallest force 0.1 N, which matters for the mN-level attitude torques and
  the partial-throttle last step of the abort burn. Added to the 7b scope with the filter.
- The attitude delta-v budget line (0.1 m/s) is provisional until 7b for the same reason.

## Requirements verified in 7a

| ID | Requirement | Measured | Margin | Result |
|---|---|---|---|---|
| GNC-GUI-01 | zero corridor or keep-out violations | 0 of 17 415 control steps (nominal) and 0 in both abort runs | - | pass (one run; the Clopper-Pearson bound waits for 7d) |
| GNC-GUI-02 | hold error <= 0.5 m, speed <= 0.02 m/s from 120 s after HOLD entry | steady 0.0012 m, 0.00006 m/s; entry (reported) 0.43 m, 0.016 m/s | 400x, 300x | pass; the entry figure is the glideslope arrival under the 30 s entry rule, 20 of 20 seeds identical |
| GNC-GUI-03 | delta-v trans <= 1.5, att <= 0.1 provisional (was 0.3 placeholder), abort <= 0.15, total <= 3 m/s | 0.376, 0.042 (0.065 worst seed), 0.084, 0.42 (0.50 with the HOLD abort) | 4x, 1.5x worst seed, 1.8x, 6x | pass |
| GNC-GUI-04 | all 11 keypoints in frame at the hold, worst case | 1.51 deg (20 px) margin at 13 m, analytic | 20 px | pass (analytic; rendered check in 7c) |
| GNC-CTL-01 | pointing error <= 2 deg in APPROACH and HOLD (INIT is the acquisition: APPROACH when < 1 deg for 10 s) | nominal 0.41 deg max, 0.002 deg steady; 20 seeds 0.17 to 0.39 deg max | 1.6 deg | pass; the INIT figure (up to 5.0 deg) is reported above |
| GNC-CTL-02 | allocation reproduces admissible wrenches, minimum fuel | 2.5e-7 N, total thrust within 0.001 mN of the LP minimum | - | pass (`tests/test_allocation.py`) |
| GNC-FDIR-01 | abort burn starts <= 2 s after the trigger | keep-out and scripted: same control step (<= 0.1 s) | 1.9 s | pass for the 7a triggers; vision loss and NIS in 7d |
| GNC-FDIR-02 | abort outside the keep-out for two orbits, drift away, with the error cube | 10.75 m minimum, 255 m/orbit smallest drift away, 0.111 m/s, 11.1 s; without the accelerometer 0.30 m; simulated 28.5 m and 12.3 m | 3.75 m | pass (`tests/test_abort.py`); the no-accelerometer case fails as predicted |
| GNC-PERF-02 | guidance + control + allocation <= 50 ms per 10 Hz step, PC | 0.58 ms mean (0.25 guidance, 0.11 pointing, 0.04 control, 0.18 allocation), 14 ms worst MPC solve | 85x | pass; measured on the WSL PC, Raspberry Pi in 7d |
| GNC-SW-02 | fixed-seed regression reproduces the stored summary | `tests/reference/gnc_7a_reference.json`, 1e-6 | - | pass |

Per-stage latency of the nominal run (mean / max, ms): navigation 0.03 / 0.6, guidance 0.25 / 13.8
(1 Hz, counted per 10 Hz step), pointing 0.11 / 1.6, control 0.04 / 0.7, allocation 0.18 / 2.0,
truth integration 2.1 / 15. The whole 29 min run takes 49 s of wall time.

## Limits of 7a

- Perfect navigation. Every number above is an upper bound on what 7b and 7c can achieve, not a
  prediction; the constraints and the abort sizing are what the later phases are measured against.
- One nominal run, two abort runs and 20 dispersed seeds of the nominal; no tumble-rate, Sun or
  thruster dispersion yet.
- No thruster minimum on-time (above).
- The accelerometer calibration credit is not available in this loop (above).
- The corridor and keep-out constraints are not exercised on the nominal V-bar approach; they are
  exercised only in the unit tests (`tests/test_guidance.py`) until 7d disperses the start.
- GNC-GUI-04 is analytic; the detector has not seen a 13 m frame.
