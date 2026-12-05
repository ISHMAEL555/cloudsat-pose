# Robustness to errors the onboard logic does not know of: study plan

Written 2026-12-05, before any run. Branch `robustness-study`. **No design change:** this measures the design
adopted before it.

## 1. Why

The truth, the guidance and the filters share one vehicle model. The Monte Carlo disperses thruster alignment,
sensor errors and the target, but never the thrust's size, the chaser's mass or its centre of mass
(`com_offset_A_m` is in `vehicle.yaml` and nothing reads it).

## 2. Errors added, in the truth only

Each is drawn once per run, uniformly within the level, from its own random stream. Without the key nothing changes.

| Key in `dispersion` | Meaning |
|---|---|
| `thrust_scale_error` | each thruster's thrust, as a fraction |
| `mass_error` | the chaser's mass, as a fraction; the inertia is not changed with it |
| `com_offset_m` | the centre of mass, per axis; torques act about it |

## 3. Arms, fixed now

| Arm | Thrust | Mass | Centre of mass |
|---|---|---|---|
| nominal | - | - | - |
| thrust 2 / 5 / 10 | 2 / 5 / 10 % | - | - |
| mass 2 / 5 / 10 | - | 2 / 5 / 10 % | - |
| com 1 / 2 / 5 | - | - | 1 / 2 / 5 cm |
| combined | 5 % | 5 % | 2 cm |

Per arm: no fault, spin 0 (seeds 25000-25199) and scripted abort (25200-25399). The same seeds in every arm.
11 arms, 4,400 runs.

## 4. What is reported, per arm and beside the nominal one

Runs with a keep-out entry; with a corridor violation; reaching HOLD; failing GNC-GUI-02; over 1.5 m/s of
translational delta-v; with pointing over 2 deg; **aborting in the no-fault set (false abort)**; **with a thruster
isolated (there is no thruster fault, so every one is false)**; fault-free and scripted abort burns over
5 mm/s against truth and onboard; stalled burns.

A requirement is called **broken at a level** if its count of failing runs exceeds the nominal arm's by more than
2% of the set, or, for a keep-out entry, by any.

## 5. Limits

One factor at a time apart from one combined arm; uniform draws; no change of inertia with mass; no fuel use or
slosh; no thrust noise from pulse to pulse; the relative motion model is still shared.
