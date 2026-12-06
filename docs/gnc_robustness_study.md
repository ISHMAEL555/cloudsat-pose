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

## 6. Result

Run 2026-12-06 at tag `robustness-r1` (b22361e): full suite 796 passed, then 4,400 runs, one commit, no dirty run
(`results/gnc/rob_report.json` in the campaign worktree). The design is the adopted one including the approach
time-out. Counts are runs out of 200 per set; the order is nominal, then the levels.

| Count (spin 0, no fault) | nominal | thrust 2 / 5 / 10 % | mass 2 / 5 / 10 % | com 1 / 2 / 5 cm | combined |
|---|---|---|---|---|---|
| keep-out entry, corridor violation | 0, 0 | 0, 0 in all | 0, 0 in all | 0, 0 in all | 0, 0 |
| not reaching HOLD | 0 | 0 / 0 / 0 | 0 / 0 / **1** | 0 / 0 / 0 | 0 |
| failing GNC-GUI-02 | 4 | 4 / 3 / 2 | 4 / 4 / 4 | 4 / 4 / 4 | 4 |
| over 1.5 m/s translational delta-v | 0 | 0 | 0 | 0 | 0 |
| false abort, false thruster isolation | 0, 0 | 0, 0 | 1 (mass 10 %), 0 | 0, 0 | 0, 0 |
| pointing over 2 deg (GNC-CTL-01) | 89 | 86 / 91 / **126** | 89 / 89 / 89 | 91 / **113** / **181** | **121** |

Scripted abort set (200 burns per arm): in every arm all burns end, none stalls, none is over 5 mm/s against truth or
onboard, and there is no keep-out entry; the closest approach is 11.84 m or more (nominal 11.86 m). Pointing over
2 deg: 102 nominal; 107 / 112 / 126 for thrust; 101 / 101 / 101 for mass; 103 / 108 / 166 for centre of mass;
119 combined.

**By the rule of section 4** (more failing runs than nominal by over 2% of the set, any for a keep-out entry):
no keep-out entry at any level, and the only requirement counted as broken is pointing (GNC-CTL-01) at thrust 10 %
(both sets), at centre of mass 2 cm and 5 cm and in the combined arm (both sets), and at thrust 2 % and 5 % in the
abort set only, by 5 and 10 runs against a limit of 4. Nothing else.

What this says:

- **Safety held**: no keep-out entry, no corridor violation, every burn delivered, at 10 % thrust, 10 % mass and 5 cm
  centre-of-mass error.
- **Pointing is the weak point, and it was already failing**: 89 of 200 nominal runs exceed 2 deg (the known
  thruster-only limit, OI-2). It worsens with thrust error (median steady error 1.83 deg nominal, 2.51 at 10 %) and
  above all with centre-of-mass offset (4.11 deg at 5 cm), since an offset adds a torque to every pulse. Mass error
  has no effect.
- **One run** (seed 25184, mass 10 %) aborted for vision loss at 486 s, where the nominal arm of the same seed held.
  One run out of 200 is under the 2% limit and is not attributed to the mass.

Limits as in section 5. Seeds are read now. The study does not say the design tolerates larger errors, nor errors
that change in flight.
