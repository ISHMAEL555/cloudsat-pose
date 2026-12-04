# Stuck-off thrusters that are not isolated: diagnosis

Written 2026-12-04. No project code changed. All runs here are read seeds, so nothing below is held-out
evidence for a fix.

## 1. Data

The three held-out `mc_7f_fault_stuck_off` sets, 150 runs: seeds 14500-14549 (7f logs), 15500-15549 (abort
frame fix) and 16500-16549 (onboard truth removal). The 28 runs that never isolate the fault were run again at
`main` 5b85fd9, with a wrapper that records the thruster monitor's inputs at every step. All 28 end in the same
mode as the original.

| Outcome of the 150 runs | Runs |
|---|---|
| isolated (delay from onset: median 226 s, 90% within 712 s) | 122 |
| not isolated, ends in APPROACH | 14 |
| not isolated, ends in HOLD (onset 630-985 s; the run ends 300 s after HOLD entry) | 13 |
| not isolated, vision loss abort (16526) | 1 |

All 28 faults start before the run reaches an end state (22 in APPROACH, 6 in HOLD).

## 2. Why the fault is not isolated

The monitor takes the mean wrench residual over 1 s, detects at 6 sigma, and isolates only if the **next** 1 s
window is also beyond 6 sigma and one thruster explains it.

A dead thruster only shows when it is commanded. In these runs its commanded 1 s mean thrust is small (99th
percentile 0.02 to 0.07 N) and comes in short bursts.

Replaying `fdir.monitor_step` on the recorded inputs:

| In the 28 runs after the onset | Runs / detections |
|---|---|
| never reach 6 sigma in any 1 s window | 12 runs |
| reach it at least once | 16 runs, 88 detections |
| detections dropped because the next window is quiet | 86 (the other 2 are pending at run end) |
| detections dropped because no thruster explains the residual | 0 |

So the reports' explanation (the commanded mean seldom crosses the detection level) is right for 12 runs. In the
other 16 it **does cross, and the confirmation window then misses it**. The run summaries record a detection
only when it ends in an isolation, so this did not show.

## 3. Why 14 runs stay in APPROACH

- The dead thruster acts as a small constant disturbance. Over the last 100 s its mean commanded thrust is 0.013
  to 0.035 N, and the mean torque residual equals that thrust times the thruster's column.
- The MPC predicts with the CW model and has no disturbance state or integral action, so it settles with a
  **steady position offset**: 0.8 to 4.9 m from the hold point (true), 0.7 to 3.6 m as estimated, at 0.5 to
  6 mm/s.
- HOLD needs 30 s inside a 0.5 m box. It is never reached, and nothing else ends the approach, so the run
  stays in APPROACH until 2000 s.
- Where the dead thruster pushes mainly along y_H (indices 6, 8, 9), the estimate is also biased, by up to 1.3 m.
  A likely reason is that the CW EKF predicts with a force that is not delivered; I did not test that.

None of the 150 runs enters the keep-out sphere.

## 4. Would a longer window find them?

The same replay and the same rule (6 sigma, two successive windows), with the sensor sigma scaled by
1/sqrt(window / 1 s):

| Window | Isolated, right thruster | Wrong | Never | Delay from onset: median / worst |
|---|---|---|---|---|
| 1 s (flight) | 0 | 0 | 28 | - |
| 10 s | 26 | 0 | 2 | 326 / 1233 s |
| 60 s | 27 | 0 | 1 | 266 / 955 s |

No window length detects anything before the onsets (5.2 h of fault-free flight in these runs; largest
statistic 4.5 against 6).

Limits of this replay:
- It is open loop: after an isolation the real run would close the valve and abort.
- The runs were selected for the failure, and the window lengths were picked here.
- 5.2 h is too little to set a false alarm rate. The scaling assumes white sensor noise; accelerometer bias does
  not average down.
- Stuck-on faults and the abort burn were not replayed.

## 5. Options

| Option | Effect | Cost |
|---|---|---|
| **A. A second, long window beside the 1 s monitor** (recommended) | isolates most of these; stuck-on keeps its 5 s path | by today's rule an isolation aborts, so **runs that now reach HOLD with a dead thruster (12-13 of 28) would abort instead** |
| B. Abort if APPROACH stops progressing | ends the 14 stalls safely | does not find the fault; a new timer to tune |
| C. Disturbance state in the MPC | removes the offset | changes nominal guidance; flies on with an unknown fault |

For A: choose the window and threshold on new tuning seeds with fault-free sets included, fix criteria, then
run a held-out campaign. GNC-FDIR-04's 5 s clock starts at the first window whose commanded mean passes the
detection level, and a long window has a lower level, so the requirement's wording has to say which monitor it
means.

**Decision needed before a design note:** should a fault found late, in HOLD, still abort?
