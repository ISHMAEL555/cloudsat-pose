# Phase 7d results: FDIR, Monte Carlo, C++ filter

7d puts fault detection, isolation and recovery (FDIR) into the vision-in-the-loop system of 7c. It
measures the result on a Monte Carlo campaign over the measured error model (the view field) and on
rendered runs, and ports the navigation filters to C++. The design note is `docs/gnc_7d_design.md`
(revision 7).

Two held-out campaigns ran, each from a clean annotated tag. Every run directory holds its configs,
seed, git commit and a clean dirty-flag.

| Campaign | Tag | Seeds | When (UTC) | Status |
|---|---|---|---|---|
| Revision 6 | `phase7d-tuning` (d55c86c) | MC 10000-10849 | 16 Nov 08:25-10:37 | The Monte Carlo result of revision 6. Its rendered stage was stopped unread for the bug of note 20 |
| Revision 7 | `phase7d-tuning-r7` (46def55) | MC 11000-11849; rendered 7500-7519, 7600-7603 | 16 Nov 11:26 to 17 Nov 00:12 | **The 7d result** |

Nothing was tuned on held-out seeds. Revision 7 came from what the review of the revision-6 campaign
found. It was checked on the tuning seeds and then measured on new Monte Carlo seeds. The rendered
seeds 7500-7603 were run once, at revision 7.

## End-of-7d review (2026-11-17)

The project owner delegated this review to Claude ("You do the review and finish the work").

### Decisions

| # | Question | Decision | Reason |
|---|---|---|---|
| 1 | Is 7d closed? | **Yes**, with the requirements below on record as measured, failures included | The pipeline is complete: FDIR, the Monte Carlo, the rendered verification and the C++ filter. Every failure has a known mechanism, and no failure is left unexplained |
| 2 | Did revision 7 do what it set out to do? | **Yes** | Fix 1: no vision-loss abort is left that comes from degraded frames the CW EKF accepted. At spin 0 such aborts fell from 18 to 5. Fix 2: 15 aborts after an isolation flew in a rolled or turned-away attitude; every one kept at least 11.6 m. Revision 6 had a keep-out entry at 6.96 m |
| 3 | Fix the CW EKF divergence (class B) inside 7d? | **No.** It is proposed as revision 8 (below) and left for a later phase | It is a new design (an accelerometer-propagated CW EKF), not a parameter. It needs its own tuning and a new held-out campaign. Changing the design after reading these seeds would spend them |
| 4 | GNC-FDIR-03 | **Fails** in all three nominal Monte Carlo sets: 5.2%, 8.9% and 7.6% against 5% | Every remaining false abort is class B |
| 5 | GNC-GUI-01 | **Fails**: 1 keep-out entry in 500 nominal Monte Carlo runs (11003, 6.86 m) and 1 corridor overrun in the stuck-off set (11528) | 11003 follows the class-B chain, as 10488 did in revision 6. 11528 is an undetected stuck-off thruster (finding 4) |
| 6 | GNC-CTL-01 (2 deg pointing) | **Fails** in 220 of 476 nominal HOLD runs and 12 of 24 rendered runs, up to 6.7 deg | The cause is thruster misalignment (2 deg) with attitude control by thrusters only. Reaction wheels are proposed, not added (owner's rule) |
| 7 | GNC-NAV-05 (99% of gross frames kept out) | **Fails**: 70-90% on the view field, 2.5-9% on rendered frames | Rendered gross frames are mostly small slow errors that the gates cannot tell from good frames. The runs still reach HOLD with NAV-01 met (rendered summary) |
| 8 | GNC-PERF-01 | **Fails on the worst frame**: 145 ms with YOLO on the CPU. The 99th percentile is 54 ms | The 7d navigation step is heavier and still runs in Python. The C++ filters take 11 us against 1.4 ms, but they are not called from the loop yet (revision 8, item 4) |

### Findings

1. **The CW EKF divergence (class B) is the main remaining weakness.**
   1. The CW EKF accepts one frame that moves its estimate by about 1 m, with a velocity error of
      about 0.1 m/s.
   2. The MPC responds at its thrust limit.
   3. From then on the filter rejects every correct frame, and the vision-loss rule or the NIS
      trigger aborts.

   In 11003 the abort burn was computed from the wrong velocity. The chaser kept its 0.1 m/s drift
   toward the target and entered the keep-out zone. Every vision-loss and NIS abort of the revision-7
   Monte Carlo shows this pattern, except two spin-0 dropouts (11108, 11167).
2. **The abort burn can stall after an isolation in APPROACH.**
   - In 12 of the 50 stuck-on runs and 2 of the stuck-off runs, the burn ends with 0.01-0.13 m/s
     left. The allocator cannot give the burn's force and the attitude torque together on eleven
     thrusters.
   - The attitude choice of revision 7 checks the force at zero torque only.
   - Every such run still ends safe: closest 13.3 m, with the range opening.
   - `dv_abort_m_s` books the commanded acceleration while the burn stalls, so it reads up to
     15.7 m/s. The delta-v the thrusters gave is at most 0.94 m/s per run, all manoeuvres included.
   - Revision 6 had the same stall (15 stuck-on runs). Its review missed it; the miss is recorded here.
3. **Seven of 850 Monte Carlo runs never leave INIT** (2, 1 and 2 in the nominal sets, 1 stuck off,
   1 long fault).
   - The start-up check does not pass in 2000 s at 28-45 m.
   - Only 6-45% of frames give a measurement in these runs.
   - The cause is perception at the starting range, which is outside 7d's scope (the far leg is not
     part of 7c or 7d).
4. **A stuck-off thruster that the commands rarely use stays undetected.**
   - 15 of 50 stuck-off faults were never isolated.
   - This is as designed: isolation waits for the commanded mean thrust to cross the detection level.
   - In 11528 the lost -z force (thruster 3) kept the run in APPROACH for 1700 s, with 220 s of
     corridor overrun.
5. **Navigation is more honest than in 7c.**
   - The rendered pose NEES run medians are 6.5, 4.9 and 3.6, against 10.5, 13.6 and 8.1 in 7c.
   - The Gauss-Markov refit did what note 5 asked.
   - The rendered spin-0 CW NEES (median 23) is still overconfident: a static view keeps its range
     bias for the whole run.
6. **The rendered runs did better than the Monte Carlo predicts.**
   - All 24 rendered runs reached HOLD, with no abort, against 7 failures in 24 in 7c.
   - This is consistent with the Monte Carlo rate. At 5-9% false aborts, 0 of 24 has a probability
     of 11-29%.

## Summary

Monte Carlo: revision 7, nominal sets: spin 0 = 200 runs, spin 2 = 200, back-lit = 100. Rendered:
spin 0 = 10 runs (7500-7509), spin 2 = 10 (7510-7519), back-lit = 4 (7600-7603). "Pooled" is the RMS
over every steady HOLD sample of every run that reached HOLD. Rows for "spin 0 / spin 2 / back-lit".

| ID | Requirement | Monte Carlo (revision 7) | Rendered | Verdict |
|---|---|---|---|---|
| GNC-NAV-01 | position <= 2% of range at hold, 1 sigma, per axis | pooled boresight 0.98 / 0.79 / 0.82%, lateral <= 0.17% | pooled boresight 1.77 / 0.57 / 0.74%, lateral <= 0.22% | pass |
| GNC-NAV-02 | attitude <= 3 deg, 1 sigma | **3.16 / 3.07 / 3.18 deg** | **3.44** / 2.46 / 2.93 deg | **fails by 2-15%** (slow view errors, 7d note 11.1) |
| GNC-NAV-03 | spin rate <= 0.1 deg/s, 1 sigma | **0.65 / 0.44 / 0.72 deg/s** (pooled; the diverged runs dominate) | 0.025 / **0.25 / 0.16** deg/s | pass at spin 0 rendered; **fails** otherwise |
| GNC-NAV-04 | NEES / NIS in the 95% band | pose NEES run medians 8.0 / 10.3 / 10.8 | pose NEES 6.5 / 4.9 / 3.6; CW NEES 23.3 / 5.3 / 6.4 | rendered pose passes; **CW fails at spin 0** |
| GNC-NAV-05 | >= 99% of gross frames kept out of both filters | 70 / 81 / 75% | 4.7 / 9.1 / 2.5% | **fails** (decision 7) |
| GNC-NAV-06 | velocity <= 5 mm/s per axis, 99.7% | run medians 1.7-3.1 mm/s; 109 of 476 runs over | run medians 1.1-2.6 mm/s; 6 of 24 runs over, up to 69 mm/s | **fails per run** |
| GNC-GUI-01 | no corridor or keep-out violation | **1 keep-out entry** in 500 (11003); 0 in the abort sweep; 1 corridor overrun in the stuck-off set | 0 of 24; closest 12.6 m | **fails** (decision 5) |
| GNC-GUI-02 | hold error <= 0.5 m, speed <= 2 cm/s, steady | 18 of 476 runs over (worst 1.06 m, 9.8 cm/s) | 1 of 24 (7506: 0.52 m) | **fails in 4% of runs** |
| GNC-GUI-03 | trans <= 1.5, att <= 0.1, abort <= 0.15, total <= 3 m/s | trans <= 0.91; att > 0.1 in 9 of 476 runs (up to 0.30); total <= 1.17 | trans <= 0.54, att <= 0.082, total <= 0.64 | rendered passes; **attitude line fails in 2% of MC runs**; abort line: finding 2 |
| GNC-GUI-04 | all 11 keypoints in the image at the hold | 11 in every HOLD frame | 11 | pass |
| GNC-CTL-01 | pointing <= 2 deg | **220 of 476** HOLD runs over, up to 6.7 deg | **12 of 24** over, up to 3.9 deg | **fails** (decision 6) |
| GNC-FDIR-01 | abort burn <= 2 s after the declared loss | burn at the declaration step in every nominal abort; 37 s after a thruster isolation, by design (note 20) | no abort | pass |
| GNC-FDIR-02 | abort envelope with navigation in the loop | 200 scripted aborts: closest 11.94 m, residual <= 1.0 mm/s, post-burn velocity error <= 5.1 mm/s | | pass |
| GNC-FDIR-03 | false aborts <= 5%, 95% upper bound | **5 / 11 / 3 false aborts: 5.2 / 8.9 / 7.6%** | 0 / 0 / 0 (upper 26 / 26 / 53%) | **fails** (decision 4) |
| GNC-FDIR-04 | thruster isolated <= 5 s; run ends in HOLD or a safe abort | stuck on: 50 of 50 in <= 1.20 s, all safe. Stuck off: 35 isolated, 0 wrong; 11528 ends in APPROACH with a corridor overrun | | stuck on passes; **stuck off fails in 1 of 50** (finding 4) |
| GNC-SW-01 | C++ against Python, 1e-9 relative | `tests/test_cpp_filter.py` passes; timing case agreement 2.6e-13 | | pass |
| GNC-PERF-01 | YOLO + PnP + navigation <= 100 ms per frame on the PC CPU | single process: worst **145 ms** with YOLO on the CPU, **102 ms** on the GPU; 99th percentile 54-56 ms | campaign (three renders sharing the PC): mean 19-46 ms, worst 69-190 ms | **fails on the worst frame** (Python navigation); C++ filters 10.8 us mean |

## Revision 6: the held-out Monte Carlo at `phase7d-tuning`

Run from the clean tag d55c86c, seeds 10000-10849, on 16 Nov from 08:25 to 10:37 UTC (`results/gnc/mc_7d_*`,
`heldout_7d.log`). These figures are kept as found. The rendered stage was stopped at 10:41, before any
of its output was read, so its seeds stayed held out for revision 7.

| Set | Runs | HOLD | Not scripted aborts | GNC-FDIR-03 upper 95% | Keep-out entries |
|---|---|---|---|---|---|
| spin 0 | 200 | 181 | 18 vision loss; 1 run ends in INIT | 13.1%: **fail** | 0 |
| spin 2 | 200 | 193 | 7 vision loss | 6.5%: **fail** | 0 |
| back-lit | 100 | 94 | 5 vision loss, 1 NIS divergence | 11.5%: **fail** | 1 (10488, 6.75 m) |
| stuck on | 50 | 0 | 47 isolated in 1.10-1.20 s and aborted; 3 aborted before isolation | | 0 |
| stuck off | 50 | 5 | 29 isolated (60-641 s after onset), each aborted; 13 vision loss; 3 time out in INIT or APPROACH | | 1 (10510, 6.96 m) |
| long fault | 50 | 49 | 1 vision loss; no fault frame reached a filter | | 0 |
| abort sweep | 200 | (scripted) | | | 0 |

Steady HOLD, nominal sets:
- GNC-GUI-02 (0.5 m): exceeded in 9 of 468 runs, up to 1.65 m.
- GNC-CTL-01 (2 deg): exceeded in 218 of 468 runs, up to 11.9 deg.

GNC-NAV-05: 73-84% of gross frames kept out of both filters.

The review found three causes (design note, section 20):
- **A bug** caused 14 of the 18 spin-0 vision-loss aborts (class A). Degraded frames that the CW EKF
  accepted did not reset the vision-loss count, against note 4.2.
- **A design flaw** caused the stuck-off keep-out entry. The abort burn was flown on eleven thrusters
  that could not give its radial part.
- **The filter divergence of note 19 (finding 3)**, class B, caused the other vision-loss aborts and
  the back-lit keep-out entry.

## Revision 7: the held-out Monte Carlo at `phase7d-tuning-r7`

Run from the clean tag 46def55, seeds 11000-11849, on 16 Nov from 11:26 to 13:36 UTC
(`results/gnc/mc_7d_r7_*`, `heldout_7d_r7.log`).

| Set | Runs | HOLD | Not scripted aborts | GNC-FDIR-03 upper 95% | Keep-out entries | Other ends |
|---|---|---|---|---|---|---|
| spin 0 | 200 | 193 | 5 vision loss | 5.2%: **fail** | 1 (11003, 6.86 m) | 2 stay in INIT |
| spin 2 | 200 | 188 | 8 vision loss, 3 NIS divergence | 8.9%: **fail** | 0 | 1 stays in INIT |
| back-lit | 100 | 95 | 2 vision loss, 1 NIS divergence | 7.6%: **fail** | 0 | 2 stay in INIT |
| stuck on | 50 | 0 | 50 isolated in at most 1.20 s, each aborted safely | | 0 | |
| stuck off | 50 | 5 | 35 isolated (up to 680 s after onset), each aborted safely; 8 vision loss | | 0 | 1 INIT; 11528 stays in APPROACH |
| long fault | 50 | 49 | none; no fault frame reached a filter | | 0 | 1 stays in INIT |
| abort sweep | 200 | (scripted) | 4 before the scripted time (3 NIS, 1 vision loss) | | 0 | |

### The two fixes, measured on new seeds
- **Fix 1 (class A).**
  - Every vision-loss abort has solved frames that the CW EKF rejected (class B), except two spin-0
    runs with a real dropout.
  - No abort has degraded frames that the CW EKF accepted.
- **Fix 2 (abort attitude).**
  - Of the 35 stuck-off isolations, 20 kept the pointing attitude, 9 rolled and 6 turned away.
  - Every reoriented burn in HOLD waited 36-38 s, finished with a residual below 0.001 m/s and kept
    at least 11.6 m.
  - No thruster-fault abort entered the keep-out zone.
  - In APPROACH, burns flown in the rolled attitude can stall (finding 2).

### 11003: the keep-out entry
1. At 1197 s in HOLD, the CW EKF accepts a frame that moves its estimate 0.94 m along-track and
   leaves a 0.07-0.10 m/s velocity error.
2. The MPC brakes and then pushes at its 0.01 m/s² limit. The true along-track velocity reaches
   +0.117 m/s, toward the target.
3. From 1212 s the CW EKF rejects every correct frame. Its estimate stays 0.09 m/s off, and its
   position error grows to 3.3 m.
4. The vision-loss rule aborts at 1241 s. The burn is the nominal 0.062 m/s, computed from that
   estimate. It finishes as designed (residual 0.9 mm/s), but the 0.09 m/s error stays in the true
   velocity.
5. The chaser enters the keep-out zone 30 s later and comes to 6.86 m.

## The rendered verification

24 rendered runs (Blender, frozen YOLO, frozen PnP) at revision 7, three at a time, from 13:36 to
00:12 UTC. All 24 reached HOLD and stayed there. There was no abort and no corridor or keep-out
violation, and the closest approach was 12.6 m. 7c had 3 false aborts and 2 restart failures in its
24.

| Set | Hold error, worst | Pointing, worst | Attitude RMS (pooled) | Spin rate RMS | Gross frames kept out | Restarts, max per run |
|---|---|---|---|---|---|---|
| spin 0 | 0.52 m (7506) | 3.9 deg | 3.44 deg | 0.025 deg/s | 61 of 1298 | 3 |
| spin 2 | 0.21 m | 2.7 deg | 2.46 deg | 0.25 deg/s | 76 of 832 | 2 |
| back-lit | 0.21 m | 2.7 deg | 2.93 deg | 0.16 deg/s | 10 of 393 | 0 |

Perception on these runs: 1.1%, 0.7% and 0.8% gross frames, and 3.2%, 1.8% and 1.6% failed frames. The
rendered set cannot verify FDIR-03 on its own. With 0 of 24, the 95% upper bound is 11.7% pooled, so the
Monte Carlo sets the rate.

## Timing and the C++ filter (GNC-PERF-01, GNC-SW-01)

GNC-PERF-01 counts YOLO + PnP + navigation per frame. Rendering is excluded (it stands in for the
camera), and so is the first frame (YOLO's warm-up). Two single-process runs on fresh seeds ran from
the clean merged commit 0b809c9 in a separate worktree, on an idle PC, on 17 Nov from 00:29 to 02:12
UTC:

| Run | YOLO on | frames | mean | 99th percentile | worst frame | YOLO + PnP alone, worst |
|---|---|---|---|---|---|---|
| seed 7700, 120 s at the hold, 2 deg/s | CPU | 1 199 | 35.7 ms | 54.3 ms | **145 ms** | 92.2 ms |
| seed 7701, spin 2, full approach and HOLD (1291 s) | GPU | 12 910 | 22.6 ms | 55.5 ms | **102 ms** | 52.5 ms |

**GNC-PERF-01 fails as written on its worst frame** (145 ms on the CPU), while its 99th percentile
passes with a margin of 1.8x. 7c's runs gave 50.6 ms and 68.5 ms.
- The extra time is in the navigation step, which is still Python. It is longer in 7d: two filters,
  the shadow MEKF, the FDIR checks and the degraded solve.
- The worst frames come in INIT, where the start-up check runs as well.

The C++ filters, timed on the same 3000-step case (seed 9100, `gnc/time_filters_7d.py`,
`results/gnc/filter_timing_7d.json`):

| Filter | C++ mean / 99th / worst | Python mean / 99th / worst |
|---|---|---|
| MEKF (18 states) | 10.8 / 22.7 / 112 us | 1386 / 7195 / 33 683 us |
| CW EKF (10 states) | 1.4 / 2.9 / 23 us | 111 / 230 / 3337 us |

The C++ and Python outputs agree to 2.6e-13 relative on this case, inside GNC-SW-01's 1e-9.

With the filters in C++, YOLO + PnP + filters would come to at most about 92.5 ms on the CPU.
This is an estimate from separately timed parts, not an end-to-end measurement, and the FDIR checks
and the start-up check would still be Python. **Verdict: fails as written with the Python
navigation.** The fix is to call the C++ filters from the loop. This is a binding, not new
algorithms, and it is part of revision 8.

## Figures

- `results/figures/gnc_7d/keep_out_chain_11003.png` (`gnc/plots_7d.py`): run 11003 around its abort.
  Range, the true and the estimated along-track velocity, and the frames the CW EKF accepted. The
  class-B chain is visible: one bad update, the MPC's response, then a filter that rejects every
  correct frame.
- `results/figures/gnc_7d/approach_7510.gif` (`gnc/animate_7d.py`, 3.3 MB): the rendered held-out run
  7510 (spin 2) from INIT to HOLD. It shows the camera frame with the true and filter keypoints, and
  the Hill-frame track inside the corridor.

## Revision 8 (proposed, not done)

The order follows what the evidence supports. Each item needs tuning seeds and a held-out campaign of
its own.

1. **An accelerometer-propagated CW EKF** (note 19 proposal):
   - It propagates on the measured delta-v instead of the commanded one.
   - It adds a rejection-streak rule: after N solved frames in a row that both filters reject, it
     re-initialises the CW EKF from the latest PnP position and the MEKF's consistency check.
   - Today a rejection streak ends in a vision-loss abort. With this rule it ends in a restart.
2. **A safer abort when the filter is in doubt.** When the abort is declared during a rejection
   streak, the burn should be sized for the worst velocity error that is still consistent with the
   last accepted frame. For example, add the along-track part needed to cancel 0.1 m/s toward the
   target. It should not be computed from the locked estimate.
3. **An abort attitude check that includes the attitude torque.** It would remove finding 2's stall.
   Book `dv_abort_m_s` as delivered delta-v.
4. **The C++ filters called from the loop** for GNC-PERF-01's worst frame.
5. **Reaction wheels** for GNC-CTL-01 (proposed since 7d note 16).

## Known limits

- The images come from the training renderer, so every number here is an upper bound on performance
  with real imagery.
- The view field (the Monte Carlo error model) reproduces the rendered errors' size and time
  correlation (note 17). It under-produces PnP flips (note 11.3).
- The far leg (100-30 m) is neither rendered nor in the field. The 7 runs that stay in INIT show that
  the start of the rendered leg is already marginal.
- No eclipse occurs in these runs.
- The chaser's attitude knowledge has a modelled error (note 6). There is no star tracker or gyro
  model beyond it.
