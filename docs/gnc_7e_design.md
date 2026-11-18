# Phase 7e design note: revision 8 of the closed loop

Revision 3, 2026-11-17 (revision 1; section 12: the abort stall found while implementing; section 13: V2's streak rule in the MEKF search). Branch `phase7e-gnc-r8`, from `main` at 3942840 (Phase 7 merged, 7d closed at
the tag `phase7d-reviewed`). The owner asked to start revision 8 and delegates the reviews to Claude.
This note is written before any code. It starts from the five items that the end-of-7d review proposed
(`docs/gnc_7d_results.md`, "Revision 8") and revises them on new evidence (section 2).

## 1. Scope

In scope, in the order of the evidence:

1. **The CW EKF restart** (class B, GNC-FDIR-03, GNC-GUI-01, GNC-GUI-02): section 3.
2. **The abort-attitude check with the torque**, and the abort delta-v booked as delivered
   (7d finding 2, GNC-FDIR-04, GNC-GUI-03): section 4.
3. **The C++ filters called from the loop** (GNC-PERF-01's worst frame): section 5.
4. **A comparison case for the accelerometer as the CW EKF's input** (the 7d review's item 1): section 3.4.

Out of scope:
- **Reaction wheels** (the 7d review's item 5, GNC-CTL-01). The owner's rule is that attitude control
  stays on thrusters; wheels are proposed, not added. GNC-CTL-01 stays failed.
- **The abort sized for the velocity doubt** (the 7d review's item 2). Dropped, section 3.5.
- The far leg, eclipse, real imagery, retraining: as in 7d.

## 2. What the revision-7 runs show (diagnosis)

The revision-7 Monte Carlo (seeds 11000-11849) was read in the end-of-7d review, so it is no longer
held out. It is used here as diagnosis and, below, as the tuning set. The scripts are in
`gnc/restart_diagnosis_7e.py`. Numbers are over the three nominal sets (500 runs).

**2.1 Coasting does not create the velocity error.** In every one of the 15 vision-loss aborts, the CW
velocity error changes by at most 0.13 cm/s over the 30 s rejection streak before the abort. The
filter coasts on the commanded thrust, and that input is accurate enough. So propagating on the
accelerometer (the 7d review's item 1) would not have changed these aborts.

**2.2 The velocity error comes in at a disagreement restart.** The 7d flag (7d note 4.1) restarts the
CW EKF on the MEKF position after 20 flagged frames agree with the MEKF's coasting prediction. The
restart keeps the velocity but resets its sigma to 0.1 m/s (`initial_sigma_v_m_s`). The next frames,
often still in the burst, then pull the velocity:

| Runs | With a disagreement restart | A restart added > 1 cm/s of velocity error | Worst added |
|---|---|---|---|
| 19 aborted (vision loss or NIS) | 14 | 12 | 29.8 cm/s |
| 476 reaching HOLD | 81 | 76 | 22.7 cm/s |

- An abort follows in 14 of 95 runs with a restart (15%) against 5 of 405 without (1.2%; the 405
  include the 5 runs that stay in INIT). Of the 131 restarts, 110 added more than 1 cm/s.
- **All 18 GUI-02 failures** (hold error > 0.5 m or speed > 2 cm/s) are runs with a restart. None of
  the 395 runs without one fails GUI-02.
- 11003 (the keep-out entry): a burst of 0.35-0.6 m frames; the restart moves the along-track estimate
  by 0.82 m; within 1.5 s the velocity error goes from 0.2 to 11 cm/s; the MPC brakes at its
  10 mm/s^2 limit; the CW EKF then rejects every good frame.

**2.3 The restart usually adopts the burst.** At the 131 restarts, the CW position error was:

| Restart position | Median | 90th percentile | Best of the three |
|---|---|---|---|
| none (CW estimate kept) | 0.17 m | 0.84 m | 92 |
| the MEKF position (7d) | 0.45 m | 1.43 m | 19 |
| the median of the last 20 frames | 0.59 m | 1.51 m | 20 |

The 7d arbitration ("the frames agree with the MEKF, so the CW EKF is the wrong one") is wrong in
about 70% of cases. The MEKF's position sigma is wider than the CW EKF's, so a burst of 0.3-0.6 m
passes the MEKF's coasting gate. Agreement with a wider filter is weak evidence.

**2.4 Five aborts have no restart.** 11167 (a real dropout); 11200 and 11201 (both filters reject
frames 0.2-0.3 m off for 30 s while the CW EKF is 0.3-0.4 m off and overconfident); 11382 and 11468
(NIS divergence). These set the floor of section 3 alone.

**2.5 A constant offset cannot be told from a constant bias.** A camera alone cannot separate "the
estimate is 0.5 m off" from "the frames are 0.5 m off" if either lasts. This is the range-bias
consider state of 7b. No restart rule can be always right, so the design bounds the harm instead.

## 3. The CW EKF restart (item 1)

### 3.1 Principle

A restart may correct the **position**. It must not create a **velocity**. Over the seconds of a burst
the true velocity changes only by the thrust the chaser applied, which the filter already propagates
(2.1). So a restart keeps the velocity estimate and a velocity covariance that is justified by the
input's error, not the start-up 0.1 m/s.

### 3.2 Velocity covariance at a restart

At a restart at time t_r, after a flag set at t_f:

    P_vv(t_r) = P_vv,coast(t_r) + diag(sigma_in^2),   sigma_in = eps_u * sum_k |u_k| dt   (k over [t_f, t_r])
    P_rho,rho = R_H + sigma_k^2 b b^T,  P_rho,v = 0,  c and k as in cw_ekf.initialise

- P_vv,coast is the CW EKF's own velocity block, propagated through the flag (it coasted).
- eps_u = 0.035 for the commanded input: the 2 deg thruster misalignment of the 7d dispersion, plus
  attitude knowledge (60 arcsec, 3e-4).
- Worst case: the MPC at its 0.01 m/s^2 limit for the whole 30 s vision-loss window gives
  sigma_in = 0.035 x 0.3 = 10.5 mm/s, ten times less than 0.1 m/s. A hold with the thrusters nearly
  idle gives well under 1 mm/s.

### 3.3 Variants compared on the tuning set

| Key | Disagreement restart | Rejection-streak restart |
|---|---|---|
| R7 | on the MEKF position, sigma_v reset (7d, the baseline) | none |
| V1 | on the MEKF position, velocity kept (3.2) | none |
| V2-50, V2-150 | **none**: a burst coasts both filters, as 7d 4.1 does for frames that fail the MEKF too | after N = 50 or 150 solved frames that the CW EKF rejected in a row, position-only on the median of the last 20 frames, velocity kept (3.2) |

- V2 follows 2.3: keeping the CW estimate is best in 70% of disagreements. A long streak is then the
  only evidence that the CW EKF is wrong (2.4: 11200, 11201), and a long streak is rare.
- A streak restart counts as an accepted frame for the vision-loss rule. More than 3 streak restarts
  in 300 s end in an abort with the new reason "navigation inconsistency", so a run cannot cycle.
- While the flag is set, the MEKF keeps its 7d rule (attitude rows only), in every variant.

**Selection rule, fixed now.** On the 500 nominal tuning runs, at the new commit:
1. A variant with a keep-out entry, or more corridor violations than R7, is out.
2. Fewest aborts not scripted wins.
3. Ties (within 2 aborts): fewer GUI-02 failures, then fewer restarts.

### 3.4 The accelerometer as the CW EKF's input (comparison case)

The 7d review proposed propagating the CW EKF on the measured specific force. Variant **A**: the chosen
variant of 3.3, with the input u_H replaced by the accelerometer's measured delta-v over the step,
rotated to H with the attitude estimate, **while any thruster fires**. With the thrusters off, the
input stays zero, so the 1e-4 m/s^2 residual bias does not integrate during a coast. Then eps_u in 3.2
becomes 1.3e-3 (scale plus misalignment) and bias x firing time.

Expected effect: none on nominal runs (2.1). It may help the undetected stuck-off case (7d finding 4,
11528), where the commanded and delivered force differ by up to 1 N.

Adopted only if, on the tuning set, it lowers the aborts not scripted or the GUI-02 failures and
raises neither, in the nominal sets or the stuck-off set.

### 3.5 Why the "abort sized for the doubt" is dropped

- The doubt came from the restart's velocity (2.2), which 3.2 removes at the source.
- Adding 0.1 m/s to the nominal 0.062 m/s burn would exceed GUI-03's 0.15 m/s abort line on every
  abort.
- The abort burn stays computed from the estimate. GNC-FDIR-02's sweep checks it with navigation in
  the loop.

### 3.6 Bounded harm

A position-only restart adopts at most the error of the frames it lands on.
- **V2 (the frame median):** the per-run maximum of the 2 s median PnP error in HOLD, over the 476
  tuning runs that reached HOLD, is:
  - along the boresight: 99th percentile 1.16 m, maximum 2.97 m;
  - lateral: 99th percentile 0.14 m, maximum 0.47 m.
- **V1 (the MEKF position):** in 7d the restart moved the estimate by up to 4.46 m (99th percentile
  2.98 m).
- **Margins at the 13 m hold:**
  - keep-out (7 m): 13 - 2.97 = 10.0 m, so 3.0 m of margin;
  - corridor (10 deg, 2.29 m lateral): 2.29 - 0.47 = 1.8 m of margin;
  - V1's 4.46 m worst case leaves 1.5 m of keep-out margin. This is thinner, and it is one reason
    V2 is listed.

## 4. The abort attitude with the torque, and the delivered delta-v (item 2)

### 4.1 The check

7d checks a candidate attitude with `allocation.force_feasible`. Thrusts are non-negative and
unbounded, the torque is zero, and the force is a direction. The burn then stalls in 14 runs: the
allocator cannot give the force and the attitude torque together on eleven 1 N thrusters
(7d finding 2).

New check, per candidate attitude: the largest burn acceleration s the remaining thrusters can give
while also giving any attitude torque in a box of half-width tau_m.

    maximise s  subject to  B_F t = s m F_hat,  B_tau t = tau_j,  0 <= t <= f_max,  for each corner tau_j of [-tau_m, tau_m]^3

- The torque set is a box, so feasibility at its 8 corners means feasibility inside it (convexity).
- s_c = min over the corners is the candidate's capability. Each LP is solved by scipy HiGHS: 8 LPs
  per candidate, 32 per abort, once per abort.
- Choice: the first candidate in the 7d order with s_c >= a_abort (0.01 m/s^2). If none, the
  candidate with the largest s_c, burned at a = s_c (a longer burn) with the 7d order breaking ties.
- tau_m: the 99th percentile of the commanded attitude torque per axis during the abort burns of the
  tuning stuck-on and stuck-off sets (11000-11849 layout), fixed before any held-out run. The
  expected size: thrust misalignment at 1.5 N, 2 deg and a 0.6 m arm gives 0.03 N m.

### 4.2 The booking

`dv_abort_m_s` becomes the delivered delta-v: the accelerometer's measured delta-v over the burn, in
H. Today it is the commanded acceleration times dt. The commanded figure stays in the summary as
`dv_abort_commanded_m_s`, so a stall shows as the difference.

## 5. The C++ filters in the loop (item 3)

- A shared library built from `cpp/nav` with a C interface: one MEKF-GM step and one CW step on flat
  double arrays.
- `gnc/cpp_nav.py` loads it with `ctypes` (standard library) and falls back to the numpy filters when
  the library is not built, so CI and a fresh checkout still run.
- `nav.backend: python | cpp` in `configs/gnc/nav.yaml`. The restart logic, the flag and the gates
  stay in Python; only the filter maths moves.
- GNC-SW-01 extends to the loop: the same seed with the two backends gives the same mode history and
  final state to 1e-9 relative.
- PERF-01 is measured again with single-process timing runs on new seeds (7701 and 7700 layout) with
  the C++ backend.

## 6. Requirements

The 7a-7d IDs apply unchanged. New:

| ID | Requirement | Test |
|---|---|---|
| GNC-NAV-07 (new) | a CW EKF restart adds at most 5 mm/s to the velocity error (the 3 sigma of NAV-06), in 99% of restarts | Monte Carlo logs; `tests/test_fdir_nav.py` restart unit tests |
| GNC-FDIR-05 (new) | every abort burn after a thruster isolation delivers its delta-v to 5 mm/s; `dv_abort_m_s` is the delivered delta-v | stuck-on and stuck-off sets; `tests/test_fdir_thrusters.py` |
| GNC-SW-04 (new) | the loop runs with the C++ filters and, without the library, with the numpy filters; the two give the same run to 1e-9 | `tests/test_cpp_nav.py` |

## 7. What I expect

Stated before any run:

- **GNC-FDIR-03.** The 14 aborts with a restart go away or become harmless. Floor from 2.4: 1 / 3-4 / 1
  false aborts (spin 0 / spin 2 / back-lit). At N = 200, at most 4 passes (4.5%); at N = 100, at most
  1 passes (4.7%). So a pass is possible but not sure, most at risk at spin 2 (NIS aborts 11382-type,
  which this revision does not touch).
- **GNC-GUI-02.** From 18 of 476 to a few. **GNC-GUI-01**: no keep-out entry from the class-B chain.
- **GNC-NAV-06** improves with it (the same velocity kicks). **GNC-NAV-02, 03, 05, CTL-01**: unchanged.
- **GNC-PERF-01.** With the C++ filters, the worst frame loses most of the 50+ ms of Python navigation.
  The YOLO + PnP worst frame (92 ms on the CPU) leaves only 8 ms of margin, so a pass on the worst
  frame is not sure.

## 8. Seeds and campaigns

| Set | Seeds | Use |
|---|---|---|
| tuning: variants of 3.3 and 3.4, tau_m | 11000-11849 (the revision-7 Monte Carlo, already read) | selection rules of 3.3, 3.4 and 4.1 |
| regression | synthetic tuning sets 7010-7054 | no run ends differently except by the intended mechanism |
| Monte Carlo (held out) | 13000-13849, the 7d layout | every Monte Carlo row |
| rendered verification (held out) | 7800-7819 (10 per spin), 7900-7903 back-lit | every rendered row |
| PERF-01 | 7702 (CPU), 7703 (GPU) | single-process timing |

- The tuning set was the revision-7 held-out set. Its numbers after this revision are in-sample and
  are reported as tuning. Only 13000-13849 and the new rendered seeds are evidence.
- The campaign starts from a clean tag `phase7e-tuning`, with the hygiene rules of 7d.
- Cost: 500 nominal tuning runs take about 1.3 h per variant (4 variants plus A), the held-out Monte
  Carlo about 2.3 h, the rendered set about 10.5 h. The 7d cost rule applies (over 1.5 times: 6
  rendered runs per spin).

## 9. Configuration and code plan

- `configs/gnc/nav.yaml`:
  - `fdir.disagreement_restart: mekf | keep_velocity | none`;
  - `fdir.streak_restart_frames: null | N`, `fdir.streak_restart_limit: [3, 300.0]`;
  - `cw_ekf.input_error_fraction: 0.035`, `cw_ekf.accelerometer_input: false`;
  - `backend: python`.
- `gnc/cw_ekf.py`: `restart_position(state, rho, r_h, ..., sigma_in)`, which keeps the velocity
  block (3.2).
- `gnc/fdir_nav.py`: the variants of 3.3, the streak counter and its limit.
- `gnc/mode_manager.py`: the "navigation inconsistency" abort reason.
- `gnc/allocation.py`: `burn_capability(b, force_dir, mass, f_max, tau_m)` (4.1).
- `gnc/abort.py`: the choice by capability and the delivered booking (4.2).
- `gnc/cpp_nav.py`, `cpp/nav/capi.cpp` (5).
- `gnc/restart_diagnosis_7e.py` (section 2).
- Tests for each, in `tests/`.

## 10. Known limits

- Bounded harm, not detection: a burst that outlasts the streak length is adopted (2.5, 3.6).
- The NIS-divergence aborts (11382, 11468 type) are not addressed.
- The tuning set is the revision-7 held-out set; the selection is made on it, the verdict on new seeds.
- GNC-CTL-01 stays failed (no reaction wheels).

## 11. Decisions (delegated review of revision 1)

| # | Question | Decision | Reason |
|---|---|---|---|
| 1 | Keep the 7d review's item 1 (accelerometer-propagated CW EKF) as the fix for class B? | **No**: it becomes the comparison case 3.4 | 2.1: coasting adds at most 0.13 cm/s over 30 s; the error enters at the restart (2.2) |
| 2 | Keep the restart onto the MEKF position? | **Compare** (R7, V1, V2) by the rule of 3.3 | 2.3: it is wrong about 70% of the time, but V1 alone already removes the velocity kick |
| 3 | Size the abort for the doubt (item 2)? | **No** | 3.5: GUI-03's abort line, and the cause is removed |
| 4 | Reaction wheels (item 5)? | **No** | The owner's rule |
| 5 | Reuse 11000-11849 as tuning seeds? | **Yes**, reported as in-sample | They were read in the 7d review; new held-out seeds 13000-13849 and rendered 7800-7819 / 7900-7903 are unused |

## 12. Changes found while implementing (revision 2)

**12.1 The torque-aware attitude check (4.1) is dropped; the stall is a termination problem.**

The check of 4.1 was implemented and tabulated before any run. With tau_m = 0.03 N m it chooses the
same attitude as 7d for each of the 12 lost thrusters, at the hold and at 20 m closing at 0.05 m/s,
and every choice gives the full 0.01 m/s^2. So it would not have changed the stalls, and it is removed.

A traced rerun of 11569 (thruster 2 stuck on, isolated, the burn flown rolled) shows the mechanism:
1. During the 40 s reorientation, the attitude control's torques on eleven thrusters also push the
   chaser. 28 mm/s accumulate along -x_A, the one force direction thruster 2 gave (cross-track).
2. The burn then delivers the radial and along-track parts in about 20 s (they fall to 0.3 mm/s).
3. The 28 mm/s left lie along the lost direction. The allocator gives about 0 N of the 1.5 N asked,
   so the per-axis end rule is never met and the burn stays active to the end of the run. The
   accelerometer bias (1e-4 m/s^2) then grows the "remaining" to 137 mm/s over 1500 s, and the
   commanded booking reads 15.7 m/s.

In all 7 stalled revision-7 burns the allocator gives under 10% of the asked force from 6-44 s into
the burn onward, with 3-50% of the delta-v left.

**Rule (replaces 4.1):** an abort burn ends, marked stalled, when the thrusters give under 10% of the
asked force along it for `abort.stall_end_s` (2 s, fixed now). The remainder stays in `burn_residual_m_s`,
and `burn_stalled` is reported.
- Why this is safe: in the traced case the remainder is cross-track. Cross-track CW motion is a pure
  oscillation with no secular drift, and it is perpendicular to the approach axis, so it only adds range.
  Whether every stalled remainder is of this kind is checked on the fault sets (GNC-FDIR-05 keeps its
  5 mm/s bound and is expected to fail in the stalled runs, which the results will count).
- GNC-FDIR-05 is restated: every abort burn after an isolation either delivers its delta-v to 5 mm/s or
  ends stalled within 2 s of the stall, with no keep-out entry; `dv_abort_m_s` is the delivered delta-v.

**12.2 First tuning numbers (in-sample, for the record before the selection).** At the time of writing,
V1 has finished its three sets: aborts not scripted 5 / 12 / 4 (R7: 5 / 11 / 3), no keep-out entry
(R7: 1), GUI-02 failures 2 / 1 / 3 (R7: 7 / 6 / 5). V1 removes the velocity kick (velocity error at the
abort at most 0.56 cm/s, against up to 20 cm/s), but not the lock-out: its restart lands on the MEKF
position, which has taken in the burst, so the CW EKF ends up 0.8-1.6 m off and then rejects the good
frames for 30 s. Section 7's expectation for FDIR-03 under V1 was wrong. The selection rule of 3.3 is
applied unchanged once V2-50 and V2-150 finish.

## 13. V2's streak rule while the MEKF searches (revision 3)

**What the V2-50 tuning runs showed.** V2-50's 8 spin-2 aborts are all vision-loss aborts with the
same end state. In the 30 s before each abort, 301 frames had a PnP solution, the MEKF had been dropped
by its rejection counter (20 rejections, Phase 5's guard) and was searching, and the 7d guarded restart
(7d note 18) refused every start-up triple. That guard lets the MEKF restart only on frames the
*coasting* CW EKF accepts, and the CW EKF was 0.25-1.25 m off with a small covariance. So neither
filter could take a frame again: a deadlock, ended by the vision-loss rule.

**Why V2 missed it.** The streak counter of 3.3 ran inside the two-filter step, which runs only while
the MEKF exists. Once the MEKF drops (after 2 s), the counter stops below 50, so V2-50 and V2-150 never
restart the CW EKF in this state. Note 3.3 states the rule as "N solved frames that the CW EKF did not
accept in a row". In the search, the CW EKF accepts none, so the rule covers this state. The code
did not, so this is an implementation gap, not a new rule.

**Fix.** While the MEKF searches, every solved frame counts towards the CW streak (no frame is
accepted), with the same N, the same position-only restart on the median of the last 20 frames, the same
input error and the same limit of 3 restarts in 300 s. A guarded MEKF restart ends the streak.

**Consequences for the tuning.**
- V2-50's results so far (3 / 8 / back-lit aborts) are of the incomplete code. They stay recorded and
  are not used for the selection.
- V2-150 was stopped before it started.
- Both are rerun with the fix on the same seeds, and the selection rule of 3.3 is applied to R7, V1,
  and the two rerun V2 variants.
- This is a correction made after reading in-sample tuning results, which is allowed for tuning seeds.
  The held-out seeds remain unread.

**Two defects in the first fix, found on its first rerun (stopped at 12:34 UTC, results not used).**
1. The search counted every solved frame, since the CW EKF takes none there. So a CW EKF that had just
   restarted onto the frames still restarted every 50 frames. A frame now counts only if it fails
   the CW EKF's gate, applied as the guarded restart applies it.
2. The "navigation inconsistency" trigger latched. Set in INIT, where the mode manager ignores
   triggers, it aborted the run on entering APPROACH minutes later (11002). It now holds only on
   the step the limit is hit.

A spot check on four spin-0 seeds after both fixes: 11002 reaches HOLD. 11014, 11059 and 11065 still
end in "navigation inconsistency" with real repeated streak restarts at a static view, the "frames
are bad" case of 2.4-2.5. No threshold is changed for them: the comparison of 3.3, with V2-50 and V2-150
rerun on the fixed code, decides whether the streak rule earns its place over V1.

## 14. The restart selection (note 3.3 applied)

Tuning seeds 11000-11499 (spin 0 / spin 2 / back-lit; in-sample), all on the code of note 13 except R7
(the revision-7 runs) and V1 (632415d; the search fix does not touch V1's path).

| Variant | Aborts not scripted | Keep-out | Corridor | GUI-02 failures | Streak restarts |
|---|---|---|---|---|---|
| R7 | 5 / 11 / 3 = 19 | 1 | 0 | 18 | - |
| V1 | 5 / 12 / 4 = 21 | 0 | 0 | 6 | - |
| V2-50 | 6 / 2 / 0 = 8 | 0 | 0 | 19 | 351 in 176 runs |
| **V2-150** | **1 / 5 / 1 = 7** | **0** | **0** | **4** | 39 in 30 runs |

- Step 1 removes R7 (one keep-out entry). Step 2: V2-150 has the fewest aborts not scripted. V2-50 is
  within 2, and step 3 decides on GUI-02, 4 against 19. **V2-150 is chosen.**
- V2-150's aborts: 6 NIS divergence (5 at spin 2, 1 back-lit) and 1 vision loss; none is
  "navigation inconsistency".
- Why V2-50 fails GUI-02: all 18 of its HOLD speed failures (0.02-0.04 m/s) are runs with a streak
  restart, against 151 of the 474 passing HOLD runs. At N = 50 (5 s), the streak fires on ordinary runs
  of rejected frames, and each position step in HOLD makes the controller chase it. At N = 150 (15 s) the
  rule fires about 9 times less often, and both of V2-150's speed failures also have a restart. A smoother
  handover (blending the restart in over a few seconds) is a candidate for a later revision, not 7e.
- Variant A (note 3.4) is now compared against V2-150 on the same nominal sets plus the stuck-off set
  11500-11549.

**Stuck-off reference (11500-11549, run for note 3.4's comparison).**

| Variant | HOLD | Aborts: isolation / vision loss / NIS | Runs with a corridor violation | Keep-out |
|---|---|---|---|---|
| R7 | 5 | 35 / 8 / 0 | 1 (11528) | 0 |
| V2-150 | 5 | 42 / 0 / 1 | 3 (11523, 11528, 11549) | 0 |

- All three corridor runs have the same fault: thruster 3 stuck off and not detected for 900-1200 s (it
  starts at 407 s, 392 s and 566 s). This is 7d's stated limit, unknown thrust dragging both filters (7d note 19).
- In R7, 11523 and 11549 ended early in a vision-loss abort (at 1069 s and 1367 s). That abort came from the
  restart chain, not from the fault, and it happened to end the drift. V2-150 keeps the navigation
  usable (2 and 5 streak restarts), so the approach goes on until the monitor isolates thruster 3. By then the
  vehicle is up to 0.31 m (11523) and 0.18 m (11549) outside the corridor. Nearest distance: 12.98 m and 12.81 m.
- The selection rule of 3.3 is stated on the nominal sets and is not changed after the fact. This is recorded as
  a cost of V2-150: removing a false abort also removes the accidental protection it gave. Variant A is
  meant for exactly this case, and 3.4's rule includes the stuck-off set.

**Variant A (note 3.4's rule): not adopted.**

| Set | V2-150 | V2-150 + A |
|---|---|---|
| stuck-off 11500-11549 | 42 isolations, 1 NIS abort, corridor in 3 runs, GUI-02 2 | 50 isolations, no other abort, no corridor run, GUI-02 0 |
| spin 0 11000-11199 | 1 abort (vision loss), GUI-02 3 | 3 aborts (2 vision loss, 1 inconsistency), **GUI-02 19** |

- A does what 3.4 expected on the stuck-off set: it isolates all 50 faults, 11528 included, and removes the
  corridor runs. On nominal runs, however, it doubles the HOLD position error (median of the steady maximum
  0.15 -> 0.28 m; along-track navigation RMS 0.088 -> 0.15 m). 18 of the 19 failures are position failures.
  The likely cause is the HOLD pulses. Each one switches the input to the accelerometer, so the CW EKF integrates
  the accelerometer's noise and its 1e-4 m/s^2 bias and grows the input error by bias x dt. This is not traced
  further in 7e.
- The rule requires that A raise neither the aborts nor GUI-02 in any set. It fails on spin 0, so the campaign was
  stopped there (17 Nov 17:15 UTC; spin 2 partial, back-lit not run) and those runs are not read.
- Proposed for a later revision: use the accelerometer input only once a monitor finds a commanded/measured
  mismatch, the case it helps. 7e keeps `accelerometer_input: false`.

**The 7e configuration** (`gnc/make_7e_scenarios.py`, `configs/gnc/scenario_7e_*.yaml`): the 7d scenarios plus
`fdir.disagreement_restart: none`, `fdir.streak_restart_frames: 150`, `fdir.streak_restart_limit: [3, 300]`,
`cw_ekf.accelerometer_input: false`, `abort.stall_end_s: 2.0` (in a scenario `gnc:` block, now merged into
gnc.yaml like `nav:`). The two PERF-01 scenarios also set `backend: cpp`.

## 15. The HOLD timer cut aborts short (found on the held-out Monte Carlo, 18 Nov)

**Defect.** `gnc/sim.py` ended a run `hold_duration_s` (300 s) after HOLD entry, even after the run had left
HOLD for ABORT. An abort late in HOLD was therefore logged only to that point.
- 40 of the 850 held-out runs are affected: 36 scripted aborts and 4 stuck-off isolations. In 7d's
  revision-7 campaign, 44 runs were affected.
- In 38 of them the burn had finished and only the coast after it was cut. 13542 and 13528 stopped 12 s
  and 37 s after the abort, before the burn started (the vehicle was turning to the rolled attitude). The
  rendered seed 7809 is affected too (a vision-loss abort 109 s before the timer).
- Effect on the evidence: the coast after these aborts was not observed. GNC-GUI-01 (keep-out) and
  GNC-FDIR-05 are under-observed for them. Nothing before the cut changes.

**Fix.** The HOLD timer ends a run only while no abort has been entered. An abort runs to the abort's own
stop, `post_burn_log_s` after abort entry with the burn ended. Test:
`tests/test_abort.py::test_an_abort_late_in_hold_runs_its_burn_and_coast_past_the_hold_timer`.

**Rerun.** This is a stop-condition fix, not a GNC change: every run is identical up to its old end.
- The held-out sets that hold affected runs (`mc_7e_abort`, `mc_7e_fault_stuck_off`) and the rendered seed
  7809 are rerun on the same seeds from the fixed commit, into `*_r2` directories.
- Each rerun is checked to match the first run, row for row, up to the first run's last row. The other sets
  stand as run.
- This reuses held-out seeds, which is allowed here because nothing was tuned: the configuration and the
  GNC code are unchanged.
