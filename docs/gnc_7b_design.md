# Phase 7b design note: the navigation filter in the loop

**Status: revision 2.2, implemented and reviewed (end-of-7b review at the top of `docs/gnc_7b_results.md`); 7b closed.** The review of revision 1 was
delegated to Claude by the project owner on 2026-11-13 ("you do the review and finish the work");
section 10 records the decisions and the review findings, and the changes they made to
sections 2 to 7 are marked **(rev 2)**. 7b replaces the perfect navigation of 7a
with the Phase 5 MEKF for the target's attitude and spin, a new CW-based EKF for relative position
and velocity, a measurement-error model taken from the Phase 4 calibration, outliers, and a thruster
minimum on-time. Everything else of 7a stays frozen: `gnc/` modules, `configs/gnc/*.yaml`, the
requirement IDs. Branch `phase7b-gnc-filter` from the 7a baseline (commit 68dd884).

## 1. Scope

In: `gnc/navigation.py` becomes real; a synthetic PnP measurement generator with the calibrated R,
time correlation, an orientation-dependent (tumble-correlated) component, a range bias, lighting,
gross outliers and failures; a CW EKF; the Phase 5 guard; the vision-loss counter fed by real
accept/reject decisions; thruster minimum on-time; NEES and NIS consistency machinery; a tuning
seed set and a held-out seed set; the Monte Carlo at 0 and 2 deg/s.

Out: rendered images and YOLO (7c: the generator here is what 7c replaces with the real pipeline);
thruster misalignment and stuck thrusters, gyro bias, Sun dispersion, the full 200-run campaign,
the C++ filter (7d). The chaser's own attitude is assumed known (section 2.5).

## 2. Navigation architecture

### 2.1 Overview

Two filters, both at 10 Hz on the same PnP measurement, each using its own block of the
calibrated R:

| Filter | States | Measurement | Owner of |
|---|---|---|---|
| **MEKF, Gauss-Markov variant** (`filter/mekf_gm.py`, Phase 5, one additive known input added, section 2.4) | 18: dalpha, domega, dr, dv, c (6), global beta_BC | 6-dof pose (dalpha, dr) with the full 6 x 6 R | target attitude beta_BC, spin omega_BC, and the 6-dof gate that decides "accepted PnP" |
| **CW EKF** (new, `gnc/cw_ekf.py`) | 9: rho_H, v_H, c_r (3, Gauss-Markov position error) | PnP position in H with the 3 x 3 position block of R, rotated | rho_H, v_H for guidance, control, the mode manager and the abort |

The MEKF keeps estimating r and v in C with its constant-velocity model, but those are not used
by GNC; they are what its own innovation and gate need. The CW EKF uses the orbital dynamics the
MEKF does not have, and the thruster inputs. Splitting them drops the attitude-position cross terms
of R from the CW EKF's update; Phase 5 found those cross terms small (`docs/filter_eval.md`, "Cross
terms of R"), and the CW EKF's NEES is the check. The alternative, one 21-state filter with CW
translation, would mean rewriting the frozen filter; it is kept as the fallback if the CW EKF's NEES
shows the cross terms matter.

### 2.2 MEKF (reused, with one additive known input)

`filter/mekf_gm.py` with the frozen Phase 6 settings from `configs/final.yaml`: tau 1.3 s, 0.4 R
correlated and 0.6 R white, q_omega 3e-5 rad²/s³, q_v 1e-8 m²/s³, 99% chi-square gate on the
6-dof NIS (16.81), `filter/guard.py` start-up check (3 agreeing solutions within 10 deg and 0.3 m)
and restart after 20 consecutive rejections. Its measurement is the PnP pose in C exactly as in
Phase 6 (beta_BC, r_C, R), so the Phase 6 results are its baseline.

Known from Phase 5 and carried in: the constant-omega model's spin-rate error was 1.0 deg/s RMS
at 6 to 9 deg/s. Section 7 predicts what that means for GNC-NAV-03 here, and section 2.6 offers
the one change that would fix it.

### 2.3 CW EKF (new)

State x = (rho_H, v_H, c_r), 9 states, all in H. Process model:

    [rho; v]_{k+1} = Phi(dt) [rho; v]_k + Gamma(dt) u_k + w,     c_{r,k+1} = exp(-dt / tau_r) c_{r,k} + w_c

with Phi and Gamma the exact CW matrices of `gnc/cw.py` (reused), u_k the known thruster
acceleration in H (section 2.4), w a velocity random walk of density q_v per axis (covers thruster
magnitude and direction errors and the min on-time dither), and c_r the time-correlated part of
the PnP position error with the Phase 5 structure: stationary covariance f R_rr, tau_r = 1.3 s,
white remainder (1 - f) R_rr, f = 0.4 to start, retuned on the tuning seeds.

Measurement: the PnP position r_C converted to H with the chaser's attitude,

    z = -[HN][NA][AC] r_C = rho_H + c_r + v_r,     R_H = [HC] R_rr [HC]^T,

H = [I 0 I], innovation covariance S = H P H^T + (1 - f) R_H, 99% chi-square gate on 3 dof
(11.34). Initialisation from the first accepted PnP after the guard's start-up check: rho from the
measurement, v from the guard's two-point difference with the Phase 5 initial sigma 1 m/s, c_r = 0
with f R_H. The EKF is linear in the state (CW is linear, H is constant); "EKF" only because the
C-to-H conversion uses the chaser attitude.

### 2.4 How thruster commands and the accelerometer enter

- **Nominal, every control step:** u_k = [HN][NA] F_A,achieved / m from the allocator's achieved
  wrench of the previous step (the command the thrusters were given, not the truth). Thruster
  errors (7d) and the min on-time dither (section 5) make the true force differ from this; q_v
  carries that.
- **During an abort burn:** the measured specific force from the accelerometer replaces the
  command: u_k = [HN][NA] f_meas, which removes the thruster errors from the propagation as it does
  from the burn itself (7a note, section 9.1). The accelerometer's own errors (bias 1e-4 m/s² and so
  on) are small against q_v over a 10 s burn.
- **The MEKF gets the chaser's thruster acceleration as a known input (rev 2).** Review finding:
  the frozen constant-velocity model for r_C cannot follow the abort burn. At a_abort = 0.01 m/s²
  the position innovation reaches 0.5 m after 10 s against a boresight sigma of 0.22 m at 13 m, so
  the 6-dof gate would reject every frame of the burn and force a restart; during the approach the
  MPC's 1e-4 m/s² gives a lag of a / omega_0² ≈ 0.06 m (filter bandwidth omega_0 ≈ 0.04 rad/s at
  q_v = 1e-8), harmless but needless. So `mekf.propagate` and `mekf_gm.propagate` take an optional
  acceleration of r_C, a_C = -[CA] F_A,achieved / m, added to r and v in the state propagation
  only (the covariance and every default are unchanged, so the Phase 5 and 6 results and tests
  stand: the argument defaults to zero). The rotating-frame terms (omega_C x v, about 1e-5 m/s²)
  and the CW terms (3 n² x, 2 n v, up to 1e-4 m/s² at 13 m) stay in q_v, as in Phase 6. The MEKF's
  omega gets no input: the chaser's rotation is 0.06 deg/s at most during the approach, which the
  frozen q_omega already covers (7a note, section 4). The spin rate reported against GNC-NAV-03 is
  omega_BN = omega_BC + [BC] omega_CN with omega_CN from the chaser's known attitude rate, so the
  chaser's rotation does not count as spin error.

### 2.5 Frames and the chaser's own attitude

The PnP pose is in C; GNC works in H. The conversion needs [AN] (chaser attitude) and [HN] (time).

**Before the filters start (rev 2):** the guard needs three agreeing frames, and the acquisition
gate and the pointing controller need rho_H from the first control step. Until the CW EKF is
initialised, navigation outputs the latest raw PnP position converted to H with v_H = 0 and, before
any PnP solution, the scenario's planned start point (the mission plan knows it to the dispersion
bound of 5 m); `valid` is false and `covariance` is None in both cases, so the mode manager's
vision-loss counter runs but only acts in APPROACH and HOLD. The same fallback holds while the
guard searches after a restart, with the filter's last propagated estimate instead of the plan.
**The chaser's own attitude is assumed known, not estimated:** 7b takes [AN] and omega_AN from the
truth, as 7a did for everything. **Known limit: no star tracker or gyro model for the chaser.** It
affects, in order of size:

- GNC-NAV-01 lateral and GNC-CTL-01: an attitude knowledge error of e radians puts the PnP
  position e x range off laterally in H (0.1 deg at 13 m is 2.3 cm, 0.3% of range, the same size
  as the PnP lateral error) and points the camera e off the estimated target direction.
- GNC-NAV-06 lateral axes: a slowly varying attitude error turns into a lateral velocity error
  of (rate of e) x range; 0.01 deg/s at 13 m is 2.3 mm/s, half the budget.
- GNC-FDIR-02: the abort's delta-v command is rotated from H to A with [AN], so an attitude error
  tilts the burn by that angle; the 7a envelope already carries a 5 deg direction error, which
  covers it.
- GNC-NAV-03: omega_BN = omega_BC + [BC] omega_CN uses the chaser's rate; a gyro bias passes
  straight into the reported spin rate.

A stated chaser attitude error (a gyro-propagated star-tracker model) goes on the 7d list; the
7b numbers are upper bounds on what that model can give.

### 2.6 Spin rate: the one change on offer to the frozen MEKF

The constant-omega model has to absorb Euler's equations as process noise. At 2 deg/s with
CloudSat's inertia ratios (775 : 610 : 544 kg m² about the B origin, `blender/sequence.py`) the rate
components change at up to 1.2e-4 rad/s², which puts a floor of about 4e-7 rad²/s³ on q_omega and
hence a floor of about 0.14 deg/s on the steady-state rate error with the calibrated attitude
noise (section 7). If 7b measures GNC-NAV-03 failing, the proposed change is a variant of
`mekf.propagate` that integrates omega with Euler's equations and the assumed inertia (one RK4
step, `pose/dynamics.rk4_attitude_step`, which the truth already uses), with q_omega then covering
only the inertia error. This touches the frozen filter, so it is a review decision; the note asks
for it in section 9 only if the measurement says so.

### 2.7 Outputs and interfaces

`NavEstimate` keeps its fields. `covariance` becomes the 12 x 12 block (dalpha, domega, drho_H,
dv_H) assembled from the two filters (the 7a note said 24 x 24 or None; 12 x 12 is what the
consumers need). `valid` is "the MEKF accepted this frame's PnP", which feeds the vision-loss
counter. `nis` is the MEKF's 6-dof NIS; the CW EKF's 3-dof NIS is logged beside it. The mode
manager's hold box, the abort's v_est and the MPC's xi_0 all read rho_H and v_H from the CW EKF.

What is reused and what is new:

| Reused unchanged | New |
|---|---|
| `filter/mekf.py`, `filter/mekf_gm.py`, `filter/guard.py` (StartupCheck, RejectionCounter) | `gnc/cw_ekf.py` (9 states, gate, init) |
| `pose/pnp_ransac.pose_covariance`, `unit_covariance` (R from the projected geometry) | `gnc/measurement_model.py` (section 3) |
| `pose/camera.py` (projection, in-frame test for keypoint visibility) | `gnc/pulses.py` (section 5) |
| `gnc/cw.py` Phi, Gamma | `gnc/navigation.py` rewritten: both filters, guard, frame conversion |
| `filter/run_filter.py` constants (tau, fraction, q) read, not copied | `gnc/consistency.py` (NEES, NIS ensembles and plots) |
| `gnc/monte_carlo.py` driver | `configs/gnc/nav.yaml`, `errors.yaml`, scenario files for 7b |

## 3. Measurement-error model

7b does not render. `gnc/measurement_model.py` produces, per frame, what `pose/make_measurements.py`
would produce from an image: beta_BC, r_C, R, and a valid flag. Each component below is marked
**measured** (from the Phase 4 val set, 973 solved images, 10 to 40 m, `docs/pnp_eval.md` and the
analysis run for this note) or **assumed**.

### 3.1 What the data say

Per-axis position error in C as a fraction of range, val, normal lighting, gross frames excluded
(E_q > 10 deg or |E_t| > 5% of range):

| Range bin | Boresight z, RMS | Lateral x, RMS | Lateral y, RMS | z bias | Attitude RMS |
|---|---|---|---|---|---|
| 10-15 m | 1.85% | 0.37% | 0.32% | +0.43% | 3.57 deg |
| 15-20 m | 1.53% | 0.26% | 0.17% | +0.25% | 2.84 deg |
| 20-25 m | 1.56% | 0.31% | 0.22% | +0.16% | 2.85 deg |
| 25-30 m | 1.34% | 0.27% | 0.20% | +0.23% | 2.96 deg |
| 30-35 m | 2.12% | 0.46% | 0.35% | +0.52% | 3.38 deg |
| 35-40 m | 1.78% | 0.39% | 0.31% | +0.22% | 3.58 deg |
| **All normal** | **1.72%** | **0.35%** | **0.27%** | **+0.30%** | **3.21 deg** |
| Back-lit (93 frames, gross included) | 12.1% (2.0% clipped) | 3.85% | 1.96% | +1.96% | 6.25 deg |

Findings: the boresight error is 5 to 6 times the lateral error, as monocular PnP predicts; the
fractions are flat with range within the bin noise, so the error in metres grows with range; there
is a +0.30% range bias (PnP range reads long), consistent across bins; back-lit frames are 7.5%
gross against 1.4% normal, and their lateral error is ten times worse even outside the gross set.
The two Phase 6 sequences at 20 m agree: boresight 1.23% and 0.88% RMS, lateral 0.10 to 0.12%,
attitude 2.25 and 2.95 deg RMS.

Time structure, from the Phase 5 and 6 sequences (**measured**): lag-1 autocorrelation 0.93, 1/e
at 1.3 to 1.5 s, correlated variance 0.36 to 0.40 of R; at lags of 10 to 30 s the autocorrelation
is within +/- 0.3 on 600 frames, which is one tumble period at 6 deg/s, too short to resolve a
periodic component.

Orientation dependence (**measured, coarsely**): binning the val errors by the viewing direction in
B into 26 bins of about 40 deg (33 images each), the between-bin variance is 3% of the boresight
variance, 2% of the attitude variance and 0% of the lateral variance. This is the part of the
error that repeats with the tumble; at this resolution it is small, but 40 deg bins cannot see
structure from single keypoint occlusions, so the sequence value is unknown.

### 3.2 The model

For a frame at truth (beta_BC, r_C), lighting flag L, and spin phase through the true [BC]:

1. **R from the geometry (measured):** project the 11 keypoints with the truth, drop the ones out
   of frame, and form R = sigma_px² (JᵀJ)⁻¹ with sigma_px = 0.0166 x bbox diagonal and the block
   scales 1.087 and 0.804, exactly as `pose/pnp_ransac.pose_covariance` does for a real solution.
   This gives the boresight-to-lateral ratio and the range dependence for free; the check in
   `tests/test_measurement_model.py` is that the generated per-axis fractions at 13 and 30 m land
   within 30% of the table above. Phase 4's NEES by range (5.6 at 10-15 m to 8.9 at 35-40 m
   against 6) bounds how far that can be off.
2. **Time-correlated and white parts (measured):** e = c + w with c first-order Gauss-Markov,
   tau 1.3 s, covariance 0.4 R, and w white with 0.6 R, both drawn with the full 6 x 6 R so the
   cross terms stay, as `filter/stress_filter.synthetic_measurements` already does.
3. **Orientation field (assumed size, measured form):** a smooth function of the viewing direction
   d_B = [BC] r_C / |r_C| on the sphere, e_o(d_B) = sum over real spherical harmonics of degree
   <= 2 with coefficients drawn once per seed and scaled so that e_o holds a fraction f_o of the
   variance of each component. In a tumble this repeats with the spin, so at 2 deg/s it has the
   180 s period and its harmonics; at 0 deg/s it is a constant bias. f_o = 0.20 for the main runs
   (six times the coarse measurement, to be conservative), with a sweep over {0, 0.03, 0.20, 0.50}
   for GNC-NAV-06. The harmonic form is the assumption; a real occlusion step would be sharper.
   **Variance partition (rev 2):** the calibrated R was fitted on val images, so it already holds
   the orientation-dependent part. The total stays R: the field takes f_o R, and the Gauss-Markov
   and white parts share the remaining (1 - f_o) R in the measured 0.4 : 0.6 ratio. Only the
   spectrum moves, from white to 180 s; the filter's assumed R stays honest in total.
4. **Range bias (measured):** +0.30% of range on the boresight, constant. The filters cannot see
   it; it counts against GNC-NAV-01. 7c measures it on rendered sequences.
5. **Lighting (measured):** each seed is back-lit with probability 0.10 (the dataset's rate), and
   stays so for the run (the Sun direction in H moves 0.06 deg/s, so a back-lit geometry lasts
   longer than a run). Back-lit frames are *drawn* from R inflated by the measured NEES ratio,
   attitude block x 2.8 and position block x 2.1, with the back-lit gross rate, but the filter
   *receives* the nominal R, as the real pipeline would: it does not know the lighting (rev 2).
   The back-lit NEES is therefore expected high; that is the measurement. Reported separately.
6. **Failures and gross frames (measured):** no solution with probability 0.025 (normal) or 0.041
   (back-lit), independent per frame, as the adaptive-min-6 setting on val; gross frames by the
   outlier model of section 4. The generator reports the true R the real pipeline would attach to
   a gross frame, which is why the gate exists.

Keypoint visibility uses the truth projection; the 2 px frame margin of the dataset sampler is
applied, and a frame with fewer than 6 keypoints inside the image is a failure (at 13 m all 11 are
in frame by GNC-GUI-04, so this matters only in the dispersed starts and aborts).

## 4. Outlier model

Sizes and kinds from Phase 5 (`filter/stress_filter.py`), rates from Phase 4, durations chosen to
straddle the 15-frame vision-loss trigger and the 20-frame restart:

| Case | Size | Duration | Rate | Reported as |
|---|---|---|---|---|
| Random gross frame | half: 180 deg flip about a random axis; half: 30 deg plus 5% of range | 1 frame, independent | 1.4% of frames normal, 7.5% back-lit (measured) | GNC-NAV-05 rejection rate |
| Burst, independent errors | as above, redrawn each frame | 5 and 15 frames (0.5, 1.5 s) | one burst per 300 s, start uniform (assumed) | GNC-NAV-05, FDIR-01 false-abort rate |
| Same-bias fault, short | one fixed wrong pose (30 deg, 5% of range) | 5 and 10 frames (< 1.5 s) | one per 300 s (assumed) | GNC-NAV-05 |
| **Same-bias fault, long** | one fixed wrong pose | 20 and 30 frames (2, 3 s) | one per run, 60 s into HOLD, in its own scenario files (rev 2: not in the held-out set, which it would abort) | **separate case**: the Phase 5 known limit |

The long same-bias case interacts with the 7a FDIR: 15 consecutive rejections declare vision loss
and command ABORT before the MEKF's restart at 20 would adopt the fault. So the fault no longer
gets adopted; it causes an abort instead. Both outcomes are reported: the abort rate on this case
(expected 100%), the state error during the 1.5 s, and whether the abort burn, which uses v_est
from before the fault was flagged (7a note, section 9.1, known limit 1), is inside the envelope.
A fault shorter than 15 frames is rejected frame by frame and never seen by the mode manager.

GNC-NAV-05 counts a rejection as "the MEKF gate rejected the frame"; a frame rejected by the CW
EKF's gate but accepted by the MEKF is logged as a partial rejection. The rate is over all injected
gross frames of all kinds except the long same-bias case.

## 5. Thruster minimum on-time

**t_min = 20 ms (assumed; cold-gas class, 20 mN s minimum impulse bit at 1 N).** `gnc/pulses.py`
puts a pulse accumulator behind the allocator: each 10 Hz step adds the commanded on-time to the
thruster's accumulator; when it reaches t_min the thruster fires for the accumulated time (capped
at the 0.1 s step) and the accumulator empties. The mean force is preserved to one pulse; the
timing is dithered. The accelerometer sees the pulses; the CW EKF's q_v covers the dither.

Expected effects, to be measured in 7b against 7a:

- **Translation:** the MPC's accelerations of 1e-4 m/s² (15 mN, 1.5 mN s per step) become one
  20 mN s pulse every 1.3 s. Harmless at the CW time scale; it raises the hold speed jitter to
  about 0.1 mm/s.
- **Pointing:** the smallest torque impulse is 20 mN s x 0.5 m = 10 mN m s, a rate quantum of
  3.3e-4 rad/s (0.019 deg/s) on 30.5 kg m². With the PD gains this gives a limit cycle of roughly
  the rate quantum over 2 omega_n, about 0.1 deg, well inside the 2 deg of GNC-CTL-01.
  **Attitude control stays thruster-only in 7b** (review decision). After the minimum on-time
  results, the pointing error in APPROACH and HOLD is reported against the 2 deg requirement with
  its margin: if it passes with margin, "thruster-only attitude control" is recorded as a design
  choice in the results page and the 7a note's section 6; if it fails, 7b stops at that point and
  proposes reaction wheels as an option for review rather than adding them.
- **Delta-v for attitude:** each pulse costs 20 mN s / 150 kg = 0.13 mm/s. A limit cycle at about
  omega_n / 2 pi with two pulses per axis per cycle over 1800 s is about 180 pulses, 0.024 m/s, on
  top of 7a's 0.042 m/s; the estimate for the firm GNC-GUI-03 attitude line is therefore
  0.05 to 0.10 m/s, measured in 7b and set with a 1.5x margin on the held-out set.
- **Abort burn:** the partial-throttle last step has a 0.13 mm/s resolution, below eps_term =
  1 mm/s, so the termination rule is unchanged.
- **Accelerometer calibration:** between pulses the thrusters are off for about a second, never
  the 10 s the calibration needs. 7b adds one scheduled quiet window in HOLD (rev 2: it starts
  `quiet_window.after_hold_entry_s` = 60 s after HOLD entry and lasts `quiet_window.duration_s` =
  10 s; every thruster command is zeroed and the pulse accumulators keep accumulating) and reports
  the drift it costs (expected under 1 mm: 10 s at 2 cm/s is 0.2 m worst case by the hold box, a
  few mm at the steady hold speed) and whether `burn_calibrated` becomes true for a HOLD abort
  triggered after the window.
- **Pulse timing inside a step (rev 2):** a pulse is applied as its mean force over the 0.1 s
  control step (impulse exact, timing quantised to the step). The attitude loop (omega_n 0.1 rad/s)
  and CW dynamics are three orders of magnitude slower, and the accelerometer integrates delta-v,
  so nothing downstream sees the difference; the sub-step profile is a 7d item if ever.

## 6. Verification plan

### 6.1 Seeds

| Set | Seeds | Use |
|---|---|---|
| Tuning | 1000 to 1019 (20 per scenario) | retune f, tau_r, q_v of the CW EKF; nothing of the frozen MEKF; the orientation field, lighting and outliers are drawn too |
| Held-out | 2000 to 2049 (50 per scenario) | every number reported, every requirement row; never run before the tuning is committed |
| Back-lit, forced | 3000 to 3019 (20) | the back-lit rows, since 10% of 50 is too few |

Scenarios: `scenario_7b_spin0.yaml` and `scenario_7b_spin2.yaml` (0 and 2 deg/s), each with the
7a dispersion (position, velocity, 5 deg attitude error, tumble direction, accelerometer) plus the
measurement draws. Abort scenarios as in 7a. The tuning commit is tagged before the held-out run;
the held-out run's provenance records that commit.

### 6.2 NEES and NIS

For each filter, the per-run time series of NEES (12-state block for the MEKF, 6 for the CW EKF)
and NIS (6 and 3) over the N = 50 held-out runs of each scenario. At each time step the ensemble
average is compared with the 95% two-sided bounds chi²(N n) / N; the plot over time, one per
filter and scenario, is the deliverable for GNC-NAV-04, with the fraction of time steps inside the
bounds. Phase 6's reading of the Gauss-Markov NIS carries over: the white part was larger than the
real white noise and NIS sat below its band; section 7 says what to expect.

### 6.3 Requirements and tests

| ID | Requirement | Test | Measured on |
|---|---|---|---|
| GNC-NAV-01 | position error at hold <= 2% of range (1 sigma), boresight and lateral separately | RMS of the truth error of rho_H in HOLD steady state, per axis in C, over the held-out runs | both scenarios, normal and back-lit |
| GNC-NAV-02 | attitude error <= 3 deg (1 sigma) | RMS angle between estimated and true [BC] | both |
| GNC-NAV-03 | spin-rate error <= 0.1 deg/s (1 sigma), at 0 and 2 deg/s | RMS of omega_BN error | both; expected to fail at 2 deg/s, section 7 |
| GNC-NAV-04 | NEES and NIS ensemble averages within the 95% bounds | section 6.2, fraction of time steps inside | both |
| GNC-NAV-05 | >= 99% of injected outliers rejected | section 4 rates | both; long same-bias separately |
| GNC-NAV-06 | velocity knowledge <= 5 mm/s per axis (99.7%) at an abort trigger | 99.7th percentile of the per-axis v_H error over all HOLD and APPROACH samples of the held-out runs, and at the trigger of the abort runs; sweep f_o in {0, 0.03, 0.20, 0.50}; if the main case fails, run the 7a fallback design (`gnc/abort_envelope.fallback_design` at the measured bound) and report both | both; the pass criterion is the main case at f_o = 0.20 |
| GNC-GUI-01 | zero violations | as 7a, truth | both |
| GNC-GUI-02 | hold error <= 0.5 m and 2 cm/s from 120 s after entry | as 7a, truth, compared with 7a | both |
| GNC-GUI-03 | delta-v lines; the attitude line made firm | as 7a; the attitude line set to 1.5x the held-out maximum | both |
| GNC-CTL-01 | pointing <= 2 deg in APPROACH and HOLD | truth, as 7a | both |
| GNC-FDIR-01 | abort <= 2 s after vision loss; false-abort rate | injected 15-frame failure runs: time to burn start; false aborts over the held-out runs with the outlier model | both |
| GNC-FDIR-02 | abort envelope with navigation in the loop | the abort runs: true post-burn velocity against v_post within eps_v + e_acc; the 7a closed-form check re-run with the measured eps_v | both |
| GNC-PERF-01 | perception + filter <= 100 ms (filter part) | the two filters' latency per frame, PC | - |
| GNC-SW-02 | fixed-seed regression | one tuning seed's summary stored | - |

Each row is a test in `tests/test_7b_requirements.py` reading the held-out summaries, plus the
unit tests: CW EKF exact on a noise-free CW trajectory with inputs; its covariance matches a Monte
Carlo of 1000 noisy trajectories; the generator reproduces R, the lag-1 correlation 0.93 and the
0.4 correlated fraction, the orientation field's variance fraction, the gross and failure rates;
the pulse accumulator conserves impulse to one pulse and never fires below t_min; the NEES code
gives the expected band on a linear Gaussian toy problem; the vision-loss counter reaches ABORT at
exactly frame 15 on the injected case.

### 6.4 Comparison with 7a

One table: steady-state hold error and speed, pointing in APPROACH and HOLD, delta-v trans, att,
total, worst MPC slack, APPROACH entry time, HOLD entry time, each as 7a nominal against the 7b
held-out median and worst, at both spins and under back-lit.

## 7. What I expect to fail, and why

1. **GNC-NAV-03 at 2 deg/s.** The constant-omega model: with the calibrated attitude noise
   (2.3 deg per frame, correlated 1.3 s, so about 0.004 rad² s of measurement density) and
   q_omega = 3e-5, the position-velocity steady state gives sigma_omega ≈ 0.7 deg/s; Phase 6
   measured 1.0 deg/s at 6 deg/s. Lowering q_omega to the Euler-equation floor of 4e-7 at 2 deg/s
   gives 0.14 deg/s. The 0.1 deg/s is therefore not reachable without the Euler-propagation
   variant of section 2.6, and only plausibly with it. At 0 deg/s the same q floor applies unless q
   is tuned per scenario, which is not allowed; expect about 0.14 deg/s there too.
2. **GNC-NAV-04, the NIS half.** As in Phase 6: the white 0.6 R is larger than the real white
   noise, so the MEKF's NIS sits below the band while NEES is fine. Retuning f on the tuning seeds
   may fix it for the synthetic errors, which have exactly the assumed structure; that would say
   nothing about 7c.
3. **GNC-NAV-06 at f_o = 0.20.** A 180 s oscillation of amplitude A in the boresight (mostly y_H in
   the hold geometry) has a velocity signature 2 pi A / 180 s: for A = 0.1 m that is 3.5 mm/s
   before the filter. The CW EKF's bandwidth with q_v = 1e-8 is about 0.017 rad/s (period 370 s),
   so the 0.035 rad/s oscillation is attenuated to roughly a quarter: about 1 mm/s expected, which
   passes, but the margin is one assumption (f_o) and one tuning value (q_v) wide, and the lateral
   axes get a share through the orientation field's attitude term. This is the test that decides
   whether the fallback abort design is used.
4. **GNC-GUI-02 steady state against 7a.** 7a's 1.2 mm becomes the position estimation error, about
   0.1 to 0.2 m on the boresight (the MPC holds the estimate at the hold point, so the truth error
   is the estimate's error): a pass with 2.5x margin instead of 400x.
5. **GNC-GUI-03 translational.** The MPC acts on a velocity estimate with mm/s noise; thrust spent
   chasing it is expected to add 0.05 to 0.2 m/s to the 0.376 m/s of 7a. Pass with less margin.
6. **The NEES of the CW EKF against the range bias.** A +0.30% bias at 13 m is 4 cm the filter
   believes is noise; its boresight NEES will run high by about (0.04 / sigma)² with sigma the
   filtered boresight error. **Rev 2, review finding:** a bias state is not observable here. The
   camera is the only relative sensor, so a constant fraction of range on the boresight is
   indistinguishable from the range itself; a bias state would have zero information and its
   covariance would never shrink. The honest options are (a) inflate the boresight element of R_H
   by the bias² so the covariance carries it (`errors.yaml: range_bias.inflate_r: true`), or
   (b) correct the measurement by the calibrated +0.30%, which in this simulation reproduces the
   injected value and therefore proves nothing. 7b does (a), reports the bias as a systematic
   error inside GNC-NAV-01, and leaves the calibration question to 7c, where the rendered
   sequences say whether the bias is stable enough to subtract.

Requirements of 7a that should not move: GNC-GUI-01 (the lateral estimation error is 0.3% of range
against a 17% corridor), GNC-CTL-01 (the pointing error adds the lateral nav error over range,
about 0.2 deg), GNC-FDIR-01 for the keep-out and scripted triggers.

## 8. Configuration and code plan

```
configs/gnc/nav.yaml        MEKF constants (read from configs/final.yaml, not copied), CW EKF q_v, f, tau_r,
                            gates, guard, initial sigmas, quiet-window schedule
configs/gnc/errors.yaml     every constant of sections 3 and 4, each with a "source: measured|assumed" key
                            and the number it was measured from
configs/gnc/vehicle.yaml    + thrusters.t_min_s
configs/gnc/scenario_7b_spin0.yaml, scenario_7b_spin2.yaml, abort variants, seed sets
```

Order of work, each step a commit with the full suite run before it, and `docs/gnc_7b_progress.md`
kept current (done, in progress, next) so that an interrupted session resumes from it after
checking that the last commit matches: errors.yaml and the measurement generator; the CW EKF; navigation.py with both filters and the guard; pulses.py and the
vehicle config; consistency.py; the Monte Carlo driver's seed sets and per-run error series;
tuning on the tuning set (committed and tagged); the held-out runs; the results page
`docs/gnc_7b_results.md` with the NEES and NIS plots, the per-axis accuracy tables, the outlier and
false-abort rates, the 7a comparison table, and the fallback abort result if needed. Architecture
diagram updated for the two filters and the pulse accumulator.

## 9. Decisions requested (revision 1)

1. Two filters sharing the measurement (section 2.1), with the 21-state merge as the fallback.
2. The chaser's attitude known from the truth in 7b (section 2.5), with a stated error added in 7d.
3. f_o = 0.20 as the main orientation-field fraction and the sweep {0, 0.03, 0.20, 0.50}.
4. t_min = 20 ms, and thruster-only attitude control with the pass-or-stop rule of section 5.
5. The outlier rates and durations of section 4, including one long same-bias fault per run in HOLD.
6. Seed sets of section 6.1: 20 tuning, 50 held-out per scenario, 20 forced back-lit.
7. The Euler-propagation variant of the MEKF (section 2.6): decide now whether it may be built
   if GNC-NAV-03 fails as predicted, or whether the requirement is to be relaxed instead.
8. The range bias handled with a bias state or inflated R if the NEES shows it (section 7, item 6).

## 10. Review of revision 1 and the decisions (revision 2)

Reviewed against the code of the 7a baseline (68dd884), `filter/mekf.py`, `filter/mekf_gm.py`,
`filter/guard.py`, `docs/filter_eval.md` and `configs/final.yaml`.

| # | Decision | Reason |
|---|---|---|
| 1 | **Approved**: two filters, 21-state merge as fallback | Phase 5 measured the cross terms: attitude 3.29 vs 3.14 deg, position 0.129 vs 0.131 m with and without them (`docs/filter_eval.md`, "Cross terms of R"). The CW EKF's NEES decides. |
| 2 | **Approved**: chaser attitude known from the truth | With the known limit and the affected results of section 2.5 carried onto the results page. |
| 3 | **Approved** with a correction: f_o = 0.20 main, sweep {0, 0.03, 0.20, 0.50} | The field takes its share out of R, not on top of it (section 3.2, item 3), or the total error would exceed the calibrated R by f_o. |
| 4 | **Approved**: t_min = 20 ms, thruster-only, pass-or-stop rule | The rule stands as the owner set it: if pointing fails 2 deg with margin, 7b records the failure, proposes reaction wheels and does not add them. |
| 5 | **Approved** with a change: the long same-bias fault runs in its own scenario files | Injected into every held-out run it would abort every run 60 s into HOLD and destroy the HOLD statistics the other rows need. Short faults and bursts stay in the held-out runs. |
| 6 | **Approved**: 20 tuning, 50 held-out per scenario, 20 forced back-lit | Sized by the run time measured on the 7a baseline, section 6.1. |
| 7 | **Approved, conditionally**: the Euler-propagation variant may be built if GNC-NAV-03 fails as predicted | Built as an opt-in (`nav.yaml: mekf.propagation: constant_omega \| euler`), the frozen variant stays the default so Phase 6 reproduces; both are reported side by side; the requirement is not relaxed. If both fail, the row fails and says why. |
| 8 | **Changed**: no bias state; inflate the boresight R by the bias² instead | A bias state is unobservable with a single camera (section 7, item 6). |

Review findings beyond the eight questions, all folded into the sections above:

- **The MEKF cannot follow the abort burn without an input** (section 2.4): the constant-velocity
  model with the frozen q_v would reject every frame of a 0.01 m/s² burn. Fixed with an optional
  known acceleration on r_C, zero by default, so the frozen filter and its tests are unchanged.
- **What navigation outputs before the guard passes** was unspecified (section 2.5): the planned
  start point, then the raw PnP position, `valid` false.
- **Which R the filter sees on back-lit frames** was ambiguous (section 3.2, item 5): the nominal
  one, as the pipeline would hand over.
- **The quiet window** was specified as "10 s at HOLD entry plus 60 s" (section 5): now 10 s
  starting 60 s after entry, with the accumulators' behaviour stated.
- **Pulse timing** inside the control step (section 5): mean force over the step, impulse exact.
- **Compute budget**: the seed sets of section 6.1 are run with the 7a run time as the unit; if a
  7b run costs more than three times a 7a run, the held-out set is kept at 50 and the sweep over
  f_o is run on 20 seeds per value instead of 50, stated on the results page.

What the implementation must still stop for: the thruster-only pointing result (decision 4) if it
fails; nothing else before the end-of-7b review.

### 10.1 Changes found during implementation (rev 2.1)

- **Range bias: consider state, not R inflation (decision 8 revised).** Inflating the boresight R
  by the bias² does not carry a constant bias: the filter averages many frames and shrinks it as
  if it were white. Measured on two 300 s runs at the hold, the along-track error was 1.8 and 1.5
  times its sigma with the inflation. The CW EKF now carries the range-bias fraction k as a
  Schmidt consider state (10th state, never updated, prior sigma 0.30% of range,
  `nav.yaml: cw_ekf.consider_range_bias_sigma`); the same runs give 1.27 and 1.09.
  `tests/test_cw_ekf.py` checks NEES = 6 over 300 runs with the consider state and a failure
  without. `errors.yaml: range_bias.inflate_r` stays as an option, off.
- **The 15-frame burst is a fault scenario, not a held-out draw.** Fifteen consecutive rejected
  frames is vision loss by the 7a rule, so the burst aborts by design (`tests/test_navigation.py`:
  abort on the 15th rejected frame, 1.4 s after the first). One burst per 300 s with half of them
  15 frames would abort about half the held-out runs. Held-out bursts are 5 and 10 frames; the
  15-frame burst runs in its own scenario with the long same-bias fault, where the abort is the
  expected outcome and its timing is the FDIR-01 measurement. A false abort is then any abort in
  a held-out run.
- **Rotating-frame terms in the MEKF's known input.** The acquisition manoeuvre rotates the camera
  at up to 1 deg/s, which slides the target across the image at 0.2 to 0.3 m/s at 13 to 20 m. The
  known acceleration of r_C therefore includes -omega_dot x r - 2 omega x v - omega x (omega x r)
  with the chaser's known rate and the achieved torque (`gnc/navigation.py`), checked against a
  numerical second derivative.
- **The orientation field is the main source of CW EKF inconsistency** (NEES 13 and 20 on two seeds
  with f_o = 0.20, 3.9 and 3.0 without the field, 2.3 and 2.9 also without bias and outliers). The
  tuning step (section 6.1) sets the CW EKF's correlated fraction, tau and q_v on the tuning seeds by
  replaying the logged CW EKF inputs offline (`gnc/tune_7b.py`), since the CW EKF's feedback on the
  measurement stream is second order; the held-out runs then use the tuned values in the closed loop.
- **Decision 7 taken: the Euler-propagation variant is built, as a shadow.** On the tuning seeds
  the frozen MEKF's spin-rate error is 0.39 to 0.75 deg/s RMS at the hold (GNC-NAV-03 asks for 0.1),
  which is the predicted failure, so the condition of decision 7 is met. The variant
  (`filter/mekf_gm.propagate_euler`) integrates omega_BN = omega_BC + [BC] omega_CN with one RK4
  step of the torque-free Euler equations and uses their Jacobian in the covariance; it is off
  unless asked for, so the frozen filter and its tests are unchanged. In 7b it runs as a shadow
  beside the frozen MEKF on the same frames with its own gate (`nav.yaml: mekf.euler.shadow`); the
  frozen filter keeps every operational decision, which is possible because nothing in guidance or
  control reads the target's attitude or spin in 7b. Its constants were fixed before any run: model
  inertia = scenario inertia x (1.08, 0.93, 1.05) on the diagonal (an assumed CAD error, so the
  model is not the truth) and q_omega = 2e-8 rad²/s³ (8% of the Euler-term size 1.2e-4 rad/s² at
  2 deg/s, as a random walk over about 90 s). Both variants are reported side by side on the
  held-out set.
- **What the results page reports for GNC-NAV-06.** The note's criterion pools every APPROACH and
  HOLD sample. On tuning seed 1000 the along-track error is 41 mm/s (99.7%) in the first 100 s at
  100 m and under 2.3 mm/s from 300 s on, so the pooled figure is set by the start of the approach.
  The page reports the pooled figure against the requirement as written, the same by range band,
  and the value at the scripted abort triggers; the fallback design is run at the pooled bound if
  it fails.

### 10.2 After the held-out campaign (rev 2.2)

The held-out campaign ran at the tag `phase7b-tuning` and is reported as measured in
`docs/gnc_7b_results.md`. It found three defects and one wrong reading of this note, handled as
follows; the fixes are tagged `phase7b-fixes` and were checked on fresh seeds (4000-4049,
4100-4119), never on the held-out seeds.

- **Guidance on an infeasible QP (fixed).** The hard speed bound v_lim = 0.15 m/s made the QP
  primal infeasible when a back-lit velocity estimate exceeded it by more than u_max dt, and
  `guidance.plan` used the iterate. The speed bound is now soft with the step's L1 slack (as the
  corridor and keep-out), only a solved QP is used, a failure is retried cold and otherwise the
  previous plan's next input is held. This changes the 7a guidance; the 7a regression reproduces.
- **Quiet window margin (fixed).** 10.5 s instead of 10 s (the 10 s calibration needs one step of
  margin for the mode manager's bookkeeping).
- **Back-lit gate rejections cause false aborts (not fixed, decision for review).** Section 3.2
  item 5 decided that the filter sees the nominal R on back-lit frames; with that, the MEKF gate
  rejects 22% of clean back-lit frames and 15-frame runs of them trigger vision loss. The option
  `errors.yaml: lighting.report_inflated_r` hands the filter the back-lit R and is demonstrated on
  fresh seeds; it stays off until the review decides.
- **GNC-NAV-06 (section 7 item 3 was wrong about the cause).** Section 7 predicted the risk from the
  orientation field; the measured failure is the CW EKF's convergence in its first 200 s after the
  start at 100 m. The field sets the value inside 60 m. Proposed for review: a navigation
  convergence gate in INIT.

Confirmation on fresh seeds (160 runs, `docs/gnc_7b_results.md`): no QP failure with the soft
speed bound, 19 of 19 HOLD aborts calibrated with the 10.5 s window, and the lighting-aware R
option takes the forced back-lit set from 12 to 20 of 20 runs reaching HOLD. The end-of-7b review
decides decisions 1 to 5 of the results page.
