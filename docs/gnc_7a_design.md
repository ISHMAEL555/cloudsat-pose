# Phase 7a design note: ideal closed loop

**Status: revision 3, for review. No code exists yet.** This note fixes the assumptions, equations
and interfaces of the closed-loop simulation before any code is written. 7a closes the loop with
perfect measurements: the navigation block returns the truth. 7b replaces it with the MEKF and a CW
EKF, 7c with the vision pipeline, 7d adds FDIR, the Monte Carlo campaign and the C++ filter.

Revision 3 moves the hold to 13 m and redesigns the abort as a commanded post-burn velocity with a
finite closed-loop burn, sized against a velocity-knowledge bound that becomes a navigation
requirement (section 9.1). Section 15 lists what is still open.

## 1. Scope of 7a

In: truth dynamics (CW translation, Euler's equations for both bodies), 12-thruster RCS, MPC guidance
with corridor and keep-out constraints, attitude pointing control, bounded least-squares allocation,
a mode manager with APPROACH, HOLD and ABORT, a thin simulation loop, YAML configs, per-run
provenance, unit tests and one end-to-end regression test, a results page with plots.

Out (later sub-phases): measurement noise and outliers (7b), rendering and YOLO (7c), thruster
quantisation, misalignment and stuck-thruster faults, gyro bias, Sun dispersion, Monte Carlo (7d).
The interfaces below already carry the fields those need, so 7b to 7d do not change them.

## 2. Hold range and the field of view

The dataset camera (`blender/render_dataset.py`: 39 mm lens, 36 mm sensor, 640 x 480, focal length
693.3 px) has a half-field of 24.78 deg horizontally and 19.09 deg vertically. The keypoints in
`model/keypoints_B.json` reach 2.52 m along the solar array axis and 2.99 m from the B origin at the
worst corner. The dataset's training range is 10 to 40 m.

**Decision: hold at 13 m.** The requirement GNC-GUI-04 asks that all 11 keypoints stay in frame at
the worst-case combination of target orientation, hold position error (0.5 m in the worst direction,
GNC-GUI-02) and pointing error (2 deg in the worst direction, GNC-CTL-01). Computed exactly over 20 000
random orientations against the vertical half-field (the binding one):

| Hold range | Worst keypoint angle, incl. 0.5 m position error | + 2 deg pointing | Margin to 19.09 deg | Margin in pixels |
|---|---|---|---|---|
| 10 m | 20.43 deg | 22.43 deg | -3.33 deg | -46 px |
| 12 m | 16.92 deg | 18.92 deg | 0.17 deg | 2.3 px |
| **13 m** | **15.58 deg** | **17.58 deg** | **1.51 deg** | **20 px** |
| 14 m | 14.45 deg | 16.45 deg | 2.65 deg | 35 px |

The analytic bound, angle to the centre plus asin(R / distance) with R = 2.99 m, gives the same
numbers to 0.01 deg and is what the test uses. 12 m was considered first: its fully stacked margin of
2.3 px equals the 2 px frame margin the dataset sampler uses, so it would pass on paper with no room
for the detector. At 13 m the margin is 1.51 deg (20 px) with all three worst cases stacked, and the
approach is 100 m to 13 m. The hold range is one number in `scenario.yaml`.

## 3. Assumptions

| Item | Assumption | Source or reason |
|---|---|---|
| Target orbit | Circular, a = 7083 km, n = 1.059e-3 rad/s, period 98.9 min | CloudSat's 705 km orbit |
| Relative translation | Clohessy-Wiltshire, no J2, drag or differential gravity beyond CW | 100 m, under one hour |
| Target attitude | Torque-free rigid body, `pose/dynamics.py`, inertia from `blender/sequence.py` | As in Phases 2 to 6 |
| Target spin | 0 to 2 deg/s, drawn away from principal axes as in `sample_tumble_rate` | Requirement list |
| Chaser | 6-DOF rigid body, 150 kg, 1.0 x 1.0 x 1.2 m box, I = diag(30.5, 30.5, 25.0) kg m² | Placeholder, one config file |
| RCS | 12 thrusters, 1.0 N each, continuous 0 to 1 N in 7a; on-time quantisation in 7d | Placeholder |
| Camera mount | C = A (camera frame equals chaser body frame), fixed [CA] in config | Simplest; one DCM to change |
| Sensors in 7a | Perfect: NavEstimate is the truth with zero covariance | Definition of 7a |
| Approach axis | V-bar from behind: chaser starts at rho_H = (0, -100, 0) m, hold at (0, -13, 0) m | V-bar hold is passively stable, R-bar needs continuous thrust |
| Sun | Ignored in 7a; no pointing or lighting constraints | Lighting enters in 7c, Sun dispersion in 7d |
| Disturbances | None in 7a | Added as process noise in 7b and faults in 7d |

## 4. Frames and notation

Existing frames (CLAUDE.md): C = camera (+z boresight, +x right, +y down), B = CloudSat body. New:

- **N**: inertial.
- **H**: target-centred Hill frame. x radial outward, y along-track, z = x cross y (orbit normal).
  [HN](t) is a rotation about z at rate n.
- **A**: chaser body. In 7a [CA] = I, kept as a config DCM.

rho_H is the chaser's position relative to the target's centre of mass, in H, and v_H its
velocity in H. The existing pose convention is the target seen from the camera, so

    r_C = [CA] [AN] [NH] (-rho_H),        [BC] = [BN] [NA] [AC].

Attitudes are Euler parameters beta (scalar first), DCMs written [XY] with v_X = [XY] v_Y, as in
`pose/attitude.py`. The truth carries beta_BN, omega_BN (in B), beta_AN, omega_AN (in A). The
relative quantities the filter uses in 7b, beta_BC and omega of B relative to C, are derived from
these, so `filter/mekf.py` is unchanged. Note for 7b: the MEKF assumes C is inertial. During the
approach the chaser rotates at about v_lateral / range, under 0.1 deg/s, which q_omega already covers;
7b will check this and can feed omega_AN as a known input if needed.

## 5. Truth dynamics

### 5.1 Translation (CW)

With u_H the thruster acceleration in H:

    x'' - 2 n y' - 3 n² x = u_x
    y'' + 2 n x'          = u_y
    z'' + n² z            = u_z

State xi = (rho_H, v_H). Propagation uses the closed-form state transition matrix Phi(dt) and input
matrix Gamma(dt) with a zero-order hold on u_H over each truth step. The CW closed form gives an
analytic test: Phi(dt) against RK4 of the continuous equations, and Phi(T) = I for one orbital period.

u_H = [HN] [NA] F_A / m, where F_A is the thruster force in A.

### 5.2 Rotation (both bodies)

Euler's equations with a torque, and Euler parameter kinematics:

    I omega' = -omega x (I omega) + tau,       beta' = 1/2 [B(beta)] omega

Target: tau = 0, which is `pose/dynamics.rk4_attitude_step` as it stands. Chaser: tau = tau_A from
the thrusters. `gnc/dynamics.py` adds `euler_omega_dot_torque` and an RK4 step that takes a torque;
`pose/dynamics.py` is not modified. Tests: norm of beta stays 1; with tau = 0, kinetic energy and
|I omega| are conserved to 1e-9 over 1000 s.

### 5.3 Rates

| Loop | Rate | Reason |
|---|---|---|
| Truth integration | 100 Hz, RK4 (translation uses the exact CW map) | Smooth thruster on-off in 7d |
| Navigation, attitude control, allocation | 10 Hz | The camera frame rate and the frozen filter rate |
| MPC guidance | 1 Hz, 60 s horizon | CW time constant is 1/n = 944 s; 1 Hz is more than enough and keeps the QP small |

All rates are config values; the loop checks that they are integer multiples.

## 6. RCS model and allocation

Thruster i has a position p_i and a force direction d_i in A, both from `vehicle.yaml`. The
configuration matrix is

    B = [ d_1        ...  d_12       ]   (6 x 12)
        [ p_1 x d_1  ...  p_12 x d_12 ]

so a thrust vector f (12 x 1, each 0 <= f_i <= f_max) gives the wrench w = B f = (F_A, tau_A).

Placeholder layout: on each of the six faces, two thrusters pushing along the face normal, offset
+/- 0.5 m along a perpendicular axis so that each pair gives a pure force when fired together and a
pure torque when fired one at a time. The +/-x faces are offset along y (torque about z), the +/-y
faces along z (torque about x), the +/-z faces along x (torque about y). B has rank 6.

Allocation solves the bounded least-squares problem

    min_f  || W (B f - w_cmd) ||²  +  lambda (1ᵀ f)²  +  mu || f ||²     subject to  0 <= f <= f_max

with `scipy.optimize.lsq_linear(method="bvls")` on the stacked matrix [W B; sqrt(lambda) 1ᵀ;
sqrt(mu) I]. This is NNLS with the upper bound added; plain NNLS would have to clip and re-solve.

- W weights torque above force (config), so pointing is kept when the wrench is not achievable.
- Since f >= 0, 1ᵀ f is the total thrust and so the propellant rate; penalising its square picks
  the minimum-fuel solution among those that reproduce the wrench. lambda = 1e-4 relative to the
  wrench weights, small enough not to disturb the wrench by more than 1e-6 of its norm.
- mu = 1e-8 makes the problem strictly convex, so the solution is unique even where the fuel term
  is flat (opposing pairs cancelling).

Output: f, the achieved wrench B f, the residual, and the on-times t_i = f_i / f_max x dt that 7d
quantises. The residual is what 7d's FDIR reads for a stuck or missing thruster.

Tests: rank(B) = 6; for 1000 random wrenches inside the admissible set, || B f - w || < 1e-9 and
1ᵀ f matches the exact minimum-fuel LP (`scipy.optimize.linprog`, HiGHS) to 1e-6; for a wrench
outside the set, torque error is below force error; the pure-force and pure-torque pairs come out as
expected; the same wrench twice gives the same f.

## 7. Guidance: MPC on the CW model

### 7.1 Reference

A glideslope along the approach axis: the commanded range rate toward the hold point is

    rho_dot_ref = -min(v_max, (rho - rho_hold) / tau_g)

(v_max = 0.1 m/s, tau_g = 200 s), integrated into a reference trajectory rho_ref(t) on the V-bar.
This gives a constant-speed leg and an exponential arrival. From 100 m to 13 m this takes about
31 min.

### 7.2 Problem

At each guidance step, with the current estimate xi_0 and discrete CW matrices (Phi, Gamma) at the
guidance period T_g = 1 s, over a horizon of N = 60 steps:

    min  sum_k ( ||xi_k - xi_ref,k||²_Q + ||u_k||²_R ) + ||xi_N - xi_ref,N||²_P + c_s ||s||_1
    s.t. xi_{k+1} = Phi xi_k + Gamma u_k
         |u_k|_inf <= u_max                              thrust limit per axis
         |v_k|_inf <= v_lim                              speed limit
         |x_k| <= -y_k tan(theta_c) + s_k                corridor, 2 planes
         |z_k| <= -y_k tan(theta_c) + s_k                corridor, 2 planes
         n_hat_kᵀ rho_k >= r_ko + m_ko - s_k             keep-out, section 7.3
         s_k >= 0

The corridor is a square pyramid of half-angle theta_c = 10 deg with its apex at the target, convex
because the chaser stays at y < 0. Slacks s keep the QP feasible; a non-zero slack is logged and,
from 7d, is an FDIR event.

The QP is built in sparse form (states and inputs as variables, 9N + N variables) and solved with
OSQP, warm-started from the previous solution shifted by one step. The first input u_0 is the
commanded acceleration in H and is held for T_g; the controller converts it to a force in A at 10 Hz
with the current attitude: F_A = m [AN] [NH] u_0.

### 7.3 Linearising the keep-out sphere for OSQP

The keep-out |rho_k| >= r_ko is non-convex. OSQP takes constraints only as l <= A z <= u with A
constant for one solve, so the sphere is replaced, at each predicted step k, by the half-plane
tangent to it on the side of the chaser:

    n_hat_kᵀ rho_k >= r_ko + m_ko,        n_hat_k = rho_k^lin / |rho_k^lin|

- rho_k^lin is the linearisation point: the previous solution's predicted position at step k,
  shifted one step; at the first solve, and after a mode change, it is the current state propagated
  with zero input.
- n_hat_k is a constant inside the QP, so the constraint is one linear row per step: A row =
  [n_hat_kᵀ in the three columns of rho_k, +1 in the column of s_k], l = r_ko + m_ko, u = +inf.
- The half-plane lies entirely outside the sphere, so the constraint is conservative: any rho_k that
  satisfies it also satisfies |rho_k| >= r_ko. The cost is that it also forbids paths that curve
  around the sphere, which the corridor forbids anyway.
- m_ko = 0.5 m is a margin for the step-to-step motion of the plane and, in 7b onward, the position
  estimate's error.
- The plane is refreshed by re-solving once with n_hat_k from the new solution
  (`relinearise_passes: 2` in config), which is a two-pass sequential convex approximation. The
  second pass is skipped when the change in n_hat_k is below 1 deg for all k.
- The mode manager checks the true |rho| against r_ko on every truth step, independently of this
  approximation, so the requirement GNC-GUI-01 is measured on the truth and not on the QP.

Tests: with the corridor and keep-out off and a static reference, the closed loop reaches the hold;
every predicted trajectory satisfies the constraints to 1e-6 with zero slack on the nominal scenario;
a reference placed inside the sphere makes the predicted trajectory stop at the plane with non-zero
slack only in the terminal steps; the QP solves in under 10 ms (reported, not asserted).

## 8. Attitude control

Desired attitude [A_d N]: the camera boresight (+z_C, so +z_A) along the target direction
-rho_H expressed in N, and +x_A as close as possible to the orbit normal z_H so the image does not
roll. The desired rate omega_d comes from the finite difference of successive [A_d N].

Error Euler parameters beta_e = beta_AN (x) beta_NA_d, written with the existing `compose`, and
delta_omega = omega_AN - [A A_d] omega_d. The control torque (Schaub & Junkins, quaternion feedback):

    tau = -K sign(b_e0) eps_e - P delta_omega + omega x (I omega)

with eps_e the vector part of beta_e. K = I omega_n², P = 2 zeta omega_n I, omega_n = 0.1 rad/s,
zeta = 0.7 (config). The gyroscopic term is small at these rates but is the correct feedforward and
costs nothing. Tests: a 20 deg step settles to under 0.1 deg in 60 s with no overshoot above 5%;
tracking a slowly rotating target direction gives an error below 0.1 deg; the sign term avoids
the long way round.

## 9. Mode manager

```
INIT --(t >= t_start)--> APPROACH --(in hold box for T_dwell)--> HOLD
APPROACH, HOLD --(abort trigger)--> ABORT (terminal)
```

- **APPROACH**: MPC tracks the glideslope reference; attitude points the camera at the target.
- **HOLD**: entered when |rho - rho_hold| < 0.5 m and |v| < 0.02 m/s for T_dwell = 30 s; the MPC
  reference becomes the fixed hold point. The hold requirements are measured in this mode.
- **ABORT**: the MPC is stopped and a burn drives the estimated relative velocity to a commanded
  post-burn velocity v_post (section 9.1), followed by free drift. Pointing control continues.
- **Abort triggers in 7a**: keep-out breach (truth distance < r_ko) and a scripted trigger for the
  test. Vision loss and NIS divergence come in 7d with the FDIR module.

The corridor constraint applies in APPROACH and HOLD; the abort path leaves it by design.

### 9.1 Abort burn

Revision 2 used a fixed impulse from rest. That fails in HOLD, where a 2 cm/s velocity error is as
large as the impulse, and during the approach, where the chaser closes at up to 0.1 m/s. The abort is
therefore a **commanded post-burn velocity**:

    Delta v_cmd = v_post - v_est,       v_post = (+0.040, +0.015, 0) m/s in H

executed as a closed-loop burn: at 10 Hz the controller commands the acceleration
a = sat(k_v (v_post - v_est), a_abort) through the allocator until |v_post - v_est| < eps_term on
every axis, with a_abort = 0.01 m/s² (75% of one 2 N pair on 150 kg, so the allocator keeps torque
authority for pointing) and eps_term = 0.002 m/s. Closing the burn on v_est removes thruster
magnitude and direction errors from the result; what remains after the burn is

    v_true,post = v_post + e,       |e_i| <= eps_v + eps_term  per axis,

where eps_v bounds the velocity knowledge error at the trigger.

**Why the knowledge bound is the design driver.** From a V-bar point an along-track velocity
component v_y drifts the chaser by -3 v_y per unit time: posigrade (toward the target in the short
term) drifts it away, retrograde drifts it through the target within the orbit. An along-track error
of 0.02 m/s is 356 m per orbit of drift of unknown sign, and the sweep in revision 2's model showed
that with eps_v = 0.02 m/s every post-burn velocity tried re-enters the 7 m sphere within one orbit.
No single-burn abort is passively safe unless the velocity is known to a few mm/s, so the bound is a
navigation requirement, GNC-NAV-06: **eps_v = 0.005 m/s per axis (99.7%) at the abort trigger**.
Plausibility: in HOLD the CW EKF of 7b sees 10 Hz positions with a 2% of range (0.26 m) error and a
1.3 s correlation time; a least-squares slope over 100 s of such data has a 1-sigma of about
1 mm/s. Phase 6's 17 mm/s RMS came from the constant-velocity model with q_v = 1e-8, not from a CW
model. 7b verifies GNC-NAV-06, and the abort is re-sized if it fails.

**Sizing.** The drift must be away in every error corner, so

    v_post,y >= 2 (eps_v + eps_term) = 0.014 m/s   ->   0.015 m/s,

and the radial component must dominate the early along-track motion so the 6 m between the hold
and the sphere is never used up: v_post,x = 0.040 m/s from the sweep below.

**Worst-case sweep (closed form, `abort_sizing.py` logic goes into `test_abort.py`).** Triggers:
approach at y = -100, -60, -30, -20, -15, -13.5 m at the glideslope closing speed, each at the
corridor centre and at the corridor edges in x and z; HOLD at 13 +/- 0.5 m with 0.02 m/s in seven
directions. Each trigger is advanced by the 2 s detection delay, the burn is a finite constant
acceleration at a_abort with exact CW propagation, the post-burn error e takes all 27 corners of the
+/-(eps_v + eps_term) cube, then free drift for two orbits.

| v_post (x, y) m/s | Min distance, one orbit | Min distance, two orbits | Smallest drift away per orbit | Max burn Δv | Max burn time |
|---|---|---|---|---|---|
| (0.030, 0.015) | 10.50 m | 10.50 m | 141 m | 0.099 m/s | 9.9 s |
| **(0.040, 0.015)** | **11.15 m** | **11.15 m** | **141 m** | **0.104 m/s** | **10.4 s** |
| (0.040, 0.020) | 10.65 m | 10.65 m | 230 m | 0.099 m/s | 9.9 s |
| (0.040, 0.004), for comparison | 6.16 m, violates | - | -54 m, toward | - | - |

With eps_v = 0.01 m/s instead, no entry of the grid stays above 7 m with the drift away in all
corners at v_post,y <= 0.02; the requirement is therefore 0.005 m/s and not looser. The worst case
is the HOLD trigger at 12.5 m with the velocity error toward the target: the chaser comes within
11.15 m while the radial component takes over.

**Timeline against GNC-FDIR-01 (2 s to burn start).** Keep-out breach: detected on the truth check
at the next 10 Hz step, burn starts 0.1 to 0.2 s after the breach. NIS divergence: as FDIR flags it.
Vision loss: declared after N_loss = 15 consecutive frames (1.5 s) without an accepted PnP, mode
switch on the same step, first thruster command on the next, so the burn starts at 1.6 s with 0.4 s
of margin. The burn itself lasts up to 10.4 s, during which the chaser can still close by up to
0.6 m from the approach speed; this is inside the sweep, which propagates the finite burn.

**Abort Δv.** Worst case 0.104 m/s: cancelling the 0.1 m/s approach speed plus reaching v_post from
the far end of the error cube. The GNC-GUI-03 abort line is 0.15 m/s including allocation
overhead; the 3 m/s total is kept as accepted but is far from binding.

**Known limits.** (1) The bound eps_v applies when the filter is healthy. For an abort on NIS
divergence the estimate may not be within it; FDIR keeps the last estimate from before the
divergence was flagged and the burn uses that, which 7d tests. (2) After the first orbit the drift
is away by construction, but no passive safety is claimed beyond two orbits; a second correction
burn is out of scope.

Tests (`test_abort.py`): the sweep above with the configured v_post, eps_v, eps_term, a_abort,
delay and r_ko: minimum distance >= r_ko over two orbits and drift away in every corner; the sizing
rule against the configured bounds; the 7a simulation's abort cases (keep-out breach in APPROACH at
30 m, scripted trigger in HOLD) match the closed form to 1e-6 after the burn ends; the burn starts
within the required time and ends with |v_post - v_est| < eps_term; the abort Δv is below the
budget line.

### 9.2 Priority between filter restart and vision-loss abort (decision for 7b to 7d)

Accepted in revision 2 with both at 2 s. With N_loss = 15 frames (1.5 s) from the timeline above,
the abort now precedes the frozen filter restart (20 rejections, 2 s). The rule stays: the FDIR
counter is independent of restarts; the mode manager commands ABORT when the counter reaches
N_loss; the filter still restarts at 20 so that navigation is available during the abort if vision
returns; the abort is never cancelled by a later successful restart.

## 10. Interfaces

All exchange between modules goes through frozen dataclasses in `gnc/types.py`; no module imports
another module's internals. Field names carry the frame.

```
TruthState        t, rho_H, v_H, beta_AN, omega_AN, beta_BN, omega_BN
NavEstimate       t, rho_H, v_H, beta_AN, omega_AN, beta_BC, omega_BC, P (24x24 or None), valid, nis
GuidanceCommand   t, u_H (3), rho_ref_H, v_ref_H, slack_max, solve_time_s, status
AttitudeCommand   t, beta_AdN, omega_d_A
Wrench            t, force_A, torque_A
ThrusterCommand   t, thrust (12), on_time_s (12), achieved: Wrench, residual
ModeState         t, mode, time_in_mode, abort_reason
```

Module boundaries and their single public call:

| Module | Call | In | Out |
|---|---|---|---|
| `gnc/dynamics.py` | `step(truth, thruster_cmd, dt)` | TruthState, ThrusterCommand | TruthState |
| `gnc/navigation.py` | `update(truth_or_meas)` (7a: identity) | TruthState | NavEstimate |
| `gnc/guidance.py` | `plan(nav, mode)` | NavEstimate, ModeState | GuidanceCommand |
| `gnc/control.py` | `wrench(nav, guidance, attitude_cmd)` | NavEstimate, GuidanceCommand | Wrench |
| `gnc/pointing.py` | `command(nav)` | NavEstimate | AttitudeCommand |
| `gnc/allocation.py` | `allocate(wrench)` | Wrench | ThrusterCommand |
| `gnc/mode_manager.py` | `update(nav, truth_flags)` | NavEstimate, events | ModeState |
| `gnc/fdir.py` | stub in 7a, real in 7d | NavEstimate, ThrusterCommand | events |
| `gnc/sim.py` | `run(config, seed)` | configs | run directory |

`gnc/sim.py` is the only module that sees all types; it schedules the rates and writes the log.

## 11. Configuration and provenance

```
configs/gnc/vehicle.yaml     mass, inertia, thrusters (p_i, d_i, f_max), [CA]
configs/gnc/gnc.yaml         rates, MPC (N, Q, R, P, u_max, v_lim, slack cost, m_ko, passes),
                             glideslope, pointing gains, allocation weights and lambda, mu,
                             mode thresholds, abort v_post, a_abort, eps_term, N_loss, k_v;
                             assumed eps_v for the abort sizing test
configs/gnc/scenario_7a.yaml orbit n, initial rho_H, v_H, attitudes, target spin, hold point,
                             corridor angle, keep-out radius, duration
```

Every run writes `results/gnc/<name>/`: the three configs as used, the seed, the git hash and a
dirty flag, the per-step log (Parquet via polars, already a dependency), and `summary.json` with the
requirement measurements. `gnc/` may import OSQP; this exception to the numpy-only rule is added to
CLAUDE.md in the first 7a commit, with `osqp` pinned in `requirements.txt`.

### Propellant accounting

Three Δv figures are logged, all from the thruster log so that they are consistent:

- Δv_total = sum_i integral f_i dt / m, everything the thrusters spent.
- Δv_trans = integral |F_A| dt / m, the translational part of the achieved wrench.
- Δv_att = Δv_total - Δv_trans, attitude control plus the allocation's overhead (opposing thrust
  that produces torque without net force).

## 12. Requirements and what 7a verifies

IDs are fixed here for the whole of Phase 7. Values marked * were proposed in revision 1 and accepted.

| ID | Requirement | Verified in | 7a? |
|---|---|---|---|
| GNC-NAV-01 | Relative position error at hold <= 2% of range (1 sigma), reported for the boresight and lateral axes separately | 7b, 7c MC | - |
| GNC-NAV-02 | Relative attitude error <= 3 deg (1 sigma) | 7b, 7c MC | - |
| GNC-NAV-03 | Target spin-rate error <= 0.1 deg/s (1 sigma), reported at 0 and 2 deg/s | 7b, 7c MC | - |
| GNC-NAV-04 | Filter consistent: ensemble-average NEES and NIS at each time step within the 95% chi-square bounds with N n dof, plotted over time | 7b, 7d MC | - |
| GNC-NAV-05 | >= 99% of injected outliers rejected, for the stated outlier model (size, duration <= 2 s); same-error faults > 2 s reported separately as a known limit | 7b, 7d | - |
| GNC-NAV-06 | Relative velocity knowledge error <= 5 mm/s per axis (99.7%) at any abort trigger with a healthy filter, in APPROACH and HOLD; this bound sizes the abort (section 9.1) | 7b, 7c MC | - |
| GNC-GUI-01 | Zero corridor or keep-out violations, measured on the truth; reported as 0 of N with the one-sided 95% Clopper-Pearson upper bound on the failure rate (1.5% for N = 200) | 7a nominal, 7d MC | yes |
| GNC-GUI-02 | Hold error <= 0.5 m and <= 2 cm/s during HOLD | 7a, 7d MC | yes |
| GNC-GUI-03 | Δv_trans <= 1.5 m/s* for approach and hold; Δv_att <= 0.3 m/s placeholder, replaced by the 7a measurement; abort burn <= 0.15 m/s; Δv_total <= 3 m/s* including an abort | 7a, 7d MC | yes |
| GNC-GUI-04 | All 11 keypoints inside the image at the hold, at the worst case of target orientation, 0.5 m hold error and 2 deg pointing error; the margin in degrees and pixels is stated | 7a analytic test; 7c on rendered frames | yes |
| GNC-CTL-01 | Camera pointing error <= 2 deg throughout APPROACH and HOLD | 7a, 7d MC | yes |
| GNC-CTL-02 | Allocation reproduces any commanded wrench inside the admissible set to 1e-9, with the minimum total thrust | 7a unit test | yes |
| GNC-FDIR-01 | Abort burn starts <= 2 s after vision loss, NIS divergence or keep-out breach (vision loss declared at 15 frames, burn start at 1.6 s) | 7d (keep-out part in 7a) | partly |
| GNC-FDIR-02 | From any trigger between 100 m and the hold, and in HOLD with up to 2 cm/s in any direction, with the 2 s delay, the finite burn and a post-burn velocity error of eps_v + eps_term per axis: minimum distance >= r_ko over two orbits, drift away in every case, burn Δv within budget, burn end with residual < eps_term (CW closed form and simulation) | 7a; thruster errors in the loop in 7d | yes |
| GNC-PERF-01 | Perception + filter latency <= 100 ms per frame on the PC CPU; the Raspberry Pi figure is reported with no limit* | 7c, 7d | - |
| GNC-PERF-02 | Guidance + control + allocation latency <= 50 ms* per 10 Hz step on the PC CPU | 7a | yes |
| GNC-SW-01 | C++ filter matches the Python filter to 1e-9 relative* in double precision on the same measurement file | 7d | - |
| GNC-SW-02 | End-to-end regression with a fixed seed reproduces the stored summary to 1e-6 | 7a onward | yes |

Clopper-Pearson: GNC-GUI-01 uses the one-sided upper bound, since only the failure side matters.
Success-rate intervals in 7d use the two-sided 95% interval. Both are stated with each number.

## 13. Tests for 7a

| Test | Check |
|---|---|
| `test_cw.py` | Phi(dt) against RK4 of the continuous CW equations; Phi(2 pi / n) = I; Gamma against the integral of Phi |
| `test_rigid_body.py` | beta norm = 1; energy and angular momentum conserved with zero torque; a known torque gives the expected rate change |
| `test_allocation.py` | rank(B) = 6; random admissible wrenches reproduced to 1e-9 with total thrust equal to the LP minimum to 1e-6; torque priority outside the set; pair behaviour; determinism |
| `test_pointing.py` | [A_d N] puts +z_A on -rho_hat; roll choice is as specified; omega_d matches the analytic rate for a circular target motion |
| `test_control.py` | step response settling and overshoot; sign choice; tracking error |
| `test_guidance.py` | unconstrained problem reaches the hold; constraints satisfied on the predicted trajectory; keep-out plane is tangent and outside the sphere; warm start gives the same solution; slack is zero on the nominal case and non-zero when the reference is inside the sphere |
| `test_mode_manager.py` | transitions and dwell timer; abort is terminal; keep-out breach triggers abort within one step |
| `test_abort.py` | Section 9.1 sweep: all triggers, 2 s delay, finite burn, 27 error corners, two orbits; sizing rule against eps_v and eps_term; burn start time and termination residual; abort Δv; simulation matches the closed form |
| `test_in_frame.py` | GNC-GUI-04: the analytic bound at the configured hold range against the camera half-fields from `blender/render_dataset.py`, margin written to the summary |
| `test_sim_7a.py` | end-to-end on `scenario_7a.yaml` with seed 0: hold error, the three Δv figures, pointing error and violation count match the stored summary to 1e-6; the run directory holds configs, seed and git hash |

Tests run with `.venv/bin/python -m pytest tests/` as before. CI: see section 15.

## 14. Deliverables of 7a

1. This note, revised after review.
2. `gnc/` modules and `configs/gnc/`, tests above, CLAUDE.md rule for OSQP, `osqp` in requirements.
3. `docs/gnc_architecture.md`: the one architecture diagram (Mermaid, modules and the dataclasses
   that flow between them), kept current through 7b to 7d.
4. `docs/gnc_7a_results.md` with plots: trajectory in the H x-y and y-z planes with the corridor and
   keep-out sphere; range and range rate against time with the reference; pointing error; thruster
   commands and the three cumulative Δv lines; MPC solve time and slack; the abort case against the
   closed form. Plus the requirement rows GNC-GUI-01 to 04, CTL-01, 02, FDIR-02, PERF-02 and SW-02
   with measured values and margins, and the measured Δv_att that replaces the 0.3 m/s placeholder.

## 15. Still open

1. **GNC-NAV-06, velocity knowledge 5 mm/s per axis.** New requirement that falls out of the abort
   sizing. It is a 7b deliverable to verify, and the abort design depends on it. Accept, or set a
   different bound now and I re-run the sweep (the script takes seconds).
2. **Vision-loss declaration at 15 frames** instead of 20, so that the burn starts inside the 2 s
   (section 9.1 timeline). This moves the abort ahead of the frozen filter restart; the priority rule
   in 9.2 is otherwise unchanged.
3. **Abort passive safety horizon.** The sweep checks two orbits. Say if you want more.
4. **CI.** Still bracketed in the review. Proposal unchanged: GitHub Actions on push and pull
   request running the pure-Python tests (no Blender, no GPU); a pre-commit hook can sit on top.

Accepted in review: 13 m hold, V-bar approach, 10 deg corridor, 7 m keep-out, 150 kg chaser with
12 x 1 N thrusters, 100 / 10 / 1 Hz with a 60 s horizon, Raspberry Pi latency reported only, BVLS
allocation with the fuel penalty, keep-out linearisation, Δv logging, Δv 1.5 m/s and 3 m/s with the
0.3 m/s attitude placeholder.
