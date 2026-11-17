# Phase 7d design note: FDIR, the Monte Carlo campaign and the C++ filter

Revision 7, 2026-11-16 (revision 1 reviewed in section 15; changes found while implementing in section 16; view field 17; rejection rule 18; thruster faults on the tuning runs 19; the held-out Monte Carlo at the tag and two fixes 20; the held-out results of revision 7 and the end of 7d in section 21). Branch `phase7d-gnc-fdir`, from the closed 7c (6582c3d; tag `phase7c-reviewed` once the PERF-01 timing runs are in).
Sub-phase plan from `docs/gnc_7a_design.md`: 7d fills `gnc/fdir.py`, runs the statistical campaign
and ports the filters to C++. The 7c review (`docs/gnc_7c_results.md`) adds the failures that the
rendered loop exposed; this note designs against those first, because they are what cost runs.

## 1. Scope

In scope:

1. **A measured error model** for the Monte Carlo (rendering 200 runs costs about 100 hours, so the
   campaign runs on a cheap generator that must reproduce what 7c measured).
2. **FDIR** for the four failure mechanisms 7c found: long dropouts at a static view, bursts of biased
   solutions, PnP flips, and the CW EKF lock-out restart reopening its gate. Plus the 7a items:
   NIS divergence as an abort trigger and stuck or failed thrusters.
3. **The MEKF's Gauss-Markov model refit** to the measured error structure.
4. **Stated chaser attitude knowledge** (star tracker and gyro model) in place of the truth.
5. **The Monte Carlo campaign**: 200 runs per main scenario with dispersed inertia, Sun, initial state,
   thruster misalignment and attitude knowledge; every requirement row with its Clopper-Pearson bound.
6. **A rendered verification set** on new seeds, to show the FDIR changes work with real perception.
7. **The C++ filter** (GNC-SW-01) and PERF-01 on the PC CPU.

Out of scope: retraining YOLO (the frozen Phase 3/4 artefacts stay), real imagery, eclipse operations
(scenarios stay timed in sunlight; a known limit), the far leg on vision (7c decision 1, option A).

## 2. What 7a to 7c leave open

| Item | Source | Handled in |
|---|---|---|
| Error model wrong in time structure (tau 11-30 s, 87-98% correlated) and in failure structure (dropouts to 38 s, bursts) | 7c review D5 | section 3 |
| Two false aborts on static-view dropouts with 5 confident keypoints | 7c D2, D6a | 4.2 |
| NAV-05 fails on rendered data: biased bursts accepted by the MEKF | 7c D3, D6b | 4.1 |
| CW EKF lock-out restart reopens the gate to the burst | 7c D4 | 4.1 |
| PnP flips trip the rejection rule | 7c finding 2, D6c | 4.3 |
| MEKF overconfident on slow errors (NEES 8-14, NIS far below) | 7c D6d, finding 1 | 5 |
| False-abort rate has no requirement value | 7b review finding 2 | 10 (GNC-FDIR-03) |
| NIS divergence trigger; FDIR keeps the last healthy estimate for the burn | 7a 9.1 known limit 1 | 4.4 |
| Stuck or failed thruster isolation from the allocation residual | 7a section 6 | 4.5 |
| Chaser attitude from the truth | 7b 2.5 | section 6 |
| Inertia error sensitivity of the spin-rate estimate | 7b review finding 4 | section 7 (dispersion) |
| Attitude delta-v booked per thruster | 7b review finding 3 | section 7 (accounting) |
| C++ filter, PERF-01 on the CPU, Raspberry Pi figure | 7a GNC-SW-01, PERF-01 | sections 8, 9 |

## 3. The measured error model

### 3.1 What 7c says the generator must reproduce

From `results/gnc/error_model_7c_heldout/table.md` and the review: per-frame size (boresight
1.4-1.6% of range) is as before; the error is mostly a **function of the view** (orientation share
0.66 at spin 0, where the view barely changes, giving a bias for the whole run, and tau 11 s at
2 deg/s, where the view sweeps through it); **no solution** comes in regions of the view sphere where
only 5 keypoints are confident; **gross frames** come in bursts at particular views; **flips** at a few
views alternate between two solutions.

### 3.2 Design: a view field measured by a rendering sweep

The generator draws the PnP error as

    e(t) = F_mean(g) + F_scatter(g) * (sqrt(1 - a) c(t) + sqrt(a) w(t)),   g = (view_B(t), roll(t), range(t))

with F a measured field, c a unit Gauss-Markov process with time constant tau and w white. The scatter
at a node is what the sweep cannot resolve (lighting held per run, render noise); a and tau are the
generator's only fitted parameters, fitted on the 7c **tuning** runs (6000-6005) by matching their
lag-1 autocorrelation and correlated fraction, and checked on the 7c held-out runs below. F holds, per cell of a grid over the camera's
direction in the body frame (a Fibonacci sphere of 2000 directions, about 4.5 deg apart), the roll
about the boresight (8 bins) and the range (13, 20, 30 m): the mean pose error (6), the residual
scatter (6), the share of frames without a solution, and the share and mean of gross solutions.
Between cells the field is interpolated on the nearest three directions. A frame fails when the
interpolated no-solution share exceeds a threshold u drawn once per run from U(0, 1) (lighting is
fixed per run and turns slowly, so whether a marginal view fails is a property of the run). A static
view then fails for as long as it holds, which is the 7c spin-0 behaviour, and a marginal region fails
in a share of runs equal to its no-solution share. Attitude errors are stored in B; position errors as
fractions of range in a roll-invariant view frame (roll reference, z x reference, boresight), so frames
of different roll can be pooled.

**The sweep**: `gnc/view_sweep.py` renders 2000 x 8 x 3 = 48 000 frames with the 7c renderer and its
lighting draws (Sun and Earthshine drawn per frame from the 7c ranges), at 0.5 s per frame per process
(measured in the 7c campaign) with 4 processes: **about 2 hours**. It runs the frozen YOLO and PnP on
every frame and stores the raw error, the confident-keypoint count and the solution set. Seeded per frame with (8000, task index), so
the result does not depend on the number of processes. Smoothing: a Gaussian kernel of 5 deg in
direction and 30 deg in roll, cut at 3 sigma, so the edge of a failure region is blurred by about 5 deg.

**Validation of the field, before any GNC use**: the generator is run on the 28 rendered 7c held-out
runs' recorded view histories (`view_B_*` in their logs) and compared frame for frame and in the
statistics of the 7c table: tau, correlated fraction, orientation share, dropout episode lengths,
gross share, raw NEES. Acceptance (fixed now): tau within a factor 2, correlated fraction within 0.1,
the dropout lengths' 90th percentile within a factor 2, and a no-solution share >= 0.5 at the views
and ranges where 7c's 6104 and 6107 lost the solution (the dropouts are a property of the view).
The field is built from the sweep alone, so this check is out of sample; the 7c held-out runs are
spent as verification data, and using them to validate the model is not tuning of the GNC.

### 3.3 Alternatives considered

- A parametric model (GM with tau 10-30 s, a per-run bias, a two-state Markov dropout process): cheap,
  but it cannot make a static view fail for 38 s and a moving view fail for 8 s with one parameter set;
  the view field does this by construction.
- Rendering the Monte Carlo: 100 hours; rejected for the 200-run sets, kept for the 7d rendered set.

## 4. FDIR design

All rules below are written in `configs/gnc/gnc.yaml: fdir` and `nav.yaml`; every threshold is fixed
on tuning seeds by a selection rule written before the tuning (section 9).

### 4.1 Bursts and the CW EKF lock-out

7c: a burst is a run of solutions with a 5-16% range error that the MEKF accepts and the CW EKF
rejects (CW NIS 15-25). The CW EKF's gate is therefore already the detector; the defect is the
response. Design:

- **Disagreement flag**: set when the CW gate rejects a frame that the MEKF accepted; cleared after
  `disagree_clear_frames` (10) frames accepted by both.
- **While flagged**, the MEKF position update is skipped (its attitude update stays: 7c bursts carry
  normal attitude errors) and the CW EKF coasts. Each flagged frame is also tested against the MEKF's
  coasting position prediction (3-dof NIS, 99% gate). This arbitrates between the two cases that
  look the same to the CW gate:
  - **burst** (the measurement is wrong): the frames fail the MEKF's coasting prediction too. Both
    filters keep coasting; no restart. Vision loss counts these frames as not accepted, so a burst
    longer than 30 s still ends in the vision-loss abort.
  - **CW EKF wrong** (the 7b lock-out case): the frames agree with the MEKF's coasting prediction.
    After `cw_restart_after` (20) such frames the CW EKF is re-initialised on the MEKF position with
    the velocity kept and the velocity sigma reset (as in 7c), since the CW velocity is then suspect.
- The 7c restart in a burst (6117, 6118) cannot recur: a burst never restarts the CW EKF.
- NAV-05 is re-stated for the rendered pipeline: a gross frame counts as rejected if neither filter
  used its position. The attitude channel of gross frames is reported separately.

Alternatives rejected: a range-jump detector on the measurement alone (7c's bursts rise over seconds,
about 0.03 m/s, slower than any jump threshold that does not also fire on noise); the 7c restart with
the velocity covariance kept (revision 1: in the CW-wrong case the kept velocity is the wrong one).

### 4.2 Dropouts at a static view: degraded measurement

7c: both false aborts had exactly 5 confident keypoints for 35-38 s; the frozen PnP needs 6.

**Position-only update with the MEKF attitude.** With the attitude from the filter, each keypoint's
unit ray u_i gives two linear equations in r: [u_i]x (R_BC^T p_i + r) = 0. Four or five keypoints give
8-10 equations for 3 unknowns, solved by least squares and then refined by Gauss-Newton on the
reprojection error. Its covariance is R_pos = sigma_px^2 (J^T J)^-1 plus the attitude covariance mapped
through the lever arms, so a poor attitude gives a wide R. It feeds **the CW EKF only**: the MEKF
supplied the attitude, so feeding it back into the MEKF would ignore that correlation and make it
overconfident. The MEKF coasts. A degraded frame that passes the CW gate counts as an accepted frame
for the vision-loss rule. Outliers are found by consensus over point pairs (two rays fix the
position), with the frozen pixel threshold widened per point by 3 sigma of the pixel error the
attitude covariance causes: at 13 m a 1 deg attitude error moves an outer keypoint by about 3 px,
which the frozen 5 px threshold alone would reject. The Gauss-Newton step uses the position columns of the frozen
`pose.pnp_ransac.residuals_and_jacobian`; `pose/` itself is not changed (`gnc/pnp_degraded.py`).

**Qualification before the loop** (fixed now): on the view-sweep frames with exactly 4-5 confident
keypoints, with the true attitude perturbed by the MEKF's typical error (2.5 deg), the position
error must have raw NEES <= 6 against R_pos over at least 500 frames, and its boresight RMS must stay
within 3% of range. If it fails, the degraded mode is dropped and the rule becomes "hold position and
wait" (decision 2).

### 4.3 PnP flips: prediction-seeded hypothesis

7c 6110: at some views the solution alternates between two answers about 0.5 m and 3 deg apart. On a
frame the MEKF gate rejects, the PnP is refined once more with `pose.pnp_ransac.refine_pose` started
from the filter's predicted pose (the frozen RANSAC inlier set, no new RANSAC); if that solution's reprojection RMS is within 1.5 times
the original's and it passes the gate, it replaces the rejected one. This uses only the image and the
prediction, so a real fault (both hypotheses far from the prediction) is still rejected and the
measurement-rejection rule keeps its 7a protection. Risk: choosing between hypotheses by the gate is a
step towards confirmation bias; the 1.5 x reprojection bound limits it, and the rendered set's NEES
measures it.

### 4.4 NIS divergence trigger

GNC-FDIR-01 lists NIS divergence; 7a left it to 7d. Rule: the windowed mean of the MEKF NIS over 50
frames above a bound flags divergence and aborts. The chi-square(6) 99.9% window bound is about 9.4,
but 7c's NIS sat far below its band and the refit of section 5 moves it; the bound is set after the
refit on the tuning seeds by the rule: the smallest bound with no trigger in any tuning run, rendered
or synthetic, provided it detects the 7b long-fault model within 10 s. The abort
burn uses the last estimate from before the window started (7a 9.1 known limit 1). The burst flag of
4.1 excludes flagged frames from the window, so a burst cannot trigger it.

### 4.5 Thruster faults

Faults: one thruster stuck off, one stuck on at full thrust, and a 2 deg misalignment of every
thruster (dispersion). Detection from the allocation residual and the accelerometer: with the commanded
force known, the accelerometer's measured specific force over 1 s differs from the commanded one by the
stuck thruster's force (6.7 mm/s^2 for 1 N on 150 kg, against the accelerometer's bias budget of
0.1 mm/s^2). Isolation: the residual direction against the 12 columns of B. Recovery (revision 3): the thruster's
latch valve is closed, so a stuck-on thruster stops as well, and the allocator works with the other
eleven (`allocation.with_fault`); no abort for a single thruster fault (section 16). **Superseded by
revision 6 (section 19): eleven thrusters cannot hold, so an isolated fault aborts.** A stuck-off
thruster is only observable when it is commanded, so isolation is timed from its first commanded
pulse.

Found while implementing (`gnc/fdir.py`): the two thrusters on opposite faces with the same lever have
exactly opposite wrench columns (B_2 = -B_1), so "1 stuck on" and "2 stuck off" leave the same residual
direction and differ only in size (f_max - thrust_1 against thrust_2). Isolation therefore compares the
predicted sizes, which needs a window wholly after the onset: one 1 s window detects (6 sigma on any
axis), the window restarts, and the next full window isolates, so isolation comes 1-2 s after the fault.
The rule cannot separate the two when the twin's commanded thrust equals f_max - thrust_1; with
thrusts below 0.5 N in APPROACH and HOLD that does not arise, and the fault set measures it. The attitude rule stays thruster-only; if pointing
fails with 11 thrusters, the note proposes reaction wheels and does not add them.

### 4.6 The vision rules after 7d

| Rule | 7c | 7d |
|---|---|---|
| measurement rejection | 15 solved frames rejected in a row abort | the same, counted after 4.3 |
| vision loss | 30 s without an accepted frame | 30 s without an accepted or degraded frame; if the degraded mode fails qualification, APPROACH stops at the current V-bar point and waits up to 120 s for the view to change before the abort |
| burst | none (lock-out restart) | flag and coast, restart keeps the velocity covariance |
| NIS divergence | none | windowed NIS, abort on the pre-window estimate |

## 5. The MEKF's Gauss-Markov model

The operational MEKF uses the Phase 5 model (tau 1.3 s, 0.4 R correlated). Refit on the rendered 7d
tuning seeds by replay, with the rule fixed now: over tau in {3, 5, 10, 20, 30} s and correlated
fraction in {0.4, 0.6, 0.8, 0.9}, the smallest pose NEES run median that is <= 8, then the smallest
attitude RMS. The CW EKF keeps the 7c tuning unless its NEES leaves [1.5, 8] on the same replay.

## 6. Chaser attitude knowledge

Stated model (no datasheet, marked assumed): star tracker 10 arcsec cross-boresight and 60 arcsec about
the boresight (1 sigma, 5 Hz), gyro ARW 0.005 deg/sqrt(h) and bias instability 0.01 deg/h, combined in
an attitude knowledge error drawn as a Gauss-Markov process with those sigmas (tau 100 s for the
bias term) in `gnc/attitude_knowledge.py`; no attitude filter is built. The perturbed attitude replaces
the truth in the camera-to-Hill rotation of the navigation and the pointing loop. Expected effect: 60 arcsec at 13 m is
4 mm, well under the PnP error; the item exists to close the known limit, not because it is expected
to matter.

## 7. The Monte Carlo campaign

| Set | Runs | Dispersed |
|---|---|---|
| approach, spin 0 | 200 | initial state (7b dispersion), Sun (beta, phase in the sunlit window), inertia error +/- 10% per axis, thruster misalignment 2 deg, attitude knowledge |
| approach, spin 2 | 200 | the same, spin axis drawn on the sphere |
| back-lit | 100 | the 7c back-lit geometry, the rest as above |
| faults | 3 x 50 | one stuck-off, one stuck-on, one burst fault (7b fault model) per run |
| abort sweep | 200 | scripted aborts uniform over APPROACH and HOLD |

Cost on the view-field generator: about 2 minutes per run (the 7c synthetic twins), **about 4 hours
for the 850 runs** with 8 processes. Each run saves configs, seed, git hash; the
campaign runs from a clean tagged tree. Requirement rows use the one-sided 95% Clopper-Pearson upper
bound for failure rates and the two-sided interval for success rates. The attitude delta-v is booked
per thruster (finding 3 of the 7b review): a thruster's pulse counts as attitude only for the part that
opposes another thruster's in the same step.

## 8. The C++ filter (GNC-SW-01)

Scope: the Euler MEKF with its Gauss-Markov states (18 states) and the CW EKF (10 states), as one
library `cpp/nav/` with a command-line driver that reads a measurement CSV written by the Python
navigation (`gnc/export_nav_case.py`) and writes the estimate per frame. No dependencies beyond the C++17
standard library (Eigen is not installed and is not needed for fixed 18 x 18 matrices): small fixed-size
matrix types, a Cholesky solve for the 6 x 6 and 3 x 3 innovation covariances. Built by CMake;
`tests/test_cpp_filter.py` builds it (skipped without a compiler), runs it on the stored 7b and 7c
regression cases and asserts 1e-9 relative agreement on state and covariance (GNC-SW-01). PERF-01's
filter part is timed in C++ and in Python on the same file.

## 9. Verification plan and seeds

| Set | Seeds | Use |
|---|---|---|
| view sweep | 8000 with the task index | the field (section 3) |
| field validation | the 28 rendered 7c held-out runs' view histories | section 3.2 acceptance |
| degraded-mode qualification | sweep frames with 4-5 confident keypoints | section 4.2 acceptance |
| 7c tuning runs | 6000-6005 (rendered, existing logs) | the generator's a and tau (section 3.2) |
| rendered tuning | 7000-7005 (3 per spin) | MEKF GM refit (5), burst/restart thresholds by replay |
| synthetic tuning | 7010-7049 on the field | FDIR thresholds that the rendered tuning cannot reach (thruster faults) |
| Monte Carlo (held out) | 10000-10849 | section 7 |
| rendered verification (held out) | 7500-7519 (10 per spin), 7600-7603 back-lit | every rendered row; the 7c failures do not recur |

The rendered verification costs about 14 hours like 7c. Cost rule as in 7c: above 1.5 times the
estimate, the rendered set drops to 6 per spin. The rendered set cannot verify GNC-FDIR-03 on its own
(0 of 24 has a 95% upper bound of 11.7%); it shows that the 7c failure mechanisms do not recur, and
the Monte Carlo gives the rate.

## 10. Requirements

The 7a-7c IDs apply. New and changed:

| ID | Requirement | Test |
|---|---|---|
| GNC-FDIR-03 (new) | false-abort rate <= 5% per approach, one-sided 95% Clopper-Pearson upper bound, over the Monte Carlo approach sets (at N = 200 this allows up to 4 false aborts: 4 gives 4.5%, 5 gives 5.2%) | Monte Carlo; rendered set reported with its own bound |
| GNC-FDIR-04 (new) | a stuck-on thruster isolated within 5 s; a stuck-off thruster isolated within 5 s once its commanded mean thrust exceeds the detection level (0.06 N, section 16); in both cases the run ends in HOLD or a safe abort (no keep-out entry) | fault set |
| GNC-NAV-05 (restated) | >= 99% of gross frames kept out of both filters' position updates (section 4.1) | rendered set and Monte Carlo |
| GNC-SW-01 | C++ against Python, 1e-9 relative | `tests/test_cpp_filter.py` |
| GNC-PERF-01 | YOLO + PnP + navigation <= 100 ms per frame on the PC CPU (YOLO on the CPU); the GPU figure and the C++ filter figure are reported with it; no Raspberry Pi exists in this project, so its figure is not reported | single-process timing runs |

## 11. What I expect to fail, and why

1. **GNC-NAV-02 and 03 at 2 deg/s.** Slow view-dependent errors are not reduced by filtering; the
   refit (5) makes the filter honest, not more accurate. Expect 2.8-3.2 deg and 0.15-0.2 deg/s.
2. **The degraded mode's qualification.** Four keypoints in a near-planar layout give a poor range;
   the fallback rule is written in 4.6.
3. **The field's interpolation across the flip regions.** A flip is bimodal; the field's mean and
   scatter give a wide unimodal error instead, so the generator will under-produce flip aborts. The
   rendered verification set is where flips are measured.
4. **GNC-FDIR-03 for back-lit.** 7c had 0 of 4 false aborts back-lit, but its dropouts reached 94% of
   the 30 s limit.

## 12. Configuration and code plan

```
gnc/view_sweep.py          rendering sweep over view x roll x range (section 3.2)
gnc/view_field.py          field build, interpolation, generator (replaces measurement_model for 7d)
gnc/view_field_fit.py      field build from the sweep, fit of a and tau, validation on the 7c held-out runs
gnc/pnp_degraded.py        position-only solve with the filter attitude (4.2), prediction-seeded LM (4.3)
gnc/fdir_nav.py            disagreement flag and arbitration, row-subset MEKF update, flip hypothesis (4.1, 4.3)
gnc/fdir.py                thruster residual isolation (4.5); NIS window (4.4)
gnc/allocation.py          with_fault: one thruster fixed (valve closed)
gnc/attitude_knowledge.py  star tracker + gyro knowledge error (6)
gnc/summary.py             the run summary, moved out of gnc/sim.py (500-line rule)
gnc/export_nav_case.py     measurement file for the C++ comparison
cpp/nav/                   C++ MEKF-GM + CW EKF, CMake, driver
configs/gnc/errors.yaml    `model: view_field` with the field file path and sha256
configs/gnc/gnc.yaml       fdir block
```

Order of work, each step a commit with the full suite run first and `docs/gnc_7d_progress.md` kept
current:

1. View sweep (background, 4 h) while writing `view_field.py` and its tests; field validation.
2. `pnp_degraded.py` and its qualification on the sweep.
3. `fdir.py` (burst, NIS, thruster), `attitude_knowledge.py`, wiring; tests per rule.
4. Rendered tuning 7000-7005 (about 4 hours), replay tuning, tag `phase7d-tuning`.
5. Monte Carlo and rendered verification from the clean tag (about 18 hours together).
6. C++ filter and SW-01 (can run alongside step 5 in a worktree).
7. `docs/gnc_7d_results.md`, end-of-7d review, then the Phase 7 report and the animation.

## 13. Known limits

- The view field is measured on the training renderer's images; the field says nothing about real
  imagery, as in 7c.
- The field is static in time: lighting enters only as per-frame draws within the 7c ranges.
- Eclipse is still avoided by timing.
- The chaser attitude model is stated, not from a datasheet.

## 14. Decisions requested

1. The view-field generator (section 3) as the Monte Carlo error model, with its validation rule.
2. The degraded measurement (4.2) with its qualification rule, and the hold-and-wait fallback.
3. The burst flag and the velocity-keeping restart (4.1); NAV-05 restated.
4. GNC-FDIR-03 at 5% (one-sided 95% upper bound) and GNC-FDIR-04.
5. The seed plan and costs of section 9, about 24 hours of compute in total.
6. A dependency-free C++17 filter (no Eigen).

## 15. Review of revision 1 (revision 2)

The project owner delegated this review to Claude ("you do the review without waiting for my
approval"). Revision 1's errors are corrected in the body above; this section records what changed
and why, so that revision 1's reasoning is not lost.

| # | Decision | Reason |
|---|---|---|
| 1 | **Approved**: the view field, with a per-run failure threshold instead of a fixed 0.5, and a validation that tests the 7c dropout views directly | Lighting is fixed per run and turns slowly, so a marginal view fails in some runs and not others; a fixed 0.5 would make every run at that view fail or none. Reproducing two particular dropouts as "longer than 20 s" depended on the approach's speed; the share at the recorded views tests the claim that matters |
| 2 | **Approved, changed**: the degraded measurement feeds the CW EKF only; the fallback waits up to 120 s | Revision 1 fed it to the MEKF too, which supplied the attitude: the correlation would be ignored and the MEKF made overconfident, the 7c failure again. At spin 0 the target is inertially fixed and the view turns at the orbit rate, 7.3 deg in 120 s, more than a field cell (4.5 deg) |
| 3 | **Changed**: the burst flag became a disagreement flag with arbitration against the MEKF's coasting prediction | Revision 1 skipped the MEKF position update whenever the CW EKF disagreed. In the 7b lock-out case the CW EKF is the wrong one; both filters would then coast and neither would recover. The arbitration separates the cases with a test each filter already has |
| 4 | **Approved**: NAV-05 restated, the 7a wording measured and reported beside it | The requirement's purpose is that outliers do not corrupt the estimate. Stopping position updates during a burst does that, while the MEKF's attitude channel still sees the frames. Re-wording a requirement is normally the owner's decision. It is taken here under the delegation, and the 7a figure stays on record, so the change can be reversed |
| 5 | **Changed**: GNC-FDIR-03 allows 4 false aborts in 200, not 5 | Arithmetic: the one-sided 95% upper bound is 4.5% at 4 and 5.2% at 5 |
| 6 | **Changed**: chaser attitude knowledge as a stated error process, not a filter | 60 arcsec at 13 m is 4 mm against a 0.2 m PnP error; a 6-state filter would be effort without a measurable effect |
| 7 | **Changed**: the NIS divergence bound is tuned after the MEKF refit | 7c's NIS sat at 0.2-0.45 against an expected 6; a bound fixed before the refit would be untested against the NIS the refit produces |
| 8 | **Approved**: dependency-free C++17 | No Eigen on this machine; 18 x 18 fixed matrices do not need it, and no install keeps the build reproducible |

Errors of revision 1 corrected in the body: the sweep's cost was 4 h (it is about 2 h at the 7c per-frame
cost); the Monte Carlo count was 1050 (it is 850) and its cost 3 h on a wrong per-run figure (about 4 h);
the Monte Carlo seeds 7100-8099 overlapped the rendered verification seeds and the sweep seeds
(now 10000-10849); the prediction-seeded PnP is the frozen numpy `refine_pose`, not a new solver.

Findings that stay open for the end-of-7d review:

1. The field cannot produce PnP flips (section 11 item 3): flip aborts are measured on the
   rendered set only, with 20 runs per spin. That is a weak test for a 1-in-24 event.
2. The disagreement arbitration relies on the MEKF's coasting position over a burst of up to 30 s.
   Its velocity knowledge is worse than the CW EKF's, so a long burst could drift it beyond the 99%
   gate and make a burst look like "CW wrong". The tuning seeds measure how long the MEKF coasting
   prediction stays usable.

## 16. Changes found while implementing (revision 3)

1. **Latch valves (assumption added).** With the thruster stuck on and no way to stop it, the first
   simulation (7a scenario, perfect navigation, thruster 5 stuck on at 300 s) isolated the fault in
   1.2 s and aborted, but the stuck thruster and its counter-thruster kept firing: 1.85 m/s of delta-v
   in 400 s, and without end after the abort. A cold-gas system has latch valves; the note now assumes
   one per thruster (stated, not from a datasheet). After isolation the valve is closed and the run
   continues with eleven thrusters. The same case then reached HOLD with 0.43 m/s in total. During
   the 1.2 s before isolation the 0.5 N m fault torque turned the camera 4.75 deg off target:
   GNC-CTL-01's 2 deg is exceeded for about 2 s in a fault case, which the fault set reports.
2. **A stuck-off thruster that is barely used is not seen.** Thruster 4 stuck off at 300 s was never
   isolated: the approach commands it at a few tens of mN, under the torque channel's detection level
   (6 sigma of 0.005 N m at 0.5 m is 0.06 N). The closed loop absorbed the missing thrust and the run
   reached HOLD with the nominal hold error. GNC-FDIR-04 is worded accordingly (section 10).
3. **Opposite thrusters have opposite columns** (section 4.5): isolation compares predicted fault
   sizes on a window wholly after the onset, one window after detection.
4. **The disagreement flag deadlocked in revision 2's form.** It kept every MEKF position update out
   while set and cleared only on frames both filters accepted. On a synthetic spin-2 run the MEKF
   then drifted, rejected frames and the flag never cleared. The CW EKF is now the arbiter while the
   flag is set: it sees every solved frame. The MEKF uses the position rows of frames the CW EKF
   accepts, and the flag clears after 10 of them. With the rule on, the synthetic run matches the
   run without it (HOLD, hold error 0.094 against 0.095 m, NEES 7.10 against 7.10).
5. **Thruster misalignment exposed the MEKF's known input.** The MEKF's acceleration of r_C used the
   chaser's angular acceleration from the commanded torque. At 13 m, a 1% torque error in a slew gives
   millimetres per second squared. With 0.5 deg or 2 deg of misalignment the synthetic run aborted on
   measurement rejection 6-12 s into APPROACH. A torque-disturbance observer now adds the low-passed
   (2 s) difference between the gyro-measured torque and the command (`nav.yaml:
   mekf.torque_observer_s`, set in the 7d scenarios, off for 7b and 7c). With it the 2 deg run
   reaches HOLD with pose NEES 6.97. Misalignment still raises the worst pointing error from 0.21 to
   1.63 deg (GNC-CTL-01's 2 deg: 1.2x), which the Monte Carlo measures.

## 17. The view field's validation (revision 4)

**The field and its fit.** The sweep (48 000 frames, 05:18-07:10 UTC) agrees with 7c per frame:
boresight RMS 1.34-1.53% of range, gross 1.0-1.2%, raw NEES median 2.2-3.3. Nearly every unsolved
frame has exactly 4-5 confident keypoints: 3.0 of the 3.5% at 13 m. The 7c tuning logs predate the
true-pose columns, so the generator's white share and tau were fitted on the roll-invariant
components (attitude in B, boresight) with the field averaged over roll: white share 4.6%, tau 15.9 s.

**First validation (revision 3 generator): fail.** The held-out time structure passed in every set,
but dropouts were far too long (p90 711 s at spin 0, 44 s at spin 2). The share criterion failed as
well: the sweep's no-solution share at the views where 6104 and 6107 lost the solution is 0.37, not
>= 0.5. **The hypothesis behind the criterion is wrong.** Whether a frame fails depends on the view
*and* the lighting, which the sweep drew afresh per frame. With a failure threshold fixed per run, a
static marginal view failed for the whole run.

**Revision 4 generator.** The thresholds vary in time: u = Phi(z), z a unit Gauss-Markov process of time
constant tau_u. tau_u was fitted on the 7c tuning runs only, by a rule fixed before it ran (the generated
dropout p90 closest in log ratio to the rendered one, 2.8 s): **tau_u = 10 s** (3.0 s generated).

**Second validation, same acceptance rule: fail in two of three sets.** This is the second look at the
held-out data. It validates the error model, not the GNC, but it is stated here:

| Set | tau (rendered / model) | correlated fraction | dropout p90 | longest dropout | verdict |
|---|---|---|---|---|---|
| spin 0 | 30 (grid end) / 12.3 s | 0.96 / 0.94 | 0.6 / 2.9 s | 38.4 / 12.2 s | tau and p90 fail |
| spin 2 | 10.8 / 13.6 s | 0.88 / 0.95 | 6.0 / 5.1 s | 23.1 / 26.9 s | pass |
| back-lit | 11.2 / 12.0 s | 0.98 / 0.94 | 10.2 / 3.5 s | 28.3 / 24.8 s | p90 fails |

**Decision (review, delegated).** The generator is used for the Monte Carlo as it is; it is not
iterated against the held-out runs again. It reproduces the per-frame errors, their time structure in
every set, and every statistic at 2 deg/s. It does not reproduce the dropout length distribution at
spin 0 (too many short dropouts, too few long ones) or back-lit (too few long ones). The Monte Carlo rows
that depend on dropouts (GNC-FDIR-03, the vision-loss outcomes) are therefore marked **not validated at
spin 0 and back-lit**. GNC-FDIR-03 is judged on the Monte Carlo and the rendered verification set
together, and the results state which set each conclusion rests on.

**Degraded measurement: qualified.** 987 sweep frames with 4-5 confident keypoints (985 with 5), filter
attitude error 2.5 deg: mean NEES 2.84 (R conservative), boresight RMS 2.0% and lateral 0.34% of range.
All three acceptance limits are met (>= 500 frames, NEES <= 6, boresight <= 3%), so the degraded mode stays in.

## 18. The rendered tuning runs and the rejection rule (revision 5)

**Tuning runs 7000-7005** (06c1704, 07:12-10:29 UTC, the Phase 5 MEKF model, no NIS bound yet): 4 of
6 reach HOLD, no keep-out entry. **Two spin-2 runs abort on measurement rejection** (15 solved frames
rejected in a row), both in the case section 4 meant to fix:

| Run | When | What the frames were | Gate | Afterwards |
|---|---|---|---|---|
| 7005 | APPROACH, 13.0 m, 920.6 s | a gross burst of 28 frames (2.8 s): range 1.07-1.27 m (8-10%) long, attitude within 3 deg | MEKF rejects all 28 (correct, GNC-NAV-05); the CW EKF never sees them | 2.4% gross after it, all short |
| 7003 | HOLD, 13.0 m, 1066.4 s | ordinary frames ("ok"): a step of the slow error, boresight 0.5 to 0.25 m, attitude by 4 deg | the MEKF rejects 14 of 16; the CW EKF never sees them | the same error regime, all ordinary |

7005 is the rule doing exactly what 7a built it for, on a burst that does no harm if it is coasted
through. 7003 is section 5's problem (the Phase 5 model is overconfident on slow errors), which the
refit addresses; the replay checks whether the refitted MEKF accepts those frames. The 7c tuning logs
show the same: gross runs of 136 and 200 frames (6003, 6004) that the 7c MEKF accepted. A gate that
keeps them out (7d) turns every such run longer than 1.5 s into an abort. Measured on the twelve
tuning runs, the rejection rule and GNC-NAV-05 cannot both hold.

**Why the rule exists.** 7a 9.2 and 7b: the abort at 15 frames comes before the MEKF restart at 20, so a
long same-error fault ends in an abort and is never adopted. The restart re-initialises *both* filters
from the start-up frames (`navigation.start_filters`). That is the adoption path, and the abort only
outruns it.

**Change (decided here on the tuning runs; the held-out sets have not been run).**

1. **Guarded MEKF restart** (FDIR runs). After 20 rejections the MEKF restarts from three agreeing
   frames as before, but it is started only if the third frame's position passes the 3-dof 99% gate
   (11.34) against the CW EKF's predicted position, with covariance P_cw + R_pos. The CW EKF is not
   re-initialised; it keeps coasting on the known input. This is the mirror of the CW EKF restart rule of
   4.1 (restart only on frames that agree with the other filter's coasting prediction). A fault or burst
   that disagrees with the coasted CW estimate can no longer be adopted, whatever its length.
2. **Measurement rejection no longer aborts** (FDIR runs; `vision_reject_frames: null`). With the
   adoption path closed, the rule has nothing left to protect. Rejected frames already count as frames
   without an accepted solution, so the vision-loss rule (30 s, 7c) bounds the coast. A fault longer than
   30 s ends in a vision-loss abort on the CW estimate, coasted as in any dropout.
3. **The NIS window takes accepted frames only.** Section 4.4 says a burst cannot trigger the window,
   but the code fed it every solved frame's NIS, so a rejected burst (NIS in the hundreds) would. The
   window now takes the NIS of frames the MEKF accepted. It is the detector for divergence the gate does
   not see (a filter that accepts frames but with persistently high NIS). Rejected frames are covered by
   items 1 and 2.

**What this costs.** The 7b long-fault model (20 frames, one fixed wrong pose) no longer aborts: it is
rejected, coasted through, and the restart waits for frames that agree with the CW EKF. Its expected
outcome changes from ABORT to HOLD with no fault frame accepted. The NIS-bound rule of 4.4 required
detecting this fault within 10 s. The fault no longer reaches the window (item 3), so that condition is
dropped. The bound is the smallest with no trigger in any tuning run, and the window's only
demonstrated detection is its unit test. GNC-FDIR-01's NIS part is verified for timing only: the burn
starts at most 2 s after the flag, on the pre-window estimate. A real fault in HOLD now means up to 30 s
of coasting instead of 1.5 s. 7c accepted the same coast for dropouts (vision-loss rule, CW error growth
in the 7c note).

**Found while testing: the guard checks position only.** A fault that keeps the position (the gross
kind's 180 deg flip) passes the CW gate. The MEKF therefore restarts onto it after the 20 rejections
and carries the flipped attitude until the flip ends, then rejects, restarts and recovers. The CW
position estimate is never pulled (test: under 0.5 m throughout a 40 s flip, no abort). The CW EKF has
no attitude, and a guard on the MEKF's own coasted attitude would block the recovery from an overconfident
MEKF (7003). So the Phase 5 known limit stays for attitude, where safety does not depend on it, and
is closed for position. `tests/test_guarded_restart.py`.

**Checks.**
- Unit tests for each item.
- A synthetic run of the 7b long fault (20 frames), and one of 400 frames, with the 7d logic. Expected:
  - 20 frames: HOLD with no fault frame accepted.
  - 400 frames: a vision-loss abort at 30 s with no fault frame accepted.
- The six rendered tuning seeds are run again with the revised logic and the refitted MEKF before the tag.
  The NIS bound is set on those reruns and the 7d synthetic tuning seeds (7010-7049). The 7c and 7d
  tuning rows above stay in the results as they are.

**Monte Carlo fault set with the 7b fault model** (section 7, "burst fault"). The view-field generator
did not take scripted events. It now injects the scenario's long fault on solved frames
(`view_field.generate`); the 7b model's random 5-10 frame bursts stay off because the field has its own
gross frames. The set is `scenario_7d_mc_fault_long`: the 7b long fault (30 deg and 5% of range, fixed,
20 frames, 60 s into HOLD) on the spin-2 Monte Carlo scenario, 50 seeds. Expected outcome with revision
5: HOLD, no fault frame accepted. Reported as a GNC-NAV-05 row of the fault set.

**NIS bound tool** (`gnc/nis_bound_7d.py`): the 4.4 rule over the rendered reruns and the synthetic
tuning sets. It takes the largest pre-abort mean over 50 accepted frames, rounded up to 0.1.

## 19. The synthetic tuning runs and the thruster faults (revision 6)

**Synthetic tuning runs at b7395c8** (revision 5, chain 11:15-14:01 UTC on 15 Nov): spin 0 10/10 and
spin 2 10/10 HOLD, back-lit 9/10, stuck-on 4/5 and stuck-off 1/5 HOLD; every other run is a vision-loss
abort, none with a keep-out entry. The six rendered reruns (7000-7005) all reach HOLD, 7003 and 7005
included (hold error 0.09-0.29 m, steady pointing 0.9-2.2 deg). Three findings, all on the tuning seeds.

**1. False thruster isolation from the misalignment (fixed).** Five runs isolated a healthy thruster at the
start of APPROACH, before any fault: back-lit 7030, 7032, 7036 (no fault injected) and stuck-off 7045,
7049 (minutes before the onset). The valve of a good thruster was closed and the injected fault then went
unseen. Replaying 7032, the 1 s mean torque residual reached 9.7 sigma on one axis, all of it from the 2 deg
misalignment of the dispersion at about 1.5 N of total thrust; without the misalignment the residual stays
under 3.8 sigma. The monitor's scatter was sized on sensor noise alone, while the misalignment error is
static and proportional to thrust, so it does not average down. The fix adds it to the per-axis 1 sigma
of each window:

    sigma_k^2 = sigma_0,k^2 + delta^2 sum_i f_i^2 [G_i G_i^T]_kk,    G_i = [-[d_i]x ; -[p_i]x [d_i]x]

with f_i the window's mean commanded thrust, d_i and p_i the thruster direction and position, and
delta = 2 deg (the alignment budget, `fdir.thrusters.misalignment_sigma_deg`). Isolation uses the same
sigma. On 7030, 7032 and 7049 replayed to 400 s the largest residual is then 3.7 sigma (threshold 6). A
stuck-off thruster carrying a real share of the thrust is still isolated (test). The threshold can only
rise, so runs that never crossed the old one are unchanged; the six rendered reruns had no detection.

**2. Eleven thrusters cannot hold (decision changed).** Section 4.5 (revision 3) closed the valve and flew
on with eleven thrusters, with no abort. The stuck-on runs that reached HOLD did not hold: 7042 drifted
9.3 m with 10.8 deg pointing error and 505 corridor-violation samples, 7043 1.2 m and 5.9 deg, 7044 0.77 m
and 2.7 deg (GNC-GUI-02 0.5 m, GNC-CTL-01 2 deg). The allocation residual stayed at about 1.7 after
isolation. The reason is the layout: each of the twelve thrusters is the only one with its pair of force
sign and torque sign (thruster 5: +F_y with +T_x). With any one removed, a linear program over
non-negative thrusts finds exactly one pure force direction and one pure torque sign with no solution
(test, all twelve cases). Attitude and hold position cannot both be kept, whatever the gains.

Decision: **an isolated thruster fault aborts** (`fdir.thrusters.abort_on_isolation`,
`fdir.aborts_on_isolation`). The abort is requested in INIT, APPROACH and HOLD; in INIT it fires at APPROACH
entry, so no approach is started on eleven thrusters. The abort burn is flown on the eleven.
GNC-FDIR-04's "HOLD or a safe abort" now means a safe abort for every isolated fault, and an
undetected stuck-off ends in HOLD or vision loss (finding 3). Reaction wheels would restore pure torques
and with them the hold. They are proposed, not added (the attitude rule stays thruster-only).

The ten thruster-fault tuning seeds with revision 6 (rerun from the working tree, scratch runs, before
the tag):

| Seed | Fault (onset) | Revision 5 | Revision 6 | Min distance |
|---|---|---|---|---|
| 7040 | thruster 1 stuck on (873 s) | HOLD, 0.34 m | isolated 873.3 s, abort | 12.5 m |
| 7041 | 6 stuck on (940 s) | vision-loss abort | isolated 940.0 s, abort | 12.2 m |
| 7042 | 5 stuck on (794 s) | HOLD, drift 9.3 m, 10.8 deg | isolated 794.4 s, abort | 10.0 m |
| 7043 | 9 stuck on (275 s) | HOLD, 1.2 m, 5.9 deg | isolated 275.3 s, abort | 21.5 m |
| 7044 | 1 stuck on (489 s) | HOLD, 0.77 m, 2.7 deg | isolated 489.0 s, abort | 15.4 m |
| 7045 | 3 stuck off (523 s) | wrong thruster isolated at 207 s, vision-loss abort | isolated 941.4 s, abort | 12.6 m |
| 7046 | 3 stuck off (264 s) | never isolated, vision-loss abort | the same (finding 3) | 13.1 m |
| 7047 | 7 stuck off (567 s) | never isolated, vision-loss abort | the same (finding 3) | 13.6 m |
| 7048 | 9 stuck off (991 s) | HOLD, 1.0 m, 5.9 deg | isolated 1048.1 s, abort | 13.1 m |
| 7049 | 9 stuck off (455 s) | wrong thruster isolated at 171 s, vision-loss abort | isolated 982.1 s, abort | 13.6 m |

Every isolation is of the injected thruster, every run ends in an abort and none enters the keep-out
zone. A stuck-off thruster is isolated only once it is commanded: 7045 after 418 s and 7049 after 527 s,
each in the second after HOLD entry.

**Corridor (GNC-GUI-01) in 7046 and 7047.** Before their vision-loss abort, the truth left the 10 deg
corridor during APPROACH for 515 and 293 samples, by up to 11.0 and 10.8 deg. The chaser drifted 2-3 m
cross-track while the lagging estimate showed it inside. This is finding 3 again, and the fault set
reports it as a GNC-GUI-01 failure for an undetected stuck-off thruster.

**3. Unknown thrust drags both filters (limitation, not fixed).** The filters propagate on the commanded
thrust. Thrust that was not delivered and is not known shows up as unmodelled acceleration:

- an undetected stuck-off thruster, commanded below the detection level (7046, 7047): about 0.2 mm/s^2;
- the kick of a stuck-on thruster during the second before isolation (7041).

The CW EKF (q_v 3e-9) follows with a lag. 7046 reached 0.24 m of lateral error and 12.7 mm/s of
cross-track velocity error at 1000 s, against a lateral 1 sigma of about 0.016 m. It still passed its own
gate (NIS 2-4), because the correlated-error state absorbs part of the innovation. The MEKF, propagated the
same way, then rejected 20 frames. The guarded restart compares the next frames with the coasting CW EKF,
which by then had drifted further. Every clean frame was refused for 30 s, and the run aborted on vision
loss (min distance 13 m, no keep-out entry).

Tried and dropped: letting the CW EKF take the frames its own gate accepts while the MEKF is down. On 7041,
7046 and 7047 the CW gate refused the same frames (1400+ rejections each) and the outcome did not change.
The fault is in the input, not in the restart rule.

Proposed for after 7d, not added: propagate the CW EKF on the accelerometer's specific force with an
estimated bias state, so delivered thrust replaces commanded thrust. The accelerometer's residual bias
(1e-4 m/s^2 after calibration) is of the same size as the stuck-off deficit here, so the bias must be a
state; this is a filter change with its own tuning.

**Checks.** `tests/test_fdir_thrusters.py`: the misalignment Jacobian against a small rotation; the
variance model against 4000 misaligned draws (6%); no isolation under a sustained 1.5 N burn on 20
misaligned draws, where the sensor-only threshold isolates in at least 5; a stuck-off thruster at 0.5 N
still isolated; the abort policy; the twelve one-thruster-out linear programs.

**What is rerun before the tag.** The five synthetic tuning sets (7010-7049) with revision 6 and the
merged Monte Carlo scenarios. The NIS bound is set on those and the six rendered reruns. The rendered
reruns are not repeated, by the argument at the end of finding 1.

**Tuning runs with revision 6** (5fe2b6e, chain 08:05-08:13 UTC on 16 Nov, `tuning_7d_r6_syn_*`): spin 0
10/10, spin 2 10/10 and back-lit 10/10 HOLD, with no thruster isolation, no corridor or keep-out
violation, and steady hold error at most 0.35 m. Stuck on: 5/5 isolated and aborted. Stuck off: 3
isolated and aborted, 2 undetected (7046, 7047) with vision-loss aborts and the corridor overrun of
finding 3. Long fault (7050-7054, new): 5/5 HOLD, and no fault frame's position reached a filter. Every
abort is safe. These match the scratch reruns above.

**NIS bound** (4.4 rule, `gnc/nis_bound_7d.py` over `tuning_7d_r5_spin0/2` and the six r6 synthetic
sets): **13.7**. The largest window mean is 13.68, on stuck-on 7043 at t = 61 s in INIT, before its fault.
The largest in APPROACH or HOLD is 12.81 (spin 2, 7024, HOLD). INIT windows count, because the window's
flag latches and a flag raised in INIT aborts at APPROACH entry. The bound is in the 7d scenarios' fdir
override (nav.yaml stays null), and the Monte Carlo scenarios are regenerated with it. With nominal peaks
up to 12.8 the margin is thin. The held-out false-abort rate (GNC-FDIR-03) is the measure of it, and no
value is changed after those runs.

## 20. The held-out Monte Carlo at the tag, and two fixes (revision 7)

**What ran.** The held-out campaign started from the tag `phase7d-tuning` (d55c86c) at 08:25 UTC on
16 Nov. The Monte Carlo stage (seeds 10000-10849, 850 runs) finished at 10:37. The rendered
verification had just started when the review stopped it at 10:41, for the bug below. Its partial
outputs were deleted unread, so seeds 7500-7519 and 7600-7603 are still held out.

**The tag's Monte Carlo result (stands as the result of revision 6):**

| Set | Runs | HOLD | Aborts not scripted | GNC-FDIR-03 (95% upper) | Keep-out entries |
|---|---|---|---|---|---|
| spin 0 | 200 | 181 | 18 vision loss (1 run ends in INIT) | 13.1%: fail | 0 |
| spin 2 | 200 | 193 | 7 vision loss | 6.5%: fail | 0 |
| back-lit | 100 | 94 | 5 vision loss, 1 NIS divergence | 11.5%: fail | 1 (10488, 6.75 m) |
| stuck-on | 50 | 0 | 47 isolated in 1.10-1.20 s and aborted; 2 NIS-divergence aborts and 1 vision-loss abort before isolation | | 0 |
| stuck-off | 50 | 5 | 29 isolated (60-641 s after onset); 13 vision-loss aborts; 3 runs time out in INIT or APPROACH | | 1 (10510, 6.96 m) |
| long fault | 50 | 49 | 1 vision loss; no fault frame adopted | | 0 |

Other rows at the tag:
- GNC-GUI-02: the steady hold error exceeds 0.5 m in 9 of 468 nominal HOLD runs, up to 1.65 m.
- GNC-CTL-01: the steady pointing error exceeds 2 deg in 218 of 468 nominal HOLD runs, up to 11.9 deg.
- GNC-NAV-05: 73-84% of gross frames kept out, against 99%.

Item 5 of section 16 already expected misalignment to raise the pointing error, and the tuning runs
showed it: 9 of the 30 nominal r6 runs had a steady maximum above 2 deg (up to 4.4 deg). Section 19
reported the hold error and the violations but not this. That was a review miss, recorded here.

**Classes of the vision-loss aborts.** Each one was classified on the 300 frames before it.

- **A (bug):** no PnP solution, but a degraded position the CW EKF accepted on at least 150 frames.
  This covers 14 of 18 at spin 0, 4 of 7 at spin 2, 2 of 5 back-lit, 1 long fault and 2 abort-sweep runs.
- **B (filter divergence, the section 19 finding 3 mechanism without a fault):** solved frames that
  both filters rejected. This covers 4, 3 and 3 nominal runs and 12 stuck-off runs.

The back-lit keep-out entry (10488) is class B. The CW estimate's along-track error grew from 0.05 m
to 4.7 m in the 30 s before the abort, while every frame was rejected. The abort burn then started
from a position 4.7 m too far out, and the chaser came to 6.75 m. Neither fix below touches this.
It is the strongest argument for the section 19 proposal.

**Fix 1: degraded frames now count for the vision-loss rule (bug, class A).** Sections 4.2 and 4.6 say
that a degraded frame the CW EKF accepts counts as accepted. The code passed this flag on, but
`navigation.assemble` combined it with `meas.valid` with a logical AND. `meas.valid` is false for every
frame without a PnP solution, so degraded frames never reset the vision-loss count. The flag is now
used as it is (`tests/test_navigation.py`: a 40 s dropout covered by degraded positions keeps at least
90% of the estimates usable; before the fix, 0 of 400). Nothing else reads the flag (the mode
manager's missing and rejected counts, and the convergence check before the filters start).

**Fix 2: the abort burn on eleven thrusters (design flaw, keep-out entry in 10510).** Revision 6 flew
the abort burn on the eleven thrusters left after an isolation, without checking that they can
produce it. At the pointing attitude, +x_A is +z_H (the roll reference), +y_A is +x_H (radial), and +z_A, the boresight, is +y_H. With the linear
program of note 19 (non-negative thrusts, zero torque), per lost thruster:

| Lost | Pure force lost (H) | Nominal burn (0.060, 0.025, 0) | Radial part alone |
|---|---|---|---|
| 0, 1 | +z | feasible | feasible |
| 2, 3 | -z | feasible | feasible |
| 4, 5 | +x (radial) | **infeasible** | **infeasible** |
| 6, 7 | -x | feasible | feasible |
| 8, 9 | +y | infeasible | feasible |
| 10, 11 | -y | feasible in HOLD; in APPROACH when the closing speed exceeds 0.025 m/s, the braking part is infeasible | feasible |

In 10510 (thruster 5 stuck off, isolated in HOLD), the allocator delivered the along-track
+0.025 m/s, which points toward the target, and almost none of the radial 0.060. The chaser drifted
from 13.0 m to 6.96 m in 228 s. The CW trajectory of a pure +0.025 m/s along-track impulse from the
hold reaches the same distance.

Two CW facts set the rule. They are computed from the hold, before any new run:
- A pure +0.025 m/s along-track impulse comes to 5.88 m of the target.
- A radial-only departure (0.060, 0, 0) has no secular drift. The 7a envelope with its velocity
  errors gives a worst case of 0.44 m (`gnc/abort_envelope.evaluate`, rule failed).

The along-track part is therefore needed, and must be delivered with the radial part.

Rule (revision 7): when an abort starts with a thruster valved off, the burn's force direction is
checked with the same linear program, in four candidate attitudes, taken in this order:
1. the pointing attitude;
2. rolled 180 deg about the boresight, which keeps the camera on the target;
3. turned to face away from the target;
4. turned away and rolled.

The first attitude in which the burn is feasible becomes the attitude reference for the abort. The burn
waits until the attitude is within `abort.reorient_settle_deg` of that reference, at most
`abort.reorient_timeout_s` (5 deg and 120 s, set before any run). The roll swaps the signs of +x_A and +y_A in H, so it fixes the loss of 4
or 5 (radial) and of 10 or 11 while braking. The loss of 8 or 9 is along the boresight, so it needs the
turn: the camera loses the target during the abort, which is flown on the accelerometer after the
trigger anyway. The delta-v is the one commanded at the trigger. The CW drift during a wait of under
a minute is millimetres per second at most. `burn_start_delay_s` reports the wait. With no thruster
valved off, the abort is unchanged.

Checks:
- `tests/test_fdir_thrusters.py`: the attitude chosen per lost thruster at the hold matches the table.
- `tests/test_sim_7d_thrusters.py`: the 7a scenario with perfect navigation, and a thruster stuck on
  60 s after HOLD entry.
  - Thruster 5 without the rule: the abort spends about 2.4 m/s, never completes the burn (residual
    0.06 m/s) and comes to 9.8 m.
  - Thruster 5 with the rule: it rolls in 37 s, completes the burn on 0.057 m/s, and keeps 12.3 m.
  - Thruster 8 with the rule: it turns away and completes the burn on 0.061 m/s, against 0.34 m/s
    without the rule.
  - On the same trial, thruster 4 rolls and thruster 10 keeps the pointing attitude.

**What is not changed.**
- Class B, the filter divergence: the section 19 proposal (accelerometer-propagated CW EKF) stands.
- The NIS bound.
- The pointing (CTL-01): reaction wheels are proposed, as in section 19.
- The generator.

No parameter is changed on the strength of the held-out runs.

**What is rerun.**
1. The synthetic tuning sets 7010-7054, from the new commit, as a regression check. The NIS bound
   rule is applied to them and reported. The bound stays at 13.7 unless the rule gives more.
2. A new tag, `phase7d-tuning-r7`.
3. The held-out campaign on new Monte Carlo seeds 11000-11849, in the same set layout as section 9.
4. The rendered verification on 7500-7519 and 7600-7603, which have not been looked at.

The revision-6 Monte Carlo above is kept as that revision's result. The results file reports both.

**Tuning regression with revision 7** (a249e32, chain 11:17-11:25 UTC, `tuning_7d_r7_syn_*`): every one
of the 45 runs ends in the same mode, for the same reason, as with revision 6. The 30 nominal runs are
unchanged to the printed digit, because fix 1 changes nothing when no dropout reaches 30 s. Of the 9
isolated thruster faults:
- 4 abort in a new attitude: 7042 and 7044 rolled, 7048 and 7049 turned away.
- 7042 (thruster 5) now keeps 13.0 m, against 10.0 m.
- No run enters the keep-out zone.

7046 and 7047 keep their corridor overrun (finding 3 of section 19). The NIS-bound rule over these sets
and the rendered r5 reruns gives 13.7 again (largest window on 7043), so the bound is unchanged.

## 21. The held-out results of revision 7, and what is left (end of 7d)

The campaign ran from `phase7d-tuning-r7`: the Monte Carlo on 11000-11849, then the rendered
verification on 7500-7519 and 7600-7603. The figures and the end-of-7d review are in
`docs/gnc_7d_results.md`.

The two fixes of section 20 did what they were meant to do:
- No class-A abort is left.
- Every reoriented abort was safe.

The class-B divergence, which section 20 left unchanged, causes every remaining false abort and one
keep-out entry (11003). The review closes 7d on these results. It proposes revision 8 (an
accelerometer-propagated CW EKF with a restart on a rejection streak, an abort sized for the velocity
doubt, and an attitude check that includes the torque) for a later phase, with its own seeds. It is
not done here, because these held-out seeds have now been read.
