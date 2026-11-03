# Filter evaluation

**The Gauss-Markov filter at 10 Hz goes to Phase 6.** On the tuning sequence, the filter gives a
consistent covariance, omega and velocity estimates, outlier rejection and coasting through gaps. It
does not improve attitude over raw PnP, because attitude accuracy is limited by time-correlated keypoint
errors.

| Measure, on frames from 6 s | Raw PnP | Plain filter, 10 Hz | 1 Hz | **Gauss-Markov, 10 Hz (chosen)** |
|---|---|---|---|---|
| Attitude RMS | 3.18 deg | 3.29 deg | 3.71 deg | **3.34 deg** |
| Position RMS | 0.173 m | 0.129 m | 0.119 m | **0.115 m** |
| Omega RMS | - | 1.21 deg/s | 1.15 deg/s | **1.00 deg/s** |
| Velocity RMS | - | 0.0224 m/s | 0.0152 m/s | **0.0169 m/s** |
| Mean NEES (target 12) | - | 36.6 | 9.64 | **10.61** |

A guard now protects the start and restarts the filter after a lock-out. One limit remains: a fault with
the same error for more than 2 s gets adopted, as described under the stress tests below.

All of this is on the tuning sequence. The one run on the final sequence is in `docs/final_results.md`: there, at a
slower tumble, the filter does improve attitude over raw PnP (1.84 deg against 2.27 deg).

## Tuning sequence

`data/sequence_tune/` is a new 30 s, 10 Hz tumble, kept apart from the final test:

| Setting | Tuning sequence | Final test (`data/sequence/`) |
|---|---|---|
| Seed | 20261 | 20260 |
| Length | 30 s | 60 s |
| Tumble rate | 9 deg/s | 6 deg/s |
| Range drift | -0.06 m/s (20.0 to 18.3 m) | Drawn, up to 0.03 m/s |

The faster tumble makes omega change more quickly, because d(omega)/dt grows with omega squared, so
q_omega tuned here should err on the large side for the final test. The default renderer arguments
still reproduce the final test's `truth.csv` to within its rounding (5e-11), and its files were not
changed.

## The filter

`filter/mekf.py` is one 12-state filter with error state (dalpha, domega, dr, dv) and a separate
global beta_BC. Omega and v are constant between frames, with random walks of density q_omega and
q_v. The transition matrix is exact for a constant omega estimate, and Q integrates the rate coupling.
The update uses the full 6 x 6 R, a 99% gate on the 6-dof NIS (16.81) and the Joseph form. Without a
valid measurement, the filter only propagates. It starts from the first valid PnP pose with P0 taken
from R, cross terms included, with sigma_omega = 20 deg/s and sigma_v = 1 m/s.

`filter/mekf_gm.py` adds six states for the PnP error c, with z = pose + c + v and c' = -c / tau + w.
The chosen settings are below.

### Convention check: no transform of R is needed

The PnP dtheta and the filter's dalpha are the same error:

| Property | PnP dtheta | Filter dalpha |
|---|---|---|
| Definition | [BC] = [I - tilde(dtheta)] [B^C] | [BC] = exp(-tilde(dalpha)) [B^C] |
| Frame | B^, the estimated body frame | B^ |
| Side | Left of [B^C] | Left of [B^C] |
| Sign | Rotation from estimate to truth | Rotation from estimate to truth |

So H has identity blocks, and R applies as it stands. `tests/test_mekf.py` checks this in three ways:

- A filter rotation step equals the PnP solver's own step.
- Over 1500 PnP solves of noisy pixels, the sample covariance of the filter's innovation matches
  sigma_px^2 (J^T J)^-1 in all 36 entries, including the cross terms.
- The same data expressed in the camera frame, or with the attitude sign flipped, fails that match.

The filter measures the attitude error exactly, while `pose_error` in `pose/pnp_ransac.py` is first
order. The difference is negligible here: raw mean NEES is 2.272 exact and 2.266 first order, over all
solved frames.

### Both filters are correct on the noise they assume

On simulated constant rates, each filter's mean NEES is within 1.5 of 12 and its mean NIS within 0.3 of
6, the plain filter with white noise and the full R, and the Gauss-Markov filter with the correlated
noise it models. So the inconsistency below comes from the data, not from the filters.

## Tuning rule

Each variant takes the grid point where the omega and velocity blocks, the states that process noise
drives directly, have a mean NEES closest to their 3 degrees of freedom. The rule looks at consistency
only, not at error size. The results are constants in `filter/run_filter.py`, and the script stops if
they no longer match.

- **q_omega:** the baseline's 1e-4 fits the truth. The rate changes by 0.104 rad/s over the 30 s, and a
  random walk needs about 1.2e-4 to do the same.
- **q_v:** the truth has no acceleration at all, so any q_v above zero only absorbs correlated PnP
  error. Every variant except the baseline reaches the grid's floor of 1e-8 with the velocity block
  still below 3, meaning it would be conservative on velocity at any q_v.

## Baseline: what NEES and NIS show

Overconfidence is clear in the plain filter. Mean NEES is 36.6 against 12, and the attitude and position
blocks are 15.0 and 12.3 against 3. Yet mean NIS is low, at 0.95 against 6.

Both follow from the same cause. The PnP error has a lag-1 correlation of 0.92, and falls to 1/e in
about 1.2 s. The tumble makes the constant-omega model reliable only over a few seconds, so the filter
cannot average this error away, and its estimate follows it. The innovation then shows only the fast
part of the error, so NIS is small, while P shrinks as if the measurements were independent, so NEES is
large. NIS alone would have suggested the opposite problem. R being about 2.6 times too large on this
sequence (raw mean NEES 2.34 against 6) lowers NIS further.

## Variants

The table and figures are below. All use the same frames.

- **R inflated by (1 + rho) / (1 - rho) = 24, at 10 Hz:** NEES falls to 5.66, now on the conservative
  side. Attitude RMS rises to 4.06 deg. NIS falls to 0.11, and an outlier must be about 4.9 times larger
  to be rejected, so the gate is effectively off.
- **1 Hz, plain R:** mean NEES is 9.64, at the cost of attitude RMS (3.71 deg), and it uses a tenth of
  the measurements. Its figures depend on which frames are kept: over the ten possible starts, attitude
  RMS is 3.44 to 3.71 deg and position RMS 0.087 to 0.144 m.
- **1 Hz, R inflated by 2.81:** similar to inflating at 10 Hz, with the highest attitude RMS (4.31 deg).
- **Gauss-Markov, 10 Hz (chosen):** see the next section.

## The Gauss-Markov attempt

The acceptance test was set before the attempt: mean NEES within 12 +/- 3 and attitude RMS no worse
than the 1 Hz variant's 3.71 deg. **It passes, with mean NEES 10.61 and attitude RMS 3.34 deg**, and it
also has the lowest position and omega RMS of all the variants. The attempt took well under the one
hour allowed.

| Setting | Value | Where it comes from |
|---|---|---|
| tau | 1.3 s | The time for the raw errors' correlation to fall to 1/e, measured at 1.24 s |
| Correlated part of R | 0.4 R | The real error variance against R: raw mean NEES / 6 = 0.39 |
| White part of R | 0.6 R | The rest, so the total stays the plain R |
| q_omega, q_v | 3e-5, 1e-8 | The tuning rule above |

Three things about these settings should be known:

- **tau differs from the planned 2 s.** The planned value came from a rough reading of the correlation;
  the measured value is about 1.3 s. A tau of 2 s with the same fraction also passes (NEES 9.43, attitude
  3.47 deg).
- **"Variance from R, plain R" is read as a split that keeps the total at R.** The other reading,
  correlated R plus white R, makes the total 2 R. It fails (NEES 6.26, attitude 3.82 deg), and it failed
  at every point of the q grid.
- **The fraction was found after looking.** A first scan with a fraction of 0.5 and above barely passed.
  Taking the fraction from the raw errors came from studying that scan, so it was not fixed in advance.
  The same sequence chose it and tested it. The passing region is broad, though: 8 of the 9 nearby
  settings of tau and fraction pass, in the sensitivity table below.

Not everything is consistent. The mean of 10.61 hides an attitude block at 5.57 (slightly overconfident)
against position and velocity blocks at 2.73 and 1.91. Mean NIS is low at 0.65, with only 9.6% of frames
within its 95% bounds, because the white 0.6 R is larger than the real white noise. So NIS cannot serve
as a live consistency monitor. The whitened innovations are still correlated (lag-1 0.60).

## Stress tests

### Gate test

With about 3% gross measurements, half 180 degree flips and half 30 degrees off plus 1 m, **the gate
catches every one, with no false alarms, and the RMS stays at its clean value.** Without the gate,
attitude RMS more than doubles, to 7.74 deg. Below about 10 degrees, detection falls away (96% at 10 deg,
23% at 5 deg), but those errors hardly change the RMS (3.36 deg against 3.34 deg with 5 deg errors). The
1 Hz variant detects less at 10 deg (50%), since a second of coasting widens its S.

### Guard

Before the guard, a gross first measurement locked the filter out for the whole run, at about 123 deg
attitude RMS, because P0 is small around the wrong pose and the gate rejects everything after it.
`filter/guard.py` adds two things:

- **Start-up check:** the filter starts only after 3 consecutive PnP solutions agree. The first two,
  extrapolated with constant omega and velocity, must predict the third within 10 deg and 0.3 m. The
  filter starts from the third.
- **Restart:** after N gate rejections in a row, it searches with the same check while the old state
  coasts. Every start and restart is logged.

The results, on the tuning sequence (tables below):

| Fault | Recovery | Attitude RMS, guard | Attitude RMS, gate alone |
|---|---|---|---|
| None | - | 3.34 deg | 3.34 deg |
| Gross first frame | 0.2 s | 3.33 deg | 124.71 deg |
| First 3 frames, same error | 2.7 s | 3.37 deg | 132.91 deg |
| Run of 5, either kind | 0 s | 3.34 deg | 3.34 deg |
| Run of 15, either kind | 0 s | 3.37 deg | 3.37 deg |
| Run of 30, errors drawn apart | 0 s, worst 1.5 s | 3.73 deg | 3.54 deg |
| Run of 30, same error | 2.2 s, worst 3.8 s | 11.42 deg | 3.54 deg |
| 3% random | - | 3.34 deg | 3.34 deg |

**N is 20 (2 s), not the starting 10.** With N = 10, a 15-frame fault with one same error triggers a
restart in the middle of the fault, and the filter adopts the wrong pose: attitude RMS 8.46 deg, against
3.37 deg with N = 20. The cost is a slower escape from a real lock-out, 2.7 s against 1.9 s. The lengths
tested influenced this choice, so it is only as good as they are representative; no real fault lengths are
available.

Three limits remain:

- **A fault with the same error for more than 2 s gets adopted.** Agreeing wrong solutions pass the check,
  which cannot tell them from a real pose. The filter recovers 2.2 s after the fault ends, but in these
  runs the gate alone is better (3.54 deg), since it never adopts the fault. The guard pays off at the
  start and in lock-outs, not in the middle of a run.
- **The 0.3 m limit is tight.** Extrapolating range amplifies its noise, so 3.0% of clean triples fail the
  check. It costs little, because the check slides on: from any clean frame, it passes within 0.4 s.
- **A 180 degree flip in the middle frame can pass,** because two half turns cancel out. This is harmless
  for a clean third frame, since the filter starts from that one.

### Coasting

Over gaps up to 5 s, all components stay within their 3 sigma bounds at the end of the gap, mean NEES
stays near 11, and nothing is rejected when the measurements return. The state does degrade: attitude
error at the end of the gap grows from 4.25 deg after 1 s to 9.16 deg after 5 s. So coasting is honest
rather than accurate.

### What limits attitude

The test uses the true trajectory with synthetic noise of the real size. With white noise, the plain
filter cuts attitude RMS from 3.37 deg to 0.86 deg. With noise correlated at rho 0.92, it reaches only
2.67 deg, and the Gauss-Markov filter 2.26 deg. The motion model is the same in all of these, so
correlation, not the constant-omega model, is what holds attitude back. The keypoint pixel errors have
the same lag-1 correlation as the PnP errors (0.92), which points to the keypoints as the source.

**Correlation does not explain everything.** On the real errors, the same filters reach 3.29 and 3.34
deg, worse than the 2.67 and 2.26 deg on synthetic correlated noise. So the real errors hold something
a single time constant does not capture, which has not been investigated.

## Cross terms of R

The full R is kept as instructed, and the check below shows what it does on this data, for the plain
filter. With the cross terms dropped, attitude RMS is 3.14 deg at both q_v values, so q_v reaches attitude
only through those terms. They help when q_v is near zero (2.99 deg against 3.14 deg), which fits a
position held by the motion model letting a position innovation correct attitude. At q_v = 3e-5 they cost
a little (3.29 deg against 3.14 deg), and they improve NEES slightly (36.6 against 38.9).

## Limits of this evaluation

- **One short sequence:** with errors correlated out to about 2 s, the 24 s of statistics hold roughly 12
  independent stretches. A rough band on mean NEES is then 12 +/- 2.8, so the gap between 1 Hz (9.64) and
  Gauss-Markov (10.61) on NEES is not firm. Attitude RMS is 3.49 and 3.18 deg in the two halves, and NEES
  9.20 and 12.03.
- **The outliers are synthetic:** the sequence has no real gross PnP frames, and no variant rejected
  anything on the clean data.
- **Normal lighting only:** like the final test, this sequence has no back-lit frames, and val showed
  those are where R is most underestimated.
- **The correlation used truth:** tau, the fraction and rho were measured against truth on the tuning
  sequence, and are now fixed constants. The final test tumbles more slowly, so they may not carry over
  exactly.
- **The tuning rule is a choice:** it targets consistency. The grid's lowest attitude RMS is 2.98 deg,
  still only 6% below raw PnP, and it is not consistent there.

## Stress test tables

<!-- Generated by filter/stress_filter.py: start. -->

### Guard

Settings: agreement within 10 deg and 0.3 m, restart after 20 gate rejections in a row.

On the clean sequence, the 297 triples of solutions miss their prediction by at most 5.63 deg (P99 4.47) and 0.503 m (P99 0.417). 3.0% of them fail the check.

Clean run with the guard: started at 0.3 s, 0 restarts, attitude RMS 3.34 deg, position RMS 0.116 m, mean NEES 10.61, mean NIS 0.65, gate rejections 0.

Recovery is the time from the end of the fault until attitude error is within 10 deg and position error within 0.3 m, and stays there for 1 s. Over 30 random errors, median and worst.

| Scenario | N | Recovery (s) | Worst (s) | Restarts | Worst | Attitude RMS (deg) | Worst (deg) | Position RMS (m) | Gate alone: attitude RMS (deg) | Gate alone: recovery (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Gross first frame | 5 | 0.2 | 0.2 | 0 | 0 | 3.33 | 3.33 | 0.116 | 124.71 | never |
| Gross first frame | 10 | 0.2 | 0.2 | 0 | 0 | 3.33 | 3.33 | 0.116 | 124.71 | never |
| Gross first frame | 20 | 0.2 | 0.2 | 0 | 0 | 3.33 | 3.33 | 0.116 | 124.71 | never |
| First 3 frames, same error | 5 | 1.2 | 1.2 | 1 | 1 | 3.31 | 3.31 | 0.117 | 132.91 | never |
| First 3 frames, same error | 10 | 1.9 | 1.9 | 1 | 1 | 3.32 | 3.32 | 0.131 | 132.91 | never |
| First 3 frames, same error | 20 | 2.7 | 2.7 | 1 | 1 | 3.37 | 3.37 | 0.135 | 132.91 | never |
| Run of 5, errors drawn apart | 5 | 0.0 | 0.3 | 1 | 1 | 3.68 | 3.95 | 0.137 | 3.34 | 0.0 |
| Run of 5, errors drawn apart | 10 | 0.0 | 0.0 | 0 | 0 | 3.34 | 3.36 | 0.117 | 3.34 | 0.0 |
| Run of 5, errors drawn apart | 20 | 0.0 | 0.0 | 0 | 0 | 3.34 | 3.36 | 0.117 | 3.34 | 0.0 |
| Run of 5, same error | 5 | 0.0 | 0.3 | 1 | 1 | 3.68 | 3.95 | 0.137 | 3.34 | 0.0 |
| Run of 5, same error | 10 | 0.0 | 0.0 | 0 | 0 | 3.34 | 3.36 | 0.117 | 3.34 | 0.0 |
| Run of 5, same error | 20 | 0.0 | 0.0 | 0 | 0 | 3.34 | 3.36 | 0.117 | 3.34 | 0.0 |
| Run of 15, errors drawn apart | 5 | 0.0 | 1.6 | 1 | 1 | 3.68 | 4.00 | 0.131 | 3.37 | 0.0 |
| Run of 15, errors drawn apart | 10 | 0.0 | 1.6 | 1 | 1 | 3.68 | 4.00 | 0.131 | 3.37 | 0.0 |
| Run of 15, errors drawn apart | 20 | 0.0 | 0.0 | 0 | 0 | 3.37 | 3.48 | 0.118 | 3.37 | 0.0 |
| Run of 15, same error | 5 | 0.7 | 1.5 | 2 | 2 | 8.33 | 9.25 | 0.281 | 3.37 | 0.0 |
| Run of 15, same error | 10 | 1.2 | 2.9 | 2 | 2 | 8.46 | 10.42 | 0.281 | 3.37 | 0.0 |
| Run of 15, same error | 20 | 0.0 | 0.0 | 0 | 0 | 3.37 | 3.48 | 0.118 | 3.37 | 0.0 |
| Run of 30, errors drawn apart | 5 | 0.0 | 1.5 | 1 | 1 | 3.73 | 4.33 | 0.121 | 3.54 | 0.0 |
| Run of 30, errors drawn apart | 10 | 0.0 | 1.5 | 1 | 1 | 3.73 | 4.33 | 0.121 | 3.54 | 0.0 |
| Run of 30, errors drawn apart | 20 | 0.0 | 1.5 | 1 | 1 | 3.73 | 4.33 | 0.121 | 3.54 | 0.0 |
| Run of 30, same error | 5 | 0.7 | 2.3 | 2 | 2 | 11.28 | 12.55 | 0.374 | 3.54 | 0.0 |
| Run of 30, same error | 10 | 1.2 | 3.0 | 2 | 2 | 11.37 | 12.73 | 0.379 | 3.54 | 0.0 |
| Run of 30, same error | 20 | 2.2 | 3.8 | 2 | 2 | 11.42 | 13.71 | 0.376 | 3.54 | 0.0 |

The 3% random case with the guard, over 50 random sets:

| N | Detected by the gate | False alarms | Restarts, all sets | Attitude RMS (deg) | Worst (deg) | Position RMS (m) |
|---|---|---|---|---|---|---|
| 5 | 100.0% (448 of 448) | 0.0% (0 of 14347) | 0 | 3.34 | 3.35 | 0.116 |
| 10 | 100.0% (448 of 448) | 0.0% (0 of 14347) | 0 | 3.34 | 3.35 | 0.116 |
| 20 | 100.0% (448 of 448) | 0.0% (0 of 14347) | 0 | 3.34 | 3.35 | 0.116 |

### Gate, coasting and noise

Gate test over 50 random sets of outliers. RMS is the median over the sets, for frames from 6 s. Outliers keep their frame's R and exclude the first measurement.

| Variant | Outliers per run | Flips detected | 30 deg + 1 m detected | False alarms |
|---|---|---|---|---|
| Gauss-Markov (10 Hz) | 9 | 100.0% (227 of 227) | 100.0% (223 of 223) | 0.0% (0 of 14450) |
| 1 Hz | 1 | 100.0% (25 of 25) | 100.0% (25 of 25) | 0.0% (0 of 1350) |
| Baseline (10 Hz) | 9 | 100.0% (227 of 227) | 100.0% (223 of 223) | 0.0% (0 of 14450) |

| Variant | Case | Attitude RMS (deg) | Omega RMS (deg/s) | Position RMS (m) | Velocity RMS (m/s) | Worst set: attitude RMS (deg) |
|---|---|---|---|---|---|---|
| Gauss-Markov (10 Hz) | No outliers | 3.34 | 1.00 | 0.115 | 0.0169 | 3.34 |
| Gauss-Markov (10 Hz) | Gate on | 3.34 | 1.01 | 0.115 | 0.0169 | 3.36 |
| Gauss-Markov (10 Hz) | Gate off | 7.74 | 2.57 | 0.135 | 0.0195 | 12.15 |
| 1 Hz | No outliers | 3.71 | 1.15 | 0.119 | 0.0152 | 3.71 |
| 1 Hz | Gate on | 3.74 | 1.16 | 0.121 | 0.0152 | 3.89 |
| 1 Hz | Gate off | 12.93 | 2.70 | 0.185 | 0.0197 | 106.28 |
| Baseline (10 Hz) | No outliers | 3.29 | 1.21 | 0.129 | 0.0224 | 3.29 |
| Baseline (10 Hz) | Gate on | 3.30 | 1.20 | 0.128 | 0.0223 | 3.33 |
| Baseline (10 Hz) | Gate off | 8.22 | 4.72 | 0.137 | 0.0271 | 12.03 |

Detection by the size of an attitude-only error, over 20 random sets:

| Variant | Error (deg) | Detected | Attitude RMS, gate on (deg) |
|---|---|---|---|
| Gauss-Markov (10 Hz) | 2 | 0.0% (0 of 180) | 3.34 |
| Gauss-Markov (10 Hz) | 5 | 23.3% (42 of 180) | 3.36 |
| Gauss-Markov (10 Hz) | 10 | 95.6% (172 of 180) | 3.35 |
| Gauss-Markov (10 Hz) | 15 | 100.0% (180 of 180) | 3.35 |
| Gauss-Markov (10 Hz) | 20 | 100.0% (180 of 180) | 3.35 |
| 1 Hz | 2 | 0.0% (0 of 20) | 3.72 |
| 1 Hz | 5 | 5.0% (1 of 20) | 3.81 |
| 1 Hz | 10 | 50.0% (10 of 20) | 3.80 |
| 1 Hz | 15 | 85.0% (17 of 20) | 3.75 |
| 1 Hz | 20 | 95.0% (19 of 20) | 3.72 |

A gross first measurement, which starts the filter, over 10 random errors (median):

| Variant | First measurement | Later measurements rejected | Attitude RMS (deg) |
|---|---|---|---|
| Gauss-Markov (10 Hz) | 180 deg flip | 100% | 123.2 |
| Gauss-Markov (10 Hz) | 30 deg + 1 m | 100% | 121.5 |
| 1 Hz | 180 deg flip | 96% | 123.7 |
| 1 Hz | 30 deg + 1 m | 96% | 122.9 |

Coasting: each window starts at one of 8 to 24 s, every 2 s. Values are at the window's last frame.

| Variant | Gap (s) | Cases | Attitude error RMS (deg) | Largest (deg) | Omega error RMS (deg/s) | Position error RMS (m) | Components within 3 sigma | Mean NEES | Growth of attitude sigma | Rejected in the next 1 s |
|---|---|---|---|---|---|---|---|---|---|---|
| Gauss-Markov (10 Hz) | 1 | 9 | 4.25 | 5.86 | 1.20 | 0.127 | 100% | 11.6 | x1.3 | 0 |
| Gauss-Markov (10 Hz) | 2 | 9 | 5.21 | 6.88 | 1.39 | 0.144 | 100% | 11.1 | x1.7 | 0 |
| Gauss-Markov (10 Hz) | 5 | 9 | 9.16 | 10.40 | 1.99 | 0.196 | 100% | 10.8 | x3.1 | 0 |
| 1 Hz | 1 | 9 | 4.79 | 6.02 | 1.36 | 0.127 | 100% | 9.3 | x1.3 | 0 |
| 1 Hz | 2 | 9 | 5.87 | 7.08 | 1.55 | 0.142 | 100% | 9.1 | x1.6 | 0 |
| 1 Hz | 5 | 9 | 10.15 | 11.43 | 2.16 | 0.188 | 100% | 9.3 | x2.8 | 0 |

What limits attitude: synthetic noise on the true trajectory, covariance 0.4 R (the real size), mean of 20 runs.

| Noise | Filter | Raw attitude RMS (deg) | Filtered attitude RMS (deg) | Filtered position RMS (m) | Mean NEES |
|---|---|---|---|---|---|
| Correlated (rho 0.92) | Baseline (10 Hz) | 3.26 | 2.67 | 0.150 | 33.25 |
| Correlated (rho 0.92) | Gauss-Markov (10 Hz) | 3.26 | 2.26 | 0.136 | 9.06 |
| White | Baseline (10 Hz) | 3.37 | 0.86 | 0.036 | 2.72 |
| White | Gauss-Markov (10 Hz) | 3.37 | 1.28 | 0.041 | 2.04 |

Keypoint pixel errors: lag-1 correlation 0.92 on average over 20 coordinates seen often enough, from 0.71 to 0.97.

<!-- Generated by filter/stress_filter.py: end. -->

<!-- Generated by filter/run_filter.py below this line. -->

## Generated tables

All statistics cover frames from 6 s where the PnP solved, 240 of 300, so every column uses the same frames.

### The tuning sequence

| Property | Value |
|---|---|
| Frames solved | 299 of 300 |
| Range | 20.01 m to 18.27 m |
| Velocity | (-0.023, +0.024, -0.060) m/s |
| Tumble rate | 9.00 to 9.05 deg/s |
| RMS of d(omega)/dt | 0.0036 rad/s^2 |
| Raw PnP gross frames (> 10 deg or > 5% of range) | 0 |

### Correlation of the raw PnP errors

| Lag | dalpha x | dalpha y | dalpha z | dr x | dr y | dr z | Mean | (1 + rho) / (1 - rho) |
|---|---|---|---|---|---|---|---|---|
| 0.1 s | 0.94 | 0.91 | 0.94 | 0.94 | 0.90 | 0.89 | 0.920 | 23.93 |
| 0.2 s | 0.90 | 0.86 | 0.91 | 0.91 | 0.84 | 0.84 | 0.877 | 15.28 |
| 0.5 s | 0.76 | 0.67 | 0.83 | 0.79 | 0.66 | 0.69 | 0.734 | 6.51 |
| 1.0 s | 0.58 | 0.28 | 0.66 | 0.56 | 0.33 | 0.43 | 0.475 | 2.81 |
| 2.0 s | 0.28 | -0.02 | 0.38 | 0.25 | -0.30 | 0.04 | 0.107 | 1.24 |

### Raw PnP against the filter, and the variants

| Measure | Raw PnP | Baseline (10 Hz) | R inflated (10 Hz) | 1 Hz | 1 Hz, R inflated | Gauss-Markov (10 Hz) |
|---|---|---|---|---|---|---|
| Factor on R | - | 1.00 | 24.00 | 1.00 | 2.81 | 1.00 |
| q_omega (rad^2/s^3) | - | 0.0001 | 3e-05 | 3e-05 | 3e-05 | 3e-05 |
| q_v (m^2/s^3) | - | 3e-05 | 1e-08 | 1e-08 | 1e-08 | 1e-08 |
| Gauss-Markov tau (s), fraction of R | - | - | - | - | - | 1.3, 0.4 |
| Attitude RMS (deg) | 3.18 | 3.29 | 4.06 | 3.71 | 4.31 | 3.34 |
| Attitude median (deg) | 2.95 | 3.19 | 4.08 | 3.45 | 4.10 | 3.18 |
| Attitude P95 (deg) | 5.03 | 5.07 | 5.34 | 5.24 | 5.86 | 4.86 |
| Omega RMS (deg/s) | - | 1.21 | 1.26 | 1.15 | 1.32 | 1.00 |
| Position RMS (m) | 0.173 | 0.129 | 0.127 | 0.119 | 0.129 | 0.115 |
| Position median (m) | 0.135 | 0.114 | 0.126 | 0.111 | 0.123 | 0.111 |
| Position P95 (m) | 0.294 | 0.207 | 0.175 | 0.169 | 0.182 | 0.162 |
| Velocity RMS (m/s) | - | 0.0224 | 0.0169 | 0.0152 | 0.0154 | 0.0169 |
| Mean NEES (12 dof; raw: 6 dof) | 2.34 | 36.59 | 5.66 | 9.64 | 5.67 | 10.61 |
| Median NEES (chi-square(12): 11.34) | 1.82 | 27.68 | 5.44 | 8.02 | 5.83 | 8.45 |
| NEES within 95% bounds | - | 33.8% | 62.9% | 77.9% | 62.5% | 88.3% |
| Attitude block NEES (3 dof) | - | 14.96 | 2.74 | 4.53 | 2.68 | 5.57 |
| Omega block NEES (3 dof) | - | 2.81 | 3.12 | 3.29 | 3.22 | 3.16 |
| Position block NEES (3 dof) | - | 12.26 | 0.99 | 2.08 | 0.77 | 2.73 |
| Velocity block NEES (3 dof) | - | 3.41 | 0.64 | 1.07 | 0.46 | 1.91 |
| Mean NIS (6 dof) | - | 0.95 | 0.11 | 2.06 | 0.95 | 0.65 |
| Median NIS (chi-square(6): 5.35) | - | 0.81 | 0.09 | 1.70 | 0.71 | 0.50 |
| NIS within 95% bounds | - | 20.8% | 0.0% | 66.7% | 25.0% | 9.6% |
| Measurements used / offered | - | 298 / 298 | 298 / 298 | 28 / 28 | 28 / 28 | 298 / 298 |
| Gate rejections | - | 0 | 0 | 0 | 0 | 0 |
| NIS lag-1 autocorrelation | - | 0.44 (white: within 0.11) | 0.79 (white: within 0.11) | -0.03 (white: within 0.37) | 0.21 (white: within 0.37) | 0.30 (white: within 0.11) |
| Whitened innovation lag-1 | - | 0.80 | 0.90 | 0.43 | 0.48 | 0.60 |

The whole grid's lowest attitude RMS, whatever its consistency: Baseline (10 Hz) 2.98 deg; R inflated (10 Hz) 2.98 deg; 1 Hz 3.27 deg; 1 Hz, R inflated 3.27 deg; Gauss-Markov (10 Hz) 2.98 deg. Raw PnP: 3.18 deg.

### Cross terms of R

| Baseline with | Attitude RMS (deg) | Position RMS (m) | Mean NEES | Mean NIS |
|---|---|---|---|---|
| Full R | 3.29 | 0.129 | 36.59 | 0.95 |
| Cross terms dropped | 3.14 | 0.131 | 38.90 | 0.95 |

### Acceptance test for the Gauss-Markov filter

Mean NEES within 9 to 15, and attitude RMS at most 3.71 deg, the 1 Hz figure. Measured tau 1.24 s and fraction 0.390.

| tau (s) | Fraction of R | Attitude RMS (deg) | Position RMS (m) | Mean NEES | Mean NIS | Gate rejections | Passes |
|---|---|---|---|---|---|---|---|
| 1 | 0.3 | 3.20 | 0.113 | 13.93 | 0.67 | 0 | yes |
| 1 | 0.4 | 3.26 | 0.113 | 11.75 | 0.63 | 0 | yes |
| 1 | 0.5 | 3.33 | 0.114 | 10.33 | 0.61 | 0 | yes |
| 1.3 | 0.3 | 3.26 | 0.114 | 12.55 | 0.68 | 0 | yes |
| 1.3 | 0.4 | 3.34 | 0.115 | 10.61 | 0.65 | 0 | yes |
| 1.3 | 0.5 | 3.41 | 0.116 | 9.36 | 0.64 | 0 | yes |
| 2 | 0.3 | 3.37 | 0.118 | 11.07 | 0.74 | 0 | yes |
| 2 | 0.4 | 3.47 | 0.120 | 9.43 | 0.71 | 0 | yes |
| 2 | 0.5 | 3.55 | 0.122 | 8.38 | 0.70 | 0 | no |
| 1.3 | 1 + 1 white (total 2 R) | 3.82 | 0.122 | 6.26 | 0.34 | 0 | no |
| 2 | 1 + 1 white (total 2 R) | 4.00 | 0.131 | 5.78 | 0.37 | 0 | no |

The two halves of the statistics window:

| Variant | Attitude RMS, 6-18 s | Attitude RMS, 18-30 s | Position RMS, 6-18 s | Position RMS, 18-30 s | Mean NEES, 6-18 s | Mean NEES, 18-30 s |
|---|---|---|---|---|---|---|
| Baseline (10 Hz) | 3.28 | 3.31 | 0.116 | 0.140 | 36.12 | 37.07 |
| 1 Hz | 3.63 | 3.79 | 0.103 | 0.133 | 6.78 | 12.49 |
| Gauss-Markov (10 Hz) | 3.49 | 3.18 | 0.091 | 0.135 | 9.20 | 12.03 |

With a near-zero q_v (1e-08), where position is held by the motion model, so a position innovation can inform attitude:

| R | Attitude RMS (deg) | Position RMS (m) |
|---|---|---|
| Full R | 2.99 | 0.123 |
| Cross terms dropped | 3.14 | 0.125 |

### Which second of the 1 Hz measurements

The 1 Hz variant over the ten possible starting frames, same noise settings:

| Measure | Lowest | Highest |
|---|---|---|
| Attitude RMS (deg) | 3.44 | 3.71 |
| Position RMS (m) | 0.087 | 0.144 |
| Mean NEES | 8.37 | 9.71 |
| Mean NIS | 1.85 | 2.23 |
| Gate rejections | 0 | 0 |

### Tuning grid

Grid: q_omega 1e-06, 3e-06, 1e-05, 3e-05, 0.0001, 0.0003, 0.001; q_v 1e-08, 1e-06, 1e-05, 3e-05, 0.0001, 0.0003.

### Figures

**Baseline (10 Hz)**

![Baseline (10 Hz): errors with 3 sigma bounds](../results/figures/phase5/baseline_errors.png)

![Baseline (10 Hz): NEES, NIS and autocorrelation of the NIS](../results/figures/phase5/baseline_consistency.png)

**R inflated (10 Hz)**

![R inflated (10 Hz): errors with 3 sigma bounds](../results/figures/phase5/inflated_errors.png)

![R inflated (10 Hz): NEES, NIS and autocorrelation of the NIS](../results/figures/phase5/inflated_consistency.png)

**1 Hz**

![1 Hz: errors with 3 sigma bounds](../results/figures/phase5/decimated_errors.png)

![1 Hz: NEES, NIS and autocorrelation of the NIS](../results/figures/phase5/decimated_consistency.png)

**1 Hz, R inflated**

![1 Hz, R inflated: errors with 3 sigma bounds](../results/figures/phase5/decimated_inflated_errors.png)

![1 Hz, R inflated: NEES, NIS and autocorrelation of the NIS](../results/figures/phase5/decimated_inflated_consistency.png)

**Gauss-Markov (10 Hz)**

![Gauss-Markov (10 Hz): errors with 3 sigma bounds](../results/figures/phase5/gauss_markov_errors.png)

![Gauss-Markov (10 Hz): NEES, NIS and autocorrelation of the NIS](../results/figures/phase5/gauss_markov_consistency.png)
