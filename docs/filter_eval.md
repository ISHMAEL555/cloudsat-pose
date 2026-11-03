# Filter evaluation

**On the tuning sequence, the plain 10 Hz filter is overconfident, and no variant improves attitude
over raw PnP.** The filter reduces position RMS by about 25% (0.173 m to 0.129 m) and adds omega and
velocity estimates, but its attitude RMS of 3.29 deg is no better than the raw 3.18 deg. Using one
measurement per second gives the most consistent filter (mean NEES 9.64 against 12), at a cost in
attitude RMS (3.71 deg), and is the recommended variant. The choice is still open.

The filter has not been run on `data/sequence/`, which stays the final test for Phase 6.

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

### The filter is correct on the noise it assumes

On simulated constant rates with white noise and the full R, mean NEES is within 1 of 12 and mean NIS
within 0.2 of 6, over 40 runs. So the inconsistency below comes from the data, not from the filter.

## Tuning rule

Each variant takes the grid point where the omega and velocity blocks, the states that process noise
drives directly, have a mean NEES closest to their 3 degrees of freedom. The rule looks at consistency
only, not at error size. The results are constants in `filter/run_filter.py`, and the script stops if
they no longer match.

- **q_omega:** the baseline's 1e-4 fits the truth. The rate changes by 0.104 rad/s over the 30 s, and a
  random walk needs about 1.2e-4 to do the same.
- **q_v:** the truth has no acceleration at all, so any q_v above zero only absorbs correlated PnP
  error. The three variants other than the baseline reach the grid's floor of 1e-8 with the velocity
  block still below 3, meaning they would be conservative on velocity at any q_v.

## Baseline: what NEES and NIS show

Overconfidence is clear, so step 3 was run. Mean NEES is 36.6 against 12, and the attitude and
position blocks are 15.0 and 12.3 against 3. Yet mean NIS is low, at 0.95 against 6.

Both follow from the same cause. The PnP error has a lag-1 correlation of 0.92, a time constant of
about 1.2 s, and the tumble makes the constant-omega model reliable only over a few seconds. So the
filter cannot average this error away, and its estimate follows it. The innovation then shows only the
fast part of the error, so NIS is small, while P shrinks as if the measurements were independent, so
NEES is large. NIS alone would have suggested the opposite problem. R being about 2.6 times too large
on this sequence (raw mean NEES 2.34 against 6) lowers NIS further.

The whitened innovations confirm this: their lag-1 autocorrelation is 0.80, where white noise would
stay within 0.11.

## Variants

The table and figures are below. All four use the same frames.

- **R inflated by (1 + rho) / (1 - rho) = 24, at 10 Hz:** NEES falls to 5.66, now on the conservative
  side, with attitude and omega blocks close to 3. Attitude RMS rises to 4.06 deg, as the filter follows
  the measurements more slowly. NIS falls to 0.11, so it no longer measures anything, and the gate is
  effectively off: an outlier must be about 4.9 times larger to be rejected. The factor stacks on an R
  that is already conservative here.
- **1 Hz, plain R:** mean NEES is 9.64 and 77.9% of frames are within the 95% bounds. The attitude block
  is still slightly high at 4.53, the omega block is 3.29, and the position and velocity blocks are
  conservative at 2.08 and 1.07. Mean NIS is 2.06. The gate stays meaningful, and R needs no ad hoc
  factor. It uses a tenth of the measurements. At 1 s the errors are still correlated (rho 0.475), and
  the whitened innovations show it, with a lag-1 of 0.43.
- **1 Hz, R inflated by 2.81:** similar to inflating at 10 Hz (NEES 5.67), with the highest attitude
  RMS (4.31 deg). It offers no advantage over plain 1 Hz here. This combination was added to the two
  variants requested, because rho at 1 s is not zero.

**Recommendation: 1 Hz with the plain R**, as the most consistent variant that keeps the gate working.
Its cost is attitude RMS, 3.71 deg against 3.29 deg for the baseline. If attitude accuracy matters
more than a trustworthy covariance, the baseline is better, and raw PnP is at least as good for
attitude alone.

## Cross terms of R

The full R is kept as instructed, and the check below shows what it does on this data. With the cross
terms dropped, attitude RMS is 3.14 deg at both q_v values, so q_v reaches attitude only through those
terms. They help when q_v is near zero (2.99 deg against 3.14 deg), which fits a position held by the
motion model letting a position innovation correct attitude. At the tuned baseline q_v they cost a
little (3.29 deg against 3.14 deg), and they improve NEES slightly (36.6 against 38.9).

## Limits of this evaluation

- **One short sequence:** with errors correlated out to about 2 s, the 24 s of statistics hold roughly
  12 independent stretches. A rough band on mean NEES is then 12 +/- 2.8, so differences between
  variants smaller than that are not firm. The 95% bounds in the figures apply to single frames.
- **The 1 Hz figures depend on which frames are kept:** over the ten possible starting frames, attitude
  RMS is 3.44 to 3.71 deg and position RMS 0.087 to 0.144 m. Attitude stays worse than the baseline at
  every start, but the baseline's position RMS (0.129 m) sits inside the 1 Hz range, so neither is
  clearly better on position.
- **The gate was not tested on real outliers:** the sequence has no gross PnP frames, and no variant
  rejected anything at its tuned noise. Unit tests cover the gate. At a far too small q_omega (1e-7), the
  filter rejected 93 measurements and reached about 12 deg RMS, so too little process noise can lock it
  out.
- **Normal lighting only:** like the final test, this sequence has no back-lit frames, and val showed
  those are where R is most underestimated.
- **The correlation used truth:** rho was measured against truth on the tuning sequence, and is now a
  fixed constant.
- **The tuning rule is a choice:** it targets consistency. The grid's lowest attitude RMS is 2.98 deg, at
  q_v near zero, which is still only 6% below raw PnP, and its NEES is far from consistent.

## Possible next steps

The filter's limit on attitude appears to be that omega follows Euler's equations and the PnP error is
slow. Two changes target that directly, and neither has been tried: propagating with the approximate
inertia in `blender/sequence.py`, and adding the correlated PnP error to the state as a first-order
Markov process.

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

| Measure | Raw PnP | Baseline (10 Hz) | R inflated (10 Hz) | 1 Hz | 1 Hz, R inflated |
|---|---|---|---|---|---|
| Factor on R | - | 1.00 | 24.00 | 1.00 | 2.81 |
| q_omega (rad^2/s^3) | - | 0.0001 | 3e-05 | 3e-05 | 3e-05 |
| q_v (m^2/s^3) | - | 3e-05 | 1e-08 | 1e-08 | 1e-08 |
| Attitude RMS (deg) | 3.18 | 3.29 | 4.06 | 3.71 | 4.31 |
| Attitude median (deg) | 2.95 | 3.19 | 4.08 | 3.45 | 4.10 |
| Attitude P95 (deg) | 5.03 | 5.07 | 5.34 | 5.24 | 5.86 |
| Omega RMS (deg/s) | - | 1.21 | 1.26 | 1.15 | 1.32 |
| Position RMS (m) | 0.173 | 0.129 | 0.127 | 0.119 | 0.129 |
| Position median (m) | 0.135 | 0.114 | 0.126 | 0.111 | 0.123 |
| Position P95 (m) | 0.294 | 0.207 | 0.175 | 0.169 | 0.182 |
| Velocity RMS (m/s) | - | 0.0224 | 0.0169 | 0.0152 | 0.0154 |
| Mean NEES (12 dof; raw: 6 dof) | 2.34 | 36.59 | 5.66 | 9.64 | 5.67 |
| Median NEES (chi-square(12): 11.34) | 1.82 | 27.68 | 5.44 | 8.02 | 5.83 |
| NEES within 95% bounds | - | 33.8% | 62.9% | 77.9% | 62.5% |
| Attitude block NEES (3 dof) | - | 14.96 | 2.74 | 4.53 | 2.68 |
| Omega block NEES (3 dof) | - | 2.81 | 3.12 | 3.29 | 3.22 |
| Position block NEES (3 dof) | - | 12.26 | 0.99 | 2.08 | 0.77 |
| Velocity block NEES (3 dof) | - | 3.41 | 0.64 | 1.07 | 0.46 |
| Mean NIS (6 dof) | - | 0.95 | 0.11 | 2.06 | 0.95 |
| Median NIS (chi-square(6): 5.35) | - | 0.81 | 0.09 | 1.70 | 0.71 |
| NIS within 95% bounds | - | 20.8% | 0.0% | 66.7% | 25.0% |
| Measurements used / offered | - | 298 / 298 | 298 / 298 | 28 / 28 | 28 / 28 |
| Gate rejections | - | 0 | 0 | 0 | 0 |
| NIS lag-1 autocorrelation | - | 0.44 (white: within 0.11) | 0.79 (white: within 0.11) | -0.03 (white: within 0.37) | 0.21 (white: within 0.37) |
| Whitened innovation lag-1 | - | 0.80 | 0.90 | 0.43 | 0.48 |

The whole grid's lowest attitude RMS, whatever its consistency: Baseline (10 Hz) 2.98 deg; R inflated (10 Hz) 2.98 deg; 1 Hz 3.27 deg; 1 Hz, R inflated 3.27 deg. Raw PnP: 3.18 deg.

### Cross terms of R

| Baseline with | Attitude RMS (deg) | Position RMS (m) | Mean NEES | Mean NIS |
|---|---|---|---|---|
| Full R | 3.29 | 0.129 | 36.59 | 0.95 |
| Cross terms dropped | 3.14 | 0.131 | 38.90 | 0.95 |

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
