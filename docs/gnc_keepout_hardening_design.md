# Keep-out monitor hardening: design note

Written 2026-12-08. Follows `gnc_keepout_monitor_design.md` and finding F-13. Branch `keepout-hardening`.
**Status: approved (section 4 as proposed). Tuned, threshold 8.4 m (section 8). Section 9 amends H-D4 before any held-out run. Held-out passed (section 10).**

## 1. What F-13 does not show

1. The modelled sensor reads the reference point; a real one reads the surface.
2. Losing the target (pointing) is not modelled.
3. The only injected error is a 6 m position step at the hold.
4. The unprotected design breached in 3 of 200 runs, too few to compare (one-sided p about 0.12).

## 2. How much nearer the surface is (computed from `model/edges_B.npz`)

Depth of the nearest point of the model ahead of the reference point, over 20,000 random viewing directions:
minimum 1.06 m, median 2.06 m, maximum 2.99 m. A sensor reporting its nearest return over the whole target reads
`range - depth`. (The 2.8 m in the earlier note was the half length of the solar array; 2.99 m is the figure to use.)

A threshold T on that reading has to meet both:

| Need | Bound |
|---|---|
| Fire by a true range of 8.8 m at every attitude | T >= 8.8 - 1.06 = 7.74 m |
| No abort in fault-free sets (closest true approach 12.4 m) | T < 12.4 - 2.99 = 9.4 m |
| No abort in the stuck-off set (closest 11.0 m) | T < 11.0 - 2.99 = 8.0 m |

So a threshold exists. The window is 1.7 m for fault-free runs and 0.26 m if the stuck-off runs must also stay quiet,
which is about the 3 sigma noise of the sensor (0.27 m).

## 3. Requirements (proposed)

| ID | Requirement |
|---|---|
| GNC-FDIR-14 | GNC-FDIR-10 holds for a sensor that reads the nearest surface, at any target attitude. |
| GNC-FDIR-15 | A sample is missing when the target is outside the sensor's field of view (true attitude). |
| GNC-FDIR-16 | No keep-out entry with the estimate forced too far, during the approach and at the hold. |

## 4. Decisions needed

| ID | Question | Proposal | Cost of the proposal |
|---|---|---|---|
| H-D1 | What does the sensor report? | Nearest return over a wide field of view (flash-lidar like): `range - depth(true attitude)` | Assumes a heavier sensor than a single beam. A single beam needs ray casting on the mesh. |
| H-D2 | Field of view | 10 deg half angle about the camera axis | An assumed figure, no data sheet behind it |
| H-D3 | Threshold | Largest of {7.8, 8.0, 8.4} m with no abort in fault-free tuning runs | May abort some stuck-off runs; counted and reported, those runs abort anyway |
| H-D4 | Injected errors | 6, 7 and 8 m, 60 s, started either at hold entry or when the true range first falls below 20 m | 6 arms |

## 5. Tests first

1. Depth equals the support of the edge points for known directions (axis-aligned cases).
2. Outside the field of view there is no sample; inside there is.
3. The monitor still takes no navigation input.
4. The approach-triggered error starts once, at the first step below the range.
5. Absent keys: the F-13 monitor and the default design are unchanged.

## 6. Criteria, to be fixed before any run

| ID | Criterion |
|---|---|
| KOH-01 | full test suite passes |
| KOH-02 | one commit, none dirty, both arms on the same new seeds |
| KOH-03 | fault-free sets: no monitor abort, no difference from the base arm |
| KOH-04 | forced-error arms in which the base enters the sphere in at least 20 of 200 runs: the monitor in none. At least one arm of each kind (approach, hold) must reach 20, else the criterion fails as untested |
| KOH-05 | every monitor abort ends its burn |

Smoke runs on throwaway seeds (29000 on) are allowed to check that an injection acts. They do not change criteria.

Size: about 900 tuning runs and (6 fault sets x 100 + 6 error arms x 200) x 2 = 3,600 held-out runs, about 14 hours.

## 7. Not covered

No real sensor data, no beam-level optics, no reflectivity or Sun blinding, no guard of the corridor. Real imagery
remains the larger gap of the project and needs a physical model with independent ground truth.

## 8. Tuning result

900 runs (spin 0, spin 2 and back-lit, 100 each per candidate, seeds 30000 on), commit 15ffa6c, none dirty,
tag `keepout-hard-tune-r1`.

| Threshold | Monitor aborts in 300 fault-free runs |
|---|---|
| 7.8 m | 0 |
| 8.0 m | 0 |
| 8.4 m | 0 |

By H-D3 the threshold is **8.4 m**. Closest true approach in the tuning runs: 12.43 m.

What this does and does not show:

- The tuning does not separate the candidates. With the closest approach at 12.4 m and a depth of at most 2.99 m,
  a healthy reading stays above about 9.4 m, so none was expected to fire. The rule picked the top of the set.
- 8.4 m is above the 8.0 m bound for the stuck-off set (section 2), so the monitor may abort some of those runs.
  H-D3 accepts this; the held-out campaign has to count them.

## 9. Amendment to H-D4, made before any held-out run (approved 2026-12-08)

The approach-phase error lasts **900 s**, not 60 s. The hold errors stay at 60 s. Criteria, seeds and run counts are
unchanged.

Reason: trial runs on throwaway seeds (29200 on), monitor off, 8 m error. In 60 s from 20 m the chaser is too slow
to reach the 7 m sphere, so KOH-04 would have failed as untested.

| Approach-phase error | Runs entering the sphere | Closest true approach |
|---|---|---|
| 60 s | 0 of 2 | 12.9 m |
| 300 s | 0 of 8 | 8.06 m |
| 900 s | 8 of 8 | 4.52 m |

The hold error as approved (8 m, 60 s) gave 8 of 8 entries. The 900 s figure was chosen on the unprotected design
only; no run of the monitor against it was looked at. 6 m and 7 m were not tried.

## 10. Held-out result

1,800 runs per arm on new seeds (31000 on), commit bf1b717, none dirty, tag `keepout-hard-heldout-r1`,
8 December 2026. Report: `results/gnc/koh_heldout.json` (not in git).

| ID | Result |
|---|---|
| KOH-01 | pass: 914 passed, 6 skipped for want of the model weights in the campaign checkout; the weight-dependent test files pass with the weights linked |
| KOH-02 | pass: one commit, none dirty, 1,800 runs in each arm on the same seeds |
| KOH-03 | pass: spin 0, spin 2 and back-lit: no monitor abort, no difference from the base arm |
| KOH-04 | pass: five error sets count (both kinds); the monitor arm enters the sphere in none |
| KOH-05 | pass: 1,200 monitor aborts, all burns ended |

Forced estimate error, 200 runs per set:

| Set | Base runs entering | Monitor runs entering | Base closest | Monitor closest |
|---|---|---|---|---|
| 6 m at the hold, 60 s | 4 (does not count) | 0 | 6.89 m | 8.02 m |
| 7 m at the hold, 60 s | 200 | 0 | 5.76 m | 7.31 m |
| 8 m at the hold, 60 s | 200 | 0 | 5.37 m | 7.51 m |
| 6 m in approach, 900 s | 187 | 0 | 6.33 m | 8.80 m |
| 7 m in approach, 900 s | 200 | 0 | 5.33 m | 8.85 m |
| 8 m in approach, 900 s | 200 | 0 | 4.35 m | 8.85 m |

In the six fault sets (stuck on, stuck off and scripted abort as well) all 600 runs are identical in both arms:
the possible aborts of stuck-off runs noted in section 8 did not happen. In the 6 m hold set the 32 runs with a
corridor violation in the base arm drop to 0.

Limits:

- The closest monitor run is 0.31 m outside the 7 m sphere (7 m at the hold).
- 16 of the 1,200 abort burns miss the 5 mm/s delivery bound against truth (worst 6.3 mm/s), all after a hold
  error. GNC-FDIR-05 is already open.
- The monitor aborts every run of every error set, including those the base arm would have flown without entering.
- The sensor is modelled: nearest return from the true geometry, assumed noise and field of view, no real data.
- The error is a clean outward offset on spin 0 only. The 900 s approach duration was chosen on the base arm
  (section 9), so those sets show what the monitor does with a long error, not how likely one is.
