# Independent keep-out monitor: design note

Written 2026-12-07. Risk R-13, recommendation in the office report section 16. Branch `keepout-monitor` (local,
no code until this note is approved). Status: **revision 3: tuned (R_trig 8.8 m) and held-out passed (section 10). Off by default.**

## 1. Problem

The abort trigger for a keep-out breach reads the navigation estimate (`gnc/mode_manager.py:136`,
`norm(nav.rho_H) < keep_out_radius_m`, 7 m). If the estimate is wrong while the chaser is close, a true breach passes
without an abort. The known way to get there: a measurement fault that lasts more than 2 s is adopted by the filter
(known limit, Phase 5). The abort then also starts late, because it is built from the same estimate.

## 2. Measurements (final Monte Carlo sets `mc_7f_*`, 850 runs, read only)

| Quantity | Result |
|---|---|
| Closest true approach in any run | 8.99 m (stuck-off); 11.8 to 12.7 m in the other sets. No run reached 7 m. |
| Filter range error, estimate minus truth | median 0.10 m, 99.9% 1.45 m, worst 5.49 m (spin 2) |
| Frames where the estimate is over 3 m too far | 201 of 9.3 million |
| Raw PnP range error | median 0.16 m, 99.9% 1.87 m, worst 22.7 m (outliers the gate removes) |
| Frames where raw PnP is over 3 m too far | 907 of 9.0 million, so a monitor on raw PnP is not better than the filter |
| Range from apparent size alone (model only, random attitude) | from 21% too near to 55% too far: at 9 m, 7.1 to 14.0 m |
| Hold point to keep-out radius | 13 m to 7 m, a 6 m margin; the worst filter error uses 5.5 m of it |

Reading: nothing in the finished campaigns shows a breach hidden by the filter, because none came near 7 m. The risk is
an untested tail, and the worst filter error is already close to the margin.

Distance the abort needs, from the configured limits (not yet checked against `gnc/abort_envelope.py`): closing
speed at most 0.15 m/s; detection delay 2 s gives 0.30 m; stopping at `u_max` 0.01 m/s^2 takes 0.15^2 / (2 x 0.01) =
1.1 m. The trigger radius is therefore at least 7 + 0.3 + 1.1 = 8.4 m before any sensor error. The closest fault-free
approach, 8.99 m, leaves 0.6 m for it. This is the main tension: a trigger high enough to be safe may fire in the
stuck-off runs.

## 3. Requirements (proposed)

| ID | Requirement |
|---|---|
| GNC-FDIR-10 | A breach of the trigger radius R_trig by an independent range measurement for k samples in a row starts the abort, whatever the navigation estimate says. |
| GNC-FDIR-11 | The monitor reads no navigation state: its input is its own measurement and its own error model. |
| GNC-FDIR-12 | No run of the existing fault-free sets aborts because of it. |
| GNC-FDIR-13 | With a navigation estimate forced 6 m too far for 60 s, no run enters the keep-out sphere (the case the monitor exists for). |

## 4. Open decision: which independent measurement

| Option | For | Against |
|---|---|---|
| A. A modelled laser rangefinder (range to the target, 1 Hz, own noise, dropout, sees the nearest surface) | Truly independent of camera and filter; simple rule | The vehicle has no such sensor today (camera, gyro, accelerometer); adds a sensor to the design, modelled only, so its error model is an assumption |
| B. Raw PnP range, not the filter | No new sensor | Same camera, same PnP faults; section 2 shows it is no better than the filter |
| C. Apparent size of the target | No new sensor; independent of PnP depth | Error -21% / +55% at unknown attitude; at 9 m it cannot tell 7 m from 14 m |

**Decided 2026-12-07: A, a modelled rangefinder** (your word). B and C do not meet GNC-FDIR-13 on the numbers above.

### 4.1 The sensor model (assumptions, not data)

| Item | Value | Note |
|---|---|---|
| Measures | range from the chaser to the target reference point | a real rangefinder sees the nearest surface, up to 2.8 m nearer; this model does not, see section 8 |
| Rate | 1 Hz, own seed | |
| Noise | 1 sigma = 0.05 m + 0.005 x range, white; constant bias drawn per run, 1 sigma 0.05 m | 0.09 m at 8.4 m |
| Dropout | 5% of samples missing, independent | a missing sample resets nothing and counts nothing |
| Outliers | 0.5% of samples read 30 m too far | tests that one sample cannot hide a breach, and that k in a row is needed to trigger |
| Truth use | only to generate the sample (KOM-D1) | |

## 4.2 Trigger rule fixed before any run

Abort when k = 3 consecutive valid samples read below R_trig. R_trig is the largest of {8.0, 8.4, 8.8} m that gives
**no** monitor abort in the fault-free tuning runs (spin 0, spin 2, back-lit, 100 new seeds each, seeds
26000-26299). If none of the three does, the monitor is not adopted and the result is reported. The worst-case
need from section 2 is 8.4 m plus 3 sigma (0.28 m) = 8.7 m, so 8.8 m is the safe value and 8.0 m is a known short
margin; the held-out KOM-05 shows what the chosen value buys.

## 4.3 Tuning result (tag keepout-tune-r1, 7 Dec 2026)

900 fault-free runs (3 radii x spin 0, spin 2, back-lit x 100 seeds, seeds 26000-26299), `results/gnc/kom_tuning.json`.
Monitor aborts: 0 at 8.0 m, 0 at 8.4 m, 0 at 8.8 m. By the rule in 4.2 the chosen radius is **R_trig = 8.8 m**.
Closest approach over all 900 runs: 12.46 m, so the fault-free runs never come near the trigger. This says only that
the monitor does not fire without a fault; what 8.8 m buys is decided by the held-out KOM-05, not yet run.

## 5. Decisions (if A)

| ID | Decision | Reason |
|---|---|---|
| KOM-D1 | Own sensor model in `gnc/`, seeded, parameters in `configs/gnc/*.yaml`; truth enters only to generate the measurement | GNC-FDIR-11; project rule on config |
| KOM-D2 | R_trig from {8.0, 8.4, 8.8} m and k = 3 by the rule in 4.2; no other tuning | no tuning after the criteria |
| KOM-D3 | The abort is the existing one, started from the estimate at that moment | no new manoeuvre |
| KOM-D4 | Configured by `gnc.fdir.keepout_monitor`; absent means off, so old scenarios reproduce | existing pattern |

## 6. Tests first

1. The monitor aborts on a measured range below R_trig for k samples, not for k - 1, and not for a single dropout.
2. It does not read `nav` (called with a navigation estimate that is wildly wrong; same output).
3. Fixed seed gives the same measurements; sensor noise has the configured sigma.
4. Mode manager: monitor on, estimate far, measurement near: ABORT with reason "keep-out monitor".
5. Absent key: no behaviour change (frozen baselines pass).

## 7. Held-out criteria (fixed before any run)

| ID | Criterion |
|---|---|
| KOM-01 | the full test suite passes, frozen baselines included |
| KOM-02 | spin 0, spin 2, back-lit, stuck-off, stuck-on, scripted abort on new seeds, both arms present, one commit, none dirty |
| KOM-03 | fault-free sets: no run differs from base except the monitor's own timings |
| KOM-04 | no keep-out entry; runs with a corridor violation not more than base in any set |
| KOM-05 | injected estimate error (GNC-FDIR-13, 6 m for 60 s, 200 runs): base enters the sphere in some runs, new in none |
| KOM-06 | every monitor abort burn ends; delivery against truth reported, not a criterion |

## 8. Limits

- The model ignores the target's size: a real rangefinder reads the nearest surface, up to 2.8 m nearer than the reference point, which would need a larger R_trig or a size correction.
- The sensor is modelled. The result is only as good as its error model, which no data supports yet.
- It guards the keep-out sphere only, not the corridor.
- R_trig is tied to this scenario's speeds and hold point.

## 9. Not done

Only what section 8 lists: a real rangefinder, a size correction, the corridor, and any use of the monitor in the default
design. It is off unless `gnc.fdir.keepout_monitor` is set.

## 10. Held-out result (tag keepout-heldout-r1, commit 2358407, 7 Dec 2026)

1600 runs, two arms on the same seeds 27000-27799, one commit, none dirty. `results/gnc/kom_heldout.json`.
New arm: `R_trig` 8.8 m, k = 3, sensor as in 4.1.

| ID | Result |
|---|---|
| KOM-01 | pass: 852 passed, 6 skipped at 2358407 |
| KOM-02 | pass: 7 sets, both arms, 800 runs each, one commit, none dirty |
| KOM-03 | pass: spin 0, spin 2 and back-lit differ in no run between arms (the other sets also: none) |
| KOM-04 | pass: no keep-out entry in any set but the forced-error one; corridor violations 0 in both arms of every other set |
| KOM-05 | pass: forced 6 m error for 60 s, 200 runs: base enters the sphere in 3 (closest 6.87 m), new in none (closest 7.42 m) |
| KOM-06 | pass: all 200 monitor aborts end their burn; delivery against truth median 1.3 mm/s, max 3.2 mm/s, none over the bound |

Monitor aborts: 0 in the six fault sets and the fault-free sets, 200 of 200 in the forced-error set. Corridor violations
in the forced-error set: base 37 runs, new 0.

Reading and limits of the result:
- The base arm enters the sphere in only 3 of 200 runs, so KOM-05 passes on a thin case. What the monitor adds beyond it
  is that the closest approach stays at 7.42 m, 0.42 m outside the keep-out radius, and 37 corridor violations go.
- Every run in the forced-error set aborts, which is the intended behaviour with a wrong estimate this large.
- The sensor is modelled, not measured (section 8). The result holds for this error model.

A hardened version (surface range, field of view, approach-phase errors) is in `docs/gnc_keepout_hardening_design.md`.
