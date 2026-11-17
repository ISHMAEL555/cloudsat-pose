# Phase 7c results: vision in the loop

Every frame of these runs was rendered in Blender, passed through the frozen YOLO weights and the
frozen PnP, and fed to the 7b filters, guidance and mode manager. The held-out campaign ran from the
clean tagged commit `phase7c-tuning` (e723f5d, 2026-11-14 13:08 to 2026-11-15 03:21 UTC); every run
directory holds its configs, seed, git commit and a clean dirty-flag. Nothing was tuned on these seeds.
The design note is `docs/gnc_7c_design.md` (rev 3.2); the tuning-seed findings are in its section 12.

## End-of-7c review (2026-11-15)

The project owner delegated this review to Claude ("Keep the full plan and continue and you do the
review without waiting for my approval"). The decisions, the reasons and the findings are below.
None of them changes code that the held-out runs measured: every fix they point to is 7d work, to be
tuned on new seeds and verified on new held-out seeds.

### Decisions

| # | Question | Decision | Reason |
|---|---|---|---|
| 1 | Is 7c closed? | **Yes**: the pipeline is verified in the loop with the failures below on record | 21 of 24 rendered runs reached HOLD; no corridor or keep-out violation in any of the 56 runs; every abort, false or scripted, ended at 11.9 m or more with the burn as designed |
| 2 | The 30 s vision-loss rule (note 12.1) | **Kept for 7c, measured as failing**: 2 of 10 spin-0 runs aborted on dropouts of 35 and 38 s. The limit is **not** raised again | A static target keeps a bad view for as long as the geometry holds, so no fixed coast limit is safe. The cause is the frozen PnP's minimum of 6 points with only 5 confident keypoints; 7d gets a degraded-measurement mode (decision 6) |
| 3 | NAV-05 on rendered data | **Fails, and the requirement stays**. The gate rejects 1 of 888, 46 of 1400 and 7 of 596 gross frames | Real gross frames come in bursts of the same error. The MEKF's Gauss-Markov states absorb them (Phase 5 known limit). The CW EKF rejects them (NIS 15-25), so the detection signal exists; 7d's FDIR uses it |
| 4 | The CW EKF lock-out restart (note 12.2) | **Accepted as a partial fix**: the restart point is now right (0.07-0.27 m from the truth, against 1.4 m before), but the restart reopens the gate | The restart keeps the velocity estimate but resets its sigma to 0.1 m/s (`nav.yaml: cw_ekf.initial_sigma_v_m_s`), so the burst that caused the lock-out is accepted and pulls the velocity up to 0.17 m/s off (runs 6117, 6118). This is the cause of the NAV-06, GUI-02 and GUI-03 failures in spin 2. 7d: no restart while a burst is flagged, and a restart that keeps the velocity covariance |
| 5 | The measured error model | **Becomes 7d's Monte Carlo model** (`errors.yaml` revised in 7d, each block marked measured) | Rendered errors are 87-98% correlated with tau 11-30 s, against the 7b model's 40% and 1.3 s. A static view adds a bias for the whole run (orientation share 0.66 at spin 0). Failures come as dropouts of up to 38 s, set by the view; gross frames come as bursts |
| 6 | What 7d must add (not built in 7c) | (a) A degraded measurement with 4-5 confident keypoints: a position-only update with the attitude taken from the MEKF, qualified on Phase 4 val first. (b) Burst detection by MEKF/CW consistency. (c) A rejection rule that tolerates PnP flips. (d) The MEKF's Gauss-Markov model refit to the measured structure on rendered tuning seeds | Each one maps to a 7c failure below; each needs its own tuning and held-out seeds |
| 7 | NAV-02 / NAV-01 with slow errors | **Recorded as failing at the margin**; relaxing them is the owner's decision, not the reviewer's | The filter gains almost nothing over raw PnP when errors are slow: attitude 2.76 / 3.08 / 2.50 deg filtered, against 2.6-2.9 deg raw. A static view's range bias (up to 3.0% of range) is invisible to any filter |

### Further findings of the review

1. **The filter's innovations look fine while its state error does not.** The rendered MEKF NIS is far
   below its band (mean 0.2-0.45 against about 6), while its pose NEES is above it (run medians
   10.5 / 13.6 / 8.1). R overstates the frame-to-frame noise, so the filter averages a slow error
   it takes for white noise. An NIS check alone would have passed this filter, so 7d's FDIR must not
   rely on the NIS.
2. **PnP flips.** At some views the PnP solution alternates between two answers about 0.5 m apart in
   range and 3 deg apart in attitude (run 6110, 10 confident keypoints, raw NEES about 30). Sixteen
   flipped frames in a row tripped the measurement-rejection rule in HOLD: a false abort with the
   truth fine.
3. **Back-lit is not the hard case in the loop.** Its 4 runs all reached HOLD with the best
   navigation of the three sets (raw NEES 1.1-1.5 on back-lit frames). The handover of the back-lit
   R decided in the 7b review works with the Sun direction from geometry.
4. **The paired synthetic twins never failed** (24 of 24 reached HOLD, 0 false aborts). The 7b error
   model was optimistic about exactly the things that cost runs: duration of dropouts, bursts and slow
   bias. It is right about per-frame size: boresight 1.4-1.6% in both.
5. **PERF-01 passes.** Single-process runs give 50.6 ms worst with YOLO on the CPU (the requirement's
   wording) and 68.5 ms on the GPU; the campaign's worst frames (to 172 ms) came from four renders
   sharing the PC.

7c is closed with these decisions.

## Summary

Sets: spin 0 = 10 runs (6100-6109), spin 2 = 10 runs (6110-6119), back-lit = 4 runs (6200-6203),
scripted abort in HOLD = 4 runs (6300-6303); each with a synthetic twin on the same seed. "Pooled" =
RMS over every steady HOLD sample of every run that reached HOLD.

| ID | Requirement | Rendered: spin 0 / spin 2 / back-lit | Synthetic twins | Verdict |
|---|---|---|---|---|
| GNC-NAV-01 | position <= 2% of range at hold, 1 sigma, per axis | pooled boresight 1.89 / 0.80 / 0.36%, lateral <= 0.31%; per run worst 3.5% (6100) and 2.9% (6108) | 0.71 / 0.52 / 0.40% | pass pooled (1.06x at spin 0); **fails in 2 of 8 spin-0 runs** (static-view bias) |
| GNC-NAV-02 | attitude <= 3 deg, 1 sigma | 2.76 / **3.08** / 2.50 deg | 1.47 / 1.41 / 1.46 deg | **fails at spin 2 by 3%** |
| GNC-NAV-03 | spin rate <= 0.1 deg/s, 1 sigma | 0.038 / **0.209** / **0.163** deg/s (shadow median 0.08 / 0.39 / 0.34) | 0.098 / 0.112 / 0.121 | pass at spin 0; **fails at 2 deg/s by 2.1x** (7b: 3%) |
| GNC-NAV-04 | NEES / NIS in the 95% band | pose NEES run medians 10.5 / 13.6 / 8.1; CW NEES 13.4 / 3.9 / 2.3; NIS far below | 6.7 / 7.1 / 7.3; 7.1 / 3.7 / 3.9 | **fails**: overconfident on slow errors (finding 1) |
| GNC-NAV-05 | >= 99% of gross frames rejected | 1 of 888 / 46 of 1400 / 7 of 596 | 2248 of 2248 / 2253 of 2260 / 895 of 895 | **fails on rendered data** (decision 3) |
| GNC-NAV-06 | velocity <= 5 mm/s per axis, 99.7% | pooled 4.40 / **40.5** / 2.85 mm/s (worst axis); spin 2 without 6117 and 6118: 3.39 | 1.10 / 2.03 / - | pass at spin 0 (1.1x) and back-lit; **fails at spin 2 from the restarts** (decision 4) |
| GNC-GUI-01 | no corridor or keep-out violation | 0 in all 28 rendered runs; closest 11.9 m | 0 in 28 | pass |
| GNC-GUI-02 | hold error <= 0.5 m, speed <= 2 cm/s, steady | worst 0.52 m (6100) / **0.83 m, 5.3 cm/s** (6118) / 0.17 m | worst 0.22 m | **fails in 2 of 21 runs** |
| GNC-GUI-03 | trans <= 1.5, att <= 0.1, abort <= 0.15, total <= 3 m/s | worst 0.31 / 0.62 / 0.37 trans; att 0.044 / **0.108** (6117) / 0.044; abort 0.061-0.066 | att <= 0.037 | **attitude line fails in 1 run by 8%** |
| GNC-CTL-01 | pointing <= 2 deg in APPROACH and HOLD | worst 0.63 / 0.55 / 0.26 deg | 0.40 | pass, 3.2x |
| GNC-GUI-04 | all 11 keypoints in the image at the hold | 11 in every HOLD frame of every run | 11 | pass |
| GNC-PERF-01 | YOLO + PnP + navigation <= 100 ms per frame | campaign (four renders in parallel): mean 17-33 ms, 99th percentile 32-62 ms, worst 64-172 ms; single process: worst 50.6 ms with YOLO on the CPU, 68.5 ms on the GPU | 3 ms | **pass**, 2.0x on the CPU as written |
| GNC-FDIR-01 | abort burn <= 2 s after the declared loss; false aborts | burn at the declaration step in all 3 aborts; **false aborts 2 / 1 / 0** (3 of 24, 95% upper bound 29%) | 0 of 24 (upper bound 12%) | timing pass; **false-abort rate fails** |
| GNC-FDIR-02 | abort envelope with navigation in the loop | 4 scripted aborts in HOLD: closest 12.12 m, burn residual <= 1.0 mm/s, post-burn velocity error <= 0.64 mm/s | same | pass |
| GNC-SW-02 | fixed-seed regression | 7a and 7b regressions unchanged; the 7c rendered regression (`tests/test_sim_7c.py`, local only) | | pass |
| GNC-SW-03 | renderer matches the training data | keypoint error difference 0.015 px median (0.2 allowed) | | pass |

## What was run

| Set | Seeds | Rendered outcome | Wall time |
|---|---|---|---|
| spin 0 | 6100-6109 | 8 HOLD, 2 vision-loss aborts (6104, 6107) | 9.8 h, 2 processes (with spin 2 alongside) |
| spin 2 | 6110-6119 | 9 HOLD, 1 measurement-rejection abort (6110) | 10.4 h, 2 processes |
| back-lit | 6200-6203 | 4 HOLD | 3.8 h, 2 processes (with the abort set alongside) |
| abort in HOLD | 6300-6303 | 4 scripted aborts | 3.5 h, 2 processes |
| synthetic twins | the same 28 seeds | 24 HOLD, 4 scripted aborts | 4 min |

The plan's cost rule (section 6.1) did not trigger: about 0.5 s per rendered step against 0.43 s
assumed, within the 1.5x margin, so the full seed plan ran. The plotting step failed once on an empty
range band (runs start at 30 m); it was fixed in 1f0cc38 with a test, which does not touch the runs.

## The five runs that went wrong

| Run | What happened | Cause | Requirement hit |
|---|---|---|---|
| 6104 (spin 0) | vision loss at 591 s, 15.2 m, abort burn, closest 14.1 m | 5 confident keypoints from 556 to 599 s (a 4.6 s and a 38 s dropout, one solved frame between): static view, PnP needs 6 | FDIR-01 false abort |
| 6107 (spin 0) | vision loss at 904 s, 14.0 m, closest 13.1 m | a 35 s dropout with 5 confident keypoints (875-910 s) | FDIR-01 false abort |
| 6110 (spin 2) | measurement-rejection abort in HOLD at 1058 s, closest 11.9 m | PnP flips between two solutions (finding 2); 16 rejected in a row | FDIR-01 false abort |
| 6117 (spin 2) | HOLD reached; velocity error 0.17 m/s at 388 s, delta-v 0.72 m/s | two CW lock-out restarts in a burst at 19.8 m (decision 4) | NAV-06, GUI-03 attitude line |
| 6118 (spin 2) | HOLD drifted to 0.83 m, 5.3 cm/s | one CW lock-out restart in HOLD during a burst of -0.75 m range errors | NAV-06, GUI-02 |

Spin-0 runs 6100 and 6108 reached HOLD but held 0.43 and 0.37 m off along the boresight. The raw PnP
range there was biased by -0.39 and -0.34 m (2.9% and 2.6% of 13 m) for the whole hold, with a
scatter of only 0.06-0.08 m. With the target at rest the view does not change, and no filter can
separate that bias from the truth.

## The 7b error model against rendering (section 4 of the note)

`results/figures/gnc_7c/error_model_heldout.md` (and `.json`), from the raw PnP error of every frame against the
truth:

| Quantity | 7b model | spin 0 | spin 2 | back-lit | synthetic twins |
|---|---|---|---|---|---|
| time constant tau | 1.3 s | 30 s (the fit's upper end) | 10.8 s | 11.2 s | 1.5-3.1 s |
| correlated fraction | 0.4 | 0.96 | 0.87 | 0.98 | 0.39-0.43 |
| lag-1 autocorrelation | - | 0.93 | 0.85 | 0.96 | 0.37-0.45 |
| orientation share (boresight) | 0.20 | 0.63 | 0.13 | 0.13 | 0.04-0.16 |
| boresight RMS, 12-15 m | 1.72% (val) | 1.64% | 1.43% | 1.41% | 1.41-1.50% |
| raw NEES against the reported R, 12-15 m | 6 (by design) | 4.3 | 4.1 | 3.2 (1.5 back-lit) | 5.9-6.0 |
| no solution, 12-15 m | 2.5% independent | 1.3%, in long runs | 2.5%, in runs up to 23 s | 3.5%, up to 28 s | 2.4-2.7% |
| gross (> 10 deg or > 5% range) | 1.4% independent | 0.8%, in bursts | 1.2%, in bursts | 0.5-2.9% | 1.4% |

The per-frame size is right to within 15%; the time structure is wrong by a factor of 8 to 20 in tau.
`results/figures/gnc_7c/paired_errors_spin2.png` shows one run against its twin: the rendered
boresight error wanders between -5 and +7% over tens of seconds where the model's is white around
zero, and the filter's attitude error follows the tumble in 4-6 deg swings where the model's stays
near 1 deg.

## Dropouts and the vision-loss rule

Episodes of frames without a PnP solution that start before any abort, per run:

| Set | Episodes | Longest per run | Runs with an episode longer than 1.5 / 3 / 5 / 10 / 30 s |
|---|---|---|---|
| spin 0 | 67 | 38.4 (6104), 35.1 (6107), the other 8 runs 0.2 s or less | 2 / 2 / 2 / 2 / 2 |
| spin 2 | 232 | 23.1, 15.7, 15.5, 12.8, 12.3, 8.9, 8.8, 8.8, 7.6, 0 s | 9 / 9 / 9 / 5 / 0 |
| back-lit | 60 | 28.3, 18.8, 11.4, 0 s | 3 / 3 / 3 / 3 / 0 |
| abort in HOLD | 74 | 20.1, 8.9, 6.8, 5.0 s | 4 / 4 / 3 / 1 / 0 |

Without the rule split of note 12, 9 of 10 spin-2 runs would have aborted. With it, the 2 deg/s
dropouts all fit under 30 s, but with little margin: the longest is 28.3 s, 94% of the limit, in the
back-lit set. The dropout tool in `gnc/error_model_7c.py` files an episode under the mode it ends in, so
its own table puts the two long spin-0 episodes under ABORT; the counts above are from the logs. The spin-0 failures
are a different kind: with the target at rest, a view with 5 confident keypoints lasts until the
approach itself changes the geometry. Both aborts did what the rule says: the burn started at the
declaration step and the closest approach afterwards was 13.1 and 14.1 m.

## Navigation and consistency

The filters reach the same per-frame accuracy as on the twins and lose most of what filtering
gained there. Pooled attitude error is 2.5-3.1 deg rendered against 1.4-1.5 deg synthetic, which is
about the raw PnP's own 2.6-2.9 deg. The spin rate at 2 deg/s is 0.21 deg/s against 0.11; the
frozen constant-rate shadow is at 0.39. Consistency plots are in
`results/figures/gnc_7c/consistency_heldout_7c_*.png`. Rendered pose NEES is above the band at
78-88% of steps (spin 0 and 2) and the MEKF NIS below it at 99.8%. On the synthetic twins 71-89%
of steps are inside the band for the NEES and 80-81% for the NIS.

## Timing (GNC-PERF-01)

YOLO on the RTX 4060 + PnP + navigation per frame, rendering excluded (it stands in for the camera):

| Set | mean | 99th percentile | worst frame | runs with a frame > 100 ms |
|---|---|---|---|---|
| spin 0 | 17.9-33.0 ms | 33-62 ms | 127 ms | 3 of 10 |
| spin 2 | 16.8-31.1 ms | 32-59 ms | 172 ms | 7 of 10 |
| back-lit | 26.2-30.4 ms | 53-57 ms | 94 ms | 0 of 4 |
| abort in HOLD | 27.3-30.3 ms | 54-58 ms | 152 ms | 4 of 4 |

Each campaign step ran four rendered simulations at once, and each one's Blender render took 0.4-0.6
s of CPU per frame. Two single-process runs on fresh seeds settle the worst frame without that
contention: seed 6400 (spin 2, YOLO on the GPU, as the campaign) and a 120 s run at the hold with YOLO
on the CPU, since GNC-PERF-01 as written in 7a says "on the PC CPU" and the campaign ran YOLO on the GPU.
Both ran from the clean commit 1f0cc38 in a separate worktree:

| Run | YOLO on | frames | mean | 99th percentile | worst frame |
|---|---|---|---|---|---|
| seed 6400, spin 2, full approach and HOLD (1171 s) | GPU | 11 715 | 18.2 ms | 27.9 ms | 68.5 ms |
| seed 6401, 120 s at the hold, 2 deg/s | CPU | 1 199 | 30.8 ms | 44.9 ms | 50.6 ms |

The first frame of a run (YOLO's warm-up, 1.3-1.7 s) is excluded, as in every PERF-01 figure here. Two
short single-threaded simulations of mine (about 3 minutes in all) and some unit tests shared the PC
during the GPU run; that can only have raised its numbers. **GNC-PERF-01 passes as written** (on the PC
CPU: 50.6 ms worst, 2.0x margin) and with YOLO on the GPU (68.5 ms worst). The campaign's frames over
100 ms came from four renders sharing the CPU with the measured stages. Summary row updated.

## Figures

- `results/figures/gnc_7c/frame_strip_spin2.png`, `frame_strip_backlit.png`: six rendered frames per
  run with the true keypoints, the PnP solution and the filter's estimate reprojected.
- `paired_errors_spin2.png`: raw PnP error and filter attitude error, rendered against the twin.
- `velocity_exceedance.png`, `consistency_heldout_7c_*.png`: NAV-06 and NAV-04.
- `results/figures/gnc_7c/error_model_tuning.md`, `error_model_heldout.md` and `requirements_7c.json`:
  the error-model tables.

## Known limits

- The images come from the training renderer: every number here is an upper bound on performance
  with real imagery.
- The chaser's attitude is still taken from the truth (no star tracker or gyro).
- Ten runs per spin give coarse rates: 2 of 10 has a 95% upper bound of 51%.
- No eclipse occurs in these runs (scenario timing); a real approach would need a plan for it.
- The far leg (100-30 m) is not rendered (decision 1 of the note review, option A).
