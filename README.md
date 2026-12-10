# CloudSat monocular pose estimation

Estimates the attitude and position of the CloudSat satellite relative to a chaser camera, from single
synthetic images, then tracks them with a filter that also gives rates and a covariance. Open-source tools
only.

**On a 60 s synthetic tumble at about 20 m, the filter tracks attitude to 1.84 deg RMS and position to
0.153 m RMS, at about 60 frames/s with YOLO on an RTX 4060.** This is a synthetic-data result, with the
limits listed below.

**Status: complete (v2.0).** Phases 1-6 (the pose pipeline) and Phase 7 (closed-loop guidance, navigation
and control) are finished and reviewed. What is left is listed under [Future work](#future-work).

![Reprojected keypoints and body axes from the filter estimate](results/figures/final/tracking.gif)

*Keypoints and body axes reprojected from the filter estimate, over the whole final sequence. Filled
markers are keypoints labelled visible, and hollow ones are hidden.*

## Pipeline

![The pipeline, from image to pose and rates](results/figures/final/pipeline.png)

1. **Data:** Blender renders 5000 training and 1000 validation images, with random poses at 10 to 40 m and
   sun directions, including back-lit views.
2. **Keypoints:** YOLOv8n-pose finds 11 keypoints with confidences.
3. **Pose:** EPnP inside RANSAC, then Levenberg-Marquardt, numpy only. Keypoints need a confidence above 0.5,
   and a pose needs at least 6 inliers, within max(5 px, 2% of the box diagonal).
4. **Measurement covariance:** R = sigma_px^2 (J^T J)^-1 with sigma_px proportional to the box diagonal, and
   a scale per block, fitted on the validation set.
5. **Filter:** an 18-state multiplicative filter: attitude, omega, position, velocity, and six states for the
   time-correlated PnP error. It uses the full 6 x 6 R and a 99% chi-square gate. A guard starts it only after
   3 PnP solutions agree, and restarts it after 20 gate rejections in a row.

Conventions follow Schaub & Junkins: scalar-first Euler parameters beta_BC, the camera frame C is OpenCV's,
and r is in C. See `CLAUDE.md`.

## How it works

One frame through the pipeline. It is frame 539 of the final sequence, the only one of 600 with a keypoint
rejected by RANSAC, and there only just: that keypoint misses by 6.2 px against a 5 px limit. At this one frame, the
filter is further from the true attitude than PnP and closer on position; the statistics below are what count.

![One frame through the pipeline: input, keypoints by confidence, RANSAC inliers and outliers, the PnP pose and the filter pose against the truth](results/figures/final/pipeline_walkthrough.png)

## Results

The filter was tuned on a separate 30 s tuning sequence, then frozen in `configs/final.yaml` and committed
before it ran once on the final sequence. Keypoint and PnP results are on the 1000 validation images, which
also selected the training checkpoint and the PnP settings, so they are slightly optimistic.

### Keypoints (validation)

| Images | Median error | Mean error | P95 error | PCK@5px | Confidence > 0.5, visible | Confidence > 0.5, hidden |
|---|---|---|---|---|---|---|
| All | 1.95 px | 2.52 px | 6.51 px | 91.1% | 95.7% | 8.7% |
| Normal lighting | 1.92 px | 2.45 px | 6.31 px | 91.8% | 95.6% | 8.8% |
| Back-lit | 2.26 px | 3.18 px | 8.50 px | 84.4% | 96.3% | 7.6% |

### PnP (validation)

A gross pose is over 10 deg or over 5% of the range off.

| Images | Failed | Gross | Attitude median | Attitude P95 | Position error / range, median | Position error / range, P95 |
|---|---|---|---|---|---|---|
| All | 2.7% | 1.9% | 2.56 deg | 6.04 deg | 1.08% | 3.49% |
| Normal lighting | 2.5% | 1.3% | 2.53 deg | 5.63 deg | 1.05% | 3.24% |
| Back-lit | 4.1% | 7.2% | 3.04 deg | 10.04 deg | 1.34% | 4.33% |

### Filter (final sequence, normal lighting only)

The final sequence has no back-lit frames, so the filter has no back-lit result. Statistics start at 6 s.

| Measure | Raw PnP | Filter | Filter on the tuning sequence |
|---|---|---|---|
| Attitude RMS | 2.27 deg | **1.84 deg** | 3.34 deg (raw 3.18 deg) |
| Position RMS | 0.259 m | **0.153 m** | 0.116 m (raw 0.173 m) |
| Omega RMS | - | **0.50 deg/s** | 1.00 deg/s |
| Velocity RMS | - | **0.0130 m/s** | 0.0177 m/s |
| Mean NEES (consistent: 12) | - | **8.15** | 10.61 |
| Attitude block NEES (consistent: 3) | - | **1.94** | 5.56 |
| Mean NIS (consistent: 6) | - | **0.54** | 0.65 |
| Gate rejections, restarts | - | **0, 0** | 0, 0 |

The tuning sequence tumbles faster (9 against 6 deg/s). PnP solved 596 of 600 final frames, and the filter
coasted through the 4 failures.

![Attitude and position error of raw PnP and the filter](results/figures/final/raw_vs_filter.png)

![Errors with 3 sigma bounds](results/figures/final/errors.png)

![NEES, NIS and the autocorrelation of the NIS](results/figures/final/consistency.png)

![Keypoint confidence over time, with the dim part shaded](results/figures/final/confidence.png)

**Fault tests.** On the tuning sequence, with injected errors, the gate caught all of the 3% random gross
measurements (180 degree flips, and 30 degrees plus 1 m) with no false alarms. Attitude RMS stayed at
3.34 deg, against 7.74 deg with the gate off. A gross first frame costs 0.2 s, where it used to ruin the whole
run. Over a 5 s measurement gap, all states stayed within 3 sigma, though attitude error reached 9 deg.

### Timing

Per frame, under WSL, on an RTX 4060 Laptop GPU and a Ryzen 9 8945HS. PnP and the filter are numpy code, on
one CPU thread.

| Stage | Median | P95 |
|---|---|---|
| YOLO on the GPU, with PNG read | 13.6 ms | 15.2 ms |
| YOLO on the CPU (8 threads), with PNG read | 37.5 ms | 42.5 ms |
| PnP | 2.6 ms | 4.7 ms |
| Filter | 0.25 ms | 0.37 ms |
| **Total, YOLO on the GPU** | **16.5 ms, 61 frames/s** | |
| **Total, YOLO on the CPU** | **40.4 ms, 25 frames/s** | |

Full reports: `docs/final_results.md`, `docs/filter_eval.md`, `docs/pnp_eval.md`, `docs/keypoint_eval.md`.

## Limitations

- **Synthetic only.** Every image is rendered, and nothing has been tested on real imagery. Expect a sim-to-real
  gap in the keypoint model, and in everything after it.
- **Space-only backgrounds.** Earth in the frame is not covered.
- **Approximate inertia.** The tumble's [I] is built from boxes for an assumed mass of about 850 kg, with
  principal moments of about 544, 610 and 775 kg m^2, about the B origin as if it were the centre of mass.
  It is not flight data, so the sequences are plausible tumbles, not CloudSat's real dynamics. The filter
  does not use [I], on purpose: the sequences were generated with it, so that would be cheating.
- **Time-correlated errors.** PnP errors are strongly correlated from frame to frame (lag-1 about 0.92), as
  are the keypoint errors behind them, and this is what limits attitude accuracy. With white noise of the same
  size, the plain filter would reach 0.86 deg, against 2.67 deg with synthetic correlated noise. Real errors
  do worse than that synthetic noise, for reasons not investigated. The filter's error states reduce the
  correlation but do not remove it, and the innovations stay correlated (lag-1 0.62).
- **Filter consistency varies with the tumble.** The attitude NEES block is 5.6 against 3 on the tuning
  sequence (overconfident at 9 deg/s), and 1.94 on the final sequence (slightly conservative at 6 deg/s). Mean
  NEES on the final sequence, 8.15, falls just below the 9 to 15 band. Treat the covariance as approximate.
- **NIS is not a health check.** Its mean is about 0.5 against 6, because part of R is larger than the real white
  noise. So it cannot reveal a slow divergence in operation.
- **Reuse of sequences.** The tuning sequence set the filter's settings and the guard's N, and was then also used
  for its stress tests, so its numbers are optimistic. The final sequence is one 60 s run, and it was not entirely
  unseen: an earlier phase used it to validate R, without fitting to it.
- **No back-lit filter result.** Back-lit images are the hardest for PnP (7.2% gross), and R is most underestimated
  there, but neither sequence includes them.
- **Faults were injected, and the final run did not exercise them.** Neither sequence has real gross PnP frames.
  A fault with the same error for over 2 s gets adopted by the guard: attitude RMS was 11.4 deg in that test,
  against 3.5 deg for the gate alone.
- **Slow position correction.** The low process noise on velocity means range errors linger: on the final
  sequence, range error sits near 0.2 m for the last 13 s.
- **Label accuracy.** The projected mesh bounds match the rendered silhouette to a median of 0.52 px, with a maximum
  of 3.7 px in train and 2.4 px in val, at an alpha cutoff of 0.5. The tail is an alpha-cutoff effect: re-rendering the
  val poses at a cutoff of 0.02 lowers the val maximum to 1.95 px. Train was not re-rendered, so its 3.7 px is presumed
  to be the same effect.

## Closed-loop GNC (Phase 7)

Phase 7 puts the pipeline in a closed loop: a thruster-controlled chaser flies a V-bar approach to a
13 m hold behind the tumbling target. Its parts are an MPC on the CW equations (OSQP), FDIR, and a
Monte Carlo campaign over a measured error model. The navigation filters are also ported to C++.

![Rendered closed-loop approach](results/figures/gnc_7d/approach_7510.gif)

Results after revision 9 (Phase 7f, `docs/gnc_7f_design.md`), on held-out seeds:

- 23 of 24 rendered runs reached the hold; one aborted on vision loss. All 23 meet the hold-accuracy requirement.
- Across 850 Monte Carlo runs there is no keep-out entry. False aborts pass the 5% requirement
  (0 / 0 / 1 in the nominal sets, upper bounds 1.5-4.7%), and no run aborts on the NIS-divergence check.
- Pointing with thrusters only exceeds 2 deg in about half of the runs; a stuck-off thruster still leaves
  2 of 50 runs in APPROACH.

A later correction to the abort burn's delta-v integration, with its own held-out campaign, is in
`docs/gnc_abort_frame_fix.md`; the figures above are from before it.

A later change removed truth from the onboard logic: the keep-out abort now acts on the estimated distance, and
the thruster monitor, controller and abort burn use the gyro's rate and the configured mass and inertia
(`docs/gnc_onboard_truth.md`). On 850 new-seed runs per version, 849 pairs are equal and one stuck-off run
isolates 0.4 s earlier. The cost: a wrong estimate can now let a true keep-out breach pass without an abort.
On the newer seed sets the stuck-off thruster also does worse than above: 5 and 7 of 50 runs end in APPROACH.

A later addition, a second thruster monitor with a 10 s window, targets that fault
(`docs/gnc_long_window_design.md`; the diagnosis is in `docs/gnc_stuck_off_diagnosis.md`). It is the default in
`configs/gnc/gnc.yaml` since 2026-12-07 (the campaign used the `scenario_lwm_*` configurations). On 850 new-seed runs per version, stuck-off isolation goes from 38 to 50 of 50,
no run ends in APPROACH, nothing is isolated in the 750 runs without a thruster fault, and there is no keep-out
entry. The cost: 7 runs that held with a dead thruster now abort. In the version without it, one run had the 1 s
monitor isolate the wrong thruster, and one tuning run did too (2 of 240 isolations): near full thrust, a dead
thruster and its opposite twin stuck on look alike (`docs/gnc_wrong_thruster_diagnosis.md`).

An ambiguity guard (`docs/gnc_ambiguity_guard_design.md`) then makes both monitors refuse an isolation unless the
best explanation is clearly better than the next. It is the default in `configs/gnc/gnc.yaml` since 2026-12-07 (the campaign used the `scenario_amg_*` configurations). On 500
new-seed runs per version with the long window, no version names a wrong thruster and two stuck-off runs isolate
the same thruster 40 and 58 s later. On 200 stuck-off runs without the long window, the one wrong isolation of the
unguarded version does not happen with the guard.

An approach that has not reached HOLD 1500 s after it began now ends in the abort (`docs/gnc_stall_timeout_design.md`).
It is the default in `configs/gnc/gnc.yaml` since 2026-12-07 (the campaign used the `scenario_tmo_*` configurations). On 1,200 new-seed runs per version, no fault-free run changes,
and the runs left in APPROACH with a dead thruster go from 1 to 0 (12 to 0 without the long window). Of the 22
time-out burns, 11 stall. A disturbance estimate for the guidance (`docs/gnc_disturbance_design.md`) removed the stalls
but failed two fault-free criteria and is kept on a branch.

A robustness study (`docs/gnc_robustness_study.md`) varied the truth's thrust (up to 10 %), mass (10 %) and centre of
mass (5 cm) over 4,400 runs without changing the design. Safety held (no keep-out entry, every abort burn delivered
within 5 mm/s); pointing, already above 2 deg in 89 of 200 nominal runs, worsens with thrust and centre-of-mass error.

Revision 8 results: `docs/gnc_7e_results.md`. Phase 7 report: `docs/gnc_phase7_report.md`.

### Future work

The project stops here. These items are open, in the order the Phase 7 report proposes them
(`docs/gnc_phase7_report.md`, "Future work"):

1. Stuck-off thruster: the long window, the ambiguity guard and the approach time-out are the default design (since 2026-12-07), and isolation takes minutes. With the 1 s monitor alone, 2 to 7 of 50 runs end in APPROACH.
2. Measured acceleration into the CW EKF on a disagreement (velocity misses by millimetres).
3. A shorter reorientation before an abort burn (10 of 91 burns after a thruster isolation miss 5 mm/s).
4. Spin-rate convergence after an MEKF restart.
5. Reaction wheels, for pointing.
6. Real imagery: everything here is synthetic.
7. The independent keep-out monitor exists (`gnc.fdir.keepout_monitor`, off by default). A hardened version reads the nearest surface within a 10 deg field of view and aborts below 8.4 m; in a 3,600-run held-out test, position errors of 6 to 8 m at the hold or during the approach sent the unprotected design into the 7 m sphere in up to 200 of 200 runs and the monitor in none (closest 7.31 m), with no change in 600 other runs. The sensor is modelled; it needs real sensor data and a decision to make it part of the design.

## How to run

Everything runs in WSL Ubuntu from the project root, with Python 3.11. Images, weights and caches are not in the
repository, so the first steps regenerate them. Rendering takes hours, and training about an hour on an RTX 4060.

```bash
python3.11 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q

# Data
.venv/bin/python blender/render_dataset.py --split train --count 5000
.venv/bin/python blender/render_dataset.py --split val --count 1000
.venv/bin/python blender/render_sequence.py
.venv/bin/python blender/render_sequence.py --out sequence_tune --seed 20261 \
    --duration 30 --tumble-deg-s 9 --range-rate -0.06

# Keypoints
.venv/bin/python train/to_yolo.py
.venv/bin/python train/train_local.py --epochs 100 --name cloudsat_e100
.venv/bin/python pose/eval_keypoints.py

# Pose, using one BLAS thread as the timings do
export OPENBLAS_NUM_THREADS=1
.venv/bin/python pose/eval_pnp.py
.venv/bin/python pose/calibrate_r.py
.venv/bin/python pose/make_measurements.py --split sequence_tune

# Filter, tuning sequence only
.venv/bin/python filter/run_filter.py
.venv/bin/python filter/stress_filter.py

# The final run, checked against configs/final.yaml
.venv/bin/python run_sequence.py
.venv/bin/python timing.py
```

To skip training, download `best.pt` from the [v2.0 release](https://github.com/ISHMAEL555/cloudsat-pose/releases/tag/v2.0)
into `runs/pose/cloudsat_e100/weights/` (AGPL-3.0, see [License](#license)).

`run_sequence.py` stops if the code or the weights differ from `configs/final.yaml`. It saves its run in
`results/final/`, and a later call only redraws from that. A retrained model will have a different hash, so
the frozen value would need updating, and the numbers will differ somewhat.

## Credit

CloudSat 3D model: NASA/Kevin K. Lane, [NASA 3D Resources](https://science.nasa.gov/3d-resources/). Keypoint model:
[Ultralytics](https://github.com/ultralytics/ultralytics) YOLOv8n-pose. Rendering: [Blender](https://www.blender.org/).
Attitude conventions: Schaub & Junkins, *Analytical Mechanics of Space Systems*. Pose: Lepetit, Moreno-Noguer & Fua,
*EPnP* (2009).

## License

The code in this repository is under the MIT License (`LICENSE`). Parts it depends on or ships keep their own terms:

- [Ultralytics](https://github.com/ultralytics/ultralytics) is AGPL-3.0. The trained keypoint weights (`best.pt`, a
  release asset, not in git) are fine-tuned from `yolov8n-pose.pt` and are distributed under AGPL-3.0.
- `model/cloudsat.glb` is from NASA 3D Resources and follows NASA's media usage guidelines; MIT does not cover it.
