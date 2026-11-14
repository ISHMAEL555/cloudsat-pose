# Phase 7c design note: vision in the loop

**Status: revision 3.2 (section 12: changes found on the tuning seeds), approved for implementation.** The review of revision 1 was
delegated to Claude by the project owner on 2026-11-14 ("You do the review of 7c and start the
code"); section 11 records the decisions and the findings. 7c replaces the synthetic PnP generator of 7b
(`gnc/measurement_model.py`) with rendered images through the trained pipeline: Blender (the Phase 2
scene and renderer) -> YOLOv8n-pose (the frozen Phase 3 weights) -> EPnP + RANSAC + LM with the
calibrated R (the frozen Phase 4 settings). Everything else is the reviewed 7b baseline (tag
`phase7b-reviewed`, 05aaac2): the Euler-propagation MEKF, the CW EKF, the convergence and attitude
gates, the guidance with the soft speed bound, the pulse accumulator, the requirement IDs. Branch
`phase7c-gnc-vision` from the closed 7b (ab05ae3).

## 1. Scope

In: a perception module that renders the scene for the true relative pose at each 10 Hz step and
returns the same `PnpMeasurement` the 7b generator returned; a Sun and eclipse model from the orbit
geometry, so the lighting changes during a run; back-lit classification from the Sun direction (7b
review D3); the measurement of the real error structure in the loop and its comparison with the 7b
error model; the CW EKF re-tuned on rendered tuning seeds (7b review D4); held-out runs and the
requirement rows; frames kept for the final animation.

Out: rendering beyond the trained range unless decision 1 says so (section 5); eclipse handling
by FDIR (7d: 7c scenarios are timed to stay in sunlight); thruster faults, the 200-run campaign,
the C++ filter (7d); real camera imagery (no flight or lab images exist in this project).

## 2. What was measured for this note

All numbers below were measured on this machine (RTX 4060 Laptop, 16 threads, WSL) with scratch
scripts on the project's own code; step 1 of the code turns them into committed tools and repeats
the range sweep with 200 frames per range.

### 2.1 Render cost

| Setting (Phase 2 scene, 640 x 480, Cycles 16 spp) | per frame, one process | note |
|---|---|---|
| CPU path tracing, CPU OpenImageDenoise (the training data) | 1.01-1.08 s | the same at 4 spp: the denoiser is 85% of it |
| CUDA path tracing, CPU denoise | 1.17 s | no gain |
| CPU path tracing, no denoise | 0.15 s (0.12 with persistent data) | not the training look |
| **CPU path tracing, GPU OpenImageDenoise, persistent data** | **0.18 s** | **chosen** |
| EEVEE | 0.41 s | a different renderer from the training data |
| 4 processes in parallel, GPU denoise, 4 threads each | 0.36 s each, 11 frames/s together | |

GPU denoising runs the same denoiser on the GPU. On 8 poses rendered both ways the target's pixels
differ by 0.06 grey levels on average and 2 at most (out of 255, target mean 99), so the images keep
the training data's statistics. OptiX is not available under WSL here (error 7804); CUDA is.

Per control step: render 0.18 s (0.36 s with four runs sharing the machine), compositing and sensor
effects 0.04 s, YOLO 0.014 s on the GPU (Phase 6 timing), PnP 0.003 s, the rest of the loop 0.01 s:
**about 0.25 s per step alone, 0.43 s with four runs in parallel**, so a run is 2.5 to 4.3 times
slower than real time.

### 2.2 Perception against range (the decisive finding)

24 frames per range, random attitude, target on the boresight as in the approach, the dataset's Sun
model (10% back-lit), star background and sensor effects; frozen weights and PnP settings:

| Range | Box diagonal | Keypoint error (median, conf > 0.5) | Attitude error (median) | Range error (median) | Bearing error (median) | Gross solutions |
|---|---|---|---|---|---|---|
| 13 m | 342 px | 3.1 px | 2.5 deg | 0.7% | 0.16 deg | 0 of 23 |
| 20 m | 215 px | 2.0 px | 2.3 deg | 1.2% | 0.07 deg | 1 of 24 |
| 30 m | 142 px | 1.7 px | 3.2 deg | 0.8% | 0.07 deg | 0 of 24 |
| 40 m | 109 px | 1.5 px | 4.2 deg | 1.3% | 0.08 deg | 4 of 24 |
| 55 m | 76 px | 2.1 px | 6.5 deg | 3.6% | 0.08 deg | 12 of 23 |
| 70 m | 57 px | 4.4 px | 21 deg | 7.9% | 0.12 deg | 24 of 24 |
| 85 m | 50 px | 9.5 px | 69 deg | 101% | 0.18 deg | 24 of 24 |
| 100 m | 44 px | 10.4 px | 92 deg | 160% | 0.13 deg | 23 of 23 |

YOLO detects the target at every range, and the direction to it (bearing) stays within 0.2 deg, but
the keypoints degrade outside the 10-40 m training range and the pose is lost beyond about 55 m.
**7b's measurement model, which kept the error fractions flat out to 100 m, does not hold for the
trained network beyond 40 m.** The 7b approach from 100 m therefore cannot run on this vision
pipeline as it stands; section 5 sets the 7c start range and asks for decision 1.

### 2.3 Geometry

- **Earth stays out of the image.** From 705 km the horizon is 25.8 deg below the local horizontal;
  on the V-bar the boresight is horizontal (within the 10 deg corridor's pointing, about 1 deg) and
  the image's vertical half-field is 19.1 deg, so the Earth's limb stays 6.7 deg below the image.
  No Earth background is rendered. Earthshine is taken as the ambient term.
- **The Sun moves.** The Sun direction is fixed in N over a run (Earth's orbital motion is 1 deg per
  day) and turns in H at the orbit rate, 0.061 deg/s: 70 deg over a 1150 s run. The 7b assumption of
  one lighting per run was wrong (7b review finding 1); 7c renders each frame with its own Sun.
- **Eclipse.** At 705 km the target is in the Earth's shadow for 34-36% of the orbit (beta angle 25 to
  0 deg), 34-35 minutes at a time, longer than any 7c run. Each scenario sets the orbit phase at the
  start so that the run ends at least 120 s before eclipse entry; a test in `tests/` checks this for
  every scenario file. In eclipse the camera sees nothing, which FDIR must plan for (7d).

## 3. Architecture

```
truth (100 Hz) --> perception.observe(truth, t)  [10 Hz]
                     lighting.sun_in_C(t)  -> Sun direction, eclipse flag, back-lit flag
                     render (Blender, Cycles 16 spp, GPU denoise)  -> RGBA
                     composite + sensor effects (Phase 2 code, seeded per frame)
                     YOLO (frozen weights, conf 0.25, one detection)  -> 11 keypoints, confidences, box
                     PnP (adaptive threshold, >= 6 inliers, LM, calibrated R; back-lit R if back-lit)
                   --> PnpMeasurement  (the 7b dataclass, unchanged)
                   --> navigation.step (7b reviewed, unchanged)
```

- `gnc/perception.py` (new): `RenderedCamera` owns the Blender scene and the YOLO model for one run;
  `observe(truth, t) -> PnpMeasurement`. Blender and ultralytics are imported only there, so the
  rest of `gnc/` stays importable without them (and CI keeps running the 7b tests).
- `gnc/lighting.py` (new): Sun direction in N from the scenario's beta angle and orbit phase,
  eclipse by a cylindrical shadow, Sun in C each frame, back-lit = Sun within 25 deg of the boresight
  behind the target (the Phase 2 definition, `blender/sampling.py`).
- `gnc/navigation.py`: takes its measurement source from the scenario (`measurements: synthetic |
  rendered`); nothing else changes. The measurement-model bookkeeping (`kind`) becomes "ok" or
  "failed" for rendered frames, and "gross" is decided afterwards against the truth for the logs.
- Lighting per run: Sun strength drawn from the training range 3-8 (normal) and ambient (Earthshine)
  0.1-0.4, both once per run; back-lit frames are back-lit by geometry, not by a per-run draw. Star
  field: one per run, fixed in the image (the stars move 0.06 deg/s, under 1 px/s). The render seed
  is the frame index; the sensor-noise generator is seeded per (run, frame), so a run reproduces.
- Processes: one run per process, at most four at once (GPU memory: Blender's denoiser and YOLO take
  about 1.5 GB per process of the 8 GB).
- Frames: every 10th frame of the held-out runs is kept (PNG) for the final animation; the rest are
  rendered to memory only.

The 0.5 px corner-origin convention of the YOLO keypoints is handled as in `pose/make_measurements.py`
(subtract 0.5 px before PnP).

## 4. What 7c measures: the 7b error model against rendered sequences

The perception logs every frame's PnP error against the truth, so the 7b error model can be checked
component by component on the tuning runs (and reported on the held-out runs):

| 7b model component (`configs/gnc/errors.yaml`) | 7b value and source | How 7c measures it |
|---|---|---|
| R from the projected geometry, sigma 0.0166 x box diagonal | measured on val | NEES of raw PnP per range band |
| per-axis fractions (boresight, lateral) | 1.72 / 0.35 / 0.27% (val) | per range band, normal and back-lit |
| time correlation tau, correlated fraction | 1.3 s, 0.4 (Phase 5/6) | autocorrelation of the raw error in each run |
| orientation-dependent fraction f_o | 0.20 assumed | spherical-harmonic fit of the error against the viewing direction over each run's tumble (2 deg/s covers the sphere's band in 180 s) |
| range bias | +0.30% (val) | mean boresight error per range band |
| failures, gross frames | 2.5%, 1.4% (val) | per range band and per lighting |
| bursts, faults | assumed rates | not modelled: real dropouts are whatever the renderer and network produce |

The result is a table "model vs rendered" and, if they differ, a proposed `errors.yaml` revision
marked `source: measured in 7c`, so that 7d's Monte Carlo (which must use the cheap model, not
rendering) runs on the measured structure.

## 5. Range: where 7c starts, and the far leg

The vision pipeline is qualified for 10-40 m (its training range, the Phase 4 calibration) and
measured usable to about 40 m (section 2.2). **Proposal: 7c's closed-loop scenarios start on the
V-bar at 30 m**, inside the trained range with margin, and run to the 13 m hold. The convergence gate
then waits at 30 m, where the CW EKF converges faster than at 100 m (R scales with range squared).
Step 1 of the code repeats section 2.2 with 200 frames per range and sets the start range from the
data: the farthest range with gross solutions below 5% and median attitude error below 5 deg.

The 100 m to 30 m leg needs one of three things (decision 1):

| Option | What | Cost | Effect |
|---|---|---|---|
| A | Keep the far leg on the 7b synthetic model; 7c verifies vision from 30 m in | none | the far leg stays unverified with real perception |
| B | Retrain YOLO on 10-110 m: render about 4000 more images (0.18 s each with GPU denoise, 15 min), train (about 1-1.5 h; Phase 3 took 0.97 h for 100 epochs on 5000), refit R on a new val split, re-run the Phase 4 PnP evaluation | about half a day, new weights version; Phase 6's frozen result stays tied to the old weights | the full approach on vision; at 100 m the box is 44 px, so the keypoint error will stay larger than at 30 m |
| C | Bearing-only navigation for the far leg: the CW EKF takes the direction to the target (0.1-0.2 deg at every range, section 2.2) and gets range from the known thrust (angles-only navigation) | a new measurement model and its observability analysis; a design note of its own | uses what the network already does well; range converges only with manoeuvres |

Recommendation: **A for 7c**, so that 7c verifies the vision pipeline where it is qualified, and
**B as a separate step before 7d** if the full approach must be on vision (B is the smaller change and
keeps one navigation design; C is the better engineering answer if retraining is not wanted).

## 6. Verification plan

### 6.1 Scenarios and seeds

`scenario_7c_spin0.yaml`, `scenario_7c_spin2.yaml`: start at 30 m on the V-bar with the 7b
dispersion scaled to the range (position +/- 1 m lateral, 2 m along-track, velocity +/- 5 mm/s),
the 5 deg pointing error, the tumble, the HOLD of 300 s; orbit phase and beta angle drawn per seed
within the sunlit window (section 2.3). `scenario_7c_backlit.yaml`: the Sun placed so that the
geometry is back-lit at HOLD entry (it then moves out of the back-lit cone at 0.061 deg/s, 7 min
later). `scenario_7c_abort_hold.yaml`: scripted abort 90 s into HOLD.

| Set | Seeds | Runs | Use |
|---|---|---|---|
| Tuning | 6000-6005 (3 per spin) | 6 | the error-model comparison of section 4; CW EKF re-tuning by replay (D4) |
| Held-out | 6100-6119 (10 per spin) | 20 | every requirement row |
| Back-lit geometry | 6200-6203 | 4 | the back-lit rows, the back-lit R |
| Scripted abort in HOLD | 6300-6303 | 4 | GNC-FDIR-02 with vision in the loop |
| Paired synthetic | the same seeds with `measurements: synthetic` | 34 | model against rendering, run for run |

**Cost.** A run from 30 m is about 1150 s simulated (the gate, about 750 s of approach as in the 7b
regression run, 300 s of HOLD): 11 500 steps at 0.43 s, **about 80 minutes per run with four in
parallel, about 3 runs per hour, about 12 hours for the 34 rendered runs**. Rule: if the measured cost
in step 3 is more than 1.5 times this estimate, the held-out set drops to 6 per spin and the rows say
so with their Clopper-Pearson bounds; the tuning set is never reduced below 6.

With 20 held-out runs the statistics are coarse: a zero-failure rate has a one-sided 95% upper bound
of 14% (against 6% with 50 runs). 7c is a verification of the pipeline in the loop, not the
statistical campaign; 7d runs that on the error model 7c measures.

### 6.2 Requirements and tests

The 7b IDs and tests apply unchanged to the rendered runs, plus:

| ID | Requirement | Test in 7c | Expected |
|---|---|---|---|
| GNC-NAV-01 | position <= 2% of range at hold, 1 sigma | as 7b | pass: Phase 6 measured 1.3% raw and 0.77% filtered at 20 m (total position RMS, rendered sequence); 7b 0.6% boresight |
| GNC-NAV-02 | attitude <= 3 deg | as 7b | pass: Phase 6 1.84 deg filtered |
| GNC-NAV-03 | spin rate <= 0.1 deg/s | as 7b | **fail**, as in the reviewed 7b (0.10-0.16 deg/s) |
| GNC-NAV-04 | NEES / NIS ensembles in the 95% band | as 7b, 20 runs | partial; the point is the comparison with 7b |
| GNC-NAV-05 | >= 99% of gross frames rejected | gross decided against the truth | pass expected; the real gross rate is what is new |
| GNC-NAV-06 | velocity <= 5 mm/s, 99.7% | as reviewed 7b | pass expected (7b reviewed: 1.0-1.4 mm/s); the risk is a real orientation-dependent error larger than f_o = 0.20 |
| GNC-GUI-04 | all 11 keypoints in the image at the hold | the renderer's visibility over every HOLD frame | pass (1.51 deg margin, 7a) |
| GNC-PERF-01 | perception + filter <= 100 ms per frame on the PC | YOLO + PnP + navigation per frame, rendering excluded (it stands in for the camera) | pass: about 21 ms on the GPU, 45 ms with YOLO on the CPU |
| GNC-SW-02 | fixed-seed regression | a short rendered run (30 s at the hold) stored; **local only**, skipped without Blender and CUDA (CI has neither) | |
| (new) GNC-SW-03 | the rendering matches the training data's statistics | 50 poses rendered with the 7c settings and with the Phase 2 settings: keypoint error difference within 0.2 px median | pass (section 2.1: 0.06 grey levels) |

## 7. What I expect to fail, and why

1. **GNC-NAV-03**, as in 7b: the consistent Euler MEKF gives 0.10-0.16 deg/s.
2. **Dropouts from lighting.** As the Sun turns 70 deg in a run, faces of the bus go dark; the training
   data covered random Sun directions, so YOLO should cope, but runs of 15 failed frames would abort
   (the vision-loss rule). This is the first real test of that rule; the false-abort count is reported
   with its cause.
3. **The error structure.** Phase 6 measured lag-1 correlation 0.93 and 1/e at 1.54 s on a rendered
   sequence (the frozen filter assumes 1.3 s); the 7b CW EKF was tuned for f_o = 0.20 and tau 10 s, so
   its NEES on rendered data will be off until re-tuned (D4). Rendered errors may also be more strongly
   orientation-dependent than f_o = 0.20, the 7b risk for NAV-06.
4. **Range bias.** Phase 4 measured +0.30% on val; in the loop it may differ by range and lighting.
   The consider state carries 0.30%; a larger bias shows up as CW NEES above the band at the hold.
5. **Compute.** The 12-hour estimate is the largest uncertainty of the plan; the rule in 6.1 handles it.

## 8. Configuration and code plan

```
configs/gnc/perception.yaml   renderer (engine, samples, GPU denoise, persistent data), YOLO (weights path
                              and sha256 from configs/final.yaml, conf, imgsz, device), PnP (from final.yaml),
                              frames kept for the animation
configs/gnc/scenario_7c_*.yaml   measurements: rendered, start at 30 m, sun: {beta_deg, phase range}, ...
```

Order of work, each step a commit with the full suite run first and `docs/gnc_7c_progress.md` kept
current:

1. `gnc/lighting.py` with tests (Sun in H at the orbit rate, eclipse geometry against a hand-worked
   case, back-lit cone); the range characterization as a committed tool, 200 frames per range; the
   render-equivalence check (GNC-SW-03).
2. `gnc/perception.py` and `configs/gnc/perception.yaml`; tests on a handful of rendered frames
   (local only, skipped without Blender and CUDA); a 60 s rendered run at the hold as the first
   closed-loop check, with its measured cost.
3. The 7c scenarios and the error-model comparison tool; tuning runs (6000-6005) and their
   paired synthetic runs; the CW EKF re-tuned by replay with the 7b rule; tagged commit.
4. Held-out, back-lit and abort runs from a clean tree; the paired synthetic runs.
5. Results page `docs/gnc_7c_results.md`: requirement rows, model against rendering, figures, a short
   strip of rendered frames with the estimate overlaid; architecture diagram updated.

## 9. Known limits

- **The images are synthetic and come from the training renderer.** 7c verifies the pipeline in the
  loop in its own domain; it says nothing about the gap to real imagery. Every 7c number is an upper
  bound on real performance in that sense.
- The chaser's attitude and rate are still taken from the truth (no star tracker or gyro), as in 7b.
- Perception latency is not modelled: about 25 ms against 0.1 m/s and 2 deg/s is 2.5 mm and 0.05 deg,
  well under the estimation errors (6 cm, 2 deg).
- No Earth in the image (section 2.3) and Earthshine as a constant ambient term per run.
- Eclipse is avoided by scenario timing, not handled.
- The far leg (100 m to 30 m) stays on the synthetic model unless decision 1 chooses B or C.

## 10. Decisions requested

1. The far leg: A (7c from 30 m, far leg stays synthetic), B (retrain to 110 m first) or C (bearing-only
   far-range navigation).
2. The render settings: Cycles 16 spp with GPU denoising (section 2.1) as the 7c renderer, with the
   GNC-SW-03 equivalence check.
3. The 7c start range set from the 200-frame characterization by the rule in section 5.
4. The seed sets and the cost rule of section 6.1 (about 12 hours of rendering).
5. The model-against-rendering comparison as a 7c deliverable, with a revised `errors.yaml` for 7d.

## 11. Review of revision 1 (revision 2)

| # | Decision | Reason |
|---|---|---|
| 1 | **A**: 7c runs from 30 m; the 100-30 m leg stays on the synthetic model. B (retrain to 110 m) is recorded as the step before 7d if the full approach must run on vision; C is not taken up | 7c's job is to verify the qualified pipeline in the loop. Retraining changes the frozen Phase 3/4 artefacts that Phase 6's result is tied to, which is a larger decision than 7c should take on the way |
| 2 | **Approved**: Cycles 16 spp, CPU path tracing, GPU OpenImageDenoise, persistent data; GNC-SW-03 as the gate before any closed-loop run | measured equivalence 0.06 grey levels; the check repeats it at the keypoint level |
| 3 | **Approved**: the start range from the 200-frame characterization by the section 5 rule, never beyond 40 m (the training range) | the rule alone could pick 45 m on a lucky sample; the cap keeps 7c inside the qualified range |
| 4 | **Approved** with the cost rule of section 6.1 | |
| 5 | **Approved** | 7d's Monte Carlo needs a measured error model |

Findings folded into the implementation (not changes of design):

- **The rendered frames get a gross/ok label from the truth only for the logs**; the filters never see
  it. The raw PnP error and its NEES against the reported R are logged every frame, for section 4.
- **Bursts and faults are off in rendered runs** (real dropouts only), so GNC-FDIR-01's timing is
  not re-measured in 7c; it was measured in 7b and does not depend on the measurement source.
- **GPU memory per process is assumed** (1.5 GB); step 2 measures it and sets the parallel count.
- **Frame storage**: every 10th frame of 20 held-out runs is about 2300 PNGs, about 0.3 GB under
  `results/` (not committed); only the animation's frames are kept beyond the review.
- **The lighting draw uses its own random stream** (per seed), so the truth, dispersion and filter draws
  of a rendered run are the same as those of its paired synthetic run.

## 12. Finding on the tuning seeds: real dropouts and the vision-loss rule (revision 3)

All three rendered tuning runs at 2 deg/s (seeds 6003-6005) aborted on vision loss during the
approach, at 28, 22 and 15 m. Each time the tumble brought the target to an attitude where only 5
keypoints had a confidence above 0.5; the frozen PnP needs 6, so no solution existed for longer than
the 15 frames (1.5 s) of the 7a rule. In seed 6003 such dropouts lasted up to 7.9 s, and 5.2% of all
frames had only 5 confident keypoints. The 7b model drew failures independently per frame (2.5%);
real failures depend on the viewing direction and last as long as the tumble keeps the target there.

**Decision (review, delegated; this changes a rule the owner fixed in 7a, so it is stated here):** the
15-frame rule is split by cause.

- **Measurement rejection**: 15 solved frames in a row rejected by the MEKF gate abort, as before. This
  is the fault protection of 7a and 7b (it acts before the MEKF restart at 20 adopts a same-bias
  fault), and the 7b fault cases keep their outcome.
- **Vision loss**: frames without a PnP solution are coasted on the dynamics (the CW EKF propagates
  on the known thrust, the MEKF on the Euler equations); vision loss is declared when no frame has
  been accepted for 10 s (`gnc.yaml: modes.vision_loss_frames: 100`). At the hold, 10 s of coasting
  with velocity known to 2 mm/s drifts 2 cm; the longest dropout seen is 7.9 s.

GNC-FDIR-01 (burn within 2 s of the declared loss) is unchanged. The frozen PnP minimum of 6 points and
the 0.5 confidence gate stay as they are; lowering them would change the Phase 4 calibration. The
spin-2 tuning runs are repeated under the new rule (seeds 6003-6005 again); the first set is kept
as the evidence (`results/gnc/tuning_7c_spin2`, rule of 15 frames). The 7a and 7b regressions
reproduce unchanged (no 15-frame outage without a solution occurs in them).

### 12.1 The coast limit from the reruns (revision 3.1)

The spin-2 tuning seeds rerun under the 10 s rule still lost one run (seed 6004): at 13.7 m, 103 of
106 frames had only 5 confident keypoints and the dropout lasted 16.0 s. Over the six rendered
2 deg/s tuning runs (both rules, 42 dropouts), the longest dropouts were 16.0, 8.4, 7.9, 7.4 and
5.8 s; the static spin-0 runs had none. **Decision (review, delegated):** vision loss after **30 s**
without an accepted frame (`gnc.yaml: modes.vision_loss_frames: 300`), twice the longest dropout
seen. Coasting 30 s with velocity known to 2.4 mm/s (the worst 99.7th percentile of the tuning runs)
drifts 7 cm, against the 6 m between the hold and the keep-out sphere. The rejection rule (15 solved
frames rejected in a row) is unchanged. Not re-run on the tuning seeds: the held-out runs measure
the rule, and longer dropouts at other geometries are possible and would show there.

### 12.2 Bursts of biased solutions and the CW EKF restart (revision 3.2)

Rerun seed 6003 reached HOLD but its navigation failed there: 0.32 m boresight error (2.5% of range)
and 75 mm/s along-track velocity error (99.7%). Cause: bursts of rendered PnP solutions with range
errors of 5-16% (median 8.5%) and normal attitude errors, lasting a few seconds, with 8-9 confident
keypoints and a reported R far too small for them (raw NEES median 26). The MEKF accepted 160 of 163
of these frames: a sustained error is what its Gauss-Markov error state is built to absorb, so the
innovation stays small (the Phase 5 known limit "a fault with the same error for more than 2 s gets
adopted", now produced by the pipeline itself). The CW EKF rejected them, and its lock-out guard
(7b tuning) then restarted it from one frame of the burst, 1.4 m off, which caused the velocity
error and a drift of the hold.

**Decision (review, delegated):** the lock-out guard restarts the CW EKF from the MEKF's position
estimate, which excludes the error state that absorbs the bias, not from a frame. The restart point
is logged so the replay stays exact. Detecting the bursts themselves (a dynamics-consistency check or
a second hypothesis) is fault detection and goes to 7d; 7c measures how often they occur and what
they cost. Not re-run on the tuning seeds (the held-out runs measure it).
