# Phase 7 report: closed-loop guidance, navigation and control

Phase 7 closes the loop around the Phase 1-6 pose pipeline. A chaser with twelve thrusters and an
accelerometer flies a V-bar approach from 100 m to a 13 m hold point behind a tumbling CloudSat.
- Its camera is pointed by thrusters only.
- Its navigation is the pose pipeline: Blender frames, then YOLOv8n-pose, then EPnP + RANSAC + LM,
  then the Gauss-Markov MEKF and a Clohessy-Wiltshire (CW) EKF.
- Its guidance is an MPC on the CW equations, solved by OSQP.
- An abort burn and an FDIR layer protect it.

Every number below comes from simulation with synthetic images. The architecture is in
`docs/gnc_architecture.md`. Each sub-phase has a design note, written and reviewed before its code,
and a results file with an end-of-sub-phase review. The owner delegated the reviews of 7b-7d to
Claude.

![approach](../results/figures/gnc_7d/approach_7510.gif)

*Rendered held-out run 7510 (target spinning at 2 deg/s). Left: the camera frame with the true (green)
and filter (cyan) keypoints. Right: the chaser's track in the Hill frame, inside the 10 deg corridor,
outside the 7 m keep-out sphere, ending at the hold point (star).*

## The four sub-phases

| Sub-phase | What it added | How it was verified | Headline | Tag |
|---|---|---|---|---|
| 7a ideal loop | dynamics, MPC guidance, pointing, PD attitude control, allocation (12 thrusters), abort burn closed on the accelerometer, mode manager | nominal run, two scripted aborts, 20 dispersed seeds, analytic abort envelope | all 20 seeds reach HOLD; hold 1.2 mm steady; pointing 0.41 deg; 0.42 m/s | (on main) |
| 7b filters in the loop | MEKF (Euler propagation, shadow Phase 6 filter), CW EKF, synthetic PnP error model, pulse accumulator | tuning seeds, then 390 held-out runs at a tag; three defects fixed and checked on fresh seeds | NAV-01, GUI-02, GUI-03, NAV-05 pass; NAV-03 misses by 3% at 2 deg/s; back-lit false aborts | `phase7b-reviewed` |
| 7c vision in the loop | Blender rendering, frozen YOLO and PnP in the loop, Sun geometry, back-lit handling | 24 rendered held-out runs with synthetic twins | 21 of 24 reach HOLD; no constraint violation; the synthetic error model was optimistic about dropouts, bursts and slow bias | `phase7c-reviewed` |
| 7d FDIR, Monte Carlo, C++ | the view field (measured error model), degraded position-only update, disagreement flag, guarded restart, NIS trigger, thruster isolation with valve-off and a feasibility-checked abort attitude, attitude-knowledge error, C++ filters | 850-run Monte Carlo per revision (two held-out campaigns) and 24 rendered held-out runs | rendered 24 of 24 reach HOLD with no abort; Monte Carlo false aborts 5-9% against 5%; one keep-out entry in 500 nominal runs | `phase7d-reviewed` |

## Requirement status at the end of Phase 7

The last verdict for each requirement, from the latest campaign that measured it.

| ID | Requirement | Status | Where measured |
|---|---|---|---|
| GNC-NAV-01 | position <= 2% of range at hold | **pass** (rendered boresight 0.57-1.77%, Monte Carlo 0.79-0.98%) | 7d |
| GNC-NAV-02 | attitude <= 3 deg | **fails by 2-15%** (2.46-3.44 deg) | 7d |
| GNC-NAV-03 | spin rate <= 0.1 deg/s | passes at spin 0 (0.025); **fails at 2 deg/s** (0.16-0.25 rendered) | 7d |
| GNC-NAV-04 | NEES/NIS consistency | pose filter consistent on rendered data; **CW EKF overconfident at spin 0** | 7d |
| GNC-NAV-05 | >= 99% of gross frames kept out | **fails** (rendered 2.5-9%, Monte Carlo 70-90%) | 7d |
| GNC-NAV-06 | velocity <= 5 mm/s, 99.7% | run medians 1-3 mm/s; **fails in 25% of runs** | 7d |
| GNC-GUI-01 | no corridor or keep-out violation | **fails**: 1 keep-out entry in 500 nominal Monte Carlo runs, 0 of 24 rendered | 7d |
| GNC-GUI-02 | hold <= 0.5 m, <= 2 cm/s | **fails in 4% of runs** | 7d |
| GNC-GUI-03 | delta-v budget | rendered pass (<= 0.64 m/s total); attitude line over in 2% of Monte Carlo runs | 7d |
| GNC-GUI-04 | 11 keypoints in the image at the hold | **pass** | 7d |
| GNC-CTL-01 | pointing <= 2 deg | **fails** once thruster misalignment (2 deg) is modelled: half of the runs, up to 6.7 deg | 7d |
| GNC-CTL-02 | allocation exact and minimum-fuel | **pass** | 7a |
| GNC-FDIR-01 | abort burn <= 2 s after the trigger | **pass** | 7d |
| GNC-FDIR-02 | abort envelope with navigation in the loop | **pass** (200 scripted aborts, closest 11.94 m) | 7d |
| GNC-FDIR-03 | false aborts <= 5% (95% bound) | **fails**: 5.2 / 8.9 / 7.6% | 7d |
| GNC-FDIR-04 | thruster isolated <= 5 s, safe end | stuck on **passes** (50 of 50 in 1.2 s); **stuck off fails in 1 of 50** | 7d |
| GNC-PERF-01 | YOLO + PnP + navigation <= 100 ms | **fails on the worst frame** (145 ms on the CPU, Python navigation); 99th percentile 54 ms | 7d |
| GNC-PERF-02 | guidance + control <= 50 ms | **pass** (0.6 ms mean) | 7a |
| GNC-SW-01 | C++ filters match Python to 1e-9 | **pass** (2.6e-13) | 7d |
| GNC-SW-02 | fixed-seed regressions | **pass** | 7a-7d |
| GNC-SW-03 | renderer matches the training data | **pass** | 7c |

Nine requirements pass, and twelve fail or pass only in part. Of those twelve, three fail only
in a small share of runs: GUI-01 in 1 of 500, FDIR-04 in 1 of 50 and GUI-03's attitude line in 2%.
Each row's verdict is made on its own, not by an average.

## What Phase 7 showed

1. **The error structure decides the result, not the error size.**
   - Rendered pose errors are about 90% correlated over 11-30 s. A static view keeps its bias
     for the whole run.
   - The 7b model (40% correlated, 1.3 s) had the right size per frame and the wrong structure.
   - Every failure that cost runs in 7c came from what that model left out: long dropouts, bursts of
     the same gross error, and slow bias.
   - 7d's view field (measured on a rendering sweep) is the error model the Monte Carlo needed.
2. **A filter that looks consistent can still be wrong.**
   - In 7c the MEKF's NIS sat far below its band while its pose NEES was above it.
   - R overstated the frame-to-frame noise, so the filter averaged a slow error as if it were white.
   - The 7d refit fixed the pose filter (rendered NEES medians 3.6-6.5).
3. **The weak point left is the CW EKF's lock-out (class B).**
   - One accepted bad update gives a velocity error of about 0.1 m/s.
   - The MPC acts on it at full thrust.
   - The filter then rejects every correct frame.
   - This one mechanism causes every remaining false abort and the one keep-out entry.
   - The fix is a design change (revision 8 below), not a parameter.
4. **Thruster-only attitude control costs pointing.**
   - With 2 deg thruster misalignment and attitude knowledge error, pointing exceeds 2 deg in about
     half of the runs.
   - Reaction wheels are the proposed fix. They are not added, by the owner's rule.
5. **Held-out discipline caught what tuning did not.**
   - Each sub-phase froze its tuning at a tag before any held-out seed ran.
   - In 7d the first held-out campaign found a bug and a design flaw. Both were fixed as revision
     7 and measured again on new seeds.
   - The second campaign's remaining failures are reported as they came out.
6. **Losing one thruster leaves a vehicle that can still abort safely.**
   - With eleven thrusters, one pure force direction and one torque sign are lost.
   - Choosing the abort attitude by a linear program (roll about the boresight, or turn away) made
     every thruster-fault abort safe.
   - The burn can stall in APPROACH, though: the check does not include the attitude torque.

## Open items (revision 8, proposed)

1. An accelerometer-propagated CW EKF, with a restart on a rejection streak instead of a vision-loss
   abort.
2. An abort burn sized for the velocity doubt when the filter is rejecting solved frames.
3. An abort-attitude check that includes the attitude torque. Also book the delivered abort delta-v.
4. The C++ filters called from the loop (GNC-PERF-01's worst frame).
5. Reaction wheels (GNC-CTL-01).

Each needs its own tuning seeds and a new held-out campaign.

## Limits

- Synthetic images from the training renderer only. No real imagery, no eclipse, and no far leg
  (100-30 m) in the rendered runs.
- Ten rendered runs per spin give coarse rates. The Monte Carlo gives the rates, on the measured
  error model.
- The chaser's attitude knowledge and accelerometer are modelled sensors. No Raspberry Pi figure exists.

## Where to find things

| What | Where |
|---|---|
| Design notes | `docs/gnc_7a_design.md` ... `docs/gnc_7d_design.md` |
| Results and reviews | `docs/gnc_7a_results.md` ... `docs/gnc_7d_results.md` |
| Figures | `results/figures/gnc_7a` ... `gnc_7d` |
| Run one scenario | `.venv/bin/python -m gnc.run_7a --scenario configs/gnc/<scenario>.yaml --seed <n>` |
| Requirement rows | `.venv/bin/python -m gnc.report_7d <set> ...` |
| Animation | `.venv/bin/python -m gnc.animate_7d --run results/gnc/<set>/seed_<n>` |
