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
and a results file with an end-of-sub-phase review. The owner delegated the reviews of 7b-7f to
Claude. Updated 2026-11-24, after 7f.

![approach](../results/figures/gnc_7d/approach_7510.gif)

*Rendered held-out run 7510 (target spinning at 2 deg/s). Left: the camera frame with the true (green)
and filter (cyan) keypoints. Right: the chaser's track in the Hill frame, inside the 10 deg corridor,
outside the 7 m keep-out sphere, ending at the hold point (star).*

## The sub-phases

| Sub-phase | What it added | How it was verified | Headline | Tag |
|---|---|---|---|---|
| 7a ideal loop | dynamics, MPC guidance, pointing, PD attitude control, allocation (12 thrusters), abort burn closed on the accelerometer, mode manager | nominal run, two scripted aborts, 20 dispersed seeds, analytic abort envelope | all 20 seeds reach HOLD; hold 1.2 mm steady; pointing 0.41 deg; 0.42 m/s | (on main) |
| 7b filters in the loop | MEKF (Euler propagation, shadow Phase 6 filter), CW EKF, synthetic PnP error model, pulse accumulator | tuning seeds, then 390 held-out runs at a tag; three defects fixed and checked on fresh seeds | NAV-01, GUI-02, GUI-03, NAV-05 pass; NAV-03 misses by 3% at 2 deg/s; back-lit false aborts | `phase7b-reviewed` |
| 7c vision in the loop | Blender rendering, frozen YOLO and PnP in the loop, Sun geometry, back-lit handling | 24 rendered held-out runs with synthetic twins | 21 of 24 reach HOLD; no constraint violation; the synthetic error model was optimistic about dropouts, bursts and slow bias | `phase7c-reviewed` |
| 7d FDIR, Monte Carlo, C++ | the view field (measured error model), degraded position-only update, disagreement flag, guarded restart, NIS trigger, thruster isolation with valve-off and a feasibility-checked abort attitude, attitude-knowledge error, C++ filters | 850-run Monte Carlo per revision (two held-out campaigns) and 24 rendered held-out runs | rendered 24 of 24 reach HOLD with no abort; Monte Carlo false aborts 5-9% against 5%; one keep-out entry in 500 nominal runs | `phase7d-reviewed` |
| 7e revision 8 | the CW EKF keeps its estimate through a disagreement and restarts on a 150-frame rejection streak (V2-150); an abort stall rule; the C++ filters called from the loop | tuning on read seeds, then 850 held-out Monte Carlo runs and 24 rendered runs | FDIR-03 passes (1 / 1 / 1 false aborts); no keep-out entry in 850 runs; PERF-01 passes (worst frame 91.2 ms) | `phase7e-reviewed` |
| 7f revision 9 | the NIS-divergence window takes only frames that updated the MEKF with all six rows (GNC-FDIR-06) | diagnosis on 1400 read runs, a regression on 67 of them, then 850 held-out Monte Carlo runs and 24 rendered runs | no NIS abort left; FDIR-03 0 / 0 / 1; no keep-out entry in 874 runs; rendered 23 of 24 reach HOLD, all 23 within GUI-02 | `phase7f-reviewed` |

## Requirement status at the end of Phase 7

The last verdict for each requirement, from the latest campaign that measured it. 7f re-measured every
row its sets give; its window changes a run only when it fires (3 of the 850 held-out runs under the 7e
rule), so the rows taken from 7e still hold. Monte Carlo figures are the nominal sets (spin 0 / spin 2 /
back-lit, 200 / 200 / 100 runs); rendered figures are 24 held-out runs.

| ID | Requirement | Status | Where measured |
|---|---|---|---|
| GNC-NAV-01 | position <= 2% of range at hold | **pass** (boresight: Monte Carlo 0.78-1.00%, rendered 0.47-1.15%) | 7f |
| GNC-NAV-02 | attitude <= 3 deg | **fails by 1-2%** in the Monte Carlo (pooled 3.03-3.07 deg, run medians 2.6-2.9); rendered 2.35-4.53 deg (spin 0 raised by 2 of 10 runs) | 7f |
| GNC-NAV-03 | spin rate <= 0.1 deg/s | passes on rendered spin 0 (0.043); **fails** otherwise: run medians 0.13-0.18 deg/s; one run per set reaches 4.5-7.1 deg/s after MEKF restarts | 7f |
| GNC-NAV-04 | NEES/NIS consistency | pose filter consistent in the Monte Carlo; **fails at spin 0 on rendered data** (pose and CW) | 7e |
| GNC-NAV-05 | >= 99% of gross frames kept out | **fails** (Monte Carlo 69-86%, rendered 8-32%) | 7f |
| GNC-NAV-06 | velocity <= 5 mm/s, 99.7% | **fails per run, by millimetres**: 47 of 499 Monte Carlo runs over (worst 7.7 mm/s), 2 of 23 rendered | 7f |
| GNC-NAV-07 | a CW restart adds <= 5 mm/s in 99% of restarts | **fails narrowly** (99th percentile 6.8 mm/s) | 7e |
| GNC-GUI-01 | no corridor or keep-out violation | keep-out **passes** (0 of 874, closest 8.99 m against 7 m); corridor **fails** in 5 stuck-off runs | 7f |
| GNC-GUI-02 | hold <= 0.5 m, <= 2 cm/s | **fails in 0.4% of runs** (2 of 499); rendered 0 of 23 | 7f |
| GNC-GUI-03 | delta-v budget | rendered pass (<= 0.43 m/s total); attitude line over in 1 of 499 Monte Carlo runs | 7f |
| GNC-GUI-04 | 11 keypoints in the image at the hold | **pass** | 7e |
| GNC-CTL-01 | pointing <= 2 deg | **fails** (thrusters only, 2 deg misalignment): 236 of 499 runs, up to 6.6 deg; rendered 11 of 23 | 7f |
| GNC-CTL-02 | allocation exact and minimum-fuel | **pass** | 7a |
| GNC-FDIR-01 | abort burn <= 2 s after the trigger | **pass** | 7e |
| GNC-FDIR-02 | abort envelope with navigation in the loop | **pass** (200 scripted aborts, closest 11.77 m) | 7f |
| GNC-FDIR-03 | false aborts <= 5% (95% bound) | **pass**: 0 / 0 / 1, upper bounds 1.5 / 1.5 / 4.7% | 7f |
| GNC-FDIR-04 | thruster isolated <= 5 s, safe end | stuck on **passes** (50 of 50); **stuck off fails in 2 of 50** (the run ends in APPROACH) | 7f |
| GNC-FDIR-05 | an abort burn after an isolation delivers to 5 mm/s | **fails**: against truth 81 of 91 deliver, worst 7.3 mm/s (burn's own estimate 91 of 91); corrected burn, see the correction below | abort frame fix |
| GNC-FDIR-06 | the NIS window counts only full six-row updates | **pass** (no trigger in 850 held-out runs; largest window 10.33 against 13.7) | 7f |
| GNC-PERF-01 | YOLO + PnP + navigation <= 100 ms | **pass** with the C++ filters: worst frame 91.2 ms (CPU), 94.1 ms (GPU) | 7e |
| GNC-PERF-02 | guidance + control <= 50 ms | **pass** (0.6 ms mean) | 7a |
| GNC-SW-01 | C++ filters match Python to 1e-9 | **pass** (2.6e-13) | 7e |
| GNC-SW-02 | fixed-seed regressions | **pass** (7f: 50 read runs equal row for row) | 7a-7f |
| GNC-SW-03 | renderer matches the training data | **pass** | 7c |
| GNC-SW-04 | the loop runs with either backend, the same run to 1e-9 | **pass** | 7e |

**Correction, 2026-12-03** (`docs/gnc_abort_frame_fix.md`). The abort burn summed the accelerometer's delta-v
in the rotating body frame. In the 7f held-out set, judged against truth, 26 of the 93 burns after an
isolation missed 5 mm/s, and the defect caused the 10 stalls (on the same seeds the corrected burn has none).
The GNC-FDIR-05 row is from a paired held-out campaign on new seeds: old burn 26 of 91 over 5 mm/s and 9
stalls, corrected burn 10 of 91 and 1. All other figures on this page are from before the correction.

**Change, 2026-12-04** (`docs/gnc_onboard_truth.md`). Three onboard functions read the simulation's truth: the
keep-out abort trigger (distance), the thruster monitor (body rate, mass, inertia) and the controller and abort
burn (mass). They now use the navigation estimate, the gyro's rate and the configured vehicle. A paired
held-out campaign on new seeds (850 runs per version) met all six criteria: 849 pairs equal, one stuck-off run
isolating 0.4 s earlier, no keep-out entry. In that campaign, with and without the change, 38 of 50 stuck-off
faults were isolated and 7 runs ended in APPROACH (the 7f set: 43 and 2; the abort frame fix set: 41 and 5),
and 83 of 89 fault aborts delivered to 5 mm/s against truth (worst 7.2 mm/s). The table above is not restated.

**Addition, 2026-12-05** (`docs/gnc_long_window_design.md`, requirement GNC-FDIR-07; diagnosis in
`docs/gnc_stuck_off_diagnosis.md`). A second thruster monitor with a 10 s window runs beside the 1 s one; an
isolation by either aborts, also in HOLD. It is the default in `configs/gnc/gnc.yaml` since 2026-12-07; the campaign used the `scenario_lwm_*` configurations. A paired held-out
campaign on new seeds (850 runs per version) met all its criteria. Stuck off: 50 of 50 isolated (without it 38),
none ends in APPROACH (3), no corridor violation (3 runs). Nothing is isolated in the 750 runs without a thruster
fault; no keep-out entry. Costs: 7 runs that held with a dead thruster abort, and 4 fault burns stall (1).
9 of 100 fault aborts miss 5 mm/s against truth (worst 8.4), so GNC-FDIR-05 still fails. GNC-FDIR-04's 5 s clock
is not met for stuck off: the median delay is 216 s. In the version without the long window, one run had the 1 s
monitor isolate the wrong thruster, as did one tuning run (2 of 240; the opposite twin, which looks alike near
full thrust: `docs/gnc_wrong_thruster_diagnosis.md`). The table above is not restated.

**Addition, 2026-12-05** (`docs/gnc_ambiguity_guard_design.md`, requirement GNC-FDIR-08). Both thruster monitors
refuse an isolation unless the best hypothesis beats the next by 16 in squared weighted misfit. It is the default in
`configs/gnc/gnc.yaml` since 2026-12-07; the campaign used the `scenario_amg_*` configurations. A held-out campaign (1,400 runs) met all its criteria. With the long window,
191 of 200 stuck-off and 100 of 100 stuck-on faults are isolated in both versions, none wrongly; two runs isolate
40 and 58 s later. Without the long window, the unguarded version names a wrong thruster once in 158 isolations
and the guarded one never. The table above is not restated.

**Addition, 2026-12-06** (`docs/gnc_stall_timeout_design.md`, requirement GNC-FDIR-09). An approach that has not
reached HOLD 1500 s after it began ends in the abort. It is the default in `configs/gnc/gnc.yaml` since 2026-12-07; the campaign used the `scenario_tmo_*` configurations. A
held-out campaign (2,400 runs) met all its criteria: no fault-free run changes; runs ending in APPROACH go from 1 to 0
(stuck off) and from 12 to 0 (long window off). It fires in 22 runs; 11 of those abort burns stall and 11 miss
5 mm/s against truth (worst 21 mm/s); in 9 runs it pre-empted a later isolation. A disturbance estimate for the
guidance (`docs/gnc_disturbance_design.md`) removed all 7 stalls but failed two held-out criteria (one fault-free
abort, and 2 of 100 back-lit runs over the hold accuracy limit against none) and is not adopted.

**Addition, 2026-12-06** (`docs/gnc_robustness_study.md`). Truth-only thrust (up to 10 %), mass (10 %) and centre-of-mass
(5 cm) errors, 4,400 runs: no keep-out entry or corridor violation, every abort burn delivered within 5 mm/s. Pointing
(already failing in 89 of 200 nominal runs) worsens with thrust and centre-of-mass error, to 181 of 200 at 5 cm.

Thirteen requirements pass, and twelve fail or pass only in part. Of those twelve, four fail only in a
small share of runs: GUI-02 in 0.4%, GUI-03's attitude line in 0.2%, FDIR-04 in 2 of 50 stuck-off runs and
GUI-01's corridor in 5 of them. Each row's verdict is made on its own, not by an average.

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
   - In 7d this one mechanism caused every remaining false abort and the one keep-out entry.
   - 7e fixed it by design, not by a parameter: keep the CW estimate through a disagreement and restart
     on a long rejection streak. FDIR-03 then passed, with no keep-out entry in 850 runs.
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
   - The burn does not always deliver to 5 mm/s: one that first waits to reorient collects accelerometer
     error over the wait. (The stalls first put down to attitude torque came from the integration defect above.)
7. **A detector tuned to its own false alarms has no margin.**
   - The NIS-divergence bound was set as the smallest with no trigger on the tuning runs. Its window
     also counted frames the MEKF used for attitude only, so every disagreement episode pushed it up.
   - All 17 NIS aborts on read seeds were false alarms, 13.70-13.94 against 13.7.
   - 7f fed the window only full updates and kept the bound: the largest window fell to 10.33 on new
     seeds, and the NIS aborts went to none.

## Future work (proposed, not done)

1. **Stuck-off thruster recovery (GNC-FDIR-04, GUI-01 corridor).** 2 of 50 runs end in APPROACH and 5
   overrun the corridor (later seed sets: 5 and 7 end in APPROACH). It touches safety. Diagnosed, and addressed by the
   long-window monitor and the ambiguity guard (additions above), both now the default
   design (`configs/gnc/gnc.yaml`, 2026-12-07). A time-out for a stalled approach is added and verified (also the default). A disturbance
   state in the MPC was tried and not adopted.
2. **Measured acceleration into the CW EKF on a disagreement (GNC-NAV-06, NAV-07).** Velocity misses by
   millimetres; the 7e note has the design (variant A, not adopted).
3. **A shorter reorientation before an abort burn (GNC-FDIR-05).** 10 of 91 burns after an isolation miss
   5 mm/s against truth, all after a wait of about 37 s.
4. **Spin-rate convergence after an MEKF restart (GNC-NAV-03).** One run per Monte Carlo set keeps a
   4.5-7.1 deg/s error at the hold.
5. **Reaction wheels (GNC-CTL-01).** The only fix for pointing. Not added, by the owner's rule.

6. **An independent keep-out safety monitor** (done 2026-12-07, off by default). The abort trigger acts on the
   navigation estimate, so a wrong estimate can let a true breach pass. A modelled rangefinder (1 Hz, trigger 8.8 m,
   3 samples in a row) passed its held-out test: with the estimate forced 6 m too far for 60 s, the base design enters
   the 7 m sphere in 3 of 200 runs and the monitor in none (closest 7.42 m); no change in 600 fault and fault-free
   runs. See `docs/gnc_keepout_monitor_design.md`. The sensor is modelled, not measured.
   Hardened 2026-12-08 (`docs/gnc_keepout_hardening_design.md`): the sensor reads the nearest surface (up to 2.99 m
   nearer than the reference point) within a 10 deg field of view, trigger 8.4 m. Held-out, 1,800 runs per arm: with
   the estimate forced 7 or 8 m too far for 60 s at the hold, or 6 to 8 m for 900 s from 20 m in the approach, the base
   design enters the sphere in 187 to 200 of 200 runs per set and the monitor in none (closest 7.31 m); the 600 fault
   and fault-free runs are identical. 16 of 1,200 monitor abort burns miss 5 mm/s against truth (GNC-FDIR-05, open).

Each needs its own tuning seeds (or a diagnosis on read ones) and a new held-out campaign.

## Limits

- Synthetic images from the training renderer only. No real imagery, no eclipse, and no far leg
  (100-30 m) in the rendered runs.
- Ten rendered runs per spin give coarse rates. The Monte Carlo gives the rates, on the measured
  error model.
- The chaser's attitude knowledge and accelerometer are modelled sensors. No Raspberry Pi figure exists.

## Where to find things

| What | Where |
|---|---|
| Design notes | `docs/gnc_7a_design.md` ... `docs/gnc_7f_design.md` (7f also holds its results) |
| Results and reviews | `docs/gnc_7a_results.md` ... `docs/gnc_7e_results.md`; 7f in its design note, sections 6-7 |
| Figures | `results/figures/gnc_7a` ... `gnc_7d` |
| Run one scenario | `.venv/bin/python -m gnc.run_7a --scenario configs/gnc/<scenario>.yaml --seed <n>` |
| Requirement rows | `.venv/bin/python -m gnc.report_7d <set> ...` |
| Animation | `.venv/bin/python -m gnc.animate_7d --run results/gnc/<set>/seed_<n>` |
