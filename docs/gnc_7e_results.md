# Phase 7e results: revision 8 of the closed loop

7e is revision 8 of the Phase 7 loop. It does three things:
- it replaces the CW EKF restart that caused 7d's class-B divergence;
- it adds the abort stall rule and books the abort delta-v as delivered;
- it calls the C++ filters from the loop.

The design note is `docs/gnc_7e_design.md` (sections 1-15). The progress log is
`docs/gnc_7e_progress.md`.

Every number below comes from seeds that were not used for tuning. The configuration was frozen at the
annotated tag `phase7e-tuning` (93b9698) before any held-out run (note 14). One defect in the simulator's
stop condition was found on the held-out data (note 15). It was fixed in 1f81f64, and the affected sets
were rerun on the same seeds. A row-by-row check (below) shows that the fix changes nothing but where
those runs stop.

| Campaign | Commit | Seeds | When (UTC) |
|---|---|---|---|
| Held-out Monte Carlo | 93b9698 (tag) | 13000-13849 | 17 Nov 17:38-19:54 |
| Rendered verification | 93b9698 (tag) | 7800-7819, 7900-7903 | 17 Nov 19:54 to 18 Nov 11:50 |
| Note-15 reruns | 1f81f64 | 13500-13549, 13650-13849, 7809 | 18 Nov 11:50-13:50 |
| PERF-01, single process, idle PC | 1f81f64 | 7702 (CPU), 7703 (GPU) | 18 Nov 13:55-15:38 |

Every campaign ran from the separate worktree `../cloudsat-pose-7e`, clean, with no other job on the
PC while PERF-01 ran. Every run directory holds its configs, seed, git commit and dirty flag.

## End-of-7e review (2026-11-18)

The project owner delegated this review to Claude.

### Decisions

| # | Question | Decision | Reason |
|---|---|---|---|
| 1 | Is 7e closed? | **Yes**, with the requirements below on record as measured, failures included | The three items of the note are done and measured on held-out seeds. Every failure has a known mechanism |
| 2 | Did the restart change (item 1) do what it set out to do? | **Yes** | Nominal false aborts fell from 19 to 3 in 500 Monte Carlo runs (R7, same layout, 7d seeds). No keep-out entry in 850 runs (R7: 1). GUI-02 failures: 18 of 476 → 5 of 497. NAV-06 runs over: 109 of 476 → 48 of 497 |
| 3 | GNC-FDIR-03 | **Passes** in all three nominal Monte Carlo sets: 95% upper bounds 2.3 / 2.3 / 4.7% | It meets the expectation stated before any run (note 7). Back-lit passes with 1 false abort in 100, the most that can pass at N = 100 |
| 4 | GNC-NAV-07 (new) | **Fails narrowly**: p99 6.8 mm/s against 5 mm/s (120 restarts, 5 over, max 11.6 mm/s) | R7's restart added 229 mm/s at p99. Of the 5 runs with a restart over the bound, 3 reach HOLD within GUI-02; the other 2 (13545, 13546) are stuck-off corridor runs, where the undetected fault drives the filters (finding 2). The bound is NAV-06's 3 sigma, so it is kept as written and not relaxed after the fact |
| 5 | GNC-FDIR-05 (new) | **Fails as written**: 75 of 83 isolation aborts deliver to 5 mm/s | The other 8 end on the stall rule with 6-25 mm/s left, by design (note 12.1). All 8 stay clear (closest 12.3 m, range opening). The capability check of note 4.1 does not remove every stall with eleven thrusters |
| 6 | GNC-FDIR-04, stuck off | **Fails in 7 of 50**: those runs end in APPROACH with the fault never isolated | With the R7 restart, a false vision-loss abort had been ending such runs (note 14). Variant A fixes this (50 of 50 isolated) but fails GUI-02 at spin 0. It was not adopted (note 14) |
| 7 | GNC-GUI-01 | **Keep-out passes** (0 in 850 Monte Carlo and 24 rendered runs). **Corridor fails** in 6 of 50 stuck-off runs, by at most 0.27 m | Every corridor run has a stuck-off thruster that is undetected or found late. All 6 end in a safe abort |
| 8 | GNC-PERF-01 | **Passes**: worst frame 91.2 ms with YOLO on the CPU, 94.1 ms on the GPU (7d: 145 / 102 ms) | The C++ filters removed the Python filter time. The margin is 6-9%: what is left on the worst frames is YOLO in INIT (CPU) and the navigation code still in Python (GPU) |
| 9 | The rendered result | **On record as measured**: 23 of 24 reach HOLD; 1 false abort (7809); 2 GUI-02 failures | R7 had 24 of 24 and 1 GUI-02 failure, on different seeds. At the Monte Carlo rate (3 in 500), one false abort in 24 has a probability of about 13%. The rendered set is too small to show a difference either way |
| 10 | GNC-CTL-01, NAV-02, NAV-03, NAV-05 | **Still fail**, as expected (note 7) | Revision 8 does not touch them. CTL-01 needs reaction wheels (proposed, not added: owner's rule) |

### Findings

1. **The class-B chain is gone from the Monte Carlo.**
   - 7d's disagreement restart reset the CW velocity to 0.1 m/s sigma (7e note 2). V2-150 never does
     this, and restarts only after 150 frames the CW EKF did not accept.
   - 13 aborts not scripted and not after an isolation remain in 850 runs: 10 NIS divergence and 3
     vision loss. 3 of them are in the nominal sets; 3 stuck-on runs abort on NIS before the fault starts.
   - The NIS aborts are the 11382 type, which this revision did not address (note 10).
2. **The undetected stuck-off thruster is now the main weakness.**
   - 14 of 50 stuck-off faults are never isolated (7d: 15). 7 of those runs stay in APPROACH, and 6 runs
     overrun the corridor by up to 0.27 m before they abort.
   - The cause is unchanged from 7d finding 4. Isolation waits for the commanded mean thrust to cross
     the detection level, and the filters propagate on commanded thrust that never arrives.
   - Variant A (accelerometer input while firing) fixes it but costs GUI-02 at spin 0. The proposed
     next step is to switch to the accelerometer only on a mismatch between commanded and measured
     acceleration (below).
3. **The stall rule works as designed.** All 8 FDIR-05 misses are stall-ended burns:
   - 7 are stuck-on runs, with thrusters 0, 1 or 3 out; 1 is stuck-off (13506, thruster 8).
   - The delta-v booked is the delivered delta-v: the largest after an isolation is 0.087 m/s. The
     commanded delta-v is up to 0.24 m/s. 7d booked up to 15.7 m/s for the same quantity.
4. **The HOLD timer cut aborts short (note 15).** It is a simulator stop condition, not a flight-code
   defect, but it had hidden 41 abort ends since 7d. All 251 reruns equal their first run, row for row,
   up to the first run's last row (wall-clock columns excluded). 41 runs now continue to their proper
   end, and none of them changes a verdict.
5. **Velocity knowledge is much better.**
   - NAV-06's worst per-run 99.7th percentile in HOLD fell from 142 mm/s to 9.2 mm/s (Monte Carlo) and
     to 5.7 mm/s on rendered runs (7d: 69 mm/s).
   - NAV-06 still fails per run (48 of 497), now by millimetres.
6. **PERF-01 passes, with a thin margin.**
   - CPU: the worst frame is in INIT, where YOLO alone took 83 ms.
   - GPU: YOLO + PnP take at most 36 ms, so about 58 ms of the worst frame is the navigation step's
     Python code (start-up check, MEKF search, degraded solve). The C++ filter steps take 12 us on
     average, 2.6 ms at worst.
   - Per-frame navigation times are not logged, so this split is inferred from the summary and the
     YOLO/PnP columns.

## Summary

Monte Carlo held-out sets: spin 0 = 200 runs, spin 2 = 200, back-lit = 100, stuck-off = 50,
stuck-on = 50, long fault = 50, abort sweep = 200 (with the note-15 reruns). Rendered: spin 0 = 10
(7800-7809), spin 2 = 10 (7810-7819), back-lit = 4 (7900-7903). "Pooled" is the RMS over every steady
HOLD sample of every run that reached HOLD. Rows are given as "spin 0 / spin 2 / back-lit". R7 is
`docs/gnc_7d_results.md`.

| ID | Requirement | Monte Carlo (7e) | Rendered (7e) | R7 (Monte Carlo) | Verdict |
|---|---|---|---|---|---|
| GNC-NAV-01 | position <= 2% of range at hold, 1 sigma, per axis | pooled boresight 1.05 / 0.81 / 0.75%, lateral <= 0.18% | boresight 1.65 / 0.50 / 0.57%, lateral <= 0.21% | 0.98 / 0.79 / 0.82% | pass |
| GNC-NAV-02 | attitude <= 3 deg, 1 sigma | 2.99 / **3.04** / 2.90 deg | **3.18** / 2.57 / 2.52 deg | 3.16 / 3.07 / 3.18 | **fails by 1-6%** in two sets |
| GNC-NAV-03 | spin rate <= 0.1 deg/s, 1 sigma | **0.20 / 0.25 / 0.23** deg/s | 0.037 / **0.15 / 0.17** deg/s | 0.65 / 0.44 / 0.72 | **fails** except rendered spin 0; 3x better than R7 in the Monte Carlo |
| GNC-NAV-04 | NEES / NIS in the 95% band | pose NEES run medians 8.8 / 10.4 / 10.0 | pose NEES 9.0 / 4.9 / 3.4; CW NEES 19.2 / 5.7 / 6.2 | 8.0 / 10.3 / 10.8 | **fails at spin 0** on rendered (pose and CW); as 7d otherwise |
| GNC-NAV-05 | >= 99% of gross frames kept out of both filters | 64 / 81 / 77% | 19 / 21 / 8% | 70 / 81 / 75% | **fails** (unchanged, 7d decision 7) |
| GNC-NAV-06 | velocity <= 5 mm/s per axis, 99.7% | **48 of 497** HOLD runs over, worst 9.2 mm/s | 1 of 23 over (5.7 mm/s) | 109 of 476, worst 142 mm/s | **fails per run**, by millimetres |
| GNC-NAV-07 (new) | a CW restart adds <= 5 mm/s in 99% of restarts | **p99 6.8 mm/s**, max 11.6, 5 of 120 over | | p99 229 mm/s | **fails narrowly** (decision 4) |
| GNC-GUI-01 | no corridor or keep-out violation | keep-out 0 of 850, closest 10.17 m; **corridor: 6 stuck-off runs**, <= 0.27 m | 0 of 24, closest 11.88 m | 1 keep-out, 1 corridor | keep-out **passes**; corridor **fails** in stuck-off (decision 7) |
| GNC-GUI-02 | hold error <= 0.5 m, speed <= 2 cm/s, steady | **5 of 497** over: 4 / 1 / 0 (worst 0.76 m, 3.5 cm/s) | **2 of 23** (7804 0.51 m, 7807 0.64 m) | 18 of 476 | **fails in 1% of runs** |
| GNC-GUI-03 | trans <= 1.5, att <= 0.1, abort <= 0.15, total <= 3 m/s | trans <= 0.68; att > 0.1 in 1 of 497 HOLD runs (0.17) and in 16 fault runs; abort <= 0.087 (delivered); total <= 0.76 | trans <= 0.38, att <= 0.057, total <= 0.41 | att > 0.1 in 9 of 476 | rendered passes; **attitude line fails in 0.2% of nominal runs**; abort line passes |
| GNC-GUI-04 | all 11 keypoints in the image at the hold | 11 in every HOLD frame | 11 | 11 | pass |
| GNC-CTL-01 | pointing <= 2 deg | **230 of 497** HOLD runs over, up to 6.5 deg | **10 of 23** over, up to 4.3 deg | 220 of 476 | **fails** (no reaction wheels) |
| GNC-FDIR-01 | abort burn <= 2 s after the declared loss | 0 s in all 13 aborts not scripted and not after an isolation; up to 37.9 s after an isolation, by design (7d note 20) | 0 s (7809) | same | pass |
| GNC-FDIR-02 | abort envelope with navigation in the loop | 197 scripted aborts: closest 11.97 m, residual <= 1.0 mm/s, post-burn velocity error <= 6.6 mm/s | | closest 11.94 m | pass |
| GNC-FDIR-03 | false aborts <= 5%, 95% upper bound | **1 / 1 / 1: upper 2.3 / 2.3 / 4.7%** | 1 / 0 / 0 (upper 39 / 26 / 53%) | 5 / 11 / 3 (fails) | **passes** (decision 3) |
| GNC-FDIR-04 | thruster isolated <= 5 s; run ends in HOLD or a safe abort | stuck on: 47 of 47 faults that started isolated in <= 1.20 s (3 runs aborted before the onset, on NIS); stuck off: 36 isolated, 0 wrong, **7 end in APPROACH** | | stuck off: 1 of 50 unsafe | stuck on passes; **stuck off fails in 7 of 50** (decision 6) |
| GNC-FDIR-05 (new) | an abort burn after an isolation delivers to 5 mm/s; `dv_abort_m_s` is delivered | **75 of 83**; the 8 others end on the stall rule (6-25 mm/s); booking delivered | | 14 stalls up to 0.13 m/s | **fails as written** (decision 5) |
| GNC-SW-01 | C++ against Python, 1e-9 relative | 2.6e-13 on the timing case | | 2.6e-13 | pass |
| GNC-SW-04 (new) | the loop runs with either backend, the same run to 1e-9 | `tests/test_cpp_nav.py`: same mode history and final state, 2e-13 | | | pass |
| GNC-PERF-01 | YOLO + PnP + navigation <= 100 ms per frame on the PC CPU | single process, C++ filters: worst **91.2 ms** (CPU), **94.1 ms** (GPU); p99 57.2 / 32.8 ms | | 145 / 102 ms | **passes** (decision 8) |

Restart counts per run (MEKF and CW), at most: 22 / 9 / 7 in the nominal sets. The run with 22 is spin-0
seed 13138, the one spin-0 false abort (vision loss).

## What I expected (note 7) and what came

| Note 7 said | Measured |
|---|---|
| FDIR-03: floor 1 / 3-4 / 1; a pass possible, most at risk at spin 2 | 1 / 1 / 1, passes in all three |
| GUI-02: from 18 to a few | 5 |
| GUI-01: no keep-out entry from the class-B chain | none in 850 |
| NAV-06 improves; NAV-02, 03, 05, CTL-01 unchanged | NAV-06 much better; NAV-03 also 3x better (the diverged runs had dominated it); the rest as said |
| PERF-01: a pass on the worst frame is not sure | passes by 6-9% |

Not foreseen: the stuck-off runs that stay in APPROACH (finding 2). The note said nothing about stuck-off.

## The note-15 reruns

`prefix_check` compared each rerun's `log.parquet` with the first run's, up to the first run's row
count, on every column except the wall-clock ones (`t_perception_ms`, `t_render_ms`, `t_yolo_ms`,
`t_pnp_ms`, `solve_ms`):

| Set | Runs | Identical prefixes | Ran longer |
|---|---|---|---|
| `mc_7e_abort` → `_r2` | 200 | 200 | 36 |
| `mc_7e_fault_stuck_off` → `_r2` | 50 | 50 | 4 |
| `heldout_7e_spin0` seed 7809 → `_r2` | 1 | 1 | 1 |

The tables above use the `_r2` sets. Two FDIR-05 misses (13528, 13542) were cut-off burns, and they
deliver in the rerun. The longer tails add 2 CW restarts, both under 5 mm/s.

## Timing and the C++ filters (GNC-PERF-01)

Single-process runs on an idle PC, rendering and the first frame excluded, as in 7d:

| Run | YOLO on | frames | mean | 99th percentile | worst frame | YOLO + PnP alone, worst |
|---|---|---|---|---|---|---|
| seed 7702, 120 s from 13 m, 2 deg/s | CPU | 1 200 | 38.8 ms | 57.2 ms | **91.2 ms** | 83.5 ms (INIT) |
| seed 7703, spin 2, full approach and HOLD (1267 s) | GPU | 12 676 | 21.6 ms | 32.8 ms | **94.1 ms** | 35.9 ms |

The filters on the 3000-step case (seed 9100, `gnc/time_filters_7d.py`), re-timed at 1f81f64:

| Filter | C++ mean / 99th / worst | Python mean / 99th / worst |
|---|---|---|
| MEKF (18 states) | 12.0 / 24.9 / 2578 us | 1557 / 7636 / 15 744 us |
| CW EKF (10 states) | 1.4 / 2.4 / 12 us | 115 / 284 / 4109 us |

C++ and Python agree to 2.6e-13 relative.

## Proposed next (not done)

In the order of the evidence. Each needs tuning seeds and a held-out campaign of its own.

1. **Accelerometer input on mismatch** (finding 2): the CW EKF propagates on the measured acceleration
   only while it differs from the commanded one by more than the thruster monitor's level. This should
   keep variant A's stuck-off gain without its noise in HOLD.
2. **The NIS-divergence aborts** (10 of 14 nominal aborts): a diagnosis like note 2, on the read seeds
   13000-13849.
3. **The navigation step's Python remainder in C++** (the start-up check and the MEKF search), for
   PERF-01 margin.
4. **Reaction wheels** for GNC-CTL-01 (proposed since 7d note 16; the owner's rule keeps them out).

## Known limits

As in 7d (training renderer, view-field model, no far leg, no eclipse), and:
- The rendered set (24 runs) can tell a few per cent from tens of per cent, nothing finer.
- A burst of bad frames longer than 150 frames is adopted (note 3.6).
- 7e's tuning set is R7's held-out set. Those numbers are in-sample and are not quoted above.
