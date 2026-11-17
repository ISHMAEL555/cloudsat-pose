# Phase 7b results: the navigation filters in the loop

Branch `phase7b-gnc-filter`. Design note `docs/gnc_7b_design.md` revision 2.1: the review of
revision 1 is in its section 10, the changes found while building it in 10.1. The CW EKF was tuned
on seeds 1000-1019 and the tuning committed and tagged `phase7b-tuning` (775be65) before any
held-out seed ran. The held-out campaign then found three defects; they were fixed afterwards
(tag `phase7b-fixes`, 42bfcb1) and the fixes checked on fresh seeds. **The review is first on this page. Every held-out number after it
is from the code at the tuning tag, as measured; the fixed code's numbers are in their own section
and come from seeds no earlier run used.**

## End-of-7b review (2026-11-14)

The project owner delegated this review to Claude ("You do the review of 7b and start 7c"). The
decisions, the reasons and the extra findings are below; the changes they make were verified on
fresh seeds 5000-5049 and 5100-5119 ("Verification of the reviewed baseline" below) before 7c started.

### Decisions

| # | Question | Decision | Reason |
|---|---|---|---|
| 1 | NAV-03: the Euler-propagation MEKF | **Operational from now on**; the frozen Phase 6 filter runs as the shadow on the same frames. NAV-03 is **not relaxed** | It is better on every navigation number that the held-out runs measured (spin rate 4 to 15 times, attitude 1.33-1.67 against 1.82-1.92 deg). Relaxing a requirement because one design misses it by 3% is the owner's call, not the reviewer's; the miss stays on record. Review finding: with q_omega = 2e-8 it is over-confident under the full error model (pose NEES 20 on the 7b regression run), so q_omega was chosen on the tuning seeds with a rule written first: pose NEES <= 8 picks q_omega = 6e-7 (NEES 7.8 against 17.4 at 2e-8, `results/figures/gnc_7b/tuning_mekf_table.md`), which costs spin-rate accuracy: NAV-03 is then missed at both spins (below) |
| 2 | NAV-06 | **Navigation convergence gate in INIT**: APPROACH also needs the CW EKF's velocity sigma <= 5/3 mm/s on every axis. NAV-06 stays as written | Replaying the tuned CW EKF on the tuning seeds: the gate opens 194-233 s after the start, and after it the worst velocity error in any of 40 runs is 2.3 mm/s (99.7th percentile <= 1.7 mm/s). Waiting at the V-bar start point costs nothing (it is a CW equilibrium) and no abort trigger is armed in INIT. The fallback abort beyond 60 m (1.1 m/s, 110 s burn) is rejected as disproportionate |
| 3 | Back-lit false aborts | **Hand the filters the back-lit R on back-lit frames** (`errors.yaml: lighting.report_inflated_r: true`). Separating gate rejections from missing solutions in the vision-loss counter is **deferred to 7d** (FDIR) | On fresh seeds it took the back-lit set from 12 to 20 of 20 reaching HOLD and the MEKF NEES from 14.2 to 5.5. It assumes the pipeline knows when a frame is back-lit; in 7c that must come from the Sun direction, which the chaser knows from ephemeris and its own attitude (the 7c note says how) |
| 4 | NAV-04 partial | **Accepted for 7b**; the CW EKF's correlated fraction, tau and q_v are re-tuned on 7c's rendered tuning seeds | The CW EKF's NEES runs from 1.0 to 8.1 over the f_o sweep: it is consistent only for the error structure it was tuned on, and that structure is what 7c measures |
| 5 | The two post-campaign fixes | **Accepted** into the baseline, with the CW EKF lock-out guard | Correctness fixes, unit-tested; the 7a regression is unchanged |

### Further findings of the review

1. **Lighting held constant per run is wrong for a 30-minute approach.** The Sun direction in H turns
   at the orbit rate n, 108 deg over 1800 s, and the 705 km orbit spends about a third of each orbit
   in eclipse. The design note's sentence "a back-lit geometry lasts longer than a run" (section 3.2,
   item 5) is wrong. 7b's forced back-lit set is therefore a worst case (back-lit for the whole run),
   and eclipse was not modelled at all. 7c renders with the real Sun geometry and must treat eclipse.
2. **False-abort rate has no requirement value.** 5 of 200 normal-light runs aborted when a burst and
   a fault happened to be adjacent; whether 2.5% per approach is acceptable depends on a number
   GNC-FDIR-01 does not give. 7d sets it, with the Clopper-Pearson bound.
3. **The attitude delta-v line is an upper bound**, since opposing translation pulses in one step are
   booked as attitude. The firm 0.1 m/s line stands; a per-thruster split is a 7d accounting item.
4. **The Euler MEKF's spin-rate error at 2 deg/s is set by the assumed inertia error** (5-8%). Its
   sensitivity was not measured; 7d's Monte Carlo disperses the inertia error.
5. **The dirty provenance flag of the held-out runs** is accepted with the explanation on this page;
   campaigns now run from a clean tree.

7b is closed with these decisions. The verification of the changed baseline follows.

### Verification of the reviewed baseline (tag `phase7b-reviewed`, 05aaac2, clean tree)

140 runs on fresh seeds: 0 deg/s and 2 deg/s (5000-5049), forced back-lit (5100-5119, now with the
back-lit R), scripted abort at 30 m (5000-5019). Pooled RMS over the HOLD steady state; velocity
over every APPROACH and HOLD sample.

| Requirement | 0 deg/s | 2 deg/s | Back-lit | Verdict |
|---|---|---|---|---|
| reached HOLD | 50 of 50 | 50 of 50 | 19 of 20 | the one abort: a fault, a burst and two failures in a row at 90 m (adjacent outage events) |
| GNC-NAV-01 boresight / lateral, % of 13 m | 0.65 / 0.11 | 0.58 / 0.08 | 0.57 / 0.10 | pass, 3.1x |
| GNC-NAV-02 attitude | 1.77 deg | 1.70 deg | 2.60 deg | **pass in every set** (back-lit was 3.11 deg) |
| GNC-NAV-03 spin rate (frozen shadow) | 0.102 (0.430) deg/s | 0.121 (0.426) deg/s | 0.156 (0.487) deg/s | **fails by 2% / 21% / 56%**: the price of a consistent filter |
| GNC-NAV-04 pose NEES / CW NEES, run medians | 7.8 / 6.9 | 8.4 / 3.0 | 9.6 / 3.2 | partial, as decided |
| GNC-NAV-05 outliers rejected | 28 600 of 28 600 | 23 699 of 23 699 | 29 711 of 29 711 | pass |
| **GNC-NAV-06** velocity 99.7th pct, worst axis | **1.0 mm/s** | **1.1 mm/s** | **1.4 mm/s** | **pass, 3.5x** (was 27-52 mm/s); largest single sample 2.5 mm/s |
| APPROACH entered (the convergence gate) | 210-361 s | 209-262 s | 244-335 s | |
| GNC-GUI-01 / CTL-01 | 0 violations, 0.33 deg | 0, 0.37 deg | 0, 0.28 deg | pass |
| GNC-GUI-02 steady error / speed | 0.26 m / 1.8 mm/s | 0.23 m / 3.0 mm/s | 0.21 m / 3.6 mm/s | pass |
| GNC-GUI-03 total / attitude delta-v, worst | 0.62 / 0.049 m/s | 0.62 / 0.047 m/s | 0.63 / 0.063 m/s | pass (0.91 m/s before: no velocity chasing at 100 m) |
| GNC-PERF-01 navigation step, mean / worst | 3.5 / 86 ms | 3.5 / 34 ms | 3.5 / 30 ms | pass; the 86 ms is one step under 15 parallel runs |

The scripted aborts at 30 m: velocity error at the trigger 0.5 mm/s worst axis, true post-burn
velocity within 2.9 mm/s of v_post, minimum distance 28.0 m. **With the convergence gate, the
measured velocity bound inside every range band is below 2 mm/s, so the 7a abort design holds at
every trigger** (the closed form passes at 5 mm/s, `docs/gnc_7a_results.md`); the fallback design
is not needed.

**7b is closed.** Open on its record: NAV-03 (spin rate; relax it, or accept an over-confident
filter, is the owner's choice), NAV-04 (partial; re-tuned in 7c), the false-abort rate (a 7d
requirement value), and the known limits above.

## Summary

| ID | Requirement | Held-out result (normal light, 0 and 2 deg/s) | Verdict |
|---|---|---|---|
| GNC-NAV-01 | position error at the hold <= 2% of range, 1 sigma, per axis | boresight 0.71% / 0.57%, lateral 0.07-0.10% | pass, 2.8x |
| GNC-NAV-02 | attitude error <= 3 deg, 1 sigma | 1.82 / 1.92 deg; back-lit 3.11 deg | pass in normal light; **fails back-lit** |
| GNC-NAV-03 | spin-rate error <= 0.1 deg/s, 1 sigma | frozen MEKF 0.43 / 0.44 deg/s; Euler variant 0.029 / 0.103 deg/s | **frozen fails** (4.4x); Euler variant passes at 0 deg/s, **fails by 3% at 2 deg/s** |
| GNC-NAV-04 | NEES and NIS ensemble within the 95% band | MEKF NEES 5.4 / 5.9 (73% / 88% of steps inside); CW EKF NEES 5.8 / 3.9 (89% / 2%); NIS below (MEKF) and above (CW) | **partial**: see the consistency section |
| GNC-NAV-05 | >= 99% of injected outliers rejected | 18 403 of 18 410 / 19 246 of 19 246; lower 95% bound 99.93% / 99.98% | pass |
| GNC-NAV-06 | velocity knowledge <= 5 mm/s per axis, 99.7% | pooled over APPROACH and HOLD 27.0 / 29.8 mm/s; after the CW EKF's first 200 s <= 2.2 mm/s; at the abort triggers <= 0.56 mm/s | **fails as written** (first 200 s); passes after convergence with 2.3x |
| GNC-GUI-01 | zero corridor or keep-out violations | 0 in the 120 held-out runs of the three main sets; 1 of all 390 runs at the tag (sweep seed 2049, the guidance defect: corridor left by up to 12.2 m) | pass in the main sets; **1 violation from a defect, since fixed** |
| GNC-GUI-02 | hold error <= 0.5 m, speed <= 2 cm/s, from 120 s after entry | worst 0.21 m, 3.1 mm/s | pass, 2.4x and 6.5x |
| GNC-GUI-03 | delta-v: trans <= 1.5, att <= 0.1 (made firm here), abort <= 0.15, total <= 3 m/s | worst 0.85 / 0.061 / 0.095 / 0.91 m/s | pass; attitude line confirmed at 0.1 m/s (1.6x); one back-lit run 0.217 m/s, a guidance defect |
| GNC-CTL-01 | pointing <= 2 deg in APPROACH and HOLD | worst 0.97 deg (normal light, 100 runs); one sweep run lost the target (guidance defect) | pass, 1.0 deg; **thruster-only attitude control kept as a design choice** |
| GNC-FDIR-01 | abort burn <= 2 s after vision loss; false-abort rate | burn 1.4-1.5 s after the fault starts (40 of 40); false aborts 1 of 50 / 1 of 50, and 10 of 20 back-lit | timing pass; **back-lit false aborts fail** |
| GNC-FDIR-02 | abort envelope with navigation in the loop | 40 scripted aborts and 40 fault aborts: no keep-out entry, post-burn velocity error <= 4.1 mm/s against an 10.7 mm/s budget; closed form passes inside 60 m with the measured bound, fails beyond 60 m unless the fallback design is used | pass inside 60 m; **beyond 60 m only with the fallback** |
| GNC-PERF-01 | perception + filter <= 100 ms (filter part, PC) | navigation step 3.2 ms mean, 47.5 ms worst | pass |
| GNC-SW-02 | fixed-seed regression | the 7a regression reproduces unchanged; 7b regression `tests/test_sim_7b.py` (`scenario_7b_regression.yaml`, seed 1000, 30 m start) stored after the fixes | pass |

The failures, with their causes, are below. None was tuned on the held-out seeds.

## The fixed code on fresh seeds (tag `phase7b-fixes`)

160 runs from a clean tree at 42bfcb1, on seeds no earlier run used:

| Set | Seeds | Final mode | Guidance fallbacks / cold restarts | Violations | Pointing, worst | Outliers rejected |
|---|---|---|---|---|---|---|
| 2 deg/s | 4000-4049 | 46 HOLD, 4 ABORT | 0 / 0 | 0 | 0.39 deg | 18 706 of 18 706 |
| 0 deg/s | 4000-4049 | 49 HOLD, 1 ABORT | 0 / 0 | 0 | 0.43 deg | 19 386 of 19 392 |
| Back-lit, nominal R (the rev 2 design) | 4100-4119 | 12 HOLD, 8 ABORT | 0 / 0 | 0 | 0.36 deg | 19 538 of 19 538 |
| Back-lit, back-lit R handed to the filter (option) | 4100-4119 | **20 HOLD** | 0 / 0 | 0 | 0.40 deg | 27 080 of 27 080 |
| Scripted abort 90 s into HOLD | 4000-4019 | 20 ABORT | - | 0 | - | - |

- **Guidance:** with the soft speed bound no QP failed in 160 runs, so the status check never had
  to act; it is covered by `tests/test_guidance.py`.
- **Quiet window:** all 19 scripted HOLD aborts ran with a calibrated accelerometer (15 of 19
  before); the 20th run aborted on back-lit vision loss before HOLD. Worst post-burn velocity error
  2.3 mm/s, velocity error at the trigger 0.31 mm/s, 12.1 m minimum distance.
- **The five aborts in the normal-light sets** have the two causes already seen: two back-lit runs
  (gate rejections of clean frames, 13 of the last 15) and three adjacent outage events (a 10-frame
  fault followed directly by a 5-frame burst). Over the 200 normal-light runs at the tag and after
  the fixes, adjacent outage events caused 5 aborts (2.5%): a property of the assumed outage rates
  (one burst and one fault per 300 s), not of the filters.
- **Lighting-aware R** removes the back-lit false aborts on these 20 seeds (20 of 20 reach HOLD
  against 12 of 20), with no restarts (7 with the nominal R), MEKF NEES 5.5 against 14.2, NIS 4.8
  against 9.2, attitude 2.84 deg against 2.99 deg (NAV-02 passes back-lit), spin rate 0.49 against
  0.69 deg/s. This is the evidence for decision 3 below.


## What was run

| Set | Scenario | Seeds | Runs | Use |
|---|---|---|---|---|
| Tuning | `scenario_7b_spin0.yaml`, `scenario_7b_spin2.yaml` | 1000-1019 | 40 | CW EKF tuning by replay |
| Held-out, 0 deg/s | `scenario_7b_spin0.yaml` | 2000-2049 | 50 | requirement rows |
| Held-out, 2 deg/s | `scenario_7b_spin2.yaml` | 2000-2049 | 50 | requirement rows |
| Forced back-lit, 2 deg/s | `scenario_7b_backlit.yaml` | 3000-3019 | 20 | back-lit rows |
| f_o sweep, 2 deg/s | `scenario_7b_spin2_fo0p0`, `_fo0p03`, `_fo0p5` | 2000-2049 | 150 | NAV-06 against the assumed field |
| Scripted aborts | `scenario_7b_abort_approach`, `_abort_hold` | 2000-2019 | 40 | FDIR-02, NAV-06 at the trigger |
| Faults | `scenario_7b_fault_long`, `_burst15` | 2000-2019 | 40 | the Phase 5 known limit, FDIR-01 timing |
| Confirmation (fixed code) | spin 0, spin 2, back-lit, back-lit aware R, HOLD abort | 4000-4049, 4100-4119 | 160 | the fixes |

Each run directory `results/gnc/<set>/seed_NNNN/` holds the configs as used, `provenance.json`
(seed, config hash, commit, dirty flag), `log.parquet` and `summary.json`. **Provenance note:** all
350 held-out runs record commit 775be65 with the dirty flag set. While the campaign ran, the
working tree differed from the tag only in `gnc/plots_7b.py`, `gnc/report_7b.py`,
`gnc/abort_envelope.py`, `tests/test_abort.py` and new figure files (`git status` at the time); no
simulation run imports any of them, so every run executed the tagged code. The confirmation runs
were made from a clean tree and record 42bfcb1, not dirty.

Figures: `results/figures/gnc_7b/`. Numbers: `results/gnc/requirements_7b.json`
(`gnc/report_7b.py`) and `results/gnc/report_7b.json` (`gnc/plots_7b.py`).

## Tuning (seeds 1000-1019)

Forty closed-loop runs at 873260b; the CW EKF was then replayed offline on their logged inputs for
48 candidates (`gnc/tune_7b.py`; the replay reproduces the closed loop to 1e-9). The selection rule
was written before the grid ran: among candidates with pooled mean NEES in [4.5, 8], the smallest
worst-axis 99.7th percentile of the velocity error. It chose **q_v = 1e-9 m²/s³, correlated
fraction 0.6, tau = 10 s** (rev 2 values 1e-8, 0.4, 1.3 s): mean NEES 5.0 against 15.8. Full table:
`results/figures/gnc_7b/tuning_table.md`.

The grid exposed a **CW EKF lock-out**: with fraction 0.8 and tau >= 10 s, one early rejection at
95 m was followed by the rejection of every one of the next 16 000 frames, and the estimate drifted
open-loop by hundreds of metres. The CW EKF has no restart of its own in the rev 2 design. It now
re-initialises after 20 consecutive MEKF-accepted frames fail its gate (`nav.yaml:
cw_ekf.restart_after_rejections`), in the loop and in the replay. The chosen candidate never
needed it on the tuning or held-out seeds.

## Thruster minimum on-time and pointing (GNC-CTL-01)

20 ms minimum on-time by pulse accumulation (`gnc/pulses.py`), impulse kept to one pulse per
thruster. With perfect navigation the nominal run's pointing is 0.45 deg worst and 0.14 deg in
steady state (the limit cycle; 0.1 deg predicted). With the filters in the loop, 100 held-out runs
in normal light give 0.97 deg worst (spin 0 seed 2005, at the APPROACH entry itself: the acquisition
gate tests the estimated pointing, which differs from the truth by the navigation error) and 0.38 deg
worst after 100 s. **Thruster-only attitude control passes 2 deg with 1.0 deg of margin and is kept
as a design choice** (rule of the design note, section 5). Delta-v for attitude: worst 0.061 m/s in
normal light, so the provisional 0.1 m/s line of GNC-GUI-03 is confirmed (1.6x). Hold speed in
steady state rises from 0.06 mm/s (7a) to 1.1-3.1 mm/s: the pulses plus the estimation error.

![pointing and position error, first spin-2 seed](../results/figures/gnc_7b/errors_heldout_7b_spin2.png)

## Navigation accuracy (GNC-NAV-01 to 03)

Pooled RMS over the HOLD steady state of the runs that reached HOLD:

| Set | Boresight, % of 13 m | Lateral x / y, % | Attitude, frozen / Euler | Spin rate, frozen / Euler |
|---|---|---|---|---|
| 0 deg/s (49 runs) | 0.71 | 0.10 / 0.09 | 1.82 / 1.33 deg | 0.43 / 0.029 deg/s |
| 2 deg/s (49 runs) | 0.57 | 0.08 / 0.07 | 1.92 / 1.67 deg | 0.44 / 0.103 deg/s |
| Back-lit (10 runs) | 0.70 | 0.12 / 0.11 | 3.11 / 2.45 deg | 0.71 / 0.117 deg/s |

- **NAV-01 passes** with 2.8x on the boresight. It includes the +0.30% range bias, which no
  filter can see; the CW EKF carries it as a consider state.
- **NAV-02** passes in normal light. Every run above 3 deg is back-lit, and the back-lit set's
  1.4x larger measurement error puts it at 3.11 deg: a fail.
- **NAV-03 fails with the frozen MEKF** (0.43 deg/s), as section 7 of the note predicted. Under
  decision 7 the Euler-propagation variant was built and run as a shadow on the same frames, with
  its constants fixed before any run (model inertia with an assumed 5-8% error, q_omega 2e-8). It
  cuts the spin-rate error 4 to 15 times: 0.029 deg/s at 0 deg/s (pass) and 0.103 deg/s at 2 deg/s,
  **a 3% miss**; back-lit 0.117. Its value at 2 deg/s is set by the assumed inertia error. Nothing
  in guidance or control uses the spin rate in 7b, so switching the operational filter to the
  variant is a decision for the review, not something 7b did.

## Consistency (GNC-NAV-04)

![ensemble consistency, 2 deg/s](../results/figures/gnc_7b/consistency_heldout_7b_spin2.png)

Ensemble average per time step over the runs present at that step, against the 95% band chi2(N n)/N:

| Set | MEKF NEES (6) | CW EKF NEES (6) | MEKF NIS (6) | CW EKF NIS (3) |
|---|---|---|---|---|
| 0 deg/s | 5.4, 73% inside, 27% below | 5.8, 89% inside | 4.9, 35% inside, 65% below | 3.7, 59% inside, 41% above |
| 2 deg/s | 5.9, 88% inside | 3.9, 2% inside, 98% below | 5.0, 44% inside, 56% below | 3.7, 58% inside, 42% above |
| Back-lit | 14.5, 96% above | 5.9, 86% inside | 9.2, 68% above | 5.1, 51% above |

- The MEKF is consistent in normal light (as in Phase 6); its NIS sits below the band because the
  white 0.6 R is larger than the generator's white part at 10 Hz (Phase 6's reading carries over).
- The CW EKF is consistent at 0 deg/s and **pessimistic at 2 deg/s** (3.9): the tuning pooled both
  spins to a mean of 5.0, and the tumble moves the orientation field's error into the slow band the
  10 s Gauss-Markov model over-covers. The f_o sweep shows the dependence directly: CW NEES 1.0,
  1.4, 3.9 and 8.1 for f_o = 0, 0.03, 0.20 and 0.50. The filter is consistent only for the error
  structure it was tuned on, and the real f_o is unknown until 7c.
- Back-lit, the MEKF is optimistic by the measured 2.4x, as section 3.2 of the note expected: the
  filter is handed the nominal R.

So NAV-04 is met for the MEKF's NEES in normal light and for the CW EKF's NEES at 0 deg/s, and not
otherwise. This is reported as a partial fail.

## Outliers and faults (GNC-NAV-05, FDIR-01)

- Random gross frames, 5- and 10-frame bursts and 5- and 10-frame same-bias faults: 37 649 of
  37 656 rejected by the MEKF gate over the 100 normal-light runs (lower 95% bound 99.97%), and
  19 592 of 19 592 back-lit.
- **The long same-bias fault** (20 frames, 90 s into HOLD, the Phase 5 known limit): 20 of 20 runs
  abort on vision loss 1.4-1.5 s after the fault starts and **no fault frame is ever accepted**.
  The vision-loss rule at 15 frames now acts before the MEKF restart at 20 could adopt the fault,
  so the known limit becomes an abort. The burn then starts in the same control step; worst
  post-burn velocity error 2.4 mm/s; minimum distance 12.1 m.
- **15-frame burst** (90 s into HOLD): 20 of 20 abort, 1.4-1.5 s after the start, same burn figures.
- **False aborts in normal light: 1 of 50 at each spin** (one-sided 95% upper bound 9.1%). Both are
  seed 2016: a 10-frame burst followed directly by a 5-frame fault and a failed frame, 15 frames
  without a valid solution. The rule did what it says; the outage model's independent events can
  join into one long enough to trigger it.
- **False aborts back-lit: 10 of 20.** The MEKF gate rejects 22% of the clean back-lit frames
  (0.2% in normal light), because the errors are drawn from the 2.1-2.8x larger back-lit R and the
  filter is handed the nominal R, as a pipeline that does not know the lighting would. Runs of 15
  rejected clean frames trigger vision loss with the target in full view. Not predicted in the
  note. Remedies for review: give the pipeline the lighting (the Sun direction is known from
  ephemeris) and hand the filter the back-lit R (the confirmation section tests this), or separate
  "no solution" from "gate rejection" in the vision-loss counter.

## Velocity knowledge and the abort envelope (GNC-NAV-06, FDIR-02)

![velocity error exceedance](../results/figures/gnc_7b/velocity_exceedance.png)

99.7th percentile of |v error| in H over the APPROACH and HOLD samples, worst axis (along-track):

| Set | pooled | < 15 m | 15-30 m | 30-60 m | > 60 m |
|---|---|---|---|---|---|
| 0 deg/s | 27.0 mm/s | 0.8 | 1.3 | 1.0 | 45.5 |
| 2 deg/s | 29.8 mm/s | 0.6 | 1.2 | 1.2 | 46.0 |
| Back-lit | 52.3 mm/s | 0.7 | 1.0 | 1.3 | 82.6 |
| At the scripted triggers (30 m, HOLD) | 0.56 mm/s worst | | | | |

**GNC-NAV-06 fails as written**, because the criterion pools every APPROACH sample and the approach
starts at 100 m, where the CW EKF has just started. Replaying the tuned filter on the tuning seeds
splits the error by time since the filter started: 66 mm/s (99.7%) in the first 100 s, 9.7 in the
next 100 s, 2.2 from 200 to 300 s and 1.0 after. An initial velocity sigma of 0.02 m/s instead of
0.1 (the plan knows the velocity to 0.01) halves the pooled figure to 10.8 mm/s but not the first
100 s. **Correction of an earlier reading:** before the sweep ran, the progress file attributed this
to the orientation field; the sweep refutes it (pooled 25.1, 25.7, 29.8 and 31.9 mm/s for f_o = 0,
0.03, 0.20 and 0.50). The field does set the value inside 60 m: 0.3, 0.6, 0.6 and 0.9 mm/s at the
hold for the same f_o, with 5x margin even at 0.50.

![velocity bound against the orientation-field fraction](../results/figures/gnc_7b/fo_sweep.png)

GNC-FDIR-02, the 7a closed-form envelope rerun with the measured bounds (`gnc/report_7b.py`):

| Triggers | eps_v used | 7a design, v_post (0.060, 0.025, 0) | Fallback design |
|---|---|---|---|
| All, pooled bound | 52.3 mm/s | **fails**: drifts toward the target, 1.2 m minimum | v_post (0.64, 0.16, 0) m/s: 12.5 m, 0.77 m/s, 77 s burn |
| < 15 m | 0.8 mm/s | pass, 11.3 m | not needed |
| 15-30 m | 1.3 mm/s | pass, 13.7 m | not needed |
| 30-60 m | 1.3 mm/s | pass, 27.8 m | not needed |
| > 60 m | 82.6 mm/s | **fails** the drift rule (12.7 m minimum, drifts toward) | v_post (0.96, 0.24, 0) m/s: 60.7 m, 1.1 m/s, 110 s burn |

The simulated aborts agree with the closed form inside 60 m: 80 aborts (scripted at 30 m and in
HOLD, long fault, 15-frame burst) with no keep-out entry, the burn in the same control step, and
the true post-burn velocity within 4.1 mm/s per axis of v_post against an eps_v + e_acc budget of
10.7 mm/s. Beyond 60 m the fallback works on paper but needs an abort burn ten times larger than
the 0.15 m/s line; the better remedy is not to start the approach before the CW EKF has converged:
**proposed for review, a navigation convergence gate in INIT** (APPROACH only when the CW EKF's
velocity sigma is below 5/3 mm/s per axis, by analogy with the attitude acquisition gate). With the
tuning-seed replay that is about 200 s of station-keeping at 100 m.

## Comparison with 7a

| Measure | 7a nominal | 7b, 0 deg/s, median / worst | 7b, 2 deg/s, median / worst | 7b back-lit, median / worst |
|---|---|---|---|---|
| APPROACH entered | 22.9 s | 30.7 / 33.4 s | 30.5 / 33.3 s | 31.7 / 34.6 s |
| HOLD entered | 1464 s | 1468 / 1537 s | 1474 / 1548 s | 1479 / 1572 s |
| hold error, entry | 0.43 m | 0.38 / 0.55 m | 0.39 / 0.50 m | 0.37 / 0.48 m |
| hold error, steady | 1.2 mm | 86 / 210 mm | 91 / 167 mm | 119 / 194 mm |
| hold speed, steady | 0.06 mm/s | 1.1 / 1.7 mm/s | 1.7 / 3.1 mm/s | 2.4 / 4.1 mm/s |
| pointing, APPROACH + HOLD | 0.41 deg | 0.25 / 0.97 deg | 0.24 / 0.36 deg | 0.25 / 0.32 deg |
| delta-v trans / att / total | 0.376 / 0.042 / 0.417 | 0.644 / 0.037 / 0.680 | 0.643 / 0.036 / 0.679 | 0.669 / 0.049 / 0.720 |
| worst delta-v total | | 0.834 m/s | 0.914 m/s | 1.15 m/s |
| MPC slack, worst | 1e-30 | 1e-30 | 1e-30 | 1e-30 |
| final mode | HOLD | 49 HOLD, 1 ABORT | 49 HOLD, 1 ABORT | 10 HOLD, 10 ABORT |

The steady hold error is now the estimate's error (the MPC holds the estimate at the hold point): 7a's
1.2 mm becomes 9 to 21 cm, a pass with 2.4x where 7a had 400x, as section 7 of the note predicted.
Translational delta-v grows by 0.27 m/s (+70%): the MPC acting on mm/s-level velocity noise and the
pulse dither. In 7a's accounting split, opposing translation pulses that cancel within a step are
booked as attitude, so the attitude line is an upper bound.

## Defects found by the held-out campaign, and what was done

1. **Guidance used an unsolved QP.** A back-lit velocity estimate of 0.17 m/s against the hard
   0.15 m/s speed bound made the QP primal infeasible; `guidance.plan` used the iterate (2e9 m/s²)
   and warm-started from it, so the solver kept failing. In 2 of the 390 runs at the tag, both back-lit:
   held-out back-lit seed 3015 (0.15 m/s of propellant in 20 s, the 0.217 m/s attitude figure) and
   sweep seed 2049 at f_o = 0.03 (six thrusters saturated, the attitude drifted at 0.8 deg/s, the
   target left the frame, the chaser left the corridor by up to 12.2 m and the run aborted at 68 m).
   7a never met it because perfect navigation
   never exceeds the bound. **Fixed** (42bfcb1): the speed bound is soft with the step's L1 slack,
   only a solved QP is used, a failure is retried cold and otherwise the previous plan's next input
   is held, clipped. The 7a regression reproduces unchanged.
2. **The quiet window equalled the calibration time** (10 s), and the mode manager sees the
   thrusters stop one step late, so the accelerometer was calibrated in 15 of the 19 HOLD aborts
   that reached the window. **Fixed**: 10.5 s.
3. **Back-lit false aborts** (above). An option for the remedy is added, off
   (`errors.yaml: lighting.report_inflated_r`); the rev 2 design stays the baseline until review.

## Known limits

- **No star tracker or gyro model for the chaser** (design note 2.5): its attitude and rate come
  from the truth. This makes NAV-01 lateral, CTL-01, NAV-06 lateral and NAV-03 upper bounds of what a
  real attitude estimate gives: 0.1 deg of attitude error is 2.3 cm laterally at 13 m, the size of
  the PnP lateral error.
- The measurement generator is the error model, not images: everything here assumes the Phase 4
  error structure holds in a sequence. 7c replaces it with rendered frames.
- The orientation-field fraction is assumed (0.20, six times the coarse measurement); the CW EKF's
  consistency depends on it (NEES 1.0 to 8.1 over the sweep).
- The range bias (+0.30%) is carried, not removed; it is unobservable with one camera.
- The CW EKF lock-out guard and the guidance fallback are new logic that no held-out or confirmation
  run needed (0 CW restarts, 0 guidance fallbacks); they are tested only by unit tests.
- Thruster misalignment, stuck thrusters, Sun dispersion and the C++ filter are 7d.

## Decisions for the review

1. NAV-03: make the Euler-propagation MEKF the operational filter (it misses 0.1 deg/s by 3% at
   2 deg/s with a 5-8% inertia error), or relax NAV-03 at 2 deg/s, or both.
2. NAV-06: add the navigation convergence gate in INIT (about 200 s at 100 m), or restate NAV-06 as
   applying after convergence, or adopt the fallback abort design beyond 60 m.
3. Back-lit: hand the filter the back-lit R when the geometry is back-lit (confirmation below), or
   separate gate rejections from missing solutions in the vision-loss rule, or both.
4. NAV-04: accept that the CW EKF is consistent only for the assumed error structure and revisit
   its tuning on rendered sequences in 7c.
5. The two code fixes made after the held-out campaign (guidance status check and soft speed bound,
   10.5 s quiet window): accept them into the baseline.
