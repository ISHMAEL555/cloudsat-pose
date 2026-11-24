# Phase 7f design note: the NIS-divergence aborts

Revision 2, 2026-11-23 (revision 1, 2026-11-19: the diagnosis). Branch `phase7f-nis-diagnosis`, from `main` at 4eb1342 (7e merged, tag
`phase7e-reviewed`). The owner asked for the diagnosis proposed by the end-of-7e review
(`docs/gnc_7e_results.md`, "Proposed next", item 2). The owner delegates the reviews to Claude.

Revision 1 was the diagnosis and a proposal, with no flight code changed. On 2026-11-23 the owner resumed the
work: revision 2 implements the proposal (section 3) and runs it (section 6).

## 1. The question

The NIS-divergence trigger (7d note 4.4) aborts when the mean MEKF NIS over the last 50 accepted frames
exceeds 13.7. In the 7e configuration it caused 10 of the 13 aborts in 850 held-out Monte Carlo runs that
were neither scripted nor after a thruster isolation, and 7 of the aborts in the 550 V2-150 tuning runs.
7e's note set them aside (7e note 10). Are they detections or false alarms, and what would remove the false
ones without losing a real detection?

Data: only seeds already read. These are the 7e held-out Monte Carlo (13000-13849, with the note-15
reruns) and the V2-150 tuning sets (11000-11549): 1400 runs and 17 NIS aborts. Nothing here spends a new
seed.

## 2. Diagnosis

### 2.1 The window replayed offline

`gnc.nis_diagnosis_7f replay` runs the window on each logged run up to its abort or end.
`tests/test_nis_diagnosis_7f.py` shows that, as coded, it is the flight rule (`fdir_nav.nis_window_step`)
step for step. As coded, it reproduces all 17 triggers at the logged abort time, or at the INIT step that
latched it.

| Window input | Triggers in 1400 runs | Largest window after INIT, runs without a trigger (99th percentile) |
|---|---|---|
| as coded: every accepted frame | 17, exactly the 17 NIS aborts | 13.56 (11.80) |
| flagged frames left out (7d note 4.4 as first written) | **0** | 11.10 (9.67) |
| frames that updated the MEKF with all six rows | **0** | 11.10 (9.67) |
| as coded, without the INIT latch | 10 | 13.56 (11.80) |

**No NIS abort survives once flagged frames are left out.** In the 10 probed runs (2.2), 92-100% of each
trigger window was flagged frames. 7 of the 17 triggered in INIT and aborted at APPROACH entry, through the
latch, 36-163 s later.

### 2.2 What the NIS is made of

`gnc.nis_diagnosis_7f probe` reruns a seed (the runs are deterministic, and each rerun reproduces its abort
time to the step). A probe on `fdir_nav.rows_nis` records the NIS of the attitude rows and of the position
rows, and the MEKF's predicted position. The 10 held-out NIS aborts:

| Run | Trigger | NIS rows in the window: attitude / position | Position error in the window: frames / MEKF / CW EKF |
|---|---|---|---|
| 13310 spin 2 | APPROACH | 0.22 / 13.59 | **0.44** / 0.06 / 0.04 m |
| 13452 back-lit | INIT | 1.04 / 12.62 | 0.11 / 0.05 / 0.15 m |
| 13549 stuck off | APPROACH | 0.48 / 13.21 | 0.06 / **0.24** / 0.16 m |
| 13556 stuck on (before the fault) | APPROACH | 0.35 / 13.42 | 0.20 / 0.22 / 0.17 m |
| 13570 stuck on (before the fault) | INIT | 0.70 / 13.11 | **0.44** / 0.15 / 0.12 m |
| 13575 stuck on (before the fault) | APPROACH | 0.77 / 13.01 | 0.57 / 0.54 / 0.29 m |
| 13614 long fault | APPROACH | 1.26 / 12.57 | 0.11 / **0.32** / 0.06 m |
| 13670 abort sweep | INIT | 0.65 / 13.12 | **0.41** / 0.18 / 0.05 m |
| 13782 abort sweep | APPROACH | 0.91 / 12.79 | **0.52** / 0.19 / 0.06 m |
| 13828 abort sweep | APPROACH | 0.02 / 13.32 | **1.60** / 0.35 / 0.41 m |

Before the flag went up, the same runs had attitude and position parts of 0.7-1.2 each.

1. **The trigger is the position rows during a flag episode.** While the flag is up and the CW EKF rejects
   the frame, the MEKF updates only its attitude rows (`fdir_nav.position_update_allowed`, 7d note 4.1).
   The window still takes the frame's full 6-row NIS, so it counts the position rows the filter has chosen
   not to use. The attitude part stays normal (0.02-1.26).
2. **Who was wrong:**
   - **5 runs: a burst of bad frames**, with the filters right (13310, 13570, 13670, 13782, 13828). The flag
     did its job, and the window then aborted on the burst it had held out. This is what 7d note 4.4 said
     the window must not do.
   - **2 runs: the MEKF's coasting position drifted** (13549 with a stuck-off thruster, 13614). The frames
     and the CW EKF were better.
   - **3 runs: nobody far off** (13452, 13556, 13575). The position innovation covariance is tight while
     the MEKF coasts (q_v 1e-8).
3. **No filter had diverged.** The CW EKF, which guidance flies on, was within 0.41 m in every run. The
   attitude error was 1.2-5.1 deg (normal in the same runs: 1.9-3.5 deg).
4. **The V2-150 rule never got its chance.** Each trigger came 5.2-9.6 s after the flag went up. That is
   50 frames, against the 150 frames after which V2-150 restarts the CW EKF.

### 2.3 How it came about

- 7d note 4.4: "the burst flag excludes flagged frames from the window, so a burst cannot trigger it".
- 7d note 18 item 3 found that the code fed every solved frame and changed it to accepted frames. That kept
  rejected bursts out. A flagged frame is still "accepted" (its attitude rows are used), so flagged frames
  stayed in.
- The bound was then set as the smallest with no trigger on the tuning runs (note 19: 13.7, from 13.68 on
  7043 in INIT). It was fitted to windows that already contained flag episodes, and by construction it
  leaves no margin. Every one of the 17 triggers is between 13.70 and 13.94.
- 7d note 18 also records that the window has no demonstrated detection beyond its unit test.

## 3. Proposal (revision 9)

**The window takes the NIS of frames that updated the MEKF with all six rows.** That is, accepted and
`position_update_allowed`. A frame used for attitude only does not enter it. This is 7d note 4.4's
intent, stated by the rows the update used. It is one condition in `gnc/navigation.py` (the
`nis_window_step` call), behind a setting `fdir.nis_window_input: accepted | full_update` (default
`accepted`, so 7d and 7e scenarios run unchanged).

- **The bound stays 13.7.** It is not refitted: the 7d rule ("the smallest bound with no trigger") would put
  it at 11.10, at the edge again. 13.7 is 2.6 above the largest window and 4.0 above the 99th percentile.
- **The INIT latch stays.** With the new input, INIT windows peak at 8.0. The latch then only matters for a
  real INIT divergence, where aborting at APPROACH entry is right.
- **What the window still detects:** a filter that takes frames in full while its NIS stays high. During a
  flag episode, protection is V2-150's streak restart (15 s) and the vision-loss rule (30 s), as 7e
  designed.

Alternatives considered:
- Feed the attitude-row NIS of flagged frames. It mixes 3-dof and 6-dof values in one mean, and no run
  needed it: attitude parts were normal.
- Raise the bound. It would treat the symptom; the windows would still be counting position rows the
  filter does not use.

### 3.1 Requirement

| ID | Requirement | Test |
|---|---|---|
| GNC-FDIR-06 (new) | the NIS window counts only frames whose six rows updated the MEKF; a frame used for attitude only cannot trigger it | `tests/test_fdir_nav.py` (window input); `gnc.nis_diagnosis_7f replay` on the regression runs |

GNC-FDIR-01 (NIS part, timing) and GNC-FDIR-03 apply unchanged.

### 3.2 What I expect, before any run

- **The 17 read NIS-abort runs** (a regression, in-sample): none aborts on NIS. Their flag episodes end by
  the flag clearing, a V2-150 restart or a vision-loss abort. I expect most to reach HOLD. 13549 and 13614
  (the MEKF drifted) are the most likely to end otherwise.
- **The other 1383 read runs are identical**, because the window never fires in them under either rule, and
  `NisWindow` changes nothing else in a run. The regression checks this on a sample, row for row.
- **Held-out:** the NIS-abort share of the false aborts falls to about 0. The nominal false aborts go from
  3 in 500 (7e) to about 1 in 500. GUI-02 may rise by a run or two where a flag episode ends in a late
  restart.

### 3.3 Seeds and cost

| Set | Seeds | Use | Cost |
|---|---|---|---|
| regression (read) | the 17 NIS-abort runs, plus 50 runs row-for-row | 3.2 | about 15 min |
| held-out Monte Carlo | 14000-14849, the 7e layout | every Monte Carlo row | about 2.3 h |
| held-out rendered | 8200-8219 (10 per spin), 8300-8303 back-lit | every rendered row | about 10.5 h |

There is no tuning campaign: no parameter is chosen. Revision 1 proposed rendered seeds 8000-8019 and
8100-8103; 8000 is the base of the 7d view-sweep streams (7d note, section 3), so revision 2 moves them to
8200-8219 and 8300-8303. No run directory, config or note uses those or 14000-14849.

## 4. Known limits

- A flag episode that hides a real divergence of the position rows is no longer caught by the window. It is
  caught by V2-150 and the vision-loss rule, up to 30 s later.
- The probe's NIS split uses the marginal blocks of the innovation covariance. The two parts do not add up
  exactly to the 6-row NIS, but in every window one of them carries almost all of it.
- The diagnosis is on the view-field Monte Carlo. The rendered held-out set had no NIS abort (7e), so the
  rendered behaviour is untested.

## 5. Decisions (delegated review of revision 1)

| # | Question | Decision | Reason |
|---|---|---|---|
| 1 | Are the NIS aborts detections? | **No: false alarms**, all 17 | Section 2.2: no filter diverged; the trigger is the position rows of frames the MEKF did not use for position |
| 2 | Is a revision 9 campaign worth it? | **Yes.** Deferred by the owner on 2026-11-19 (budget), resumed on 2026-11-23 | One condition, no tuned parameter, and a predicted effect on the largest remaining false-abort class |
| 3 | Refit the bound? | **No** | Section 3: the refit rule removes the margin by construction |

## 6. Revision 2: implementation and runs

- `fdir_nav.nis_window_value` (GNC-FDIR-06): 'accepted' is the 7d/7e rule; 'full_update' takes a frame only
  if `filters_with_fdir` updated the MEKF with all six rows (`nav.full_update`). Unknown settings are refused
  when the config loads. Tests: `tests/test_fdir_nav.py`.
- `gnc/make_7f_scenarios.py` writes `scenario_7f_*.yaml`: the 7e scenarios plus `nis_window_input: full_update`.
- `gnc/regress_7f.py`: the section 3.2 regression, from each run's saved configs.

### 6.1 Regression on read seeds (section 3.2), tag `phase7f-r9`

`gnc.regress_7f` reran the 17 NIS-abort runs and a seeded sample of 50 other read runs from their saved
configs, with `full_update` (results/gnc/regress_7f.json).

| Run | 7e | Revision 9 |
|---|---|---|
| 13310, 13452, 13614, 11254, 11277, 11282, 11334, 11382, 11468 | NIS abort | HOLD |
| 13556, 13570, 13575 (stuck on) | NIS abort before the fault | thruster stuck-on abort (isolation) |
| 13670, 13782, 13828 (abort sweep) | NIS abort | scripted abort |
| 11539 (stuck off) | NIS abort | thruster stuck-off abort (isolation) |
| 13549 (stuck off) | NIS abort | ends in APPROACH (the 7e stuck-off limit) |

- **No NIS abort is left (0/17)**, and every run now ends as its scenario intends. 13549 was the predicted
  exception (section 3.2); it joins the 7e stuck-off runs that end in APPROACH.
- **The 50 sample runs equal their logs row for row** (same length, every column except the wall-clock MPC
  solve time `solve_ms`). The first pass, without single-threaded BLAS, differed in the MEKF attitude
  columns by 1e-16 (threaded BLAS sums in another order); `gnc.regress_7f` now pins one thread, as
  `gnc.monte_carlo` does. Its 17 outcomes were the same.

### 6.2 Held-out runs (Monte Carlo 14000-14849, rendered 8200-8219 and 8300-8303, tag `phase7f-r9`)

Finished 2026-11-24 05:36 IST. `results/gnc/requirements_7f.json` (`gnc.report_7d` over the 7f sets).
The 7e column is the 7e held-out set, on other seeds: it is not a run-by-run comparison.

| Set | 7e (13000-13849) | Revision 9 (14000-14849) |
|---|---|---|
| spin 0 / spin 2 / back-lit (200 / 200 / 100) | 199 / 199 / 99 HOLD; aborts: vision loss, NIS, NIS | **200 / 200 / 99 HOLD**; 1 vision-loss abort (back-lit) |
| stuck on (50) | 47 isolated, 3 NIS aborts before the onset | **50 isolated** |
| stuck off (50) | 36 isolated, 4 HOLD, 7 APPROACH, 2 vision loss, 1 NIS | 43 isolated, 5 HOLD, 2 APPROACH |
| long fault (50) | 49 HOLD, 1 NIS | 49 HOLD, 1 vision loss |
| abort sweep (200) | 197 scripted, 3 NIS | **200 scripted** |
| rendered spin 0 / spin 2 / back-lit (10 / 10 / 4) | 9 / 10 / 4 HOLD (7809 vision loss) | 9 / 10 / 4 HOLD (8200 vision loss) |

**What the window did.** Replayed offline on the 850 held-out logs (`gnc.nis_diagnosis_7f replay`,
`results/gnc/nis_replay_7f_heldout.json`):
- with `full_update`: **no trigger**; the largest window after INIT is 10.33, 3.4 below the bound (read
  runs: 11.10);
- with the 7e rule: 3 triggers, at 13.82-13.92 (14423 and 14494 back-lit, 14761 abort sweep). On these
  seeds 7e would have had 3 false aborts in the 100 back-lit runs: upper bound 7.6%, an FDIR-03 failure.
- The window changes a run only when it fires. So every other held-out run is the run 7e's code would give
  on the same seed, and the remaining differences from the 7e column are the seeds.

**Requirements** (rows revision 9 can move; the others are the 7e ones, `docs/gnc_7e_results.md`):

| ID | 7e held-out | Revision 9 held-out | Verdict |
|---|---|---|---|
| GNC-FDIR-06 (new) | | 0 triggers in 850 runs and 17/17 regression runs; peak 10.33 | **pass** |
| GNC-FDIR-03 | 1 / 1 / 1, upper 2.3 / 2.3 / 4.7% | **0 / 0 / 1, upper 1.5 / 1.5 / 4.7%**; rendered 1 / 0 / 0 | **pass** |
| GNC-FDIR-04 | stuck on 47/47 isolated (3 aborted before the onset); stuck off 7/50 end in APPROACH | stuck on **50/50**; stuck off **2/50** end in APPROACH | stuck on passes; stuck off **still fails** (2/50) |
| GNC-FDIR-05 | 75 of 83 deliver; 8 stall | 83 of 93 deliver; 10 stall (2 stuck off, 8 stuck on) | **fails as written**, as 7e |
| GNC-GUI-01 | keep-out 0/874, closest 10.17 m; corridor 6 stuck-off runs | keep-out **0/874**, closest **8.99 m** (14547, stuck off, keep-out 7 m); corridor 5 stuck-off runs | keep-out passes; corridor fails in stuck off, as 7e |
| GNC-GUI-02 | 5 of 497; rendered 2 of 23 | **2 of 499** (worst 0.88 m); rendered **0 of 23** (worst 0.49 m) | fails in 0.4% of runs |
| GNC-NAV-06 | 48 of 497 over, worst 9.2 mm/s | 47 of 499, worst 7.7 mm/s | fails per run, by millimetres, as 7e |
| GNC-CTL-01 | 230 of 497 over | 236 of 499, up to 6.6 deg | fails (no reaction wheels) |

- **14547 (8.99 m)** is a stuck-off run: isolated, then aborted. The disagreement flag was never up (0 of
  6664 accepted frames), so revision 9 did not touch it; it is the stuck-off class on a new seed.
- **The three vision-loss aborts** (14419, 14635, 8200) are the 30 s rule; the 7e rule would not have fired
  in any of them either.
- GNC-NAV-07 was not recomputed: the window does not change restarts in a run where it does not fire.

## 7. Decisions (delegated review of revision 2)

| # | Question | Decision | Reason |
|---|---|---|---|
| 4 | Adopt revision 9 (`nis_window_input: full_update`)? | **Yes** | 0 NIS aborts in 850 held-out runs and the 17 read ones; FDIR-03 passes with more margin; the 7e rule would have failed FDIR-03 on these seeds |
| 5 | Make `full_update` the default in `nav.yaml`? | **No** | 7d and 7e scenarios must still reproduce; the 7f scenarios set it |
| 6 | Is the stuck-off result an improvement? | **Not claimed** | 7 to 2 runs in APPROACH is on other seeds; no NIS trigger in any of the 7 7e runs that ended in APPROACH, so revision 9 would not change them |
