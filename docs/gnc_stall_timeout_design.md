# Time-out for a stalled approach: design note

Written 2026-12-05. Background: `docs/gnc_stuck_off_diagnosis.md`, option B. Branch `stall-timeout`.

## 1. Problem

Nothing ends an approach that never reaches HOLD. With a dead thruster the guidance can settle outside the hold
box and the run stays in APPROACH until it stops.

## 2. Measurement

Time from APPROACH entry to HOLD entry in finished campaigns (read seeds):

| Runs | Shortest / median / longest, s |
|---|---|
| fault-free sets, long window (spin 0, spin 2, back-lit, long measurement fault; 650 runs) | 613 / 740 / 856 |
| spin 0 with the ambiguity margin (100) | 625 / 733 / 813 |
| stuck-off, long window and margin (149 of 200 reach HOLD) | 564 / 747 / 1488 |
| stuck-off, 1 s monitor and margin (160 of 200) | 460 / 745 / 1791 |

APPROACH is entered at most 262 s into a run. Runs are 2000 s long.

## 3. Requirement

**GNC-FDIR-09 (new).** An approach that has not reached HOLD 1500 s after APPROACH entry ends in ABORT.

## 4. Decisions

| ID | Decision | Reason |
|---|---|---|
| TMO-D1 | A fixed time in APPROACH, not a progress measure | one number, no new estimate to trust |
| TMO-D2 | T = 1500 s: of 1000, 1200 and 1500 s, the largest that exceeds 1.25 times the longest fault-free approach (1070 s) and still leaves 150 s of the run for the abort after the latest APPROACH entry | a longer T cuts off fewer fault isolations that come late |
| TMO-D3 | The abort is the existing one, from the estimate at that moment | no new manoeuvre |
| TMO-D4 | Configured as `gnc.modes.approach_timeout_s`; absent is today's behaviour | old scenarios reproduce |

No tuning runs: a run is identical to its base until the time-out fires, so the effect of T on when it fires is
read from the runs above.

## 5. What it costs

- A fault that would have been isolated after T is not: the abort starts with the dead thruster open to command and
  the burn flown without knowing of it. On the read stuck-off set with the long window, 4 of 200 runs aborted for
  another reason later than 1500 s in APPROACH.
- A run that would have reached HOLD after T now aborts.

## 6. Held-out

Two arms at one tagged commit, on top of the design adopted before this one. Base without the key, new with it.
Seeds: spin 0 23000-23199, spin 2 23200-23399, back-lit 23400-23499, stuck off 23500-23699, stuck on 23700-23799,
scripted abort 23800-23999, stuck off with the long window off 24000-24199 (where stalls are known to occur).

| ID | Criterion |
|---|---|
| TMO-01 | the full test suite passes, frozen baselines included |
| TMO-02 | every run of both arms present, one commit, no dirty run |
| TMO-03 | spin 0, spin 2, back-lit: no time-out, every pair equal but the timings |
| TMO-04 | no run of the new arm ends in APPROACH |
| TMO-05 | no keep-out entry; in no set more runs with a corridor violation than base |
| TMO-06 | a run differs from base only if base had not reached HOLD or aborted by T after APPROACH entry |
| TMO-07 | time-out aborts: every burn ends (finished or stalled); none over 5 mm/s onboard unless stalled |

**Adopt** if TMO-01 to TMO-07 hold. Reported, not criteria: delivery against truth of the time-out burns,
isolations cut off, runs that would have held.

## 7. Limits

- T is chosen from runs of this 2000 s scenario and its start distance; another approach needs another T.
- It ends a stall; it does not find or remove its cause.

## 8. Held-out result: **adopted**

Run 2026-12-06 at tag `stall-timeout-r1` (5b23992): full suite 764 passed, then 2,400 runs, one commit, no dirty
run (`results/gnc/tmo_heldout.json` in the campaign worktree). Base is the adopted design; new adds T = 1500 s.

| ID | Result | Figures |
|---|---|---|
| TMO-01 | pass | 764 passed |
| TMO-02 | pass | 1,200 / 1,200 runs, one commit, none dirty |
| TMO-03 | pass | spin 0, spin 2, back-lit (500 runs): no time-out, every pair equal but the timings |
| TMO-04 | pass | ends in APPROACH: stuck off 1 / 0, stuck off with the long window off 12 / 0; none elsewhere |
| TMO-05 | pass | no keep-out entry; runs with a corridor violation: long window off 27 / 24, none elsewhere |
| TMO-06 | pass | 22 runs differ, all of them time-outs of runs that had not reached HOLD or aborted within T |
| TMO-07 | pass | 22 time-out burns, all ended; none over 5 mm/s onboard unless stalled |

Reported, not criteria:

- Time-outs: 3 of 200 stuck-off runs and 19 of 200 with the long window off; none in the 500 fault-free,
  100 stuck-on or 200 scripted-abort runs. No run that had reached HOLD in base was changed.
- **Delivery of the time-out burns: 11 of the 22 stalled** (the dead thruster cannot deliver the burn) and 11
  were over 5 mm/s against truth, largest 21 mm/s. The time-out ends the stall but not safely in the sense of
  GNC-FDIR-05; the criterion allows stalled burns.
- Isolations cut off: 9 runs (2 stuck off, 7 with the long window off) in which base would have isolated the
  thruster after T. Isolated runs: 195 / 196 and 159 / 160.
- The cause of the stall is neither found nor removed (section 7).

