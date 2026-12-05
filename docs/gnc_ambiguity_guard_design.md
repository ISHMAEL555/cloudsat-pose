# Thruster monitor ambiguity guard: design note

Written 2026-12-05, before any code. Branch `ambiguity-guard`, from `diagnose-wrong-thruster`.
Background: `docs/gnc_wrong_thruster_diagnosis.md`.

## 1. Requirement

**GNC-FDIR-08 (new).** Neither thruster monitor isolates a thruster unless its best fault hypothesis is clearly
better than every other one. In particular, none is isolated when two hypotheses fit exactly equally well.

## 2. Decisions

| ID | Decision | Reason |
|---|---|---|
| AG-D1 | `fdir.isolate` returns nothing unless the second-best squared weighted misfit exceeds the best by at least the margin m | the two wrong isolations had gaps of 1.19 and 1.33 |
| AG-D2 | The same rule and margin in the 1 s and the long monitor | one function; the long window has the same twin pairs |
| AG-D3 | Configured as `gnc.fdir.thrusters.ambiguity_margin`; 0 or absent is today's behaviour | old scenarios and frozen baselines stay as they are. **They keep the flaw**, the exact tie included |
| AG-D4 | A refused isolation is a dropped detection, as when no hypothesis fits; monitoring continues | no new state in the loop |
| AG-D5 | The monitor counts refusals; the summary gains `thruster_ambiguous_windows` only when the count is above zero | without it a refusal cannot be seen in a campaign |
| AG-D6 | New scenarios are copies of the `lwm` ones with the margin added | the guard is meant to be used with the long window |

## 3. What the margin bounds, and what it does not

For two hypotheses a distance d apart in weighted units, with the true one correct and unit Gaussian noise, the
wrong one wins by at least m with probability Phi(-(m + d^2) / (2 d)). This is largest at d = sqrt(m):

| m | Worst-case probability of a wrong isolation, per window |
|---|---|
| 0 (today) | 50% |
| 4 | 2.3% |
| 9 | 0.13% |
| 16 | 0.003% |

This is **per window, not per run**, and assumes the scatter used by the monitor. Misalignment is a fixed bias in
a run, not noise: the same window shape repeated can be wrong the same way each time. With three or more close
hypotheses the rule is only stricter.

What it costs, on recorded first isolations (open loop: what follows a refusal is not known from these):

| Right isolations in the 150 tuning runs and 18506 with a gap below m | m = 4 | m = 9 | m = 16 |
|---|---|---|---|
| 1 s monitor, stuck off (78) | 0 | 2 | 4 |
| 1 s monitor, stuck on (50) | 0 | 0 | 0 |
| long window, stuck off (53) | 0 | 0 | 1 |

## 4. Changes

- `gnc/fdir.py`: `isolate` takes the margin; `ThrusterMonitor` gets `ambiguity_margin` (default 0) and the
  refusal count.
- `gnc/sim.py`: pass the configured margin to both monitors; write the count to the summary.
- `gnc/make_amg_scenarios.py`, `configs/gnc/scenario_amg_mc_*.yaml` (new).
- `gnc/report_ambiguity.py` (new): tuning rule and held-out comparison.

Tests first (failing): for each of the 12 thrusters, a noise-free full-thrust stuck-off window is refused with a
margin and answers as today without one; a fault with a clear gap is still isolated; a refusal is counted and
monitoring continues; the margin reaches both monitors; without the key nothing changes.

## 5. Tuning

A guard can only remove isolations. A run in which the unguarded monitors never isolate is therefore unchanged,
so only fault sets are needed. In the loop, `lwm` scenarios, margins 0, 4, 9 and 16, all new seeds:
stuck off 19000-19199 (200), stuck on 19200-19299 (100). About 3 h.

Rule, fixed now. A margin above 0 is eligible if, against margin 0 on the same seeds: no wrong thruster; as many
stuck-on faults isolated within 5 s; at most 2 fewer correct stuck-off isolations; no more runs ending in
APPROACH; no keep-out entry. **Choose the largest eligible margin.** None eligible: stop and report.

## 6. Held-out

Two arms at one tagged commit, **base** = `lwm`, **new** = `amg`: stuck off 20000-20199 (200), stuck on
20200-20299 (100), spin 0 20300-20399 (100), scripted abort 20400-20499 (100).

| ID | Criterion (new arm unless stated) |
|---|---|
| AMG-01 | the full test suite passes, frozen baselines included |
| AMG-02 | the tests of section 4 pass |
| AMG-03 | every run of both arms present, one commit, no dirty run |
| AMG-04 | spin 0 and scripted abort: no isolation, every pair equal but the timings |
| AMG-05 | no wrong thruster in either fault set |
| AMG-06 | stuck off: at most 2 of 200 fewer correct isolations than base; at most 1 more run ends in APPROACH |
| AMG-07 | stuck on: as many isolated within 5 s as base |
| AMG-08 | no keep-out entry; in no set more runs with corridor violations than base |
| AMG-09 | fault aborts: every burn that does not stall ends within 5 mm/s onboard; at most 20% over 5 mm/s against truth |

**Adopt** if AMG-01 to AMG-09 hold.

Reported beside them, not as a criterion: stuck off 20000-20199 with the long window **off**, 7f against 7f plus
the margin, so that the guard's own effect on the 1 s monitor is seen.

## 7. What this campaign can and cannot show

- It can show that the guard does no visible harm, and the tests show that the exact tie is gone.
- **It cannot show that wrong isolations become rarer with the long window on.** The 1 s monitor named the
  twin in 2 of 240 isolations, and in both the long window had already isolated the right thruster. The expected
  count in the base arm is about zero. The case for the guard is the flaw and the bound of section 3.
- With the long window off, about 1.5 wrong isolations are expected in 200 base runs; none at all would happen
  about one time in five.

## 8. Risks and limits

- A thruster that fails while it is commanded fully in every informative window is not isolated at all: the run
  may then end in APPROACH or on vision loss. In the trial of the diagnosis one of two seeds did the latter.
- A refused window delays the abort; the burn that follows may start from a worse state. In the trial the other
  seed's burn stalled, 18.4 mm/s from truth.
- The same tie exists for a stuck-on thruster idle while its twin is commanded fully; the guard covers it, no run
  has shown it.
- Not part of this change: the guidance's missing disturbance state, and a time-out for a stalled approach.

## 9. Tuning result

Run 2026-12-05 at commit 54a6d35 from a clean worktree, after the full suite (734 passed). 300 runs per margin.

| Margin | Wrong | Stuck off isolated (of 200) | Stuck on within 5 s (of 100) | Ends in APPROACH | Keep-out | Runs with a refusal |
|---|---|---|---|---|---|---|
| 0 | 0 | 192 | 100 | 5 | 0 | 0 |
| 4 | 0 | 192 | 100 | 5 | 0 | 1 |
| 9 | 0 | 192 | 100 | 5 | 0 | 2 |
| 16 | 0 | 192 | 100 | 5 | 0 | 4 |

All margins are eligible. **Chosen: 16**, the largest.

- Margin 0 named no wrong thruster either: these seeds show what the guard costs, not what it gains.
- At margin 16 the four runs with a refusal isolated the same thruster later, by 9, 10, 96 and 174 s, and still
  ended in ABORT.
- Abort burns, margin 0 and 16 alike: 292 burns, 6 stalled, 0 over 5 mm/s onboard, 26 over against truth.
- One burn is unfinished at every margin: seed 19090 isolates at 1981 s and the run stops at 2000 s. AMG-09 as
  written fails on such a run, whatever the guard does. It stays as written; a failure for that reason is to be
  reported as one.

## 10. Held-out result

Run 2026-12-05 at tag `ambiguity-guard-r1` (c2a4dd0), clean worktree, 1,400 runs.

| ID | Result |
|---|---|
| AMG-01 | pass: 741 tests |
| AMG-02 | pass |
| AMG-03 | pass: 500 runs per arm, one commit, none dirty |
| AMG-04 | pass: spin 0 and scripted abort, no isolation, every pair equal but the timings |
| AMG-05 | pass: no wrong thruster (none in base either) |
| AMG-06 | pass: 191 of 200 correct stuck-off isolations in both arms; 4 runs end in APPROACH in both |
| AMG-07 | pass: stuck on, 100 of 100 within 5 s in both |
| AMG-08 | pass: no keep-out entry; no corridor violation in any set of either arm |
| AMG-09 | pass: 291 burns, none unfinished, 6 stalled, none over 5 mm/s onboard, 29 over against truth |

**Adopted:** AMG-01 to AMG-09 hold.

Two stuck-off runs differ. Both isolate the same, right thruster later after one refusal: 20077 by 58 s (burn
against truth 7.2 to 5.6 mm/s) and 20192 by 40 s (1.7 to 1.5 mm/s).

**Long window off** (reported, not a criterion), stuck off 20000-20199:

| | Without the margin | With margin 16 |
|---|---|---|
| Isolations / right thruster | 158 / 157 | 158 / 158 |
| Ends in APPROACH | 17 | 17 |
| Runs with a corridor violation | 8 | 8 |
| Burns unfinished / stalled / over 5 mm/s against truth | 1 / 2 / 12 of 159 | 0 / 2 / 12 of 159 |

The one wrong isolation without the margin, seed 20044: thruster 2 stuck off, named as thruster 0 stuck on at
1399.1 s. With the margin, five windows are refused and thruster 2 stuck off is isolated 5.5 s later. With the
long window on, both arms isolate it correctly at 748.6 s.

As section 7 said, this campaign does not show wrong isolations becoming rarer with the long window on: the base
arm had none.
