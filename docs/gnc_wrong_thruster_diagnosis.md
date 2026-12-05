# Thruster monitor isolating the wrong thruster: diagnosis

Written 2026-12-05, `main` at bd817da. No project code changed. Every run here is a read seed, so nothing below
is held-out evidence for a fix.

## 1. The run

Held-out base arm of the long-window campaign, stuck-off seed 18506: thruster 0 sticks off at 487 s; at 1599.1 s
the 1 s monitor isolates **thruster 2 as stuck on**. Re-running the seed gives the same isolation.

## 2. Why: the two explanations predict the same residual

Thrusters 0 and 2 have exactly opposite wrench columns (B_2 = -B_0). A fault leaves the residual B_i s:

| Hypothesis | Predicted size along B_0 |
|---|---|
| thruster 0 stuck off | -u0 |
| thruster 2 stuck on | -(1 - u2) |

with u the mean commanded thrust (N) over the window. They coincide when **u0 + u2 = 1**, for instance a dead
thruster commanded at full thrust while its twin is idle.

In the isolating window u0 = 0.961 and u2 = 0, so the predictions differ by 0.039 N. The fitted size is
1.029 N with a 1 sigma of 0.053 N. The weighted misfits are 1.00 (thruster 2 stuck on) and 1.52 (thruster 0
stuck off): the data cannot tell them apart, and `fdir.isolate` takes the smaller one without asking by how much.

**With no noise and full thrust the answer is fixed and, for half the thrusters, wrong.** For a thruster
commanded at 1 N through the whole window and stuck off, both misfits are exactly zero and the first hypothesis
in the loop wins. `fdir.isolate` then returns the right answer for thrusters 0, 1, 4, 5, 8, 9 and **the healthy
twin, stuck on, for thrusters 2, 3, 6, 7, 10, 11**.

## 3. What led there

| Time | Event |
|---|---|
| 487 s | thruster 0 sticks off; it is commanded weakly |
| 1443-1584 s | 34 detections on a mean command of about 0.065 N, each dropped because the next window is below 6 sigma |
| 1495.7 s | the chaser, drifting in z with the unmodelled dead thruster, leaves the 10 deg corridor (true state) |
| 1598.0 s | the guidance, working from the estimate, first sees a breach (slack 0.357) and commands full acceleration on all axes |
| 1599.1 s | window with thruster 0 commanded near 1 N: isolated as "2 stuck on"; healthy thruster 2 is valved off; abort |

The corridor breach therefore starts **102 s before** the wrong isolation and is not caused by it (largest excess
0.36 m, at the isolation). What the wrong isolation causes is an abort flown with a healthy thruster closed and
the dead one still in use: the burn ends 34.6 mm/s from truth. No keep-out entry.

## 4. How often

| Stuck-off sets | Isolations by the 1 s monitor | Wrong |
|---|---|---|
| seeds 14500, 15500, 16500 (earlier campaigns) | 122 | 0 |
| seeds 17000-17099 (long-window tuning) | 79 | 1 (17046) |
| seeds 18500-18549 (long-window held-out, base) | 39 | 1 (18506) |

So 2 of 240. Seed 17046 is the same mechanism: thruster 7 stuck off, commanded at 0.92 N, isolated as thruster 5
stuck on (its twin, idle).

**Correction to `docs/gnc_long_window_design.md`:** section 8 says no earlier seed set showed this. Seed 17046
did. The "Wrong" column of the section 7 table counts long-window isolations only. In both runs the long window
isolates the right thruster first (17046 at 1004 s, 18506 at 997 s).

## 5. A trial guard

Isolate only if the best hypothesis beats the second by at least 4 in squared weighted misfit; otherwise drop the
detection and keep monitoring.

On recorded inputs (the 100 + 50 thruster-fault tuning runs and 18506), the squared-misfit gap of the isolating
window is 1.19 and 1.33 for the two wrong isolations. None of the 78 right stuck-off or 50 right stuck-on
isolations has a gap under 4.

Both wrong seeds were then run again in the loop with the guard (long window off, `fdir.isolate` wrapped):

| Seed | With the guard |
|---|---|
| 18506 | thruster 0 stuck off isolated at 1618 s, 19 s later; the abort burn **stalls** and ends 18.4 mm/s from truth |
| 17046 | **never isolated**; vision loss abort at 1587 s, burn 3.0 mm/s from truth |

Neither run enters the keep-out sphere. In the following windows the gap is often zero: full-thrust bursts carry
no information on which twin failed.

Limits: the threshold 4 was picked on the runs it is shown on; two wrong cases; the open-loop gaps say nothing
about what a dropped isolation does later.

## 6. Options

| Option | Effect | Cost |
|---|---|---|
| **A. Ambiguity guard in `isolate`, with the long window on** (recommended) | stops both observed wrong picks and the exact tie | a saturated fault waits for a more informative window, or for the long window |
| B. Long window alone | isolated both seeds correctly before the 1 s monitor erred | does not remove the tie: a fault whose first informative window is saturated can still be misread |
| C. Break the tie by valving off both twins | no wrong choice | two thrusters lost; the abort allocation has not been checked for that |

For A: a failing test on the exact tie first; the threshold chosen on new tuning seeds with the long window on;
criteria fixed; a held-out campaign. The same tie exists for a stuck-on thruster that is idle while its twin is
commanded fully; no run has shown it.

Not addressed by any of these: the drift that took the chaser out of the corridor 102 s before the guidance saw
it. That is the missing disturbance state of `docs/gnc_stuck_off_diagnosis.md`, and an estimate that lags the
truth.

## 7. Scripts

`results/gnc/wrong_thruster/` (not in git): `look.py` (replay of 18506), `freq.py` (gaps over the records),
`corr.py` (corridor timing), `margin.py` (trial guard in the loop), `tie.py` (the noise-free case).
