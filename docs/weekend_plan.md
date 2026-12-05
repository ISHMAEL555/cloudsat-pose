# Work plan: Saturday 5 December 18:10 to Monday 7 December 08:00 IST

About 38 hours. Simulation only. About 400 Monte Carlo runs per hour and 11 minutes per full test suite; 724 GB
of disk free. Times are estimates.

## Goal

Close the safety items left by the stuck-off findings (OI-7, OI-1), then measure how far the design depends on
models it shares with the truth.

## Schedule

| # | When (IST) | Work | Done when |
|---|---|---|---|
| 1 | Sat 19:05 - 21:00 | **Ambiguity guard: finish.** Read the held-out result, record it, update README, phase 7 report and office report | AMG-01 to AMG-09 each reported pass or fail; PDF builds |
| 2 | Sat 21:00 - Sun 02:00 | **Disturbance estimate for the guidance.** First measure, on recorded stuck-off runs, how much of the corridor drift comes from guidance and how much from the lagging estimate. Then design note, failing tests, code | the note states a requirement and worst-case numbers; tests fail before and pass after; off unless configured |
| 3 | Sun 02:00 - 09:00 | Tuning on new seeds, rule fixed first; then criteria fixed, tag, held-out campaign | every criterion reported; frozen baselines unchanged |
| 4 | Sun 09:00 - 17:00 | **Time-out for a stalled approach** (new FDIR requirement), on top of the result of 3: note, failing tests, tuning, held-out | as above; no false time-out in the fault-free sets |
| 5 | Sun 17:00 - Mon 04:00 | **Robustness study, no design change:** thrust magnitude, mass and centre-of-mass offset (`com_offset_A_m` is in the config but never read) unknown to filter and guidance. Dispersions default to off | levels fixed before the runs; failure share per requirement and level |
| 6 | Mon 04:00 - 08:00 | Reports, one-page summary of what passed, failed and awaits you | full suite passes; summary in `docs/` |

Small items, done while campaigns run: correct the "navigation shortfalls within a few per cent" sentence
(untrue for NAV-03 and NAV-06), widen the list of tests CI runs, look at `sensors.calibrate`.

## Rules I will hold to

- Tests first; criteria and tuning rules committed before the runs they judge; held-out runs from a clean tag.
- One branch per item. Explicit paths staged; your uncommitted files stay as they are.
- A result that fails its criteria is recorded as failed and not merged. Criteria are not changed afterwards.
- I review the design notes myself and do not stop for approval between items.

## If time runs short

Drop order: small items, then 5, then 4. Items 1 to 3 come first. If item 2 shows the drift is mostly the
estimate and not the guidance, item 3 changes accordingly or stops with that finding.

## Not in this plan without your word

Pushing anything; removing worktrees or the backup branch; the branding in the public office report; reaction
wheels; an independent keep-out monitor (it needs a decision on a second range sensor); a tightly coupled filter.

## Decisions I am assuming

| Assumption | If you disagree |
|---|---|
| Work that passes all its criteria is merged into **local** `main`; nothing is pushed | say so and each stays on its branch |
| A stalled approach ends in **abort**, as a late-found fault does | say hold instead |

## What you need to do

Keep the computer plugged in, the lid open and the app running, and pause Windows update restarts until Monday.
A sleep or restart stops the runs.
