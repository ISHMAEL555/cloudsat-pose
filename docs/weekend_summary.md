# Weekend run, 5 to 7 December 2026: summary

Plan: `docs/weekend_plan.md`. Everything is in local `main`; **nothing has been pushed.**

## What was done

| Item | Result | Where |
|---|---|---|
| Ambiguity guard (GNC-FDIR-08) | **Adopted**, AMG-01 to 09 pass (1,400 held-out runs) | `docs/gnc_ambiguity_guard_design.md`, tag `ambiguity-guard-r1` |
| Small fixes: wider CI test command, two report sentences | Done; CI command run locally only (700 passed, 22 skipped, 4 deselected) | `.github/workflows/tests.yml` |
| Disturbance estimate for the guidance (GNC-GUI-05) | **Not adopted**: failed DST-04 and DST-05 | branch `disturbance-estimate`, note section 10 |
| Time-out for a stalled approach (GNC-FDIR-09, 1500 s) | **Adopted**, TMO-01 to 07 pass (2,400 runs) | `docs/gnc_stall_timeout_design.md`, tag `stall-timeout-r1` |
| Robustness to thrust, mass and centre-of-mass errors | Done, no design change; 4,400 runs | `docs/gnc_robustness_study.md`, tag `robustness-r1` |
| Reports | README, Phase 7 report, office report issue 1.7 (68 pages, findings F-11 and F-12) | |

## Results in one place

- **Ambiguity guard and time-out** were on only in the scenarios written for them (`scenario_amg_*`, `scenario_tmo_*`);
  the long-window monitor likewise. On 2026-12-07 they were made the default in `configs/gnc/gnc.yaml`
  (branch `default-adopted-design`); older scenario files now pick them up unless they set the old value.
- **Disturbance estimate**: removed all 7 stuck-off stalls of 200, but one fault-free spin-2 run aborted that had
  reached HOLD, and 2 of 100 back-lit runs failed the hold accuracy limit (limit 1). Criteria were not changed. Its
  tuning could not separate the candidates, because the design without it had no stall on the tuning seeds.
- **Time-out**: no fault-free run changes; stalls 1 to 0 (stuck off) and 12 to 0 (long window off). It fires in 22
  runs; 11 of those abort burns stall and 11 miss 5 mm/s against truth (worst 21 mm/s); it pre-empted a later
  isolation in 9 runs.
- **Robustness**: no keep-out entry or corridor violation, every abort burn within 5 mm/s, at 10 % thrust,
  10 % mass, 5 cm centre of mass. Pointing, already over 2 deg in 89 of 200 nominal runs, worsens with thrust error
  (126) and centre-of-mass error (181 at 5 cm). One 10 %-mass run aborted for vision loss where nominal held.

## Still failing or open

- GNC-FDIR-05 against truth (abort burns of a dead thruster stall or miss 5 mm/s) and GNC-FDIR-04's 5 s clock for
  stuck off (isolation takes minutes).
- GNC-CTL-01 pointing (thruster-only limit).
- Spin-2 run 22273 with the estimate aborted for vision loss: not diagnosed.
- CI has not run on GitHub: nothing is pushed.

## Mistakes during the run

- A report merge once landed on a temporary detached commit while the main folder was in use by a test run; it was
  redone on `main` (cac0dad). The suite of that run saw the report text, not changed code.
- The disturbance tuning rule first required a hold error no base run met; it was amended before any run and said so.

## Waiting for your word (not done)

1. (Done 2026-12-07 on your word: `main` and the tags `abort-fix-r1`, `onboard-truth-r1`, `long-window-r1`,
   `ambiguity-guard-r1`, `stall-timeout-r1` and `robustness-r1` are on the public repository. The tag
   `disturbance-r1` was deleted; the failed experiment stays on the local branch `disturbance-estimate`.)
2. (Done 2026-12-07 on your word: the eleven worktrees `../cloudsat-pose-{abort-base,abort-fix,obt,obh-base,obh-new,lwm,amg,dst,small,timeout,rob}`
   and the backup branch `backup/before-unmix` are removed. Their raw run directories went with them; the summary
   files are in `~/projects/cloudsat-campaign-summaries/`.)
3. (Done 2026-12-07 on your word: the company name is removed from the office report.)
4. Reaction wheels; a tightly coupled filter. (The independent keep-out monitor, R-13, was built and passed its held-out test on 2026-12-07, branch `keepout-monitor`; it is off by default.)
5. (Done 2026-12-07 on your word: the long window, the ambiguity margin, the stall end and the time-out are the default design.)

Your uncommitted changes (`CLAUDE.md`, the deleted `AGENTS.md` and `.claude/` files, LaTeX build files) are as you left them.
