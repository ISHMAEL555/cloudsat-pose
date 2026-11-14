# Phase 7c progress

Branch `phase7c-gnc-vision`, from the closed 7b (ab05ae3, reviewed baseline tag `phase7b-reviewed`).
Resume rule: on "continue", check that the last commit on the branch matches the "Done" list below,
then carry on with "In progress".

## Done

- 7b closed: end-of-7b review (delegated to Claude) recorded at the top of `docs/gnc_7b_results.md`,
  its changes verified on fresh seeds.
- Design note `docs/gnc_7c_design.md`, revision 1, with measured inputs: render cost (GPU denoising
  0.18 s per frame, image-equivalent to the training renderer), perception against range (pose lost
  beyond about 55 m with the frozen weights), Sun motion and eclipse geometry.

- Review of the note (delegated to Claude, 2026-11-14): revision 2, decisions in section 11
  (A: from 30 m; renderer approved with GNC-SW-03; start range by rule, capped at 40 m).

## In progress

- Step 1: `gnc/lighting.py`, `gnc/perception.py` (renderer, detector, PnP adapter), the
  characterization and equivalence tool.

## Next

1. `gnc/lighting.py` with tests; range characterization tool (200 frames per range); render
   equivalence check (GNC-SW-03).
2. `gnc/perception.py`, `configs/gnc/perception.yaml`, local-only rendered tests, a 60 s rendered run
   with its measured cost.
3. 7c scenarios, error-model comparison tool, tuning runs 6000-6005 and paired synthetic runs, CW EKF
   re-tuning by replay, tagged commit.
4. Held-out, back-lit and abort runs from a clean tree; paired synthetic runs.
5. `docs/gnc_7c_results.md`, figures, frame strip, architecture diagram.
