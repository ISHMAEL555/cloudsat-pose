# CloudSat monocular pose estimation

## Goal
Estimate CloudSat's pose (attitude + position) relative to a chaser camera from single images.
Pipeline: Blender (bpy) synthetic data -> YOLOv8n-pose (11 keypoints) -> EPnP + RANSAC -> LM refine -> MEKF + KF.
Open-source only. Everything runs locally in WSL, including training on the RTX 4060 (train/train_local.py). train/train.ipynb stays as the reproducible Colab option, with the same settings.

## Environment
- The project lives only in ~/projects/cloudsat-pose (WSL).
- Rendering uses the WSL Blender 5.0.1. Scripts run headless with .venv/bin/python (bpy 5.0.1); open the GUI with WAYLAND_DISPLAY=no-such-socket blender <file>.

## Conventions (Schaub & Junkins)
- Frames: C = chaser camera (OpenCV: +z boresight, +x right, +y down), B = CloudSat body.
- Attitude: Euler parameters beta = [b0, b1, b2, b3] (scalar first), DCM [BC]. Position: r in C frame, metres.
- Keypoints: model/keypoints_B.json, 11 points, body-frame coordinates in metres, fixed order.
- Units: SI, angles in radians internally, degrees only in plots and logs.

## Rules
- Small functions with docstrings, type hints, and numpy-only maths in pose/ and filter/. gnc/ may also use scipy and OSQP (the MPC and the allocation), nothing else.
- Every maths function gets a pytest in tests/ (e.g. DCM <-> beta round-trip, projection check).
- Never commit data/ or model weights, and no files > 5 MB.
- One phase per branch; commit after each working step with a clear message.
- Seed every random generator for reproducibility.

## Phases
1. Model prep + keypoints_B.json
2. render_dataset.py (5k train / 1k val) + render_sequence.py (60 s tumble, 10 Hz)
3. to_yolo.py + train_local.py + pose/eval_keypoints.py (kpt_shape [11,3], fliplr=0, imgsz=640; add 0.5 px when normalising labels to YOLO). Default weights: runs/pose/cloudsat_e100/weights/best.pt (docs/weights_comparison.md)
4. pose/pnp_ransac.py (conf > 0.5, EPnP RANSAC with threshold max(5 px, 0.02 x bbox diagonal), >= 6 inliers, LM refine; chosen on val in docs/pnp_eval.md). R = sigma_px^2 (J^T J)^-1 with sigma_px = a x bbox diagonal and block scales, fitted on val by pose/calibrate_r.py; refit if the default weights change. Model keypoints are in YOLO's corner-origin pixels: subtract 0.5 px before comparing with labels or using K.
5. filter/mekf.py (12 states: dalpha, domega, dr, dv, global beta_BC; full 6x6 R; 99% chi-square gate on the 6-dof NIS), filter/mekf_gm.py (adds 6 Gauss-Markov PnP-error states), filter/run_filter.py (tuning, variants), filter/guard.py (start-up check, restart), filter/stress_filter.py (guard, outliers, gaps), report in docs/filter_eval.md. Phase 6 uses the variant CHOSEN_KEY in run_filter.py: Gauss-Markov at 10 Hz, tau 1.3 s, 0.4 R correlated and 0.6 R white, q_omega 3e-5, q_v 1e-8, restart after 20 gate rejections. Tune only on data/sequence_tune/ (blender/render_sequence.py with its own seed, pose/make_measurements.py for its pnp_meas.csv). data/sequence/ is the final test: do not run the filter on it before Phase 6. Known limit: a fault with the same error for more than 2 s gets adopted.
6. run_sequence.py (frozen by configs/final.yaml, one run on data/sequence/), timing.py, plots, README (report accuracy separately for back-lit vs normal images)
7. Closed-loop GNC in gnc/ (design notes in docs/gnc_7a_design.md, requirements GNC-*): 7a ideal loop, 7b filter in the loop, 7c vision in the loop, 7d FDIR, Monte Carlo, C++ filter. Every parameter in configs/gnc/*.yaml; each run saves its configs, seed and git hash. One branch per sub-phase, review at the end of each.
