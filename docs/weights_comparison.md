# Weights comparison: 50 against 100 epochs

**The 100-epoch run is better on every val measure below except a small keypoint bias, so it is the
default** (`runs/pose/cloudsat_e100/weights/best.pt`). The 50-epoch weights are kept unchanged at
`runs/pose/cloudsat/weights/best.pt`.

Both runs use the same settings and seed and start from the same pretrained weights; the 100-epoch run
is a new training, not a continuation. Full reports: `docs/keypoint_eval_e50.md` and
`docs/keypoint_eval.md`. PnP figures use the chosen setting (adaptive threshold, min 6).

| Measure | 50 epochs | 100 epochs |
|---|---|---|
| **Training** | | |
| Training time | 29 min | 58 min |
| Best pose mAP50-95 in training | 0.985 (epoch 50, the last) | 0.992 (epoch 89) |
| **Keypoints on val** | | |
| Median error | 2.40 px | 1.95 px |
| Mean error | 3.09 px | 2.52 px |
| P95 error | 7.93 px | 6.51 px |
| PCK@5px, all | 84.6% | 91.1% |
| PCK@5px, 10-15 m | 47.7% | 66.6% |
| PCK@5px, 35-40 m | 96.7% | 98.2% |
| PCK@5px, normal lighting | 85.4% | 91.8% |
| PCK@5px, back-lit | 77.0% | 84.4% |
| Conf > 0.5, visible points | 94.3% | 95.7% |
| Conf > 0.5, hidden points | 9.5% | 8.7% |
| Mean signed error (du, dv) | +0.028, +0.025 px | +0.088, +0.063 px |
| **PnP on val** | | |
| Failed | 3.7% | 2.7% |
| Gross | 4.4% | 1.9% |
| E_q median | 3.23 deg | 2.56 deg |
| E_q P95 | 7.81 deg | 6.04 deg |
| E_t/\|r\| median | 1.31% | 1.08% |
| E_t/\|r\| P95 | 4.23% | 3.49% |
| Failed, 10-15 m | 9.0% | 5.4% |
| Gross, back-lit | 12.4% | 7.2% |
| **R calibration on val** | | |
| a | 0.01971 | 0.01660 |
| Attitude and position block scales | 1.104, 0.813 | 1.087, 0.804 |
| Rejected by the 99% gate (target 1-3%) | 5.4% | 4.0% |
| **Sequence (validation only, not used to choose)** | | |
| Frames solved of 600 | 594 | 596 |
| E_q median | 2.05 deg | 1.86 deg |
| E_t/\|r\| median | 0.80% | 0.72% |
| Mean NEES (consistent: about 6) | 1.70 | 2.15 |

## Notes

- **Why 100 epochs helped:** the 50-epoch run was still improving when it ended. The 100-epoch run
  reached its best at about epoch 90, and `patience=10` stopped it at epoch 100, so it had levelled off.
- **The one measure that got worse:** the mean signed error rose to under 0.1 px. It is small against
  the 0.5 px correction it confirms, and against a median error of 1.95 px.
- **Limit of this comparison:** val also selected each run's `best.pt`, so both are slightly optimistic.
  The gap is large enough that this should not change the result. The sequence agrees, but it is one
  tumble and was not used for the choice.
