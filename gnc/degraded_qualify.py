"""Qualify the degraded position-only measurement on the rendering sweep (docs/gnc_7d_design.md, 4.2).

    .venv/bin/python -m gnc.degraded_qualify [--attitude-deg 2.5] [--seed 8200]

Takes every sweep frame with 4 or 5 keypoints above the confidence gate (the frames the frozen PnP cannot
solve), perturbs the true attitude by a draw of the stated filter attitude error, solves the position with
`gnc.pnp_degraded.solve_position` and compares it with the truth. Acceptance, fixed in the note before the
sweep: at least 500 frames, mean NEES of the position <= 6 against its R, boresight RMS <= 3% of range.
The per-frame results also give the view-field generator its degraded-measurement model
(`results/gnc/degraded_qualification.json`).
"""

import argparse
import json
from typing import Any

import numpy as np
import polars as pl

from gnc import pnp_degraded, view_sweep
from gnc.config import ROOT
from gnc.navigation import load_keypoints
from pose.camera import intrinsics_from_blender
from pose.pnp_ransac import CONF_GATE, rotation_matrix

OUT = ROOT / "results" / "gnc" / "degraded_qualification.json"
K = intrinsics_from_blender(39.0, 36.0, 640, 480)  # blender/render_dataset.py LENS_MM, SENSOR_WIDTH_MM, WIDTH, HEIGHT
DIRECTIONS = view_sweep.fibonacci_sphere(view_sweep.DIRECTIONS)
ACCEPT = {"frames": 500, "nees_mean": 6.0, "boresight_rms_fraction": 0.03}


def candidate_frames() -> pl.DataFrame:
    """Return the sweep frames that detected the target with 4 or 5 confident keypoints."""
    table = pl.concat([pl.read_parquet(p) for p in sorted(view_sweep.OUT.glob("shard_*.parquet"))], how="diagonal_relaxed")
    conf = table.select([f"conf_{i}" for i in range(11)]).to_numpy()
    confident = np.sum(np.nan_to_num(conf) > CONF_GATE, axis=1)
    return table.with_columns(pl.Series("confident", confident)).filter(pl.col("detected") & pl.col("confident").is_in([4, 5]))


def solve_frame(row: dict[str, Any], points: np.ndarray, sigma_att: float, rng: np.random.Generator) -> dict[str, float] | None:
    """Rebuild the frame's true pose, perturb the attitude, solve the position; return its errors or None."""
    dcm_true, r_true = view_sweep.true_pose(int(row["task"]), DIRECTIONS)
    attitude_cov = np.eye(3) * sigma_att**2
    dcm_used = rotation_matrix(-rng.multivariate_normal(np.zeros(3), attitude_cov)) @ dcm_true
    uv = np.column_stack([[row[f"u_{i}"] for i in range(11)], [row[f"v_{i}"] for i in range(11)]])
    conf = np.array([row[f"conf_{i}"] for i in range(11)])
    result = pnp_degraded.solve_position(points, uv, conf, K, row["box_diagonal_px"], dcm_used, attitude_cov, "adaptive")
    if not result.success:
        return None
    error = result.r_c - r_true
    return {"nees": float(error @ np.linalg.solve(result.covariance, error)), "boresight": float(error[2] / row["range_m"]),
            "lateral_x": float(error[0] / row["range_m"]), "lateral_y": float(error[1] / row["range_m"]),
            "range_m": float(row["range_m"]), "confident": int(row["confident"])}


def qualify(sigma_att_deg: float, seed: int) -> dict[str, Any]:
    """Run the qualification; return the statistics and the verdict."""
    rng = np.random.default_rng(seed)
    points = load_keypoints()
    frames = candidate_frames()
    results = [r for row in frames.iter_rows(named=True) if (r := solve_frame(row, points, np.deg2rad(sigma_att_deg), rng)) is not None]
    if not results:
        return {"candidates": frames.height, "solved": 0, "pass": False}
    nees = np.array([r["nees"] for r in results])
    boresight = np.array([r["boresight"] for r in results])
    out = {
        "candidates": int(frames.height), "solved": len(results), "attitude_sigma_deg": sigma_att_deg,
        "nees_mean": float(nees.mean()), "nees_median": float(np.median(nees)),
        "boresight_rms_fraction": float(np.sqrt(np.mean(boresight**2))), "boresight_bias_fraction": float(boresight.mean()),
        "lateral_rms_fraction": [float(np.sqrt(np.mean(np.array([r[k] for r in results]) ** 2))) for k in ("lateral_x", "lateral_y")],
        "by_count": {str(c): int(sum(r["confident"] == c for r in results)) for c in (4, 5)},
    }
    out["pass"] = bool(out["solved"] >= ACCEPT["frames"] and out["nees_mean"] <= ACCEPT["nees_mean"] and out["boresight_rms_fraction"] <= ACCEPT["boresight_rms_fraction"])
    return out


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--attitude-deg", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=8200)
    args = parser.parse_args()
    result = qualify(args.attitude_deg, args.seed)
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
