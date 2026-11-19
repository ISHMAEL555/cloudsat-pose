"""The diagnosis of docs/gnc_7e_design.md, section 2: what the CW EKF's disagreement restarts did in a
Monte Carlo set.

    .venv/bin/python -m gnc.restart_diagnosis_7e mc_7d_r7_spin0 mc_7d_r7_spin2 mc_7d_r7_backlit

Per run: the restarts (rows where the logged restart position changes), the velocity error each one
added within 5 s, and, at each restart, the position error of three choices: keep the CW estimate,
the MEKF position (what 7d does) and the median of the last 20 frames. Also the worst 2 s median
PnP error in HOLD, split into lateral and boresight (bounded harm, section 3.6).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "gnc"
FloatArray = NDArray[np.float64]
AXES = "xyz"


def restart_rows(restart_rho: FloatArray) -> list[int]:
    """Return the rows where the logged restart position (n x 3, NaN before the first) changes."""
    rows, previous = [], None
    for i in np.flatnonzero(np.isfinite(restart_rho).all(axis=1)):
        if previous is None or np.any(restart_rho[i] != previous):
            rows.append(int(i))
        previous = restart_rho[i]
    return rows


def window_medians(values: FloatArray, width: int = 20, step: int = 5) -> FloatArray:
    """Return the per-axis median of each window of `width` rows, every `step` rows (empty if too short)."""
    if len(values) < width:
        return np.empty((0, values.shape[1]))
    return np.array([np.median(values[i:i + width], axis=0) for i in range(0, len(values) - width + 1, step)])


def norm_columns(log: pl.DataFrame, prefix: str) -> FloatArray:
    """Return the Euclidean norm of the three columns prefix + x, y, z."""
    return np.sqrt(sum(log[f"{prefix}{a}"].to_numpy() ** 2 for a in AXES))


def run_rows(run: Path) -> tuple[dict, list[dict], FloatArray]:
    """Return the run's summary row, one row per restart, and its HOLD window medians of the PnP error."""
    summary = json.loads((run / "summary.json").read_text())
    log = pl.read_parquet(run / "log.parquet")
    t = log["t"].to_numpy()
    v_err, rho_err = norm_columns(log, "v_err_H_"), norm_columns(log, "rho_err_H_")
    meas = log.select([f"meas_err_{a}" for a in AXES]).to_numpy()
    measured = log["nav_measured"].to_numpy().astype(bool) & np.isfinite(meas).all(axis=1)
    restarts = []
    for i in restart_rows(log.select([f"restart_rho_H_{a}" for a in AXES]).to_numpy()):
        if i == 0:
            continue
        end = int(np.searchsorted(t, t[i] + 5.0))
        recent = np.flatnonzero(measured[: i + 1])[-20:]
        restarts.append({
            "t": float(t[i]),
            "v_added_m_s": float(np.nanmax(v_err[i:end + 1]) - v_err[i - 1]),
            "error_keep_m": float(rho_err[i - 1]),
            "error_mekf_m": float(rho_err[i]),
            "error_frames_m": float(np.linalg.norm(np.median(meas[recent], axis=0))) if len(recent) else float("nan"),
        })
    aborted = summary["final_mode"] == "ABORT" and summary["abort_reason"] in ("vision loss", "NIS divergence")
    hold = (log["mode"].to_numpy() == "HOLD") & measured
    row = {
        "seed": summary["seed"],
        "end": "abort" if aborted else summary["final_mode"],
        "restarts": len(restarts),
        "gui02_fail": summary["final_mode"] == "HOLD"
        and (summary["hold_error_steady_max_m"] > 0.5 or summary["hold_speed_steady_max_m_s"] > 0.02),
    }
    return row, restarts, window_medians(meas[hold])


def report(sets: list[str]) -> dict:
    """Return the section 2 numbers for the named Monte Carlo sets."""
    runs, restarts, lateral, boresight = [], [], [], []
    for name in sets:
        for run in sorted((RUNS / name).glob("seed_*")):
            row, rs, medians = run_rows(run)
            runs.append(row)
            restarts += rs
            if len(medians):
                lateral.append(float(np.hypot(medians[:, 0], medians[:, 1]).max()))
                boresight.append(float(np.abs(medians[:, 2]).max()))
    runs_df, rs_df = pl.DataFrame(runs), pl.DataFrame(restarts)
    choice = np.argmin(rs_df.select("error_keep_m", "error_mekf_m", "error_frames_m").fill_nan(np.inf).to_numpy(), axis=1)
    with_restart = runs_df.filter(pl.col("restarts") > 0)
    without = runs_df.filter(pl.col("restarts") == 0)
    return {
        "runs": len(runs_df),
        "abort_rate_with_restart": [int((with_restart["end"] == "abort").sum()), len(with_restart)],
        "abort_rate_without_restart": [int((without["end"] == "abort").sum()), len(without)],
        "gui02_fail_with_restart": int(with_restart["gui02_fail"].sum()),
        "gui02_fail_without_restart": int(without["gui02_fail"].sum()),
        "restarts": len(rs_df),
        "restarts_adding_over_1cm_s": int((rs_df["v_added_m_s"] > 0.01).sum()),
        "worst_velocity_added_m_s": float(rs_df["v_added_m_s"].max()),
        "position_error_median_m": {k: float(rs_df[f"error_{k}_m"].median()) for k in ("keep", "mekf", "frames")},
        "best_choice_counts": {k: int((choice == j).sum()) for j, k in enumerate(("keep", "mekf", "frames"))},
        "hold_2s_median_error_m": {
            "lateral_p99": float(np.percentile(lateral, 99)), "lateral_max": float(max(lateral)),
            "boresight_p99": float(np.percentile(boresight, 99)), "boresight_max": float(max(boresight)),
        },
    }


def main() -> None:
    """Print the section 2 numbers as JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("sets", nargs="+")
    print(json.dumps(report(parser.parse_args().sets), indent=1))


if __name__ == "__main__":
    main()
