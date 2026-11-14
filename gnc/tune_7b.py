"""Tune the CW EKF on the tuning seeds by replaying its logged inputs (design note 7b, 6.1 and 10.1).

The closed-loop runs of the tuning seeds log, per control step, what the CW EKF was given: the
accepted position z_H, its R_H, the known acceleration u_H and the range-bias column b_H. This
replays the filter on those inputs for each candidate (q_v, correlated fraction, tau) and scores
it against the logged truth. The CW EKF's effect on the measurement stream is second order (it
moves the chaser by its estimation error, centimetres), which is why a replay is a fair stand-in.

Selection rule, fixed before the tuning was run: among the candidates whose pooled mean 6-dof
NEES over the guided samples lies in [4.5, 8], the one with the smallest worst-axis 99.7th
percentile of the velocity error (GNC-NAV-06); if none is in that band, the one closest to 6 in
log ratio.

    .venv/bin/python -m gnc.tune_7b --runs results/gnc/tuning_7b_spin0 results/gnc/tuning_7b_spin2
"""

import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from gnc import cw_ekf
from gnc.config import ROOT, load_yaml

GRID = {
    "q_v_m2_s3": (1e-9, 3e-9, 1e-8, 3e-8),
    "correlated_fraction": (0.4, 0.6, 0.8),
    "tau_s": (1.3, 10.0, 30.0, 90.0),
}
NEES_BAND = (4.5, 8.0)
COLUMNS = ["t", "mode", "x", "y", "z", "vx", "vy", "vz", "nav_started", "nav_initialised"] + [
    f"{n}_{a}" for n in ("z_H", "u_H", "b_H") for a in "xyz"] + [f"r_H_{c}" for c in ("xx", "yy", "zz", "xy", "xz", "yz")]
RESTART_COLUMNS = [f"restart_rho_H_{a}" for a in "xyz"]


def load_run(path: Path) -> dict[str, np.ndarray]:
    """Read the columns the replay needs from one run's log."""
    frame = pl.read_parquet(path / "log.parquet")
    columns = COLUMNS + [c for c in RESTART_COLUMNS if c in frame.columns]
    return {c: frame[c].to_numpy() for c in columns}


def r_matrix(run: dict[str, np.ndarray], i: int) -> np.ndarray:
    """Rebuild R_H of step i from its six logged elements."""
    xx, yy, zz, xy, xz, yz = (run[f"r_H_{c}"][i] for c in ("xx", "yy", "zz", "xy", "xz", "yz"))
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def replay(
    run: dict[str, np.ndarray], n: float, dt: float, q_v: float, fraction: float, tau: float, sigma_v0: float, sigma_bias: float, gate: float,
    restart_after: int = 20,
) -> dict[str, np.ndarray]:
    """Run the CW EKF on one run's logged inputs, with the closed loop's lock-out guard; return per-step
    NEES (6 dof), NIS, errors and the number of lock-out restarts."""
    steps = run["t"].size
    in_a_row, restarts = 0, 0
    nees, nis = np.full(steps, np.nan), np.full(steps, np.nan)
    v_err, rho_err = np.full((steps, 3), np.nan), np.full((steps, 3), np.nan)
    state = None
    for i in range(steps):
        z = np.array([run[f"z_H_{a}"][i] for a in "xyz"])
        if run["nav_started"][i]:
            v0 = state.v if state is not None else np.zeros(3)
            b = np.array([run[f"b_H_{a}"][i] for a in "xyz"])
            state = cw_ekf.initialise(z, v0, r_matrix(run, i), fraction, sigma_v0, sigma_bias, b)
        elif state is not None:
            u = np.array([run[f"u_H_{a}"][i] for a in "xyz"])
            if np.all(np.isfinite(u)):
                b = np.array([run[f"b_H_{a}"][i] for a in "xyz"])
                offered = bool(np.all(np.isfinite(z)))
                result = cw_ekf.filter_step(state, n, dt, u, q_v, tau, fraction, r_matrix(run, i), z if offered else None, gate, b)
                state, nis[i] = result.state, result.nis if result.accepted else np.nan
                if offered:
                    in_a_row = 0 if result.accepted else in_a_row + 1
                    if in_a_row >= restart_after:
                        # The closed loop restarts from the MEKF's position (logged); older logs from the frame.
                        restart = np.array([run[c][i] for c in RESTART_COLUMNS]) if RESTART_COLUMNS[0] in run else np.full(3, np.nan)
                        start = restart if np.all(np.isfinite(restart)) else z
                        state = cw_ekf.initialise(start, state.v.copy(), r_matrix(run, i), fraction, sigma_v0, sigma_bias, b)
                        in_a_row, restarts = 0, restarts + 1
        if state is not None:
            truth = np.array([run["x"][i], run["y"][i], run["z"][i], run["vx"][i], run["vy"][i], run["vz"][i]])
            e = state.x[:6] - truth
            nees[i] = float(e @ np.linalg.solve(state.covariance[:6, :6], e))
            rho_err[i], v_err[i] = e[:3], e[3:]
    return {"nees": nees, "nis": nis, "v_err": v_err, "rho_err": rho_err, "restarts": restarts}


def score(args: tuple[dict[str, Any], list[dict[str, np.ndarray]], dict[str, float]]) -> dict[str, Any]:
    """Replay every run with one candidate and return its pooled scores."""
    candidate, runs, fixed = args
    nees, nis, v_err, rho_err, restarts = [], [], [], [], []
    for run in runs:
        out = replay(run, fixed["n"], fixed["dt"], candidate["q_v_m2_s3"], candidate["correlated_fraction"], candidate["tau_s"], fixed["sigma_v0"], fixed["sigma_bias"], fixed["gate"], fixed["restart_after"])
        restarts.append(out["restarts"])
        guided = np.isin(run["mode"], ["APPROACH", "HOLD"]) & np.isfinite(out["nees"])
        nees.append(out["nees"][guided])
        nis.append(out["nis"][guided])
        v_err.append(out["v_err"][guided])
        rho_err.append(out["rho_err"][guided])
    nees_all, nis_all = np.concatenate(nees), np.concatenate(nis)
    v_all, rho_all = np.concatenate(v_err), np.concatenate(rho_err)
    return {
        **candidate,
        "nees_mean": float(np.mean(nees_all)),
        "nis_mean": float(np.nanmean(nis_all)),
        "v_p997_m_s": [float(np.percentile(np.abs(v_all[:, k]), 99.7)) for k in range(3)],
        "v_rms_m_s": [float(np.sqrt(np.mean(v_all[:, k] ** 2))) for k in range(3)],
        "rho_rms_m": [float(np.sqrt(np.mean(rho_all[:, k] ** 2))) for k in range(3)],
        "cw_restarts": int(sum(restarts)),
    }


def choose(scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply the selection rule of the module docstring."""
    inside = [s for s in scores if NEES_BAND[0] <= s["nees_mean"] <= NEES_BAND[1]]
    if inside:
        return min(inside, key=lambda s: max(s["v_p997_m_s"]))
    return min(scores, key=lambda s: abs(np.log(s["nees_mean"] / 6.0)))


def main() -> None:
    """Load the tuning runs, score the grid in parallel, write the table and the choice."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="Monte Carlo directories of the tuning seeds")
    parser.add_argument("--processes", type=int, default=12)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "gnc" / "tuning_7b")
    args = parser.parse_args()
    runs = [load_run(p) for d in args.runs for p in sorted(d.glob("seed_*")) if (p / "log.parquet").exists()]
    nav = load_yaml(ROOT / "configs" / "gnc" / "nav.yaml")["cw_ekf"]
    scenario = load_yaml(ROOT / "configs" / "gnc" / "scenario_7b_spin2.yaml")
    orbit = scenario["orbit"]
    fixed = {
        "n": float(np.sqrt(orbit["mu_m3_s2"] / orbit["semi_major_axis_m"] ** 3)),
        "dt": 1.0 / load_yaml(ROOT / "configs" / "gnc" / "gnc.yaml")["rates"]["control_hz"],
        "sigma_v0": float(nav["initial_sigma_v_m_s"]),
        "sigma_bias": float(nav["consider_range_bias_sigma"]),
        "gate": float(nav["gate_nis_3_dof"]),
        "restart_after": int(nav["restart_after_rejections"]),
    }
    candidates = [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]
    with Pool(args.processes) as pool:
        scores = pool.map(score, [(c, runs, fixed) for c in candidates])
    chosen = choose(scores)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "scores.json").write_text(json.dumps({"runs": len(runs), "fixed": fixed, "band": NEES_BAND, "chosen": chosen, "scores": scores}, indent=1), encoding="utf-8")
    lines = ["| q_v | fraction | tau (s) | mean NEES (6) | mean NIS (3) | v p99.7 x / y / z (mm/s) | rho RMS x / y / z (cm) | CW restarts |", "|---|---|---|---|---|---|---|---|"]
    for s in sorted(scores, key=lambda s: (s["q_v_m2_s3"], s["correlated_fraction"], s["tau_s"])):
        mark = " **chosen**" if s is chosen else ""
        lines.append(
            f"| {s['q_v_m2_s3']:.0e} | {s['correlated_fraction']} | {s['tau_s']} | {s['nees_mean']:.2f}{mark} | {s['nis_mean']:.2f} | "
            + " / ".join(f"{1e3 * v:.2f}" for v in s["v_p997_m_s"]) + " | " + " / ".join(f"{1e2 * r:.1f}" for r in s["rho_rms_m"]) + f" | {s['cw_restarts']} |"
        )
    (args.out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("chosen:", json.dumps(chosen))


if __name__ == "__main__":
    main()
