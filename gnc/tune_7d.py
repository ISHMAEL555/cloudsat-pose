"""Refit the operational MEKF's Gauss-Markov model on the rendered 7d tuning runs (docs/gnc_7d_design.md, 5).

    .venv/bin/python -m gnc.tune_7d results/gnc/tuning_7d_spin0 results/gnc/tuning_7d_spin2

Replays the Euler-propagation MEKF over each run's logged frames (the measured pose is the truth with
the logged raw error, R and the known inputs come from the `mekf_in_*` columns, the model inertia is
the run's own draw) for every (tau, correlated fraction) of the grid fixed in the note. Selection rule,
written before the tuning runs: among the pairs whose pose NEES run median is <= 8, the one with the
smallest attitude RMS. The replay lets the MEKF use every frame its gate accepts (it does not repeat
the disagreement flag's attitude-only updates), which the results state.
"""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from filter import mekf, mekf_gm
from gnc.config import ROOT, load_yaml
from gnc.navigation import frozen_constants, mekf_variants
from pose.attitude import beta_to_dcm

TAUS_S = (3.0, 5.0, 10.0, 20.0, 30.0)
FRACTIONS = (0.4, 0.6, 0.8, 0.9)
NEES_LIMIT = 8.0
DT = 0.1
SKIP_S = 60.0  # the first minute after the start is the filter's transient


def unpack_r(row: np.ndarray) -> np.ndarray:
    """Return the 6 x 6 R from its 21 upper-triangle entries."""
    r = np.zeros((6, 6))
    r[np.triu_indices(6)] = row
    return r + np.triu(r, 1).T


def true_rates(beta: np.ndarray) -> np.ndarray:
    """Return omega_BC of the truth by central differences of the logged true attitude."""
    rates = np.zeros((len(beta), 3))
    for i in range(1, len(beta) - 1):
        rates[i] = mekf.attitude_error(beta[i + 1], beta[i - 1]) / (2.0 * DT)  # beta advances by apply_rotation(beta, omega dt)
    rates[0], rates[-1] = rates[1], rates[-2]
    return rates


def replay(run_dir: Path, tau: float, fraction: float) -> dict[str, float]:
    """Replay one run with one Gauss-Markov model; return its pose NEES median, attitude RMS and accepted share."""
    f = pl.read_parquet(run_dir / "log.parquet").filter(pl.col("mekf_in_0").is_not_nan())
    nav_cfg, scenario = load_yaml(run_dir / "nav.yaml"), load_yaml(run_dir / "scenario.yaml")
    constants = frozen_constants(nav_cfg)
    seed = int(json.loads((run_dir / "provenance.json").read_text())["seed"])
    variants = mekf_variants(nav_cfg, scenario, seed)
    inputs = f.select([f"mekf_in_{i}" for i in range(27)]).to_numpy()
    beta_true = f.select([f"true_beta_BC_{i}" for i in range(4)]).to_numpy()
    r_true = f.select([f"true_r_C_{a}" for a in "xyz"]).to_numpy()
    err = f.select([f"meas_err_{a}" for a in ("ax", "ay", "az", "x", "y", "z")]).to_numpy()
    measured = f["nav_measured"].to_numpy().astype(bool) & np.all(np.isfinite(err), axis=1)
    omega_true = true_rates(beta_true)
    t = f["t"].to_numpy()
    first = int(np.flatnonzero(measured)[0])
    state = mekf_gm.initialise(mekf.apply_rotation(beta_true[first], err[first, :3]), r_true[first] + err[first, 3:], unpack_r(inputs[first, :21]),
                               fraction, np.deg2rad(constants["initial_sigma_omega_deg_s"]), constants["initial_sigma_v_m_s"])
    nees, att, accepted, frames = [], [], 0, 0
    for i in range(first + 1, len(f)):
        r_now = unpack_r(inputs[i, :21])
        euler = (variants["euler_inertia"], inputs[i - 1, 24:27], inputs[i, 24:27])
        beta_m = mekf.apply_rotation(beta_true[i], err[i, :3]) if measured[i] else None
        r_m = r_true[i] + err[i, 3:] if measured[i] else None
        state, _, _, _, was_measured, ok = mekf_gm.filter_step(state, DT, variants["euler_q_omega"], constants["q_v_m2_s3"], tau, fraction, r_now,
                                                               beta_m, r_m, constants["gate_nis_6_dof"], inputs[i, 21:24], euler)
        frames += int(was_measured)
        accepted += int(ok)
        if t[i] - t[first] < SKIP_S:
            continue
        dalpha = mekf.attitude_error(beta_true[i], state.beta)
        e = np.r_[dalpha, omega_true[i] - state.omega]
        nees.append(float(e @ np.linalg.solve(state.covariance[:6, :6], e)))
        att.append(float(np.linalg.norm(dalpha)))
    return {"nees_median": float(np.median(nees)), "nees_mean": float(np.mean(nees)), "att_rms_deg": float(np.rad2deg(np.sqrt(np.mean(np.square(att))))),
            "accepted_share": accepted / max(frames, 1)}


def choose(table: dict[str, dict[str, Any]]) -> str | None:
    """Return the grid key chosen by the rule (None if no pair meets the NEES limit)."""
    ok = {k: v for k, v in table.items() if v["nees_run_median"] <= NEES_LIMIT}
    return min(ok, key=lambda k: ok[k]["att_rms_deg"]) if ok else None


def main() -> None:
    """Command line: replay the grid over the given sets and write results/gnc/tune_7d.json."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sets", nargs="+", type=Path)
    parser.add_argument("--jobs", type=int, default=8, help="worker processes (the replays are independent)")
    args = parser.parse_args()
    runs = [d for s in args.sets for d in sorted(s.glob("seed_*"))]
    grid = list(itertools.product(TAUS_S, FRACTIONS))
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = {(tau, fraction, d): pool.submit(replay, d, tau, fraction) for tau, fraction in grid for d in runs}
    table = {}
    for tau, fraction in grid:
        rows = [futures[(tau, fraction, d)].result() for d in runs]
        table[f"tau {tau:g} f {fraction:g}"] = {"tau_s": tau, "fraction": fraction, "nees_run_median": float(np.median([r["nees_median"] for r in rows])),
                                                "att_rms_deg": float(np.sqrt(np.mean([r["att_rms_deg"] ** 2 for r in rows]))),
                                                "accepted_share": float(np.mean([r["accepted_share"] for r in rows])), "runs": rows}
        print(f"tau {tau:5.1f} f {fraction:.1f}: NEES median {table[f'tau {tau:g} f {fraction:g}']['nees_run_median']:.2f}, att {table[f'tau {tau:g} f {fraction:g}']['att_rms_deg']:.2f} deg", flush=True)
    chosen = choose(table)
    out = {"runs": [str(d) for d in runs], "rule": "NEES run median <= 8, then smallest attitude RMS", "chosen": chosen, "table": table}
    (ROOT / "results" / "gnc" / "tune_7d.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("chosen:", chosen)


if __name__ == "__main__":
    main()
