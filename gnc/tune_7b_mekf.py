"""Choose q_omega of the operational Euler-propagation MEKF on the tuning seeds (7b review D1).

Navigator-only runs: the chaser holds at a fixed range pointing at the target, the target tumbles
from the seed, and the full measurement-error model of configs/gnc/errors.yaml (orientation field,
range bias, outliers, lighting) feeds the filters. The guidance loop is not needed because nothing
in it reads the target's attitude or spin.

Selection rule, written before the grid ran: the smallest q_omega whose mean 6-dof pose NEES (after
the first 60 s) is at most 8; if none is, the one whose mean NEES is closest to 6 in log ratio.

    .venv/bin/python -m gnc.tune_7b_mekf
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import copy  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from filter import mekf  # noqa: E402
from gnc import config, dynamics, navigation, pointing  # noqa: E402
from gnc.cw import hill_dcm  # noqa: E402
from gnc.sim import tumble_rate  # noqa: E402
from gnc.types import ThrusterCommand, TruthState, Wrench  # noqa: E402
from pose.attitude import beta_to_dcm, dcm_to_beta, random_beta  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
Q_GRID = (2e-8, 6e-8, 2e-7, 6e-7, 2e-6)
RANGES_M = (13.0, 30.0)
SPINS_DEG_S = (0.0, 2.0)
SEEDS = range(1000, 1010)
DURATION_S = 600.0
SETTLE_S = 60.0
NEES_LIMIT = 8.0


def run(args: tuple[float, float, float, int]) -> dict[str, Any]:
    """Return the mean pose NEES and the omega_BN RMS of one navigator-only run."""
    q_omega, range_m, spin, seed = args
    base = config.load_configs(config.CONFIG_DIR / "scenario_7b_spin2.yaml")
    scenario = copy.deepcopy(base.scenario)
    scenario["target"]["spin_deg_s"] = spin
    nav = copy.deepcopy(base.nav)
    nav["mekf"]["euler"]["q_omega_rad2_s3"] = q_omega
    nav["mekf"]["shadow"] = False
    configs = config.Configs(base.vehicle, base.gnc, scenario, base.errors, nav)
    rng = np.random.default_rng(seed)
    navigator = navigation.from_config(configs, navigation.load_keypoints(), rng)
    n = navigator.n
    rho = np.array([0.0, -range_m, 0.0])
    beta_an = dcm_to_beta(pointing.desired_dcm(rho, hill_dcm(n, 0.0), np.array([0.0, 0.0, 1.0])))
    inertia_b = np.asarray(scenario["target"]["inertia_kg_m2"], dtype=float)
    omega_bn = tumble_rate(rng, inertia_b, np.deg2rad(spin), scenario["target"]["max_principal_alignment"])
    # The chaser turns with H at the orbit rate about the orbit normal, so the camera keeps pointing at
    # the target (a fixed inertial attitude would lose it after about 400 s).
    omega_an = beta_to_dcm(beta_an) @ hill_dcm(n, 0.0).T @ np.array([0.0, 0.0, n])
    truth = TruthState(0.0, rho, np.zeros(3), beta_an, omega_an, random_beta(rng), omega_bn)
    bodies = dynamics.Bodies(n, navigator.mass, navigator.inertia_A, inertia_b)
    idle = ThrusterCommand(0.0, np.zeros(12), np.zeros(12), Wrench(0.0, np.zeros(3), np.zeros(3)), np.zeros(6))
    nees, omega_err = [], []
    for _ in range(int(DURATION_S * 10)):
        estimate, diag = navigation.step(navigator, truth, np.zeros(3), np.zeros(3), None, False)
        if diag.initialised and truth.t >= SETTLE_S:
            nees.append(diag.nees_pose)
            omega_err.append(float(np.sum(diag.omega_BN_error_rad_s**2)))
        for _ in range(10):  # the V-bar point is an equilibrium of CW: the chaser stays at the hold
            truth = dynamics.step(truth, idle, bodies, 0.01)
    pointing_end = float(np.rad2deg(pointing.pointing_error_rad(truth.beta_AN, truth.rho_H, hill_dcm(n, truth.t), navigator.dcm_CA)))
    return {"q": q_omega, "range": range_m, "spin": spin, "seed": seed, "nees": float(np.mean(nees)), "pointing_end_deg": pointing_end,
            "omega_rms_deg_s": float(np.rad2deg(np.sqrt(np.mean(omega_err)))), "restarts": navigator.restarts}


def choose(rows: list[dict[str, Any]]) -> tuple[float, dict[float, dict[str, float]]]:
    """Pool per q and apply the selection rule of the module docstring."""
    pooled = {}
    for q in Q_GRID:
        mine = [r for r in rows if r["q"] == q]
        pooled[q] = {"nees": float(np.mean([r["nees"] for r in mine])),
                     "omega_rms_deg_s": float(np.sqrt(np.mean([r["omega_rms_deg_s"] ** 2 for r in mine]))),
                     "omega_rms_spin2_deg_s": float(np.sqrt(np.mean([r["omega_rms_deg_s"] ** 2 for r in mine if r["spin"] == 2.0]))),
                     "omega_rms_spin0_deg_s": float(np.sqrt(np.mean([r["omega_rms_deg_s"] ** 2 for r in mine if r["spin"] == 0.0]))),
                     "restarts": int(sum(r["restarts"] for r in mine))}
    passing = [q for q in Q_GRID if pooled[q]["nees"] <= NEES_LIMIT]
    chosen = min(passing) if passing else min(Q_GRID, key=lambda q: abs(np.log(pooled[q]["nees"] / 6.0)))
    return chosen, pooled


def main() -> None:
    """Run the grid in parallel and write the table and the choice."""
    jobs = list(itertools.product(Q_GRID, RANGES_M, SPINS_DEG_S, SEEDS))
    with Pool(14) as pool:
        rows = pool.map(run, jobs)
    chosen, pooled = choose(rows)
    out = ROOT / "results" / "gnc" / "tuning_7b_mekf"
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    lines = ["| q_omega (rad²/s³) | mean pose NEES (6) | omega RMS, 0 deg/s | omega RMS, 2 deg/s | restarts |", "|---|---|---|---|---|"]
    for q in Q_GRID:
        p = pooled[q]
        mark = " **chosen**" if q == chosen else ""
        lines.append(f"| {q:.0e} | {p['nees']:.2f}{mark} | {p['omega_rms_spin0_deg_s']:.3f} deg/s | {p['omega_rms_spin2_deg_s']:.3f} deg/s | {p['restarts']} |")
    text = "\n".join(lines) + "\n"
    (out / "table.md").write_text(text, encoding="utf-8")
    print(text)
    print("chosen q_omega:", chosen)


if __name__ == "__main__":
    main()
