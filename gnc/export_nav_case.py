"""Write a navigation case for the C++ filters and the Python filters' answer to it (GNC-SW-01, 7d note 8).

    .venv/bin/python -m gnc.export_nav_case OUT_DIR [--steps 600] [--seed 9100]

The case is self-contained and seeded: a target tumbling at 2 deg/s (Euler propagation input with the
chaser's orbit-rate rotation), PnP-like measurements drawn from a correlated R, every 17th frame
missing and every 41st an outlier (so the gate rejects), and thruster pulses as the known input; the
same for the CW EKF with the range-bias column. `case.txt` holds the inputs in the block format below;
`python.txt` holds the Python filters' output in the format of `cpp/nav/main.cpp`.

MEKF block: `MEKF steps`, then beta(4) r(3) R(36) fraction sigma_omega sigma_v, then per step
dt q_omega q_v tau fraction gate R(36) acc(3) has_meas [beta(4) r(3)] has_euler [inertia(9) w0(3) w1(3)].
CW block: `CW steps`, then rho(3) v(3) R_H(9) fraction sigma_v sigma_bias b(3), then per step
n dt u_H(3) q_v tau fraction gate R_H(9) has_z [z(3)] has_bias [b(3)].
"""

import argparse
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from filter import mekf, mekf_gm
from gnc import cw_ekf
from pose.attitude import beta_to_dcm, random_beta

FloatArray = NDArray[np.float64]
INERTIA = np.diag([775.188, 609.712, 1006.4])
N_ORBIT = 1.0591e-3


def numbers(values: FloatArray | list[float] | float) -> str:
    """Return the values as %.17g text, flattened row-major."""
    return " ".join(f"{v:.17g}" for v in np.ravel(np.asarray(values, dtype=float)))


def random_covariance(rng: np.random.Generator, sigmas: FloatArray) -> FloatArray:
    """Return an SPD covariance with the given standard deviations and random correlations."""
    a = rng.normal(size=(len(sigmas), len(sigmas)))
    corr = a @ a.T + len(sigmas) * np.eye(len(sigmas))
    d = 1.0 / np.sqrt(np.diag(corr))
    corr = corr * np.outer(d, d)
    return corr * np.outer(sigmas, sigmas)


def mekf_case(rng: np.random.Generator, steps: int, timings: list[float] | None = None) -> tuple[list[str], list[str]]:
    """Return the MEKF block's case lines and the Python filter's output lines; `timings` collects each step's seconds."""
    dt, q_omega, q_v, tau, fraction, gate = 0.1, 6e-7, 1e-8, 1.3, 0.4, mekf.GATE_99_6_DOF
    beta_true = random_beta(rng)
    omega_true = np.deg2rad(2.0) * np.array([0.3, -0.5, 0.81]) / np.linalg.norm([0.3, -0.5, 0.81])
    r_true, v_true = np.array([0.05, -0.1, 25.0]), np.array([0.0, 0.0, -0.05])
    r0 = random_covariance(rng, np.r_[np.full(3, np.deg2rad(2.0)), 0.03, 0.03, 0.3])
    case = [f"MEKF {steps}", numbers(beta_true), numbers(r_true), numbers(r0), numbers([fraction, mekf.INITIAL_SIGMA_OMEGA_RAD_S, mekf.INITIAL_SIGMA_V_M_S])]
    state = mekf_gm.initialise(beta_true, r_true, r0, fraction)
    out = [f"MEKF {steps}"]
    omega_cn = np.array([0.0, N_ORBIT, 0.0])
    for k in range(steps):
        beta_true = mekf.apply_rotation(beta_true, omega_true * dt)
        acc = np.array([0.0, 0.0, -0.004]) if 100 <= k < 130 else np.zeros(3)
        v_true = v_true + acc * dt
        r_true = r_true + v_true * dt
        rmeas = random_covariance(rng, np.r_[np.full(3, np.deg2rad(2.0)), 0.02, 0.02, 0.25])
        noise = rng.multivariate_normal(np.zeros(6), rmeas)
        if k % 41 == 40:
            noise[3:] += np.array([2.0, -1.0, 5.0])  # an outlier for the gate
        has_meas = k % 17 != 16
        beta_m, r_m = mekf.apply_rotation(beta_true, noise[:3]), r_true + noise[3:]
        euler = (INERTIA, omega_cn, omega_cn) if k % 3 != 1 else None
        line = [numbers([dt, q_omega, q_v, tau, fraction, gate]), numbers(rmeas), numbers(acc), str(int(has_meas))]
        if has_meas:
            line += [numbers(beta_m), numbers(r_m)]
        line.append(str(int(euler is not None)))
        if euler is not None:
            line += [numbers(INERTIA), numbers(omega_cn), numbers(omega_cn)]
        case.append(" ".join(line))
        t0 = time.perf_counter()
        state, _, _, nis, measured, accepted = mekf_gm.filter_step(
            state, dt, q_omega, q_v, tau, fraction, rmeas, beta_m if has_meas else None, r_m if has_meas else None, gate, acc, euler)
        if timings is not None:
            timings.append(time.perf_counter() - t0)
        out.append(" ".join([numbers(state.beta), numbers(state.omega), numbers(state.r), numbers(state.v), numbers(state.error),
                             numbers(state.covariance), f"{nis:.17g}", str(int(measured)), str(int(accepted))]))
    return case, out


def cw_case(rng: np.random.Generator, steps: int, timings: list[float] | None = None) -> tuple[list[str], list[str]]:
    """Return the CW block's case lines and the Python filter's output lines; `timings` collects each step's seconds."""
    from gnc.cw import cw_step  # noqa: PLC0415

    dt, q_v, tau, fraction, gate, sigma_v, sigma_bias = 0.1, 3e-9, 10.0, 0.4, cw_ekf.GATE_99_3_DOF, 0.1, 0.003
    xi = np.array([0.1, -30.0, 0.05, 0.0, 0.08, 0.0])
    dcm_hc = beta_to_dcm(random_beta(rng)).T
    r0 = random_covariance(rng, np.array([0.05, 0.4, 0.05]))
    b0 = cw_ekf.bias_column(dcm_hc, 30.0)
    case = [f"CW {steps}", numbers(xi[:3]), numbers(np.zeros(3)), numbers(r0), numbers([fraction, sigma_v, sigma_bias]), numbers(b0)]
    state = cw_ekf.initialise(xi[:3], np.zeros(3), r0, fraction, sigma_v, sigma_bias, b0)
    out = [f"CW {steps}"]
    for k in range(steps):
        u = np.array([0.0, -0.003, 0.001]) if 200 <= k < 260 else np.zeros(3)
        xi = cw_step(N_ORBIT, xi, u, dt)
        r_h = random_covariance(rng, np.array([0.03, 0.3, 0.03]))
        z = xi[:3] + rng.multivariate_normal(np.zeros(3), r_h)
        if k % 37 == 36:
            z = z + np.array([0.0, 3.0, 0.0])
        has_z = k % 13 != 12
        has_bias = k % 5 != 4
        b = cw_ekf.bias_column(dcm_hc, float(np.linalg.norm(xi[:3])))
        line = [numbers([N_ORBIT, dt]), numbers(u), numbers([q_v, tau, fraction, gate]), numbers(r_h), str(int(has_z))]
        if has_z:
            line.append(numbers(z))
        line.append(str(int(has_bias)))
        if has_bias:
            line.append(numbers(b))
        case.append(" ".join(line))
        t0 = time.perf_counter()
        step = cw_ekf.filter_step(state, N_ORBIT, dt, u, q_v, tau, fraction, r_h, z if has_z else None, gate, b if has_bias else None)
        if timings is not None:
            timings.append(time.perf_counter() - t0)
        state = step.state
        out.append(" ".join([numbers(state.x), numbers(state.covariance), f"{step.nis:.17g}", str(int(step.measured)), str(int(step.accepted))]))
    return case, out


def write_case(out_dir: Path, steps: int = 600, seed: int = 9100, timings: dict[str, list[float]] | None = None) -> tuple[Path, Path]:
    """Write case.txt and python.txt into out_dir; return their paths. `timings` gets the Python step times per block."""
    rng = np.random.default_rng(seed)
    if timings is not None:
        timings.update(MEKF=[], CW=[])
    case_m, out_m = mekf_case(rng, steps, None if timings is None else timings["MEKF"])
    case_c, out_c = cw_case(rng, steps, None if timings is None else timings["CW"])
    out_dir.mkdir(parents=True, exist_ok=True)
    case_path, python_path = out_dir / "case.txt", out_dir / "python.txt"
    case_path.write_text("\n".join(case_m + case_c) + "\n", encoding="utf-8")
    python_path.write_text("\n".join(out_m + out_c) + "\n", encoding="utf-8")
    return case_path, python_path


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=9100)
    args = parser.parse_args()
    print(*write_case(args.out_dir, args.steps, args.seed))


if __name__ == "__main__":
    main()
