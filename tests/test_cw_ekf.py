"""Tests of the CW EKF: exact on a noise-free trajectory, consistent on a Monte Carlo, gated."""

import numpy as np
import pytest
from scipy.stats import chi2

from gnc import cw, cw_ekf

N = 1.0591e-3
DT = 0.1
R_H = np.diag([0.05, 0.2, 0.05]) ** 2


def test_gate_is_chi_square_3_at_99_percent() -> None:
    assert cw_ekf.GATE_99_3_DOF == pytest.approx(chi2.ppf(0.99, 3), abs=1e-4)


def test_propagation_is_exact_on_a_noise_free_trajectory_with_inputs() -> None:
    rng = np.random.default_rng(0)
    xi = np.array([1.0, -50.0, 0.5, 0.01, 0.02, -0.005])
    state = cw_ekf.initialise(xi[:3], xi[3:], R_H, 0.4, 1.0)
    for _ in range(2000):
        u = rng.uniform(-1e-3, 1e-3, 3)
        xi = cw.cw_step(N, xi, u, DT)
        state = cw_ekf.propagate(state, N, DT, u, 1e-8, 1.3, 0.4, R_H)
    assert state.x[:6] == pytest.approx(xi, abs=1e-9)
    assert state.x[6:] == pytest.approx(np.zeros(4))


def test_covariance_matches_a_monte_carlo_of_the_modelled_errors() -> None:
    """Truth plus Gauss-Markov and white position errors exactly as modelled: the NEES averages 6
    over the runs and the sample covariance of the error matches P (design note, section 6.3)."""
    runs, steps, fraction, tau, q_v = 400, 150, 0.4, 1.3, 1e-8
    decay = np.exp(-DT / tau)
    root = np.linalg.cholesky(R_H)
    errors = []
    for run in range(runs):
        rng = np.random.default_rng([11, run])
        xi = np.array([0.0, -13.0, 0.0, 0.0, 0.0, 0.0]) + rng.normal(0.0, [0.1, 0.1, 0.1, 0.01, 0.01, 0.01])
        c = np.sqrt(fraction) * root @ rng.standard_normal(3)
        z0 = xi[:3] + c + np.sqrt(1.0 - fraction) * root @ rng.standard_normal(3)
        state = cw_ekf.initialise(z0, np.zeros(3), R_H, fraction, 0.02)
        state.x[3:6] = xi[3:] + rng.normal(0.0, 0.02, 3)
        for _ in range(steps):
            u = np.array([1e-4, -1e-4, 5e-5])
            w = np.sqrt(q_v * DT) * rng.standard_normal(3)
            xi = cw.cw_step(N, xi, u, DT)
            xi[3:] += w
            xi[:3] += 0.5 * DT * w
            c = decay * c + np.sqrt(1.0 - decay**2) * np.sqrt(fraction) * root @ rng.standard_normal(3)
            z = xi[:3] + c + np.sqrt(1.0 - fraction) * root @ rng.standard_normal(3)
            state = cw_ekf.filter_step(state, N, DT, u, q_v, tau, fraction, R_H, z, gate=np.inf).state  # no gate: pure consistency
        errors.append(np.concatenate((state.x[:6] - xi, state.x[6:9] - c)))
    errors = np.array(errors)
    p_final = state.covariance[:9, :9]  # the covariance does not depend on the data: the same for every run
    nees = np.einsum("ij,jk,ik->i", errors, np.linalg.inv(p_final), errors)
    bounds = chi2.ppf([0.005, 0.995], runs * 9) / runs
    assert bounds[0] <= nees.mean() <= bounds[1]
    sample = np.cov(errors.T)
    assert np.diag(sample)[:6] == pytest.approx(np.diag(p_final)[:6], rel=0.3)


def test_gate_rejects_a_gross_measurement_and_leaves_the_prediction() -> None:
    state = cw_ekf.initialise(np.array([0.0, -13.0, 0.0]), np.zeros(3), R_H, 0.4, 0.01)
    good = cw_ekf.filter_step(state, N, DT, np.zeros(3), 1e-8, 1.3, 0.4, R_H, np.array([0.01, -13.1, 0.0]))
    assert good.accepted and good.nis < cw_ekf.GATE_99_3_DOF
    predicted = cw_ekf.propagate(state, N, DT, np.zeros(3), 1e-8, 1.3, 0.4, R_H)
    bad = cw_ekf.filter_step(state, N, DT, np.zeros(3), 1e-8, 1.3, 0.4, R_H, np.array([0.0, -10.0, 2.0]))
    assert not bad.accepted and bad.measured and bad.nis > cw_ekf.GATE_99_3_DOF
    assert bad.state.x == pytest.approx(predicted.x)
    missing = cw_ekf.filter_step(state, N, DT, np.zeros(3), 1e-8, 1.3, 0.4, R_H, None)
    assert not missing.measured and np.isnan(missing.nis)


def test_fraction_zero_keeps_c_at_zero_with_zero_covariance() -> None:
    state = cw_ekf.initialise(np.array([0.0, -13.0, 0.0]), np.zeros(3), R_H, 0.0, 0.01)
    rng = np.random.default_rng(1)
    for _ in range(50):
        z = np.array([0.0, -13.0, 0.0]) + rng.normal(0.0, 0.05, 3)
        state = cw_ekf.filter_step(state, N, DT, np.zeros(3), 1e-8, 1.3, 0.0, R_H, z).state
    assert state.x[6:] == pytest.approx(np.zeros(4))
    assert state.covariance[6:, 6:] == pytest.approx(np.zeros((4, 4)))
    assert np.linalg.eigvalsh(state.covariance[:6, :6]).min() > 0.0


def test_initial_covariance_is_symmetric_positive_semidefinite() -> None:
    state = cw_ekf.initialise(np.zeros(3), np.zeros(3), R_H, 0.4, 1.0)
    assert state.covariance == pytest.approx(state.covariance.T)
    assert np.linalg.eigvalsh(state.covariance).min() >= -1e-12
    assert state.covariance[6:9, 6:9] == pytest.approx(0.4 * R_H)
    assert state.covariance[:3, 6:9] == pytest.approx(-0.4 * R_H)


def test_consider_bias_is_never_estimated_and_keeps_the_filter_consistent() -> None:
    """A constant range bias drawn from N(0, sigma_k^2) per run: with the consider state the NEES on
    (rho, v) averages 6 over runs; without it the filter averages the bias down as if it were noise."""
    runs, steps, fraction, tau, q_v, sigma_k = 300, 300, 0.4, 1.3, 1e-8, 0.01  # sigma_k large so 30 s shows the effect
    dcm_hc = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])  # z_C along +y_H
    decay = np.exp(-DT / tau)
    root = np.linalg.cholesky(R_H)
    nees = {True: [], False: []}
    for consider in (True, False):
        for run in range(runs):
            rng = np.random.default_rng([12, run])
            k = sigma_k * rng.standard_normal()
            xi = np.array([0.0, -13.0, 0.0, 0.0, 0.0, 0.0])
            b = cw_ekf.bias_column(dcm_hc, 13.0)
            c = np.sqrt(fraction) * root @ rng.standard_normal(3)
            z0 = xi[:3] + c + k * b + np.sqrt(1.0 - fraction) * root @ rng.standard_normal(3)
            state = cw_ekf.initialise(z0, np.zeros(3), R_H, fraction, 0.01, sigma_k if consider else 0.0, b)
            state.x[3:6] = rng.normal(0.0, 0.01, 3)
            for _ in range(steps):
                xi = cw.cw_step(N, xi, np.zeros(3), DT)
                c = decay * c + np.sqrt(1.0 - decay**2) * np.sqrt(fraction) * root @ rng.standard_normal(3)
                z = xi[:3] + c + k * b + np.sqrt(1.0 - fraction) * root @ rng.standard_normal(3)
                b = cw_ekf.bias_column(dcm_hc, float(np.linalg.norm(state.rho)))
                state = cw_ekf.filter_step(state, N, DT, np.zeros(3), q_v, tau, fraction, R_H, z, np.inf, b if consider else None).state
                assert state.x[cw_ekf.BIAS] == 0.0
            e = state.x[:6] - xi
            nees[consider].append(float(e @ np.linalg.solve(state.covariance[:6, :6], e)))
    bounds = chi2.ppf([0.005, 0.995], runs * 6) / runs
    assert bounds[0] <= np.mean(nees[True]) <= bounds[1]
    assert np.mean(nees[False]) > 2.0 * bounds[1]


def test_position_restart_keeps_the_velocity_and_adds_only_the_input_error() -> None:
    """7e note 3.2: a restart moves the position, keeps v, and grows P_vv by sigma_in^2 only."""
    r_h = np.diag([0.02, 0.02, 0.2]) ** 2
    state = cw_ekf.initialise(np.array([0.0, -13.0, 0.0]), np.array([0.001, -0.002, 0.0]), r_h, 0.6, 0.002)
    state.covariance[cw_ekf.VEL, cw_ekf.VEL] = np.diag([1e-6, 2e-6, 3e-6])
    rho = np.array([0.1, -12.4, 0.05])
    restarted = cw_ekf.restart_position(state, rho, r_h, 0.6, sigma_in=0.003)
    assert restarted.rho == pytest.approx(rho)
    assert restarted.v == pytest.approx(state.v)
    assert restarted.covariance[cw_ekf.VEL, cw_ekf.VEL] == pytest.approx(np.diag([1e-6, 2e-6, 3e-6]) + 0.003**2 * np.eye(3))
    assert np.all(restarted.covariance[cw_ekf.RHO, cw_ekf.VEL] == 0.0)
    fresh = cw_ekf.initialise(rho, state.v, r_h, 0.6, 0.0)
    assert restarted.covariance[cw_ekf.RHO, cw_ekf.RHO] == pytest.approx(fresh.covariance[cw_ekf.RHO, cw_ekf.RHO])
    assert np.all(np.linalg.eigvalsh(restarted.covariance) >= -1e-15)
