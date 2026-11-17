"""Tests for the filter with Gauss-Markov measurement-error states."""

import numpy as np
import pytest

from filter import mekf, mekf_gm
from pose.attitude import random_beta

OMEGA = np.array([0.08, -0.05, 0.11])


def full_covariance() -> np.ndarray:
    """Return a measurement covariance with attitude-position cross terms."""
    factor = np.diag([0.01, 0.01, 0.02, 0.05, 0.05, 0.3])
    correlation = np.eye(6)
    correlation[0, 4] = correlation[4, 0] = 0.5
    correlation[1, 3] = correlation[3, 1] = -0.5
    return factor @ correlation @ factor


def test_h_sees_the_pose_error_and_c() -> None:
    dx = np.arange(18.0)
    assert mekf_gm.measurement_matrix() @ dx == pytest.approx(np.array([0, 1, 2, 6, 7, 8.0]) + dx[12:])


def test_initial_pose_and_c_are_correlated_by_the_shared_error() -> None:
    covariance = full_covariance()
    state = mekf_gm.initialise(random_beta(np.random.default_rng(0)), np.array([0.0, 0.0, 20.0]), covariance, 0.8)
    assert state.covariance[12:, 12:] == pytest.approx(0.8 * covariance)
    assert state.covariance[0, 12] == pytest.approx(-0.8 * covariance[0, 0])
    assert state.covariance[6, 15] == pytest.approx(-0.8 * covariance[3, 3])
    assert state.covariance == pytest.approx(state.covariance.T)
    assert np.linalg.eigvalsh(state.covariance).min() > -1e-12


def test_c_decays_and_keeps_its_stationary_covariance() -> None:
    covariance = full_covariance()
    state = mekf_gm.initialise(random_beta(np.random.default_rng(1)), np.array([0.0, 0.0, 20.0]), covariance, 0.8)
    state.error = np.ones(6)
    predicted = mekf_gm.propagate(state, 0.5, 1e-6, 1e-6, 2.0, 0.8, covariance)
    assert predicted.error == pytest.approx(np.exp(-0.25) * np.ones(6))
    assert predicted.covariance[12:, 12:] == pytest.approx(0.8 * covariance)


def test_fraction_zero_is_the_plain_filter() -> None:
    generator = np.random.default_rng(2)
    covariance = full_covariance()
    beta, r = random_beta(generator), np.array([0.5, -0.3, 20.0])
    plain, gm = mekf.initialise(beta, r, covariance), mekf_gm.initialise(beta, r, covariance, 0.0)
    for _ in range(20):
        beta_m = mekf.apply_rotation(beta, generator.normal(0.0, 0.01, 3))
        r_m = r + generator.normal(0.0, 0.05, 3)
        plain = mekf.filter_step(plain, 0.1, 1e-5, 1e-5, beta_m, r_m, covariance).state
        gm = mekf_gm.filter_step(gm, 0.1, 1e-5, 1e-5, 2.0, 0.0, covariance, beta_m, r_m)[0]
    assert gm.beta == pytest.approx(plain.beta)
    assert gm.omega == pytest.approx(plain.omega)
    assert gm.r == pytest.approx(plain.r)
    assert gm.covariance[:12, :12] == pytest.approx(plain.covariance)


def test_gate_rejects_an_outlier_and_propagates_only() -> None:
    covariance = full_covariance()
    state = mekf_gm.initialise(random_beta(np.random.default_rng(3)), np.array([0.0, 0.0, 20.0]), covariance, 0.8)
    far = mekf.apply_rotation(state.beta, np.array([1.0, 0.0, 0.0]))
    new, _, _, nis, measured, accepted = mekf_gm.filter_step(state, 0.1, 1e-6, 1e-6, 2.0, 0.8, covariance, far, state.r)
    assert measured and not accepted
    assert nis > mekf.GATE_99_6_DOF
    assert new.covariance == pytest.approx(mekf_gm.propagate(state, 0.1, 1e-6, 1e-6, 2.0, 0.8, covariance).covariance)


def test_no_measurement_propagates_only() -> None:
    covariance = full_covariance()
    state = mekf_gm.initialise(random_beta(np.random.default_rng(4)), np.array([0.0, 0.0, 20.0]), covariance, 0.8)
    _, _, _, nis, measured, accepted = mekf_gm.filter_step(state, 0.1, 1e-6, 1e-6, 2.0, 0.8, covariance)
    assert np.isnan(nis) and not measured and not accepted


def simulate(seed: int, frames: int = 400) -> tuple:
    """Run the filter on the correlated noise it models; return settled NEES and NIS, and RMS."""
    generator = np.random.default_rng(seed)
    covariance = full_covariance()
    factor = np.linalg.cholesky(covariance)
    fraction, tau, dt = 0.8, 2.0, 0.1
    decay = np.exp(-dt / tau)
    beta, r, v = random_beta(generator), np.array([0.5, -0.3, 20.0]), np.array([0.02, -0.01, 0.03])
    c = np.sqrt(fraction) * factor @ generator.standard_normal(6)
    state, nees, nis, attitude = None, [], [], []
    for frame in range(frames):
        noise = c + np.sqrt(1.0 - fraction) * factor @ generator.standard_normal(6)
        beta_m, r_m = mekf.apply_rotation(beta, noise[:3]), r + noise[3:]
        if state is None:
            state = mekf_gm.initialise(beta_m, r_m, covariance, fraction)
        else:
            state, _, _, value, _, _ = mekf_gm.filter_step(state, dt, 1e-10, 1e-10, tau, fraction, covariance, beta_m, r_m, gate=np.inf)
            nis.append(value)
        error = np.r_[mekf.attitude_error(beta, state.beta), OMEGA - state.omega, r - state.r, v - state.v]
        if frame >= 100:
            nees.append(error @ np.linalg.solve(state.covariance[:12, :12], error))
            attitude.append(error[:3] @ error[:3])
        beta, r = mekf.apply_rotation(beta, OMEGA * dt), r + v * dt
        c = decay * c + np.sqrt(fraction * (1.0 - decay**2)) * factor @ generator.standard_normal(6)
    return np.mean(nees), np.mean(nis[99:]), np.sqrt(np.mean(attitude))


def test_filter_is_consistent_on_the_correlated_noise_it_models() -> None:
    results = np.array([simulate(seed) for seed in range(30)])
    assert results[:, 0].mean() == pytest.approx(12.0, abs=1.5)
    assert results[:, 1].mean() == pytest.approx(6.0, abs=0.3)


def test_known_acceleration_enters_r_and_v_only() -> None:
    covariance = full_covariance()
    state = mekf_gm.initialise(random_beta(np.random.default_rng(5)), np.array([0.0, 0.0, 20.0]), covariance, 0.4)
    a = np.array([2e-3, 0.0, -1e-3])
    with_input = mekf_gm.propagate(state, 0.1, 1e-6, 1e-8, 1.3, 0.4, covariance, a)
    without = mekf_gm.propagate(state, 0.1, 1e-6, 1e-8, 1.3, 0.4, covariance)
    assert with_input.r == pytest.approx(without.r + 0.5 * a * 0.01)
    assert with_input.v == pytest.approx(without.v + a * 0.1)
    assert with_input.covariance == pytest.approx(without.covariance)
    assert with_input.error == pytest.approx(without.error)
    stepped = mekf_gm.filter_step(state, 0.1, 1e-6, 1e-8, 1.3, 0.4, covariance, acceleration=a)[0]
    assert stepped.v == pytest.approx(with_input.v)


INERTIA = np.diag([775.188, 609.712, 543.559])


def test_euler_propagation_follows_the_torque_free_truth() -> None:
    """With the exact inertia and a still camera the variant tracks a 2 deg/s tumble; the frozen model drifts."""
    from pose.dynamics import propagate_attitude

    rng = np.random.default_rng(7)
    beta0, omega0 = random_beta(rng), np.deg2rad(2.0) * np.array([0.6, 0.48, 0.64])
    betas, omegas = propagate_attitude(beta0, omega0, INERTIA, 0.1, 601, substeps=20)
    covariance = full_covariance()
    euler = mekf_gm.initialise(beta0, np.array([0.0, 0.0, 13.0]), covariance, 0.4)
    euler.omega = omega0.copy()
    frozen = mekf_gm.initialise(beta0, np.array([0.0, 0.0, 13.0]), covariance, 0.4)
    frozen.omega = omega0.copy()
    zero = np.zeros(3)
    for _ in range(600):
        euler = mekf_gm.propagate_euler(euler, 0.1, 1e-8, 1e-8, 1.3, 0.4, covariance, INERTIA, zero, zero)
        frozen = mekf_gm.propagate(frozen, 0.1, 1e-8, 1e-8, 1.3, 0.4, covariance)
    assert euler.omega == pytest.approx(omegas[-1], abs=1e-7)
    assert np.linalg.norm(mekf.attitude_error(betas[-1], euler.beta)) < 1e-5
    assert np.linalg.norm(frozen.omega - omegas[-1]) > 1e-3  # 60 s of Euler terms the frozen model misses


def test_euler_propagation_handles_a_rotating_camera() -> None:
    """omega_BC = omega_BN - [BC] omega_CN: a camera turning at a constant rate about its boresight with a
    still target gives omega_BC = -[BC] omega_CN throughout."""
    from pose.attitude import beta_to_dcm

    covariance = full_covariance()
    state = mekf_gm.initialise(random_beta(np.random.default_rng(8)), np.array([0.0, 0.0, 13.0]), covariance, 0.4)
    omega_cn = np.array([0.0, 0.0, np.deg2rad(1.0)])
    state.omega = -beta_to_dcm(state.beta) @ omega_cn
    for _ in range(100):
        state = mekf_gm.propagate_euler(state, 0.1, 1e-8, 1e-8, 1.3, 0.4, covariance, INERTIA, omega_cn, omega_cn)
        assert state.omega == pytest.approx(-beta_to_dcm(state.beta) @ omega_cn, abs=1e-9)


def test_euler_jacobian_matches_a_finite_difference() -> None:
    omega = np.deg2rad(2.0) * np.array([0.3, -0.8, 0.5])
    numeric = np.empty((3, 3))
    h = 1e-7
    for k in range(3):
        step = np.zeros(3)
        step[k] = h
        numeric[:, k] = (mekf_gm.euler_omega_dot(omega + step, INERTIA) - mekf_gm.euler_omega_dot(omega - step, INERTIA)) / (2.0 * h)
    assert mekf_gm.euler_jacobian(omega, INERTIA) == pytest.approx(numeric, rel=1e-6, abs=1e-12)


def test_filter_step_uses_the_euler_variant_only_when_asked() -> None:
    covariance = full_covariance()
    state = mekf_gm.initialise(random_beta(np.random.default_rng(9)), np.array([0.0, 0.0, 13.0]), covariance, 0.4)
    state.omega = np.deg2rad(2.0) * np.array([0.6, 0.48, 0.64])
    frozen = mekf_gm.filter_step(state, 0.1, 1e-8, 1e-8, 1.3, 0.4, covariance)[0]
    assert frozen.omega == pytest.approx(state.omega)
    zero = np.zeros(3)
    euler = mekf_gm.filter_step(state, 0.1, 1e-8, 1e-8, 1.3, 0.4, covariance, euler=(INERTIA, zero, zero))[0]
    assert not np.allclose(euler.omega, state.omega, rtol=0, atol=1e-9)
