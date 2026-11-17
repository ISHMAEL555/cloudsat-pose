"""Tests for the 12-state filter, and that its attitude error is the PnP dtheta."""

import numpy as np
import pytest
from scipy.stats import chi2

from filter import mekf
from pose.attitude import beta_to_dcm, dcm_to_beta, random_beta
from pose.dynamics import beta_dot
from pose.pnp_ransac import (
    apply_update,
    pose_error,
    refine_pose,
    rotation_matrix,
    unit_covariance,
)
from pose.camera import body_to_camera, intrinsics_from_blender, project_points

K = intrinsics_from_blender(39.0, 36.0, 640, 480)
POINTS_B = np.array(
    [
        [1.0, 0.2, 0.3],
        [-1.0, 0.4, -0.5],
        [0.3, 2.5, -0.6],
        [-0.2, -2.6, 0.5],
        [0.7, -0.8, 1.2],
        [-0.6, 0.9, 1.3],
        [0.5, 0.6, -1.1],
        [-0.8, -0.7, -1.2],
    ]
)
OMEGA = np.array([0.08, -0.05, 0.11])


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_gate_is_the_99_percent_chi_square_value() -> None:
    assert mekf.GATE_99_6_DOF == pytest.approx(chi2.ppf(0.99, 6), abs=1e-3)


def test_compose_matches_the_dcm_product() -> None:
    generator = rng(1)
    for _ in range(20):
        ab, bc = random_beta(generator), random_beta(generator)
        assert beta_to_dcm(mekf.compose(ab, bc)) == pytest.approx(beta_to_dcm(ab) @ beta_to_dcm(bc))


def test_conjugate_is_the_inverse() -> None:
    beta = random_beta(rng(2))
    assert beta_to_dcm(mekf.compose(beta, mekf.conjugate(beta))) == pytest.approx(np.eye(3))


@pytest.mark.parametrize("theta", [[0.3, -0.2, 0.5], [1e-10, 0.0, -2e-10], [0.0, 0.0, 0.0], [2.0, 1.0, -1.0]])
def test_rotation_and_beta_round_trip(theta: list[float]) -> None:
    theta = np.array(theta)
    beta = mekf.rotation_to_beta(theta)
    assert np.linalg.norm(beta) == pytest.approx(1.0)
    assert beta_to_dcm(beta) == pytest.approx(rotation_matrix(-theta))
    assert mekf.beta_to_rotation(beta) == pytest.approx(theta, abs=1e-12)


def test_rotation_ignores_the_sign_of_beta() -> None:
    beta = mekf.rotation_to_beta(np.array([0.3, -0.2, 0.5]))
    assert mekf.beta_to_rotation(-beta) == pytest.approx(mekf.beta_to_rotation(beta))


def test_attitude_propagation_matches_the_euler_parameter_kinematics() -> None:
    beta = random_beta(rng(3))
    state = mekf.initialise(beta, np.zeros(3), np.eye(6))
    state.omega = OMEGA.copy()
    predicted = mekf.propagate(state, 1e-4, 0.0, 0.0)
    assert (predicted.beta - beta) / 1e-4 == pytest.approx(beta_dot(beta, OMEGA), abs=1e-5)


def test_propagation_moves_position_with_velocity() -> None:
    state = mekf.initialise(random_beta(rng(4)), np.array([1.0, 2.0, 20.0]), np.eye(6))
    state.v = np.array([0.1, -0.2, 0.3])
    assert mekf.propagate(state, 0.5, 0.0, 0.0).r == pytest.approx([1.05, 1.9, 20.15])


# The measurement convention: what the PnP covariance describes must be what the filter's dalpha is.


def pnp_pose(generator: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    return beta_to_dcm(random_beta(generator)), np.array([0.4, -0.3, 20.0])


def test_the_filter_rotation_step_is_the_pnp_step() -> None:
    dcm, r_c = pnp_pose(rng(5))
    step = np.array([0.02, -0.03, 0.01, 0.1, -0.2, 0.3])
    pnp_dcm, pnp_r = apply_update(dcm, r_c, step)
    assert beta_to_dcm(mekf.apply_rotation(dcm_to_beta(dcm), step[:3])) == pytest.approx(pnp_dcm)
    assert r_c + step[3:] == pytest.approx(pnp_r)


def test_the_filter_attitude_error_is_the_pnp_error_for_a_small_rotation() -> None:
    dcm, r_c = pnp_pose(rng(6))
    other = rotation_matrix(np.array([0.002, -0.001, 0.003])) @ dcm
    state = mekf.initialise(dcm_to_beta(dcm), r_c, np.eye(6))
    y = mekf.innovation(state, dcm_to_beta(other), r_c + np.array([0.1, 0.2, 0.3]))
    # pose_error is first order in the angle, and the filter's error is exact: they differ at (3 mrad)^2.
    assert y == pytest.approx(pose_error(other, r_c + np.array([0.1, 0.2, 0.3]), dcm, r_c), abs=1e-5)


def pnp_innovations(generator: np.random.Generator, count: int, sigma_px: float) -> tuple:
    """Return the filter's innovations about the truth for PnP solves of noisy pixels, and R."""
    dcm, r_c = pnp_pose(generator)
    uv = project_points(K, body_to_camera(POINTS_B, dcm, r_c))
    state = mekf.initialise(dcm_to_beta(dcm), r_c, np.eye(6))
    errors = np.empty((count, 6))
    for i in range(count):
        noisy = uv + generator.normal(0.0, sigma_px, uv.shape)
        solved_dcm, solved_r = refine_pose(POINTS_B, noisy, K, dcm, r_c)
        errors[i] = mekf.innovation(state, dcm_to_beta(solved_dcm), solved_r)
    return errors, sigma_px**2 * unit_covariance(POINTS_B, uv, K, dcm, r_c), dcm


def test_the_pnp_covariance_describes_the_filter_innovation_including_the_cross_terms() -> None:
    errors, covariance, _ = pnp_innovations(rng(7), 1500, 1.0)
    sample = np.cov(errors, rowvar=False)
    scale = np.sqrt(np.outer(np.diag(covariance), np.diag(covariance)))
    assert np.abs((sample - covariance) / scale).max() < 0.12
    # The cross terms must be large enough here for this to test their sign.
    assert np.abs((covariance / scale)[:3, 3:]).max() > 0.3


def test_a_camera_frame_or_flipped_error_would_not_match_the_pnp_covariance() -> None:
    errors, covariance, dcm = pnp_innovations(rng(8), 1500, 1.0)
    scale = np.sqrt(np.outer(np.diag(covariance), np.diag(covariance)))

    def mismatch(transformed: np.ndarray) -> float:
        return float(np.abs((np.cov(transformed, rowvar=False) - covariance) / scale).max())

    in_camera_frame = errors.copy()
    in_camera_frame[:, :3] = errors[:, :3] @ dcm
    flipped = errors.copy()
    flipped[:, :3] = -errors[:, :3]
    assert mismatch(errors) < 0.12
    assert mismatch(in_camera_frame) > 0.3
    assert mismatch(flipped) > 0.3


def test_h_picks_attitude_and_position() -> None:
    dx = np.arange(12.0)
    assert mekf.measurement_matrix() @ dx == pytest.approx([0.0, 1.0, 2.0, 6.0, 7.0, 8.0])


# The covariance propagation.


def nonlinear_error(beta: np.ndarray, omega: np.ndarray, dx: np.ndarray, dt: float) -> np.ndarray:
    """Return the error after dt between two constant-rate propagations that start dx apart."""
    nominal = mekf.initialise(beta, np.array([0.0, 0.0, 20.0]), np.eye(6))
    nominal.omega, nominal.v = omega.copy(), np.array([0.1, 0.2, -0.1])
    true = mekf.initialise(mekf.apply_rotation(beta, dx[:3]), nominal.r + dx[6:9], np.eye(6))
    true.omega, true.v = omega + dx[3:6], nominal.v + dx[9:12]
    nominal, true = mekf.propagate(nominal, dt, 0.0, 0.0), mekf.propagate(true, dt, 0.0, 0.0)
    return np.r_[mekf.attitude_error(true.beta, nominal.beta), true.omega - nominal.omega, true.r - nominal.r, true.v - nominal.v]


def test_transition_matrix_matches_the_nonlinear_propagation() -> None:
    generator = rng(9)
    beta = random_beta(generator)
    matrix = mekf.transition_matrix(OMEGA, 1.0)
    for i in range(12):
        dx = np.zeros(12)
        dx[i] = 1e-6
        assert nonlinear_error(beta, OMEGA, dx, 1.0) / 1e-6 == pytest.approx(matrix[:, i], abs=1e-5)


def test_rate_integral_small_and_large_rates_agree() -> None:
    below = np.array([1e-5, 0.0, 0.0])
    above = np.array([1.1e-3, 0.0, 0.0])
    assert mekf.rate_integral(below, 0.1) == pytest.approx(0.1 * np.eye(3), abs=1e-6)
    fine = 2000
    numeric = sum(rotation_matrix(-OMEGA * (i + 0.5) / fine) for i in range(fine)) / fine
    assert mekf.rate_integral(OMEGA, 1.0) == pytest.approx(numeric, abs=1e-8)
    assert mekf.rate_integral(above, 0.05) == pytest.approx(0.05 * np.eye(3), abs=1e-4)


def test_process_noise_matches_a_finely_summed_covariance() -> None:
    dt, q_omega, q_v = 1.0, 1e-3, 2e-4
    fine = 2000
    step = dt / fine
    total = np.zeros((12, 12))
    for i in range(fine):
        noise = np.zeros((12, 12))
        noise[3:6, 3:6] = q_omega * step * np.eye(3)
        noise[9:12, 9:12] = q_v * step * np.eye(3)
        remaining = mekf.transition_matrix(OMEGA, dt - (i + 0.5) * step)
        total += remaining @ noise @ remaining.T
    result = mekf.process_noise(OMEGA, dt, q_omega, q_v)
    assert result == pytest.approx(total, rel=1e-3, abs=1e-10)
    assert result == pytest.approx(result.T)
    assert np.linalg.eigvalsh(result).min() > -1e-12


# The update.


def full_covariance() -> np.ndarray:
    """Return a measurement covariance with strong attitude-position cross terms."""
    factor = np.diag([0.01, 0.01, 0.02, 0.05, 0.05, 0.3])
    correlation = np.eye(6)
    correlation[0, 4] = correlation[4, 0] = 0.7
    correlation[1, 3] = correlation[3, 1] = -0.7
    correlation[2, 5] = correlation[5, 2] = 0.5
    return factor @ correlation @ factor


def test_initialise_places_r_and_the_large_rate_terms() -> None:
    covariance = full_covariance()
    state = mekf.initialise(random_beta(rng(10)), np.array([0.0, 0.0, 20.0]), covariance, 0.2, 0.7)
    assert state.covariance[np.ix_(mekf.POSE_INDEX, mekf.POSE_INDEX)] == pytest.approx(covariance)
    assert state.covariance[0, 7] == pytest.approx(covariance[0, 4])
    assert state.covariance[3, 3] == pytest.approx(0.04)
    assert state.covariance[11, 11] == pytest.approx(0.49)
    assert state.omega == pytest.approx(np.zeros(3))
    assert state.v == pytest.approx(np.zeros(3))


def test_update_keeps_the_covariance_symmetric_and_reduces_it() -> None:
    state = mekf.initialise(random_beta(rng(11)), np.array([0.0, 0.0, 20.0]), full_covariance())
    y = np.array([0.01, -0.01, 0.02, 0.05, -0.02, 0.1])
    updated = mekf.update(state, y, full_covariance())
    assert updated.covariance == pytest.approx(updated.covariance.T)
    assert np.trace(updated.covariance[np.ix_(mekf.POSE_INDEX, mekf.POSE_INDEX)]) < np.trace(
        state.covariance[np.ix_(mekf.POSE_INDEX, mekf.POSE_INDEX)]
    )
    assert np.linalg.eigvalsh(updated.covariance).min() > 0.0


def test_update_with_equal_covariances_moves_halfway_to_the_measurement() -> None:
    beta = random_beta(rng(12))
    state = mekf.initialise(beta, np.array([0.0, 0.0, 20.0]), full_covariance())
    y = np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.2])
    updated = mekf.update(state, y, full_covariance())
    assert updated.r == pytest.approx([0.0, 0.0, 20.1])
    assert mekf.attitude_error(updated.beta, beta) == pytest.approx([0.005, 0.0, 0.0], abs=1e-6)


def test_gate_rejects_an_outlier_and_propagates_only() -> None:
    state = mekf.initialise(random_beta(rng(13)), np.array([0.0, 0.0, 20.0]), full_covariance())
    state.v = np.array([0.1, 0.0, 0.0])
    beta_far = mekf.apply_rotation(state.beta, np.array([0.5, 0.0, 0.0]))
    result = mekf.filter_step(state, 0.1, 1e-6, 1e-6, beta_far, state.r, full_covariance())
    assert result.measured and not result.accepted
    assert result.nis > mekf.GATE_99_6_DOF
    expected = mekf.propagate(state, 0.1, 1e-6, 1e-6)
    assert result.state.r == pytest.approx(expected.r)
    assert result.state.covariance == pytest.approx(expected.covariance)


def test_no_measurement_propagates_only_and_grows_the_covariance() -> None:
    state = mekf.initialise(random_beta(rng(14)), np.array([0.0, 0.0, 20.0]), full_covariance())
    result = mekf.filter_step(state, 0.1, 1e-6, 1e-6)
    assert not result.measured and not result.accepted
    assert np.isnan(result.nis)
    assert np.trace(result.state.covariance) > np.trace(state.covariance)


# The whole filter, on measurements that are what it assumes: constant rates and white noise with
# the full R. If the filter is right, NEES and NIS must be chi-square here.


def simulate(seed: int, measurement_covariance: np.ndarray, frames: int = 300, filter_r: np.ndarray | None = None) -> tuple:
    """Run the filter on white-noise measurements; return settled NEES and NIS, and the final errors."""
    generator = rng(seed)
    beta_true, omega_true = random_beta(generator), OMEGA.copy()
    r_true, v_true = np.array([0.5, -0.3, 20.0]), np.array([0.02, -0.01, 0.03])
    used_r = measurement_covariance if filter_r is None else filter_r
    factor = np.linalg.cholesky(measurement_covariance)
    dt = 0.1
    state, nees, nis = None, [], []
    for frame in range(frames):
        noise = factor @ generator.standard_normal(6)
        beta_measured = mekf.apply_rotation(beta_true, -noise[:3])
        r_measured = r_true - noise[3:]
        if state is None:
            state = mekf.initialise(beta_measured, r_measured, used_r)
        else:
            step = mekf.filter_step(state, dt, 1e-10, 1e-10, beta_measured, r_measured, used_r, gate=np.inf)
            state = step.state
            nis.append(step.nis)
        error = np.r_[mekf.attitude_error(beta_true, state.beta), omega_true - state.omega, r_true - state.r, v_true - state.v]
        if frame >= 50:
            nees.append(error @ np.linalg.solve(state.covariance, error))
        beta_true = mekf.apply_rotation(beta_true, omega_true * dt)
        r_true = r_true + v_true * dt
    return np.array(nees), np.array(nis[49:]), error


def test_filter_is_consistent_on_the_noise_it_assumes() -> None:
    results = [simulate(seed, full_covariance()) for seed in range(40)]
    assert np.mean([nees.mean() for nees, _, _ in results]) == pytest.approx(12.0, abs=1.0)
    assert np.mean([nis.mean() for _, nis, _ in results]) == pytest.approx(6.0, abs=0.2)


def test_filter_recovers_the_rates_from_the_measurements() -> None:
    _, _, error = simulate(20, full_covariance(), frames=600)
    assert np.linalg.norm(error[3:6]) < 0.005
    assert np.linalg.norm(error[9:12]) < 0.01


def test_dropping_the_cross_terms_breaks_consistency() -> None:
    # Mean NIS cannot see this: E[y^T D^-1 y] = tr(D^-1 R) = 6 for any correlations. Its spread can.
    diagonal = np.diag(np.diag(full_covariance()))
    full = np.concatenate([simulate(seed, full_covariance())[1] for seed in range(10)])
    dropped = np.concatenate([simulate(seed, full_covariance(), filter_r=diagonal)[1] for seed in range(10)])
    assert full.var() == pytest.approx(12.0, rel=0.2)
    assert dropped.var() > 1.2 * full.var()


def test_known_acceleration_moves_r_and_v_but_not_the_covariance() -> None:
    """Phase 7b: the chaser's thruster acceleration is a known input to the translation states."""
    covariance = np.diag([0.01, 0.01, 0.02, 0.05, 0.05, 0.3]) ** 2
    state = mekf.initialise(random_beta(rng(3)), np.array([0.0, 0.0, 20.0]), covariance)
    state.v = np.array([0.01, -0.02, 0.03])
    a = np.array([1e-3, -2e-3, 5e-4])
    with_input, without = state, state
    for _ in range(100):
        with_input = mekf.propagate(with_input, 0.1, 1e-6, 1e-8, a)
        without = mekf.propagate(without, 0.1, 1e-6, 1e-8)
    t = 10.0
    assert with_input.r == pytest.approx(state.r + state.v * t + 0.5 * a * t**2, abs=1e-12)
    assert with_input.v == pytest.approx(state.v + a * t, abs=1e-12)
    assert with_input.covariance == pytest.approx(without.covariance)
    assert without.r == pytest.approx(state.r + state.v * t, abs=1e-12)
    step = mekf.filter_step(state, 0.1, 1e-6, 1e-8, acceleration=a)
    assert step.state.v == pytest.approx(state.v + a * 0.1)
