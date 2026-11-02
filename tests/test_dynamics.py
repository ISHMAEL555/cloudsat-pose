"""Tests for the torque-free dynamics and Euler parameter kinematics."""

import numpy as np
import pytest

from pose.attitude import beta_to_dcm, random_beta
from pose.dynamics import (
    beta_dot,
    box_inertia,
    euler_omega_dot,
    parallel_axis,
    propagate_attitude,
    rk4_attitude_step,
)

INERTIA = np.array([[700.0, 5.0, -10.0], [5.0, 550.0, 3.0], [-10.0, 3.0, 400.0]])


def test_box_inertia_matches_the_formula() -> None:
    assert box_inertia(12.0, (1.0, 2.0, 3.0)) == pytest.approx(np.diag([13.0, 10.0, 5.0]))


def test_parallel_axis_adds_the_offset_terms() -> None:
    result = parallel_axis(np.zeros((3, 3)), 2.0, np.array([0.0, 3.0, 0.0]))
    assert result == pytest.approx(np.diag([18.0, 0.0, 18.0]))
    off_diagonal = parallel_axis(np.zeros((3, 3)), 1.0, np.array([1.0, 1.0, 0.0]))
    assert off_diagonal[0, 1] == pytest.approx(-1.0)


def test_spin_about_a_principal_axis_has_no_angular_acceleration() -> None:
    principal = np.diag([700.0, 550.0, 400.0])
    assert euler_omega_dot(np.array([0.0, 0.1, 0.0]), principal) == pytest.approx(np.zeros(3))


def test_euler_omega_dot_matches_the_textbook_component_form() -> None:
    i1, i2, i3 = 700.0, 550.0, 400.0
    w = np.array([0.1, -0.2, 0.3])
    expected = [
        (i2 - i3) / i1 * w[1] * w[2],
        (i3 - i1) / i2 * w[2] * w[0],
        (i1 - i2) / i3 * w[0] * w[1],
    ]
    assert euler_omega_dot(w, np.diag([i1, i2, i3])) == pytest.approx(expected)


def test_beta_dot_matches_the_dcm_kinematics() -> None:
    # Schaub & Junkins: d[C]/dt = -[omega tilde] [C].
    beta = random_beta(np.random.default_rng(0))
    omega = np.array([0.03, -0.02, 0.05])
    h = 1e-6
    numeric = (beta_to_dcm(beta + h * beta_dot(beta, omega)) - beta_to_dcm(beta - h * beta_dot(beta, omega))) / (2 * h)
    tilde = np.array([[0, -omega[2], omega[1]], [omega[2], 0, -omega[0]], [-omega[1], omega[0], 0]])
    assert numeric == pytest.approx(-tilde @ beta_to_dcm(beta), abs=1e-7)


def test_beta_dot_keeps_the_norm() -> None:
    beta = random_beta(np.random.default_rng(1))
    assert beta @ beta_dot(beta, np.array([0.3, -0.1, 0.2])) == pytest.approx(0.0)


def test_rk4_step_keeps_unit_norm() -> None:
    beta, _ = rk4_attitude_step(np.array([1.0, 0, 0, 0]), np.array([0.1, 0.2, 0.3]), INERTIA, 0.01)
    assert np.linalg.norm(beta) == pytest.approx(1.0)


def test_constant_spin_about_a_principal_axis_matches_the_exact_rotation() -> None:
    principal = np.diag([700.0, 550.0, 400.0])
    rate = 0.1
    betas, omegas = propagate_attitude(np.array([1.0, 0, 0, 0]), np.array([0.0, 0.0, rate]), principal, 0.1, 101)
    assert omegas[-1] == pytest.approx([0.0, 0.0, rate])
    angle = rate * 10.0
    assert betas[-1] == pytest.approx([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)], abs=1e-9)


def test_torque_free_motion_conserves_energy_and_inertial_angular_momentum() -> None:
    omega0 = np.deg2rad(6.0) * np.array([0.6, 0.64, 0.48])
    betas, omegas = propagate_attitude(random_beta(np.random.default_rng(2)), omega0, INERTIA, 0.1, 600)
    energy = 0.5 * np.einsum("ij,jk,ik->i", omegas, INERTIA, omegas)
    # H in the inertial frame is [IB] H_B = [BI]^T [I] omega.
    momentum = np.array([beta_to_dcm(b).T @ (INERTIA @ w) for b, w in zip(betas, omegas)])
    assert np.ptp(energy) / energy[0] < 1e-9
    assert np.abs(momentum - momentum[0]).max() / np.linalg.norm(momentum[0]) < 1e-8


def test_propagation_shapes_and_start_state() -> None:
    beta0 = np.array([1.0, 0, 0, 0])
    omega0 = np.array([0.1, 0.0, 0.0])
    betas, omegas = propagate_attitude(beta0, omega0, INERTIA, 0.1, 5)
    assert betas.shape == (5, 4)
    assert omegas.shape == (5, 3)
    assert betas[0] == pytest.approx(beta0)
    assert omegas[0] == pytest.approx(omega0)
