"""Tests for the truth dynamics of the closed loop."""

import numpy as np
import pytest

from gnc import dynamics
from gnc.types import ThrusterCommand, TruthState, Wrench
from pose.attitude import beta_to_dcm, random_beta

INERTIA = np.diag([30.5, 30.5, 25.0])
BODIES = dynamics.Bodies(1.0591e-3, 150.0, INERTIA, np.diag([775.2, 609.7, 543.6]))


def command(force: np.ndarray, torque: np.ndarray) -> ThrusterCommand:
    wrench = Wrench(0.0, force, torque)
    return ThrusterCommand(0.0, np.zeros(12), np.zeros(12), wrench, np.zeros(6))


def truth(rng: np.random.Generator) -> TruthState:
    return TruthState(
        0.0, np.array([0.0, -50.0, 0.0]), np.zeros(3), random_beta(rng), np.array([0.01, -0.02, 0.03]),
        random_beta(rng), np.array([0.02, 0.01, -0.015]),
    )


def test_torque_free_chaser_conserves_energy_momentum_and_norm() -> None:
    state = truth(np.random.default_rng(0))
    energy0 = dynamics.rotational_energy(state.omega_AN, INERTIA)
    momentum0 = dynamics.angular_momentum_N(state.beta_AN, state.omega_AN, INERTIA)
    for _ in range(10000):
        state = dynamics.step(state, command(np.zeros(3), np.zeros(3)), BODIES, 0.1)
    assert np.linalg.norm(state.beta_AN) == pytest.approx(1.0, abs=1e-12)
    assert dynamics.rotational_energy(state.omega_AN, INERTIA) == pytest.approx(energy0, rel=1e-9)
    assert dynamics.angular_momentum_N(state.beta_AN, state.omega_AN, INERTIA) == pytest.approx(momentum0, rel=1e-9)


def test_constant_torque_about_a_principal_axis_gives_the_expected_rate() -> None:
    state = TruthState(0.0, np.zeros(3), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3))
    torque = np.array([0.0, 0.0, 0.5])
    for _ in range(100):
        state = dynamics.step(state, command(np.zeros(3), torque), BODIES, 0.1)
    assert state.omega_AN == pytest.approx([0.0, 0.0, 0.5 / 25.0 * 10.0], abs=1e-12)


def test_force_in_a_becomes_acceleration_in_h() -> None:
    state = truth(np.random.default_rng(1))
    force_A = np.array([1.5, -0.5, 0.2])
    u = dynamics.force_to_hill(force_A, state.beta_AN, BODIES.n, state.t, BODIES.chaser_mass)
    assert np.linalg.norm(u) == pytest.approx(np.linalg.norm(force_A) / 150.0)
    next_state = dynamics.step(state, command(force_A, np.zeros(3)), BODIES, 0.01)
    assert (next_state.v_H - state.v_H) / 0.01 == pytest.approx(u, abs=1e-6)


def test_relative_pose_matches_the_definition() -> None:
    state = truth(np.random.default_rng(2))
    dcm_bc, omega_bc = dynamics.relative_pose(state, np.eye(3))
    expected = beta_to_dcm(state.beta_BN) @ beta_to_dcm(state.beta_AN).T
    assert dcm_bc == pytest.approx(expected)
    assert omega_bc == pytest.approx(state.omega_BN - expected @ state.omega_AN)
