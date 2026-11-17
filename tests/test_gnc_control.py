"""Tests for the attitude controller and the translational force."""

import numpy as np
import pytest

from gnc import control, dynamics
from gnc.types import AttitudeCommand, GuidanceCommand, NavEstimate, ThrusterCommand, TruthState, Wrench
from pose.attitude import beta_to_dcm, dcm_to_beta

INERTIA = np.diag([30.5, 30.5, 25.0])
GAINS = control.gains(INERTIA, 0.1, 0.7)
BODIES = dynamics.Bodies(1.0591e-3, 150.0, INERTIA, np.diag([775.2, 609.7, 543.6]))


def nav_from(truth: TruthState) -> NavEstimate:
    return NavEstimate(truth.t, truth.rho_H, truth.v_H, truth.beta_AN, truth.omega_AN, truth.beta_BN, truth.omega_BN, None, True, 0.0)


def rotation_beta(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    return np.concatenate(([np.cos(angle / 2)], np.sin(angle / 2) * axis))


def simulate_step(angle: float, seconds: float = 60.0) -> tuple[np.ndarray, float]:
    """Regulate from an initial error of `angle` about a skew axis; return angle history and overshoot."""
    desired = AttitudeCommand(0.0, np.array([1.0, 0, 0, 0]), np.zeros(3))
    beta0 = rotation_beta(np.array([1.0, 2.0, 0.5]), angle)
    truth = TruthState(0.0, np.zeros(3), np.zeros(3), beta0, np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3))
    history = []
    for _ in range(int(seconds * 10)):
        torque = control.attitude_torque(nav_from(truth), desired, GAINS)
        command = ThrusterCommand(truth.t, np.zeros(12), np.zeros(12), Wrench(truth.t, np.zeros(3), torque), np.zeros(6))
        for _ in range(10):
            truth = dynamics.step(truth, command, BODIES, 0.01)
        error = control.attitude_error(truth.beta_AN, desired.beta_AdN)
        history.append(2.0 * np.arccos(min(1.0, abs(error[0]))))
    return np.array(history), truth


def test_step_response_settles_without_much_overshoot() -> None:
    history, _ = simulate_step(np.deg2rad(20.0), seconds=100.0)
    assert history[-1] < np.deg2rad(0.1)
    # with wn = 0.1 rad/s and zeta = 0.7, the 2% settling time is about 4 / (zeta wn) = 57 s
    assert history[570] < np.deg2rad(0.02 * 20.0) * 1.5
    # overshoot: the error should not grow again by more than 5% of the step after first reaching zero
    first_min = np.argmin(history > np.deg2rad(1.0))
    assert history[first_min:].max() < np.deg2rad(0.05 * 20.0)


def test_large_error_takes_the_short_way_round() -> None:
    history, _ = simulate_step(np.deg2rad(200.0), seconds=150.0)
    assert history[-1] < np.deg2rad(0.2)
    assert history.max() <= np.deg2rad(200.0) + 1e-9


def test_tracking_a_slowly_rotating_command() -> None:
    rate = np.array([0.0, 0.0, 0.002])
    truth = TruthState(0.0, np.zeros(3), np.zeros(3), np.array([1.0, 0, 0, 0]), rate.copy(), np.array([1.0, 0, 0, 0]), np.zeros(3))
    errors = []
    for k in range(1200):
        t = k * 0.1
        desired = AttitudeCommand(t, rotation_beta(np.array([0.0, 0.0, 1.0]), rate[2] * t), rate)
        torque = control.attitude_torque(nav_from(truth), desired, GAINS)
        command = ThrusterCommand(t, np.zeros(12), np.zeros(12), Wrench(t, np.zeros(3), torque), np.zeros(6))
        for _ in range(10):
            truth = dynamics.step(truth, command, BODIES, 0.01)
        error = control.attitude_error(truth.beta_AN, desired.beta_AdN)
        errors.append(2.0 * np.arccos(min(1.0, abs(error[0]))))
    assert max(errors[600:]) < np.deg2rad(0.1)


def test_translational_force_is_the_rotated_acceleration() -> None:
    beta = rotation_beta(np.array([0.3, -0.2, 0.9]), 1.0)
    nav = NavEstimate(100.0, np.zeros(3), np.zeros(3), beta, np.zeros(3), beta, np.zeros(3), None, True, 0.0)
    guidance = GuidanceCommand(100.0, np.array([1e-3, -2e-3, 5e-4]), np.zeros(3), np.zeros(3), 0.0, 0.0, "solved")
    force = control.translational_force(nav, guidance, 1.0591e-3, 150.0)
    assert np.linalg.norm(force) == pytest.approx(150.0 * np.linalg.norm(guidance.u_H))
    back = dynamics.force_to_hill(force, beta, 1.0591e-3, 100.0, 150.0)
    assert back == pytest.approx(guidance.u_H, abs=1e-12)
