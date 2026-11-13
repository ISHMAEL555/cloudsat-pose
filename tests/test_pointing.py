"""Tests for the pointing command."""

import numpy as np
import pytest

from gnc import cw, pointing
from gnc.types import NavEstimate
from pose.attitude import beta_to_dcm

N = 1.0591e-3
ROLL = np.array([0.0, 0.0, 1.0])


def nav(t: float, rho: np.ndarray, v: np.ndarray) -> NavEstimate:
    return NavEstimate(t, rho, v, np.array([1.0, 0, 0, 0]), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3), None, True, 0.0)


def test_boresight_points_at_the_target_and_x_along_the_orbit_normal() -> None:
    rho = np.array([3.0, -40.0, 2.0])
    dcm = pointing.desired_dcm(rho, cw.hill_dcm(N, 500.0), ROLL)
    assert dcm @ dcm.T == pytest.approx(np.eye(3)) and np.linalg.det(dcm) == pytest.approx(1.0)
    target_N = -cw.hill_dcm(N, 500.0).T @ rho
    assert dcm[2] == pytest.approx(target_N / np.linalg.norm(target_N))
    assert dcm[0] @ np.array([0.0, 0.0, 1.0]) > 0.99


def test_pointing_error_is_zero_for_the_desired_attitude() -> None:
    rho = np.array([-1.0, -20.0, 0.5])
    dcm = pointing.desired_dcm(rho, cw.hill_dcm(N, 0.0), ROLL)
    from pose.attitude import dcm_to_beta

    assert pointing.pointing_error_rad(dcm_to_beta(dcm), rho, cw.hill_dcm(N, 0.0), np.eye(3)) == pytest.approx(0.0, abs=1e-6)


def test_rate_matches_a_circular_target_motion() -> None:
    # A target direction rotating at a known rate in the chaser's x-z plane
    rate = 0.01
    dt = 0.1
    dcm_now = np.eye(3)
    angle = rate * dt
    dcm_next = np.array([[np.cos(angle), 0, -np.sin(angle)], [0, 1, 0], [np.sin(angle), 0, np.cos(angle)]])
    assert pointing.rate_from_dcms(dcm_now, dcm_next, dt) == pytest.approx([0.0, rate, 0.0], abs=1e-12)


def test_command_rate_is_consistent_with_the_lateral_velocity() -> None:
    rho = np.array([0.0, -20.0, 0.0])
    v = np.array([0.02, 0.0, 0.0])  # lateral drift: the target direction turns at v / range about z_H
    command = pointing.command(nav(0.0, rho, v), N, 0.1, ROLL)
    # plus the Hill frame's own rotation at n about the same axis
    assert np.linalg.norm(command.omega_d_Ad) == pytest.approx(0.02 / 20.0 + N, rel=0.02)
    command = pointing.command(nav(0.0, rho, np.zeros(3)), N, 0.1, ROLL)
    assert np.linalg.norm(command.omega_d_Ad) == pytest.approx(N, rel=0.02)
    assert beta_to_dcm(command.beta_AdN)[2] == pytest.approx([0.0, 1.0, 0.0])
