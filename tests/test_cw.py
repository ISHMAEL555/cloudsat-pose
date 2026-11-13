"""Tests for the Clohessy-Wiltshire closed form."""

import numpy as np
import pytest
from scipy.integrate import simpson

from gnc import cw

N = 1.0591e-3


def rk4_cw(xi: np.ndarray, u: np.ndarray, dt: float, steps: int) -> np.ndarray:
    def f(x: np.ndarray) -> np.ndarray:
        return np.concatenate((x[3:], cw.cw_acceleration(N, x, u)))

    h = dt / steps
    for _ in range(steps):
        k1 = f(xi)
        k2 = f(xi + 0.5 * h * k1)
        k3 = f(xi + 0.5 * h * k2)
        k4 = f(xi + h * k3)
        xi = xi + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return xi


def test_stm_matches_rk4_of_the_continuous_equations() -> None:
    xi0 = np.array([3.0, -50.0, 2.0, 0.01, 0.05, -0.02])
    for dt in (1.0, 60.0, 600.0):
        assert cw.cw_stm(N, dt) @ xi0 == pytest.approx(rk4_cw(xi0, np.zeros(3), dt, 2000), abs=1e-8)


def test_stm_over_one_period_returns_everything_but_the_secular_drift() -> None:
    period = 2.0 * np.pi / N
    phi = cw.cw_stm(N, period)
    expected = np.eye(6)
    expected[1, 0] = -6.0 * N * period  # along-track drift from a radial offset
    expected[1, 4] = -3.0 * period  # and from an along-track velocity
    assert phi == pytest.approx(expected, abs=1e-9)
    periodic = np.array([2.0, -13.0, 1.0, 0.0, -2.0 * N * 2.0, 0.0])  # y' = -2 n x makes it periodic
    assert phi @ periodic == pytest.approx(periodic, abs=1e-9)


def test_stm_at_zero_is_identity_and_composes() -> None:
    assert cw.cw_stm(N, 0.0) == pytest.approx(np.eye(6))
    assert cw.cw_stm(N, 7.0) @ cw.cw_stm(N, 5.0) == pytest.approx(cw.cw_stm(N, 12.0), abs=1e-12)


def test_input_matrix_is_the_integral_of_the_stm() -> None:
    dt = 30.0
    s = np.linspace(0.0, dt, 20001)
    columns = np.stack([cw.cw_stm(N, float(t))[:, 3:] for t in s])
    numeric = simpson(columns, x=s, axis=0)
    assert cw.cw_input_matrix(N, dt) == pytest.approx(numeric, abs=1e-9)


def test_step_with_input_matches_rk4() -> None:
    xi0 = np.array([0.0, -100.0, 0.0, 0.0, 0.1, 0.0])
    u = np.array([2e-4, -1e-4, 3e-4])
    assert cw.cw_step(N, xi0, u, 10.0) == pytest.approx(rk4_cw(xi0, u, 10.0, 1000), abs=1e-9)


def test_radial_impulse_from_v_bar_is_periodic_and_moves_away() -> None:
    dv = 0.02
    times = np.linspace(0.0, 2.0 * np.pi / N, 2000)
    orbit = cw.relative_orbit(N, np.array([0.0, -13.0, 0.0, dv, 0.0, 0.0]), times)
    assert np.all(orbit[:, 1] <= -13.0 + 1e-9)
    assert orbit[-1, :3] == pytest.approx([0.0, -13.0, 0.0], abs=1e-6)
    assert orbit[:, 1].min() == pytest.approx(-13.0 - 4.0 * dv / N, rel=1e-6)


def test_secular_drift_sign() -> None:
    posigrade = np.array([0.0, -13.0, 0.0, 0.0, 0.01, 0.0])
    assert cw.secular_drift_per_orbit(N, posigrade) < 0.0  # away from the target at +y
    assert cw.secular_drift_per_orbit(N, posigrade) == pytest.approx(-3.0 * 0.01 * 2.0 * np.pi / N)


def test_hill_dcm_is_a_rotation_about_z() -> None:
    dcm = cw.hill_dcm(N, 1000.0)
    assert dcm @ dcm.T == pytest.approx(np.eye(3))
    assert dcm[2] == pytest.approx([0.0, 0.0, 1.0])
    assert np.linalg.det(dcm) == pytest.approx(1.0)
