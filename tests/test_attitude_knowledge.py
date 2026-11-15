"""Tests for the 7d chaser attitude-knowledge error model (gnc/attitude_knowledge.py)."""
import numpy as np

from filter import mekf
from gnc import attitude_knowledge as ak
from gnc.types import TruthState

CFG = {"sigma_arcsec": [10.0, 10.0, 60.0], "tau_s": 100.0, "gyro_arw_deg_sqrt_h": 0.005, "gyro_bias_deg_h": 0.01, "gyro_bias_tau_s": 100.0}


def truth() -> TruthState:
    """A truth state with an arbitrary chaser attitude and rate."""
    beta = np.array([0.9, 0.1, -0.3, 0.2])
    return TruthState(0.0, np.array([0.0, -13.0, 0.0]), np.zeros(3), beta / np.linalg.norm(beta), np.array([0.0, 1e-3, 0.0]), np.array([1.0, 0, 0, 0]), np.zeros(3))


def test_attitude_error_has_the_stated_sigmas() -> None:
    """Over a long run the attitude error per axis has the configured standard deviation."""
    k = ak.from_config(CFG, run_seed=1, dt=0.1)
    t = truth()
    errors = np.array([mekf.attitude_error(ak.observe(k, t).beta_AN, t.beta_AN) for _ in range(60000)])
    sigma = np.rad2deg(errors.std(axis=0)) * 3600.0
    assert np.allclose(sigma, CFG["sigma_arcsec"], rtol=0.25)


def test_rate_error_is_bias_plus_white_noise() -> None:
    """The rate error's mean over a run is within a few bias sigmas, and its scatter is the ARW's."""
    k = ak.from_config(CFG, run_seed=2, dt=0.1)
    t = truth()
    rates = np.array([ak.observe(k, t).omega_AN - t.omega_AN for _ in range(20000)])
    arw_sigma = np.deg2rad(0.005) / 60.0 / np.sqrt(0.1)
    assert np.allclose(rates.std(axis=0), arw_sigma, rtol=0.1)
    assert np.all(np.abs(rates.mean(axis=0)) < 5.0 * np.deg2rad(0.01) / 3600.0 + 5.0 * arw_sigma / np.sqrt(20000))


def test_other_fields_are_the_truth() -> None:
    """Only the chaser's attitude and rate are changed."""
    k = ak.from_config(CFG, run_seed=3, dt=0.1)
    t = truth()
    known = ak.observe(k, t)
    assert np.array_equal(known.rho_H, t.rho_H) and np.array_equal(known.beta_BN, t.beta_BN)


def test_torque_observer_finds_a_constant_disturbance() -> None:
    """With the true rate following command + 0.02 N m, the observer's estimate converges to 0.02 N m."""
    from types import SimpleNamespace

    inertia = np.diag([30.5, 30.5, 25.0])
    nav = SimpleNamespace(torque_observer_s=2.0, omega_an_prev=None, torque_disturbance=np.zeros(3), inertia_A=inertia, dt=0.1)
    command, disturbance = np.array([0.01, 0.0, -0.005]), np.array([0.02, 0.0, 0.0])
    omega, t = np.zeros(3), truth()
    for _ in range(300):
        t = TruthState(t.t + 0.1, t.rho_H, t.v_H, t.beta_AN, omega.copy(), t.beta_BN, t.omega_BN)
        out = ak.observed_torque(nav, t, command)
        omega = omega + np.linalg.solve(inertia, command + disturbance) * 0.1  # small rates: omega x I omega negligible
    assert np.allclose(out - command, disturbance, atol=1e-3)
