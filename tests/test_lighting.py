"""Tests of the Sun, eclipse and back-lighting geometry (Phase 7c)."""

import numpy as np
import pytest

from gnc import config, lighting
from gnc.cw import hill_dcm

N = 1.0591e-3
A = 7083.0e3


def geometry(beta_deg: float, theta0_deg: float) -> lighting.SunGeometry:
    beta, theta0 = np.deg2rad(beta_deg), np.deg2rad(theta0_deg)
    return lighting.SunGeometry(lighting.sun_direction_N(beta, theta0), A, N, beta, theta0)


def test_noon_and_midnight() -> None:
    g = geometry(0.0, 0.0)
    assert lighting.target_position_N(g, 0.0) / A == pytest.approx(g.sun_N)  # noon: radial points at the Sun
    assert not lighting.in_eclipse(g, 0.0)
    assert lighting.in_eclipse(g, np.pi / N)  # midnight


def test_eclipse_arc_matches_the_hand_worked_value() -> None:
    """705 km, beta 0: the shadow half-angle is arcsin(R/a) from midnight, 35.7% of the orbit."""
    arc = lighting.eclipse_arc(0.0, A)
    assert arc == pytest.approx(np.arcsin(lighting.EARTH_RADIUS_M / A), abs=1e-12)
    assert 2 * arc / (2 * np.pi) == pytest.approx(0.3568, abs=1e-3)
    g = geometry(0.0, 0.0)
    for theta, expected in ((np.pi - arc + 0.01, True), (np.pi - arc - 0.01, False), (np.pi + arc - 0.01, True), (np.pi + arc + 0.01, False)):
        assert lighting.in_eclipse(g, theta / N) == expected
    assert lighting.eclipse_arc(np.deg2rad(70.0), A) == 0.0  # high beta: no eclipse


def test_sun_turns_in_H_at_the_orbit_rate() -> None:
    g = geometry(10.0, 30.0)
    s0, s1 = lighting.sun_in_H(g, 0.0), lighting.sun_in_H(g, 1000.0)
    angle = np.arccos(np.clip((s0[:2] / np.linalg.norm(s0[:2])) @ (s1[:2] / np.linalg.norm(s1[:2])), -1, 1))
    assert angle == pytest.approx(N * 1000.0, rel=1e-9)
    assert s0[2] == pytest.approx(np.sin(np.deg2rad(10.0)))


def test_sunlit_window_keeps_every_run_out_of_the_shadow() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        beta = np.deg2rad(rng.uniform(0.0, 30.0))
        low, high = lighting.sunlit_start_window(beta, A, N, 1500.0, 120.0)
        theta0 = rng.uniform(low, high)
        g = lighting.SunGeometry(lighting.sun_direction_N(beta, theta0), A, N, beta, theta0)
        assert not any(lighting.in_eclipse(g, t) for t in np.arange(0.0, 1620.0, 5.0))


def test_back_lit_cone_and_the_v_bar_geometry() -> None:
    assert lighting.is_back_lit(np.array([0.0, 0.0, 1.0]))
    assert lighting.is_back_lit(np.array([np.sin(np.deg2rad(24.0)), 0.0, np.cos(np.deg2rad(24.0))]))
    assert not lighting.is_back_lit(np.array([np.sin(np.deg2rad(26.0)), 0.0, np.cos(np.deg2rad(26.0))]))
    assert not lighting.is_back_lit(np.array([0.0, 0.0, -1.0]))  # Sun behind the camera: front-lit
    theta0 = lighting.back_lit_theta0(0.0, N, 900.0)
    g = geometry(0.0, np.rad2deg(theta0))
    assert lighting.sun_in_H(g, 900.0) == pytest.approx(np.array([0.0, 1.0, 0.0]), abs=1e-9)


def test_every_7c_scenario_stays_in_sunlight() -> None:
    """Design note 2.3: each scenario's Sun draw ends its run at least the margin before eclipse."""
    paths = sorted(config.CONFIG_DIR.glob("scenario_7c_*.yaml"))
    for path in paths:
        scenario = config.load_yaml(path)
        n = config.mean_motion(scenario)
        radius = float(scenario["orbit"]["semi_major_axis_m"])
        margin = float(scenario["sun"]["eclipse_margin_s"])
        for seed in range(20):
            g = lighting.from_config(scenario["sun"], radius, n, float(scenario["duration_s"]), np.random.default_rng([seed, 7]))
            times = np.arange(0.0, float(scenario["duration_s"]) + margin, 5.0)
            assert not any(lighting.in_eclipse(g, t) for t in times), (path.name, seed)
