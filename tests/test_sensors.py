"""Tests for the accelerometer model and its error budget."""

import numpy as np
import pytest

from gnc import config, sensors

CONFIGS = config.load_configs()
ACCEL = CONFIGS.vehicle["accelerometer"]


def test_integrated_delta_v_error_is_inside_the_budget_for_an_abort_burn() -> None:
    dv, burn_time, dt = 0.11, 11.0, 0.01
    budget = sensors.delta_v_error_budget(ACCEL, dv, burn_time, CONFIGS.gnc["abort"]["eps_term_m_s"])
    bound = budget["total"] - budget["termination"]  # the termination term is not a sensor error
    errors = []
    for seed in range(500):
        rng = np.random.default_rng(seed)
        accel = sensors.from_config(ACCEL, rng)
        sensors.reset(accel)
        true_force = np.array([dv / burn_time, 0.0, 0.0])
        for _ in range(int(burn_time / dt)):
            sensors.measure(accel, true_force, dt, rng)
        errors.append(np.abs(accel.delta_v - np.array([dv, 0.0, 0.0])).max())
    errors = np.array(errors)
    assert np.quantile(errors, 0.99) < bound
    assert errors.max() < 1.2 * bound
    assert budget["total"] == pytest.approx(5.7e-3, abs=2e-4)


def test_noise_level_matches_the_velocity_random_walk() -> None:
    rng = np.random.default_rng(1)
    accel = sensors.from_config(ACCEL, rng)
    accel.bias[:] = 0.0
    accel.lever[:] = 0.0
    sigma_per_sqrt_s = ACCEL["vrw_m_s_per_sqrt_h"] / 60.0
    spreads = []
    for _ in range(300):
        sensors.reset(accel)
        for _ in range(100):
            sensors.measure(accel, np.zeros(3), 0.1, rng)
        spreads.append(accel.delta_v[0])
    assert np.std(spreads) == pytest.approx(sigma_per_sqrt_s * np.sqrt(10.0), rel=0.15)


def test_bias_scale_and_misalignment_stay_within_the_bounds() -> None:
    for seed in range(50):
        accel = sensors.from_config(ACCEL, np.random.default_rng(seed))
        assert np.all(np.abs(accel.bias) <= ACCEL["bias_m_s2"])
        assert abs(accel.scale) <= ACCEL["scale_factor"]
        assert np.all(np.abs(accel.misalignment - np.eye(3)) <= ACCEL["misalignment_rad"] + 1e-12)
