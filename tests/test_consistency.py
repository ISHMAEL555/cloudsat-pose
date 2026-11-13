"""Tests of the ensemble NEES and NIS and of the Clopper-Pearson bounds."""

import numpy as np
import pytest
from scipy.stats import beta

from gnc import consistency


def kalman_toy(runs: int, steps: int, q_true: float, q_filter: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A 2-state constant-velocity Kalman filter on position measurements: (runs, steps) NEES and NIS."""
    rng = np.random.default_rng(seed)
    dt, r = 1.0, 0.25
    f = np.array([[1.0, dt], [0.0, 1.0]])
    q = lambda s: s * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    h = np.array([[1.0, 0.0]])
    nees, nis = np.empty((runs, steps)), np.empty((runs, steps))
    for k in range(runs):
        x = np.zeros(2)
        p = np.eye(2)
        xhat = rng.multivariate_normal(x, p)
        for i in range(steps):
            x = f @ x + rng.multivariate_normal(np.zeros(2), q(q_true))
            z = h @ x + rng.normal(0.0, np.sqrt(r), 1)
            xhat, p = f @ xhat, f @ p @ f.T + q(q_filter)
            s = h @ p @ h.T + r
            y = z - h @ xhat
            nis[k, i] = float(y @ np.linalg.solve(s, y))
            gain = p @ h.T @ np.linalg.inv(s)
            xhat, p = xhat + gain @ y, (np.eye(2) - gain @ h) @ p
            e = xhat - x
            nees[k, i] = float(e @ np.linalg.solve(p, e))
    return nees, nis


def test_a_consistent_filter_is_inside_the_band_about_95_percent_of_the_time() -> None:
    nees, nis = kalman_toy(50, 200, 0.01, 0.01, 0)
    for series, dof in ((nees, 2), (nis, 1)):
        result = consistency.ensemble(series, dof)
        assert 0.88 <= result.inside <= 0.99
        assert np.all(result.count == 50)


def test_an_optimistic_filter_is_above_the_band() -> None:
    nees, _ = kalman_toy(50, 200, 0.1, 0.001, 1)
    assert consistency.ensemble(nees, 2).above > 0.9


def test_the_band_follows_the_run_count_per_step() -> None:
    series = np.full((10, 3), np.nan)
    series[:, 0] = 2.0
    series[:4, 1] = 2.0
    result = consistency.ensemble(series, 2)
    assert list(result.count) == [10, 4, 0]
    assert result.upper[1] > result.upper[0]  # fewer runs: wider band
    assert np.isnan(result.mean[2]) and np.isnan(result.lower[2])


def test_clopper_pearson_matches_the_beta_quantiles() -> None:
    low, high = consistency.clopper_pearson(98, 100, 0.95, "lower")
    assert high == 1.0 and low == pytest.approx(beta.ppf(0.05, 98, 3))
    low, high = consistency.clopper_pearson(0, 50, 0.95, "upper")
    assert low == 0.0 and high == pytest.approx(1.0 - 0.05 ** (1.0 / 50))  # the rule of three, exactly
    low, high = consistency.clopper_pearson(5, 20, 0.95, "two")
    assert low == pytest.approx(beta.ppf(0.025, 5, 16)) and high == pytest.approx(beta.ppf(0.975, 6, 15))
    assert consistency.clopper_pearson(50, 50, 0.95, "lower")[0] == pytest.approx(0.05 ** (1.0 / 50))
