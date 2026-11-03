"""Tests for the R calibration."""

import csv
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from pose import calibrate_r as c
from pose.pnp_ransac import pose_covariance


def synthetic(seed: int = 0, count: int = 4000, attitude_gain: float = 1.0, position_gain: float = 1.0) -> tuple:
    """Return errors drawn from a known R, with independent blocks, at sigma_px = 0.02 * diagonal."""
    rng = np.random.default_rng(seed)
    base = np.diag([1e-4, 2e-4, 1.5e-4, 4e-2, 3e-2, 9e-2])
    units = np.repeat(base[None], count, axis=0)
    diagonals = rng.uniform(100.0, 400.0, count)
    gains = np.r_[np.full(3, attitude_gain), np.full(3, position_gain)]
    errors = np.array(
        [rng.multivariate_normal(np.zeros(6), (0.02 * d) ** 2 * base) * gains for d in diagonals]
    )
    return errors, units, diagonals


def test_quoted_quantiles_match_scipy() -> None:
    assert c.CHI2_6_95 == pytest.approx(stats.chi2.ppf([0.025, 0.975], 6), abs=1e-3)
    assert c.CHI2_6_GATE_99 == pytest.approx(stats.chi2.ppf(0.99, 6), abs=1e-3)
    assert c.CHI2_3_95 == pytest.approx(stats.chi2.ppf([0.025, 0.975], 3), abs=1e-3)
    expected = stats.chi2.ppf(np.array(c.QUANTILES) / 100.0, 6)
    assert c.CHI2_6_QUANTILES == pytest.approx(expected, abs=1e-3)


def test_closed_form_cdf_matches_scipy() -> None:
    x = np.array([0.1, 1.0, 5.0, 20.0, 100.0])
    assert c.chi2_6_cdf(x) == pytest.approx(stats.chi2.cdf(x, 6))


def test_fit_recovers_a_known_sigma_fraction_without_block_scales() -> None:
    fit = c.fit_calibration(*synthetic())
    assert fit["a"] == pytest.approx(0.02, rel=0.02)
    assert fit["attitude_scale"] == 1.0
    assert fit["position_scale"] == 1.0


def test_fitted_mean_nees_is_six_exactly() -> None:
    errors, units, diagonals = synthetic(1, 500)
    a = c.fit_sigma_fraction(errors, units, diagonals, 1.0, 1.0)
    assert c.full_nees(errors, units, diagonals, a, 1.0, 1.0).mean() == pytest.approx(6.0)


def test_block_scales_appear_only_when_a_block_is_off() -> None:
    errors, units, diagonals = synthetic(2, attitude_gain=1.5, position_gain=0.8)
    fit = c.fit_calibration(errors, units, diagonals)
    assert fit["attitude_scale"] > 1.0 > fit["position_scale"]
    assert fit["attitude_scale"] * fit["a"] == pytest.approx(0.02 * 1.5, rel=0.03)
    assert fit["position_scale"] * fit["a"] == pytest.approx(0.02 * 0.8, rel=0.03)
    full = c.full_nees(errors, units, diagonals, fit["a"], fit["attitude_scale"], fit["position_scale"])
    assert full.mean() == pytest.approx(6.0)
    attitude, position = c.block_nees(errors, units, diagonals, fit["a"], fit["attitude_scale"], fit["position_scale"])
    assert attitude.mean() == pytest.approx(3.0, rel=0.05)
    assert position.mean() == pytest.approx(3.0, rel=0.05)


def test_gate_fraction_gives_the_requested_rejection() -> None:
    errors, units, diagonals = synthetic(3, 1000)
    a = c.sigma_fraction_for_gate(errors, units, diagonals, 1.0, 1.0, 0.03)
    values = c.full_nees(errors, units, diagonals, a, 1.0, 1.0)
    assert (values > c.CHI2_6_GATE_99).mean() == pytest.approx(0.03, abs=0.002)


def test_nees_row_uses_the_bounds_and_the_gate() -> None:
    full = np.array([0.5, 5.0, 15.0, 20.0])
    row = c.nees_row(full, np.full(4, 2.0), np.full(4, 4.0), np.ones(4, dtype=bool))
    assert row["frames"] == 4
    assert row["within_95"] == pytest.approx(0.25)
    assert row["rejected"] == pytest.approx(0.25)
    assert row["attitude"] == 2.0
    assert row["position"] == 4.0


def test_nees_row_of_nothing_is_nan() -> None:
    row = c.nees_row(np.array([1.0]), np.array([1.0]), np.array([1.0]), np.array([False]))
    assert row["frames"] == 0
    assert np.isnan(row["mean"])


def test_lag_one_correlation_skips_gaps() -> None:
    rng = np.random.default_rng(4)
    noise = rng.normal(size=(2000, 6))
    assert np.abs(c.lag_one_correlation(noise)).max() < 0.1
    walk = np.cumsum(noise, axis=0)
    walk[100] = np.nan
    assert c.lag_one_correlation(walk).min() > 0.9


def test_longest_gap_counts_consecutive_failures() -> None:
    assert c.longest_gap(np.array([True, False, False, True, False])) == 2
    assert c.longest_gap(np.array([True, True])) == 0


def test_constants_check_rejects_a_stale_calibration() -> None:
    good = {"a": c.SIGMA_PX_PER_DIAGONAL, "attitude_scale": c.ATTITUDE_SCALE, "position_scale": c.POSITION_SCALE}
    c.check_constants(good)
    with pytest.raises(ValueError, match="SIGMA_PX_PER_DIAGONAL"):
        c.check_constants({**good, "a": c.SIGMA_PX_PER_DIAGONAL * 1.2})


def test_measurements_round_trip_with_a_blank_row_for_failures(tmp_path: Path) -> None:
    unit = np.diag([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    unit[0, 3] = unit[3, 0] = 0.5
    run = {
        "solved": np.array([True, False]),
        "dcm_bc": np.array([np.eye(3), np.full((3, 3), np.nan)]),
        "r_c": np.array([[1.0, 2.0, 20.0], [np.nan] * 3]),
        "candidates": np.array([[True] * 7, [False] * 7]),
        "inliers": np.array([[True] * 6 + [False], [False] * 7]),
        "thresholds": np.array([5.0, 5.0]),
        "units": np.array([unit, np.full((6, 6), np.nan)]),
    }
    path = tmp_path / "pnp_meas.csv"
    c.write_measurements(path, np.array([0.0, 0.1]), run, np.array([200.0, 0.0]))
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["valid"] == "1"
    assert float(rows[0]["b0"]) == pytest.approx(1.0)
    assert float(rows[0]["rz_m"]) == pytest.approx(20.0)
    assert rows[0]["n_inliers"] == "6"
    assert float(rows[0]["sigma_px"]) == pytest.approx(c.SIGMA_PX_PER_DIAGONAL * 200.0, abs=1e-3)
    assert c.read_covariance(rows[0]) == pytest.approx(pose_covariance(unit, 200.0), rel=1e-6)
    assert rows[1]["valid"] == "0"
    assert rows[1]["t_s"] == "0.100"
    assert rows[1]["b0"] == ""
    assert rows[1]["R11"] == ""


def test_replace_between_keeps_everything_outside_the_markers() -> None:
    text = f"top\n{c.START_MARKER}\nold\n{c.END_MARKER}\nbottom\n"
    result = c.replace_between(text, ["new"])
    assert result.startswith("top\n")
    assert result.endswith("bottom\n")
    assert "new" in result
    assert "old" not in result
