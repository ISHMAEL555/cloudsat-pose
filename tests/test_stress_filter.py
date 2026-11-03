"""Tests for the filter's stress experiments."""

import json
from pathlib import Path

import numpy as np
import pytest

from filter import mekf
from filter import run_filter as rf
from filter import stress_filter as sf
from pose.attitude import random_beta


def synthetic(frames: int = 120, seed: int = 0) -> tuple[rf.Measurements, rf.Truth]:
    """Return noiseless measurements and truth for constant rates at 10 Hz."""
    generator = np.random.default_rng(seed)
    times = np.arange(frames) / 10.0
    omega, velocity = np.array([0.08, -0.05, 0.11]), np.array([0.02, -0.01, 0.03])
    beta = random_beta(generator)
    betas = np.empty((frames, 4))
    for i in range(frames):
        betas[i] = beta
        beta = mekf.apply_rotation(beta, omega * 0.1)
    positions = np.array([0.5, -0.3, 20.0]) + np.outer(times, velocity)
    covariance = np.diag([1e-4, 1e-4, 2e-4, 2.5e-3, 2.5e-3, 0.09])
    truth = rf.Truth(betas, np.tile(omega, (frames, 1)), positions, np.tile(velocity, (frames, 1)))
    return rf.Measurements(times, np.ones(frames, dtype=bool), betas.copy(), positions.copy(), np.tile(covariance, (frames, 1, 1))), truth


def test_random_axis_is_a_unit_vector() -> None:
    assert np.linalg.norm(sf.random_axis(np.random.default_rng(0))) == pytest.approx(1.0)


def test_corrupt_makes_the_stated_errors() -> None:
    measurements, _ = synthetic(3)
    original_beta, original_r = measurements.betas[1].copy(), measurements.positions[1].copy()
    rng = np.random.default_rng(1)
    sf.corrupt(measurements, 1, sf.FLIP, rng)
    assert np.linalg.norm(mekf.attitude_error(measurements.betas[1], original_beta)) == pytest.approx(np.pi)
    assert measurements.positions[1] == pytest.approx(original_r)
    original_beta = measurements.betas[2].copy()
    original_r = measurements.positions[2].copy()
    sf.corrupt(measurements, 2, sf.OFFSET, rng)
    assert np.linalg.norm(mekf.attitude_error(measurements.betas[2], original_beta)) == pytest.approx(np.deg2rad(30.0))
    assert np.linalg.norm(measurements.positions[2] - original_r) == pytest.approx(1.0)


def test_corrupt_rejects_an_unknown_kind() -> None:
    with pytest.raises(ValueError):
        sf.corrupt(synthetic(2)[0], 0, "other", np.random.default_rng(0))


def test_inject_corrupts_about_three_percent_half_of_each_and_never_the_first() -> None:
    measurements, _ = synthetic(300)
    corrupted, injected = sf.inject_outliers(measurements, 1, np.random.default_rng(2))
    flips, offsets = injected[sf.FLIP], injected[sf.OFFSET]
    assert flips.size + offsets.size == 9
    assert abs(flips.size - offsets.size) == 1
    assert 0 not in flips and 0 not in offsets
    assert not set(flips) & set(offsets)
    changed = np.flatnonzero(np.abs(corrupted.betas - measurements.betas).max(axis=1) > 0.0)
    assert sorted(changed.tolist()) == sorted([*flips.tolist(), *offsets.tolist()])
    assert measurements.betas[flips[0]] == pytest.approx(synthetic(300)[0].betas[flips[0]])


def test_inject_at_one_hertz_uses_the_kept_frames_and_at_least_one() -> None:
    measurements, _ = synthetic(300)
    _, injected = sf.inject_outliers(measurements, 10, np.random.default_rng(3))
    chosen = np.r_[injected[sf.FLIP], injected[sf.OFFSET]]
    assert chosen.size == 1
    assert chosen[0] % 10 == 0


def test_inject_splits_odd_counts_either_way() -> None:
    measurements, _ = synthetic(300)
    sizes = {sf.inject_outliers(measurements, 1, np.random.default_rng(seed))[1][sf.FLIP].size for seed in range(20)}
    assert sizes == {4, 5}


def test_gate_catches_every_outlier_on_a_clean_run_and_gate_off_is_worse() -> None:
    measurements, truth = synthetic(200)
    variant = rf.Variant("test", "Test", None, 1, 1e-6, 1e-6)
    result = sf.gate_test(measurements, truth, variant, measurements.times >= 5.0, seeds=3)
    assert result["hits"] == result["totals"]
    assert result["false_alarms"] == 0
    assert result["off"][0] > result["on"][0]
    assert result["on"][0] == pytest.approx(result["clean"][0], abs=1.0)


def test_detection_grows_with_the_size_of_the_error() -> None:
    measurements, truth = synthetic(200)
    variant = rf.Variant("test", "Test", None, 1, 1e-6, 1e-6)
    frames = measurements.times >= 5.0
    small = sf.detection_by_size(measurements, truth, variant, frames, 0.01)
    large = sf.detection_by_size(measurements, truth, variant, frames, 30.0)
    assert small["hits"] == 0
    assert large["hits"] == large["total"]


def test_the_chosen_variant_exists() -> None:
    assert rf.CHOSEN_KEY in {variant.key for variant in rf.VARIANTS}


def test_gap_test_reports_a_covariance_that_grows() -> None:
    measurements, truth = synthetic(300)
    variant = rf.Variant("test", "Test", None, 1, 1e-5, 1e-5)
    result = sf.gap_test(measurements, truth, variant, 2.0)
    assert result["cases"] > 0
    assert result["growth"] > 1.0
    assert result["within"] == pytest.approx(1.0)


def test_corrupt_run_with_the_same_error_keeps_the_solutions_in_agreement() -> None:
    measurements, _ = synthetic(20)
    gross = np.array([5, 6, 7])
    same = sf.corrupt_run(measurements, gross, True, np.random.default_rng(1))
    assert same.betas[4] == pytest.approx(measurements.betas[4])
    angle, distance = sf.guard.prediction_errors(same.betas[5:8], same.positions[5:8], same.times[5:8])
    assert angle == pytest.approx(0.0, abs=1e-6)
    assert distance == pytest.approx(0.0, abs=1e-6)
    apart = sf.corrupt_run(measurements, gross, False, np.random.default_rng(1))
    assert sf.guard.prediction_errors(apart.betas[5:8], apart.positions[5:8], apart.times[5:8])[0] > np.deg2rad(10.0)


def test_recovery_time_needs_the_error_to_stay_small() -> None:
    times = np.arange(100) / 10.0
    errors = np.zeros((100, 12))
    errors[:30, 0] = 1.0
    errors[35:38, 0] = 1.0
    assert sf.recovery_time(errors, times, 10) == pytest.approx(2.8)
    errors[:, 0] = 1.0
    assert np.isinf(sf.recovery_time(errors, times, 10))
    assert sf.recovery_time(np.zeros((100, 12)), times, 10) == pytest.approx(0.0)


def test_scenario_frames() -> None:
    measurements, _ = synthetic(300)
    measurements.valid[0] = False
    rng = np.random.default_rng(2)
    assert sf.scenario_frames(measurements, sf.FIRST_FRAME, rng)[0].tolist() == [1]
    frames, same = sf.scenario_frames(measurements, sf.FIRST_THREE_SAME, rng)
    assert frames.tolist() == [1, 2, 3] and same
    frames, same = sf.scenario_frames(measurements, sf.RUN_15, rng)
    assert frames.size == 15 and not same and np.all(np.diff(frames) == 1)
    assert sf.scenario_frames(measurements, sf.RUN_5_SAME, rng)[1]


def test_guard_recovers_where_the_gate_alone_never_does() -> None:
    measurements, truth = synthetic(200)
    variant = rf.Variant("gm", "GM", None, 1, 1e-5, 1e-6, 1.3, 0.4)
    frames = measurements.times >= 6.0
    result = sf.guard_scenario(measurements, truth, variant, rf.FROZEN_GUARD, frames, sf.FIRST_THREE_SAME, seeds=2)
    assert result["recovery_worst"] < 3.0
    assert result["restarts"] == 1
    assert result["gate_only"] > 30.0
    assert np.isinf(result["gate_only_recovery"])


def test_clean_margins_are_within_the_limits_on_a_constant_motion() -> None:
    margins = sf.clean_margins(synthetic(50)[0])
    assert margins["triples"] == 48
    assert margins["angle_max"] == pytest.approx(0.0, abs=1e-6)


def test_correlated_series_has_the_correlation_and_unit_variance() -> None:
    series = sf.correlated_series(20000, 0.9, np.random.default_rng(4))
    assert series.var(axis=0) == pytest.approx(np.ones(6), abs=0.15)
    assert np.corrcoef(series[:-1, 0], series[1:, 0])[0, 1] == pytest.approx(0.9, abs=0.02)
    white = sf.correlated_series(20000, 0.0, np.random.default_rng(5))
    assert abs(np.corrcoef(white[:-1, 0], white[1:, 0])[0, 1]) < 0.03


def test_synthetic_measurements_have_the_stated_size() -> None:
    measurements, truth = synthetic(4000)
    noisy = sf.synthetic_measurements(measurements, truth, 0.0, 0.25, np.random.default_rng(6))
    errors = noisy.positions - truth.positions
    assert errors.var(axis=0) == pytest.approx(0.25 * np.array([2.5e-3, 2.5e-3, 0.09]), rel=0.1)


def test_keypoint_correlation_skips_points_seldom_seen(tmp_path: Path) -> None:
    generator = np.random.default_rng(7)
    frames = 200
    true_uv = np.zeros((frames, 2, 2))
    errors = np.zeros((frames, 2, 2))
    for i in range(1, frames):
        errors[i] = 0.9 * errors[i - 1] + generator.standard_normal((2, 2))
    visibility = np.full((frames, 2), 2)
    visibility[:, 1] = 1
    labels = tmp_path / "labels.jsonl"
    labels.write_text("\n".join(json.dumps({"keypoints_uv": true_uv[i].tolist(), "visibility": visibility[i].tolist()}) for i in range(frames)), encoding="utf-8")
    predictions = tmp_path / "predictions.npz"
    np.savez(predictions, pred_uv=true_uv + errors)
    values = sf.keypoint_correlation(labels, predictions)
    assert values.size == 2
    assert values == pytest.approx(np.full(2, 0.9), abs=0.1)


def test_replace_between_keeps_what_surrounds_the_markers() -> None:
    text = f"above\n{sf.START_MARKER}\nold\n{sf.END_MARKER}\nbelow"
    result = sf.replace_between(text, ["new"])
    assert "above" in result and "below" in result and "new" in result and "old" not in result
