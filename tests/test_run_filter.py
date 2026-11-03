"""Tests for the filter runner and its consistency statistics."""

from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2

from filter import mekf
from filter import run_filter as rf
from pose.attitude import random_beta


def covariance() -> np.ndarray:
    return np.diag([1e-4, 1e-4, 2e-4, 2.5e-3, 2.5e-3, 0.09])


def synthetic(frames: int = 120, invalid: tuple[int, ...] = (), seed: int = 0) -> tuple[rf.Measurements, rf.Truth]:
    """Return white-noise measurements and truth for constant rates at 10 Hz."""
    generator = np.random.default_rng(seed)
    times = np.arange(frames) / 10.0
    omega, velocity = np.array([0.08, -0.05, 0.11]), np.array([0.02, -0.01, 0.03])
    beta = random_beta(generator)
    betas, positions = np.empty((frames, 4)), np.empty((frames, 3))
    for i in range(frames):
        betas[i] = beta
        positions[i] = np.array([0.5, -0.3, 20.0]) + velocity * times[i]
        beta = mekf.apply_rotation(beta, omega * 0.1)
    truth = rf.Truth(betas, np.tile(omega, (frames, 1)), positions, np.tile(velocity, (frames, 1)))
    measured = rf.Measurements(
        times,
        np.ones(frames, dtype=bool),
        np.empty((frames, 4)),
        np.empty((frames, 3)),
        np.tile(covariance(), (frames, 1, 1)),
    )
    factor = np.linalg.cholesky(covariance())
    for i in range(frames):
        noise = factor @ generator.standard_normal(6)
        measured.betas[i] = mekf.apply_rotation(betas[i], -noise[:3])
        measured.positions[i] = positions[i] - noise[3:]
    for i in invalid:
        measured.valid[i] = False
        measured.betas[i], measured.positions[i], measured.covariances[i] = np.nan, np.nan, np.nan
    return measured, truth


def test_chi_square_bounds_match_scipy() -> None:
    assert rf.CHI2_12_95 == pytest.approx(chi2.ppf([0.025, 0.975], 12), abs=1e-3)
    assert rf.CHI2_6_95 == pytest.approx(chi2.ppf([0.025, 0.975], 6), abs=1e-3)


def test_decimation_mask_keeps_every_nth_frame() -> None:
    assert np.flatnonzero(rf.decimation_mask(25, 10)).tolist() == [0, 10, 20]
    assert np.flatnonzero(rf.decimation_mask(25, 10, 3)).tolist() == [3, 13, 23]
    assert rf.decimation_mask(5, 1).all()


def test_inflation_factor() -> None:
    assert rf.inflation_factor(0.0) == pytest.approx(1.0)
    assert rf.inflation_factor(0.9) == pytest.approx(19.0)


def test_r_factor_of_a_variant() -> None:
    assert rf.r_factor(rf.BASELINE) == 1.0
    assert rf.r_factor(rf.Variant("x", "x", 0.5, 1, 1e-4, 1e-4)) == pytest.approx(3.0)


def test_autocorrelation_of_white_and_correlated_series() -> None:
    generator = np.random.default_rng(1)
    white = generator.standard_normal(20000)
    assert rf.autocorrelation(white, 3)[0] == pytest.approx(1.0)
    assert np.abs(rf.autocorrelation(white, 3)[1:]).max() < 0.03
    correlated = np.empty(20000)
    correlated[0] = 0.0
    for i in range(1, correlated.size):
        correlated[i] = 0.9 * correlated[i - 1] + generator.standard_normal()
    values = rf.autocorrelation(correlated, 2)
    assert values[1] == pytest.approx(0.9, abs=0.02)
    assert values[2] == pytest.approx(0.81, abs=0.03)


def test_rms_and_percentile_ignore_nan_rows() -> None:
    vectors = np.array([[3.0, 4.0], [np.nan, 1.0], [0.0, 0.0]])
    assert rf.rms(vectors) == pytest.approx(np.sqrt(12.5))
    assert rf.percentile_norm(vectors, 50.0) == pytest.approx(2.5)


def test_share_within_ignores_nan() -> None:
    assert rf.share_within(np.array([0.5, 2.0, 20.0, np.nan]), (1.0, 3.0)) == pytest.approx(1.0 / 3.0)


def test_longest_run() -> None:
    assert rf.longest_run(np.array([True, True, False, True, True, True, False])) == 3
    assert rf.longest_run(np.zeros(3, dtype=bool)) == 0


def test_normalised_errors_and_block_nees() -> None:
    covariances = np.tile(np.diag(np.full(12, 4.0)), (2, 1, 1))
    errors = np.vstack((np.full(12, 2.0), np.full(12, np.nan)))
    values = rf.normalised_errors(errors, covariances)
    assert values[0] == pytest.approx(12.0)
    assert np.isnan(values[1])
    run = rf.run_filter(synthetic(5)[0], 1e-6, 1e-6)
    run.covariances = covariances[[0, 0, 0, 0, 0]]
    block = rf.block_nees(np.full((5, 12), 2.0), run, mekf.OMEGA)
    assert block == pytest.approx(np.full(5, 3.0))


def test_noise_score_prefers_the_blocks_at_three() -> None:
    assert rf.noise_score({"omega": 3.0, "velocity": 3.0}) == pytest.approx(0.0)
    assert rf.noise_score({"omega": 6.0, "velocity": 3.0}) == pytest.approx(rf.noise_score({"omega": 1.5, "velocity": 3.0}))


def test_load_truth_takes_a_constant_velocity_from_the_positions(tmp_path: Path) -> None:
    path = tmp_path / "truth.csv"
    rows = ["frame,t_s,b0,b1,b2,b3,wx,wy,wz,rx,ry,rz"]
    for i in range(5):
        t = i / 10.0
        rows.append(f"{i},{t},1,0,0,0,0,0,0,{0.1 * t},{-0.2 * t},{20.0 + 0.3 * t}")
    path.write_text("\n".join(rows))
    assert rf.load_truth(path).velocities == pytest.approx(np.tile([0.1, -0.2, 0.3], (5, 1)))


def test_load_measurements_reads_the_written_format(tmp_path: Path) -> None:
    from pose.calibrate_r import write_measurements

    run = {
        "solved": np.array([False, True]),
        "units": np.array([np.full((6, 6), np.nan), np.eye(6)]),
        "dcm_bc": np.array([np.full((3, 3), np.nan), np.eye(3)]),
        "r_c": np.array([[np.nan] * 3, [0.1, 0.2, 20.0]]),
        "candidates": np.ones((2, 11), dtype=bool),
        "inliers": np.ones((2, 11), dtype=bool),
        "thresholds": np.array([5.0, 5.0]),
    }
    path = tmp_path / "pnp_meas.csv"
    write_measurements(path, np.array([0.0, 0.1]), run, np.array([np.nan, 200.0]))
    loaded = rf.load_measurements(path)
    assert loaded.valid.tolist() == [False, True]
    assert loaded.betas[1] == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert loaded.positions[1] == pytest.approx([0.1, 0.2, 20.0])
    assert np.isnan(loaded.betas[0]).all()
    assert loaded.covariances[1][0, 0] > 0.0


def test_run_waits_for_the_first_valid_frame_and_coasts_through_gaps() -> None:
    measurements, truth = synthetic(40, invalid=(0, 1, 20, 21))
    run = rf.run_filter(measurements, 1e-6, 1e-6)
    assert np.isnan(run.betas[:2]).all()
    assert not np.isnan(run.betas[2:]).any()
    assert not run.measured[20] and not run.measured[21]
    assert np.isnan(run.nis[20])
    # The covariance grows across the gap and falls again at the next measurement.
    assert np.trace(run.covariances[21]) > np.trace(run.covariances[19])
    assert np.trace(run.covariances[22]) < np.trace(run.covariances[21])
    assert not np.isnan(rf.state_errors(run, truth)[2:]).any()


def test_decimated_run_uses_only_every_nth_measurement() -> None:
    measurements, _ = synthetic(50)
    run = rf.run_filter(measurements, 1e-6, 1e-6, every=10)
    assert np.flatnonzero(run.measured).tolist() == [10, 20, 30, 40]


def test_factor_scales_the_measurement_covariance() -> None:
    measurements, _ = synthetic(10)
    plain = rf.run_filter(measurements, 1e-6, 1e-6, factor=1.0)
    inflated = rf.run_filter(measurements, 1e-6, 1e-6, factor=4.0)
    assert inflated.covariances[0, 0, 0] == pytest.approx(4.0 * plain.covariances[0, 0, 0])
    assert inflated.nis[5] < plain.nis[5]


def test_gate_rejections_are_counted_in_the_run() -> None:
    measurements, truth = synthetic(60)
    measurements.positions[30] += 10.0
    run = rf.run_filter(measurements, 1e-6, 1e-6)
    assert run.measured[30] and not run.accepted[30]
    frames = measurements.times >= 1.0
    summary = rf.summarise(run, truth, frames)
    assert summary["rejected"] == 1
    assert summary["measured"] == summary["updates"] + 1


def test_errors_are_truth_minus_estimate() -> None:
    measurements, truth = synthetic(5)
    run = rf.run_filter(measurements, 1e-6, 1e-6)
    errors = rf.state_errors(run, truth)
    assert errors[3, 6:9] == pytest.approx(truth.positions[3] - run.positions[3])
    assert errors[3, 3:6] == pytest.approx(truth.omegas[3] - run.omegas[3])
    moved = mekf.apply_rotation(run.betas[3], errors[3, :3])
    assert mekf.attitude_error(truth.betas[3], moved) == pytest.approx(np.zeros(3), abs=1e-12)


def test_raw_errors_are_nan_on_unsolved_frames() -> None:
    measurements, truth = synthetic(6, invalid=(2,))
    errors = rf.measurement_errors(measurements, truth)
    assert np.isnan(errors[2]).all()
    assert not np.isnan(errors[3]).any()


def test_without_cross_terms_leaves_the_blocks() -> None:
    measurements, _ = synthetic(3)
    measurements.covariances[:, 0, 4] = measurements.covariances[:, 4, 0] = 1e-5
    dropped = rf.without_cross_terms(measurements)
    assert dropped.covariances[1, 0, 4] == 0.0
    assert dropped.covariances[1, 0, 0] == measurements.covariances[1, 0, 0]
    assert measurements.covariances[1, 0, 4] == 1e-5


def test_tune_noise_returns_a_grid_point() -> None:
    measurements, truth = synthetic(40)
    tuned, lowest = rf.tune_noise(measurements, truth, rf.BASELINE, measurements.times >= 1.0)
    assert tuned.q_omega in rf.Q_OMEGA_GRID
    assert tuned.q_v in rf.Q_V_GRID
    assert lowest > 0.0


def test_check_constants_detects_a_stale_value() -> None:
    tuned = {variant.key: variant for variant in rf.VARIANTS}
    rf.check_constants(rf.RHO_10_HZ, rf.RHO_1_HZ, rf.GM_TAU_S, rf.GM_FRACTION, tuned)
    with pytest.raises(ValueError, match="RHO_10_HZ"):
        rf.check_constants(rf.RHO_10_HZ + 0.1, rf.RHO_1_HZ, rf.GM_TAU_S, rf.GM_FRACTION, tuned)
    with pytest.raises(ValueError, match="GM_TAU_S"):
        rf.check_constants(rf.RHO_10_HZ, rf.RHO_1_HZ, 2.0, rf.GM_FRACTION, tuned)
    with pytest.raises(ValueError, match="GM_FRACTION"):
        rf.check_constants(rf.RHO_10_HZ, rf.RHO_1_HZ, rf.GM_TAU_S, 0.8, tuned)
    stale = dict(tuned, baseline=rf.Variant("baseline", "b", None, 1, 1.0, 1.0))
    with pytest.raises(ValueError, match="baseline"):
        rf.check_constants(rf.RHO_10_HZ, rf.RHO_1_HZ, rf.GM_TAU_S, rf.GM_FRACTION, stale)


def test_correlation_time_interpolates_the_fall_to_one_over_e() -> None:
    curve = np.exp(-0.1 * np.arange(1, 40) / 1.5)
    assert rf.correlation_time(curve, 0.1) == pytest.approx(1.5, abs=0.01)
    assert rf.correlation_time(np.array([0.1, 0.05]), 0.1) == pytest.approx(0.1)


def test_acceptance_needs_both_conditions() -> None:
    assert rf.accepted({"nees": 12.0, "attitude_rms": 3.0}, 3.5)
    assert not rf.accepted({"nees": 8.0, "attitude_rms": 3.0}, 3.5)
    assert not rf.accepted({"nees": 16.0, "attitude_rms": 3.0}, 3.5)
    assert not rf.accepted({"nees": 12.0, "attitude_rms": 3.6}, 3.5)


def test_gauss_markov_with_no_correlated_part_matches_the_plain_filter() -> None:
    measurements, _ = synthetic(40)
    plain = rf.run_filter(measurements, 1e-5, 1e-5)
    gm = rf.run_gauss_markov(measurements, 1e-5, 1e-5, 1.3, 0.0)
    assert gm.positions[-1] == pytest.approx(plain.positions[-1])
    assert gm.covariances[-1] == pytest.approx(plain.covariances[-1])
    assert gm.nis[10] == pytest.approx(plain.nis[10])


def test_gauss_markov_run_coasts_through_gaps() -> None:
    measurements, truth = synthetic(40, invalid=(0, 20))
    run = rf.run_gauss_markov(measurements, 1e-5, 1e-5, 1.3, 0.4)
    assert np.isnan(run.betas[0]).all()
    assert not run.measured[20]
    assert run.covariances.shape == (40, 12, 12)
    assert not np.isnan(rf.state_errors(run, truth)[1:]).any()


def test_the_runner_never_points_at_the_final_test() -> None:
    assert rf.TUNING_DIR.name == "sequence_tune"


def test_plots_are_written(tmp_path: Path) -> None:
    measurements, truth = synthetic(80)
    measurements.positions[70] += 10.0
    run = rf.run_filter(measurements, 1e-6, 1e-6)
    errors = rf.state_errors(run, truth)
    rf.plot_errors(run, errors, measurements.times, "Test", tmp_path / "errors.png")
    rf.plot_consistency(run, rf.state_nees(errors, run), measurements.times, "Test", tmp_path / "consistency.png")
    assert (tmp_path / "errors.png").stat().st_size > 1000
    assert (tmp_path / "consistency.png").stat().st_size > 1000


def test_write_report_keeps_the_text_above_the_marker(tmp_path: Path) -> None:
    path = tmp_path / "report.md"
    path.write_text(f"# Title\n\nHand text.\n\n{rf.MARKER}\n\nold table\n", encoding="utf-8")
    rf.write_report(path, ["new table"])
    text = path.read_text(encoding="utf-8")
    assert "Hand text." in text and "new table" in text and "old table" not in text
