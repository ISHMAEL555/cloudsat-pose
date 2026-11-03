"""Tests for the start-up check, the restart logic and the guarded run."""

import numpy as np
import pytest

from filter import guard, mekf
from filter import run_filter as rf
from pose.attitude import random_beta

SETTINGS = guard.GuardSettings()
OMEGA = np.array([0.08, -0.05, 0.11])
VARIANT = rf.Variant("gm", "GM", None, 1, 1e-5, 1e-6, 1.3, 0.4)


def motion(frames: int = 3, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return betas, positions and times of a constant-rate motion at 10 Hz."""
    beta = random_beta(np.random.default_rng(seed))
    betas = np.empty((frames, 4))
    for i in range(frames):
        betas[i] = beta
        beta = mekf.apply_rotation(beta, OMEGA * 0.1)
    times = np.arange(frames) / 10.0
    return betas, np.array([0.5, -0.3, 20.0]) + np.outer(times, [0.02, -0.01, 0.03]), times


def test_a_constant_motion_predicts_its_third_solution() -> None:
    angle, distance = guard.prediction_errors(*motion())
    assert angle == pytest.approx(0.0, abs=1e-9)
    assert distance == pytest.approx(0.0, abs=1e-9)


def test_prediction_handles_unequal_steps() -> None:
    betas, positions, times = motion(4)
    keep = [0, 1, 3]
    angle, distance = guard.prediction_errors(betas[keep], positions[keep], times[keep])
    assert angle == pytest.approx(0.0, abs=1e-9)
    assert distance == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(("angle_deg", "offset_m", "expected"), [(9.0, 0.0, True), (11.0, 0.0, False), (0.0, 0.29, True), (0.0, 0.31, False)])
def test_limits_of_the_agreement_check(angle_deg: float, offset_m: float, expected: bool) -> None:
    betas, positions, times = motion()
    betas[2] = mekf.apply_rotation(betas[2], np.deg2rad(angle_deg) * np.array([0.0, 1.0, 0.0]))
    positions[2] = positions[2] + offset_m * np.array([1.0, 0.0, 0.0])
    assert guard.solutions_agree(betas, positions, times, SETTINGS) is expected


def test_startup_needs_three_frames() -> None:
    betas, positions, times = motion()
    check = guard.StartupCheck(SETTINGS)
    assert not check.add(times[0], betas[0], positions[0])
    assert not check.add(times[1], betas[1], positions[1])
    assert check.add(times[2], betas[2], positions[2])


def test_an_unsolved_frame_breaks_the_run() -> None:
    betas, positions, times = motion(5)
    check = guard.StartupCheck(SETTINGS)
    check.add(times[0], betas[0], positions[0])
    check.add(times[1], betas[1], positions[1])
    assert not check.add(times[2], None, None)
    assert not check.add(times[3], betas[3], positions[3])
    assert not check.add(times[4], betas[4], positions[4])


def test_startup_slides_past_a_bad_solution() -> None:
    betas, positions, times = motion(6)
    betas[1] = mekf.apply_rotation(betas[1], np.array([1.0, 0.0, 0.0]))
    check = guard.StartupCheck(SETTINGS)
    results = [check.add(times[i], betas[i], positions[i]) for i in range(6)]
    assert results == [False, False, False, False, True, True]


def test_a_flip_in_the_middle_frame_passes_but_the_last_frame_is_the_clean_one() -> None:
    # Two 180 degree extrapolations cancel out. The filter starts from the third frame, which is good.
    betas, positions, times = motion()
    betas[1] = mekf.apply_rotation(betas[1], np.array([np.pi, 0.0, 0.0]))
    assert guard.solutions_agree(betas, positions, times, SETTINGS)


def test_rejection_counter_needs_them_in_a_row() -> None:
    counter = guard.RejectionCounter(3)
    assert [counter.record(a) for a in (False, False, True, False, False, False)] == [False, False, False, False, False, True]


def synthetic(frames: int = 200, seed: int = 0) -> tuple[rf.Measurements, rf.Truth]:
    """Return white-noise measurements and their truth."""
    generator = np.random.default_rng(seed)
    betas, positions, times = motion(frames, seed)
    covariance = np.diag([1e-4, 1e-4, 2e-4, 2.5e-3, 2.5e-3, 0.01])
    truth = rf.Truth(betas, np.tile(OMEGA, (frames, 1)), positions, np.tile([0.02, -0.01, 0.03], (frames, 1)))
    measured = rf.Measurements(times, np.ones(frames, dtype=bool), np.empty((frames, 4)), np.empty((frames, 3)), np.tile(covariance, (frames, 1, 1)))
    factor = np.linalg.cholesky(covariance)
    for i in range(frames):
        noise = factor @ generator.standard_normal(6)
        measured.betas[i] = mekf.apply_rotation(betas[i], -noise[:3])
        measured.positions[i] = positions[i] - noise[3:]
    return measured, truth


def test_a_clean_run_starts_at_the_third_frame_and_never_restarts() -> None:
    measurements, truth = synthetic()
    guarded = rf.run_guarded(measurements, VARIANT, SETTINGS)
    assert np.isnan(guarded.run.betas[:2]).all()
    assert not np.isnan(guarded.run.betas[2:]).any()
    assert [event.reason for event in guarded.events] == [rf.FIRST_START]
    assert guarded.events[0].started_frame == 2
    assert not guarded.searching[2:].any()


def test_a_gross_first_frame_is_skipped() -> None:
    measurements, truth = synthetic()
    measurements.betas[0] = mekf.apply_rotation(measurements.betas[0], np.array([np.pi, 0.0, 0.0]))
    guarded = rf.run_guarded(measurements, VARIANT, SETTINGS)
    assert guarded.events[0].started_frame == 3
    assert len(guarded.events) == 1
    errors = rf.state_errors(guarded.run, truth)
    assert np.rad2deg(np.linalg.norm(errors[-1, :3])) < 5.0


def test_a_consistent_wrong_start_is_recovered_by_the_restart() -> None:
    measurements, truth = synthetic()
    for i in range(3):
        measurements.betas[i] = mekf.apply_rotation(measurements.betas[i], np.array([1.0, 0.0, 0.0]))
    guarded = rf.run_guarded(measurements, VARIANT, SETTINGS)
    assert guarded.events[0].started_frame == 2
    assert [event.reason for event in guarded.events] == [rf.FIRST_START, rf.RESTART]
    assert guarded.events[1].searching_from_frame >= 13
    assert guarded.events[1].started_frame == guarded.events[1].searching_from_frame + 2
    errors = rf.state_errors(guarded.run, truth)
    assert np.rad2deg(np.linalg.norm(errors[-1, :3])) < 5.0


def test_the_filter_coasts_while_it_searches_again() -> None:
    measurements, _ = synthetic()
    for i in range(50, 62):
        measurements.positions[i] = measurements.positions[i] + np.random.default_rng(i).normal(0.0, 20.0, 3)
    guarded = rf.run_guarded(measurements, VARIANT, SETTINGS)
    assert len(guarded.events) == 2
    searching = np.flatnonzero(guarded.searching)
    searching = searching[searching > guarded.events[0].started_frame]
    assert searching.size > 0
    assert not guarded.run.measured[searching[:-1]].any()
    assert not np.isnan(guarded.run.betas[searching]).any()
    assert np.trace(guarded.run.covariances[searching[-1]]) > np.trace(guarded.run.covariances[49])


def test_a_short_run_of_errors_does_not_restart() -> None:
    measurements, _ = synthetic()
    for i in range(50, 55):
        measurements.positions[i] = measurements.positions[i] + np.random.default_rng(i).normal(0.0, 20.0, 3)
    guarded = rf.run_guarded(measurements, VARIANT, SETTINGS)
    assert len(guarded.events) == 1
    assert (~guarded.run.accepted[50:55]).all()


def test_a_guarded_run_after_startup_matches_a_filter_started_there() -> None:
    measurements, _ = synthetic(60)
    guarded = rf.run_guarded(measurements, VARIANT, SETTINGS)
    late = rf.Measurements(measurements.times, measurements.valid.copy(), measurements.betas, measurements.positions, measurements.covariances)
    late.valid[:2] = False
    plain = rf.run_variant(late, VARIANT)
    assert guarded.run.positions[-1] == pytest.approx(plain.positions[-1])
    assert guarded.run.covariances[-1] == pytest.approx(plain.covariances[-1])
