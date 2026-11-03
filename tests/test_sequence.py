"""Tests for the tumble sequence truth and the dataset statistics."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "blender"))

import dataset_stats as stats  # noqa: E402
import sampling  # noqa: E402
import sequence as seq  # noqa: E402
from pose.camera import intrinsics_from_blender  # noqa: E402

K = intrinsics_from_blender(39.0, 36.0, 640, 480)
RADIUS = 2.993
VERTICES = RADIUS * np.vstack((np.eye(3), -np.eye(3)))


def test_approximate_inertia_is_a_valid_inertia_matrix() -> None:
    inertia = seq.approximate_inertia()
    assert inertia == pytest.approx(inertia.T)
    principal = np.sort(np.linalg.eigvalsh(inertia))
    assert principal[0] > 0.0
    assert principal[0] + principal[1] >= principal[2]
    assert 300.0 < principal[0] < principal[2] < 1500.0


def test_approximate_inertia_is_largest_across_the_wings() -> None:
    # The wings lie along y, so they add most to the x and z moments and little to y.
    inertia = seq.approximate_inertia()
    assert inertia[0, 0] > inertia[1, 1]
    assert inertia[2, 2] < inertia[0, 0]


def test_relative_positions_drift_linearly() -> None:
    positions = seq.relative_positions(np.array([0.0, 0.0, 20.0]), np.array([0.1, 0.0, -0.2]), np.array([0.0, 10.0]))
    assert positions == pytest.approx(np.array([[0.0, 0.0, 20.0], [1.0, 0.0, 18.0]]))


def test_trajectory_has_the_requested_length_rate_and_range() -> None:
    trajectory = seq.sample_trajectory(np.random.default_rng(0))
    assert seq.FRAMES == 600
    assert len(trajectory.times) == 600
    assert trajectory.times[1] - trajectory.times[0] == pytest.approx(0.1)
    assert trajectory.times[-1] == pytest.approx(59.9)
    assert np.linalg.norm(trajectory.betas, axis=1) == pytest.approx(np.ones(600))
    ranges = np.linalg.norm(trajectory.positions, axis=1)
    assert ranges.min() > 17.5
    assert ranges.max() < 22.5
    assert np.linalg.norm(trajectory.omegas, axis=1).max() > 0.0


def test_tumble_rate_has_the_set_magnitude_and_avoids_the_principal_axes() -> None:
    rng = np.random.default_rng(5)
    inertia = seq.approximate_inertia()
    _, axes = np.linalg.eigh(inertia)
    for _ in range(300):
        omega = seq.sample_tumble_rate(rng, inertia)
        assert np.linalg.norm(omega) == pytest.approx(seq.TUMBLE_RATE_RAD_S)
        assert np.abs(omega @ axes).max() / seq.TUMBLE_RATE_RAD_S <= seq.MAX_PRINCIPAL_ALIGNMENT + 1e-12


def test_body_rates_change_noticeably_over_the_sequence() -> None:
    trajectory = seq.sample_trajectory(np.random.default_rng(6))
    change = np.linalg.norm(trajectory.omegas[-1] - trajectory.omegas[0])
    assert change > 0.2 * seq.TUMBLE_RATE_RAD_S


def test_trajectory_is_seeded() -> None:
    first = seq.sample_trajectory(np.random.default_rng(1), frames=20)
    second = seq.sample_trajectory(np.random.default_rng(1), frames=20)
    assert first.betas == pytest.approx(second.betas)
    assert first.positions == pytest.approx(second.positions)


def test_trajectory_options_set_the_rate_and_the_range_drift() -> None:
    trajectory = seq.sample_trajectory(np.random.default_rng(7), 50, np.deg2rad(9.0), -0.06)
    assert np.linalg.norm(trajectory.omegas[0]) == pytest.approx(np.deg2rad(9.0))
    assert len(trajectory.times) == 50
    assert trajectory.positions[-1, 2] - trajectory.positions[0, 2] == pytest.approx(-0.06 * trajectory.times[-1])


def test_trajectory_options_leave_the_other_draws_unchanged() -> None:
    plain = seq.sample_trajectory(np.random.default_rng(8), frames=20)
    given = seq.sample_trajectory(np.random.default_rng(8), 20, seq.TUMBLE_RATE_RAD_S, -0.06)
    assert given.betas == pytest.approx(plain.betas)
    assert given.positions[:, :2] == pytest.approx(plain.positions[:, :2])


def test_stays_in_frame_accepts_a_centred_tumble_and_rejects_a_close_one() -> None:
    trajectory = seq.sample_trajectory(np.random.default_rng(2), frames=30)
    assert seq.stays_in_frame(trajectory, K, 640, 480, VERTICES, 2.0)
    trajectory.positions = trajectory.positions * np.array([1.0, 1.0, 0.1])
    assert not seq.stays_in_frame(trajectory, K, 640, 480, VERTICES, 2.0)


def test_fixed_sun_is_normally_lit_and_never_back_lit() -> None:
    rng = np.random.default_rng(3)
    cone = np.cos(np.deg2rad(sampling.BACK_LIT_CONE_DEG))
    for _ in range(300):
        sun = seq.sample_fixed_sun(rng)
        assert not sun.back_lit
        assert sun.direction_c[2] < cone
        assert sampling.SUN_STRENGTH_RANGE[0] <= sun.strength <= sampling.SUN_STRENGTH_RANGE[1]
        assert sampling.AMBIENT_RANGE[0] <= sun.ambient <= sampling.AMBIENT_RANGE[1]


def test_truth_round_trips_through_the_csv(tmp_path: Path) -> None:
    trajectory = seq.sample_trajectory(np.random.default_rng(4), frames=12)
    path = tmp_path / "truth.csv"
    seq.write_truth(trajectory, path)
    assert path.read_text(encoding="utf-8").splitlines()[0].startswith("frame,t_s,b0,b1,b2,b3,wx")
    loaded = seq.read_truth(path)
    assert loaded.betas == pytest.approx(trajectory.betas, abs=1e-9)
    assert loaded.omegas == pytest.approx(trajectory.omegas, abs=1e-9)
    assert loaded.positions == pytest.approx(trajectory.positions, abs=1e-9)


def records() -> list[dict]:
    return [
        {"r_C": [0.0, 0.0, 12.0], "back_lit": True, "visibility": [2, 1]},
        {"r_C": [3.0, 0.0, 4.0 * 5.0], "back_lit": False, "visibility": [2, 2]},
        {"r_C": [0.0, 0.0, 39.0], "back_lit": False, "visibility": [1, 0]},
        {"r_C": [0.0, 0.0, 39.5], "back_lit": False, "visibility": [2, 2]},
    ]


def test_ranges_and_histogram() -> None:
    assert stats.ranges_m(records())[1] == pytest.approx(np.hypot(3.0, 20.0))
    assert stats.range_histogram(records()).tolist() == [1, 0, 1, 0, 0, 2]


def test_back_lit_fraction() -> None:
    assert stats.back_lit_fraction(records()) == pytest.approx(0.25)


def test_split_section_reports_counts_and_mismatches() -> None:
    data = records()
    for index, record in enumerate(data):
        record["image"] = f"{index}.png"
    lines = stats.split_section("train", data, {"0.png", "1.png", "2.png", "extra.png"}, ["a", "b"])
    text = "\n".join(lines)
    assert "## train" in text
    assert "| 4 | 4 | 4 | 1 | 1 |" in text
    assert "Back-lit fraction: 25.00%" in text
    assert "| 35-40 | 2 | 50.0% |" in text
    assert "| 2 | b | 50.0% | 25.0% | 25.0% |" in text


def test_visibility_rates_per_keypoint() -> None:
    visible, occluded, out = stats.visibility_rates(records())
    assert visible == pytest.approx([0.75, 0.5])
    assert occluded == pytest.approx([0.25, 0.25])
    assert out == pytest.approx([0.0, 0.25])
