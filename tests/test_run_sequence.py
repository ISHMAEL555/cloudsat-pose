"""Tests for the final run's freeze check and helpers."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import run_sequence as rs
from filter import guard, run_filter as rf
from pose.attitude import random_beta
from pose.camera import intrinsics_from_blender

K = intrinsics_from_blender(39.0, 36.0, 640, 480)


def test_the_frozen_config_matches_the_code() -> None:
    rs.check_frozen(rs.load_config())


@pytest.mark.parametrize(
    ("section", "name", "value"),
    [("r", "sigma_px_per_diagonal", 0.02), ("filter", "tau_s", 2.0), ("guard", "restart_after_rejections", 10), ("pnp", "threshold_mode", "fixed")],
)
def test_a_changed_setting_stops_the_run(section: str, name: str, value: object) -> None:
    config = deepcopy(rs.load_config())
    config[section][name] = value
    with pytest.raises(ValueError, match=name):
        rs.check_frozen(config)


def test_a_changed_weights_file_stops_the_run(tmp_path: Path) -> None:
    other = tmp_path / "best.pt"
    other.write_bytes(b"other weights")
    with pytest.raises(ValueError, match="frozen hash"):
        rs.check_frozen(rs.load_config(), other)


def test_the_frozen_variant_is_the_chosen_one() -> None:
    assert rs.frozen_variant().key == rf.CHOSEN_KEY


def test_rolling_median_ignores_a_single_spike() -> None:
    values = np.ones(20)
    values[10] = 100.0
    assert rs.rolling_median(values, 5) == pytest.approx(np.ones(20))


def test_spans_finds_each_run() -> None:
    times = np.arange(6) / 10.0
    assert rs.spans(np.array([True, True, False, False, True, False]), times) == [(0.0, 0.1), (0.4, 0.4)]
    assert rs.spans(np.zeros(6, dtype=bool), times) == []


def test_dim_mask_needs_a_lasting_drop() -> None:
    brightness = np.full(100, 100.0)
    brightness[50] = 10.0
    assert not rs.dim_mask(brightness).any()
    brightness[40:60] = 40.0
    mask = rs.dim_mask(brightness)
    assert mask[45:55].all() and not mask[:35].any()


def test_a_saved_run_loads_back_the_same(tmp_path: Path) -> None:
    run = rf.empty_run(4)
    run.betas[2:] = [1.0, 0.0, 0.0, 0.0]
    event = guard.GuardEvent(rf.FIRST_START, 0, 0.0, 2, 0.2)
    path = tmp_path / "run.npz"
    rs.save_run(path, rf.GuardedRun(run, [event], np.array([True, True, False, False])))
    loaded = rs.load_run(path)
    assert loaded.events == [event]
    assert loaded.searching.tolist() == [True, True, False, False]
    assert loaded.run.betas[3] == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert np.isnan(loaded.run.betas[0]).all()


def test_events_are_written(tmp_path: Path) -> None:
    path = tmp_path / "events.csv"
    rs.write_events(path, [guard.GuardEvent(rf.RESTART, 50, 5.0, 52, 5.2)])
    text = path.read_text(encoding="utf-8")
    assert "reason" in text and rf.RESTART in text


def test_body_axes_start_at_the_position_and_point_along_the_body() -> None:
    r = np.array([0.0, 0.0, 20.0])
    beta = np.array([1.0, 0.0, 0.0, 0.0])
    points_b = np.array([[0.0, 0.0, 0.0]])
    keypoints, ends, origin = rs.overlay_points(beta, r, points_b, K)
    assert origin == pytest.approx(K[:2, 2])
    assert keypoints[0] == pytest.approx(origin)
    assert ends["x"][0] > origin[0]
    assert ends["y"][1] > origin[1]
    assert ends["z"] == pytest.approx(origin)


def test_draw_frame_scales_and_marks_the_image() -> None:
    image = Image.fromarray(np.zeros((480, 640, 3), dtype=np.uint8))
    beta = random_beta(np.random.default_rng(0))
    keypoints, ends, origin = rs.overlay_points(beta, np.array([0.0, 0.0, 20.0]), np.array([[1.0, 0.0, 0.0]]), K)
    frame = rs.draw_frame(image, keypoints, np.array([True]), ends, origin, "caption")
    assert frame.size == (rs.GIF_WIDTH, 360)
    assert np.asarray(frame).max() > 0


def test_results_table_says_when_nees_leaves_the_band() -> None:
    config = rs.load_config()
    summary = {
        "attitude_rms": 3.0, "position_rms": 0.1, "omega_rms": 1.0, "velocity_rms": 0.01, "nees": 20.0, "nees_median": 18.0, "nees_within": 0.8,
        "blocks": {"attitude": 5.0, "omega": 3.0, "position": 3.0, "velocity": 3.0}, "nis": 1.0, "nis_within": 0.5, "nis_lag_one": 0.2, "white_lag_one": 0.5,
        "white_bound": 0.1, "rejected": 1, "measured": 100,
    }
    text = "\n".join(rs.results_table(summary, {"attitude_rms": 3.0, "position_rms": 0.2}, config, 0))
    assert "outside the band" in text
    summary["nees"] = 12.0
    assert "inside the band" in "\n".join(rs.results_table(summary, {"attitude_rms": 3.0, "position_rms": 0.2}, config, 0))


def test_timing_table_replaces_only_its_section() -> None:
    import timing

    text = f"above\n{timing.START_MARKER}\nold\n{timing.END_MARKER}\nbelow"
    result = timing.replace_between(text, ["new"])
    assert "above" in result and "below" in result and "new" in result and "old" not in result


def test_timing_rows_report_the_median_and_the_rate() -> None:
    import timing

    durations = np.array([1.0, 2.0, 3.0])
    assert timing.row("Stage", durations).startswith("| Stage | 2.00 |")
    assert "| 5.00 | 200 frames/s |" in timing.total_row("All", [durations, 1.5 * durations])
