"""Tests for the YOLO pose label conversion."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

import to_yolo as y  # noqa: E402
from overlay_labels import draw_labels  # noqa: E402


def record() -> dict:
    return {
        "image": "000000.png",
        "bbox_uv": [99.5, 49.5, 299.5, 249.5],
        "keypoints_uv": [[99.5, 49.5], [319.5, 239.5], [10.0, 20.0], [30.0, 40.0]] + [[50.0, 60.0]] * 7,
        "visibility": [2, 2, 1, 0] + [2] * 7,
    }


def test_line_has_the_pose_format_field_count() -> None:
    assert len(y.to_yolo_line(record()).split()) == 5 + 3 * y.KEYPOINT_COUNT


def test_half_pixel_is_added_before_normalising() -> None:
    fields = y.to_yolo_line(record()).split()
    # The first keypoint's pixel centre at (99.5, 49.5) is (100, 50) from the image corner.
    assert float(fields[5]) == pytest.approx(100.0 / 640.0, abs=1e-6)
    assert float(fields[6]) == pytest.approx(50.0 / 480.0, abs=1e-6)
    # The principal point (319.5, 239.5) is the exact image centre.
    assert float(fields[8]) == pytest.approx(0.5)
    assert float(fields[9]) == pytest.approx(0.5)


def test_box_is_centre_and_size_normalised() -> None:
    fields = y.to_yolo_line(record()).split()
    assert fields[0] == "0"
    assert float(fields[1]) == pytest.approx(200.0 / 640.0, abs=1e-6)
    assert float(fields[2]) == pytest.approx(150.0 / 480.0, abs=1e-6)
    assert float(fields[3]) == pytest.approx(200.0 / 640.0, abs=1e-6)
    assert float(fields[4]) == pytest.approx(200.0 / 480.0, abs=1e-6)


def test_box_is_clipped_to_the_image() -> None:
    data = record()
    data["bbox_uv"] = [-5.0, -5.0, 700.0, 500.0]
    fields = [float(field) for field in y.to_yolo_line(data).split()[1:5]]
    assert fields == pytest.approx([0.5, 0.5, 1.0, 1.0])


def test_only_visible_keypoints_are_labelled() -> None:
    fields = y.to_yolo_line(record()).split()
    assert fields[7] == "2"
    assert fields[10] == "2"
    # Occluded, then out of frame: both are all zeros, whatever the label's pixels were.
    assert [float(fields[11]), float(fields[12]), fields[13]] == [0.0, 0.0, "0"]
    assert [float(fields[14]), float(fields[15]), fields[16]] == [0.0, 0.0, "0"]


def test_flag_mapping_never_writes_a_one() -> None:
    assert [y.yolo_flag(flag) for flag in (2, 1, 0)] == [2, 0, 0]
    assert set(y.to_yolo_line(record()).split()[7::3]) == {"0", "2"}


def test_occluded_keypoints_are_not_drawn_from_a_yolo_line() -> None:
    data = record()
    image = np.zeros((480, 640, 3), np.uint8)
    # The occluded keypoint sits at (10, 20), which is (21, 41) on the enlarged canvas, clear of
    # the box and the other keypoints. Its label draws there and its YOLO line does not.
    around_it = (slice(26, 56), slice(11, 51))
    assert draw_labels(image, data)[around_it].any()
    assert not draw_labels(image, y.from_yolo_line(y.to_yolo_line(data)))[around_it].any()


def test_line_round_trips_within_the_limit() -> None:
    data = record()
    assert y.round_trip_error_px(data, y.to_yolo_line(data)) <= y.MAX_ROUND_TRIP_ERROR_PX
    decoded = y.from_yolo_line(y.to_yolo_line(data))
    assert decoded["keypoints_uv"][1] == pytest.approx([319.5, 239.5])
    assert decoded["bbox_uv"] == pytest.approx(data["bbox_uv"], abs=y.MAX_ROUND_TRIP_ERROR_PX)


def test_round_trip_error_detects_a_shifted_pixel_and_a_changed_flag() -> None:
    data = record()
    line = y.to_yolo_line(data)
    shifted = record()
    shifted["keypoints_uv"][0] = [100.5, 49.5]
    assert y.round_trip_error_px(shifted, line) == pytest.approx(1.0, abs=1e-3)
    flagged = record()
    flagged["visibility"][0] = 1
    assert y.round_trip_error_px(flagged, line) == float("inf")
    # A pixel moved on an occluded keypoint does not matter: it is not in the line.
    hidden = record()
    hidden["keypoints_uv"][2] = [500.0, 400.0]
    assert y.round_trip_error_px(hidden, line) <= y.MAX_ROUND_TRIP_ERROR_PX


def test_dataset_yaml_matches_the_phase_3_settings() -> None:
    text = y.dataset_yaml("/x")
    assert "path: /x" in text
    assert "kpt_shape: [11, 3]" in text
    assert "0: cloudsat" in text
