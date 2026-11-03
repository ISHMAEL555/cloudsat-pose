"""Tests for the keypoint evaluation maths."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

import to_yolo as y  # noqa: E402
from pose import eval_keypoints as e  # noqa: E402


def everything(flags: np.ndarray) -> np.ndarray:
    return np.ones(flags.shape, dtype=bool)


def test_correction_undoes_the_half_pixel_of_the_yolo_labels() -> None:
    record = {
        "bbox_uv": [99.5, 49.5, 299.5, 249.5],
        "keypoints_uv": [[123.25, 77.75]],
        "visibility": [2],
    }
    fields = y.to_yolo_line(record).split()
    # A perfect model predicts the YOLO label, in pixels of the original image.
    predicted = np.array([float(fields[5]) * y.WIDTH, float(fields[6]) * y.HEIGHT])
    assert e.to_opencv_pixels(predicted) == pytest.approx([123.25, 77.75], abs=1e-3)


def test_errors_are_distances_and_nan_when_missed() -> None:
    pred = np.array([[[3.0, 4.0]], [[np.nan, np.nan]]])
    errors = e.keypoint_errors(pred, np.zeros((2, 1, 2)))
    assert errors[0, 0] == pytest.approx(5.0)
    assert np.isnan(errors[1, 0])


def test_summary_measures_only_visible_points_in_detected_images() -> None:
    pred = np.zeros((3, 2, 2))
    pred[0] = [[3.0, 4.0], [100.0, 0.0]]  # 5 px visible, 100 px hidden.
    pred[1] = [[0.0, 1.0], [0.0, 9.0]]  # 1 px and 9 px, both visible.
    pred[2] = np.nan
    conf = np.array([[0.9, 0.7], [0.8, 0.2], [np.nan, np.nan]])
    flags = np.array([[2, 1], [2, 2], [2, 2]])
    row = e.summarise(pred, conf, np.zeros((3, 2, 2)), flags, everything(flags))
    assert row["images"] == 3
    assert row["missed"] == 1
    assert row["visible"] == 5
    assert row["median"] == pytest.approx(5.0)
    assert row["mean"] == pytest.approx(5.0)
    # Two of the five visible points are within 5 px; the missed image's two count as failures.
    assert row["pck"] == pytest.approx(2.0 / 5.0)
    assert row["conf_visible"] == pytest.approx(2.0 / 3.0)
    assert row["conf_hidden"] == pytest.approx(1.0)


def test_pck_threshold_is_inclusive_at_five_pixels() -> None:
    pred = np.array([[[5.0, 0.0]], [[5.01, 0.0]]])
    flags = np.array([[2], [2]])
    row = e.summarise(pred, np.array([[0.9], [0.9]]), np.zeros((2, 1, 2)), flags, everything(flags))
    assert row["pck"] == pytest.approx(0.5)


def test_summary_of_a_subset_ignores_other_images() -> None:
    pred = np.array([[[1.0, 0.0]], [[50.0, 0.0]]])
    flags = np.array([[2], [2]])
    selected = np.array([[True], [False]])
    row = e.summarise(pred, np.array([[0.9], [0.9]]), np.zeros((2, 1, 2)), flags, selected)
    assert row["images"] == 1
    assert row["mean"] == pytest.approx(1.0)


def test_pck_is_zero_when_every_image_is_missed() -> None:
    flags = np.array([[2], [2]])
    pred = np.full((2, 1, 2), np.nan)
    row = e.summarise(pred, np.full((2, 1), np.nan), np.zeros((2, 1, 2)), flags, everything(flags))
    assert row["missed"] == 2
    assert row["pck"] == 0.0
    assert np.isnan(row["median"])


def test_empty_selection_reports_nan_without_failing() -> None:
    flags = np.array([[2]])
    row = e.summarise(np.zeros((1, 1, 2)), np.array([[0.9]]), np.zeros((1, 1, 2)), flags, np.array([[False]]))
    assert row["visible"] == 0
    assert np.isnan([row["median"], row["pck"], row["conf_visible"], row["conf_hidden"]]).all()


def test_signed_bias_keeps_the_sign_and_skips_hidden_and_missed() -> None:
    pred = np.array([[[0.5, -0.25], [40.0, 40.0]], [[np.nan, np.nan], [np.nan, np.nan]]])
    conf = np.array([[0.9, 0.9], [np.nan, np.nan]])
    flags = np.array([[2, 1], [2, 2]])
    assert e.signed_bias(pred, np.zeros((2, 2, 2)), flags, conf) == pytest.approx([0.5, -0.25])


def labels_for_report() -> dict:
    return {
        "true_uv": np.zeros((4, 2, 2)),
        "flags": np.array([[2, 1], [2, 2], [2, 2], [2, 2]]),
        "ranges": np.array([12.0, 12.0, 37.0, 37.0]),
        "back_lit": np.array([True, False, False, False]),
    }


def test_report_has_every_section_and_bins_images_correctly() -> None:
    pred = np.full((4, 2, 2), 1.0)
    conf = np.full((4, 2), 0.9)
    text = "\n".join(e.report_lines(pred, conf, labels_for_report(), ["one", "two"]))
    for heading in ("## Overall", "## Lighting", "## Range", "## Keypoint"):
        assert heading in text
    assert "| Back-lit | 1 |" in text
    assert "| Normal | 3 |" in text
    assert "| 10-15 | 2 |" in text
    assert "| 35-40 | 2 |" in text
    assert "| 20-25 | 0 |" in text
    assert "| 2 two | 4 |" in text


def test_load_labels_reads_the_render_format(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_text(
        '{"image": "a.png", "r_C": [3.0, 0.0, 4.0], "keypoints_uv": [[1.0, 2.0]], "visibility": [1], "back_lit": true}\n',
        encoding="utf-8",
    )
    labels = e.load_labels(path)
    assert labels["images"] == ["a.png"]
    assert labels["ranges"] == pytest.approx([5.0])
    assert labels["flags"].tolist() == [[1]]
    assert labels["back_lit"].tolist() == [True]
    assert labels["true_uv"].shape == (1, 1, 2)
