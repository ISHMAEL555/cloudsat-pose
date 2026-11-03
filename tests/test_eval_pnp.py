"""Tests for the PnP evaluation statistics."""

from pathlib import Path

import numpy as np
import pytest

from pose import eval_pnp as e
from pose.attitude import beta_to_dcm
from pose.pnp_ransac import rotation_matrix


def run_with(solved: list[bool], e_q: list[float], e_t: list[float]) -> dict:
    count = len(solved)
    candidates = np.ones((count, 2), dtype=bool)
    return {
        "solved": np.array(solved),
        "e_q": np.array(e_q, dtype=float),
        "e_t": np.array(e_t, dtype=float),
        "candidates": candidates,
        "inliers": np.array([[True, s] for s in solved]) & np.array(solved)[:, None],
        "thresholds": np.full(count, 5.0),
        "reasons": ["ok" if s else "no_consensus" for s in solved],
    }


def test_rotation_error_is_the_principal_angle() -> None:
    dcm = beta_to_dcm(np.array([0.5, 0.5, 0.5, 0.5]))
    tilted = rotation_matrix(np.array([0.0, 0.0, np.deg2rad(30.0)])) @ dcm
    assert e.rotation_error_deg(tilted, dcm) == pytest.approx(30.0)
    assert e.rotation_error_deg(dcm, dcm) == pytest.approx(0.0)


def test_rotation_error_is_accurate_for_tiny_angles() -> None:
    tilted = rotation_matrix(np.array([np.deg2rad(1e-5), 0.0, 0.0]))
    assert e.rotation_error_deg(tilted, np.eye(3)) == pytest.approx(1e-5, rel=1e-2)


def test_gross_mask_flags_attitude_or_translation_in_solved_images() -> None:
    run = run_with([True, True, True, False], [1.0, 11.0, 1.0, np.nan], [0.01, 0.01, 0.06, np.nan])
    assert e.gross_mask(run).tolist() == [False, True, True, False]


def test_frame_row_counts_failures_over_all_selected_images() -> None:
    run = run_with([True, True, False, True], [1.0, 3.0, np.nan, 50.0], [0.01, 0.03, np.nan, 0.01])
    row = e.frame_row(run, np.array([True, True, True, False]))
    assert row["images"] == 3
    assert row["failed"] == pytest.approx(1.0 / 3.0)
    assert row["gross"] == 0.0
    assert row["e_q_median"] == pytest.approx(2.0)
    assert row["e_t_median"] == pytest.approx(0.02)
    assert row["inlier_ratio"] == pytest.approx(1.0)


def test_frame_row_of_nothing_is_nan_without_failing() -> None:
    row = e.frame_row(run_with([False], [np.nan], [np.nan]), np.array([True]))
    assert row["failed"] == 1.0
    assert np.isnan(row["e_q_median"])
    assert np.isnan(row["inlier_ratio"])


def test_box_diagonals_are_zero_for_missed_images() -> None:
    boxes = np.array([[0.0, 0.0, 3.0, 4.0], [np.nan] * 4])
    assert e.box_diagonals(boxes).tolist() == [5.0, 0.0]


def test_hidden_row_separates_correct_from_wrong_points() -> None:
    # Keypoint 1 is hidden and confident in both images: 2 px off and kept, then 20 px off and rejected.
    # Keypoint 0 is visible and kept. A third image is unsolved, so its hidden point has no verdict.
    true_uv = np.zeros((3, 2, 2))
    pred_uv = np.zeros((3, 2, 2))
    pred_uv[0, 1] = [2.0, 0.0]
    pred_uv[1, 1] = [20.0, 0.0]
    pred_uv[2, 1] = [8.0, 0.0]
    flags = np.array([[2, 1], [2, 1], [2, 1]])
    conf = np.full((3, 2), 0.9)
    run = run_with([True, True, False], [1.0, 3.0, np.nan], [0.01, 0.01, np.nan])
    run["inliers"] = np.array([[True, True], [True, False], [False, False]])
    row = e.hidden_row(run, pred_uv, true_uv, flags, conf)
    assert row["count"] == 3
    assert row["in_solved"] == 2
    assert row["distance_median"] == pytest.approx(8.0)
    assert row["within_threshold"] == pytest.approx(1.0 / 3.0)
    assert row["rejected"] == pytest.approx(0.5)
    assert row["wrong"] == 1
    assert row["wrong_rejected"] == 1.0
    assert row["visible_rejected"] == 0.0
    assert row["e_q_with"] == pytest.approx(1.0)
    assert row["e_q_without"] == pytest.approx(3.0)


def test_hidden_points_below_the_confidence_gate_are_ignored() -> None:
    pred_uv = np.zeros((1, 2, 2))
    run = run_with([True], [1.0], [0.01])
    row = e.hidden_row(run, pred_uv, np.zeros((1, 2, 2)), np.array([[2, 1]]), np.array([[0.9, 0.4]]))
    assert row["count"] == 0
    assert np.isnan(row["rejected"])


def test_gained_row_compares_only_the_right_images() -> None:
    base = run_with([True, False, True], [1.0, np.nan, 2.0], [0.01, np.nan, 0.02])
    other = run_with([True, True, False], [3.0, 40.0, np.nan], [0.03, 0.01, np.nan])
    row = e.gained_row(base, other)
    assert row["gained"] == 1
    assert row["lost"] == 1
    assert row["gained_e_q_median"] == pytest.approx(40.0)
    assert row["gained_gross"] == 1
    assert row["both_e_q_base"] == pytest.approx(1.0)
    assert row["both_e_q_other"] == pytest.approx(3.0)


def test_consistency_row_counts_images_inside_the_gate() -> None:
    run = run_with([True, True, False], [1.0, 3.0, np.nan], [0.01, 0.01, np.nan])
    run["nees"] = np.array([6.0, 100.0, np.nan])
    run["sigma_q"] = np.array([1.0, 2.0, np.nan])
    row = e.consistency_row(run, np.ones(3, dtype=bool))
    assert row["images"] == 2
    assert row["nees_mean"] == pytest.approx(53.0)
    assert row["within_gate"] == pytest.approx(0.5)
    assert row["sigma_q_median"] == pytest.approx(1.5)


def test_inlier_count_row_selects_exact_counts() -> None:
    run = run_with([True, True], [1.0, 20.0], [0.01, 0.01])
    run["inliers"] = np.array([[True, True], [True, False]])
    row = e.inlier_count_row(run, 1)
    assert row["images"] == 1
    assert row["e_q_median"] == pytest.approx(20.0)
    assert row["gross"] == 1


def test_gross_causes_split_attitude_and_translation() -> None:
    run = run_with([True, True, True, True], [20.0, 1.0, 20.0, 1.0], [0.01, 0.09, 0.09, 0.01])
    assert e.gross_causes(run, np.ones(4, dtype=bool)) == {"attitude": 1, "translation": 1, "both": 1}


def test_report_keeps_the_text_above_the_marker(tmp_path: Path) -> None:
    path = tmp_path / "report.md"
    path.write_text(f"# Title\n\nDecision.\n\n{e.MARKER}\n\nold tables\n", encoding="utf-8")
    e.write_report(path, [e.MARKER, "", "new tables", ""])
    text = path.read_text(encoding="utf-8")
    assert "Decision." in text
    assert "new tables" in text
    assert "old tables" not in text
    assert text.count(e.MARKER) == 1
