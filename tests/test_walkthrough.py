"""Tests for the pipeline walkthrough figure's maths."""

from pathlib import Path

import numpy as np
import pytest

import walkthrough as wt
from filter import mekf
from pose.attitude import beta_to_dcm, random_beta
from pose.camera import body_to_camera, intrinsics_from_blender, project_points

K = intrinsics_from_blender(39.0, 36.0, 640, 480)


def test_projected_edges_match_their_projected_end_points() -> None:
    edges = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]])
    dcm, r = beta_to_dcm(random_beta(np.random.default_rng(0))), np.array([0.2, -0.1, 20.0])
    projected = wt.project_edges(edges, dcm, r, K)
    assert projected.shape == (2, 2, 2)
    assert projected[1, 1] == pytest.approx(project_points(K, body_to_camera(edges[1, 1:], dcm, r))[0])


def test_crop_is_square_with_a_margin_and_stays_in_the_image() -> None:
    left, right, top, bottom = wt.crop_limits(np.array([300.0, 200.0, 400.0, 260.0]), 640, 480, 0.25)
    assert right - left == pytest.approx(150.0)
    assert bottom - top == pytest.approx(150.0)
    assert 0.5 * (left + right) == pytest.approx(350.0)
    edge = wt.crop_limits(np.array([0.0, 0.0, 100.0, 100.0]), 640, 480, 0.25)
    assert edge[0] == pytest.approx(0.0)
    assert edge[2] == pytest.approx(0.0)


def test_pose_errors_report_degrees_and_metres() -> None:
    beta = random_beta(np.random.default_rng(1))
    moved = mekf.apply_rotation(beta, np.deg2rad(3.0) * np.array([0.0, 0.0, 1.0]))
    angle, distance = wt.pose_errors(beta, np.zeros(3), moved, np.array([0.3, 0.4, 0.0]))
    assert angle == pytest.approx(3.0)
    assert distance == pytest.approx(0.5)


def test_exported_edges_are_in_b_and_the_size_of_the_satellite() -> None:
    path = Path(wt.EDGES_PATH)
    edges = np.load(path)["edges"]
    assert edges.ndim == 3 and edges.shape[1:] == (2, 3)
    assert np.abs(edges).max() < 4.0
    assert np.abs(edges).max() > 2.0
