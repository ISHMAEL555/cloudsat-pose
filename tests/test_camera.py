"""Tests for the camera maths and the Blender to OpenCV frame conversion."""

import numpy as np
import pytest

from pose.attitude import beta_to_dcm, random_beta
from pose.camera import (
    DCM_C_BLENDER_CAM,
    blender_camera_pose_in_b,
    body_to_camera,
    bounding_box,
    in_frame,
    intrinsics_from_blender,
    position_at_pixel,
    project_points,
    projected_radius_px,
)

K = intrinsics_from_blender(39.0, 36.0, 640, 480)


def test_blender_camera_axes_map_to_opencv_axes() -> None:
    assert np.linalg.det(DCM_C_BLENDER_CAM) == pytest.approx(1.0)
    assert DCM_C_BLENDER_CAM @ [0, 0, -1] == pytest.approx([0, 0, 1])  # boresight
    assert DCM_C_BLENDER_CAM @ [0, 1, 0] == pytest.approx([0, -1, 0])  # up becomes -y (down)
    assert DCM_C_BLENDER_CAM @ [1, 0, 0] == pytest.approx([1, 0, 0])  # right stays right


def test_intrinsics_use_the_opencv_pixel_centre_convention() -> None:
    assert K[0, 0] == pytest.approx(39.0 / 36.0 * 640)
    assert K[1, 1] == K[0, 0]
    assert K[:2, 2] == pytest.approx([319.5, 239.5])


def test_blender_camera_view_gives_the_same_pixels_as_the_opencv_projection() -> None:
    rng = np.random.default_rng(0)
    dcm_bc = beta_to_dcm(random_beta(rng))
    r_c = np.array([0.5, -0.3, 15.0])
    points_b = rng.normal(size=(10, 3))

    position_b, axes_b = blender_camera_pose_in_b(dcm_bc, r_c)
    points_cam = (points_b - position_b) @ axes_b  # Blender camera: -Z forward, +Y up
    focal = K[0, 0]
    u = K[0, 2] + focal * points_cam[:, 0] / -points_cam[:, 2]
    v = K[1, 2] - focal * points_cam[:, 1] / -points_cam[:, 2]

    pixels = project_points(K, body_to_camera(points_b, dcm_bc, r_c))
    assert pixels == pytest.approx(np.column_stack((u, v)))


def test_body_origin_lands_at_r_c() -> None:
    dcm_bc = beta_to_dcm(random_beta(np.random.default_rng(1)))
    r_c = np.array([1.0, 2.0, 20.0])
    assert body_to_camera(np.zeros((1, 3)), dcm_bc, r_c)[0] == pytest.approx(r_c)


def test_body_to_camera_applies_the_transpose_of_dcm_bc() -> None:
    dcm_bc = beta_to_dcm(random_beta(np.random.default_rng(2)))
    point_b = np.array([0.3, -0.4, 0.5])
    assert body_to_camera(point_b[None], dcm_bc, np.zeros(3))[0] == pytest.approx(dcm_bc.T @ point_b)


def test_project_points_on_axis_and_off_axis() -> None:
    assert project_points(K, np.array([[0.0, 0.0, 10.0]]))[0] == pytest.approx([319.5, 239.5])
    # +y_C is down, so it must increase v.
    assert project_points(K, np.array([[0.0, 1.0, 10.0]]))[0, 1] > 239.5
    assert project_points(K, np.array([[1.0, 0.0, 10.0]]))[0, 0] == pytest.approx(319.5 + K[0, 0] / 10)


def test_in_frame_uses_pixel_edges() -> None:
    pixels = np.array([[-0.5, 0.0], [-0.6, 0.0], [639.4, 479.4], [639.5, 0.0], [0.0, 479.5]])
    assert in_frame(pixels, 640, 480).tolist() == [True, False, True, False, False]


def test_bounding_box() -> None:
    pixels = np.array([[1.0, 5.0], [3.0, 2.0]])
    assert bounding_box(pixels) == pytest.approx([1.0, 2.0, 3.0, 5.0])


def test_projected_radius_grows_as_the_range_shrinks() -> None:
    assert projected_radius_px(K, 3.0, 10.0) > projected_radius_px(K, 3.0, 40.0)
    assert projected_radius_px(K, 3.0, 5.0) == pytest.approx(K[0, 0] * 3.0 / 4.0)


def test_position_at_pixel_inverts_the_projection_at_the_right_range() -> None:
    r_c = position_at_pixel(K, 100.0, 400.0, 25.0)
    assert np.linalg.norm(r_c) == pytest.approx(25.0)
    assert project_points(K, r_c[None])[0] == pytest.approx([100.0, 400.0])
