"""Tests for the Phase 1 B frame, projection and keypoint geometry."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "blender"))

import geometry as g  # noqa: E402


def test_dcm_b_blender_is_a_proper_rotation() -> None:
    assert g.DCM_B_BLENDER @ g.DCM_B_BLENDER.T == pytest.approx(np.eye(3))
    assert np.linalg.det(g.DCM_B_BLENDER) == pytest.approx(1.0)


def test_b_axes_point_at_the_defined_model_directions() -> None:
    origin = np.array([0.1, -0.2, 0.3])
    assert g.to_b(origin + [0, 0, -1], origin) == pytest.approx([0, 0, 1])  # boresight
    assert g.to_b(origin + [0, 1, 0], origin) == pytest.approx([0, 1, 0])  # array axis
    assert g.to_b(origin + [-1, 0, 0], origin) == pytest.approx([1, 0, 0])  # boom side
    assert g.to_b(origin, origin) == pytest.approx([0, 0, 0])


def test_to_b_and_from_b_round_trip() -> None:
    points = np.random.default_rng(0).normal(size=(20, 3))
    origin = np.array([0.5, 1.0, -2.0])
    assert g.from_b(g.to_b(points, origin), origin) == pytest.approx(points)


def test_gltf_dcm_matches_the_importer_axis_mapping() -> None:
    gltf = np.array([1.0, 2.0, 3.0])
    assert g.DCM_BLENDER_GLTF @ gltf == pytest.approx([1.0, -3.0, 2.0])


def test_in_box_applies_only_the_given_axes() -> None:
    points = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 9.0, 0.0]])
    assert g.in_box(points, {"x": (-1.0, 1.0)}).tolist() == [True, False, True]
    assert g.in_box(points, {}).all()


def test_box_centre_ignores_interior_points() -> None:
    points = np.array([[-1.0, 0.0, 2.0], [3.0, 2.0, 4.0], [0.0, 0.1, 2.5]])
    assert g.box_centre(points) == pytest.approx([1.0, 1.0, 3.0])


@pytest.mark.parametrize("view", list(g.VIEWS))
def test_camera_basis_is_right_handed_and_orthonormal(view: str) -> None:
    right, up, back = g.camera_basis(view)
    assert np.cross(right, up) == pytest.approx(back)
    assert np.linalg.norm(right) == pytest.approx(1.0)
    assert right @ up == pytest.approx(0.0)


def test_project_centres_the_origin_and_scales_to_pixels() -> None:
    assert g.project([[0, 0, 0]], "+Z", 1000, 10.0)[0] == pytest.approx([500, 500])
    # From +Z, image up is +X_B and image right is up x back = +X x +Z = -Y_B.
    assert g.project([[1, 0, 0]], "+Z", 1000, 10.0)[0] == pytest.approx([500, 400])
    assert g.project([[0, -1, 0]], "+Z", 1000, 10.0)[0] == pytest.approx([600, 500])


def test_pick_vertex_takes_the_extreme_inside_the_limits() -> None:
    points = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [5.0, 5.0, 0.0]])
    assert g.pick_vertex(points, {"x": (-1.0, 2.0)}, (1, 1, 0)) == 1
    assert g.pick_vertex(points, {}, (1, 1, 0)) == 2
    with pytest.raises(ValueError):
        g.pick_vertex(points, {"x": (10.0, 11.0)}, (1, 0, 0))


def test_triangle_area() -> None:
    triangle = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    assert g.triangle_area(triangle) == pytest.approx(3.0)


def test_symmetry_residuals_find_an_exact_rotation() -> None:
    # A set unchanged by 180 degrees about z, with no mirror plane forced by coplanarity.
    half = np.array([[2.0, 0.5, 0.3], [0.7, 1.9, -0.8], [1.2, -1.1, 1.4]])
    rotated = half * np.array([-1.0, -1.0, 1.0])
    rotation, _ = g.symmetry_residuals(np.vstack((half, rotated)))
    assert rotation == pytest.approx(0.0, abs=1e-9)


def test_symmetry_residuals_find_an_exact_reflection() -> None:
    half = np.array([[2.0, 0.5, 0.3], [0.7, 1.9, -0.8], [1.2, 1.1, 1.4]])
    mirrored = half * np.array([1.0, -1.0, 1.0])
    _, reflection = g.symmetry_residuals(np.vstack((half, mirrored)))
    assert reflection == pytest.approx(0.0, abs=1e-9)


def test_symmetry_residuals_are_positive_for_an_asymmetric_set() -> None:
    points = np.random.default_rng(1).normal(size=(7, 3))
    rotation, reflection = g.symmetry_residuals(points)
    assert rotation > 0.01
    assert reflection > 0.01


def test_silhouette_error_uses_pixel_edges() -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:6, 3:8] = True  # columns span [3, 8), rows span [2, 6)
    exact = np.array([[3.0, 2.0], [8.0, 6.0]])
    assert g.silhouette_error(mask, exact) == pytest.approx(0.0)
    assert g.silhouette_error(mask, exact + [[0.0, 0.0], [1.5, 0.0]]) == pytest.approx(1.5)


def test_horn_mouth_centre_is_on_the_plus_x_side_and_nearer_the_dish() -> None:
    document = json.loads((ROOT / "model" / "keypoints_B.json").read_text(encoding="utf-8"))
    horn = next(k for k in document["keypoints"] if k["name"] == "horn_mouth_centre")
    assert horn["id"] == 10
    assert horn["p_B"][0] > 1.0
    assert horn["p_B"][2] > 0.0
    assert horn["source"]["circle_fit_vertices"] == 42


def test_extreme_slab_keeps_points_near_the_top() -> None:
    points = np.array([[0.0, 0.0, 1.0], [5.0, 0.0, 0.9995], [0.0, 0.0, 0.5]])
    assert len(g.extreme_slab(points, (0, 0, 1), 0.001)) == 2


def test_fit_circle_3d_recovers_a_tilted_circle() -> None:
    angles = np.linspace(0.0, 2.0 * np.pi, 30, endpoint=False)
    u = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
    v = np.array([0.0, 1.0, 0.0])
    centre = np.array([1.0, -2.0, 3.0])
    points = centre + 0.5 * (np.outer(np.cos(angles), u) + np.outer(np.sin(angles), v))
    fitted_centre, radius = g.fit_circle_3d(points)
    assert fitted_centre == pytest.approx(centre)
    assert radius == pytest.approx(0.5)


def test_saved_keypoints_fix_the_pose_uniquely() -> None:
    document = json.loads((ROOT / "model" / "keypoints_B.json").read_text(encoding="utf-8"))
    keypoints = document["keypoints"]
    assert [k["id"] for k in keypoints] == list(range(1, 12))
    assert [k["part"] for k in keypoints].count("bus") == 4
    assert [k["part"] for k in keypoints].count("solar_panel") == 4
    assert [k["name"] for k in keypoints][8:] == ["dish_rim", "horn_mouth_centre", "antenna_tip"]
    points = np.array([k["p_B"] for k in keypoints])
    rotation, reflection = g.symmetry_residuals(points)
    assert rotation > 0.5
    assert reflection > 0.5
