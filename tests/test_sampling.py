"""Tests for the per-image pose and sun sampling."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "blender"))

import sampling as s  # noqa: E402
from pose.attitude import beta_to_dcm  # noqa: E402
from pose.camera import (  # noqa: E402
    body_to_camera,
    intrinsics_from_blender,
    project_points,
    projected_radius_px,
)

WIDTH, HEIGHT = 640, 480
K = intrinsics_from_blender(39.0, 36.0, WIDTH, HEIGHT)
RADIUS = 2.993
# A stand-in mesh: the bounding sphere's extreme points.
VERTICES = RADIUS * np.vstack((np.eye(3), -np.eye(3)))


def test_lens_fits_the_bounding_sphere_at_the_closest_range() -> None:
    half = projected_radius_px(K, RADIUS, s.RANGE_M[0]) + s.FRAME_MARGIN_PX
    assert half < HEIGHT / 2


def test_fits_in_frame_respects_the_margin() -> None:
    assert s.fits_in_frame(np.array([[10.0, 10.0], [600.0, 400.0]]), WIDTH, HEIGHT, 2.0)
    assert not s.fits_in_frame(np.array([[1.0, 10.0]]), WIDTH, HEIGHT, 2.0)
    assert not s.fits_in_frame(np.array([[638.0, 10.0]]), WIDTH, HEIGHT, 2.0)


def test_sample_pose_keeps_everything_in_frame_at_the_requested_range() -> None:
    rng = np.random.default_rng(0)
    ranges = []
    for _ in range(300):
        beta, r_c = s.sample_pose(rng, K, WIDTH, HEIGHT, RADIUS, VERTICES)
        ranges.append(np.linalg.norm(r_c))
        pixels = project_points(K, body_to_camera(VERTICES, beta_to_dcm(beta), r_c))
        assert s.fits_in_frame(pixels, WIDTH, HEIGHT, s.FRAME_MARGIN_PX)
    assert min(ranges) >= s.RANGE_M[0]
    assert max(ranges) <= s.RANGE_M[1]


def test_sample_position_gives_sideways_offsets_at_long_range() -> None:
    rng = np.random.default_rng(1)
    dcm = np.eye(3)
    offsets = [
        s.sample_position(rng, K, WIDTH, HEIGHT, 40.0, RADIUS, dcm, VERTICES)[:2] for _ in range(50)
    ]
    assert np.abs(offsets).max() > 3.0


def test_random_in_cone_stays_inside_the_cone() -> None:
    rng = np.random.default_rng(2)
    axis = np.array([0.0, 0.0, 1.0])
    half_angle = np.deg2rad(25.0)
    for _ in range(200):
        direction = s.random_in_cone(rng, axis, half_angle)
        assert np.linalg.norm(direction) == pytest.approx(1.0)
        assert direction @ axis >= np.cos(half_angle) - 1e-12


def test_random_unit_vector_is_unit_and_centred() -> None:
    rng = np.random.default_rng(3)
    vectors = np.array([s.random_unit_vector(rng) for _ in range(5000)])
    assert np.linalg.norm(vectors, axis=1) == pytest.approx(np.ones(5000))
    assert vectors.mean(axis=0) == pytest.approx(np.zeros(3), abs=0.05)


def test_about_ten_percent_of_suns_are_back_lit_and_behind_the_target() -> None:
    rng = np.random.default_rng(4)
    suns = [s.sample_sun(rng) for _ in range(5000)]
    back_lit = [sun for sun in suns if sun.back_lit]
    assert len(back_lit) / len(suns) == pytest.approx(0.1, abs=0.02)
    assert min(sun.direction_c[2] for sun in back_lit) >= np.cos(np.deg2rad(s.BACK_LIT_CONE_DEG)) - 1e-12
    assert min(sun.strength for sun in back_lit) > max(sun.strength for sun in suns if not sun.back_lit)
