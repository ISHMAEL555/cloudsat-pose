"""Tests for the space backgrounds, compositing and sensor effects."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "blender"))

import compositing as c  # noqa: E402


def test_gaussian_blur_keeps_a_constant_image_constant_and_spreads_a_point() -> None:
    constant = np.full((20, 30, 3), 0.4)
    assert c.gaussian_blur(constant, 1.0) == pytest.approx(constant)
    point = np.zeros((21, 21, 1))
    point[10, 10, 0] = 1.0
    blurred = c.gaussian_blur(point, 1.0)
    assert blurred.sum() == pytest.approx(1.0, abs=1e-6)
    assert blurred[10, 10, 0] < 1.0
    assert blurred[10, 11, 0] > 0.0


def test_star_layer_is_bounded_and_repeatable() -> None:
    first = c.star_layer(np.random.default_rng(0), 48, 64, 100, 0.8)
    assert first.min() >= 0.0
    assert first.max() <= 1.0
    assert 0 < np.count_nonzero(first) <= 100
    assert c.star_layer(np.random.default_rng(0), 48, 64, 100, 0.8) == pytest.approx(first)


def test_about_thirty_percent_of_backgrounds_are_pure_black() -> None:
    rng = np.random.default_rng(1)
    backgrounds = [c.space_background(rng, 48, 64) for _ in range(500)]
    black = sum(not background.any() for background in backgrounds)
    assert black / len(backgrounds) == pytest.approx(c.BLACK_PROBABILITY, abs=0.06)
    assert all(b.shape == (48, 64, 3) and b.min() >= 0.0 and b.max() <= 1.0 for b in backgrounds)


def test_star_fields_vary_in_density() -> None:
    rng = np.random.default_rng(2)
    backgrounds = [c.space_background(rng, 240, 320) for _ in range(40)]
    counts = [np.count_nonzero(b[..., 0]) for b in backgrounds if b.any()]
    assert max(counts) > 2 * min(counts)


def test_composite_respects_alpha() -> None:
    rgba = np.zeros((1, 3, 4))
    rgba[0, :, :3] = [0.2, 0.4, 0.6]
    rgba[0, :, 3] = [0.0, 0.5, 1.0]
    background = np.full((1, 3, 3), 1.0)
    result = c.composite(rgba, background)
    assert result[0, 0] == pytest.approx([1.0, 1.0, 1.0])
    assert result[0, 1] == pytest.approx([0.6, 0.7, 0.8])
    assert result[0, 2] == pytest.approx([0.2, 0.4, 0.6])


def test_sensor_effects_are_mild_clipped_and_seeded() -> None:
    image = np.full((60, 80, 3), 0.5)
    first = c.apply_sensor_effects(image, np.random.default_rng(3))
    assert first.std() < 0.02
    assert first.mean() == pytest.approx(0.5, abs=0.01)
    assert first == pytest.approx(c.apply_sensor_effects(image, np.random.default_rng(3)))
    bright = c.apply_sensor_effects(np.ones((10, 10, 3)), np.random.default_rng(4))
    assert bright.max() <= 1.0
