"""Numpy-only sampling of the per-image scene: pose and sun.

Attitude is never resampled, so it stays uniform whatever the frame-fit check rejects.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pose.attitude import beta_to_dcm, random_beta  # noqa: E402
from pose.camera import (  # noqa: E402
    FloatArray,
    body_to_camera,
    in_frame,
    position_at_pixel,
    project_points,
    projected_radius_px,
)

RANGE_M = (10.0, 40.0)
FRAME_MARGIN_PX = 2.0
MAX_OFFSET_TRIES = 50

BACK_LIT_PROBABILITY = 0.1
BACK_LIT_CONE_DEG = 25.0
SUN_STRENGTH_RANGE = (1.5, 6.0)
BACK_LIT_STRENGTH_RANGE = (8.0, 15.0)
AMBIENT_RANGE = (0.03, 0.2)
BACK_LIT_AMBIENT_RANGE = (0.005, 0.03)


@dataclass
class Sun:
    """Lighting of one image; direction points from the target to the sun, in C."""

    direction_c: FloatArray
    strength: float
    ambient: float
    back_lit: bool


def fits_in_frame(pixels: FloatArray, width: int, height: int, margin: float) -> bool:
    """Return whether all pixels are at least a margin inside the image."""
    low = pixels.min(axis=0)
    high = pixels.max(axis=0)
    return bool(
        in_frame(pixels, width, height).all()
        and low[0] >= margin - 0.5
        and low[1] >= margin - 0.5
        and high[0] <= width - 0.5 - margin
        and high[1] <= height - 0.5 - margin
    )


def sample_position(
    rng: np.random.Generator,
    k: FloatArray,
    width: int,
    height: int,
    range_m: float,
    radius_m: float,
    dcm_bc: FloatArray,
    vertices_b: FloatArray,
) -> FloatArray:
    """Draw r_C at a range with a sideways offset that keeps every vertex in frame.

    The offset is uniform in pixels over the area where the model's bounding sphere fits.
    Off-axis perspective can still push vertices out, so each draw is checked against the
    mesh, and the on-axis position is the fallback.
    """
    half = projected_radius_px(k, radius_m, range_m) + FRAME_MARGIN_PX
    u_span = max(0.0, width / 2.0 - half)
    v_span = max(0.0, height / 2.0 - half)
    for _ in range(MAX_OFFSET_TRIES):
        u = k[0, 2] + rng.uniform(-u_span, u_span)
        v = k[1, 2] + rng.uniform(-v_span, v_span)
        r_c = position_at_pixel(k, u, v, range_m)
        pixels = project_points(k, body_to_camera(vertices_b, dcm_bc, r_c))
        if fits_in_frame(pixels, width, height, FRAME_MARGIN_PX):
            return r_c
    return position_at_pixel(k, k[0, 2], k[1, 2], range_m)


def sample_pose(
    rng: np.random.Generator,
    k: FloatArray,
    width: int,
    height: int,
    radius_m: float,
    vertices_b: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Draw (beta_BC, r_C): a uniform attitude, a uniform range and a sideways offset."""
    beta = random_beta(rng)
    range_m = float(rng.uniform(*RANGE_M))
    r_c = sample_position(rng, k, width, height, range_m, radius_m, beta_to_dcm(beta), vertices_b)
    return beta, r_c


def random_unit_vector(rng: np.random.Generator) -> FloatArray:
    """Draw a direction uniformly on the sphere."""
    vector = rng.normal(size=3)
    return vector / np.linalg.norm(vector)


def random_in_cone(rng: np.random.Generator, axis: FloatArray, half_angle_rad: float) -> FloatArray:
    """Draw a direction uniformly within a cone about a unit axis."""
    cos_theta = rng.uniform(np.cos(half_angle_rad), 1.0)
    sin_theta = np.sqrt(1.0 - cos_theta**2)
    phi = rng.uniform(0.0, 2.0 * np.pi)
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(axis, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    return cos_theta * axis + sin_theta * (np.cos(phi) * e1 + np.sin(phi) * e2)


def sample_sun(rng: np.random.Generator) -> Sun:
    """Draw the lighting; about 10% of cases put a strong sun behind the target."""
    if rng.random() < BACK_LIT_PROBABILITY:
        # The camera looks along +z_C, so a sun near +z_C is behind the target.
        direction = random_in_cone(rng, np.array([0.0, 0.0, 1.0]), np.deg2rad(BACK_LIT_CONE_DEG))
        strength = float(rng.uniform(*BACK_LIT_STRENGTH_RANGE))
        return Sun(direction, strength, float(rng.uniform(*BACK_LIT_AMBIENT_RANGE)), True)
    strength = float(rng.uniform(*SUN_STRENGTH_RANGE))
    return Sun(random_unit_vector(rng), strength, float(rng.uniform(*AMBIENT_RANGE)), False)
