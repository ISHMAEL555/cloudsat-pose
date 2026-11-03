"""Numpy-only truth trajectory for the tumble sequence.

C is treated as inertial: the chaser does not rotate, so Euler's equations hold with omega
taken relative to C, and the sun and stars stay fixed in C for the whole sequence. The B
origin is treated as the centre of mass, since the model has no mass data.
"""

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pose.attitude import beta_to_dcm, random_beta  # noqa: E402
from pose.camera import FloatArray, body_to_camera, project_points  # noqa: E402
from pose.dynamics import box_inertia, parallel_axis, propagate_attitude  # noqa: E402
from sampling import (  # noqa: E402
    AMBIENT_RANGE,
    BACK_LIT_CONE_DEG,
    SUN_STRENGTH_RANGE,
    Sun,
    fits_in_frame,
    random_unit_vector,
)

FRAME_RATE_HZ = 10.0
DURATION_S = 60.0
FRAMES = int(DURATION_S * FRAME_RATE_HZ)
TUMBLE_RATE_RAD_S = np.deg2rad(6.0)
MAX_PRINCIPAL_ALIGNMENT = 0.75
RANGE_M = 20.0
MAX_OFFSET_M = 0.5
MAX_DRIFT_SPEED_M_S = 0.03

# Assumed values: CloudSat's launch mass is about 850 kg, and the sizes come from the mesh.
# (mass kg, size m, centre in B m). The bus box includes the reflector shroud, and the
# wings are treated as flat plates, ignoring their 25 degree tilt.
INERTIA_PARTS = (
    (800.0, (1.6, 1.6, 2.3), (0.0, 0.0, 0.25)),
    (25.0, (2.1, 1.87, 0.03), (0.0, 1.84, -0.6)),
    (25.0, (2.1, 1.87, 0.03), (0.0, -1.84, -0.6)),
)


@dataclass
class Trajectory:
    """Truth per frame: time, beta_BC, omega of B relative to C in B, and r_C."""

    times: FloatArray
    betas: FloatArray
    omegas: FloatArray
    positions: FloatArray


def approximate_inertia() -> FloatArray:
    """Return an approximate [I] of CloudSat about the B origin, in B, in kg m^2."""
    total = np.zeros((3, 3))
    for mass, size, centre in INERTIA_PARTS:
        total += parallel_axis(box_inertia(mass, size), mass, np.array(centre))
    return total


def relative_positions(r0: FloatArray, velocity: FloatArray, times: FloatArray) -> FloatArray:
    """Return r_C at each time for a constant-velocity drift."""
    return r0 + np.outer(times, velocity)


def sample_tumble_rate(
    rng: np.random.Generator, inertia: FloatArray, rate_rad_s: float = TUMBLE_RATE_RAD_S
) -> FloatArray:
    """Draw an initial omega away from every principal axis, so the motion is a real tumble.

    Spin close to a principal axis stays a nearly steady, periodic rotation.
    """
    _, axes = np.linalg.eigh(inertia)
    while True:
        direction = random_unit_vector(rng)
        if np.abs(direction @ axes).max() <= MAX_PRINCIPAL_ALIGNMENT:
            return rate_rad_s * direction


def sample_trajectory(
    rng: np.random.Generator,
    frames: int = FRAMES,
    tumble_rate_rad_s: float = TUMBLE_RATE_RAD_S,
    range_rate_m_s: float | None = None,
) -> Trajectory:
    """Draw a tumble with a random start and a slow drift about the nominal range.

    A given range rate replaces the drawn z drift, and the draws stay in the same order.
    """
    times = np.arange(frames) / FRAME_RATE_HZ
    omega0 = sample_tumble_rate(rng, approximate_inertia(), tumble_rate_rad_s)
    betas, omegas = propagate_attitude(
        random_beta(rng), omega0, approximate_inertia(), 1.0 / FRAME_RATE_HZ, frames
    )
    offset = rng.uniform(-MAX_OFFSET_M, MAX_OFFSET_M, 2)
    r0 = np.array([offset[0], offset[1], RANGE_M])
    velocity = rng.uniform(-MAX_DRIFT_SPEED_M_S, MAX_DRIFT_SPEED_M_S, 3)
    if range_rate_m_s is not None:
        velocity[2] = range_rate_m_s
    return Trajectory(times, betas, omegas, relative_positions(r0, velocity, times))


def stays_in_frame(
    trajectory: Trajectory, k: FloatArray, width: int, height: int, vertices_b: FloatArray, margin: float
) -> bool:
    """Return whether every vertex stays in frame at every frame."""
    for beta, r_c in zip(trajectory.betas, trajectory.positions):
        pixels = project_points(k, body_to_camera(vertices_b, beta_to_dcm(beta), r_c))
        if not fits_in_frame(pixels, width, height, margin):
            return False
    return True


def sample_fixed_sun(rng: np.random.Generator) -> Sun:
    """Draw one normally lit sun for the whole sequence, never inside the back-lit cone."""
    while True:
        direction = random_unit_vector(rng)
        if direction[2] < np.cos(np.deg2rad(BACK_LIT_CONE_DEG)):
            strength = float(rng.uniform(*SUN_STRENGTH_RANGE))
            return Sun(direction, strength, float(rng.uniform(*AMBIENT_RANGE)), False)


def write_truth(trajectory: Trajectory, path: Path) -> None:
    """Write the truth table: frame, t_s, beta_BC, omega in rad/s and r_C in metres."""
    header = ["frame", "t_s", "b0", "b1", "b2", "b3", "wx_rad_s", "wy_rad_s", "wz_rad_s", "rx_m", "ry_m", "rz_m"]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        rows = zip(trajectory.times, trajectory.betas, trajectory.omegas, trajectory.positions)
        for frame, (t, beta, omega, r_c) in enumerate(rows):
            values = [*beta, *omega, *r_c]
            writer.writerow([frame, f"{t:.1f}", *(f"{value:.10f}" for value in values)])


def read_truth(path: Path) -> Trajectory:
    """Read a table written by write_truth."""
    table = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return Trajectory(table[:, 1], table[:, 2:6], table[:, 6:9], table[:, 9:12])
