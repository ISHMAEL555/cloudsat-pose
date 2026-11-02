"""Torque-free rigid body dynamics and Euler parameter kinematics (Schaub & Junkins).

Omega is the body's angular velocity relative to an inertial frame, in body components.
"""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def box_inertia(mass: float, size: tuple[float, float, float]) -> FloatArray:
    """Return the inertia matrix of a solid box about its own centre, in kg m^2."""
    x2, y2, z2 = np.square(size)
    return mass / 12.0 * np.diag([y2 + z2, x2 + z2, x2 + y2])


def parallel_axis(inertia: FloatArray, mass: float, offset: FloatArray) -> FloatArray:
    """Return an inertia about a point, given the inertia about the centre of mass at an offset."""
    offset = np.asarray(offset, dtype=float)
    return inertia + mass * (offset @ offset * np.eye(3) - np.outer(offset, offset))


def euler_omega_dot(omega: FloatArray, inertia: FloatArray) -> FloatArray:
    """Return d(omega)/dt from Euler's equations with no external torque."""
    return np.linalg.solve(inertia, -np.cross(omega, inertia @ omega))


def beta_dot(beta: FloatArray, omega: FloatArray) -> FloatArray:
    """Return d(beta)/dt = 1/2 [B(beta)] omega."""
    b0, b1, b2, b3 = beta
    matrix = np.array([[-b1, -b2, -b3], [b0, -b3, b2], [b3, b0, -b1], [-b2, b1, b0]])
    return 0.5 * matrix @ omega


def rk4_attitude_step(
    beta: FloatArray, omega: FloatArray, inertia: FloatArray, dt: float
) -> tuple[FloatArray, FloatArray]:
    """Advance (beta, omega) by one fourth-order Runge-Kutta step and renormalise beta."""

    def rates(b: FloatArray, w: FloatArray) -> tuple[FloatArray, FloatArray]:
        return beta_dot(b, w), euler_omega_dot(w, inertia)

    k1b, k1w = rates(beta, omega)
    k2b, k2w = rates(beta + 0.5 * dt * k1b, omega + 0.5 * dt * k1w)
    k3b, k3w = rates(beta + 0.5 * dt * k2b, omega + 0.5 * dt * k2w)
    k4b, k4w = rates(beta + dt * k3b, omega + dt * k3w)
    next_beta = beta + dt / 6.0 * (k1b + 2.0 * k2b + 2.0 * k3b + k4b)
    next_omega = omega + dt / 6.0 * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)
    return next_beta / np.linalg.norm(next_beta), next_omega


def propagate_attitude(
    beta0: FloatArray,
    omega0: FloatArray,
    inertia: FloatArray,
    frame_dt: float,
    frames: int,
    substeps: int = 10,
) -> tuple[FloatArray, FloatArray]:
    """Return beta and omega at each frame, shapes (frames, 4) and (frames, 3)."""
    betas = np.empty((frames, 4))
    omegas = np.empty((frames, 3))
    beta, omega = np.array(beta0, dtype=float), np.array(omega0, dtype=float)
    for frame in range(frames):
        betas[frame], omegas[frame] = beta, omega
        for _ in range(substeps):
            beta, omega = rk4_attitude_step(beta, omega, inertia, frame_dt / substeps)
    return betas, omegas
