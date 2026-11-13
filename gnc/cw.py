"""Clohessy-Wiltshire relative motion in the target's Hill frame H, numpy only.

H: x radial outward, y along-track, z = x cross y. The state is xi = (rho_H, v_H):

    x'' - 2 n y' - 3 n^2 x = u_x,    y'' + 2 n x' = u_y,    z'' + n^2 z = u_z
"""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def cw_stm(n: float, dt: float) -> FloatArray:
    """Return the 6 x 6 state transition matrix Phi(dt)."""
    s, c = np.sin(n * dt), np.cos(n * dt)
    return np.array(
        [
            [4.0 - 3.0 * c, 0.0, 0.0, s / n, 2.0 * (1.0 - c) / n, 0.0],
            [6.0 * (s - n * dt), 1.0, 0.0, 2.0 * (c - 1.0) / n, (4.0 * s - 3.0 * n * dt) / n, 0.0],
            [0.0, 0.0, c, 0.0, 0.0, s / n],
            [3.0 * n * s, 0.0, 0.0, c, 2.0 * s, 0.0],
            [6.0 * n * (c - 1.0), 0.0, 0.0, -2.0 * s, 4.0 * c - 3.0, 0.0],
            [0.0, 0.0, -n * s, 0.0, 0.0, c],
        ]
    )


def cw_input_matrix(n: float, dt: float) -> FloatArray:
    """Return the 6 x 3 matrix Gamma(dt) = integral of Phi(s) [0; I] over 0..dt, closed form."""
    theta = n * dt
    s, c = np.sin(theta), np.cos(theta)
    n2 = n * n
    return np.array(
        [
            [(1.0 - c) / n2, 2.0 * (theta - s) / n2, 0.0],
            [2.0 * (s - theta) / n2, (4.0 * (1.0 - c) - 1.5 * theta**2) / n2, 0.0],
            [0.0, 0.0, (1.0 - c) / n2],
            [s / n, 2.0 * (1.0 - c) / n, 0.0],
            [-2.0 * (1.0 - c) / n, (4.0 * s - 3.0 * theta) / n, 0.0],
            [0.0, 0.0, s / n],
        ]
    )


def cw_step(n: float, xi: FloatArray, u_H: FloatArray, dt: float) -> FloatArray:
    """Advance the state by dt with the input held constant (zero-order hold)."""
    return cw_stm(n, dt) @ xi + cw_input_matrix(n, dt) @ u_H


def cw_acceleration(n: float, xi: FloatArray, u_H: FloatArray) -> FloatArray:
    """Return the relative acceleration of the continuous equations, for checks against the STM."""
    x, _, z, vx, vy, vz = xi
    return np.array([2.0 * n * vy + 3.0 * n * n * x, -2.0 * n * vx, -n * n * z]) + u_H


def relative_orbit(n: float, xi0: FloatArray, times: FloatArray) -> FloatArray:
    """Return the free-drift states at each time from xi0, shape (len(times), 6)."""
    return np.stack([cw_stm(n, float(t)) @ xi0 for t in times])


def secular_drift_per_orbit(n: float, xi: FloatArray) -> float:
    """Return the along-track change over one orbit from the secular terms, negative toward -y."""
    period = 2.0 * np.pi / n
    return float(-(6.0 * n * xi[0] + 3.0 * xi[4]) * period)


def hill_dcm(n: float, t: float) -> FloatArray:
    """Return [HN](t): H rotates about z_H at rate n, with [HN](0) = I."""
    s, c = np.sin(n * t), np.cos(n * t)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def hill_rate_H(n: float) -> FloatArray:
    """Return the angular velocity of H relative to N, in H components."""
    return np.array([0.0, 0.0, n])
