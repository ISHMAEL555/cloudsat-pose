"""Desired chaser attitude: camera boresight on the target (docs/gnc_7a_design.md, section 8).

+z_A points along -rho (from the chaser to the target), +x_A as close as possible to a reference
axis of H, by default the orbit normal, so the image does not roll.
"""

import numpy as np
from numpy.typing import NDArray

from gnc.cw import cw_step, hill_dcm
from gnc.types import AttitudeCommand, NavEstimate
from pose.attitude import dcm_to_beta

FloatArray = NDArray[np.float64]


def desired_dcm(rho_H: FloatArray, dcm_HN: FloatArray, roll_reference_H: FloatArray) -> FloatArray:
    """Return [A_d N] with +z_A on the target direction and +x_A near the roll reference."""
    target_N = -dcm_HN.T @ rho_H
    z_axis = target_N / np.linalg.norm(target_N)
    reference_N = dcm_HN.T @ roll_reference_H
    x_axis = reference_N - (reference_N @ z_axis) * z_axis
    if np.linalg.norm(x_axis) < 1e-9:
        raise ValueError("the roll reference is parallel to the target direction")
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    return np.vstack((x_axis, y_axis, z_axis))


def rate_from_dcms(dcm_now: FloatArray, dcm_next: FloatArray, dt: float) -> FloatArray:
    """Return the angular velocity in the body frame that takes dcm_now to dcm_next in dt."""
    relative = dcm_next @ dcm_now.T  # [A_next A_now]
    angle = np.arccos(np.clip(0.5 * (np.trace(relative) - 1.0), -1.0, 1.0))
    if angle < 1e-12:
        return np.zeros(3)
    axis = np.array([relative[1, 2] - relative[2, 1], relative[2, 0] - relative[0, 2], relative[0, 1] - relative[1, 0]])
    axis /= 2.0 * np.sin(angle)
    return axis * angle / dt


def command(nav: NavEstimate, n: float, dt: float, roll_reference_H: FloatArray, away: bool = False) -> AttitudeCommand:
    """Return the desired attitude now and the rate from the predicted target direction at t + dt.

    `away` turns the boresight from the target (an abort on eleven thrusters, 7d note 20).
    """
    sign = -1.0 if away else 1.0
    dcm_now = desired_dcm(sign * nav.rho_H, hill_dcm(n, nav.t), roll_reference_H)
    xi_next = cw_step(n, np.concatenate((nav.rho_H, nav.v_H)), np.zeros(3), dt)
    dcm_next = desired_dcm(sign * xi_next[:3], hill_dcm(n, nav.t + dt), roll_reference_H)
    return AttitudeCommand(nav.t, dcm_to_beta(dcm_now), rate_from_dcms(dcm_now, dcm_next, dt))


def pointing_error_rad(beta_AN: FloatArray, rho_H: FloatArray, dcm_HN: FloatArray, dcm_CA: FloatArray) -> float:
    """Return the angle between the camera boresight and the target direction."""
    from pose.attitude import beta_to_dcm

    boresight_N = beta_to_dcm(beta_AN).T @ dcm_CA.T @ np.array([0.0, 0.0, 1.0])
    target_N = -dcm_HN.T @ rho_H
    cosine = boresight_N @ target_N / np.linalg.norm(target_N)
    return float(np.arccos(np.clip(cosine, -1.0, 1.0)))
