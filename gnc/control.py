"""Attitude control and the translational force (docs/gnc_7a_design.md, sections 7.2 and 8).

    tau = -K (2 sign(b_e0) eps_e) - P delta_omega + omega x (I omega),   K = I wn^2, P = 2 zeta wn I

2 eps_e is the rotation vector to first order, so K acts on the angle and the closed loop has the
configured natural frequency and damping on each axis.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from filter.mekf import compose
from gnc.cw import hill_dcm
from gnc.types import AttitudeCommand, GuidanceCommand, NavEstimate, Wrench
from pose.attitude import beta_to_dcm

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class AttitudeGains:
    """Proportional and derivative gains, and the inertia for the feedforward."""

    inertia: FloatArray
    k_matrix: FloatArray
    p_matrix: FloatArray


def gains(inertia: FloatArray, omega_n: float, zeta: float) -> AttitudeGains:
    """Return the gains for a closed-loop natural frequency and damping ratio on every axis."""
    return AttitudeGains(inertia, inertia * omega_n**2, 2.0 * zeta * omega_n * inertia)


def attitude_error(beta_AN: FloatArray, beta_AdN: FloatArray) -> FloatArray:
    """Return beta_e = beta_AN (x) beta_NA_d, the rotation from the desired frame to the body."""
    beta_NAd = beta_AdN * np.array([1.0, -1.0, -1.0, -1.0])
    return compose(beta_AN, beta_NAd)


def attitude_torque(nav: NavEstimate, command: AttitudeCommand, gains_: AttitudeGains) -> FloatArray:
    """Return the control torque in A."""
    beta_e = attitude_error(nav.beta_AN, command.beta_AdN)
    dcm_a_ad = beta_to_dcm(beta_e)
    delta_omega = nav.omega_AN - dcm_a_ad @ command.omega_d_Ad
    sign = 1.0 if beta_e[0] >= 0.0 else -1.0
    gyroscopic = np.cross(nav.omega_AN, gains_.inertia @ nav.omega_AN)
    return -gains_.k_matrix @ (2.0 * sign * beta_e[1:]) - gains_.p_matrix @ delta_omega + gyroscopic


def translational_force(nav: NavEstimate, guidance: GuidanceCommand, n: float, mass: float) -> FloatArray:
    """Return F_A = m [AN] [NH] u_H for the guidance acceleration."""
    return mass * beta_to_dcm(nav.beta_AN) @ hill_dcm(n, nav.t).T @ guidance.u_H


def wrench(nav: NavEstimate, guidance: GuidanceCommand | None, command: AttitudeCommand, gains_: AttitudeGains, n: float, mass: float) -> Wrench:
    """Return the commanded wrench: the guidance force, if any, and the attitude torque."""
    force = translational_force(nav, guidance, n, mass) if guidance is not None else np.zeros(3)
    return Wrench(nav.t, force, attitude_torque(nav, command, gains_))
