"""Truth dynamics: CW translation and two rigid bodies (docs/gnc_7a_design.md, section 5).

The chaser's rotation follows Euler's equations with the thruster torque; the target is torque
free and uses pose/dynamics.py unchanged.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gnc.cw import cw_step, hill_dcm
from gnc.types import ThrusterCommand, TruthState
from pose.attitude import beta_to_dcm
from pose.dynamics import beta_dot, rk4_attitude_step

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Bodies:
    """What the truth integration needs to know about the two bodies."""

    n: float
    chaser_mass: float
    chaser_inertia: FloatArray
    target_inertia: FloatArray


def euler_omega_dot_torque(omega: FloatArray, inertia: FloatArray, torque: FloatArray) -> FloatArray:
    """Return d(omega)/dt from Euler's equations with an external torque, in body components."""
    return np.linalg.solve(inertia, torque - np.cross(omega, inertia @ omega))


def rk4_attitude_step_torque(
    beta: FloatArray, omega: FloatArray, inertia: FloatArray, torque: FloatArray, dt: float
) -> tuple[FloatArray, FloatArray]:
    """Advance (beta, omega) by one RK4 step with a constant torque and renormalise beta."""

    def rates(b: FloatArray, w: FloatArray) -> tuple[FloatArray, FloatArray]:
        return beta_dot(b, w), euler_omega_dot_torque(w, inertia, torque)

    k1b, k1w = rates(beta, omega)
    k2b, k2w = rates(beta + 0.5 * dt * k1b, omega + 0.5 * dt * k1w)
    k3b, k3w = rates(beta + 0.5 * dt * k2b, omega + 0.5 * dt * k2w)
    k4b, k4w = rates(beta + dt * k3b, omega + dt * k3w)
    next_beta = beta + dt / 6.0 * (k1b + 2.0 * k2b + 2.0 * k3b + k4b)
    next_omega = omega + dt / 6.0 * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)
    return next_beta / np.linalg.norm(next_beta), next_omega


def force_to_hill(force_A: FloatArray, beta_AN: FloatArray, n: float, t: float, mass: float) -> FloatArray:
    """Return the acceleration in H of a force given in A: u_H = [HN] [NA] F_A / m."""
    dcm_an = beta_to_dcm(beta_AN)
    return hill_dcm(n, t) @ dcm_an.T @ force_A / mass


def step(truth: TruthState, command: ThrusterCommand, bodies: Bodies, dt: float) -> TruthState:
    """Advance the truth by dt with the thruster wrench held constant."""
    u_H = force_to_hill(command.achieved.force_A, truth.beta_AN, bodies.n, truth.t, bodies.chaser_mass)
    xi = cw_step(bodies.n, np.concatenate((truth.rho_H, truth.v_H)), u_H, dt)
    beta_an, omega_an = rk4_attitude_step_torque(
        truth.beta_AN, truth.omega_AN, bodies.chaser_inertia, command.achieved.torque_A, dt
    )
    beta_bn, omega_bn = rk4_attitude_step(truth.beta_BN, truth.omega_BN, bodies.target_inertia, dt)
    return TruthState(truth.t + dt, xi[:3], xi[3:], beta_an, omega_an, beta_bn, omega_bn)


def rotational_energy(omega: FloatArray, inertia: FloatArray) -> float:
    """Return the rotational kinetic energy, for conservation checks."""
    return float(0.5 * omega @ inertia @ omega)


def angular_momentum_N(beta_XN: FloatArray, omega: FloatArray, inertia: FloatArray) -> FloatArray:
    """Return the angular momentum in N of a body with attitude beta_XN and rate omega in X."""
    return beta_to_dcm(beta_XN).T @ (inertia @ omega)


def relative_pose(truth: TruthState, dcm_CA: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return ([BC], omega of B relative to C in B) from the truth."""
    dcm_bn = beta_to_dcm(truth.beta_BN)
    dcm_an = beta_to_dcm(truth.beta_AN)
    dcm_bc = dcm_bn @ dcm_an.T @ dcm_CA.T
    omega_cn_in_b = dcm_bc @ dcm_CA @ truth.omega_AN
    return dcm_bc, truth.omega_BN - omega_cn_in_b
