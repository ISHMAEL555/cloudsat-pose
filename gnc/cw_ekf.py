"""Nine-state Kalman filter for the relative position and velocity in H (docs/gnc_7b_design.md, 2.3).

State x = (rho_H, v_H, c_r): Clohessy-Wiltshire translation driven by the known thruster
acceleration u_H, plus a first-order Gauss-Markov model of the time-correlated part of the PnP
position error, as filter/mekf_gm.py does for the pose:

    [rho; v]_{k+1} = Phi [rho; v]_k + Gamma u_k + w,   c_{k+1} = exp(-dt / tau) c_k + w_c
    z = rho + c + v_white,   cov(c) = f R_H,   cov(v_white) = (1 - f) R_H

The model is linear; the frame conversion of the measurement happens in gnc/navigation.py.
numpy only, as the frozen filters.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gnc.cw import cw_input_matrix, cw_stm

FloatArray = NDArray[np.float64]

STATE_SIZE = 9
MEASUREMENT_SIZE = 3
RHO = slice(0, 3)
VEL = slice(3, 6)
ERR = slice(6, 9)
CW = slice(0, 6)
# Chi-square(3) at 99%, checked against scipy in the tests.
GATE_99_3_DOF = 11.3449


@dataclass
class CwState:
    """The estimate (rho_H, v_H, c_r) and its 9 x 9 covariance."""

    x: FloatArray
    covariance: FloatArray

    @property
    def rho(self) -> FloatArray:
        """Return the relative position in H."""
        return self.x[RHO]

    @property
    def v(self) -> FloatArray:
        """Return the relative velocity in H."""
        return self.x[VEL]


def measurement_matrix() -> FloatArray:
    """Return H = [I 0 I]: the PnP position sees rho and the correlated error."""
    h = np.zeros((MEASUREMENT_SIZE, STATE_SIZE))
    h[:, RHO] = np.eye(3)
    h[:, ERR] = np.eye(3)
    return h


def transition_matrix(n: float, dt: float, tau: float) -> FloatArray:
    """Return the 9 x 9 transition: the exact CW matrix and the Gauss-Markov decay."""
    f = np.eye(STATE_SIZE)
    f[CW, CW] = cw_stm(n, dt)
    f[ERR, ERR] = np.exp(-dt / tau) * np.eye(3)
    return f


def process_noise(dt: float, q_v: float, tau: float, fraction: float, r_h: FloatArray) -> FloatArray:
    """Return Q: a velocity random walk of density q_v on each axis, and the drive that keeps cov(c) = f R_H.

    The random walk is integrated over the step as straight-line motion (n dt is 1e-4 here, so the
    CW coupling inside one step is negligible), the form filter/mekf.py uses.
    """
    q = np.zeros((STATE_SIZE, STATE_SIZE))
    q[RHO, RHO] = q_v * dt**3 / 3.0 * np.eye(3)
    q[RHO, VEL] = q[VEL, RHO] = q_v * dt**2 / 2.0 * np.eye(3)
    q[VEL, VEL] = q_v * dt * np.eye(3)
    q[ERR, ERR] = (1.0 - np.exp(-2.0 * dt / tau)) * fraction * r_h
    return q


def initialise(rho: FloatArray, v: FloatArray, r_h: FloatArray, fraction: float, sigma_v: float) -> CwState:
    """Start from a PnP position in H and a velocity guess; rho and c start correlated by -f R_H."""
    covariance = np.zeros((STATE_SIZE, STATE_SIZE))
    covariance[RHO, RHO] = r_h
    covariance[VEL, VEL] = sigma_v**2 * np.eye(3)
    covariance[ERR, ERR] = fraction * r_h
    covariance[RHO, ERR] = covariance[ERR, RHO] = -fraction * r_h
    return CwState(np.concatenate((np.asarray(rho, dtype=float), np.asarray(v, dtype=float), np.zeros(3))), covariance)


def propagate(state: CwState, n: float, dt: float, u_h: FloatArray, q_v: float, tau: float, fraction: float, r_h: FloatArray) -> CwState:
    """Advance by dt with the known acceleration u_H held constant over the step."""
    f = transition_matrix(n, dt, tau)
    x = f @ state.x
    x[CW] += cw_input_matrix(n, dt) @ u_h
    covariance = f @ state.covariance @ f.T + process_noise(dt, q_v, tau, fraction, r_h)
    return CwState(x, 0.5 * (covariance + covariance.T))


def innovation(state: CwState, z: FloatArray) -> FloatArray:
    """Return y = z - (rho + c)."""
    return z - measurement_matrix() @ state.x


def innovation_covariance(state: CwState, fraction: float, r_h: FloatArray) -> FloatArray:
    """Return S = H P H^T + (1 - f) R_H."""
    h = measurement_matrix()
    return h @ state.covariance @ h.T + (1.0 - fraction) * r_h


def normalised_innovation(y: FloatArray, s: FloatArray) -> float:
    """Return the NIS, about 3 if the filter is consistent."""
    return float(y @ np.linalg.solve(s, y))


def update(state: CwState, y: FloatArray, fraction: float, r_h: FloatArray) -> CwState:
    """Return the state after a measurement, Joseph form."""
    h = measurement_matrix()
    gain = np.linalg.solve(innovation_covariance(state, fraction, r_h), h @ state.covariance).T
    factor = np.eye(STATE_SIZE) - gain @ h
    white = (1.0 - fraction) * r_h
    covariance = factor @ state.covariance @ factor.T + gain @ white @ gain.T
    return CwState(state.x + gain @ y, 0.5 * (covariance + covariance.T))


@dataclass(frozen=True)
class StepResult:
    """One step: the state, the innovation, its covariance and NIS, and the gate's verdict."""

    state: CwState
    innovation: FloatArray
    innovation_covariance: FloatArray
    nis: float
    measured: bool
    accepted: bool


def filter_step(
    state: CwState,
    n: float,
    dt: float,
    u_h: FloatArray,
    q_v: float,
    tau: float,
    fraction: float,
    r_h: FloatArray,
    z: FloatArray | None = None,
    gate: float = GATE_99_3_DOF,
) -> StepResult:
    """Propagate, then update if a measurement passes the gate. r_h is the current frame's R_H, or the last one."""
    predicted = propagate(state, n, dt, u_h, q_v, tau, fraction, r_h)
    if z is None:
        blank = np.full(MEASUREMENT_SIZE, np.nan)
        return StepResult(predicted, blank, np.outer(blank, blank), float("nan"), False, False)
    y = innovation(predicted, z)
    s = innovation_covariance(predicted, fraction, r_h)
    nis = normalised_innovation(y, s)
    if nis > gate:
        return StepResult(predicted, y, s, nis, True, False)
    return StepResult(update(predicted, y, fraction, r_h), y, s, nis, True, True)
