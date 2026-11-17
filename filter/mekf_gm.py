"""The 12-state filter with 6 more states for the time-correlated PnP error, numpy only.

A measurement is the truth plus a first-order Gauss-Markov error c and white noise v:

    z = (dalpha, dr) + c + v    c' = -c / tau + w

The total stays the calibrated R: c has stationary covariance f R and v has (1 - f) R, both taken
from the current frame's R, so the cross terms stay. The error state is (dx, dc), and the other
conventions are those of filter/mekf.py.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from filter import mekf
from pose.attitude import beta_to_dcm
from pose.dynamics import euler_omega_dot
from pose.pnp_ransac import skew

FloatArray = NDArray[np.float64]

GM_STATE_SIZE = 18
ERROR = slice(12, 18)
BASE = slice(0, 12)


@dataclass
class GmState:
    """The estimate: the 12-state filter's values, the PnP error c, and the 18 x 18 covariance."""

    beta: FloatArray
    omega: FloatArray
    r: FloatArray
    v: FloatArray
    error: FloatArray
    covariance: FloatArray


def measurement_matrix() -> FloatArray:
    """Return H = [H_pose, I]: a measurement sees the pose error and c."""
    return np.hstack((mekf.measurement_matrix(), np.eye(mekf.MEASUREMENT_SIZE)))


def initialise(
    beta: FloatArray,
    r: FloatArray,
    measurement_covariance: FloatArray,
    fraction: float,
    sigma_omega: float = mekf.INITIAL_SIGMA_OMEGA_RAD_S,
    sigma_v: float = mekf.INITIAL_SIGMA_V_M_S,
) -> GmState:
    """Start from a PnP pose. Its error contains c, so the pose and c start correlated by -f R."""
    base = mekf.initialise(beta, r, measurement_covariance, sigma_omega, sigma_v)
    covariance = np.zeros((GM_STATE_SIZE, GM_STATE_SIZE))
    covariance[BASE, BASE] = base.covariance
    correlated = fraction * measurement_covariance
    covariance[ERROR, ERROR] = correlated
    covariance[np.ix_(mekf.POSE_INDEX, np.arange(12, 18))] = -correlated
    covariance[np.ix_(np.arange(12, 18), mekf.POSE_INDEX)] = -correlated
    return GmState(base.beta, base.omega, base.r, base.v, np.zeros(mekf.MEASUREMENT_SIZE), covariance)


def propagate(
    state: GmState,
    dt: float,
    q_omega: float,
    q_v: float,
    tau: float,
    fraction: float,
    measurement_covariance: FloatArray,
    acceleration: FloatArray | None = None,
) -> GmState:
    """Advance by dt; c decays towards zero and is driven to keep the stationary covariance f R.

    acceleration is the known acceleration of r (Phase 7b), as in mekf.propagate.
    """
    decay = np.exp(-dt / tau)
    transition = np.eye(GM_STATE_SIZE)
    transition[BASE, BASE] = mekf.transition_matrix(state.omega, dt)
    transition[ERROR, ERROR] = decay * np.eye(mekf.MEASUREMENT_SIZE)
    noise = np.zeros((GM_STATE_SIZE, GM_STATE_SIZE))
    noise[BASE, BASE] = mekf.process_noise(state.omega, dt, q_omega, q_v)
    noise[ERROR, ERROR] = (1.0 - decay**2) * fraction * measurement_covariance
    covariance = transition @ state.covariance @ transition.T + noise
    a = np.zeros(3) if acceleration is None else np.asarray(acceleration, dtype=float)
    return GmState(
        mekf.apply_rotation(state.beta, state.omega * dt),
        state.omega.copy(),
        state.r + state.v * dt + 0.5 * a * dt**2,
        state.v + a * dt,
        decay * state.error,
        0.5 * (covariance + covariance.T),
    )


def euler_rate_step(omega_bn: FloatArray, inertia: FloatArray, dt: float) -> FloatArray:
    """Advance the target's inertial rate by one RK4 step of the torque-free Euler equations."""
    k1 = euler_omega_dot(omega_bn, inertia)
    k2 = euler_omega_dot(omega_bn + 0.5 * dt * k1, inertia)
    k3 = euler_omega_dot(omega_bn + 0.5 * dt * k2, inertia)
    k4 = euler_omega_dot(omega_bn + dt * k3, inertia)
    return omega_bn + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def euler_jacobian(omega_bn: FloatArray, inertia: FloatArray) -> FloatArray:
    """Return d(omega_dot)/d(omega) of the torque-free Euler equations: I^-1 ([I omega x] - [omega x] I)."""
    return np.linalg.solve(inertia, skew(inertia @ omega_bn) - skew(omega_bn) @ inertia)


def propagate_euler(
    state: GmState,
    dt: float,
    q_omega: float,
    q_v: float,
    tau: float,
    fraction: float,
    measurement_covariance: FloatArray,
    inertia: FloatArray,
    omega_cn_start: FloatArray,
    omega_cn_end: FloatArray,
    acceleration: FloatArray | None = None,
) -> GmState:
    """Advance by dt with Euler's equations for the target's rate (design note 7b, section 2.6).

    The state's omega is B relative to C, in B. With the camera's inertial rate omega_CN (in C,
    known from the chaser), omega_BN = omega_BC + [BC] omega_CN follows the torque-free Euler
    equations with the filter's model inertia; q_omega then covers the inertia error. Translation
    and the Gauss-Markov error are propagated as in `propagate`.
    """
    base = propagate(state, dt, q_omega, q_v, tau, fraction, measurement_covariance, acceleration)
    omega_bn = state.omega + beta_to_dcm(state.beta) @ omega_cn_start
    omega_bn_end = euler_rate_step(omega_bn, inertia, dt)
    guess = mekf.apply_rotation(state.beta, state.omega * dt)
    omega_bc_end = omega_bn_end - beta_to_dcm(guess) @ omega_cn_end
    beta_end = mekf.apply_rotation(state.beta, 0.5 * (state.omega + omega_bc_end) * dt)
    omega_bc_end = omega_bn_end - beta_to_dcm(beta_end) @ omega_cn_end
    # Covariance: replace the rate block of the transition with the Euler-equation flow.
    transition = np.eye(GM_STATE_SIZE)
    transition[BASE, BASE] = mekf.transition_matrix(state.omega, dt)
    jacobian_dt = euler_jacobian(omega_bn, inertia) * dt
    transition[mekf.OMEGA, mekf.OMEGA] = np.eye(3) + jacobian_dt + 0.5 * jacobian_dt @ jacobian_dt
    decay = np.exp(-dt / tau)
    transition[ERROR, ERROR] = decay * np.eye(mekf.MEASUREMENT_SIZE)
    noise = np.zeros((GM_STATE_SIZE, GM_STATE_SIZE))
    noise[BASE, BASE] = mekf.process_noise(state.omega, dt, q_omega, q_v)
    noise[ERROR, ERROR] = (1.0 - decay**2) * fraction * measurement_covariance
    covariance = transition @ state.covariance @ transition.T + noise
    return GmState(beta_end, omega_bc_end, base.r, base.v, base.error, 0.5 * (covariance + covariance.T))


def innovation(state: GmState, beta_measured: FloatArray, r_measured: FloatArray) -> FloatArray:
    """Return the measurement's pose difference from the estimate, less the estimated c."""
    pose = np.r_[mekf.attitude_error(beta_measured, state.beta), r_measured - state.r]
    return pose - state.error


def innovation_covariance(state: GmState, fraction: float, measurement_covariance: FloatArray) -> FloatArray:
    """Return S = H P H^T + (1 - f) R."""
    h = measurement_matrix()
    return h @ state.covariance @ h.T + (1.0 - fraction) * measurement_covariance


def update(state: GmState, y: FloatArray, fraction: float, measurement_covariance: FloatArray) -> GmState:
    """Return the state after a measurement, with the Joseph form of the covariance update."""
    h = measurement_matrix()
    gain = np.linalg.solve(innovation_covariance(state, fraction, measurement_covariance), h @ state.covariance).T
    correction = gain @ y
    factor = np.eye(GM_STATE_SIZE) - gain @ h
    white = (1.0 - fraction) * measurement_covariance
    covariance = factor @ state.covariance @ factor.T + gain @ white @ gain.T
    return GmState(
        mekf.apply_rotation(state.beta, correction[mekf.ALPHA]),
        state.omega + correction[mekf.OMEGA],
        state.r + correction[mekf.POSITION],
        state.v + correction[mekf.VELOCITY],
        state.error + correction[ERROR],
        0.5 * (covariance + covariance.T),
    )


def filter_step(
    state: GmState,
    dt: float,
    q_omega: float,
    q_v: float,
    tau: float,
    fraction: float,
    covariance_now: FloatArray,
    beta_measured: FloatArray | None = None,
    r_measured: FloatArray | None = None,
    gate: float = mekf.GATE_99_6_DOF,
    acceleration: FloatArray | None = None,
    euler: tuple[FloatArray, FloatArray, FloatArray] | None = None,
) -> tuple[GmState, FloatArray, FloatArray, float, bool, bool]:
    """Propagate, then update if a measurement passes the gate.

    Without a measurement, covariance_now is the last frame's R, which keeps c's size. Returns the
    state, the innovation, S, the NIS, and whether there was a measurement and it was accepted.
    euler = (inertia, omega_CN at the start, omega_CN at the end) selects `propagate_euler`
    (Phase 7b variant); None keeps the frozen constant-omega model.
    """
    if euler is None:
        predicted = propagate(state, dt, q_omega, q_v, tau, fraction, covariance_now, acceleration)
    else:
        predicted = propagate_euler(state, dt, q_omega, q_v, tau, fraction, covariance_now, *euler, acceleration)
    if beta_measured is None:
        blank = np.full(mekf.MEASUREMENT_SIZE, np.nan)
        return predicted, blank, np.outer(blank, blank), float("nan"), False, False
    y = innovation(predicted, beta_measured, r_measured)
    covariance = innovation_covariance(predicted, fraction, covariance_now)
    nis = mekf.normalised_innovation(y, covariance)
    if nis > gate:
        return predicted, y, covariance, nis, True, False
    return update(predicted, y, fraction, covariance_now), y, covariance, nis, True, True
