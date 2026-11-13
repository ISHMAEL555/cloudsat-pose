"""One 12-state multiplicative filter for CloudSat's relative pose, numpy only (Schaub & Junkins).

The error state is dx = (dalpha, domega, dr, dv). The global attitude beta_BC is kept separately,
and dalpha is the rotation from the estimate B^ to the truth B, in B^ components:

    [BC] = exp(-tilde(dalpha)) [B^C], about [I - tilde(dalpha)] [B^C]

This is the same error as the PnP dtheta in pose/pnp_ransac.py: same frame, same side, same sign.
So the PnP R applies to (dalpha, dr) as it stands, cross terms included, and H has identity blocks.
tests/test_mekf.py checks this against the PnP solver.

The motion model holds omega (of B relative to C, in B) and v (of B relative to C, in C) constant:

    dalpha' = -tilde(omega^) dalpha + domega    domega' = w_omega
    dr' = dv                                    dv' = w_v

with random walks of spectral densities q_omega and q_v on each axis. The true omega follows Euler's
equations, which the filter does not know, so q_omega also has to cover that model error.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pose.attitude import canonical_beta
from pose.pnp_ransac import rotation_matrix, skew

FloatArray = NDArray[np.float64]

STATE_SIZE = 12
MEASUREMENT_SIZE = 6
ALPHA = slice(0, 3)
OMEGA = slice(3, 6)
POSITION = slice(6, 9)
VELOCITY = slice(9, 12)
POSE_INDEX = np.r_[0, 1, 2, 6, 7, 8]
# Chi-square(6) at 99%, checked against scipy in the tests.
GATE_99_6_DOF = 16.8119
# Far above the rates in this project, so the first measurements decide omega and v.
INITIAL_SIGMA_OMEGA_RAD_S = np.deg2rad(20.0)
INITIAL_SIGMA_V_M_S = 1.0
SMALL_ANGLE_RAD = 1e-8
Q_INTEGRATION_INTERVALS = 8


@dataclass
class FilterState:
    """The estimate: global attitude, rates, position and velocity, and the 12 x 12 covariance."""

    beta: FloatArray
    omega: FloatArray
    r: FloatArray
    v: FloatArray
    covariance: FloatArray


@dataclass
class StepResult:
    """One filter step: the new state, the innovation, its S and its NIS (NaN without a measurement)."""

    state: FilterState
    innovation: FloatArray
    innovation_covariance: FloatArray
    nis: float
    measured: bool
    accepted: bool


def measurement_matrix() -> FloatArray:
    """Return H, which picks (dalpha, dr) out of the error state."""
    matrix = np.zeros((MEASUREMENT_SIZE, STATE_SIZE))
    matrix[np.arange(MEASUREMENT_SIZE), POSE_INDEX] = 1.0
    return matrix


def compose(beta_ab: FloatArray, beta_bc: FloatArray) -> FloatArray:
    """Return beta_AC, whose DCM is [AC] = [AB] [BC]."""
    a0, a1, a2, a3 = beta_ab
    b0, b1, b2, b3 = beta_bc
    return np.array(
        [
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a1 * b0 + a0 * b1 + a3 * b2 - a2 * b3,
            a2 * b0 - a3 * b1 + a0 * b2 + a1 * b3,
            a3 * b0 + a2 * b1 - a1 * b2 + a0 * b3,
        ]
    )


def conjugate(beta: FloatArray) -> FloatArray:
    """Return the Euler parameters of the inverse rotation."""
    return np.r_[beta[0], -beta[1:]]


def rotation_to_beta(theta: FloatArray) -> FloatArray:
    """Return the Euler parameters whose DCM is exp(-tilde(theta))."""
    angle = np.linalg.norm(theta)
    if angle < SMALL_ANGLE_RAD:
        return np.r_[1.0, 0.5 * theta] / np.sqrt(1.0 + 0.25 * angle**2)
    return np.r_[np.cos(0.5 * angle), np.sin(0.5 * angle) / angle * theta]


def beta_to_rotation(beta: FloatArray) -> FloatArray:
    """Return the shortest theta with exp(-tilde(theta)) equal to the DCM of beta."""
    beta = canonical_beta(beta)
    size = np.linalg.norm(beta[1:])
    if size < SMALL_ANGLE_RAD:
        return 2.0 * beta[1:]
    return 2.0 * np.arctan2(size, beta[0]) / size * beta[1:]


def attitude_error(beta_target: FloatArray, beta_estimate: FloatArray) -> FloatArray:
    """Return the dalpha that takes the estimate onto the target."""
    return beta_to_rotation(compose(beta_target, conjugate(beta_estimate)))


def apply_rotation(beta: FloatArray, theta: FloatArray) -> FloatArray:
    """Return beta after the rotation theta in its own B frame, renormalised."""
    next_beta = compose(rotation_to_beta(theta), beta)
    return next_beta / np.linalg.norm(next_beta)


def rate_integral(omega: FloatArray, dt: float) -> FloatArray:
    """Return the integral of exp(-tilde(omega) s) for s from 0 to dt, which maps domega to dalpha."""
    rate = np.linalg.norm(omega)
    tilde = skew(omega)
    if rate * dt < 1e-4:
        return dt * np.eye(3) - dt**2 / 2.0 * tilde + dt**3 / 6.0 * tilde @ tilde
    angle = rate * dt
    return dt * np.eye(3) - (1.0 - np.cos(angle)) / rate**2 * tilde + (dt - np.sin(angle) / rate) / rate**2 * tilde @ tilde


def transition_matrix(omega: FloatArray, dt: float) -> FloatArray:
    """Return the exact error-state transition over dt, for a constant omega estimate."""
    matrix = np.eye(STATE_SIZE)
    matrix[ALPHA, ALPHA] = rotation_matrix(-omega * dt)
    matrix[ALPHA, OMEGA] = rate_integral(omega, dt)
    matrix[POSITION, VELOCITY] = dt * np.eye(3)
    return matrix


def process_noise(omega: FloatArray, dt: float, q_omega: float, q_v: float) -> FloatArray:
    """Return the discrete Q for random walks on omega and v, integrating the rate coupling."""
    nodes = np.linspace(0.0, dt, Q_INTEGRATION_INTERVALS + 1)
    weights = np.ones(nodes.size)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0
    weights *= dt / Q_INTEGRATION_INTERVALS / 3.0  # Simpson's rule.
    integrals = [rate_integral(omega, s) for s in nodes]
    noise = np.zeros((STATE_SIZE, STATE_SIZE))
    noise[ALPHA, ALPHA] = q_omega * sum(w * g @ g.T for w, g in zip(weights, integrals))
    noise[ALPHA, OMEGA] = q_omega * sum(w * g for w, g in zip(weights, integrals))
    noise[OMEGA, ALPHA] = noise[ALPHA, OMEGA].T
    noise[OMEGA, OMEGA] = q_omega * dt * np.eye(3)
    noise[POSITION, POSITION] = q_v * dt**3 / 3.0 * np.eye(3)
    noise[POSITION, VELOCITY] = q_v * dt**2 / 2.0 * np.eye(3)
    noise[VELOCITY, POSITION] = noise[POSITION, VELOCITY]
    noise[VELOCITY, VELOCITY] = q_v * dt * np.eye(3)
    return noise


def initialise(
    beta: FloatArray,
    r: FloatArray,
    measurement_covariance: FloatArray,
    sigma_omega: float = INITIAL_SIGMA_OMEGA_RAD_S,
    sigma_v: float = INITIAL_SIGMA_V_M_S,
) -> FilterState:
    """Start from a PnP pose: P0 takes R on (dalpha, dr), cross terms included, and large rate terms."""
    covariance = np.zeros((STATE_SIZE, STATE_SIZE))
    covariance[np.ix_(POSE_INDEX, POSE_INDEX)] = measurement_covariance
    covariance[OMEGA, OMEGA] = sigma_omega**2 * np.eye(3)
    covariance[VELOCITY, VELOCITY] = sigma_v**2 * np.eye(3)
    return FilterState(np.array(beta, dtype=float), np.zeros(3), np.array(r, dtype=float), np.zeros(3), covariance)


def propagate(state: FilterState, dt: float, q_omega: float, q_v: float, acceleration: FloatArray | None = None) -> FilterState:
    """Advance the estimate and the covariance by dt with constant omega and v.

    acceleration is a known acceleration of r (the chaser's thruster acceleration seen in C, Phase
    7b), held constant over the step; it enters the state only, so the covariance is unchanged.
    """
    transition = transition_matrix(state.omega, dt)
    covariance = transition @ state.covariance @ transition.T + process_noise(state.omega, dt, q_omega, q_v)
    a = np.zeros(3) if acceleration is None else np.asarray(acceleration, dtype=float)
    return FilterState(
        apply_rotation(state.beta, state.omega * dt),
        state.omega.copy(),
        state.r + state.v * dt + 0.5 * a * dt**2,
        state.v + a * dt,
        0.5 * (covariance + covariance.T),
    )


def innovation(state: FilterState, beta_measured: FloatArray, r_measured: FloatArray) -> FloatArray:
    """Return y = (attitude error of the measurement from the estimate, r measured - r estimated)."""
    return np.r_[attitude_error(beta_measured, state.beta), r_measured - state.r]


def innovation_covariance(state: FilterState, measurement_covariance: FloatArray) -> FloatArray:
    """Return S = H P H^T + R."""
    return state.covariance[np.ix_(POSE_INDEX, POSE_INDEX)] + measurement_covariance


def normalised_innovation(y: FloatArray, covariance: FloatArray) -> float:
    """Return the NIS, y^T S^-1 y, about 6 if the filter is consistent."""
    return float(y @ np.linalg.solve(covariance, y))


def update(state: FilterState, y: FloatArray, measurement_covariance: FloatArray) -> FilterState:
    """Return the state after a measurement, with the Joseph form of the covariance update."""
    h = measurement_matrix()
    gain = np.linalg.solve(innovation_covariance(state, measurement_covariance), h @ state.covariance).T
    correction = gain @ y
    factor = np.eye(STATE_SIZE) - gain @ h
    covariance = factor @ state.covariance @ factor.T + gain @ measurement_covariance @ gain.T
    return FilterState(
        apply_rotation(state.beta, correction[ALPHA]),
        state.omega + correction[OMEGA],
        state.r + correction[POSITION],
        state.v + correction[VELOCITY],
        0.5 * (covariance + covariance.T),
    )


def filter_step(
    state: FilterState,
    dt: float,
    q_omega: float,
    q_v: float,
    beta_measured: FloatArray | None = None,
    r_measured: FloatArray | None = None,
    measurement_covariance: FloatArray | None = None,
    gate: float = GATE_99_6_DOF,
    acceleration: FloatArray | None = None,
) -> StepResult:
    """Propagate, then update if there is a measurement that passes the chi-square gate."""
    predicted = propagate(state, dt, q_omega, q_v, acceleration)
    if beta_measured is None:
        blank = np.full(MEASUREMENT_SIZE, np.nan)
        return StepResult(predicted, blank, np.outer(blank, blank), float("nan"), False, False)
    y = innovation(predicted, beta_measured, r_measured)
    covariance = innovation_covariance(predicted, measurement_covariance)
    nis = normalised_innovation(y, covariance)
    if nis > gate:
        return StepResult(predicted, y, covariance, nis, True, False)
    return StepResult(update(predicted, y, measurement_covariance), y, covariance, nis, True, True)
