"""Chaser accelerometer model for the abort burn (docs/gnc_7a_design.md, section 9.1).

Measured specific force = (1 + scale) [I + M] f_true + bias + lever + white noise, with the bias,
scale, misalignment M and lever-arm residual drawn once per run, uniformly within the configured
bounds, and the noise from the velocity random walk. The sample integrates to a delta-v since the
last reset. Integration runs at the truth rate.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gnc.types import ImuSample

FloatArray = NDArray[np.float64]


@dataclass
class Accelerometer:
    """One run's error draws and the running delta-v integral."""

    bias: FloatArray
    scale: float
    misalignment: FloatArray
    lever: FloatArray
    noise_sigma_per_sqrt_s: float
    delta_v: FloatArray = field(default_factory=lambda: np.zeros(3))
    calibrated_bias: FloatArray = field(default_factory=lambda: np.zeros(3))


def small_rotation(axis_angles: FloatArray) -> FloatArray:
    """Return I + skew(theta) for a small misalignment vector."""
    x, y, z = axis_angles
    return np.eye(3) + np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def from_config(accel: dict[str, Any], rng: np.random.Generator) -> Accelerometer:
    """Draw one accelerometer from the configured bounds."""
    bias = rng.uniform(-accel["bias_m_s2"], accel["bias_m_s2"], 3)
    scale = float(rng.uniform(-accel["scale_factor"], accel["scale_factor"]))
    misalignment = rng.uniform(-accel["misalignment_rad"], accel["misalignment_rad"], 3)
    lever = rng.uniform(-accel["lever_arm_residual_m_s2"], accel["lever_arm_residual_m_s2"], 3)
    sigma = float(accel["vrw_m_s_per_sqrt_h"]) / 60.0
    return Accelerometer(bias, scale, small_rotation(misalignment), lever, sigma)


def measure(accel: Accelerometer, specific_force_A: FloatArray, dt: float, rng: np.random.Generator) -> FloatArray:
    """Return one measured specific force sample over dt and add it to the delta-v integral."""
    noise = rng.normal(0.0, accel.noise_sigma_per_sqrt_s / np.sqrt(dt), 3)
    measured = (1.0 + accel.scale) * accel.misalignment @ specific_force_A + accel.bias + accel.lever + noise
    accel.delta_v = accel.delta_v + (measured - accel.calibrated_bias) * dt
    return measured


def reset(accel: Accelerometer) -> None:
    """Start a new delta-v integral, at the start of a burn."""
    accel.delta_v = np.zeros(3)


def calibrate(accel: Accelerometer) -> None:
    """Zero the bias as seen with the thrusters off; the residual is what the config calls bias.

    In free drift the true specific force is zero, so a long average of the output is the bias plus
    the lever term. The configured bias is the residual after this step, so the model keeps it and
    the calibration here is a no-op on the error, recorded for the mode manager's precondition.
    """
    accel.calibrated_bias = np.zeros(3)


def sample(accel: Accelerometer, t: float, measured: FloatArray, omega_A: FloatArray) -> ImuSample:
    """Package the last measurement and the running delta-v."""
    return ImuSample(t, measured, omega_A, accel.delta_v.copy())


def delta_v_error_budget(accel_config: dict[str, Any], dv: float, burn_time: float, eps_term: float) -> dict[str, float]:
    """Return the worst-case linear error budget of a burn, as in the design note's table."""
    sigma = float(accel_config["vrw_m_s_per_sqrt_h"]) / 60.0
    terms = {
        "bias": accel_config["bias_m_s2"] * burn_time,
        "scale": accel_config["scale_factor"] * dv,
        "vrw_3_sigma": 3.0 * sigma * np.sqrt(burn_time),
        "misalignment": accel_config["misalignment_rad"] * dv,
        "lever_arm": accel_config["lever_arm_residual_m_s2"] * burn_time,
        "termination": eps_term,
    }
    terms["total"] = float(sum(terms.values()))
    return terms
