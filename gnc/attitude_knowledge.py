"""The chaser's knowledge of its own attitude and rate (docs/gnc_7d_design.md, section 6).

Until 7c the navigation took the chaser's attitude and rate from the truth (a stated known limit).
7d replaces them with a stated star-tracker and gyro performance, as error processes rather than a
filter (note review decision 6):

- attitude error: a Gauss-Markov rotation in A with per-axis sigmas (default 10, 10, 60 arcsec: a star
  tracker's cross-boresight and about-boresight accuracy) and time constant tau (default 100 s, the
  slow wander of a gyro-blended estimate);
- rate error: a Gauss-Markov gyro bias (default 0.01 deg/h, tau 100 s) plus white angle random walk
  (default 0.005 deg/sqrt(h)).

The values are stated, not from a datasheet. Own random stream per run, so a run's other draws are
unchanged when the model is switched on.
"""

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from filter import mekf
from gnc.types import TruthState

FloatArray = NDArray[np.float64]
ARCSEC = np.deg2rad(1.0 / 3600.0)


@dataclass
class AttitudeKnowledge:
    """One run's attitude and rate knowledge errors."""

    sigma_rad: FloatArray
    tau_s: float
    arw_rad_sqrt_s: float
    bias_sigma_rad_s: float
    bias_tau_s: float
    dt: float
    rng: np.random.Generator
    attitude_error: FloatArray
    gyro_bias: FloatArray


def from_config(cfg: dict[str, Any], run_seed: int, dt: float) -> AttitudeKnowledge:
    """Build the model from nav.yaml `attitude_knowledge` and start both processes in steady state."""
    rng = np.random.default_rng([int(run_seed), 11])
    sigma = np.asarray(cfg["sigma_arcsec"], dtype=float) * ARCSEC
    bias_sigma = np.deg2rad(float(cfg["gyro_bias_deg_h"])) / 3600.0
    return AttitudeKnowledge(
        sigma_rad=sigma,
        tau_s=float(cfg["tau_s"]),
        arw_rad_sqrt_s=np.deg2rad(float(cfg["gyro_arw_deg_sqrt_h"])) / 60.0,
        bias_sigma_rad_s=bias_sigma,
        bias_tau_s=float(cfg["gyro_bias_tau_s"]),
        dt=float(dt),
        rng=rng,
        attitude_error=sigma * rng.standard_normal(3),
        gyro_bias=bias_sigma * rng.standard_normal(3),
    )


def gauss_markov_step(x: FloatArray, sigma: FloatArray | float, tau: float, dt: float, rng: np.random.Generator) -> FloatArray:
    """Advance a stationary first-order Gauss-Markov process with standard deviation sigma by dt."""
    phi = np.exp(-dt / tau)
    return phi * x + np.sqrt(1.0 - phi**2) * sigma * rng.standard_normal(np.shape(x))


def observe(k: AttitudeKnowledge, truth: TruthState) -> TruthState:
    """Advance the errors by one step and return the truth with the chaser's attitude and rate as known."""
    k.attitude_error = gauss_markov_step(k.attitude_error, k.sigma_rad, k.tau_s, k.dt, k.rng)
    k.gyro_bias = gauss_markov_step(k.gyro_bias, k.bias_sigma_rad_s, k.bias_tau_s, k.dt, k.rng)
    rate_noise = k.arw_rad_sqrt_s / np.sqrt(k.dt) * k.rng.standard_normal(3)
    return replace(truth, beta_AN=mekf.apply_rotation(truth.beta_AN, k.attitude_error), omega_AN=truth.omega_AN + k.gyro_bias + rate_noise)
