"""The abort burn, closed on the accelerometer's measured delta-v (design note, section 9.1).

    Delta v_cmd = v_post - v_est  (in H, at the trigger)

Each control step commands a = min(|remaining| / dt, a_abort) along the remaining delta-v, where
remaining = Delta v_cmd - [HA] Delta v_meas, until every axis is within eps_term. The last step is
at partial throttle. Thruster magnitude and direction errors are measured and removed; the
velocity knowledge error at the trigger and the accelerometer error remain.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gnc import sensors
from gnc.cw import hill_dcm
from gnc.types import NavEstimate
from pose.attitude import beta_to_dcm

FloatArray = NDArray[np.float64]


@dataclass
class AbortBurn:
    """The burn's command and its progress."""

    v_post_H: FloatArray
    a_abort: float
    eps_term: float
    dt_control: float
    n: float
    dv_cmd_H: FloatArray = field(default_factory=lambda: np.zeros(3))
    remaining: FloatArray = field(default_factory=lambda: np.zeros(3))
    active: bool = False
    started: bool = False
    calibrated: bool = False
    trigger_t: float = float("nan")
    first_force_t: float = float("nan")
    end_t: float = float("nan")
    delta_v_spent: float = 0.0

    @property
    def start_delay(self) -> float:
        """Return the time from the trigger to the first thruster command."""
        return self.first_force_t - self.trigger_t

    @property
    def duration(self) -> float:
        """Return the burn duration, NaN while it runs."""
        return self.end_t - self.first_force_t


def from_config(gnc: dict[str, Any], n: float) -> AbortBurn:
    """Build the burn from the gnc config."""
    cfg = gnc["abort"]
    return AbortBurn(
        np.asarray(cfg["v_post_H_m_s"], dtype=float), float(cfg["a_abort_m_s2"]), float(cfg["eps_term_m_s"]),
        1.0 / gnc["rates"]["control_hz"], n,
    )


def start(burn: AbortBurn, nav: NavEstimate, accel: sensors.Accelerometer, calibrated: bool) -> None:
    """Command the burn from the current velocity estimate and reset the delta-v integral."""
    burn.dv_cmd_H = burn.v_post_H - nav.v_H
    burn.remaining = burn.dv_cmd_H.copy()
    burn.active = burn.started = True
    burn.calibrated = calibrated
    burn.trigger_t = nav.t
    burn.delta_v_spent = 0.0
    if calibrated:
        sensors.calibrate(accel)
    sensors.reset(accel)


def dcm_HA(burn: AbortBurn, nav: NavEstimate) -> FloatArray:
    """Return [HA] at the estimate's time and attitude."""
    return hill_dcm(burn.n, nav.t) @ beta_to_dcm(nav.beta_AN).T


def force(burn: AbortBurn, nav: NavEstimate, accel: sensors.Accelerometer, mass: float) -> FloatArray:
    """Return the force in A for this control step, zero once the burn is complete."""
    if not burn.active:
        return np.zeros(3)
    dcm_ha = dcm_HA(burn, nav)
    burn.remaining = burn.dv_cmd_H - dcm_ha @ accel.delta_v
    if np.abs(burn.remaining).max() < burn.eps_term:
        burn.active = False
        burn.end_t = nav.t
        return np.zeros(3)
    if np.isnan(burn.first_force_t):
        burn.first_force_t = nav.t
    magnitude = min(np.linalg.norm(burn.remaining) / burn.dt_control, burn.a_abort)
    a_H = burn.remaining / np.linalg.norm(burn.remaining) * magnitude
    burn.delta_v_spent += magnitude * burn.dt_control
    return mass * dcm_ha.T @ a_H
