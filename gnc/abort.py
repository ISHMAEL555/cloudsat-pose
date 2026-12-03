"""The abort burn, closed on the accelerometer's measured delta-v (design note, section 9.1).

    Delta v_cmd = v_post - v_est  (in H, at the trigger)

Each control step commands a = min(|remaining| / dt, a_abort) along the remaining delta-v, where
remaining = Delta v_cmd - sum([HA_k] Delta v_meas_k), until every axis is within eps_term. Each step's
measured delta-v is turned into H with that step's attitude, so the chaser may rotate. The last step is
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
STALL_FRACTION = 0.1  # 7e: a step gives under this share of the asked force along it: stalled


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
    delta_v_spent: float = 0.0  # commanded: the acceleration asked for, times dt
    delta_v_delivered: float = 0.0  # 7e 4.2: |dv_meas_H| over the burn
    dv_meas_H: FloatArray = field(default_factory=lambda: np.zeros(3))  # measured delta-v since the trigger
    accel_dv_seen: FloatArray = field(default_factory=lambda: np.zeros(3))  # the accelerometer's integral, in A, at the last step
    dcm_HA_seen: FloatArray = field(default_factory=lambda: np.eye(3))  # [HA] at the last step
    away: bool = False  # 7d note 20: the burn's attitude after a thruster was valved off
    roll_sign: float = 1.0
    aligned: bool = True  # the burn waits for the attitude while False
    settle_rad: float = float(np.deg2rad(5.0))
    timeout_s: float = 120.0
    stall_end_s: float | None = None  # 7e note 4 (revision 2): end the burn after this long stalled; None: never (7d)
    stall_time: float = 0.0
    stalled: bool = False  # the burn ended stalled; `remaining` is what the thrusters could not give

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
        1.0 / gnc["rates"]["control_hz"], n, stall_end_s=None if cfg.get("stall_end_s") is None else float(cfg["stall_end_s"]),
    )


def start(burn: AbortBurn, nav: NavEstimate, accel: sensors.Accelerometer, calibrated: bool) -> None:
    """Command the burn from the current velocity estimate and reset the delta-v integral."""
    burn.dv_cmd_H = burn.v_post_H - nav.v_H
    burn.remaining = burn.dv_cmd_H.copy()
    burn.active = burn.started = True
    burn.calibrated = calibrated
    burn.trigger_t = nav.t
    burn.delta_v_spent = burn.delta_v_delivered = 0.0
    if calibrated:
        sensors.calibrate(accel)
    sensors.reset(accel)
    burn.dv_meas_H, burn.accel_dv_seen, burn.dcm_HA_seen = np.zeros(3), np.zeros(3), dcm_HA(burn, nav)


def dcm_HA(burn: AbortBurn, nav: NavEstimate) -> FloatArray:
    """Return [HA] at the estimate's time and attitude."""
    return hill_dcm(burn.n, nav.t) @ beta_to_dcm(nav.beta_AN).T


def force(burn: AbortBurn, nav: NavEstimate, accel: sensors.Accelerometer, mass: float) -> FloatArray:
    """Return the force in A for this control step, zero once the burn is complete."""
    if not burn.active:
        return np.zeros(3)
    dcm_ha = dcm_HA(burn, nav)
    # The increment since the last step was measured in the attitude held then; also counted while waiting.
    burn.dv_meas_H = burn.dv_meas_H + burn.dcm_HA_seen @ (accel.delta_v - burn.accel_dv_seen)
    burn.accel_dv_seen, burn.dcm_HA_seen = accel.delta_v.copy(), dcm_ha
    if not burn.aligned:
        return np.zeros(3)
    burn.remaining = burn.dv_cmd_H - burn.dv_meas_H
    burn.delta_v_delivered = float(np.linalg.norm(burn.dv_meas_H))  # 7e 4.2: as the accelerometer measured it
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


CANDIDATES = ((False, 1.0), (False, -1.0), (True, 1.0), (True, -1.0))  # pointing, rolled, turned away, both


def choose_attitude(burn: AbortBurn, nav: NavEstimate, b_healthy: FloatArray, roll_reference_H: FloatArray) -> tuple[bool, float]:
    """Return (away, roll sign) of the first candidate attitude whose thrusters can give the burn (7d note 20).

    Candidates in order: the pointing attitude, rolled 180 deg about the boresight (the camera stays on
    the target), turned away from the target, turned away and rolled. None feasible: the pointing attitude.
    """
    from gnc import allocation, pointing  # noqa: PLC0415

    dcm_hn = hill_dcm(burn.n, nav.t)
    for away, roll_sign in CANDIDATES:
        dcm_an = pointing.desired_dcm((-1.0 if away else 1.0) * nav.rho_H, dcm_hn, roll_sign * roll_reference_H)
        if allocation.force_feasible(b_healthy, dcm_an @ dcm_hn.T @ burn.dv_cmd_H):
            return away, roll_sign
    return False, 1.0


def reorient(burn: AbortBurn, nav: NavEstimate, b_healthy: FloatArray, roll_reference_H: FloatArray, settle_deg: float, timeout_s: float) -> None:
    """Set the burn's attitude for the thrusters left; the burn waits for it unless it is the pointing one."""
    burn.away, burn.roll_sign = choose_attitude(burn, nav, b_healthy, roll_reference_H)
    burn.aligned = not burn.away and burn.roll_sign > 0.0
    burn.settle_rad, burn.timeout_s = float(np.deg2rad(settle_deg)), float(timeout_s)


def update_alignment(burn: AbortBurn, nav: NavEstimate, beta_cmd: FloatArray) -> None:
    """Release the burn once the attitude is within the settle angle of its reference, or at the timeout."""
    if burn.aligned or not burn.active:
        return
    relative = beta_to_dcm(beta_cmd) @ beta_to_dcm(nav.beta_AN).T
    angle = float(np.arccos(np.clip(0.5 * (np.trace(relative) - 1.0), -1.0, 1.0)))
    burn.aligned = angle <= burn.settle_rad or nav.t - burn.trigger_t >= burn.timeout_s



def record_delivery(burn: AbortBurn, t: float, asked_A: FloatArray, given_A: FloatArray, dt: float) -> None:
    """End a burn whose thrusters give under STALL_FRACTION of the asked force, along it, for stall_end_s
    (docs/gnc_7e_design.md, 4, revision 2). With a thruster valved off, the attitude control's torques also
    push the chaser, and part of that delta-v can lie along the one force direction the eleven thrusters
    cannot give; the burn then never met eps_term and stayed active to the end of the run (7d finding 2).
    """
    if burn.stall_end_s is None or not (burn.active and burn.aligned):
        return
    asked = float(np.linalg.norm(asked_A))
    if asked == 0.0:
        return
    along = float(np.asarray(given_A, dtype=float) @ np.asarray(asked_A, dtype=float)) / asked
    burn.stall_time = burn.stall_time + dt if along < STALL_FRACTION * asked else 0.0
    if burn.stall_time >= burn.stall_end_s:
        burn.active, burn.stalled, burn.end_t = False, True, t
