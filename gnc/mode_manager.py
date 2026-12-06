"""Mode manager: INIT, APPROACH, HOLD, ABORT (docs/gnc_7a_design.md, section 9).

INIT is the attitude acquisition: APPROACH starts once the estimated pointing error has stayed
below the acquisition threshold for the acquisition dwell (and t >= t_start). With the filters in
the loop (7b review D2) INIT also waits for navigation to converge: the CW EKF's velocity sigma
below a bound on every axis, so that GNC-NAV-06 holds wherever an abort can be triggered. Abort triggers in
7a: a keep-out breach on the estimated position, and a scripted trigger. The vision-loss counter is here
already, fed by the navigation's `valid` flag, so 7d only adds the NIS trigger.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gnc.types import Mode, ModeState, NavEstimate

FloatArray = NDArray[np.float64]


@dataclass
class ModeManager:
    """The mode logic and its timers."""

    t_start: float
    acquisition_pointing: float
    acquisition_dwell: float
    hold_box: float
    hold_speed: float
    dwell: float
    vision_loss_frames: int  # no accepted frame for this long: vision loss (7c review: 100 frames, 10 s)
    vision_reject_frames: int | None  # this many solved frames in a row rejected by the gate: abort (15, before the MEKF restart at 20); None: no such abort (7d note 18)
    calibration_quiet: float
    nav_convergence_sigma_v: float  # INIT -> APPROACH needs sigma_v below this on every axis (inf disables)
    rho_hold: FloatArray
    keep_out_radius: float
    scripted: dict[str, Any] | None
    mode: Mode = Mode.INIT
    mode_entered: float = 0.0
    acquisition_start: float | None = None
    dwell_start: float | None = None
    hold_entered: float | None = None
    missing_frames: int = 0
    rejected_frames: int = 0
    thrusters_off_since: float | None = None
    calibrated_at: float | None = None  # when the thrusters had last been off for calibration_quiet (7b quiet window)
    abort_reason: str = ""
    fdir_abort: str = ""  # set by FDIR (7d, e.g. a thruster stuck on); aborts at the next update in APPROACH or HOLD
    approach_timeout: float | None = None  # GNC-FDIR-09: APPROACH this long without HOLD aborts (gnc.modes.approach_timeout_s); None: never


def from_config(gnc: dict[str, Any], scenario: dict[str, Any], rejection_abort: bool = True) -> ModeManager:
    """Build the mode manager from the configs.

    rejection_abort False drops the measurement-rejection abort: with the 7d guarded restart a rejected
    fault cannot be adopted, and rejected frames count towards vision loss (docs/gnc_7d_design.md, 18).
    """
    modes = gnc["modes"]
    scripted = scenario.get("abort_trigger")
    return ModeManager(
        t_start=float(modes["t_start_s"]),
        acquisition_pointing=float(np.deg2rad(modes["acquisition_pointing_deg"])),
        acquisition_dwell=float(modes["acquisition_dwell_s"]),
        hold_box=float(modes["hold_box_m"]),
        hold_speed=float(modes["hold_speed_m_s"]),
        dwell=float(modes["dwell_s"]),
        vision_loss_frames=int(modes["vision_loss_frames"]),
        vision_reject_frames=int(modes.get("vision_reject_frames", modes["vision_loss_frames"])) if rejection_abort else None,
        calibration_quiet=float(modes["calibration_quiet_s"]),
        nav_convergence_sigma_v=float(modes.get("nav_convergence_sigma_v_m_s", float("inf"))),
        rho_hold=np.asarray(scenario["hold"]["rho_hold_H_m"], dtype=float),
        keep_out_radius=float(scenario["constraints"]["keep_out_radius_m"]),
        scripted=scripted if isinstance(scripted, dict) else None,
        approach_timeout=float(modes["approach_timeout_s"]) if modes.get("approach_timeout_s") else None,
    )


def in_hold_box(manager: ModeManager, nav: NavEstimate) -> bool:
    """Return whether the estimate is inside the hold position and speed box."""
    return bool(
        np.linalg.norm(nav.rho_H - manager.rho_hold) < manager.hold_box and np.linalg.norm(nav.v_H) < manager.hold_speed
    )


def navigation_converged(manager: ModeManager, nav: NavEstimate) -> bool:
    """Return whether the velocity knowledge is good enough to start the approach.

    Perfect navigation (7a) has no covariance and counts as converged; with the filters, an estimate
    without a covariance is the pre-start fallback and does not.
    """
    if nav.covariance is None:
        return bool(nav.valid)
    sigma_v = np.sqrt(np.diag(nav.covariance)[9:12])
    return bool(np.all(sigma_v <= manager.nav_convergence_sigma_v))


def scripted_trigger(manager: ModeManager, nav: NavEstimate) -> bool:
    """Return whether the scenario's scripted abort fires now."""
    script = manager.scripted
    if script is None or manager.mode.value != script.get("mode"):
        return False
    if manager.mode == Mode.APPROACH:
        return bool(np.linalg.norm(nav.rho_H) <= float(script["range_m"]))
    if manager.mode == Mode.HOLD and manager.hold_entered is not None:
        return bool(nav.t - manager.hold_entered >= float(script["after_s"]))
    return False


def update(manager: ModeManager, nav: NavEstimate, thrusting: bool, pointing_error: float) -> ModeState:
    """Advance the mode logic by one control step and return the mode state.

    pointing_error is the estimated camera pointing error in radians, used by the acquisition gate.
    """
    events: list[str] = []
    if thrusting:
        manager.thrusters_off_since = None
    elif manager.thrusters_off_since is None:
        manager.thrusters_off_since = nav.t
    if manager.thrusters_off_since is not None and nav.t - manager.thrusters_off_since >= manager.calibration_quiet:
        manager.calibrated_at = nav.t
    # Frames with no PnP solution are coasted on the dynamics; solved frames the gate rejects are possible
    # faults (7c review: the two are counted apart).
    if nav.valid and nav.disputed:  # 7d burst: the gate passed, so no rejection, but no usable position either
        manager.rejected_frames = 0
        manager.missing_frames += 1
    elif nav.valid:
        manager.missing_frames = manager.rejected_frames = 0
    else:
        manager.missing_frames += 1
        if nav.measured:
            manager.rejected_frames += 1

    if manager.mode in (Mode.APPROACH, Mode.HOLD):
        reason = ""
        if np.linalg.norm(nav.rho_H) < manager.keep_out_radius:
            reason = "keep-out breach"
        elif manager.vision_reject_frames is not None and manager.rejected_frames >= manager.vision_reject_frames:
            reason = "measurement rejection"
        elif manager.missing_frames >= manager.vision_loss_frames:
            reason = "vision loss"
        elif scripted_trigger(manager, nav):
            reason = "scripted"
        elif manager.fdir_abort:
            reason = manager.fdir_abort
        elif nav.diverged:
            reason = "NIS divergence"
        elif nav.inconsistent:
            reason = "navigation inconsistency"
        elif manager.mode == Mode.APPROACH and manager.approach_timeout is not None and nav.t - manager.mode_entered >= manager.approach_timeout:
            reason = "approach timeout"
        if reason:
            enter(manager, Mode.ABORT, nav.t, events)
            manager.abort_reason = reason
            events.append(f"abort: {reason}")

    if manager.mode == Mode.INIT:
        if pointing_error < manager.acquisition_pointing and navigation_converged(manager, nav):
            manager.acquisition_start = nav.t if manager.acquisition_start is None else manager.acquisition_start
            if nav.t >= manager.t_start and nav.t - manager.acquisition_start >= manager.acquisition_dwell:
                enter(manager, Mode.APPROACH, nav.t, events)
        else:
            manager.acquisition_start = None
    elif manager.mode == Mode.APPROACH:
        if in_hold_box(manager, nav):
            manager.dwell_start = nav.t if manager.dwell_start is None else manager.dwell_start
            if nav.t - manager.dwell_start >= manager.dwell:
                enter(manager, Mode.HOLD, nav.t, events)
                manager.hold_entered = nav.t
        else:
            manager.dwell_start = None
    return ModeState(nav.t, manager.mode, nav.t - manager.mode_entered, manager.abort_reason, tuple(events))


def enter(manager: ModeManager, mode: Mode, t: float, events: list[str]) -> None:
    """Switch mode and record the event."""
    events.append(f"{manager.mode.value} -> {mode.value}")
    manager.mode = mode
    manager.mode_entered = t


def calibration_available(manager: ModeManager, t: float) -> bool:
    """Return whether the accelerometer has been zeroed: the thrusters were off for calibration_quiet
    at some time up to t. The configured bias is the residual after that calibration and is taken
    as stable over a run (vehicle.yaml); 7a never meets the condition, 7b's quiet window does."""
    return manager.calibrated_at is not None and manager.calibrated_at <= t
