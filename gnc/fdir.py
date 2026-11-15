"""Fault detection, isolation and recovery (docs/gnc_7a_design.md, section 10; docs/gnc_7d_design.md, 4.5).

7a: `check` reports the allocation residual and the guidance slack as events, without action.
7d: thruster fault isolation. The wrench the thrusters actually produced is measured over each step
(the accelerometer's specific force times the mass; the gyro's rate change through Euler's equations,
since the chaser has no other torque), compared with the commanded wrench, and averaged over a window.
A window mean beyond `detect_sigmas` of its no-fault scatter on any axis is explained by the single
thruster, stuck on or stuck off, whose wrench column fits it best. Each thruster has a twin with the same
force direction, so the torque rows are what separate them.
"""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from gnc.types import GuidanceCommand, NavEstimate, ThrusterCommand

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class FdirEvents:
    """What FDIR noticed on one control step."""

    slack_violation: bool
    allocation_residual: float


def check(nav: NavEstimate, guidance: GuidanceCommand | None, command: ThrusterCommand, slack_limit: float) -> FdirEvents:
    """Return the FDIR events of this step; no action is taken in 7a."""
    slack = guidance.slack_max if guidance is not None else 0.0
    return FdirEvents(bool(slack > slack_limit), float(np.linalg.norm(command.residual)))


@dataclass(frozen=True)
class ThrusterFault:
    """An isolated thruster fault: which thruster, stuck on or off, and the fit's weighted misfit."""

    index: int
    kind: str  # "stuck_on" or "stuck_off"
    fit_error: float


def measured_wrench(mass: float, inertia: FloatArray, specific_force_a: FloatArray, omega_start: FloatArray,
                    omega_end: FloatArray, dt: float) -> FloatArray:
    """Return the wrench the thrusters produced over a step, in A: m a and I omega_dot + omega x I omega."""
    omega_mid = 0.5 * (omega_start + omega_end)
    torque = inertia @ ((omega_end - omega_start) / dt) + np.cross(omega_mid, inertia @ omega_mid)
    return np.r_[mass * specific_force_a, torque]


def isolate(b_matrix: FloatArray, residual: FloatArray, thrust_mean: FloatArray, f_max: float, sigma_wrench: FloatArray) -> ThrusterFault | None:
    """Return the single-thruster fault that best explains a mean wrench residual (measured - commanded).

    A fault of thruster i leaves the residual B_i s with s = f_max - thrust_i when stuck on and
    s = -thrust_i when stuck off. Opposite thrusters of one face have opposite columns (B_2 = -B_1 here),
    so "1 stuck on" and "2 stuck off" differ only in the size of s: the predicted sizes, not a fitted one,
    are compared. The window must therefore lie wholly after the fault's onset (`monitor_step` ensures it).
    Residuals are weighted by 1 / sigma_wrench; the smallest weighted misfit wins if it is under half the
    residual's own size, otherwise no single thruster explains it and None is returned.
    """
    w = 1.0 / sigma_wrench
    r = w * residual
    best: ThrusterFault | None = None
    for i in range(b_matrix.shape[1]):
        column = w * b_matrix[:, i]
        for kind, s in (("stuck_on", f_max - thrust_mean[i]), ("stuck_off", -thrust_mean[i])):
            if abs(s) < 1e-9:
                continue
            misfit = float(np.linalg.norm(r - s * column))
            if best is None or misfit < best.fit_error:
                best = ThrusterFault(i, kind, misfit)
    if best is None or best.fit_error >= 0.5 * float(np.linalg.norm(r)):
        return None
    return best


@dataclass
class ThrusterMonitor:
    """Window means of the wrench residual and of the commanded thrust; detection, then isolation."""

    b_matrix: FloatArray
    f_max: float
    sigma_wrench: FloatArray  # per-axis 1 sigma of a window-mean residual without a fault
    window: int = 10
    detect_sigmas: float = 6.0
    residuals: list[FloatArray] = field(default_factory=list)
    thrusts: list[FloatArray] = field(default_factory=list)
    detected_t: float | None = None  # when a window mean first exceeded the threshold
    fault: ThrusterFault | None = None
    isolated_t: float | None = None


def monitor_step(monitor: ThrusterMonitor, t: float, measured: FloatArray, commanded: FloatArray, thrust: FloatArray) -> ThrusterFault | None:
    """Add one step; return a newly isolated fault.

    Detection: a full window's mean residual beyond `detect_sigmas` on any axis. The window then restarts,
    and the next full window, which lies wholly after the onset, is used for isolation; if no single
    thruster explains it the detection is dropped and monitoring continues.
    """
    if monitor.fault is not None:
        return None
    monitor.residuals.append(measured - commanded)
    monitor.thrusts.append(thrust)
    if len(monitor.residuals) > monitor.window:
        monitor.residuals.pop(0)
        monitor.thrusts.pop(0)
    if len(monitor.residuals) < monitor.window:
        return None
    mean = np.mean(monitor.residuals, axis=0)
    beyond = bool(np.max(np.abs(mean) / monitor.sigma_wrench) >= monitor.detect_sigmas)
    if monitor.detected_t is None:
        if beyond:
            monitor.detected_t = t
            monitor.residuals.clear()
            monitor.thrusts.clear()
        return None
    fault = isolate(monitor.b_matrix, mean, np.mean(monitor.thrusts, axis=0), monitor.f_max, monitor.sigma_wrench) if beyond else None
    if fault is None:
        monitor.detected_t = None
        return None
    monitor.fault, monitor.isolated_t = fault, t
    return fault
