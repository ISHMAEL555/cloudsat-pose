"""Fault detection, isolation and recovery (docs/gnc_7a_design.md, section 10; docs/gnc_7d_design.md, 4.5).

7a: `check` reports the allocation residual and the guidance slack as events, without action.
7d: thruster fault isolation. The wrench the thrusters actually produced is measured over each step
(the accelerometer's specific force times the mass; the gyro's rate change through Euler's equations,
since the chaser has no other torque), compared with the commanded wrench, and averaged over a window.
A window mean beyond `detect_sigmas` of its no-fault scatter on any axis is explained by the single
thruster, stuck on or stuck off, whose wrench column fits it best. Each thruster has a twin with the same
force direction, so the torque rows are what separate them.
Revision 6 (note 19): the no-fault scatter includes the thrusters' misalignment, which grows with the
commanded thrust: sigma^2 = sigma_0^2 + delta^2 sum_i f_i^2 diag(G_i G_i^T) per axis, with G_i the wrench
change of thruster i per radian of rotation of its direction.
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


def isolate(b_matrix: FloatArray, residual: FloatArray, thrust_mean: FloatArray, f_max: float, sigma_wrench: FloatArray,
            margin: float = 0.0) -> ThrusterFault | None:
    """Return the single-thruster fault that best explains a mean wrench residual (measured - commanded).

    A fault of thruster i leaves the residual B_i s with s = f_max - thrust_i when stuck on and
    s = -thrust_i when stuck off. Opposite thrusters of one face have opposite columns (B_2 = -B_1 here),
    so "1 stuck on" and "2 stuck off" differ only in the size of s: the predicted sizes, not a fitted one,
    are compared. The window must therefore lie wholly after the fault's onset (`monitor_step` ensures it).
    Residuals are weighted by 1 / sigma_wrench; the smallest weighted misfit wins if it is under half the
    residual's own size, otherwise no single thruster explains it and None is returned. With a `margin` above 0
    None is also returned unless every other hypothesis is worse by at least that in squared misfit
    (GNC-FDIR-08): near full thrust "i stuck off" and its idle twin "stuck on" predict the same residual.
    """
    w = 1.0 / sigma_wrench
    r = w * residual
    best: ThrusterFault | None = None
    second = np.inf  # the best misfit among the other hypotheses
    for i in range(b_matrix.shape[1]):
        column = w * b_matrix[:, i]
        for kind, s in (("stuck_on", f_max - thrust_mean[i]), ("stuck_off", -thrust_mean[i])):
            if abs(s) < 1e-9:
                continue
            misfit = float(np.linalg.norm(r - s * column))
            if best is None or misfit < best.fit_error:
                second = np.inf if best is None else best.fit_error
                best = ThrusterFault(i, kind, misfit)
            else:
                second = min(second, misfit)
    if best is None or best.fit_error >= 0.5 * float(np.linalg.norm(r)):
        return None
    if second**2 - best.fit_error**2 < margin:
        return None
    return best


def misalignment_jacobians(positions: FloatArray, directions: FloatArray) -> FloatArray:
    """Return G (n x 6 x 3): the change of each thruster's unit wrench [d; p x d] per small rotation phi
    of its direction, d -> d + phi x d (note 19)."""
    out = np.zeros((len(directions), 6, 3))
    for i, (p, d) in enumerate(zip(positions, directions, strict=True)):
        g_force = -skew(d)  # phi x d = -[d]x phi
        out[i, :3] = g_force
        out[i, 3:] = skew(p) @ g_force
    return out


def skew(v: FloatArray) -> FloatArray:
    """Return [v]x, the cross-product matrix."""
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def misalignment_variance(jacobians: FloatArray, sigma_rad: float) -> FloatArray:
    """Return per thruster (n x 6) the wrench-residual variance per N^2 of thrust from a misalignment of
    sigma_rad (1 sigma per axis, independent per thruster): sigma_rad^2 diag(G_i G_i^T)."""
    return sigma_rad**2 * np.einsum("nij,nij->ni", jacobians, jacobians)


def window_sigma(monitor: "ThrusterMonitor", thrust_mean: FloatArray) -> FloatArray:
    """Return the per-axis 1 sigma of a window-mean residual without a fault, at the window's mean
    commanded thrust (note 19): the sensor part and the misalignment part, which does not average out."""
    if monitor.misalignment_var is None:
        return monitor.sigma_wrench
    return np.sqrt(monitor.sigma_wrench**2 + thrust_mean**2 @ monitor.misalignment_var)


def aborts_on_isolation(fault: ThrusterFault, mode: str) -> bool:
    """Return whether an isolated thruster fault aborts the approach (revision 6, note 19).

    After isolation the valve is closed and eleven thrusters remain. With any one of the twelve lost, one
    pure force direction and one torque sign can no longer be produced (each thruster is the only one with
    its force-sign / torque-sign pair), so attitude and hold position cannot both be kept: tuning seeds
    7042-7044 drifted 0.8-9.3 m in HOLD with 5.9-10.8 deg pointing error. The abort burn is flown on the
    eleven. `mode` is the mode name at isolation: "INIT", "APPROACH", "HOLD" or "ABORT"; the mode manager
    acts on the request only in APPROACH and HOLD, so a request made in INIT aborts at APPROACH entry.
    """
    # Both kinds leave the same eleven thrusters once the valve is closed; a stuck-on fault has also given
    # an unmeasured kick to the navigation (seed 7041). In INIT the request aborts at APPROACH entry, so the
    # approach is never started on eleven; in ABORT the burn is already running.
    del fault
    return mode != "ABORT"


@dataclass
class ThrusterMonitor:
    """Window means of the wrench residual and of the commanded thrust; detection, then isolation."""

    b_matrix: FloatArray
    f_max: float
    sigma_wrench: FloatArray  # per-axis 1 sigma of a window-mean residual without a fault, sensors only
    window: int = 10
    detect_sigmas: float = 6.0
    misalignment_var: FloatArray | None = None  # n x 6, from misalignment_variance; None: sensors only (before note 19)
    ambiguity_margin: float = 0.0  # GNC-FDIR-08: squared-misfit lead an isolation needs; 0: none
    ambiguous: int = 0  # isolations refused for lack of that lead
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
    thrust_mean = np.mean(monitor.thrusts, axis=0)
    sigma = window_sigma(monitor, thrust_mean)
    beyond = bool(np.max(np.abs(mean) / sigma) >= monitor.detect_sigmas)
    if monitor.detected_t is None:
        if beyond:
            monitor.detected_t = t
            monitor.residuals.clear()
            monitor.thrusts.clear()
        return None
    fault = isolate(monitor.b_matrix, mean, thrust_mean, monitor.f_max, sigma, monitor.ambiguity_margin) if beyond else None
    if fault is None:
        if beyond and monitor.ambiguity_margin > 0.0 and isolate(monitor.b_matrix, mean, thrust_mean, monitor.f_max, sigma) is not None:
            monitor.ambiguous += 1
        monitor.detected_t = None
        return None
    monitor.fault, monitor.isolated_t = fault, t
    return fault
