"""Navigation-side FDIR of Phase 7d (docs/gnc_7d_design.md, 4.1): the disagreement flag and its arbitration.

When the CW EKF's gate rejects a frame that the MEKF accepted, the two filters disagree. That happens in
two cases that look the same to the CW gate:

- a **burst** (7c: a run of PnP solutions with a 5-16% range error): the measurement is wrong. The frames
  also fail the MEKF's *coasting* position prediction, so both filters coast and nobody restarts.
- the **CW EKF is wrong** (the 7b lock-out case): the frames agree with the MEKF's coasting prediction.
  After `restart_after` such frames the CW EKF is restarted on the MEKF position.

While the flag is set the CW EKF is the arbiter: it sees every solved frame, and the MEKF uses a frame's
position rows only if the CW EKF accepted it (the attitude rows always), so a burst cannot pull the MEKF
position while the MEKF cannot drift away from the frames that agree with the dynamics. The flag clears
after `clear_after` frames accepted by the CW EKF. (Revision 3: the first version needed frames accepted
by both filters and kept all MEKF position updates out; on a synthetic run the MEKF then drifted, rejected,
and the flag never cleared.) Pure functions on numpy arrays; the MEKF maths is filter/mekf_gm.py's with a row subset.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from filter import mekf
from filter.mekf_gm import GM_STATE_SIZE, GmState, measurement_matrix

FloatArray = NDArray[np.float64]
ATTITUDE_ROWS = np.arange(3)
POSITION_ROWS = np.arange(3, 6)
GATE_99_3_DOF = 11.3449
RESTART_MODES = ("mekf", "keep_velocity", "none")
RECENT = 20  # 7e 3.3: the streak restart lands on the median of this many solved frames


@dataclass
class Disagreement:
    """The flag's state across frames."""

    active: bool = False
    agreeing_with_mekf: int = 0  # flagged frames consistent with the MEKF's coasting prediction
    accepted_by_cw: int = 0  # frames the CW EKF accepted since the flag was set
    flagged_frames: int = 0
    restarts: int = 0
    input_error: float = 0.0  # 7e 3.2: the velocity error the thrust input could have built since the flag was set (m/s)
    streak: int = 0  # 7e 3.3: solved frames in a row that the CW EKF did not accept
    streak_input_error: float = 0.0  # the same over the streak (m/s)
    recent_rho: list = field(default_factory=list)  # the last solved frames' positions in H (at most RECENT)
    streak_restart_times: list = field(default_factory=list)
    inconsistent: bool = False  # 7e 3.3: more streak restarts than the limit allows (abort)


@dataclass(frozen=True)
class Settings:
    """Thresholds of the rule (configs/gnc/nav.yaml: fdir and cw_ekf). The defaults are 7d's behaviour."""

    clear_after: int = 10
    restart_after: int = 20
    coasting_gate: float = GATE_99_3_DOF
    restart_mode: str = "mekf"  # 7e 3.3: 'mekf' (7d), 'keep_velocity' (V1) or 'none' (V2)
    streak_frames: int | None = None  # 7e 3.3: V2's rejection-streak restart; None: no streak restart
    streak_limit: tuple[int, float] = (3, 300.0)  # more than this many streak restarts within this many seconds: inconsistent
    input_error_fraction: float = 0.035  # 7e 3.2: eps_u, the thrust input's relative error
    input_bias: float = 0.0  # 7e 3.4: the input's residual bias while thrusters fire (m/s^2; the accelerometer's, variant A)

    def __post_init__(self) -> None:
        if self.restart_mode not in RESTART_MODES:
            raise ValueError(f"restart_mode must be one of {RESTART_MODES}, not {self.restart_mode!r}")
        if self.streak_frames is not None and self.streak_frames < 1:
            raise ValueError("streak_frames must be >= 1 or None")


def update_rows(state: GmState, y: FloatArray, fraction: float, measurement_covariance: FloatArray, rows: NDArray[np.int_]) -> GmState:
    """Return the state after a measurement that uses only `rows` of the 6 pose rows (Joseph form).

    With all six rows this is filter/mekf_gm.update.
    """
    h = measurement_matrix()[rows]
    white = (1.0 - fraction) * measurement_covariance[np.ix_(rows, rows)]
    s = h @ state.covariance @ h.T + white
    gain = np.linalg.solve(s, h @ state.covariance).T
    correction = gain @ y[rows]
    factor = np.eye(GM_STATE_SIZE) - gain @ h
    covariance = factor @ state.covariance @ factor.T + gain @ white @ gain.T
    return GmState(
        mekf.apply_rotation(state.beta, correction[mekf.ALPHA]),
        state.omega + correction[mekf.OMEGA],
        state.r + correction[mekf.POSITION],
        state.v + correction[mekf.VELOCITY],
        state.error + correction[12:18],
        0.5 * (covariance + covariance.T),
    )


def rows_nis(state: GmState, y: FloatArray, fraction: float, measurement_covariance: FloatArray, rows: NDArray[np.int_]) -> float:
    """Return the NIS of a subset of the innovation's rows against the predicted state."""
    h = measurement_matrix()[rows]
    s = h @ state.covariance @ h.T + (1.0 - fraction) * measurement_covariance[np.ix_(rows, rows)]
    return float(y[rows] @ np.linalg.solve(s, y[rows]))


def position_update_allowed(flag: Disagreement, cw_accepted: bool) -> bool:
    """Return whether the MEKF may use this frame's position rows: always without the flag, and while it
    is set only if the CW EKF accepted the frame."""
    return (not flag.active) or cw_accepted


def record(flag: Disagreement, settings: Settings, mekf_accepted: bool, cw_accepted: bool, coasting_nis: float) -> str:
    """Update the flag with one measured frame; return the action: 'none', 'restart_cw' or 'cleared'.

    `coasting_nis` is the 3-dof position NIS of the frame against the MEKF's prediction (before any
    update); it is only used while the flag is set.
    """
    if not flag.active:
        if mekf_accepted and not cw_accepted:
            flag.active, flag.agreeing_with_mekf, flag.accepted_by_cw, flag.flagged_frames = True, 0, 0, 1
            flag.agreeing_with_mekf += int(coasting_nis <= settings.coasting_gate)
            flag.input_error = 0.0
        return "none"
    flag.flagged_frames += 1
    if cw_accepted:
        flag.accepted_by_cw += 1
        if flag.accepted_by_cw >= settings.clear_after:
            flag.active = False
            return "cleared"
        return "none"
    if mekf_accepted and coasting_nis <= settings.coasting_gate:
        flag.agreeing_with_mekf += 1
        if settings.restart_mode != "none" and flag.agreeing_with_mekf >= settings.restart_after:  # V2: a burst coasts, no restart
            flag.active = False
            flag.restarts += 1
            return "restart_cw"
    return "none"


def streak_step(flag: Disagreement, settings: Settings, t: float, solved_rho_h: FloatArray | None, cw_accepted: bool, input_error_dv: float) -> str:
    """Update the rejection streak with one step; return 'none', 'restart' or 'inconsistent' (7e note 3.3).

    A streak counts solved frames (a PnP solution, `solved_rho_h` its position in H) that the CW EKF did not
    accept, in a row; a frame the CW EKF accepts ends it, and steps without a solution leave it as it is.
    At `streak_frames` it restarts, unless the limit's count of streak restarts already happened within
    its window, which makes navigation inconsistent. `input_error_dv` is the step's input-error growth
    (m/s). The caller restarts on `median_recent` with `flag.streak_input_error` before calling `end_streak`.
    """
    count, window = settings.streak_limit
    flag.streak_restart_times = [s for s in flag.streak_restart_times if t - s <= window]
    flag.inconsistent = False  # a trigger, not a latch: it holds on the step the limit is hit (INIT ignores it, 7e note 13)
    if solved_rho_h is not None:
        flag.recent_rho = (flag.recent_rho + [np.asarray(solved_rho_h, dtype=float)])[-RECENT:]
    if cw_accepted:
        end_streak(flag)
        return "none"
    if flag.streak > 0:
        flag.streak_input_error += input_error_dv
    if solved_rho_h is not None:
        flag.streak += 1
    if settings.streak_frames is None or flag.streak < settings.streak_frames:
        return "none"
    if len(flag.streak_restart_times) >= count:
        flag.inconsistent = True
        return "inconsistent"
    flag.streak_restart_times.append(t)
    return "restart"


def input_error_step(settings: Settings, u_h: FloatArray, firing: bool, dt: float) -> float:
    """Return one step's growth of the velocity error the thrust input can build (7e note 3.2, 3.4), m/s."""
    return (settings.input_error_fraction * float(np.linalg.norm(u_h)) + (settings.input_bias if firing else 0.0)) * dt


def end_streak(flag: Disagreement) -> None:
    """Reset the streak counter and its input error."""
    flag.streak, flag.streak_input_error = 0, 0.0


def median_recent(flag: Disagreement) -> FloatArray:
    """Return the per-axis median of the recent solved frames' positions in H."""
    return np.median(np.array(flag.recent_rho), axis=0)


def filters_with_fdir(nav: Any, truth: Any, meas: Any, dcm_hc: FloatArray, u_h: FloatArray,
                      a_c: FloatArray, r_now: FloatArray) -> tuple[bool, bool, float, float, bool, bool]:
    """Run both filters with the 7d disagreement flag (docs/gnc_7d_design.md, 4.1); return (MEKF accepted,
    CW accepted, MEKF NIS, CW NIS, disputed, usable for the mode manager).

    Order: the MEKF is propagated and gated; the CW EKF sees the frame if the MEKF gate passed; the flag
    is updated from both verdicts and the frame's position NIS against the MEKF's coasting prediction;
    then the MEKF is updated with all rows, or with the attitude rows only while the filters disagree.
    A 'restart_cw' verdict (the CW EKF is the wrong one) restarts it on the MEKF position. `nav` is a
    gnc.navigation.Navigator (imported at call time: navigation imports this module).
    """
    from filter import mekf_gm  # noqa: PLC0415
    from gnc import cpp_nav, cw_ekf  # noqa: PLC0415
    from gnc.navigation import count, variant  # noqa: PLC0415

    cpp = nav.backend == "cpp"  # 7e note 5: the filter maths in C++; the gates, the flag and the restarts stay here

    q_omega, euler = variant(nav, nav.operational_euler, truth)
    if euler is None:
        predicted = cpp_nav.gm_propagate(nav.mekf_state, nav.dt, q_omega, nav.q_v_mekf, nav.tau_mekf, nav.fraction_mekf, r_now, a_c) if cpp \
            else mekf_gm.propagate(nav.mekf_state, nav.dt, q_omega, nav.q_v_mekf, nav.tau_mekf, nav.fraction_mekf, r_now, a_c)
    else:
        predicted = cpp_nav.gm_propagate(nav.mekf_state, nav.dt, q_omega, nav.q_v_mekf, nav.tau_mekf, nav.fraction_mekf, r_now, a_c, euler) if cpp \
            else mekf_gm.propagate_euler(nav.mekf_state, nav.dt, q_omega, nav.q_v_mekf, nav.tau_mekf, nav.fraction_mekf, r_now, *euler, a_c)
    if nav.shadow_state is not None:
        q_shadow, euler_shadow = variant(nav, not nav.operational_euler, truth)
        nav.shadow_state = (cpp_nav.gm_filter_step if cpp else mekf_gm.filter_step)(nav.shadow_state, nav.dt, q_shadow, nav.q_v_mekf, nav.tau_mekf, nav.fraction_mekf, r_now,
                                               meas.beta_BC, meas.r_C, nav.gate_mekf, acceleration=a_c, euler=euler_shadow)[0]
    accepted, nis_mekf, coasting_nis, y = False, float("nan"), float("nan"), None
    if meas.valid:
        y = mekf_gm.innovation(predicted, meas.beta_BC, meas.r_C)
        nis_mekf = mekf.normalised_innovation(y, mekf_gm.innovation_covariance(predicted, nav.fraction_mekf, r_now))
        accepted = nis_mekf <= nav.gate_mekf
        if not accepted and nav.flip_factor > 0.0:
            alternative = flip_hypothesis(nav, predicted, meas)
            if alternative is not None:
                y_alt = mekf_gm.innovation(predicted, alternative.beta_BC, alternative.r_C)
                nis_alt = mekf.normalised_innovation(y_alt, mekf_gm.innovation_covariance(predicted, nav.fraction_mekf, alternative.covariance))
                if nis_alt <= nav.gate_mekf:
                    meas, r_now, y, nis_mekf, accepted = alternative, alternative.covariance, y_alt, nis_alt, True
                    count(nav, "flip_recovered")
        coasting_nis = rows_nis(predicted, y, nav.fraction_mekf, r_now, POSITION_ROWS)
        nav.last_r = meas.covariance
        if meas.kind != "ok":
            count(nav, f"gross_{'rejected' if not accepted else 'accepted'}_{meas.kind}")
    r_h = dcm_hc @ nav.last_r[3:, 3:] @ dcm_hc.T
    z = -dcm_hc @ meas.r_C if (meas.valid and (accepted or nav.disagreement.active)) else None  # flagged: the CW EKF arbitrates
    degraded = None
    if not meas.valid and nav.degraded_enabled:
        degraded = degraded_position(nav, predicted)
        if degraded is not None:  # 4.2: 4-5 confident keypoints, position from the MEKF attitude, to the CW EKF only
            z, r_h = -dcm_hc @ degraded[0], dcm_hc @ degraded[1] @ dcm_hc.T
            count(nav, "degraded_frames")
    b = cw_ekf.bias_column(dcm_hc, float(np.linalg.norm(nav.cw_state.rho)))
    cw_result = (cpp_nav.cw_filter_step if cpp else cw_ekf.filter_step)(nav.cw_state, nav.n, nav.dt, u_h, nav.q_v_cw, nav.tau_cw, nav.fraction_cw, r_h, z, nav.gate_cw, b)
    nav.cw_state, nis_cw, cw_accepted = cw_result.state, cw_result.nis, cw_result.accepted
    nav.replay = {"z_H": z if z is not None else np.full(3, np.nan), "r_H": r_h, "u_H": u_h, "b_H": b, "degraded": degraded is not None,
                  "mekf_in": np.r_[r_now[np.triu_indices(6)], a_c, euler[2] if euler is not None else nav.dcm_CA @ truth.omega_AN]}
    action = record(nav.disagreement, nav.fdir, accepted, cw_accepted, coasting_nis) if z is not None else "none"
    nav.full_update = False
    if accepted:
        rows = np.arange(6) if position_update_allowed(nav.disagreement, cw_accepted) else ATTITUDE_ROWS
        nav.full_update = len(rows) == 6  # 7f GNC-FDIR-06: the NIS window may take only these frames
        predicted = update_rows(predicted, y, nav.fraction_mekf, r_now, rows) if len(rows) < 6 else mekf_gm.update(predicted, y, nav.fraction_mekf, r_now)
    nav.mekf_state = predicted
    if z is not None and accepted and not cw_accepted:
        count(nav, "cw_only_rejections")
    flag, settings = nav.disagreement, nav.fdir
    error_dv = input_error_step(settings, u_h, nav.firing, nav.dt)
    if flag.active:
        flag.input_error += error_dv
    if action == "restart_cw":
        restart_rho = -dcm_hc @ nav.mekf_state.r
        if settings.restart_mode == "keep_velocity":  # 7e V1: the position moves, the velocity stays (note 3.2)
            nav.cw_state = cw_ekf.restart_position(nav.cw_state, restart_rho, r_h, nav.fraction_cw, flag.input_error, nav.sigma_bias, b)
        else:
            nav.cw_state = cw_ekf.initialise(restart_rho, nav.cw_state.v.copy(), r_h, nav.fraction_cw, nav.sigma_v0_cw, nav.sigma_bias, b)
        nav.replay["restart_rho_H"] = restart_rho
        count(nav, "cw_restarts")
        end_streak(flag)
    streak_restart = False
    if settings.streak_frames is not None:
        solved = -dcm_hc @ meas.r_C if meas.valid else None
        verdict = streak_step(flag, settings, truth.t, solved, cw_accepted, error_dv)
        if verdict == "restart":  # 7e V2: position-only on the recent frames' median (note 3.3)
            restart_rho = median_recent(flag)
            nav.cw_state = cw_ekf.restart_position(nav.cw_state, restart_rho, r_h, nav.fraction_cw, flag.streak_input_error, nav.sigma_bias, b)
            nav.replay["restart_rho_H"] = restart_rho
            count(nav, "streak_restarts")
            end_streak(flag)
            streak_restart = True
        elif verdict == "inconsistent":
            count(nav, "inconsistent")
    if flag.active:
        count(nav, "disputed_frames" if accepted and not cw_accepted else "flagged_frames")
    disputed = bool(accepted and flag.active and not cw_accepted)
    usable = bool(accepted or (z is not None and cw_accepted) or streak_restart)  # while flagged the CW EKF's acceptance counts
    return accepted, cw_accepted, nis_mekf, nis_cw, disputed, usable


def search_step(nav: Any, t: float, meas: Any, dcm_hc: FloatArray, u_h: FloatArray) -> None:
    """V2's streak rule while the MEKF searches (7e note 13): a solved frame counts if it fails the CW EKF's
    gate (the CW EKF only coasts here, so its gate is applied as the guarded restart applies it); one that
    passes ends the streak. At N the CW EKF restarts position-only on the recent frames' median, so the
    guarded MEKF restart (7d note 18) can find frames its gate accepts. `nav` is a gnc.navigation.Navigator."""
    settings, flag = nav.fdir, nav.disagreement
    if settings is None or settings.streak_frames is None or nav.cw_state is None:
        return
    from gnc import cw_ekf  # noqa: PLC0415
    from gnc.navigation import count  # noqa: PLC0415

    solved = -dcm_hc @ meas.r_C if meas.valid else None
    r_h = dcm_hc @ nav.last_r[3:, 3:] @ dcm_hc.T
    b = cw_ekf.bias_column(dcm_hc, float(np.linalg.norm(nav.cw_state.rho)))
    gate_passed = False
    if solved is not None:  # the CW EKF takes no frame in the search; a frame its gate would accept ends the streak
        gate_passed, _ = restart_agrees(nav.cw_state, solved, dcm_hc @ meas.covariance[3:, 3:] @ dcm_hc.T, nav.fraction_cw, b, nav.gate_cw)
    verdict = streak_step(flag, settings, t, solved, gate_passed, input_error_step(settings, u_h, nav.firing, nav.dt))
    if verdict == "restart":
        rho = median_recent(flag)
        nav.cw_state = cw_ekf.restart_position(nav.cw_state, rho, r_h, nav.fraction_cw, flag.streak_input_error, nav.sigma_bias, b)
        nav.replay["restart_rho_H"] = rho
        count(nav, "streak_restarts")
        end_streak(flag)
    elif verdict == "inconsistent":
        count(nav, "inconsistent")


def restart_agrees(cw_state: Any, rho_h: FloatArray, r_h: FloatArray, fraction: float, bias_col: FloatArray, gate: float) -> tuple[bool, float]:
    """Return whether a start-up frame may restart the MEKF (7d note 18, item 1), and its CW NIS.

    The frame's position in H must pass the CW EKF's 3-dof gate against the CW EKF's coasted
    prediction, with the innovation covariance the CW EKF's own gate uses (H P H^T + (1 - f) R_H). A burst or fault
    that disagrees with the coasted estimate cannot restart the MEKF, so it cannot be adopted.
    """
    from gnc import cw_ekf  # noqa: PLC0415

    y = cw_ekf.innovation(cw_state, rho_h, bias_col)
    nis = cw_ekf.normalised_innovation(y, cw_ekf.innovation_covariance(cw_state, fraction, r_h, bias_col))
    return bool(nis <= gate), float(nis)


def flip_hypothesis(nav: Any, predicted: GmState, meas: Any) -> Any:
    """Return the second PnP hypothesis of a rejected rendered frame (7d note 4.3), or None.

    The frozen LM is started from the filter's predicted pose on the frozen inlier set; the result is a
    candidate only if its reprojection RMS is within `flip_factor` of the original solution's (both on
    the same inliers, the original's floored at 0.5 px), so the image itself must support it.
    """
    if nav.camera is None:
        return None
    from gnc import measurement_model, perception, pnp_degraded  # noqa: PLC0415
    from pose.attitude import beta_to_dcm, dcm_to_beta  # noqa: PLC0415
    from pose.pnp_ransac import pose_covariance, unit_covariance  # noqa: PLC0415

    record = nav.camera.last
    if record.uv is None or record.inliers is None or record.inliers.sum() < 4:
        return None
    k = perception.renderer(nav.camera.render_cfg).k_matrix
    points, uv = nav.camera.points_b[record.inliers], record.uv[record.inliers]
    rms_original = pnp_degraded.reprojection_rms(points, uv, k, beta_to_dcm(meas.beta_BC), meas.r_C)
    dcm_alt, r_alt, rms_alt = pnp_degraded.seeded_refine(nav.camera.points_b, record.uv, k, record.inliers, beta_to_dcm(predicted.beta), predicted.r)
    if not np.isfinite(rms_alt) or rms_alt > nav.flip_factor * max(rms_original, 0.5) or r_alt[2] <= 0.0:
        return None
    covariance = pose_covariance(unit_covariance(points, uv, k, dcm_alt, r_alt), record.box_diagonal_px)
    covariance = perception.reported_r(nav.camera, covariance, record.back_lit)
    beta_alt = dcm_to_beta(dcm_alt)
    # For the logs: the frame's truth is the measurement less its error (exact: apply_rotation inverts), so
    # the alternative carries its own error against the truth.
    beta_true = mekf.apply_rotation(meas.beta_BC, -np.asarray(meas.true_error[:3]))
    r_true = meas.r_C - np.asarray(meas.true_error[3:])
    true_error = measurement_model.true_error(beta_true, r_true, beta_alt, r_alt)
    return measurement_model.PnpMeasurement(meas.t, beta_alt, r_alt, covariance, True, "flip", true_error, meas.keypoints_in_frame)


@dataclass
class NisWindow:
    """The 7d NIS-divergence trigger (note 4.4): the mean MEKF NIS over the last `size` measured frames
    against `bound`, and the CW EKF as it was before the window, with the known inputs since then, so the
    abort burn can use an estimate the divergence has not touched."""

    size: int
    bound: float
    nis: list[float] = field(default_factory=list)
    snapshots: list[Any] = field(default_factory=list)  # (CwState, u_H) per step, oldest first
    diverged: bool = False


NIS_WINDOW_INPUTS = ("accepted", "full_update")


def nis_window_value(mode: str, nis: float, accepted: bool, full_update: bool) -> float:
    """Return the MEKF NIS the window records for one step, NaN for a step it skips. 'accepted' (7d note 18
    item 3) takes every accepted frame; 'full_update' (7f GNC-FDIR-06) only frames whose six rows updated
    the MEKF, so a frame used for attitude only cannot trigger it."""
    if mode not in NIS_WINDOW_INPUTS:
        raise ValueError(f"fdir.nis_window_input must be one of {NIS_WINDOW_INPUTS}, not {mode!r}")
    used = accepted if mode == "accepted" else (accepted and full_update)
    return float(nis) if used else float("nan")


def nis_window_step(window: NisWindow, nis: float, cw_state: Any, u_h: FloatArray) -> bool:
    """Record one step (nis NaN without a measurement); return True on the step the mean first exceeds the bound."""
    window.snapshots.append((cw_state, np.asarray(u_h, dtype=float).copy()))
    if len(window.snapshots) > window.size + 1:
        window.snapshots.pop(0)
    if np.isfinite(nis):
        window.nis.append(float(nis))
        if len(window.nis) > window.size:
            window.nis.pop(0)
    if window.diverged or len(window.nis) < window.size:
        return False
    window.diverged = float(np.mean(window.nis)) > window.bound
    return window.diverged


def pre_window_estimate(window: NisWindow, n: float, dt: float, q_v: float, tau: float, fraction: float, r_h: FloatArray) -> Any:
    """Return the CW EKF state from before the window, coasted to now on the recorded inputs without measurements."""
    from gnc import cw_ekf  # noqa: PLC0415

    state = window.snapshots[0][0]
    for _, u_h in window.snapshots[1:]:
        state = cw_ekf.filter_step(state, n, dt, u_h, q_v, tau, fraction, r_h, None).state
    return state


def degraded_position(nav: Any, predicted: GmState) -> tuple[FloatArray, FloatArray] | None:
    """Return a frame's degraded position (r_C, R_pos) when the frozen PnP found no solution (note 4.2), or None.

    Rendered runs solve it from the frame's detections with the MEKF's predicted attitude and its
    covariance; view-field runs take the generator's draw.
    """
    if nav.view_model is not None:
        return nav.view_model.last_degraded
    record = getattr(nav.camera, "last", None) if nav.camera is not None else None
    if record is None or record.uv is None or not 4 <= record.keypoints_confident <= 5:
        return None
    from gnc import perception, pnp_degraded  # noqa: PLC0415
    from pose.attitude import beta_to_dcm  # noqa: PLC0415

    k = perception.renderer(nav.camera.render_cfg).k_matrix
    mode = perception.detector(nav.camera.detector_cfg).threshold_mode
    result = pnp_degraded.solve_position(nav.camera.points_b, record.uv, record.conf, k, record.box_diagonal_px,
                                         beta_to_dcm(predicted.beta), predicted.covariance[:3, :3], mode)
    return (result.r_c, result.covariance) if result.success else None

