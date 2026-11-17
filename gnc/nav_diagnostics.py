"""What the navigation logs per step (moved out of gnc/navigation.py in 7d to keep it under 500 lines).

`diagnostics` compares the estimate with the truth (errors, NEES, the raw measurement's error and NEES,
the viewing direction, lighting and timing) and carries the CW EKF's and, in 7d, the MEKF's replay inputs
so the tuning tools can replay the filters exactly. `nav` is a gnc.navigation.Navigator.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from filter import mekf
from gnc import lighting, measurement_model
from gnc.types import NavEstimate, TruthState
from pose.attitude import beta_to_dcm, dcm_to_beta

FloatArray = NDArray[np.float64]
Navigator = Any
MEKF_INPUTS = 27  # R upper triangle (21), known acceleration of r_C (3), omega_CN at the step's end (3)


@dataclass(frozen=True)
class NavDiagnostics:
    """What the sim logs about one navigation step; errors are estimate minus truth."""

    kind: str  # the generator's frame kind
    measured: bool
    accepted: bool  # the MEKF's gate
    cw_accepted: bool
    nis_mekf: float
    nis_cw: float
    nees_pose: float  # 6 dof: dalpha, domega, against the MEKF's covariance
    nees_trans: float  # 6 dof: drho_H, dv_H, against the CW EKF's covariance
    attitude_error_rad: float
    omega_BN_error_rad_s: FloatArray
    rho_error_H: FloatArray
    rho_error_C: FloatArray
    v_error_H: FloatArray
    v_error_C: FloatArray
    sigma_rho_H: FloatArray
    sigma_v_H: FloatArray
    initialised: bool
    restarted: bool
    keypoints_in_frame: int
    started: bool = False  # the filters were (re)initialised on this step
    z_H: FloatArray = field(default_factory=lambda: np.full(3, np.nan))  # the position offered to the CW EKF
    r_H: FloatArray = field(default_factory=lambda: np.full(6, np.nan))  # its R_H: xx, yy, zz, xy, xz, yz
    u_H: FloatArray = field(default_factory=lambda: np.full(3, np.nan))  # the known acceleration used
    b_H: FloatArray = field(default_factory=lambda: np.full(3, np.nan))  # the range-bias column
    shadow_attitude_error_rad: float = float("nan")  # the shadow MEKF: the other propagation model on the same frames
    shadow_omega_BN_error_rad_s: FloatArray = field(default_factory=lambda: np.full(3, np.nan))
    shadow_nees_pose: float = float("nan")
    meas_error: FloatArray = field(default_factory=lambda: np.full(6, np.nan))  # raw PnP error (dalpha, dr_C), measurement - truth
    raw_nees: float = float("nan")  # the raw PnP error against the R handed to the filters
    view_B: FloatArray = field(default_factory=lambda: np.full(3, np.nan))  # unit viewing direction in B (from target to camera)
    back_lit: bool = False
    eclipse: bool = False
    keypoints_confident: int = -1  # rendered frames: keypoints with confidence > 0.5 (-1 for synthetic)
    perception_ms: tuple[float, float, float, float] = (float("nan"),) * 4  # rendered: total, render, YOLO, PnP
    restart_rho_H: FloatArray = field(default_factory=lambda: np.full(3, np.nan))  # where a CW lock-out restart put rho (7c 12.2)
    mekf_in: FloatArray | None = None  # 7d FDIR runs: the MEKF's replay inputs (NaN on steps without them); None otherwise
    flag_active: bool = False  # 7d: the disagreement flag after this step
    degraded: bool = False  # 7d: a degraded position went to the CW EKF on this step


def omega_BN_estimate(estimate: NavEstimate, dcm_CA: FloatArray) -> FloatArray:
    """Return omega_BN = omega_BC + [BC][CA] omega_AN from the estimate and the known chaser rate."""
    return estimate.omega_BC + beta_to_dcm(estimate.beta_BC) @ dcm_CA @ estimate.omega_AN


def diagnostics(
    nav: Navigator,
    truth: TruthState,
    estimate: NavEstimate,
    meas: measurement_model.PnpMeasurement,
    dcm_bc_true: FloatArray,
    omega_bc_true: FloatArray,
    dcm_hc: FloatArray,
    accepted: bool,
    cw_accepted: bool,
    nis_mekf: float,
    nis_cw: float,
    restarted: bool,
) -> NavDiagnostics:
    """Compute the estimation errors and NEES of this step against the truth."""
    initialised = nav.mekf_state is not None and nav.cw_state is not None
    rho_err_h = estimate.rho_H - truth.rho_H
    v_err_h = estimate.v_H - truth.v_H
    if initialised:
        dalpha = mekf.attitude_error(dcm_to_beta(dcm_bc_true), estimate.beta_BC)  # estimate -> truth
        domega = omega_bc_true - estimate.omega_BC
        pose_err = np.concatenate((dalpha, domega))
        nees_pose = float(pose_err @ np.linalg.solve(nav.mekf_state.covariance[:6, :6], pose_err))
        trans_err = np.concatenate((rho_err_h, v_err_h))
        nees_trans = float(trans_err @ np.linalg.solve(nav.cw_state.covariance[:6, :6], trans_err))
        omega_bn_err = omega_BN_estimate(estimate, nav.dcm_CA) - truth.omega_BN
        sigma_rho = np.sqrt(np.diag(nav.cw_state.covariance[:3, :3]))
        sigma_v = np.sqrt(np.diag(nav.cw_state.covariance[3:6, 3:6]))
        attitude_error = float(np.linalg.norm(dalpha))
    else:
        nees_pose = nees_trans = float("nan")
        omega_bn_err = np.full(3, np.nan)
        sigma_rho = sigma_v = np.full(3, np.nan)
        attitude_error = float("nan")
    shadow = shadow_errors(nav, truth, dcm_bc_true, omega_bc_true) if initialised and nav.shadow_state is not None else (float("nan"), np.full(3, np.nan), float("nan"))
    frame = frame_record(nav, truth, meas, dcm_bc_true, dcm_hc)
    replay = nav.replay
    r_h = replay.get("r_H")
    r_h6 = np.array([r_h[0, 0], r_h[1, 1], r_h[2, 2], r_h[0, 1], r_h[0, 2], r_h[1, 2]]) if r_h is not None else np.full(6, np.nan)
    return NavDiagnostics(
        meas.kind, meas.valid, accepted, cw_accepted, nis_mekf, nis_cw, nees_pose, nees_trans, attitude_error, omega_bn_err,
        rho_err_h, dcm_hc.T @ rho_err_h, v_err_h, dcm_hc.T @ v_err_h, sigma_rho, sigma_v, initialised, restarted, meas.keypoints_in_frame,
        bool(replay.get("started", False)), replay.get("z_H", np.full(3, np.nan)), r_h6, replay.get("u_H", np.full(3, np.nan)),
        replay.get("b_H", np.full(3, np.nan)), *shadow, *frame,
        restart_rho_H=np.asarray(replay.get("restart_rho_H", np.full(3, np.nan)), dtype=float),
        mekf_in=np.asarray(replay.get("mekf_in", np.full(MEKF_INPUTS, np.nan)), dtype=float) if nav.fdir is not None else None,
        flag_active=bool(nav.disagreement.active) if nav.fdir is not None else False, degraded=bool(replay.get("degraded", False)),
    )


def frame_record(nav: Navigator, truth: TruthState, meas: measurement_model.PnpMeasurement, dcm_bc_true: FloatArray, dcm_hc: FloatArray) -> tuple:
    """Return the raw measurement's error, its NEES, the viewing direction in B and the lighting flags."""
    r_c_true = -dcm_hc.T @ truth.rho_H
    view_b = -dcm_bc_true @ r_c_true / np.linalg.norm(r_c_true)  # from the target towards the camera, in B
    raw_nees = float(meas.true_error @ np.linalg.solve(meas.covariance, meas.true_error)) if meas.valid else float("nan")
    if nav.camera is not None:
        last = nav.camera.last
        eclipse = lighting.in_eclipse(nav.sun, truth.t)
        timing = (1e3 * last.total_s, 1e3 * last.render_s, 1e3 * last.detect_s, 1e3 * last.pnp_s)
        return np.asarray(meas.true_error, dtype=float), raw_nees, view_b, bool(last.back_lit), bool(eclipse), int(last.keypoints_confident), timing
    return np.asarray(meas.true_error, dtype=float), raw_nees, view_b, bool(nav.model.backlit), False, -1, (float("nan"),) * 4


def shadow_errors(nav: Navigator, truth: TruthState, dcm_bc_true: FloatArray, omega_bc_true: FloatArray) -> tuple[float, FloatArray, float]:
    """Return the shadow MEKF's attitude error, omega_BN error and 6-dof pose NEES."""
    state = nav.shadow_state
    dalpha = mekf.attitude_error(dcm_to_beta(dcm_bc_true), state.beta)
    pose_err = np.concatenate((dalpha, omega_bc_true - state.omega))
    nees = float(pose_err @ np.linalg.solve(state.covariance[:6, :6], pose_err))
    omega_bn = state.omega + beta_to_dcm(state.beta) @ nav.dcm_CA @ truth.omega_AN
    return float(np.linalg.norm(dalpha)), omega_bn - truth.omega_BN, nees
