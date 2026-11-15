"""PnP helpers for 7d FDIR (docs/gnc_7d_design.md, 4.2 and 4.3); the frozen pose/ code is reused, not changed.

`solve_position`: with fewer confident keypoints than the frozen PnP needs (4-5 instead of 6), the
position is solved with the attitude taken from the filter. Each keypoint's ray gives two linear
equations [u_i]x (q_i + r) = 0 with q_i = [CB] p_i, so four points give eight equations for three
unknowns. Outliers are found by consensus over point pairs; Gauss-Newton on the pixel residuals then
refines r with the attitude held. Its covariance is
the calibrated pixel noise through the position Jacobian plus the filter's attitude covariance mapped
through the lever arms: a poor attitude gives a wide R.

`seeded_refine`: the frozen LM started from the filter's predicted pose on the frozen inlier set, the
second hypothesis for a PnP flip (4.3).
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pose.camera import body_to_camera, project_points
from pose.pnp_ransac import CONF_GATE, POSITION_SCALE, SIGMA_PX_PER_DIAGONAL, refine_pose, reprojection_errors, residuals_and_jacobian, skew, threshold_px

FloatArray = NDArray[np.float64]
GN_ITERATIONS = 10
GN_TOLERANCE_M = 1e-6


@dataclass(frozen=True)
class PositionResult:
    """A position-only solution; `covariance` is 3 x 3 in C."""

    success: bool
    reason: str
    r_c: FloatArray | None = None
    covariance: FloatArray | None = None
    inliers: NDArray[np.bool_] | None = None
    reprojection_rms_px: float = float("nan")


def linear_position(points_b: FloatArray, uv: FloatArray, k: FloatArray, dcm_bc: FloatArray) -> FloatArray:
    """Return r_C from the rays of at least two keypoints with the attitude known (least squares)."""
    rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(k).T
    rotated = body_to_camera(points_b, dcm_bc, np.zeros(3))
    rows = [skew(ray) for ray in rays]
    a = np.vstack(rows)
    b = -np.concatenate([row @ q for row, q in zip(rows, rotated, strict=True)])
    return np.linalg.lstsq(a, b, rcond=None)[0]


def refine_position(points_b: FloatArray, uv: FloatArray, k: FloatArray, dcm_bc: FloatArray, r_c: FloatArray) -> FloatArray:
    """Return r_C after Gauss-Newton on the pixel residuals with the attitude held."""
    for _ in range(GN_ITERATIONS):
        residuals, jacobian = residuals_and_jacobian(points_b, uv, k, dcm_bc, r_c)
        step = np.linalg.lstsq(jacobian[:, 3:], -residuals, rcond=None)[0]
        r_c = r_c + step
        if np.linalg.norm(step) < GN_TOLERANCE_M:
            break
    return r_c


def position_covariance(points_b: FloatArray, uv: FloatArray, k: FloatArray, dcm_bc: FloatArray, r_c: FloatArray,
                        bbox_diagonal_px: float, attitude_covariance: FloatArray) -> FloatArray:
    """Return R_pos = sigma_px^2 s_p^2 (Jp^T Jp)^-1 + M P_att M^T, with M = -(Jp^T Jp)^-1 Jp^T Ja."""
    _, jacobian = residuals_and_jacobian(points_b, uv, k, dcm_bc, r_c)
    ja, jp = jacobian[:, :3], jacobian[:, 3:]
    normal_inv = np.linalg.inv(jp.T @ jp)
    sigma_px = SIGMA_PX_PER_DIAGONAL * bbox_diagonal_px
    mapping = -normal_inv @ jp.T @ ja
    return (sigma_px * POSITION_SCALE) ** 2 * normal_inv + mapping @ attitude_covariance @ mapping.T


def attitude_pixel_sigma(points_b: FloatArray, uv: FloatArray, k: FloatArray, dcm_bc: FloatArray, r_c: FloatArray,
                         attitude_covariance: FloatArray) -> FloatArray:
    """Return, per point, the largest pixel sigma that the attitude covariance alone causes."""
    _, jacobian = residuals_and_jacobian(points_b, uv, k, dcm_bc, r_c)
    out = np.empty(len(points_b))
    for i in range(len(points_b)):
        block = jacobian[2 * i : 2 * i + 2, :3]
        out[i] = np.sqrt(np.linalg.eigvalsh(block @ attitude_covariance @ block.T)[-1])
    return out


def inlier_mask(points_b: FloatArray, uv: FloatArray, k: FloatArray, dcm_bc: FloatArray, r_c: FloatArray,
                threshold: float, attitude_covariance: FloatArray) -> NDArray[np.bool_]:
    """Return the points within the frozen threshold widened by 3 sigma of the attitude-induced pixel error."""
    widened = threshold + 3.0 * attitude_pixel_sigma(points_b, uv, k, dcm_bc, r_c, attitude_covariance)
    return reprojection_errors(points_b, uv, k, dcm_bc, r_c) <= widened


def pair_consensus(points_b: FloatArray, uv: FloatArray, k: FloatArray, dcm_bc: FloatArray, threshold: float,
                   attitude_covariance: FloatArray) -> NDArray[np.bool_]:
    """Return the largest inlier set over the positions solved from every pair of points (ties: smallest error)."""
    best, best_key = np.zeros(len(points_b), dtype=bool), (-1, 0.0)
    for i in range(len(points_b)):
        for j in range(i + 1, len(points_b)):
            r_c = linear_position(points_b[[i, j]], uv[[i, j]], k, dcm_bc)
            if r_c[2] <= 0.0:
                continue
            mask = inlier_mask(points_b, uv, k, dcm_bc, r_c, threshold, attitude_covariance)
            key = (int(mask.sum()), -float(np.sum(reprojection_errors(points_b[mask], uv[mask], k, dcm_bc, r_c))))
            if key > best_key:
                best, best_key = mask, key
    return best


def solve_position(points_b: FloatArray, uv: FloatArray, conf: FloatArray, k: FloatArray, bbox_diagonal_px: float,
                   dcm_bc: FloatArray, attitude_covariance: FloatArray, mode: str, min_points: int = 4) -> PositionResult:
    """Solve the position from the confident keypoints with the filter's attitude.

    Outliers are found by consensus over point pairs, with the frozen pixel threshold widened by the
    pixel error the attitude covariance causes (the filter's attitude is not exact, unlike the full PnP's).
    """
    candidates = conf > CONF_GATE
    if candidates.sum() < min_points:
        return PositionResult(False, "too_few_points")
    index = np.flatnonzero(candidates)
    sub_b, sub_uv = points_b[index], uv[index]
    threshold = threshold_px(mode, bbox_diagonal_px)
    keep = pair_consensus(sub_b, sub_uv, k, dcm_bc, threshold, attitude_covariance)
    if keep.sum() < min_points:
        return PositionResult(False, "no_consensus")
    r_c = refine_position(sub_b[keep], sub_uv[keep], k, dcm_bc, linear_position(sub_b[keep], sub_uv[keep], k, dcm_bc))
    if r_c[2] <= 0.0:
        return PositionResult(False, "behind_camera")
    final = inlier_mask(sub_b, sub_uv, k, dcm_bc, r_c, threshold, attitude_covariance)
    if final.sum() < min_points:
        return PositionResult(False, "no_consensus")
    if not np.array_equal(final, keep):
        keep = final
        r_c = refine_position(sub_b[keep], sub_uv[keep], k, dcm_bc, r_c)
    errors = reprojection_errors(sub_b[keep], sub_uv[keep], k, dcm_bc, r_c)
    inliers = np.zeros(len(points_b), dtype=bool)
    inliers[index[keep]] = True
    covariance = position_covariance(sub_b[keep], sub_uv[keep], k, dcm_bc, r_c, bbox_diagonal_px, attitude_covariance)
    return PositionResult(True, "ok", r_c, covariance, inliers, float(np.sqrt(np.mean(errors**2))))


def reprojection_rms(points_b: FloatArray, uv: FloatArray, k: FloatArray, dcm_bc: FloatArray, r_c: FloatArray) -> float:
    """Return the RMS pixel reprojection error of a pose on a point set."""
    return float(np.sqrt(np.mean(reprojection_errors(points_b, uv, k, dcm_bc, r_c) ** 2)))


def seeded_refine(points_b: FloatArray, uv: FloatArray, k: FloatArray, inliers: NDArray[np.bool_], dcm_pred: FloatArray,
                  r_pred: FloatArray) -> tuple[FloatArray, FloatArray, float]:
    """Return the frozen LM's pose started from the prediction on the inlier set, and its reprojection RMS."""
    dcm_bc, r_c = refine_pose(points_b[inliers], uv[inliers], k, dcm_pred, r_pred)
    return dcm_bc, r_c, reprojection_rms(points_b[inliers], uv[inliers], k, dcm_bc, r_c)


def project(points_b: FloatArray, k: FloatArray, dcm_bc: FloatArray, r_c: FloatArray) -> FloatArray:
    """Return the pixels of body points for a pose (for tests and the qualification tool)."""
    return project_points(k, body_to_camera(points_b, dcm_bc, r_c))
