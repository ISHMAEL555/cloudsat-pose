"""Pose from keypoints: EPnP inside RANSAC, then Levenberg-Marquardt refinement, numpy only.

Keypoints pass a confidence filter, RANSAC finds the largest set that agrees with an EPnP pose,
and LM refines the pose on that set. The pose is [BC] and r_C, with p_C = [CB] p_B + r_C.

The refinement and the covariance use the attitude error of Schaub & Junkins, in B:
[BC] = [I - tilde(dtheta)] [B^C], where B^ is the estimate. The state order is (dtheta, dr_C), in
radians and metres, and the measurement covariance is R = sigma_px^2 (J^T J)^-1, with sigma_px
proportional to the predicted box's diagonal.

Pixels are OpenCV pixels, so model outputs must already have had 0.5 px subtracted.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pose.camera import body_to_camera, project_points

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

CONF_GATE = 0.5
FIXED_THRESHOLD_PX = 5.0
ADAPTIVE_BBOX_FRACTION = 0.02
FIXED = "fixed"
ADAPTIVE = "adaptive"
# Chosen on the val split: see docs/pnp_eval.md.
DEFAULT_MODE = ADAPTIVE
DEFAULT_MIN_INLIERS = 6
# The R calibration, fitted on the val split by pose/calibrate_r.py: see docs/pnp_eval.md.
SIGMA_PX_PER_DIAGONAL = 0.01660
ATTITUDE_SCALE = 1.087
POSITION_SCALE = 0.804
SAMPLE_SIZE = 5  # One more than EPnP's minimum, because four noisy points give poor hypotheses.
MAX_ITERATIONS = 200
RANSAC_CONFIDENCE = 0.999
# Below this ratio of the smallest to the largest singular value, a sample counts as coplanar. The
# panel tips are exactly coplanar, and EPnP's general solution needs points that are not.
MIN_PLANARITY_RATIO = 0.02
LM_ITERATIONS = 20
LM_STEP_TOLERANCE = 1e-10
# The control-point pairs whose distances EPnP preserves.
PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
GAUSS_NEWTON_ITERATIONS = 5


@dataclass
class PnpResult:
    """The outcome for one image. A failed result holds only reason and the masks."""

    success: bool
    reason: str
    threshold_px: float
    candidates: BoolArray
    inliers: BoolArray
    dcm_bc: FloatArray | None = None
    r_c: FloatArray | None = None
    covariance: FloatArray | None = None
    unit_covariance: FloatArray | None = None


def threshold_px(mode: str, bbox_diagonal_px: float) -> float:
    """Return the RANSAC inlier threshold: fixed, or growing with the satellite's image size."""
    if mode == FIXED:
        return FIXED_THRESHOLD_PX
    if mode == ADAPTIVE:
        return max(FIXED_THRESHOLD_PX, ADAPTIVE_BBOX_FRACTION * bbox_diagonal_px)
    raise ValueError(f"Unknown threshold mode {mode}")


def skew(vector: FloatArray) -> FloatArray:
    """Return the cross-product matrix tilde(v)."""
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def rotation_matrix(theta: FloatArray) -> FloatArray:
    """Return exp(tilde(theta)) with Rodrigues' formula."""
    angle = np.linalg.norm(theta)
    tilde = skew(theta)
    if angle < 1e-8:
        return np.eye(3) + tilde + 0.5 * tilde @ tilde
    return np.eye(3) + np.sin(angle) / angle * tilde + (1.0 - np.cos(angle)) / angle**2 * tilde @ tilde


def reprojection_errors(
    points_b: FloatArray, uv: FloatArray, k: FloatArray, dcm_bc: FloatArray, r_c: FloatArray
) -> FloatArray:
    """Return each point's pixel distance from its projection; infinite if behind the camera."""
    points_c = body_to_camera(points_b, dcm_bc, r_c)
    if (points_c[:, 2] <= 0.0).any():
        return np.full(len(points_b), np.inf)
    return np.linalg.norm(project_points(k, points_c) - uv, axis=1)


def is_degenerate(points: FloatArray) -> bool:
    """Return whether points are too close to a plane or a line for EPnP."""
    singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    return bool(singular[2] < MIN_PLANARITY_RATIO * singular[0])


def control_points(points_b: FloatArray) -> FloatArray:
    """Return EPnP's four control points: the centroid and one along each principal axis."""
    centroid = points_b.mean(axis=0)
    centred = points_b - centroid
    values, vectors = np.linalg.eigh(centred.T @ centred / len(points_b))
    return np.vstack((centroid, centroid + (np.sqrt(np.maximum(values, 0.0)) * vectors).T))


def barycentric(points_b: FloatArray, control: FloatArray) -> FloatArray:
    """Return each point's weights on the control points, shape (n, 4), summing to one."""
    weights = (points_b - control[0]) @ np.linalg.inv(control[1:] - control[0])
    return np.column_stack((1.0 - weights.sum(axis=1), weights))


def measurement_matrix(alphas: FloatArray, normalised: FloatArray) -> FloatArray:
    """Return EPnP's matrix M, for which M x = 0 with x the control points in C."""
    rows = np.zeros((2 * len(alphas), 12))
    rows[0::2, 0::3] = alphas
    rows[1::2, 1::3] = alphas
    rows[0::2, 2::3] = -alphas * normalised[:, :1]
    rows[1::2, 2::3] = -alphas * normalised[:, 1:]
    return rows


def beta_products(beta: FloatArray) -> FloatArray:
    """Return the ten products of beta, in the order that distance_system's columns use."""
    b0, b1, b2, b3 = beta
    return np.array([b0 * b0, b0 * b1, b1 * b1, b0 * b2, b1 * b2, b2 * b2, b0 * b3, b1 * b3, b2 * b3, b3 * b3])


def distance_system(null_vectors: FloatArray, control: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return L and rho, for which L beta_products(beta) = rho preserves control-point distances."""
    system, rho = [], []
    for a, b in PAIRS:
        d = null_vectors[:, a] - null_vectors[:, b]
        system.append(
            [
                d[0] @ d[0],
                2.0 * d[0] @ d[1],
                d[1] @ d[1],
                2.0 * d[0] @ d[2],
                2.0 * d[1] @ d[2],
                d[2] @ d[2],
                2.0 * d[0] @ d[3],
                2.0 * d[1] @ d[3],
                2.0 * d[2] @ d[3],
                d[3] @ d[3],
            ]
        )
        rho.append(np.sum((control[a] - control[b]) ** 2))
    return np.array(system), np.array(rho)


def signed_roots(x_00: float, x_01: float, x_11: float) -> tuple[float, float]:
    """Return (b0, b1) from estimates of b0^2, b0 b1 and b1^2, which share a sign if noiseless."""
    sign = -1.0 if x_00 < 0.0 else 1.0
    b0 = np.sqrt(abs(x_00))
    b1 = np.sqrt(sign * x_11) if sign * x_11 > 0.0 else 0.0
    return (-b0 if sign * x_01 < 0.0 else b0), b1


def beta_starts(system: FloatArray, rho: FloatArray) -> list[FloatArray]:
    """Return EPnP's three linearised estimates of beta, for one, two and three null vectors."""

    def solve(columns: list[int]) -> FloatArray:
        return np.linalg.lstsq(system[:, columns], rho, rcond=None)[0]

    x = solve([0, 1, 3, 6])
    sign = -1.0 if x[0] < 0.0 else 1.0
    b0 = np.sqrt(abs(x[0]))
    starts = [np.array([b0, sign * x[1] / b0, sign * x[2] / b0, sign * x[3] / b0]) if b0 > 0.0 else np.zeros(4)]
    x = solve([0, 1, 2])
    starts.append(np.array([*signed_roots(x[0], x[1], x[2]), 0.0, 0.0]))
    x = solve([0, 1, 2, 3, 4])
    b0, b1 = signed_roots(x[0], x[1], x[2])
    starts.append(np.array([b0, b1, x[3] / b0 if b0 != 0.0 else 0.0, 0.0]))
    return starts


def refine_beta(beta: FloatArray, system: FloatArray, rho: FloatArray) -> FloatArray:
    """Improve beta with Gauss-Newton on the control-point distances."""
    for _ in range(GAUSS_NEWTON_ITERATIONS):
        b0, b1, b2, b3 = beta
        derivative = np.array(
            [
                [2 * b0, b1, 0.0, b2, 0.0, 0.0, b3, 0.0, 0.0, 0.0],
                [0.0, b0, 2 * b1, 0.0, b2, 0.0, 0.0, b3, 0.0, 0.0],
                [0.0, 0.0, 0.0, b0, b1, 2 * b2, 0.0, 0.0, b3, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, b0, b1, b2, 2 * b3],
            ]
        )
        beta = beta + np.linalg.lstsq(system @ derivative.T, rho - system @ beta_products(beta), rcond=None)[0]
    return beta


def pose_from_points(points_b: FloatArray, points_c: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the [BC] and r_C that best map points_b onto points_c (Kabsch)."""
    if points_c[:, 2].mean() < 0.0:
        points_c = -points_c
    centre_b, centre_c = points_b.mean(axis=0), points_c.mean(axis=0)
    u, _, vt = np.linalg.svd((points_c - centre_c).T @ (points_b - centre_b))
    dcm_cb = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    return dcm_cb.T, centre_c - dcm_cb @ centre_b


def epnp(points_b: FloatArray, uv: FloatArray, k: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the [BC] and r_C of EPnP (Lepetit et al., 2009); points must not be coplanar."""
    normalised = (uv - k[:2, 2]) / np.diag(k)[:2]
    control = control_points(points_b)
    alphas = barycentric(points_b, control)
    matrix = measurement_matrix(alphas, normalised)
    vectors = np.linalg.eigh(matrix.T @ matrix)[1]
    null_vectors = vectors[:, :4].T.reshape(4, 4, 3)
    system, rho = distance_system(null_vectors, control)
    best, best_error = None, np.inf
    for start in beta_starts(system, rho):
        beta = refine_beta(start, system, rho)
        points_c = alphas @ np.tensordot(beta, null_vectors, axes=1)
        dcm_bc, r_c = pose_from_points(points_b, points_c)
        error = reprojection_errors(points_b, uv, k, dcm_bc, r_c).sum()
        if best is None or error < best_error:
            best, best_error = (dcm_bc, r_c), error
    return best


def residuals_and_jacobian(
    points_b: FloatArray, uv: FloatArray, k: FloatArray, dcm_bc: FloatArray, r_c: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Return the pixel residuals (projected - measured) and their Jacobian in (dtheta, dr_C)."""
    points_c = body_to_camera(points_b, dcm_bc, r_c)
    residuals = (project_points(k, points_c) - uv).ravel()
    jacobian = np.zeros((residuals.size, 6))
    for i, (point_b, (x, y, z)) in enumerate(zip(points_b, points_c)):
        projection = np.array(
            [[k[0, 0] / z, 0.0, -k[0, 0] * x / z**2], [0.0, k[1, 1] / z, -k[1, 1] * y / z**2]]
        )
        jacobian[2 * i : 2 * i + 2, :3] = projection @ (-dcm_bc.T @ skew(point_b))
        jacobian[2 * i : 2 * i + 2, 3:] = projection
    return residuals, jacobian


def apply_update(dcm_bc: FloatArray, r_c: FloatArray, step: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the pose after a step in (dtheta, dr_C)."""
    return rotation_matrix(-step[:3]) @ dcm_bc, r_c + step[3:]


def refine_pose(
    points_b: FloatArray, uv: FloatArray, k: FloatArray, dcm_bc: FloatArray, r_c: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Refine a pose with Levenberg-Marquardt on the pixel residuals."""
    damping = 1e-3
    residuals, jacobian = residuals_and_jacobian(points_b, uv, k, dcm_bc, r_c)
    cost = residuals @ residuals
    for _ in range(LM_ITERATIONS):
        normal = jacobian.T @ jacobian
        step = np.linalg.solve(normal + damping * np.diag(np.diag(normal)), -jacobian.T @ residuals)
        new_dcm, new_r = apply_update(dcm_bc, r_c, step)
        new_residuals, new_jacobian = residuals_and_jacobian(points_b, uv, k, new_dcm, new_r)
        new_cost = new_residuals @ new_residuals
        if new_cost < cost:
            dcm_bc, r_c, residuals, jacobian, cost = new_dcm, new_r, new_residuals, new_jacobian, new_cost
            damping = max(damping / 10.0, 1e-9)
        else:
            damping *= 10.0
        if np.linalg.norm(step) < LM_STEP_TOLERANCE:
            break
    return dcm_bc, r_c


def unit_covariance(
    points_b: FloatArray, uv: FloatArray, k: FloatArray, dcm_bc: FloatArray, r_c: FloatArray
) -> FloatArray:
    """Return (J^T J)^-1, the geometry of the pose covariance for a noise of 1 px."""
    _, jacobian = residuals_and_jacobian(points_b, uv, k, dcm_bc, r_c)
    return np.linalg.pinv(jacobian.T @ jacobian)


def scale_blocks(covariance: FloatArray, attitude_scale: float, position_scale: float) -> FloatArray:
    """Return D C D with D = diag(attitude_scale I, position_scale I), which keeps the correlations."""
    scales = np.r_[np.full(3, attitude_scale), np.full(3, position_scale)]
    return covariance * np.outer(scales, scales)


def pose_covariance(
    unit: FloatArray,
    bbox_diagonal_px: float,
    sigma_fraction: float = SIGMA_PX_PER_DIAGONAL,
    attitude_scale: float = ATTITUDE_SCALE,
    position_scale: float = POSITION_SCALE,
) -> FloatArray:
    """Return the calibrated R = sigma_px^2 (J^T J)^-1, with sigma_px = a * bbox diagonal."""
    return scale_blocks((sigma_fraction * bbox_diagonal_px) ** 2 * unit, attitude_scale, position_scale)


def pose_error(dcm_true: FloatArray, r_true: FloatArray, dcm_bc: FloatArray, r_c: FloatArray) -> FloatArray:
    """Return the error state (dtheta, dr_C) of an estimate, to first order in dtheta."""
    tilde = np.eye(3) - dcm_true @ dcm_bc.T
    return np.r_[tilde[2, 1], tilde[0, 2], tilde[1, 0], r_true - r_c]


def nees(
    dcm_true: FloatArray, r_true: FloatArray, dcm_bc: FloatArray, r_c: FloatArray, covariance: FloatArray
) -> float:
    """Return the normalised estimation error squared of a pose: about 6 if R is honest."""
    error = pose_error(dcm_true, r_true, dcm_bc, r_c)
    return float(error @ np.linalg.pinv(covariance) @ error)


def iterations_needed(inlier_fraction: float) -> float:
    """Return the RANSAC iterations that find an all-inlier sample at RANSAC_CONFIDENCE."""
    clean = inlier_fraction**SAMPLE_SIZE
    if clean >= 1.0:
        return 0.0
    if clean <= 0.0:
        return float(MAX_ITERATIONS)
    return float(np.log(1.0 - RANSAC_CONFIDENCE) / np.log(1.0 - clean))


def ransac_consensus(
    points_b: FloatArray, uv: FloatArray, k: FloatArray, threshold: float, rng: np.random.Generator
) -> BoolArray | None:
    """Return the inlier mask of the best EPnP hypothesis, or None if there was none."""
    best_mask, best_count, best_cost = None, 0, np.inf
    needed, iteration = float(MAX_ITERATIONS), 0
    while iteration < min(needed, MAX_ITERATIONS):
        iteration += 1
        sample = rng.choice(len(points_b), SAMPLE_SIZE, replace=False)
        if is_degenerate(points_b[sample]):
            continue
        errors = reprojection_errors(points_b, uv, k, *epnp(points_b[sample], uv[sample], k))
        mask = errors <= threshold
        count = int(mask.sum())
        cost = float((errors[mask] ** 2).sum())
        if count > best_count or (count == best_count and cost < best_cost):
            best_mask, best_count, best_cost = mask, count, cost
            needed = iterations_needed(best_count / len(points_b))
    return best_mask


def solve_pose(
    points_b: FloatArray,
    uv: FloatArray,
    conf: FloatArray,
    k: FloatArray,
    bbox_diagonal_px: float,
    mode: str,
    min_inliers: int,
    rng: np.random.Generator,
) -> PnpResult:
    """Estimate the pose of one image from all its keypoints and their confidences."""
    threshold = threshold_px(mode, bbox_diagonal_px)
    candidates = conf > CONF_GATE
    inliers = np.zeros(len(points_b), dtype=bool)

    def failed(reason: str) -> PnpResult:
        return PnpResult(False, reason, threshold, candidates, inliers)

    index = np.flatnonzero(candidates)
    if index.size < max(SAMPLE_SIZE, min_inliers):
        return failed("too_few_points")
    subset_b, subset_uv = points_b[index], uv[index]
    mask = ransac_consensus(subset_b, subset_uv, k, threshold, rng)
    if mask is None or mask.sum() < min_inliers or is_degenerate(subset_b[mask]):
        return failed("no_consensus")
    dcm_bc, r_c = epnp(subset_b[mask], subset_uv[mask], k)
    dcm_bc, r_c = refine_pose(subset_b[mask], subset_uv[mask], k, dcm_bc, r_c)
    # The refined pose can gain or lose points, so the final set comes from it.
    final = reprojection_errors(subset_b, subset_uv, k, dcm_bc, r_c) <= threshold
    if final.sum() < min_inliers or is_degenerate(subset_b[final]):
        return failed("no_consensus")
    if not np.array_equal(final, mask):
        dcm_bc, r_c = refine_pose(subset_b[final], subset_uv[final], k, dcm_bc, r_c)
    inliers[index[final]] = True
    unit = unit_covariance(subset_b[final], subset_uv[final], k, dcm_bc, r_c)
    covariance = pose_covariance(unit, bbox_diagonal_px)
    return PnpResult(True, "ok", threshold, candidates, inliers, dcm_bc, r_c, covariance, unit)
