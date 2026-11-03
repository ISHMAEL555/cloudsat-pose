"""Tests for EPnP, RANSAC, the LM refinement and the covariance."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pose import pnp_ransac as p
from pose.attitude import beta_to_dcm, random_beta
from pose.camera import body_to_camera, intrinsics_from_blender, project_points

ROOT = Path(__file__).resolve().parent.parent
K = intrinsics_from_blender(39.0, 36.0, 640, 480)
POINTS_B = np.array(
    [point["p_B"] for point in json.loads((ROOT / "model" / "keypoints_B.json").read_text(encoding="utf-8"))["keypoints"]]
)
ALL_CONFIDENT = np.full(len(POINTS_B), 0.9)


def random_pose(rng: np.random.Generator, range_m: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    return beta_to_dcm(random_beta(rng)), np.array([rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), range_m])


def project(points_b: np.ndarray, dcm_bc: np.ndarray, r_c: np.ndarray) -> np.ndarray:
    return project_points(K, body_to_camera(points_b, dcm_bc, r_c))


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.arccos(np.clip((np.trace(a @ b.T) - 1.0) / 2.0, -1.0, 1.0)))


def test_thresholds_follow_the_two_rules() -> None:
    assert p.threshold_px(p.FIXED, 1000.0) == 5.0
    assert p.threshold_px(p.ADAPTIVE, 100.0) == 5.0
    assert p.threshold_px(p.ADAPTIVE, 400.0) == pytest.approx(8.0)
    with pytest.raises(ValueError):
        p.threshold_px("other", 100.0)


def test_rotation_matrix_matches_a_known_rotation_and_small_angles() -> None:
    expected = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert p.rotation_matrix(np.array([0.0, 0.0, np.pi / 2.0])) == pytest.approx(expected)
    small = np.array([1e-10, -2e-10, 3e-10])
    assert p.rotation_matrix(small) == pytest.approx(np.eye(3) + p.skew(small))


def test_barycentric_weights_rebuild_the_points() -> None:
    control = p.control_points(POINTS_B)
    alphas = p.barycentric(POINTS_B, control)
    assert alphas.sum(axis=1) == pytest.approx(np.ones(len(POINTS_B)))
    assert alphas @ control == pytest.approx(POINTS_B)


def test_coplanar_samples_are_degenerate_and_mixed_samples_are_not() -> None:
    assert p.is_degenerate(POINTS_B[4:8])
    assert not p.is_degenerate(POINTS_B[[0, 3, 4, 8, 10]])


@pytest.mark.parametrize("seed", range(20))
def test_epnp_recovers_a_noiseless_pose_from_all_points(seed: int) -> None:
    dcm_bc, r_c = random_pose(np.random.default_rng(seed))
    estimate_dcm, estimate_r = p.epnp(POINTS_B, project(POINTS_B, dcm_bc, r_c), K)
    assert estimate_dcm == pytest.approx(dcm_bc, abs=1e-6)
    assert estimate_r == pytest.approx(r_c, abs=1e-5)


@pytest.mark.parametrize("seed", range(20))
def test_epnp_recovers_a_noiseless_pose_from_a_sample(seed: int) -> None:
    rng = np.random.default_rng(100 + seed)
    dcm_bc, r_c = random_pose(rng)
    while True:
        sample = rng.choice(len(POINTS_B), p.SAMPLE_SIZE, replace=False)
        if not p.is_degenerate(POINTS_B[sample]):
            break
    estimate_dcm, estimate_r = p.epnp(POINTS_B[sample], project(POINTS_B[sample], dcm_bc, r_c), K)
    assert angle_between(estimate_dcm, dcm_bc) < 1e-3
    assert np.linalg.norm(estimate_r - r_c) < 1e-2


def test_refined_epnp_agrees_with_opencv_under_noise() -> None:
    rng = np.random.default_rng(7)
    dcm_bc, r_c = random_pose(rng)
    uv = project(POINTS_B, dcm_bc, r_c) + rng.normal(0.0, 2.0, (len(POINTS_B), 2))
    start = p.epnp(POINTS_B, uv, K)
    estimate_dcm, estimate_r = p.refine_pose(POINTS_B, uv, K, *start)
    _, rvec, tvec = cv2.solvePnP(POINTS_B, uv, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    assert angle_between(estimate_dcm.T, cv2.Rodrigues(rvec)[0]) < 1e-4
    assert estimate_r == pytest.approx(tvec.ravel(), abs=1e-3)


def test_jacobian_matches_finite_differences() -> None:
    dcm_bc, r_c = random_pose(np.random.default_rng(1))
    uv = project(POINTS_B, dcm_bc, r_c) + 1.0
    _, jacobian = p.residuals_and_jacobian(POINTS_B, uv, K, dcm_bc, r_c)
    step = 1e-6
    for column in range(6):
        delta = np.zeros(6)
        delta[column] = step
        plus = p.residuals_and_jacobian(POINTS_B, uv, K, *p.apply_update(dcm_bc, r_c, delta))[0]
        minus = p.residuals_and_jacobian(POINTS_B, uv, K, *p.apply_update(dcm_bc, r_c, -delta))[0]
        assert jacobian[:, column] == pytest.approx((plus - minus) / (2.0 * step), abs=1e-3)


def test_update_is_the_schaub_junkins_attitude_error_in_b() -> None:
    dcm_bc, r_c = random_pose(np.random.default_rng(2))
    dtheta = np.array([1e-5, -2e-5, 3e-5])
    updated, _ = p.apply_update(dcm_bc, r_c, np.r_[dtheta, 0.0, 0.0, 0.0])
    assert updated == pytest.approx((np.eye(3) - p.skew(dtheta)) @ dcm_bc, abs=1e-9)


def test_refinement_recovers_the_pose_from_a_wrong_start() -> None:
    dcm_bc, r_c = random_pose(np.random.default_rng(3))
    uv = project(POINTS_B, dcm_bc, r_c)
    start_dcm = p.rotation_matrix(np.array([0.05, -0.03, 0.04])) @ dcm_bc
    estimate_dcm, estimate_r = p.refine_pose(POINTS_B, uv, K, start_dcm, r_c + [0.3, -0.2, 1.0])
    assert estimate_dcm == pytest.approx(dcm_bc, abs=1e-6)
    assert estimate_r == pytest.approx(r_c, abs=1e-5)


def test_covariance_matches_the_spread_of_estimates() -> None:
    rng = np.random.default_rng(4)
    dcm_bc, r_c = random_pose(rng)
    clean = project(POINTS_B, dcm_bc, r_c)
    errors, predicted = [], []
    for _ in range(400):
        uv = clean + rng.normal(0.0, 2.0, clean.shape)
        estimate_dcm, estimate_r = p.refine_pose(POINTS_B, uv, K, dcm_bc, r_c)
        dtheta_tilde = np.eye(3) - dcm_bc @ estimate_dcm.T
        errors.append(np.r_[dtheta_tilde[2, 1], dtheta_tilde[0, 2], dtheta_tilde[1, 0], r_c - estimate_r])
        unit = p.unit_covariance(POINTS_B, uv, K, estimate_dcm, estimate_r)
        predicted.append(p.pose_covariance(unit, 1.0, 2.0, 1.0, 1.0))
    sample = np.cov(np.array(errors).T)
    ratio = np.diag(np.mean(predicted, axis=0)) / np.diag(sample)
    assert ratio == pytest.approx(np.ones(6), abs=0.25)


def test_nees_is_consistent_under_independent_noise() -> None:
    rng = np.random.default_rng(13)
    dcm_bc, r_c = random_pose(rng)
    clean = project(POINTS_B, dcm_bc, r_c)
    values = []
    for _ in range(1000):
        uv = clean + rng.normal(0.0, 2.0, clean.shape)
        estimate_dcm, estimate_r = p.refine_pose(POINTS_B, uv, K, dcm_bc, r_c)
        unit = p.unit_covariance(POINTS_B, uv, K, estimate_dcm, estimate_r)
        covariance = p.pose_covariance(unit, 1.0, 2.0, 1.0, 1.0)
        values.append(p.nees(dcm_bc, r_c, estimate_dcm, estimate_r, covariance))
    assert np.mean(values) == pytest.approx(6.0, rel=0.1)


def test_default_setting_is_the_one_chosen_on_val() -> None:
    assert (p.DEFAULT_MODE, p.DEFAULT_MIN_INLIERS) == (p.ADAPTIVE, 6)


def test_covariance_is_symmetric_positive_and_scales_with_the_box() -> None:
    dcm_bc, r_c = random_pose(np.random.default_rng(5))
    unit = p.unit_covariance(POINTS_B, project(POINTS_B, dcm_bc, r_c), K, dcm_bc, r_c)
    small = p.pose_covariance(unit, 100.0, 0.02, 1.0, 1.0)
    large = p.pose_covariance(unit, 300.0, 0.02, 1.0, 1.0)
    assert small == pytest.approx(small.T)
    assert (np.linalg.eigvalsh(small) > 0.0).all()
    assert small == pytest.approx(4.0 * unit)
    assert large == pytest.approx(9.0 * small)


def test_block_scales_change_variances_and_keep_correlations() -> None:
    dcm_bc, r_c = random_pose(np.random.default_rng(14))
    unit = p.unit_covariance(POINTS_B, project(POINTS_B, dcm_bc, r_c), K, dcm_bc, r_c)
    scaled = p.scale_blocks(unit, 2.0, 0.5)
    assert np.diag(scaled)[:3] == pytest.approx(4.0 * np.diag(unit)[:3])
    assert np.diag(scaled)[3:] == pytest.approx(0.25 * np.diag(unit)[3:])

    def correlation(matrix: np.ndarray) -> np.ndarray:
        spread = np.sqrt(np.diag(matrix))
        return matrix / np.outer(spread, spread)

    assert correlation(scaled) == pytest.approx(correlation(unit))


def test_solve_pose_reports_the_calibrated_covariance() -> None:
    rng = np.random.default_rng(15)
    dcm_bc, r_c = random_pose(rng)
    uv = project(POINTS_B, dcm_bc, r_c) + rng.normal(0.0, 1.0, (len(POINTS_B), 2))
    result = p.solve_pose(POINTS_B, uv, ALL_CONFIDENT, K, 200.0, p.ADAPTIVE, 6, np.random.default_rng(0))
    assert result.covariance == pytest.approx(p.pose_covariance(result.unit_covariance, 200.0))


def test_pose_error_uses_the_schaub_junkins_sign() -> None:
    dcm_bc, r_c = random_pose(np.random.default_rng(16))
    dtheta = np.array([1e-5, -2e-5, 3e-5])
    # The estimate plus this error is the truth.
    truth_dcm, truth_r = p.apply_update(dcm_bc, r_c, np.r_[dtheta, 0.1, 0.2, 0.3])
    assert p.pose_error(truth_dcm, truth_r, dcm_bc, r_c) == pytest.approx(np.r_[dtheta, 0.1, 0.2, 0.3], abs=1e-8)


def test_iterations_needed_falls_as_inliers_rise() -> None:
    assert p.iterations_needed(1.0) == 0.0
    assert p.iterations_needed(0.0) == p.MAX_ITERATIONS
    assert p.iterations_needed(0.9) < p.iterations_needed(0.6)


def test_ransac_rejects_gross_outliers_and_keeps_the_pose() -> None:
    rng = np.random.default_rng(6)
    dcm_bc, r_c = random_pose(rng)
    uv = project(POINTS_B, dcm_bc, r_c) + rng.normal(0.0, 0.5, (len(POINTS_B), 2))
    uv[[1, 6]] += [60.0, -45.0]
    result = p.solve_pose(POINTS_B, uv, ALL_CONFIDENT, K, 300.0, p.FIXED, 6, np.random.default_rng(0))
    assert result.success
    assert result.inliers.tolist() == [i not in (1, 6) for i in range(len(POINTS_B))]
    assert angle_between(result.dcm_bc, dcm_bc) < np.deg2rad(1.0)
    assert np.linalg.norm(result.r_c - r_c) / np.linalg.norm(r_c) < 0.02
    assert result.covariance.shape == (6, 6)


def test_low_confidence_points_are_never_used() -> None:
    rng = np.random.default_rng(8)
    dcm_bc, r_c = random_pose(rng)
    uv = project(POINTS_B, dcm_bc, r_c)
    conf = ALL_CONFIDENT.copy()
    conf[[0, 9]] = 0.4
    result = p.solve_pose(POINTS_B, uv, conf, K, 300.0, p.FIXED, 6, np.random.default_rng(0))
    assert result.success
    assert not result.candidates[[0, 9]].any()
    assert not result.inliers[[0, 9]].any()


def test_too_few_confident_points_fail_with_a_reason() -> None:
    rng = np.random.default_rng(9)
    dcm_bc, r_c = random_pose(rng)
    uv = project(POINTS_B, dcm_bc, r_c)
    conf = np.zeros(len(POINTS_B))
    conf[[0, 3, 4, 8, 10]] = 0.9
    five = p.solve_pose(POINTS_B, uv, conf, K, 300.0, p.FIXED, 6, np.random.default_rng(0))
    assert not five.success
    assert five.reason == "too_few_points"
    assert p.solve_pose(POINTS_B, uv, conf, K, 300.0, p.FIXED, 5, np.random.default_rng(0)).success


def test_min_inliers_decides_a_borderline_consensus() -> None:
    rng = np.random.default_rng(10)
    dcm_bc, r_c = random_pose(rng)
    uv = project(POINTS_B, dcm_bc, r_c)
    conf = np.zeros(len(POINTS_B))
    keep = [0, 3, 4, 8, 10, 9]
    conf[keep] = 0.9
    uv[9] += [80.0, 70.0]
    strict = p.solve_pose(POINTS_B, uv, conf, K, 300.0, p.FIXED, 6, np.random.default_rng(0))
    loose = p.solve_pose(POINTS_B, uv, conf, K, 300.0, p.FIXED, 5, np.random.default_rng(0))
    assert not strict.success
    assert strict.reason == "no_consensus"
    assert loose.success
    assert int(loose.inliers.sum()) == 5


def test_adaptive_threshold_keeps_a_point_that_fixed_rejects() -> None:
    rng = np.random.default_rng(11)
    dcm_bc, r_c = random_pose(rng, range_m=12.0)
    uv = project(POINTS_B, dcm_bc, r_c)
    uv[2] += [6.5, 0.0]
    fixed = p.solve_pose(POINTS_B, uv, ALL_CONFIDENT, K, 500.0, p.FIXED, 6, np.random.default_rng(0))
    adaptive = p.solve_pose(POINTS_B, uv, ALL_CONFIDENT, K, 500.0, p.ADAPTIVE, 6, np.random.default_rng(0))
    assert not fixed.inliers[2]
    assert adaptive.threshold_px == pytest.approx(10.0)
    assert adaptive.inliers[2]


def test_solve_pose_is_reproducible_with_the_same_seed() -> None:
    rng = np.random.default_rng(12)
    dcm_bc, r_c = random_pose(rng)
    uv = project(POINTS_B, dcm_bc, r_c) + rng.normal(0.0, 3.0, (len(POINTS_B), 2))
    first = p.solve_pose(POINTS_B, uv, ALL_CONFIDENT, K, 300.0, p.FIXED, 6, np.random.default_rng(3))
    second = p.solve_pose(POINTS_B, uv, ALL_CONFIDENT, K, 300.0, p.FIXED, 6, np.random.default_rng(3))
    assert first.dcm_bc == pytest.approx(second.dcm_bc)
    assert first.inliers.tolist() == second.inliers.tolist()
