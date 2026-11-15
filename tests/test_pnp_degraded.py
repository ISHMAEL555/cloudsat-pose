"""Tests for the 7d position-only PnP and the prediction-seeded refinement (gnc/pnp_degraded.py)."""
import numpy as np

from gnc import pnp_degraded as pd
from gnc.navigation import load_keypoints
from gnc.view_sweep import camera_attitude
from pose.camera import intrinsics_from_blender

K = intrinsics_from_blender(39.0, 36.0, 640, 480)  # the 7c camera (gnc/plots_7c.py)
POINTS = load_keypoints()


def pose(seed: int, range_m: float = 14.0) -> tuple[np.ndarray, np.ndarray]:
    """A random attitude with the target on the boresight."""
    rng = np.random.default_rng(seed)
    view = rng.normal(size=3)
    return camera_attitude(view / np.linalg.norm(view), rng.uniform(0, 2 * np.pi)), np.array([0.0, 0.0, range_m])


def small_rotation(theta: np.ndarray) -> np.ndarray:
    """Rotation matrix exp(-[theta]x), the frozen PnP's update convention."""
    from pose.pnp_ransac import rotation_matrix

    return rotation_matrix(-theta)


def test_linear_position_is_exact_without_noise() -> None:
    """With the true attitude and exact pixels, four keypoints give the true position."""
    dcm, r = pose(0)
    uv = pd.project(POINTS, K, dcm, r)
    for subset in (np.arange(4), np.arange(5) + 3):
        r_hat = pd.linear_position(POINTS[subset], uv[subset], K, dcm)
        assert np.allclose(r_hat, r, atol=1e-9)


def test_solve_position_needs_four_points_and_rejects_an_outlier() -> None:
    """Three confident points fail; one moved point among six is rejected and the rest recover the position."""
    dcm, r = pose(1)
    uv = pd.project(POINTS, K, dcm, r)
    conf = np.zeros(11)
    conf[:3] = 0.9
    assert not pd.solve_position(POINTS, uv, conf, K, 150.0, dcm, np.eye(3) * 1e-6, "adaptive").success
    conf[:6] = 0.9
    uv_bad = uv.copy()
    uv_bad[2] += 40.0
    result = pd.solve_position(POINTS, uv_bad, conf, K, 150.0, dcm, np.eye(3) * 1e-6, "adaptive")
    assert result.success and not result.inliers[2] and result.inliers.sum() == 5
    assert np.allclose(result.r_c, r, atol=1e-6)


def test_position_covariance_is_honest_under_attitude_error() -> None:
    """Monte Carlo over pixel noise and attitude error: the mean NEES of the position is about 3."""
    rng = np.random.default_rng(2)
    dcm, r = pose(3, 13.0)
    uv_true = pd.project(POINTS, K, dcm, r)
    conf = np.zeros(11)
    conf[[0, 2, 4, 6, 8]] = 0.9
    diagonal = 160.0
    sigma_px = pd.SIGMA_PX_PER_DIAGONAL * diagonal * pd.POSITION_SCALE
    p_att = np.eye(3) * np.deg2rad(1.0) ** 2
    nees = []
    for _ in range(400):
        theta = rng.multivariate_normal(np.zeros(3), p_att)
        dcm_used = small_rotation(theta) @ dcm
        uv = uv_true + rng.normal(0.0, sigma_px, uv_true.shape)
        result = pd.solve_position(POINTS, uv, conf, K, diagonal, dcm_used, p_att, "adaptive")
        assert result.success
        e = result.r_c - r
        nees.append(e @ np.linalg.solve(result.covariance, e))
    assert 2.4 < np.mean(nees) < 3.6


def test_seeded_refine_returns_to_the_true_pose() -> None:
    """Started 3 deg and 0.4 m off on the full inlier set, the frozen LM returns to the exact pose."""
    dcm, r = pose(4)
    uv = pd.project(POINTS, K, dcm, r)
    dcm_start = small_rotation(np.deg2rad([2.0, -1.5, 1.0])) @ dcm
    dcm_hat, r_hat, rms = pd.seeded_refine(POINTS, uv, K, np.ones(11, dtype=bool), dcm_start, r + np.array([0.1, -0.1, 0.4]))
    assert rms < 1e-6
    assert np.allclose(r_hat, r, atol=1e-6) and np.allclose(dcm_hat, dcm, atol=1e-8)


def test_flip_hypothesis_recovers_the_pose_the_image_supports(monkeypatch) -> None:
    """A rejected solution 3 deg and 0.3 m off, on an image of the true pose, is replaced by the seeded LM's."""
    from types import SimpleNamespace

    from filter import mekf, mekf_gm
    from gnc import fdir_nav, perception
    from gnc.measurement_model import PnpMeasurement, true_error
    from pose.attitude import dcm_to_beta

    dcm, r = pose(5, 13.0)
    uv = pd.project(POINTS, K, dcm, r)
    monkeypatch.setattr(perception, "renderer", lambda cfg: SimpleNamespace(k_matrix=K))
    record = perception.FrameRecord(True, 11, False, float("nan"), uv=uv, conf=np.full(11, 0.9), inliers=np.ones(11, dtype=bool), box_diagonal_px=180.0)
    camera = SimpleNamespace(last=record, points_b=POINTS, render_cfg={}, report_inflated_r=False, attitude_inflation=1.0, position_inflation=1.0)
    nav = SimpleNamespace(camera=camera, flip_factor=1.5)
    beta_true = dcm_to_beta(dcm)
    beta_bad = mekf.apply_rotation(beta_true, np.deg2rad([3.0, 0.0, 0.0]))
    r_bad = r + np.array([0.0, 0.0, 0.3])
    meas = PnpMeasurement(0.0, beta_bad, r_bad, np.eye(6) * 1e-4, True, "gross", true_error(beta_true, r, beta_bad, r_bad), 11)
    predicted = mekf_gm.initialise(beta_true, r, np.eye(6) * 1e-4, 0.4)
    alternative = fdir_nav.flip_hypothesis(nav, predicted, meas)
    assert alternative is not None and alternative.kind == "flip"
    assert np.allclose(alternative.r_C, r, atol=1e-6)
    assert np.all(np.abs(alternative.true_error) < 1e-6)


def test_degraded_position_from_a_rendered_frame(monkeypatch) -> None:
    """A frame with 5 confident keypoints and no PnP solution gives the position from the predicted attitude."""
    from types import SimpleNamespace

    from filter import mekf_gm
    from gnc import fdir_nav, perception
    from pose.attitude import dcm_to_beta

    dcm, r = pose(6, 14.0)
    uv = pd.project(POINTS, K, dcm, r)
    conf = np.zeros(11)
    conf[[0, 2, 4, 6, 8]] = 0.9
    monkeypatch.setattr(perception, "renderer", lambda cfg: SimpleNamespace(k_matrix=K))
    monkeypatch.setattr(perception, "detector", lambda cfg: SimpleNamespace(threshold_mode="adaptive"))
    record = perception.FrameRecord(True, 5, False, float("nan"), uv=uv, conf=conf, inliers=np.zeros(11, dtype=bool), box_diagonal_px=170.0)
    nav = SimpleNamespace(view_model=None, camera=SimpleNamespace(last=record, points_b=POINTS, render_cfg={}, detector_cfg={}))
    predicted = mekf_gm.initialise(dcm_to_beta(dcm), r, np.eye(6) * 1e-4, 0.4)
    out = fdir_nav.degraded_position(nav, predicted)
    assert out is not None and np.allclose(out[0], r, atol=1e-4) and out[1].shape == (3, 3)
    record.keypoints_confident = 3
    assert fdir_nav.degraded_position(nav, predicted) is None
