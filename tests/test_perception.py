"""Tests of the rendered perception (Phase 7c). They need Blender (bpy) and a CUDA GPU, so they run
locally and are skipped in CI, which has neither."""

import numpy as np
from pathlib import Path

import pytest

bpy = pytest.importorskip("bpy")
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("rendered perception needs CUDA", allow_module_level=True)

from gnc import config, perception  # noqa: E402
from gnc.navigation import load_keypoints  # noqa: E402
from pose.attitude import random_beta  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
WEIGHTS = REPO / "runs" / "pose" / "cloudsat_e100" / "weights" / "best.pt"  # not in git: the v2.0 release asset or train/train_local.py
needs_weights = pytest.mark.skipif(not WEIGHTS.exists(), reason="needs the keypoint weights (runs/pose/cloudsat_e100/weights/best.pt), not in git")

CONFIGS = config.load_configs(config.CONFIG_DIR / "scenario_7c_regression.yaml")


@pytest.fixture(scope="module")
def camera() -> perception.RenderedCamera:
    return perception.from_config(CONFIGS.perception, CONFIGS.errors, load_keypoints(), 4242)


@needs_weights
def test_a_frame_at_the_hold_gives_a_good_pose(camera) -> None:
    beta, r_c = random_beta(np.random.default_rng(3)), np.array([0.0, 0.0, 13.0])
    meas = perception.observe(camera, 0.0, beta, r_c, np.array([0.3, -0.6, -0.74]), False)
    assert meas.valid and meas.kind == "ok" and meas.keypoints_in_frame == 11
    assert np.rad2deg(np.linalg.norm(meas.true_error[:3])) < 10.0
    assert abs(meas.true_error[5]) < 0.05 * 13.0
    assert meas.covariance.shape == (6, 6) and np.all(np.linalg.eigvalsh(meas.covariance) > 0.0)
    assert camera.last.detected and camera.last.keypoints_confident >= 6
    assert camera.last.render_s > 0.0 and camera.last.detect_s > 0.0


def test_a_frame_in_eclipse_is_a_failure(camera) -> None:
    meas = perception.observe(camera, 0.1, random_beta(np.random.default_rng(4)), np.array([0.0, 0.0, 13.0]), np.array([0.0, 0.0, -1.0]), True)
    assert not meas.valid and meas.kind == "failed"


def test_back_lit_frames_get_the_inflated_r(camera) -> None:
    covariance = np.diag([1e-3, 1e-3, 1e-3, 1e-2, 1e-2, 1e-1])
    inflated = perception.reported_r(camera, covariance, back_lit=True)
    assert np.diag(inflated)[:3] == pytest.approx(2.8 * np.diag(covariance)[:3])
    assert np.diag(inflated)[3:] == pytest.approx(2.1 * np.diag(covariance)[3:])
    assert perception.reported_r(camera, covariance, back_lit=False) is covariance


@needs_weights
def test_the_same_frame_reproduces(camera) -> None:
    """Same run seed and frame number: the same image and the same pose (Cycles seed, noise stream)."""
    beta, r_c, sun = random_beta(np.random.default_rng(5)), np.array([0.2, -0.1, 20.0]), np.array([0.5, 0.5, -0.7])
    camera.frame = 99
    first = perception.observe(camera, 0.0, beta, r_c, sun, False)
    camera.frame = 99
    second = perception.observe(camera, 0.0, beta, r_c, sun, False)
    assert first.valid and second.valid
    assert first.r_C == pytest.approx(second.r_C, abs=1e-9)


@needs_weights
def test_the_weights_hash_is_checked(tmp_path) -> None:
    cfg = dict(CONFIGS.perception["detector"])
    final = config.load_yaml(config.ROOT / cfg["final_config"])
    final["weights"]["sha256"] = "0" * 64
    import yaml

    bad = tmp_path / "final.yaml"
    bad.write_text(yaml.safe_dump(final))
    saved = perception._CACHE.pop("detector", None)  # noqa: SLF001
    try:
        with pytest.raises(ValueError):
            perception.detector({**cfg, "final_config": str(bad)})
    finally:
        if saved is not None:
            perception._CACHE["detector"] = saved  # noqa: SLF001
