"""Tests for the 7d view-field error model (gnc/view_field.py) on a synthetic sweep with known answers."""
import numpy as np

from gnc import view_field as vf
from gnc import view_sweep as vs

RANGES = np.array([13.0, 20.0, 30.0])
ROLLS = 2.0 * np.pi * (np.arange(8) + 0.5) / 8


def synthetic_samples(per_range: int = 6000, seed: int = 0) -> dict[str, np.ndarray]:
    """Frames whose error is a smooth function of the view, failing inside a 20 deg cap around +z_B."""
    rng = np.random.default_rng(seed)
    views, rolls, ranges = [], [], []
    for r in RANGES:
        v = rng.normal(size=(per_range, 3))
        views.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        rolls.append(rng.uniform(0, 2 * np.pi, per_range))
        ranges.append(np.full(per_range, r))
    view, roll, range_m = np.vstack(views), np.concatenate(rolls), np.concatenate(ranges)
    solved = view[:, 2] < np.cos(np.deg2rad(20.0))
    error = np.column_stack([0.01 * view[:, 0], 0.0 * view[:, 1], 0.0 * view[:, 2], np.zeros_like(roll), np.zeros_like(roll), 0.02 * view[:, 1]])
    error[~solved] = np.nan
    return {"view": view, "roll": roll, "range_m": range_m, "solved": solved, "gross": np.zeros_like(solved), "error": error}


def small_field() -> vf.ViewField:
    """A field on 300 directions from the synthetic samples."""
    return vf.build(synthetic_samples(), vs.fibonacci_sphere(300), ROLLS, RANGES, sigma_direction_deg=8.0)


def test_view_frame_round_trip() -> None:
    """to_view and from_view are inverse rotations about the boresight."""
    rng = np.random.default_rng(1)
    for _ in range(20):
        a, roll = rng.normal(size=3), rng.uniform(0, 2 * np.pi)
        assert np.allclose(vf.from_view(vf.to_view(a, roll), roll), a)
        assert np.isclose(np.linalg.norm(vf.to_view(a, roll)), np.linalg.norm(a))


def test_view_frame_matches_the_sweep_camera() -> None:
    """A C-frame vector's view components are its projections on the roll reference and z x reference."""
    view = np.array([0.3, -0.5, 0.81])
    view /= np.linalg.norm(view)
    roll = 1.1
    dcm_bc = vs.camera_attitude(view, roll)
    a_c = np.array([0.2, -0.7, 0.4])
    a_b = dcm_bc @ a_c
    reference = vs.roll_reference(view)
    z_b = -view
    expected = np.array([a_b @ reference, a_b @ np.cross(z_b, reference), a_b @ z_b])
    assert np.allclose(vf.to_view(a_c, roll), expected)


def test_field_reproduces_the_failure_cap_and_the_mean() -> None:
    """Inside the cap the frame fails; away from it the mean error follows the generating function."""
    f = small_field()
    inside = vf.query(f, np.array([0.0, 0.0, 1.0]), 0.3, 13.0)
    assert inside["fail_share"] > 0.8  # the 8 deg kernel reaches past the 20 deg cap edge
    far = np.array([1.0, 0.0, 0.0])
    q = vf.query(f, far, 0.3, 20.0)
    assert q["fail_share"] < 0.05
    assert abs(q["mean"][0] - 0.01) < 1.5e-3
    assert abs(q["mean"][5]) < 1.5e-3


def test_interpolation_weights_sum_to_one() -> None:
    """Direction, roll and range weights form a partition of unity, also between and beyond the range nodes."""
    f = small_field()
    for r in (10.0, 13.0, 16.5, 30.0, 45.0):
        terms = vf.interpolation_weights(f, np.array([0.2, 0.4, -0.9]), 2.9, r)
        assert np.isclose(sum(t[3] for t in terms), 1.0)


def test_draw_fails_where_the_field_fails_and_keeps_the_time_structure() -> None:
    """A static failing view fails every frame; the correlated process has lag-1 exp(-dt / tau)."""
    f = small_field()
    rng = np.random.default_rng(3)
    state = vf.new_state(rng, white_fraction=0.0, tau_s=5.0)
    kinds = {vf.draw(f, state, rng, 0.1, np.array([0.0, 0.0, 1.0]), 0.0, 13.0)[0] for _ in range(50)}
    assert kinds == {"failed"}
    series = []
    for _ in range(20000):
        vf.step_correlated(state, rng, 0.1)
        series.append(state.correlated[0])
    x = np.asarray(series)
    lag1 = np.corrcoef(x[:-1], x[1:])[0, 1]
    assert abs(lag1 - np.exp(-0.1 / 5.0)) < 0.01
    assert abs(x.var() - 1.0) < 0.15


def test_save_and_load_round_trip(tmp_path) -> None:
    """The .npz file gives back the same field."""
    f = small_field()
    vf.save(f, tmp_path / "field.npz")
    g = vf.load(tmp_path / "field.npz")
    assert np.array_equal(np.nan_to_num(g.mean), np.nan_to_num(f.mean))
    assert np.array_equal(g.directions, f.directions)


def test_dropout_lengths_skip_episodes_that_start_in_abort() -> None:
    """Runs of unsolved frames are measured in seconds; one that starts after the abort is left out."""
    from gnc.view_field_fit import dropout_lengths_s

    measured = np.array([1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0], dtype=bool)
    modes = np.array(["APPROACH"] * 9 + ["ABORT"] * 2)
    assert np.allclose(dropout_lengths_s(measured, modes), [0.2, 0.3])


def test_generate_gives_a_measurement_with_the_calibrated_r() -> None:
    """Outside the failure cap a frame is solved with the 7b model's R; inside it fails."""
    from gnc import measurement_model as mm
    from gnc.config import CONFIG_DIR, load_yaml
    from gnc.navigation import load_keypoints
    from pose.attitude import dcm_to_beta

    errors = load_yaml(CONFIG_DIR / "errors.yaml")
    synthetic = mm.from_config(errors, load_keypoints(), np.random.default_rng(0), 0.1, 100.0)
    rng = np.random.default_rng(4)
    model = vf.FieldModel(small_field(), vf.new_state(rng, 0.1, 10.0), rng, 0.1)
    model.state.u_fail, model.state.u_gross = 0.5, 1.0  # this run fails where the share exceeds one half
    r_c = np.array([0.0, 0.0, 15.0])
    solved = vf.generate(model, synthetic, 0.0, dcm_to_beta(vs.camera_attitude(np.array([1.0, 0.0, 0.0]), 0.4)), r_c)
    assert solved.valid and solved.covariance.shape == (6, 6) and np.all(np.isfinite(solved.true_error))
    failed = vf.generate(model, synthetic, 0.1, dcm_to_beta(vs.camera_attitude(np.array([0.0, 0.0, 1.0]), 0.4)), r_c)
    assert not failed.valid and failed.kind == "failed"


def test_degraded_draw_only_where_failures_are_mostly_degraded() -> None:
    """The generator offers a degraded position only where most failures had 4-5 confident keypoints."""
    rng = np.random.default_rng(7)
    model = vf.FieldModel(small_field(), vf.new_state(rng, 0.1, 10.0), rng, 0.1,
                          {"boresight": 0.02, "lateral_x": 0.004, "lateral_y": 0.004, "nees_mean": 2.5})
    r_c = np.array([0.0, 0.0, 13.0])
    assert vf.degraded_draw(model, 0.1, 0.9, r_c) is None
    r, cov = vf.degraded_draw(model, 0.8, 0.9, r_c)
    assert np.linalg.norm(r - r_c) < 2.0 and np.allclose(np.diag(cov), (13.0 * np.array([0.004, 0.004, 0.02])) ** 2 * 3.0 / 2.5)
