"""Tests of the synthetic PnP generator against the measured error model (design note, section 3)."""

import json
from pathlib import Path

import numpy as np
import pytest

from filter import mekf
from gnc import measurement_model as mm
from gnc.config import CONFIG_DIR, load_yaml, merged
from pose.attitude import beta_to_dcm, random_beta
from pose.camera import position_at_pixel

ROOT = Path(__file__).resolve().parent.parent
POINTS_B = np.array([p["p_B"] for p in json.loads((ROOT / "model" / "keypoints_B.json").read_text())["keypoints"]])
ERRORS = load_yaml(CONFIG_DIR / "errors.yaml")
DT = 0.1


def model(seed: int = 0, duration: float = 100.0, **override) -> mm.MeasurementModel:
    return mm.from_config(merged(ERRORS, override), POINTS_B, np.random.default_rng(seed), DT, duration)


def clean() -> dict:
    """Overrides that leave only the noise model: no field, no bias, no failures, no outliers, normal light."""
    return dict(
        orientation_field={"fraction": 0.0},
        range_bias={"fraction_of_range": 0.0, "inflate_r": False},
        failures={"normal": 0.0, "backlit": 0.0},
        lighting={"backlit_probability": 0.0, "force_backlit": False},
        outliers={"gross": {"normal": 0.0, "backlit": 0.0}, "bursts": {"window_s": 1e9}, "faults": {"window_s": 1e9}},
    )


def pose_at(range_m: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A random target attitude on the boresight at a range, as in the hold."""
    return random_beta(rng), np.array([0.0, 0.0, range_m])


def test_harmonics_have_unit_mean_square_on_the_sphere() -> None:
    rng = np.random.default_rng(0)
    directions = rng.standard_normal((40000, 3))
    values = np.array([mm.harmonics(d, 9) for d in directions])
    assert np.mean(values**2, axis=0) == pytest.approx(np.ones(9), abs=0.05)
    assert np.abs(values.T @ values / values.shape[0] - np.eye(9)).max() < 0.06


def test_orientation_field_is_unit_variance_and_constant_for_a_fixed_view() -> None:
    m = model(3)
    rng = np.random.default_rng(1)
    values = np.array([mm.orientation_field(m, beta_to_dcm(random_beta(rng)), np.array([0.0, 0.0, 13.0])) for _ in range(20000)])
    assert np.mean(values**2, axis=0) == pytest.approx(np.ones(6), abs=0.08)
    dcm = beta_to_dcm(random_beta(rng))
    assert mm.orientation_field(m, dcm, np.array([0.0, 0.0, 13.0])) == pytest.approx(mm.orientation_field(m, dcm, np.array([0.0, 0.0, 30.0])))


def test_generated_fractions_match_the_val_table_when_sampled_like_val() -> None:
    """Sampled as the val set (10 to 40 m, anywhere in the frame): boresight 1.72%, lateral 0.35 / 0.27%,
    attitude 3.21 deg RMS, within 30% (design note, section 3.2). On the boresight at the hold the
    lateral fraction is smaller (0.19% at 13 m): the val lateral error carries the range error times
    the off-axis angle, which the hold geometry does not have (results page, finding 1)."""
    m = model(5, **clean())
    rng = np.random.default_rng(7)
    errors, ranges = [], []
    i = 0
    while len(errors) < 3000:
        range_m = rng.uniform(10.0, 40.0)
        r = position_at_pixel(m.k_matrix, rng.uniform(80.0, 560.0), rng.uniform(60.0, 420.0), range_m)
        out = mm.generate(m, i * DT, random_beta(rng), r)
        i += 1
        if out.valid:
            errors.append(out.true_error)
            ranges.append(range_m)
    errors, ranges = np.array(errors), np.array(ranges)
    fractions = np.sqrt(np.mean((errors[:, 3:] / ranges[:, None]) ** 2, axis=0))
    assert fractions[2] == pytest.approx(0.0172, rel=0.3)
    assert fractions[0] == pytest.approx(0.0035, rel=0.3) and fractions[1] == pytest.approx(0.0027, rel=0.3)
    attitude = np.rad2deg(np.sqrt(np.mean(np.sum(errors[:, :3] ** 2, axis=1))))
    assert attitude == pytest.approx(3.21, rel=0.3)


def test_on_axis_fractions_at_the_hold_range() -> None:
    """The hold geometry: target on the boresight at 13 m; the values the 7b results are judged against."""
    m = model(5, **clean())
    rng = np.random.default_rng(7)
    errors = np.array([mm.generate(m, i * DT, *pose_at(13.0, rng)).true_error for i in range(2000)])
    rms = np.sqrt(np.mean(errors**2, axis=0))
    assert rms[5] / 13.0 == pytest.approx(0.014, abs=0.002)
    assert rms[3] / 13.0 == pytest.approx(0.0019, abs=0.0004) and rms[4] / 13.0 == pytest.approx(0.0019, abs=0.0004)
    assert np.rad2deg(np.linalg.norm(rms[:3])) == pytest.approx(2.7, abs=0.3)


def test_time_correlation_has_the_measured_fraction_and_tau() -> None:
    m = model(11, **clean())
    beta, r = random_beta(np.random.default_rng(2)), np.array([0.0, 0.0, 20.0])
    series = np.array([mm.generate(m, i * DT, beta, r).true_error for i in range(40000)])
    normalised = series / series.std(axis=0)

    def autocorrelation(lag: int) -> float:
        return float(np.mean(normalised[lag:] * normalised[:-lag]))

    fraction, tau = ERRORS["time_correlation"]["correlated_fraction"], ERRORS["time_correlation"]["tau_s"]
    assert autocorrelation(1) == pytest.approx(fraction * np.exp(-DT / tau), abs=0.03)
    assert autocorrelation(13) == pytest.approx(fraction * np.exp(-13 * DT / tau), abs=0.03)


def test_orientation_fraction_moves_variance_without_changing_the_total() -> None:
    """Over random views with f_o = 0.5, averaged over four coefficient draws: the total mean square
    stays R, and the part left after removing the field is half of it. For one draw the field and
    the Cholesky root of R are both functions of the attitude, so a single seed can sit 15% off."""
    totals = {0.0: [], 0.5: []}
    for f_o in totals:
        for seed in range(4):
            m = model(40 + seed, **merged(clean(), {"orientation_field": {"fraction": f_o}}))
            rng = np.random.default_rng(3)
            errors, fields = [], []
            for i in range(6000):
                beta, r = pose_at(20.0, rng)
                out = mm.generate(m, i * DT, beta, r)
                errors.append(out.true_error)
                fields.append(np.sqrt(f_o) * np.linalg.cholesky(out.covariance) @ mm.orientation_field(m, beta_to_dcm(beta), r))
            errors, fields = np.array(errors), np.array(fields)
            totals[f_o].append((np.mean(errors**2, axis=0), np.mean((errors - fields) ** 2, axis=0)))
    total0 = np.mean([t for t, _ in totals[0.0]], axis=0)
    total1 = np.mean([t for t, _ in totals[0.5]], axis=0)
    residual1 = np.mean([r for _, r in totals[0.5]], axis=0)
    assert total1 == pytest.approx(total0, rel=0.12)
    assert residual1 == pytest.approx(0.5 * total0, rel=0.12)


def test_range_bias_reads_long_and_inflates_the_reported_r() -> None:
    m = model(6, **merged(clean(), {"range_bias": {"fraction_of_range": 0.003, "inflate_r": True}}))
    beta, r = random_beta(np.random.default_rng(4)), np.array([0.0, 0.0, 13.0])
    outs = [mm.generate(m, i * DT, beta, r) for i in range(20000)]
    mean_z = np.mean([o.true_error[5] for o in outs])
    assert mean_z == pytest.approx(0.003 * 13.0, abs=0.005)
    nominal, _ = mm.geometry(m, beta_to_dcm(beta), r)
    assert outs[0].covariance[5, 5] == pytest.approx(nominal[5, 5] + (0.003 * 13.0) ** 2)
    assert outs[0].covariance[:5, :5] == pytest.approx(nominal[:5, :5])


def test_rates_of_failures_and_gross_frames() -> None:
    m = model(8, **merged(clean(), {"failures": {"normal": 0.025}, "outliers": {"gross": {"normal": 0.014}}}))
    rng = np.random.default_rng(5)
    kinds = [mm.generate(m, i * DT, *pose_at(20.0, rng)).kind for i in range(20000)]
    assert kinds.count("failed") / 20000 == pytest.approx(0.025, abs=0.004)
    assert kinds.count("gross") / len([k for k in kinds if k != "failed"]) == pytest.approx(0.014, abs=0.003)


def test_gross_frames_are_gross_and_carry_the_nominal_r() -> None:
    m = model(9, **merged(clean(), {"outliers": {"gross": {"normal": 1.0}}}))
    beta, r = random_beta(np.random.default_rng(6)), np.array([0.0, 0.0, 20.0])
    out = mm.generate(m, 0.0, beta, r)
    assert out.kind == "gross"
    angle = np.linalg.norm(mekf.attitude_error(out.beta_BC, beta))
    assert angle > np.deg2rad(29.0)
    nominal, _ = mm.geometry(m, beta_to_dcm(beta), r)
    assert out.covariance == pytest.approx(nominal)


def test_backlit_draws_larger_errors_and_without_the_option_reports_the_nominal_r() -> None:
    """The rev 2 behaviour (report_inflated_r false); the 7b review made the back-lit R the default."""
    normal = model(10, **clean())
    backlit = model(10, **merged(clean(), {"lighting": {"force_backlit": True, "report_inflated_r": False}}))
    assert backlit.backlit and not normal.backlit
    beta, r = random_beta(np.random.default_rng(8)), np.array([0.0, 0.0, 20.0])
    e_normal = np.array([mm.generate(normal, i * DT, beta, r).true_error for i in range(10000)])
    outs = [mm.generate(backlit, i * DT, beta, r) for i in range(10000)]
    e_backlit = np.array([o.true_error for o in outs])
    ratio = np.mean(e_backlit**2, axis=0) / np.mean(e_normal**2, axis=0)
    assert ratio[:3] == pytest.approx(2.8, rel=0.2)
    assert ratio[3:] == pytest.approx(2.1, rel=0.2)
    nominal, _ = mm.geometry(normal, beta_to_dcm(beta), r)
    assert outs[0].covariance == pytest.approx(nominal)


def test_faults_hold_one_pose_and_bursts_redraw() -> None:
    m = model(12, **clean())
    m.events = [mm.Event("fault", 1.0, 5), mm.Event("burst", 3.0, 5)]
    beta, r = random_beta(np.random.default_rng(9)), np.array([0.0, 0.0, 20.0])
    outs = [mm.generate(m, round(i * DT, 6), beta, r) for i in range(60)]
    faults = [o for o in outs if o.kind == "fault"]
    bursts = [o for o in outs if o.kind == "burst"]
    assert len(faults) == 5 and len(bursts) == 5
    assert all(np.array_equal(f.r_C, faults[0].r_C) for f in faults)
    assert not np.array_equal(bursts[0].r_C, bursts[1].r_C) or not np.array_equal(bursts[0].beta_BC, bursts[1].beta_BC)
    assert [o.kind for o in outs[:10]] == ["ok"] * 10


def test_long_fault_is_scheduled_from_the_hold_entry() -> None:
    m = model(13, **merged(clean(), {"outliers": {"long_fault": {"enabled": True, "frames": 20, "after_hold_entry_s": 60.0}}}))
    assert not any(e.kind == "long_fault" for e in m.events)
    mm.schedule_long_fault(m, 1500.0)
    mm.schedule_long_fault(m, 1500.0)
    long = [e for e in m.events if e.kind == "long_fault"]
    assert len(long) == 1 and long[0].start_t == 1560.0 and long[0].frames == 20
    assert mm.active_event(m, 1560.0).kind == "long_fault" and mm.active_event(m, 1562.0) is None


def test_event_schedule_has_one_burst_and_one_fault_per_window() -> None:
    m = model(14, duration=1800.0)
    assert sum(e.kind == "burst" for e in m.events) == 6
    assert sum(e.kind == "fault" for e in m.events) == 6
    assert all(e.frames in (5, 10) for e in m.events if e.kind == "burst")
    assert all(e.frames in (5, 10) for e in m.events if e.kind == "fault")


def test_too_few_keypoints_in_frame_is_a_failure() -> None:
    m = model(15, **clean())
    beta = np.array([1.0, 0.0, 0.0, 0.0])
    out = mm.generate(m, 0.0, beta, np.array([8.0, 0.0, 13.0]))  # 32 deg off axis, outside the 24.8 deg half field
    assert not out.valid and out.kind == "failed" and out.keypoints_in_frame < 6
    on_axis = mm.generate(m, 0.1, beta, np.array([0.0, 0.0, 13.0]))
    assert on_axis.valid and on_axis.keypoints_in_frame == 11


def test_same_seed_reproduces() -> None:
    rng = np.random.default_rng(0)
    beta, r = random_beta(rng), np.array([0.0, 0.0, 15.0])
    a = [mm.generate(model(21), i * DT, beta, r) for i in range(50)]
    b = [mm.generate(model(21), i * DT, beta, r) for i in range(50)]
    for x, y in zip(a, b):
        assert x.kind == y.kind and np.array_equal(np.nan_to_num(x.true_error), np.nan_to_num(y.true_error))


def test_the_long_event_can_be_a_redrawn_burst() -> None:
    m = model(16, **merged(clean(), {"outliers": {"long_fault": {"enabled": True, "frames": 15, "after_hold_entry_s": 0.0, "kind": "burst"}}}))
    mm.schedule_long_fault(m, 1.0)
    beta, r = random_beta(np.random.default_rng(10)), np.array([0.0, 0.0, 20.0])
    outs = [mm.generate(m, round(1.0 + i * DT, 6), beta, r) for i in range(15)]
    assert all(o.kind == "long_burst" for o in outs)
    assert len({tuple(np.round(o.r_C, 9)) for o in outs}) > 1


def test_lighting_aware_option_reports_the_backlit_r() -> None:
    m = model(17, **merged(clean(), {"lighting": {"force_backlit": True, "report_inflated_r": True}}))
    beta, r = random_beta(np.random.default_rng(11)), np.array([0.0, 0.0, 20.0])
    out = mm.generate(m, 0.0, beta, r)
    nominal, _ = mm.geometry(m, beta_to_dcm(beta), r)
    assert out.covariance[:3, :3] == pytest.approx(2.8 * nominal[:3, :3])
    assert out.covariance[3:, 3:] == pytest.approx(2.1 * nominal[3:, 3:])
