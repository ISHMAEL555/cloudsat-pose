"""Tests of gnc/navigation.py: frames, the known input, the start-up fallback, restarts, and the
vision-loss abort in the closed loop (design note 7b, sections 2 and 4)."""

import copy

import numpy as np
import pytest

from gnc import config, dynamics, measurement_model, navigation, sim
from gnc.config import merged
from gnc.types import ThrusterCommand, TruthState, Wrench
from pose.attitude import beta_to_dcm, random_beta

BASE = config.load_configs()
CLEAN = {
    "orientation_field": {"fraction": 0.0},
    "failures": {"normal": 0.0, "backlit": 0.0},
    "lighting": {"backlit_probability": 0.0, "force_backlit": False},
    "outliers": {"gross": {"normal": 0.0, "backlit": 0.0}, "bursts": {"window_s": 1e9}, "faults": {"window_s": 1e9}},
}


def configs_at_hold(errors: dict | None = None, duration: float = 200.0, **scenario) -> config.Configs:
    sc = copy.deepcopy(BASE.scenario)
    sc.update(navigation="filter", duration_s=duration)
    sc["chaser"]["rho0_H_m"] = [0.0, -13.0, 0.0]
    sc["hold"]["hold_duration_s"] = 1e9
    sc.update(scenario)
    return config.Configs(BASE.vehicle, BASE.gnc, sc, merged(BASE.errors, errors or {}), BASE.nav)


def hold_truth(rng: np.random.Generator) -> TruthState:
    """Chaser at the hold pointing at the target, target tumbling at 2 deg/s."""
    from gnc import pointing
    from gnc.cw import hill_dcm
    from pose.attitude import dcm_to_beta

    rho = np.array([0.0, -13.0, 0.0])
    beta_an = dcm_to_beta(pointing.desired_dcm(rho, hill_dcm(1.0591e-3, 0.0), np.array([0.0, 0.0, 1.0])))
    return TruthState(0.0, rho, np.zeros(3), beta_an, np.zeros(3), random_beta(rng), np.deg2rad(2.0) * np.array([0.6, 0.0, 0.8]))


def idle(t: float) -> ThrusterCommand:
    return ThrusterCommand(t, np.zeros(12), np.zeros(12), Wrench(t, np.zeros(3), np.zeros(3)), np.zeros(6))


def run_navigator(navigator: navigation.Navigator, truth: TruthState, steps: int) -> tuple[list, TruthState]:
    bodies = dynamics.Bodies(navigator.n, navigator.mass, navigator.inertia_A, np.asarray(BASE.scenario["target"]["inertia_kg_m2"], dtype=float))
    out = []
    for _ in range(steps):
        estimate, diag = navigation.step(navigator, truth, np.zeros(3), np.zeros(3), None, False)
        out.append((estimate, diag))
        for _ in range(10):
            truth = dynamics.step(truth, idle(truth.t), bodies, 0.01)
    return out, truth


def test_hill_position_round_trips_through_the_camera_frame() -> None:
    rng = np.random.default_rng(0)
    truth = TruthState(123.0, np.array([0.4, -20.0, -0.7]), np.zeros(3), random_beta(rng), np.zeros(3), random_beta(rng), np.zeros(3))
    dcm_ca = np.asarray(BASE.vehicle["dcm_CA"], dtype=float)
    dcm_hc = navigation.dcm_HC(truth, dcm_ca, 1.0591e-3)
    _, _ = dynamics.relative_pose(truth, dcm_ca)
    r_c = -dcm_hc.T @ truth.rho_H
    from gnc.cw import hill_dcm

    expected = beta_to_dcm(truth.beta_AN) @ hill_dcm(1.0591e-3, 123.0).T @ (-truth.rho_H)
    assert r_c == pytest.approx(dcm_ca @ expected)
    assert -dcm_hc @ r_c == pytest.approx(truth.rho_H)


def test_camera_frame_acceleration_matches_a_numerical_second_derivative() -> None:
    """Inertial straight-line motion under a force while the chaser spins up under a torque: the
    formula's a_C equals the second difference of the true r_C (n = 0 so H is inertial)."""
    rng = np.random.default_rng(1)
    navigator = navigation.from_config(configs_at_hold(CLEAN), navigation.load_keypoints(), rng)
    navigator.n = 0.0
    inertia = navigator.inertia_A
    force, torque = np.array([0.3, -0.2, 0.5]), np.array([0.02, -0.01, 0.015])
    beta0, omega0 = random_beta(rng), np.array([0.01, -0.02, 0.015])
    rho0, v0 = np.array([0.5, -13.0, 0.2]), np.array([0.01, 0.02, -0.01])

    def state(t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        beta, omega = beta0.copy(), omega0.copy()
        steps = int(round(t / 1e-4))
        for _ in range(steps):
            beta, omega = dynamics.rk4_attitude_step_torque(beta, omega, inertia, torque, 1e-4)
        a_n = beta_to_dcm(beta0).T @ force / navigator.mass  # force fixed in N for the test: use the start attitude
        rho = rho0 + v0 * t + 0.5 * a_n * t**2
        return beta, omega, -beta_to_dcm(beta) @ rho

    h = 0.01
    (_, _, r_m), (beta, omega, r_0), (_, _, r_p) = state(0.1 - h), state(0.1), state(0.1 + h)
    numeric = (r_p - 2.0 * r_0 + r_m) / h**2
    v_c = (r_p - r_m) / (2.0 * h)
    truth = TruthState(0.1, np.zeros(3), np.zeros(3), beta, omega, np.array([1.0, 0, 0, 0]), np.zeros(3))
    navigator.mekf_state = type("S", (), {"r": r_0, "v": v_c})()
    force_a = beta_to_dcm(beta) @ beta_to_dcm(beta0).T @ force  # the same inertial force in A now
    formula = navigation.camera_frame_acceleration(navigator, truth, force_a, torque)
    assert formula == pytest.approx(numeric, abs=2e-5)


def test_before_the_guard_passes_the_output_is_the_plan_then_the_raw_pnp() -> None:
    rng = np.random.default_rng(2)
    navigator = navigation.from_config(configs_at_hold(CLEAN), navigation.load_keypoints(), rng)
    out, _ = run_navigator(navigator, hold_truth(np.random.default_rng(3)), 20)
    first, diag = out[0]
    assert not first.valid and first.covariance is None and not diag.initialised
    assert first.rho_H == pytest.approx(np.array([0.0, -13.0, 0.0]), abs=1.0)  # the first raw PnP position
    # The guard predicts the third frame from the first two; at 13 m the white boresight noise makes
    # that miss 0.3 m often, so the start can take a few windows (as in Phase 5).
    start = next(i for i, (_, d) in enumerate(out) if d.started)
    assert 2 <= start < 20
    assert all(not e.valid and e.covariance is None for e, _ in out[:start])
    assert out[start + 1][0].covariance.shape == (12, 12)


def test_a_fault_longer_than_the_restart_count_restarts_the_filter() -> None:
    rng = np.random.default_rng(4)
    navigator = navigation.from_config(configs_at_hold(CLEAN), navigation.load_keypoints(), rng)
    navigator.model.events = [measurement_model.Event("fault", 3.0, 25)]
    out, _ = run_navigator(navigator, hold_truth(np.random.default_rng(5)), 80)
    accepted = [d.accepted for _, d in out]
    kinds = [d.kind for _, d in out]
    fault = [i for i, k in enumerate(kinds) if k == "fault"]
    assert len(fault) == 25 and not any(accepted[i] for i in fault[:20])
    assert navigator.restarts == 1 and out[fault[19]][1].restarted
    # The guard then accepts the five remaining fault frames as a consistent start (the Phase 5 known limit) ...
    assert out[fault[-1] + 1][1].initialised
    # ... and the estimate during the search is the CW EKF's propagation, not the fallback plan.
    assert np.linalg.norm(out[fault[20]][0].rho_H - np.array([0.0, -13.0, 0.0])) < 0.5


def test_the_estimate_tracks_the_truth_at_the_hold() -> None:
    rng = np.random.default_rng(6)
    navigator = navigation.from_config(configs_at_hold(CLEAN), navigation.load_keypoints(), rng)
    out, _ = run_navigator(navigator, hold_truth(np.random.default_rng(7)), 600)
    diags = [d for _, d in out[100:]]
    rho_err = np.array([d.rho_error_C for d in diags])
    rms = np.sqrt(np.mean(rho_err**2, axis=0))
    assert rms[2] < 0.02 * 13.0 and rms[:2].max() < 0.005 * 13.0  # within GNC-NAV-01 on the boresight, lateral
    assert np.rad2deg(np.sqrt(np.mean([d.attitude_error_rad**2 for d in diags]))) < 3.0  # GNC-NAV-02


@pytest.fixture(scope="module")
def burst_runs() -> dict[int, dict]:
    """Closed loop from the hold: one burst of 10 or 15 frames 5 s after HOLD is entered (after the
    attitude and navigation-convergence gates and the 30 s dwell)."""
    runs = {}
    for frames in (10, 15):
        configs = configs_at_hold(CLEAN, duration=900.0)
        s = sim.build(configs, 11)
        end = None
        for k in range(9000):
            command, mode, nav = sim.control_step(s, 0.1, guidance_due=(k % 10 == 0))
            if s.modes.hold_entered is not None and end is None:
                s.navigator.model.events = [measurement_model.Event("burst", round(s.modes.hold_entered + 5.0, 6), frames)]
                end = s.modes.hold_entered + 10.0
            s.accel_dv_prev = s.accel.delta_v.copy()
            for _ in range(10):
                s.truth = dynamics.step(s.truth, command, s.bodies, 0.01)
            if end is not None and s.truth.t >= end:
                break
        assert end is not None, "HOLD was never entered"
        runs[frames] = {"frame": s.log.frame(), "modes": s.modes}
    return runs


def test_a_10_frame_burst_is_rejected_without_an_abort(burst_runs) -> None:
    frame = burst_runs[10]["frame"]
    assert "ABORT" not in frame["mode"].to_list() and "HOLD" in frame["mode"].to_list()
    burst = frame.filter(frame["nav_kind"] == "burst")
    assert burst.height == 10 and not burst["nav_accepted"].any()


def test_a_15_frame_burst_aborts_on_the_15th_rejected_frame(burst_runs) -> None:
    frame = burst_runs[15]["frame"]
    assert burst_runs[15]["modes"].abort_reason == "measurement rejection"  # a burst is solved but wrong: rejected
    times = frame["t"].to_numpy()
    first_abort = times[np.flatnonzero(frame["mode"].to_numpy() == "ABORT")[0]]
    first_burst = times[np.flatnonzero(frame["nav_kind"].to_numpy() == "burst")[0]]
    assert first_abort - first_burst == pytest.approx(1.4, abs=1e-6)  # frames 1..15 at 10 Hz: the 15th is 1.4 s after the 1st


def test_euler_operational_estimates_the_spin_rate_better_than_the_frozen_shadow() -> None:
    """7b review D1: the Euler MEKF is operational and the frozen one runs as the shadow on the same
    frames, 2 deg/s tumble, 90 s at the hold; the operational omega_BN error is the smaller."""
    rng = np.random.default_rng(12)
    navigator = navigation.from_config(configs_at_hold(CLEAN), navigation.load_keypoints(), rng)
    assert navigator.operational_euler and navigator.shadow_enabled and navigator.euler_inertia is not None
    out, _ = run_navigator(navigator, hold_truth(np.random.default_rng(13)), 900)
    late = [d for _, d in out[300:] if d.initialised]
    operational = np.sqrt(np.mean([np.sum(d.omega_BN_error_rad_s**2) for d in late]))
    frozen = np.sqrt(np.mean([np.sum(d.shadow_omega_BN_error_rad_s**2) for d in late]))
    assert operational < 0.5 * frozen
    assert np.isfinite([d.shadow_nees_pose for d in late]).all()


def test_the_frozen_filter_can_still_be_operational() -> None:
    nav = copy.deepcopy(BASE.nav)
    nav["mekf"]["propagation"] = "constant_omega"
    nav["mekf"]["shadow"] = False
    configs = config.Configs(BASE.vehicle, BASE.gnc, configs_at_hold(CLEAN).scenario, BASE.errors, nav)
    navigator = navigation.from_config(configs, navigation.load_keypoints(), np.random.default_rng(14))
    assert not navigator.operational_euler and navigator.euler_inertia is None
    nav["mekf"]["propagation"] = "kalman"
    with pytest.raises(ValueError):
        navigation.from_config(config.Configs(BASE.vehicle, BASE.gnc, configs.scenario, BASE.errors, nav), navigation.load_keypoints(), np.random.default_rng(14))


MC_SPIN2 = config.CONFIG_DIR / "scenario_7d_mc_spin2.yaml"
VIEW_FIELD = config.ROOT / config.load_configs(MC_SPIN2).errors["view_field"]["path"]


@pytest.mark.skipif(not VIEW_FIELD.exists(), reason=f"needs the view-field sweep ({VIEW_FIELD.relative_to(config.ROOT)}), not in git")
def test_degraded_frames_the_cw_ekf_accepts_keep_the_estimate_usable(monkeypatch) -> None:
    """Note 4.2/4.6: a degraded frame that passes the CW gate counts as accepted for the vision-loss rule.

    Held-out finding (7d note 20): the estimate's `valid` dropped every frame without a PnP solution, so a
    40 s dropout fully covered by degraded positions still ended in a vision-loss abort.
    """
    from gnc import view_field

    mc = config.load_configs(MC_SPIN2)
    sc = copy.deepcopy(mc.scenario)
    sc["chaser"]["rho0_H_m"] = [0.0, -13.0, 0.0]
    configs = config.Configs(mc.vehicle, mc.gnc, sc, mc.errors, mc.nav, mc.perception)
    navigator = navigation.from_config(configs, navigation.load_keypoints(), np.random.default_rng(3), run_seed=3)
    assert navigator.view_model is not None and navigator.degraded_enabled
    out, truth = run_navigator(navigator, hold_truth(np.random.default_rng(7)), 300)
    assert navigator.mekf_state is not None and navigator.cw_state is not None

    def dropout(model, synthetic, t, beta_bc, r_c):  # every frame unsolved, each with a degraded position near the truth
        model.last_degraded = (np.asarray(r_c, dtype=float) + np.array([0.01, -0.01, 0.05]), np.diag([0.02, 0.02, 0.2]) ** 2)
        return measurement_model.PnpMeasurement(t, None, None, None, False, "failed", np.full(6, np.nan), 5)

    monkeypatch.setattr(view_field, "generate", dropout)
    out, _ = run_navigator(navigator, truth, 400)
    estimates = [e for e, _ in out]
    assert not any(e.measured for e in estimates)
    assert sum(e.valid for e in estimates) >= 0.9 * len(estimates)  # the mode manager's missing count keeps resetting


def test_accelerometer_input_replaces_the_command_only_while_thrusters_fire() -> None:
    """7e note 3.4 (variant A): the CW input is the measured specific force while a thruster fires, else the command."""

    def cw_input(accelerometer_input: bool, force_a: np.ndarray, torque_a: np.ndarray) -> np.ndarray:
        configs = configs_at_hold(errors=CLEAN)
        configs.nav["cw_ekf"]["accelerometer_input"] = accelerometer_input
        navigator = navigation.from_config(configs, navigation.load_keypoints(), np.random.default_rng(5))
        truth = hold_truth(np.random.default_rng(6))
        run_navigator(navigator, truth, 40)  # started, so the filters run
        navigation.step(navigator, truth, force_a, torque_a, measured, False)
        return navigator.replay["u_H"]

    measured = np.array([0.002, -0.001, 0.0005])
    force = np.array([0.15, 0.0, 0.0])
    commanded = cw_input(False, force, np.zeros(3))
    with_accel = cw_input(True, force, np.zeros(3))
    assert np.linalg.norm(commanded) == pytest.approx(0.15 / BASE.vehicle["mass_kg"], rel=1e-9)
    assert np.linalg.norm(with_accel) == pytest.approx(np.linalg.norm(measured), rel=1e-9)
    torque_only = cw_input(True, np.zeros(3), np.array([0.0, 0.0, 0.01]))  # a couple fires thrusters with no net force
    assert np.linalg.norm(torque_only) == pytest.approx(np.linalg.norm(measured), rel=1e-9)
    assert np.all(cw_input(True, np.zeros(3), np.zeros(3)) == 0.0)  # a coast keeps the zero input, not the bias
