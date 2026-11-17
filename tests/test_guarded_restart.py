"""Tests of the 7d guarded restart and the rejection rule without an abort (docs/gnc_7d_design.md, 18)."""

import copy

import numpy as np
import pytest

from gnc import config, cw_ekf, dynamics, fdir_nav, measurement_model, mode_manager, navigation, sim
from gnc.config import merged
from gnc.types import Mode
from tests.test_mode_manager import acquire, manager, nav_frame
from tests.test_navigation import BASE, CLEAN, configs_at_hold, hold_truth, run_navigator

GUARDED = {"fdir": {"enabled": True, "guarded_restart": True}}


def guarded(configs: config.Configs) -> config.Configs:
    """The same configs with the 7d FDIR navigation and the guarded restart."""
    return config.Configs(configs.vehicle, configs.gnc, configs.scenario, configs.errors, merged(configs.nav, GUARDED))


def test_restart_agrees_with_the_coasted_cw_estimate_only() -> None:
    """A frame at the CW EKF's position passes; one a metre along the boresight does not."""
    dcm_hc = np.eye(3)
    r_h = np.diag([1e-4, 1e-4, 4e-2])
    b = cw_ekf.bias_column(dcm_hc, 13.0)
    state = cw_ekf.initialise(np.array([0.0, -13.0, 0.0]), np.zeros(3), r_h, 0.4, 1e-3, 0.0, b)
    ok, nis = fdir_nav.restart_agrees(state, np.array([0.0, -13.0, 0.05]), r_h, 0.4, b, fdir_nav.GATE_99_3_DOF)
    assert ok and nis < fdir_nav.GATE_99_3_DOF
    far, _ = fdir_nav.restart_agrees(state, np.array([0.0, -13.0, 1.0]), r_h, 0.4, b, fdir_nav.GATE_99_3_DOF)
    assert not far


def test_without_the_rejection_abort_rejected_frames_run_into_vision_loss() -> None:
    """rejection_abort False: 15 rejected frames do not abort; they count towards vision loss."""
    scenario = dict(BASE.scenario)
    scenario["abort_trigger"] = "none"
    m = mode_manager.from_config(BASE.gnc, scenario, rejection_abort=False)
    assert m.vision_reject_frames is None
    acquire(m)
    for k in range(m.vision_loss_frames - 1):
        assert mode_manager.update(m, nav_frame(100.0 + 0.1 * (k + 1), False, True), 50.0, False, 0.0).mode == Mode.APPROACH
    state = mode_manager.update(m, nav_frame(100.0 + 0.1 * m.vision_loss_frames, False, True), 50.0, False, 0.0)
    assert state.mode == Mode.ABORT and state.abort_reason == "vision loss"
    assert manager().vision_reject_frames == 15  # the default keeps the 7a rule


def test_a_long_fault_is_never_adopted_by_the_guarded_restart() -> None:
    """The 7a/7b case of test_navigation (25 fault frames): the restart after 20 waits for frames that
    agree with the coasting CW EKF, so the 5 remaining fault frames are refused and the CW EKF is kept."""
    rng = np.random.default_rng(4)
    navigator = navigation.from_config(guarded(configs_at_hold(CLEAN)), navigation.load_keypoints(), rng)
    assert navigator.guarded_restart
    navigator.model.events = [measurement_model.Event("fault", 3.0, 25)]
    out, _ = run_navigator(navigator, hold_truth(np.random.default_rng(5)), 80)
    kinds = [d.kind for _, d in out]
    fault = [i for i, k in enumerate(kinds) if k == "fault"]
    assert len(fault) == 25 and not any(out[i][1].accepted for i in fault)
    assert navigator.restarts == 1 and out[fault[19]][1].restarted
    assert navigator.counts.get("restarts_refused", 0) >= 1 and navigator.counts.get("starts", 0) == 1  # the first start only
    assert navigator.counts.get("guarded_restarts", 0) == 1 and navigator.mekf_state is not None  # restarted on clean frames
    errors = [np.linalg.norm(d.rho_error_C) for _, d in out[fault[0]:]]
    assert max(errors) < 0.5  # the CW EKF coasted through; nothing pulled it to the fault


@pytest.fixture(scope="module")
def guarded_fault_runs() -> dict[tuple[str, int], dict]:
    """Closed loop from the hold with the guarded restart, a fault starting 5 s after HOLD:
    the 7b long-fault model (30 deg and 5% of range, fixed) for 20 and 400 frames, and the gross-kind
    fault (seed 11 draws the 180 deg flip, position unchanged) for 400 frames."""
    runs = {}
    for kind, frames in (("long_fault", 20), ("long_fault", 400), ("fault", 400)):
        configs = guarded(configs_at_hold(CLEAN, duration=1200.0))
        s = sim.build(configs, 11)
        assert s.modes.vision_reject_frames is None
        end = None
        rho_error = []
        for k in range(12000):
            command, mode, nav = sim.control_step(s, 0.1, guidance_due=(k % 10 == 0))
            if s.modes.hold_entered is not None and end is None:
                s.navigator.model.events = [measurement_model.Event(kind, round(s.modes.hold_entered + 5.0, 6), frames)]
                end = s.modes.hold_entered + 5.0 + 0.1 * frames + 10.0
            if end is not None:
                rho_error.append(float(np.linalg.norm(nav.rho_H - s.truth.rho_H)))
            s.accel_dv_prev = s.accel.delta_v.copy()
            for _ in range(10):
                s.truth = dynamics.step(s.truth, command, s.bodies, 0.01)
            if end is not None and s.truth.t >= end:
                break
        assert end is not None, "HOLD was never entered"
        runs[(kind, frames)] = {"frame": s.log.frame(), "modes": s.modes, "counts": dict(s.navigator.counts), "rho_error": max(rho_error)}
    return runs


def test_a_20_frame_long_fault_is_coasted_through_in_hold(guarded_fault_runs) -> None:
    """The 7b long-fault model no longer aborts: rejected, coasted, never adopted (note 18)."""
    run = guarded_fault_runs[("long_fault", 20)]
    frame = run["frame"]
    assert "ABORT" not in frame["mode"].to_list()
    fault = frame.filter(frame["nav_kind"] == "long_fault")
    assert fault.height == 20 and not fault["nav_accepted"].any()


def test_a_40_s_long_fault_ends_in_vision_loss_without_adoption(guarded_fault_runs) -> None:
    """A fault longer than the vision-loss limit aborts on vision loss 30 s in; no fault frame is accepted."""
    run = guarded_fault_runs[("long_fault", 400)]
    frame = run["frame"]
    assert run["modes"].abort_reason == "vision loss"
    times = frame["t"].to_numpy()
    first_fault = times[np.flatnonzero(frame["nav_kind"].to_numpy() == "long_fault")[0]]
    first_abort = times[np.flatnonzero(frame["mode"].to_numpy() == "ABORT")[0]]
    assert first_abort - first_fault == pytest.approx(29.9, abs=0.15)
    before = frame.filter((frame["nav_kind"] == "long_fault") & (frame["t"] < first_abort))
    assert not before["nav_accepted"].any() and run["counts"].get("guarded_restarts", 0) == 0


def test_an_attitude_only_flip_is_adopted_but_cannot_pull_the_position(guarded_fault_runs) -> None:
    """The stated limit: a flip that keeps the position passes the position guard, so the MEKF adopts it
    after the 20 rejections; the CW position estimate stays on the truth and the MEKF restarts again once
    the flip ends."""
    run = guarded_fault_runs[("fault", 400)]
    assert "ABORT" not in run["frame"]["mode"].to_list()
    assert run["counts"].get("guarded_restarts", 0) >= 2  # onto the flip, then back after it
    assert run["rho_error"] < 0.5
