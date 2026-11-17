"""Tests for the mode manager."""

import numpy as np
import pytest

from gnc import config, mode_manager
from gnc.types import Mode, NavEstimate

CONFIGS = config.load_configs()


def nav(t: float, rho, v, valid: bool = True) -> NavEstimate:
    return NavEstimate(t, np.asarray(rho, float), np.asarray(v, float), np.array([1.0, 0, 0, 0]), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3), None, valid, 0.0)


def manager(scripted=None) -> mode_manager.ModeManager:
    scenario = dict(CONFIGS.scenario)
    scenario["abort_trigger"] = scripted if scripted is not None else "none"
    return mode_manager.from_config(CONFIGS.gnc, scenario)


def acquire(m: mode_manager.ModeManager) -> None:
    """Drive INIT to APPROACH with a perfect pointing error."""
    for k in range(int(m.acquisition_dwell * 10) + 1):
        mode_manager.update(m, nav(0.1 * k, [0, -100, 0], [0, 0, 0]), 100.0, False, 0.0)
    assert m.mode == Mode.APPROACH


def test_acquisition_gate_needs_the_pointing_error_below_threshold_for_the_dwell() -> None:
    m = manager()
    for k in range(200):
        state = mode_manager.update(m, nav(0.1 * k, [0, -100, 0], [0, 0, 0]), 100.0, False, np.deg2rad(3.0))
        assert state.mode == Mode.INIT
    for k in range(200, 200 + int(m.acquisition_dwell * 10)):
        state = mode_manager.update(m, nav(0.1 * k, [0, -100, 0], [0, 0, 0]), 100.0, False, np.deg2rad(0.5))
        assert state.mode == Mode.INIT
    state = mode_manager.update(m, nav(0.1 * (200 + int(m.acquisition_dwell * 10)), [0, -100, 0], [0, 0, 0]), 100.0, False, np.deg2rad(0.5))
    assert state.mode == Mode.APPROACH and "INIT -> APPROACH" in state.events
    # an excursion above the threshold restarts the acquisition dwell
    m = manager()
    for k in range(50):
        mode_manager.update(m, nav(0.1 * k, [0, -100, 0], [0, 0, 0]), 100.0, False, 0.0)
    mode_manager.update(m, nav(5.0, [0, -100, 0], [0, 0, 0]), 100.0, False, np.deg2rad(2.0))
    assert m.acquisition_start is None


def test_init_to_approach_to_hold_with_dwell() -> None:
    m = manager()
    acquire(m)
    t = m.mode_entered
    for _ in range(int(m.dwell * 10)):  # the dwell starts at the first in-box update
        t += 0.1
        state = mode_manager.update(m, nav(t, [0.1, -13.2, 0.0], [0.0, 0.005, 0.0]), 13.2, True, 0.0)
        assert state.mode == Mode.APPROACH
    state = mode_manager.update(m, nav(t + 0.1, [0.1, -13.2, 0.0], [0.0, 0.005, 0.0]), 13.2, True, 0.0)
    assert state.mode == Mode.HOLD and state.time_in_mode == 0.0


def test_leaving_the_box_resets_the_dwell() -> None:
    m = manager()
    acquire(m)
    for k in range(200):
        mode_manager.update(m, nav(100.0 + 0.1 * (k + 1), [0, -13.1, 0], [0, 0, 0]), 13.1, True, 0.0)
    state = mode_manager.update(m, nav(120.1, [0, -14.0, 0], [0, 0, 0]), 14.0, True, 0.0)
    assert state.mode == Mode.APPROACH and m.dwell_start is None


def test_keep_out_breach_aborts_within_one_step_and_is_terminal() -> None:
    m = manager()
    acquire(m)
    state = mode_manager.update(m, nav(100.1, [0, -6.9, 0], [0, 0, 0]), 6.9, False, 0.0)
    assert state.mode == Mode.ABORT and state.abort_reason == "keep-out breach"
    state = mode_manager.update(m, nav(100.2, [0, -100, 0], [0, 0, 0]), 100.0, False, 0.0)
    assert state.mode == Mode.ABORT


def nav_frame(t: float, valid: bool, measured: bool) -> NavEstimate:
    return NavEstimate(t, np.array([0.0, -50.0, 0.0]), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3), None, valid, 0.0, measured)


def test_rejected_solutions_abort_at_the_reject_count() -> None:
    """Solved frames the gate rejects (possible faults) abort after vision_reject_frames, the 7a rule."""
    m = manager()
    acquire(m)
    for k in range(m.vision_reject_frames - 1):
        assert mode_manager.update(m, nav_frame(100.0 + 0.1 * (k + 1), False, True), 50.0, False, 0.0).mode == Mode.APPROACH
    state = mode_manager.update(m, nav_frame(100.0 + 0.1 * m.vision_reject_frames, False, True), 50.0, False, 0.0)
    assert state.mode == Mode.ABORT and state.abort_reason == "measurement rejection"


def test_frames_without_a_solution_are_coasted_until_the_outage_limit() -> None:
    """7c review: no PnP solution (too few confident keypoints) is coasted; vision loss after vision_loss_frames."""
    m = manager()
    acquire(m)
    assert m.vision_loss_frames > m.vision_reject_frames
    for k in range(m.vision_loss_frames - 1):
        assert mode_manager.update(m, nav_frame(100.0 + 0.1 * (k + 1), False, False), 50.0, False, 0.0).mode == Mode.APPROACH
    state = mode_manager.update(m, nav_frame(100.0 + 0.1 * m.vision_loss_frames, False, False), 50.0, False, 0.0)
    assert state.mode == Mode.ABORT and state.abort_reason == "vision loss"


def test_an_accepted_frame_resets_both_counters() -> None:
    m = manager()
    acquire(m)
    for k in range(m.vision_reject_frames - 1):
        mode_manager.update(m, nav_frame(100.0 + 0.1 * k, False, True), 50.0, False, 0.0)
    mode_manager.update(m, nav_frame(102.0, True, True), 50.0, False, 0.0)
    assert m.rejected_frames == 0 and m.missing_frames == 0


def test_scripted_triggers() -> None:
    m = manager({"mode": "APPROACH", "range_m": 30.0})
    acquire(m)
    assert mode_manager.update(m, nav(100.1, [0, -31, 0], [0, 0, 0]), 31.0, False, 0.0).mode == Mode.APPROACH
    assert mode_manager.update(m, nav(100.2, [0, -29.9, 0], [0, 0, 0]), 29.9, False, 0.0).mode == Mode.ABORT
    m = manager({"mode": "HOLD", "after_s": 5.0})
    m.mode, m.hold_entered = Mode.HOLD, 100.0
    assert mode_manager.update(m, nav(104.0, [0, -13, 0], [0, 0, 0]), 13.0, False, 0.0).mode == Mode.HOLD
    assert mode_manager.update(m, nav(105.0, [0, -13, 0], [0, 0, 0]), 13.0, False, 0.0).mode == Mode.ABORT


def test_calibration_needs_quiet_thrusters_and_is_then_remembered() -> None:
    """The accelerometer is zeroed once the thrusters have been off for calibration_quiet (7b quiet
    window); the result holds afterwards, when the thrusters fire again."""
    m = manager()
    mode_manager.update(m, nav(0.0, [0, -50, 0], [0, 0, 0]), 50.0, False, 0.0)
    mode_manager.update(m, nav(5.0, [0, -50, 0], [0, 0, 0]), 50.0, False, 0.0)
    assert not mode_manager.calibration_available(m, 5.0)
    mode_manager.update(m, nav(m.calibration_quiet, [0, -50, 0], [0, 0, 0]), 50.0, False, 0.0)
    assert mode_manager.calibration_available(m, m.calibration_quiet)
    mode_manager.update(m, nav(11.0, [0, -50, 0], [0, 0, 0]), 50.0, True, 0.0)
    assert mode_manager.calibration_available(m, 30.0)


def test_no_calibration_when_the_thrusters_never_rest_long_enough() -> None:
    """The 7a case: thrusters quiet for under calibration_quiet at a time, never calibrated."""
    m = manager()
    for k in range(100):
        mode_manager.update(m, nav(0.5 * k, [0, -50, 0], [0, 0, 0]), 50.0, k % 18 == 17, 0.0)  # fire every 9 s
    assert not mode_manager.calibration_available(m, 50.0)


def test_init_waits_for_the_navigation_to_converge() -> None:
    """7b review D2: with a covariance, APPROACH needs sigma_v <= the bound on every axis as well as the pointing."""
    m = manager()
    m.nav_convergence_sigma_v = 5e-3 / 3.0

    def nav_with(t: float, sigma_v: float) -> NavEstimate:
        covariance = np.eye(12) * 1e-4
        covariance[9:12, 9:12] = np.eye(3) * sigma_v**2
        return NavEstimate(t, np.array([0.0, -100.0, 0.0]), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3), covariance, True, float("nan"))

    for k in range(300):  # pointing acquired throughout, velocity sigma too large
        state = mode_manager.update(m, nav_with(0.1 * k, 3e-3), 100.0, False, 0.0)
    assert state.mode == Mode.INIT
    for k in range(300, 420):  # converged: the acquisition dwell then runs
        state = mode_manager.update(m, nav_with(0.1 * k, 1e-3), 100.0, False, 0.0)
    assert state.mode == Mode.APPROACH
    assert m.mode_entered == pytest.approx(30.0 + m.acquisition_dwell, abs=0.11)


def test_the_pre_start_fallback_does_not_count_as_converged() -> None:
    m = manager()
    m.nav_convergence_sigma_v = 5e-3 / 3.0
    fallback = NavEstimate(0.0, np.array([0.0, -100.0, 0.0]), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3), None, False, float("nan"))
    assert not mode_manager.navigation_converged(m, fallback)
    perfect = NavEstimate(0.0, np.array([0.0, -100.0, 0.0]), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3), None, True, float("nan"))
    assert mode_manager.navigation_converged(m, perfect)  # 7a: no covariance, valid


def test_inconsistent_navigation_aborts_with_its_own_reason() -> None:
    """7e note 3.3: too many CW streak restarts end in a 'navigation inconsistency' abort."""
    from dataclasses import replace  # noqa: PLC0415

    m = manager()
    acquire(m)
    state = mode_manager.update(m, replace(nav(100.1, [0, -50, 0], [0, 0, 0]), inconsistent=True), 50.0, False, 0.0)
    assert state.mode == Mode.ABORT and state.abort_reason == "navigation inconsistency"
