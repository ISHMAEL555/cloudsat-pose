"""Tests for the 7d disagreement flag and the row-subset MEKF update (gnc/fdir_nav.py)."""
import numpy as np

from filter import mekf_gm
from gnc import fdir_nav as fn
from gnc.export_nav_case import random_covariance
from pose.attitude import random_beta


def state_and_measurement(seed: int = 0):
    """A propagated MEKF state with cross terms, a frame's R and an innovation."""
    rng = np.random.default_rng(seed)
    r = random_covariance(rng, np.r_[np.full(3, 0.03), 0.02, 0.02, 0.3])
    s = mekf_gm.initialise(random_beta(rng), np.array([0.0, 0.0, 20.0]), r, 0.4)
    s = mekf_gm.propagate(s, 0.1, 6e-7, 1e-8, 1.3, 0.4, r)
    return s, r, rng.normal(size=6) * 0.01


def test_all_rows_is_the_frozen_update() -> None:
    """With all six rows the subset update is filter/mekf_gm.update."""
    s, r, y = state_and_measurement()
    a = fn.update_rows(s, y, 0.4, r, np.arange(6))
    b = mekf_gm.update(s, y, 0.4, r)
    assert np.allclose(a.covariance, b.covariance, rtol=1e-12, atol=1e-18)
    assert np.allclose(a.r, b.r, rtol=1e-12) and np.allclose(a.beta, b.beta, rtol=1e-12)


def test_attitude_rows_ignore_the_position_innovation() -> None:
    """An attitude-only update does not depend on the frame's position, however wrong it is."""
    s, r, y = state_and_measurement(1)
    y_bad = y.copy()
    y_bad[3:] += np.array([1.0, -2.0, 5.0])
    a = fn.update_rows(s, y, 0.4, r, fn.ATTITUDE_ROWS)
    b = fn.update_rows(s, y_bad, 0.4, r, fn.ATTITUDE_ROWS)
    assert np.array_equal(a.r, b.r) and np.array_equal(a.covariance, b.covariance)


def test_burst_never_restarts_and_clears_after_agreement() -> None:
    """Frames that fail both the CW gate and the MEKF's coasting prediction do not restart the CW EKF."""
    flag, settings = fn.Disagreement(), fn.Settings()
    assert fn.record(flag, settings, True, False, 50.0) == "none" and flag.active
    assert not fn.position_update_allowed(flag, False) and fn.position_update_allowed(flag, True)
    for _ in range(200):
        assert fn.record(flag, settings, True, False, 50.0) == "none"
    actions = [fn.record(flag, settings, False, True, 1.0) for _ in range(settings.clear_after)]  # the CW EKF's acceptance clears it
    assert actions[-1] == "cleared" and not flag.active and flag.restarts == 0


def test_cw_wrong_restarts_after_agreeing_frames() -> None:
    """Frames consistent with the MEKF's coasting prediction but rejected by the CW EKF restart it."""
    flag, settings = fn.Disagreement(), fn.Settings()
    actions = [fn.record(flag, settings, True, False, 2.0) for _ in range(settings.restart_after)]
    assert actions[-1] == "restart_cw" and flag.restarts == 1 and not flag.active
    assert actions.count("restart_cw") == 1


def test_nis_window_fires_once_on_a_rising_mean() -> None:
    """The window fires on the step its mean passes the bound, once, and not before it is full."""
    window = fn.NisWindow(size=5, bound=9.0)
    fired = [fn.nis_window_step(window, nis, None, np.zeros(3)) for nis in [6.0] * 5 + [20.0, 20.0, 20.0, 20.0]]
    assert fired == [False] * 5 + [False, True, False, False]


def test_pre_window_estimate_coasts_the_snapshot() -> None:
    """The oldest snapshot is propagated over the recorded steps without measurements."""
    from gnc import cw_ekf

    state = cw_ekf.initialise(np.array([0.0, -13.0, 0.0]), np.array([0.0, 0.01, 0.0]), np.eye(3) * 1e-3, 0.4, 0.01)
    window = fn.NisWindow(size=3, bound=9.0)
    for _ in range(6):
        fn.nis_window_step(window, float("nan"), state, np.zeros(3))
    coasted = fn.pre_window_estimate(window, 1.0591e-3, 0.1, 1e-9, 10.0, 0.4, np.eye(3) * 1e-3)
    assert np.isclose(coasted.rho[1], -13.0 + 0.01 * 0.3, atol=1e-6)


def test_restart_mode_none_never_restarts_on_agreement() -> None:
    """7e V2: frames that agree with the MEKF but fail the CW gate keep the flag set, with no restart."""
    flag, settings = fn.Disagreement(), fn.Settings(restart_mode="none")
    actions = [fn.record(flag, settings, True, False, 2.0) for _ in range(5 * settings.restart_after)]
    assert "restart_cw" not in actions and flag.active and flag.restarts == 0


def test_settings_reject_an_unknown_restart_mode_and_a_zero_streak() -> None:
    import pytest  # noqa: PLC0415

    with pytest.raises(ValueError):
        fn.Settings(restart_mode="frames")
    with pytest.raises(ValueError):
        fn.Settings(streak_frames=0)


def test_streak_restarts_after_n_solved_frames_and_skips_unsolved_ones() -> None:
    """7e 3.3: only solved frames the CW EKF did not accept count; steps without a solution leave the count."""
    flag, settings = fn.Disagreement(), fn.Settings(streak_frames=5)
    rho = np.array([0.0, -13.0, 0.0])
    verdicts = []
    for k in range(9):
        solved = rho + 0.01 * k if k % 2 == 0 else None  # every other step has no PnP solution
        verdicts.append(fn.streak_step(flag, settings, 0.1 * k, solved, False, 0.001))
    assert verdicts[:8] == ["none"] * 8 and verdicts[8] == "restart"
    assert np.isclose(flag.streak_input_error, 0.008)  # the 8 steps after the streak's first frame
    expected = np.median(np.array([rho + 0.01 * k for k in range(0, 9, 2)]), axis=0)
    assert np.allclose(fn.median_recent(flag), expected)


def test_an_accepted_frame_ends_the_streak() -> None:
    flag, settings = fn.Disagreement(), fn.Settings(streak_frames=3)
    rho = np.zeros(3)
    for _ in range(2):
        fn.streak_step(flag, settings, 0.0, rho, False, 0.0)
    assert fn.streak_step(flag, settings, 0.2, rho, True, 0.0) == "none" and flag.streak == 0
    assert [fn.streak_step(flag, settings, 0.3, rho, False, 0.0) for _ in range(3)][-1] == "restart"


def test_the_fourth_streak_restart_within_the_window_is_inconsistent() -> None:
    """7e 3.3: three streak restarts are allowed in 300 s; the fourth sets the abort flag."""
    flag, settings = fn.Disagreement(), fn.Settings(streak_frames=1, streak_limit=(3, 300.0))
    rho = np.zeros(3)
    verdicts = []
    for t in (0.0, 50.0, 100.0, 150.0):
        verdicts.append(fn.streak_step(flag, settings, t, rho, False, 0.0))
        if verdicts[-1] == "restart":
            fn.end_streak(flag)
    assert verdicts == ["restart", "restart", "restart", "inconsistent"] and flag.inconsistent
    fresh = fn.Disagreement(streak_restart_times=[0.0, 50.0, 100.0])
    assert fn.streak_step(fresh, settings, 401.0, rho, False, 0.0) == "restart"  # the old ones left the window


def test_the_streak_restarts_the_cw_ekf_while_the_mekf_searches() -> None:
    """7e note 13: with the MEKF down, N solved frames restart the CW position on their median, velocity kept."""
    from types import SimpleNamespace  # noqa: PLC0415

    from gnc import cw_ekf  # noqa: PLC0415

    r_h = np.diag([0.02, 0.2, 0.02]) ** 2
    cw = cw_ekf.initialise(np.array([0.0, -14.2, 0.0]), np.array([0.0, 0.001, 0.0]), r_h, 0.4, 0.001)
    truth_rho = np.array([0.0, -13.0, 0.0])
    nav = SimpleNamespace(fdir=fn.Settings(restart_mode="none", streak_frames=5), disagreement=fn.Disagreement(), cw_state=cw,
                          firing=False, dt=0.1, last_r=np.eye(6) * 1e-4, fraction_cw=0.4, sigma_bias=0.0, replay={}, counts={},
                          gate_cw=11.3449)
    dcm_hc = np.eye(3)
    cov = np.eye(6) * 1e-4
    for k in range(5):
        meas = SimpleNamespace(valid=True, r_C=-(truth_rho + 0.01 * (k - 2)), covariance=cov)
        fn.search_step(nav, 0.1 * k, meas, dcm_hc, np.zeros(3))
    assert nav.counts.get("streak_restarts") == 1 and nav.disagreement.streak == 0
    assert np.allclose(nav.cw_state.rho, truth_rho) and np.allclose(nav.cw_state.v, [0.0, 0.001, 0.0])
    for k in range(20):  # the restarted CW EKF's gate accepts these frames: no further streak, no restart
        fn.search_step(nav, 1.0 + 0.1 * k, SimpleNamespace(valid=True, r_C=-truth_rho, covariance=cov), dcm_hc, np.zeros(3))
    assert nav.counts.get("streak_restarts") == 1 and nav.disagreement.streak == 0


def test_the_search_streak_is_off_without_a_streak_length() -> None:
    from types import SimpleNamespace  # noqa: PLC0415

    nav = SimpleNamespace(fdir=fn.Settings(), disagreement=fn.Disagreement(), cw_state=object())
    fn.search_step(nav, 0.0, SimpleNamespace(valid=True, r_C=np.zeros(3)), np.eye(3), np.zeros(3))
    assert nav.disagreement.streak == 0


def test_the_inconsistency_trigger_does_not_latch() -> None:
    """7e note 13: the trigger holds on the step the limit is hit; a later step clears it, so a limit hit in
    INIT (where the mode manager ignores triggers) cannot abort the approach much later."""
    flag, settings = fn.Disagreement(streak_restart_times=[0.0, 1.0, 2.0]), fn.Settings(streak_frames=1)
    assert fn.streak_step(flag, settings, 3.0, np.zeros(3), False, 0.0) == "inconsistent" and flag.inconsistent
    fn.end_streak(flag)
    assert fn.streak_step(flag, settings, 3.1, np.zeros(3), True, 0.0) == "none" and not flag.inconsistent


def test_nis_window_input_full_update_skips_attitude_only_frames() -> None:
    """GNC-FDIR-06: with 'full_update' a frame used for attitude only cannot enter the NIS window."""
    assert fn.nis_window_value("accepted", 20.0, True, False) == 20.0
    assert np.isnan(fn.nis_window_value("full_update", 20.0, True, False))
    assert fn.nis_window_value("full_update", 20.0, True, True) == 20.0
    assert np.isnan(fn.nis_window_value("full_update", 20.0, False, True))
    window = fn.NisWindow(10, 5.0)
    for k in range(40):  # a flag episode: high NIS, attitude rows only
        assert not fn.nis_window_step(window, fn.nis_window_value("full_update", 20.0, True, False), None, np.zeros(3))
    assert window.nis == [] and not window.diverged


def test_nis_window_input_rejects_an_unknown_setting() -> None:
    try:
        fn.nis_window_value("flagged", 1.0, True, True)
    except ValueError:
        return
    raise AssertionError("an unknown nis_window_input was accepted")
