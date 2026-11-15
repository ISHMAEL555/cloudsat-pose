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
