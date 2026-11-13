"""The offline replay reproduces the closed-loop CW EKF exactly, which is what makes it a fair tuning tool."""

import numpy as np
import pytest

from gnc import dynamics, sim, tune_7b
from tests.test_navigation import CLEAN, configs_at_hold


def test_replay_reproduces_the_closed_loop_estimate(tmp_path) -> None:
    configs = configs_at_hold({**CLEAN, "outliers": {"gross": {"normal": 0.05}, "bursts": {"window_s": 1e9}, "faults": {"window_s": 1e9}}}, duration=60.0)
    s = sim.build(configs, 3)
    for k in range(600):
        command, mode, nav = sim.control_step(s, 0.1, guidance_due=(k % 10 == 0))
        s.accel_dv_prev = s.accel.delta_v.copy()
        for _ in range(10):
            s.truth = dynamics.step(s.truth, command, s.bodies, 0.01)
    frame = s.log.frame()
    run = {c: frame[c].to_numpy() for c in tune_7b.COLUMNS}
    cw = configs.nav["cw_ekf"]
    out = tune_7b.replay(run, s.n, 0.1, cw["q_v_m2_s3"], cw["correlated_fraction"], cw["tau_s"], cw["initial_sigma_v_m_s"], cw["consider_range_bias_sigma"], cw["gate_nis_3_dof"], cw["restart_after_rejections"])
    logged = np.column_stack([frame[f"rho_err_H_{a}"].to_numpy() for a in "xyz"])
    init = frame["nav_initialised"].to_numpy()
    assert init.sum() > 500
    assert out["rho_err"][init] == pytest.approx(logged[init], abs=1e-9)
    assert out["nees"][init] == pytest.approx(frame["nees_trans"].to_numpy()[init], rel=1e-6)


def test_selection_rule() -> None:
    scores = [
        {"nees_mean": 12.0, "v_p997_m_s": [0.001, 0.001, 0.001]},
        {"nees_mean": 7.0, "v_p997_m_s": [0.002, 0.004, 0.002]},
        {"nees_mean": 5.0, "v_p997_m_s": [0.002, 0.003, 0.002]},
    ]
    assert tune_7b.choose(scores) is scores[2]
    assert tune_7b.choose([scores[0], {"nees_mean": 30.0, "v_p997_m_s": [0.0, 0.0, 0.0]}]) is scores[0]


def test_lock_out_guard_restarts_the_cw_ekf() -> None:
    """A CW EKF whose state is 3 m off rejects every good frame; after 20 it restarts from the measurement."""
    import numpy as np

    from gnc import cw_ekf, navigation
    from tests.test_navigation import hold_truth, run_navigator

    configs = configs_at_hold(CLEAN)
    navigator = navigation.from_config(configs, navigation.load_keypoints(), np.random.default_rng(21))
    out, truth = run_navigator(navigator, hold_truth(np.random.default_rng(22)), 30)
    assert navigator.cw_state is not None
    navigator.cw_state.x[1] += 3.0  # push the estimate 3 m along-track
    navigator.cw_state.covariance[:3, :3] *= 1e-4  # and make it confident
    out, _ = run_navigator(navigator, truth, 40)
    assert navigator.counts.get("cw_restarts", 0) == 1
    assert np.abs(out[-1][1].rho_error_H).max() < 0.5
