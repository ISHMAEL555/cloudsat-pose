"""Tests for the abort burn: the closed-form envelope (GNC-FDIR-02) and the simulated cases."""

import copy

import numpy as np
import pytest

from gnc import abort_envelope, config, cw, sim
from gnc.types import NavEstimate

CONFIGS = config.load_configs()
N = config.mean_motion(CONFIGS.scenario)
ABORT = CONFIGS.gnc["abort"]
R_KO = CONFIGS.scenario["constraints"]["keep_out_radius_m"]


def test_design_envelope_stays_outside_the_keep_out_and_drifts_away() -> None:
    v_post = np.asarray(ABORT["v_post_H_m_s"], dtype=float)
    envelope = abort_envelope.evaluate(CONFIGS, v_post, ABORT["assumed_eps_v_m_s"])
    assert envelope.rule_ok  # v_post,y >= 2 e_total
    assert envelope.min_distance >= R_KO
    assert envelope.min_distance == pytest.approx(10.75, abs=0.05)
    assert envelope.smallest_drift_away > 0.0
    assert envelope.max_delta_v <= 0.15  # the GNC-GUI-03 abort line
    assert envelope.max_burn_s <= 12.0


def test_without_the_accelerometer_the_thrust_errors_break_the_abort() -> None:
    v_post = np.asarray(ABORT["v_post_H_m_s"], dtype=float)
    envelope = abort_envelope.evaluate(CONFIGS, v_post, ABORT["assumed_eps_v_m_s"], thrust_errors=True)
    assert envelope.min_distance < R_KO  # reported in the design note as the comparison case


def test_fallback_scaling_holds_to_a_loose_knowledge_bound() -> None:
    for eps_v in (0.01, 0.02):
        _, envelope = abort_envelope.fallback_design(CONFIGS, eps_v)
        assert envelope.min_distance >= R_KO and envelope.smallest_drift_away > 0.0 and envelope.rule_ok


def short_scenario(trigger: dict, rho0: list[float], duration: float) -> config.Configs:
    configs = copy.deepcopy(CONFIGS)
    configs.scenario["abort_trigger"] = trigger
    configs.scenario["chaser"]["rho0_H_m"] = rho0
    configs.scenario["duration_s"] = duration
    return configs


def closed_form_after_burn(log, burn_end_index: int) -> float:
    """Return the largest position error between the log after the burn and the CW closed form."""
    t = log["t"].to_numpy()
    xi = log.select(["x", "y", "z", "vx", "vy", "vz"]).to_numpy()
    xi0 = xi[burn_end_index]
    errors = [np.abs((cw.cw_stm(N, t[i] - t[burn_end_index]) @ xi0 - xi[i])[:3]).max() for i in range(burn_end_index, len(t))]
    return float(max(errors))


@pytest.mark.parametrize(
    "trigger, rho0, duration",
    [({"mode": "APPROACH", "range_m": 30.0}, [0.0, -36.0, 0.0], 600.0), ({"mode": "HOLD", "after_s": 60.0}, [0.0, -13.0, 0.0], 500.0)],
)
def test_simulated_abort_matches_the_closed_form_and_the_budget(tmp_path, trigger, rho0, duration) -> None:
    configs = short_scenario(trigger, rho0, duration)
    run_dir = tmp_path / "abort"
    summary = sim.run(configs, seed=0, run_dir=run_dir)
    assert summary["final_mode"] == "ABORT" and summary["abort_reason"] == "scripted"
    assert summary["burn_start_delay_s"] <= 0.1  # the burn is commanded on the trigger's control step
    assert summary["burn_residual_m_s"] < ABORT["eps_term_m_s"]
    assert summary["dv_abort_m_s"] <= 0.15
    assert summary["burn_duration_s"] <= 12.0
    assert summary["keep_out_violations"] == 0
    import polars as pl

    log = pl.read_parquet(run_dir / "log.parquet")
    active = log["burn_active"].to_numpy()
    burn_end = int(np.flatnonzero(active)[-1]) + 1
    # after the burn only the attitude couples fire; their net force is the allocation residual
    assert closed_form_after_burn(log, burn_end) < 1e-3
    # the achieved post-burn velocity is within the knowledge-plus-sensor budget of the command
    xi_end = log.select(["vx", "vy", "vz"]).to_numpy()[burn_end]
    v_post = np.asarray(ABORT["v_post_H_m_s"])
    budget = abort_envelope.evaluate(configs, v_post, 0.0).e_total  # sensor terms only, perfect knowledge in 7a
    assert np.abs(xi_end - v_post).max() < budget


def test_envelope_range_band_keeps_only_its_triggers() -> None:
    """7b: a band's bound applies to its own triggers. The accelerometer budget scales with the
    largest delta-v among the selected triggers, so a band is never worse than the full sweep."""
    from gnc import abort_envelope

    configs = config.load_configs()
    v_post = np.asarray(configs.gnc["abort"]["v_post_H_m_s"], dtype=float)
    full = abort_envelope.evaluate(configs, v_post, 0.005)
    near = abort_envelope.evaluate(configs, v_post, 0.005, ranges=(0.0, 50.0))
    far = abort_envelope.evaluate(configs, v_post, 0.005, ranges=(50.0, 1e9))
    assert min(near.min_distance, far.min_distance) >= full.min_distance - 1e-9
    assert near.e_total <= full.e_total and far.e_total <= full.e_total
    assert far.min_distance > near.min_distance  # far triggers start far from the keep-out sphere


def test_a_stalled_burn_ends_after_the_stall_time_and_not_before() -> None:
    """7e note 4 (revision 2): under 10% of the asked force, along it, for stall_end_s ends the burn as stalled."""
    from gnc import abort as ab  # noqa: PLC0415

    burn = ab.AbortBurn(np.array([0.06, 0.025, 0.0]), 0.01, 1e-3, 0.1, 1.0591e-3, stall_end_s=2.0)
    burn.active = burn.started = True
    asked = np.array([-1.5, 0.0, 0.0])
    for k in range(19):
        ab.record_delivery(burn, 0.1 * k, asked, np.array([-0.5, 0.0, 0.0]), 0.1)  # a third of it: not stalled
    assert burn.active and burn.stall_time == 0.0
    for k in range(19):
        ab.record_delivery(burn, 2.0 + 0.1 * k, asked, np.array([0.01, 0.02, 0.0]), 0.1)
    assert burn.active
    ab.record_delivery(burn, 3.9, asked, np.zeros(3), 0.1)
    assert not burn.active and burn.stalled and burn.end_t == 3.9


def test_without_a_stall_time_the_burn_never_ends_stalled() -> None:
    from gnc import abort as ab  # noqa: PLC0415

    burn = ab.AbortBurn(np.array([0.06, 0.025, 0.0]), 0.01, 1e-3, 0.1, 1.0591e-3)
    burn.active = burn.started = True
    for k in range(100):
        ab.record_delivery(burn, 0.1 * k, np.array([-1.5, 0.0, 0.0]), np.zeros(3), 0.1)
    assert burn.active and not burn.stalled


def test_an_abort_late_in_hold_runs_its_burn_and_coast_past_the_hold_timer() -> None:
    """7e note 15: the run used to stop hold_duration_s after HOLD entry even with an abort under way, which
    cut the burn or the coast after it. An abort 290 s into a 300 s HOLD now runs its burn and is logged
    for post_burn_log_s after the abort."""
    configs = short_scenario({"mode": "HOLD", "after_s": 290.0}, [0.0, -13.0, 0.0], 1000.0)
    summary = sim.run(configs, seed=0)
    assert summary["final_mode"] == "ABORT" and summary["abort_reason"] == "scripted"
    assert summary["burn_residual_m_s"] < ABORT["eps_term_m_s"]
    assert summary["duration_s"] >= summary["abort_entered_s"] + ABORT["post_burn_log_s"] - 0.2  # the stop counts from abort entry
    assert summary["duration_s"] > summary["hold_entered_s"] + 300.0 + 10.0
