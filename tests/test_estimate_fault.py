"""The forced estimate error of the keep-out monitor's held-out test (GNC-FDIR-13, KOM-05; design note section 7).

`estimate_fault: {offset_m, duration_s}` in the scenario: from the first control step in HOLD, for duration_s,
the navigation estimate's position is moved offset_m along its own line of sight, away from the target.
Only what the controller, the mode manager and the abort see changes; the truth and the filter do not.
"""

import copy
from dataclasses import replace

import numpy as np
import pytest

from gnc import mode_manager, sim
from gnc.config import CONFIG_DIR, load_configs
from gnc.types import Mode
from tests.test_mode_manager import nav

FAULT = {"offset_m": 6.0, "duration_s": 60.0}


def built(fault: dict | None, mode: Mode = Mode.HOLD) -> sim.Simulation:
    base = load_configs(CONFIG_DIR / "scenario_7a.yaml")
    scenario = copy.deepcopy(base.scenario)
    if fault is None:
        scenario.pop("estimate_fault", None)
    else:
        scenario["estimate_fault"] = fault
    run = sim.build(replace(base, scenario=scenario), seed=0)
    run.modes.mode = mode
    return run


def test_without_the_key_the_estimate_is_untouched() -> None:
    run = built(None)
    estimate = nav(5.0, [0.0, -13.0, 0.0], [0.0, 0.0, 0.0])
    assert run.estimate_fault is None
    assert sim.force_estimate_error(run, estimate) is estimate


def test_the_estimate_moves_by_the_offset_along_its_line_of_sight_away_from_the_target() -> None:
    run = built(FAULT)
    out = sim.force_estimate_error(run, nav(5.0, [3.0, -12.0, 4.0], [0.0, 0.0, 0.0]))
    assert np.linalg.norm(out.rho_H) == pytest.approx(13.0 + 6.0)
    assert out.rho_H / np.linalg.norm(out.rho_H) == pytest.approx(np.array([3.0, -12.0, 4.0]) / 13.0)


def test_only_the_position_changes() -> None:
    run = built(FAULT)
    estimate = nav(5.0, [0.0, -13.0, 0.0], [0.01, 0.0, 0.0])
    out = sim.force_estimate_error(run, estimate)
    assert out.v_H == pytest.approx(estimate.v_H) and out.beta_AN == pytest.approx(estimate.beta_AN) and out.t == estimate.t


def test_the_window_starts_at_the_first_step_in_hold_and_lasts_the_duration() -> None:
    run = built(FAULT, Mode.APPROACH)
    before = nav(10.0, [0.0, -14.0, 0.0], [0.0, 0.0, 0.0])
    assert sim.force_estimate_error(run, before) is before  # not in HOLD yet
    run.modes.mode = Mode.HOLD
    start = 20.0
    for dt, expected in ((0.0, 19.0), (30.0, 19.0), (59.9, 19.0), (60.0, 13.0), (200.0, 13.0)):
        out = sim.force_estimate_error(run, nav(start + dt, [0.0, -13.0, 0.0], [0.0, 0.0, 0.0]))
        assert np.linalg.norm(out.rho_H) == pytest.approx(expected), dt


def test_it_acts_in_hold_only_for_its_start_and_never_restarts() -> None:
    run = built(FAULT)
    sim.force_estimate_error(run, nav(20.0, [0.0, -13.0, 0.0], [0.0, 0.0, 0.0]))
    run.modes.mode = Mode.APPROACH
    run.modes.mode = Mode.HOLD
    out = sim.force_estimate_error(run, nav(100.0, [0.0, -13.0, 0.0], [0.0, 0.0, 0.0]))
    assert np.linalg.norm(out.rho_H) == pytest.approx(13.0)


def test_a_wrong_estimate_does_not_trip_the_keep_out_check_of_the_mode_manager() -> None:
    """The case the monitor exists for: truth 7 m, estimate 13 m."""
    run = built(FAULT)
    run.modes.mode = Mode.HOLD
    out = sim.force_estimate_error(run, nav(5.0, [0.0, -7.0, 0.0], [0.0, 0.0, 0.0]))
    assert np.linalg.norm(out.rho_H) == pytest.approx(13.0)
    assert mode_manager.update(run.modes, out, False, 0.0).mode == Mode.HOLD
