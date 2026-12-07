"""GNC-FDIR-09: an approach that does not reach HOLD ends in abort (docs/gnc_stall_timeout_design.md)."""

import copy

from gnc import config, mode_manager
from gnc.types import Mode, NavEstimate
from tests.test_mode_manager import acquire, nav

CONFIGS = config.load_configs()


def manager(timeout: float | None) -> mode_manager.ModeManager:
    gnc = copy.deepcopy(CONFIGS.gnc)
    if timeout is None:
        del gnc["modes"]["approach_timeout_s"]  # gnc.yaml sets it; absent is the old behaviour
    else:
        gnc["modes"]["approach_timeout_s"] = timeout
    return mode_manager.from_config(gnc, {**CONFIGS.scenario, "abort_trigger": "none"})


def stalled(t: float) -> NavEstimate:
    """An estimate held outside the hold box."""
    return nav(t, [0.0, -15.5, 0.0], [0.0, 0.002, 0.0])


def test_a_stalled_approach_aborts_after_the_time_out() -> None:
    m = manager(100.0)
    acquire(m)
    start = m.mode_entered
    state = mode_manager.update(m, stalled(start + 99.9), True, 0.0)
    assert state.mode == Mode.APPROACH
    state = mode_manager.update(m, stalled(start + 100.0), True, 0.0)
    assert state.mode == Mode.ABORT and state.abort_reason == "approach timeout" and "abort: approach timeout" in state.events


def test_the_time_out_does_not_run_in_hold() -> None:
    m = manager(100.0)
    acquire(m)
    t = m.mode_entered
    while m.mode == Mode.APPROACH:
        t += 0.1
        mode_manager.update(m, nav(t, [0.0, -13.0, 0.0], [0.0, 0.0, 0.0]), True, 0.0)
    assert mode_manager.update(m, stalled(t + 1000.0), True, 0.0).mode == Mode.HOLD


def test_without_the_key_there_is_no_time_out() -> None:
    m = manager(None)
    acquire(m)
    assert mode_manager.update(m, stalled(m.mode_entered + 1e6), True, 0.0).mode == Mode.APPROACH
