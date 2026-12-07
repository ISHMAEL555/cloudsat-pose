"""GNC-FDIR-08: the thruster monitor's ambiguity guard (docs/gnc_ambiguity_guard_design.md)."""

import copy
from dataclasses import replace

import numpy as np
import pytest

from gnc import fdir, sim
from gnc.config import CONFIG_DIR, load_configs
from gnc.types import Mode, ThrusterCommand, Wrench

SIGMA = np.r_[np.full(3, 0.06), np.full(3, 0.005)]
LONG = {"long_window_steps": 100, "long_detect_sigmas": 6.0, "long_sigma_force_n": 0.0242, "long_sigma_torque_nm": 0.00158}


def build(extra: dict | None = None, drop: tuple[str, ...] = ()) -> sim.Simulation:
    """Return a 7a simulation with the thruster monitor and extra thruster settings."""
    base = load_configs(CONFIG_DIR / "scenario_7a.yaml")
    scenario, gnc = copy.deepcopy(base.scenario), copy.deepcopy(base.gnc)
    scenario["fdir_thrusters"] = True
    gnc["fdir"]["thrusters"].update(extra or {})
    for key in drop:
        del gnc["fdir"]["thrusters"][key]
    run = sim.build(replace(base, scenario=scenario, gnc=gnc), seed=0)
    run.modes.mode = Mode.HOLD
    run.omega_prev = np.zeros(3)
    return run


def dead_at(b: np.ndarray, dead: int, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the noise-free residual and mean command of a stuck-off thruster commanded at `level`."""
    thrust = np.zeros(12)
    thrust[dead] = level
    return -level * b[:, dead], thrust


@pytest.mark.parametrize("dead", range(12))
def test_the_exact_twin_tie_is_refused_only_with_a_margin(dead: int) -> None:
    """At full thrust "dead stuck off" and "twin stuck on" fit exactly; without a margin one is still named."""
    b = build().allocator.b_matrix
    residual, thrust = dead_at(b, dead, 1.0)
    assert fdir.isolate(b, residual, thrust, 1.0, SIGMA) is not None
    assert fdir.isolate(b, residual, thrust, 1.0, SIGMA, margin=4.0) is None


@pytest.mark.parametrize("dead", range(12))
def test_a_clear_fault_is_still_isolated(dead: int) -> None:
    """At half thrust the twin predicts twice the residual."""
    b = build().allocator.b_matrix
    residual, thrust = dead_at(b, dead, 0.5)
    fault = fdir.isolate(b, residual, thrust, 1.0, SIGMA, margin=16.0)
    assert (fault.index, fault.kind) == (dead, "stuck_off")


def test_a_refusal_is_counted_and_monitoring_continues() -> None:
    """AG-D4, AG-D5."""
    b = build().allocator.b_matrix
    monitor = fdir.ThrusterMonitor(b, 1.0, SIGMA, ambiguity_margin=4.0)
    for level, steps in ((1.0, 20), (0.5, 30)):
        residual, thrust = dead_at(b, 2, level)
        for k in range(steps):
            fdir.monitor_step(monitor, 0.1 * k, residual, np.zeros(6), thrust)
        if level == 1.0:
            assert monitor.fault is None and monitor.ambiguous == 1
    assert (monitor.fault.index, monitor.fault.kind) == (2, "stuck_off")


def test_a_detection_that_no_thruster_explains_is_not_counted() -> None:
    """Only a refusal for ambiguity counts."""
    b = build().allocator.b_matrix
    monitor = fdir.ThrusterMonitor(b, 1.0, SIGMA, ambiguity_margin=4.0)
    for k in range(40):
        fdir.monitor_step(monitor, 0.1 * k, np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]), np.zeros(6), np.zeros(12))
    assert monitor.fault is None and monitor.ambiguous == 0


def test_without_the_config_key_the_margin_is_zero() -> None:
    """AG-D3."""
    run = build(LONG, drop=("ambiguity_margin",))  # gnc.yaml sets it; absent is the old behaviour
    assert run.thruster_monitor.ambiguity_margin == 0.0 and run.long_monitor.ambiguity_margin == 0.0


def test_the_configured_margin_reaches_both_monitors() -> None:
    """AG-D2."""
    run = build({**LONG, "ambiguity_margin": 9.0})
    assert run.thruster_monitor.ambiguity_margin == 9.0 and run.long_monitor.ambiguity_margin == 9.0


@pytest.mark.parametrize("margin", (0.0, 4.0))
def test_the_run_reports_refused_windows(monkeypatch, margin: float) -> None:
    """AG-D5: the summary field exists only when something was refused."""
    run = build({"ambiguity_margin": margin})
    b = run.thruster_monitor.b_matrix
    for k in range(40):
        thrust = np.zeros(12)
        thrust[2] = 1.0
        commanded = b @ thrust
        run.last_command = ThrusterCommand(0.1 * k, thrust, thrust * 0.1, Wrench(0.1 * k, commanded[:3], commanded[3:]), 0.0)
        run.truth = replace(run.truth, t=0.1 * k)
        monkeypatch.setattr(fdir, "measured_wrench", lambda *args, m=commanded - b[:, 2]: m)
        sim.monitor_thrusters(run, np.zeros(3), 0.1)
    if margin:
        assert run.thruster_monitor.fault is None and run.abort_info["thruster_ambiguous_windows"] == 2
    else:
        assert run.thruster_monitor.fault.index == 0 and "thruster_ambiguous_windows" not in run.abort_info
