"""GNC-FDIR-07: the long-window thruster monitor in the loop (docs/gnc_long_window_design.md, LWM-02)."""

import copy
from dataclasses import replace

import numpy as np

from gnc import fdir, sim
from gnc.config import CONFIG_DIR, load_configs
from gnc.types import Mode, ThrusterCommand, Wrench

LONG = {"long_window_steps": 100, "long_detect_sigmas": 6.0, "long_sigma_force_n": 0.0242, "long_sigma_torque_nm": 0.00158}
DEAD = 3


def build(long: dict | None = LONG) -> sim.Simulation:
    """Return a 7a simulation with the thruster monitor, with or without the long window."""
    base = load_configs(CONFIG_DIR / "scenario_7a.yaml")
    scenario, gnc = copy.deepcopy(base.scenario), copy.deepcopy(base.gnc)
    scenario["fdir_thrusters"] = True
    if long is None:  # gnc.yaml sets the long window; absent is the old behaviour
        for key in LONG:
            del gnc["fdir"]["thrusters"][key]
    gnc["fdir"]["thrusters"].update(long or {})
    run = sim.build(replace(base, scenario=scenario, gnc=gnc), seed=0)
    run.modes.mode = Mode.HOLD
    run.omega_prev = np.zeros(3)
    return run


def feed(monkeypatch, run: sim.Simulation, steps: int, burst: float = 0.2, noise: np.ndarray | None = None) -> None:
    """Drive the monitors with a dead thruster commanded in bursts of 0.4 s every 3 s; with `noise`
    (per-step 1 sigma) there is no fault, only noise on top of the full accelerometer bias."""
    rng = np.random.default_rng(3)
    b = run.thruster_monitor.b_matrix
    for k in range(steps):
        thrust = np.zeros(12)
        thrust[DEAD] = burst if k % 30 < 4 else 0.0
        commanded = b @ thrust
        if noise is None:
            measured = commanded - b[:, DEAD] * thrust[DEAD]
        else:
            measured = commanded + np.r_[0.015, 0.0, 0.0, 0.0, 0.0, 0.0] + rng.normal(0.0, noise)
        run.last_command = ThrusterCommand(0.1 * k, thrust, thrust * 0.1, Wrench(0.1 * k, commanded[:3], commanded[3:]), 0.0)
        run.truth = replace(run.truth, t=0.1 * k)
        monkeypatch.setattr(fdir, "measured_wrench", lambda *args, m=measured: m)
        sim.monitor_thrusters(run, np.zeros(3), 0.1)


def test_without_the_config_key_there_is_no_long_monitor() -> None:
    """LWM-D6."""
    assert build(None).long_monitor is None
    long = build().long_monitor
    assert long.window == 100 and long.detect_sigmas == 6.0
    assert np.allclose(long.sigma_wrench, np.r_[np.full(3, 0.0242), np.full(3, 0.00158)])


def test_the_short_window_alone_misses_a_bursty_stuck_off_thruster(monkeypatch) -> None:
    """The diagnosed case: detected over 1 s, then the next window is quiet."""
    run = build(None)
    feed(monkeypatch, run, 600)
    assert run.thruster_monitor.fault is None


def test_the_long_window_isolates_it_and_aborts(monkeypatch) -> None:
    """LWM-D1, D2: also in HOLD."""
    run = build()
    feed(monkeypatch, run, 600)
    assert run.thruster_monitor.fault.index == DEAD and run.thruster_monitor.fault.kind == "stuck_off"
    assert run.abort_info["thruster_fault_long_window"] is True
    assert run.abort_info["thruster_fault_isolated_s"] == run.thruster_monitor.isolated_t
    assert run.modes.fdir_abort == "thruster stuck_off"


def test_the_first_isolation_wins(monkeypatch) -> None:
    """LWM-D4: after it neither monitor is fed."""
    run = build()
    feed(monkeypatch, run, 600)
    isolated, kept = run.thruster_monitor.isolated_t, len(run.long_monitor.residuals)
    feed(monkeypatch, run, 600)
    assert run.thruster_monitor.isolated_t == isolated and len(run.long_monitor.residuals) == kept


def test_the_long_monitor_is_not_fed_in_abort(monkeypatch) -> None:
    """LWM-D3."""
    run = build()
    run.modes.mode = Mode.ABORT
    feed(monkeypatch, run, 600)
    assert not run.long_monitor.residuals and run.thruster_monitor.fault is None


def test_no_isolation_on_noise_with_the_full_accelerometer_bias(monkeypatch) -> None:
    """LWM-D5: ten minutes of the stated scatter, per step, with 0.015 N of bias."""
    run = build()
    feed(monkeypatch, run, 6000, noise=np.sqrt(10) * np.r_[np.full(3, 0.06), np.full(3, 0.005)])
    assert run.thruster_monitor.fault is None
