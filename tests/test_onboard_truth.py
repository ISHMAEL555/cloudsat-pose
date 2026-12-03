"""Onboard logic uses estimates and the vehicle's configured values, not truth (docs/gnc_onboard_truth.md)."""

import copy
from dataclasses import replace

import numpy as np
import pytest

from gnc import abort, control, fdir, navigation, sim
from gnc.config import CONFIG_DIR, load_configs
from gnc.types import Mode


def configs(**scenario_changes):
    """Return the 7a scenario (perfect navigation) with changes."""
    base = load_configs(CONFIG_DIR / "scenario_7a.yaml")
    scenario = copy.deepcopy(base.scenario)
    scenario.update(scenario_changes)
    return replace(base, scenario=scenario)


def estimate_at(monkeypatch, distance_m: float) -> None:
    """Make navigation report the target at distance_m along -y, whatever the truth is."""
    perfect = navigation.perfect
    monkeypatch.setattr(navigation, "perfect", lambda truth, dcm: replace(perfect(truth, dcm), rho_H=np.array([0.0, -distance_m, 0.0])))


@pytest.mark.parametrize("true_m, estimated_m, aborts", [(30.0, 6.0, True), (6.0, 30.0, False)])
def test_the_keep_out_abort_acts_on_the_estimate(monkeypatch, true_m: float, estimated_m: float, aborts: bool) -> None:
    """OBT-01."""
    run = sim.build(configs(), seed=0)
    run.truth = replace(run.truth, rho_H=np.array([0.0, -true_m, 0.0]))
    run.modes.mode = Mode.APPROACH
    run.impulse["last_thrust"] = 0.0
    estimate_at(monkeypatch, estimated_m)
    _, mode, _ = sim.control_step(run, 0.1, guidance_due=False)
    assert (mode.abort_reason == "keep-out breach") is aborts


def heavier_truth(monkeypatch) -> None:
    """Give the truth bodies twice the configured mass and inertia."""
    build = sim.build

    def altered(*args, **kwargs):
        run = build(*args, **kwargs)
        run.bodies = replace(run.bodies, chaser_mass=2.0 * run.bodies.chaser_mass, chaser_inertia=2.0 * run.bodies.chaser_inertia)
        return run

    monkeypatch.setattr(sim, "build", altered)


def spy(monkeypatch, module, name: str) -> list[tuple]:
    """Record the arguments of module.name, which still runs."""
    calls: list[tuple] = []
    real = getattr(module, name)
    monkeypatch.setattr(module, name, lambda *args: (calls.append(args), real(*args))[1])
    return calls


def test_the_thruster_monitor_gets_the_gyro_rate_and_the_configured_vehicle(monkeypatch) -> None:
    """OBT-02: a rate offset on the estimate reaches the monitor; a heavier truth does not."""
    perfect = navigation.perfect
    offset = np.array([0.5, 0.0, 0.0])
    monkeypatch.setattr(navigation, "perfect", lambda truth, dcm: replace(perfect(truth, dcm), omega_AN=truth.omega_AN + offset))
    heavier_truth(monkeypatch)
    calls = spy(monkeypatch, fdir, "measured_wrench")
    cfg = configs(duration_s=1.0, fdir_thrusters=True)
    sim.run(cfg, seed=0)
    assert calls
    for mass, inertia, _, omega_start, omega_end, _ in calls:
        assert mass == cfg.vehicle["mass_kg"]
        assert np.array_equal(inertia, np.array(cfg.vehicle["inertia_kg_m2"]))
        assert omega_start[0] > 0.4 and omega_end[0] > 0.4


def test_the_controller_and_the_abort_burn_get_the_configured_mass(monkeypatch) -> None:
    """OBT-03."""
    heavier_truth(monkeypatch)
    wrench_calls, burn_calls = spy(monkeypatch, control, "wrench"), spy(monkeypatch, abort, "force")
    cfg = configs()
    run = sim.build(cfg, seed=0)
    run.modes.mode = Mode.ABORT
    run.impulse["last_thrust"] = 0.0
    sim.control_step(run, 0.1, guidance_due=False)
    assert wrench_calls[0][-1] == cfg.vehicle["mass_kg"]
    assert burn_calls[0][-1] == cfg.vehicle["mass_kg"]
