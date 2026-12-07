"""GNC-FDIR-04 in the loop: a thruster stuck on is isolated within 5 s, valved off and aborts on (7d note 4.5, 16, 19)."""
import copy

import numpy as np
import pytest

from gnc import sim
from gnc.config import CONFIG_DIR, load_configs


def run_with(fault: dict | None, duration_s: float = 300.0, monitor: bool = True, abort_on_isolation: bool = True) -> dict:
    """Run the 7a scenario (perfect navigation) for a while with an injected fault."""
    base = load_configs(CONFIG_DIR / "scenario_7a.yaml")
    scenario = copy.deepcopy(base.scenario)
    scenario.update(duration_s=duration_s, fdir_thrusters=monitor)
    if fault is not None:
        scenario["thruster_fault"] = fault
    gnc = copy.deepcopy(base.gnc)
    gnc["fdir"]["thrusters"]["abort_on_isolation"] = abort_on_isolation
    return sim.run(base.__class__(**{**base.__dict__, "scenario": scenario, "gnc": gnc}), seed=0)


@pytest.mark.parametrize("index", [5, 8])
def test_stuck_on_is_isolated_valved_off_and_aborts(index: int) -> None:
    """The fault is found within 5 s, the right thruster is named, and the run aborts on it without a
    violation (revision 6, note 19: eleven thrusters cannot hold)."""
    out = run_with({"index": index, "kind": "stuck_on", "start_s": 200.0})
    assert out["thruster_fault_index"] == index and out["thruster_fault_kind"] == "stuck_on"
    assert out["thruster_fault_isolated_s"] - 200.0 <= 5.0
    assert out["keep_out_violations"] == 0 and out["corridor_violations"] == 0
    assert out["final_mode"] == "ABORT" and out["abort_reason"] == "thruster stuck_on"
    assert out["abort_entered_s"] - out["thruster_fault_isolated_s"] <= 0.2


def test_without_the_abort_rule_the_run_goes_on_on_eleven() -> None:
    """The revision-3 behaviour, kept behind the flag: isolation, valve closed, no abort."""
    out = run_with({"index": 5, "kind": "stuck_on", "start_s": 200.0}, abort_on_isolation=False)
    assert out["thruster_fault_index"] == 5 and out["final_mode"] != "ABORT"


def test_monitor_is_silent_without_a_fault() -> None:
    """With the monitor on and no fault the run is identical to the run without the monitor."""
    with_monitor, without = run_with(None, 250.0, True), run_with(None, 250.0, False)
    assert "thruster_fault_index" not in with_monitor
    for key in ("dv_total_m_s", "min_distance_m", "pointing_error_max_deg"):
        assert np.isclose(with_monitor[key], without[key], rtol=0, atol=0)


def test_misaligned_matrix_keeps_magnitudes_and_turns_directions() -> None:
    """Each thruster keeps 1 N per N of command; directions turn by about the stated sigma."""
    from gnc.config import CONFIG_DIR, load_yaml

    vehicle = load_yaml(CONFIG_DIR / "vehicle.yaml")
    b_true = sim.misaligned_matrix(vehicle, 2.0, np.random.default_rng(0))
    nominal = np.array([t["direction_A"] for t in vehicle["thrusters"]["list"]], dtype=float)
    assert np.allclose(np.linalg.norm(b_true[:3], axis=0), 1.0)
    angles = np.rad2deg(np.arccos(np.clip(np.sum(b_true[:3].T * nominal, axis=1), -1, 1)))
    assert 0.5 < np.median(angles) < 6.0


def test_drawn_fault_is_seeded_and_in_range() -> None:
    """A random fault draws its thruster and start time per seed, reproducibly."""
    spec = {"index": "random", "kind": "stuck_off", "start_s": [100.0, 200.0]}
    a, b = sim.drawn_fault(spec, 5, 12), sim.drawn_fault(spec, 5, 12)
    assert a == b and 0 <= a["index"] < 12 and 100.0 <= a["start_s"] <= 200.0 and a["kind"] == "stuck_off"
    assert sim.drawn_fault({"index": 3, "kind": "stuck_on", "start_s": 50.0}, 5, 12)["index"] == 3
    assert sim.drawn_fault(None, 5, 12) is None


def test_drawn_abort_is_seeded_and_in_range() -> None:
    """A random abort trigger is in HOLD or APPROACH, in range, reproducibly; a fixed one is kept."""
    spec = {"mode": "random", "approach_range_m": [13.5, 30.0], "hold_after_s": [0.0, 280.0], "hold_share": 0.5}
    draws = [sim.drawn_abort(spec, s) for s in range(200)]
    assert draws[7] == sim.drawn_abort(spec, 7)
    hold = [d for d in draws if d["mode"] == "HOLD"]
    assert 60 < len(hold) < 140 and all(0.0 <= d["after_s"] <= 280.0 for d in hold)
    assert all(13.5 <= d["range_m"] <= 30.0 for d in draws if d["mode"] == "APPROACH")
    assert sim.drawn_abort("none", 3) == "none"


def hold_fault_run(index: int, reorient: bool) -> dict:
    """Thruster `index` stuck on 60 s after the 7a scenario's HOLD entry (1464.5 s), run on for 900 s."""
    base = load_configs(CONFIG_DIR / "scenario_7a.yaml")
    scenario = copy.deepcopy(base.scenario)
    scenario.update(duration_s=2425.0, fdir_thrusters=True, thruster_fault={"index": index, "kind": "stuck_on", "start_s": 1525.0})
    gnc = copy.deepcopy(base.gnc)
    gnc["abort"]["reorient_on_fault"] = reorient
    gnc["abort"]["stall_end_s"] = None  # the 7d abort: gnc.yaml now ends a stalled burn
    return sim.run(base.__class__(**{**base.__dict__, "scenario": scenario, "gnc": gnc}), seed=0)


@pytest.fixture(scope="module")
def hold_faults() -> dict:
    return {(5, False): hold_fault_run(5, False), (5, True): hold_fault_run(5, True), (8, True): hold_fault_run(8, True)}


def test_without_a_radial_thruster_the_rolled_abort_delivers_the_burn(hold_faults) -> None:
    """Note 20: thruster 5 out leaves no +x_H force at the pointing attitude. The old abort commands about
    2.4 m/s and never completes the burn (7e 4.2: it delivers almost none of it); rolled about the
    boresight, it completes it and stays clear."""
    old, new = hold_faults[(5, False)], hold_faults[(5, True)]
    assert old["abort_reason"] == new["abort_reason"] == "thruster stuck_on"
    assert old["dv_abort_commanded_m_s"] > 1.0 and old["dv_abort_m_s"] < 0.1 and old["burn_residual_m_s"] > 0.03
    assert new["abort_attitude"] == "rolled" and new["burn_residual_m_s"] < 0.002 and new["dv_abort_m_s"] < 0.1
    assert 0.0 < new["burn_start_delay_s"] < 60.0
    assert new["keep_out_violations"] == 0 and new["min_distance_m"] > old["min_distance_m"]


def test_without_a_boresight_thruster_the_abort_turns_away(hold_faults) -> None:
    """Thruster 8 out leaves no +y_H force; the abort turns the boresight from the target and burns."""
    out = hold_faults[(8, True)]
    assert out["abort_attitude"] == "away" and out["burn_residual_m_s"] < 0.002 and out["keep_out_violations"] == 0
