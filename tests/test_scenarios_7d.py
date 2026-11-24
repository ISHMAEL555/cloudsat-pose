"""The 7d scenarios carry the tuned settings (docs/gnc_7d_design.md, sections 5 and 18)."""

import numpy as np
from pathlib import Path

import pytest

from gnc import config, measurement_model, sim, view_field
from gnc.config import CONFIG_DIR

REPO = Path(__file__).resolve().parent.parent
FIELD = REPO / "results" / "gnc" / "view_sweep" / "field.npz"  # 5.8 MB, not in git: the v2.0 release asset or gnc/view_sweep.py
needs_field = pytest.mark.skipif(not FIELD.exists(), reason="needs the view field (results/gnc/view_sweep/field.npz), not in git")

RENDERED = ("scenario_7d_spin0", "scenario_7d_spin2", "scenario_7d_backlit")
MONTE_CARLO = ("scenario_7d_mc_spin0", "scenario_7d_mc_spin2", "scenario_7d_mc_backlit",
               "scenario_7d_mc_fault_stuck_on", "scenario_7d_mc_fault_stuck_off", "scenario_7d_mc_fault_long", "scenario_7d_mc_abort")


@pytest.mark.parametrize("name", RENDERED + MONTE_CARLO)
def test_the_7d_scenarios_use_the_refit_and_the_guarded_restart(name: str) -> None:
    """Every 7d scenario: the refitted MEKF model, FDIR with the guarded restart, attitude knowledge on."""
    configs = config.load_configs(CONFIG_DIR / f"{name}.yaml")
    assert configs.nav["mekf"]["overrides"] == {"tau_s": 3.0, "correlated_fraction_of_r": 0.8}
    assert configs.nav["fdir"]["enabled"] and configs.nav["fdir"]["guarded_restart"]
    assert configs.nav["attitude_knowledge"]["enabled"]


@needs_field
@pytest.mark.parametrize("name", MONTE_CARLO)
def test_the_monte_carlo_scenarios_build_with_the_field_and_without_the_rejection_abort(name: str) -> None:
    """The synthetic 7d runs build with the view-field generator, the refitted MEKF and no rejection abort."""
    s = sim.build(config.load_configs(CONFIG_DIR / f"{name}.yaml"), 10000)
    assert s.navigator.view_model is not None and s.navigator.guarded_restart
    assert s.navigator.tau_mekf == pytest.approx(3.0) and s.navigator.fraction_mekf == pytest.approx(0.8)
    assert s.modes.vision_reject_frames is None


@needs_field
def test_the_field_generator_injects_the_long_fault_only() -> None:
    """In field runs the scenario's long fault replaces solved frames; the 7b model's random bursts do not."""
    s = sim.build(config.load_configs(CONFIG_DIR / "scenario_7d_mc_fault_long.yaml"), 10000)
    nav = s.navigator
    assert nav.model.long_fault_frames == 20 and nav.model.long_fault_kind == "long_fault"
    nav.model.events = [measurement_model.Event("burst", 10.0, 10), measurement_model.Event("long_fault", 20.0, 20)]
    beta, r = np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 13.0])
    kinds = {t: view_field.generate(nav.view_model, nav.model, t, beta, r).kind for t in (10.5, 20.5, 21.0)}
    assert kinds[10.5] != "burst"
    solved = [k for t, k in kinds.items() if t >= 20.0 and k != "failed"]
    assert solved and all(k == "long_fault" for k in solved)
    first = view_field.generate(nav.view_model, nav.model, 21.5, beta, r)
    second = view_field.generate(nav.view_model, nav.model, 21.6, beta, r)
    if first.valid and second.valid:  # one fixed wrong pose for the whole fault
        assert np.allclose(first.r_C, second.r_C)


@pytest.mark.parametrize("name", ("scenario_7d_spin2", "scenario_7d_mc_fault_stuck_on", "scenario_7d_mc_fault_stuck_off"))
def test_the_thruster_monitor_carries_the_misalignment_and_aborts_on_isolation(name: str) -> None:
    """Revision 6 (note 19): the monitor's no-fault scatter includes the 2 deg alignment budget, and an
    isolated thruster fault aborts."""
    if "_mc_" in name and not FIELD.exists():
        pytest.skip("needs the view field (results/gnc/view_sweep/field.npz), not in git")
    s = sim.build(config.load_configs(CONFIG_DIR / f"{name}.yaml"), 10000)
    assert s.thruster_monitor is not None and s.thruster_monitor.misalignment_var is not None
    assert s.thruster_monitor.misalignment_var.shape == (12, 6)
    assert s.configs.gnc["fdir"]["thrusters"]["abort_on_isolation"]


@pytest.mark.parametrize("name", RENDERED + MONTE_CARLO)
def test_the_7d_scenarios_carry_the_tuned_nis_bound(name: str) -> None:
    """Note 19: the 4.4 rule on the tuning runs gives 13.7 (results/gnc/nis_bound_7d.json); the window is built."""
    if "_mc_" in name and not FIELD.exists():
        pytest.skip("needs the view field (results/gnc/view_sweep/field.npz), not in git")
    configs = config.load_configs(CONFIG_DIR / f"{name}.yaml")
    assert configs.nav["fdir"]["nis_bound"] == pytest.approx(13.7)
    s = sim.build(configs, 10000)
    assert s.navigator.nis_window is not None and s.navigator.nis_window.bound == pytest.approx(13.7)


def test_nav_override_merges_into_the_nav_block_only() -> None:
    """7e: the Monte Carlo runner's --nav-override changes the named nav keys and nothing else."""
    from gnc import config, monte_carlo  # noqa: PLC0415

    base = config.load_configs(config.CONFIG_DIR / "scenario_7d_mc_spin2.yaml")
    out = monte_carlo.with_nav_override(base, {"fdir": {"disagreement_restart": "none", "streak_restart_frames": 50}})
    assert out.nav["fdir"]["disagreement_restart"] == "none" and out.nav["fdir"]["streak_restart_frames"] == 50
    assert out.nav["fdir"]["nis_bound"] == base.nav["fdir"]["nis_bound"] and out.nav["cw_ekf"] == base.nav["cw_ekf"]
    assert out.scenario == base.scenario and monte_carlo.with_nav_override(base, None) is base
