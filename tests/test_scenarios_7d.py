"""The 7d scenarios carry the tuned settings (docs/gnc_7d_design.md, sections 5 and 18)."""

import pytest

from gnc import config, sim
from gnc.config import CONFIG_DIR

RENDERED = ("scenario_7d_spin0", "scenario_7d_spin2", "scenario_7d_backlit")
MONTE_CARLO = ("scenario_7d_mc_spin0", "scenario_7d_mc_spin2", "scenario_7d_mc_backlit",
               "scenario_7d_mc_fault_stuck_on", "scenario_7d_mc_fault_stuck_off", "scenario_7d_mc_abort")


@pytest.mark.parametrize("name", RENDERED + MONTE_CARLO)
def test_the_7d_scenarios_use_the_refit_and_the_guarded_restart(name: str) -> None:
    """Every 7d scenario: the refitted MEKF model, FDIR with the guarded restart, attitude knowledge on."""
    configs = config.load_configs(CONFIG_DIR / f"{name}.yaml")
    assert configs.nav["mekf"]["overrides"] == {"tau_s": 3.0, "correlated_fraction_of_r": 0.8}
    assert configs.nav["fdir"]["enabled"] and configs.nav["fdir"]["guarded_restart"]
    assert configs.nav["attitude_knowledge"]["enabled"]


@pytest.mark.parametrize("name", MONTE_CARLO)
def test_the_monte_carlo_scenarios_build_with_the_field_and_without_the_rejection_abort(name: str) -> None:
    """The synthetic 7d runs build with the view-field generator, the refitted MEKF and no rejection abort."""
    s = sim.build(config.load_configs(CONFIG_DIR / f"{name}.yaml"), 10000)
    assert s.navigator.view_model is not None and s.navigator.guarded_restart
    assert s.navigator.tau_mekf == pytest.approx(3.0) and s.navigator.fraction_mekf == pytest.approx(0.8)
    assert s.modes.vision_reject_frames is None
