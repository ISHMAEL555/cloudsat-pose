"""The frozen 7e scenarios (docs/gnc_7e_design.md, sections 9 and 14): each is its 7d scenario with the 7e
settings, and a scenario's gnc block reaches the run's GNC config."""

from pathlib import Path

import pytest
import yaml

from gnc import config, make_7e_scenarios, sim
from gnc.config import CONFIG_DIR

REPO = Path(__file__).resolve().parent.parent
FIELD = REPO / "results" / "gnc" / "view_sweep" / "field.npz"  # 5.8 MB, not in git: the v2.0 release asset or gnc/view_sweep.py
needs_field = pytest.mark.skipif(not FIELD.exists(), reason="needs the view field (results/gnc/view_sweep/field.npz), not in git")


@pytest.mark.parametrize("source", make_7e_scenarios.SOURCES)
def test_each_7e_scenario_is_its_7d_scenario_with_the_7e_settings(source: str) -> None:
    name = source.replace("7d_", "7e_", 1)
    ours = yaml.safe_load((CONFIG_DIR / f"scenario_{name}.yaml").read_text(encoding="utf-8"))
    theirs = yaml.safe_load((CONFIG_DIR / f"scenario_{source}.yaml").read_text(encoding="utf-8"))
    accelerometer = ours["nav"]["cw_ekf"]["accelerometer_input"]
    assert ours == make_7e_scenarios.version_7e(theirs, name, accelerometer)
    configs = config.load_configs(CONFIG_DIR / f"scenario_{name}.yaml")
    fdir = configs.nav["fdir"]
    assert (fdir["disagreement_restart"], fdir["streak_restart_frames"], fdir["streak_restart_limit"]) == ("none", 150, [3, 300.0])
    assert configs.gnc["abort"]["stall_end_s"] == 2.0 and configs.nav["backend"] == "python"
    assert fdir["nis_bound"] == pytest.approx(13.7)  # the 7d settings stay


def test_a_scenario_gnc_block_overrides_gnc_yaml_key_by_key(tmp_path) -> None:
    import yaml

    scenario = config.load_yaml(CONFIG_DIR / "scenario_7e_mc_spin2.yaml")
    scenario["gnc"] = {"abort": {"stall_end_s": None}}
    path = tmp_path / "scenario.yaml"
    path.write_text(yaml.safe_dump(scenario))
    base = config.load_configs(path)
    ours = config.load_configs(CONFIG_DIR / "scenario_7e_mc_spin2.yaml")
    assert base.gnc["abort"]["stall_end_s"] is None and ours.gnc["abort"]["stall_end_s"] == 2.0
    rest = {k: v for k, v in ours.gnc["abort"].items() if k != "stall_end_s"}
    assert rest == {k: v for k, v in base.gnc["abort"].items() if k != "stall_end_s"}
    assert {k: v for k, v in ours.gnc.items() if k != "abort"} == {k: v for k, v in base.gnc.items() if k != "abort"}


@needs_field
def test_the_7e_stall_setting_reaches_the_abort_burn() -> None:
    s = sim.build(config.load_configs(CONFIG_DIR / "scenario_7e_mc_spin2.yaml"), 13000)
    assert s.burn.stall_end_s == 2.0
    assert s.navigator.fdir.restart_mode == "none" and s.navigator.fdir.streak_frames == 150


@pytest.mark.parametrize("name", list(make_7e_scenarios.PERF))
def test_the_perf_scenarios_run_the_cpp_filters_with_the_7e_settings(name: str) -> None:
    configs = config.load_configs(CONFIG_DIR / f"scenario_{name}.yaml")
    assert configs.nav["backend"] == "cpp" and configs.nav["fdir"]["streak_restart_frames"] == 150
    assert configs.gnc["abort"]["stall_end_s"] == 2.0 and configs.scenario["target"]["spin_deg_s"] == 2.0
