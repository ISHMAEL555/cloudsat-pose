"""Tests for the gnc config loading and provenance."""

import copy
import json

import numpy as np
import pytest

from gnc import config


def test_default_configs_load_and_validate() -> None:
    configs = config.load_configs()
    assert len(configs.vehicle["thrusters"]["list"]) == 12
    assert config.mean_motion(configs.scenario) == pytest.approx(1.0591e-3, rel=1e-3)


def test_validation_catches_bad_rates_and_hold_inside_keep_out() -> None:
    configs = config.load_configs()
    bad = copy.deepcopy(configs)
    bad.gnc["rates"]["control_hz"] = 7
    with pytest.raises(ValueError):
        config.validate(bad)
    bad = copy.deepcopy(configs)
    bad.scenario["constraints"]["keep_out_radius_m"] = 20.0
    with pytest.raises(ValueError):
        config.validate(bad)


def test_provenance_is_written(tmp_path) -> None:
    configs = config.load_configs()
    config.write_provenance(tmp_path, configs, seed=3)
    provenance = json.loads((tmp_path / "provenance.json").read_text())
    assert provenance["seed"] == 3
    assert len(provenance["commit"]) in (7, 40) or provenance["commit"] == "unknown"
    assert provenance["config_sha256"] == config.config_hash(configs)
    assert (tmp_path / "scenario.yaml").exists()


def test_a_scenario_can_override_the_navigation_settings(tmp_path) -> None:
    """7c: the CW EKF re-tuned on rendered seeds applies to the 7c scenarios only."""
    import yaml

    scenario = config.load_yaml(config.CONFIG_DIR / "scenario_7c_spin2.yaml")
    scenario["nav"] = {"cw_ekf": {"tau_s": 3.0}}
    path = tmp_path / "scenario.yaml"
    path.write_text(yaml.safe_dump(scenario))
    configs = config.load_configs(path)
    assert configs.nav["cw_ekf"]["tau_s"] == 3.0
    assert configs.nav["cw_ekf"]["q_v_m2_s3"] == config.load_yaml(config.CONFIG_DIR / "nav.yaml")["cw_ekf"]["q_v_m2_s3"]  # keys not overridden keep nav.yaml


def test_gnc_yaml_holds_the_adopted_design() -> None:
    """The long window, the ambiguity margin, the stall end and the approach time-out are the default design."""
    gnc = config.load_yaml(config.CONFIG_DIR / "gnc.yaml")
    thrusters = gnc["fdir"]["thrusters"]
    assert thrusters["long_window_steps"] == 100
    assert thrusters["long_detect_sigmas"] == 6.0
    assert thrusters["long_sigma_force_n"] == 0.0242
    assert thrusters["long_sigma_torque_nm"] == 0.00158
    assert thrusters["ambiguity_margin"] == 16.0
    assert gnc["abort"]["stall_end_s"] == 2.0
    assert gnc["modes"]["approach_timeout_s"] == 1500.0
