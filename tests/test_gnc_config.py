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
