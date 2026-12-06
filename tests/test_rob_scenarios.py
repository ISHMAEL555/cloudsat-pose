"""The robustness study's scenarios (docs/gnc_robustness_study.md, section 3)."""

import pytest
import yaml

from gnc.config import CONFIG_DIR
from gnc.report_robustness import ARMS, SETS

SOURCE = {"spin0": "tmo_mc_spin0", "abort": "tmo_mc_abort"}


def read(name: str) -> dict:
    """Return one scenario file."""
    return yaml.safe_load((CONFIG_DIR / f"scenario_{name}.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", SETS)
@pytest.mark.parametrize("arm", ARMS)
def test_each_scenario_is_the_adopted_design_plus_its_errors(arm: str, name: str) -> None:
    source, new = read(SOURCE[name]), read(f"rob_{arm}_{name}")
    assert new.pop("name") == f"rob_{arm}_{name}"
    source.pop("name")
    for key, level in ARMS[arm].items():
        assert new["dispersion"].pop(key) == level
    assert new == source


def test_the_nominal_arm_has_no_added_errors() -> None:
    assert not {"thrust_scale_error", "mass_error", "com_offset_m"} & set(read("rob_nominal_spin0")["dispersion"])
    assert read("rob_nominal_spin0")["gnc"]["modes"]["approach_timeout_s"] == 1500.0
