"""The ambiguity guard's tuning scenarios (docs/gnc_ambiguity_guard_design.md, section 5)."""

import pytest
import yaml

from gnc.config import CONFIG_DIR
from gnc.make_amg_scenarios import FAULT_SETS, MARGINS


def read(name: str) -> dict:
    """Return one scenario file."""
    return yaml.safe_load((CONFIG_DIR / f"scenario_{name}.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("margin", MARGINS)
@pytest.mark.parametrize("name", FAULT_SETS)
def test_each_tuning_scenario_is_its_lwm_one_plus_the_margin(name: str, margin: int) -> None:
    """The arms differ only by the margin."""
    base, new = read(f"lwm_mc_{name}"), read(f"amg_tune_m{margin}_{name}")
    assert new.pop("name") == f"amg_tune_m{margin}_{name}"
    base.pop("name")
    assert new["gnc"]["fdir"]["thrusters"].pop("ambiguity_margin") == float(margin)
    assert new == base
