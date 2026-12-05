"""The ambiguity guard's scenarios (docs/gnc_ambiguity_guard_design.md, sections 5 and 6)."""

import pytest
import yaml

from gnc.config import CONFIG_DIR
from gnc.make_amg_scenarios import CHOSEN, FAULT_SETS, HELDOUT, MARGINS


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


def test_the_held_out_margin_is_the_one_the_rule_chose() -> None:
    """Section 9."""
    assert CHOSEN == 16


def test_the_held_out_set_is_that_of_section_6() -> None:
    """Four sets with the long window, and stuck off with it off."""
    assert HELDOUT == {**{f"amg_mc_{n}": f"lwm_mc_{n}" for n in ("spin0", "abort", "fault_stuck_off", "fault_stuck_on")},
                       "amg_mc_fault_stuck_off_short": "7f_mc_fault_stuck_off"}


@pytest.mark.parametrize("name", HELDOUT)
def test_each_held_out_scenario_is_its_source_plus_the_chosen_margin(name: str) -> None:
    """The arms differ only by the margin."""
    base, new = read(HELDOUT[name]), read(name)
    assert new.pop("name") == name
    base.pop("name")
    thrusters = new["gnc"]["fdir"]["thrusters"]
    assert thrusters.pop("ambiguity_margin") == float(CHOSEN)
    for holder, key in ((new["gnc"]["fdir"], "thrusters"), (new["gnc"], "fdir")):
        if not holder[key]:
            del holder[key]
    assert new == base
