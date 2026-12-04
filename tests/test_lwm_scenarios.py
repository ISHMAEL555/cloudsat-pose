"""The long-window campaign's scenarios (docs/gnc_long_window_design.md, LWM-D6)."""

import pytest
import yaml

from gnc.config import CONFIG_DIR
from gnc.make_lwm_scenarios import SETS

CHOSEN = {"long_window_steps": 100, "long_detect_sigmas": 6.0, "long_sigma_force_n": 0.0242, "long_sigma_torque_nm": 0.00158}


def read(name: str) -> dict:
    """Return one scenario file."""
    return yaml.safe_load((CONFIG_DIR / f"scenario_{name}.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", SETS)
def test_each_lwm_scenario_is_its_7f_one_plus_the_chosen_long_window(name: str) -> None:
    """Nothing else changes, so the two arms differ only by the long monitor."""
    base, new = read(f"7f_mc_{name}"), read(f"lwm_mc_{name}")
    assert new.pop("name") == f"lwm_mc_{name}"
    base.pop("name")
    assert new["gnc"]["fdir"].pop("thrusters") == CHOSEN
    if not new["gnc"]["fdir"]:
        del new["gnc"]["fdir"]
    assert new == base
