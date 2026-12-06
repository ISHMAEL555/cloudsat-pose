"""The stalled approach's held-out scenarios (docs/gnc_stall_timeout_design.md, section 6)."""

import pytest
import yaml

from gnc.config import CONFIG_DIR
from gnc.report_timeout import SETS

# set: the adopted design's source scenario; all but the last gain the ambiguity margin here
SOURCES = {**{name: f"lwm_mc_{name}" for name in SETS if name != "stuck_off_short"}, "stuck_off_short": "amg_mc_fault_stuck_off_short"}


def read(name: str) -> dict:
    """Return one scenario file."""
    return yaml.safe_load((CONFIG_DIR / f"scenario_{name}.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", SETS)
def test_each_base_scenario_is_the_adopted_design(name: str) -> None:
    source, base = read(SOURCES[name]), read(f"tmob_mc_{name}")
    assert base.pop("name") == f"tmob_mc_{name}"
    source.pop("name")
    assert base["gnc"]["fdir"]["thrusters"]["ambiguity_margin"] == 16.0
    if name != "stuck_off_short":
        del base["gnc"]["fdir"]["thrusters"]["ambiguity_margin"]
    assert base == source


@pytest.mark.parametrize("name", SETS)
def test_each_new_scenario_is_its_base_plus_the_time_out(name: str) -> None:
    base, new = read(f"tmob_mc_{name}"), read(f"tmo_mc_{name}")
    assert new.pop("name") == f"tmo_mc_{name}"
    base.pop("name")
    modes = new["gnc"]["modes"]
    assert modes.pop("approach_timeout_s") == 1500.0
    if not modes:
        del new["gnc"]["modes"]
    assert new == base
