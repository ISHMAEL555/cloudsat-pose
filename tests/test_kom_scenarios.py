"""The keep-out monitor's tuning scenarios (docs/gnc_keepout_monitor_design.md, section 4.2)."""

import pytest
import yaml

from gnc import make_kom_scenarios as make
from gnc.config import CONFIG_DIR

SETS = ("spin0", "spin2", "backlit")


def read(name: str) -> dict:
    return yaml.safe_load((CONFIG_DIR / f"scenario_{name}.yaml").read_text(encoding="utf-8"))


def test_the_candidates_and_sensor_are_the_note_4_values() -> None:
    assert make.CANDIDATES == {"r80": 8.0, "r84": 8.4, "r88": 8.8}
    assert make.SENSOR == {"k": 3, "rate_hz": 1.0, "sigma_m": 0.05, "sigma_rel": 0.005, "bias_sigma_m": 0.05,
                           "dropout": 0.05, "outlier_prob": 0.005, "outlier_m": 30.0}
    assert make.TUNING_SEEDS == {"spin0": 26000, "spin2": 26100, "backlit": 26200} and make.RUNS_PER_SET == 100


@pytest.mark.parametrize("tag", ["r80", "r84", "r88"])
@pytest.mark.parametrize("name", SETS)
def test_each_tuning_scenario_is_its_source_plus_the_monitor(name: str, tag: str) -> None:
    source, new = read(f"tmo_mc_{name}"), read(f"kom_tune_{tag}_{name}")
    assert new.pop("name") == f"kom_tune_{tag}_{name}"
    source.pop("name")
    monitor = new["gnc"]["fdir"].pop("keepout_monitor")
    assert monitor == {**make.SENSOR, "r_trig_m": make.CANDIDATES[tag]}
    assert new == source or _equal_without_empty(new, source)


def _equal_without_empty(a: dict, b: dict) -> bool:
    """The source may have no gnc.fdir block of its own; popping the monitor can leave an empty one."""
    for d in (a, b):
        if d.get("gnc", {}).get("fdir") == {}:
            del d["gnc"]["fdir"]
    return a == b


def test_the_source_has_no_monitor_of_its_own() -> None:
    for name in SETS:
        assert "keepout_monitor" not in read(f"tmo_mc_{name}").get("gnc", {}).get("fdir", {})
