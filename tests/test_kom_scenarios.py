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


# Held-out scenarios (note section 7)

HELD_OUT = {"spin0": 27000, "spin2": 27100, "backlit": 27200, "fault_stuck_off": 27300, "fault_stuck_on": 27400, "abort": 27500, "estfault": 27600}


def test_the_held_out_seeds_and_sizes_are_new_and_fixed() -> None:
    assert make.HELD_OUT_SEEDS == HELD_OUT
    assert make.HELD_OUT_RUNS == {name: 200 if name == "estfault" else 100 for name in HELD_OUT}
    assert make.CHOSEN_R_TRIG_M == 8.8
    assert make.ESTIMATE_FAULT == {"offset_m": 6.0, "duration_s": 60.0}
    tuning = {s for first in make.TUNING_SEEDS.values() for s in range(first, first + make.RUNS_PER_SET)}
    held = {s for name, first in HELD_OUT.items() for s in range(first, first + make.HELD_OUT_RUNS[name])}
    assert not tuning & held and len(held) == 800


@pytest.mark.parametrize("name", HELD_OUT)
def test_the_two_arms_differ_only_in_the_monitor(name: str) -> None:
    base, new = read(f"kom_ho_base_{name}"), read(f"kom_ho_new_{name}")
    assert base.pop("name") == f"kom_ho_base_{name}" and new.pop("name") == f"kom_ho_new_{name}"
    assert "keepout_monitor" not in base.get("gnc", {}).get("fdir", {})
    assert new["gnc"]["fdir"].pop("keepout_monitor") == {**make.SENSOR, "r_trig_m": 8.8}
    assert base == new or _equal_without_empty(new, base)


@pytest.mark.parametrize("name", HELD_OUT)
def test_the_base_arm_is_the_adopted_design_with_the_estimate_fault_in_one_set_only(name: str) -> None:
    source_name = "spin0" if name == "estfault" else name
    source, base = read(f"tmo_mc_{source_name}"), read(f"kom_ho_base_{name}")
    fault = base.pop("estimate_fault", None)
    assert fault == (make.ESTIMATE_FAULT if name == "estfault" else None)
    base.pop("name"), source.pop("name")
    assert base == source


# Hardening tuning (docs/gnc_keepout_hardening_design.md, H-D1..D3)


def test_the_hardened_sensor_candidates_and_seeds() -> None:
    assert make.HARD_CANDIDATES == {"t78": 7.8, "t80": 8.0, "t84": 8.4}
    assert make.HARD_SENSOR == {**make.SENSOR, "reads": "surface", "fov_half_angle_deg": 10.0}
    assert make.HARD_TUNING_SEEDS == {"spin0": 30000, "spin2": 30100, "backlit": 30200}


@pytest.mark.parametrize("tag", ["t78", "t80", "t84"])
@pytest.mark.parametrize("name", SETS)
def test_each_hardening_tuning_scenario_is_its_source_plus_the_hardened_monitor(name: str, tag: str) -> None:
    source, new = read(f"tmo_mc_{name}"), read(f"koh_tune_{tag}_{name}")
    assert new.pop("name") == f"koh_tune_{tag}_{name}"
    source.pop("name")
    assert new["gnc"]["fdir"].pop("keepout_monitor") == {**make.HARD_SENSOR, "r_trig_m": make.HARD_CANDIDATES[tag]}
    assert new == source or _equal_without_empty(new, source)


# Hardening held-out (docs/gnc_keepout_hardening_design.md, H-D4 and section 6)

HARD_HELD_OUT = {"spin0": 31000, "spin2": 31100, "backlit": 31200, "fault_stuck_off": 31300, "fault_stuck_on": 31400, "abort": 31500,
                 "err6_hold": 31600, "err7_hold": 31800, "err8_hold": 32000, "err6_appr": 32200, "err7_appr": 32400, "err8_appr": 32600}


def test_the_hardening_held_out_seeds_sizes_and_errors_are_new_and_fixed() -> None:
    assert make.HARD_HELD_OUT_SEEDS == HARD_HELD_OUT
    assert make.HARD_HELD_OUT_RUNS == {name: 200 if name.startswith("err") else 100 for name in HARD_HELD_OUT}
    assert make.HARD_R_TRIG_M == 8.4
    assert make.HARD_ERRORS == {f"err{m}_{kind}": {"offset_m": float(m), "duration_s": 60.0, **extra}
                                for m in (6, 7, 8) for kind, extra in (("hold", {}), ("appr", {"duration_s": 900.0, "start_range_m": 20.0}))}
    used = {s for firsts, runs in ((make.TUNING_SEEDS, None), (make.HARD_TUNING_SEEDS, None), (make.HELD_OUT_SEEDS, make.HELD_OUT_RUNS))
            for name, first in firsts.items() for s in range(first, first + (runs[name] if runs else make.RUNS_PER_SET))}
    held = [s for name, first in HARD_HELD_OUT.items() for s in range(first, first + make.HARD_HELD_OUT_RUNS[name])]
    assert len(held) == len(set(held)) == 1800 and not used & set(held)


@pytest.mark.parametrize("name", HARD_HELD_OUT)
def test_the_hardening_arms_differ_only_in_the_hardened_monitor(name: str) -> None:
    base, new = read(f"koh_ho_base_{name}"), read(f"koh_ho_new_{name}")
    assert base.pop("name") == f"koh_ho_base_{name}" and new.pop("name") == f"koh_ho_new_{name}"
    assert "keepout_monitor" not in base.get("gnc", {}).get("fdir", {})
    assert new["gnc"]["fdir"].pop("keepout_monitor") == {**make.HARD_SENSOR, "r_trig_m": 8.4}
    assert base == new or _equal_without_empty(new, base)


@pytest.mark.parametrize("name", HARD_HELD_OUT)
def test_the_hardening_base_arm_is_the_adopted_design_with_an_error_in_the_error_sets_only(name: str) -> None:
    source, base = read(f"tmo_mc_{'spin0' if name.startswith('err') else name}"), read(f"koh_ho_base_{name}")
    assert base.pop("estimate_fault", None) == make.HARD_ERRORS.get(name)
    base.pop("name"), source.pop("name")
    assert base == source
