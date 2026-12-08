"""Write the keep-out monitor's tuning scenarios (docs/gnc_keepout_monitor_design.md, section 4.2).

    .venv/bin/python -m gnc.make_kom_scenarios

Each is the adopted design (tmo_mc_<set>) with `gnc.fdir.keepout_monitor` added at one candidate trigger radius.
"""

import copy
from typing import Any

import yaml

from gnc.config import CONFIG_DIR, merged

CANDIDATES = {"r80": 8.0, "r84": 8.4, "r88": 8.8}
SENSOR = {"k": 3, "rate_hz": 1.0, "sigma_m": 0.05, "sigma_rel": 0.005, "bias_sigma_m": 0.05,
          "dropout": 0.05, "outlier_prob": 0.005, "outlier_m": 30.0}
TUNING_SEEDS = {"spin0": 26000, "spin2": 26100, "backlit": 26200}
RUNS_PER_SET = 100
HARD_CANDIDATES = {"t78": 7.8, "t80": 8.0, "t84": 8.4}  # docs/gnc_keepout_hardening_design.md, H-D3
HARD_SENSOR = {**SENSOR, "reads": "surface", "fov_half_angle_deg": 10.0}
HARD_TUNING_SEEDS = {"spin0": 30000, "spin2": 30100, "backlit": 30200}
HARD_R_TRIG_M = 8.4  # by H-D3 (koh_tuning.json)
HARD_ERRORS = {f"err{m}_{kind}": {"offset_m": float(m), "duration_s": 60.0, **extra}  # H-D4
               for kind, extra in (("hold", {}), ("appr", {"duration_s": 900.0, "start_range_m": 20.0})) for m in (6, 7, 8)}
HARD_HELD_OUT_SEEDS = {"spin0": 31000, "spin2": 31100, "backlit": 31200, "fault_stuck_off": 31300, "fault_stuck_on": 31400, "abort": 31500,
                       "err6_hold": 31600, "err7_hold": 31800, "err8_hold": 32000, "err6_appr": 32200, "err7_appr": 32400, "err8_appr": 32600}
HARD_HELD_OUT_RUNS = {name: 200 if name in HARD_ERRORS else 100 for name in HARD_HELD_OUT_SEEDS}
CHOSEN_R_TRIG_M = 8.8  # by the rule in note 4.2 (kom_tuning.json)
HELD_OUT_SEEDS = {"spin0": 27000, "spin2": 27100, "backlit": 27200, "fault_stuck_off": 27300, "fault_stuck_on": 27400,
                  "abort": 27500, "estfault": 27600}
HELD_OUT_RUNS = {name: 200 if name == "estfault" else 100 for name in HELD_OUT_SEEDS}
ESTIMATE_FAULT = {"offset_m": 6.0, "duration_s": 60.0}  # KOM-05: the estimate 6 m too far for 60 s from hold entry


def version_kom(scenario: dict[str, Any], name: str, r_trig_m: float, sensor: dict[str, Any] = SENSOR) -> dict[str, Any]:
    """Return one scenario dict with the monitor added."""
    out = merged(copy.deepcopy(scenario), {"gnc": {"fdir": {"keepout_monitor": {**sensor, "r_trig_m": r_trig_m}}}})
    out["name"] = name
    return out


def held_out(name: str, arm: str) -> dict[str, Any]:
    """Return one held-out scenario: the adopted design (tmo_mc_<name>; the estimate-fault set uses spin 0), with the
    forced estimate error in the estfault set, and the monitor in the new arm."""
    source = yaml.safe_load((CONFIG_DIR / f"scenario_tmo_mc_{'spin0' if name == 'estfault' else name}.yaml").read_text(encoding="utf-8"))
    out = copy.deepcopy(source)
    if name == "estfault":
        out["estimate_fault"] = dict(ESTIMATE_FAULT)
    if arm == "new":
        out = version_kom(out, "", CHOSEN_R_TRIG_M)
    out["name"] = f"kom_ho_{arm}_{name}"
    return out


def write_hardening_tuning() -> None:
    """Write the nine tuning scenarios of the hardened monitor."""
    for name, first in HARD_TUNING_SEEDS.items():
        source = yaml.safe_load((CONFIG_DIR / f"scenario_tmo_mc_{name}.yaml").read_text(encoding="utf-8"))
        for tag, r_trig in HARD_CANDIDATES.items():
            new = f"koh_tune_{tag}_{name}"
            header = (f"# Keep-out monitor hardening, tuning (docs/gnc_keepout_hardening_design.md, H-D3), written by\n"
                      f"# gnc/make_kom_scenarios.py from scenario_tmo_mc_{name}.yaml. Seeds {first}-{first + RUNS_PER_SET - 1}.\n")
            (CONFIG_DIR / f"scenario_{new}.yaml").write_text(header + yaml.safe_dump(version_kom(source, new, r_trig, HARD_SENSOR), sort_keys=False), encoding="utf-8")


def hardening_held_out(name: str, arm: str) -> dict[str, Any]:
    """Return one held-out scenario of the hardened monitor: the adopted design (tmo_mc_<name>; the error sets use
    spin 0), with the forced estimate error in the error sets, and the monitor in the new arm."""
    source = yaml.safe_load((CONFIG_DIR / f"scenario_tmo_mc_{'spin0' if name in HARD_ERRORS else name}.yaml").read_text(encoding="utf-8"))
    out = copy.deepcopy(source)
    if name in HARD_ERRORS:
        out["estimate_fault"] = dict(HARD_ERRORS[name])
    if arm == "new":
        out = version_kom(out, "", HARD_R_TRIG_M, HARD_SENSOR)
    out["name"] = f"koh_ho_{arm}_{name}"
    return out


def write_hardening_held_out() -> None:
    """Write the twenty-four held-out scenarios of the hardened monitor."""
    for name, first in HARD_HELD_OUT_SEEDS.items():
        for arm in ("base", "new"):
            header = (f"# Keep-out monitor hardening, held-out set (docs/gnc_keepout_hardening_design.md, 6), written by\n"
                      f"# gnc/make_kom_scenarios.py. Seeds {first}-{first + HARD_HELD_OUT_RUNS[name] - 1}, arm {arm}.\n")
            (CONFIG_DIR / f"scenario_koh_ho_{arm}_{name}.yaml").write_text(header + yaml.safe_dump(hardening_held_out(name, arm), sort_keys=False), encoding="utf-8")


def main() -> None:
    """Write the nine tuning scenarios and the fourteen held-out ones."""
    for name in TUNING_SEEDS:
        source = yaml.safe_load((CONFIG_DIR / f"scenario_tmo_mc_{name}.yaml").read_text(encoding="utf-8"))
        for tag, r_trig in CANDIDATES.items():
            new = f"kom_tune_{tag}_{name}"
            header = (f"# Keep-out monitor tuning (docs/gnc_keepout_monitor_design.md, 4.2), written by\n"
                      f"# gnc/make_kom_scenarios.py from scenario_tmo_mc_{name}.yaml. Seeds {TUNING_SEEDS[name]}-{TUNING_SEEDS[name] + RUNS_PER_SET - 1}.\n")
            (CONFIG_DIR / f"scenario_{new}.yaml").write_text(header + yaml.safe_dump(version_kom(source, new, r_trig), sort_keys=False), encoding="utf-8")
    for name, first in HELD_OUT_SEEDS.items():
        for arm in ("base", "new"):
            header = (f"# Keep-out monitor held-out set (docs/gnc_keepout_monitor_design.md, 7), written by\n"
                      f"# gnc/make_kom_scenarios.py. Seeds {first}-{first + HELD_OUT_RUNS[name] - 1}, arm {arm}.\n")
            (CONFIG_DIR / f"scenario_kom_ho_{arm}_{name}.yaml").write_text(header + yaml.safe_dump(held_out(name, arm), sort_keys=False), encoding="utf-8")
    write_hardening_tuning()
    write_hardening_held_out()
    print(f"written {len(CANDIDATES) * len(TUNING_SEEDS)} tuning and {2 * len(HELD_OUT_SEEDS)} held-out scenarios")


if __name__ == "__main__":
    main()
