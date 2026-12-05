"""Write the ambiguity guard's scenarios (docs/gnc_ambiguity_guard_design.md, sections 5 and 6) from the lwm ones.

    .venv/bin/python -m gnc.make_amg_scenarios

Each is its source scenario with one addition: `gnc.fdir.thrusters.ambiguity_margin`.
"""

import copy
from typing import Any

import yaml

from gnc.config import CONFIG_DIR, merged

FAULT_SETS = ("fault_stuck_off", "fault_stuck_on")
MARGINS = (4, 9, 16)  # tuning candidates; margin 0 is the lwm scenario itself
CHOSEN = 16  # by the rule of section 5, result in section 9
# held-out scenario: its source. The last one has the long window off.
HELDOUT = {**{f"amg_mc_{name}": f"lwm_mc_{name}" for name in ("spin0", "abort", *FAULT_SETS)},
           "amg_mc_fault_stuck_off_short": "7f_mc_fault_stuck_off"}


def version_amg(scenario: dict[str, Any], name: str, margin: float) -> dict[str, Any]:
    """Return one scenario dict with the ambiguity margin added."""
    out = merged(copy.deepcopy(scenario), {"gnc": {"fdir": {"thrusters": {"ambiguity_margin": float(margin)}}}})
    out["name"] = name
    return out


def write(source: str, name: str, margin: float, seeds: str) -> None:
    """Write configs/gnc/scenario_<name>.yaml from scenario_<source>.yaml."""
    scenario = yaml.safe_load((CONFIG_DIR / f"scenario_{source}.yaml").read_text(encoding="utf-8"))
    header = (f"# Thruster monitor ambiguity guard (docs/gnc_ambiguity_guard_design.md), written by\n"
              f"# gnc/make_amg_scenarios.py from scenario_{source}.yaml. Seeds {seeds}.\n")
    text = yaml.safe_dump(version_amg(scenario, name, margin), sort_keys=False)
    (CONFIG_DIR / f"scenario_{name}.yaml").write_text(header + text, encoding="utf-8")


def main() -> None:
    """Write the tuning and the held-out scenarios."""
    for name in FAULT_SETS:
        for margin in MARGINS:
            write(f"lwm_mc_{name}", f"amg_tune_m{margin}_{name}", margin, "19000-19299 (tuning)")
    for name, source in HELDOUT.items():
        write(source, name, CHOSEN, "20000-20499 (held out)")
    print(f"written {len(FAULT_SETS) * len(MARGINS) + len(HELDOUT)} scenarios")


if __name__ == "__main__":
    main()
