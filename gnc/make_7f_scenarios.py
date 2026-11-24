"""Write the revision 9 scenarios (docs/gnc_7f_design.md, section 3) from the frozen 7e ones.

    .venv/bin/python -m gnc.make_7f_scenarios

Each 7f scenario is its 7e counterpart with one change: the NIS window takes only frames that updated the
MEKF with all six rows (`nav.fdir.nis_window_input: full_update`, GNC-FDIR-06). The bound (13.7), the window
size and everything else are the 7e file's.
"""

import copy
from typing import Any

import yaml

from gnc.config import CONFIG_DIR, merged

SOURCES = ("7e_spin0", "7e_spin2", "7e_backlit", "7e_mc_spin0", "7e_mc_spin2", "7e_mc_backlit", "7e_mc_fault_stuck_on",
           "7e_mc_fault_stuck_off", "7e_mc_fault_long", "7e_mc_abort")
SETTINGS_7F = {"nav": {"fdir": {"nis_window_input": "full_update"}}}


def version_7f(scenario: dict[str, Any], name: str) -> dict[str, Any]:
    """Return the 7f version of one 7e scenario dict."""
    out = merged(copy.deepcopy(scenario), SETTINGS_7F)
    out["name"] = name
    return out


def main() -> None:
    """Write configs/gnc/scenario_7f_*.yaml."""
    header = ("# Phase 7f revision 9 (docs/gnc_7f_design.md, section 3), written by gnc/make_7f_scenarios.py from the 7e\n"
              "# scenario of the same name. Monte Carlo seeds 14000-14849; rendered 8200-8219 and 8300-8303.\n")
    for source in SOURCES:
        scenario = yaml.safe_load((CONFIG_DIR / f"scenario_{source}.yaml").read_text(encoding="utf-8"))
        name = source.replace("7e_", "7f_", 1)
        (CONFIG_DIR / f"scenario_{name}.yaml").write_text(header + yaml.safe_dump(version_7f(scenario, name), sort_keys=False), encoding="utf-8")
    print(f"written {len(SOURCES)} scenarios")


if __name__ == "__main__":
    main()
