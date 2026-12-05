"""Write the long-window campaign's scenarios (docs/gnc_long_window_design.md, section 3) from the 7f ones.

    .venv/bin/python -m gnc.make_lwm_scenarios

Each is its 7f counterpart with one addition: the long-window thruster monitor chosen by the tuning of section 4
(`gnc.fdir.thrusters.long_*`).
"""

import copy
from typing import Any

import yaml

from gnc.config import CONFIG_DIR, merged

SETS = ("spin0", "spin2", "backlit", "fault_stuck_on", "fault_stuck_off", "fault_long", "abort")
LONG_WINDOW = {"gnc": {"fdir": {"thrusters": {"long_window_steps": 100, "long_detect_sigmas": 6.0,
                                              "long_sigma_force_n": 0.0242, "long_sigma_torque_nm": 0.00158}}}}


def version_lwm(scenario: dict[str, Any], name: str) -> dict[str, Any]:
    """Return the long-window version of one 7f scenario dict."""
    out = merged(copy.deepcopy(scenario), LONG_WINDOW)
    out["name"] = name
    return out


def main() -> None:
    """Write configs/gnc/scenario_lwm_mc_*.yaml."""
    header = ("# Long-window thruster monitor (docs/gnc_long_window_design.md), written by gnc/make_lwm_scenarios.py from\n"
              "# the 7f scenario of the same name. Held-out seeds 18000-18849.\n")
    for name in SETS:
        scenario = yaml.safe_load((CONFIG_DIR / f"scenario_7f_mc_{name}.yaml").read_text(encoding="utf-8"))
        text = yaml.safe_dump(version_lwm(scenario, f"lwm_mc_{name}"), sort_keys=False)
        (CONFIG_DIR / f"scenario_lwm_mc_{name}.yaml").write_text(header + text, encoding="utf-8")
    print(f"written {len(SETS)} scenarios")


if __name__ == "__main__":
    main()
