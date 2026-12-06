"""Write the robustness study's scenarios (docs/gnc_robustness_study.md, section 3).

    .venv/bin/python -m gnc.make_rob_scenarios

Each is the adopted design (tmo_mc_<set>: long window, ambiguity margin, approach time-out) with truth-only errors
added to `dispersion`. Seeds: spin 0 25000-25199, scripted abort 25200-25399, the same in every arm.
"""

import copy
from typing import Any

import yaml

from gnc.config import CONFIG_DIR, merged
from gnc.report_robustness import ARMS, SETS

SOURCE = {"spin0": "tmo_mc_spin0", "abort": "tmo_mc_abort"}


def version_rob(scenario: dict[str, Any], name: str, errors: dict[str, float]) -> dict[str, Any]:
    """Return one scenario dict with the errors added to its dispersion."""
    out = merged(copy.deepcopy(scenario), {"dispersion": errors})
    out["name"] = name
    return out


def main() -> None:
    """Write every arm of both sets."""
    for name in SETS:
        source = yaml.safe_load((CONFIG_DIR / f"scenario_{SOURCE[name]}.yaml").read_text(encoding="utf-8"))
        for arm, errors in ARMS.items():
            header = (f"# Robustness study (docs/gnc_robustness_study.md), written by gnc/make_rob_scenarios.py\n"
                      f"# from scenario_{SOURCE[name]}.yaml. Seeds {'25000-25199' if name == 'spin0' else '25200-25399'}.\n")
            text = yaml.safe_dump(version_rob(source, f"rob_{arm}_{name}", errors), sort_keys=False)
            (CONFIG_DIR / f"scenario_rob_{arm}_{name}.yaml").write_text(header + text, encoding="utf-8")
    print(f"written {len(ARMS) * len(SETS)} scenarios")


if __name__ == "__main__":
    main()
