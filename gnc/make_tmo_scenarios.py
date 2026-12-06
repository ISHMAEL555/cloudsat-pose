"""Write the stalled approach's held-out scenarios (docs/gnc_stall_timeout_design.md, section 6).

    .venv/bin/python -m gnc.make_tmo_scenarios

Base: the adopted design (long-window monitor and ambiguity margin). New: that with `gnc.modes.approach_timeout_s`.
"""

import copy
from typing import Any

import yaml

from gnc.config import CONFIG_DIR, merged
from gnc.make_amg_scenarios import CHOSEN as MARGIN
from gnc.make_amg_scenarios import version_amg
from gnc.report_timeout import SETS, TIME_OUT_S

SHORT = "stuck_off_short"  # long window off; its source already has the margin


def version_tmo(scenario: dict[str, Any], name: str) -> dict[str, Any]:
    """Return one scenario dict with the time-out added."""
    out = merged(copy.deepcopy(scenario), {"gnc": {"modes": {"approach_timeout_s": TIME_OUT_S}}})
    out["name"] = name
    return out


def read(name: str) -> dict[str, Any]:
    """Return one scenario file."""
    return yaml.safe_load((CONFIG_DIR / f"scenario_{name}.yaml").read_text(encoding="utf-8"))


def write(name: str, scenario: dict[str, Any], source: str) -> None:
    """Write configs/gnc/scenario_<name>.yaml."""
    header = (f"# Time-out for a stalled approach (docs/gnc_stall_timeout_design.md), written by\n"
              f"# gnc/make_tmo_scenarios.py from scenario_{source}.yaml. Seeds 23000-24199 (held out).\n")
    (CONFIG_DIR / f"scenario_{name}.yaml").write_text(header + yaml.safe_dump(scenario, sort_keys=False), encoding="utf-8")


def main() -> None:
    """Write both arms."""
    for name in SETS:
        source = "amg_mc_fault_stuck_off_short" if name == SHORT else f"lwm_mc_{name}"
        base = {**read(source), "name": f"tmob_mc_{name}"} if name == SHORT else version_amg(read(source), f"tmob_mc_{name}", MARGIN)
        write(f"tmob_mc_{name}", base, source)
        write(f"tmo_mc_{name}", version_tmo(base, f"tmo_mc_{name}"), f"tmob_mc_{name}")
    print(f"written {2 * len(SETS)} scenarios")


if __name__ == "__main__":
    main()
