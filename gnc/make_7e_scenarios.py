"""Write the frozen 7e scenarios from the 7d ones (docs/gnc_7e_design.md, sections 9 and 14).

    .venv/bin/python -m gnc.make_7e_scenarios [--accelerometer-input]

Each 7e scenario is its 7d counterpart (rendered or Monte Carlo) with the 7e settings merged in:
the V2-150 restart rule (note 14), the abort stall rule (note 12.1) and, if note 3.4's comparison adopts it,
variant A. Everything else, including the error model and its sha256, is the 7d file's. The backend stays
python, except in the two PERF-01 scenarios (note 5): the 7d timing runs' settings (seeds 7700/7701, on
7d_spin2) with the C++ filters, for seeds 7702 (YOLO on the CPU, 120 s at the hold) and 7703 (GPU, full run).
"""

import argparse
import copy
from typing import Any

import yaml

from gnc.config import CONFIG_DIR, merged

SOURCES = ("7d_spin0", "7d_spin2", "7d_backlit", "7d_mc_spin0", "7d_mc_spin2", "7d_mc_backlit", "7d_mc_fault_stuck_on",
           "7d_mc_fault_stuck_off", "7d_mc_fault_long", "7d_mc_abort")

PERF = {  # name: overrides of 7d_spin2, as in the 7d timing runs (results/gnc/perf_7d_*/scenario.yaml)
    "7e_perf_cpu_hold": {"duration_s": 120.0, "chaser": {"rho0_H_m": [0.0, -13.0, 0.0]},
                         "perception": {"detector": {"device": "cpu"}, "frames": {"keep_every": 0}, "renderer": {"threads": 0}}},
    "7e_perf_gpu_spin2": {},
}


def settings_7e(accelerometer_input: bool) -> dict[str, Any]:
    """Return the scenario blocks that 7e adds to a 7d scenario."""
    return {
        "nav": {"fdir": {"disagreement_restart": "none", "streak_restart_frames": 150, "streak_restart_limit": [3, 300.0]},
                "cw_ekf": {"accelerometer_input": accelerometer_input}},
        "gnc": {"abort": {"stall_end_s": 2.0}},
    }


def version_7e(scenario: dict[str, Any], name: str, accelerometer_input: bool) -> dict[str, Any]:
    """Return the 7e version of one 7d scenario dict."""
    out = merged(copy.deepcopy(scenario), settings_7e(accelerometer_input))
    out["name"] = name
    return out


def main() -> None:
    """Write configs/gnc/scenario_7e_*.yaml."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--accelerometer-input", action="store_true", help="variant A (note 3.4), only if adopted")
    args = parser.parse_args()
    header = ("# Phase 7e (docs/gnc_7e_design.md, section 14), written by gnc/make_7e_scenarios.py from the 7d scenario of\n"
              "# the same name. Monte Carlo seeds 13000-13849; rendered 7800-7819 and 7900-7903 (section 8).\n")
    for source in SOURCES:
        scenario = yaml.safe_load((CONFIG_DIR / f"scenario_{source}.yaml").read_text(encoding="utf-8"))
        name = source.replace("7d_", "7e_", 1)
        out = version_7e(scenario, name, args.accelerometer_input)
        (CONFIG_DIR / f"scenario_{name}.yaml").write_text(header + yaml.safe_dump(out, sort_keys=False), encoding="utf-8")
    spin2 = yaml.safe_load((CONFIG_DIR / "scenario_7d_spin2.yaml").read_text(encoding="utf-8"))
    for name, extra in PERF.items():
        out = merged(version_7e(merged(spin2, extra), name, args.accelerometer_input), {"nav": {"backend": "cpp"}})
        (CONFIG_DIR / f"scenario_{name}.yaml").write_text(header + yaml.safe_dump(out, sort_keys=False), encoding="utf-8")
    print(f"written {len(SOURCES) + len(PERF)} scenarios (accelerometer_input {args.accelerometer_input})")


if __name__ == "__main__":
    main()
