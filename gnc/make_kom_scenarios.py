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


def version_kom(scenario: dict[str, Any], name: str, r_trig_m: float) -> dict[str, Any]:
    """Return one scenario dict with the monitor added."""
    out = merged(copy.deepcopy(scenario), {"gnc": {"fdir": {"keepout_monitor": {**SENSOR, "r_trig_m": r_trig_m}}}})
    out["name"] = name
    return out


def main() -> None:
    """Write the nine tuning scenarios."""
    for name in TUNING_SEEDS:
        source = yaml.safe_load((CONFIG_DIR / f"scenario_tmo_mc_{name}.yaml").read_text(encoding="utf-8"))
        for tag, r_trig in CANDIDATES.items():
            new = f"kom_tune_{tag}_{name}"
            header = (f"# Keep-out monitor tuning (docs/gnc_keepout_monitor_design.md, 4.2), written by\n"
                      f"# gnc/make_kom_scenarios.py from scenario_tmo_mc_{name}.yaml. Seeds {TUNING_SEEDS[name]}-{TUNING_SEEDS[name] + RUNS_PER_SET - 1}.\n")
            (CONFIG_DIR / f"scenario_{new}.yaml").write_text(header + yaml.safe_dump(version_kom(source, new, r_trig), sort_keys=False), encoding="utf-8")
    print(f"written {len(CANDIDATES) * len(TUNING_SEEDS)} scenarios")


if __name__ == "__main__":
    main()
