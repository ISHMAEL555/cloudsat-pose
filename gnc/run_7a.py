"""Run one closed-loop scenario and write its run directory.

    .venv/bin/python -m gnc.run_7a --scenario configs/gnc/scenario_7a.yaml --out results/gnc/nominal_7a
"""

import argparse
import json
from pathlib import Path

from gnc import sim
from gnc.config import CONFIG_DIR, load_configs


def main() -> None:
    """Parse the arguments, run, and print the summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", type=Path, default=CONFIG_DIR / "scenario_7a.yaml")
    parser.add_argument("--vehicle", type=Path, default=CONFIG_DIR / "vehicle.yaml")
    parser.add_argument("--gnc", type=Path, default=CONFIG_DIR / "gnc.yaml")
    parser.add_argument("--seed", type=int, default=None, help="overrides the scenario's seed")
    parser.add_argument("--out", type=Path, default=None, help="run directory; default results/gnc/<scenario name>")
    args = parser.parse_args()
    configs = load_configs(args.scenario, args.vehicle, args.gnc)
    out = args.out or Path("results") / "gnc" / configs.scenario["name"]
    summary = sim.run(configs, args.seed, out)
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
