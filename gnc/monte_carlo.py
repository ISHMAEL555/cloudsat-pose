"""Run one scenario over many seeds in parallel and tabulate the summaries.

    .venv/bin/python -m gnc.monte_carlo --scenario configs/gnc/scenario_7a_dispersed.yaml --seeds 20
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from gnc import sim
from gnc.config import CONFIG_DIR, Configs, load_configs

KEYS = (
    "final_mode", "approach_entered_s", "hold_entered_s", "corridor_violations", "keep_out_violations", "min_distance_m",
    "hold_error_entry_max_m", "hold_error_steady_max_m", "hold_speed_entry_max_m_s", "hold_speed_steady_max_m_s",
    "pointing_error_init_max_deg", "pointing_error_max_deg", "pointing_error_steady_max_deg", "dv_trans_m_s", "dv_att_m_s", "dv_total_m_s",
    "mpc_solve_ms_max", "mpc_slack_max",
)


def one(args: tuple[Configs, int, Path]) -> dict[str, Any]:
    """Run one seed and return the summary with its seed."""
    configs, seed, out = args
    summary = sim.run(configs, seed, out / f"seed_{seed:03d}")
    return {"seed": seed, **{k: summary[k] for k in KEYS}}


def table(rows: list[dict[str, Any]]) -> str:
    """Return a Markdown table of min, median and max over the seeds for the numeric keys."""
    lines = ["| Measure | min | median | max |", "|---|---|---|---|"]
    for key in KEYS:
        values = [r[key] for r in rows]
        if isinstance(values[0], str):
            counts = {v: values.count(v) for v in set(values)}
            lines.append(f"| {key} | {counts} | | |")
            continue
        arr = np.array(values, dtype=float)
        lines.append(f"| {key} | {np.nanmin(arr):.4g} | {np.nanmedian(arr):.4g} | {np.nanmax(arr):.4g} |")
    return "\n".join(lines)


def main() -> None:
    """Parse the arguments, run the seeds, write the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", type=Path, default=CONFIG_DIR / "scenario_7a_dispersed.yaml")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--first-seed", type=int, default=1, help="seed 0 stays the frozen nominal run")
    parser.add_argument("--processes", type=int, default=6)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    configs = load_configs(args.scenario)
    out = args.out or Path("results") / "gnc" / configs.scenario["name"]
    out.mkdir(parents=True, exist_ok=True)
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    with Pool(args.processes) as pool:
        rows = pool.map(one, [(configs, seed, out) for seed in seeds])
    (out / "summaries.json").write_text(json.dumps(rows, indent=1, default=float), encoding="utf-8")
    text = table(rows)
    (out / "table.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
