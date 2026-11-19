"""Run one scenario over many seeds in parallel and tabulate the summaries.

    .venv/bin/python -m gnc.monte_carlo --scenario configs/gnc/scenario_7a_dispersed.yaml --seeds 20
"""

import os

# One BLAS thread per process: the filters' matrices are 3 x 3 to 18 x 18, and threaded BLAS on
# them costs more than it saves when 12 runs share the machine. Set before numpy is imported.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
from dataclasses import replace  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path
from typing import Any

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from gnc import sim  # noqa: E402
from gnc.config import CONFIG_DIR, Configs, load_configs, merged  # noqa: E402

KEYS = (
    "final_mode", "approach_entered_s", "hold_entered_s", "corridor_violations", "keep_out_violations", "min_distance_m",
    "hold_error_entry_max_m", "hold_error_steady_max_m", "hold_speed_entry_max_m_s", "hold_speed_steady_max_m_s",
    "pointing_error_init_max_deg", "pointing_error_max_deg", "pointing_error_steady_max_deg", "dv_trans_m_s", "dv_att_m_s", "dv_total_m_s",
    "mpc_solve_ms_max", "mpc_slack_max",
)
NAV_KEYS = (
    "abort_reason", "nav_backlit", "nav_restarts", "nav_att_rms_steady_deg", "nav_omega_rms_steady_deg_s",
    "nav_nees_pose_mean", "nav_nees_trans_mean", "nav_nis_mekf_mean", "nav_nis_cw_mean", "nav_gross_injected", "nav_gross_rejected",
)


def one(args: tuple[Configs, int, Path]) -> dict[str, Any]:
    """Run one seed and return the summary with its seed."""
    configs, seed, out = args
    summary = sim.run(configs, seed, out / f"seed_{seed:04d}")
    return {"seed": seed, **{k: v for k, v in summary.items() if k != "latency_ms"}, "latency_ms": summary["latency_ms"]}


def table(rows: list[dict[str, Any]]) -> str:
    """Return a Markdown table of min, median and max over the seeds for the numeric keys."""
    lines = ["| Measure | min | median | max |", "|---|---|---|---|"]
    keys = KEYS + tuple(k for k in NAV_KEYS if k in rows[0])
    for key in keys:
        values = [r[key] for r in rows]
        if isinstance(values[0], (str, bool)):
            counts = {v: values.count(v) for v in set(values)}
            lines.append(f"| {key} | {counts} | | |")
            continue
        arr = np.array(values, dtype=float)
        lines.append(f"| {key} | {np.nanmin(arr):.4g} | {np.nanmedian(arr):.4g} | {np.nanmax(arr):.4g} |")
    return "\n".join(lines)


def with_nav_override(configs: Configs, override: dict[str, Any] | None) -> Configs:
    """Return the configs with `override` merged into nav; each run's provenance then records the merged nav."""
    if not override:
        return configs
    if not isinstance(override, dict):
        raise ValueError("--nav-override must be a YAML mapping")
    return replace(configs, nav=merged(configs.nav or {}, override))


def main() -> None:
    """Parse the arguments, run the seeds, write the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", type=Path, default=CONFIG_DIR / "scenario_7a_dispersed.yaml")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--first-seed", type=int, default=1, help="seed 0 stays the frozen nominal run")
    parser.add_argument("--processes", type=int, default=12)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--nav-override", type=yaml.safe_load, default=None,
                        help="YAML mapping merged into the scenario's nav block (7e variants), e.g. '{fdir: {disagreement_restart: none}}'")
    args = parser.parse_args()
    configs = with_nav_override(load_configs(args.scenario), args.nav_override)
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
