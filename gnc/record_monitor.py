"""Run seeds and save what the thruster monitor saw, for gnc.tune_long_window.

    .venv/bin/python -m gnc.record_monitor --scenario <yaml> --first-seed 17000 --seeds 100 --out <dir>

Only steps outside ABORT up to the 1 s monitor's isolation are saved: those a long monitor would be fed.
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path
from typing import Any

import numpy as np  # noqa: E402

from gnc import fdir, sim  # noqa: E402
from gnc.config import Configs, load_configs, write_provenance  # noqa: E402
from gnc.types import Mode  # noqa: E402


def record(configs: Configs, seed: int) -> dict[str, Any]:
    """Run one seed, which must not configure a long monitor, and return the 1 s monitor's inputs and outcome."""
    inputs: dict[str, list] = {"t": [], "res": [], "thr": []}
    seen: dict[str, Any] = {}
    step, monitor_thrusters = fdir.monitor_step, sim.monitor_thrusters

    def watch(run: sim.Simulation, *args: Any) -> None:
        seen["run"] = run
        monitor_thrusters(run, *args)

    def keep(monitor: fdir.ThrusterMonitor, t: float, measured: np.ndarray, commanded: np.ndarray, thrust: np.ndarray) -> Any:
        seen["monitor"] = monitor
        if seen["run"].modes.mode != Mode.ABORT:
            inputs["t"].append(t)
            inputs["res"].append(measured - commanded)
            inputs["thr"].append(thrust.copy())
        return step(monitor, t, measured, commanded, thrust)

    fdir.monitor_step, sim.monitor_thrusters = keep, watch
    try:
        sim.run(configs, seed)
    finally:
        fdir.monitor_step, sim.monitor_thrusters = step, monitor_thrusters
    monitor, fault = seen["monitor"], seen["run"].thruster_fault
    found = monitor.fault
    return {
        **{k: np.array(v) for k, v in inputs.items()},
        "b": monitor.b_matrix,
        "mis": monitor.misalignment_var,
        "index": -1 if fault is None else int(fault["index"]),
        "kind": "" if fault is None else str(fault["kind"]),
        "start": np.nan if fault is None else float(fault["start_s"]),
        "short_t": np.nan if found is None else monitor.isolated_t,
        "short_index": -1 if found is None else found.index,
        "short_kind": "" if found is None else found.kind,
    }


def one(args: tuple[Configs, int, Path]) -> int:
    """Record one seed into out/seed_XXXX."""
    configs, seed, out = args
    directory = out / f"seed_{seed:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    data = record(configs, seed)
    np.savez_compressed(directory / "monitor.npz", **data)
    write_provenance(directory, configs, seed)
    return seed


def main() -> None:
    """Parse the arguments and record the seeds."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, required=True)
    parser.add_argument("--seeds", type=int, required=True)
    parser.add_argument("--processes", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    configs = load_configs(args.scenario)
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    with Pool(args.processes) as pool:
        pool.map(one, [(configs, seed, args.out) for seed in seeds])
    print(f"recorded {len(seeds)} seeds")


if __name__ == "__main__":
    main()
