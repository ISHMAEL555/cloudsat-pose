"""The revision 9 regression on read seeds (docs/gnc_7f_design.md, section 3.2).

    .venv/bin/python -m gnc.regress_7f [--sample 50] [--processes 12]

Reruns, from each run's saved configs and with `nav.fdir.nis_window_input: full_update`:
- the 17 NIS-abort runs of results/gnc/nis_diagnosis_7f.json (none should abort on NIS), and
- a seeded sample of the other read runs, which should equal their logs row for row (the window never fired
  in them, and it changes nothing else). A run may be longer than its original (7e note 15); equality is
  checked over the shorter one, without the wall-clock columns (WALL_CLOCK).
Writes regress_7f/<set>__seed_<n>/ and regress_7f.json under $GNC_RESULTS (default results/gnc).
"""

import os

# One BLAS thread per process, as in gnc/monte_carlo.py: threaded BLAS changes the last bit of the MEKF's
# attitude columns, and the sample comparison is row for row. Set before numpy is imported.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from gnc.config import load_configs, merged

ROOT = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("GNC_RESULTS", ROOT / "results" / "gnc"))  # the read runs; set it when running from a worktree
OUT = RUNS / "regress_7f"
FILES = ("scenario", "vehicle", "gnc", "errors", "nav", "perception")
WALL_CLOCK = ("solve_ms",)  # the MPC solve time is measured, not simulated: left out of the row-for-row check


def rerun(run: str) -> dict[str, Any]:
    """Rerun one read run (SET/seed_N) with the full-update window input; return its summary and the comparison."""
    from gnc import sim  # noqa: PLC0415

    src = RUNS / run
    configs = load_configs(**{name: src / f"{name}.yaml" for name in FILES})
    configs = replace(configs, nav=merged(configs.nav or {}, {"fdir": {"nis_window_input": "full_update"}}))
    seed = json.loads((src / "provenance.json").read_text(encoding="utf-8"))["seed"]
    dst = OUT / run.replace("/", "__")
    summary = sim.run(configs, seed, dst)
    old = pl.read_parquet(src / "log.parquet")
    new = pl.read_parquet(dst / "log.parquet")
    n = min(old.height, new.height)
    before = json.loads((src / "summary.json").read_text(encoding="utf-8"))
    return {"run": run, "seed": seed, "rows_old": old.height, "rows_new": new.height,
            "equal_over_shorter": bool(old.head(n).drop(WALL_CLOCK, strict=False).equals(new.head(n).drop(WALL_CLOCK, strict=False))),
            "final_mode_old": before["final_mode"], "abort_reason_old": before.get("abort_reason"),
            "final_mode": summary["final_mode"], "abort_reason": summary.get("abort_reason"),
            "nis_divergence": int(summary.get("nav_counts", {}).get("nis_divergence", 0)) if isinstance(summary.get("nav_counts"), dict) else None,
            "hold_error_steady_max_m": summary.get("hold_error_steady_max_m"), "keep_out_violations": summary.get("keep_out_violations")}


def sample_runs(diagnosis: dict[str, Any], aborts: list[str], size: int, seed: int = 14) -> list[str]:
    """Return a seeded sample of read runs that did not abort on NIS."""
    pool = sorted(f"{s}/{p.name}" for s in diagnosis["sets"] for p in (RUNS / s).glob("seed_*") if f"{s}/{p.name}" not in aborts)
    return [pool[i] for i in sorted(np.random.default_rng(seed).choice(len(pool), size, replace=False))]


def main() -> None:
    """Command line: run the regression and write the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", type=int, default=50)
    parser.add_argument("--processes", type=int, default=12)
    args = parser.parse_args()
    diagnosis = json.loads((RUNS / "nis_diagnosis_7f.json").read_text(encoding="utf-8"))
    aborts = [r["run"] for r in diagnosis["nis_abort_runs"]]
    sample = sample_runs(diagnosis, aborts, args.sample)
    with Pool(args.processes) as pool:
        rows = pool.map(rerun, aborts + sample, chunksize=1)
    nis_rows, other = rows[:len(aborts)], rows[len(aborts):]
    out = {"nis_abort_runs": nis_rows, "sample": other,
           "nis_aborts_left": sum(r["abort_reason"] == "NIS divergence" for r in nis_rows),
           "nis_abort_runs_final_mode": {m: sum(r["final_mode"] == m for r in nis_rows) for m in {r["final_mode"] for r in nis_rows}},
           "sample_equal": sum(r["equal_over_shorter"] for r in other), "sample_size": len(other)}
    (RUNS / "regress_7f.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    for r in nis_rows:
        print(f"{r['run']}: {r['final_mode_old']} ({r['abort_reason_old']}) -> {r['final_mode']} ({r['abort_reason']})")
    print(f"NIS aborts left {out['nis_aborts_left']}/17; sample equal {out['sample_equal']}/{out['sample_size']}")


if __name__ == "__main__":
    main()
