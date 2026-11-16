"""The NIS-divergence bound of 7d from the tuning runs (docs/gnc_7d_design.md, 4.4 and 18).

    .venv/bin/python -m gnc.nis_bound_7d SET [SET ...]

Rule (fixed in the note before the runs): the window is the mean MEKF NIS over the last 50 frames the
MEKF accepted; the bound is the smallest one with no trigger in any tuning run, rendered or synthetic,
taken as the largest window mean seen before any abort, rounded up to 0.1. Writes
results/gnc/nis_bound_7d.json.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from gnc.config import ROOT

WINDOW = 50
RUNS = ROOT / "results" / "gnc"


def window_means(nis: NDArray[np.float64], size: int = WINDOW) -> NDArray[np.float64]:
    """Return the mean of every full window of `size` consecutive values (empty if there are fewer)."""
    if len(nis) < size:
        return np.zeros(0)
    cumulative = np.r_[0.0, np.cumsum(nis)]
    return (cumulative[size:] - cumulative[:-size]) / size


def run_peak(log: Path, size: int = WINDOW) -> float:
    """Return the largest window mean of one run's accepted-frame NIS before its first abort (NaN if none)."""
    f = pl.read_parquet(log, columns=["mode", "nav_accepted", "nis_mekf"])
    modes = f["mode"].to_numpy()
    aborts = np.flatnonzero(modes == "ABORT")
    end = int(aborts[0]) if len(aborts) else len(modes)
    head = f.head(end)
    nis = head.filter(pl.col("nav_accepted") & pl.col("nis_mekf").is_not_nan())["nis_mekf"].to_numpy()
    means = window_means(nis, size)
    return float(means.max()) if len(means) else float("nan")


def bound(peaks: list[float]) -> float:
    """Return the rule's bound: the largest peak rounded up to 0.1."""
    finite = [p for p in peaks if np.isfinite(p)]
    return math.ceil(max(finite) * 10.0 - 1e-9) / 10.0


def main() -> None:
    """Command line: the bound over the given sets."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sets", nargs="+")
    args = parser.parse_args()
    peaks = {f"{s}/{d.name}": run_peak(d / "log.parquet") for s in args.sets for d in sorted((RUNS / s).glob("seed_*"))}
    out = {"rule": "largest pre-abort window mean of the accepted-frame MEKF NIS over every tuning run, rounded up to 0.1",
           "window_frames": WINDOW, "peaks": peaks, "bound": bound(list(peaks.values()))}
    (RUNS / "nis_bound_7d.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"bound": out["bound"], "largest": max(peaks, key=lambda k: np.nan_to_num(peaks[k], nan=-1.0))}, indent=1))


if __name__ == "__main__":
    main()
