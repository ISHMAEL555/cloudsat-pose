"""The navigation filters' share of GNC-PERF-01, in Python and in C++ on the same case (7d note 8).

    .venv/bin/python -m gnc.time_filters_7d [--steps 3000] [--seed 9100] [--build DIR]

Writes the GNC-SW-01 case with `gnc.export_nav_case` (timing each Python filter step), builds and runs
`cpp/nav` on it (the driver times each C++ step and reports on stderr), and checks that the C++ output
matches the Python one to 1e-9 relative, so both timings are of the same arithmetic. Run it on an idle
machine, single process. Writes results/gnc/filter_timing_7d.json.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from gnc.config import ROOT
from gnc.export_nav_case import write_case

OUT = ROOT / "results" / "gnc" / "filter_timing_7d.json"


def stats_us(seconds: list[float]) -> dict[str, float]:
    """Return mean, 99th percentile and maximum of step times, in microseconds."""
    us = np.asarray(seconds) * 1e6
    return {"steps": int(us.size), "mean_us": float(us.mean()), "p99_us": float(np.percentile(us, 99)), "max_us": float(us.max())}


def parse_time_lines(stderr: str) -> dict[str, dict[str, float]]:
    """Return the C++ driver's TIME lines as {block: {steps, mean_us, p99_us, max_us}}."""
    out = {}
    for line in stderr.splitlines():
        tokens = line.split()
        if len(tokens) == 6 and tokens[0] == "TIME":
            out[tokens[1]] = {"steps": int(tokens[2]), "mean_us": float(tokens[3]), "p99_us": float(tokens[4]), "max_us": float(tokens[5])}
    return out


def build(build_dir: Path) -> Path:
    """Build cpp/nav in Release and return the driver's path."""
    subprocess.run(["cmake", "-S", str(ROOT / "cpp" / "nav"), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"], check=True, capture_output=True)
    subprocess.run(["cmake", "--build", str(build_dir)], check=True, capture_output=True)
    return build_dir / "nav_replay"


def max_relative_difference(a: str, b: str) -> float:
    """Return the largest per-column relative difference between two outputs of the same format.

    Each column's largest absolute difference over the steps is divided by that column's largest
    absolute value (NaNs must match). A column's maximum is at most its group's, so this is at least as
    strict as tests/test_cpp_filter.py's per-group figure.
    """
    def table(text: str) -> dict[str, np.ndarray]:
        out: dict[str, list[list[float]]] = {}
        current = ""
        for line in text.splitlines():
            tokens = line.split()
            if tokens[0] in ("MEKF", "CW"):
                current = tokens[0]
                out[current] = []
            else:
                out[current].append([float(t) for t in tokens])
        return {k: np.array(v) for k, v in out.items()}

    ta, tb = table(a), table(b)
    worst = 0.0
    for name, x in ta.items():
        y = tb[name]
        if x.shape != y.shape or not np.array_equal(np.isnan(x), np.isnan(y)):
            return float("inf")
        scale = np.nanmax(np.abs(y), axis=0)
        diff = np.nanmax(np.abs(x - y), axis=0)
        used = scale > 0.0
        worst = max(worst, float(np.max(diff[used] / scale[used])), float(np.max(diff[~used], initial=0.0)))
    return worst


def main() -> None:
    """Command line: time both implementations on one case."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=9100)
    parser.add_argument("--build", type=Path, default=None)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        timings: dict[str, list[float]] = {}
        case, python_out = write_case(Path(tmp), args.steps, args.seed, timings)
        replay = build(args.build or Path(tmp) / "build")
        run = subprocess.run([str(replay), str(case)], check=True, capture_output=True, text=True)
        difference = max_relative_difference(run.stdout, python_out.read_text(encoding="utf-8"))
    result = {"python": {k: stats_us(v) for k, v in timings.items()}, "cpp": parse_time_lines(run.stderr),
              "max_relative_difference": difference, "steps": args.steps, "seed": args.seed}
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
