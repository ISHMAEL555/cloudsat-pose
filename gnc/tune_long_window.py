"""Choose the long-window thruster monitor by replaying recorded inputs (docs/gnc_long_window_design.md, section 4).

    .venv/bin/python -m gnc.tune_long_window --records <dir of gnc.record_monitor outputs> --out <json>

Until a long monitor isolates, it changes nothing in the loop, so its first isolation on inputs recorded
without it is the one the run would have had.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from gnc import fdir

F_MAX_N = 1.0


@dataclass(frozen=True)
class Candidate:
    """One long window: its length, its sigmas (LWM-D5) and its detection threshold."""

    steps: int
    sigma_force_n: float
    sigma_torque_nm: float
    detect_sigmas: float


CANDIDATES = tuple(Candidate(steps, force, torque, k) for steps, force, torque in ((100, 0.0242, 0.00158), (600, 0.0169, 0.00065))
                   for k in (6.0, 7.0, 8.0))


def monitor(candidate: Candidate, record: dict[str, Any]) -> fdir.ThrusterMonitor:
    """Return the candidate's monitor for a record's vehicle."""
    sigma = np.r_[np.full(3, candidate.sigma_force_n), np.full(3, candidate.sigma_torque_nm)]
    return fdir.ThrusterMonitor(record["b"], F_MAX_N, sigma, candidate.steps, candidate.detect_sigmas, misalignment_var=record["mis"])


def first_isolation(candidate: Candidate, record: dict[str, Any]) -> tuple[float, int, str] | None:
    """Return (time, thruster, kind) of the long monitor's first isolation on a record, or None."""
    m = monitor(candidate, record)
    for t, residual, thrust in zip(record["t"], record["res"], record["thr"]):
        fault = fdir.monitor_step(m, float(t), residual, np.zeros(6), thrust)
        if fault is not None:
            return float(t), fault.index, fault.kind
    return None


def largest_statistic(candidate: Candidate, record: dict[str, Any]) -> float:
    """Return the largest window-mean residual in sigmas over the record's fault-free steps."""
    quiet = len(record["t"]) if record["index"] < 0 else int(np.searchsorted(record["t"], record["start"]))
    n = candidate.steps
    if quiet < n:
        return 0.0
    means = []
    for values in (record["res"][:quiet], record["thr"][:quiet]):
        total = np.cumsum(np.vstack([np.zeros(values.shape[1]), values]), axis=0)
        means.append((total[n:] - total[:-n]) / n)
    m = monitor(candidate, record)
    sigma = np.sqrt(m.sigma_wrench**2 + means[1] ** 2 @ record["mis"])
    return float(np.max(np.abs(means[0]) / sigma))


def evaluate(candidate: Candidate, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the candidate's figures over the records. The short monitor's recorded isolation wins a tie."""
    false = wrong = stuck_off = 0
    delays, quiet = [], 0.0
    for record in records:
        quiet = max(quiet, largest_statistic(candidate, record))
        long = first_isolation(candidate, record)
        short = None if np.isnan(record["short_t"]) else (float(record["short_t"]), int(record["short_index"]), str(record["short_kind"]))
        long_wins = long is not None and (short is None or long[0] < short[0])
        found = long if long_wins else short
        if record["index"] < 0:
            false += long_wins
            continue
        right = found is not None and found[1:] == (int(record["index"]), str(record["kind"])) and found[0] >= record["start"]
        wrong += long_wins and not right
        if right and str(record["kind"]) == "stuck_off":
            stuck_off += 1
            delays.append(found[0] - float(record["start"]))
    return {"candidate": candidate, "stuck_off_correct": stuck_off, "delay_median_s": float(np.median(delays)) if delays else float("inf"),
            "false_isolations": int(false), "wrong": int(wrong), "fault_free_max_sigma": quiet}


def choose(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Apply rules 1 to 4 of the design note; None if no candidate is eligible."""
    eligible = [r for r in results if r["false_isolations"] == 0 and r["wrong"] == 0 and r["fault_free_max_sigma"] <= r["candidate"].detect_sigmas - 1.0]
    if not eligible:
        return None
    best = max(r["stuck_off_correct"] for r in eligible)
    return min((r for r in eligible if r["stuck_off_correct"] >= best - 2), key=lambda r: r["delay_median_s"])


def load(root: Path) -> list[dict[str, Any]]:
    """Return every record under root."""
    return [dict(np.load(path)) for path in sorted(root.glob("*/seed_*/monitor.npz"))]


def main() -> None:
    """Replay every candidate, apply the rule, write the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = load(args.records)
    results = [evaluate(c, records) for c in CANDIDATES]
    chosen = choose(results)
    rows = [{**r, "candidate": asdict(r["candidate"])} for r in results]
    report = {
        "records": len(records),
        "fault_free": sum(int(r["index"]) < 0 for r in records),
        "stuck_off": sum(str(r["kind"]) == "stuck_off" for r in records),
        "results": rows,
        "chosen": None if chosen is None else asdict(chosen["candidate"]),
    }
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
