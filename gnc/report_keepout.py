"""Choose the keep-out monitor's trigger radius from the tuning runs (docs/gnc_keepout_monitor_design.md, 4.2).

    .venv/bin/python -m gnc.report_keepout --root <results/gnc> --out <json>

Arm r80, r84, r88 of set <name> is in <root>/mc_kom_tune_<tag>_<name>/summaries.json.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from gnc.make_kom_scenarios import CANDIDATES, TUNING_SEEDS

REASON = "keep-out monitor"


def false_aborts(rows: list[dict[str, Any]]) -> int:
    """Return the runs the monitor aborted; the tuning sets are fault-free, so each one is false."""
    return sum(r["abort_reason"] == REASON for r in rows)


def choose(counts: dict[float, int]) -> float | None:
    """Return the largest candidate with no false abort, or None when there is none."""
    clean = [r for r, n in counts.items() if n == 0]
    return max(clean) if clean else None


def tuning_report(rows: dict[tuple[str, str], list[dict[str, Any]]]) -> dict[str, Any]:
    """Return the false aborts per candidate over the sets, the chosen radius and the closest true approach."""
    counts = {CANDIDATES[tag]: sum(false_aborts(rows[(tag, name)]) for name in TUNING_SEEDS) for tag in CANDIDATES}
    return {
        "false_aborts": {str(r): n for r, n in counts.items()},
        "per_set": {f"{tag}_{name}": false_aborts(rows[(tag, name)]) for tag in CANDIDATES for name in TUNING_SEEDS},
        "chosen_r_trig_m": choose(counts),
        "min_distance_m": min(r["min_distance_m"] for rs in rows.values() for r in rs),
        "runs": sum(len(rs) for rs in rows.values()),
    }


def main() -> None:
    """Read the nine tuning sets and write the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = {(tag, name): json.loads((args.root / f"mc_kom_tune_{tag}_{name}" / "summaries.json").read_text(encoding="utf-8"))
            for tag in CANDIDATES for name in TUNING_SEEDS}
    report = tuning_report(rows)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
