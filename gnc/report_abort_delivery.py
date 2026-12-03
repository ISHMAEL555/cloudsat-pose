"""Compare the abort burns of two arms run on the same seeds (docs/gnc_abort_frame_fix.md, sections 2 and 4).

    .venv/bin/python -m gnc.report_abort_delivery --base <results/gnc> --fix <results/gnc> --out <json>
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

FAULT_SETS = ("mc_7f_fault_stuck_off", "mc_7f_fault_stuck_on")
SCRIPTED_SET = "mc_7f_abort"
BOUND_MM_S = 5.0  # GNC-FDIR-05


def delivery_error(row: dict[str, Any]) -> float | None:
    """Return the largest per-axis |v_end - v_trigger - dv_cmd| against truth in mm/s; None if no burn ended."""
    post = row.get("post_burn_v_error_H_m_s")
    if post is None:
        return None
    return float(np.abs(np.add(post, row["v_error_at_trigger_H_m_s"])).max() * 1e3)


def arm_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the counts and the delivery error statistics of one arm's runs."""
    burns = [r for r in rows if r.get("v_error_at_trigger_H_m_s") is not None]
    ended = [r for r in burns if delivery_error(r) is not None]
    errors = np.array([delivery_error(r) for r in ended])
    return {
        "runs": len(rows),
        "burns": len(burns),
        "unfinished": len(burns) - len(ended),
        "stalled": sum(bool(r["burn_stalled"]) for r in ended),
        "onboard_over": sum(not r["burn_stalled"] and r["burn_residual_m_s"] * 1e3 > BOUND_MM_S for r in ended),
        "truth_over": int((errors > BOUND_MM_S).sum()),
        "truth_median_mm_s": float(np.median(errors)) if ended else None,
        "truth_p95_mm_s": float(np.percentile(errors, 95)) if ended else None,
        "truth_max_mm_s": float(errors.max()) if ended else None,
        "keep_out": sum(r["keep_out_violations"] > 0 for r in rows),
        "min_distance_m": min(r["min_distance_m"] for r in rows),
    }


def mismatched(base: list[dict[str, Any]], fix: list[dict[str, Any]]) -> list[int]:
    """Return the seeds whose two runs differ before the burn (ABF-01)."""
    keys = ("abort_entered_s", "abort_reason", "v_error_at_trigger_H_m_s")
    others = {r["seed"]: r for r in fix}
    # repr: NaN equals NaN
    return sorted(r["seed"] for r in base if repr([r.get(k) for k in keys]) != repr([others.get(r["seed"], {}).get(k) for k in keys]))


def criteria(report: dict[str, Any]) -> dict[str, bool]:
    """Return ABF-01 to ABF-06 as pass or fail."""
    fault, scripted = report["fault"], report["scripted"]
    return {
        "ABF-01": not report["mismatched_seeds"],
        "ABF-02": fault["fix"]["stalled"] <= 2 and fault["fix"]["stalled"] < fault["base"]["stalled"],
        "ABF-03": fault["fix"]["onboard_over"] + scripted["fix"]["onboard_over"] == 0,
        "ABF-04": fault["fix"]["truth_over"] < fault["base"]["truth_over"],
        "ABF-05": scripted["fix"]["truth_over"] == 0,
        "ABF-06": fault["fix"]["keep_out"] + scripted["fix"]["keep_out"] == 0,
    }


def load(root: Path, sets: tuple[str, ...]) -> list[dict[str, Any]]:
    """Return the run summaries of the sets under root."""
    return [r for name in sets for r in json.loads((root / name / "summaries.json").read_text(encoding="utf-8"))]


def main() -> None:
    """Read both arms, write the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--fix", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report: dict[str, Any] = {"mismatched_seeds": []}
    for label, sets in (("fault", FAULT_SETS), ("scripted", (SCRIPTED_SET,))):
        base, fix = load(args.base, sets), load(args.fix, sets)
        report["mismatched_seeds"] += mismatched(base, fix)
        report[label] = {"base": arm_stats(base), "fix": arm_stats(fix)}
    report["criteria"] = criteria(report)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
