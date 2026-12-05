"""Compare the stalled approach's two arms on the held-out seeds (docs/gnc_stall_timeout_design.md, section 6).

    .venv/bin/python -m gnc.report_timeout --root <results/gnc> --out <json>

The base arm is in mc_tmob_<set>, the new arm in mc_tmo_<set>.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from gnc.report_abort_delivery import delivery_error, load
from gnc.report_ambiguity import provenance
from gnc.report_long_window import set_counts
from gnc.report_onboard_truth import differing

FAULT_FREE = ("spin0", "spin2", "backlit")
SETS = (*FAULT_FREE, "fault_stuck_off", "fault_stuck_on", "abort", "stuck_off_short")
PREFIX = {"base": "mc_tmob_", "new": "mc_tmo_"}
RUNS_PER_ARM = 1200
TIME_OUT_S = 1500.0
REASON = "approach timeout"
BOUND_M_S = 0.005  # GNC-FDIR-05


def ended_in_time(row: dict[str, Any], time_out: float) -> bool:
    """Return whether the run reached HOLD or aborted within time_out of entering APPROACH."""
    entered = row.get("approach_entered_s")
    ends = [t for t in (row.get("hold_entered_s"), row.get("abort_entered_s")) if t is not None]
    return entered is not None and bool(ends) and min(ends) - entered < time_out


def compare(base: list[dict[str, Any]], new: list[dict[str, Any]], time_out: float) -> dict[str, list[int]]:
    """Return the seeds of one set that differ, that the time-out ended, and what that cost."""
    before = {r["seed"]: r for r in base}
    changed = differing(base, new)
    ended = sorted(r["seed"] for r in new if r["abort_reason"] == REASON)
    limit = {s: (before[s]["approach_entered_s"] or 0.0) + time_out for s in ended}
    return {
        "differing": changed,
        "differing_too_early": [s for s in changed if before[s].get("approach_entered_s") is None or ended_in_time(before[s], time_out)],
        "timeouts": ended,
        "would_have_held": [s for s in ended if before[s].get("hold_entered_s") is not None],
        "isolations_cut_off": [s for s in ended if (before[s].get("thruster_fault_isolated_s") or 0.0) > limit[s]],
    }


def burn_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the counts of the burns of the runs the time-out ended."""
    done = [r for r in rows if r.get("post_burn_v_error_H_m_s") is not None]
    truth = [delivery_error(r) for r in done]
    return {
        "burns": len(rows), "unfinished": len(rows) - len(done),
        "stalled": sum(bool(r["burn_stalled"]) for r in done),
        "onboard_over": sum(not r["burn_stalled"] and r["burn_residual_m_s"] > BOUND_M_S for r in done),
        "truth_over": sum(e > BOUND_M_S * 1e3 for e in truth),
        "truth_max_mm_s": round(max(truth), 6) if truth else None,
    }


def criteria(report: dict[str, Any]) -> dict[str, bool]:
    """Return TMO-02 to TMO-07 as pass or fail (TMO-01 is the test suite)."""
    arms, sets, pairs, burns = report["arms"], report["sets"], report["pairs"], report["burns"]
    return {
        "TMO-02": (all(a["runs"] == RUNS_PER_ARM and a["dirty"] == 0 for a in arms.values())
                   and len({c for a in arms.values() for c in a["commits"]}) == 1),
        "TMO-03": all(not pairs[n]["timeouts"] and not pairs[n]["differing"] for n in FAULT_FREE),
        "TMO-04": all(s["new"]["approach_end"] == 0 for s in sets.values()),
        "TMO-05": all(s["new"]["keep_out"] == 0 and s["new"]["corridor"] <= s["base"]["corridor"] for s in sets.values()),
        "TMO-06": not any(p["differing_too_early"] for p in pairs.values()),
        "TMO-07": burns["unfinished"] == 0 and burns["onboard_over"] == 0,
    }


def main() -> None:
    """Read both arms, write the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = {arm: {name: load(args.root, (prefix + name,)) for name in SETS} for arm, prefix in PREFIX.items()}
    report: dict[str, Any] = {
        "arms": {arm: provenance(args.root, tuple(prefix + name for name in SETS)) for arm, prefix in PREFIX.items()},
        "sets": {name: {arm: set_counts(rows[arm][name]) for arm in PREFIX} for name in SETS},
        "pairs": {name: compare(rows["base"][name], rows["new"][name], TIME_OUT_S) for name in SETS},
        "burns": burn_counts([r for name in SETS for r in rows["new"][name] if r["abort_reason"] == REASON]),
    }
    report["criteria"] = criteria(report)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
