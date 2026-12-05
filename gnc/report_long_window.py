"""Compare the long-window monitor's two arms on the held-out seeds (docs/gnc_long_window_design.md, section 5).

    .venv/bin/python -m gnc.report_long_window --root <results/gnc of the campaign> --out <json>

The base arm is in mc_7f_<set>, the new arm in mc_lwm_<set>.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from gnc.report_7d import thruster_faults
from gnc.report_abort_delivery import arm_stats, load
from gnc.report_onboard_truth import differing

NO_THRUSTER_FAULT = ("spin0", "spin2", "backlit", "fault_long", "abort")
STUCK_ON, STUCK_OFF = "fault_stuck_on", "fault_stuck_off"
SETS = (*NO_THRUSTER_FAULT, STUCK_ON, STUCK_OFF)
PREFIX = {"base": "mc_7f_", "new": "mc_lwm_"}
RUNS_PER_ARM = 850


def set_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the runs of a set with an isolation, an end in APPROACH, a keep-out or a corridor violation."""
    return {
        "isolations": sum(r.get("thruster_fault_isolated_s") is not None for r in rows),
        "approach_end": sum(r["final_mode"] == "APPROACH" for r in rows),
        "keep_out": sum(r["keep_out_violations"] > 0 for r in rows),
        "corridor": sum(r["corridor_violations"] > 0 for r in rows),
        "min_distance_m": min(r["min_distance_m"] for r in rows),
    }


def price(base: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[int]:
    """Return the seeds that end in HOLD in base and in ABORT in new (the cost of LWM-D2)."""
    after = {r["seed"]: r["final_mode"] for r in new}
    return sorted(r["seed"] for r in base if r["final_mode"] == "HOLD" and after.get(r["seed"]) == "ABORT")


def criteria(report: dict[str, Any]) -> dict[str, bool]:
    """Return LWM-03 to LWM-08 as pass or fail (LWM-01 and LWM-02 are the test suite)."""
    arms, base, new = report["arms"], report["fdir04"]["base"], report["fdir04"]["new"]
    sets, fault = report["sets"], report["fault_new"]
    ended = fault["burns"] - fault["unfinished"]
    return {
        "LWM-03": (all(a["runs"] == RUNS_PER_ARM and a["dirty"] == 0 for a in arms.values())
                   and len({c for a in arms.values() for c in a["commits"]}) == 1),
        "LWM-04": report["no_fault_isolations_new"] == 0 and not report["differing_without_thruster_fault"],
        "LWM-05": (new["stuck_off_isolated"] >= 45 and new["stuck_off_isolated"] > base["stuck_off_isolated"]
                   and report["wrong_thruster_stuck_off_new"] == 0 and sets[STUCK_OFF]["new"]["approach_end"] <= 1),
        "LWM-06": new["stuck_on_isolated_within_5_s"] == 50 and not report["differing_stuck_on"],
        "LWM-07": all(s["new"]["keep_out"] == 0 and s["new"]["corridor"] <= s["base"]["corridor"] for s in sets.values()),
        "LWM-08": fault["unfinished"] == 0 and fault["onboard_over"] == 0 and fault["truth_over"] <= 0.2 * ended,
    }


def provenance(root: Path, prefix: str) -> dict[str, Any]:
    """Return the number of runs of an arm, their commits and how many were dirty."""
    records = [json.loads(p.read_text(encoding="utf-8")) for name in SETS for p in (root / (prefix + name)).glob("seed_*/provenance.json")]
    return {"runs": len(records), "commits": sorted({r["commit"] for r in records}), "dirty": sum(bool(r["dirty"]) for r in records)}


def main() -> None:
    """Read both arms, write the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = {arm: {name: load(args.root, (prefix + name,)) for name in SETS} for arm, prefix in PREFIX.items()}
    faults = {arm: {name: thruster_faults(rows[arm][name], args.root / (PREFIX[arm] + name)) for name in (STUCK_ON, STUCK_OFF)}
              for arm in PREFIX}
    delivery = {arm: arm_stats(rows[arm][STUCK_OFF] + rows[arm][STUCK_ON]) for arm in PREFIX}
    report: dict[str, Any] = {
        "arms": {arm: provenance(args.root, prefix) for arm, prefix in PREFIX.items()},
        "no_fault_isolations_new": sum(set_counts(rows["new"][name])["isolations"] for name in NO_THRUSTER_FAULT),
        "differing": {name: differing(rows["base"][name], rows["new"][name]) for name in SETS},
        "fdir04": {arm: {"stuck_off_isolated": f[STUCK_OFF]["stuck_off_isolated"],
                         "stuck_on_isolated_within_5_s": f[STUCK_ON]["stuck_on_isolated_within_5_s"],
                         "wrong_thruster": f[STUCK_OFF]["wrong_thruster"] + f[STUCK_ON]["wrong_thruster"],
                         "stuck_off_delay_s": f[STUCK_OFF]["delay_s"]} for arm, f in faults.items()},
        "wrong_thruster_stuck_off_new": faults["new"][STUCK_OFF]["wrong_thruster"],
        "sets": {name: {arm: set_counts(rows[arm][name]) for arm in PREFIX} for name in SETS},
        "fault_base": delivery["base"],
        "fault_new": delivery["new"],
        "scripted": {arm: arm_stats(rows[arm]["abort"]) for arm in PREFIX},
        "long_window_isolations": sorted(r["seed"] for r in rows["new"][STUCK_OFF] if r.get("thruster_fault_long_window")),
        "hold_in_base_abort_in_new": price(rows["base"][STUCK_OFF], rows["new"][STUCK_OFF]),
        "stuck_off_delay_median_s": {arm: float(np.median([o["delay_s"] for o in f[STUCK_OFF]["runs_detail"] if o["isolated"]]))
                                     for arm, f in faults.items()},
    }
    report["differing_without_thruster_fault"] = [seed for name in NO_THRUSTER_FAULT for seed in report["differing"][name]]
    report["differing_stuck_on"] = report["differing"][STUCK_ON]
    report["criteria"] = criteria(report)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
