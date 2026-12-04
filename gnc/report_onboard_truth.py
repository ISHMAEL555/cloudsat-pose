"""Compare the onboard truth removal's two arms on the held-out seeds (docs/gnc_onboard_truth.md, section 6).

    .venv/bin/python -m gnc.report_onboard_truth --base <results/gnc> --new <results/gnc> --out <json>
"""

import argparse
import json
from pathlib import Path
from typing import Any

from gnc.report_7d import thruster_faults
from gnc.report_abort_delivery import arm_stats, load

NO_THRUSTER_FAULT = ("mc_7f_spin0", "mc_7f_spin2", "mc_7f_backlit", "mc_7f_fault_long", "mc_7f_abort")
STUCK_ON, STUCK_OFF = "mc_7f_fault_stuck_on", "mc_7f_fault_stuck_off"
SETS = (*NO_THRUSTER_FAULT, STUCK_ON, STUCK_OFF)
RUNS_PER_ARM = 850
TIMINGS = ("latency_ms", "mpc_solve_ms_max")  # wall clock: differs between any two runs


def differing(base: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[int]:
    """Return the seeds whose two summaries differ in anything but the wall-clock timings."""
    # repr: NaN equals NaN
    strip = {r["seed"]: repr(sorted((k, v) for k, v in r.items() if k not in TIMINGS)) for r in new}
    return sorted(r["seed"] for r in base if repr(sorted((k, v) for k, v in r.items() if k not in TIMINGS)) != strip.get(r["seed"]))


def onboard_events(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Return how often the thruster monitor and the keep-out trigger fired."""
    return {
        "detections": sum(r.get("thruster_fault_detected_s") is not None for r in rows),
        "keep_out_aborts": sum(r["abort_reason"] == "keep-out breach" for r in rows),
    }


def criteria(report: dict[str, Any]) -> dict[str, bool]:
    """Return OBH-01 to OBH-06 as pass or fail."""
    base, new = report["fdir04"]["base"], report["fdir04"]["new"]
    over = report["truth_over"]
    return {
        "OBH-01": all(a["runs"] == RUNS_PER_ARM and len(a["commits"]) == 1 and a["dirty"] == 0 for a in report["arms"].values()),
        "OBH-02": not any(report["events_new"].values()),
        "OBH-03": not report["differing_without_thruster_fault"],
        "OBH-04": (new["stuck_on_isolated_within_5_s"] >= base["stuck_on_isolated_within_5_s"]
                   and abs(new["stuck_off_isolated"] - base["stuck_off_isolated"]) <= 2 and new["wrong_thruster"] <= base["wrong_thruster"]),
        "OBH-05": all(s["new"] <= s["base"] for s in report["keep_out"].values()),
        "OBH-06": over["fault"]["new"] <= over["fault"]["base"] + 2 and over["scripted"]["new"] <= over["scripted"]["base"],
    }


def provenance(root: Path) -> dict[str, Any]:
    """Return the number of runs of an arm, their commits and how many were dirty."""
    records = [json.loads(p.read_text(encoding="utf-8")) for name in SETS for p in (root / name).glob("seed_*/provenance.json")]
    return {"runs": len(records), "commits": sorted({r["commit"] for r in records}), "dirty": sum(bool(r["dirty"]) for r in records)}


def isolation(root: Path) -> dict[str, Any]:
    """Return the GNC-FDIR-04 counts of the two thruster fault sets of an arm."""
    on, off = (thruster_faults(load(root, (name,)), root / name) for name in (STUCK_ON, STUCK_OFF))
    return {"stuck_on_isolated_within_5_s": on["stuck_on_isolated_within_5_s"], "stuck_off_isolated": off["stuck_off_isolated"],
            "wrong_thruster": on["wrong_thruster"] + off["wrong_thruster"], "unsafe": on["unsafe"] + off["unsafe"]}


def main() -> None:
    """Read both arms, write the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    roots = {"base": args.base, "new": args.new}
    fault = {arm: arm_stats(load(root, (STUCK_OFF, STUCK_ON))) for arm, root in roots.items()}
    scripted = {arm: arm_stats(load(root, ("mc_7f_abort",))) for arm, root in roots.items()}
    report: dict[str, Any] = {
        "arms": {arm: provenance(root) for arm, root in roots.items()},
        "events_new": onboard_events(load(args.new, NO_THRUSTER_FAULT)),
        "differing": {name: differing(load(args.base, (name,)), load(args.new, (name,))) for name in SETS},
        "fdir04": {arm: isolation(root) for arm, root in roots.items()},
        "keep_out": {name: {arm: sum(r["keep_out_violations"] > 0 for r in load(root, (name,))) for arm, root in roots.items()} for name in SETS},
        "fault": fault,
        "scripted": scripted,
        "truth_over": {"fault": {a: s["truth_over"] for a, s in fault.items()}, "scripted": {a: s["truth_over"] for a, s in scripted.items()}},
    }
    report["differing_without_thruster_fault"] = [seed for name in NO_THRUSTER_FAULT for seed in report["differing"][name]]
    report["criteria"] = criteria(report)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
