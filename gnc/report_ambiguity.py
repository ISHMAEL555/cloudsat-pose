"""The ambiguity guard's tuning rule and held-out comparison (docs/gnc_ambiguity_guard_design.md, sections 5, 6).

    .venv/bin/python -m gnc.report_ambiguity tune --root <dir with m<margin>_<set>> --out <json>
    .venv/bin/python -m gnc.report_ambiguity heldout --root <results/gnc> --out <json>

Held out, the base arm is in mc_lwm_<set> and the new arm in mc_amg_<set>; the pair with the long window off is
mc_7f_fault_stuck_off and mc_amg_fault_stuck_off_short.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from gnc.make_amg_scenarios import FAULT_SETS, MARGINS
from gnc.report_7d import thruster_faults
from gnc.report_abort_delivery import arm_stats, load
from gnc.report_long_window import set_counts
from gnc.report_onboard_truth import differing

STUCK_OFF, STUCK_ON = FAULT_SETS
NO_FAULT = ("spin0", "abort")
SETS = (*NO_FAULT, *FAULT_SETS)
PREFIX = {"base": "mc_lwm_", "new": "mc_amg_"}
SHORT = {"base": "mc_7f_fault_stuck_off", "new": "mc_amg_fault_stuck_off_short"}
RUNS_PER_ARM = 500


def fault_figures(root: Path, off: str, on: str) -> dict[str, Any]:
    """Return the figures of one arm's two fault sets, in the directories `off` and `on` under root."""
    rows = {name: load(root, (name,)) for name in (off, on)}
    found = {name: thruster_faults(rows[name], root / name) for name in (off, on)}
    both = rows[off] + rows[on]
    return {
        "wrong": found[off]["wrong_thruster"] + found[on]["wrong_thruster"],
        "stuck_off_isolated": found[off]["stuck_off_isolated"],
        "stuck_on_within_5_s": found[on]["stuck_on_isolated_within_5_s"],
        "approach_end": set_counts(rows[off])["approach_end"],
        "keep_out": set_counts(both)["keep_out"],
        "refused_runs": sum(bool(r.get("thruster_ambiguous_windows")) for r in both),
        "delivery": arm_stats(both),
    }


def choose(arms: list[dict[str, Any]]) -> int | None:
    """Apply the rule of section 5: the largest eligible margin above 0, or None."""
    base = next(a for a in arms if a["margin"] == 0)
    eligible = [a["margin"] for a in arms
                if a["margin"] > 0 and a["wrong"] == 0 and a["keep_out"] == 0
                and a["stuck_on_within_5_s"] >= base["stuck_on_within_5_s"]
                and a["stuck_off_isolated"] >= base["stuck_off_isolated"] - 2
                and a["approach_end"] <= base["approach_end"]]
    return max(eligible, default=None)


def criteria(report: dict[str, Any]) -> dict[str, bool]:
    """Return AMG-03 to AMG-09 as pass or fail (AMG-01 and AMG-02 are the test suite)."""
    arms, base, new = report["arms"], report["fdir04"]["base"], report["fdir04"]["new"]
    sets, fault = report["sets"], report["fault_new"]
    ended = fault["burns"] - fault["unfinished"]
    return {
        "AMG-03": (all(a["runs"] == RUNS_PER_ARM and a["dirty"] == 0 for a in arms.values())
                   and len({c for a in arms.values() for c in a["commits"]}) == 1),
        "AMG-04": report["no_fault_isolations_new"] == 0 and not report["differing_without_fault"],
        "AMG-05": report["wrong_new"] == 0,
        "AMG-06": (new["stuck_off_isolated"] >= base["stuck_off_isolated"] - 2
                   and sets[STUCK_OFF]["new"]["approach_end"] <= sets[STUCK_OFF]["base"]["approach_end"] + 1),
        "AMG-07": new["stuck_on_within_5_s"] >= base["stuck_on_within_5_s"],
        "AMG-08": all(s["new"]["keep_out"] == 0 and s["new"]["corridor"] <= s["base"]["corridor"] for s in sets.values()),
        "AMG-09": fault["unfinished"] == 0 and fault["onboard_over"] == 0 and fault["truth_over"] <= 0.2 * ended,
    }


def provenance(root: Path, names: tuple[str, ...]) -> dict[str, Any]:
    """Return the number of runs under the directories, their commits and how many were dirty."""
    records = [json.loads(p.read_text(encoding="utf-8")) for name in names for p in (root / name).glob("seed_*/provenance.json")]
    return {"runs": len(records), "commits": sorted({r["commit"] for r in records}), "dirty": sum(bool(r["dirty"]) for r in records)}


def tune(root: Path) -> dict[str, Any]:
    """Return the tuning table and the chosen margin."""
    arms = [{"margin": m, **fault_figures(root, f"m{m}_{STUCK_OFF}", f"m{m}_{STUCK_ON}"),
             "provenance": provenance(root, tuple(f"m{m}_{name}" for name in FAULT_SETS))} for m in (0, *MARGINS)]
    return {"arms": arms, "chosen": choose(arms)}


def heldout(root: Path) -> dict[str, Any]:
    """Return the held-out report."""
    rows = {arm: {name: load(root, (prefix + name,)) for name in SETS} for arm, prefix in PREFIX.items()}
    figures = {arm: fault_figures(root, prefix + STUCK_OFF, prefix + STUCK_ON) for arm, prefix in PREFIX.items()}
    report: dict[str, Any] = {
        "arms": {arm: provenance(root, tuple(prefix + name for name in SETS)) for arm, prefix in PREFIX.items()},
        "no_fault_isolations_new": sum(set_counts(rows["new"][name])["isolations"] for name in NO_FAULT),
        "differing": {name: differing(rows["base"][name], rows["new"][name]) for name in SETS},
        "fdir04": figures,
        "wrong_new": figures["new"]["wrong"],
        "sets": {name: {arm: set_counts(rows[arm][name]) for arm in PREFIX} for name in SETS},
        "fault_new": figures["new"]["delivery"],
        "long_window_off": {},
    }
    for arm, name in SHORT.items():
        short = load(root, (name,))
        found = thruster_faults(short, root / name)
        report["long_window_off"][arm] = {
            "provenance": provenance(root, (name,)), "stuck_off_isolated": found["stuck_off_isolated"],
            "wrong": found["wrong_thruster"], "wrong_seeds": [o["seed"] for o in found["runs_detail"] if o["wrong_thruster"]],
            **set_counts(short), "delivery": arm_stats(short),
        }
    report["differing_without_fault"] = [seed for name in NO_FAULT for seed in report["differing"][name]]
    report["criteria"] = criteria(report)
    return report


def main() -> None:
    """Parse the arguments, write the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("tune", "heldout"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = (tune if args.stage == "tune" else heldout)(args.root)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
