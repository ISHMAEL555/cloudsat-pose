"""Choose the keep-out monitor's trigger radius from the tuning runs (docs/gnc_keepout_monitor_design.md, 4.2).

    .venv/bin/python -m gnc.report_keepout --root <results/gnc> --out <json> [--held-out] [--hardening]

Arm r80, r84, r88 of set <name> is in <root>/mc_kom_tune_<tag>_<name>/summaries.json.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from gnc.make_kom_scenarios import (CANDIDATES, HARD_CANDIDATES, HARD_ERRORS, HARD_HELD_OUT_RUNS, HARD_HELD_OUT_SEEDS,
                                    HARD_TUNING_SEEDS, HELD_OUT_RUNS, HELD_OUT_SEEDS, TUNING_SEEDS)
from gnc.report_abort_delivery import arm_stats
from gnc.report_onboard_truth import differing

REASON = "keep-out monitor"


def false_aborts(rows: list[dict[str, Any]]) -> int:
    """Return the runs the monitor aborted; the tuning sets are fault-free, so each one is false."""
    return sum(r["abort_reason"] == REASON for r in rows)


def choose(counts: dict[float, int]) -> float | None:
    """Return the largest candidate with no false abort, or None when there is none."""
    clean = [r for r, n in counts.items() if n == 0]
    return max(clean) if clean else None


def tuning_report(rows: dict[tuple[str, str], list[dict[str, Any]]], candidates: dict[str, float] = CANDIDATES,
                  seeds: dict[str, int] = TUNING_SEEDS) -> dict[str, Any]:
    """Return the false aborts per candidate over the sets, the chosen radius and the closest true approach."""
    counts = {candidates[tag]: sum(false_aborts(rows[(tag, name)]) for name in seeds) for tag in candidates}
    return {
        "false_aborts": {str(r): n for r, n in counts.items()},
        "per_set": {f"{tag}_{name}": false_aborts(rows[(tag, name)]) for tag in candidates for name in seeds},
        "chosen_r_trig_m": choose(counts),
        "min_distance_m": min(r["min_distance_m"] for rs in rows.values() for r in rs),
        "runs": sum(len(rs) for rs in rows.values()),
    }


FAULT_FREE = ("spin0", "spin2", "backlit")


def estimate_fault_result(base: list[dict[str, Any]], new: list[dict[str, Any]]) -> dict[str, Any]:
    """KOM-05: runs that enter the keep-out sphere in each arm; passes if base has some and new none."""
    entries = {"base_entries": sum(r["keep_out_violations"] > 0 for r in base), "new_entries": sum(r["keep_out_violations"] > 0 for r in new)}
    return {**entries, "pass": entries["base_entries"] > 0 and entries["new_entries"] == 0}


def corridor_not_worse(base: list[dict[str, Any]], new: list[dict[str, Any]]) -> bool:
    """KOM-04: not more runs with a corridor violation in new than in base."""
    return sum(r["corridor_violations"] > 0 for r in new) <= sum(r["corridor_violations"] > 0 for r in base)


def criteria(report: dict[str, Any]) -> dict[str, bool]:
    """Return KOM-02 to KOM-06 as pass or fail (KOM-01 is the test suite)."""
    arms, sets = report["arms"], report["sets"]
    runs = sum(HELD_OUT_RUNS.values())
    return {
        "KOM-02": all(a["runs"] == runs and len(a["commits"]) == 1 and a["dirty"] == 0 for a in arms.values()) and arms["base"]["commits"] == arms["new"]["commits"],
        "KOM-03": not report["differing_fault_free"],
        "KOM-04": all(s["new"]["keep_out"] == 0 and s["new"]["corridor"] <= s["base"]["corridor"] for s in sets.values()),
        "KOM-05": report["estfault"]["pass"],
        "KOM-06": report["monitor_burns"]["unfinished"] == 0,
    }


def provenance(root: Path, arm: str, prefix: str = "mc_kom_ho", names: dict[str, int] = HELD_OUT_SEEDS) -> dict[str, Any]:
    """Return the number of runs of an arm, their commits and how many were dirty."""
    records = [json.loads(p.read_text(encoding="utf-8")) for name in names for p in (root / f"{prefix}_{arm}_{name}").glob("seed_*/provenance.json")]
    return {"runs": len(records), "commits": sorted({r["commit"] for r in records}), "dirty": sum(bool(r["dirty"]) for r in records)}


def held_out_report(rows: dict[str, dict[str, list[dict[str, Any]]]], arms: dict[str, Any]) -> dict[str, Any]:
    """Return the held-out report from the run summaries rows[arm][set] and the provenance of each arm."""
    count = lambda rs, key: sum(r[key] > 0 for r in rs)  # noqa: E731
    monitor = [r for name in HELD_OUT_SEEDS for r in rows["new"][name] if r["abort_reason"] == REASON]
    report: dict[str, Any] = {
        "arms": arms,
        "sets": {name: {arm: {"keep_out": count(rows[arm][name], "keep_out_violations"), "corridor": count(rows[arm][name], "corridor_violations"),
                              "min_distance_m": min(r["min_distance_m"] for r in rows[arm][name])} for arm in rows} for name in HELD_OUT_SEEDS},
        "differing": {name: differing(rows["base"][name], rows["new"][name]) for name in HELD_OUT_SEEDS},
        "monitor_aborts": {name: false_aborts(rows["new"][name]) for name in HELD_OUT_SEEDS},
        "estfault": estimate_fault_result(rows["base"]["estfault"], rows["new"]["estfault"]),
        "monitor_burns": arm_stats(monitor),
    }
    report["differing_fault_free"] = [seed for name in FAULT_FREE for seed in report["differing"][name]]
    report["criteria"] = criteria(report)
    return report


def main_held_out(root: Path, out: Path) -> None:
    """Read both arms of the held-out sets and write the report."""
    rows = {arm: {name: json.loads((root / f"mc_kom_ho_{arm}_{name}" / "summaries.json").read_text(encoding="utf-8")) for name in HELD_OUT_SEEDS}
            for arm in ("base", "new")}
    report = held_out_report(rows, {arm: provenance(root, arm) for arm in rows})
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


MIN_BASE_ENTRIES = 20  # KOH-04: an error set counts only if the base arm enters the sphere at least this often


def hardening_criteria(report: dict[str, Any]) -> dict[str, bool]:
    """Return KOH-02 to KOH-05 as pass or fail (KOH-01 is the test suite)."""
    arms, errors = report["arms"], report["errors"]
    runs = sum(HARD_HELD_OUT_RUNS.values())
    counted = [name for name, e in errors.items() if e["counted"]]
    return {
        "KOH-02": all(a["runs"] == runs and len(a["commits"]) == 1 and a["dirty"] == 0 for a in arms.values()) and arms["base"]["commits"] == arms["new"]["commits"],
        "KOH-03": not report["differing_fault_free"] and all(report["monitor_aborts"][name] == 0 for name in FAULT_FREE),
        "KOH-04": all(errors[name]["new_entries"] == 0 for name in counted) and all(any(name.endswith(kind) for name in counted) for kind in ("hold", "appr")),
        "KOH-05": report["monitor_burns"]["unfinished"] == 0,
    }


def hardening_report(rows: dict[str, dict[str, list[dict[str, Any]]]], arms: dict[str, Any]) -> dict[str, Any]:
    """Return the hardened monitor's held-out report from rows[arm][set] and the provenance of each arm."""
    names = HARD_HELD_OUT_SEEDS
    count = lambda rs, key: sum(r[key] > 0 for r in rs)  # noqa: E731
    monitor = [r for name in names for r in rows["new"][name] if r["abort_reason"] == REASON]
    errors = {}
    for name in HARD_ERRORS:
        base_entries = count(rows["base"][name], "keep_out_violations")
        errors[name] = {"base_entries": base_entries, "new_entries": count(rows["new"][name], "keep_out_violations"),
                        "counted": base_entries >= MIN_BASE_ENTRIES}
    report: dict[str, Any] = {
        "arms": arms,
        "sets": {name: {arm: {"keep_out": count(rows[arm][name], "keep_out_violations"), "corridor": count(rows[arm][name], "corridor_violations"),
                              "min_distance_m": min(r["min_distance_m"] for r in rows[arm][name])} for arm in rows} for name in names},
        "differing": {name: differing(rows["base"][name], rows["new"][name]) for name in names},
        "monitor_aborts": {name: false_aborts(rows["new"][name]) for name in names},
        "errors": errors,
        "monitor_burns": arm_stats(monitor) if monitor else {"burns": 0, "unfinished": 0},
    }
    report["differing_fault_free"] = [seed for name in FAULT_FREE for seed in report["differing"][name]]
    report["criteria"] = hardening_criteria(report)
    return report


def main_hardening_held_out(root: Path, out: Path) -> None:
    """Read both arms of the hardened monitor's held-out sets and write the report."""
    rows = {arm: {name: json.loads((root / f"mc_koh_ho_{arm}_{name}" / "summaries.json").read_text(encoding="utf-8")) for name in HARD_HELD_OUT_SEEDS}
            for arm in ("base", "new")}
    report = hardening_report(rows, {arm: provenance(root, arm, "mc_koh_ho", HARD_HELD_OUT_SEEDS) for arm in rows})
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


def main() -> None:
    """Read the nine tuning sets and write the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--held-out", action="store_true", help="report the held-out sets instead of the tuning sets")
    parser.add_argument("--hardening", action="store_true", help="report the hardened monitor's sets (tuning, or held-out with --held-out)")
    args = parser.parse_args()
    if args.held_out and args.hardening:
        return main_hardening_held_out(args.root, args.out)
    if args.held_out:
        return main_held_out(args.root, args.out)
    prefix, candidates, seeds = ("mc_koh_tune", HARD_CANDIDATES, HARD_TUNING_SEEDS) if args.hardening else ("mc_kom_tune", CANDIDATES, TUNING_SEEDS)
    rows = {(tag, name): json.loads((args.root / f"{prefix}_{tag}_{name}" / "summaries.json").read_text(encoding="utf-8"))
            for tag in candidates for name in seeds}
    report = tuning_report(rows, candidates, seeds)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
