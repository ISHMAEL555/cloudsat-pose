"""Requirement rows of Phase 7d from the run summaries and logs (docs/gnc_7d_design.md, section 10).

    .venv/bin/python -m gnc.report_7d SET [SET ...]

For every set: the 7b/7c rows (gnc/report_7b.scenario_block, report_7c.perception_block, pooled
navigation figures) and the 7d rows:
- GNC-FDIR-03: false aborts (any abort that is not scripted, in a set without injected faults) with the
  one-sided 95% Clopper-Pearson upper bound; the requirement is a bound <= 5%.
- GNC-FDIR-04 (sets with a thruster fault): isolated within 5 s of the onset for stuck-on faults; for
  stuck-off ones, within 5 s of the first window whose commanded mean thrust passed the detection level,
  reported as the isolation delay; and every run ends in HOLD or in an abort without a keep-out entry.
- The long-fault set (7b fault model, note 18): runs in which a fault frame's position reached a filter.
- GNC-NAV-05 as restated: the share of gross frames whose position reached neither filter (a frame's
  position is used if the CW EKF accepted it, or if the MEKF accepted it with the flag down).
Writes results/gnc/requirements_7d.json.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import beta as beta_dist

from gnc.report_7b import load, scenario_block, stats
from gnc.report_7c import gui04, perception_block

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "gnc"
FALSE_ABORT_LIMIT = 0.05
ISOLATION_LIMIT_S = 5.0


def upper_bound(failures: int, runs: int, confidence: float = 0.95) -> float:
    """Return the one-sided Clopper-Pearson upper bound on a failure rate."""
    return 1.0 if failures >= runs else float(beta_dist.ppf(confidence, failures + 1, runs - failures))


def false_aborts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """GNC-FDIR-03 for a set without injected faults."""
    reasons = [r["abort_reason"] for r in rows if r["final_mode"] == "ABORT" and r["abort_reason"] != "scripted"]
    bound = upper_bound(len(reasons), len(rows))
    return {"false_aborts": len(reasons), "runs": len(rows), "upper_95": bound, "reasons": reasons, "pass": bool(bound <= FALSE_ABORT_LIMIT)}


def thruster_faults(rows: list[dict[str, Any]], directory: Path) -> dict[str, Any]:
    """GNC-FDIR-04 for a set with injected thruster faults (the scenario's fault, drawn per seed)."""
    from gnc.sim import drawn_fault  # noqa: PLC0415
    from gnc.config import load_yaml  # noqa: PLC0415

    out = []
    for r in rows:
        run = directory / f"seed_{r['seed']}"
        spec = drawn_fault(load_yaml(run / "scenario.yaml").get("thruster_fault"), int(r["seed"]), 12)
        isolated = r.get("thruster_fault_isolated_s")
        right = isolated is not None and r.get("thruster_fault_index") == spec["index"]
        delay = (isolated - spec["start_s"]) if isolated is not None else None
        safe = r["final_mode"] == "HOLD" or (r["final_mode"] == "ABORT" and r["keep_out_violations"] == 0)
        out.append({"seed": r["seed"], "kind": spec["kind"], "index": spec["index"], "isolated": bool(right), "wrong_thruster": isolated is not None and not right,
                    "delay_s": delay, "final_mode": r["final_mode"], "safe": bool(safe)})
    on = [o for o in out if o["kind"] == "stuck_on"]
    return {
        "runs": len(out),
        "stuck_on_isolated_within_5_s": sum(o["isolated"] and o["delay_s"] is not None and o["delay_s"] <= ISOLATION_LIMIT_S for o in on),
        "stuck_on_runs": len(on),
        "stuck_off_isolated": sum(o["isolated"] for o in out if o["kind"] == "stuck_off"),
        "wrong_thruster": sum(o["wrong_thruster"] for o in out),
        "unsafe": sum(not o["safe"] for o in out),
        "delay_s": stats([o["delay_s"] for o in out if o["delay_s"] is not None]),
        "runs_detail": out,
    }


def gross_kept_out(directory: Path) -> dict[str, Any]:
    """GNC-NAV-05 as restated in 7d, from the logs of a set."""
    gross = used = 0
    for run in sorted(directory.glob("seed_*")):
        cols = ["nav_kind", "nav_accepted", "nav_cw_accepted", "nav_flag"]
        f = pl.read_parquet(run / "log.parquet")
        if "nav_flag" not in f.columns:
            continue
        f = f.select(cols).filter(pl.col("nav_kind") == "gross")
        gross += f.height
        used += int((f["nav_cw_accepted"] | (f["nav_accepted"] & ~f["nav_flag"])).sum())
    share = 1.0 - used / gross if gross else float("nan")
    return {"gross_frames": gross, "position_used": used, "kept_out_share": share, "pass": bool(gross and share >= 0.99)}


def long_faults(rows: list[dict[str, Any]], directory: Path) -> dict[str, Any]:
    """The 7b long-fault set (note 18): fault frames whose position reached a filter, and the outcomes."""
    out = []
    for r in rows:
        f = pl.read_parquet(directory / f"seed_{r['seed']}" / "log.parquet").filter(pl.col("nav_kind") == "long_fault")
        used = int((f["nav_cw_accepted"] | (f["nav_accepted"] & ~f["nav_flag"])).sum()) if f.height else 0
        safe = r["final_mode"] == "HOLD" or (r["final_mode"] == "ABORT" and r["keep_out_violations"] == 0)
        out.append({"seed": r["seed"], "fault_frames": f.height, "position_used": used, "final_mode": r["final_mode"], "safe": bool(safe)})
    injected = [o for o in out if o["fault_frames"] > 0]
    return {"runs": len(out), "injected": len(injected), "adopted_runs": sum(o["position_used"] > 0 for o in injected),
            "hold": sum(o["final_mode"] == "HOLD" for o in out), "unsafe": sum(not o["safe"] for o in out), "runs_detail": out}


def set_block(name: str) -> dict[str, Any]:
    """All the rows of one set."""
    rows = load(name)
    directory = RUNS / name
    block: dict[str, Any] = {**scenario_block(rows), "perception": perception_block(rows), "gui04": gui04(directory), "nav05_7d": gross_kept_out(directory)}
    hold = [r for r in rows if r["final_mode"] == "HOLD"]
    if hold:
        block["pooled"] = {
            "rho_C_rms_fraction": [float(np.sqrt(np.mean([r["nav_rho_rms_C_steady_m"][k] ** 2 for r in hold]))) / 13.0 for k in range(3)],
            "att_rms_deg": float(np.sqrt(np.mean([r["nav_att_rms_steady_deg"] ** 2 for r in hold]))),
            "omega_rms_deg_s": float(np.sqrt(np.mean([r["nav_omega_rms_steady_deg_s"] ** 2 for r in hold]))),
        }
    if "fault_long" in name:
        block["long_fault"] = long_faults(rows, directory)
    elif any("thruster_fault_index" in r for r in rows) or "fault" in name:
        block["fdir04"] = thruster_faults(rows, directory)
    elif "abort" not in name:
        block["fdir03"] = false_aborts(rows)
    return block


def main() -> None:
    """Command line: the requirement rows of the given sets."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sets", nargs="+")
    args = parser.parse_args()
    out = {name: set_block(name) for name in args.sets if (RUNS / name / "summaries.json").exists()}
    (RUNS / "requirements_7d.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("final_modes", "fdir03", "pooled", "nav05_7d")} for k, v in out.items()}, indent=1, default=float))


if __name__ == "__main__":
    main()
