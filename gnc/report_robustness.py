"""The robustness study's table (docs/gnc_robustness_study.md, sections 3 and 4).

    .venv/bin/python -m gnc.report_robustness --root <results/gnc> --out <json>

Each arm and set is in rob_<arm>_<set>.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from gnc.report_abort_delivery import arm_stats, load
from gnc.report_ambiguity import provenance
from gnc.report_long_window import set_counts

SETS = ("spin0", "abort")
ARMS: dict[str, dict[str, float]] = {
    "nominal": {},
    **{f"thrust{p}": {"thrust_scale_error": p / 100} for p in (2, 5, 10)},
    **{f"mass{p}": {"mass_error": p / 100} for p in (2, 5, 10)},
    **{f"com{c}": {"com_offset_m": c / 100} for c in (1, 2, 5)},
    "combined": {"thrust_scale_error": 0.05, "mass_error": 0.05, "com_offset_m": 0.02},
}
POINTING_DEG = 2.0  # GNC-CTL-01
HOLD_ERROR_M, HOLD_SPEED_M_S, DV_TRANS_M_S = 0.5, 0.02, 1.5  # GNC-GUI-02, GNC-GUI-03
MARGIN = 0.02  # of the set
JUDGED = ("keep_out", "corridor", "hold_missed", "gui02_fail", "dv_over", "pointing_over", "aborts", "isolations",
          "burn_onboard_over", "burn_truth_over")
BY_DESIGN = {"abort": ("hold_missed", "aborts")}  # every run of this set is told to abort


def counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the figures of one set of one arm, counting runs. There is no thruster fault, so every isolation is false."""
    held = [r for r in rows if r.get("hold_entered_s") is not None]
    burns = [r for r in rows if r.get("v_error_at_trigger_H_m_s") is not None]
    delivery = arm_stats(rows) if burns else {"burns": 0, "unfinished": 0, "onboard_over": 0, "truth_over": 0, "stalled": 0}
    return {
        "runs": len(rows), "hold_missed": len(rows) - len(held),
        "aborts": sum(r["final_mode"] == "ABORT" for r in rows),
        **{k: v for k, v in set_counts(rows).items() if k in ("approach_end", "keep_out", "corridor", "min_distance_m")},
        "gui02_fail": sum((r.get("hold_error_steady_max_m") or 0.0) > HOLD_ERROR_M or (r.get("hold_speed_steady_max_m_s") or 0.0) > HOLD_SPEED_M_S for r in held),
        "dv_over": sum(r["dv_trans_m_s"] > DV_TRANS_M_S for r in rows),
        "pointing_over": sum((r.get("pointing_error_max_deg") or 0.0) > POINTING_DEG for r in rows),
        "isolations": sum(r.get("thruster_fault_isolated_s") is not None for r in rows),
        **{f"burn_{k}": delivery[k] for k in ("unfinished", "onboard_over", "truth_over", "stalled")},
        "burns": delivery["burns"],
    }


def broken(nominal: dict[str, dict[str, Any]], level: dict[str, dict[str, Any]]) -> list[str]:
    """Return 'set: figure' where the level's failing runs exceed nominal by over 2% of the set; keep-out by any."""
    out = []
    for name in SETS:
        for key in JUDGED:
            if key in BY_DESIGN.get(name, ()):
                continue
            allowed = 0.0 if key == "keep_out" else MARGIN * level[name]["runs"]
            if level[name][key] - nominal[name][key] > allowed:
                out.append(f"{name}: {key}")
    return sorted(out)


def main() -> None:
    """Read every arm, write the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    names = tuple(f"rob_{arm}_{name}" for arm in ARMS for name in SETS)
    figures = {arm: {name: counts(load(args.root, (f"rob_{arm}_{name}",))) for name in SETS} for arm in ARMS}
    report = {"provenance": provenance(args.root, names), "arms": figures,
              "broken": {arm: broken(figures["nominal"], figures[arm]) for arm in ARMS if arm != "nominal"}}
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
