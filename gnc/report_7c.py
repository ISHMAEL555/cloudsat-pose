"""Requirement rows of Phase 7c from the run summaries (docs/gnc_7c_design.md, 6.2).

    .venv/bin/python -m gnc.report_7c

The 7b rows (gnc/report_7b.scenario_block) for every rendered set and its synthetic twin, plus the
perception rows: frame outcomes, GNC-PERF-01 (YOLO + PnP + filters, rendering excluded) and the
render time. Writes results/gnc/requirements_7c.json.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np

from gnc.report_7b import fault_block, load, scenario_block, stats

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "gnc"
SETS = ("heldout_7c_spin0", "heldout_7c_spin2", "heldout_7c_backlit", "heldout_7c_spin0_synthetic", "heldout_7c_spin2_synthetic", "heldout_7c_backlit_synthetic")
ABORTS = ("heldout_7c_abort_hold", "heldout_7c_abort_hold_synthetic")


def perception_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Frame outcomes and timing of a rendered set; empty for a synthetic one."""
    if not rows or "perf01_mean_ms" not in rows[0]:
        return {}
    frames = {k: int(sum(r[k] for r in rows)) for k in ("frames_ok", "frames_gross", "frames_failed", "frames_back_lit", "frames_eclipse")}
    total = frames["frames_ok"] + frames["frames_gross"] + frames["frames_failed"]
    return {
        **frames,
        "gross_share": frames["frames_gross"] / max(1, total - frames["frames_failed"]),
        "failed_share": frames["frames_failed"] / max(1, total),
        "perf01_mean_ms": stats([r["perf01_mean_ms"] for r in rows]),
        "perf01_max_ms": stats([r["perf01_max_ms"] for r in rows]),
        "render_mean_ms": stats([r["render_mean_ms"] for r in rows]),
    }


def gui04(directory: Path) -> dict[str, Any]:
    """GNC-GUI-04: the fewest keypoints in the image over every HOLD frame of the set."""
    import polars as pl  # noqa: PLC0415

    least = []
    for run in sorted(directory.glob("seed_*")):
        f = pl.read_parquet(run / "log.parquet", columns=["mode", "keypoints"]).filter(pl.col("mode") == "HOLD")
        if f.height:
            least.append(int(f["keypoints"].min()))
    return {"runs": len(least), "fewest_keypoints_in_frame": min(least) if least else None}


def main() -> None:
    """Collect every 7c set and write the requirement measurements."""
    out: dict[str, Any] = {}
    for name in SETS:
        rows = load(name)
        if rows:
            out[name] = {**scenario_block(rows), "perception": perception_block(rows), "gui04": gui04(RUNS / name)}
            hold = [r for r in rows if r["final_mode"] == "HOLD"]
            if hold:
                out[name]["pooled"] = {
                    "rho_C_rms_fraction": [float(np.sqrt(np.mean([r["nav_rho_rms_C_steady_m"][k] ** 2 for r in hold]))) / 13.0 for k in range(3)],
                    "att_rms_deg": float(np.sqrt(np.mean([r["nav_att_rms_steady_deg"] ** 2 for r in hold]))),
                    "omega_rms_deg_s": float(np.sqrt(np.mean([r["nav_omega_rms_steady_deg_s"] ** 2 for r in hold]))),
                }
    for name in ABORTS:
        rows = load(name)
        if rows:
            out[name] = fault_block(rows)
    (RUNS / "requirements_7c.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
