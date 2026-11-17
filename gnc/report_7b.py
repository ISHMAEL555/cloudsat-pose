"""Requirement rows of Phase 7b from the Monte Carlo summaries (docs/gnc_7b_design.md, section 6.3).

    .venv/bin/python -m gnc.report_7b

Reads results/gnc/<set>/summaries.json for the held-out sets and the fault and abort sets, and
results/gnc/report_7b.json from gnc/plots_7b.py for the consistency and pooled velocity numbers;
writes results/gnc/requirements_7b.json and prints the tables pasted into docs/gnc_7b_results.md.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np

from gnc.consistency import clopper_pearson

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "gnc"


def load(name: str) -> list[dict[str, Any]]:
    """Return the per-seed summaries of one Monte Carlo set, or an empty list."""
    path = RUNS / name / "summaries.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def stats(values: list[float]) -> dict[str, float]:
    """Return min, median, max and the 95th percentile, ignoring NaN."""
    arr = np.array(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0}
    return {"n": int(arr.size), "min": float(arr.min()), "median": float(np.median(arr)), "p95": float(np.percentile(arr, 95)), "max": float(arr.max())}


def per_axis(rows: list[dict[str, Any]], key: str) -> list[dict[str, float]]:
    """Return stats for each axis of a three-element summary entry."""
    return [stats([r[key][k] for r in rows if r.get(key)]) for k in range(3)]


def scenario_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return every requirement measurement of one held-out set."""
    hold = [r for r in rows if r["final_mode"] == "HOLD"]
    injected = sum(r["nav_gross_injected"] for r in rows)
    rejected = sum(r["nav_gross_rejected"] for r in rows)
    aborts = [r for r in rows if r["final_mode"] == "ABORT"]
    block = {
        "runs": len(rows),
        "final_modes": {m: sum(r["final_mode"] == m for r in rows) for m in {r["final_mode"] for r in rows}},
        "backlit_runs": sum(bool(r["nav_backlit"]) for r in rows),
        "restarts": stats([r["nav_restarts"] for r in rows]),
        "nav01_rho_rms_C_steady_m": per_axis(hold, "nav_rho_rms_C_steady_m"),
        "nav01_rho_rms_C_steady_fraction": [stats([r["nav_rho_rms_C_steady_m"][k] / 13.0 for r in hold]) for k in range(3)],
        "nav02_att_rms_steady_deg": stats([r["nav_att_rms_steady_deg"] for r in hold]),
        "nav03_omega_rms_steady_deg_s": stats([r["nav_omega_rms_steady_deg_s"] for r in hold]),
        "nav03_shadow_omega_rms_steady_deg_s": stats([r.get("nav_shadow_omega_rms_steady_deg_s", np.nan) for r in hold]),
        "nav02_shadow_att_rms_steady_deg": stats([r.get("nav_shadow_att_rms_steady_deg", np.nan) for r in hold]),
        "nav05_rejected": [rejected, injected],
        "nav05_lower_95": clopper_pearson(rejected, injected, 0.95, "lower")[0],
        "nav06_v_p997_per_run_m_s": per_axis(rows, "nav_v_p997_H_guided_m_s"),
        "nees_trans_mean": stats([r["nav_nees_trans_mean"] for r in rows]),
        "nees_pose_mean": stats([r["nav_nees_pose_mean"] for r in rows]),
        "nis_mekf_mean": stats([r["nav_nis_mekf_mean"] for r in rows]),
        "nis_cw_mean": stats([r["nav_nis_cw_mean"] for r in rows]),
        "gui01_violations": sum(r["corridor_violations"] + r["keep_out_violations"] for r in rows),
        "gui02_hold_error_steady_m": stats([r["hold_error_steady_max_m"] for r in hold]),
        "gui02_hold_speed_steady_m_s": stats([r["hold_speed_steady_max_m_s"] for r in hold]),
        "gui02_hold_error_entry_m": stats([r["hold_error_entry_max_m"] for r in hold]),
        "gui03_dv_total_m_s": stats([r["dv_total_m_s"] for r in rows]),
        "gui03_dv_trans_m_s": stats([r["dv_trans_m_s"] for r in rows]),
        "gui03_dv_att_m_s": stats([r["dv_att_m_s"] for r in rows]),
        "ctl01_pointing_max_deg": stats([r["pointing_error_max_deg"] for r in rows]),
        "ctl01_pointing_steady_max_deg": stats([r["pointing_error_steady_max_deg"] for r in rows]),
        "approach_entered_s": stats([r["approach_entered_s"] for r in rows]),
        "hold_entered_s": stats([r["hold_entered_s"] for r in hold]),
        "mpc_slack_max": stats([r["mpc_slack_max"] for r in rows]),
        "false_aborts": [len(aborts), len(rows)],
        "false_abort_upper_95": clopper_pearson(len(aborts), len(rows), 0.95, "upper")[1],
        "abort_reasons": [r["abort_reason"] for r in aborts],
        "nav_latency_mean_ms": stats([r["latency_ms"]["navigation"]["mean_ms"] for r in rows]),
        "nav_latency_max_ms": stats([r["latency_ms"]["navigation"]["max_ms"] for r in rows]),
        "mpc_fallbacks": sum(r.get("mpc_fallbacks", 0) for r in rows),
        "mpc_cold_restarts": sum(r.get("mpc_cold_restarts", 0) for r in rows),
        "gnc_latency_mean_ms": stats([sum(r["latency_ms"][s]["mean_ms"] for s in ("guidance", "pointing", "control", "allocation")) for r in rows]),
    }
    return block


def fault_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the outcome of the long-fault or 15-frame-burst set."""
    return {
        "runs": len(rows),
        "final_modes": {m: sum(r["final_mode"] == m for r in rows) for m in {r["final_mode"] for r in rows}},
        "abort_reasons": {m: sum(r["abort_reason"] == m for r in rows) for m in {r["abort_reason"] for r in rows}},
        "long_fault_frames_accepted": stats([r["nav_long_fault_accepted"] for r in rows]),
        "abort_minus_fault_start_s": stats([r.get("abort_after_fault_s", np.nan) for r in rows]),
        "min_distance_m": stats([r["min_distance_m"] for r in rows]),
        "keep_out_violations": sum(r["keep_out_violations"] for r in rows),
        "burn_residual_m_s": stats([r["burn_residual_m_s"] for r in rows]),
        "burn_calibrated": sum(bool(r["burn_calibrated"]) for r in rows),
        "dv_abort_m_s": stats([r["dv_abort_m_s"] for r in rows]),
        "post_burn_v_error_m_s": per_axis([r for r in rows if r.get("post_burn_v_error_H_m_s")], "post_burn_v_error_H_m_s"),
        "v_error_at_trigger_m_s": per_axis([r for r in rows if r.get("v_error_at_trigger_H_m_s")], "v_error_at_trigger_H_m_s"),
    }


def envelope_rows(pooled: float, bands: dict[str, float]) -> list[dict[str, Any]]:
    """GNC-FDIR-02 with the measured velocity bounds: the 7a design and the fallback, pooled and per band."""
    from gnc import abort_envelope
    from gnc.config import load_configs

    configs = load_configs()
    v_post = np.asarray(configs.gnc["abort"]["v_post_H_m_s"], dtype=float)
    r_ko = float(configs.scenario["constraints"]["keep_out_radius_m"])
    cases = [("all triggers, pooled bound", None, pooled)]
    for label, eps in bands.items():
        lo, hi = (float(x) for x in label.split("-"))
        cases.append((f"triggers {lo:g} to {hi:g} m", (lo, hi), eps))
    rows = []
    for label, ranges, eps in cases:
        if ranges is not None and not any(ranges[0] <= np.linalg.norm(xi[:3]) < ranges[1] for _, xi in abort_envelope.triggers(configs, abort_envelope.mean_motion(configs.scenario))):
            continue
        fixed = abort_envelope.evaluate(configs, v_post, eps, ranges=ranges)
        v_fb, fallback = abort_envelope.fallback_design(configs, eps, ranges=ranges)
        rows.append({
            "case": label, "eps_v_m_s": eps, "e_total_m_s": fixed.e_total,
            "fixed_min_distance_m": fixed.min_distance, "fixed_rule_ok": fixed.rule_ok, "fixed_worst": fixed.worst_trigger,
            "fixed_drift_away_m": fixed.smallest_drift_away, "fixed_pass": bool(fixed.min_distance > r_ko and fixed.rule_ok and fixed.smallest_drift_away > 0.0),
            "fallback_v_post_m_s": v_fb.tolist(), "fallback_min_distance_m": fallback.min_distance, "fallback_max_dv_m_s": fallback.max_delta_v,
            "fallback_max_burn_s": fallback.max_burn_s, "fallback_drift_away_m": fallback.smallest_drift_away,
            "fallback_pass": bool(fallback.min_distance > r_ko and fallback.rule_ok and fallback.smallest_drift_away > 0.0),
        })
    return rows


def main() -> None:
    """Collect every set and write the requirement measurements."""
    out: dict[str, Any] = {}
    for name in ("heldout_7b_spin0", "heldout_7b_spin2", "heldout_7b_backlit", "sweep_7b_fo0p0", "sweep_7b_fo0p03", "sweep_7b_fo0p5",
                 "confirm_7b_spin0", "confirm_7b_spin2", "confirm_7b_backlit", "confirm_7b_backlit_aware_r"):
        rows = load(name)
        if rows:
            out[name] = scenario_block(rows)
    for name in ("faults_7b_long", "faults_7b_burst15", "aborts_7b_approach", "aborts_7b_hold", "confirm_7b_abort_hold"):
        rows = load(name)
        if rows:
            out[name] = fault_block(rows)
    plots = RUNS / "report_7b.json"
    if plots.exists():
        report = json.loads(plots.read_text(encoding="utf-8"))
        held = [report[k] for k in ("heldout_7b_spin0", "heldout_7b_spin2", "heldout_7b_backlit") if k in report]
        if held:
            pooled = max(max(h["v_p997_m_s"]) for h in held)
            bands = {}
            for label in held[0]["v_p997_by_range_m_s"]:
                bands[label] = max(max(h["v_p997_by_range_m_s"][label][:3]) for h in held)
            out["nav06_pooled_worst_axis_m_s"] = pooled
            out["nav06_by_range_worst_axis_m_s"] = bands
            out["fdir02_envelope"] = envelope_rows(pooled, bands)
    (RUNS / "requirements_7b.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
