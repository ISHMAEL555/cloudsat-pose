"""The requirement measurements of one closed-loop run (moved out of gnc/sim.py in 7d to keep it short).

`summarise` reads the run's log and the simulation's state at the end and returns the summary written to
`summary.json`: hold, pointing and delta-v figures, the abort and burn figures, the navigation and
perception summaries and, where present, the fault timing.
"""

from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from gnc.types import Mode

FloatArray = NDArray[np.float64]
Simulation = Any  # gnc.sim.Simulation (not imported: sim imports this module)


def summarise(sim: Simulation, hold_entered: float | None, abort_entered: float | None) -> dict[str, Any]:
    """Compute the requirement measurements of the run."""
    frame = sim.log.frame()
    scenario = sim.configs.scenario
    rho_hold = np.asarray(scenario["hold"]["rho_hold_H_m"], dtype=float)
    tan_c = np.tan(np.deg2rad(scenario["constraints"]["corridor_half_angle_deg"]))
    r_ko = scenario["constraints"]["keep_out_radius_m"]
    pos = frame.select(["x", "y", "z"]).to_numpy()
    vel = frame.select(["vx", "vy", "vz"]).to_numpy()
    modes = frame["mode"].to_numpy()
    guided = np.isin(modes, [Mode.APPROACH.value, Mode.HOLD.value])
    corridor = (np.maximum(np.abs(pos[:, 0]), np.abs(pos[:, 2])) - (-pos[:, 1]) * tan_c)[guided]
    keep_out_all = r_ko - np.linalg.norm(pos, axis=1)
    times = frame["t"].to_numpy()
    evaluation = sim.configs.gnc["evaluation"]
    hold = modes == Mode.HOLD.value
    hold_steady = hold & (times >= (hold_entered if hold_entered is not None else np.inf) + evaluation["hold_steady_from_s"])
    hold_entry = hold & ~hold_steady
    pointing = frame["pointing_err_deg"].to_numpy()
    init = modes == Mode.INIT.value
    pointing_steady = guided & (times >= evaluation["pointing_steady_from_s"])
    pointing_entry = guided & ~pointing_steady

    def peak(values: FloatArray, mask: NDArray[np.bool_]) -> float:
        return float(values[mask].max()) if mask.any() else float("nan")

    hold_err = np.linalg.norm(pos - rho_hold, axis=1)
    hold_speed = np.linalg.norm(vel, axis=1)
    dv_total = float(frame["dv_total"][-1])
    dv_trans = float(frame["dv_trans"][-1])
    latency = {stage: {"mean_ms": 1e3 * float(np.mean(v)), "max_ms": 1e3 * float(np.max(v))} for stage, v in sim.latency.items() if v}
    return {
        "seed": sim.seed,
        "duration_s": float(frame["t"][-1]),
        "final_mode": str(modes[-1]),
        "hold_entered_s": hold_entered,
        "abort_entered_s": abort_entered,
        "abort_reason": sim.modes.abort_reason,
        "corridor_violations": int((corridor > 0.0).sum()),
        "corridor_max_violation_m": float(max(corridor.max(), 0.0)) if corridor.size else 0.0,
        "keep_out_violations": int((keep_out_all > 0.0).sum()),
        "min_distance_m": float(np.linalg.norm(pos, axis=1).min()),
        "hold_error_max_m": peak(hold_err, hold),
        "hold_error_entry_max_m": peak(hold_err, hold_entry),
        "hold_error_steady_max_m": peak(hold_err, hold_steady),
        "hold_speed_max_m_s": peak(hold_speed, hold),
        "hold_speed_entry_max_m_s": peak(hold_speed, hold_entry),
        "hold_speed_steady_max_m_s": peak(hold_speed, hold_steady),
        "approach_entered_s": float(times[guided].min()) if guided.any() else np.nan,
        "pointing_error_init_max_deg": peak(pointing, init),
        "pointing_error_max_deg": peak(pointing, guided),
        "pointing_error_transient_max_deg": peak(pointing, pointing_entry),
        "pointing_error_steady_max_deg": peak(pointing, pointing_steady),
        "dv_total_m_s": dv_total,
        "dv_trans_m_s": dv_trans,
        "dv_att_m_s": dv_total - dv_trans,
        "dv_abort_m_s": sim.burn.delta_v_delivered,  # 7e 4.2: delivered, as measured
        "dv_abort_commanded_m_s": sim.burn.delta_v_spent,
        "burn_start_delay_s": sim.burn.start_delay,
        "burn_duration_s": sim.burn.duration,
        "burn_residual_m_s": float(np.abs(sim.burn.remaining).max()) if sim.burn.started else np.nan,  # per axis, as the termination rule
        "burn_calibrated": sim.burn.calibrated,
        "burn_stalled": sim.burn.stalled,
        "mpc_solve_ms_max": float(frame["solve_ms"].max()),
        "mpc_slack_max": float(np.nanmax(frame["slack"].to_numpy())),
        "mpc_fallbacks": guidance_count(sim, frame, "fallback"),
        "mpc_cold_restarts": guidance_count(sim, frame, "cold"),
        "latency_ms": latency,
        **sim.abort_info,
        **fault_timing(sim, abort_entered),
        **nav_summary(sim, frame, guided, hold_steady),
    }


def fault_timing(sim: Simulation, abort_entered: float | None) -> dict[str, Any]:
    """Return the time from the start of the long injected event (fault or 15-frame burst) to the abort."""
    if sim.navigator is None:
        return {}
    long_events = [e for e in sim.navigator.model.events if e.kind in ("long_fault", "long_burst")]
    if not long_events or abort_entered is None:
        return {}
    return {"abort_after_fault_s": float(abort_entered - long_events[0].start_t)}


def guidance_count(sim: Simulation, frame: pl.DataFrame, prefix: str) -> int:
    """Return how many MPC solves had a status starting with prefix (each holds for one guidance period)."""
    rates = sim.configs.gnc["rates"]
    rows = sum(1 for status in frame["mpc_status"].to_list() if status.startswith(prefix))
    return int(round(rows / (rates["control_hz"] // rates["guidance_hz"])))


def nav_summary(sim: Simulation, frame: pl.DataFrame, guided: NDArray[np.bool_], hold_steady: NDArray[np.bool_]) -> dict[str, Any]:
    """Return the navigation measurements of the run (GNC-NAV-01 to 06), empty with perfect navigation."""
    if sim.navigator is None or "nav_kind" not in frame.columns:
        return {}
    nav = sim.navigator
    init = frame["nav_initialised"].to_numpy()
    steady = hold_steady & init
    window = guided & init

    def rms(column: str, mask: NDArray[np.bool_]) -> float:
        values = frame[column].to_numpy()[mask]
        return float(np.sqrt(np.mean(values**2))) if values.size else float("nan")

    def pct997(column: str, mask: NDArray[np.bool_]) -> float:
        values = np.abs(frame[column].to_numpy()[mask])
        return float(np.percentile(values, 99.7)) if values.size else float("nan")

    def mean(column: str, mask: NDArray[np.bool_]) -> float:
        values = frame[column].to_numpy()[mask]
        return float(np.nanmean(values)) if values.size and np.isfinite(values).any() else float("nan")

    kinds = frame["nav_kind"].to_numpy()
    clean = window & (kinds == "ok") & frame["nav_accepted"].to_numpy()
    accepted = frame["nav_accepted"].to_numpy()
    injected = np.isin(kinds, ["gross", "burst", "fault"]) & init
    long_fault = np.isin(kinds, ["long_fault", "long_burst"]) & init
    return {
        "nav_backlit": bool(nav.model.backlit),
        "nav_first_valid_s": float(frame["t"].to_numpy()[init].min()) if init.any() else float("nan"),
        "nav_restarts": int(nav.restarts),
        "nav_counts": dict(nav.counts),
        "nav_rho_rms_C_steady_m": [rms(f"rho_err_C_{a}", steady) for a in "xyz"],
        "nav_rho_rms_H_steady_m": [rms(f"rho_err_H_{a}", steady) for a in "xyz"],
        "nav_att_rms_steady_deg": rms("att_err_deg", steady),
        "nav_omega_rms_steady_deg_s": float(np.sqrt(sum(rms(f"omega_err_{a}", steady) ** 2 for a in "xyz"))),
        "nav_omega_rms_guided_deg_s": float(np.sqrt(sum(rms(f"omega_err_{a}", window) ** 2 for a in "xyz"))),
        "nav_att_rms_guided_deg": rms("att_err_deg", window),
        "nav_shadow_att_rms_steady_deg": rms("shadow_att_err_deg", steady),
        "nav_shadow_omega_rms_steady_deg_s": float(np.sqrt(sum(rms(f"shadow_omega_err_{a}", steady) ** 2 for a in "xyz"))),
        "nav_shadow_omega_rms_guided_deg_s": float(np.sqrt(sum(rms(f"shadow_omega_err_{a}", window) ** 2 for a in "xyz"))),
        "nav_shadow_nees_pose_mean": mean("shadow_nees_pose", window),
        "nav_v_p997_H_guided_m_s": [pct997(f"v_err_H_{a}", window) for a in "xyz"],
        "nav_v_p997_C_guided_m_s": [pct997(f"v_err_C_{a}", window) for a in "xyz"],
        "nav_v_rms_H_steady_m_s": [rms(f"v_err_H_{a}", steady) for a in "xyz"],
        "nav_nees_pose_mean": mean("nees_pose", window),
        "nav_nees_trans_mean": mean("nees_trans", window),
        "nav_nis_mekf_mean": mean("nis_mekf", clean),  # accepted clean frames: the gate truncates the rest
        "nav_nis_cw_mean": mean("nis_cw", clean & frame["nav_cw_accepted"].to_numpy()),
        "nav_accepted_fraction": float(np.mean(accepted[window & frame["nav_measured"].to_numpy()])) if window.any() else float("nan"),
        "nav_gross_injected": int(injected.sum()),
        "nav_gross_rejected": int((injected & ~accepted).sum()),
        "nav_long_fault_frames": int(long_fault.sum()),
        "nav_long_fault_accepted": int((long_fault & accepted).sum()),
        **perception_summary(sim, frame),
    }


def perception_summary(sim: Simulation, frame: pl.DataFrame) -> dict[str, Any]:
    """GNC-PERF-01 for rendered runs: YOLO + PnP + the filters per frame, rendering excluded (it stands in
    for the camera); and the frame outcomes."""
    if sim.navigator is None or sim.navigator.camera is None:
        return {}
    nav_ms = 1e3 * np.asarray(sim.latency["navigation"])
    total, yolo, pnp = (np.nan_to_num(frame[c].to_numpy(), nan=0.0) for c in ("t_perception_ms", "t_yolo_ms", "t_pnp_ms"))
    perf = yolo + pnp + (nav_ms[: total.size] - total)
    kinds = frame["nav_kind"].to_numpy()
    return {
        "perf01_mean_ms": float(np.mean(perf[1:])), "perf01_p99_ms": float(np.percentile(perf[1:], 99)), "perf01_max_ms": float(np.max(perf[1:])),
        "render_mean_ms": float(np.nanmean(frame["t_render_ms"].to_numpy())),
        "frames_ok": int((kinds == "ok").sum()), "frames_gross": int((kinds == "gross").sum()), "frames_failed": int((kinds == "failed").sum()),
        "frames_back_lit": int(frame["back_lit"].to_numpy().sum()), "frames_eclipse": int(frame["eclipse"].to_numpy().sum()),
    }
