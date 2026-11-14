"""The closed-loop simulation: a thin orchestrator over the gnc modules (design note, section 10).

Rates: the truth integrates at truth_hz; navigation, pointing, attitude control, FDIR, the mode
manager and the allocation run at control_hz; the MPC at guidance_hz. Everything is logged per
control step; the run directory holds the configs, seed, git state, log and summary.
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from gnc import abort, allocation, control, dynamics, fdir, guidance, measurement_model, mode_manager, navigation, pointing, pulses, sensors
from gnc.config import Configs, mean_motion, write_provenance
from gnc.cw import hill_dcm
from gnc.types import GuidanceCommand, Mode, ModeState, NavEstimate, ThrusterCommand, TruthState, Wrench, zero_wrench
from pose.attitude import beta_to_dcm, canonical_beta, dcm_to_beta, random_beta
from pose.dynamics import propagate_attitude

FloatArray = NDArray[np.float64]
STAGES = ("navigation", "guidance", "pointing", "control", "allocation", "abort", "truth")


@dataclass
class Log:
    """Per-control-step records, as columns."""

    rows: list[dict[str, Any]] = field(default_factory=list)

    def add(self, **values: Any) -> None:
        """Append one record."""
        self.rows.append(values)

    def frame(self) -> pl.DataFrame:
        """Return the log as a DataFrame."""
        return pl.DataFrame(self.rows)


def initial_truth(configs: Configs, rng: np.random.Generator, n: float) -> TruthState:
    """Draw the initial truth: chaser near the pointing attitude, target tumbling from the seed."""
    scenario = configs.scenario
    rho0 = np.asarray(scenario["chaser"]["rho0_H_m"], dtype=float)
    v0 = np.asarray(scenario["chaser"]["v0_H_m_s"], dtype=float)
    dispersion = scenario.get("dispersion")
    if dispersion:  # uniform within +/- the bound on each axis, drawn first so the seed order is stable
        rho0 = rho0 + rng.uniform(-1.0, 1.0, 3) * np.asarray(dispersion["position_H_m"], dtype=float)
        v0 = v0 + rng.uniform(-1.0, 1.0, 3) * np.asarray(dispersion["velocity_H_m_s"], dtype=float)
    roll_reference = np.asarray(configs.gnc["pointing"]["roll_reference_H"], dtype=float)
    dcm_ad = pointing.desired_dcm(rho0, hill_dcm(n, 0.0), roll_reference)
    error_angle = np.deg2rad(scenario["chaser"]["initial_pointing_error_deg"])
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    beta_err = np.concatenate(([np.cos(error_angle / 2.0)], np.sin(error_angle / 2.0) * axis))
    beta_an = canonical_beta(dcm_to_beta(beta_to_dcm(beta_err) @ dcm_ad))
    target = scenario["target"]
    inertia_b = np.asarray(target["inertia_kg_m2"], dtype=float)
    omega_bn = tumble_rate(rng, inertia_b, np.deg2rad(target["spin_deg_s"]), target["max_principal_alignment"])
    return TruthState(0.0, rho0, v0, beta_an, np.asarray(scenario["chaser"]["omega0_AN_rad_s"], dtype=float), random_beta(rng), omega_bn)


def tumble_rate(rng: np.random.Generator, inertia: FloatArray, rate: float, max_alignment: float) -> FloatArray:
    """Draw omega away from the principal axes, as blender/sequence.py does."""
    if rate == 0.0:
        return np.zeros(3)
    _, axes = np.linalg.eigh(inertia)
    while True:
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        if np.abs(direction @ axes).max() <= max_alignment:
            return rate * direction


@dataclass
class Simulation:
    """Everything one run holds between steps."""

    configs: Configs
    seed: int
    n: float
    bodies: dynamics.Bodies
    dcm_CA: FloatArray
    allocator: allocation.Allocator
    gains: control.AttitudeGains
    mpc: guidance.MpcProblem
    modes: mode_manager.ModeManager
    accel: sensors.Accelerometer
    burn: abort.AbortBurn
    rng: np.random.Generator
    truth: TruthState
    log: Log = field(default_factory=Log)
    latency: dict[str, list[float]] = field(default_factory=lambda: {stage: [] for stage in STAGES})
    guidance_cmd: GuidanceCommand | None = None
    impulse: dict[str, float] = field(default_factory=lambda: {"total": 0.0, "trans": 0.0})
    navigator: navigation.Navigator | None = None  # None: perfect navigation (7a)
    pulser: pulses.PulseAccumulator | None = None  # None: continuous thrust (7a)
    last_command: ThrusterCommand | None = None  # what the thrusters achieved over the step just finished
    accel_dv_prev: FloatArray = field(default_factory=lambda: np.zeros(3))
    nav_diag: navigation.NavDiagnostics | None = None
    abort_info: dict[str, Any] = field(default_factory=dict)  # velocity errors at the trigger and after the burn


def build(configs: Configs, seed: int | None = None, frames_dir: Path | None = None) -> Simulation:
    """Set up one run from the configs and a seed; rendered runs keep frames in frames_dir if given."""
    seed = int(configs.scenario["seed"] if seed is None else seed)
    rng = np.random.default_rng(seed)
    n = mean_motion(configs.scenario)
    vehicle = configs.vehicle
    inertia_a = np.asarray(vehicle["inertia_kg_m2"], dtype=float)
    bodies = dynamics.Bodies(n, float(vehicle["mass_kg"]), inertia_a, np.asarray(configs.scenario["target"]["inertia_kg_m2"], dtype=float))
    control_cfg = configs.gnc["attitude_control"]
    # Draw order as in 7a (accelerometer, then the initial truth) so the frozen baseline reproduces;
    # the navigator's draws come last.
    accel = sensors.from_config(vehicle["accelerometer"], rng)
    truth = initial_truth(configs, rng, n)
    navigator = None
    if configs.scenario.get("navigation", "truth") == "filter":
        if configs.nav is None or configs.errors is None:
            raise ValueError("navigation: filter needs configs/gnc/nav.yaml and errors.yaml")
        navigator = navigation.from_config(configs, navigation.load_keypoints(), rng, seed, frames_dir)
    sim = Simulation(
        configs=configs,
        seed=seed,
        n=n,
        bodies=bodies,
        dcm_CA=np.asarray(vehicle["dcm_CA"], dtype=float),
        allocator=allocation.from_config(vehicle, configs.gnc["allocation"]),
        gains=control.gains(inertia_a, control_cfg["omega_n_rad_s"], control_cfg["zeta"]),
        mpc=guidance.from_config(configs.gnc, configs.scenario, n),
        modes=mode_manager.from_config(configs.gnc, configs.scenario),
        accel=accel,
        burn=abort.from_config(configs.gnc, n),
        rng=rng,
        truth=truth,
        navigator=navigator,
        pulser=pulses.from_config(vehicle, 1.0 / configs.gnc["rates"]["control_hz"]) if configs.scenario.get("min_on_time", False) else None,
    )
    return sim


def in_quiet_window(sim: Simulation, t: float) -> bool:
    """Return whether the scheduled HOLD quiet window is on (scenarios with quiet_window: true)."""
    if not sim.configs.scenario.get("quiet_window", False) or sim.modes.hold_entered is None or sim.modes.mode != Mode.HOLD:
        return False
    modes = sim.configs.gnc["modes"]
    start = sim.modes.hold_entered + float(modes["quiet_window_after_hold_s"])
    return start <= t < start + float(modes["quiet_window_s"])


def timed(sim: Simulation, stage: str, start: float) -> None:
    """Record the wall time of a stage."""
    sim.latency[stage].append(time.perf_counter() - start)


def control_step(sim: Simulation, dt_control: float, guidance_due: bool) -> tuple[ThrusterCommand, ModeState, NavEstimate]:
    """Run one control step: navigation, modes, guidance, pointing, control, abort, allocation."""
    t0 = time.perf_counter()
    if sim.navigator is None:
        nav = navigation.perfect(sim.truth, sim.dcm_CA)
    else:
        last = sim.last_command.achieved if sim.last_command is not None else zero_wrench(sim.truth.t)
        mean_specific_force = (sim.accel.delta_v - sim.accel_dv_prev) / dt_control
        nav, sim.nav_diag = navigation.step(sim.navigator, sim.truth, last.force_A, last.torque_A, mean_specific_force, sim.burn.active)
    timed(sim, "navigation", t0)
    truth_distance = float(np.linalg.norm(sim.truth.rho_H))
    thrusting = sim.impulse["last_thrust"] > 0.0 if "last_thrust" in sim.impulse else False
    estimated_pointing = pointing.pointing_error_rad(nav.beta_AN, nav.rho_H, hill_dcm(sim.n, nav.t), sim.dcm_CA)
    mode = mode_manager.update(sim.modes, nav, truth_distance, thrusting, estimated_pointing)
    for event in mode.events:
        if event.startswith("abort"):
            abort.start(sim.burn, nav, sim.accel, mode_manager.calibration_available(sim.modes, nav.t))
            guidance.reset(sim.mpc)
            sim.abort_info["v_error_at_trigger_H_m_s"] = (nav.v_H - sim.truth.v_H).tolist()  # GNC-NAV-06 at the trigger
        if event.endswith("-> HOLD") and sim.navigator is not None:
            measurement_model.schedule_long_fault(sim.navigator.model, nav.t)
        # The warm start is kept across the HOLD entry: resetting it there gave a 0.43 m transient.

    t0 = time.perf_counter()
    if mode.mode in (Mode.APPROACH, Mode.HOLD) and guidance_due:
        sim.guidance_cmd = guidance.plan(sim.mpc, nav, mode)
    elif mode.mode not in (Mode.APPROACH, Mode.HOLD):
        sim.guidance_cmd = None
    timed(sim, "guidance", t0)

    t0 = time.perf_counter()
    roll_reference = np.asarray(sim.configs.gnc["pointing"]["roll_reference_H"], dtype=float)
    attitude_cmd = pointing.command(nav, sim.n, dt_control, roll_reference)
    timed(sim, "pointing", t0)

    t0 = time.perf_counter()
    wrench = control.wrench(nav, sim.guidance_cmd, attitude_cmd, sim.gains, sim.n, sim.bodies.chaser_mass)
    timed(sim, "control", t0)

    t0 = time.perf_counter()
    if mode.mode == Mode.ABORT:
        force_A = abort.force(sim.burn, nav, sim.accel, sim.bodies.chaser_mass)
        wrench = Wrench(nav.t, force_A, wrench.torque_A)
    timed(sim, "abort", t0)

    t0 = time.perf_counter()
    command = allocation.allocate(sim.allocator, wrench, dt_control)
    if sim.pulser is not None:
        command = pulses.apply(sim.pulser, sim.allocator, command, quiet=in_quiet_window(sim, nav.t))
    timed(sim, "allocation", t0)
    events = fdir.check(nav, sim.guidance_cmd, command, slack_limit=1e-3)
    record(sim, nav, mode, command, wrench, attitude_cmd, events, dt_control)
    sim.last_command = command
    return command, mode, nav


def record(sim: Simulation, nav: NavEstimate, mode: ModeState, command: ThrusterCommand, wrench: Wrench, attitude_cmd, events: fdir.FdirEvents, dt: float) -> None:
    """Append one log row and update the propellant counters."""
    truth = sim.truth
    sim.impulse["total"] += float(command.thrust_n.sum()) * dt
    sim.impulse["trans"] += float(np.linalg.norm(command.achieved.force_A)) * dt
    sim.impulse["last_thrust"] = float(command.thrust_n.sum())
    dcm_hn = hill_dcm(sim.n, truth.t)
    pointing_err = pointing.pointing_error_rad(truth.beta_AN, truth.rho_H, dcm_hn, sim.dcm_CA)
    g = sim.guidance_cmd
    sim.log.add(
        t=truth.t, mode=mode.mode.value, x=truth.rho_H[0], y=truth.rho_H[1], z=truth.rho_H[2],
        vx=truth.v_H[0], vy=truth.v_H[1], vz=truth.v_H[2], range_m=float(np.linalg.norm(truth.rho_H)),
        pointing_err_deg=float(np.rad2deg(pointing_err)),
        ux=g.u_H[0] if g else 0.0, uy=g.u_H[1] if g else 0.0, uz=g.u_H[2] if g else 0.0,
        ref_y=g.rho_ref_H[1] if g else np.nan, slack=g.slack_max if g else 0.0, solve_ms=1e3 * g.solve_time_s if g else 0.0,
        mpc_status=g.status if g else "",
        force_cmd=float(np.linalg.norm(wrench.force_A)), torque_cmd=float(np.linalg.norm(wrench.torque_A)),
        thrust_total=float(command.thrust_n.sum()), residual=events.allocation_residual,
        dv_total=sim.impulse["total"] / sim.bodies.chaser_mass, dv_trans=sim.impulse["trans"] / sim.bodies.chaser_mass,
        burn_active=sim.burn.active, burn_remaining=float(np.linalg.norm(sim.burn.remaining)) if sim.burn.active else 0.0,
        events="; ".join(mode.events),
        **nav_columns(sim.nav_diag),
        **pose_columns(sim, nav),
    )


def pose_columns(sim: Simulation, nav: NavEstimate) -> dict[str, Any]:
    """Return the true relative pose (beta_BC, r_C) and the estimated beta_BC, for overlays on rendered frames."""
    if sim.navigator is None:
        return {}
    dcm_bc, _ = dynamics.relative_pose(sim.truth, sim.dcm_CA)
    dcm_hc = navigation.dcm_HC(sim.truth, sim.dcm_CA, sim.n)
    r_c = -dcm_hc.T @ sim.truth.rho_H
    beta_true = dcm_to_beta(dcm_bc)
    cols = {f"true_beta_BC_{i}": float(v) for i, v in enumerate(beta_true)}
    cols.update({f"true_r_C_{a}": float(v) for a, v in zip("xyz", r_c)})
    cols.update({f"est_beta_BC_{i}": float(v) for i, v in enumerate(nav.beta_BC)})
    return cols


def nav_columns(diag: navigation.NavDiagnostics | None) -> dict[str, Any]:
    """Return the navigation diagnostics as log columns (NaN with perfect navigation)."""
    if diag is None:
        return {}
    cols: dict[str, Any] = {
        "nav_kind": diag.kind, "nav_measured": diag.measured, "nav_accepted": diag.accepted, "nav_cw_accepted": diag.cw_accepted,
        "nis_mekf": diag.nis_mekf, "nis_cw": diag.nis_cw, "nees_pose": diag.nees_pose, "nees_trans": diag.nees_trans,
        "att_err_deg": np.rad2deg(diag.attitude_error_rad), "nav_initialised": diag.initialised, "nav_restarted": diag.restarted,
        "keypoints": diag.keypoints_in_frame, "nav_started": diag.started,
        "shadow_att_err_deg": np.rad2deg(diag.shadow_attitude_error_rad), "shadow_nees_pose": diag.shadow_nees_pose,
        "raw_nees": diag.raw_nees, "back_lit": diag.back_lit, "eclipse": diag.eclipse, "keypoints_confident": diag.keypoints_confident,
        "t_perception_ms": diag.perception_ms[0], "t_render_ms": diag.perception_ms[1], "t_yolo_ms": diag.perception_ms[2], "t_pnp_ms": diag.perception_ms[3],
    }
    for name, values in (("meas_err", diag.meas_error),):
        for axis, value in zip(("ax", "ay", "az", "x", "y", "z"), values):
            cols[f"{name}_{axis}"] = float(value)
    for name, values in (("omega_err", np.rad2deg(diag.omega_BN_error_rad_s)), ("rho_err_H", diag.rho_error_H), ("rho_err_C", diag.rho_error_C),
                         ("v_err_H", diag.v_error_H), ("v_err_C", diag.v_error_C), ("sig_rho_H", diag.sigma_rho_H), ("sig_v_H", diag.sigma_v_H),
                         ("z_H", diag.z_H), ("u_H", diag.u_H), ("b_H", diag.b_H), ("restart_rho_H", diag.restart_rho_H), ("shadow_omega_err", np.rad2deg(diag.shadow_omega_BN_error_rad_s)), ("view_B", diag.view_B)):
        for axis, value in zip("xyz", values):
            cols[f"{name}_{axis}"] = float(value)
    for name, value in zip(("xx", "yy", "zz", "xy", "xz", "yz"), diag.r_H):
        cols[f"r_H_{name}"] = float(value)
    return cols


def run(configs: Configs, seed: int | None = None, run_dir: Path | None = None) -> dict[str, Any]:
    """Run the scenario to its end and return the summary; write the run directory if given."""
    sim = build(configs, seed, run_dir / "frames" if run_dir is not None else None)
    rates = configs.gnc["rates"]
    dt_truth = 1.0 / rates["truth_hz"]
    dt_control = 1.0 / rates["control_hz"]
    truth_per_control = rates["truth_hz"] // rates["control_hz"]
    control_per_guidance = rates["control_hz"] // rates["guidance_hz"]
    duration = float(configs.scenario["duration_s"])
    hold_duration = float(configs.scenario["hold"]["hold_duration_s"])
    hold_entered: float | None = None
    abort_entered: float | None = None
    steps = int(round(duration / dt_control))
    for k in range(steps):
        burning_before = sim.burn.active
        command, mode, nav = control_step(sim, dt_control, guidance_due=(k % control_per_guidance == 0))
        if burning_before and not sim.burn.active and "post_burn_v_error_H_m_s" not in sim.abort_info:
            sim.abort_info["post_burn_v_error_H_m_s"] = (sim.truth.v_H - sim.burn.v_post_H).tolist()  # GNC-FDIR-02, truth
        if mode.mode == Mode.HOLD and hold_entered is None:
            hold_entered = sim.truth.t
        if mode.mode == Mode.ABORT and abort_entered is None:
            abort_entered = sim.truth.t
        t0 = time.perf_counter()
        sim.accel_dv_prev = sim.accel.delta_v.copy()
        for _ in range(truth_per_control):
            specific_force = command.achieved.force_A / sim.bodies.chaser_mass
            sensors.measure(sim.accel, specific_force, dt_truth, sim.rng)
            sim.truth = dynamics.step(sim.truth, command, sim.bodies, dt_truth)
        timed(sim, "truth", t0)
        if hold_entered is not None and sim.truth.t - hold_entered >= hold_duration:
            break
        if abort_entered is not None and not sim.burn.active and sim.truth.t - abort_entered >= configs.gnc["abort"]["post_burn_log_s"]:
            break
    summary = summarise(sim, hold_entered, abort_entered)
    if run_dir is not None:
        write_provenance(run_dir, configs, sim.seed)
        sim.log.frame().write_parquet(run_dir / "log.parquet")
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    return summary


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
        "dv_abort_m_s": sim.burn.delta_v_spent,
        "burn_start_delay_s": sim.burn.start_delay,
        "burn_duration_s": sim.burn.duration,
        "burn_residual_m_s": float(np.abs(sim.burn.remaining).max()) if sim.burn.started else np.nan,  # per axis, as the termination rule
        "burn_calibrated": sim.burn.calibrated,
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
