"""The closed-loop simulation: a thin orchestrator over the gnc modules (design note, section 10).

Rates: the truth integrates at truth_hz; navigation, pointing, attitude control, FDIR, the mode
manager and the allocation run at control_hz; the MPC at guidance_hz. Everything is logged per
control step; the run directory holds the configs, seed, git state, log and summary.
"""

import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from gnc import abort, allocation, control, dynamics, fdir, guidance, keepout_monitor, measurement_model, mode_manager, navigation, pointing, pulses, sensors
from gnc import fdir_nav
from gnc import summary as run_summary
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
    mass_kg: float  # the vehicle as configured: what onboard logic knows; `bodies` is the truth's
    inertia_A: FloatArray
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
    omega_prev: FloatArray | None = None  # the estimate's body rate at the start of the step just finished
    nav_diag: navigation.NavDiagnostics | None = None
    abort_info: dict[str, Any] = field(default_factory=dict)  # velocity errors at the trigger and after the burn
    thruster_fault: dict[str, Any] | None = None  # 7d: the scenario's injected fault {index, kind, start_s}
    thruster_monitor: fdir.ThrusterMonitor | None = None  # 7d: FDIR thruster isolation (scenario fdir_thrusters: true)
    estimate_fault: dict[str, Any] | None = None  # KOM-05 test: forced estimate error {offset_m, duration_s, start_range_m, start_s}; None: off
    keepout: keepout_monitor.KeepOutMonitor | None = None  # GNC-FDIR-10: independent rangefinder monitor (gnc.fdir.keepout_monitor); None: off
    long_monitor: fdir.ThrusterMonitor | None = None  # GNC-FDIR-07: the same over a long window (gnc.fdir.thrusters.long_window_steps)
    b_true: FloatArray | None = None  # 7d: the thrusters' true configuration matrix (misalignment dispersion); None: nominal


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
        mass_kg=float(vehicle["mass_kg"]),
        inertia_A=inertia_a,
        gains=control.gains(inertia_a, control_cfg["omega_n_rad_s"], control_cfg["zeta"]),
        mpc=guidance.from_config(configs.gnc, configs.scenario, n),
        modes=mode_manager.from_config(configs.gnc, {**configs.scenario, "abort_trigger": drawn_abort(configs.scenario.get("abort_trigger"), seed)},
                                       rejection_abort=not (navigator is not None and navigator.guarded_restart)),
        accel=accel,
        burn=abort.from_config(configs.gnc, n),
        rng=rng,
        truth=truth,
        navigator=navigator,
        pulser=pulses.from_config(vehicle, 1.0 / configs.gnc["rates"]["control_hz"]) if configs.scenario.get("min_on_time", False) else None,
    )
    sim.thruster_fault = drawn_fault(configs.scenario.get("thruster_fault"), seed, sim.allocator.count)
    dispersion = configs.scenario.get("dispersion") or {}
    misalignment = dispersion.get("thruster_misalignment_deg")
    if misalignment:
        sim.b_true = misaligned_matrix(vehicle, float(misalignment), np.random.default_rng([seed, 13]))
    add_model_errors(sim, dispersion, seed)
    fault = configs.scenario.get("estimate_fault")
    sim.estimate_fault = None if fault is None else {"offset_m": float(fault["offset_m"]), "duration_s": float(fault["duration_s"]),
                                                    "start_range_m": fault.get("start_range_m"), "start_s": None}
    sim.keepout = keepout_monitor.from_config(configs.gnc["fdir"].get("keepout_monitor"), seed)
    if configs.scenario.get("fdir_thrusters", False):
        settings = configs.gnc["fdir"]["thrusters"]
        sigma = np.r_[np.full(3, float(settings["sigma_force_n"])), np.full(3, float(settings["sigma_torque_nm"]))]
        misalignment_var = None
        if settings.get("misalignment_sigma_deg"):  # note 19: the alignment budget widens the no-fault scatter
            thrusters = vehicle["thrusters"]["list"]
            jacobians = fdir.misalignment_jacobians(np.array([t["position_A_m"] for t in thrusters], dtype=float),
                                                    np.array([t["direction_A"] for t in thrusters], dtype=float))
            misalignment_var = fdir.misalignment_variance(jacobians, np.deg2rad(float(settings["misalignment_sigma_deg"])))
        sim.thruster_monitor = fdir.ThrusterMonitor(sim.allocator.b_matrix, sim.allocator.f_max, sigma, int(settings["window_steps"]),
                                                    float(settings["detect_sigmas"]), misalignment_var=misalignment_var)
        sim.thruster_monitor.ambiguity_margin = float(settings.get("ambiguity_margin", 0.0))  # docs/gnc_ambiguity_guard_design.md
        if settings.get("long_window_steps"):  # docs/gnc_long_window_design.md
            long_sigma = np.r_[np.full(3, float(settings["long_sigma_force_n"])), np.full(3, float(settings["long_sigma_torque_nm"]))]
            sim.long_monitor = fdir.ThrusterMonitor(sim.allocator.b_matrix, sim.allocator.f_max, long_sigma, int(settings["long_window_steps"]),
                                                    float(settings["long_detect_sigmas"]), misalignment_var=misalignment_var)
            sim.long_monitor.ambiguity_margin = sim.thruster_monitor.ambiguity_margin
    return sim


def drawn_abort(spec: Any, seed: int) -> Any:
    """Return the run's scripted abort: as given, or for `{mode: random, approach_range_m: [lo, hi],
    hold_after_s: [lo, hi], hold_share: p}` a trigger in HOLD (probability p) or in APPROACH, drawn per
    seed from its own stream (7d abort sweep)."""
    if not isinstance(spec, dict) or spec.get("mode") != "random":
        return spec
    rng = np.random.default_rng([seed, 15])
    if rng.random() < float(spec["hold_share"]):
        return {"mode": "HOLD", "after_s": float(rng.uniform(*spec["hold_after_s"]))}
    return {"mode": "APPROACH", "range_m": float(rng.uniform(*spec["approach_range_m"]))}


def drawn_fault(spec: dict[str, Any] | None, seed: int, count: int) -> dict[str, Any] | None:
    """Return the run's thruster fault: as given, or with `index: random` and `start_s: [lo, hi]` drawn per
    seed from its own stream (7d fault set)."""
    if spec is None:
        return None
    rng = np.random.default_rng([seed, 14])
    out = dict(spec)
    if out.get("index") == "random":
        out["index"] = int(rng.integers(count))
    if isinstance(out.get("start_s"), list):
        out["start_s"] = float(rng.uniform(*out["start_s"]))
    return out


def misaligned_matrix(vehicle: dict[str, Any], sigma_deg: float, rng: np.random.Generator) -> FloatArray:
    """Return B with each thruster's direction turned by a random small rotation (sigma_deg per axis, 7d)."""
    from pose.pnp_ransac import rotation_matrix  # noqa: PLC0415  (exact rotation: thrust magnitudes unchanged)

    thrusters = vehicle["thrusters"]["list"]
    positions = np.array([t["position_A_m"] for t in thrusters], dtype=float)
    directions = np.array([rotation_matrix(np.deg2rad(sigma_deg) * rng.standard_normal(3)) @ np.asarray(t["direction_A"], dtype=float) for t in thrusters])
    return allocation.configuration_matrix(positions, directions)


def add_model_errors(sim: Simulation, dispersion: dict[str, Any], seed: int) -> None:
    """Put the robustness study's errors into the truth only (docs/gnc_robustness_study.md), each drawn per
    run, uniform within +/- the bound, from its own stream: `com_offset_m` (the centre of mass, per axis),
    `thrust_scale_error` (each thruster's thrust, as a fraction) and `mass_error` (the mass, as a fraction)."""
    com, scale, mass = (dispersion.get(key) for key in ("com_offset_m", "thrust_scale_error", "mass_error"))
    if com or scale:
        b = (sim.allocator.b_matrix if sim.b_true is None else sim.b_true).copy()
        if com:  # the torque about the true centre of mass: (r - c) x f
            offset = np.random.default_rng([seed, 16]).uniform(-float(com), float(com), 3)
            b[3:] -= np.cross(offset, b[:3].T).T
        if scale:
            b *= 1.0 + np.random.default_rng([seed, 17]).uniform(-float(scale), float(scale), b.shape[1])
        sim.b_true = b
    if mass:
        factor = 1.0 + np.random.default_rng([seed, 18]).uniform(-float(mass), float(mass))
        sim.bodies = replace(sim.bodies, chaser_mass=sim.bodies.chaser_mass * factor)


def delivered(sim: Simulation, command: ThrusterCommand, dt: float) -> ThrusterCommand:
    """Return what the thrusters really deliver: the command through the true configuration matrix, with
    the scenario's thruster fault if it has started (7d)."""
    fault = sim.thruster_fault
    if fault is None or sim.truth.t < float(fault["start_s"]):
        if sim.b_true is None:
            return command
        achieved = sim.b_true @ command.thrust_n
        return ThrusterCommand(command.t, command.thrust_n, command.on_time_s, Wrench(command.t, achieved[:3], achieved[3:]), command.residual)
    thrust = command.thrust_n.copy()
    valve_closed = sim.thruster_monitor is not None and sim.thruster_monitor.fault is not None and sim.thruster_monitor.fault.index == int(fault["index"])
    thrust[int(fault["index"])] = sim.allocator.f_max if fault["kind"] == "stuck_on" and not valve_closed else 0.0
    achieved = (sim.b_true if sim.b_true is not None else sim.allocator.b_matrix) @ thrust
    return ThrusterCommand(command.t, thrust, thrust / sim.allocator.f_max * dt, Wrench(command.t, achieved[:3], achieved[3:]), command.residual)


def force_estimate_error(sim: Simulation, nav: NavEstimate) -> NavEstimate:
    """Move the estimated position `offset_m` along its line of sight, away from the target, for `duration_s` from
    the first step in HOLD or, with `start_range_m`, from the first step in APPROACH or HOLD with the true range below
    it (the keep-out monitor's held-out test). Truth and filter are not touched."""
    fault = sim.estimate_fault
    if fault is None:
        return nav
    if fault["start_s"] is None:
        below = fault["start_range_m"]
        if below is None:
            due = sim.modes.mode == Mode.HOLD
        else:
            due = sim.modes.mode in (Mode.APPROACH, Mode.HOLD) and float(np.linalg.norm(sim.truth.rho_H)) < below
        if not due:
            return nav
        fault["start_s"] = nav.t
    if nav.t - fault["start_s"] >= fault["duration_s"]:
        return nav
    r = float(np.linalg.norm(nav.rho_H))
    return replace(nav, rho_H=nav.rho_H * (1.0 + fault["offset_m"] / r))


def keepout_geometry(sim: Simulation) -> tuple[float, float]:
    """Return the true surface depth toward the chaser and the target's angle off the camera axis, for the sensor model."""
    truth, dcm_hn = sim.truth, hill_dcm(sim.n, sim.truth.t)
    points = sim.keepout.points_B
    depth = 0.0 if points is None else keepout_monitor.surface_depth_m(points, beta_to_dcm(truth.beta_BN) @ (dcm_hn.T @ truth.rho_H))
    return depth, pointing.pointing_error_rad(truth.beta_AN, truth.rho_H, dcm_hn, sim.dcm_CA)


def monitor_keepout(sim: Simulation) -> None:
    """Feed the independent rangefinder monitor from the true range; once it fires, abort at the next mode update.
    It reads no navigation state (GNC-FDIR-11) and does not replace an abort reason already set."""
    monitor = sim.keepout
    if monitor is None or sim.modes.mode not in (Mode.APPROACH, Mode.HOLD):
        return
    if keepout_monitor.step(monitor, sim.truth.t, float(np.linalg.norm(sim.truth.rho_H)), *keepout_geometry(sim)) and not sim.modes.fdir_abort:
        sim.modes.fdir_abort = "keep-out monitor"
        sim.abort_info["keepout_monitor_s"] = monitor.fired_t


def monitor_thrusters(sim: Simulation, omega_now: FloatArray, dt: float) -> None:
    """Run the 7d thruster monitor on the step just finished, from the accelerometer and the gyro's rate at its
    two ends; on isolation close the thruster's valve and reconfigure. The long-window monitor, where
    configured, is fed outside ABORT; the first isolation by either one wins (GNC-FDIR-07)."""
    command = sim.last_command
    if sim.thruster_monitor is None or command is None or sim.thruster_monitor.fault is not None:
        return
    specific_force = (sim.accel.delta_v - sim.accel_dv_prev) / dt
    measured = fdir.measured_wrench(sim.mass_kg, sim.inertia_A, specific_force, sim.omega_prev, omega_now, dt)
    commanded = np.r_[command.achieved.force_A, command.achieved.torque_A]
    fault = fdir.monitor_step(sim.thruster_monitor, sim.truth.t, measured, commanded, command.thrust_n)
    long = sim.long_monitor
    if fault is None and long is not None and sim.modes.mode != Mode.ABORT:  # not during a burn: its attitude was chosen at its start
        fault = fdir.monitor_step(long, sim.truth.t, measured, commanded, command.thrust_n)
        if fault is not None:  # the short monitor holds the run's one isolation: the valve and the summary read it
            sim.thruster_monitor.fault, sim.thruster_monitor.detected_t, sim.thruster_monitor.isolated_t = fault, long.detected_t, long.isolated_t
            sim.abort_info["thruster_fault_long_window"] = True
    refused = sim.thruster_monitor.ambiguous + (0 if long is None else long.ambiguous)
    if refused:
        sim.abort_info["thruster_ambiguous_windows"] = refused
    if fault is None:
        return
    # Recovery (7d note 4.5, revision 3): the thruster's latch valve is closed, so a stuck-on thruster stops
    # too, and the allocator works with the other eleven; no abort is needed for a single thruster fault.
    sim.allocator = allocation.with_fault(sim.allocator, fault.index, 0.0)
    if sim.configs.gnc["fdir"]["thrusters"].get("abort_on_isolation", False) and fdir.aborts_on_isolation(fault, sim.modes.mode.name):
        sim.modes.fdir_abort = f"thruster {fault.kind}"  # revision 6 (note 19)
    sim.abort_info.update(thruster_fault_detected_s=sim.thruster_monitor.detected_t, thruster_fault_isolated_s=sim.thruster_monitor.isolated_t,
                          thruster_fault_index=fault.index, thruster_fault_kind=fault.kind)


def reorient_for_fault(sim: Simulation, estimate: NavEstimate) -> None:
    """With a thruster valved off, fly the abort burn in an attitude whose thrusters can give it (7d note 20)."""
    cfg = sim.configs.gnc["abort"]
    if not cfg.get("reorient_on_fault", False) or not isinstance(sim.allocator, allocation.FaultyAllocator):
        return
    roll_reference = np.asarray(sim.configs.gnc["pointing"]["roll_reference_H"], dtype=float)
    abort.reorient(sim.burn, estimate, allocation.healthy_matrix(sim.allocator), roll_reference,
                   float(cfg["reorient_settle_deg"]), float(cfg["reorient_timeout_s"]))
    names = {(False, 1.0): "pointing", (False, -1.0): "rolled", (True, 1.0): "away", (True, -1.0): "away rolled"}
    sim.abort_info.update(abort_attitude=names[(sim.burn.away, sim.burn.roll_sign)])


def burn_estimate(sim: Simulation, nav: NavEstimate, mode: ModeState) -> NavEstimate:
    """Return the estimate the abort burn starts from: after an NIS divergence, the CW EKF from before the
    NIS window coasted to now (7d note 4.4; 7a 9.1 known limit 1), otherwise the current estimate."""
    window = sim.navigator.nis_window if sim.navigator is not None else None
    if mode.abort_reason != "NIS divergence" or window is None or not window.snapshots:
        return nav
    n = sim.navigator
    state = fdir_nav.pre_window_estimate(window, n.n, n.dt, n.q_v_cw, n.tau_cw, n.fraction_cw, n.replay["r_H"])  # this step's R_H
    return replace(nav, rho_H=state.rho.copy(), v_H=state.v.copy())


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
    nav = force_estimate_error(sim, nav)
    timed(sim, "navigation", t0)
    monitor_thrusters(sim, nav.omega_AN, dt_control)  # before the mode manager: an isolation aborts on this step
    monitor_keepout(sim)  # likewise
    sim.omega_prev = nav.omega_AN.copy()
    thrusting = sim.impulse["last_thrust"] > 0.0 if "last_thrust" in sim.impulse else False
    estimated_pointing = pointing.pointing_error_rad(nav.beta_AN, nav.rho_H, hill_dcm(sim.n, nav.t), sim.dcm_CA)
    mode = mode_manager.update(sim.modes, nav, thrusting, estimated_pointing)
    for event in mode.events:
        if event.startswith("abort"):
            start_estimate = burn_estimate(sim, nav, mode)
            abort.start(sim.burn, start_estimate, sim.accel, mode_manager.calibration_available(sim.modes, nav.t))
            reorient_for_fault(sim, start_estimate)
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
    away, roll_sign = (sim.burn.away, sim.burn.roll_sign) if mode.mode == Mode.ABORT else (False, 1.0)
    attitude_cmd = pointing.command(nav, sim.n, dt_control, roll_sign * roll_reference, away)
    timed(sim, "pointing", t0)

    t0 = time.perf_counter()
    wrench = control.wrench(nav, sim.guidance_cmd, attitude_cmd, sim.gains, sim.n, sim.mass_kg)
    timed(sim, "control", t0)

    t0 = time.perf_counter()
    if mode.mode == Mode.ABORT:
        abort.update_alignment(sim.burn, nav, attitude_cmd.beta_AdN)
        force_A = abort.force(sim.burn, nav, sim.accel, sim.mass_kg)
        wrench = Wrench(nav.t, force_A, wrench.torque_A)
    timed(sim, "abort", t0)

    t0 = time.perf_counter()
    command = allocation.allocate(sim.allocator, wrench, dt_control)
    if sim.pulser is not None:
        command = pulses.apply(sim.pulser, sim.allocator, command, quiet=in_quiet_window(sim, nav.t))
    timed(sim, "allocation", t0)
    if mode.mode == Mode.ABORT:  # 7e: a burn the thrusters can no longer give ends, stalled
        abort.record_delivery(sim.burn, nav.t, wrench.force_A, command.achieved.force_A, dt_control)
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
    if diag.mekf_in is not None:  # 7d FDIR runs only (every row), so 7a-7c logs keep their columns
        cols.update({f"mekf_in_{i}": float(v) for i, v in enumerate(diag.mekf_in)})
        cols.update(nav_flag=diag.flag_active, nav_degraded=diag.degraded)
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
        actual = delivered(sim, command, dt_control)
        for _ in range(truth_per_control):
            specific_force = actual.achieved.force_A / sim.bodies.chaser_mass
            sensors.measure(sim.accel, specific_force, dt_truth, sim.rng)
            sim.truth = dynamics.step(sim.truth, actual, sim.bodies, dt_truth)
        timed(sim, "truth", t0)
        if hold_entered is not None and abort_entered is None and sim.truth.t - hold_entered >= hold_duration:
            break  # 7e note 15: an abort in HOLD runs to its own end (burn + post_burn_log_s), not to the HOLD timer
        if abort_entered is not None and not sim.burn.active and sim.truth.t - abort_entered >= configs.gnc["abort"]["post_burn_log_s"]:
            break
    summary = run_summary.summarise(sim, hold_entered, abort_entered)
    if run_dir is not None:
        write_provenance(run_dir, configs, sim.seed)
        sim.log.frame().write_parquet(run_dir / "log.parquet")
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    return summary
