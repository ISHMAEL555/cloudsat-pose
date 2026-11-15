"""Navigation: the MEKF for the target's pose and spin and the CW EKF for the relative motion.

7a's perfect navigation stays available as `perfect` (scenario `navigation: truth`). With
`navigation: filter` the synthetic PnP generator produces a frame per control step, the Phase 5
guard starts the filters from three agreeing frames, the MEKF's 6-dof gate decides "accepted",
and the CW EKF takes the accepted position in H (docs/gnc_7b_design.md, section 2).

Frame conversions: r_C = [CA][AN][NH](-rho_H), so rho_H = -[HN][NA][AC] r_C. The known
acceleration of r_C handed to the MEKF (section 2.4, rev 2 and the implementation note) is
    a_C = -[CA] F_A / m - omega_dot_C x r_C - 2 omega_C x v_C - omega_C x (omega_C x r_C)
with omega_C the camera's inertial rate and omega_dot_C from the achieved torque: without the
rotating-frame terms the attitude acquisition manoeuvre slides the target across the image at up
to 0.3 m/s and the constant-velocity model would reject every frame.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from filter import guard, mekf, mekf_gm
from gnc import attitude_knowledge, cw_ekf, fdir_nav, lighting, measurement_model, view_field
from gnc.config import ROOT, load_yaml
from gnc.cw import hill_dcm
from gnc.dynamics import euler_omega_dot_torque, relative_pose
from gnc.types import NavEstimate, TruthState
from pose.attitude import beta_to_dcm, dcm_to_beta

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class NavDiagnostics:
    """What the sim logs about one navigation step; errors are estimate minus truth."""

    kind: str  # the generator's frame kind
    measured: bool
    accepted: bool  # the MEKF's gate
    cw_accepted: bool
    nis_mekf: float
    nis_cw: float
    nees_pose: float  # 6 dof: dalpha, domega, against the MEKF's covariance
    nees_trans: float  # 6 dof: drho_H, dv_H, against the CW EKF's covariance
    attitude_error_rad: float
    omega_BN_error_rad_s: FloatArray
    rho_error_H: FloatArray
    rho_error_C: FloatArray
    v_error_H: FloatArray
    v_error_C: FloatArray
    sigma_rho_H: FloatArray
    sigma_v_H: FloatArray
    initialised: bool
    restarted: bool
    keypoints_in_frame: int
    started: bool = False  # the filters were (re)initialised on this step
    z_H: FloatArray = field(default_factory=lambda: np.full(3, np.nan))  # the position offered to the CW EKF
    r_H: FloatArray = field(default_factory=lambda: np.full(6, np.nan))  # its R_H: xx, yy, zz, xy, xz, yz
    u_H: FloatArray = field(default_factory=lambda: np.full(3, np.nan))  # the known acceleration used
    b_H: FloatArray = field(default_factory=lambda: np.full(3, np.nan))  # the range-bias column
    shadow_attitude_error_rad: float = float("nan")  # the shadow MEKF: the other propagation model on the same frames
    shadow_omega_BN_error_rad_s: FloatArray = field(default_factory=lambda: np.full(3, np.nan))
    shadow_nees_pose: float = float("nan")
    meas_error: FloatArray = field(default_factory=lambda: np.full(6, np.nan))  # raw PnP error (dalpha, dr_C), measurement - truth
    raw_nees: float = float("nan")  # the raw PnP error against the R handed to the filters
    view_B: FloatArray = field(default_factory=lambda: np.full(3, np.nan))  # unit viewing direction in B (from target to camera)
    back_lit: bool = False
    eclipse: bool = False
    keypoints_confident: int = -1  # rendered frames: keypoints with confidence > 0.5 (-1 for synthetic)
    perception_ms: tuple[float, float, float, float] = (float("nan"),) * 4  # rendered: total, render, YOLO, PnP
    restart_rho_H: FloatArray = field(default_factory=lambda: np.full(3, np.nan))  # where a CW lock-out restart put rho (7c 12.2)


@dataclass
class Navigator:
    """Both filters, the guard and the measurement generator of one run."""

    model: measurement_model.MeasurementModel
    dcm_CA: FloatArray
    n: float
    dt: float
    mass: float
    inertia_A: FloatArray
    q_omega: float
    q_v_mekf: float
    tau_mekf: float
    fraction_mekf: float
    gate_mekf: float
    sigma_omega0: float
    sigma_v0_mekf: float
    thruster_input: bool
    q_v_cw: float
    tau_cw: float
    fraction_cw: float
    gate_cw: float
    sigma_v0_cw: float
    sigma_bias: float
    use_accelerometer: bool
    startup: guard.StartupCheck
    rejections: guard.RejectionCounter
    planned_rho_H: FloatArray
    planned_v_H: FloatArray
    mekf_state: mekf_gm.GmState | None = None
    euler_inertia: FloatArray | None = None  # the Euler model's inertia (scenario inertia with the assumed CAD error)
    euler_q_omega: float = 0.0
    operational_euler: bool = False  # 7b review D1: the Euler-propagation MEKF is the operational filter
    shadow_enabled: bool = False  # run the other propagation model beside it, for comparison
    shadow_state: mekf_gm.GmState | None = None
    omega_cn_prev: FloatArray | None = None
    cw_rejections_in_a_row: int = 0
    camera: Any = None  # gnc.perception.RenderedCamera in rendered runs (7c), None for the synthetic model
    view_model: Any = None  # gnc.view_field.FieldModel when errors.yaml says model: view_field (7d)
    knowledge: Any = None  # gnc.attitude_knowledge.AttitudeKnowledge (nav.yaml attitude_knowledge.enabled, 7d); None: truth
    flip_factor: float = 0.0  # 7d note 4.3: > 0 tries the prediction-seeded PnP on rejected rendered frames
    nis_window: fdir_nav.NisWindow | None = None  # 7d note 4.4 (nav.yaml fdir.nis_bound set); None: no NIS trigger
    torque_observer_s: float | None = None  # 7d: time constant of the torque-disturbance observer; None: commanded torque (7b, 7c)
    torque_disturbance: FloatArray = field(default_factory=lambda: np.zeros(3))
    omega_an_prev: FloatArray | None = None
    sun: lighting.SunGeometry | None = None
    cw_restart_after: int = 20
    cw_state: cw_ekf.CwState | None = None
    last_r: FloatArray | None = None
    last_raw_rho_H: FloatArray | None = None
    last_raw_beta_BC: FloatArray | None = None
    restarts: int = 0
    fdir: fdir_nav.Settings | None = None  # 7d disagreement flag (nav.yaml fdir.enabled); None keeps the 7c lock-out guard
    disagreement: fdir_nav.Disagreement = field(default_factory=fdir_nav.Disagreement)
    counts: dict[str, int] = field(default_factory=dict)
    replay: dict[str, Any] = field(default_factory=dict)  # this step's CW EKF inputs, for the log


def frozen_constants(nav: dict[str, Any]) -> dict[str, Any]:
    """Return the MEKF and guard constants from configs/final.yaml with the nav.yaml overrides applied."""
    final = load_yaml(ROOT / nav["mekf"]["constants_from"])
    constants = {**final["filter"], **{f"guard_{k}": v for k, v in final["guard"].items()}}
    constants.update(nav["mekf"].get("overrides") or {})
    return constants


def from_config(configs: Any, points_b: FloatArray, rng: np.random.Generator, run_seed: int | None = None, frames_dir: Path | None = None) -> Navigator:
    """Build the navigator from the configs (vehicle, gnc, scenario, errors, nav, perception) and the run's rng.

    With `measurements: rendered` in the scenario (7c) the frames come from gnc.perception; the
    synthetic model is still built, so that a rendered run and its paired synthetic run draw the same
    random numbers from the run's generator. The Sun and the camera's lighting use their own streams.
    """
    nav, scenario, vehicle = configs.nav, configs.scenario, configs.vehicle
    dt = 1.0 / configs.gnc["rates"]["control_hz"]
    constants = frozen_constants(nav)
    cw = nav["cw_ekf"]
    model = measurement_model.from_config(configs.errors, points_b, rng, dt, float(scenario["duration_s"]))
    orbit = scenario["orbit"]
    camera, sun = None, None
    if scenario.get("measurements", "synthetic") == "rendered":
        from gnc import perception  # noqa: PLC0415  (Blender and YOLO only when rendering)

        seed = int(scenario["seed"] if run_seed is None else run_seed)
        n_orbit = float(np.sqrt(orbit["mu_m3_s2"] / orbit["semi_major_axis_m"] ** 3))
        sun = lighting.from_config(scenario["sun"], float(orbit["semi_major_axis_m"]), n_orbit, float(scenario["duration_s"]), np.random.default_rng([seed, 8]))
        camera = perception.from_config(configs.perception, configs.errors, points_b, seed, frames_dir)
    navigator = Navigator(
        model=model,
        dcm_CA=np.asarray(vehicle["dcm_CA"], dtype=float),
        n=float(np.sqrt(orbit["mu_m3_s2"] / orbit["semi_major_axis_m"] ** 3)),
        dt=dt,
        mass=float(vehicle["mass_kg"]),
        inertia_A=np.asarray(vehicle["inertia_kg_m2"], dtype=float),
        q_omega=float(constants["q_omega_rad2_s3"]),
        q_v_mekf=float(constants["q_v_m2_s3"]),
        tau_mekf=float(constants["tau_s"]),
        fraction_mekf=float(constants["correlated_fraction_of_r"]),
        gate_mekf=float(constants["gate_nis_6_dof"]),
        sigma_omega0=float(np.deg2rad(constants["initial_sigma_omega_deg_s"])),
        sigma_v0_mekf=float(constants["initial_sigma_v_m_s"]),
        thruster_input=bool(nav["mekf"]["thruster_input"]),
        q_v_cw=float(cw["q_v_m2_s3"]),
        tau_cw=float(cw["tau_s"]),
        fraction_cw=float(cw["correlated_fraction"]),
        gate_cw=float(cw["gate_nis_3_dof"]),
        sigma_v0_cw=float(cw["initial_sigma_v_m_s"]),
        sigma_bias=float(cw["consider_range_bias_sigma"]),
        use_accelerometer=bool(cw["use_accelerometer_in_burn"]),
        startup=guard.StartupCheck(guard.GuardSettings(float(constants["guard_attitude_deg"]), float(constants["guard_position_m"]), int(constants["guard_restart_after_rejections"]))),
        rejections=guard.RejectionCounter(int(constants["guard_restart_after_rejections"])),
        cw_restart_after=int(cw["restart_after_rejections"]),
        planned_rho_H=np.asarray(scenario["chaser"]["rho0_H_m"], dtype=float),
        planned_v_H=np.asarray(scenario["chaser"]["v0_H_m_s"], dtype=float),
        **mekf_variants(nav, scenario, run_seed),
    )
    navigator.camera, navigator.sun = camera, sun
    if configs.errors.get("model", "synthetic") == "view_field" and camera is None:
        navigator.view_model = view_field.from_config(configs.errors["view_field"], int(scenario["seed"] if run_seed is None else run_seed), dt)
    if nav["mekf"].get("torque_observer_s") is not None:
        navigator.torque_observer_s = float(nav["mekf"]["torque_observer_s"])
    knowledge_cfg = nav.get("attitude_knowledge") or {}
    if knowledge_cfg.get("enabled", False):
        navigator.knowledge = attitude_knowledge.from_config(knowledge_cfg, int(scenario["seed"] if run_seed is None else run_seed), dt)
    fdir_cfg = nav.get("fdir") or {}
    if fdir_cfg.get("enabled", False):
        navigator.fdir = fdir_nav.Settings(int(fdir_cfg["clear_after_frames"]), int(fdir_cfg["restart_after_frames"]), float(fdir_cfg["coasting_gate_nis_3_dof"]))
        navigator.flip_factor = float(fdir_cfg.get("flip_reprojection_factor", 0.0))
        if fdir_cfg.get("nis_bound") is not None:
            navigator.nis_window = fdir_nav.NisWindow(int(fdir_cfg["nis_window_frames"]), float(fdir_cfg["nis_bound"]))
    return navigator


def mekf_variants(nav: dict[str, Any], scenario: dict[str, Any], run_seed: int | None = None) -> dict[str, Any]:
    """Return which propagation model is operational, whether the other runs as a shadow, and the Euler
    model's inertia (the scenario's with the assumed CAD error) and q_omega.

    7d Monte Carlo: with `dispersion.inertia_scale_error: e` in the scenario, the CAD error is drawn per
    run, uniform in [1 - e, 1 + e] per principal axis, from the run's own stream, instead of the fixed
    nav.yaml `inertia_scale`."""
    mekf_cfg = nav["mekf"]
    propagation = mekf_cfg.get("propagation", "constant_omega")
    if propagation not in ("constant_omega", "euler"):
        raise ValueError(f"nav.yaml mekf.propagation must be constant_omega or euler, not {propagation}")
    shadow = bool(mekf_cfg.get("shadow", False))
    if propagation == "constant_omega" and not shadow:
        return {}
    euler = mekf_cfg["euler"]
    inertia = np.asarray(scenario["target"]["inertia_kg_m2"], dtype=float)
    spread = (scenario.get("dispersion") or {}).get("inertia_scale_error")
    if spread:
        seed = int(scenario["seed"] if run_seed is None else run_seed)
        diagonal = np.random.default_rng([seed, 12]).uniform(1.0 - float(spread), 1.0 + float(spread), 3)
    else:
        diagonal = np.asarray(euler["inertia_scale"], dtype=float)
    scale = np.sqrt(diagonal)
    return {
        "euler_inertia": inertia * np.outer(scale, scale),
        "euler_q_omega": float(euler["q_omega_rad2_s3"]),
        "operational_euler": propagation == "euler",
        "shadow_enabled": shadow,
    }


def variant(nav: Navigator, use_euler: bool, truth: TruthState) -> tuple[float, tuple[FloatArray, FloatArray, FloatArray] | None]:
    """Return (q_omega, euler argument of mekf_gm.filter_step) for one propagation model."""
    if not use_euler:
        return nav.q_omega, None
    omega_cn = nav.dcm_CA @ truth.omega_AN
    start = nav.omega_cn_prev if nav.omega_cn_prev is not None else omega_cn
    return nav.euler_q_omega, (nav.euler_inertia, start, omega_cn)


def perfect(truth: TruthState, dcm_CA: FloatArray) -> NavEstimate:
    """Return the perfect estimate of the truth (7a), with the relative pose derived from it."""
    dcm_bc, omega_bc = relative_pose(truth, dcm_CA)
    return NavEstimate(truth.t, truth.rho_H.copy(), truth.v_H.copy(), truth.beta_AN.copy(), truth.omega_AN.copy(), dcm_to_beta(dcm_bc), omega_bc, None, True, float("nan"))


def update(truth: TruthState, dcm_CA: FloatArray) -> NavEstimate:
    """7a entry point, kept for the frozen baseline: the perfect estimate."""
    return perfect(truth, dcm_CA)


def dcm_HC(truth: TruthState, dcm_CA: FloatArray, n: float) -> FloatArray:
    """Return [HC] = [HN][NA][AC] from the chaser's known attitude and the time."""
    return hill_dcm(n, truth.t) @ beta_to_dcm(truth.beta_AN).T @ dcm_CA.T


def camera_frame_acceleration(nav: Navigator, truth: TruthState, force_A: FloatArray, torque_A: FloatArray) -> FloatArray:
    """Return the known acceleration of r_C for the MEKF's propagation (module docstring)."""
    if not nav.thruster_input or nav.mekf_state is None:
        return np.zeros(3)
    torque_A = attitude_knowledge.observed_torque(nav, truth, torque_A)
    omega_c = nav.dcm_CA @ truth.omega_AN
    omega_dot_c = nav.dcm_CA @ euler_omega_dot_torque(truth.omega_AN, nav.inertia_A, torque_A)
    r_c, v_c = nav.mekf_state.r, nav.mekf_state.v
    return -nav.dcm_CA @ force_A / nav.mass - np.cross(omega_dot_c, r_c) - 2.0 * np.cross(omega_c, v_c) - np.cross(omega_c, np.cross(omega_c, r_c))


def count(nav: Navigator, key: str) -> None:
    """Increment a bookkeeping counter."""
    nav.counts[key] = nav.counts.get(key, 0) + 1


def start_filters(nav: Navigator, meas: measurement_model.PnpMeasurement, dcm_hc: FloatArray, v_h: FloatArray) -> None:
    """Initialise both filters from an accepted start-up frame."""
    nav.mekf_state = mekf_gm.initialise(meas.beta_BC, meas.r_C, meas.covariance, nav.fraction_mekf, nav.sigma_omega0, nav.sigma_v0_mekf)
    if nav.shadow_enabled:
        nav.shadow_state = mekf_gm.initialise(meas.beta_BC, meas.r_C, meas.covariance, nav.fraction_mekf, nav.sigma_omega0, nav.sigma_v0_mekf)
    r_h = dcm_hc @ meas.covariance[3:, 3:] @ dcm_hc.T
    rho = -dcm_hc @ meas.r_C
    b = cw_ekf.bias_column(dcm_hc, float(np.linalg.norm(meas.r_C)))
    nav.cw_state = cw_ekf.initialise(rho, v_h, r_h, nav.fraction_cw, nav.sigma_v0_cw, nav.sigma_bias, b)
    nav.last_r = meas.covariance
    nav.rejections.in_a_row = 0


def step(nav: Navigator, truth: TruthState, force_A: FloatArray, torque_A: FloatArray, specific_force_A: FloatArray | None, burning: bool) -> tuple[NavEstimate, NavDiagnostics]:
    """Run one navigation step: generate the frame, run the guard and both filters, return the estimate.

    force_A and torque_A are what the thrusters achieved over the step just finished; specific_force_A
    is the accelerometer's mean measurement over it, used instead of the command while a burn runs.
    """
    dcm_bc_true, omega_bc_true = relative_pose(truth, nav.dcm_CA)
    dcm_hc_true = dcm_HC(truth, nav.dcm_CA, nav.n)
    r_c_true = -dcm_hc_true.T @ truth.rho_H
    # 7d: the chaser's attitude and rate as its star tracker and gyro know them; the truth without the model.
    known = attitude_knowledge.observe(nav.knowledge, truth) if nav.knowledge is not None else truth
    dcm_hc = dcm_HC(known, nav.dcm_CA, nav.n)
    if nav.camera is not None:
        from gnc import perception  # noqa: PLC0415

        sun_c = lighting.sun_in_C(nav.sun, beta_to_dcm(truth.beta_AN), nav.dcm_CA)
        meas = perception.observe(nav.camera, truth.t, dcm_to_beta(dcm_bc_true), r_c_true, sun_c, lighting.in_eclipse(nav.sun, truth.t))
    elif nav.view_model is not None:
        meas = view_field.generate(nav.view_model, nav.model, truth.t, dcm_to_beta(dcm_bc_true), r_c_true)
    else:
        meas = measurement_model.generate(nav.model, truth.t, dcm_to_beta(dcm_bc_true), r_c_true)
    count(nav, f"kind_{meas.kind}")
    nav.replay = {}
    restarted = False
    accepted = cw_accepted = disputed = False
    usable: bool | None = None  # 7d FDIR path: usable for the mode manager; None: the MEKF's acceptance
    nis_mekf = nis_cw = float("nan")

    accel_a = specific_force_A if (burning and nav.use_accelerometer and specific_force_A is not None) else force_A / nav.mass
    u_h = hill_dcm(nav.n, truth.t) @ beta_to_dcm(known.beta_AN).T @ accel_a
    if nav.mekf_state is None:
        if nav.cw_state is not None:  # searching after a restart: the CW EKF propagates on the known input
            r_h = dcm_hc @ nav.last_r[3:, 3:] @ dcm_hc.T
            nav.cw_state = cw_ekf.filter_step(nav.cw_state, nav.n, nav.dt, u_h, nav.q_v_cw, nav.tau_cw, nav.fraction_cw, r_h, None, nav.gate_cw).state
            nav.replay = {"z_H": np.full(3, np.nan), "r_H": r_h, "u_H": u_h, "b_H": cw_ekf.bias_column(dcm_hc, float(np.linalg.norm(nav.cw_state.rho)))}
        if nav.startup.add(truth.t, meas.beta_BC, meas.r_C):
            v_h = nav.cw_state.v.copy() if nav.cw_state is not None else nav.planned_v_H
            start_filters(nav, meas, dcm_hc, v_h)
            count(nav, "starts")
            nav.replay = {"started": True, "z_H": -dcm_hc @ meas.r_C, "r_H": dcm_hc @ meas.covariance[3:, 3:] @ dcm_hc.T,
                          "b_H": cw_ekf.bias_column(dcm_hc, float(np.linalg.norm(meas.r_C)))}
        if meas.valid:
            nav.last_raw_rho_H = -dcm_hc @ meas.r_C
            nav.last_raw_beta_BC = meas.beta_BC
    else:
        a_c = camera_frame_acceleration(nav, known, force_A, torque_A)
        r_now = meas.covariance if meas.valid else nav.last_r
        if nav.fdir is not None:
            measured = bool(meas.valid)
            accepted, cw_accepted, nis_mekf, nis_cw, disputed, usable = fdir_nav.filters_with_fdir(nav, known, meas, dcm_hc, u_h, a_c, r_now)
            if nav.nis_window is not None and fdir_nav.nis_window_step(nav.nis_window, nis_mekf if measured else float("nan"), nav.cw_state, u_h):
                count(nav, "nis_divergence")
        else:
            q_omega, euler = variant(nav, nav.operational_euler, known)
            result = mekf_gm.filter_step(
                nav.mekf_state, nav.dt, q_omega, nav.q_v_mekf, nav.tau_mekf, nav.fraction_mekf, r_now,
                meas.beta_BC, meas.r_C, nav.gate_mekf, acceleration=a_c, euler=euler,
            )
            nav.mekf_state, _, _, nis_mekf, measured, accepted = result
            if nav.shadow_state is not None:
                q_omega, euler = variant(nav, not nav.operational_euler, known)
                nav.shadow_state = mekf_gm.filter_step(
                    nav.shadow_state, nav.dt, q_omega, nav.q_v_mekf, nav.tau_mekf, nav.fraction_mekf, r_now,
                    meas.beta_BC, meas.r_C, nav.gate_mekf, acceleration=a_c, euler=euler,
                )[0]
            if meas.valid:
                nav.last_r = meas.covariance
                if meas.kind != "ok":
                    count(nav, f"gross_{'rejected' if not accepted else 'accepted'}_{meas.kind}")
            # CW EKF: the thruster acceleration in H from the achieved force, or the accelerometer in a burn.
            r_h = dcm_hc @ nav.last_r[3:, 3:] @ dcm_hc.T
            z = -dcm_hc @ meas.r_C if (meas.valid and accepted) else None
            b = cw_ekf.bias_column(dcm_hc, float(np.linalg.norm(nav.cw_state.rho)))
            cw_result = cw_ekf.filter_step(nav.cw_state, nav.n, nav.dt, u_h, nav.q_v_cw, nav.tau_cw, nav.fraction_cw, r_h, z, nav.gate_cw, b)
            nav.cw_state, nis_cw, cw_accepted = cw_result.state, cw_result.nis, cw_result.accepted
            if z is not None and not cw_accepted:
                count(nav, "cw_only_rejections")
            nav.replay = {"z_H": z if z is not None else np.full(3, np.nan), "r_H": r_h, "u_H": u_h, "b_H": b}
            if z is not None:
                nav.cw_rejections_in_a_row = 0 if cw_accepted else nav.cw_rejections_in_a_row + 1
                if nav.cw_rejections_in_a_row >= nav.cw_restart_after:
                    # Lock-out guard: frames the MEKF trusts keep failing the CW gate. Restart from the MEKF's
                    # position, not from one frame (7c note 12.2): the MEKF carries a sustained bias in its
                    # Gauss-Markov error state, while a single frame of a biased burst was 1.4 m off.
                    restart_rho = -dcm_hc @ nav.mekf_state.r
                    nav.cw_state = cw_ekf.initialise(restart_rho, nav.cw_state.v.copy(), r_h, nav.fraction_cw, nav.sigma_v0_cw, nav.sigma_bias, b)
                    nav.replay["restart_rho_H"] = restart_rho
                    nav.cw_rejections_in_a_row = 0
                    count(nav, "cw_restarts")
        if measured and nav.rejections.record(accepted):
            nav.mekf_state = None
            nav.shadow_state = None
            nav.startup.reset()
            nav.restarts += 1
            restarted = True
            count(nav, "restarts")

    nav.omega_cn_prev = nav.dcm_CA @ known.omega_AN
    estimate = assemble(nav, known, dcm_hc, meas, accepted if usable is None else usable, disputed)
    return estimate, diagnostics(nav, truth, estimate, meas, dcm_bc_true, omega_bc_true, dcm_hc_true, accepted, cw_accepted, nis_mekf, nis_cw, restarted)


def assemble(nav: Navigator, truth: TruthState, dcm_hc: FloatArray, meas: measurement_model.PnpMeasurement, accepted: bool, disputed: bool = False) -> NavEstimate:
    """Build the NavEstimate from the filters, or the fallback before they start."""
    if nav.mekf_state is None or nav.cw_state is None:
        # Before the first start: the latest raw PnP position, or the plan. While searching after a
        # restart: the CW EKF's propagation on the known input (design note rev 2, section 2.5).
        if nav.cw_state is not None:
            rho, v = nav.cw_state.rho, nav.cw_state.v
        else:
            rho = nav.last_raw_rho_H if nav.last_raw_rho_H is not None else nav.planned_rho_H
            v = nav.planned_v_H
        beta_bc = nav.last_raw_beta_BC if nav.last_raw_beta_BC is not None else np.array([1.0, 0.0, 0.0, 0.0])  # no estimate yet
        return NavEstimate(truth.t, rho.copy(), v.copy(), truth.beta_AN.copy(), truth.omega_AN.copy(), beta_bc, np.zeros(3), None, False, float("nan"), bool(meas.valid))
    covariance = np.zeros((12, 12))
    covariance[:6, :6] = nav.mekf_state.covariance[:6, :6]
    covariance[6:, 6:] = nav.cw_state.covariance[:6, :6]
    return NavEstimate(
        truth.t, nav.cw_state.rho.copy(), nav.cw_state.v.copy(), truth.beta_AN.copy(), truth.omega_AN.copy(),
        nav.mekf_state.beta.copy(), nav.mekf_state.omega.copy(), covariance, bool(meas.valid and accepted), float("nan"), bool(meas.valid),
        bool(disputed), bool(nav.nis_window is not None and nav.nis_window.diverged),
    )


def omega_BN_estimate(estimate: NavEstimate, dcm_CA: FloatArray) -> FloatArray:
    """Return omega_BN = omega_BC + [BC][CA] omega_AN from the estimate and the known chaser rate."""
    return estimate.omega_BC + beta_to_dcm(estimate.beta_BC) @ dcm_CA @ estimate.omega_AN


def diagnostics(
    nav: Navigator,
    truth: TruthState,
    estimate: NavEstimate,
    meas: measurement_model.PnpMeasurement,
    dcm_bc_true: FloatArray,
    omega_bc_true: FloatArray,
    dcm_hc: FloatArray,
    accepted: bool,
    cw_accepted: bool,
    nis_mekf: float,
    nis_cw: float,
    restarted: bool,
) -> NavDiagnostics:
    """Compute the estimation errors and NEES of this step against the truth."""
    initialised = nav.mekf_state is not None and nav.cw_state is not None
    rho_err_h = estimate.rho_H - truth.rho_H
    v_err_h = estimate.v_H - truth.v_H
    if initialised:
        dalpha = mekf.attitude_error(dcm_to_beta(dcm_bc_true), estimate.beta_BC)  # estimate -> truth
        domega = omega_bc_true - estimate.omega_BC
        pose_err = np.concatenate((dalpha, domega))
        nees_pose = float(pose_err @ np.linalg.solve(nav.mekf_state.covariance[:6, :6], pose_err))
        trans_err = np.concatenate((rho_err_h, v_err_h))
        nees_trans = float(trans_err @ np.linalg.solve(nav.cw_state.covariance[:6, :6], trans_err))
        omega_bn_err = omega_BN_estimate(estimate, nav.dcm_CA) - truth.omega_BN
        sigma_rho = np.sqrt(np.diag(nav.cw_state.covariance[:3, :3]))
        sigma_v = np.sqrt(np.diag(nav.cw_state.covariance[3:6, 3:6]))
        attitude_error = float(np.linalg.norm(dalpha))
    else:
        nees_pose = nees_trans = float("nan")
        omega_bn_err = np.full(3, np.nan)
        sigma_rho = sigma_v = np.full(3, np.nan)
        attitude_error = float("nan")
    shadow = shadow_errors(nav, truth, dcm_bc_true, omega_bc_true) if initialised and nav.shadow_state is not None else (float("nan"), np.full(3, np.nan), float("nan"))
    frame = frame_record(nav, truth, meas, dcm_bc_true, dcm_hc)
    replay = nav.replay
    r_h = replay.get("r_H")
    r_h6 = np.array([r_h[0, 0], r_h[1, 1], r_h[2, 2], r_h[0, 1], r_h[0, 2], r_h[1, 2]]) if r_h is not None else np.full(6, np.nan)
    return NavDiagnostics(
        meas.kind, meas.valid, accepted, cw_accepted, nis_mekf, nis_cw, nees_pose, nees_trans, attitude_error, omega_bn_err,
        rho_err_h, dcm_hc.T @ rho_err_h, v_err_h, dcm_hc.T @ v_err_h, sigma_rho, sigma_v, initialised, restarted, meas.keypoints_in_frame,
        bool(replay.get("started", False)), replay.get("z_H", np.full(3, np.nan)), r_h6, replay.get("u_H", np.full(3, np.nan)),
        replay.get("b_H", np.full(3, np.nan)), *shadow, *frame,
        restart_rho_H=np.asarray(replay.get("restart_rho_H", np.full(3, np.nan)), dtype=float),
    )


def frame_record(nav: Navigator, truth: TruthState, meas: measurement_model.PnpMeasurement, dcm_bc_true: FloatArray, dcm_hc: FloatArray) -> tuple:
    """Return the raw measurement's error, its NEES, the viewing direction in B and the lighting flags."""
    r_c_true = -dcm_hc.T @ truth.rho_H
    view_b = -dcm_bc_true @ r_c_true / np.linalg.norm(r_c_true)  # from the target towards the camera, in B
    raw_nees = float(meas.true_error @ np.linalg.solve(meas.covariance, meas.true_error)) if meas.valid else float("nan")
    if nav.camera is not None:
        last = nav.camera.last
        eclipse = lighting.in_eclipse(nav.sun, truth.t)
        timing = (1e3 * last.total_s, 1e3 * last.render_s, 1e3 * last.detect_s, 1e3 * last.pnp_s)
        return np.asarray(meas.true_error, dtype=float), raw_nees, view_b, bool(last.back_lit), bool(eclipse), int(last.keypoints_confident), timing
    return np.asarray(meas.true_error, dtype=float), raw_nees, view_b, bool(nav.model.backlit), False, -1, (float("nan"),) * 4


def shadow_errors(nav: Navigator, truth: TruthState, dcm_bc_true: FloatArray, omega_bc_true: FloatArray) -> tuple[float, FloatArray, float]:
    """Return the shadow MEKF's attitude error, omega_BN error and 6-dof pose NEES."""
    state = nav.shadow_state
    dalpha = mekf.attitude_error(dcm_to_beta(dcm_bc_true), state.beta)
    pose_err = np.concatenate((dalpha, omega_bc_true - state.omega))
    nees = float(pose_err @ np.linalg.solve(state.covariance[:6, :6], pose_err))
    omega_bn = state.omega + beta_to_dcm(state.beta) @ nav.dcm_CA @ truth.omega_AN
    return float(np.linalg.norm(dalpha)), omega_bn - truth.omega_BN, nees


def load_keypoints(path: Path = ROOT / "model" / "keypoints_B.json") -> FloatArray:
    """Return the 11 keypoints in B from the model file."""
    import json

    return np.array([p["p_B"] for p in json.loads(path.read_text(encoding="utf-8"))["keypoints"]], dtype=float)
