"""Synthetic PnP measurements with the calibrated error model (docs/gnc_7b_design.md, sections 3, 4).

Per frame, from the true pose (beta_BC, r_C): project the 11 keypoints, form the calibrated R from
the geometry, and draw the error e = c + w + o with c first-order Gauss-Markov, w white and o a
smooth function of the viewing direction in B, all scaled from the same R so the total stays R.
The measurement is truth + e as in filter/stress_filter.py, plus the range bias, the failures and
the outlier kinds of section 4. Everything random comes from the generator's own rng.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from filter import mekf
from pose.attitude import beta_to_dcm
from pose.camera import bounding_box, body_to_camera, in_frame, intrinsics_from_blender, project_points
from pose.pnp_ransac import pose_covariance, unit_covariance

FloatArray = NDArray[np.float64]
POSE_SIZE = 6
BORESIGHT = 5  # index of z_C in (dalpha, dr_C)
HARMONIC_COUNT = {0: 1, 1: 4, 2: 9}


@dataclass(frozen=True)
class PnpMeasurement:
    """One frame's output: the pose the pipeline would report, its R, and the bookkeeping."""

    t: float
    beta_BC: FloatArray | None
    r_C: FloatArray | None
    covariance: FloatArray | None
    valid: bool
    kind: str  # ok, failed, gross, burst, fault, long_fault
    true_error: FloatArray  # measurement - truth as (dalpha, dr_C), NaN when not valid
    keypoints_in_frame: int


@dataclass
class Event:
    """A scheduled burst or fault: frames [start, start + frames) at the control rate."""

    kind: str
    start_t: float
    frames: int
    pose: tuple[FloatArray, FloatArray] | None = None  # the fixed wrong pose of a fault, set on its first frame


@dataclass
class MeasurementModel:
    """The error model's constants, its per-seed draws and its running state."""

    points_b: FloatArray
    k_matrix: FloatArray
    width: int
    height: int
    margin: float
    min_keypoints: int
    sigma_fraction: float
    attitude_scale: float
    position_scale: float
    tau: float
    gm_fraction: float
    orientation_fraction: float
    coefficients: FloatArray  # (6, HARMONIC_COUNT[max_degree]), unit norm per component
    range_bias_fraction: float
    inflate_r: bool
    backlit: bool
    attitude_inflation: float
    position_inflation: float
    report_inflated_r: bool  # option (7b finding): hand the filters the back-lit R, as a lighting-aware pipeline would
    failure_probability: float
    gross_probability: float
    flip_fraction: float
    gross_angle: float
    gross_range_fraction: float
    rng: np.random.Generator
    dt: float
    events: list[Event] = field(default_factory=list)
    long_fault_frames: int = 0
    long_fault_after_hold_s: float = 0.0
    long_fault_kind: str = "long_fault"  # "long_fault": one fixed wrong pose; "long_burst": redrawn every frame
    error_state: FloatArray = field(default_factory=lambda: np.zeros(POSE_SIZE))
    frame: int = 0


def unit_harmonic_coefficients(rng: np.random.Generator, max_degree: int, components: int = POSE_SIZE) -> FloatArray:
    """Draw one unit-norm coefficient vector per component, so each field has unit variance on the sphere."""
    coefficients = rng.standard_normal((components, HARMONIC_COUNT[max_degree]))
    return coefficients / np.linalg.norm(coefficients, axis=1, keepdims=True)


def harmonics(direction: FloatArray, count: int) -> FloatArray:
    """Return the real spherical harmonics of degree <= 2, each with unit mean square over the sphere."""
    x, y, z = direction / np.linalg.norm(direction)
    values = np.array(
        [
            1.0,
            np.sqrt(3.0) * x, np.sqrt(3.0) * y, np.sqrt(3.0) * z,
            np.sqrt(15.0) * x * y, np.sqrt(15.0) * y * z, np.sqrt(15.0) * x * z,
            np.sqrt(5.0) / 2.0 * (3.0 * z**2 - 1.0), np.sqrt(15.0) / 2.0 * (x**2 - y**2),
        ]
    )
    return values[:count]


def orientation_field(model: MeasurementModel, dcm_bc: FloatArray, r_c: FloatArray) -> FloatArray:
    """Return the unit-variance field value for the viewing direction d_B = [BC] r_C / |r_C|."""
    return model.coefficients @ harmonics(dcm_bc @ r_c, model.coefficients.shape[1])


def from_config(errors: dict[str, Any], points_b: FloatArray, rng: np.random.Generator, dt: float, duration_s: float) -> MeasurementModel:
    """Build the model from configs/gnc/errors.yaml (with the scenario's overrides applied) and draw the per-seed parts."""
    camera, cov, corr, field_cfg = errors["camera"], errors["covariance"], errors["time_correlation"], errors["orientation_field"]
    lighting, outliers = errors["lighting"], errors["outliers"]
    # Draw order fixed so the seed is reproducible: lighting, harmonics, then the event schedule.
    backlit = bool(lighting["force_backlit"]) or bool(rng.random() < lighting["backlit_probability"])
    coefficients = unit_harmonic_coefficients(rng, int(field_cfg["max_degree"]))
    events: list[Event] = []
    for kind in ("bursts", "faults"):
        cfg = outliers[kind]
        window = float(cfg["window_s"])
        for start in np.arange(0.0, duration_s, window):
            events.append(Event(kind[:-1], float(start + rng.uniform(0.0, window)), int(rng.choice(cfg["frames"]))))
    events.sort(key=lambda e: e.start_t)
    long_fault = outliers["long_fault"]
    gross = outliers["gross"]
    return MeasurementModel(
        points_b=np.asarray(points_b, dtype=float),
        k_matrix=intrinsics_from_blender(camera["lens_mm"], camera["sensor_width_mm"], camera["width_px"], camera["height_px"]),
        width=int(camera["width_px"]),
        height=int(camera["height_px"]),
        margin=float(camera["frame_margin_px"]),
        min_keypoints=int(camera["min_keypoints"]),
        sigma_fraction=float(cov["sigma_px_per_diagonal"]),
        attitude_scale=float(cov["attitude_scale"]),
        position_scale=float(cov["position_scale"]),
        tau=float(corr["tau_s"]),
        gm_fraction=float(corr["correlated_fraction"]),
        orientation_fraction=float(field_cfg["fraction"]),
        coefficients=coefficients,
        range_bias_fraction=float(errors["range_bias"]["fraction_of_range"]),
        inflate_r=bool(errors["range_bias"]["inflate_r"]),
        backlit=backlit,
        attitude_inflation=float(lighting["attitude_inflation"]),
        position_inflation=float(lighting["position_inflation"]),
        report_inflated_r=bool(lighting.get("report_inflated_r", False)),
        failure_probability=float(errors["failures"]["backlit" if backlit else "normal"]),
        gross_probability=float(gross["backlit" if backlit else "normal"]),
        flip_fraction=float(gross["flip_fraction"]),
        gross_angle=float(np.deg2rad(gross["angle_deg"])),
        gross_range_fraction=float(gross["range_fraction"]),
        rng=rng,
        dt=dt,
        events=events,
        long_fault_frames=int(long_fault["frames"]) if long_fault["enabled"] else 0,
        long_fault_after_hold_s=float(long_fault["after_hold_entry_s"]),
        long_fault_kind="long_burst" if long_fault.get("kind", "fault") == "burst" else "long_fault",
    )


def schedule_long_fault(model: MeasurementModel, hold_entered_t: float) -> None:
    """Arm the long same-bias fault relative to the HOLD entry, if the scenario enables it."""
    if model.long_fault_frames > 0 and not any(e.kind == model.long_fault_kind for e in model.events):
        model.events.append(Event(model.long_fault_kind, hold_entered_t + model.long_fault_after_hold_s, model.long_fault_frames))


def geometry(model: MeasurementModel, dcm_bc: FloatArray, r_c: FloatArray) -> tuple[FloatArray | None, int]:
    """Return the calibrated R from the keypoints in frame, or None with the count if too few are visible."""
    pixels = project_points(model.k_matrix, body_to_camera(model.points_b, dcm_bc, r_c))
    visible = in_frame(pixels, model.width, model.height)
    m = model.margin
    visible &= (pixels[:, 0] >= m - 0.5) & (pixels[:, 0] < model.width - 0.5 - m) & (pixels[:, 1] >= m - 0.5) & (pixels[:, 1] < model.height - 0.5 - m)
    count = int(visible.sum())
    if count < model.min_keypoints:
        return None, count
    box = bounding_box(pixels[visible])
    diagonal = float(np.hypot(box[2] - box[0], box[3] - box[1]))
    unit = unit_covariance(model.points_b[visible], pixels[visible], model.k_matrix, dcm_bc, r_c)
    return pose_covariance(unit, diagonal, model.sigma_fraction, model.attitude_scale, model.position_scale), count


def inflated(model: MeasurementModel, covariance: FloatArray) -> FloatArray:
    """Return the R the errors are drawn from: the nominal R, or the back-lit inflation of it."""
    if not model.backlit:
        return covariance
    scales = np.r_[np.full(3, np.sqrt(model.attitude_inflation)), np.full(3, np.sqrt(model.position_inflation))]
    return covariance * np.outer(scales, scales)


def reported(model: MeasurementModel, covariance: FloatArray, r_c: FloatArray) -> FloatArray:
    """Return the R handed to the filters: nominal (or the back-lit inflation with report_inflated_r),
    with the range bias squared on the boresight if configured."""
    out = inflated(model, covariance) if model.report_inflated_r else covariance.copy()
    if model.inflate_r:
        out[BORESIGHT, BORESIGHT] += (model.range_bias_fraction * np.linalg.norm(r_c)) ** 2
    return out


def draw_error(model: MeasurementModel, covariance: FloatArray, dcm_bc: FloatArray, r_c: FloatArray) -> FloatArray:
    """Advance the Gauss-Markov part and return e = c + w + o (+ range bias) for this frame."""
    root = np.linalg.cholesky(inflated(model, covariance))
    decay = np.exp(-model.dt / model.tau)
    f_o, f_gm = model.orientation_fraction, model.gm_fraction
    model.error_state = decay * model.error_state + np.sqrt(1.0 - decay**2) * root @ model.rng.standard_normal(POSE_SIZE)
    correlated = np.sqrt((1.0 - f_o) * f_gm) * model.error_state
    white = np.sqrt((1.0 - f_o) * (1.0 - f_gm)) * root @ model.rng.standard_normal(POSE_SIZE)
    oriented = np.sqrt(f_o) * root @ orientation_field(model, dcm_bc, r_c)
    error = correlated + white + oriented
    error[BORESIGHT] += model.range_bias_fraction * np.linalg.norm(r_c)
    return error


def random_axis(rng: np.random.Generator) -> FloatArray:
    """Return a unit vector drawn uniformly on the sphere."""
    axis = rng.standard_normal(3)
    return axis / np.linalg.norm(axis)


def gross_pose(model: MeasurementModel, beta_bc: FloatArray, r_c: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return a gross wrong pose: a 180 deg flip, or 30 deg plus 5% of range (Phase 5 kinds)."""
    if model.rng.random() < model.flip_fraction:
        return mekf.apply_rotation(beta_bc, np.pi * random_axis(model.rng)), r_c.copy()
    beta = mekf.apply_rotation(beta_bc, model.gross_angle * random_axis(model.rng))
    return beta, r_c + model.gross_range_fraction * np.linalg.norm(r_c) * random_axis(model.rng)


def active_event(model: MeasurementModel, t: float) -> Event | None:
    """Return the burst or fault covering this frame, if any."""
    for event in model.events:
        if event.start_t <= t < event.start_t + event.frames * model.dt:
            return event
    return None


def generate(model: MeasurementModel, t: float, beta_bc: FloatArray, r_c: FloatArray) -> PnpMeasurement:
    """Produce the frame's measurement from the true pose."""
    model.frame += 1
    dcm_bc = beta_to_dcm(beta_bc)
    covariance, count = geometry(model, dcm_bc, r_c)
    blank = np.full(POSE_SIZE, np.nan)
    if covariance is None or model.rng.random() < model.failure_probability:
        return PnpMeasurement(t, None, None, None, False, "failed", blank, count)
    error = draw_error(model, covariance, dcm_bc, r_c)  # drawn every frame so the Gauss-Markov state keeps its time structure
    r_out = reported(model, covariance, r_c)
    event = active_event(model, t)
    if event is not None:
        if event.kind in ("burst", "long_burst"):
            beta, r = gross_pose(model, beta_bc, r_c)
        else:
            if event.pose is None:
                event.pose = gross_pose(model, beta_bc, r_c) if event.kind != "long_fault" else fixed_fault(model, beta_bc, r_c)
            beta, r = event.pose
        return PnpMeasurement(t, beta, r, r_out, True, event.kind, true_error(beta_bc, r_c, beta, r), count)
    if model.rng.random() < model.gross_probability:
        beta, r = gross_pose(model, beta_bc, r_c)
        return PnpMeasurement(t, beta, r, r_out, True, "gross", true_error(beta_bc, r_c, beta, r), count)
    beta = mekf.apply_rotation(beta_bc, error[:3])
    r = r_c + error[3:]
    return PnpMeasurement(t, beta, r, r_out, True, "ok", error, count)


def fixed_fault(model: MeasurementModel, beta_bc: FloatArray, r_c: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the long fault's fixed pose: 30 deg and 5% of range, never the flip, so it is the adoptable kind."""
    beta = mekf.apply_rotation(beta_bc, model.gross_angle * random_axis(model.rng))
    return beta, r_c + model.gross_range_fraction * np.linalg.norm(r_c) * random_axis(model.rng)


def true_error(beta_true: FloatArray, r_true: FloatArray, beta: FloatArray, r: FloatArray) -> FloatArray:
    """Return (attitude error, position error) of a reported pose from the truth, measurement minus truth."""
    return np.r_[mekf.attitude_error(beta, beta_true), r - r_true]
