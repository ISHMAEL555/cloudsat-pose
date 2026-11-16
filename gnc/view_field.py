"""The 7d measurement-error model: a field over the viewing geometry (docs/gnc_7d_design.md, 3.2).

The field is built from the rendering sweep (`gnc/view_sweep.py`): at each node (range, direction on a
Fibonacci sphere, roll bin) a kernel-weighted average over the sweep's frames gives the share of frames
without a PnP solution, the share of gross solutions with their mean error, and the mean and scatter of
the other solutions' error. Attitude errors are in B (rad); position errors are stored as fractions of
range in the roll-invariant view frame V = (roll reference, z x reference, boresight), so frames of
different roll can be pooled.

Per frame the generator interpolates the field at the true geometry and draws

    failed  if fail_share > u_fail                      (u_fail ~ U(0, 1) once per run)
    gross   if gross_share > u_gross                    (u_gross ~ U(0, 1) once per run)
    error = mean + scatter * (sqrt(1 - a) c(t) + sqrt(a) w(t))

with c a unit Gauss-Markov process of time constant tau and w white: the part of the scatter that
the sweep cannot resolve (lighting held per run, render noise). a and tau are the two parameters fitted
on the 7c tuning runs; everything else is measured by the sweep.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from scipy.stats import norm

FloatArray = NDArray[np.float64]
POSE = 6
SIGMA_DIRECTION_DEG = 5.0
SIGMA_ROLL_DEG = 30.0
CUTOFF_SIGMAS = 3.0


@dataclass
class ViewField:
    """The measured field on its grid; the KD-tree over the directions is built on first use."""

    directions: FloatArray  # (D, 3) unit vectors in B, target towards camera
    rolls: FloatArray  # (K,) roll bin centres, rad
    ranges: FloatArray  # (M,) m
    fail_share: FloatArray  # (M, D, K)
    gross_share: FloatArray  # (M, D, K)
    gross_mean: FloatArray  # (M, D, K, 6)
    mean: FloatArray  # (M, D, K, 6)
    scatter: FloatArray  # (M, D, K, 6)
    weight: FloatArray  # (M, D, K) total kernel weight behind each node, for diagnostics
    degraded_share: FloatArray | None = None  # (M, D, K) share of frames with 4-5 confident keypoints and no PnP solution (7d 4.2)
    _tree: cKDTree | None = field(default=None, repr=False)

    def tree(self) -> cKDTree:
        """Return the KD-tree over the node directions."""
        if self._tree is None:
            self._tree = cKDTree(self.directions)
        return self._tree


@dataclass
class FieldState:
    """One run's draws: the failure and gross thresholds and the correlated unit process.

    With `threshold_tau_s` set, the thresholds vary in time: u = Phi(z) with z a unit Gauss-Markov process
    of that time constant (revision 3: whether a view fails depends on the lighting too, which changes
    slowly; a threshold fixed per run made a static marginal view fail for the whole run). Without it,
    u_fail and u_gross are fixed per run (revision 2).
    """

    u_fail: float
    u_gross: float
    white_fraction: float
    tau_s: float
    correlated: FloatArray
    threshold_tau_s: float | None = None
    z_thresholds: FloatArray | None = None


def to_view(vector_c: FloatArray, roll: float) -> FloatArray:
    """Return a C-frame vector's components in the view frame V (roll reference, z x reference, z)."""
    c, s = np.cos(roll), np.sin(roll)
    return np.array([vector_c[0] * c - vector_c[1] * s, vector_c[0] * s + vector_c[1] * c, vector_c[2]])


def from_view(vector_v: FloatArray, roll: float) -> FloatArray:
    """Return a view-frame vector's components in C; the inverse of `to_view`."""
    c, s = np.cos(roll), np.sin(roll)
    return np.array([vector_v[0] * c + vector_v[1] * s, -vector_v[0] * s + vector_v[1] * c, vector_v[2]])


def normalised_error(error: FloatArray, roll: float, range_m: float) -> FloatArray:
    """Return (attitude in B, position in V as a fraction of range) from a measured (attitude, position in C) error."""
    return np.r_[error[:3], to_view(error[3:], roll) / range_m]


def physical_error(normalised: FloatArray, roll: float, range_m: float) -> FloatArray:
    """Return (attitude in B, position in C in metres); the inverse of `normalised_error`."""
    return np.r_[normalised[:3], from_view(normalised[3:], roll) * range_m]


def circular_difference(a: FloatArray, b: float) -> FloatArray:
    """Return a - b wrapped to (-pi, pi]."""
    return np.angle(np.exp(1j * (np.asarray(a) - b)))


def weighted_moments(values: FloatArray, weights: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the weighted mean and standard deviation of the rows of `values` (NaN without weight)."""
    total = weights.sum()
    if total <= 0.0:
        return np.full(values.shape[1], np.nan), np.full(values.shape[1], np.nan)
    mean = weights @ values / total
    variance = weights @ (values - mean) ** 2 / total
    return mean, np.sqrt(variance)


def build(samples: dict[str, FloatArray], directions: FloatArray, rolls: FloatArray, ranges: FloatArray,
          sigma_direction_deg: float = SIGMA_DIRECTION_DEG, sigma_roll_deg: float = SIGMA_ROLL_DEG) -> ViewField:
    """Build the field from sweep samples.

    `samples` holds arrays over frames: `view` (N, 3), `roll` (N,), `range_m` (N,), `solved` (N, bool),
    `gross` (N, bool) and `error` (N, 6) as normalised errors (NaN where not solved).
    """
    sd, sr = np.deg2rad(sigma_direction_deg), np.deg2rad(sigma_roll_deg)
    shape = (len(ranges), len(directions), len(rolls))
    out = {k: np.full(shape, np.nan) for k in ("fail_share", "gross_share", "weight", "degraded_share")}
    degraded = samples.get("degraded", np.zeros(len(samples["roll"]), dtype=bool))
    out |= {k: np.full(shape + (POSE,), np.nan) for k in ("gross_mean", "mean", "scatter")}
    for m, range_m in enumerate(ranges):
        at_range = np.flatnonzero(np.isclose(samples["range_m"], range_m))
        tree = cKDTree(samples["view"][at_range])
        chord = 2.0 * np.sin(0.5 * CUTOFF_SIGMAS * sd)
        for d, direction in enumerate(directions):
            local = at_range[tree.query_ball_point(direction, chord)]
            if local.size == 0:
                continue
            angle = np.arccos(np.clip(samples["view"][local] @ direction, -1.0, 1.0))
            w_dir = np.exp(-0.5 * (angle / sd) ** 2)
            for k, roll in enumerate(rolls):
                w = w_dir * np.exp(-0.5 * (circular_difference(samples["roll"][local], roll) / sr) ** 2)
                total = w.sum()
                out["weight"][m, d, k] = total
                solved, gross = samples["solved"][local], samples["gross"][local]
                out["fail_share"][m, d, k] = w @ (~solved) / total
                out["degraded_share"][m, d, k] = w @ degraded[local] / total
                out["gross_share"][m, d, k] = w @ (solved & gross) / total
                good = solved & ~gross
                out["mean"][m, d, k], out["scatter"][m, d, k] = weighted_moments(samples["error"][local][good], w[good])
                out["gross_mean"][m, d, k] = weighted_moments(samples["error"][local][solved & gross], w[solved & gross])[0]
    return ViewField(np.asarray(directions, float), np.asarray(rolls, float), np.asarray(ranges, float), **out)


def interpolation_weights(f: ViewField, view_b: FloatArray, roll: float | None, range_m: float) -> list[tuple[int, int, int, float]]:
    """Return (range, direction, roll bin, weight) terms: 3 nearest directions by inverse angle, linear in roll and range."""
    distance, index = f.tree().query(view_b / np.linalg.norm(view_b), k=3)
    if distance[0] < 1e-12:
        w_dir = [(int(index[0]), 1.0)]
    else:
        inv = 1.0 / distance
        w_dir = [(int(i), float(v / inv.sum())) for i, v in zip(index, inv, strict=True)]
    if roll is None:  # roll unknown (logs without the true attitude): the average over the roll bins
        w_roll = [(k, 1.0 / len(f.rolls)) for k in range(len(f.rolls))]
    else:
        step = 2.0 * np.pi / len(f.rolls)
        position = ((roll - f.rolls[0]) % (2.0 * np.pi)) / step
        k0 = int(np.floor(position)) % len(f.rolls)
        frac_k = position - np.floor(position)
        w_roll = [(k0, 1.0 - frac_k), ((k0 + 1) % len(f.rolls), frac_k)]
    r = float(np.clip(range_m, f.ranges[0], f.ranges[-1]))
    m1 = int(np.clip(np.searchsorted(f.ranges, r), 1, len(f.ranges) - 1))
    frac_m = (r - f.ranges[m1 - 1]) / (f.ranges[m1] - f.ranges[m1 - 1])
    w_range = [(m1 - 1, 1.0 - frac_m), (m1, frac_m)]
    return [(m, d, k, wm * wd * wk) for m, wm in w_range for d, wd in w_dir for k, wk in w_roll if wm * wd * wk > 0.0]


def query(f: ViewField, view_b: FloatArray, roll: float | None, range_m: float) -> dict[str, Any]:
    """Return the interpolated field at a geometry; NaN nodes (no sweep data) are left out of the average."""
    terms = interpolation_weights(f, view_b, roll, range_m)
    out: dict[str, Any] = {}
    for name in ("fail_share", "gross_share", "mean", "scatter", "gross_mean", "degraded_share"):
        if getattr(f, name) is None:
            out[name] = 0.0
            continue
        values = [(getattr(f, name)[m, d, k], w) for m, d, k, w in terms]
        values = [(v, w) for v, w in values if np.all(np.isfinite(v))]
        total = sum(w for _, w in values)
        out[name] = sum(v * w for v, w in values) / total if total > 0.0 else np.full(POSE, np.nan) if name in ("mean", "scatter", "gross_mean") else np.nan
    return out


def new_state(rng: np.random.Generator, white_fraction: float, tau_s: float, threshold_tau_s: float | None = None) -> FieldState:
    """Draw one run's thresholds and start its correlated processes in steady state."""
    state = FieldState(float(rng.uniform()), float(rng.uniform()), float(white_fraction), float(tau_s), rng.standard_normal(POSE))
    if threshold_tau_s is not None:
        state.threshold_tau_s, state.z_thresholds = float(threshold_tau_s), rng.standard_normal(2)
        state.u_fail, state.u_gross = (float(v) for v in norm.cdf(state.z_thresholds))
    return state


def step_correlated(state: FieldState, rng: np.random.Generator, dt: float) -> None:
    """Advance the unit Gauss-Markov processes by dt (exact discretisation, unit steady-state variance)."""
    phi = np.exp(-dt / state.tau_s)
    state.correlated = phi * state.correlated + np.sqrt(1.0 - phi**2) * rng.standard_normal(POSE)
    if state.threshold_tau_s is not None:
        phi_u = np.exp(-dt / state.threshold_tau_s)
        state.z_thresholds = phi_u * state.z_thresholds + np.sqrt(1.0 - phi_u**2) * rng.standard_normal(2)
        state.u_fail, state.u_gross = (float(v) for v in norm.cdf(state.z_thresholds))


def draw(f: ViewField, state: FieldState, rng: np.random.Generator, dt: float, view_b: FloatArray, roll: float | None,
         range_m: float) -> tuple[str, FloatArray]:
    """Return the frame's kind ('failed', 'gross', 'ok') and its error (attitude in B, position in C in metres)."""
    step_correlated(state, rng, dt)  # every frame, so the time structure does not depend on the outcome
    white = rng.standard_normal(POSE)
    q = query(f, view_b, roll, range_m)
    if not np.isfinite(q["fail_share"]) or q["fail_share"] > state.u_fail:
        return "failed", np.full(POSE, np.nan)
    roll_c = roll if roll is not None else 0.0  # roll unknown: the lateral components are not meaningful
    if np.isfinite(q["gross_share"]) and q["gross_share"] > state.u_gross and np.all(np.isfinite(q["gross_mean"])):
        return "gross", physical_error(q["gross_mean"], roll_c, range_m)
    unit = np.sqrt(1.0 - state.white_fraction) * state.correlated + np.sqrt(state.white_fraction) * white
    return "ok", physical_error(q["mean"] + q["scatter"] * unit, roll_c, range_m)


def save(f: ViewField, path: Path) -> None:
    """Write the field to an .npz file."""
    extra = {} if f.degraded_share is None else {"degraded_share": f.degraded_share}
    np.savez_compressed(path, directions=f.directions, rolls=f.rolls, ranges=f.ranges, fail_share=f.fail_share,
                        gross_share=f.gross_share, gross_mean=f.gross_mean, mean=f.mean, scatter=f.scatter, weight=f.weight, **extra)


def load(path: Path) -> ViewField:
    """Read a field written by `save`."""
    with np.load(path) as data:
        return ViewField(**{k: data[k] for k in data.files})


@dataclass
class FieldModel:
    """One run's view-field measurement source: the field, the run's draws and its own random stream."""

    field_: ViewField
    state: FieldState
    rng: np.random.Generator
    dt: float
    degraded: dict[str, float] | None = None  # measured degraded-measurement errors (gnc/degraded_qualify.py); None: off
    last_degraded: tuple[FloatArray, FloatArray] | None = None  # this frame's (r_C, R_pos) if a degraded solution exists


def from_config(cfg: dict[str, Any], run_seed: int, dt: float) -> FieldModel:
    """Load the field named in errors.yaml (`view_field: {path, sha256, white_fraction, tau_s}`) and draw the run's thresholds."""
    import hashlib  # noqa: PLC0415

    from gnc.config import ROOT  # noqa: PLC0415

    path = ROOT / cfg["path"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if cfg.get("sha256") and digest != cfg["sha256"]:
        raise ValueError(f"view field {path} has sha256 {digest}, the config expects {cfg['sha256']}")
    rng = np.random.default_rng([int(run_seed), 10])  # its own stream: the other draws of a run stay as they were
    degraded = cfg.get("degraded")
    threshold_tau = cfg.get("threshold_tau_s")
    state = new_state(rng, float(cfg["white_fraction"]), float(cfg["tau_s"]), float(threshold_tau) if threshold_tau is not None else None)
    return FieldModel(load(path), state, rng, float(dt), dict(degraded) if degraded else None)


def degraded_draw(model: FieldModel, share_degraded: float, share_failed: float, r_c: FloatArray) -> tuple[FloatArray, FloatArray] | None:
    """Return a degraded position (r_C, R_pos) for a failed frame where most failures are 4-5-keypoint ones, or None.

    Errors are drawn with the qualification's measured RMS (boresight and lateral, as fractions of range);
    the reported R is that covariance scaled by 3 / mean NEES, as conservative as the real R_pos was."""
    if model.degraded is None or not share_failed > 0.0 or share_degraded < 0.5 * share_failed:
        return None
    range_m = float(np.linalg.norm(r_c))
    sigma = range_m * np.array([model.degraded["lateral_x"], model.degraded["lateral_y"], model.degraded["boresight"]])
    error = sigma * model.rng.standard_normal(3)
    return r_c + error, np.diag(sigma**2) * (3.0 / float(model.degraded["nees_mean"]))


def generate(model: FieldModel, synthetic: Any, t: float, beta_bc: FloatArray, r_c: FloatArray) -> Any:
    """Return the frame's PnpMeasurement: outcome and error from the field, R from the 7b model's keypoint geometry."""
    from filter import mekf  # noqa: PLC0415
    from gnc import measurement_model as mm  # noqa: PLC0415
    from gnc.view_sweep import view_and_roll  # noqa: PLC0415
    from pose.attitude import beta_to_dcm  # noqa: PLC0415

    dcm_bc = beta_to_dcm(beta_bc)
    view_b, roll = view_and_roll(dcm_bc, r_c)
    kind, error = draw(model.field_, model.state, model.rng, model.dt, view_b, roll, float(np.linalg.norm(r_c)))
    covariance, count = mm.geometry(synthetic, dcm_bc, r_c)
    blank = np.full(POSE, np.nan)
    model.last_degraded = None
    if kind == "failed" or covariance is None:
        if kind == "failed" and covariance is not None:
            q = query(model.field_, view_b, roll, float(np.linalg.norm(r_c)))
            model.last_degraded = degraded_draw(model, q["degraded_share"], q["fail_share"], r_c)
        return mm.PnpMeasurement(t, None, None, None, False, "failed", blank, count)
    # The scenario's 7b long fault on a solved frame (7d Monte Carlo fault set). The 7b model's random
    # bursts and faults are not used: the field has its own gross frames.
    event = mm.active_event(synthetic, t)
    if event is not None and event.kind in ("long_fault", "long_burst"):
        if event.kind == "long_burst":
            beta, r = mm.gross_pose(synthetic, beta_bc, r_c)
        else:
            if event.pose is None:
                event.pose = mm.fixed_fault(synthetic, beta_bc, r_c)
            beta, r = event.pose
        return mm.PnpMeasurement(t, beta, r, mm.reported(synthetic, covariance, r_c), True, event.kind, mm.true_error(beta_bc, r_c, beta, r), count)
    beta = mekf.apply_rotation(beta_bc, error[:3])
    r = r_c + error[3:]
    return mm.PnpMeasurement(t, beta, r, mm.reported(synthetic, covariance, r_c), True, kind, mm.true_error(beta_bc, r_c, beta, r), count)
