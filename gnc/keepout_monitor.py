"""Independent keep-out monitor (GNC-FDIR-10, 11; docs/gnc_keepout_monitor_design.md).

A modelled rangefinder reads the range to the target reference point from the truth plus its own error: white noise
(sigma_m + sigma_rel x range), a bias drawn once per run, independent dropouts, and rare outliers that read
outlier_m too far. With `reads: surface` it reads the nearest surface instead (docs/gnc_keepout_hardening_design.md):
the range less the depth of the model ahead of the reference point. With `fov_half_angle_deg` a sample is lost while
the target is further than that from the sensor's axis. The monitor fires after k valid samples in a row below r_trig_m and then stays fired. A missing
sample neither counts nor resets. Nothing here reads the navigation estimate.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

TIME_EPS_S = 1.0e-9
EDGES_PATH = Path(__file__).resolve().parent.parent / "model" / "edges_B.npz"


@dataclass
class KeepOutMonitor:
    """The rangefinder model and the trigger state of one run."""

    r_trig_m: float
    k: int
    rate_hz: float
    sigma_m: float
    sigma_rel: float
    bias_m: float
    dropout: float
    outlier_prob: float
    outlier_m: float
    rng: np.random.Generator
    points_B: np.ndarray | None = None  # model points when the sensor reads the surface; None: the reference point
    fov_half_angle_rad: float = np.inf
    next_t: float = 0.0
    count: int = 0
    fired: bool = False
    fired_t: float | None = field(default=None)


def from_config(cfg: dict[str, Any] | None, seed: int) -> KeepOutMonitor | None:
    """Build the monitor from `gnc.fdir.keepout_monitor`; None (the key absent) means no monitor."""
    if cfg is None:
        return None
    rng = np.random.default_rng([int(seed), 19])
    return KeepOutMonitor(
        r_trig_m=float(cfg["r_trig_m"]),
        k=int(cfg["k"]),
        rate_hz=float(cfg["rate_hz"]),
        sigma_m=float(cfg["sigma_m"]),
        sigma_rel=float(cfg["sigma_rel"]),
        bias_m=float(rng.normal(0.0, float(cfg["bias_sigma_m"]))),
        dropout=float(cfg["dropout"]),
        outlier_prob=float(cfg["outlier_prob"]),
        outlier_m=float(cfg["outlier_m"]),
        rng=rng,
        points_B=np.load(EDGES_PATH)["edges"].reshape(-1, 3) if cfg.get("reads") == "surface" else None,
        fov_half_angle_rad=np.deg2rad(float(cfg["fov_half_angle_deg"])) if "fov_half_angle_deg" in cfg else np.inf,
    )


def surface_depth_m(points_B: np.ndarray, toward_B: np.ndarray) -> float:
    """Return how far the nearest point of the model lies ahead of the reference point, seen from direction toward_B."""
    return float(np.max(points_B @ toward_B) / np.linalg.norm(toward_B))


def measure(monitor: KeepOutMonitor, t: float, true_range_m: float, depth_m: float = 0.0, off_boresight_rad: float = 0.0) -> float | None:
    """Return the rangefinder's reading at time t, or None when no sample is due or the sample is lost."""
    if t < monitor.next_t - TIME_EPS_S:
        return None
    monitor.next_t += 1.0 / monitor.rate_hz
    if monitor.rng.random() < monitor.dropout or off_boresight_rad > monitor.fov_half_angle_rad:
        return None
    if monitor.points_B is not None:
        true_range_m = true_range_m - depth_m
    reading = true_range_m + monitor.bias_m + monitor.rng.normal(0.0, monitor.sigma_m + monitor.sigma_rel * true_range_m)
    if monitor.rng.random() < monitor.outlier_prob:
        reading += monitor.outlier_m
    return float(reading)


def update(monitor: KeepOutMonitor, sample: float | None) -> bool:
    """Count a sample towards the trigger and return whether the monitor has fired."""
    if sample is not None and not monitor.fired:
        monitor.count = monitor.count + 1 if sample < monitor.r_trig_m else 0
        monitor.fired = monitor.count >= monitor.k
    return monitor.fired


def step(monitor: KeepOutMonitor, t: float, true_range_m: float, depth_m: float = 0.0, off_boresight_rad: float = 0.0) -> bool:
    """Take the reading due at time t, if any, and return whether the monitor has fired."""
    fired = update(monitor, measure(monitor, t, true_range_m, depth_m, off_boresight_rad))
    if fired and monitor.fired_t is None:
        monitor.fired_t = t
    return fired
