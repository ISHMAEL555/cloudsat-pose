"""Sun direction, eclipse and back-lighting from the orbit geometry (docs/gnc_7c_design.md, 2.3, 3).

N is the inertial frame with [HN](0) = I, so the target's orbit lies in the N x-y plane and its
radial direction is (cos nt, sin nt, 0). The Sun is fixed in N over a run (the Earth moves 1 deg per
day): s_N = (cos b cos l, cos b sin l, sin b) with b the beta angle (Sun above the orbit plane) and
l its azimuth in the plane. theta0 is the target's angle from the subsolar direction at t = 0, so
l = -theta0: theta0 = 0 is local noon, 180 deg is midnight. Eclipse uses a cylindrical shadow.
numpy only.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gnc.cw import hill_dcm

FloatArray = NDArray[np.float64]
EARTH_RADIUS_M = 6378.137e3
BACK_LIT_CONE_DEG = 25.0  # blender/sampling.py: a Sun within 25 deg of +z_C is behind the target


@dataclass(frozen=True)
class SunGeometry:
    """One run's Sun: its inertial direction, the orbit radius and mean motion."""

    sun_N: FloatArray
    radius_m: float
    n: float
    beta: float
    theta0: float


def sun_direction_N(beta: float, theta0: float) -> FloatArray:
    """Return the unit vector to the Sun in N for a beta angle and the target's initial angle from noon."""
    azimuth = -theta0
    return np.array([np.cos(beta) * np.cos(azimuth), np.cos(beta) * np.sin(azimuth), np.sin(beta)])


def target_position_N(geometry: SunGeometry, t: float) -> FloatArray:
    """Return the target's position from the Earth's centre, in N."""
    return geometry.radius_m * np.array([np.cos(geometry.n * t), np.sin(geometry.n * t), 0.0])


def in_eclipse(geometry: SunGeometry, t: float) -> bool:
    """Return whether the target is in the Earth's cylindrical shadow at t."""
    r = target_position_N(geometry, t)
    along = float(r @ geometry.sun_N)
    if along >= 0.0:
        return False
    return bool(np.linalg.norm(r - along * geometry.sun_N) < EARTH_RADIUS_M)


def sun_in_C(geometry: SunGeometry, dcm_AN: FloatArray, dcm_CA: FloatArray) -> FloatArray:
    """Return the Sun direction in the camera frame for the chaser's attitude."""
    return dcm_CA @ dcm_AN @ geometry.sun_N


def sun_in_H(geometry: SunGeometry, t: float) -> FloatArray:
    """Return the Sun direction in the target's Hill frame at t (it turns at the orbit rate)."""
    return hill_dcm(geometry.n, t) @ geometry.sun_N


def is_back_lit(sun_C: FloatArray, cone_deg: float = BACK_LIT_CONE_DEG) -> bool:
    """Return whether the Sun is behind the target as seen by the camera (within the cone about +z_C)."""
    return bool(sun_C[2] >= np.cos(np.deg2rad(cone_deg)) * np.linalg.norm(sun_C))


def eclipse_arc(beta: float, radius_m: float) -> float:
    """Return the half-angle of the eclipse arc about midnight; 0 if the orbit never enters the shadow."""
    ratio = np.sqrt(radius_m**2 - EARTH_RADIUS_M**2) / (radius_m * np.cos(beta))
    return float(np.arccos(ratio)) if ratio < 1.0 else 0.0


def sunlit_start_window(beta: float, radius_m: float, n: float, duration_s: float, margin_s: float) -> tuple[float, float]:
    """Return the range of theta0 for which [0, duration + margin] stays in sunlight.

    The shadow covers theta in [pi - arc, pi + arc]; the run starts after the exit at pi + arc and
    must end, with the margin, before the next entry at 3 pi - arc.
    """
    arc = eclipse_arc(beta, radius_m)
    span = n * (duration_s + margin_s)
    low, high = np.pi + arc, 3.0 * np.pi - arc - span
    if high <= low:
        raise ValueError("the run does not fit in the sunlit part of the orbit")
    return float(low), float(high)


def from_config(sun_cfg: dict[str, Any], radius_m: float, n: float, duration_s: float, rng: np.random.Generator) -> SunGeometry:
    """Draw one run's Sun: beta uniform in its range, theta0 uniform in the sunlit window, or as given."""
    beta = np.deg2rad(rng.uniform(*sun_cfg["beta_deg"])) if isinstance(sun_cfg["beta_deg"], list) else np.deg2rad(float(sun_cfg["beta_deg"]))
    if sun_cfg.get("theta0_deg") is not None:
        theta0 = np.deg2rad(float(sun_cfg["theta0_deg"]))
    else:
        low, high = sunlit_start_window(beta, radius_m, n, duration_s, float(sun_cfg["eclipse_margin_s"]))
        theta0 = float(rng.uniform(low, high))
    return SunGeometry(sun_direction_N(beta, theta0), radius_m, n, float(beta), float(theta0))


def back_lit_theta0(beta: float, n: float, t_mid: float) -> float:
    """Return theta0 for which the Sun is most nearly along +y_H (behind a target seen on the V-bar
    from -y_H) at t_mid: the in-plane Sun direction in H then points along-track."""
    # In H at t the Sun's in-plane azimuth is l - n t; +y_H is azimuth +90 deg.
    azimuth = np.pi / 2.0 + n * t_mid
    return float(-azimuth % (2.0 * np.pi))
