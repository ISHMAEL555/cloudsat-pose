"""Typed interfaces between the GNC modules (docs/gnc_7a_design.md, section 10).

Every field name carries its frame: H = target Hill frame, N = inertial, A = chaser body,
B = CloudSat body, C = camera. Attitudes are Euler parameters beta, scalar first.
"""

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class Mode(str, Enum):
    """Mode manager states."""

    INIT = "INIT"
    APPROACH = "APPROACH"
    HOLD = "HOLD"
    ABORT = "ABORT"


@dataclass(frozen=True)
class TruthState:
    """The simulation truth."""

    t: float
    rho_H: FloatArray
    v_H: FloatArray
    beta_AN: FloatArray
    omega_AN: FloatArray
    beta_BN: FloatArray
    omega_BN: FloatArray


@dataclass(frozen=True)
class NavEstimate:
    """What navigation hands to guidance and control. P is 24 x 24 or None (7a)."""

    t: float
    rho_H: FloatArray
    v_H: FloatArray
    beta_AN: FloatArray
    omega_AN: FloatArray
    beta_BC: FloatArray
    omega_BC: FloatArray
    covariance: FloatArray | None
    valid: bool  # a measurement was accepted on this step
    nis: float
    measured: bool = True  # a measurement existed on this step (False: no PnP solution, the frame is coasted)
    disputed: bool = False  # 7d: the MEKF accepted the frame but the filters disagree, so its position was not used
    diverged: bool = False  # 7d: the MEKF's windowed NIS passed its bound (note 4.4)
    inconsistent: bool = False  # 7e: more CW streak restarts than the limit allows (docs/gnc_7e_design.md, 3.3)


@dataclass(frozen=True)
class GuidanceCommand:
    """The MPC's first input and the reference it tracked."""

    t: float
    u_H: FloatArray
    rho_ref_H: FloatArray
    v_ref_H: FloatArray
    slack_max: float
    solve_time_s: float
    status: str


@dataclass(frozen=True)
class AttitudeCommand:
    """Desired chaser attitude and rate, the rate in A_d."""

    t: float
    beta_AdN: FloatArray
    omega_d_Ad: FloatArray


@dataclass(frozen=True)
class Wrench:
    """Force and torque on the chaser, in A."""

    t: float
    force_A: FloatArray
    torque_A: FloatArray


@dataclass(frozen=True)
class ThrusterCommand:
    """Thrust per thruster, the on-times for the step, and what the allocation achieved."""

    t: float
    thrust_n: FloatArray
    on_time_s: FloatArray
    achieved: Wrench
    residual: FloatArray


@dataclass(frozen=True)
class ModeState:
    """The mode manager's output."""

    t: float
    mode: Mode
    time_in_mode: float
    abort_reason: str
    events: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ImuSample:
    """Accelerometer and gyro output, in A, and the delta-v integrated since the last reset."""

    t: float
    specific_force_A: FloatArray
    omega_A: FloatArray
    delta_v_A: FloatArray


def zero_wrench(t: float) -> Wrench:
    """Return a wrench with no force and no torque."""
    return Wrench(t, np.zeros(3), np.zeros(3))
