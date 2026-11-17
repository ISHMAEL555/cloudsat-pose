"""Thruster minimum on-time by pulse accumulation (docs/gnc_7b_design.md, section 5).

Each control step adds every thruster's commanded on-time to its accumulator. A thruster fires
only once its accumulator holds at least t_min, and then for the accumulated time, capped at the
control step; the rest stays for the next step. The impulse commanded over a run is therefore
delivered to within t_min x f_max per thruster, never in a pulse shorter than t_min. A fired
pulse acts as its mean force over the step (impulse exact, timing quantised to the step, rev 2).

During the quiet window every thruster is held off and the accumulators keep filling.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gnc.allocation import Allocator
from gnc.types import ThrusterCommand, Wrench

FloatArray = NDArray[np.float64]


@dataclass
class PulseAccumulator:
    """Per-thruster accumulated on-time, and the constants."""

    t_min: float
    f_max: float
    dt: float
    accumulated: FloatArray = field(default_factory=lambda: np.zeros(0))
    pulses: int = 0


def from_config(vehicle: dict[str, Any], dt: float) -> PulseAccumulator:
    """Build the accumulator from vehicle.yaml (thrusters.t_min_s, f_max_n)."""
    thrusters = vehicle["thrusters"]
    return PulseAccumulator(float(thrusters["t_min_s"]), float(thrusters["f_max_n"]), dt, np.zeros(len(thrusters["list"])))


def fire(acc: PulseAccumulator, on_time_cmd: FloatArray, quiet: bool) -> FloatArray:
    """Add the commanded on-times and return the on-times fired this step."""
    acc.accumulated = acc.accumulated + np.asarray(on_time_cmd, dtype=float)
    if quiet:
        return np.zeros_like(acc.accumulated)
    fired = np.where(acc.accumulated >= acc.t_min, np.minimum(acc.accumulated, acc.dt), 0.0)
    acc.accumulated = acc.accumulated - fired
    acc.pulses += int(np.count_nonzero(fired))
    return fired


def apply(acc: PulseAccumulator, allocator: Allocator, command: ThrusterCommand, quiet: bool = False) -> ThrusterCommand:
    """Return the command the thrusters actually execute this step, with its achieved wrench."""
    commanded = np.concatenate((command.achieved.force_A, command.achieved.torque_A)) - command.residual
    fired = fire(acc, command.on_time_s, quiet)
    thrust = fired / acc.dt * acc.f_max
    achieved = allocator.b_matrix @ thrust
    return ThrusterCommand(command.t, thrust, fired, Wrench(command.t, achieved[:3], achieved[3:]), achieved - commanded)
