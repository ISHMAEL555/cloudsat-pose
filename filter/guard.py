"""Start-up check and restart logic for the filter, numpy only.

The filter trusts its first pose, so a gross first pose would lock it out: the gate would reject every
good measurement after it. So it starts only from solutions that agree with each other, and it goes
back to that check after a run of gate rejections.

Three consecutive solutions agree if the first two, extrapolated with constant omega and constant
velocity, predict the third within the limits. Errors that persist with the same value also agree, so
this check cannot catch them. The restart is what recovers from those.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from filter import mekf

FloatArray = NDArray[np.float64]

STARTUP_FRAMES = 3


@dataclass(frozen=True)
class GuardSettings:
    """The limits of the agreement check, and the gate rejections in a row that force a restart."""

    attitude_deg: float = 10.0
    position_m: float = 0.3
    restart_after: int = 10


@dataclass(frozen=True)
class GuardEvent:
    """One start of the filter: why, when it began searching, and when the check passed."""

    reason: str
    searching_from_frame: int
    searching_from_s: float
    started_frame: int
    started_s: float


def prediction_errors(betas: FloatArray, positions: FloatArray, times: FloatArray) -> tuple[float, float]:
    """Return how far the first two solutions miss the third: the angle in radians, the distance in metres."""
    first_dt, second_dt = times[1] - times[0], times[2] - times[1]
    omega = mekf.attitude_error(betas[1], betas[0]) / first_dt
    predicted_beta = mekf.apply_rotation(betas[1], omega * second_dt)
    predicted_r = positions[1] + (positions[1] - positions[0]) / first_dt * second_dt
    angle = np.linalg.norm(mekf.attitude_error(betas[2], predicted_beta))
    return float(angle), float(np.linalg.norm(positions[2] - predicted_r))


def solutions_agree(betas: FloatArray, positions: FloatArray, times: FloatArray, settings: GuardSettings) -> bool:
    """Return whether three consecutive solutions pass the agreement check."""
    angle, distance = prediction_errors(betas, positions, times)
    return bool(angle <= np.deg2rad(settings.attitude_deg) and distance <= settings.position_m)


class StartupCheck:
    """Watches the solutions frame by frame until three consecutive ones agree."""

    def __init__(self, settings: GuardSettings) -> None:
        self.settings = settings
        self.reset()

    def reset(self) -> None:
        """Forget every solution seen so far."""
        self.betas: list[FloatArray] = []
        self.positions: list[FloatArray] = []
        self.times: list[float] = []

    def add(self, time: float, beta: FloatArray | None, r: FloatArray | None) -> bool:
        """Take one frame, with None for an unsolved frame, which breaks the run; return whether the check passed."""
        if beta is None:
            self.reset()
            return False
        self.betas.append(beta)
        self.positions.append(r)
        self.times.append(time)
        if len(self.times) < STARTUP_FRAMES:
            return False
        self.betas, self.positions, self.times = self.betas[-3:], self.positions[-3:], self.times[-3:]
        return solutions_agree(np.array(self.betas), np.array(self.positions), np.array(self.times), self.settings)


class RejectionCounter:
    """Counts the gate rejections in a row."""

    def __init__(self, restart_after: int) -> None:
        self.restart_after = restart_after
        self.in_a_row = 0

    def record(self, accepted: bool) -> bool:
        """Take the result of one offered measurement; return whether the filter must restart."""
        self.in_a_row = 0 if accepted else self.in_a_row + 1
        return self.in_a_row >= self.restart_after
