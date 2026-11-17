"""Thruster allocation by bounded least squares (docs/gnc_7a_design.md, section 6).

    min_f || W (B f - w) ||^2 + lambda (1^T f)^2 + mu ||f||^2    s.t.  0 <= f <= f_max

Since f >= 0, 1^T f is the total thrust, so lambda picks the minimum-fuel solution among those that
reproduce the wrench, and mu makes the problem strictly convex.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import lsq_linear

from gnc.types import ThrusterCommand, Wrench

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Allocator:
    """The configuration matrix and the weights of one vehicle."""

    b_matrix: FloatArray
    f_max: float
    weights: FloatArray
    fuel_penalty: float
    uniqueness_penalty: float

    @property
    def count(self) -> int:
        """Return the number of thrusters."""
        return self.b_matrix.shape[1]


def configuration_matrix(positions: FloatArray, directions: FloatArray) -> FloatArray:
    """Return B (6 x n): forces on top, torques p x d below."""
    return np.vstack((directions.T, np.cross(positions, directions).T))


def from_config(vehicle: dict[str, Any], allocation: dict[str, Any]) -> Allocator:
    """Build the allocator from the vehicle and gnc configs."""
    thrusters = vehicle["thrusters"]["list"]
    positions = np.array([t["position_A_m"] for t in thrusters], dtype=float)
    directions = np.array([t["direction_A"] for t in thrusters], dtype=float)
    weights = np.array([allocation["force_weight"]] * 3 + [allocation["torque_weight"]] * 3, dtype=float)
    return Allocator(
        configuration_matrix(positions, directions),
        float(vehicle["thrusters"]["f_max_n"]),
        weights,
        float(allocation["fuel_penalty"]),
        float(allocation["uniqueness_penalty"]),
    )


def stacked_system(allocator: Allocator, wrench: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return (A, b) of the least-squares problem with the two penalties as extra rows."""
    count = allocator.count
    a_matrix = np.vstack(
        (
            allocator.weights[:, None] * allocator.b_matrix,
            np.sqrt(allocator.fuel_penalty) * np.ones((1, count)),
            np.sqrt(allocator.uniqueness_penalty) * np.eye(count),
        )
    )
    b_vector = np.concatenate((allocator.weights * wrench, np.zeros(1 + count)))
    return a_matrix, b_vector


def solve(allocator: Allocator, wrench: FloatArray) -> FloatArray:
    """Return the thrust vector for a wrench (force_A, torque_A)."""
    a_matrix, b_vector = stacked_system(allocator, wrench)
    result = lsq_linear(a_matrix, b_vector, bounds=(0.0, allocator.f_max), method="bvls", tol=1e-12)
    return np.clip(result.x, 0.0, allocator.f_max)


def allocate(allocator: Allocator, wrench: Wrench, dt: float) -> ThrusterCommand:
    """Allocate a wrench for one control step and report what was achieved."""
    commanded = np.concatenate((wrench.force_A, wrench.torque_A))
    thrust = solve_with_fixed(allocator, commanded) if isinstance(allocator, FaultyAllocator) else solve(allocator, commanded)
    achieved = allocator.b_matrix @ thrust
    return ThrusterCommand(
        wrench.t,
        thrust,
        thrust / allocator.f_max * dt,
        Wrench(wrench.t, achieved[:3], achieved[3:]),
        achieved - commanded,
    )


def with_fault(allocator: Allocator, index: int, thrust_n: float) -> Allocator:
    """Return the allocator after FDIR isolated a fault (7d note 4.5): thruster `index` delivers a fixed
    thrust (0 when stuck off, f_max when stuck on). Its column is removed from the problem, and its fixed
    force and torque are subtracted from every wrench, so the other thrusters cancel a stuck-on one."""
    return FaultyAllocator(allocator.b_matrix, allocator.f_max, allocator.weights, allocator.fuel_penalty,
                           allocator.uniqueness_penalty, int(index), float(thrust_n))


@dataclass(frozen=True)
class FaultyAllocator(Allocator):
    """An allocator with one thruster fixed at a known thrust."""

    fixed_index: int = -1
    fixed_thrust: float = 0.0


def solve_with_fixed(allocator: FaultyAllocator, wrench: FloatArray) -> FloatArray:
    """Return the thrust vector with the fixed thruster at its thrust and the others allocated around it."""
    keep = np.arange(allocator.count) != allocator.fixed_index
    reduced = Allocator(allocator.b_matrix[:, keep], allocator.f_max, allocator.weights, allocator.fuel_penalty, allocator.uniqueness_penalty)
    thrust = np.zeros(allocator.count)
    thrust[keep] = solve(reduced, wrench - allocator.b_matrix[:, allocator.fixed_index] * allocator.fixed_thrust)
    thrust[allocator.fixed_index] = allocator.fixed_thrust
    return thrust


def max_acceleration(allocator: Allocator, mass: float, direction: FloatArray, torque_reserve: float) -> float:
    """Return the largest acceleration along a direction with a torque reserve kept on every axis.

    Found by bisection on the magnitude: feasible when every sign combination of the reserve
    torque is reproduced with the force to 1e-6 (the fuel penalty leaves residuals of order 1e-7).
    """
    direction = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
    low, high = 0.0, 2.0 * allocator.f_max * allocator.count / mass
    for _ in range(40):
        mid = 0.5 * (low + high)
        feasible = True
        for sign in signs:
            wrench = np.concatenate((mass * mid * direction, torque_reserve * sign))
            if np.linalg.norm(allocator.b_matrix @ solve(allocator, wrench) - wrench) > 1e-6:
                feasible = False
                break
        low, high = (mid, high) if feasible else (low, mid)
    return low


def healthy_matrix(allocator: Allocator) -> FloatArray:
    """Return the configuration matrix of the thrusters FDIR has not valved off (7d note 20)."""
    if isinstance(allocator, FaultyAllocator) and allocator.fixed_thrust == 0.0:
        return np.delete(allocator.b_matrix, allocator.fixed_index, axis=1)
    return allocator.b_matrix


def force_feasible(b_matrix: FloatArray, force_A: FloatArray) -> bool:
    """Return whether non-negative thrusts give a force along `force_A` with zero torque (7d notes 19, 20).

    A linear program (scipy HiGHS) on a 0.01 N force: feasibility is scale-free, only the direction counts.
    """
    from scipy.optimize import linprog  # noqa: PLC0415

    norm = float(np.linalg.norm(force_A))
    if norm == 0.0:
        return True
    target = np.concatenate((0.01 * np.asarray(force_A, dtype=float) / norm, np.zeros(3)))
    count = b_matrix.shape[1]
    return bool(linprog(np.ones(count), A_eq=b_matrix, b_eq=target, bounds=[(0.0, None)] * count, method="highs").status == 0)
