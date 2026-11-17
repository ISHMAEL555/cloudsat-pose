"""Tests for the thruster allocation (GNC-CTL-02 and the abort burn authority)."""

import itertools

import numpy as np
import pytest
from scipy.optimize import linprog

from gnc import allocation, config

CONFIGS = config.load_configs()
ALLOCATOR = allocation.from_config(CONFIGS.vehicle, CONFIGS.gnc["allocation"])
MASS = CONFIGS.vehicle["mass_kg"]


def admissible_wrench(rng: np.random.Generator) -> np.ndarray:
    """Return B f for a random f inside the box, so the wrench is reproducible exactly."""
    return ALLOCATOR.b_matrix @ rng.uniform(0.0, 0.6, ALLOCATOR.count)


def test_configuration_matrix_has_full_rank() -> None:
    assert np.linalg.matrix_rank(ALLOCATOR.b_matrix) == 6


def test_admissible_wrenches_are_reproduced_with_minimum_fuel() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        wrench = admissible_wrench(rng)
        thrust = allocation.solve(ALLOCATOR, wrench)
        assert np.all(thrust >= 0.0) and np.all(thrust <= ALLOCATOR.f_max)
        assert ALLOCATOR.b_matrix @ thrust == pytest.approx(wrench, abs=1e-6)
        lp = linprog(np.ones(ALLOCATOR.count), A_eq=ALLOCATOR.b_matrix, b_eq=wrench, bounds=(0.0, ALLOCATOR.f_max), method="highs")
        assert lp.success
        assert thrust.sum() == pytest.approx(lp.fun, abs=2e-3)


def test_pure_force_and_pure_torque_pairs() -> None:
    thrust = allocation.solve(ALLOCATOR, np.array([2.0, 0, 0, 0, 0, 0]))
    assert thrust[:2] == pytest.approx([1.0, 1.0], abs=1e-6) and thrust[2:].sum() == pytest.approx(0.0, abs=1e-6)
    thrust = allocation.solve(ALLOCATOR, np.array([0, 0, 0, 0, 0, -1.0]))
    assert thrust.sum() == pytest.approx(2.0, abs=1e-6)
    assert ALLOCATOR.b_matrix @ thrust == pytest.approx([0, 0, 0, 0, 0, -1.0], abs=1e-6)


def test_torque_is_kept_before_force_outside_the_admissible_set() -> None:
    wrench = np.array([5.0, 0.0, 0.0, 0.0, 0.0, 0.8])
    achieved = ALLOCATOR.b_matrix @ allocation.solve(ALLOCATOR, wrench)
    assert abs(achieved[5] - 0.8) < abs(achieved[0] - 5.0)
    assert achieved[5] > 0.7  # the x pair serves both; the torque weight keeps most of the torque
    assert achieved[0] < 2.0


def test_solution_is_deterministic() -> None:
    wrench = admissible_wrench(np.random.default_rng(5))
    assert allocation.solve(ALLOCATOR, wrench) == pytest.approx(allocation.solve(ALLOCATOR, wrench), abs=0.0)


def test_abort_acceleration_is_attainable_in_every_direction_with_torque_reserve() -> None:
    a_abort = CONFIGS.gnc["abort"]["a_abort_m_s2"]
    worst = np.inf
    for direction in itertools.product((-1.0, 0.0, 1.0), repeat=3):
        if not any(direction):
            continue
        worst = min(worst, allocation.max_acceleration(ALLOCATOR, MASS, np.array(direction), torque_reserve=0.2))
    assert worst >= a_abort
    assert worst == pytest.approx(0.0107, abs=5e-4)


def test_allocate_reports_on_times_and_residual() -> None:
    from gnc.types import Wrench

    command = allocation.allocate(ALLOCATOR, Wrench(1.0, np.array([1.0, 0, 0]), np.zeros(3)), dt=0.1)
    assert command.on_time_s == pytest.approx(command.thrust_n / ALLOCATOR.f_max * 0.1)
    assert command.residual == pytest.approx(np.zeros(6), abs=1e-6)
    assert command.achieved.force_A == pytest.approx([1.0, 0, 0], abs=1e-6)
