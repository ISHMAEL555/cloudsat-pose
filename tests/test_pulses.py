"""Tests of the pulse accumulator: impulse conserved to one pulse, nothing shorter than t_min."""

import numpy as np
import pytest

from gnc import allocation, config, pulses
from gnc.types import Wrench

CONFIGS = config.load_configs()
DT = 0.1


def accumulator() -> pulses.PulseAccumulator:
    return pulses.from_config(CONFIGS.vehicle, DT)


def test_configured_minimum_on_time() -> None:
    assert accumulator().t_min == pytest.approx(0.020)


def test_never_fires_below_t_min_and_conserves_impulse() -> None:
    acc = accumulator()
    rng = np.random.default_rng(0)
    commanded = rng.uniform(0.0, 0.006, (5000, 12)) * (rng.random((5000, 12)) < 0.7)  # on-times up to 6 ms per step
    fired = np.array([pulses.fire(acc, c, False) for c in commanded])
    nonzero = fired[fired > 0.0]
    assert nonzero.min() >= acc.t_min - 1e-15
    assert fired.max() <= DT + 1e-15
    gap = commanded.sum(axis=0) - fired.sum(axis=0)
    assert np.all(gap >= -1e-12) and np.all(gap < acc.t_min)  # what has not fired yet is still accumulating
    assert gap == pytest.approx(acc.accumulated)


def test_long_commands_pass_through_and_saturate_at_the_step() -> None:
    acc = accumulator()
    assert pulses.fire(acc, np.full(12, 0.05), False) == pytest.approx(np.full(12, 0.05))
    over = pulses.fire(acc, np.full(12, 0.15), False)  # more than one step: capped, the rest carried
    assert over == pytest.approx(np.full(12, DT)) and acc.accumulated == pytest.approx(np.full(12, 0.05))


def test_quiet_window_holds_every_thruster_off_and_keeps_accumulating() -> None:
    acc = accumulator()
    for _ in range(10):
        assert not pulses.fire(acc, np.full(12, 0.01), True).any()
    assert acc.accumulated == pytest.approx(np.full(12, 0.1))
    assert pulses.fire(acc, np.zeros(12), False) == pytest.approx(np.full(12, DT))


def test_apply_reports_the_pulsed_wrench_and_its_residual() -> None:
    allocator = allocation.from_config(CONFIGS.vehicle, CONFIGS.gnc["allocation"])
    acc = accumulator()
    wrench = Wrench(0.0, np.array([0.05, 0.0, 0.0]), np.zeros(3))  # 50 mN: 5 ms on-time per step on two thrusters
    command = allocation.allocate(allocator, wrench, DT)
    total = np.zeros(6)
    for _ in range(40):
        pulsed = pulses.apply(acc, allocator, command)
        total += np.concatenate((pulsed.achieved.force_A, pulsed.achieved.torque_A)) * DT
        assert pulsed.achieved.force_A == pytest.approx(allocator.b_matrix[:3] @ pulsed.thrust_n)
        assert pulsed.residual == pytest.approx(np.concatenate((pulsed.achieved.force_A, pulsed.achieved.torque_A)) - np.r_[wrench.force_A, wrench.torque_A], abs=1e-6)
    assert total[:3] == pytest.approx(40 * DT * wrench.force_A, abs=0.020 * 2 * 1.0)  # within one pulse per thruster
    assert np.abs(total[3:]).max() < 1e-6
