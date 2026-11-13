"""Tests for the MPC guidance."""

import numpy as np
import pytest

from gnc import config, cw, guidance
from gnc.types import Mode, ModeState, NavEstimate

CONFIGS = config.load_configs()
N = config.mean_motion(CONFIGS.scenario)


def problem() -> guidance.MpcProblem:
    return guidance.from_config(CONFIGS.gnc, CONFIGS.scenario, N)


def nav(t: float, rho: np.ndarray, v: np.ndarray) -> NavEstimate:
    return NavEstimate(t, np.asarray(rho, float), np.asarray(v, float), np.array([1.0, 0, 0, 0]), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3), None, True, 0.0)


def mode(name: Mode) -> ModeState:
    return ModeState(0.0, name, 0.0, "")


def test_glideslope_reference_runs_to_the_hold_point() -> None:
    mpc = problem()
    positions, velocities = guidance.glideslope_reference(mpc, np.array([0.0, -100.0, 0.0]), Mode.APPROACH)
    assert positions[0] == pytest.approx([0.0, -100.0, 0.0])
    assert np.linalg.norm(velocities[0]) == pytest.approx(0.1)
    assert positions[-1, 1] > -100.0
    assert np.all(np.diff(np.linalg.norm(positions - mpc.rho_hold, axis=1)) <= 0.0)
    hold_positions, hold_velocities = guidance.glideslope_reference(mpc, np.array([1.0, -14.0, 0.0]), Mode.HOLD)
    assert np.all(hold_positions == mpc.rho_hold) and np.all(hold_velocities == 0.0)


def test_predicted_trajectory_satisfies_the_constraints_on_the_nominal_start() -> None:
    mpc = problem()
    command = guidance.plan(mpc, nav(0.0, [0.0, -100.0, 0.0], [0.0, 0.0, 0.0]), mode(Mode.APPROACH))
    assert command.status.startswith("solved")
    assert command.slack_max < 1e-6
    assert mpc.last_states is not None
    assert guidance.constraint_violation(mpc, mpc.last_states) < 1e-6
    # the dynamics constraint holds between consecutive predicted states
    for k in range(mpc.horizon):
        predicted = mpc.phi @ mpc.last_states[k] + mpc.gamma @ mpc.last_inputs[k]
        assert predicted == pytest.approx(mpc.last_states[k + 1], abs=1e-6)
    assert np.all(np.abs(mpc.last_inputs) <= mpc.u_max + 1e-9)
    assert np.all(np.abs(command.u_H) <= mpc.u_max + 1e-9)  # the bound is per axis


def test_keep_out_plane_is_tangent_and_outside_the_sphere() -> None:
    mpc = problem()
    positions = np.array([[0.0, -20.0, 0.0], [1.0, -12.0, 2.0]])
    normals = guidance.normals_from(positions)
    assert np.linalg.norm(normals, axis=1) == pytest.approx([1.0, 1.0])
    # any point satisfying n . rho >= r_ko + margin lies outside the sphere of radius r_ko
    rng = np.random.default_rng(0)
    for _ in range(1000):
        point = rng.normal(size=3) * 20.0
        if normals[1] @ point >= mpc.keep_out:
            assert np.linalg.norm(point) >= mpc.keep_out


def test_reference_inside_the_sphere_is_stopped_at_the_plane_with_slack() -> None:
    mpc = problem()
    mpc.rho_hold = np.array([0.0, -3.0, 0.0])  # inside the keep-out, so unreachable
    command = guidance.plan(mpc, nav(0.0, [0.0, -9.0, 0.0], [0.0, 0.0, 0.0]), mode(Mode.HOLD))
    assert command.status.startswith("solved")
    assert mpc.last_states is not None
    assert np.linalg.norm(mpc.last_states[1:, :3], axis=1).min() >= mpc.keep_out - 1e-3 - command.slack_max
    assert command.slack_max > 0.0  # the hold itself is inside the sphere


def test_closed_loop_without_constraints_reaches_the_hold() -> None:
    mpc = problem()
    mpc.constraints_enabled = False
    xi = np.array([0.0, -100.0, 0.0, 0.0, 0.0, 0.0])
    first_solution_time = None
    for step in range(2400):
        command = guidance.plan(mpc, nav(float(step), xi[:3], xi[3:]), mode(Mode.APPROACH))
        if first_solution_time is None:
            first_solution_time = command.solve_time_s
        xi = cw.cw_step(N, xi, command.u_H, 1.0)
    assert np.linalg.norm(xi[:3] - mpc.rho_hold) < 0.5
    assert np.linalg.norm(xi[3:]) < 0.02
    assert first_solution_time is not None and first_solution_time < 0.5


def test_warm_start_gives_the_same_solution() -> None:
    mpc = problem()
    estimate = nav(0.0, [0.5, -60.0, -0.5], [0.0, 0.05, 0.0])
    first = guidance.plan(mpc, estimate, mode(Mode.APPROACH))
    second = guidance.plan(mpc, estimate, mode(Mode.APPROACH))
    assert second.u_H == pytest.approx(first.u_H, abs=1e-6)
