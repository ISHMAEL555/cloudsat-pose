"""MPC guidance on the CW model with OSQP (docs/gnc_7a_design.md, section 7).

Variables z = [xi_0 .. xi_N (6 each), u_0 .. u_{N-1} (3 each), s_0 .. s_N (1 each)].
Constraints: dynamics, initial state, input and speed bounds, the corridor pyramid, the keep-out
tangent half-plane, and s >= 0. The QP structure is built once; each solve updates the reference
(q), the initial state (l, u) and the keep-out normals (values of A), and warm starts OSQP.
"""

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import osqp
import scipy.sparse as sp
from numpy.typing import NDArray

from gnc.cw import cw_input_matrix, cw_stm
from gnc.types import GuidanceCommand, Mode, ModeState, NavEstimate

FloatArray = NDArray[np.float64]


@dataclass
class QpStructure:
    """The fixed sparse structure of the QP and the slots that change between solves."""

    p_matrix: sp.csc_matrix
    a_matrix: sp.csc_matrix
    lower: FloatArray
    upper: FloatArray
    weights: FloatArray
    keep_out_rows: FloatArray
    keep_out_positions: NDArray[np.int64]
    corridor_rows: NDArray[np.int64]
    solver: Any


@dataclass
class MpcProblem:
    """The MPC data, the built QP, and the last solution for warm starts and re-linearisation."""

    n: float
    dt: float
    horizon: int
    phi: FloatArray
    gamma: FloatArray
    q_state: FloatArray
    r_input: float
    terminal_scale: float
    slack_cost: float
    u_max: float
    v_lim: float
    tan_corridor: float
    keep_out: float
    passes: int
    relinearise_cos: float
    osqp_settings: dict[str, Any]
    rho_hold: FloatArray
    glide_v_max: float
    glide_tau: float
    structure: QpStructure | None = None
    constraints_enabled: bool = True
    last_states: FloatArray | None = None
    last_inputs: FloatArray | None = None
    last_solution: FloatArray | None = field(default=None)

    @property
    def sizes(self) -> tuple[int, int, int]:
        """Return (state variables, input variables, slack variables)."""
        return 6 * (self.horizon + 1), 3 * self.horizon, self.horizon + 1


def from_config(gnc: dict[str, Any], scenario: dict[str, Any], n: float) -> MpcProblem:
    """Build the MPC problem from the configs; the QP itself is built on the first solve."""
    g = gnc["guidance"]
    dt = 1.0 / gnc["rates"]["guidance_hz"]
    constraints = scenario["constraints"]
    return MpcProblem(
        n=n,
        dt=dt,
        horizon=int(g["horizon_steps"]),
        phi=cw_stm(n, dt),
        gamma=cw_input_matrix(n, dt),
        q_state=np.array([g["weight_position"]] * 3 + [g["weight_velocity"]] * 3, dtype=float),
        r_input=float(g["weight_input"]),
        terminal_scale=float(g["terminal_scale"]),
        slack_cost=float(g["slack_cost"]),
        u_max=float(g["u_max_m_s2"]),
        v_lim=float(g["v_lim_m_s"]),
        tan_corridor=float(np.tan(np.deg2rad(constraints["corridor_half_angle_deg"]))),
        keep_out=float(constraints["keep_out_radius_m"] + g["keep_out_margin_m"]),
        passes=int(g["relinearise_passes"]),
        relinearise_cos=float(np.cos(np.deg2rad(g["relinearise_angle_deg"]))),
        osqp_settings=dict(g["osqp"]),
        rho_hold=np.asarray(scenario["hold"]["rho_hold_H_m"], dtype=float),
        glide_v_max=float(g["glideslope"]["v_max_m_s"]),
        glide_tau=float(g["glideslope"]["tau_s"]),
    )


def glideslope_reference(problem: MpcProblem, rho_H: FloatArray, mode: Mode) -> tuple[FloatArray, FloatArray]:
    """Return the reference positions and velocities over the horizon, shapes (N + 1, 3).

    The reference runs along the line from the current position to the hold point, so it is
    reachable, with the range rate -min(v_max, distance / tau). In HOLD it is the hold point.
    """
    steps = problem.horizon + 1
    if mode == Mode.HOLD:
        return np.tile(problem.rho_hold, (steps, 1)), np.zeros((steps, 3))
    offset = rho_H - problem.rho_hold
    distance = np.linalg.norm(offset)
    direction = offset / distance if distance > 1e-9 else np.zeros(3)
    positions = np.empty((steps, 3))
    velocities = np.empty((steps, 3))
    for k in range(steps):
        speed = min(problem.glide_v_max, distance / problem.glide_tau)
        positions[k] = problem.rho_hold + direction * distance
        velocities[k] = -direction * speed
        distance = max(0.0, distance - speed * problem.dt)
    return positions, velocities


def build_structure(problem: MpcProblem) -> QpStructure:
    """Build P, the sparse A with placeholder normals, and the bound vectors, then set up OSQP."""
    n_x, n_u, n_s = problem.sizes
    horizon = problem.horizon
    total = n_x + n_u + n_s
    weights = np.tile(problem.q_state, horizon + 1)
    weights[-6:] *= problem.terminal_scale
    p_diag = np.concatenate((weights, np.full(n_u, problem.r_input), np.zeros(n_s)))
    p_matrix = sp.diags(2.0 * p_diag, format="csc")

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    lower: list[float] = []
    upper: list[float] = []
    row = 0

    def entry(col: int, val: float) -> None:
        rows.append(row)
        cols.append(col)
        vals.append(val)

    def finish(lo: float, hi: float) -> None:
        nonlocal row
        lower.append(lo)
        upper.append(hi)
        row += 1

    for i in range(6):  # initial state, bounds filled per solve
        entry(i, 1.0)
        finish(0.0, 0.0)
    for k in range(horizon):  # dynamics
        for i in range(6):
            entry(6 * (k + 1) + i, 1.0)
            for j in range(6):
                if problem.phi[i, j] != 0.0:
                    entry(6 * k + j, -problem.phi[i, j])
            for j in range(3):
                if problem.gamma[i, j] != 0.0:
                    entry(n_x + 3 * k + j, -problem.gamma[i, j])
            finish(0.0, 0.0)
    for k in range(horizon):  # input bounds
        for i in range(3):
            entry(n_x + 3 * k + i, 1.0)
            finish(-problem.u_max, problem.u_max)
    for k in range(1, horizon + 1):  # speed bounds, soft (7b): v - s <= v_lim and v + s >= -v_lim
        for i in range(3):
            # Hard bounds made the QP infeasible whenever the velocity estimate exceeded v_lim by more
            # than u_max dt (7b, a back-lit estimate of 0.17 m/s); with the step's slack it stays feasible.
            entry(6 * k + 3 + i, 1.0)
            entry(n_x + n_u + k, -1.0)
            finish(-np.inf, problem.v_lim)
            entry(6 * k + 3 + i, 1.0)
            entry(n_x + n_u + k, 1.0)
            finish(-problem.v_lim, np.inf)
    corridor_rows: list[int] = []
    for k in range(1, horizon + 1):  # corridor: (+/- x or z) + y tan - s <= 0
        for axis in (0, 2):
            for sign in (1.0, -1.0):
                corridor_rows.append(row)
                entry(6 * k + axis, sign)
                entry(6 * k + 1, problem.tan_corridor)
                entry(n_x + n_u + k, -1.0)
                finish(-np.inf, 0.0)
    keep_out_rows = np.empty(horizon + 1, dtype=int)
    keep_out_rows[0] = -1
    for k in range(1, horizon + 1):  # keep-out: n . rho + s >= r_ko + margin, normals filled per solve
        keep_out_rows[k] = row
        for i in range(3):
            entry(6 * k + i, 1.0)
        entry(n_x + n_u + k, 1.0)
        finish(problem.keep_out, np.inf)
    for k in range(horizon + 1):  # slack >= 0
        entry(n_x + n_u + k, 1.0)
        finish(0.0, np.inf)

    a_matrix = sp.csc_matrix((vals, (rows, cols)), shape=(row, total))
    positions = np.empty((horizon + 1, 3), dtype=np.int64)
    positions[0] = -1
    for k in range(1, horizon + 1):
        for i in range(3):
            col = 6 * k + i
            span = slice(a_matrix.indptr[col], a_matrix.indptr[col + 1])
            positions[k, i] = a_matrix.indptr[col] + int(np.flatnonzero(a_matrix.indices[span] == keep_out_rows[k])[0])
    solver = osqp.OSQP()
    solver.setup(P=p_matrix, q=np.zeros(total), A=a_matrix, l=np.array(lower), u=np.array(upper), verbose=False, polishing=True, warm_starting=True, **problem.osqp_settings)
    return QpStructure(p_matrix, a_matrix, np.array(lower), np.array(upper), weights, keep_out_rows, positions, np.array(corridor_rows), solver)


def ensure_built(problem: MpcProblem) -> QpStructure:
    """Build the QP structure on first use."""
    if problem.structure is None:
        problem.structure = build_structure(problem)
    return problem.structure


def unpack(problem: MpcProblem, solution: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return (states (N + 1, 6), inputs (N, 3), slacks (N + 1,)) from the solution vector."""
    n_x, n_u, _ = problem.sizes
    states = solution[:n_x].reshape(problem.horizon + 1, 6)
    inputs = solution[n_x : n_x + n_u].reshape(problem.horizon, 3)
    return states, inputs, solution[n_x + n_u :]


def linearisation_points(problem: MpcProblem, xi0: FloatArray) -> FloatArray:
    """Return the predicted positions for the keep-out normals: the shifted last solution or free drift."""
    steps = problem.horizon + 1
    if problem.last_states is not None:
        shifted = np.vstack((problem.last_states[1:], problem.last_states[-1:]))
        return shifted[:, :3]
    positions = np.empty((steps, 3))
    xi = xi0.copy()
    for k in range(steps):
        positions[k] = xi[:3]
        xi = problem.phi @ xi
    return positions


def normals_from(positions: FloatArray) -> FloatArray:
    """Return unit normals pointing from the target to each predicted position."""
    norms = np.linalg.norm(positions, axis=1, keepdims=True)
    return positions / np.maximum(norms, 1e-9)


def solve_once(problem: MpcProblem, xi0: FloatArray, ref_pos: FloatArray, ref_vel: FloatArray, normals: FloatArray) -> tuple[FloatArray, str]:
    """Update the QP values and solve; return the solution vector and the OSQP status."""
    structure = ensure_built(problem)
    n_x, n_u, n_s = problem.sizes
    reference = np.concatenate((ref_pos, ref_vel), axis=1).ravel()
    q_vector = np.concatenate((-2.0 * structure.weights * reference, np.zeros(n_u), np.full(n_s, problem.slack_cost)))
    lower = structure.lower.copy()
    upper = structure.upper.copy()
    lower[:6] = xi0
    upper[:6] = xi0
    if not problem.constraints_enabled:  # tests only: relax the corridor and keep-out rows
        upper[structure.corridor_rows] = np.inf
        lower[structure.keep_out_rows[1:]] = -np.inf
    data = structure.a_matrix.data.copy()
    data[structure.keep_out_positions[1:].ravel()] = normals[1:].ravel()
    structure.solver.update(q=q_vector, l=lower, u=upper, Ax=data)
    if problem.last_solution is not None:
        structure.solver.warm_start(x=problem.last_solution)
    result = structure.solver.solve(raise_error=False)
    status = str(result.info.status)
    if result.x is None or np.any(np.isnan(result.x)):
        raise RuntimeError(f"OSQP returned no solution: {status}")
    return np.asarray(result.x, dtype=float), status


SOLVED = "solved"


def solve_passes(problem: MpcProblem, xi0: FloatArray, ref_pos: FloatArray, ref_vel: FloatArray) -> tuple[FloatArray, str]:
    """Solve with the keep-out re-linearisation passes; stop at the first pass that is not solved."""
    normals = normals_from(linearisation_points(problem, xi0))
    status = "unsolved"
    solution = np.zeros(sum(problem.sizes))
    for _ in range(max(1, problem.passes)):
        solution, status = solve_once(problem, xi0, ref_pos, ref_vel, normals)
        if status != SOLVED:
            break
        states, _, _ = unpack(problem, solution)
        new_normals = normals_from(states[:, :3])
        agreement = np.einsum("ij,ij->i", normals[1:], new_normals[1:]).min()
        normals = new_normals
        if agreement >= problem.relinearise_cos:
            break
    return solution, status


def plan(problem: MpcProblem, nav: NavEstimate, mode: ModeState) -> GuidanceCommand:
    """Return the first input of the MPC for the current estimate and mode.

    Only a solved QP is used (7b finding: an infeasible iterate gave 2e9 m/s^2 and, used as the
    warm start, kept the solver failing). Otherwise the warm start is dropped and the QP solved once
    from cold; if that fails too, the previous valid plan's next input is held (zero without one) and
    the status says "fallback". The input is clipped to u_max as a last guard.
    """
    start = time.perf_counter()
    xi0 = np.concatenate((nav.rho_H, nav.v_H))
    ref_pos, ref_vel = glideslope_reference(problem, nav.rho_H, mode.mode)
    solution, status = solve_passes(problem, xi0, ref_pos, ref_vel)
    if status != SOLVED:
        previous_inputs = problem.last_inputs
        reset(problem)
        solution, retry = solve_passes(problem, xi0, ref_pos, ref_vel)
        if retry != SOLVED:
            u0 = previous_inputs[1].copy() if previous_inputs is not None and len(previous_inputs) > 1 else np.zeros(3)
            u0 = np.clip(u0, -problem.u_max, problem.u_max)
            reset(problem)
            return GuidanceCommand(nav.t, u0, ref_pos[0].copy(), ref_vel[0].copy(), float("nan"), time.perf_counter() - start, f"fallback: {status}; {retry}")
        status = f"cold restart after {status}"
    states, inputs, slacks = unpack(problem, solution)
    problem.last_states, problem.last_inputs, problem.last_solution = states, inputs, solution
    u0 = np.clip(inputs[0], -problem.u_max, problem.u_max)
    return GuidanceCommand(nav.t, u0, ref_pos[0].copy(), ref_vel[0].copy(), float(slacks.max()), time.perf_counter() - start, status)


def reset(problem: MpcProblem) -> None:
    """Forget the last solution, for example after a mode change."""
    problem.last_states = problem.last_inputs = problem.last_solution = None
    if problem.structure is not None:
        problem.structure.solver.warm_start(x=np.zeros(sum(problem.sizes)))


def constraint_violation(problem: MpcProblem, states: FloatArray) -> float:
    """Return the largest corridor or keep-out violation of a predicted trajectory, in metres."""
    rho = states[1:, :3]
    corridor = np.maximum(np.abs(rho[:, 0]), np.abs(rho[:, 2])) + rho[:, 1] * problem.tan_corridor
    keep_out = problem.keep_out - np.linalg.norm(rho, axis=1)
    return float(max(corridor.max(), keep_out.max(), 0.0))
