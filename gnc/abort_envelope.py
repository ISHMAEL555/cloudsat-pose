"""The abort envelope of design note section 9.1: closed-form worst-case sweep and the figure.

    .venv/bin/python -m gnc.abort_envelope          # prints the tables, writes docs/figures/gnc_abort_envelope.png

The sweep: every trigger (approach ranges at the glideslope closing speed, corridor centre and
edges; HOLD with the box speed in seven directions), advanced by the detection delay, a finite
burn at a_abort with exact CW propagation, then the post-burn velocity error at all 27 corners of
the +/- e_total cube, then free drift for the safety horizon. e_total = eps_v + the accelerometer
budget at the largest burn.
"""

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gnc import sensors
from gnc.config import Configs, load_configs, mean_motion
from gnc.cw import cw_input_matrix, cw_stm

FloatArray = NDArray[np.float64]
ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Envelope:
    """The sweep's worst cases for one design."""

    min_distance: float
    worst_trigger: str
    smallest_drift_away: float
    max_delta_v: float
    max_burn_s: float
    e_total: float
    rule_ok: bool


def triggers(configs: Configs, n: float) -> list[tuple[str, FloatArray]]:
    """Return the named trigger states xi = (rho_H, v_H), after the detection delay."""
    scenario, gnc = configs.scenario, configs.gnc
    hold = np.asarray(scenario["hold"]["rho_hold_H_m"], dtype=float)
    range_hold = float(np.linalg.norm(hold))
    glide = gnc["guidance"]["glideslope"]
    cone = np.tan(np.deg2rad(scenario["constraints"]["corridor_half_angle_deg"]))
    sweep = gnc["abort"]["sweep"]
    delay = float(gnc["abort"]["detection_delay_s"])
    cases = []
    for r in sweep["approach_ranges_m"]:
        vy = min(glide["v_max_m_s"], (r - range_hold) / glide["tau_s"])
        for xo in (0.0, r * cone):
            for zo in (0.0, r * cone):
                cases.append((f"approach {r:.1f} m x={xo:.1f} z={zo:.1f}", np.array([xo, -r, zo, 0.0, vy, 0.0])))
    speed = float(sweep["hold_speed_m_s"])
    box = float(gnc["modes"]["hold_box_m"])
    directions = [(0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0.577, 0.577, 0.577), (-0.577, 0.577, 0.577), (0, 0.707, 0.707)]
    for dy in (-box, box):
        for d in directions:
            cases.append((f"hold y={hold[1] + dy:.1f} v={speed}*{d}", np.array([0.0, hold[1] + dy, 0.0, *(speed * np.array(d))])))
    out = []
    for name, xi in cases:
        xi = xi.copy()
        xi[:3] += delay * xi[3:]
        out.append((name, xi))
    return out


def burn_then_drift(n: float, states: FloatArray, accelerations: FloatArray, burn_times: FloatArray, horizon_s: float, samples: int = 1500) -> tuple[FloatArray, FloatArray]:
    """Propagate a batch through finite burns (0.5 s substeps) and free drift; return positions and end states."""
    dt = 0.5
    phi = cw_stm(n, dt)
    gamma = cw_input_matrix(n, dt)
    t = 0.0
    states = states.copy()
    while t < burn_times.max():
        fraction = np.clip((burn_times - t) / dt, 0.0, 1.0)[:, None]
        states = states @ phi.T + (accelerations * fraction) @ gamma.T
        t += dt
    times = np.linspace(0.0, horizon_s, samples)
    stms = np.stack([cw_stm(n, float(tt))[:3, :] for tt in times])
    positions = np.einsum("tij,kj->kti", stms, states)
    return positions, states


def evaluate(configs: Configs, v_post: FloatArray, eps_v: float, thrust_errors: bool = False, ranges: tuple[float, float] | None = None) -> Envelope:
    """Return the worst cases of the sweep for a post-burn velocity and a knowledge bound.

    ranges = (r_min, r_max) keeps only the triggers whose range lies in [r_min, r_max) (7b: a
    velocity bound measured per range band applies to that band's triggers only).
    """
    n = mean_motion(configs.scenario)
    cfg = configs.gnc["abort"]
    a_abort = float(cfg["a_abort_m_s2"])
    period = 2.0 * np.pi / n
    horizon = period * float(cfg["safety_orbits"])
    r_ko = float(configs.scenario["constraints"]["keep_out_radius_m"])
    selected = triggers(configs, n)
    if ranges is not None:
        selected = [(name, xi) for name, xi in selected if ranges[0] <= np.linalg.norm(xi[:3]) < ranges[1]]
    names, xi0 = zip(*selected)
    xi0 = np.array(xi0)
    max_dv = max(np.linalg.norm(v_post - xi[3:] - c) for xi in xi0 for c in itertools.product((-eps_v, eps_v), repeat=3))
    budget = sensors.delta_v_error_budget(configs.vehicle["accelerometer"], max_dv, max_dv / a_abort, float(cfg["eps_term_m_s"]))
    e_total = eps_v + budget["total"] if not thrust_errors else eps_v + float(cfg["eps_term_m_s"])
    corners = np.array(list(itertools.product((-e_total, 0.0, e_total), repeat=3)))
    count, corner_count = len(names), len(corners)
    base = np.repeat(xi0, corner_count, axis=0)
    v_est = base[:, 3:] + np.tile(corners, (count, 1))
    dv_cmd = v_post - v_est
    cases = [(1.0, 0.0, 0.0)]
    if thrust_errors:
        cases = [(m, a, b) for m in (0.8, 1.0, 1.2) for a in (-5.0, 0.0, 5.0) for b in (-5.0, 0.0, 5.0)]
    worst = Envelope(np.inf, "", np.inf, 0.0, 0.0, e_total, bool(v_post[1] >= 2.0 * e_total))
    for magnitude, in_plane, out_plane in cases:
        dv = rotate(dv_cmd, np.deg2rad(in_plane), np.deg2rad(out_plane)) * magnitude
        burn = np.linalg.norm(dv, axis=1) / a_abort
        acc = dv / np.maximum(burn, 1e-9)[:, None]
        positions, states = burn_then_drift(n, base, acc, burn, horizon)
        distance = np.minimum(np.linalg.norm(positions, axis=2).min(axis=1), np.linalg.norm(base[:, :3], axis=1))
        drift_away = (6.0 * n * states[:, 0] + 3.0 * states[:, 4]) * period
        i = int(distance.argmin())
        if distance[i] < worst.min_distance:
            worst = Envelope(float(distance[i]), names[i // corner_count], worst.smallest_drift_away, worst.max_delta_v, worst.max_burn_s, e_total, worst.rule_ok)
        worst = Envelope(worst.min_distance, worst.worst_trigger, min(worst.smallest_drift_away, float(drift_away.min())), max(worst.max_delta_v, float(np.linalg.norm(dv, axis=1).max())), max(worst.max_burn_s, float(burn.max())), e_total, worst.rule_ok)
    return worst


def rotate(v: FloatArray, in_plane: float, out_plane: float) -> FloatArray:
    """Rotate vectors by an angle in the x-y plane and then tilt them out of it."""
    c, s = np.cos(in_plane), np.sin(in_plane)
    w = np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], axis=1)
    c2, s2 = np.cos(out_plane), np.sin(out_plane)
    return np.stack([w[:, 0], c2 * w[:, 1] - s2 * w[:, 2], s2 * w[:, 1] + c2 * w[:, 2]], axis=1)


def fallback_design(configs: Configs, eps_v: float, ranges: tuple[float, float] | None = None) -> tuple[FloatArray, Envelope]:
    """Return v_post scaled with eps_v: v_y = 2.2 e_total rounded up to 5 mm/s, v_x = k v_y."""
    k = float(configs.gnc["abort"]["fallback_k"])
    vy = 0.02
    result = None
    for _ in range(5):
        result = evaluate(configs, np.array([k * vy, vy, 0.0]), eps_v, ranges=ranges)
        vy = float(np.ceil(2.2 * result.e_total / 0.005) * 0.005)
    v_post = np.array([k * vy, vy, 0.0])
    return v_post, evaluate(configs, v_post, eps_v, ranges=ranges)


def write_figure(configs: Configs, path: Path, eps_values: tuple[float, ...] = (0.002, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03)) -> dict[str, Any]:
    """Plot the worst-case minimum distance against eps_v for the fixed and the scaled design."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v_post = np.asarray(configs.gnc["abort"]["v_post_H_m_s"], dtype=float)
    fixed = [evaluate(configs, v_post, e).min_distance for e in eps_values]
    scaled = [fallback_design(configs, e)[1].min_distance for e in eps_values]
    r_ko = configs.scenario["constraints"]["keep_out_radius_m"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    eps_mm = 1e3 * np.array(eps_values)
    ax.plot(eps_mm, fixed, "o-", label=f"fixed v_post = ({v_post[0]:.3f}, {v_post[1]:.3f}) m/s")
    ax.plot(eps_mm, scaled, "s--", label="fallback: v_post scaled with eps_v")
    ax.axhline(r_ko, color="k", lw=1, ls=":", label=f"keep-out radius {r_ko} m")
    ax.axvline(1e3 * configs.gnc["abort"]["assumed_eps_v_m_s"], color="grey", lw=1, ls="-.", label="GNC-NAV-06")
    ax.set_xlabel("velocity knowledge bound eps_v per axis [mm/s]")
    ax.set_ylabel(f"worst-case minimum distance over {configs.gnc['abort']['safety_orbits']} orbits [m]")
    ax.set_ylim(0, max(fixed + scaled) + 1.0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Abort envelope against velocity knowledge (accelerometer-closed burn)", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {"eps_v": list(eps_values), "fixed": fixed, "scaled": scaled}


def main() -> None:
    """Print the design and fallback tables and write the figure."""
    configs = load_configs()
    v_post = np.asarray(configs.gnc["abort"]["v_post_H_m_s"], dtype=float)
    eps_v = float(configs.gnc["abort"]["assumed_eps_v_m_s"])
    design = evaluate(configs, v_post, eps_v)
    print(f"design v_post {v_post}: {design}")
    print(f"no accelerometer, thrust errors restored: {evaluate(configs, v_post, eps_v, thrust_errors=True)}")
    for e in (0.005, 0.01, 0.015, 0.02, 0.03):
        vp, env = fallback_design(configs, e)
        print(f"fallback eps_v {e * 1e3:.1f} mm/s: v_post ({vp[0]:.3f}, {vp[1]:.3f}), {env}")
    data = write_figure(configs, ROOT / "docs" / "figures" / "gnc_abort_envelope.png")
    print(data)


if __name__ == "__main__":
    main()
