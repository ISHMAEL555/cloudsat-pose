"""Rendering sweep over the view sphere for the 7d error model (docs/gnc_7d_design.md, section 3.2).

    .venv/bin/python -m gnc.view_sweep run --shards 4            # all shards in parallel, resumable
    .venv/bin/python -m gnc.view_sweep worker --shard 0 --shards 4

Every task is one cell of the grid: a viewing direction in B (a Fibonacci sphere, from the target
towards the camera, as `view_B` in the 7c logs), a roll of the camera about its boresight, and a range.
The frame is rendered with the 7c renderer and the 7c Sun geometry (the scenario's beta range and sunlit
window, the camera on the V-bar with the 7c pointing law), then the frozen YOLO and PnP run on it. Each
row stores the raw PnP error against the truth, the confident-keypoint count, the detected keypoints
and their confidences (for the degraded-measurement qualification, section 4.2) and the lighting.
Results go to `results/gnc/view_sweep/shard_<k>_<chunk>.parquet`; finished chunks are skipped on rerun.
"""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gnc.config import CONFIG_DIR, ROOT, load_yaml

FloatArray = NDArray[np.float64]
OUT = ROOT / "results" / "gnc" / "view_sweep"
DIRECTIONS = 2000
ROLLS = 8
RANGES_M = (13.0, 20.0, 30.0)
SEED_BASE = 8000
CHUNK = 250
BORESIGHT_SIGMA_RAD = 0.01  # the target within about 1 deg of the boresight, as in the approach


def fibonacci_sphere(count: int) -> FloatArray:
    """Return `count` unit vectors spread evenly over the sphere (golden-angle spiral)."""
    i = np.arange(count) + 0.5
    z = 1.0 - 2.0 * i / count
    radius = np.sqrt(1.0 - z**2)
    azimuth = np.pi * (3.0 - np.sqrt(5.0)) * i
    return np.column_stack((radius * np.cos(azimuth), radius * np.sin(azimuth), z))


def roll_reference(view_b: FloatArray) -> FloatArray:
    """Return the unit vector perpendicular to the view that defines roll 0: B's x axis projected, or y near the x pole."""
    axis = np.array([1.0, 0.0, 0.0]) if abs(view_b[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    reference = axis - (axis @ view_b) * view_b
    return reference / np.linalg.norm(reference)


def camera_attitude(view_b: FloatArray, roll: float) -> FloatArray:
    """Return [BC] for a camera looking at the target from `view_b` with the given roll about its boresight.

    The boresight +z_C points from the camera to the target, -view_b in B; +x_C is the roll reference
    turned by `roll` about +z_C.
    """
    z_axis = -np.asarray(view_b, dtype=float) / np.linalg.norm(view_b)
    reference = roll_reference(-z_axis)
    x_axis = np.cos(roll) * reference + np.sin(roll) * np.cross(z_axis, reference)
    y_axis = np.cross(z_axis, x_axis)
    return np.column_stack((x_axis, y_axis, z_axis))


def view_and_roll(dcm_bc: FloatArray, r_c: FloatArray) -> tuple[FloatArray, float]:
    """Return the viewing direction in B and the camera roll, the inverse of `camera_attitude` for a target on the boresight."""
    view_b = -dcm_bc @ r_c / np.linalg.norm(r_c)
    x_axis = dcm_bc[:, 0] - (dcm_bc[:, 0] @ view_b) * view_b
    reference = roll_reference(view_b)
    roll = np.arctan2(np.cross(-view_b, reference) @ x_axis, reference @ x_axis)
    return view_b, float(roll % (2.0 * np.pi))


def task_grid() -> list[tuple[int, int, int]]:
    """Return every (direction, roll, range) index triple of the sweep, in a fixed order."""
    return [(d, k, m) for m in range(len(RANGES_M)) for d in range(DIRECTIONS) for k in range(ROLLS)]


def vbar_dcm_ch(range_m: float, dcm_ca: FloatArray, roll_reference_h: FloatArray) -> FloatArray:
    """Return [C H] of a camera on the V-bar behind the target, pointed by the 7c pointing law."""
    from gnc import pointing  # noqa: PLC0415

    dcm_ah = pointing.desired_dcm(np.array([0.0, -range_m, 0.0]), np.eye(3), roll_reference_h)
    return dcm_ca @ dcm_ah


def draw_sun_c(rng: np.random.Generator, scenario: dict[str, Any], dcm_ch: FloatArray) -> FloatArray:
    """Draw a Sun direction in C from the 7c scenario's lighting geometry at a random time of the run."""
    from gnc import lighting  # noqa: PLC0415

    orbit = scenario["orbit"]
    radius = float(orbit["semi_major_axis_m"])
    n = float(np.sqrt(float(orbit["mu_m3_s2"]) / radius**3))
    duration = float(scenario["duration_s"])
    geometry = lighting.from_config(scenario["sun"], radius, n, duration, rng)
    return dcm_ch @ lighting.sun_in_H(geometry, float(rng.uniform(0.0, duration)))


def draw_pose(task: tuple[int, int, int], directions: FloatArray, rng: np.random.Generator) -> tuple[FloatArray, FloatArray]:
    """Return the cell's true [BC] and r_C; these are the task stream's first draws (roll, then boresight offset)."""
    d_idx, k_idx, m_idx = task
    roll = 2.0 * np.pi * (k_idx + rng.uniform()) / ROLLS
    dcm_bc = camera_attitude(directions[d_idx], roll)
    offset = rng.normal(0.0, BORESIGHT_SIGMA_RAD, 2)
    r_c = RANGES_M[m_idx] * np.array([offset[0], offset[1], 1.0]) / np.linalg.norm([offset[0], offset[1], 1.0])
    return dcm_bc, r_c


def true_pose(task_index: int, directions: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return a logged frame's exact true pose from its task index (replays the task stream)."""
    task = task_grid()[task_index]
    return draw_pose(task, directions, np.random.default_rng([SEED_BASE, task_index]))


def one_frame(task: tuple[int, int, int], directions: FloatArray, context: dict[str, Any]) -> dict[str, Any]:
    """Render, detect and solve one cell's frame; return its row."""
    from filter import mekf  # noqa: PLC0415
    from gnc import perception  # noqa: PLC0415
    from pose.attitude import dcm_to_beta  # noqa: PLC0415
    from pose.pnp_ransac import solve_pose  # noqa: PLC0415

    d_idx, k_idx, m_idx = task
    index = task_grid_index(task)
    rng = np.random.default_rng([SEED_BASE, index])
    range_m = RANGES_M[m_idx]
    dcm_bc, r_c = draw_pose(task, directions, rng)
    sun_c = draw_sun_c(rng, context["scenario"], context["dcm_ch"][m_idx])
    lit = context["perception"]["lighting"]
    strength, ambient = float(rng.uniform(*lit["sun_strength"])), float(rng.uniform(*lit["ambient"]))
    r = perception.renderer(context["perception"]["renderer"])
    rgba = perception.render_rgba(r, dcm_bc, r_c, sun_c, strength, ambient, index)
    background = perception._blender_modules()["compositing"].space_background(rng, r.height, r.width)  # noqa: SLF001
    image = perception.image_uint8(rgba, background, rng)
    view_b, roll_measured = view_and_roll(dcm_bc, r_c)
    row: dict[str, Any] = {"task": index, "direction": d_idx, "roll_bin": k_idx, "range_m": range_m, "roll": roll_measured,
                           "view_x": view_b[0], "view_y": view_b[1], "view_z": view_b[2],
                           "sun_x": sun_c[0], "sun_y": sun_c[1], "sun_z": sun_c[2], "sun_strength": strength, "ambient": ambient,
                           "back_lit": bool(sun_c[2] >= np.cos(np.deg2rad(lit["back_lit_cone_deg"])) * np.linalg.norm(sun_c)),
                           "detected": False, "solved": False, "keypoints_confident": 0}
    row.update({f"err_{i}": np.nan for i in range(6)} | {f"r_diag_{i}": np.nan for i in range(6)} | {"raw_nees": np.nan, "gross": False, "box_diagonal_px": np.nan})
    row.update({f"u_{i}": np.nan for i in range(11)} | {f"v_{i}": np.nan for i in range(11)} | {f"conf_{i}": np.nan for i in range(11)})
    d = perception.detector(context["perception"]["detector"])
    found = perception.detect(d, image)
    if found is None:
        return row
    uv, conf, box = found
    row.update(detected=True, keypoints_confident=int((conf > 0.5).sum()), box_diagonal_px=float(np.hypot(box[2] - box[0], box[3] - box[1])))
    row.update({f"u_{i}": float(uv[i, 0]) for i in range(11)} | {f"v_{i}": float(uv[i, 1]) for i in range(11)} | {f"conf_{i}": float(conf[i]) for i in range(11)})
    result = solve_pose(context["points_b"], uv, conf, r.k_matrix, row["box_diagonal_px"], d.threshold_mode, d.min_inliers, np.random.default_rng(d.ransac_seed))
    if not result.success:
        return row
    beta_true = dcm_to_beta(dcm_bc)
    error = np.r_[mekf.attitude_error(dcm_to_beta(result.dcm_bc), beta_true), result.r_c - r_c]
    row.update({f"err_{i}": float(error[i]) for i in range(6)})
    row.update(solved=True, raw_nees=float(error @ np.linalg.solve(result.covariance, error)),
               gross=bool(np.rad2deg(np.linalg.norm(error[:3])) > perception.GROSS_ATTITUDE_DEG or np.linalg.norm(error[3:]) > perception.GROSS_RANGE_FRACTION * range_m))
    row.update({f"r_diag_{i}": float(result.covariance[i, i]) for i in range(6)})
    return row


def task_grid_index(task: tuple[int, int, int]) -> int:
    """Return the task's position in `task_grid` (its seed index)."""
    d_idx, k_idx, m_idx = task
    return (m_idx * DIRECTIONS + d_idx) * ROLLS + k_idx


def context_from_configs() -> dict[str, Any]:
    """Load the 7c perception, the spin-2 scenario's lighting and orbit, the keypoints and the camera mounting."""
    from gnc.navigation import load_keypoints  # noqa: PLC0415

    perception_cfg = load_yaml(CONFIG_DIR / "perception.yaml")
    perception_cfg["renderer"]["threads"] = 4
    scenario = load_yaml(CONFIG_DIR / "scenario_7c_spin2.yaml")
    vehicle = load_yaml(CONFIG_DIR / "vehicle.yaml")
    gnc_cfg = load_yaml(CONFIG_DIR / "gnc.yaml")
    dcm_ca = np.asarray(vehicle["dcm_CA"], dtype=float)
    reference = np.asarray(gnc_cfg["pointing"]["roll_reference_H"], dtype=float)
    return {"perception": perception_cfg, "scenario": scenario, "points_b": load_keypoints(),
            "dcm_ch": [vbar_dcm_ch(r, dcm_ca, reference) for r in RANGES_M]}


def worker(shard: int, shards: int) -> None:
    """Run this shard's tasks in chunks, skipping chunks already written."""
    import polars as pl  # noqa: PLC0415

    OUT.mkdir(parents=True, exist_ok=True)
    tasks = task_grid()[shard::shards]
    directions = fibonacci_sphere(DIRECTIONS)
    context = context_from_configs()
    for chunk, start in enumerate(range(0, len(tasks), CHUNK)):
        path = OUT / f"shard_{shard}_{chunk:03d}.parquet"
        if path.exists():
            continue
        rows = [one_frame(task, directions, context) for task in tasks[start : start + CHUNK]]
        pl.DataFrame(rows).write_parquet(path.with_suffix(".tmp"))
        path.with_suffix(".tmp").rename(path)
        print(f"shard {shard} chunk {chunk} done", flush=True)


def run(shards: int) -> None:
    """Start one worker process per shard and wait for all of them."""
    procs = [subprocess.Popen([sys.executable, "-m", "gnc.view_sweep", "worker", "--shard", str(k), "--shards", str(shards)]) for k in range(shards)]
    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f"workers failed: {codes}")


def main() -> None:
    """Command line: `run` all shards or one `worker`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--shards", type=int, default=4)
    p_worker = sub.add_parser("worker")
    p_worker.add_argument("--shard", type=int, required=True)
    p_worker.add_argument("--shards", type=int, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(args.shards)
    else:
        worker(args.shard, args.shards)


if __name__ == "__main__":
    main()
