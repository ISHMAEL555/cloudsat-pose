"""Animation of one rendered closed-loop run (Phase 7 report).

    .venv/bin/python -m gnc.animate_7d [--run results/gnc/heldout_7d_spin2/seed_7510] [--every 8]

Left: the rendered camera frame with the true (green) and filter (cyan) keypoints. Right: the chaser's
true track in the Hill frame (along-track y, radial x) with the approach corridor, the keep-out sphere
and the hold point. Writes results/figures/gnc_7d/approach_<seed>.gif.
"""

import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import polars as pl
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from gnc.navigation import load_keypoints  # noqa: E402
from gnc.plots_7c import K  # noqa: E402
from pose.attitude import beta_to_dcm  # noqa: E402
from pose.camera import body_to_camera, project_points  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "figures" / "gnc_7d"
MODE_COLOURS = {"INIT": "#9a9a9a", "APPROACH": "#2f7ed8", "HOLD": "#2ca02c", "ABORT": "#d62728"}


def pick_frames(frames: list[Path], every: int) -> list[Path]:
    """Every n-th kept frame, always ending on the last one so the animation shows the final state."""
    if every < 1:
        raise ValueError("every must be >= 1")
    picks = frames[::every]
    if frames and picks[-1] != frames[-1]:
        picks.append(frames[-1])
    return picks


def keypoints_uv(row: dict, points: np.ndarray, prefix: str) -> np.ndarray | None:
    """Image coordinates of the 11 keypoints for the true or the estimated attitude, at the true position.

    The filter's position error is a few centimetres at the hold, so its attitude is what the
    cyan marks show."""
    beta = np.array([row[f"{prefix}_beta_BC_{i}"] for i in range(4)])
    r_true = np.array([row[f"true_r_C_{a}"] for a in "xyz"])
    if not np.all(np.isfinite(beta)):
        return None
    if prefix == "est":
        r_true = r_true - np.array([row[f"rho_err_C_{a}"] for a in "xyz"])
    return project_points(K, body_to_camera(points, beta_to_dcm(beta), r_true))


def corridor(ax: plt.Axes, half_angle_deg: float, keep_out_m: float, hold_y_m: float, reach_m: float) -> None:
    """Draw the V-bar corridor (a cone about -y_H), the keep-out circle and the hold point."""
    tan = np.tan(np.deg2rad(half_angle_deg))
    ys = np.array([0.0, -reach_m])
    ax.fill_between(ys, ys * tan, -ys * tan, color="#2f7ed8", alpha=0.08, lw=0)
    ax.plot(ys, ys * tan, color="#2f7ed8", lw=0.8, alpha=0.5)
    ax.plot(ys, -ys * tan, color="#2f7ed8", lw=0.8, alpha=0.5)
    theta = np.linspace(0, 2 * np.pi, 120)
    ax.fill(keep_out_m * np.cos(theta), keep_out_m * np.sin(theta), color="#d62728", alpha=0.12, lw=0)
    ax.plot(keep_out_m * np.cos(theta), keep_out_m * np.sin(theta), color="#d62728", lw=0.8)
    ax.plot([hold_y_m], [0.0], marker="*", color="#2ca02c", ms=9)
    ax.plot([0.0], [0.0], marker="s", color="k", ms=5)


def animate(run_dir: Path, every: int, out: Path) -> Path:
    """Write the animation of one run and return its path."""
    frames = sorted((run_dir / "frames").glob("*.png"))
    if not frames:
        raise FileNotFoundError(f"no kept frames in {run_dir}")
    log = pl.read_parquet(run_dir / "log.parquet")
    scenario = yaml.safe_load((run_dir / "scenario.yaml").read_text())
    seed = run_dir.name.split("_")[-1]
    points = load_keypoints()
    picks = pick_frames(frames, every)
    track_y, track_x = log["y"].to_numpy(), log["x"].to_numpy()
    reach = float(np.ceil(np.abs(track_y).max() / 5) * 5)

    fig, (ax_img, ax_hill) = plt.subplots(1, 2, figsize=(9.0, 3.6), gridspec_kw={"width_ratios": [1.0, 1.25]})
    corridor(ax_hill, scenario["constraints"]["corridor_half_angle_deg"], scenario["constraints"]["keep_out_radius_m"],
             scenario["hold"]["rho_hold_H_m"][1], reach)
    ax_hill.set_xlim(-reach, 2.0)
    ax_hill.set_ylim(-6.0, 6.0)
    ax_hill.set_aspect("equal")
    ax_hill.set_xlabel("along-track y_H (m)")
    ax_hill.set_ylabel("radial x_H (m)")
    (trail,) = ax_hill.plot([], [], color="#444444", lw=1.0)
    (dot,) = ax_hill.plot([], [], marker="o", ms=5)
    title = fig.suptitle("", fontsize=9)
    image = ax_img.imshow(np.zeros((480, 640, 3), dtype=np.uint8))
    truth_marks = ax_img.scatter([], [], s=14, facecolors="none", edgecolors="#3ad13a", linewidths=1.0, label="truth")
    filter_marks = ax_img.scatter([], [], s=28, marker="+", color="#35c7ff", linewidths=1.4, label="filter")
    ax_img.legend(fontsize=6, loc="lower left")
    ax_img.axis("off")
    fig.tight_layout()

    def draw(png: Path) -> None:
        index = int(png.stem) - 1  # frame numbers start at 1, log rows at 0
        row = log.row(index, named=True)
        image.set_data(cv2.imread(str(png))[..., ::-1])
        for marks, prefix in ((truth_marks, "true"), (filter_marks, "est")):
            uv = keypoints_uv(row, points, prefix) if prefix == "true" or row["nav_initialised"] else None
            marks.set_offsets(uv if uv is not None else np.empty((0, 2)))
        trail.set_data(track_y[: index + 1], track_x[: index + 1])
        dot.set_data([track_y[index]], [track_x[index]])
        dot.set_color(MODE_COLOURS.get(row["mode"], "k"))
        title.set_text(f"seed {seed}   t = {row['t']:.0f} s   {row['mode']}   range {row['range_m']:.1f} m   "
                       f"pointing {row['pointing_err_deg']:.1f} deg" + ("   back-lit" if row["back_lit"] else ""))

    out.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, draw, frames=picks).save(out, writer=PillowWriter(fps=10), dpi=64)
    plt.close(fig)
    return out


def main() -> None:
    """Parse the arguments and write the animation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=ROOT / "results" / "gnc" / "heldout_7d_spin2" / "seed_7510")
    parser.add_argument("--every", type=int, default=8)
    args = parser.parse_args()
    out = animate(args.run, args.every, OUT / f"approach_{args.run.name.split('_')[-1]}.gif")
    print(out, f"{out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
