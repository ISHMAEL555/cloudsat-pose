"""Figures for docs/gnc_7c_results.md from the 7c run directories.

    .venv/bin/python -m gnc.plots_7c

A strip of rendered frames with the true, measured and estimated keypoints; the raw PnP error over a
rendered run next to its synthetic twin; the ensemble consistency and velocity figures of plots_7b
for the 7c sets.
"""

import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from filter import mekf  # noqa: E402
from gnc import plots_7b  # noqa: E402
from gnc.navigation import load_keypoints  # noqa: E402
from pose.attitude import beta_to_dcm  # noqa: E402
from pose.camera import body_to_camera, intrinsics_from_blender, project_points  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "gnc"
OUT = ROOT / "results" / "figures" / "gnc_7c"
K = intrinsics_from_blender(39.0, 36.0, 640, 480)


def frame_strip(run_dir: Path, path: Path, count: int = 6) -> None:
    """Six kept frames spread over the run, with true (green), PnP (orange) and filter (cyan) keypoints."""
    frames = sorted((run_dir / "frames").glob("*.png"))
    if not frames:
        return
    log = pl.read_parquet(run_dir / "log.parquet")
    points = load_keypoints()
    picks = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, count)]
    fig, axes = plt.subplots(2, count // 2, figsize=(5.0 * count / 2, 7.4))
    for ax, png in zip(axes.flat, picks):
        index = int(png.stem) - 1  # frame numbers start at 1, log rows at 0
        row = log.row(index, named=True)
        image = cv2.imread(str(png))[..., ::-1]
        ax.imshow(image)
        beta_true = np.array([row[f"true_beta_BC_{i}"] for i in range(4)])
        r_true = np.array([row[f"true_r_C_{a}"] for a in "xyz"])
        truth_uv = project_points(K, body_to_camera(points, beta_to_dcm(beta_true), r_true))
        ax.scatter(*truth_uv.T, s=18, facecolors="none", edgecolors="#3ad13a", linewidths=1.2, label="truth")
        err = np.array([row[f"meas_err_{a}"] for a in ("ax", "ay", "az", "x", "y", "z")])
        if np.all(np.isfinite(err)):
            beta_m = mekf.apply_rotation(beta_true, err[:3])
            uv = project_points(K, body_to_camera(points, beta_to_dcm(beta_m), r_true + err[3:]))
            ax.scatter(*uv.T, s=10, marker="x", color="#ff9a2e", linewidths=1.0, label="PnP")
        beta_est = np.array([row[f"est_beta_BC_{i}"] for i in range(4)])
        if row["nav_initialised"] and np.all(np.isfinite(beta_est)):
            rho_err_c = np.array([row[f"rho_err_C_{a}"] for a in "xyz"])
            uv = project_points(K, body_to_camera(points, beta_to_dcm(beta_est), r_true - rho_err_c))
            ax.scatter(*uv.T, s=10, marker="+", color="#35c7ff", linewidths=1.0, label="filter")
        ax.set_title(f"t = {row['t']:.0f} s, {row['mode']}, {row['range_m']:.1f} m" + (", back-lit" if row["back_lit"] else ""), fontsize=8)
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def paired_errors(rendered: Path, synthetic: Path, path: Path) -> None:
    """Raw PnP boresight and lateral error over one rendered run and its synthetic twin."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for run_dir, label, colour in ((synthetic, "synthetic (7b model)", "#9a9a9a"), (rendered, "rendered", "#2f6db5")):
        f = pl.read_parquet(run_dir / "log.parquet")
        t, r = f["t"].to_numpy(), f["range_m"].to_numpy()
        for ax, column, name in zip(axes, ("meas_err_z", "meas_err_x", "att_err_deg"), ("boresight, % of range", "lateral x, % of range", "filter attitude error, deg")):
            values = f[column].to_numpy()
            if column.startswith("meas"):
                values = 100.0 * values / r
            ax.plot(t, values, lw=0.5, color=colour, label=label)
            ax.set_ylabel(name, fontsize=8)
            ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    axes[-1].set_xlabel("time from start [s]")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    """Write the 7c figures and the consistency numbers to results/gnc/report_7c.json."""
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    groups = {}
    for name in ("heldout_7c_spin0", "heldout_7c_spin2", "heldout_7c_backlit", "heldout_7c_spin0_synthetic", "heldout_7c_spin2_synthetic"):
        directory = RUNS / name
        if not (directory / "summaries.json").exists():
            continue
        frames = plots_7b.logs(directory)
        report[name] = {"consistency": plots_7b.consistency_figure(frames, f"{name}: ensemble consistency", OUT / f"consistency_{name}.png"),
                        "v_p997_m_s": plots_7b.pooled_p997(frames), "v_p997_by_range_m_s": plots_7b.pooled_by_range(frames), "runs": len(frames)}
        groups[name.replace("heldout_7c_", "")] = frames
    if groups:
        plots_7b.velocity_figure(groups, 5e-3, OUT / "velocity_exceedance.png")
    first = sorted((RUNS / "heldout_7c_spin2").glob("seed_*"))
    if first:
        frame_strip(first[0], OUT / "frame_strip_spin2.png")
        twin = RUNS / "heldout_7c_spin2_synthetic" / first[0].name
        if twin.exists():
            paired_errors(first[0], twin, OUT / "paired_errors_spin2.png")
    backlit = sorted((RUNS / "heldout_7c_backlit").glob("seed_*"))
    if backlit:
        frame_strip(backlit[0], OUT / "frame_strip_backlit.png")
    (RUNS / "report_7c.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "consistency"} for k, v in report.items()}, indent=1))


if __name__ == "__main__":
    main()
