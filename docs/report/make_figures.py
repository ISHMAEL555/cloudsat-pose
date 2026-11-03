"""Regenerate every data figure, generated table and derived number of the report from repo outputs.

Reads labels.jsonl, runs/*/results.csv, the cached predictions, the saved final run, truth.csv and
pnp_meas.csv. The final run is only read: the filter does not run on data/sequence/ again. The filter
variants are rerun on data/sequence_tune/ only.

Writes docs/report/figures/, docs/report/generated/*.tex and docs/report/generated/values.json.

Run from the project root:
    OPENBLAS_NUM_THREADS=1 .venv/bin/python docs/report/make_figures.py
"""

import csv
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from filter import mekf  # noqa: E402
from filter import run_filter as rf  # noqa: E402
from pose import pnp_ransac as pr  # noqa: E402
from pose.attitude import beta_to_dcm  # noqa: E402
from pose.camera import body_to_camera, project_points  # noqa: E402
from pose.eval_keypoints import RANGE_EDGES_M  # noqa: E402
from pose.eval_pnp import SEED, box_diagonals, load_truth  # noqa: E402
from run_sequence import dim_mask, image_series, load_run, overlay_points, spans  # noqa: E402

FIGURES = ROOT / "docs" / "report" / "figures"
GENERATED = ROOT / "docs" / "report" / "generated"
DATA = ROOT / "data"
FULL_WIDTH = 6.3
HALF_WIDTH = 3.1
DPI = 300
TRUTH = "#000000"
RAW = "#8a8a8a"
FILTER = "#1f5fbf"
BAND = "#c9d8ef"
OUTLIER = "#c62828"
GRID = "#e6e6e6"
VISIBLE = 2
CHI2_6_GATE = mekf.GATE_99_6_DOF
values: dict = {}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "lines.linewidth": 1.0,
        "figure.constrained_layout.use": True,
    }
)


def save(figure, name: str) -> None:
    """Save a figure as vector PDF, with no embedded title."""
    figure.savefig(FIGURES / f"{name}.pdf")
    plt.close(figure)


def save_image(figure, name: str) -> None:
    """Save a figure holding renders as a 300 dpi PNG."""
    figure.savefig(FIGURES / f"{name}.png", dpi=DPI)
    plt.close(figure)


def records(path: Path) -> list[dict]:
    """Read a labels.jsonl."""
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]


def keypoints() -> tuple[np.ndarray, list[str]]:
    """Return the model's keypoints in B, and their names."""
    document = json.loads((ROOT / "model" / "keypoints_B.json").read_text(encoding="utf-8"))
    return np.array([point["p_B"] for point in document["keypoints"]]), [point["name"] for point in document["keypoints"]]


def intrinsics() -> np.ndarray:
    """Return the camera matrix."""
    return np.array(json.loads((DATA / "K.json").read_text(encoding="utf-8"))["K"])


def tex_escape(text: str) -> str:
    """Escape underscores for LaTeX."""
    return text.replace("_", r"\_")


def stat_row(values_in: np.ndarray) -> dict:
    """Return the statistics of a set of non-negative errors."""
    return {
        "rms": float(np.sqrt(np.mean(values_in**2))),
        "median": float(np.median(values_in)),
        "p95": float(np.percentile(values_in, 95)),
        "p99": float(np.percentile(values_in, 99)),
        "p9973": float(np.percentile(values_in, 99.73)),
        "max": float(values_in.max()),
    }


def load_final() -> dict:
    """Return the final sequence's measurements, truth, saved run and errors."""
    split = DATA / "sequence"
    measurements = rf.load_measurements(split / "pnp_meas.csv")
    truth = rf.load_truth(split / "truth.csv")
    guarded = load_run(ROOT / "results" / "final" / "run.npz")
    run = guarded.run
    return {
        "split": split,
        "measurements": measurements,
        "truth": truth,
        "run": run,
        "errors": rf.state_errors(run, truth),
        "raw": rf.measurement_errors(measurements, truth),
        "frames": (measurements.times >= rf.SETTLED_FROM_S) & measurements.valid,
    }


def solve_val() -> dict:
    """Solve the val split with the frozen settings from the cached predictions."""
    points_b, _ = keypoints()
    k = intrinsics()
    labels = records(DATA / "val" / "labels.jsonl")
    cache = np.load(ROOT / "results" / "pnp" / "cloudsat_e100_val.npz")
    dcm_true, r_true = load_truth(DATA / "val" / "labels.jsonl")
    diagonals = box_diagonals(cache["boxes"])
    count = len(labels)
    e_q, e_t, solved, nees_after, nees_before = np.full(count, np.nan), np.full(count, np.nan), np.zeros(count, bool), np.full(count, np.nan), np.full(count, np.nan)
    from pose.eval_pnp import rotation_error_deg

    for i in range(count):
        result = pr.solve_pose(points_b, cache["pred_uv"][i], cache["conf"][i], k, diagonals[i], pr.DEFAULT_MODE, pr.DEFAULT_MIN_INLIERS, np.random.default_rng([SEED, i]))
        if not result.success:
            continue
        solved[i] = True
        e_q[i] = rotation_error_deg(result.dcm_bc, dcm_true[i])
        e_t[i] = np.linalg.norm(result.r_c - r_true[i])
        nees_after[i] = pr.nees(dcm_true[i], r_true[i], result.dcm_bc, result.r_c, result.covariance)
        residuals = pr.residuals_and_jacobian(points_b[result.inliers], cache["pred_uv"][i][result.inliers], k, result.dcm_bc, result.r_c)[0]
        dof = max(residuals.size - 6, 1)
        nees_before[i] = pr.nees(dcm_true[i], r_true[i], result.dcm_bc, result.r_c, residuals @ residuals / dof * result.unit_covariance)
    return {
        "labels": labels,
        "cache": cache,
        "e_q": e_q,
        "e_t": e_t,
        "solved": solved,
        "nees_after": nees_after,
        "nees_before": nees_before,
        "ranges": np.linalg.norm(r_true, axis=1),
        "back_lit": np.array([record["back_lit"] for record in labels]),
        "true_uv": np.array([record["keypoints_uv"] for record in labels], dtype=float),
        "visible": np.array([record["visibility"] for record in labels]) == VISIBLE,
    }


def figure_frames() -> None:
    """Draw the C and B axes on a real render."""
    labels = records(DATA / "sequence" / "labels.jsonl")
    frame = 60
    record = labels[frame]
    points_b, _ = keypoints()
    k = intrinsics()
    image = np.asarray(Image.open(DATA / "sequence" / "images" / record["image"]).convert("L"))
    _, ends, origin = overlay_points(np.array(record["beta_BC"]), np.array(record["r_C"]), points_b, k)
    figure, axis = plt.subplots(figsize=(HALF_WIDTH * 1.25, HALF_WIDTH * 0.95))
    axis.imshow(image, cmap="gray", vmin=0, vmax=255)
    colours = {"x": "#ff6b5e", "y": "#5ee07f", "z": "#6fb0ff"}
    for name, end in ends.items():
        axis.annotate("", xy=end, xytext=origin, arrowprops={"arrowstyle": "-|>", "color": colours[name], "linewidth": 1.2})
        axis.text(*(end + 6.0), f"$\\hat{{b}}_{name}$", color=colours[name], fontsize=9)
    start = np.array([34.0, 34.0])
    axis.annotate("", xy=start + [62.0, 0.0], xytext=start, arrowprops={"arrowstyle": "-|>", "color": "white", "linewidth": 1.2})
    axis.annotate("", xy=start + [0.0, 62.0], xytext=start, arrowprops={"arrowstyle": "-|>", "color": "white", "linewidth": 1.2})
    axis.text(*(start + [68.0, 4.0]), "$\\hat{c}_x$ (+u)", color="white", fontsize=9)
    axis.text(*(start + [-10.0, 78.0]), "$\\hat{c}_y$ (+v)", color="white", fontsize=9)
    axis.plot(*start, marker="o", markersize=4, markerfacecolor="none", markeredgecolor="white", linestyle="")
    axis.plot(*start, marker=".", markersize=1.5, color="white", linestyle="")
    axis.text(start[0] + 9.0, start[1] + 30.0, "$\\hat{c}_z$ into image", color="white", fontsize=8)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.grid(False)
    save_image(figure, "frames")
    values["frames_figure_frame"] = frame


def figure_keypoint_overview() -> None:
    """Copy the keypoint overview render, reduced to a useful size."""
    with Image.open(ROOT / "results" / "model_views" / "keypoints_overview.png") as image:
        width = int(FULL_WIDTH * DPI)
        image.convert("RGB").resize((width, int(image.height * width / image.width)), Image.LANCZOS).save(FIGURES / "keypoints_overview.png", dpi=(DPI, DPI))


def table_keypoints() -> None:
    """Write the table of keypoint coordinates."""
    points_b, names = keypoints()
    lines = []
    for index, (name, point) in enumerate(zip(names, points_b)):
        lines.append(f"{index + 1} & {{\\footnotesize\\texttt{{{tex_escape(name)}}}}} & {point[0]:.3f} & {point[1]:.3f} & {point[2]:.3f} \\\\")
    head = "\\begin{tabularx}{\\linewidth}{@{}c L S[table-format=-1.3] S[table-format=-1.3] S[table-format=-1.3]@{}}\n\\toprule\nID & Name & {$x$ (m)} & {$y$ (m)} & {$z$ (m)} \\\\\n\\midrule\n"
    (GENERATED / "keypoints_table.tex").write_text(head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabularx}\n", encoding="utf-8")


def figure_train_grid() -> None:
    """Draw a 2 x 4 grid of training images over the range, the last one back-lit."""
    labels = records(DATA / "train" / "labels.jsonl")
    ranges = np.linalg.norm([record["r_C"] for record in labels], axis=1)
    back_lit = np.array([record["back_lit"] for record in labels])
    chosen = []
    for low in (10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 12.0):
        chosen.append(int(np.flatnonzero((ranges >= low) & (ranges < low + 3.0) & ~back_lit)[0]))
    chosen.append(int(np.flatnonzero(back_lit & (ranges > 13.0) & (ranges < 18.0))[0]))
    figure, axes = plt.subplots(2, 4, figsize=(FULL_WIDTH, FULL_WIDTH * 0.39))
    for axis, index in zip(axes.ravel(), chosen):
        image = np.asarray(Image.open(DATA / "train" / "images" / labels[index]["image"]).convert("RGB"))
        axis.imshow(image)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.grid(False)
        tag = ", back-lit" if back_lit[index] else ""
        axis.set_xlabel(f"{ranges[index]:.1f} m{tag}", fontsize=7.5, labelpad=1.5)
    save_image(figure, "train_grid")
    values["train_grid_images"] = [labels[index]["image"] for index in chosen]


def figure_range_and_visibility() -> None:
    """Draw the range histogram and the per-keypoint visibility rates."""
    train = records(DATA / "train" / "labels.jsonl")
    val = records(DATA / "val" / "labels.jsonl")
    edges = np.arange(10.0, 41.0, 5.0)
    figure, axis = plt.subplots(figsize=(HALF_WIDTH, 2.1))
    centres = 0.5 * (edges[:-1] + edges[1:])
    train_counts = np.histogram(np.linalg.norm([r["r_C"] for r in train], axis=1), edges)[0]
    val_counts = np.histogram(np.linalg.norm([r["r_C"] for r in val], axis=1), edges)[0]
    axis.bar(centres - 1.1, 100 * train_counts / len(train), 2.2, color=FILTER, label="Train (5000)")
    axis.bar(centres + 1.1, 100 * val_counts / len(val), 2.2, color=RAW, label="Val (1000)")
    axis.set_xlabel("Range (m)")
    axis.set_ylabel("Share of images (%)")
    axis.set_xticks(edges)
    axis.set_ylim(0.0, 24.0)
    axis.legend(loc="upper center", ncol=2)
    save(figure, "range_hist")

    figure, axis = plt.subplots(figsize=(HALF_WIDTH, 2.1))
    flags = np.array([r["visibility"] for r in train])
    visible = 100 * (flags == VISIBLE).mean(axis=0)
    axis.bar(np.arange(1, 12), visible, 0.7, color=FILTER)
    axis.set_xlabel("Keypoint")
    axis.set_ylabel("Visible in train (%)")
    axis.set_xticks(np.arange(1, 12))
    axis.set_ylim(0.0, 100.0)
    save(figure, "visibility")


def figure_brightness() -> None:
    """Compare the 20 check images before and after the lighting change, from git and the working tree."""
    labels = records(DATA / "check_cycles" / "labels.jsonl")
    before, after = [], []
    images = {}
    for record in labels:
        stem = Path(record["image"]).stem
        path = f"results/figures/phase2_check/cycles/{stem}.jpg"
        old = Image.open(io.BytesIO(subprocess.run(["git", "show", f"9d8a80c:{path}"], cwd=ROOT, capture_output=True, check=True).stdout)).convert("L")
        new = Image.open(ROOT / path).convert("L")
        scale = old.width / 640.0
        left, top, right, bottom = [value * scale for value in record["bbox_uv"]]
        box = (int(left), int(top), int(right) + 1, int(bottom) + 1)
        before.append(float(np.percentile(np.asarray(old.crop(box), dtype=float), 95)))
        after.append(float(np.percentile(np.asarray(new.crop(box), dtype=float), 95)))
        images[stem] = (old, new, box)
    before, after = np.array(before), np.array(after)
    back_lit = np.array([record["back_lit"] for record in labels])
    values["brightness"] = {
        "images": len(labels),
        "back_lit": int(back_lit.sum()),
        "normal_median_before": float(np.median(before[~back_lit])),
        "normal_median_after": float(np.median(after[~back_lit])),
        "back_lit_median_before": float(np.median(before[back_lit])),
        "back_lit_median_after": float(np.median(after[back_lit])),
    }
    figure = plt.figure(figsize=(FULL_WIDTH, 2.05))
    grid = figure.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.25])
    stem = "000019"
    old, new, box = images[stem]
    margin = 40
    crop = (max(box[0] - margin, 0), max(box[1] - margin, 0), min(box[2] + margin, old.width), min(box[3] + margin, old.height))
    for position, (image, label) in enumerate(((old, "Before"), (new, "After"))):
        axis = figure.add_subplot(grid[0, position])
        axis.imshow(np.asarray(image.crop(crop)), cmap="gray", vmin=0, vmax=255)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.grid(False)
        axis.set_xlabel(f"{label}, image {stem}")
    axis = figure.add_subplot(grid[0, 2])
    limit = max(before.max(), after.max()) * 1.05
    axis.plot([0, limit], [0, limit], color=TRUTH, linewidth=0.6, linestyle=(0, (3, 2)), label="No change")
    axis.scatter(before[~back_lit], after[~back_lit], s=12, color=FILTER, label="Normal", zorder=3)
    axis.scatter(before[back_lit], after[back_lit], s=14, color=OUTLIER, marker="s", label="Back-lit", zorder=3)
    axis.set_xlabel("Box P95 grey level, before")
    axis.set_ylabel("Box P95 grey level, after")
    axis.set_xlim(0.0, limit)
    axis.set_ylim(0.0, limit)
    axis.legend(loc="lower right")
    figure.savefig(FIGURES / "brightness.png", dpi=DPI)
    plt.close(figure)


def eevee_rate() -> None:
    """Measure the Eevee render time from the image file times of the partial check."""
    folder = DATA / "check_eevee" / "images"
    stamps = sorted(path.stat().st_mtime for path in folder.glob("*.png"))
    values["eevee"] = {"images": len(stamps), "seconds_per_image": float(np.mean(np.diff(stamps)))}
    values["cycles"] = json.loads((DATA / "check_cycles" / "timing.json").read_text(encoding="utf-8"))


def read_results(name: str) -> dict:
    """Read a training run's results.csv."""
    with (ROOT / "runs" / "pose" / name / "results.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {key.strip(): np.array([float(row[key]) for row in rows]) for key in rows[0]}


def figure_training() -> None:
    """Draw the training curves of the two runs."""
    runs = {"50 epochs": (read_results("cloudsat"), RAW), "100 epochs": (read_results("cloudsat_e100"), FILTER)}
    figure, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.25))
    for label, (result, colour) in runs.items():
        axes[0].plot(result["epoch"], result["train/pose_loss"], color=colour, label=f"Train, {label}")
        axes[0].plot(result["epoch"], result["val/pose_loss"], color=colour, linestyle=(0, (3, 2)), label=f"Val, {label}")
        axes[1].plot(result["epoch"], result["metrics/mAP50-95(P)"], color=colour, label=label)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Pose loss")
    axes[0].legend(ncol=1)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Pose mAP50-95")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].legend(loc="lower right")
    save(figure, "training_curves")
    for label, key in (("50 epochs", "e50"), ("100 epochs", "e100")):
        result = runs[label][0]
        values[f"training_{key}"] = {
            "epochs_run": int(result["epoch"][-1]),
            "best_pose_map": float(result["metrics/mAP50-95(P)"].max()),
            "best_epoch": int(result["epoch"][np.argmax(result["metrics/mAP50-95(P)"])]),
            "time_min": float(result["time"][-1] / 60.0),
        }


def figure_keypoint_stats(val: dict) -> None:
    """Draw PCK by range, and the confidence of visible and hidden keypoints."""
    errors = np.linalg.norm(val["cache"]["pred_uv"] - val["true_uv"], axis=2)
    pck = []
    for low, high in zip(RANGE_EDGES_M[:-1], RANGE_EDGES_M[1:]):
        mask = (val["ranges"] >= low) & (val["ranges"] < high)
        visible = val["visible"][mask]
        pck.append(100.0 * (errors[mask][visible] <= 5.0).sum() / visible.sum())
    figure, axis = plt.subplots(figsize=(HALF_WIDTH, 2.1))
    centres = 0.5 * (RANGE_EDGES_M[:-1] + RANGE_EDGES_M[1:])
    axis.bar(centres, pck, 3.6, color=FILTER)
    for centre, value in zip(centres, pck):
        axis.text(centre, value + 1.5, f"{value:.1f}", ha="center", fontsize=7.5)
    axis.set_xlabel("Range (m)")
    axis.set_ylabel("PCK@5px (%)")
    axis.set_xticks(RANGE_EDGES_M)
    axis.set_ylim(0.0, 110.0)
    save(figure, "pck_by_range")

    conf = val["cache"]["conf"]
    figure, axis = plt.subplots(figsize=(HALF_WIDTH, 2.1))
    bins = np.linspace(0.0, 1.0, 41)
    axis.hist(conf[val["visible"]], bins, color=FILTER, alpha=0.85, label="Visible", density=True)
    axis.hist(conf[~val["visible"]], bins, color=RAW, alpha=0.75, label="Hidden", density=True)
    axis.axvline(pr.CONF_GATE, color=TRUTH, linewidth=0.8, linestyle=(0, (3, 2)), label="Gate, 0.5")
    axis.set_yscale("log")
    axis.set_xlabel("Keypoint confidence")
    axis.set_ylabel("Density")
    axis.legend(loc="upper center")
    save(figure, "confidence_hist")


def box_panel(axis, groups: list[np.ndarray], labels: list[str], colour: str, position_offset: float = 0.0, width: float = 0.6) -> None:
    """Draw box plots with whiskers at the 5th and 95th percentiles, without fliers."""
    positions = np.arange(len(groups)) + position_offset
    parts = axis.boxplot(groups, positions=positions, widths=width, whis=(5, 95), showfliers=False, patch_artist=True, manage_ticks=False)
    for box in parts["boxes"]:
        box.set(facecolor=colour, edgecolor=TRUTH, linewidth=0.5, alpha=0.85)
    for key in ("whiskers", "caps"):
        for line in parts[key]:
            line.set(color=TRUTH, linewidth=0.5)
    for line in parts["medians"]:
        line.set(color=TRUTH, linewidth=0.9)
    axis.set_xticks(np.arange(len(labels)))
    axis.set_xticklabels(labels)


def figure_pnp_by_range(val: dict) -> None:
    """Draw attitude and position error by range bin."""
    labels = [f"{low:.0f}-{high:.0f}" for low, high in zip(RANGE_EDGES_M[:-1], RANGE_EDGES_M[1:])]
    masks = [(val["ranges"] >= low) & (val["ranges"] < high) & val["solved"] for low, high in zip(RANGE_EDGES_M[:-1], RANGE_EDGES_M[1:])]
    figure, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.15))
    box_panel(axes[0], [val["e_q"][mask] for mask in masks], labels, RAW)
    box_panel(axes[1], [val["e_t"][mask] for mask in masks], labels, RAW)
    axes[0].set_ylabel("Attitude error (deg)")
    axes[1].set_ylabel("Position error (m)")
    for axis in axes:
        axis.set_xlabel("Range (m)")
        axis.set_ylim(bottom=0.0)
    save(figure, "pnp_by_range")


def chi2_6_pdf(x: np.ndarray) -> np.ndarray:
    """Return the chi-square density for 6 degrees of freedom."""
    return x**2 * np.exp(-x / 2.0) / 16.0


def figure_nees_calibration(val: dict) -> None:
    """Draw val NEES against chi-square(6), before and after the calibration."""
    before = val["nees_before"][val["solved"]]
    after = val["nees_after"][val["solved"]]
    values["nees_before_e100"] = {"frames": int(before.size), "mean": float(before.mean()), "median": float(np.median(before)), "within_gate": float((before <= CHI2_6_GATE).mean())}
    values["nees_after_e100"] = {"frames": int(after.size), "mean": float(after.mean()), "median": float(np.median(after)), "within_gate": float((after <= CHI2_6_GATE).mean())}
    figure, axis = plt.subplots(figsize=(FULL_WIDTH * 0.72, 2.2))
    bins = np.logspace(-1.0, 3.5, 46)
    axis.hist(before, bins, color=RAW, alpha=0.8, density=True, label="Before: $s^2 (J^TJ)^{-1}$")
    axis.hist(after, bins, color=FILTER, alpha=0.7, density=True, label="After: calibrated R")
    grid = np.logspace(-1.0, 3.5, 400)
    axis.plot(grid, chi2_6_pdf(grid), color=TRUTH, label=r"$\chi^2(6)$")
    axis.axvline(CHI2_6_GATE, color=OUTLIER, linewidth=0.8, linestyle=(0, (3, 2)), label="99% gate")
    axis.set_xscale("log")
    axis.set_xlabel("NEES")
    axis.set_ylabel("Density")
    axis.legend(loc="upper right")
    save(figure, "nees_calibration")


def autocorrelation_curve(errors: np.ndarray, max_lag: int) -> np.ndarray:
    """Return the mean correlation of the six error components at lags 0 to max_lag."""
    curve = [1.0]
    for lag in range(1, max_lag + 1):
        first, second = errors[:-lag], errors[lag:]
        keep = ~(np.isnan(first).any(axis=1) | np.isnan(second).any(axis=1))
        curve.append(float(np.mean([np.corrcoef(first[keep, i], second[keep, i])[0, 1] for i in range(6)])))
    return np.array(curve)


def figure_autocorrelation(final: dict) -> None:
    """Draw the autocorrelation of the raw PnP errors on both sequences."""
    tune = DATA / "sequence_tune"
    tune_raw = rf.measurement_errors(rf.load_measurements(tune / "pnp_meas.csv"), rf.load_truth(tune / "truth.csv"))
    lags = np.arange(0, 51)
    figure, axis = plt.subplots(figsize=(FULL_WIDTH * 0.72, 2.0))
    axis.plot(lags / 10.0, autocorrelation_curve(tune_raw, 50), color=FILTER, label="Tuning sequence (9 deg/s)")
    axis.plot(lags / 10.0, autocorrelation_curve(final["raw"], 50), color=RAW, label="Test sequence (6 deg/s)")
    axis.axhline(np.exp(-1.0), color=TRUTH, linewidth=0.6, linestyle=(0, (3, 2)), label="$1/e$")
    axis.axhline(0.0, color=TRUTH, linewidth=0.5)
    axis.set_xlabel("Lag (s)")
    axis.set_ylabel("Mean autocorrelation")
    axis.set_xlim(0.0, 5.0)
    axis.legend(loc="upper right")
    save(figure, "pnp_autocorr")


def figure_nees_variants() -> None:
    """Rerun the variants on the tuning sequence and draw NEES over time."""
    tune = DATA / "sequence_tune"
    measurements = rf.load_measurements(tune / "pnp_meas.csv")
    truth = rf.load_truth(tune / "truth.csv")
    figure, axes = plt.subplots(len(rf.VARIANTS), 1, figsize=(FULL_WIDTH, 3.1), sharex=True)
    frames = (measurements.times >= rf.SETTLED_FROM_S) & measurements.valid
    for axis, variant in zip(axes, rf.VARIANTS):
        run = rf.run_variant(measurements, variant)
        nees = rf.state_nees(rf.state_errors(run, truth), run)
        axis.axhspan(*rf.CHI2_12_95, color=BAND, linewidth=0.0)
        axis.plot(measurements.times, nees, color=FILTER)
        axis.set_yscale("log")
        axis.set_ylim(1.0, 300.0)
        axis.set_xlim(0.0, measurements.times[-1])
        axis.set_ylabel("NEES")
        axis.text(0.995, 0.86, f"{variant.label}: mean {np.nanmean(nees[frames]):.2f}", transform=axis.transAxes, ha="right", va="top", fontsize=8)
    axes[-1].set_xlabel("Time (s)")
    save(figure, "nees_variants")


def figure_final_errors(final: dict) -> None:
    """Draw the test sequence's errors with 3 sigma bounds, one row per quantity."""
    run, errors = final["run"], final["errors"]
    times = final["measurements"].times
    sigmas = np.sqrt(np.diagonal(run.covariances, axis1=1, axis2=2))
    rows = (("Attitude (deg)", mekf.ALPHA, np.rad2deg(1.0)), (r"$\omega$ (deg/s)", mekf.OMEGA, np.rad2deg(1.0)), ("$r$ (m)", mekf.POSITION, 1.0), ("$v$ (m/s)", mekf.VELOCITY, 1.0))
    settled = times >= rf.SETTLED_FROM_S
    figure, axes = plt.subplots(4, 3, figsize=(FULL_WIDTH, 3.7), sharex=True)
    for row, (name, block, scale) in enumerate(rows):
        limit = 1.15 * scale * 3.0 * np.nanmax(sigmas[settled][:, block])
        for column, index in enumerate(np.arange(12)[block]):
            axis = axes[row, column]
            bound = 3.0 * scale * sigmas[:, index]
            axis.fill_between(times, -bound, bound, color=BAND, linewidth=0.0)
            axis.plot(times, scale * errors[:, index], color=FILTER, linewidth=0.8)
            axis.set_ylim(-limit, limit)
            axis.set_xlim(times[0], times[-1])
            if column == 0:
                axis.set_ylabel(name)
            if row == 0:
                axis.set_title(f"{'xyz'[column]} axis")
            if row == 3:
                axis.set_xlabel("Time (s)")
    save(figure, "final_errors")


def figure_raw_vs_filter(final: dict) -> None:
    """Draw the attitude and position error of raw PnP and the filter over time."""
    times, raw, errors = final["measurements"].times, final["raw"], final["errors"]
    figure, axes = plt.subplots(2, 1, figsize=(FULL_WIDTH, 2.5), sharex=True)
    rows = ((np.rad2deg(raw[:, :3]), np.rad2deg(errors[:, mekf.ALPHA]), "Attitude error (deg)"), (raw[:, 3:], errors[:, mekf.POSITION], "Position error (m)"))
    for axis, (raw_part, filter_part, label) in zip(axes, rows):
        axis.plot(times, np.linalg.norm(raw_part, axis=1), color=RAW, linewidth=0.8, label="Raw PnP")
        axis.plot(times, np.linalg.norm(filter_part, axis=1), color=FILTER, linewidth=1.2, label="Filter")
        axis.set_ylabel(label)
        axis.set_xlim(times[0], times[-1])
        axis.set_ylim(bottom=0.0)
    axes[0].legend(loc="upper right", ncol=2)
    axes[1].set_xlabel("Time (s)")
    save(figure, "raw_vs_filter")


def figure_nees_nis(final: dict) -> None:
    """Draw NEES and NIS over the test sequence with their bounds."""
    run, errors = final["run"], final["errors"]
    times = final["measurements"].times
    nees = rf.state_nees(errors, run)
    figure, axes = plt.subplots(2, 1, figsize=(FULL_WIDTH, 2.5), sharex=True)
    axes[0].axhspan(*rf.CHI2_12_95, color=BAND, linewidth=0.0, label=r"$\chi^2(12)$ 95% bounds")
    axes[0].plot(times, nees, color=FILTER)
    axes[0].set_ylabel("NEES")
    axes[0].set_yscale("log")
    axes[0].set_ylim(1.0, 100.0)
    axes[0].legend(loc="upper right")
    measured = run.measured
    axes[1].axhspan(*rf.CHI2_6_95, color=BAND, linewidth=0.0, label=r"$\chi^2(6)$ 95% bounds")
    axes[1].axhline(CHI2_6_GATE, color=OUTLIER, linewidth=0.8, linestyle=(0, (3, 2)), label="99% gate")
    axes[1].plot(times[measured], run.nis[measured], color=FILTER, linewidth=0.7)
    axes[1].set_ylabel("NIS")
    axes[1].set_yscale("log")
    axes[1].set_ylim(0.01, 100.0)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_xlim(times[0], times[-1])
    axes[1].legend(loc="upper right", ncol=2)
    save(figure, "nees_nis")


def table_percentiles(final: dict) -> None:
    """Write the percentile table of the test sequence, raw PnP against the filter."""
    frames, raw, errors, truth = final["frames"], final["raw"], final["errors"], final["truth"]
    ranges = np.linalg.norm(truth.positions[frames], axis=1)
    sets = {
        "attitude_raw": np.rad2deg(np.linalg.norm(raw[frames][:, :3], axis=1)),
        "attitude_filter": np.rad2deg(np.linalg.norm(errors[frames][:, mekf.ALPHA], axis=1)),
        "position_raw": np.linalg.norm(raw[frames][:, 3:], axis=1),
        "position_filter": np.linalg.norm(errors[frames][:, mekf.POSITION], axis=1),
        "position_pct_raw": 100.0 * np.linalg.norm(raw[frames][:, 3:], axis=1) / ranges,
        "position_pct_filter": 100.0 * np.linalg.norm(errors[frames][:, mekf.POSITION], axis=1) / ranges,
        "omega_filter": np.rad2deg(np.linalg.norm(errors[frames][:, mekf.OMEGA], axis=1)),
        "velocity_filter": np.linalg.norm(errors[frames][:, mekf.VELOCITY], axis=1),
    }
    stats = {name: stat_row(data) for name, data in sets.items()}
    values["percentiles"] = stats
    values["statistics_frames"] = int(frames.sum())
    values["improvement_test"] = {
        "attitude_rms_pct": 100.0 * (1.0 - stats["attitude_filter"]["rms"] / stats["attitude_raw"]["rms"]),
        "position_rms_pct": 100.0 * (1.0 - stats["position_filter"]["rms"] / stats["position_raw"]["rms"]),
        "attitude_median_pct": 100.0 * (1.0 - stats["attitude_filter"]["median"] / stats["attitude_raw"]["median"]),
        "attitude_p95_pct": 100.0 * (1.0 - stats["attitude_filter"]["p95"] / stats["attitude_raw"]["p95"]),
        "position_median_pct": 100.0 * (1.0 - stats["position_filter"]["median"] / stats["position_raw"]["median"]),
        "position_p95_pct": 100.0 * (1.0 - stats["position_filter"]["p95"] / stats["position_raw"]["p95"]),
    }
    rows = (
        ("Attitude error, raw PnP", "deg", "attitude_raw", 2),
        ("Attitude error, filter", "deg", "attitude_filter", 2),
        ("Position error, raw PnP", "m", "position_raw", 3),
        ("Position error, filter", "m", "position_filter", 3),
        ("Position error / range, raw PnP", r"\%", "position_pct_raw", 2),
        ("Position error / range, filter", r"\%", "position_pct_filter", 2),
        (r"$\omega$ error, filter", "deg/s", "omega_filter", 2),
        ("$v$ error, filter", "m/s", "velocity_filter", 4),
    )
    lines = []
    for label, unit, key, digits in rows:
        s = stats[key]
        cells = " & ".join(f"{s[name]:.{digits}f}" for name in ("rms", "median", "p95", "p99", "p9973", "max"))
        lines.append(f"{label} & {unit} & {cells} \\\\")
    head = "\\begin{tabularx}{\\linewidth}{@{}L l S[table-format=1.4] S[table-format=1.4] S[table-format=1.4] S[table-format=1.4] S[table-format=1.4] S[table-format=1.4]@{}}\n\\toprule\nQuantity & Unit & {RMS} & {Median} & {P95} & {P99} & {3-sigma} & {Largest} \\\\\n\\midrule\n"
    (GENERATED / "percentiles_table.tex").write_text(head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabularx}\n", encoding="utf-8")


def error_budget() -> None:
    """Estimate the attitude error budget from the noise tests in docs/filter_eval.md, in quadrature."""
    text = (ROOT / "docs" / "filter_eval.md").read_text(encoding="utf-8")

    def noise_row(noise: str, variant: str) -> float:
        match = re.search(rf"\| {re.escape(noise)} \| {re.escape(variant)} \| ([\d.]+) \| ([\d.]+) \|", text)
        return float(match.group(2))

    real = {"Baseline (10 Hz)": 3.29, "Gauss-Markov (10 Hz)": 3.34}
    for variant in real:
        match = re.search(rf"\| Attitude RMS \(deg\) \| 3\.18 \| ([\d.]+) \| [\d.]+ \| [\d.]+ \| [\d.]+ \| ([\d.]+) \|", text)
        real = {"Baseline (10 Hz)": float(match.group(1)), "Gauss-Markov (10 Hz)": float(match.group(2))}
    budget = {}
    for variant, key in (("Baseline (10 Hz)", "plain"), ("Gauss-Markov (10 Hz)", "gm")):
        white = noise_row("White", variant)
        correlated = noise_row("Correlated (rho 0.92)", variant)
        total = real[variant]
        budget[key] = {
            "white": white,
            "correlated": correlated,
            "total": total,
            "correlation_term": float(np.sqrt(correlated**2 - white**2)),
            "other_term": float(np.sqrt(total**2 - correlated**2)),
        }
        budget[key]["share_white"] = 100.0 * white**2 / total**2
        budget[key]["share_correlation"] = 100.0 * budget[key]["correlation_term"] ** 2 / total**2
        budget[key]["share_other"] = 100.0 * budget[key]["other_term"] ** 2 / total**2
    values["error_budget"] = budget


def timing_and_band(final: dict) -> None:
    """Add the sums of the largest stage times, from docs/final_results.md, and a rough band on mean NEES."""
    text = (ROOT / "docs" / "final_results.md").read_text(encoding="utf-8")

    def largest(stage: str) -> float:
        return float(re.search(rf"\| {re.escape(stage)} \| [\d.]+ \| [\d.]+ \| ([\d.]+) \|", text).group(1))

    filter_pnp = largest("PnP, CPU") + largest("Filter, CPU")
    values["timing_largest_sum"] = {"gpu": largest("YOLO, GPU (with PNG read)") + filter_pnp, "cpu": largest("YOLO, CPU (with PNG read)") + filter_pnp}
    span = float(final["measurements"].times[final["frames"]][-1] - rf.SETTLED_FROM_S)
    stretches = span / 2.0
    values["nees_rough_band"] = {"span_s": span, "stretches": stretches, "half_width": float(1.96 * np.sqrt(24.0 / stretches))}
    values["tuning_gain"] = {"attitude_pct": 100.0 * (1.0 - 3.34 / 3.18), "position_pct": 100.0 * (1.0 - 0.116 / 0.173)}
    values["residual_r_factor"] = values["nees_before_e100"]["mean"] / 6.0
    estimated = (~np.isnan(final["run"].betas[:, 0]))
    values["estimate_frames"] = {"with_estimate": int(estimated.sum()), "frames": int(estimated.size)}


def tuning_guarded() -> None:
    """Summarise the chosen filter with the guard on the tuning sequence."""
    tune = DATA / "sequence_tune"
    measurements = rf.load_measurements(tune / "pnp_meas.csv")
    truth = rf.load_truth(tune / "truth.csv")
    variant = next(item for item in rf.VARIANTS if item.key == rf.CHOSEN_KEY)
    guarded = rf.run_guarded(measurements, variant, rf.FROZEN_GUARD)
    frames = (measurements.times >= rf.SETTLED_FROM_S) & measurements.valid
    values["tuning_guarded"] = rf.summarise(guarded.run, truth, frames)


def figure_walkthrough() -> None:
    """Draw the pipeline walkthrough for the page width, at 300 dpi."""
    import walkthrough

    walkthrough.main(FIGURES / "pipeline_walkthrough.png", (9.5, 6.3), DPI * FULL_WIDTH / 9.5, 0.76)


def figure_gif_strip() -> None:
    """Draw four frames of the tracking GIF, cropped to the target, with their times below."""
    gif = Image.open(ROOT / "results" / "figures" / "final" / "tracking.gif")
    picks = [8, 35, 62, 78]
    started = 598
    figure, axes = plt.subplots(1, 4, figsize=(FULL_WIDTH, FULL_WIDTH / 4 + 0.18))
    times = []
    for axis, index in zip(axes, picks):
        gif.seek(index)
        frame = np.asarray(gif.convert("RGB"))
        axis.imshow(frame[70:290, 130:350])
        time = (2 + int(np.linspace(0, started - 1, gif.n_frames).astype(int)[index])) / 10.0
        times.append(time)
        axis.set_xlabel(f"t = {time:.1f} s", fontsize=8, labelpad=1.5)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.grid(False)
    save_image(figure, "gif_strip")
    values["gif_strip_frames"] = picks
    values["gif_strip_times"] = times


def figure_lighting(val: dict) -> None:
    """Draw val errors by lighting, and the failures and gross poses by range and lighting."""
    solved, back = val["solved"], val["back_lit"]
    figure, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, 2.1), width_ratios=[0.8, 0.8, 1.5])
    for axis, key, label in ((axes[0], "e_q", "Attitude error (deg)"), (axes[1], "e_t", "Position error (m)")):
        box_panel(axis, [val[key][solved & ~back]], ["Normal"], RAW, 0.0, 0.5)
        box_panel(axis, [val[key][solved & back]], ["Back-lit"], RAW, 1.0, 0.5)
        axis.set_xticks([0, 1])
        axis.set_xticklabels(["Normal", "Back-lit"])
        axis.set_ylabel(label)
        axis.set_ylim(bottom=0.0)
    relative = val["e_t"] / val["ranges"]
    gross = solved & ((val["e_q"] > rf.GROSS_ATTITUDE_DEG) | (relative > rf.GROSS_TRANSLATION))
    centres = 0.5 * (RANGE_EDGES_M[:-1] + RANGE_EDGES_M[1:])
    failed_share, gross_share = [], []
    for low, high in zip(RANGE_EDGES_M[:-1], RANGE_EDGES_M[1:]):
        mask = (val["ranges"] >= low) & (val["ranges"] < high)
        failed_share.append(100.0 * (~solved[mask]).mean())
        gross_share.append(100.0 * gross[mask].mean())
    axes[2].bar(centres - 0.9, failed_share, 1.8, color=RAW, label="No pose")
    axes[2].bar(centres + 0.9, gross_share, 1.8, color=OUTLIER, label="Gross pose")
    axes[2].set_xlabel("Range (m)")
    axes[2].set_ylabel("Images (%)")
    axes[2].set_xticks(RANGE_EDGES_M)
    axes[2].legend(loc="upper center", ncol=2)
    axes[2].set_ylim(0.0, 8.0)
    save(figure, "errors_range_lighting")
    values["val_failed_gross_by_range"] = {"failed": failed_share, "gross": gross_share}


def figure_confidence(final: dict) -> None:
    """Draw keypoint confidence and brightness over the test sequence."""
    predictions = np.load(ROOT / "results" / "pnp" / "cloudsat_e100_sequence.npz")
    series = image_series(final["split"], predictions["conf"])
    times = final["measurements"].times
    dim = spans(dim_mask(series["brightness"]), times)
    figure, axes = plt.subplots(3, 1, figsize=(FULL_WIDTH, 3.1), sharex=True)
    weak = (44.0, 47.0)
    for axis in axes:
        for start, end in dim:
            axis.axvspan(start, end, color=GRID, linewidth=0.0)
        axis.axvspan(*weak, color=OUTLIER, alpha=0.12, linewidth=0.0)
    axes[0].plot(times, series["conf_visible"], color=FILTER, label="Mean, visible")
    axes[0].plot(times, series["conf_lowest"], color=RAW, linewidth=0.7, label="Lowest visible")
    axes[0].axhline(pr.CONF_GATE, color=TRUTH, linewidth=0.7, linestyle=(0, (3, 2)), label="Gate, 0.5")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("Confidence")
    axes[0].legend(loc="lower left", ncol=3)
    axes[1].plot(times, series["visible"], color=TRUTH, linewidth=0.8, label="Labelled visible")
    axes[1].plot(times, series["passing"], color=FILTER, label="Confidence above 0.5")
    failed = ~final["measurements"].valid
    axes[1].scatter(times[failed], series["passing"][failed], s=10, color=OUTLIER, zorder=3, label="PnP failed")
    axes[1].set_ylim(0.0, 11.5)
    axes[1].set_ylabel("Keypoints")
    axes[1].legend(loc="lower left", ncol=3)
    axes[2].plot(times, series["brightness"], color=FILTER)
    axes[2].set_ylim(bottom=0.0)
    axes[2].set_ylabel("Box grey level")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_xlim(times[0], times[-1])
    save(figure, "confidence_sequence")
    weak_mask = (times >= weak[0]) & (times < weak[1])
    values["weak_stretch"] = {
        "mean_conf_visible": float(np.nanmean(series["conf_visible"][weak_mask])),
        "lowest_conf": float(np.nanmin(series["conf_lowest"][weak_mask])),
        "min_mean_conf": float(np.nanmin(series["conf_visible"][weak_mask])),
        "attitude_rms_raw": float(np.rad2deg(rf.rms(final["raw"][weak_mask][:, :3]))),
        "attitude_rms_filter": float(np.rad2deg(rf.rms(final["errors"][weak_mask][:, mekf.ALPHA]))),
        "position_rms_raw": rf.rms(final["raw"][weak_mask][:, 3:]),
        "position_rms_filter": rf.rms(final["errors"][weak_mask][:, mekf.POSITION]),
        "position_peak_raw": float(np.nanmax(np.linalg.norm(final["raw"][weak_mask][:, 3:], axis=1))),
        "failed_frames": np.flatnonzero(failed).tolist(),
    }


def main() -> None:
    """Regenerate everything."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    GENERATED.mkdir(parents=True, exist_ok=True)
    final = load_final()
    val = solve_val()
    tuning_guarded()
    for step in (figure_frames, figure_keypoint_overview, table_keypoints, figure_train_grid, figure_range_and_visibility, figure_brightness, eevee_rate, figure_training, figure_nees_variants, error_budget, figure_walkthrough, figure_gif_strip):
        print(step.__name__, flush=True)
        step()
    for step in (figure_keypoint_stats, figure_pnp_by_range, figure_nees_calibration, figure_lighting):
        print(step.__name__, flush=True)
        step(val)
    for step in (figure_autocorrelation, figure_final_errors, figure_raw_vs_filter, figure_nees_nis, table_percentiles, figure_confidence):
        print(step.__name__, flush=True)
        step(final)
    timing_and_band(final)
    shutil.copyfile(ROOT / "configs" / "final.yaml", GENERATED / "final.yaml")
    (GENERATED / "values.json").write_text(json.dumps(values, indent=1), encoding="utf-8")
    print(json.dumps(values, indent=1))


if __name__ == "__main__":
    main()
