"""Draw one frame's way through the pipeline, as results/figures/final/pipeline_walkthrough.png.

The frame is the one in data/sequence/ with a keypoint rejected by RANSAC. The filter pose comes from the
saved final run: the filter does not run again. PnP is solved again with the frozen seed, and that
solution is checked against the stored measurement.

Run from the project root:
    OPENBLAS_NUM_THREADS=1 .venv/bin/python walkthrough.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from filter import mekf  # noqa: E402
from filter import run_filter as rf  # noqa: E402
from pose import pnp_ransac  # noqa: E402
from pose.attitude import beta_to_dcm, dcm_to_beta  # noqa: E402
from pose.camera import body_to_camera, project_points  # noqa: E402
from pose.eval_pnp import SEED, box_diagonals  # noqa: E402
from run_sequence import AXIS_COLOURS, load_run, overlay_points  # noqa: E402

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
SPLIT_DIR = ROOT / "data" / "sequence"
RUN_PATH = ROOT / "results" / "final" / "run.npz"
PREDICTIONS_PATH = ROOT / "results" / "pnp" / "cloudsat_e100_sequence.npz"
EDGES_PATH = ROOT / "model" / "edges_B.npz"
OUTPUT_PATH = ROOT / "results" / "figures" / "final" / "pipeline_walkthrough.png"
CROP_MARGIN = 0.28
MEASUREMENT_TOLERANCE = 1e-5
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
MUTED = "#52514e"
BOX_COLOUR = "#ffffff"
INLIER_COLOUR = "#35d07f"
OUTLIER_COLOUR = "#ff4d4d"
BELOW_GATE_COLOUR = "#b8b8b8"
ESTIMATE_COLOUR = "#7fb6ff"
TRUTH_COLOUR = "#ffffff"
CONFIDENCE_LOW = "#b86a00"
CONFIDENCE_HIGH = "#ffe45c"


def project_edges(edges_b: FloatArray, dcm_bc: FloatArray, r_c: FloatArray, k: FloatArray) -> FloatArray:
    """Return the model's edges in pixels, shape (n, 2, 2)."""
    points = project_points(k, body_to_camera(edges_b.reshape(-1, 3), dcm_bc, r_c))
    return points.reshape(-1, 2, 2)


def crop_limits(box: FloatArray, width: int, height: int, margin: float = CROP_MARGIN) -> tuple[float, float, float, float]:
    """Return a square crop around a box with a margin, kept inside the image as far as it fits."""
    left, top, right, bottom = box
    half = 0.5 * max(right - left, bottom - top) * (1.0 + 2.0 * margin)
    centre_x = float(np.clip(0.5 * (left + right), half, width - half))
    centre_y = float(np.clip(0.5 * (top + bottom), half, height - half))
    return centre_x - half, centre_x + half, centre_y - half, centre_y + half


def pose_errors(beta_true: FloatArray, r_true: FloatArray, beta: FloatArray, r: FloatArray) -> tuple[float, float]:
    """Return an estimate's attitude error in degrees and its position error in metres."""
    return float(np.rad2deg(np.linalg.norm(mekf.attitude_error(beta_true, beta)))), float(np.linalg.norm(r_true - r))


def show_crop(axis, image: np.ndarray, limits: tuple[float, float, float, float], title: str, font_size: float = 11.5) -> None:
    """Show the image's crop, in OpenCV pixels, where integers are pixel centres."""
    axis.imshow(image, cmap="gray", vmin=0, vmax=255)
    axis.set_xlim(limits[0], limits[1])
    axis.set_ylim(limits[3], limits[2])
    axis.set_autoscale_on(False)
    axis.set_anchor("N")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title(title, loc="left", fontsize=font_size, color=TEXT)


def draw_pose(axis, edges: FloatArray, beta: FloatArray, r: FloatArray, points_b: FloatArray, k: FloatArray, colour: str, width: float) -> None:
    """Draw the model's edges and the body axes at a pose."""
    from matplotlib.collections import LineCollection

    axis.add_collection(LineCollection(edges, colors=colour, linewidths=width, alpha=0.85))
    _, ends, origin = overlay_points(beta, r, points_b, k)
    for name, end in ends.items():
        rgb = tuple(value / 255.0 for value in AXIS_COLOURS[name])
        axis.plot([origin[0], end[0]], [origin[1], end[1]], color=rgb, linewidth=2.4, solid_capstyle="round")
        axis.annotate(name, end, xytext=(4, 4), textcoords="offset points", color=rgb, fontsize=11, fontweight="bold")


def main(output: Path = OUTPUT_PATH, figure_size: tuple[float, float] = (15.0, 10.0), dpi: float = 120.0, font_scale: float = 1.0) -> None:
    """Draw the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    document = json.loads((ROOT / "model" / "keypoints_B.json").read_text(encoding="utf-8"))
    points_b = np.array([point["p_B"] for point in document["keypoints"]])
    names = [point["name"] for point in document["keypoints"]]
    k = np.array(json.loads((ROOT / "data" / "K.json").read_text(encoding="utf-8"))["K"])
    predictions = np.load(PREDICTIONS_PATH)
    records = [json.loads(row) for row in (SPLIT_DIR / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    measurements = rf.load_measurements(SPLIT_DIR / "pnp_meas.csv")
    truth = rf.load_truth(SPLIT_DIR / "truth.csv")
    run = load_run(RUN_PATH).run
    edges_b = np.load(EDGES_PATH)["edges"].astype(float)

    pred_uv, conf, boxes = predictions["pred_uv"], predictions["conf"], predictions["boxes"]
    diagonals = box_diagonals(boxes)
    solved = [
        pnp_ransac.solve_pose(points_b, pred_uv[i], conf[i], k, diagonals[i], pnp_ransac.DEFAULT_MODE, pnp_ransac.DEFAULT_MIN_INLIERS, np.random.default_rng([SEED, i]))
        for i in np.flatnonzero(measurements.valid)
    ]
    frames = np.flatnonzero(measurements.valid)
    rejected_frames = frames[[bool((result.candidates & ~result.inliers).any()) for result in solved]]
    if rejected_frames.size == 0:
        raise ValueError("No frame in data/sequence/ has a keypoint rejected by RANSAC")
    frame = int(rejected_frames[0])
    result = solved[int(np.searchsorted(frames, frame))]
    beta_pnp = dcm_to_beta(result.dcm_bc)
    if np.linalg.norm(mekf.attitude_error(beta_pnp, measurements.betas[frame])) > MEASUREMENT_TOLERANCE or np.linalg.norm(result.r_c - measurements.positions[frame]) > MEASUREMENT_TOLERANCE:
        raise ValueError("The PnP solution does not match the stored measurement")

    with Image.open(SPLIT_DIR / "images" / records[frame]["image"]) as opened:
        image = np.asarray(opened.convert("L"))
    limits = crop_limits(boxes[frame], image.shape[1], image.shape[0])
    uv, confidence = pred_uv[frame], conf[frame]
    candidates, inliers = result.candidates, result.inliers
    outliers = candidates & ~inliers
    residuals = np.linalg.norm(project_points(k, body_to_camera(points_b, result.dcm_bc, result.r_c)) - uv, axis=1)
    beta_true, r_true = truth.betas[frame], truth.positions[frame]
    beta_filter, r_filter = run.betas[frame], run.positions[frame]
    pnp_angle, pnp_distance = pose_errors(beta_true, r_true, beta_pnp, result.r_c)
    filter_angle, filter_distance = pose_errors(beta_true, r_true, beta_filter, r_filter)
    edges_pnp = project_edges(edges_b, result.dcm_bc, result.r_c, k)
    edges_filter = project_edges(edges_b, beta_to_dcm(beta_filter), r_filter, k)
    edges_true = project_edges(edges_b, beta_to_dcm(beta_true), r_true, k)

    plt.rcParams.update({"font.size": 10 * font_scale, "text.color": TEXT})
    title_size, note_size = 11.5 * font_scale, 10.5 * font_scale
    figure, axes = plt.subplots(2, 3, figsize=figure_size, facecolor=SURFACE)
    (input_axis, keypoint_axis, ransac_axis), (pnp_axis, filter_axis, key_axis) = axes

    input_axis.imshow(image, cmap="gray", vmin=0, vmax=255)
    input_axis.set_anchor("N")
    input_axis.add_patch(Rectangle((limits[0], limits[2]), limits[1] - limits[0], limits[3] - limits[2], fill=False, edgecolor=BOX_COLOUR, linewidth=0.9, linestyle=(0, (3, 3))))
    input_axis.set_xticks([])
    input_axis.set_yticks([])
    input_axis.set_title(f"1. Input image, frame {frame} (dashed: the crop)", loc="left", fontsize=title_size)

    show_crop(keypoint_axis, image, limits, "2. YOLO box and 11 keypoints, by confidence", title_size)
    left, top, right, bottom = boxes[frame]
    keypoint_axis.add_patch(Rectangle((left, top), right - left, bottom - top, fill=False, edgecolor=BOX_COLOUR, linewidth=1.2))
    ramp = LinearSegmentedColormap.from_list("confidence", [CONFIDENCE_LOW, CONFIDENCE_HIGH])
    norm = Normalize(0.0, 1.0)
    for index, (point, value) in enumerate(zip(uv, confidence)):
        colour = ramp(norm(value))
        filled = value >= pnp_ransac.CONF_GATE
        keypoint_axis.scatter(*point, s=92.0, facecolors=[colour] if filled else "none", edgecolors=[colour] if not filled else "#0b0b0b", linewidths=2.0 if not filled else 0.6, zorder=3)
        label = keypoint_axis.annotate(str(index + 1), point, xytext=(6, 5), textcoords="offset points", color="#ffffff", fontsize=9, zorder=4)
        label.set_path_effects([patheffects.withStroke(linewidth=2.2, foreground="#0b0b0b")])
    bar_axis = key_axis.inset_axes([0.03, 0.47, 0.72, 0.035])
    bar = figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=ramp), cax=bar_axis, orientation="horizontal")
    bar.set_label("Panel 2: keypoint confidence (hollow: below 0.5)", color=MUTED, fontsize=9.5 * font_scale)
    bar.ax.tick_params(colors=MUTED, labelsize=9 * font_scale, length=0)
    bar.outline.set_visible(False)

    show_crop(ransac_axis, image, limits, f"3. RANSAC: {int(inliers.sum())} inliers, {int(outliers.sum())} outlier", title_size)
    for mask, colour in ((inliers, INLIER_COLOUR), (outliers, OUTLIER_COLOUR)):
        ransac_axis.scatter(uv[mask, 0], uv[mask, 1], s=92.0, facecolors=colour, edgecolors="#0b0b0b", linewidths=0.6, zorder=3)
    gated = ~candidates
    ransac_axis.scatter(uv[gated, 0], uv[gated, 1], s=78.0, facecolors="none", edgecolors=BELOW_GATE_COLOUR, linewidths=1.3, zorder=3)
    for index in np.flatnonzero(outliers):
        ransac_axis.annotate(f"{residuals[index]:.1f} px, limit {result.threshold_px:.1f} px", uv[index], xytext=(-34, -15), textcoords="offset points", color=OUTLIER_COLOUR, fontsize=10, fontweight="bold")

    show_crop(pnp_axis, image, limits, f"4. PnP pose: {pnp_angle:.2f} deg, {pnp_distance:.3f} m from truth", title_size)
    draw_pose(pnp_axis, edges_pnp, beta_pnp, result.r_c, points_b, k, ESTIMATE_COLOUR, 0.7)

    show_crop(filter_axis, image, limits, f"5. Filter pose: {filter_angle:.2f} deg, {filter_distance:.3f} m from truth", title_size)
    filter_axis.add_collection(LineCollection(edges_true, colors=TRUTH_COLOUR, linewidths=0.35, alpha=0.9, zorder=4))
    draw_pose(filter_axis, edges_filter, beta_filter, r_filter, points_b, k, ESTIMATE_COLOUR, 0.7)

    key_axis.axis("off")
    handles = [
        Line2D([], [], marker="o", linestyle="", markerfacecolor=INLIER_COLOUR, markeredgecolor="#0b0b0b", markersize=9, label="RANSAC inlier"),
        Line2D([], [], marker="o", linestyle="", markerfacecolor=OUTLIER_COLOUR, markeredgecolor="#0b0b0b", markersize=9, label="RANSAC outlier"),
        Line2D([], [], marker="o", linestyle="", markerfacecolor="none", markeredgecolor=BELOW_GATE_COLOUR, markersize=9, label="Below the confidence gate, not used"),
        Line2D([], [], color=ESTIMATE_COLOUR, linewidth=1.4, label="Model edges at the estimated pose"),
        Line2D([], [], color=MUTED, linewidth=0.7, label="Panel 5: true pose, as thin white edges"),
        *(Line2D([], [], color=tuple(value / 255.0 for value in AXIS_COLOURS[name]), linewidth=2.4, label=f"Body {name} axis, 2 m") for name in ("x", "y", "z")),
    ]
    key_axis.legend(handles=handles, frameon=False, loc="upper left", fontsize=note_size, bbox_to_anchor=(0.0, 1.03))
    outlier_names = ", ".join(names[index] for index in np.flatnonzero(outliers))
    notes = (
        f"t = {measurements.times[frame]:.1f} s, range {np.linalg.norm(r_true):.1f} m\n\n"
        f"The only frame of {measurements.times.size} with a keypoint\nrejected by RANSAC: {outlier_names}\n"
        f"(confidence {confidence[outliers][0]:.2f}).\n\n"
        f"Below the gate: {int(gated.sum())} keypoints. Model edges\nare drawn without hidden-line removal."
    )
    key_axis.text(0.02, 0.31, notes, transform=key_axis.transAxes, va="top", fontsize=note_size, color=MUTED, linespacing=1.3)

    figure.tight_layout()
    figure.savefig(output, dpi=dpi, facecolor=SURFACE)
    plt.close(figure)
    print(f"frame {frame}, PnP {pnp_angle:.2f} deg {pnp_distance:.3f} m, filter {filter_angle:.2f} deg {filter_distance:.3f} m, {output.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
