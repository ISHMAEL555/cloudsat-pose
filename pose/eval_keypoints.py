"""Evaluate the trained keypoint model against the rendered labels and write a report.

Reports the keypoint error, PCK@5px, and how often the confidence passes the Phase 4 filter, per
keypoint, per range bin, and for back-lit against normal images.

YOLO measures pixels from the image's corner, because the labels had 0.5 px added when they were
normalised, and so the model predicts in that frame. The rendered labels and K use OpenCV pixels,
where (0, 0) is the centre of the top-left pixel, so 0.5 px is subtracted from every prediction.

Errors cover the keypoints labelled visible, in images where the model found the satellite. PCK
also counts visible keypoints in missed images, as failures.

Run from the project root:
    .venv/bin/python pose/eval_keypoints.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent.parent
# The 100-epoch run beat the 50-epoch one on val: see docs/weights_comparison.md.
WEIGHTS = ROOT / "runs" / "pose" / "cloudsat_e100" / "weights" / "best.pt"
REPORT_PATH = ROOT / "docs" / "keypoint_eval.md"
PIXEL_CENTRE_OFFSET = 0.5
PCK_THRESHOLD_PX = 5.0
CONF_GATE = 0.5
DETECTION_CONF = 0.25
IMGSZ = 640
VISIBLE = 2
RANGE_EDGES_M = np.arange(10.0, 41.0, 5.0)
FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
ROW_HEADER = (
    "| {} | Images | Missed | Visible points | Median px | Mean px | P95 px | PCK@5px "
    "| Conf > 0.5, visible | Conf > 0.5, hidden |"
)
ROW_RULE = "|---|---|---|---|---|---|---|---|---|---|"


def to_opencv_pixels(predicted_xy: FloatArray) -> FloatArray:
    """Convert predictions from YOLO's corner-origin pixels to the labels' OpenCV pixels."""
    return predicted_xy - PIXEL_CENTRE_OFFSET


def load_labels(path: Path) -> dict:
    """Return a split's labels as arrays: image names, true_uv, flags, ranges, back_lit."""
    records = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]
    return {
        "images": [record["image"] for record in records],
        "true_uv": np.array([record["keypoints_uv"] for record in records], dtype=float),
        "flags": np.array([record["visibility"] for record in records], dtype=int),
        "ranges": np.linalg.norm([record["r_C"] for record in records], axis=1),
        "back_lit": np.array([record["back_lit"] for record in records], dtype=bool),
    }


def keypoint_errors(pred_uv: FloatArray, true_uv: FloatArray) -> FloatArray:
    """Return the pixel distance of each keypoint, shape (N, K); NaN where nothing was detected."""
    return np.linalg.norm(pred_uv - true_uv, axis=2)


def nan_stat(values: FloatArray, function, *args) -> float:
    """Return a statistic of an array, or NaN if the array is empty."""
    return float(function(values, *args)) if values.size else float("nan")


def summarise(
    pred_uv: FloatArray, conf: FloatArray, true_uv: FloatArray, flags: NDArray[np.int64], selected: BoolArray
) -> dict:
    """Return the statistics of the selected keypoints; every array is (N, K) or (N, K, 2).

    A row of conf that is all NaN marks an image without a detection.
    """
    errors = keypoint_errors(pred_uv, true_uv)
    detected = ~np.isnan(conf)
    visible = selected & (flags == VISIBLE)
    hidden = selected & (flags != VISIBLE)
    measured = errors[visible & detected]
    images = selected.any(axis=1)
    return {
        "images": int(images.sum()),
        "missed": int((images & ~detected.any(axis=1)).sum()),
        "visible": int(visible.sum()),
        "median": nan_stat(measured, np.median),
        "mean": nan_stat(measured, np.mean),
        "p95": nan_stat(measured, np.percentile, 95),
        "pck": float((measured <= PCK_THRESHOLD_PX).sum() / visible.sum()) if visible.any() else float("nan"),
        "conf_visible": nan_stat(conf[visible & detected], lambda v: np.mean(v > CONF_GATE)),
        "conf_hidden": nan_stat(conf[hidden & detected], lambda v: np.mean(v > CONF_GATE)),
    }


def signed_bias(pred_uv: FloatArray, true_uv: FloatArray, flags: NDArray[np.int64], conf: FloatArray) -> FloatArray:
    """Return the mean (du, dv) of the visible keypoints: about zero if the pixel frames agree."""
    keep = (flags == VISIBLE) & ~np.isnan(conf)
    return (pred_uv - true_uv)[keep].mean(axis=0)


def format_row(label: str, row: dict) -> str:
    """Return one Markdown table row."""
    return (
        f"| {label} | {row['images']} | {row['missed']} | {row['visible']} | {row['median']:.2f} "
        f"| {row['mean']:.2f} | {row['p95']:.2f} | {100.0 * row['pck']:.1f}% "
        f"| {100.0 * row['conf_visible']:.1f}% | {100.0 * row['conf_hidden']:.1f}% |"
    )


def report_lines(pred_uv: FloatArray, conf: FloatArray, labels: dict, names: list[str]) -> list[str]:
    """Return the Markdown tables of the report; pred_uv is already in OpenCV pixels."""
    true_uv, flags = labels["true_uv"], labels["flags"]
    everything = np.ones(flags.shape, dtype=bool)

    def row(label: str, selected: BoolArray) -> str:
        return format_row(label, summarise(pred_uv, conf, true_uv, flags, selected))

    def images(mask: BoolArray) -> BoolArray:
        return np.broadcast_to(mask[:, None], flags.shape)

    du, dv = signed_bias(pred_uv, true_uv, flags, conf)
    lines = [
        f"Mean signed error after the -0.5 px correction: du = {du:+.3f} px, dv = {dv:+.3f} px. "
        f"Without the correction these would be {du + PIXEL_CENTRE_OFFSET:+.3f} and "
        f"{dv + PIXEL_CENTRE_OFFSET:+.3f} px.",
        "",
        "## Overall",
        "",
        ROW_HEADER.format("Set"),
        ROW_RULE,
        row("All", everything),
        "",
        "## Lighting",
        "",
        ROW_HEADER.format("Lighting"),
        ROW_RULE,
        row("Normal", images(~labels["back_lit"])),
        row("Back-lit", images(labels["back_lit"])),
        "",
        "## Range",
        "",
        ROW_HEADER.format("Range (m)"),
        ROW_RULE,
    ]
    for low, high in zip(RANGE_EDGES_M[:-1], RANGE_EDGES_M[1:]):
        lines.append(row(f"{low:.0f}-{high:.0f}", images((labels["ranges"] >= low) & (labels["ranges"] < high))))
    lines += ["", "## Keypoint", "", ROW_HEADER.format("Keypoint"), ROW_RULE]
    for k, name in enumerate(names):
        selected = np.zeros(flags.shape, dtype=bool)
        selected[:, k] = True
        lines.append(row(f"{k + 1} {name}", selected))
    return lines + [""]


def predict(
    weights: Path, image_dir: Path, images: list[str], device: str | None = None
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return the keypoints and box (u_min, v_min, u_max, v_max) in OpenCV pixels, and the
    keypoint confidences; all NaN for an image without a detection.
    """
    from ultralytics import YOLO  # Only here, so the maths above stays numpy-only.

    model = YOLO(str(weights))
    index = {name: i for i, name in enumerate(images)}
    boxes = np.full((len(images), 4), np.nan)
    pred_uv, conf = None, None
    results = model.predict(
        source=str(image_dir), imgsz=IMGSZ, conf=DETECTION_CONF, max_det=1, stream=True, verbose=False, device=device
    )
    for result in results:
        if pred_uv is None:
            count = result.keypoints.shape[1]
            pred_uv = np.full((len(images), count, 2), np.nan)
            conf = np.full((len(images), count), np.nan)
        if len(result.boxes):
            i = index[Path(result.path).name]
            pred_uv[i] = to_opencv_pixels(result.keypoints.xy[0].cpu().numpy().astype(float))
            conf[i] = result.keypoints.conf[0].cpu().numpy()
            boxes[i] = to_opencv_pixels(result.boxes.xyxy[0].cpu().numpy().astype(float))
    return pred_uv, conf, boxes


def main() -> None:
    """Run the model on a split and write the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--split", default="val")
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    args = parser.parse_args()

    split_dir = ROOT / "data" / args.split
    labels = load_labels(split_dir / "labels.jsonl")
    document = json.loads((ROOT / "model" / "keypoints_B.json").read_text(encoding="utf-8"))
    names = [point["name"] for point in document["keypoints"]]
    pred_uv, conf, _ = predict(args.weights, split_dir / "images", labels["images"])
    lines = [
        "# Keypoint evaluation",
        "",
        f"Generated by `pose/eval_keypoints.py` on the {args.split} split, from "
        f"`{args.weights.parent.parent.name}/weights/{args.weights.name}`. "
        f"Detection confidence {DETECTION_CONF}, one detection per image. Errors are in pixels of the "
        "640x480 image and cover keypoints labelled visible, in images with a detection; PCK also "
        "counts visible keypoints in missed images as failures. Hidden means occluded or out of frame.",
        "",
    ]
    report = "\n".join(lines + report_lines(pred_uv, conf, labels, names))
    args.report.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
