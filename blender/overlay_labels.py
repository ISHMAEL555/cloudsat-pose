"""Draw the labels on rendered images, to check them by eye.

Filled green is a visible keypoint and hollow red an occluded one; the box is the bounding
box. Also saves a contact sheet of all the images.

Run from the project root:
    .venv/bin/python blender/overlay_labels.py --split check_cycles --out results/figures/phase2_check/cycles
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GREEN = (80, 255, 80)
RED = (60, 60, 255)
YELLOW = (0, 220, 255)
SCALE = 2
SHEET_COLUMNS = 5
SHEET_TILE = (320, 240)
JPEG_QUALITY = (cv2.IMWRITE_JPEG_QUALITY, 90)


def draw_labels(image: np.ndarray, record: dict, scale: int = SCALE) -> np.ndarray:
    """Return the image enlarged with the record's box and numbered keypoints drawn on."""
    canvas = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    def to_canvas(u: float, v: float) -> tuple[int, int]:
        # OpenCV pixel centres are at integers, so enlarged centres sit at scale * (u + 0.5).
        return int(round(scale * (u + 0.5))), int(round(scale * (v + 0.5)))

    u_min, v_min, u_max, v_max = record["bbox_uv"]
    cv2.rectangle(canvas, to_canvas(u_min, v_min), to_canvas(u_max, v_max), YELLOW, 1)
    for number, ((u, v), flag) in enumerate(zip(record["keypoints_uv"], record["visibility"]), 1):
        if flag == 0:
            continue
        centre = to_canvas(u, v)
        colour = GREEN if flag == 2 else RED
        cv2.circle(canvas, centre, 4, colour, -1 if flag == 2 else 1, cv2.LINE_AA)
        position = (centre[0] + 5, centre[1] - 5)
        cv2.putText(canvas, str(number), position, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, str(number), position, cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
    if record.get("back_lit"):
        cv2.putText(canvas, "back-lit", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, YELLOW, 1, cv2.LINE_AA)
    return canvas


def contact_sheet(images: list[np.ndarray], columns: int = SHEET_COLUMNS) -> np.ndarray:
    """Return the images tiled into rows, padding the last row with black."""
    tiles = [cv2.resize(image, SHEET_TILE, interpolation=cv2.INTER_AREA) for image in images]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % columns)
    rows = [np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)]
    return np.vstack(rows)


def main() -> None:
    """Write one overlay per image and a contact sheet."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    split_dir = ROOT / "data" / args.split
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in (split_dir / "labels.jsonl").read_text().splitlines()]
    overlays = []
    for record in records:
        image = cv2.imread(str(split_dir / "images" / record["image"]))
        overlay = draw_labels(image, record)
        # JPEG: these are for checking by eye, and noisy PNGs are about 1 MB each.
        cv2.imwrite(str(out_dir / Path(record["image"]).with_suffix(".jpg")), overlay, JPEG_QUALITY)
        overlays.append(overlay)
    cv2.imwrite(str(out_dir / "contact_sheet.jpg"), contact_sheet(overlays), JPEG_QUALITY)
    print(f"Saved {len(overlays)} overlays to {out_dir}")


if __name__ == "__main__":
    main()
