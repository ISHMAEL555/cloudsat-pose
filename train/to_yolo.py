"""Convert the rendered labels to the YOLO pose format and package them for Google Drive.

Each image gets a text file with one line:

    class cx cy w h x1 y1 v1 ... x11 y11 v11

Coordinates are normalised to [0, 1]. The renderer's labels use OpenCV pixels, where (0, 0)
is the centre of the top-left pixel, while YOLO measures from the image's corner, so 0.5 px
is added before normalising.

Only visible keypoints are labelled: visible -> 2, occluded -> 0, out of frame -> 0. Ultralytics
treats any non-zero flag as labelled, in the location loss, in the keypoint confidence target
(trained towards 1) and in OKS, so a flag of 1 would teach the model to place hidden points and
to report them as confident. Keypoints with flag 0 are written as all zeros.

Images are hard-linked, so the YOLO folder takes no extra disk space. The check overlays are
drawn from the YOLO text files, not the original labels, so they test the conversion.

Run from the project root:
    .venv/bin/python train/to_yolo.py --zip
"""

import argparse
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "blender"))

from overlay_labels import JPEG_QUALITY, contact_sheet, draw_labels  # noqa: E402

WIDTH = 640
HEIGHT = 480
CLASS_ID = 0
DIGITS = 6
KEYPOINT_COUNT = 11
VISIBLE = 2
ARCHIVE_ROOT = "cloudsat_yolo"
COLAB_PATH = f"/content/{ARCHIVE_ROOT}"
CHECK_DIR = ROOT / "results" / "figures" / "phase3_check"
CHECK_PER_SPLIT = 10
CHECK_SEED = 3
# The most a keypoint may move in a label round trip. Labels hold 3 decimals of a pixel and
# YOLO lines 6 decimals of the image size, which is under 0.001 px.
MAX_ROUND_TRIP_ERROR_PX = 0.002


def yolo_flag(flag: int) -> int:
    """Return the YOLO flag of a render label's flag: 2 if visible, otherwise 0."""
    return VISIBLE if flag == VISIBLE else 0


def to_yolo_line(record: dict, width: int = WIDTH, height: int = HEIGHT) -> str:
    """Return the YOLO pose line of a label; keypoints that are not visible are all zeros."""
    u_min, v_min, u_max, v_max = record["bbox_uv"]
    # Edges in continuous image coordinates, clipped to the image.
    left, right = np.clip([u_min + 0.5, u_max + 0.5], 0.0, width)
    top, bottom = np.clip([v_min + 0.5, v_max + 0.5], 0.0, height)
    values = [
        (left + right) / 2.0 / width,
        (top + bottom) / 2.0 / height,
        (right - left) / width,
        (bottom - top) / height,
    ]
    fields = [str(CLASS_ID)] + [f"{value:.{DIGITS}f}" for value in values]
    for (u, v), flag in zip(record["keypoints_uv"], record["visibility"]):
        if yolo_flag(flag) == 0:
            fields += [f"{0.0:.{DIGITS}f}", f"{0.0:.{DIGITS}f}", "0"]
        else:
            fields += [f"{(u + 0.5) / width:.{DIGITS}f}", f"{(v + 0.5) / height:.{DIGITS}f}", str(VISIBLE)]
    return " ".join(fields)


def from_yolo_line(line: str, width: int = WIDTH, height: int = HEIGHT) -> dict:
    """Return the box, keypoints and visibility of a YOLO line, in OpenCV pixels."""
    fields = line.split()
    cx, cy, w, h = (float(field) for field in fields[1:5])
    keypoints, flags = [], []
    for index in range(5, len(fields), 3):
        keypoints.append(
            [float(fields[index]) * width - 0.5, float(fields[index + 1]) * height - 0.5]
        )
        flags.append(int(fields[index + 2]))
    return {
        "bbox_uv": [
            (cx - w / 2.0) * width - 0.5,
            (cy - h / 2.0) * height - 0.5,
            (cx + w / 2.0) * width - 0.5,
            (cy + h / 2.0) * height - 0.5,
        ],
        "keypoints_uv": keypoints,
        "visibility": flags,
    }


def round_trip_error_px(record: dict, line: str) -> float:
    """Return the largest pixel difference between a label and its YOLO line."""
    decoded = from_yolo_line(line)
    expected = [yolo_flag(flag) for flag in record["visibility"]]
    if decoded["visibility"] != expected:
        return float("inf")
    flags = np.array(expected) > 0
    differences = [np.abs(np.subtract(decoded["bbox_uv"], record["bbox_uv"])).max()]
    if flags.any():
        keypoint_gap = np.subtract(decoded["keypoints_uv"], record["keypoints_uv"])[flags]
        differences.append(np.abs(keypoint_gap).max())
    return float(max(differences))


def dataset_yaml(path: str = COLAB_PATH) -> str:
    """Return the Ultralytics dataset file. Without horizontal flips it needs no flip_idx."""
    return (
        f"path: {path}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"kpt_shape: [{KEYPOINT_COUNT}, 3]\n"
        "names:\n"
        "  0: cloudsat\n"
    )


def link_image(source: Path, target: Path) -> None:
    """Hard-link an image into place, or copy it across file systems."""
    if target.exists():
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def convert_split(split: str, subset: str, out_dir: Path) -> list[dict]:
    """Write one split's images and text files, check them, and return its labels."""
    source = ROOT / "data" / split
    images_dir = out_dir / "images" / subset
    labels_dir = out_dir / "labels" / subset
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    text = (source / "labels.jsonl").read_text(encoding="utf-8")
    records = [json.loads(row) for row in text.splitlines()]
    worst = 0.0
    for record in records:
        image = source / "images" / record["image"]
        if not image.exists():
            raise FileNotFoundError(image)
        line = to_yolo_line(record)
        worst = max(worst, round_trip_error_px(record, line))
        link_image(image, images_dir / record["image"])
        (labels_dir / record["image"]).with_suffix(".txt").write_text(line + "\n", encoding="ascii")
    if worst > MAX_ROUND_TRIP_ERROR_PX:
        raise ValueError(f"{split}: a label moved by {worst:.4f} px in the round trip")
    print(f"{subset}: {len(records)} images, worst round-trip error {worst:.5f} px")
    return records


def write_check_overlays(out_dir: Path, subsets: list[str]) -> None:
    """Draw YOLO labels from the text files on a seeded sample of each subset."""
    rng = np.random.default_rng(CHECK_SEED)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    overlays = []
    for subset in subsets:
        names = sorted(path.stem for path in (out_dir / "images" / subset).glob("*.png"))
        chosen = rng.choice(names, size=min(CHECK_PER_SPLIT, len(names)), replace=False)
        for name in sorted(chosen):
            line = (out_dir / "labels" / subset / f"{name}.txt").read_text(encoding="ascii")
            image = cv2.imread(str(out_dir / "images" / subset / f"{name}.png"))
            overlay = draw_labels(image, from_yolo_line(line))
            cv2.imwrite(str(CHECK_DIR / f"{subset}_{name}.jpg"), overlay, JPEG_QUALITY)
            overlays.append(overlay)
    cv2.imwrite(str(CHECK_DIR / "contact_sheet.jpg"), contact_sheet(overlays), JPEG_QUALITY)
    print(f"Saved {len(overlays)} overlays to {CHECK_DIR}")


def write_zip(out_dir: Path, zip_path: Path) -> None:
    """Package the dataset for Drive. PNGs do not compress further, so entries are stored."""
    files = sorted(path for path in out_dir.rglob("*") if path.is_file() and path.suffix != ".cache")
    extras = [ROOT / "model" / "keypoints_B.json", ROOT / "data" / "K.json"]
    temporary = zip_path.with_suffix(".tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
        for path in files:
            archive.write(path, f"{ARCHIVE_ROOT}/{path.relative_to(out_dir).as_posix()}")
        for path in extras:
            archive.write(path, f"{ARCHIVE_ROOT}/{path.name}")
    os.replace(temporary, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        damaged = archive.testzip()
        count = len(archive.namelist())
    if damaged is not None or count != len(files) + len(extras):
        raise ValueError(f"{zip_path}: damaged entry {damaged}, {count} entries")
    print(f"Saved {zip_path}: {count} files, {zip_path.stat().st_size / 1e9:.2f} GB, checksums verified")


def main() -> None:
    """Convert the splits, draw the check overlays, and optionally build the zip."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "yolo")
    parser.add_argument("--zip", action="store_true")
    parser.add_argument("--no-overlays", action="store_true")
    args = parser.parse_args()

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    convert_split(args.train_split, "train", args.out)
    convert_split(args.val_split, "val", args.out)
    (args.out / "cloudsat.yaml").write_text(dataset_yaml(), encoding="utf-8")
    if not args.no_overlays:
        write_check_overlays(args.out, ["train", "val"])
    if args.zip:
        write_zip(args.out, args.out.parent / f"{ARCHIVE_ROOT}.zip")


if __name__ == "__main__":
    main()
