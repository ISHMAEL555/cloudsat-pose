"""Report counts, range histogram, back-lit fraction and keypoint visibility per split.

Run from the project root: .venv/bin/python blender/dataset_stats.py train val
"""

import json
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent.parent
RANGE_EDGES_M = np.arange(10.0, 41.0, 5.0)


def ranges_m(records: list[dict]) -> NDArray[np.float64]:
    """Return the range of each label, in metres."""
    return np.linalg.norm([record["r_C"] for record in records], axis=1)


def range_histogram(records: list[dict]) -> NDArray[np.int64]:
    """Return the image count in each range bin of RANGE_EDGES_M."""
    return np.histogram(ranges_m(records), bins=RANGE_EDGES_M)[0]


def back_lit_fraction(records: list[dict]) -> float:
    """Return the fraction of images that are back-lit."""
    return float(np.mean([record["back_lit"] for record in records]))


def visibility_rates(records: list[dict]) -> NDArray[np.float64]:
    """Return per-keypoint fractions, one row per flag: visible, occluded, out of frame."""
    flags = np.array([record["visibility"] for record in records])
    return np.array([(flags == flag).mean(axis=0) for flag in (2, 1, 0)])


def report(split: str) -> None:
    """Print the statistics of one split."""
    split_dir = ROOT / "data" / split
    records = [json.loads(line) for line in (split_dir / "labels.jsonl").read_text().splitlines()]
    images = {path.name for path in (split_dir / "images").glob("*.png")}
    names = [record["image"] for record in records]
    print(f"\n=== {split}")
    print(f"images {len(images)}, labels {len(records)}, unique labels {len(set(names))}, "
          f"labels without an image {len(set(names) - images)}, images without a label {len(images - set(names))}")
    counts = range_histogram(records)
    print(f"range min {ranges_m(records).min():.2f} m, max {ranges_m(records).max():.2f} m")
    for low, high, count in zip(RANGE_EDGES_M[:-1], RANGE_EDGES_M[1:], counts):
        print(f"  {low:4.0f}-{high:2.0f} m: {count:5d}  {100.0 * count / len(records):5.1f}%")
    print(f"back-lit fraction {100.0 * back_lit_fraction(records):.2f}%")
    visible, occluded, out = visibility_rates(records)
    print(" id  visible  occluded  out of frame")
    for number, (v, o, f) in enumerate(zip(visible, occluded, out), start=1):
        print(f" {number:2d}  {100.0 * v:6.1f}%  {100.0 * o:7.1f}%  {100.0 * f:11.1f}%")


def main() -> None:
    """Report each split named on the command line."""
    for split in sys.argv[1:]:
        report(split)


if __name__ == "__main__":
    main()
