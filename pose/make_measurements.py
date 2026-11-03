"""Run the PnP pipeline on a rendered sequence and write its pnp_meas.csv for the filter.

Uses the chosen settings and the calibrated R as they stand: nothing is fitted here. For the
sequence in data/sequence/, pose/calibrate_r.py writes the file as part of the validation.

Run from the project root:
    OPENBLAS_NUM_THREADS=1 .venv/bin/python pose/make_measurements.py --split sequence_tune
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pose.calibrate_r import MEASUREMENTS_NAME, longest_gap, run_split, write_measurements  # noqa: E402
from pose.eval_keypoints import WEIGHTS  # noqa: E402


def main() -> None:
    """Solve every frame of a split and write the measurements."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    document = json.loads((ROOT / "model" / "keypoints_B.json").read_text(encoding="utf-8"))
    points_b = np.array([point["p_B"] for point in document["keypoints"]])
    k = np.array(json.loads((ROOT / "data" / "K.json").read_text(encoding="utf-8"))["K"])

    split_dir = ROOT / "data" / args.split
    result = run_split(args.split, args.weights, points_b, k, args.device)
    times = np.genfromtxt(split_dir / "truth.csv", delimiter=",", skip_header=1, usecols=1)
    write_measurements(split_dir / MEASUREMENTS_NAME, times, result["run"], result["diagonals"])
    solved = result["run"]["solved"]
    print(
        f"{args.split}: solved {int(solved.sum())} of {solved.size} frames, longest gap {longest_gap(solved)}, "
        f"reasons {sorted(set(result['run']['reasons']))}"
    )


if __name__ == "__main__":
    main()
