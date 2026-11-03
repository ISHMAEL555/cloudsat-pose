"""Tests for the Colab training notebook: its settings and its error maths, run from the cells."""

import json
from pathlib import Path

import numpy as np
import pytest

NOTEBOOK = Path(__file__).resolve().parent.parent / "train" / "train.ipynb"


def code_cells() -> list[str]:
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code"]


def run_cell(marker: str, namespace: dict) -> dict:
    """Run the code cell whose first line is the marker comment."""
    cell = next(source for source in code_cells() if source.startswith(f"# {marker}\n"))
    exec(cell, namespace)  # noqa: S102
    return namespace


@pytest.fixture
def helpers() -> dict:
    return run_cell("Per-keypoint error helpers", run_cell("Settings", {}))


def test_notebook_is_saved_without_outputs() -> None:
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert document["nbformat"] == 4
    for cell in document["cells"]:
        assert not cell.get("outputs")


def test_every_code_cell_compiles() -> None:
    for source in code_cells():
        python = "\n".join(line for line in source.splitlines() if not line.startswith("%"))
        compile(python, "cell", "exec")


def test_training_settings_match_the_phase_3_plan() -> None:
    settings = run_cell("Settings", {})
    assert settings["TRAIN_ARGS"] == {
        "imgsz": 640,
        "epochs": 50,
        "batch": 32,
        "patience": 10,
        "fliplr": 0.0,
        "mosaic": 0.0,
        "degrees": 0.0,
        "scale": 0.3,
        "translate": 0.1,
        "seed": 0,
    }


def test_results_are_saved_to_the_drive_folder() -> None:
    settings = run_cell("Settings", {})
    assert settings["DRIVE_DIR"] == Path("/content/drive/MyDrive/cloudsat_pose")
    assert settings["DATASET_DIR"] == Path("/content/cloudsat_yolo")
    assert any("best.pt" in source and "results.csv" in source and "DRIVE_DIR" in source for source in code_cells())


def test_read_label_returns_pixels_and_flags(helpers: dict, tmp_path: Path) -> None:
    path = tmp_path / "label.txt"
    path.write_text("0 0.5 0.5 0.2 0.2 0.5 0.25 2 0.0 0.0 0\n", encoding="ascii")
    xy, flags = helpers["read_label"](path)
    assert xy == pytest.approx(np.array([[320.0, 120.0], [0.0, 0.0]]))
    assert flags.tolist() == [2, 0]


def test_errors_cover_only_visible_keypoints_in_detected_images(helpers: dict) -> None:
    true_xy = np.zeros((3, 2, 2))
    pred_xy = np.zeros((3, 2, 2))
    pred_xy[0] = [[3.0, 4.0], [100.0, 0.0]]
    pred_xy[1] = [[0.0, 1.0], [0.0, 2.0]]
    pred_xy[2] = np.nan
    pred_conf = np.array([[0.9, 0.2], [0.8, 0.7], [np.nan, np.nan]])
    flags = np.array([[2, 0], [2, 2], [2, 2]])
    first, second = helpers["per_keypoint_table"](pred_xy, pred_conf, true_xy, flags)
    assert first["visible"] == 2
    assert first["median"] == pytest.approx(3.0)
    assert first["mean"] == pytest.approx(3.0)
    # The 100 px error is on a keypoint labelled hidden, so only the 2 px one counts.
    assert second["visible"] == 1
    assert second["mean"] == pytest.approx(2.0)


def test_confidence_gate_rates_split_visible_from_hidden(helpers: dict) -> None:
    pred_xy = np.zeros((4, 1, 2))
    true_xy = np.zeros((4, 1, 2))
    pred_conf = np.array([[0.9], [0.4], [0.6], [0.1]])
    flags = np.array([[2], [2], [0], [0]])
    row = helpers["per_keypoint_table"](pred_xy, pred_conf, true_xy, flags)[0]
    assert row["gate_visible"] == pytest.approx(0.5)
    assert row["gate_hidden"] == pytest.approx(0.5)


def test_a_keypoint_with_no_data_reports_nan_without_failing(helpers: dict) -> None:
    pred = np.full((2, 1, 2), np.nan)
    row = helpers["per_keypoint_table"](pred, np.full((2, 1), np.nan), np.zeros((2, 1, 2)), np.array([[2], [0]]))[0]
    assert row["visible"] == 0
    assert np.isnan([row["median"], row["mean"], row["p95"], row["gate_visible"], row["gate_hidden"]]).all()
