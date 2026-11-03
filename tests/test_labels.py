"""Tests for reading labels left behind by an interrupted run."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "blender"))

from labels import load_labels  # noqa: E402


def write_records(path: Path, names: list[str], tail: str = "") -> None:
    lines = "".join(json.dumps({"image": name}) + "\n" for name in names)
    path.write_text(lines + tail, encoding="utf-8")


def test_a_missing_file_gives_no_labels(tmp_path: Path) -> None:
    assert load_labels(tmp_path / "labels.jsonl") == {}


def test_an_intact_file_is_read_and_left_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    write_records(path, ["a.png", "b.png"])
    before = path.read_bytes()
    assert set(load_labels(path)) == {"a.png", "b.png"}
    assert path.read_bytes() == before


def test_a_cut_line_is_removed_so_the_next_label_survives(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    write_records(path, ["a.png", "b.png"], tail='{"image": "c.png", "be')
    assert set(load_labels(path)) == {"a.png", "b.png"}

    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps({"image": "c.png"}) + "\n")
    assert set(load_labels(path)) == {"a.png", "b.png", "c.png"}


def test_a_valid_last_line_without_a_newline_is_kept_and_terminated(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_text(json.dumps({"image": "a.png"}), encoding="utf-8")
    assert set(load_labels(path)) == {"a.png"}
    assert path.read_text(encoding="utf-8").endswith("\n")
