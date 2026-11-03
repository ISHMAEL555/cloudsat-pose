"""Tests for the local training script."""

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

import train_local as t  # noqa: E402


def notebook_settings() -> dict:
    document = json.loads((ROOT / "train" / "train.ipynb").read_text(encoding="utf-8"))
    cell = next(
        "".join(cell["source"]) for cell in document["cells"] if "".join(cell["source"]).startswith("# Settings\n")
    )
    namespace: dict = {}
    exec(cell, namespace)  # noqa: S102
    return namespace["TRAIN_ARGS"]


def test_settings_match_the_notebook() -> None:
    assert {**t.SETTINGS, "batch": t.BATCHES[0]} == notebook_settings()
    assert t.BATCHES == (32, 16)


def test_out_of_memory_moves_to_the_next_batch() -> None:
    tried = []

    def train(batch: int) -> str:
        tried.append(batch)
        if batch == 32:
            raise RuntimeError("CUDA out of memory. Tried to allocate 20 MiB")
        return "done"

    assert t.train_with_fallback(train) == "done"
    assert tried == [32, 16]


def test_first_batch_is_used_when_memory_is_enough() -> None:
    tried = []
    t.train_with_fallback(lambda batch: tried.append(batch))
    assert tried == [32]


def test_other_errors_are_not_swallowed() -> None:
    def train(batch: int) -> None:
        raise RuntimeError("something else")

    with pytest.raises(RuntimeError, match="something else"):
        t.train_with_fallback(train)


def test_out_of_memory_at_the_last_batch_is_raised() -> None:
    def train(batch: int) -> None:
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        t.train_with_fallback(train)


def test_finished_run_is_refused_and_an_interrupted_one_is_not(tmp_path: Path) -> None:
    last = tmp_path / "weights" / "last.pt"
    last.parent.mkdir()
    torch.save({"epoch": 7}, last)
    assert not t.is_finished(last)
    torch.save({"epoch": -1}, last)
    assert t.is_finished(last)
    with pytest.raises(RuntimeError, match="finished"):
        t.train_once(32, tmp_path / "data.yaml", tmp_path)


def write_dataset(root: Path, flag: str, extra_image: bool = False) -> Path:
    line = f"0 0.5 0.5 0.2 0.2 0.5 0.5 {flag}\n"
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        (root / "images" / split / "a.png").touch()
        (root / "labels" / split / "a.txt").write_text(line, encoding="ascii")
    if extra_image:
        (root / "images" / "val" / "b.png").touch()
    return root


def test_check_labels_accepts_visible_and_absent_flags(tmp_path: Path) -> None:
    t.check_labels(write_dataset(tmp_path, "2"))


def test_check_labels_rejects_flag_one(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="flags"):
        t.check_labels(write_dataset(tmp_path, "1"))


def test_check_labels_rejects_an_image_without_a_label(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="do not match"):
        t.check_labels(write_dataset(tmp_path, "2", extra_image=True))
