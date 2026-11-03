"""Train YOLOv8n-pose on the local GPU, with the same settings as train/train.ipynb.

Reads data/yolo/ and writes to runs/pose/cloudsat/. Rerunning the same command after a crash or
a power loss continues from last.pt, which Ultralytics saves every epoch. Rerunning it after the
run has finished is an error: told to resume a finished last.pt, Ultralytics would silently start
a new training in another folder.

Ultralytics lowers the batch by itself if memory runs out in the first epoch. Later on it raises
the error instead, so here the run then resumes with the fallback batch.

Run from the project root:
    setsid nohup .venv/bin/python train/train_local.py >> data/train.log 2>&1 < /dev/null &
"""

import argparse
import gc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO

from to_yolo import VISIBLE, dataset_yaml

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "yolo"
OUT_DIR = ROOT / "runs" / "pose" / "cloudsat"
WEIGHTS = "yolov8n-pose.pt"
DEVICE = 0
BATCHES = (32, 16)
SETTINGS = {
    "imgsz": 640,
    "epochs": 50,
    "patience": 10,
    "fliplr": 0.0,
    "mosaic": 0.0,
    "degrees": 0.0,
    "scale": 0.3,
    "translate": 0.1,
    "seed": 0,
}


def check_labels(data_dir: Path) -> None:
    """Raise if a split is empty, an image has no label, or a keypoint flag breaks the 2/0 rule."""
    for split in ("train", "val"):
        images = {path.stem for path in (data_dir / "images" / split).glob("*.png")}
        labels = list((data_dir / "labels" / split).glob("*.txt"))
        if not images or images != {path.stem for path in labels}:
            raise ValueError(f"{split}: {len(images)} images do not match {len(labels)} labels")
        flags = {flag for path in labels for flag in path.read_text(encoding="ascii").split()[7::3]}
        if not flags <= {"0", str(VISIBLE)}:
            raise ValueError(f"{split}: keypoint flags {sorted(flags)}; rerun train/to_yolo.py")


def is_out_of_memory(error: BaseException) -> bool:
    """Return whether an error reports that the GPU ran out of memory."""
    return "out of memory" in str(error).lower()


def train_with_fallback(train_once: Callable[[int], Any], batches: tuple[int, ...] = BATCHES) -> Any:
    """Train with the first batch size, moving to the next one each time memory runs out."""
    for batch in batches[:-1]:
        try:
            return train_once(batch)
        except RuntimeError as error:
            if not is_out_of_memory(error):
                raise
            print(f"Out of memory at batch={batch}: {error}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    return train_once(batches[-1])


def is_finished(last: Path) -> bool:
    """Return whether a last.pt belongs to a finished run, which Ultralytics marks with epoch -1."""
    return torch.load(last, map_location="cpu", weights_only=False).get("epoch", -1) < 0


def train_once(batch: int, data_yaml: Path, out_dir: Path = OUT_DIR, settings: dict = SETTINGS) -> Any:
    """Train from the pretrained weights, or continue from last.pt if there is one."""
    last = out_dir / "weights" / "last.pt"
    if last.exists():
        if is_finished(last):
            raise RuntimeError(f"{out_dir} holds a finished run; move it away to train again")
        print(f"Resuming from {last} with batch={batch}", flush=True)
        return YOLO(str(last)).train(resume=True, batch=batch, device=DEVICE)
    print(f"Starting with batch={batch}", flush=True)
    return YOLO(WEIGHTS).train(
        data=str(data_yaml),
        project=str(out_dir.parent),
        name=out_dir.name,
        exist_ok=True,
        batch=batch,
        device=DEVICE,
        **settings,
    )


def main() -> None:
    """Check the GPU and the labels, write the local dataset file, and train."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=SETTINGS["epochs"])
    parser.add_argument("--name", default=OUT_DIR.name, help="run folder under runs/pose/")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU; training on the CPU would take far too long")
    check_labels(DATA_DIR)
    # The zip's dataset file points at Colab, so the local run has its own.
    data_yaml = DATA_DIR / "cloudsat_local.yaml"
    data_yaml.write_text(dataset_yaml(str(DATA_DIR)), encoding="utf-8")
    out_dir = OUT_DIR.parent / args.name
    settings = {**SETTINGS, "epochs": args.epochs}
    train_with_fallback(lambda batch: train_once(batch, data_yaml, out_dir, settings))
    print("TRAINING DONE", flush=True)


if __name__ == "__main__":
    main()
