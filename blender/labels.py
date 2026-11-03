"""Read and repair labels.jsonl files, which an interrupted run can leave cut short."""

import json
from pathlib import Path


def load_labels(path: Path) -> dict[str, dict]:
    """Return finished labels by image name, rewriting the file if it holds a damaged line.

    Without the rewrite, the next label would be appended to the end of the damaged line
    and be lost with it.
    """
    if not path.exists():
        return {}
    labels: dict[str, dict] = {}
    text = path.read_text(encoding="utf-8")
    damaged = bool(text) and not text.endswith("\n")
    for line in text.splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            damaged = True
            continue
        labels[record["image"]] = record
    if damaged:
        lines = [json.dumps(record) + "\n" for record in labels.values()]
        path.write_text("".join(lines), encoding="utf-8")
    return labels
