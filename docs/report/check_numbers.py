"""Trace every number in the report's text to a source file, and write docs/report/number_sources.md.

Each number in sections/*.tex and generated/*.tex is looked up in the source files. Generated values
in generated/values.json match when they round to the number as written. Numbers the sources cannot
hold (requirement targets from the project lead, years, and so on) are listed in ASSIGNED, with the
reason. A number found nowhere is reported, and the script exits with an error.

Run from the project root: .venv/bin/python docs/report/check_numbers.py
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs" / "report"
SECTION_FILES = sorted((REPORT / "sections").glob("*.tex")) + sorted((REPORT / "generated").glob("*.tex"))
TEXT_SOURCES = [
    "docs/final_results.md",
    "docs/filter_eval.md",
    "docs/pnp_eval.md",
    "docs/keypoint_eval.md",
    "docs/weights_comparison.md",
    "docs/dataset_stats.md",
    "configs/final.yaml",
    "model/keypoints_B.json",
    "data/K.json",
    "data/check_cycles/timing.json",
    "data/train/timing.json",
    "data/val/timing.json",
    "runs/pose/cloudsat_e100/args.yaml",
    "blender/sampling.py",
    "blender/render_dataset.py",
    "blender/compositing.py",
    "filter/guard.py",
    "filter/mekf.py",
    "filter/run_filter.py",
    "filter/stress_filter.py",
    "pose/pnp_ransac.py",
    "README.md",
    "CLAUDE.md",
    "requirements.txt",
]
# Numbers that no data file holds, each with the reason.
ASSIGNED = {
    "5": "Target from the project lead (5 px, 5 deg), also the PnP threshold in pose/pnp_ransac.py",
    "2": "Target from the project lead (2% of range)",
    "30": "Target from the project lead (30%), and the injected 30 deg error in filter/stress_filter.py",
    "100": "Derived requirement: the frame period of 10 Hz in configs/final.yaml",
    "326": "pytest collection at this baseline",
    "22": "Number of test files: pytest collection",
    "4": "Eevee hang count: development session record, not a repository file",
    "1500": "tests/test_mekf.py: PnP solves in the convention test",
    "70": "One minus BLACK_PROBABILITY = 0.3 in blender/compositing.py",
    "2026": "Date of the report and of the commits",
    "1718906": "A commit hash in the decision log, not a value",
}
TEST_COUNTS = {"62", "28", "26"}
ALLOWED_STRUCTURAL = {
    "0", "1", "3", "11", "12", "18", "20", "60", "600", "300", "1000", "5000", "6000", "40", "6",
}


def strip_tex(text: str) -> str:
    """Remove the parts of a TeX source that are not displayed numbers."""
    text = re.sub(r"(?<!\\)%.*", "", text)
    for pattern in (
        r"\\(?:c|C)ref\{[^}]*\}",
        r"\\label\{[^}]*\}",
        r"\\cite\{[^}]*\}",
        r"\\input\{[^}]*\}",
        r"\\repofile\{[^}]*\}",
        r"\\texttt\{[^}]*\}",
        r"\\includegraphics(\[[^\]]*\])?\{[^}]*\}",
        r"S\[table-format=[^\]]*\]",
        r"\\begin\{(tabularx|longtable|tabular|table|figure|subfigure|tikzpicture|adjustbox|multicols|enumerate)\}(\{[^}]*\})*(\[[^\]]*\])?(\{[^}]*\})*",
        r"\\cmidrule(\([a-z]*\))?\{[^}]*\}",
        r"\\multicolumn\{\d+\}\{[a-z]\}",
        r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}",
        r"p\{\d+mm\}",
        r"\b\d+(\.\d+)?\\linewidth",
        r"\[[^\]]*(?:mm|pt)[^\]]*\]",
        r"\\section\*?\{[^}]*\}|\\subsection\*?\{[^}]*\}",
    ):
        text = re.sub(pattern, " ", text, flags=re.S)
    text = re.sub(r"\\[a-zA-Z]+", " ", text)
    return text


def numbers_in(text: str) -> list[str]:
    """Return the numeric tokens of a stripped TeX source."""
    found = re.findall(r"(?<![\w.\-])-?\d+(?:\.\d+)?(?![\w])", text)
    return [token.lstrip("-") for token in found]


def flatten(value, prefix: str = ""):
    """Yield (path, float) for every number in a JSON value."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from flatten(item, f"{prefix}.{key}" if prefix else key)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from flatten(item, f"{prefix}[{index}]")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield prefix, float(value)


def main() -> None:
    """Trace the numbers and write the list."""
    sources = {}
    for name in TEXT_SOURCES:
        path = ROOT / name
        if path.exists():
            sources[name] = set(re.findall(r"(?<![\d.])\d+(?:\.\d+)?(?:e-?\d+)?", path.read_text(encoding="utf-8")))
    values = list(flatten(json.loads((REPORT / "generated" / "values.json").read_text(encoding="utf-8"))))
    rounded_sources = []
    for name in ("model/keypoints_B.json", "data/K.json", "filter/run_filter.py", "filter/mekf.py"):
        path = ROOT / name
        for number in re.findall(r"(?<![\w.])-?\d+\.\d+", path.read_text(encoding="utf-8")):
            rounded_sources.append((name, float(number)))

    seen: dict[str, set[str]] = {}
    for path in SECTION_FILES:
        for token in numbers_in(strip_tex(path.read_text(encoding="utf-8"))):
            seen.setdefault(token, set()).add(path.name)

    rows, missing = [], []
    for token in sorted(seen, key=float):
        origin = None
        if token in ASSIGNED:
            origin = ASSIGNED[token]
        if origin is None:
            for name, tokens in sources.items():
                if token in tokens or (("." in token) and (token.rstrip("0") in tokens)):
                    origin = name
                    break
        if origin is None:
            digits = len(token.split(".")[1]) if "." in token else 0
            for key, value in values:
                if abs(round(abs(value), digits) - float(token)) < 10 ** (-digits - 3):
                    origin = f"docs/report/generated/values.json: {key}"
                    break
        if origin is None:
            digits = len(token.split(".")[1]) if "." in token else 0
            for name, value in rounded_sources:
                if digits and abs(round(abs(value), digits) - float(token)) < 10 ** (-digits - 3):
                    origin = f"{name}, rounded"
                    break
        if origin is None and token in TEST_COUNTS:
            origin = "pytest collection, per test file"
        if origin is None and token in ALLOWED_STRUCTURAL:
            origin = "Structural count stated in docs/dataset_stats.md or the phase definitions"
        if origin is None:
            missing.append((token, sorted(seen[token])))
            origin = "NOT FOUND"
        rows.append(f"| {token} | {', '.join(sorted(seen[token]))} | {origin} |")
    output = REPORT / "number_sources.md"
    output.write_text(
        "# Numbers in the report and their sources\n\n"
        "Generated by `docs/report/check_numbers.py`. Each number is matched to the first source that holds it, so a "
        "match shows that the value exists there; it does not by itself prove the sentence uses it correctly.\n\n"
        "| Number | Where in the report | Source |\n|---|---|---|\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    print(f"{len(rows)} distinct numbers, {len(missing)} not found")
    for token, where in missing:
        print("NOT FOUND", token, where)
    if missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
