"""GNC-SW-01: the C++ filters (cpp/nav) match the Python filters to 1e-9 relative on the same case file.

Builds cpp/nav with CMake into a temporary directory; skipped where CMake or a C++ compiler is missing.
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gnc.config import ROOT
from gnc.export_nav_case import write_case

TOLERANCE = 1e-9
GROUPS = {"MEKF": {"beta": (0, 4), "omega": (4, 7), "r": (7, 10), "v": (10, 13), "error": (13, 19), "covariance": (19, 343), "nis": (343, 344)},
          "CW": {"x": (0, 10), "covariance": (10, 110), "nis": (110, 111)}}
FLAGS = {"MEKF": (344, 346), "CW": (111, 113)}

pytestmark = pytest.mark.skipif(shutil.which("cmake") is None or shutil.which("c++") is None, reason="needs CMake and a C++ compiler")


def blocks(path: Path) -> dict[str, np.ndarray]:
    """Read an output file into one array per filter block."""
    out: dict[str, list[np.ndarray]] = {}
    current = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        tokens = line.split()
        if tokens[0] in GROUPS:
            current = tokens[0]
            out[current] = []
            continue
        out[current].append(np.array([float(t) for t in tokens]))
    return {k: np.array(v) for k, v in out.items()}


@pytest.fixture(scope="module")
def replay(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the C++ replay tool once per test module."""
    build = tmp_path_factory.mktemp("navbuild")
    subprocess.run(["cmake", "-S", str(ROOT / "cpp" / "nav"), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release"], check=True, capture_output=True)
    subprocess.run(["cmake", "--build", str(build)], check=True, capture_output=True)
    return build / "nav_replay"


def test_cpp_matches_python(replay: Path, tmp_path: Path) -> None:
    """Every state, covariance and NIS within 1e-9 of the largest value of its group; gate decisions identical."""
    case, python = write_case(tmp_path, steps=600, seed=9100)
    result = subprocess.run([str(replay), str(case)], check=True, capture_output=True, text=True)
    (tmp_path / "cpp.txt").write_text(result.stdout, encoding="utf-8")
    py, cpp = blocks(python), blocks(tmp_path / "cpp.txt")
    for name, groups in GROUPS.items():
        assert py[name].shape == cpp[name].shape == (600, FLAGS[name][1])
        i, j = FLAGS[name]
        assert np.array_equal(py[name][:, i:j], cpp[name][:, i:j]), f"{name}: gate decisions differ"
        for group, (a, b) in groups.items():
            x, y = py[name][:, a:b], cpp[name][:, a:b]
            finite = np.isfinite(x)
            assert np.array_equal(finite, np.isfinite(y)), f"{name} {group}: NaN pattern differs"
            relative = np.max(np.abs(x[finite] - y[finite])) / np.max(np.abs(x[finite]))
            assert relative < TOLERANCE, f"{name} {group}: {relative:.2e}"


def test_case_exercises_the_gate_and_the_gaps(tmp_path: Path) -> None:
    """The case has missing frames and rejected frames in both filters, so the comparison covers every branch."""
    _, python = write_case(tmp_path, steps=600, seed=9100)
    py = blocks(python)
    for name, (i, _) in FLAGS.items():
        measured, accepted = py[name][:, i], py[name][:, i + 1]
        assert 0 < measured.sum() < 600
        assert 0 < accepted.sum() < measured.sum()
