"""Tests of gnc/time_filters_7d.py and the C++ driver's timing lines (GNC-PERF-01, 7d note 8)."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gnc import time_filters_7d as tf
from gnc.export_nav_case import write_case


def test_stats_are_in_microseconds() -> None:
    out = tf.stats_us([1e-3] * 99 + [5e-3])
    assert out["steps"] == 100 and np.isclose(out["mean_us"], 1040.0) and np.isclose(out["max_us"], 5000.0)


def test_time_lines_are_parsed_and_other_lines_ignored() -> None:
    out = tf.parse_time_lines("warning\nTIME MEKF 600 33.4 46.5 80.1\nTIME CW 600 2.5 4.6 27.8\n")
    assert out["MEKF"] == {"steps": 600, "mean_us": 33.4, "p99_us": 46.5, "max_us": 80.1} and out["CW"]["steps"] == 600


def test_relative_difference_per_column() -> None:
    a = "MEKF 2\n1.0 100.0\n2.0 200.0\n"
    b = "MEKF 2\n1.0 100.0\n2.0 200.0000002\n"
    assert np.isclose(tf.max_relative_difference(a, b), 1e-9, rtol=1e-3)
    assert tf.max_relative_difference(a, a) == 0.0
    assert tf.max_relative_difference("MEKF 1\nnan 1\n", "MEKF 1\n1 1\n") == float("inf")


def test_python_timings_cover_every_step(tmp_path: Path) -> None:
    timings: dict[str, list[float]] = {}
    write_case(tmp_path, steps=50, seed=9100, timings=timings)
    assert len(timings["MEKF"]) == len(timings["CW"]) == 50 and min(timings["MEKF"]) > 0.0


@pytest.mark.skipif(shutil.which("cmake") is None or shutil.which("c++") is None, reason="needs CMake and a C++ compiler")
def test_driver_reports_both_blocks_on_stderr_and_matches_python(tmp_path: Path) -> None:
    replay = tf.build(tmp_path / "build")
    case, python = write_case(tmp_path, steps=200, seed=9100)
    run = subprocess.run([str(replay), str(case)], check=True, capture_output=True, text=True)
    times = tf.parse_time_lines(run.stderr)
    assert times["MEKF"]["steps"] == times["CW"]["steps"] == 200 and times["MEKF"]["mean_us"] > 0.0
    assert "TIME" not in run.stdout
    assert tf.max_relative_difference(run.stdout, python.read_text(encoding="utf-8")) < 1e-9
