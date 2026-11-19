"""Tests of gnc/restart_diagnosis_7e.py (docs/gnc_7e_design.md, section 2)."""

import numpy as np
import pytest

from gnc.restart_diagnosis_7e import restart_rows, window_medians


def test_restart_rows_marks_each_change_of_the_logged_position() -> None:
    nan = [np.nan] * 3
    rho = np.array([nan, nan, [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.5, 2.0, 3.0], [1.5, 2.0, 3.0]])
    assert restart_rows(rho) == [2, 4]


def test_restart_rows_is_empty_without_a_restart() -> None:
    assert restart_rows(np.full((5, 3), np.nan)) == []


def test_window_medians_takes_the_median_of_each_window() -> None:
    values = np.c_[np.arange(30.0), np.zeros(30), np.ones(30)]
    medians = window_medians(values, width=20, step=5)
    assert medians.shape == (3, 3)
    assert medians[:, 0] == pytest.approx([9.5, 14.5, 19.5])
    assert window_medians(values[:10]).shape == (0, 3)
