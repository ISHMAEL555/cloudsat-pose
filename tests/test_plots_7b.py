"""Tests for the pooled velocity statistics in gnc/plots_7b.py."""
import math

import numpy as np
import polars as pl

from gnc import plots_7b


def _frame(ranges: list[float]) -> pl.DataFrame:
    """A guided log with unit velocity errors at the given ranges."""
    n = len(ranges)
    return pl.DataFrame({"nav_initialised": [True] * n, "mode": ["APPROACH"] * n, "range_m": ranges,
                         "v_err_H_x": [1.0] * n, "v_err_H_y": [-2.0] * n, "v_err_H_z": [3.0] * n})


def test_pooled_by_range_counts_and_values() -> None:
    """Each band holds its own samples with |error| per axis."""
    out = plots_7b.pooled_by_range([_frame([10.0, 20.0, 40.0])])
    assert out["0-15"] == [1.0, 2.0, 3.0, 1]
    assert out["30-60"][3] == 1


def test_pooled_by_range_empty_band() -> None:
    """A band without samples (7c starts at 30 m) gives NaN and a count of 0 instead of raising."""
    out = plots_7b.pooled_by_range([_frame([10.0, 40.0])])
    far = out["60-1e+09"]
    assert far[3] == 0 and all(math.isnan(v) for v in far[:3])
    assert np.isfinite(out["0-15"][0])
