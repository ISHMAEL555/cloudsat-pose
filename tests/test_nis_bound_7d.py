"""Tests for the 7d NIS-bound rule (gnc/nis_bound_7d.py)."""

import numpy as np
import polars as pl
import pytest

from gnc import fdir_nav
from gnc import nis_bound_7d as nb


def test_window_means_match_the_trigger_window() -> None:
    """The offline window means are the NisWindow's means over the same accepted values."""
    rng = np.random.default_rng(0)
    nis = rng.chisquare(6, size=300)
    window = fdir_nav.NisWindow(size=50, bound=1e9)
    online = []
    for x in nis:
        fdir_nav.nis_window_step(window, float(x), None, np.zeros(3))
        if len(window.nis) == 50:
            online.append(np.mean(window.nis))
    assert np.allclose(nb.window_means(nis, 50), online)
    assert len(nb.window_means(nis[:49], 50)) == 0


def test_run_peak_uses_accepted_frames_before_the_abort(tmp_path) -> None:
    """Rejected frames and frames after the first abort do not count."""
    n = 200
    nis = np.full(n, 6.0)
    accepted = np.ones(n, dtype=bool)
    nis[50:60], accepted[50:60] = 500.0, False  # a rejected burst
    mode = np.array(["HOLD"] * 150 + ["ABORT"] * 50)
    nis[160:] = 100.0  # after the abort
    pl.DataFrame({"mode": mode, "nav_accepted": accepted, "nis_mekf": nis}).write_parquet(tmp_path / "log.parquet")
    assert nb.run_peak(tmp_path / "log.parquet") == pytest.approx(6.0)


def test_bound_is_the_largest_peak_rounded_up() -> None:
    """Rounded up to 0.1, NaN peaks (runs too short for a window) ignored."""
    assert nb.bound([5.31, float("nan"), 7.02]) == pytest.approx(7.1)
    assert nb.bound([7.0]) == pytest.approx(7.0)
