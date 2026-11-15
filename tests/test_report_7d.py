"""Tests for the 7d requirement helpers (gnc/report_7d.py)."""
import numpy as np

from gnc import report_7d


def test_upper_bound_matches_the_note() -> None:
    """At N = 200 the one-sided 95% bound is 4.5% for 4 failures and 5.2% for 5 (note section 10)."""
    assert np.isclose(report_7d.upper_bound(4, 200), 0.0452, atol=5e-4)
    assert np.isclose(report_7d.upper_bound(5, 200), 0.0518, atol=5e-4)
    assert np.isclose(report_7d.upper_bound(0, 24), 0.117, atol=1e-3)


def test_false_aborts_ignore_scripted_ones() -> None:
    """Only aborts that are not scripted count, and the verdict uses the bound."""
    rows = [{"final_mode": "HOLD", "abort_reason": ""}] * 197 + [{"final_mode": "ABORT", "abort_reason": "scripted"}] + [{"final_mode": "ABORT", "abort_reason": "vision loss"}] * 2
    out = report_7d.false_aborts(rows)
    assert out["false_aborts"] == 2 and out["runs"] == 200 and out["pass"]
