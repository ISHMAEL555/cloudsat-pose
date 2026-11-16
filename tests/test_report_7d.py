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


def test_long_faults_count_runs_whose_fault_position_was_used(tmp_path) -> None:
    """A run counts as adopted if any fault frame's position reached a filter (CW accepted, or MEKF with the flag down)."""
    import polars as pl

    for seed, (cw, mekf, flag) in {1: (False, False, False), 2: (False, True, True), 3: (False, True, False)}.items():
        run = tmp_path / f"seed_{seed}"
        run.mkdir()
        pl.DataFrame({"nav_kind": ["ok", "long_fault", "long_fault"], "nav_cw_accepted": [True, cw, False],
                      "nav_accepted": [True, mekf, False], "nav_flag": [False, flag, flag]}).write_parquet(run / "log.parquet")
    rows = [{"seed": s, "final_mode": "HOLD", "keep_out_violations": 0} for s in (1, 2, 3)]
    out = report_7d.long_faults(rows, tmp_path)
    assert out["injected"] == 3 and out["adopted_runs"] == 1 and out["hold"] == 3 and out["unsafe"] == 0
