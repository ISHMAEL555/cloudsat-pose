"""The keep-out monitor's tuning rule and report (docs/gnc_keepout_monitor_design.md, section 4.2)."""

from gnc import report_keepout as rep


def row(reason: str = "", d: float = 12.0) -> dict:
    return {"abort_reason": reason, "min_distance_m": d}


def test_a_false_abort_is_a_run_aborted_by_the_monitor() -> None:
    rows = [row(), row("keep-out monitor"), row("vision loss"), row("keep-out monitor")]
    assert rep.false_aborts(rows) == 2


def test_the_largest_candidate_with_no_false_abort_is_chosen() -> None:
    assert rep.choose({8.0: 0, 8.4: 0, 8.8: 3}) == 8.4
    assert rep.choose({8.0: 0, 8.4: 0, 8.8: 0}) == 8.8
    assert rep.choose({8.0: 0, 8.4: 2, 8.8: 3}) == 8.0


def test_no_candidate_with_zero_means_not_adopted() -> None:
    assert rep.choose({8.0: 1, 8.4: 2, 8.8: 3}) is None


def test_a_gap_is_not_skipped_over() -> None:
    """8.4 has false aborts and 8.8 has none: the rule takes the largest with none, so 8.8."""
    assert rep.choose({8.0: 0, 8.4: 1, 8.8: 0}) == 8.8


def test_the_report_counts_per_candidate_over_the_three_sets() -> None:
    rows = {("r80", "spin0"): [row()], ("r80", "spin2"): [row()], ("r80", "backlit"): [row()],
            ("r84", "spin0"): [row("keep-out monitor")], ("r84", "spin2"): [row()], ("r84", "backlit"): [row()],
            ("r88", "spin0"): [row()], ("r88", "spin2"): [row()], ("r88", "backlit"): [row("keep-out monitor")]}
    report = rep.tuning_report(rows)
    assert report["false_aborts"] == {"8.0": 0, "8.4": 1, "8.8": 1}
    assert report["chosen_r_trig_m"] == 8.0
    assert report["min_distance_m"] == 12.0
