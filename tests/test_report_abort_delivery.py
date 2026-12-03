"""The abort delivery comparison (docs/gnc_abort_frame_fix.md)."""

import pytest

from gnc.report_abort_delivery import arm_stats, delivery_error, mismatched


def run(seed: int, post: list[float] | None, trigger: list[float] | None = None) -> dict:
    """Return a run summary with the fields the comparison reads."""
    row = {"seed": seed, "keep_out_violations": 0, "min_distance_m": 10.0, "burn_stalled": False, "burn_residual_m_s": 0.001}
    if trigger is not None:
        row.update(abort_entered_s=100.0, abort_reason="scripted", v_error_at_trigger_H_m_s=trigger)
    if post is not None:
        row["post_burn_v_error_H_m_s"] = post
    return row


def test_delivery_error_adds_the_trigger_knowledge_error() -> None:
    """v_end - v_trigger - dv_cmd = (v_end - v_post) + (v_est - v_true) at the trigger."""
    assert delivery_error(run(1, [0.004, -0.002, 0.0], [0.003, -0.001, 0.0])) == pytest.approx(7.0)
    assert delivery_error(run(1, None, [0.0, 0.0, 0.0])) is None


def test_arm_stats_counts_burns_and_misses() -> None:
    """A run without an abort is no burn; a burn without an end is unfinished."""
    zero = [0.0, 0.0, 0.0]
    stats = arm_stats([run(1, [0.006, 0.0, 0.0], zero), run(2, None, zero), run(3, None)])
    assert (stats["runs"], stats["burns"], stats["unfinished"], stats["truth_over"]) == (3, 2, 1, 1)


def test_mismatched_finds_runs_that_differ_before_the_burn() -> None:
    """The delivery may differ between the arms; the trigger may not."""
    base = [run(1, [0.0] * 3, [0.001] * 3), run(2, [0.0] * 3, [0.001] * 3), run(3, None)]
    fix = [run(1, [0.005] * 3, [0.001] * 3), run(2, [0.0] * 3, [0.002] * 3), run(3, None)]
    assert mismatched(base, fix) == [2]
