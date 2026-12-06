"""The stalled approach's held-out criteria (docs/gnc_stall_timeout_design.md, section 6)."""

import math

from gnc.report_timeout import compare, criteria


def row(seed: int, **changes) -> dict:
    """Return a run summary with the fields the report reads."""
    base = {"seed": seed, "final_mode": "HOLD", "approach_entered_s": 200.0, "hold_entered_s": 900.0, "abort_entered_s": None,
            "abort_reason": "", "latency_ms": 1.0, "thruster_fault_isolated_s": None}
    return {**base, **changes}


def timed_out(seed: int, **changes) -> dict:
    """Return a run that the time-out ended."""
    burn = {"v_error_at_trigger_H_m_s": [0.0, 0.0, 0.001], "post_burn_v_error_H_m_s": [0.0, 0.0, 0.001],
            "burn_stalled": False, "burn_residual_m_s": 0.001}
    return row(seed, **{"final_mode": "ABORT", "hold_entered_s": None, "abort_entered_s": 1700.0, "abort_reason": "approach timeout", **burn, **changes})


def stalled(seed: int, **changes) -> dict:
    """Return a run that stays in APPROACH."""
    return row(seed, **{"final_mode": "APPROACH", "hold_entered_s": None, **changes})


def test_a_run_held_before_the_time_out_may_not_differ() -> None:
    """TMO-06: and the wall clock is not a difference."""
    found = compare([row(1), row(2)], [row(1, latency_ms=2.0), row(2, hold_entered_s=901.0)], 1500.0)
    assert found["differing"] == [2] and found["differing_too_early"] == [2]


def test_a_run_the_time_out_ended_may_differ() -> None:
    """TMO-06: base had not reached HOLD or aborted within T of APPROACH entry."""
    late_hold = row(3, hold_entered_s=1750.0)
    late_abort = row(4, final_mode="ABORT", hold_entered_s=None, abort_entered_s=1800.0, abort_reason="vision loss")
    found = compare([stalled(1), late_hold, late_abort], [timed_out(1), timed_out(3), timed_out(4)], 1500.0)
    assert found["differing_too_early"] == []
    assert found["timeouts"] == [1, 3, 4] and found["would_have_held"] == [3]


def test_an_isolation_after_the_time_out_is_counted_as_cut_off() -> None:
    base = stalled(1, final_mode="ABORT", abort_entered_s=1850.0, abort_reason="thruster fault", thruster_fault_isolated_s=1850.0)
    assert compare([base], [timed_out(1)], 1500.0)["isolations_cut_off"] == [1]


def test_a_run_without_an_approach_may_not_differ() -> None:
    never = stalled(1, final_mode="POINT", approach_entered_s=None)
    assert compare([never], [timed_out(1)], 1500.0)["differing_too_early"] == [1]


def figures(**changes) -> dict:
    """Return one set's counts."""
    return {"approach_end": 0, "keep_out": 0, "corridor": 0, **changes}


def pair(**changes) -> dict:
    """Return one set's comparison."""
    return {"differing": [], "differing_too_early": [], "timeouts": [], **changes}


def report() -> dict:
    """Return a report that passes every criterion."""
    sets = ("spin0", "spin2", "backlit", "fault_stuck_off", "fault_stuck_on", "abort", "stuck_off_short")
    return {"arms": {a: {"runs": 1200, "commits": ["a"], "dirty": 0} for a in ("base", "new")},
            "sets": {n: {"base": figures(), "new": figures()} for n in sets},
            "pairs": {n: pair() for n in sets},
            "burns": {"burns": 5, "unfinished": 0, "onboard_over": 0}}


def test_criteria_pass_and_fail_one_by_one() -> None:
    assert all(criteria(report()).values())
    cases = [("TMO-02", ("arms", "new"), {"dirty": 1}), ("TMO-03", ("pairs", "spin2"), {"timeouts": [4]}),
             ("TMO-03", ("pairs", "backlit"), {"differing": [4]}), ("TMO-04", ("sets", "abort", "new"), {"approach_end": 1}),
             ("TMO-05", ("sets", "abort", "new"), {"keep_out": 1}), ("TMO-05", ("sets", "fault_stuck_on", "new"), {"corridor": 1}),
             ("TMO-06", ("pairs", "fault_stuck_off"), {"differing_too_early": [9]}), ("TMO-07", ("burns",), {"unfinished": 1}),
             ("TMO-07", ("burns",), {"onboard_over": 1})]
    for name, path, change in cases:
        bad = report()
        entry = bad
        for key in path:
            entry = entry[key]
        entry.update(change)
        assert [k for k, ok in criteria(bad).items() if not ok] == [name], (name, change)


def test_time_out_burns_are_counted() -> None:
    from gnc.report_timeout import burn_counts

    found = burn_counts([timed_out(1), timed_out(2, post_burn_v_error_H_m_s=None, burn_residual_m_s=math.nan),
                         timed_out(3, burn_residual_m_s=0.006), timed_out(4, burn_residual_m_s=0.006, burn_stalled=True)])
    assert (found["burns"], found["unfinished"], found["onboard_over"], found["stalled"]) == (4, 1, 1, 1)
    assert found["truth_max_mm_s"] == 2.0
    assert burn_counts([])["burns"] == 0
