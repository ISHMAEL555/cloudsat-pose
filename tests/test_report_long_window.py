"""The long-window monitor's held-out comparison (docs/gnc_long_window_design.md, section 5)."""

from gnc.report_long_window import criteria, price, set_counts


def row(seed: int, **changes) -> dict:
    """Return a run summary with the fields the counts read."""
    base = {"seed": seed, "final_mode": "HOLD", "keep_out_violations": 0, "corridor_violations": 0, "min_distance_m": 12.0}
    return {**base, **changes}


def test_set_counts_counts_runs_not_steps() -> None:
    """LWM-04, LWM-05 and LWM-07."""
    rows = [row(1, corridor_violations=40), row(2, final_mode="APPROACH", keep_out_violations=3),
            row(3, thruster_fault_isolated_s=5.0, min_distance_m=8.0)]
    assert set_counts(rows) == {"isolations": 1, "approach_end": 1, "keep_out": 1, "corridor": 1, "min_distance_m": 8.0}


def test_price_lists_runs_that_held_in_base_and_abort_in_new() -> None:
    """The cost of LWM-D2, reported beside the criteria."""
    base = [row(1), row(2), row(3, final_mode="APPROACH")]
    new = [row(1, final_mode="ABORT"), row(2), row(3, final_mode="ABORT")]
    assert price(base, new) == [1]


def report(**changes) -> dict:
    """Return a report that passes every criterion, with changes."""
    arm = {"runs": 850, "commits": ["a"], "dirty": 0}
    counts = {"isolations": 0, "approach_end": 0, "keep_out": 0, "corridor": 2, "min_distance_m": 8.0}
    base = {
        "arms": {"base": arm, "new": arm},
        "no_fault_isolations_new": 0,
        "differing_without_thruster_fault": [],
        "differing_stuck_on": [],
        "fdir04": {"base": {"stuck_off_isolated": 38, "stuck_on_isolated_within_5_s": 50},
                   "new": {"stuck_off_isolated": 48, "stuck_on_isolated_within_5_s": 50}},
        "wrong_thruster_stuck_off_new": 0,
        "sets": {"fault_stuck_off": {"base": counts, "new": counts}},
        "fault_new": {"unfinished": 0, "onboard_over": 0, "truth_over": 10, "burns": 98},
    }
    return {**base, **changes}


def test_criteria_pass_at_their_limits() -> None:
    """45 isolations, one APPROACH end and a fifth of the burns over the bound still pass."""
    counts = {"isolations": 45, "approach_end": 1, "keep_out": 0, "corridor": 2, "min_distance_m": 8.0}
    at_limit = report(
        fdir04={"base": {"stuck_off_isolated": 38, "stuck_on_isolated_within_5_s": 50},
                "new": {"stuck_off_isolated": 45, "stuck_on_isolated_within_5_s": 50}},
        sets={"fault_stuck_off": {"base": counts, "new": counts}},
        fault_new={"unfinished": 0, "onboard_over": 0, "truth_over": 19, "burns": 95},
    )
    assert all(criteria(at_limit).values())


def test_criteria_fail_one_by_one() -> None:
    """Each criterion reads its own entry."""
    good = report()
    arm = good["arms"]["base"]
    counts = good["sets"]["fault_stuck_off"]["base"]
    fdir = good["fdir04"]
    cases = [
        ("LWM-03", {"arms": {"base": arm, "new": {**arm, "commits": ["b"]}}}),
        ("LWM-04", {"no_fault_isolations_new": 1}),
        ("LWM-04", {"differing_without_thruster_fault": [18000]}),
        ("LWM-05", {"fdir04": {**fdir, "new": {**fdir["new"], "stuck_off_isolated": 44}}}),
        ("LWM-05", {"fdir04": {**fdir, "base": {**fdir["base"], "stuck_off_isolated": 48}}}),
        ("LWM-05", {"wrong_thruster_stuck_off_new": 1}),
        ("LWM-05", {"sets": {"fault_stuck_off": {"base": counts, "new": {**counts, "approach_end": 2}}}}),
        ("LWM-06", {"fdir04": {**fdir, "new": {**fdir["new"], "stuck_on_isolated_within_5_s": 49}}}),
        ("LWM-06", {"differing_stuck_on": [18550]}),
        ("LWM-07", {"sets": {"fault_stuck_off": {"base": counts, "new": {**counts, "keep_out": 1}}}}),
        ("LWM-07", {"sets": {"fault_stuck_off": {"base": counts, "new": {**counts, "corridor": 3}}}}),
        ("LWM-08", {"fault_new": {**good["fault_new"], "onboard_over": 1}}),
        ("LWM-08", {"fault_new": {**good["fault_new"], "unfinished": 1}}),
        ("LWM-08", {"fault_new": {**good["fault_new"], "truth_over": 20}}),
    ]
    for name, change in cases:
        assert [k for k, ok in criteria(report(**change)).items() if not ok] == [name], change
