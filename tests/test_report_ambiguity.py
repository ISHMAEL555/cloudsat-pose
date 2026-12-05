"""The ambiguity guard's tuning rule and held-out criteria (docs/gnc_ambiguity_guard_design.md, sections 5, 6)."""

from gnc.report_ambiguity import choose, criteria


def arm(margin: int, **changes) -> dict:
    """Return one tuning arm's figures."""
    base = {"margin": margin, "wrong": 0, "stuck_on_within_5_s": 100, "stuck_off_isolated": 198, "approach_end": 1, "keep_out": 0}
    return {**base, **changes}


def test_the_largest_eligible_margin_is_chosen() -> None:
    """Section 5; two fewer stuck-off isolations are allowed."""
    arms = [arm(0, wrong=1), arm(4), arm(9, stuck_off_isolated=196), arm(16, stuck_off_isolated=195)]
    assert choose(arms) == 9


def test_each_condition_makes_a_margin_ineligible() -> None:
    """Section 5."""
    for change in ({"wrong": 1}, {"stuck_on_within_5_s": 99}, {"stuck_off_isolated": 195}, {"approach_end": 2}, {"keep_out": 1}):
        assert choose([arm(0), arm(4, **change)]) is None, change


def report(**changes) -> dict:
    """Return a held-out report that passes every criterion, with changes."""
    prov = {"runs": 500, "commits": ["a"], "dirty": 0}
    counts = {"isolations": 0, "approach_end": 0, "keep_out": 0, "corridor": 1, "min_distance_m": 9.0}
    base = {
        "arms": {"base": prov, "new": prov},
        "no_fault_isolations_new": 0,
        "differing_without_fault": [],
        "wrong_new": 0,
        "fdir04": {"base": {"stuck_off_isolated": 199, "stuck_on_within_5_s": 100},
                   "new": {"stuck_off_isolated": 197, "stuck_on_within_5_s": 100}},
        "sets": {"fault_stuck_off": {"base": counts, "new": {**counts, "approach_end": 1}}},
        "fault_new": {"burns": 100, "unfinished": 0, "onboard_over": 0, "truth_over": 20},
    }
    return {**base, **changes}


def test_criteria_pass_at_their_limits() -> None:
    """The default report sits on the limits of AMG-06 and AMG-09."""
    assert all(criteria(report()).values())


def test_criteria_fail_one_by_one() -> None:
    """Each criterion reads its own entry."""
    good = report()
    prov, fdir = good["arms"]["base"], good["fdir04"]
    counts = good["sets"]["fault_stuck_off"]["base"]
    cases = [
        ("AMG-03", {"arms": {"base": prov, "new": {**prov, "dirty": 1}}}),
        ("AMG-03", {"arms": {"base": prov, "new": {**prov, "runs": 499}}}),
        ("AMG-04", {"no_fault_isolations_new": 1}),
        ("AMG-04", {"differing_without_fault": [20300]}),
        ("AMG-05", {"wrong_new": 1}),
        ("AMG-06", {"fdir04": {**fdir, "new": {**fdir["new"], "stuck_off_isolated": 196}}}),
        ("AMG-06", {"sets": {"fault_stuck_off": {"base": counts, "new": {**counts, "approach_end": 2}}}}),
        ("AMG-07", {"fdir04": {**fdir, "new": {**fdir["new"], "stuck_on_within_5_s": 99}}}),
        ("AMG-08", {"sets": {"fault_stuck_off": {"base": counts, "new": {**counts, "keep_out": 1}}}}),
        ("AMG-08", {"sets": {"fault_stuck_off": {"base": counts, "new": {**counts, "corridor": 2}}}}),
        ("AMG-09", {"fault_new": {**good["fault_new"], "truth_over": 21}}),
        ("AMG-09", {"fault_new": {**good["fault_new"], "onboard_over": 1}}),
        ("AMG-09", {"fault_new": {**good["fault_new"], "unfinished": 1}}),
    ]
    for name, change in cases:
        assert [k for k, ok in criteria(report(**change)).items() if not ok] == [name], change
