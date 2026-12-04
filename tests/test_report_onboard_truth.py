"""The onboard truth removal's held-out comparison (docs/gnc_onboard_truth.md, section 6)."""

from gnc.report_onboard_truth import criteria, differing, onboard_events


def row(seed: int, **changes) -> dict:
    """Return a run summary with the fields the comparison reads."""
    base = {"seed": seed, "abort_reason": "", "min_distance_m": 12.0, "latency_ms": 1.0, "mpc_solve_ms_max": 2.0, "nav_nees_pose_mean": float("nan")}
    return {**base, **changes}


def test_differing_ignores_wall_clock_timings_and_equal_nans() -> None:
    """Only a changed result, or a field present in one arm only, makes a pair differ."""
    base = [row(1), row(2), row(3)]
    new = [row(1, latency_ms=9.0, mpc_solve_ms_max=9.0), row(2, min_distance_m=11.9), row(3, thruster_fault_detected_s=5.0)]
    assert differing(base, new) == [2, 3]


def test_onboard_events_counts_monitor_firings_and_keep_out_aborts() -> None:
    """OBH-02."""
    rows = [row(1), row(2, thruster_fault_detected_s=5.0), row(3, abort_reason="keep-out breach")]
    assert onboard_events(rows) == {"detections": 1, "keep_out_aborts": 1}


def report(**changes) -> dict:
    """Return a report that passes every criterion, with changes."""
    arm = {"runs": 850, "commits": ["a"], "dirty": 0}
    fdir = {"stuck_on_isolated_within_5_s": 50, "stuck_off_isolated": 41, "wrong_thruster": 0}
    base = {
        "arms": {"base": arm, "new": arm},
        "events_new": {"detections": 0, "keep_out_aborts": 0},
        "differing_without_thruster_fault": [],
        "fdir04": {"base": fdir, "new": fdir},
        "keep_out": {"mc_7f_spin0": {"base": 0, "new": 0}},
        "truth_over": {"fault": {"base": 10, "new": 12}, "scripted": {"base": 0, "new": 0}},
    }
    return {**base, **changes}


def test_criteria_pass_within_their_margins() -> None:
    """Two more fault aborts over the bound are within OBH-06."""
    assert all(criteria(report()).values())


def test_criteria_fail_one_by_one() -> None:
    """Each criterion reads its own entry."""
    arm = {"runs": 850, "commits": ["a"], "dirty": 0}
    fdir = {"stuck_on_isolated_within_5_s": 50, "stuck_off_isolated": 41, "wrong_thruster": 0}
    cases = {
        "OBH-01": {"arms": {"base": arm, "new": {**arm, "dirty": 1}}},
        "OBH-02": {"events_new": {"detections": 1, "keep_out_aborts": 0}},
        "OBH-03": {"differing_without_thruster_fault": [16000]},
        "OBH-04": {"fdir04": {"base": fdir, "new": {**fdir, "stuck_off_isolated": 38}}},
        "OBH-05": {"keep_out": {"mc_7f_spin0": {"base": 0, "new": 1}}},
        "OBH-06": {"truth_over": {"fault": {"base": 10, "new": 13}, "scripted": {"base": 0, "new": 0}}},
    }
    for name, change in cases.items():
        assert [k for k, ok in criteria(report(**change)).items() if not ok] == [name]
