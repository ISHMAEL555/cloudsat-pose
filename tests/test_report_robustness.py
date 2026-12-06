"""The robustness study's figures and its rule for a broken requirement (docs/gnc_robustness_study.md, 4)."""

from gnc.report_robustness import ARMS, SETS, broken, counts


def row(seed: int, **changes) -> dict:
    """Return a run summary with the fields the counts read."""
    base = {"seed": seed, "final_mode": "HOLD", "hold_entered_s": 900.0, "keep_out_violations": 0, "corridor_violations": 0,
            "min_distance_m": 12.0, "hold_error_steady_max_m": 0.2, "hold_speed_steady_max_m_s": 0.005, "dv_trans_m_s": 1.0,
            "pointing_error_max_deg": 1.5, "thruster_fault_isolated_s": None}
    return {**base, **changes}


def burn(seed: int, **changes) -> dict:
    """Return a run that aborted and burned."""
    fields = {"final_mode": "ABORT", "hold_entered_s": None, "v_error_at_trigger_H_m_s": [0.0, 0.0, 0.001],
              "post_burn_v_error_H_m_s": [0.0, 0.0, 0.001], "burn_stalled": False, "burn_residual_m_s": 0.001}
    return row(seed, **{**fields, **changes})


def test_the_arms_are_those_of_section_3() -> None:
    assert SETS == ("spin0", "abort") and len(ARMS) == 11
    assert ARMS["nominal"] == {} and ARMS["thrust10"] == {"thrust_scale_error": 0.10}
    assert ARMS["com1"] == {"com_offset_m": 0.01}
    assert ARMS["combined"] == {"thrust_scale_error": 0.05, "mass_error": 0.05, "com_offset_m": 0.02}


def test_counts_counts_runs() -> None:
    rows = [row(1, pointing_error_max_deg=2.1, thruster_fault_isolated_s=400.0), burn(2, burn_residual_m_s=0.006),
            burn(3, post_burn_v_error_H_m_s=[0.0, 0.0, 0.01], burn_stalled=True), row(4, final_mode="APPROACH", hold_entered_s=None, dv_trans_m_s=1.6)]
    found = counts(rows)
    assert (found["runs"], found["hold_missed"], found["aborts"], found["isolations"]) == (4, 3, 2, 1)
    assert (found["pointing_over"], found["dv_over"], found["burns"], found["burn_onboard_over"], found["burn_truth_over"], found["burn_stalled"]) == (1, 1, 2, 1, 1, 1)


def figures(**changes) -> dict:
    """Return one set's counts."""
    base = {k: 0 for k in ("keep_out", "corridor", "hold_missed", "gui02_fail", "dv_over", "pointing_over", "aborts", "isolations",
                           "burn_onboard_over", "burn_truth_over")}
    return {**base, "runs": 200, **changes}


def test_a_requirement_is_broken_past_two_per_cent_and_keep_out_by_any() -> None:
    nominal = {name: figures(corridor=1) for name in SETS}
    level = {"spin0": figures(corridor=5, isolations=5), "abort": figures(corridor=1, keep_out=1)}
    assert broken(nominal, level) == ["abort: keep_out", "spin0: isolations"]


def test_what_the_abort_set_does_by_design_is_not_judged() -> None:
    nominal = {name: figures() for name in SETS}
    level = {"spin0": figures(), "abort": figures(aborts=200, hold_missed=200)}
    assert broken(nominal, level) == []
