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


# Held-out report (note section 7)

from gnc import report_keepout as rk  # noqa: E402


def hrow(seed: int, reason: str = "", keep_out: int = 0, corridor: int = 0, mode: str = "HOLD", **extra) -> dict:
    return {"seed": seed, "abort_reason": reason, "keep_out_violations": keep_out, "corridor_violations": corridor,
            "final_mode": mode, "min_distance_m": 12.5, "wall_ms": 1.0, **extra}


def test_est_fault_criterion_needs_base_to_enter_and_new_not_to() -> None:
    base = [hrow(1, keep_out=3), hrow(2)]
    assert rk.estimate_fault_result(base, [hrow(1), hrow(2)]) == {"base_entries": 1, "new_entries": 0, "pass": True}
    assert rk.estimate_fault_result([hrow(1), hrow(2)], [hrow(1), hrow(2)])["pass"] is False  # nothing to prevent
    assert rk.estimate_fault_result(base, [hrow(1, keep_out=1), hrow(2)])["pass"] is False


def test_set_counts_and_the_no_worse_corridor_rule() -> None:
    base, new = [hrow(1, corridor=1), hrow(2)], [hrow(1, corridor=1), hrow(2)]
    assert rk.corridor_not_worse(base, new) is True
    assert rk.corridor_not_worse(base, [hrow(1, corridor=1), hrow(2, corridor=1)]) is False


def test_the_monitor_aborts_are_counted_by_reason() -> None:
    rows = [hrow(1, reason="keep-out monitor"), hrow(2, reason="scripted"), hrow(3)]
    assert rk.false_aborts(rows) == 1


def good_report() -> dict:
    arm = {"runs": 800, "commits": ["abc"], "dirty": 0}
    counts = {"keep_out": 0, "corridor": 0}
    return {
        "arms": {"base": dict(arm), "new": dict(arm)},
        "sets": {name: {"base": dict(counts), "new": dict(counts)} for name in ("spin0", "spin2", "backlit", "fault_stuck_off", "fault_stuck_on", "abort")},
        "differing_fault_free": [],
        "estfault": {"base_entries": 12, "new_entries": 0, "pass": True},
        "monitor_burns": {"burns": 4, "unfinished": 0},
    }


def test_criteria_each_fail_on_their_own_cause() -> None:
    assert all(rk.criteria(good_report()).values())
    for key, edit in (("KOM-02", lambda r: r["arms"]["new"].update(dirty=1)),
                      ("KOM-02", lambda r: r["arms"]["new"].update(runs=799)),
                      ("KOM-03", lambda r: r["differing_fault_free"].append(5)),
                      ("KOM-04", lambda r: r["sets"]["spin0"]["new"].update(keep_out=1)),
                      ("KOM-04", lambda r: r["sets"]["abort"]["new"].update(corridor=1)),
                      ("KOM-05", lambda r: r["estfault"].update(base_entries=0, **{"pass": False})),
                      ("KOM-06", lambda r: r["monitor_burns"].update(unfinished=1))):
        bad = good_report()
        edit(bad)
        assert rk.criteria(bad)[key] is False, key


def test_the_hardening_tuning_report_takes_the_largest_clean_candidate() -> None:
    from gnc.make_kom_scenarios import HARD_CANDIDATES, HARD_TUNING_SEEDS

    rows = {(tag, name): [hrow(1)] for tag in HARD_CANDIDATES for name in HARD_TUNING_SEEDS}
    rows[("t84", "spin2")] = [hrow(1, reason="keep-out monitor")]
    report = rk.tuning_report(rows, HARD_CANDIDATES, HARD_TUNING_SEEDS)
    assert report["false_aborts"] == {"7.8": 0, "8.0": 0, "8.4": 1}
    assert report["chosen_r_trig_m"] == 8.0 and report["runs"] == 9


# Hardening held-out report (docs/gnc_keepout_hardening_design.md, section 6)


def hard_rows() -> dict:
    """Two runs a set; the base arm of every error set enters in 20 of them, the monitor in none."""
    from gnc.make_kom_scenarios import HARD_ERRORS, HARD_HELD_OUT_SEEDS

    rows = {arm: {name: [hrow(1), hrow(2)] for name in HARD_HELD_OUT_SEEDS} for arm in ("base", "new")}
    for name in HARD_ERRORS:
        rows["base"][name] = [hrow(i, keep_out=1) for i in range(20)]
        rows["new"][name] = [hrow(i) for i in range(20)]
    return rows


def hard_arms() -> dict:
    return {arm: {"runs": 1800, "commits": ["abc"], "dirty": 0} for arm in ("base", "new")}


def test_hardening_all_criteria_pass_with_no_monitor_abort_at_all() -> None:
    report = rk.hardening_report(hard_rows(), hard_arms())
    assert all(report["criteria"].values()) and report["monitor_burns"]["unfinished"] == 0


def test_koh_02_fails_on_a_dirty_or_short_arm_or_two_commits() -> None:
    for edit in ({"dirty": 1}, {"runs": 1799}, {"commits": ["def"]}):
        arms = hard_arms()
        arms["new"].update(edit)
        assert rk.hardening_report(hard_rows(), arms)["criteria"]["KOH-02"] is False, edit


def test_koh_03_fails_on_a_monitor_abort_or_a_difference_in_a_fault_free_set() -> None:
    for row in (hrow(1, reason="keep-out monitor"), hrow(1, mode="SAFE")):
        rows = hard_rows()
        rows["new"]["spin2"] = [row, hrow(2)]
        assert rk.hardening_report(rows, hard_arms())["criteria"]["KOH-03"] is False
    rows = hard_rows()
    rows["new"]["fault_stuck_off"] = [hrow(1, reason="keep-out monitor"), hrow(2)]  # reported, not a criterion
    report = rk.hardening_report(rows, hard_arms())
    assert report["criteria"]["KOH-03"] is True and report["monitor_aborts"]["fault_stuck_off"] == 1


def test_koh_04_counts_only_arms_where_the_base_enters_in_at_least_20() -> None:
    rows = hard_rows()
    rows["base"]["err6_hold"] = [hrow(i, keep_out=1 if i < 19 else 0) for i in range(20)]
    rows["new"]["err6_hold"] = [hrow(i, keep_out=1 if i == 0 else 0) for i in range(20)]
    report = rk.hardening_report(rows, hard_arms())
    assert report["errors"]["err6_hold"] == {"base_entries": 19, "new_entries": 1, "counted": False}
    assert report["criteria"]["KOH-04"] is True
    rows["new"]["err7_hold"] = [hrow(i, keep_out=1 if i == 0 else 0) for i in range(20)]
    assert rk.hardening_report(rows, hard_arms())["criteria"]["KOH-04"] is False


def test_koh_04_fails_as_untested_when_one_kind_has_no_counted_arm() -> None:
    for kind in ("hold", "appr"):
        rows = hard_rows()
        for metres in (6, 7, 8):
            rows["base"][f"err{metres}_{kind}"] = [hrow(i) for i in range(20)]
        assert rk.hardening_report(rows, hard_arms())["criteria"]["KOH-04"] is False, kind


def test_koh_05_fails_on_an_unfinished_monitor_burn() -> None:
    rows = hard_rows()
    rows["new"]["err8_appr"][0] = hrow(0, reason="keep-out monitor", v_error_at_trigger_H_m_s=[0.0, 0.0, 0.0])
    report = rk.hardening_report(rows, hard_arms())
    assert report["monitor_burns"]["unfinished"] == 1 and report["criteria"]["KOH-05"] is False
