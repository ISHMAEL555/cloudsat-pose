"""Tuning of the long-window monitor by replay (docs/gnc_long_window_design.md, section 4)."""

import numpy as np

from gnc.allocation import configuration_matrix
from gnc.config import CONFIG_DIR, load_yaml
from gnc.tune_long_window import Candidate, choose, evaluate

THRUSTERS = load_yaml(CONFIG_DIR / "vehicle.yaml")["thrusters"]["list"]
B = configuration_matrix(np.array([t["position_A_m"] for t in THRUSTERS], dtype=float), np.array([t["direction_A"] for t in THRUSTERS], dtype=float))
CANDIDATE = Candidate(100, 0.0242, 0.00158, 6.0)


def record(index: int, short_t: float = np.nan) -> dict:
    """Return 60 s of monitor inputs; thruster `index` is dead from 20 s on and commanded in bursts (-1: no fault)."""
    t = 0.1 * np.arange(600)
    thrust = np.zeros((600, 12))
    thrust[:, 3] = np.where(np.arange(600) % 30 < 4, 0.2, 0.0)
    residual = np.zeros((600, 6))
    if index >= 0:
        residual[200:] = -np.outer(thrust[200:, index], B[:, index])
    return {"t": t, "res": residual, "thr": thrust, "b": B, "mis": np.zeros((12, 6)), "index": index, "kind": "stuck_off" if index >= 0 else "",
            "start": 20.0 if index >= 0 else np.nan, "short_t": short_t, "short_index": index, "short_kind": "stuck_off"}


def test_evaluate_counts_a_long_isolation_and_its_delay() -> None:
    """The dead thruster is found after the onset; the fault-free run stays silent."""
    out = evaluate(CANDIDATE, [record(3), record(-1)])
    assert (out["stuck_off_correct"], out["false_isolations"], out["wrong"]) == (1, 0, 0)
    assert 0.0 < out["delay_median_s"] < 30.0 and out["fault_free_max_sigma"] == 0.0


def test_an_earlier_short_isolation_wins() -> None:
    """Its delay is the one counted."""
    assert evaluate(CANDIDATE, [record(3, short_t=21.0)])["delay_median_s"] == 1.0


def result(correct: int, delay: float, false: int = 0, wrong: int = 0, quiet: float = 4.0, k: float = 6.0) -> dict:
    """Return one candidate's figures."""
    return {"candidate": Candidate(100, 0.02, 0.002, k), "stuck_off_correct": correct, "delay_median_s": delay,
            "false_isolations": false, "wrong": wrong, "fault_free_max_sigma": quiet}


def test_choose_takes_the_most_correct_among_the_eligible() -> None:
    """A false isolation, a wrong thruster or less than 1 sigma of margin rules a candidate out."""
    good = result(80, 300.0)
    assert choose([result(99, 1.0, false=1), result(98, 1.0, wrong=1), result(97, 1.0, quiet=5.1), good]) is good
    assert choose([result(99, 1.0, false=1)]) is None


def test_choose_prefers_the_shorter_delay_within_two_runs() -> None:
    """Rule 3."""
    faster = result(78, 100.0)
    assert choose([result(80, 300.0), faster, result(77, 10.0)]) is faster
