"""The offline NIS window of gnc/nis_diagnosis_7f.py: as coded it is the flight rule (fdir_nav.nis_window_step),
and the two changed input rules do what they say."""

import numpy as np

from gnc import fdir_nav
from gnc.nis_diagnosis_7f import replay_window


def flight_trigger(nis: np.ndarray, size: int, bound: float) -> int | None:
    """The first step the flight window reports divergence on."""
    window = fdir_nav.NisWindow(size, bound)
    for k, value in enumerate(nis):
        if fdir_nav.nis_window_step(window, float(value), None, np.zeros(3)):
            return k
    return None


def test_as_coded_the_replay_is_the_flight_window() -> None:
    rng = np.random.default_rng(7)
    for _ in range(40):
        nis = rng.chisquare(6, 400) * rng.uniform(0.3, 1.6)
        nis[rng.random(400) < 0.2] = np.nan  # steps without an accepted frame
        modes = ["INIT"] * 100 + ["APPROACH"] * 300
        ours = replay_window(nis, modes, np.zeros(400, dtype=bool), False, size=20, bound=7.0)
        assert ours["trigger_step"] == flight_trigger(nis, 20, 7.0)


def test_excluded_frames_are_left_out() -> None:
    nis = np.r_[np.full(30, 1.0), np.full(60, 20.0), np.full(30, 1.0)]
    flag = np.r_[np.zeros(30, bool), np.ones(60, bool), np.zeros(30, bool)]
    modes = ["APPROACH"] * 120
    assert replay_window(nis, modes, np.zeros(120, bool), False, size=20, bound=10.0)["trigger_step"] is not None
    out = replay_window(nis, modes, flag, False, size=20, bound=10.0)
    assert out["trigger_step"] is None and out["peak"]["after"] == 1.0


def test_without_the_latch_an_init_trigger_does_not_carry_over() -> None:
    nis = np.r_[np.full(40, 20.0), np.full(40, 1.0)]
    modes = ["INIT"] * 40 + ["APPROACH"] * 40
    flag = np.zeros(80, bool)
    latched = replay_window(nis, modes, flag, False, size=20, bound=10.0)
    assert latched["trigger_step"] == 19 and latched["trigger_mode"] == "INIT"
    out = replay_window(nis, modes, flag, True, size=20, bound=10.0)
    assert out["trigger_step"] is None and out["peak"]["INIT"] == 20.0 and out["peak"]["after"] == 1.0
