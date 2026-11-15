"""Tests for the 7d MEKF refit replay helpers (gnc/tune_7d.py)."""
import numpy as np

from filter import mekf
from gnc import tune_7d


def test_true_rates_match_the_mekf_propagation() -> None:
    """Central differences of an attitude advanced as the MEKF does recover its omega."""
    omega = np.array([0.01, -0.02, 0.03])
    betas = [np.array([1.0, 0.0, 0.0, 0.0])]
    for _ in range(10):
        betas.append(mekf.apply_rotation(betas[-1], omega * tune_7d.DT))
    assert np.allclose(tune_7d.true_rates(np.array(betas))[5], omega, atol=1e-9)


def test_unpack_r_round_trip() -> None:
    """The 21 logged entries give back the symmetric R."""
    a = np.random.default_rng(0).normal(size=(6, 6))
    r = a @ a.T
    assert np.allclose(tune_7d.unpack_r(r[np.triu_indices(6)]), r)


def test_choose_takes_the_most_accurate_consistent_pair() -> None:
    """Among pairs with NEES median <= 8 the smallest attitude RMS wins; none qualifying gives None."""
    table = {"a": {"nees_run_median": 9.0, "att_rms_deg": 1.0}, "b": {"nees_run_median": 7.0, "att_rms_deg": 2.0},
             "c": {"nees_run_median": 5.0, "att_rms_deg": 2.5}}
    assert tune_7d.choose(table) == "b"
    assert tune_7d.choose({"a": table["a"]}) is None
