"""The error-structure estimators recover the 7b model's own parameters from its generated sequences."""

import numpy as np
import polars as pl
import pytest

from gnc import error_model_7c as em
from gnc import measurement_model as mm
from gnc.config import CONFIG_DIR, load_yaml, merged
from gnc.navigation import load_keypoints
from pose.attitude import beta_to_dcm
from pose.dynamics import propagate_attitude

ERRORS = load_yaml(CONFIG_DIR / "errors.yaml")
INERTIA = np.diag([775.188, 609.712, 543.559])


def synthetic_run(seed: int, f_o: float, frames: int = 6000) -> pl.DataFrame:
    """A tumbling target (6 deg/s, to sweep the views quickly) seen from 13 m, through the 7b generator."""
    clean = {"range_bias": {"fraction_of_range": 0.0, "inflate_r": False}, "failures": {"normal": 0.0, "backlit": 0.0},
             "lighting": {"backlit_probability": 0.0, "force_backlit": False}, "orientation_field": {"fraction": f_o},
             "outliers": {"gross": {"normal": 0.0, "backlit": 0.0}, "bursts": {"window_s": 1e9}, "faults": {"window_s": 1e9}}}
    model = mm.from_config(merged(ERRORS, clean), load_keypoints(), np.random.default_rng(seed), 0.1, frames * 0.1)
    betas, _ = propagate_attitude(np.array([1.0, 0, 0, 0]), np.deg2rad(6.0) * np.array([0.6, 0.48, 0.64]), INERTIA, 0.1, frames, substeps=2)
    r_c = np.array([0.0, 0.0, 13.0])
    rows = []
    for i in range(frames):
        out = mm.generate(model, i * 0.1, betas[i], r_c)
        view = -beta_to_dcm(betas[i]) @ r_c / 13.0
        rows.append({"t": i * 0.1, "mode": "HOLD", "range_m": 13.0, "nav_kind": out.kind, "nav_accepted": out.kind == "ok", "back_lit": False, "raw_nees": 6.0,
                     **{f"meas_err_{a}": float(v) for a, v in zip(("ax", "ay", "az", "x", "y", "z"), out.true_error)},
                     **{f"view_B_{a}": float(v) for a, v in zip("xyz", view)}})
    return pl.DataFrame(rows)


@pytest.fixture(scope="module")
def runs() -> dict[float, list[pl.DataFrame]]:
    return {f_o: [synthetic_run(seed, f_o) for seed in (1, 2)] for f_o in (0.0, 0.3)}


def test_time_structure_recovers_tau_and_the_correlated_fraction(runs) -> None:
    """With f_o = 0 the boresight error is 0.4 Gauss-Markov (tau 1.3 s) plus white."""
    fit = em.summarise(runs[0.0])["time"]
    assert fit["tau_s"] == pytest.approx(1.3, rel=0.25)
    assert fit["fraction"] == pytest.approx(0.4, abs=0.08)


def test_orientation_share_recovers_f_o(runs) -> None:
    none = em.summarise(runs[0.0])
    some = em.summarise(runs[0.3])
    assert none["orientation_runs"] == 2 and some["orientation_runs"] == 2
    assert none["orientation_share"]["z"] < 0.06
    assert some["orientation_share"]["z"] == pytest.approx(0.3, abs=0.1)


def test_band_fractions_match_the_generator(runs) -> None:
    band = em.summarise(runs[0.0])["bands"]["12-15 normal"]
    assert band["boresight_rms"] == pytest.approx(0.014, abs=0.003)
    assert band["failed_share"] == 0.0 and band["gross_share"] == 0.0


def test_dropout_episodes_and_thresholds() -> None:
    kinds = np.array(["ok"] * 5 + ["failed"] * 20 + ["ok"] * 5 + ["failed"] * 40)
    modes = np.array(["INIT"] * 30 + ["APPROACH"] * 40)
    accepted = kinds == "ok"
    assert em.episodes(kinds, modes, accepted) == [(20, "INIT"), (40, "APPROACH")]
    frame = pl.DataFrame({"nav_kind": kinds, "mode": modes, "nav_accepted": accepted})
    summary = em.dropout_summary([frame])
    assert summary["episodes"]["APPROACH"]["longest_s"] == pytest.approx(4.0)
    assert summary["runs_aborted_by_threshold_s"] == {"1.5": 1, "3.0": 1, "5.0": 0, "10.0": 0}
