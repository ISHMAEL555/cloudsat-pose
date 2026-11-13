"""End-to-end regression of the nominal 7a scenario with seed 0 (GNC-SW-02), and the requirement checks."""

import json
from pathlib import Path

import pytest

from gnc import config, sim

REFERENCE = json.loads((Path(__file__).parent / "reference" / "gnc_7a_reference.json").read_text())


@pytest.fixture(scope="module")
def summary(tmp_path_factory) -> dict:
    run_dir = tmp_path_factory.mktemp("nominal_7a")
    return sim.run(config.load_configs(), seed=0, run_dir=run_dir) | {"run_dir": run_dir}


def test_run_directory_holds_the_provenance(summary) -> None:
    run_dir = summary["run_dir"]
    provenance = json.loads((run_dir / "provenance.json").read_text())
    assert provenance["seed"] == 0 and "commit" in provenance and "dirty" in provenance
    for name in ("vehicle.yaml", "gnc.yaml", "scenario.yaml", "log.parquet", "summary.json"):
        assert (run_dir / name).exists()


def test_reproduces_the_stored_summary(summary) -> None:
    for key, value in REFERENCE.items():
        if isinstance(value, str):
            assert summary[key] == value
        else:
            assert summary[key] == pytest.approx(value, abs=1e-6), key


def test_requirements_on_the_nominal_run(summary) -> None:
    assert summary["corridor_violations"] == 0 and summary["keep_out_violations"] == 0  # GNC-GUI-01
    assert summary["hold_error_steady_max_m"] <= 0.5 and summary["hold_speed_steady_max_m_s"] <= 0.02  # GNC-GUI-02, from 120 s after entry
    assert summary["hold_error_entry_max_m"] <= 0.5  # reported, the 30 s entry rule keeps it inside the box
    assert summary["dv_trans_m_s"] <= 1.5 and summary["dv_att_m_s"] <= 0.1 and summary["dv_total_m_s"] <= 3.0  # GNC-GUI-03
    assert summary["pointing_error_max_deg"] <= 2.0  # GNC-CTL-01 in APPROACH and HOLD, after the acquisition gate
    assert summary["approach_entered_s"] >= 10.0  # the gate's dwell
    assert summary["final_mode"] == "HOLD"
    latency = summary["latency_ms"]
    per_step = sum(latency[stage]["mean_ms"] for stage in ("guidance", "pointing", "control", "allocation"))
    assert per_step <= 50.0  # GNC-PERF-02, mean over the control steps
