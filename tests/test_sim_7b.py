"""Fixed-seed regression of Phase 7b (GNC-SW-02): the filters, the error model and the pulses in the loop."""

import json
import math
from pathlib import Path

import pytest

from gnc import config, sim

REFERENCE = json.loads((Path(__file__).parent / "reference" / "gnc_7b_reference.json").read_text())
SCENARIO = config.CONFIG_DIR / "scenario_7b_regression.yaml"


@pytest.fixture(scope="module")
def summary(tmp_path_factory) -> dict:
    run_dir = tmp_path_factory.mktemp("regression_7b")
    return sim.run(config.load_configs(SCENARIO), run_dir=run_dir) | {"run_dir": run_dir}


def test_run_directory_holds_the_7b_configs(summary) -> None:
    for name in ("errors.yaml", "nav.yaml", "provenance.json", "log.parquet"):
        assert (summary["run_dir"] / name).exists()


def test_reproduces_the_stored_summary(summary) -> None:
    for key, value in REFERENCE.items():
        if isinstance(value, (str, bool)) or value is None:
            assert summary[key] == value, key
        else:
            assert math.isclose(summary[key], value, rel_tol=1e-6, abs_tol=1e-9), key


def test_requirements_on_the_regression_run(summary) -> None:
    assert summary["final_mode"] == "HOLD"
    assert summary["corridor_violations"] == 0 and summary["keep_out_violations"] == 0  # GNC-GUI-01
    assert summary["pointing_error_max_deg"] <= 2.0  # GNC-CTL-01, thruster-only with the pulses
    assert summary["nav_gross_rejected"] == summary["nav_gross_injected"]  # GNC-NAV-05 on this seed
    assert summary["nav_rho_rms_C_steady_m"][2] <= 0.02 * 13.0  # GNC-NAV-01, boresight
    assert summary["mpc_fallbacks"] == 0
