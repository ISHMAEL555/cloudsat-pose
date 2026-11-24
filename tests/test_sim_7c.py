"""Fixed-seed rendered regression of Phase 7c (GNC-SW-02): 40 s at the hold, Blender + YOLO + PnP in the
loop. Local only: needs Blender and CUDA, which CI does not have."""

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

pytest.importorskip("bpy")
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("rendered perception needs CUDA", allow_module_level=True)

from gnc import config, sim  # noqa: E402

REFERENCE_PATH = Path(__file__).parent / "reference" / "gnc_7c_reference.json"
SCENARIO = config.CONFIG_DIR / "scenario_7c_regression.yaml"
WEIGHTS = Path(__file__).resolve().parent.parent / "runs" / "pose" / "cloudsat_e100" / "weights" / "best.pt"  # not in git: the v2.0 release asset or train/train_local.py
needs_weights = pytest.mark.skipif(not WEIGHTS.exists(), reason="needs the keypoint weights (runs/pose/cloudsat_e100/weights/best.pt), not in git")
pytestmark = needs_weights


def measures(run_dir: Path, summary: dict) -> dict:
    """Return the regression quantities: frame outcomes, raw PnP and filter errors over the run."""
    f = pl.read_parquet(run_dir / "log.parquet")
    ok = f.filter(pl.col("nav_kind") == "ok")
    init = f.filter(pl.col("nav_initialised"))
    raw_att = np.degrees(np.sqrt((ok["meas_err_ax"] ** 2 + ok["meas_err_ay"] ** 2 + ok["meas_err_az"] ** 2).mean()))
    return {
        "frames_ok": summary["frames_ok"], "frames_gross": summary["frames_gross"], "frames_failed": summary["frames_failed"],
        "raw_attitude_rms_deg": float(raw_att),
        "raw_boresight_rms_m": float(np.sqrt((ok["meas_err_z"] ** 2).mean())),
        "filter_attitude_rms_deg": float(np.sqrt((init["att_err_deg"] ** 2).mean())),
        "filter_boresight_rms_m": float(np.sqrt((init["rho_err_C_z"] ** 2).mean())),
        "dv_total_m_s": summary["dv_total_m_s"],
    }


@pytest.fixture(scope="module")
def result(tmp_path_factory) -> dict:
    run_dir = tmp_path_factory.mktemp("regression_7c")
    summary = sim.run(config.load_configs(SCENARIO), run_dir=run_dir)
    return {"summary": summary, "measures": measures(run_dir, summary), "run_dir": run_dir}


def test_run_directory_holds_the_perception_config(result) -> None:
    assert (result["run_dir"] / "perception.yaml").exists()
    assert result["summary"]["perf01_max_ms"] <= 100.0  # GNC-PERF-01: YOLO + PnP + filters, rendering excluded


def test_reproduces_the_stored_measures(result) -> None:
    reference = json.loads(REFERENCE_PATH.read_text())
    for key, value in reference.items():
        if isinstance(value, int):
            assert result["measures"][key] == value, key
        else:
            assert math.isclose(result["measures"][key], value, rel_tol=1e-6, abs_tol=1e-9), key


def test_the_rendered_errors_are_those_of_the_qualified_pipeline(result) -> None:
    m = result["measures"]
    assert m["frames_gross"] + m["frames_failed"] <= 0.05 * 400
    assert m["raw_boresight_rms_m"] <= 0.03 * 13.0 and m["filter_attitude_rms_deg"] <= 5.0
