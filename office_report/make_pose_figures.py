"""Rebuild the pose-pipeline figures of the engineering report into office_report/figures.

Wraps docs/report/make_figures.py (same data, same functions), redirecting its output and fixing the
figure style so every figure is generated at its final printed width.
Run from the project root:  OPENBLAS_NUM_THREADS=1 .venv/bin/python office_report/make_pose_figures.py
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mf", ROOT / "docs" / "report" / "make_figures.py")
mf = importlib.util.module_from_spec(spec)
sys.modules["mf"] = mf
spec.loader.exec_module(mf)
mf.FIGURES = ROOT / "office_report" / "figures"
mf.GENERATED = ROOT / "office_report" / "generated"
if __name__ == "__main__":
    mf.main()
