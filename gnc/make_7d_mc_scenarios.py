"""Write the 7d Monte Carlo scenarios from the rendered 7d ones and the measured error model (note sections 3, 7).

    .venv/bin/python -m gnc.make_7d_mc_scenarios

Each Monte Carlo scenario is its rendered counterpart with `measurements: synthetic` and the view-field
error model (`errors: {model: view_field, view_field: {...}}`): the field file and its sha256, the
generator's a and tau from `results/gnc/view_field_fit.json` and the degraded-measurement errors from
`results/gnc/degraded_qualification.json`. The fault set adds a random thruster fault per seed; the abort
sweep a scripted abort at a random point; the long-fault set the 7b fault model (20 frames, 60 s into HOLD). Frames are not kept (no renderer).
"""

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from gnc.config import CONFIG_DIR, ROOT

FIELD = ROOT / "results" / "gnc" / "view_sweep" / "field.npz"
FIT = ROOT / "results" / "gnc" / "view_field_fit.json"
DEGRADED = ROOT / "results" / "gnc" / "degraded_qualification.json"


def error_block() -> dict[str, Any]:
    """Return the errors override with the measured field, fit and degraded statistics."""
    fit = json.loads(FIT.read_text(encoding="utf-8"))
    degraded = json.loads(DEGRADED.read_text(encoding="utf-8"))
    lateral = degraded["lateral_rms_fraction"]
    return {"model": "view_field", "view_field": {
        "path": str(FIELD.relative_to(ROOT)), "sha256": hashlib.sha256(FIELD.read_bytes()).hexdigest(),
        "white_fraction": float(fit["white_fraction"]), "tau_s": float(fit["tau_s"]), "threshold_tau_s": float(fit["threshold_tau_s"]),
        "degraded": {"boresight": float(degraded["boresight_rms_fraction"]), "lateral_x": float(lateral[0]), "lateral_y": float(lateral[1]),
                     "nees_mean": float(degraded["nees_mean"])} if degraded.get("pass") else None}}


def synthetic_version(source: str, name: str, header: str, extra: dict[str, Any] | None = None) -> None:
    """Write one Monte Carlo scenario derived from a rendered 7d scenario."""
    s = yaml.safe_load((CONFIG_DIR / f"{source}.yaml").read_text(encoding="utf-8"))
    s = copy.deepcopy(s)
    s["name"] = name
    s["measurements"] = "synthetic"
    s.pop("perception", None)
    s["errors"] = error_block()
    extra = dict(extra or {})
    s["errors"].update(extra.pop("errors", {}))
    s.update(extra)
    (CONFIG_DIR / f"scenario_{name}.yaml").write_text(header + yaml.safe_dump(s, sort_keys=False), encoding="utf-8")


def main() -> None:
    """Write every Monte Carlo scenario of note section 7."""
    common = ("# Phase 7d Monte Carlo (docs/gnc_7d_design.md, section 7), written by gnc/make_7d_mc_scenarios.py from the\n"
              "# rendered 7d scenario with the measured view-field error model. Seeds 10000-10849 (section 9).\n")
    synthetic_version("scenario_7d_spin0", "7d_mc_spin0", common)
    synthetic_version("scenario_7d_spin2", "7d_mc_spin2", common)
    synthetic_version("scenario_7d_backlit", "7d_mc_backlit", common)
    for kind in ("stuck_on", "stuck_off"):
        synthetic_version("scenario_7d_spin2", f"7d_mc_fault_{kind}", common,
                          {"thruster_fault": {"index": "random", "kind": kind, "start_s": [250.0, 1000.0]}})
    fault_errors = {"outliers": {"long_fault": {"enabled": True, "after_hold_entry_s": 60.0, "frames": 20, "kind": "fault"}}}
    synthetic_version("scenario_7d_spin2", "7d_mc_fault_long", common, {"errors": fault_errors})
    synthetic_version("scenario_7d_spin2", "7d_mc_abort", common,
                      {"abort_trigger": {"mode": "random", "approach_range_m": [13.5, 30.0], "hold_after_s": [0.0, 280.0], "hold_share": 0.5}})
    print("written")


if __name__ == "__main__":
    main()
