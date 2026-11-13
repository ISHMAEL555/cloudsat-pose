"""Load and validate the gnc YAML configs, and record run provenance."""

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs" / "gnc"


@dataclass(frozen=True)
class Configs:
    """The three config dictionaries of one run."""

    vehicle: dict[str, Any]
    gnc: dict[str, Any]
    scenario: dict[str, Any]


def load_yaml(path: Path) -> dict[str, Any]:
    """Read one YAML file into a dictionary."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a mapping")
    return data


def load_configs(
    scenario: Path | str = CONFIG_DIR / "scenario_7a.yaml",
    vehicle: Path | str = CONFIG_DIR / "vehicle.yaml",
    gnc: Path | str = CONFIG_DIR / "gnc.yaml",
) -> Configs:
    """Load and validate the configs of one run."""
    configs = Configs(load_yaml(Path(vehicle)), load_yaml(Path(gnc)), load_yaml(Path(scenario)))
    validate(configs)
    return configs


def validate(configs: Configs) -> None:
    """Check the few relations the modules rely on; raise ValueError with the reason."""
    rates = configs.gnc["rates"]
    for fast, slow in (("truth_hz", "control_hz"), ("control_hz", "guidance_hz")):
        if rates[fast] % rates[slow] != 0:
            raise ValueError(f"rates.{fast} must be a multiple of rates.{slow}")
    thrusters = configs.vehicle["thrusters"]["list"]
    if len(thrusters) < 6:
        raise ValueError("at least six thrusters are needed for a full wrench")
    for thruster in thrusters:
        direction = np.asarray(thruster["direction_A"], dtype=float)
        if not np.isclose(np.linalg.norm(direction), 1.0):
            raise ValueError("thruster directions must be unit vectors")
    inertia = np.asarray(configs.vehicle["inertia_kg_m2"], dtype=float)
    if inertia.shape != (3, 3) or not np.allclose(inertia, inertia.T) or np.any(np.linalg.eigvalsh(inertia) <= 0):
        raise ValueError("inertia must be a symmetric positive definite 3 x 3 matrix")
    if configs.scenario["constraints"]["keep_out_radius_m"] >= np.linalg.norm(configs.scenario["hold"]["rho_hold_H_m"]):
        raise ValueError("the hold point must lie outside the keep-out sphere")
    if configs.gnc["abort"]["v_post_H_m_s"][1] <= 0.0:
        raise ValueError("abort v_post must have a posigrade component so the drift is away from the target")


def mean_motion(scenario: dict[str, Any]) -> float:
    """Return n = sqrt(mu / a^3) of the target orbit, in rad/s."""
    orbit = scenario["orbit"]
    return float(np.sqrt(orbit["mu_m3_s2"] / orbit["semi_major_axis_m"] ** 3))


def git_state() -> dict[str, Any]:
    """Return the commit hash and whether the worktree is dirty; unknown outside a repository."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        return {"commit": commit, "dirty": bool(status.strip())}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": "unknown", "dirty": True}


def config_hash(configs: Configs) -> str:
    """Return a sha256 of the three configs as used, independent of file formatting."""
    text = json.dumps([configs.vehicle, configs.gnc, configs.scenario], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def write_provenance(run_dir: Path, configs: Configs, seed: int) -> None:
    """Save the configs as used, the seed and the git state into the run directory."""
    run_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (("vehicle", configs.vehicle), ("gnc", configs.gnc), ("scenario", configs.scenario)):
        (run_dir / f"{name}.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    provenance = {"seed": seed, "config_sha256": config_hash(configs), **git_state()}
    (run_dir / "provenance.json").write_text(json.dumps(provenance, indent=1), encoding="utf-8")
