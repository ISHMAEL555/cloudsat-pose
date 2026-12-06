"""The robustness study's errors in the truth only (docs/gnc_robustness_study.md)."""

import copy
from dataclasses import replace

import numpy as np
import pytest

from gnc import sim
from gnc.config import CONFIG_DIR, load_configs

BASE = load_configs(CONFIG_DIR / "scenario_7a.yaml")


def build(seed: int = 3, **dispersion) -> sim.Simulation:
    scenario = copy.deepcopy(BASE.scenario)
    scenario["dispersion"] = {"position_H_m": [0.0, 0.0, 0.0], "velocity_H_m_s": [0.0, 0.0, 0.0], **dispersion}
    return sim.build(replace(BASE, scenario=scenario), seed=seed)


def test_without_the_keys_the_truth_is_the_configured_vehicle() -> None:
    run = build()
    assert run.b_true is None and run.bodies.chaser_mass == run.mass_kg


def test_thrust_scale_changes_each_thruster_by_its_own_bounded_factor() -> None:
    run = build(thrust_scale_error=0.05)
    b = run.allocator.b_matrix
    factors = np.linalg.norm(run.b_true[:3], axis=0) / np.linalg.norm(b[:3], axis=0)
    assert run.b_true == pytest.approx(b * factors)
    assert np.all(np.abs(factors - 1.0) <= 0.05) and np.ptp(factors) > 0.01
    assert build(thrust_scale_error=0.05).b_true == pytest.approx(run.b_true)
    assert not np.allclose(build(seed=4, thrust_scale_error=0.05).b_true, run.b_true)


def test_mass_error_is_in_the_truth_only() -> None:
    run = build(mass_error=0.05)
    assert run.mass_kg == 150.0 and run.bodies.chaser_mass != 150.0 and abs(run.bodies.chaser_mass / 150.0 - 1.0) <= 0.05
    assert run.b_true is None


def test_a_centre_of_mass_offset_changes_the_torque_arms_only() -> None:
    run = build(com_offset_m=0.02)
    b = run.allocator.b_matrix
    assert run.b_true[:3] == pytest.approx(b[:3])
    # the torque change of every thruster is -c x f for one offset c within the bound
    forces, change = b[:3].T, (run.b_true[3:] - b[3:]).T
    skew = np.vstack([np.array([[0.0, -f[2], f[1]], [f[2], 0.0, -f[0]], [-f[1], f[0], 0.0]]) for f in forces])
    c = np.linalg.lstsq(skew, change.ravel(), rcond=None)[0]
    assert skew @ c == pytest.approx(change.ravel(), abs=1e-12)
    assert np.all(np.abs(c) <= 0.02) and np.linalg.norm(c) > 0.0


def test_the_errors_compose_with_the_misalignment() -> None:
    alone = build(thruster_misalignment_deg=2.0)
    both = build(thruster_misalignment_deg=2.0, thrust_scale_error=0.05)
    factors = np.linalg.norm(both.b_true[:3], axis=0) / np.linalg.norm(alone.b_true[:3], axis=0)
    assert both.b_true == pytest.approx(alone.b_true * factors) and np.ptp(factors) > 0.01
