"""GNC-FDIR-14..16: surface range, field of view and the approach-phase estimate error
(docs/gnc_keepout_hardening_design.md, section 5).

Interface under test:
  keepout_monitor.surface_depth_m(points_B, toward_B)   depth of the nearest surface ahead of the reference point
  monitor keys `reads: surface` and `fov_half_angle_deg`; measure/step take depth_m and off_boresight_rad
  sim.keepout_geometry(sim)                             (depth_m, off_boresight_rad) from the truth
  scenario `estimate_fault.start_range_m`               start below a true range instead of at hold entry
"""

import copy
import inspect
from dataclasses import replace

import numpy as np
import pytest

from gnc import keepout_monitor, sim
from gnc.config import CONFIG_DIR, load_configs
from gnc.cw import hill_dcm
from gnc.types import Mode
from pose.attitude import beta_to_dcm, random_beta
from tests.test_keepout_monitor import CFG, CLEAN
from tests.test_mode_manager import nav

CUBE = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-2.0, 2.0) for z in (-0.5, 1.5)])
SURFACE = {**CLEAN, "reads": "surface", "fov_half_angle_deg": 10.0}


# 1. depth


@pytest.mark.parametrize("toward, depth", [((1, 0, 0), 1.0), ((0, -1, 0), 2.0), ((0, 0, 1), 1.5), ((0, 0, -1), 0.5)])
def test_depth_is_the_support_of_the_points_in_the_viewing_direction(toward, depth: float) -> None:
    assert keepout_monitor.surface_depth_m(CUBE, np.array(toward, float)) == pytest.approx(depth)


def test_depth_does_not_depend_on_the_length_of_the_direction() -> None:
    u = np.array([1.0, 2.0, -2.0])
    assert keepout_monitor.surface_depth_m(CUBE, 7.0 * u) == pytest.approx(keepout_monitor.surface_depth_m(CUBE, u / 3.0))


def test_the_model_depth_stays_inside_the_design_note_bounds() -> None:
    m = keepout_monitor.from_config(SURFACE, 0)
    rng = np.random.default_rng(0)
    depths = [keepout_monitor.surface_depth_m(m.points_B, rng.normal(size=3)) for _ in range(2000)]
    assert min(depths) >= 1.05 and max(depths) <= 3.0


def test_a_surface_reading_is_the_range_less_the_depth() -> None:
    m = keepout_monitor.from_config(SURFACE, 0)
    assert keepout_monitor.measure(m, 0.0, 10.0, depth_m=2.0) == pytest.approx(8.0)


# 2. field of view


def test_outside_the_field_of_view_there_is_no_sample_and_inside_there_is() -> None:
    m = keepout_monitor.from_config(SURFACE, 0)
    assert keepout_monitor.measure(m, 0.0, 10.0, off_boresight_rad=np.deg2rad(9.9)) is not None
    assert keepout_monitor.measure(m, 1.0, 10.0, off_boresight_rad=np.deg2rad(10.1)) is None


def test_a_lost_view_neither_counts_nor_resets() -> None:
    m = keepout_monitor.from_config({**SURFACE, "r_trig_m": 8.0}, 0)
    inside, outside = 0.0, np.deg2rad(20.0)
    fired = [keepout_monitor.step(m, float(t), 7.0, off_boresight_rad=a) for t, a in enumerate((inside, inside, outside, inside))]
    assert fired == [False, False, False, True]


# 3. independence


def test_the_monitor_functions_still_take_no_navigation_estimate() -> None:
    for fn in (keepout_monitor.surface_depth_m, keepout_monitor.measure, keepout_monitor.step, sim.keepout_geometry):
        assert not set(inspect.signature(fn).parameters) & {"nav", "estimate", "nav_estimate", "navigator"}, fn.__name__


def built(monitor: dict | None = None, fault: dict | None = None, mode: Mode = Mode.HOLD) -> sim.Simulation:
    base = load_configs(CONFIG_DIR / "scenario_7a.yaml")
    gnc, scenario = copy.deepcopy(base.gnc), copy.deepcopy(base.scenario)
    if monitor is not None:
        gnc["fdir"]["keepout_monitor"] = monitor
    if fault is not None:
        scenario["estimate_fault"] = fault
    run = sim.build(replace(base, gnc=gnc, scenario=scenario), seed=0)
    run.modes.mode = mode
    return run


@pytest.mark.parametrize("seed", range(4))
def test_the_sim_geometry_comes_from_the_true_attitudes(seed: int) -> None:
    run = built(SURFACE)
    run.truth = replace(run.truth, t=100.0 * seed, rho_H=np.array([0.5, -13.0, 0.3]), beta_BN=random_beta(np.random.default_rng(seed)))
    dcm_hn = hill_dcm(run.n, run.truth.t)
    toward_B = beta_to_dcm(run.truth.beta_BN) @ (dcm_hn.T @ run.truth.rho_H)  # from the target to the chaser
    boresight_N = beta_to_dcm(run.truth.beta_AN).T @ run.dcm_CA.T @ np.array([0.0, 0.0, 1.0])
    target_N = -dcm_hn.T @ run.truth.rho_H
    depth, off = sim.keepout_geometry(run)
    assert depth == pytest.approx(keepout_monitor.surface_depth_m(run.keepout.points_B, toward_B))
    assert off == pytest.approx(np.arccos(boresight_N @ target_N / np.linalg.norm(target_N)))


# 4. the approach-phase estimate error

APPROACH_FAULT = {"offset_m": 7.0, "duration_s": 60.0, "start_range_m": 20.0}


def range_after(run: sim.Simulation, t: float, true_range: float) -> float:
    run.truth = replace(run.truth, t=t, rho_H=np.array([0.0, -true_range, 0.0]))
    return float(np.linalg.norm(sim.force_estimate_error(run, nav(t, [0.0, -true_range, 0.0], [0.0, 0.0, 0.0])).rho_H))


def test_it_starts_at_the_first_step_below_the_true_range_and_lasts_the_duration() -> None:
    run = built(fault=APPROACH_FAULT, mode=Mode.APPROACH)
    assert range_after(run, 10.0, 25.0) == pytest.approx(25.0)
    assert range_after(run, 20.0, 19.9) == pytest.approx(26.9)
    assert range_after(run, 79.9, 18.0) == pytest.approx(25.0)
    assert range_after(run, 80.0, 18.0) == pytest.approx(18.0)


def test_it_does_not_start_again() -> None:
    run = built(fault=APPROACH_FAULT, mode=Mode.APPROACH)
    range_after(run, 20.0, 19.0)
    run.modes.mode = Mode.HOLD
    assert range_after(run, 200.0, 13.0) == pytest.approx(13.0)


def test_it_does_not_start_before_the_approach() -> None:
    run = built(fault=APPROACH_FAULT, mode=Mode.INIT)
    assert range_after(run, 5.0, 19.0) == pytest.approx(19.0)


# 5. absent keys


def test_without_the_new_keys_the_f13_monitor_reads_the_same_samples() -> None:
    old, new = keepout_monitor.from_config(CFG, 7), keepout_monitor.from_config(CFG, 7)
    assert new.points_B is None
    a = [keepout_monitor.measure(old, float(t), 12.0) for t in range(300)]
    b = [keepout_monitor.measure(new, float(t), 12.0, depth_m=2.0, off_boresight_rad=1.0) for t in range(300)]
    assert a == b


def test_without_start_range_the_error_still_starts_at_hold_entry() -> None:
    run = built(fault={"offset_m": 6.0, "duration_s": 60.0}, mode=Mode.APPROACH)
    assert range_after(run, 10.0, 15.0) == pytest.approx(15.0)
    run.modes.mode = Mode.HOLD
    assert range_after(run, 20.0, 13.0) == pytest.approx(19.0)


def test_gnc_yaml_still_has_no_monitor() -> None:
    assert "keepout_monitor" not in load_configs(CONFIG_DIR / "scenario_7a.yaml").gnc["fdir"]
