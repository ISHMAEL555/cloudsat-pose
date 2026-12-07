"""GNC-FDIR-10, 11: the independent keep-out monitor (docs/gnc_keepout_monitor_design.md, sections 4 and 6)."""

import copy
import inspect
from dataclasses import replace

import numpy as np
import pytest

from gnc import keepout_monitor, mode_manager, sim
from gnc.config import CONFIG_DIR, load_configs
from gnc.types import Mode
from tests.test_mode_manager import nav

CFG = {
    "r_trig_m": 8.4, "k": 3, "rate_hz": 1.0, "sigma_m": 0.05, "sigma_rel": 0.005, "bias_sigma_m": 0.05,
    "dropout": 0.05, "outlier_prob": 0.005, "outlier_m": 30.0,
}
CLEAN = {**CFG, "sigma_m": 0.0, "sigma_rel": 0.0, "bias_sigma_m": 0.0, "dropout": 0.0, "outlier_prob": 0.0}


def monitor(cfg: dict = CFG, seed: int = 0) -> keepout_monitor.KeepOutMonitor:
    return keepout_monitor.from_config(cfg, seed)


def fed(samples: list[float | None]) -> list[bool]:
    """Return the monitor's answer after each sample."""
    m = monitor()
    return [keepout_monitor.update(m, s) for s in samples]


# KOM tests 1: the rule


def test_it_fires_on_the_k_th_sample_below_the_trigger_radius_and_not_before() -> None:
    assert fed([8.0, 8.0, 8.0]) == [False, False, True]


def test_a_sample_at_the_trigger_radius_is_not_below_it() -> None:
    assert fed([8.4, 8.4, 8.4, 8.4]) == [False] * 4


def test_a_missing_sample_neither_counts_nor_resets() -> None:
    assert fed([8.0, 8.0, None, 8.0]) == [False, False, False, True]
    assert fed([None, None, None, None]) == [False] * 4


def test_one_far_reading_resets_the_count() -> None:
    assert fed([8.0, 8.0, 20.0, 8.0, 8.0]) == [False] * 5
    assert fed([8.0, 8.0, 20.0, 8.0, 8.0, 8.0])[-1] is True


def test_once_fired_it_stays_fired() -> None:
    assert fed([8.0, 8.0, 8.0, 20.0, None]) == [False, False, True, True, True]


# KOM tests 3: the sensor model


def test_one_sample_per_period_and_none_in_between() -> None:
    m = monitor(CLEAN)
    got = [keepout_monitor.measure(m, 0.1 * k, 10.0) for k in range(30)]
    assert [k for k, g in enumerate(got) if g is not None] == [0, 10, 20]


def test_a_clean_sensor_reads_the_true_range() -> None:
    assert keepout_monitor.measure(monitor(CLEAN), 0.0, 9.5) == pytest.approx(9.5)


def test_the_same_seed_gives_the_same_samples_and_another_seed_does_not() -> None:
    def draw(seed: int) -> list[float | None]:
        m = monitor(CFG, seed)
        return [keepout_monitor.measure(m, float(k), 10.0) for k in range(300)]

    assert draw(4) == draw(4)
    assert draw(4) != draw(5)


def test_noise_dropout_and_outliers_have_the_configured_size() -> None:
    n = 200_000
    m = monitor(replace_cfg(rate_hz=1.0), seed=1)
    got = [keepout_monitor.measure(m, float(k), 10.0) for k in range(n)]
    valid = np.array([g for g in got if g is not None])
    assert abs(1.0 - len(valid) / n - 0.05) < 0.003  # dropout
    far = valid > 20.0
    assert abs(far.sum() / len(valid) - 0.005) < 0.0007  # outliers
    assert np.all(np.abs(valid[far] - 40.0) < 1.0)  # 30 m too far, plus the noise
    near = valid[~far]
    assert np.std(near) == pytest.approx(0.05 + 0.005 * 10.0, rel=0.03)  # 1 sigma at 10 m
    assert abs(np.mean(near) - 10.0) < 0.2  # only the run's bias is left, 1 sigma 0.05 m


def replace_cfg(**kwargs) -> dict:
    return {**CFG, **kwargs}


def test_the_bias_is_drawn_once_per_run() -> None:
    biases = [keepout_monitor.measure(monitor({**CLEAN, "bias_sigma_m": 0.05}, seed), 0.0, 10.0) - 10.0 for seed in range(400)]
    assert np.std(biases) == pytest.approx(0.05, rel=0.15)
    m = monitor({**CLEAN, "bias_sigma_m": 0.05}, 3)
    first, second = keepout_monitor.measure(m, 0.0, 10.0), keepout_monitor.measure(m, 1.0, 10.0)
    assert first == second


# KOM tests 2: independence (GNC-FDIR-11)


def test_nothing_the_monitor_calls_takes_a_navigation_estimate() -> None:
    for fn in (keepout_monitor.from_config, keepout_monitor.measure, keepout_monitor.update, keepout_monitor.step):
        names = set(inspect.signature(fn).parameters)
        assert not names & {"nav", "estimate", "nav_estimate", "navigator"}, fn.__name__


class Forbidden:
    """Stands in for a navigator: any use fails."""

    def __getattr__(self, name: str):
        raise AssertionError(f"the keep-out monitor touched the navigator ({name})")


def built(cfg: dict | None) -> sim.Simulation:
    base = load_configs(CONFIG_DIR / "scenario_7a.yaml")
    gnc = copy.deepcopy(base.gnc)
    if cfg is not None:
        gnc["fdir"]["keepout_monitor"] = cfg
    run = sim.build(replace(base, gnc=gnc), seed=0)
    run.modes.mode = Mode.HOLD
    return run


def place(run: sim.Simulation, t: float, rho_y: float) -> None:
    run.truth = replace(run.truth, t=t, rho_H=np.array([0.0, rho_y, 0.0]))


def test_the_sim_monitor_reads_truth_and_never_the_navigator() -> None:
    run = built(CLEAN)
    run.navigator = Forbidden()
    for k in range(40):
        place(run, 0.1 * k, -8.0)
        sim.monitor_keepout(run)
    assert run.modes.fdir_abort == "keep-out monitor"


# KOM tests 4: the abort


def test_a_near_measurement_aborts_although_the_estimate_is_far() -> None:
    run = built(CLEAN)
    for k in range(25):
        place(run, 0.1 * k, -8.0)  # truth: 8 m, inside the trigger radius
        sim.monitor_keepout(run)
    state = mode_manager.update(run.modes, nav(2.5, [0.0, -13.0, 0.0], [0.0, 0.0, 0.0]), False, 0.0)  # estimate: 13 m
    assert state.mode == Mode.ABORT and run.modes.abort_reason == "keep-out monitor"


def test_it_fires_at_the_third_sample_with_a_clean_sensor() -> None:
    run = built(CLEAN)
    fired_at = None
    for k in range(40):
        place(run, 0.1 * k, -8.0)
        sim.monitor_keepout(run)
        if run.modes.fdir_abort and fired_at is None:
            fired_at = 0.1 * k
    assert fired_at == pytest.approx(2.0)  # samples at 0, 1, 2 s


def test_no_abort_while_the_true_range_is_outside_the_trigger_radius() -> None:
    run = built(CLEAN)
    for k in range(200):
        place(run, 0.1 * k, -9.0)
        sim.monitor_keepout(run)
    assert run.modes.fdir_abort == ""


def test_it_does_not_replace_an_abort_reason_already_set() -> None:
    run = built(CLEAN)
    run.modes.fdir_abort = "thruster stuck_off"
    for k in range(40):
        place(run, 0.1 * k, -8.0)
        sim.monitor_keepout(run)
    assert run.modes.fdir_abort == "thruster stuck_off"


def test_it_acts_only_in_approach_and_hold() -> None:
    for mode in (Mode.INIT, Mode.ABORT):
        run = built(CLEAN)
        run.modes.mode = mode
        for k in range(40):
            place(run, 0.1 * k, -8.0)
            sim.monitor_keepout(run)
        assert run.modes.fdir_abort == ""


# KOM tests 5: absent key


def test_without_the_config_key_there_is_no_monitor() -> None:
    assert keepout_monitor.from_config(None, 0) is None
    run = built(None)
    assert run.keepout is None
    sim.monitor_keepout(run)  # a no-op
    assert run.modes.fdir_abort == ""


def test_gnc_yaml_does_not_switch_it_on() -> None:
    gnc = load_configs(CONFIG_DIR / "scenario_7a.yaml").gnc
    assert "keepout_monitor" not in gnc["fdir"]


def test_the_configured_values_reach_the_monitor() -> None:
    m = built({**CFG, "r_trig_m": 8.8, "k": 5}).keepout
    assert m.r_trig_m == 8.8 and m.k == 5 and m.rate_hz == 1.0
