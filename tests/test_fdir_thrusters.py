"""Tests for the 7d thruster fault isolation (gnc/fdir.py): every thruster, stuck on and stuck off."""
import numpy as np
import pytest

from gnc import fdir
from gnc.allocation import configuration_matrix
from gnc.config import CONFIG_DIR, load_yaml

VEHICLE = load_yaml(CONFIG_DIR / "vehicle.yaml")
POSITIONS = np.array([t["position_A_m"] for t in VEHICLE["thrusters"]["list"]], dtype=float)
DIRECTIONS = np.array([t["direction_A"] for t in VEHICLE["thrusters"]["list"]], dtype=float)
B = configuration_matrix(POSITIONS, DIRECTIONS)
F_MAX = float(VEHICLE["thrusters"]["f_max_n"])
SIGMA = np.r_[np.full(3, 0.02), np.full(3, 0.005)]  # N, N m: window-mean scatter without a fault


def test_measured_wrench_recovers_force_and_torque() -> None:
    """A known force and torque over one step come back from the specific force and the rate change."""
    inertia = np.diag([30.5, 30.5, 25.0])
    force, torque, dt = np.array([0.3, -0.2, 0.1]), np.array([0.05, 0.0, -0.02]), 0.1
    omega0 = np.zeros(3)
    omega1 = omega0 + np.linalg.solve(inertia, torque) * dt
    w = fdir.measured_wrench(150.0, inertia, force / 150.0, omega0, omega1, dt)
    assert np.allclose(w, np.r_[force, torque], atol=1e-6)  # the test's rate step leaves out omega x I omega (second order)


@pytest.mark.parametrize("index", range(12))
@pytest.mark.parametrize("kind", ["stuck_on", "stuck_off"])
def test_isolate_every_thruster(index: int, kind: str) -> None:
    """The faulty thruster and the kind are found from a noisy window-mean residual."""
    rng = np.random.default_rng(index)
    thrust = rng.uniform(0.0, 0.3, 12)
    thrust[index] = 0.4  # commanded, so a stuck-off is visible; its twin on the opposite side is not at 0.6
    s = F_MAX - thrust[index] if kind == "stuck_on" else -thrust[index]
    residual = B[:, index] * s + rng.normal(0.0, SIGMA)
    fault = fdir.isolate(B, residual, thrust, F_MAX, SIGMA)
    assert fault is not None and fault.index == index and fault.kind == kind


def test_no_fault_and_no_isolation_on_noise() -> None:
    """Without a fault the monitor never fires over a long run of noisy windows."""
    rng = np.random.default_rng(5)
    monitor = fdir.ThrusterMonitor(B, F_MAX, SIGMA / np.sqrt(10), window=10)
    for k in range(5000):
        thrust = rng.uniform(0.0, 0.3, 12)
        commanded = B @ thrust
        measured = commanded + rng.normal(0.0, SIGMA)  # per-step scatter; the window mean has SIGMA / sqrt(10)
        assert fdir.monitor_step(monitor, 0.1 * k, measured, commanded, thrust) is None


def test_monitor_isolates_a_stuck_on_thruster_within_a_window() -> None:
    """A thruster stuck on from t = 1 s is detected within one window and isolated one window later."""
    rng = np.random.default_rng(6)
    monitor = fdir.ThrusterMonitor(B, F_MAX, SIGMA / np.sqrt(10), window=10)
    found = None
    for k in range(40):
        thrust = rng.uniform(0.0, 0.2, 12)
        delivered = thrust.copy()
        if k >= 10:
            delivered[7] = F_MAX
        found = fdir.monitor_step(monitor, 0.1 * k, B @ delivered + rng.normal(0.0, SIGMA), B @ thrust, thrust) or found
    assert found is not None and found.index == 7 and found.kind == "stuck_on"
    assert monitor.detected_t <= 2.0 and monitor.isolated_t <= 3.0
