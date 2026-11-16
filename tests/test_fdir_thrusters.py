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


def rotated(direction: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Return the direction turned by the rotation vector phi (Rodrigues)."""
    angle = float(np.linalg.norm(phi))
    if angle == 0.0:
        return direction
    k = phi / angle
    return direction * np.cos(angle) + np.cross(k, direction) * np.sin(angle) + k * (k @ direction) * (1.0 - np.cos(angle))


def test_misalignment_jacobian_matches_a_small_rotation() -> None:
    """G_i phi is the change of thruster i's wrench column for a small rotation phi of its direction (note 19)."""
    g = fdir.misalignment_jacobians(POSITIONS, DIRECTIONS)
    phi = np.array([1e-4, -2e-4, 1.5e-4])
    for i in range(len(DIRECTIONS)):
        d = rotated(DIRECTIONS[i], phi)
        column = np.r_[d, np.cross(POSITIONS[i], d)]
        assert np.allclose(column - B[:, i], g[i] @ phi, atol=1e-7)


def misaligned_b(rng: np.random.Generator, sigma_rad: float) -> np.ndarray:
    """Return B with every direction turned by sigma_rad per axis (as gnc/sim.py's dispersion)."""
    directions = np.array([rotated(d, sigma_rad * rng.standard_normal(3)) for d in DIRECTIONS])
    return configuration_matrix(POSITIONS, directions)


def test_misalignment_variance_predicts_the_scatter_of_misaligned_wrenches() -> None:
    """Over many misalignment draws the wrench error's per-axis variance matches window_sigma's model."""
    rng = np.random.default_rng(19)
    sigma_rad = np.deg2rad(2.0)
    var = fdir.misalignment_variance(fdir.misalignment_jacobians(POSITIONS, DIRECTIONS), sigma_rad)
    monitor = fdir.ThrusterMonitor(B, F_MAX, np.zeros(6), misalignment_var=var)
    thrust = rng.uniform(0.0, 0.8, 12)
    errors = np.array([(misaligned_b(rng, sigma_rad) - B) @ thrust for _ in range(4000)])
    predicted = fdir.window_sigma(monitor, thrust)
    assert np.allclose(errors.std(axis=0), predicted, rtol=0.06)


def test_misalignment_with_high_thrust_raises_no_false_isolation() -> None:
    """Note 19: 2 deg of misalignment and approach-burn thrust made the sensor-only threshold isolate a healthy
    thruster (tuning seeds 7030, 7032, 7036, 7045, 7049). With the misalignment term it stays quiet, and a
    stuck-off thruster carrying a share of that thrust is still isolated."""
    sigma_rad = np.deg2rad(2.0)
    var = fdir.misalignment_variance(fdir.misalignment_jacobians(POSITIONS, DIRECTIONS), sigma_rad)
    burn = np.zeros(12)
    burn[[0, 1]] = 0.75  # a sustained +x burn on one face's pair, as at the start of APPROACH
    old_faults = 0
    for seed in range(20):
        rng = np.random.default_rng([seed, 19])
        b_true = misaligned_b(rng, sigma_rad)
        old = fdir.ThrusterMonitor(B, F_MAX, SIGMA / np.sqrt(10), window=10)
        new = fdir.ThrusterMonitor(B, F_MAX, SIGMA / np.sqrt(10), window=10, misalignment_var=var)
        for k in range(300):
            thrust = burn + rng.uniform(0.0, 0.05, 12) if k < 150 else rng.uniform(0.0, 0.1, 12)
            measured = b_true @ thrust + rng.normal(0.0, SIGMA)
            fdir.monitor_step(old, 0.1 * k, measured, B @ thrust, thrust)
            assert fdir.monitor_step(new, 0.1 * k, measured, B @ thrust, thrust) is None
        old_faults += old.fault is not None
    assert old_faults >= 5  # the sensor-only threshold isolates a healthy thruster in many draws
    rng = np.random.default_rng(7)
    b_true = misaligned_b(rng, sigma_rad)
    monitor = fdir.ThrusterMonitor(B, F_MAX, SIGMA / np.sqrt(10), window=10, misalignment_var=var)
    found = None
    for k in range(60):
        thrust = rng.uniform(0.0, 0.2, 12)
        thrust[4] = 0.5
        delivered = thrust.copy()
        if k >= 10:
            delivered[4] = 0.0
        found = fdir.monitor_step(monitor, 0.1 * k, b_true @ delivered + rng.normal(0.0, SIGMA), B @ thrust, thrust) or found
    assert found is not None and found.index == 4 and found.kind == "stuck_off"


@pytest.mark.parametrize("kind", ["stuck_on", "stuck_off"])
def test_an_isolated_fault_aborts_unless_already_aborting(kind: str) -> None:
    """Note 19: eleven thrusters cannot hold, so isolation requests an abort in INIT, APPROACH and HOLD."""
    fault = fdir.ThrusterFault(5, kind, 0.1)
    assert all(fdir.aborts_on_isolation(fault, mode) for mode in ("INIT", "APPROACH", "HOLD"))
    assert not fdir.aborts_on_isolation(fault, "ABORT")


@pytest.mark.parametrize("lost", range(12))
def test_eleven_thrusters_lose_one_force_direction_and_one_torque_sign(lost: int) -> None:
    """Note 19's reason: with any thruster removed, exactly one pure force direction and one pure torque sign
    need a negative thrust (no non-negative solution of B x = w)."""
    from scipy.optimize import linprog

    b = np.delete(B, lost, axis=1)
    infeasible = []
    for k in range(6):
        for sign in (1.0, -1.0):
            w = np.zeros(6)
            w[k] = sign * 0.01
            if linprog(np.ones(11), A_eq=b, b_eq=w, bounds=[(0, None)] * 11, method="highs").status != 0:
                infeasible.append((k, sign))
    assert len(infeasible) == 2 and {k < 3 for k, _ in infeasible} == {True, False}


@pytest.mark.parametrize("lost", range(12))
def test_the_abort_attitude_per_lost_thruster(lost: int) -> None:
    """Note 20's table at the hold: 4 and 5 (radial) need the roll, 8 and 9 (along the boresight) the turn
    away, the rest burn at the pointing attitude; the chosen attitude can give the burn."""
    from types import SimpleNamespace

    from gnc import abort, allocation
    from gnc.config import load_yaml as load

    gnc_cfg = load(CONFIG_DIR / "gnc.yaml")
    burn = abort.from_config(gnc_cfg, 1.0591e-3)
    burn.dv_cmd_H = np.asarray(gnc_cfg["abort"]["v_post_H_m_s"], dtype=float)
    nav = SimpleNamespace(t=0.0, rho_H=np.array([0.0, -13.0, 0.0]))
    roll = np.asarray(gnc_cfg["pointing"]["roll_reference_H"], dtype=float)
    healthy = allocation.healthy_matrix(allocation.with_fault(allocation.Allocator(B, F_MAX, np.ones(12), 0.0, 0.0), lost, 0.0))
    expected = {4: (False, -1.0), 5: (False, -1.0), 8: (True, 1.0), 9: (True, 1.0)}.get(lost, (False, 1.0))
    assert abort.choose_attitude(burn, nav, healthy, roll) == expected
