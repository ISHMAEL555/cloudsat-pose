"""The abort burn's measured delta-v while the chaser rotates (GNC-FDIR-02, GNC-FDIR-05)."""

import numpy as np
import pytest

from gnc import abort, config, sensors
from gnc.types import NavEstimate

GNC = config.load_configs().gnc
MASS = 150.0


def estimate(t: float, angle: float) -> NavEstimate:
    """Return a chaser at rest, turned by angle about its z axis."""
    beta = np.array([np.cos(angle / 2.0), 0.0, 0.0, np.sin(angle / 2.0)])
    return NavEstimate(t, np.array([0.0, -13.0, 0.0]), np.zeros(3), beta, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), None, True, 0.0)


@pytest.mark.parametrize("wait_steps, rate_deg_s", [(0, 3.0), (360, 5.0)])  # turning while burning; turned 180 deg before burning
def test_the_burn_delivers_its_delta_v_while_the_chaser_turns(wait_steps: int, rate_deg_s: float) -> None:
    burn = abort.from_config(GNC, 0.0)  # n = 0: the Hill frame does not turn, so only the chaser's rotation counts
    accel = sensors.Accelerometer(np.zeros(3), 0.0, np.eye(3), np.zeros(3), 0.0)
    abort.start(burn, estimate(0.0, 0.0), accel, calibrated=False)
    burn.aligned = wait_steps == 0
    delivered_H = np.zeros(3)
    for k in range(2000):
        nav = estimate(k * burn.dt_control, np.deg2rad(rate_deg_s) * min(k, wait_steps or k) * burn.dt_control)
        burn.aligned = burn.aligned or k >= wait_steps
        force_A = abort.force(burn, nav, accel, MASS)
        if not burn.active:
            break
        if k < wait_steps:
            force_A = np.array([0.1, 0.0, 0.0])  # attitude couples that also push the chaser during the wait
        accel.delta_v = accel.delta_v + force_A / MASS * burn.dt_control
        delivered_H += abort.dcm_HA(burn, nav) @ force_A / MASS * burn.dt_control
    assert not burn.active
    assert np.abs(delivered_H - burn.dv_cmd_H).max() < 2.0 * burn.eps_term
