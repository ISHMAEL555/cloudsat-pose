"""Tests for the geometry of the 7d rendering sweep (gnc/view_sweep.py); no Blender needed."""
import numpy as np

from gnc import view_sweep as vs


def test_fibonacci_sphere_is_unit_and_even() -> None:
    """Unit vectors, the requested count, and no two closer than half the mean spacing."""
    points = vs.fibonacci_sphere(500)
    assert points.shape == (500, 3)
    assert np.allclose(np.linalg.norm(points, axis=1), 1.0)
    cosines = points @ points.T - 2.0 * np.eye(500)
    closest = np.rad2deg(np.arccos(cosines.max(axis=1)))
    mean_spacing = np.rad2deg(np.sqrt(4.0 * np.pi / 500))
    assert closest.min() > 0.5 * mean_spacing


def test_camera_attitude_is_a_rotation_looking_at_the_target() -> None:
    """[BC] is orthonormal with det +1, and the boresight points from the camera to the target."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        view = rng.normal(size=3)
        view /= np.linalg.norm(view)
        dcm = vs.camera_attitude(view, rng.uniform(0, 2 * np.pi))
        assert np.allclose(dcm.T @ dcm, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(dcm), 1.0)
        assert np.allclose(dcm[:, 2], -view)


def test_view_and_roll_inverts_camera_attitude() -> None:
    """The navigation's view_B definition and the roll come back from the attitude and a boresight target."""
    rng = np.random.default_rng(1)
    for view in np.vstack((vs.fibonacci_sphere(40), [[1.0, 0.0, 0.0], [-0.95, 0.3122, 0.0]])):
        view = view / np.linalg.norm(view)
        roll = rng.uniform(0, 2 * np.pi)
        dcm = vs.camera_attitude(view, roll)
        r_c = np.array([0.0, 0.0, 13.0])
        view_back, roll_back = vs.view_and_roll(dcm, r_c)
        assert np.allclose(view_back, view, atol=1e-12)
        assert np.isclose(np.angle(np.exp(1j * (roll_back - roll))), 0.0, atol=1e-9)


def test_task_index_matches_grid_order() -> None:
    """Each task's seed index is its position in the grid."""
    grid = vs.task_grid()
    assert len(grid) == vs.DIRECTIONS * vs.ROLLS * len(vs.RANGES_M)
    for i in (0, 1, 7, 8, 12345, len(grid) - 1):
        assert vs.task_grid_index(grid[i]) == i


def test_vbar_camera_looks_along_track() -> None:
    """On the V-bar behind the target the boresight is +y_H and +x_C is near the orbit normal."""
    dcm_ch = vs.vbar_dcm_ch(13.0, np.eye(3), np.array([0.0, 0.0, 1.0]))
    assert np.allclose(dcm_ch @ np.array([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0])
    assert np.allclose(dcm_ch @ np.array([0.0, 0.0, 1.0]), [1.0, 0.0, 0.0])
