"""GNC-SW-04 (docs/gnc_7e_design.md, section 5): the ctypes C interface gives the numpy filters' results to
1e-9, and without the library gnc/cpp_nav.py falls back to numpy. The library is built into a temporary
directory; the tests are skipped where CMake or a C++ compiler is missing."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from filter import mekf_gm
from gnc import cpp_nav, cw_ekf
from gnc.export_nav_case import random_covariance
from pose.attitude import random_beta

TOLERANCE = 1e-9
needs_compiler = pytest.mark.skipif(shutil.which("cmake") is None or shutil.which("c++") is None, reason="needs CMake and a C++ compiler")
FIELD = Path(__file__).resolve().parent.parent / "results" / "gnc" / "view_sweep" / "field.npz"  # 5.8 MB, not in git
needs_field = pytest.mark.skipif(not FIELD.exists(), reason="needs the view field (results/gnc/view_sweep/field.npz), not in git")


@pytest.fixture(scope="module")
def library(tmp_path_factory: pytest.TempPathFactory):
    """Build the library once and make gnc.cpp_nav use it for this module."""
    path = cpp_nav.build(tmp_path_factory.mktemp("navc"))
    lib = cpp_nav.load(path)
    assert lib is not None
    saved = cpp_nav._lib, cpp_nav._loaded
    cpp_nav._lib, cpp_nav._loaded = lib, True
    yield lib
    cpp_nav._lib, cpp_nav._loaded = saved


def gm_case(seed: int):
    """A propagated MEKF state with cross terms, a frame's R, a measurement and an Euler input."""
    rng = np.random.default_rng(seed)
    r = random_covariance(rng, np.r_[np.full(3, 0.03), 0.02, 0.02, 0.3])
    s = mekf_gm.initialise(random_beta(rng), np.array([0.1, -0.2, 13.0]), r, 0.8)
    s = mekf_gm.propagate(s, 0.1, 6e-7, 1e-8, 3.0, 0.8, r)
    euler = (np.diag([544.0, 610.0, 775.0]), rng.normal(size=3) * 1e-3, rng.normal(size=3) * 1e-3)
    beta = mekf_gm.mekf.apply_rotation(s.beta, rng.normal(size=3) * 0.01)
    return s, r, euler, beta, s.r + rng.normal(size=3) * 0.02, rng.normal(size=3) * 1e-4


def close(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.allclose(a, b, rtol=TOLERANCE, atol=TOLERANCE * max(1.0, float(np.abs(b).max()))))


def same_gm(a: mekf_gm.GmState, b: mekf_gm.GmState) -> bool:
    return all(close(getattr(a, k), getattr(b, k)) for k in ("beta", "omega", "r", "v", "error", "covariance"))


@needs_compiler
@pytest.mark.parametrize("seed", range(3))
def test_mekf_propagation_matches_numpy(library, seed: int) -> None:
    s, r, euler, _, _, acc = gm_case(seed)
    assert same_gm(cpp_nav.gm_propagate(s, 0.1, 6e-7, 1e-8, 3.0, 0.8, r, acc), mekf_gm.propagate(s, 0.1, 6e-7, 1e-8, 3.0, 0.8, r, acc))
    assert same_gm(cpp_nav.gm_propagate(s, 0.1, 6e-7, 1e-8, 3.0, 0.8, r, acc, euler),
                   mekf_gm.propagate_euler(s, 0.1, 6e-7, 1e-8, 3.0, 0.8, r, *euler, acc))


@needs_compiler
@pytest.mark.parametrize("gate", [1e9, 1e-9])  # accepted, rejected
def test_mekf_step_matches_numpy(library, gate: float) -> None:
    s, r, euler, beta, rr, acc = gm_case(7)
    ours = cpp_nav.gm_filter_step(s, 0.1, 6e-7, 1e-8, 3.0, 0.8, r, beta, rr, gate, acc, euler)
    ref = mekf_gm.filter_step(s, 0.1, 6e-7, 1e-8, 3.0, 0.8, r, beta, rr, gate, acc, euler)
    assert same_gm(ours[0], ref[0]) and close(ours[1], ref[1]) and ours[3] == pytest.approx(ref[3], rel=TOLERANCE)
    assert ours[4:] == ref[4:]
    coast = cpp_nav.gm_filter_step(s, 0.1, 6e-7, 1e-8, 3.0, 0.8, r, acceleration=acc)
    assert same_gm(coast[0], mekf_gm.filter_step(s, 0.1, 6e-7, 1e-8, 3.0, 0.8, r, acceleration=acc)[0]) and coast[4:] == (False, False)


@needs_compiler
@pytest.mark.parametrize("with_z", [True, False])
def test_cw_step_matches_numpy(library, with_z: bool) -> None:
    rng = np.random.default_rng(3)
    r_h = random_covariance(rng, np.array([0.02, 0.2, 0.02]))
    b = cw_ekf.bias_column(np.eye(3), 13.0)
    state = cw_ekf.initialise(np.array([0.0, -13.0, 0.1]), np.array([1e-3, -2e-3, 0.0]), r_h, 0.4, 0.002, 0.003, b)
    z = state.rho + rng.normal(size=3) * 0.05 if with_z else None
    u = rng.normal(size=3) * 1e-3
    ours = cpp_nav.cw_filter_step(state, 1.0591e-3, 0.1, u, 3e-9, 10.0, 0.4, r_h, z, cw_ekf.GATE_99_3_DOF, b)
    ref = cw_ekf.filter_step(state, 1.0591e-3, 0.1, u, 3e-9, 10.0, 0.4, r_h, z, cw_ekf.GATE_99_3_DOF, b)
    assert close(ours.state.x, ref.state.x) and close(ours.state.covariance, ref.state.covariance)
    assert (ours.measured, ours.accepted) == (ref.measured, ref.accepted)
    if with_z:
        assert close(ours.innovation, ref.innovation) and ours.nis == pytest.approx(ref.nis, rel=TOLERANCE)


def test_without_the_library_the_numpy_filters_run(monkeypatch) -> None:
    monkeypatch.setattr(cpp_nav, "_lib", None)
    monkeypatch.setattr(cpp_nav, "_loaded", True)
    s, r, euler, beta, rr, acc = gm_case(1)
    a = cpp_nav.gm_filter_step(s, 0.1, 6e-7, 1e-8, 3.0, 0.8, r, beta, rr, 1e9, acc, euler)
    b = mekf_gm.filter_step(s, 0.1, 6e-7, 1e-8, 3.0, 0.8, r, beta, rr, 1e9, acc, euler)
    assert same_gm(a[0], b[0]) and np.array_equal(a[2], b[2])  # the numpy path returns S


@needs_field
@needs_compiler
def test_the_loop_gives_the_same_run_with_either_backend(library, tmp_path) -> None:
    """GNC-SW-04: a 7d Monte Carlo seed, 60 s, with the numpy and the C++ filters: same modes, same accepted
    frames, estimates equal to 1e-9 (a 300 s run gave 2e-13)."""
    from dataclasses import replace  # noqa: PLC0415

    import polars as pl  # noqa: PLC0415

    from gnc import config, sim  # noqa: PLC0415
    from gnc.config import merged  # noqa: PLC0415

    base = config.load_configs(config.CONFIG_DIR / "scenario_7d_mc_spin2.yaml")
    base = replace(base, scenario=merged(base.scenario, {"duration_s": 60.0}))
    logs = {}
    for backend in ("python", "cpp"):
        sim.run(replace(base, nav=merged(base.nav, {"backend": backend})), 13999, tmp_path / backend)
        logs[backend] = pl.read_parquet(tmp_path / backend / "log.parquet")
    a, b = logs["python"], logs["cpp"]
    assert a["mode"].to_list() == b["mode"].to_list() and a["nav_accepted"].to_list() == b["nav_accepted"].to_list()
    for column in ("rho_err_H_x", "rho_err_H_y", "v_err_H_y", "att_err_deg", "y"):
        x, y = a[column].to_numpy(), b[column].to_numpy()
        assert np.allclose(x, y, rtol=TOLERANCE, atol=TOLERANCE, equal_nan=True), column
