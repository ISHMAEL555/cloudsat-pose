"""The C++ navigation filters in the closed loop (docs/gnc_7e_design.md, section 5; GNC-SW-04).

The shared library is built from cpp/nav (`build()` or `cmake -S cpp/nav -B cpp/nav/build && cmake
--build cpp/nav/build`) and loaded with ctypes. Each function here has the signature of the numpy
function it replaces and falls back to it when the library is not built or the C++ code fails, so a
fresh checkout and CI run unchanged. Only the filter maths moves; the gates' use, the flag and the
restarts stay in Python.

The C++ steps do not return S, the innovation covariance: `gm_filter_step` and `cw_filter_step`
return NaN there. No caller in the loop reads it (the 7d loop computes its own S for the gate it applies).
"""

import ctypes
import subprocess
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from filter import mekf_gm
from filter.mekf_gm import GmState
from gnc import cw_ekf

FloatArray = NDArray[np.float64]
ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "cpp" / "nav"
LIBRARY = SOURCE / "build" / "libnav_c.so"
GM_FLAT = 343
CW_FLAT = 110

_lib: ctypes.CDLL | None = None
_loaded = False
_P = ctypes.POINTER(ctypes.c_double)
_I = ctypes.POINTER(ctypes.c_int)


def build(build_dir: Path = SOURCE / "build") -> Path:
    """Configure and build the library with CMake (Release); return its path."""
    subprocess.run(["cmake", "-S", str(SOURCE), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"], check=True, capture_output=True)
    subprocess.run(["cmake", "--build", str(build_dir), "--target", "nav_c"], check=True, capture_output=True)
    return build_dir / LIBRARY.name


def declare(lib: ctypes.CDLL) -> None:
    """Declare the C signatures (cpp/nav/capi.cpp), so ctypes converts floats to double and checks arguments."""
    d, p, i, ip = ctypes.c_double, _P, ctypes.c_int, _I
    lib.nav_gm_propagate.argtypes = [p, d, d, d, d, d, p, p, i, p, p, p, p]
    lib.nav_gm_filter_step.argtypes = [p, d, d, d, d, d, p, i, p, p, d, p, i, p, p, p, p, p, ctypes.POINTER(d), ip, ip]
    lib.nav_cw_filter_step.argtypes = [p, d, d, p, d, d, d, p, i, p, d, i, p, p, p, ctypes.POINTER(d), ip, ip]
    for fn in (lib.nav_gm_propagate, lib.nav_gm_filter_step, lib.nav_cw_filter_step):
        fn.restype = i


def load(path: Path = LIBRARY) -> ctypes.CDLL | None:
    """Load the library once; return None if it is not built or its layout does not match."""
    global _lib, _loaded
    if _loaded and path == LIBRARY:
        return _lib
    lib = None
    if path.exists():
        lib = ctypes.CDLL(str(path))
        if lib.nav_gm_flat_size() != GM_FLAT or lib.nav_cw_flat_size() != CW_FLAT:
            lib = None
        else:
            declare(lib)
    if path == LIBRARY:
        _lib, _loaded = lib, True
    return lib


def available() -> bool:
    """Return whether the default library is built and matches."""
    return load() is not None


def _ptr(a: FloatArray) -> "ctypes._Pointer[ctypes.c_double]":
    return a.ctypes.data_as(_P)


def _arr(x: FloatArray | None, size: int) -> FloatArray:
    return np.ascontiguousarray(np.zeros(size) if x is None else np.asarray(x, dtype=float).ravel())


def gm_flat(state: GmState) -> FloatArray:
    """Return the state as the library's flat array."""
    return np.ascontiguousarray(np.concatenate((state.beta, state.omega, state.r, state.v, state.error, state.covariance.ravel())))


def gm_unflat(flat: FloatArray) -> GmState:
    """Return the state from the library's flat array."""
    return GmState(flat[0:4].copy(), flat[4:7].copy(), flat[7:10].copy(), flat[10:13].copy(), flat[13:19].copy(),
                   flat[19:].reshape(mekf_gm.GM_STATE_SIZE, mekf_gm.GM_STATE_SIZE).copy())


def _euler(euler: tuple[FloatArray, FloatArray, FloatArray] | None) -> tuple[int, FloatArray, FloatArray, FloatArray]:
    if euler is None:
        return 0, np.zeros(9), np.zeros(3), np.zeros(3)
    return 1, _arr(euler[0], 9), _arr(euler[1], 3), _arr(euler[2], 3)


def gm_propagate(state: GmState, dt: float, q_omega: float, q_v: float, tau: float, fraction: float, r_now: FloatArray,
                 acceleration: FloatArray | None = None, euler: tuple[FloatArray, FloatArray, FloatArray] | None = None) -> GmState:
    """mekf_gm.propagate (euler None) or mekf_gm.propagate_euler, in C++ when the library is built."""
    lib = load()
    if lib is not None:
        use, inertia, w0, w1 = _euler(euler)
        out = np.empty(GM_FLAT)
        if lib.nav_gm_propagate(_ptr(gm_flat(state)), dt, q_omega, q_v, tau, fraction, _ptr(_arr(r_now, 36)), _ptr(_arr(acceleration, 3)),
                                use, _ptr(inertia), _ptr(w0), _ptr(w1), _ptr(out)) == 0:
            return gm_unflat(out)
    if euler is None:
        return mekf_gm.propagate(state, dt, q_omega, q_v, tau, fraction, r_now, acceleration)
    return mekf_gm.propagate_euler(state, dt, q_omega, q_v, tau, fraction, r_now, *euler, acceleration)


def gm_filter_step(state: GmState, dt: float, q_omega: float, q_v: float, tau: float, fraction: float, r_now: FloatArray,
                   beta_measured: FloatArray | None = None, r_measured: FloatArray | None = None, gate: float = mekf_gm.mekf.GATE_99_6_DOF,
                   acceleration: FloatArray | None = None, euler: tuple[FloatArray, FloatArray, FloatArray] | None = None,
                   ) -> tuple[GmState, FloatArray, FloatArray, float, bool, bool]:
    """mekf_gm.filter_step, in C++ when the library is built (S is returned as NaN, see the module docstring)."""
    lib = load()
    if lib is not None:
        use, inertia, w0, w1 = _euler(euler)
        out, y = np.empty(GM_FLAT), np.empty(6)
        nis, measured, accepted = ctypes.c_double(), ctypes.c_int(), ctypes.c_int()
        has = beta_measured is not None
        if lib.nav_gm_filter_step(_ptr(gm_flat(state)), dt, q_omega, q_v, tau, fraction, _ptr(_arr(r_now, 36)), int(has),
                                  _ptr(_arr(beta_measured, 4)), _ptr(_arr(r_measured, 3)), gate, _ptr(_arr(acceleration, 3)),
                                  use, _ptr(inertia), _ptr(w0), _ptr(w1), _ptr(out), _ptr(y), ctypes.byref(nis),
                                  ctypes.byref(measured), ctypes.byref(accepted)) == 0:
            return gm_unflat(out), y, np.full((6, 6), np.nan), float(nis.value), bool(measured.value), bool(accepted.value)
    return mekf_gm.filter_step(state, dt, q_omega, q_v, tau, fraction, r_now, beta_measured, r_measured, gate, acceleration, euler)


def cw_filter_step(state: cw_ekf.CwState, n: float, dt: float, u_h: FloatArray, q_v: float, tau: float, fraction: float, r_h: FloatArray,
                   z: FloatArray | None = None, gate: float = cw_ekf.GATE_99_3_DOF, bias_col: FloatArray | None = None) -> cw_ekf.StepResult:
    """cw_ekf.filter_step, in C++ when the library is built (S is returned as NaN, as for the MEKF)."""
    lib = load()
    if lib is not None:
        flat = np.ascontiguousarray(np.concatenate((state.x, state.covariance.ravel())))
        out, y = np.empty(CW_FLAT), np.empty(3)
        nis, measured, accepted = ctypes.c_double(), ctypes.c_int(), ctypes.c_int()
        if lib.nav_cw_filter_step(_ptr(flat), n, dt, _ptr(_arr(u_h, 3)), q_v, tau, fraction, _ptr(_arr(r_h, 9)), int(z is not None),
                                  _ptr(_arr(z, 3)), gate, int(bias_col is not None), _ptr(_arr(bias_col, 3)), _ptr(out), _ptr(y),
                                  ctypes.byref(nis), ctypes.byref(measured), ctypes.byref(accepted)) == 0:
            new = cw_ekf.CwState(out[:cw_ekf.STATE_SIZE].copy(), out[cw_ekf.STATE_SIZE:].reshape(cw_ekf.STATE_SIZE, cw_ekf.STATE_SIZE).copy())
            return cw_ekf.StepResult(new, y, np.full((3, 3), np.nan), float(nis.value), bool(measured.value), bool(accepted.value))
    return cw_ekf.filter_step(state, n, dt, u_h, q_v, tau, fraction, r_h, z, gate, bias_col)
