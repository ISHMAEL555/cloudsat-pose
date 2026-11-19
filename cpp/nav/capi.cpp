// C interface to the navigation filters for the closed loop (Phase 7e, docs/gnc_7e_design.md, section 5).
// gnc/cpp_nav.py loads the shared library with ctypes. Every array is a flat row-major double array:
//   GmState: beta (4), omega (3), r (3), v (3), error (6), covariance (18 x 18)  -> NAV_GM_FLAT = 343
//   CwState: x (10), covariance (10 x 10)                                         -> NAV_CW_FLAT = 110
// Each function returns 0, or -1 if the C++ code threw (the caller then falls back to numpy).
#include <cstring>
#include <optional>

#include "filters.hpp"

using namespace nav;

namespace {

constexpr std::size_t GM_FLAT = 4 + 3 + 3 + 3 + 6 + GM * GM;
constexpr std::size_t CW_FLAT = CWN + CWN * CWN;

template <std::size_t R, std::size_t C>
Mat<R, C> load(const double* p) {
    Mat<R, C> m;
    std::memcpy(m.a.data(), p, sizeof(double) * R * C);
    return m;
}

template <std::size_t R, std::size_t C>
double* store(const Mat<R, C>& m, double* p) {
    std::memcpy(p, m.a.data(), sizeof(double) * R * C);
    return p + R * C;
}

GmState load_gm(const double* p) {
    GmState s;
    s.beta = load<4, 1>(p);
    s.omega = load<3, 1>(p + 4);
    s.r = load<3, 1>(p + 7);
    s.v = load<3, 1>(p + 10);
    s.error = load<6, 1>(p + 13);
    s.covariance = load<GM, GM>(p + 19);
    return s;
}

void store_gm(const GmState& s, double* p) {
    p = store(s.beta, p);
    p = store(s.omega, p);
    p = store(s.r, p);
    p = store(s.v, p);
    p = store(s.error, p);
    store(s.covariance, p);
}

std::optional<EulerInput> euler_input(int use_euler, const double* inertia, const double* w_start, const double* w_end) {
    if (!use_euler) return std::nullopt;
    return EulerInput{load<3, 3>(inertia), load<3, 1>(w_start), load<3, 1>(w_end)};
}

}  // namespace

extern "C" {

int nav_gm_flat_size() { return static_cast<int>(GM_FLAT); }
int nav_cw_flat_size() { return static_cast<int>(CW_FLAT); }

// mekf_gm.propagate (use_euler 0) or mekf_gm.propagate_euler (use_euler 1).
int nav_gm_propagate(const double* state, double dt, double q_omega, double q_v, double tau, double fraction, const double* rmeas,
                     const double* acc, int use_euler, const double* inertia, const double* w_start, const double* w_end, double* out) {
    try {
        const GmState s = load_gm(state);
        const auto euler = euler_input(use_euler, inertia, w_start, w_end);
        const GmState next = euler ? gm_propagate_euler(s, dt, q_omega, q_v, tau, fraction, load<6, 6>(rmeas), *euler, load<3, 1>(acc))
                                   : gm_propagate(s, dt, q_omega, q_v, tau, fraction, load<6, 6>(rmeas), load<3, 1>(acc));
        store_gm(next, out);
        return 0;
    } catch (...) {
        return -1;
    }
}

// mekf_gm.filter_step: has_meas 0 coasts. Outputs the state, the 6-vector innovation (NaN when
// coasting), the NIS and the measured / accepted flags.
int nav_gm_filter_step(const double* state, double dt, double q_omega, double q_v, double tau, double fraction, const double* rmeas,
                       int has_meas, const double* beta_meas, const double* r_meas, double gate, const double* acc, int use_euler,
                       const double* inertia, const double* w_start, const double* w_end, double* out, double* innovation, double* nis,
                       int* measured, int* accepted) {
    try {
        std::optional<std::pair<Vec4, Vec<3>>> meas;
        if (has_meas) meas = std::make_pair(load<4, 1>(beta_meas), load<3, 1>(r_meas));
        const GmStep step = gm_filter_step(load_gm(state), dt, q_omega, q_v, tau, fraction, load<6, 6>(rmeas), meas, gate, load<3, 1>(acc),
                                           euler_input(use_euler, inertia, w_start, w_end));
        store_gm(step.state, out);
        store(step.innovation, innovation);
        *nis = step.nis;
        *measured = step.measured ? 1 : 0;
        *accepted = step.accepted ? 1 : 0;
        return 0;
    } catch (...) {
        return -1;
    }
}

// cw_ekf.filter_step: has_z 0 coasts; has_b 0 means no bias column.
int nav_cw_filter_step(const double* state, double n, double dt, const double* u_h, double q_v, double tau, double fraction,
                       const double* r_h, int has_z, const double* z, double gate, int has_b, const double* bias_col, double* out,
                       double* innovation, double* nis, int* measured, int* accepted) {
    try {
        CwState s{load<CWN, 1>(state), load<CWN, CWN>(state + CWN)};
        std::optional<Vec<3>> zz, bb;
        if (has_z) zz = load<3, 1>(z);
        if (has_b) bb = load<3, 1>(bias_col);
        const CwStep step = cw_filter_step(s, n, dt, load<3, 1>(u_h), q_v, tau, fraction, load<3, 3>(r_h), zz, gate, bb);
        store(step.state.covariance, store(step.state.x, out));
        store(step.innovation, innovation);
        *nis = step.nis;
        *measured = step.measured ? 1 : 0;
        *accepted = step.accepted ? 1 : 0;
        return 0;
    } catch (...) {
        return -1;
    }
}

}  // extern "C"
