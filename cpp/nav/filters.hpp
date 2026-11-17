// C++ port of the navigation filters (Phase 7d, GNC-SW-01): filter/mekf.py, filter/mekf_gm.py
// (with the Euler-equation propagation, operational since the 7b review) and gnc/cw_ekf.py.
// Every function mirrors the Python one of the same name; the docstrings there are the reference.
#pragma once

#include <optional>

#include "linalg.hpp"

namespace nav {

using Vec4 = Vec<4>;
using Vec6 = Vec<6>;
using Mat3 = Mat<3, 3>;
using Mat6 = Mat<6, 6>;

constexpr std::size_t GM = 18;  // mekf_gm.GM_STATE_SIZE
constexpr std::size_t CWN = 10;  // cw_ekf.STATE_SIZE
constexpr double SMALL_ANGLE_RAD = 1e-8;
constexpr int Q_INTEGRATION_INTERVALS = 8;
constexpr std::array<std::size_t, 6> POSE_INDEX{0, 1, 2, 6, 7, 8};

// Attitude (pose/attitude.py, filter/mekf.py, pose/pnp_ransac.py)
Mat3 beta_to_dcm(const Vec4& beta);
Vec4 canonical_beta(const Vec4& beta);
Vec4 compose(const Vec4& ab, const Vec4& bc);
Vec4 conjugate(const Vec4& beta);
Vec4 rotation_to_beta(const Vec<3>& theta);
Vec<3> beta_to_rotation(Vec4 beta);
Vec<3> attitude_error(const Vec4& target, const Vec4& estimate);
Vec4 apply_rotation(const Vec4& beta, const Vec<3>& theta);
Mat3 rotation_matrix(const Vec<3>& theta);
Mat3 rate_integral(const Vec<3>& omega, double dt);

// MEKF with Gauss-Markov error states
struct GmState {
    Vec4 beta;
    Vec<3> omega, r, v;
    Vec6 error;
    Mat<GM, GM> covariance;
};

struct EulerInput {
    Mat3 inertia;
    Vec<3> omega_cn_start, omega_cn_end;
};

struct GmStep {
    GmState state;
    Vec6 innovation;
    double nis;
    bool measured, accepted;
};

Mat<12, 12> transition_matrix(const Vec<3>& omega, double dt);
Mat<12, 12> process_noise(const Vec<3>& omega, double dt, double q_omega, double q_v);
GmState gm_initialise(const Vec4& beta, const Vec<3>& r, const Mat6& rmeas, double fraction, double sigma_omega, double sigma_v);
GmState gm_propagate(const GmState& s, double dt, double q_omega, double q_v, double tau, double fraction, const Mat6& rmeas, const Vec<3>& acc);
GmState gm_propagate_euler(const GmState& s, double dt, double q_omega, double q_v, double tau, double fraction, const Mat6& rmeas,
                           const EulerInput& euler, const Vec<3>& acc);
GmStep gm_filter_step(const GmState& s, double dt, double q_omega, double q_v, double tau, double fraction, const Mat6& rmeas,
                      const std::optional<std::pair<Vec4, Vec<3>>>& measurement, double gate, const Vec<3>& acc,
                      const std::optional<EulerInput>& euler);

// CW EKF
struct CwState {
    Vec<CWN> x;
    Mat<CWN, CWN> covariance;
};

struct CwStep {
    CwState state;
    Vec<3> innovation;
    double nis;
    bool measured, accepted;
};

Mat<6, 6> cw_stm(double n, double dt);
Mat<6, 3> cw_input_matrix(double n, double dt);
CwState cw_initialise(const Vec<3>& rho, const Vec<3>& v, const Mat3& r_h, double fraction, double sigma_v, double sigma_bias,
                      const Vec<3>& bias_col);
CwStep cw_filter_step(const CwState& s, double n, double dt, const Vec<3>& u_h, double q_v, double tau, double fraction, const Mat3& r_h,
                      const std::optional<Vec<3>>& z, double gate, const std::optional<Vec<3>>& bias_col);

}  // namespace nav
