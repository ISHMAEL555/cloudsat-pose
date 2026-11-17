// C++ port of filter/mekf.py, filter/mekf_gm.py and gnc/cw_ekf.py (Phase 7d, GNC-SW-01).
// The operation order follows the Python expressions so the results agree to rounding.
#include "filters.hpp"

#include <cmath>
#include <limits>

namespace nav {

namespace {

Vec<3> head3(const Vec4& b) { return vec3(b[1], b[2], b[3]); }

template <std::size_t N>
double norm(const Vec<N>& x) {
    double s = 0.0;
    for (std::size_t i = 0; i < N; ++i) s += x[i] * x[i];
    return std::sqrt(s);
}

Vec<3> seg3(const Vec<GM>& x, std::size_t i0) { return vec3(x[i0], x[i0 + 1], x[i0 + 2]); }

Vec<3> euler_omega_dot(const Vec<3>& omega, const Mat3& inertia) {
    return solve(inertia, -1.0 * cross(omega, inertia * omega));
}

Vec<3> euler_rate_step(const Vec<3>& w, const Mat3& inertia, double dt) {
    const Vec<3> k1 = euler_omega_dot(w, inertia);
    const Vec<3> k2 = euler_omega_dot(w + (0.5 * dt) * k1, inertia);
    const Vec<3> k3 = euler_omega_dot(w + (0.5 * dt) * k2, inertia);
    const Vec<3> k4 = euler_omega_dot(w + dt * k3, inertia);
    return w + (dt / 6.0) * (((k1 + 2.0 * k2) + 2.0 * k3) + k4);
}

Mat3 euler_jacobian(const Vec<3>& w, const Mat3& inertia) {
    return solve(inertia, skew(inertia * w) - skew(w) * inertia);
}

Mat<6, GM> gm_measurement_matrix() {
    Mat<6, GM> h;
    for (std::size_t i = 0; i < 6; ++i) {
        h(i, POSE_INDEX[i]) = 1.0;
        h(i, 12 + i) = 1.0;
    }
    return h;
}

Mat<3, CWN> cw_measurement_matrix(const std::optional<Vec<3>>& bias_col) {
    Mat<3, CWN> h;
    for (std::size_t i = 0; i < 3; ++i) {
        h(i, i) = 1.0;
        h(i, 6 + i) = 1.0;
        if (bias_col) h(i, 9) = (*bias_col)[i];
    }
    return h;
}

}  // namespace

Mat3 beta_to_dcm(const Vec4& b) {
    const double b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
    Mat3 m;
    m(0, 0) = b0 * b0 + b1 * b1 - b2 * b2 - b3 * b3;
    m(0, 1) = 2 * (b1 * b2 + b0 * b3);
    m(0, 2) = 2 * (b1 * b3 - b0 * b2);
    m(1, 0) = 2 * (b1 * b2 - b0 * b3);
    m(1, 1) = b0 * b0 - b1 * b1 + b2 * b2 - b3 * b3;
    m(1, 2) = 2 * (b2 * b3 + b0 * b1);
    m(2, 0) = 2 * (b1 * b3 + b0 * b2);
    m(2, 1) = 2 * (b2 * b3 - b0 * b1);
    m(2, 2) = b0 * b0 - b1 * b1 - b2 * b2 + b3 * b3;
    return m;
}

Vec4 canonical_beta(const Vec4& beta) { return beta[0] < 0.0 ? -1.0 * beta : beta; }

Vec4 compose(const Vec4& a, const Vec4& b) {
    Vec4 out;
    out[0] = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
    out[1] = a[1] * b[0] + a[0] * b[1] + a[3] * b[2] - a[2] * b[3];
    out[2] = a[2] * b[0] - a[3] * b[1] + a[0] * b[2] + a[1] * b[3];
    out[3] = a[3] * b[0] + a[2] * b[1] - a[1] * b[2] + a[0] * b[3];
    return out;
}

Vec4 conjugate(const Vec4& beta) {
    Vec4 out = beta;
    out[1] = -beta[1];
    out[2] = -beta[2];
    out[3] = -beta[3];
    return out;
}

Vec4 rotation_to_beta(const Vec<3>& theta) {
    const double angle = norm(theta);
    Vec4 out;
    if (angle < SMALL_ANGLE_RAD) {
        const double scale = std::sqrt(1.0 + 0.25 * std::pow(angle, 2.0));
        out[0] = 1.0 / scale;
        for (int i = 0; i < 3; ++i) out[i + 1] = (0.5 * theta[i]) / scale;
        return out;
    }
    out[0] = std::cos(0.5 * angle);
    const double s = std::sin(0.5 * angle) / angle;
    for (int i = 0; i < 3; ++i) out[i + 1] = s * theta[i];
    return out;
}

Vec<3> beta_to_rotation(Vec4 beta) {
    beta = canonical_beta(beta);
    const Vec<3> v = head3(beta);
    const double size = norm(v);
    if (size < SMALL_ANGLE_RAD) return 2.0 * v;
    return (2.0 * std::atan2(size, beta[0]) / size) * v;
}

Vec<3> attitude_error(const Vec4& target, const Vec4& estimate) { return beta_to_rotation(compose(target, conjugate(estimate))); }

Vec4 apply_rotation(const Vec4& beta, const Vec<3>& theta) {
    const Vec4 next = compose(rotation_to_beta(theta), beta);
    const double n = norm(next);
    Vec4 out;
    for (int i = 0; i < 4; ++i) out[i] = next[i] / n;
    return out;
}

Mat3 rotation_matrix(const Vec<3>& theta) {
    const double angle = norm(theta);
    const Mat3 tilde = skew(theta);
    if (angle < 1e-8) return (Mat3::identity() + tilde) + (0.5 * tilde) * tilde;
    return (Mat3::identity() + (std::sin(angle) / angle) * tilde) + (((1.0 - std::cos(angle)) / std::pow(angle, 2.0)) * tilde) * tilde;
}

Mat3 rate_integral(const Vec<3>& omega, double dt) {
    const double rate = norm(omega);
    const Mat3 tilde = skew(omega);
    if (rate * dt < 1e-4)
        return (dt * Mat3::identity() - (std::pow(dt, 2.0) / 2.0) * tilde) + ((std::pow(dt, 3.0) / 6.0) * tilde) * tilde;
    const double angle = rate * dt;
    return (dt * Mat3::identity() - ((1.0 - std::cos(angle)) / std::pow(rate, 2.0)) * tilde) +
           (((dt - std::sin(angle) / rate) / std::pow(rate, 2.0)) * tilde) * tilde;
}

Mat<12, 12> transition_matrix(const Vec<3>& omega, double dt) {
    Mat<12, 12> m = Mat<12, 12>::identity();
    set_block(m, 0, 0, rotation_matrix(-dt * omega));
    set_block(m, 0, 3, rate_integral(omega, dt));
    set_block(m, 6, 9, dt * Mat3::identity());
    return m;
}

Mat<12, 12> process_noise(const Vec<3>& omega, double dt, double q_omega, double q_v) {
    constexpr int n = Q_INTEGRATION_INTERVALS;
    const double step = dt / n;
    double weights[n + 1];
    Mat3 sum_ggt, sum_g;
    for (int i = 0; i <= n; ++i) {
        const double base = (i == 0 || i == n) ? 1.0 : (i % 2 == 1 ? 4.0 : 2.0);
        weights[i] = base * (dt / n / 3.0);
        const double node = (i == n) ? dt : i * step;
        const Mat3 g = rate_integral(omega, node);
        sum_ggt = sum_ggt + (weights[i] * g) * transpose(g);
        sum_g = sum_g + weights[i] * g;
    }
    Mat<12, 12> q;
    set_block(q, 0, 0, q_omega * sum_ggt);
    const Mat3 cross_block = q_omega * sum_g;
    set_block(q, 0, 3, cross_block);
    set_block(q, 3, 0, transpose(cross_block));
    set_block(q, 3, 3, (q_omega * dt) * Mat3::identity());
    set_block(q, 6, 6, (q_v * std::pow(dt, 3.0) / 3.0) * Mat3::identity());
    set_block(q, 6, 9, (q_v * std::pow(dt, 2.0) / 2.0) * Mat3::identity());
    set_block(q, 9, 6, (q_v * std::pow(dt, 2.0) / 2.0) * Mat3::identity());
    set_block(q, 9, 9, (q_v * dt) * Mat3::identity());
    return q;
}

GmState gm_initialise(const Vec4& beta, const Vec<3>& r, const Mat6& rmeas, double fraction, double sigma_omega, double sigma_v) {
    GmState s{};
    s.beta = beta;
    s.r = r;
    for (std::size_t i = 0; i < 6; ++i)
        for (std::size_t j = 0; j < 6; ++j) s.covariance(POSE_INDEX[i], POSE_INDEX[j]) = rmeas(i, j);
    set_block(s.covariance, 3, 3, std::pow(sigma_omega, 2.0) * Mat3::identity());
    set_block(s.covariance, 9, 9, std::pow(sigma_v, 2.0) * Mat3::identity());
    const Mat6 correlated = fraction * rmeas;
    set_block(s.covariance, 12, 12, correlated);
    for (std::size_t i = 0; i < 6; ++i)
        for (std::size_t j = 0; j < 6; ++j) {
            s.covariance(POSE_INDEX[i], 12 + j) = -correlated(i, j);
            s.covariance(12 + i, POSE_INDEX[j]) = -correlated(i, j);
        }
    return s;
}

static Mat<GM, GM> gm_transition(const Vec<3>& omega, double dt, double decay) {
    Mat<GM, GM> t = Mat<GM, GM>::identity();
    set_block(t, 0, 0, transition_matrix(omega, dt));
    set_block(t, 12, 12, decay * Mat6::identity());
    return t;
}

static Mat<GM, GM> gm_noise(const Vec<3>& omega, double dt, double q_omega, double q_v, double decay, double fraction, const Mat6& rmeas) {
    Mat<GM, GM> q;
    set_block(q, 0, 0, process_noise(omega, dt, q_omega, q_v));
    set_block(q, 12, 12, ((1.0 - std::pow(decay, 2.0)) * fraction) * rmeas);
    return q;
}

GmState gm_propagate(const GmState& s, double dt, double q_omega, double q_v, double tau, double fraction, const Mat6& rmeas, const Vec<3>& acc) {
    const double decay = std::exp(-dt / tau);
    const Mat<GM, GM> t = gm_transition(s.omega, dt, decay);
    const Mat<GM, GM> cov = (t * s.covariance) * transpose(t) + gm_noise(s.omega, dt, q_omega, q_v, decay, fraction, rmeas);
    GmState out;
    out.beta = apply_rotation(s.beta, dt * s.omega);
    out.omega = s.omega;
    out.r = (s.r + dt * s.v) + std::pow(dt, 2.0) * (0.5 * acc);
    out.v = s.v + dt * acc;
    out.error = decay * s.error;
    out.covariance = symmetrised(cov);
    return out;
}

GmState gm_propagate_euler(const GmState& s, double dt, double q_omega, double q_v, double tau, double fraction, const Mat6& rmeas,
                           const EulerInput& e, const Vec<3>& acc) {
    const GmState base = gm_propagate(s, dt, q_omega, q_v, tau, fraction, rmeas, acc);
    const Vec<3> omega_bn = s.omega + beta_to_dcm(s.beta) * e.omega_cn_start;
    const Vec<3> omega_bn_end = euler_rate_step(omega_bn, e.inertia, dt);
    const Vec4 guess = apply_rotation(s.beta, dt * s.omega);
    Vec<3> omega_bc_end = omega_bn_end - beta_to_dcm(guess) * e.omega_cn_end;
    const Vec4 beta_end = apply_rotation(s.beta, dt * (0.5 * (s.omega + omega_bc_end)));
    omega_bc_end = omega_bn_end - beta_to_dcm(beta_end) * e.omega_cn_end;
    const double decay = std::exp(-dt / tau);
    Mat<GM, GM> t = gm_transition(s.omega, dt, decay);
    const Mat3 jdt = dt * euler_jacobian(omega_bn, e.inertia);
    set_block(t, 3, 3, (Mat3::identity() + jdt) + 0.5 * (jdt * jdt));
    const Mat<GM, GM> cov = (t * s.covariance) * transpose(t) + gm_noise(s.omega, dt, q_omega, q_v, decay, fraction, rmeas);
    GmState out = base;
    out.beta = beta_end;
    out.omega = omega_bc_end;
    out.covariance = symmetrised(cov);
    return out;
}

GmStep gm_filter_step(const GmState& s, double dt, double q_omega, double q_v, double tau, double fraction, const Mat6& rmeas,
                      const std::optional<std::pair<Vec4, Vec<3>>>& measurement, double gate, const Vec<3>& acc,
                      const std::optional<EulerInput>& euler) {
    const GmState predicted = euler ? gm_propagate_euler(s, dt, q_omega, q_v, tau, fraction, rmeas, *euler, acc)
                                    : gm_propagate(s, dt, q_omega, q_v, tau, fraction, rmeas, acc);
    GmStep out{predicted, Vec6{}, std::numeric_limits<double>::quiet_NaN(), false, false};
    if (!measurement) return out;
    const Vec<3> da = attitude_error(measurement->first, predicted.beta);
    Vec6 y;
    for (std::size_t i = 0; i < 3; ++i) {
        y[i] = da[i] - predicted.error[i];
        y[3 + i] = (measurement->second[i] - predicted.r[i]) - predicted.error[3 + i];
    }
    const Mat<6, GM> h = gm_measurement_matrix();
    const Mat6 white = (1.0 - fraction) * rmeas;
    const Mat6 innov_cov = (h * predicted.covariance) * transpose(h) + white;
    const double nis = dot_solve(innov_cov, y);
    out.innovation = y;
    out.nis = nis;
    out.measured = true;
    if (nis > gate) return out;
    const Mat<GM, 6> gain = transpose(solve(innov_cov, h * predicted.covariance));
    const Vec<GM> c = gain * y;
    const Mat<GM, GM> factor = Mat<GM, GM>::identity() - gain * h;
    const Mat<GM, GM> cov = (factor * predicted.covariance) * transpose(factor) + (gain * white) * transpose(gain);
    GmState u;
    u.beta = apply_rotation(predicted.beta, seg3(c, 0));
    u.omega = predicted.omega + seg3(c, 3);
    u.r = predicted.r + seg3(c, 6);
    u.v = predicted.v + seg3(c, 9);
    for (std::size_t i = 0; i < 6; ++i) u.error[i] = predicted.error[i] + c[12 + i];
    u.covariance = symmetrised(cov);
    out.state = u;
    out.accepted = true;
    return out;
}

Mat<6, 6> cw_stm(double n, double dt) {
    const double s = std::sin(n * dt), c = std::cos(n * dt);
    Mat<6, 6> m;
    const double rows[6][6] = {
        {4.0 - 3.0 * c, 0.0, 0.0, s / n, 2.0 * (1.0 - c) / n, 0.0},
        {6.0 * (s - n * dt), 1.0, 0.0, 2.0 * (c - 1.0) / n, (4.0 * s - 3.0 * n * dt) / n, 0.0},
        {0.0, 0.0, c, 0.0, 0.0, s / n},
        {3.0 * n * s, 0.0, 0.0, c, 2.0 * s, 0.0},
        {6.0 * n * (c - 1.0), 0.0, 0.0, -2.0 * s, 4.0 * c - 3.0, 0.0},
        {0.0, 0.0, -n * s, 0.0, 0.0, c}};
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) m(i, j) = rows[i][j];
    return m;
}

Mat<6, 3> cw_input_matrix(double n, double dt) {
    const double theta = n * dt, s = std::sin(theta), c = std::cos(theta), n2 = n * n;
    Mat<6, 3> m;
    const double rows[6][3] = {
        {(1.0 - c) / n2, 2.0 * (theta - s) / n2, 0.0},
        {2.0 * (s - theta) / n2, (4.0 * (1.0 - c) - 1.5 * std::pow(theta, 2.0)) / n2, 0.0},
        {0.0, 0.0, (1.0 - c) / n2},
        {s / n, 2.0 * (1.0 - c) / n, 0.0},
        {-2.0 * (1.0 - c) / n, (4.0 * s - 3.0 * theta) / n, 0.0},
        {0.0, 0.0, s / n}};
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 3; ++j) m(i, j) = rows[i][j];
    return m;
}

CwState cw_initialise(const Vec<3>& rho, const Vec<3>& v, const Mat3& r_h, double fraction, double sigma_v, double sigma_bias,
                      const Vec<3>& b) {
    CwState s{};
    const double sb2 = std::pow(sigma_bias, 2.0);
    set_block(s.covariance, 0, 0, r_h + sb2 * (b * transpose(b)));
    set_block(s.covariance, 3, 3, std::pow(sigma_v, 2.0) * Mat3::identity());
    set_block(s.covariance, 6, 6, fraction * r_h);
    set_block(s.covariance, 0, 6, (-fraction) * r_h);
    set_block(s.covariance, 6, 0, (-fraction) * r_h);
    s.covariance(9, 9) = sb2;
    for (std::size_t i = 0; i < 3; ++i) {
        s.covariance(i, 9) = -sb2 * b[i];
        s.covariance(9, i) = -sb2 * b[i];
        s.x[i] = rho[i];
        s.x[3 + i] = v[i];
    }
    return s;
}

CwStep cw_filter_step(const CwState& s, double n, double dt, const Vec<3>& u_h, double q_v, double tau, double fraction, const Mat3& r_h,
                      const std::optional<Vec<3>>& z, double gate, const std::optional<Vec<3>>& bias_col) {
    Mat<CWN, CWN> f = Mat<CWN, CWN>::identity();
    set_block(f, 0, 0, cw_stm(n, dt));
    set_block(f, 6, 6, std::exp(-dt / tau) * Mat3::identity());
    Vec<CWN> x = f * s.x;
    const Vec<6> du = cw_input_matrix(n, dt) * u_h;
    for (std::size_t i = 0; i < 6; ++i) x[i] += du[i];
    Mat<CWN, CWN> q;
    set_block(q, 0, 0, (q_v * std::pow(dt, 3.0) / 3.0) * Mat3::identity());
    set_block(q, 0, 3, (q_v * std::pow(dt, 2.0) / 2.0) * Mat3::identity());
    set_block(q, 3, 0, (q_v * std::pow(dt, 2.0) / 2.0) * Mat3::identity());
    set_block(q, 3, 3, (q_v * dt) * Mat3::identity());
    set_block(q, 6, 6, ((1.0 - std::exp(-2.0 * dt / tau)) * fraction) * r_h);
    CwState predicted{x, symmetrised((f * s.covariance) * transpose(f) + q)};
    CwStep out{predicted, Vec<3>{}, std::numeric_limits<double>::quiet_NaN(), false, false};
    if (!z) return out;
    const Mat<3, CWN> h = cw_measurement_matrix(bias_col);
    const Vec<3> y = *z - h * predicted.x;
    const Mat3 white = (1.0 - fraction) * r_h;
    const Mat3 innov_cov = (h * predicted.covariance) * transpose(h) + white;
    const double nis = dot_solve(innov_cov, y);
    out.innovation = y;
    out.nis = nis;
    out.measured = true;
    if (nis > gate) return out;
    Mat<CWN, 3> gain = transpose(solve(innov_cov, h * predicted.covariance));
    for (std::size_t j = 0; j < 3; ++j) gain(9, j) = 0.0;
    const Mat<CWN, CWN> factor = Mat<CWN, CWN>::identity() - gain * h;
    out.state.covariance = symmetrised((factor * predicted.covariance) * transpose(factor) + (gain * white) * transpose(gain));
    out.state.x = predicted.x + gain * y;
    out.accepted = true;
    return out;
}

}  // namespace nav
