// Replay a navigation case file through the C++ filters and print every step's estimate
// (Phase 7d, GNC-SW-01). The case file is written by gnc/export_nav_case.py; the format is
// whitespace-separated numbers in blocks, documented there. Output: one line per step, %.17g.
// Timing (GNC-PERF-01, 7d note 8): each filter step is timed with steady_clock and, at the end of a
// block, "TIME <block> <steps> <mean_us> <p99_us> <max_us>" goes to stderr; stdout is unchanged.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "filters.hpp"

using namespace nav;

namespace {

template <std::size_t R, std::size_t C>
Mat<R, C> read(std::istream& in) {
    Mat<R, C> m;
    for (auto& x : m.a)
        if (!(in >> x)) throw std::runtime_error("case file ended early");
    return m;
}

double num(std::istream& in) { return read<1, 1>(in)[0]; }

using Clock = std::chrono::steady_clock;

double micros(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }

void report(const char* kind, std::vector<double> us) {
    if (us.empty()) return;
    double sum = 0.0;
    for (double x : us) sum += x;
    std::sort(us.begin(), us.end());
    const std::size_t p99 = std::min(us.size() - 1, static_cast<std::size_t>(0.99 * static_cast<double>(us.size())));
    std::fprintf(stderr, "TIME %s %zu %.3f %.3f %.3f\n", kind, us.size(), sum / static_cast<double>(us.size()), us[p99], us.back());
}

template <std::size_t R, std::size_t C>
void write(const Mat<R, C>& m) {
    for (double x : m.a) std::printf("%.17g ", x);
}

void run_mekf(std::istream& in, int steps) {
    const Vec4 beta = read<4, 1>(in);
    const Vec<3> r = read<3, 1>(in);
    const Mat6 r0 = read<6, 6>(in);
    const double fraction = num(in), sigma_omega = num(in), sigma_v = num(in);
    GmState s = gm_initialise(beta, r, r0, fraction, sigma_omega, sigma_v);
    std::vector<double> us;
    for (int k = 0; k < steps; ++k) {
        const double dt = num(in), q_omega = num(in), q_v = num(in), tau = num(in), f = num(in), gate = num(in);
        const Mat6 rmeas = read<6, 6>(in);
        const Vec<3> acc = read<3, 1>(in);
        std::optional<std::pair<Vec4, Vec<3>>> meas;
        if (num(in) != 0.0) {
            const Vec4 bm = read<4, 1>(in);
            meas = std::make_pair(bm, read<3, 1>(in));
        }
        std::optional<EulerInput> euler;
        if (num(in) != 0.0) {
            EulerInput e;
            e.inertia = read<3, 3>(in);
            e.omega_cn_start = read<3, 1>(in);
            e.omega_cn_end = read<3, 1>(in);
            euler = e;
        }
        const Clock::time_point t0 = Clock::now();
        const GmStep step = gm_filter_step(s, dt, q_omega, q_v, tau, f, rmeas, meas, gate, acc, euler);
        us.push_back(micros(t0, Clock::now()));
        s = step.state;
        write(s.beta);
        write(s.omega);
        write(s.r);
        write(s.v);
        write(s.error);
        write(s.covariance);
        std::printf("%.17g %d %d\n", step.nis, step.measured ? 1 : 0, step.accepted ? 1 : 0);
    }
    report("MEKF", us);
}

void run_cw(std::istream& in, int steps) {
    const Vec<3> rho = read<3, 1>(in), v = read<3, 1>(in);
    const Mat3 r_h0 = read<3, 3>(in);
    const double fraction = num(in), sigma_v = num(in), sigma_bias = num(in);
    const Vec<3> b0 = read<3, 1>(in);
    CwState s = cw_initialise(rho, v, r_h0, fraction, sigma_v, sigma_bias, b0);
    std::vector<double> us;
    for (int k = 0; k < steps; ++k) {
        const double n = num(in), dt = num(in);
        const Vec<3> u_h = read<3, 1>(in);
        const double q_v = num(in), tau = num(in), f = num(in), gate = num(in);
        const Mat3 r_h = read<3, 3>(in);
        std::optional<Vec<3>> z, bias;
        if (num(in) != 0.0) z = read<3, 1>(in);
        if (num(in) != 0.0) bias = read<3, 1>(in);
        const Clock::time_point t0 = Clock::now();
        const CwStep step = cw_filter_step(s, n, dt, u_h, q_v, tau, f, r_h, z, gate, bias);
        us.push_back(micros(t0, Clock::now()));
        s = step.state;
        write(s.x);
        write(s.covariance);
        std::printf("%.17g %d %d\n", step.nis, step.measured ? 1 : 0, step.accepted ? 1 : 0);
    }
    report("CW", us);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: nav_replay <case file>\n");
        return 2;
    }
    std::ifstream in(argv[1]);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 2;
    }
    std::string kind;
    int steps = 0;
    try {
        while (in >> kind >> steps) {
            std::printf("%s %d\n", kind.c_str(), steps);
            if (kind == "MEKF") run_mekf(in, steps);
            else if (kind == "CW") run_cw(in, steps);
            else throw std::runtime_error("unknown block " + kind);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
