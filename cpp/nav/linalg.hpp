// Fixed-size dense matrices for the C++ navigation filters (Phase 7d, GNC-SW-01).
// Row-major, double precision, no dependencies beyond the C++17 standard library.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace nav {

template <std::size_t R, std::size_t C>
struct Mat {
    std::array<double, R * C> a{};

    double& operator()(std::size_t i, std::size_t j) { return a[i * C + j]; }
    double operator()(std::size_t i, std::size_t j) const { return a[i * C + j]; }
    double& operator[](std::size_t i) { return a[i]; }  // vectors (C == 1)
    double operator[](std::size_t i) const { return a[i]; }

    static Mat zeros() { return Mat{}; }
    static Mat identity() {
        static_assert(R == C, "identity needs a square matrix");
        Mat m{};
        for (std::size_t i = 0; i < R; ++i) m(i, i) = 1.0;
        return m;
    }
};

template <std::size_t N>
using Vec = Mat<N, 1>;

template <std::size_t R, std::size_t C>
Mat<R, C> operator+(const Mat<R, C>& x, const Mat<R, C>& y) {
    Mat<R, C> out;
    for (std::size_t i = 0; i < R * C; ++i) out.a[i] = x.a[i] + y.a[i];
    return out;
}

template <std::size_t R, std::size_t C>
Mat<R, C> operator-(const Mat<R, C>& x, const Mat<R, C>& y) {
    Mat<R, C> out;
    for (std::size_t i = 0; i < R * C; ++i) out.a[i] = x.a[i] - y.a[i];
    return out;
}

template <std::size_t R, std::size_t C>
Mat<R, C> operator*(double s, const Mat<R, C>& x) {
    Mat<R, C> out;
    for (std::size_t i = 0; i < R * C; ++i) out.a[i] = s * x.a[i];
    return out;
}

template <std::size_t R, std::size_t K, std::size_t C>
Mat<R, C> operator*(const Mat<R, K>& x, const Mat<K, C>& y) {
    Mat<R, C> out;
    for (std::size_t i = 0; i < R; ++i)
        for (std::size_t j = 0; j < C; ++j) {
            double sum = 0.0;
            for (std::size_t k = 0; k < K; ++k) sum += x(i, k) * y(k, j);
            out(i, j) = sum;
        }
    return out;
}

template <std::size_t R, std::size_t C>
Mat<C, R> transpose(const Mat<R, C>& x) {
    Mat<C, R> out;
    for (std::size_t i = 0; i < R; ++i)
        for (std::size_t j = 0; j < C; ++j) out(j, i) = x(i, j);
    return out;
}

template <std::size_t N>
Mat<N, N> symmetrised(const Mat<N, N>& x) {
    return 0.5 * (x + transpose(x));
}

template <std::size_t BR, std::size_t BC, std::size_t R, std::size_t C>
Mat<BR, BC> block(const Mat<R, C>& x, std::size_t r0, std::size_t c0) {
    Mat<BR, BC> out;
    for (std::size_t i = 0; i < BR; ++i)
        for (std::size_t j = 0; j < BC; ++j) out(i, j) = x(r0 + i, c0 + j);
    return out;
}

template <std::size_t BR, std::size_t BC, std::size_t R, std::size_t C>
void set_block(Mat<R, C>& x, std::size_t r0, std::size_t c0, const Mat<BR, BC>& b) {
    for (std::size_t i = 0; i < BR; ++i)
        for (std::size_t j = 0; j < BC; ++j) x(r0 + i, c0 + j) = b(i, j);
}

// Solve A X = B by LU with partial pivoting (as LAPACK dgesv).
template <std::size_t N, std::size_t M>
Mat<N, M> solve(Mat<N, N> lu, Mat<N, M> b) {
    for (std::size_t k = 0; k < N; ++k) {
        std::size_t pivot = k;
        for (std::size_t i = k + 1; i < N; ++i)
            if (std::fabs(lu(i, k)) > std::fabs(lu(pivot, k))) pivot = i;
        if (lu(pivot, k) == 0.0) throw std::runtime_error("singular matrix");
        if (pivot != k) {
            for (std::size_t j = 0; j < N; ++j) std::swap(lu(k, j), lu(pivot, j));
            for (std::size_t j = 0; j < M; ++j) std::swap(b(k, j), b(pivot, j));
        }
        for (std::size_t i = k + 1; i < N; ++i) {
            const double f = lu(i, k) / lu(k, k);
            lu(i, k) = f;
            for (std::size_t j = k + 1; j < N; ++j) lu(i, j) -= f * lu(k, j);
            for (std::size_t j = 0; j < M; ++j) b(i, j) -= f * b(k, j);
        }
    }
    for (std::size_t kk = N; kk-- > 0;)
        for (std::size_t j = 0; j < M; ++j) {
            double sum = b(kk, j);
            for (std::size_t i = kk + 1; i < N; ++i) sum -= lu(kk, i) * b(i, j);
            b(kk, j) = sum / lu(kk, kk);
        }
    return b;
}

// y^T A^-1 y, as numpy's y @ solve(A, y).
template <std::size_t N>
double dot_solve(const Mat<N, N>& a, const Vec<N>& y) {
    const Vec<N> x = solve(a, y);
    double sum = 0.0;
    for (std::size_t i = 0; i < N; ++i) sum += y[i] * x[i];
    return sum;
}

inline Vec<3> vec3(double x, double y, double z) {
    Vec<3> v;
    v[0] = x;
    v[1] = y;
    v[2] = z;
    return v;
}

inline double dot3(const Vec<3>& x, const Vec<3>& y) { return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; }
inline double norm3(const Vec<3>& x) { return std::sqrt(dot3(x, x)); }

inline Vec<3> cross(const Vec<3>& x, const Vec<3>& y) {
    return vec3(x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]);
}

inline Mat<3, 3> skew(const Vec<3>& v) {
    Mat<3, 3> m;
    m(0, 1) = -v[2];
    m(0, 2) = v[1];
    m(1, 0) = v[2];
    m(1, 2) = -v[0];
    m(2, 0) = -v[1];
    m(2, 1) = v[0];
    return m;
}

}  // namespace nav
