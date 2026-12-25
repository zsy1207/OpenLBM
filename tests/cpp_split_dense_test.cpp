// Unit tests of the split-complex dense kernels used by the zonal-mean preconditioner.
#include <cmath>
#include <complex>
#include <cstddef>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "split_complex_dense.hpp"

using namespace openlbm::detail;

namespace {

int g_failures = 0;

void check(bool ok, const char* what, int n, double value) {
    if (ok) return;
    std::cerr << "FAIL: " << what << " n=" << n << " value=" << value << "\n";
    ++g_failures;
}

template <typename R> void test_size(int n) {
    using C = std::complex<double>;
    const std::size_t ld = static_cast<std::size_t>(split_ld(n));
    const std::size_t N = static_cast<std::size_t>(n);
    std::mt19937 gen(static_cast<unsigned>(n));
    std::normal_distribution<double> normal;

    // Rows of very different magnitude in the wrong order force row interchanges
    std::vector<C> dense(N * N);
    std::vector<R> a(split_size(n, n), R(0));
    for (std::size_t j = 0; j < N; ++j) {
        for (std::size_t i = 0; i < N; ++i) {
            const double scale = (i + j + 1 == N) ? 10.0 : 0.1;
            const R re = static_cast<R>(scale * normal(gen));
            const R im = static_cast<R>(scale * normal(gen));
            a[2 * j * ld + i] = re;
            a[(2 * j + 1) * ld + i] = im;
            dense[j * N + i] = C(re, im);
        }
    }
    std::vector<R> lu = a;
    std::vector<int> perm(N);
    check(split_lu_factor(n, lu.data(), ld, perm.data()), "factorization succeeds", n, 0.0);

    const double tol = 2e3 * n * static_cast<double>(std::numeric_limits<R>::epsilon());
    std::vector<R> b(2 * ld, R(0)), x(2 * ld), work(2 * ld);
    for (std::size_t i = 0; i < N; ++i) {
        b[i] = static_cast<R>(normal(gen));
        b[ld + i] = static_cast<R>(normal(gen));
    }
    x = b;
    split_lu_solve(n, lu.data(), ld, perm.data(), x.data(), x.data() + ld, work.data(),
                   work.data() + ld);
    double err = 0.0, ref = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        C s(-static_cast<double>(b[i]), -static_cast<double>(b[ld + i]));
        for (std::size_t j = 0; j < N; ++j)
            s += dense[j * N + i] * C(x[j], x[ld + j]);
        err += std::norm(s);
        ref += std::norm(C(b[i], b[ld + i]));
    }
    check(std::sqrt(err / ref) < tol, "solve residual", n, std::sqrt(err / ref));

    // GEMV agrees with the reference product
    std::vector<R> y(2 * ld, R(0));
    split_gemv(static_cast<int>(ld), n, a.data(), ld, x.data(), x.data() + ld, y.data(),
               y.data() + ld);
    double gemv_err = 0.0;
    for (std::size_t i = 0; i < N; ++i)
        gemv_err += std::norm(C(y[i] - b[i], y[ld + i] - b[ld + i]));
    check(std::sqrt(gemv_err / ref) < tol, "gemv", n, std::sqrt(gemv_err / ref));

    // Non-accumulating GEMV overwrites pre-poisoned output and keeps padding rows zero
    std::vector<R> y_assign(2 * ld, R(123.5));
    split_gemv_assign(static_cast<int>(ld), n, a.data(), ld, x.data(), x.data() + ld,
                      y_assign.data(), y_assign.data() + ld);
    double assign_err = 0.0, assign_pad = 0.0;
    for (std::size_t i = 0; i < ld; ++i) {
        if (i < N) {
            assign_err += std::norm(C(y_assign[i] - b[i], y_assign[ld + i] - b[ld + i]));
        } else {
            assign_pad = std::max(assign_pad, std::abs(C(y_assign[i], y_assign[ld + i])));
        }
    }
    check(std::sqrt(assign_err / ref) < tol, "gemv_assign", n, std::sqrt(assign_err / ref));
    check(assign_pad == 0.0, "gemv_assign padding", n, assign_pad);

    // Non-accumulating GEMV with sign = -1 and cols = 0
    std::fill(y_assign.begin(), y_assign.end(), R(-77.25));
    split_gemv_assign(static_cast<int>(ld), n, a.data(), ld, x.data(), x.data() + ld,
                      y_assign.data(), y_assign.data() + ld, R(-1));
    double assign_neg_err = 0.0;
    for (std::size_t i = 0; i < N; ++i)
        assign_neg_err += std::norm(C(y_assign[i] + b[i], y_assign[ld + i] + b[ld + i]));
    check(std::sqrt(assign_neg_err / ref) < tol, "gemv_assign neg", n,
          std::sqrt(assign_neg_err / ref));

    std::fill(y_assign.begin(), y_assign.end(), R(42.0));
    split_gemv_assign(static_cast<int>(ld), 0, a.data(), ld, x.data(), x.data() + ld,
                      y_assign.data(), y_assign.data() + ld);
    double zero_col_max = 0.0;
    for (R v : y_assign)
        zero_col_max = std::max(zero_col_max, std::abs(static_cast<double>(v)));
    check(zero_col_max == 0.0, "gemv_assign zero cols", n, zero_col_max);

    // A * A^{-1} = I through GEMM, and padding rows stay zero
    std::vector<R> inv(a.size()), prod(a.size(), R(0));
    split_lu_inverse(n, lu.data(), ld, perm.data(), inv.data(), work.data());
    split_gemm(static_cast<int>(ld), n, n, a.data(), ld, inv.data(), ld, prod.data(), ld);
    double worst = 0.0, padding = 0.0;
    for (std::size_t j = 0; j < N; ++j) {
        for (std::size_t i = 0; i < ld; ++i) {
            const C v(prod[2 * j * ld + i], prod[(2 * j + 1) * ld + i]);
            if (i < N) {
                worst = std::max(worst, std::abs(v - C(i == j ? 1.0 : 0.0, 0.0)));
            } else {
                padding = std::max(padding, std::abs(v));
            }
        }
    }
    check(worst < tol, "inverse", n, worst);
    check(padding == 0.0, "padding", n, padding);
}

void test_singular() {
    // A singular matrix must be reported and must not produce NaN
    const int n = 40;
    const std::size_t ld = static_cast<std::size_t>(split_ld(n));
    std::vector<float> a(split_size(n, n), 0.0f);
    for (std::size_t j = 0; j < 40; ++j)
        a[2 * j * ld + j] = (j == 17) ? 0.0f : 1.0f;
    std::vector<int> perm(40);
    check(!split_lu_factor(n, a.data(), ld, perm.data()), "singular matrix is reported", n, 0.0);
    for (float v : a)
        check(std::isfinite(v), "finite factors", n, v);
}

} // namespace

int main() {
    for (int n : {1, 2, 3, 4, 5, 7, 8, 9, 31, 32, 33, 63, 64, 65, 97, 150}) {
        test_size<float>(n);
        test_size<double>(n);
    }
    test_singular();
    if (g_failures != 0) return 1;
    std::cout << "All split-complex dense tests passed.\n";
    return 0;
}
