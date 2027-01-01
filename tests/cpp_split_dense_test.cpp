// Unit tests of the split-complex dense kernels used by the zonal-mean preconditioner.
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <type_traits>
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
    if constexpr (std::is_same_v<R, float>) {
        // Packing is a permutation. Verify the solution, including untouched
        // padding, against the column-major factors with a different RHS copy.
        std::vector<float> packed = lu;
        std::vector<float> solved = b;
        std::vector<double> scratch(packed.size() / 2);
        pack_schur(n, packed.data(), ld, scratch.data());
        std::fill(work.begin(), work.end(), R(71));
        split_lu_solve<true>(n, packed.data(), ld, perm.data(), solved.data(), solved.data() + ld,
                             work.data(), work.data() + ld);
        check(std::memcmp(solved.data(), x.data(), x.size() * sizeof(R)) == 0,
              "packed solve parity", n, 0.);
    }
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

// Exercise both wrap directions of the meridional parity pattern. Include
// negative lower zeros, a padded final panel and signed-zero right hand sides.
void test_paired_schur(int n, int span) {
    const auto ld = static_cast<std::size_t>(split_ld(n));
    const auto N = static_cast<std::size_t>(n);
    const auto period = static_cast<std::size_t>(span);
    std::vector<float> lu(split_size(n, n)), rhs(2 * ld), work(2 * ld);
    std::vector<double> scratch(lu.size() / 2);
    std::vector<int> perm(N);
    std::mt19937 gen(static_cast<unsigned>(n));
    std::uniform_real_distribution<float> random(-0.01F, 0.01F);
    for (std::size_t j = 0; j < N; ++j) {
        perm[j] = static_cast<int>(N - 1 - j);
        rhs[j] = random(gen);
        rhs[ld + j] = (j % 2 == 0) ? -0.0F : random(gen);
        for (std::size_t i = 0; i < N; ++i) {
            const bool active = (((i % period) ^ (j % period)) & 1U) == 0;
            float& re = lu[2 * j * ld + i];
            float& im = lu[(2 * j + 1) * ld + i];
            if (active) {
                re = i == j ? 1.0F : random(gen);
                im = random(gen);
            } else if (i > j) {
                re = (i & 2U) ? -0.0F : 0.0F;
                im = (j & 2U) ? -0.0F : 0.0F;
            }
        }
    }
    auto packed = lu;
    const bool paired = pack_schur(n, packed.data(), ld, scratch.data(), span);
    check(paired, "lossless column pairing", n, span);
    for (bool zeros : {false, true}) {
        if (zeros) {
            std::fill_n(rhs.data(), ld, -0.0F);
            std::fill_n(rhs.data() + ld, ld, 0.0F);
        }
        auto plain = rhs;
        split_lu_solve(n, lu.data(), ld, perm.data(), plain.data(), plain.data() + ld, work.data(),
                       work.data() + ld);
        auto solved = rhs;
        split_lu_solve<true>(n, packed.data(), ld, perm.data(), solved.data(), solved.data() + ld,
                             work.data(), work.data() + ld, paired ? span : 0);
        check(std::memcmp(solved.data(), plain.data(), solved.size() * sizeof(float)) == 0,
              "paired solve parity", n, span);
    }

    if (n != 256) return;
    const auto reject = [&](std::size_t i, std::size_t j, float value) {
        auto changed = lu;
        changed[2 * j * ld + i] = value;
        auto expected = changed;
        pack_schur(n, expected.data(), ld, scratch.data());
        check(!pack_schur(n, changed.data(), ld, scratch.data(), span),
              "reject non-reversible pair", n, value);
        check(std::memcmp(expected.data(), changed.data(), expected.size() * sizeof(float)) == 0,
              "restore ordinary factors", n, value);
    };
    reject(193, 0, std::numeric_limits<float>::denorm_min());
    reject(192, 0, 2.0F);
    reject(33, 224, -0.0F);
}

// Maxima in adjacent SIMD groups occur in reverse lane order.
// Preserve the first maximum, also when a scalar tail ties a vector.
void test_pivot_ties() {
    constexpr int n = 73;
    const auto ld = static_cast<std::size_t>(split_ld(n));
    std::vector<float> a(split_size(n, n));
    std::vector<int> perm(n);
    for (int tied : {8, 15, 72}) {
        std::fill(a.begin(), a.end(), 0.0F);
        for (std::size_t i = 0; i < n; ++i)
            a[2 * i * ld + i] = 1.0F;
        a[7] = -4.0F;
        a[ld + static_cast<std::size_t>(tied)] = 4.0F;
        check(split_lu_factor(n, a.data(), ld, perm.data()), "tied pivot factorization", n, tied);
        check(perm[0] == 7, "first equal pivot", n, tied);
    }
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

template <typename R> void test_gemm_case(int rows, int cols, int inner, R sign, int row_off) {
    using C = std::complex<double>;
    const int total_rows = rows + row_off;
    const std::size_t lda = static_cast<std::size_t>(split_ld(std::max(1, total_rows)) + kSplitPad);
    const std::size_t ldb = static_cast<std::size_t>(split_ld(std::max(1, inner)) + kSplitPad);
    const std::size_t ldc = static_cast<std::size_t>(split_ld(std::max(1, total_rows)) + kSplitPad);
    const std::size_t c_cols = static_cast<std::size_t>(std::max(1, cols));
    const std::size_t a_cols = static_cast<std::size_t>(std::max(1, inner));

    std::mt19937 gen(static_cast<unsigned>(rows * 1009 + cols * 97 + inner * 13 +
                                           (sign < R(0) ? 7 : 3) + row_off * 31));
    std::normal_distribution<double> normal;

    std::vector<R> a(2 * lda * a_cols, R(0));
    std::vector<R> b(2 * ldb * c_cols, R(0));
    std::vector<R> c(2 * ldc * c_cols, R(0));
    std::vector<C> ref(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols),
                       C(0.0, 0.0));

    for (int k = 0; k < inner; ++k) {
        for (int i = 0; i < rows; ++i) {
            const std::size_t ri = static_cast<std::size_t>(row_off + i);
            a[2 * static_cast<std::size_t>(k) * lda + ri] = static_cast<R>(normal(gen));
            a[(2 * static_cast<std::size_t>(k) + 1) * lda + ri] = static_cast<R>(normal(gen));
        }
    }
    for (int j = 0; j < cols; ++j) {
        for (int k = 0; k < inner; ++k) {
            b[2 * static_cast<std::size_t>(j) * ldb + static_cast<std::size_t>(k)] =
                static_cast<R>(normal(gen));
            b[(2 * static_cast<std::size_t>(j) + 1) * ldb + static_cast<std::size_t>(k)] =
                static_cast<R>(normal(gen));
        }
    }
    // Seed active rows of C with non-zero initial values and guard rows outside [row_off,
    // row_off + rows) with a sentinel (and zero padding rows) to prove no out-of-bounds writes.
    const R sentinel = R(37.25);
    for (int j = 0; j < cols; ++j) {
        for (std::size_t i = 0; i < ldc; ++i) {
            const int ii = static_cast<int>(i);
            if (ii >= row_off && ii < row_off + rows) {
                const R re = static_cast<R>(normal(gen));
                const R im = static_cast<R>(normal(gen));
                c[2 * static_cast<std::size_t>(j) * ldc + i] = re;
                c[(2 * static_cast<std::size_t>(j) + 1) * ldc + i] = im;
                ref[static_cast<std::size_t>(j) * static_cast<std::size_t>(rows) +
                    static_cast<std::size_t>(ii - row_off)] = C(re, im);
            } else if (ii >= row_off + rows && ii < split_ld(std::max(1, total_rows))) {
                c[2 * static_cast<std::size_t>(j) * ldc + i] = R(0);
                c[(2 * static_cast<std::size_t>(j) + 1) * ldc + i] = R(0);
            } else {
                c[2 * static_cast<std::size_t>(j) * ldc + i] = sentinel;
                c[(2 * static_cast<std::size_t>(j) + 1) * ldc + i] = -sentinel;
            }
        }
    }

    split_gemm(rows, cols, inner, a.data() + row_off, lda, b.data(), ldb, c.data() + row_off, ldc,
               sign);

    double err2 = 0.0;
    double ref2 = 0.0;
    double pad_max = 0.0;
    double sentinel_err = 0.0;
    for (int j = 0; j < cols; ++j) {
        for (int i = 0; i < rows; ++i) {
            C expected = ref[static_cast<std::size_t>(j) * static_cast<std::size_t>(rows) +
                             static_cast<std::size_t>(i)];
            const std::size_t ri = static_cast<std::size_t>(row_off + i);
            for (int k = 0; k < inner; ++k) {
                const C av(a[2 * static_cast<std::size_t>(k) * lda + ri],
                           a[(2 * static_cast<std::size_t>(k) + 1) * lda + ri]);
                const C bv(
                    b[2 * static_cast<std::size_t>(j) * ldb + static_cast<std::size_t>(k)],
                    b[(2 * static_cast<std::size_t>(j) + 1) * ldb + static_cast<std::size_t>(k)]);
                expected += static_cast<double>(sign) * av * bv;
            }
            const C got(c[2 * static_cast<std::size_t>(j) * ldc + ri],
                        c[(2 * static_cast<std::size_t>(j) + 1) * ldc + ri]);
            err2 += std::norm(got - expected);
            ref2 += std::norm(expected);
        }
        for (std::size_t i = 0; i < ldc; ++i) {
            const int ii = static_cast<int>(i);
            const R gr = c[2 * static_cast<std::size_t>(j) * ldc + i];
            const R gi = c[(2 * static_cast<std::size_t>(j) + 1) * ldc + i];
            if (ii >= row_off + rows && ii < split_ld(std::max(1, total_rows))) {
                pad_max = std::max(pad_max, std::abs(C(gr, gi)));
            } else if (ii < row_off || ii >= split_ld(std::max(1, total_rows))) {
                sentinel_err =
                    std::max(sentinel_err, std::max(std::abs(static_cast<double>(gr - sentinel)),
                                                    std::abs(static_cast<double>(gi + sentinel))));
            }
        }
    }
    const double rel = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    const double tol =
        64.0 * std::max(1, inner) * static_cast<double>(std::numeric_limits<R>::epsilon());
    check(rel < tol, "split_gemm accuracy", rows * 1000 + cols, rel);
    check(pad_max == 0.0, "split_gemm zero padding rows", rows * 1000 + cols, pad_max);
    check(sentinel_err == 0.0, "split_gemm sentinel rows untouched", rows * 1000 + cols,
          sentinel_err);
}

template <typename R> void test_gemm_suite() {
    const struct Shape {
        int rows, cols, inner;
    } shapes[] = {
        {1, 1, 1}, {3, 5, 7}, {7, 4, 1},    {8, 6, 33},    {13, 9, 31},   {17, 7, 0},
        {0, 5, 5}, {5, 0, 5}, {32, 12, 32}, {135, 11, 40}, {131, 15, 65},
    };
    for (const auto& s : shapes) {
        test_gemm_case<R>(s.rows, s.cols, s.inner, R(1), 0);
        test_gemm_case<R>(s.rows, s.cols, s.inner, R(-1), 0);
    }
    // Unaligned row offset (non-multiple of 4/8) to verify unaligned SIMD loads/stores
    test_gemm_case<R>(19, 9, 35, R(1), 1);
    test_gemm_case<R>(19, 9, 35, R(-1), 3);
}

} // namespace

int main() {
    for (int n : {1,  2,  3,  4,  5,  7,   8,   9,   17,  29,  31, 32,
                  33, 63, 64, 65, 97, 127, 128, 129, 150, 190, 257}) {
        test_size<float>(n);
        test_size<double>(n);
    }
    test_gemm_suite<float>();
    test_gemm_suite<double>();
    test_paired_schur(256, 16);
    test_paired_schur(255, 15);
    test_paired_schur(259, 7);
    test_paired_schur(273, 13);
    test_paired_schur(286, 22);
    test_paired_schur(333, 37);
    test_pivot_ties();
    test_singular();
    if (g_failures != 0) return 1;
    std::cout << "All split-complex dense tests passed.\n";
    return 0;
}
