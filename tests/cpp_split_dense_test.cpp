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

    if constexpr (std::is_same_v<R, float>) {
        // Compact mixed-precision FP16 Schur LU pack and solve
        const std::size_t packed_bytes = split_lu_fp16_bytes(n);
        std::vector<unsigned char> packed(packed_bytes, 0u);
        split_lu_pack_fp16(n, lu.data(), ld, packed.data());

        // Check memory savings for larger matrices (n >= 150)
        if (n >= 150) {
            const std::size_t fp32_bytes = split_size(n, n) * sizeof(float);
            const double reduction =
                1.0 - static_cast<double>(packed_bytes) / static_cast<double>(fp32_bytes);
            check(reduction > 0.35, "fp16 storage reduction", n, reduction);
        }

        std::vector<float> x16 = b;
        std::vector<float> work16(2 * ld, 0.0f);
        split_lu_solve_fp16(n, packed.data(), perm.data(), x16.data(), x16.data() + ld,
                            work16.data(), work16.data() + ld);
        double err16 = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            check(std::isfinite(x16[i]) && std::isfinite(x16[ld + i]), "fp16 solve finite", n,
                  static_cast<double>(x16[i]));
            C s(-static_cast<double>(b[i]), -static_cast<double>(b[ld + i]));
            for (std::size_t j = 0; j < N; ++j)
                s += dense[j * N + i] * C(x16[j], x16[ld + j]);
            err16 += std::norm(s);
        }
        const double rel16 = std::sqrt(err16 / ref);
        // For n <= kSplitBlock, all factors reside in the FP32 diagonal block.
        const double tol16 = (n <= kSplitBlock) ? tol : 5e-2;
        check(rel16 < tol16, "fp16 solve residual", n, rel16);
    }
}

void test_fp16_roundtrip_and_scaling() {
    // 1. Direct IEEE-754 binary16 round-trip across zeros, subnormals, normals, and max finite
    const float exact_vals[] = {
        0.0f,           -0.0f,        1.0f,      -1.0f,
        0.5f,           65504.0f,     -65504.0f, 6.1035156e-5f, // smallest FP16 normal (2^-14)
        5.9604645e-8f,                                          // smallest FP16 subnormal (2^-24)
        -5.9604645e-8f, 3.0517578e-5f};                         // half of min normal (subnormal)
    for (float v : exact_vals) {
        const std::uint16_t h = float_to_fp16(v);
        const float back = fp16_to_float(h);
        check(std::isfinite(back), "fp16 exact finite", 0, back);
        check(back == v, "fp16 exact roundtrip", 0, std::abs(back - v));
        check(std::signbit(back) == std::signbit(v), "fp16 signbit", 0, back);
    }

    // 2. Per-column scaled FP16 pack/unpack handling zero, subnormal, and huge U entries (> 65504)
    constexpr int len = 40;
    std::vector<float> re(len, 0.0f), im(len, 0.0f);
    std::vector<std::uint16_t> qre(len, 0u), qim(len, 0u);

    // All-zero column
    const float zero_scale =
        split_pack_fp16_column(len, re.data(), im.data(), qre.data(), qim.data());
    check(zero_scale == 0.0f, "zero column scale", len, zero_scale);
    for (int i = 0; i < len; ++i) {
        check(qre[i] == 0u && qim[i] == 0u, "zero column bits", i, qre[i]);
    }

    // Subnormal FP32 entries (2^-133 ~= 9.18e-41, strictly below FLT_MIN)
    const float sub_unit = std::ldexp(1.0f, -133);
    for (int i = 0; i < len; ++i) {
        re[i] = (i % 2 == 0 ? 1.0f : -1.0f) * sub_unit * static_cast<float>(i + 1);
        im[i] = 0.5f * sub_unit * static_cast<float>(i);
    }
    const float sub_scale =
        split_pack_fp16_column(len, re.data(), im.data(), qre.data(), qim.data());
    check(std::isfinite(sub_scale) && sub_scale > 0.0f, "subnormal scale finite", len, sub_scale);
    for (int i = 0; i < len; ++i) {
        const float r_back = sub_scale * fp16_to_float(qre[i]);
        const float i_back = sub_scale * fp16_to_float(qim[i]);
        check(std::isfinite(r_back) && std::isfinite(i_back), "subnormal unpack finite", i, r_back);
        if (re[i] != 0.0f) {
            check(std::abs(r_back - re[i]) / std::abs(re[i]) < 2e-3, "subnormal re rel err", i,
                  std::abs(r_back - re[i]) / std::abs(re[i]));
        }
    }

    // Huge U entries well above FP16 max (65504) up to ~1e38f
    for (const float mag : {1e5f, 1e12f, 1e25f, 1e38f}) {
        for (int i = 0; i < len; ++i) {
            re[i] = mag * (0.25f + 0.01f * static_cast<float>(i)) * (i % 2 == 0 ? 1.0f : -1.0f);
            im[i] = mag * (0.1f + 0.005f * static_cast<float>(i));
        }
        const float scale =
            split_pack_fp16_column(len, re.data(), im.data(), qre.data(), qim.data());
        check(std::isfinite(scale) && scale > 0.0f, "large U scale finite", len, scale);
        for (int i = 0; i < len; ++i) {
            const float r_back = scale * fp16_to_float(qre[i]);
            const float i_back = scale * fp16_to_float(qim[i]);
            check(std::isfinite(r_back) && std::isfinite(i_back), "large U unpack finite", i,
                  r_back);
            const double rel_r =
                std::abs(static_cast<double>(r_back) - static_cast<double>(re[i])) /
                std::abs(static_cast<double>(re[i]));
            const double rel_i =
                std::abs(static_cast<double>(i_back) - static_cast<double>(im[i])) /
                std::abs(static_cast<double>(im[i]));
            check(rel_r < 2e-3, "large U re rel err", i, rel_r);
            check(rel_i < 2e-3, "large U im rel err", i, rel_i);
        }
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
    std::vector<unsigned char> packed(split_lu_fp16_bytes(n), 0u);
    split_lu_pack_fp16(n, a.data(), ld, packed.data());
    std::vector<float> b(2 * ld, 1.0f), work(2 * ld, 0.0f);
    split_lu_solve_fp16(n, packed.data(), perm.data(), b.data(), b.data() + ld, work.data(),
                        work.data() + ld);
    for (int i = 0; i < n; ++i)
        check(std::isfinite(b[i]) && std::isfinite(b[ld + i]), "singular fp16 solve finite", i,
              b[i]);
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
    for (int n : {1, 2, 3, 4, 5, 7, 8, 9, 31, 32, 33, 63, 64, 65, 97, 150}) {
        test_size<float>(n);
        test_size<double>(n);
    }
    test_fp16_roundtrip_and_scaling();
    test_gemm_suite<float>();
    test_gemm_suite<double>();
    test_singular();
    if (g_failures != 0) return 1;
    std::cout << "All split-complex dense tests passed.\n";
    return 0;
}
