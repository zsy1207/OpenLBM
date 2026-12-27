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

void test_fp16_conversion_and_packing() {
    // Exhaustively verify all 65,536 IEEE-754 binary16 bit patterns.
    for (std::uint32_t bits = 0; bits <= 0xFFFFu; ++bits) {
        const std::uint16_t h = static_cast<std::uint16_t>(bits);
        const std::uint32_t exp = (bits >> 10) & 0x1Fu;
        const float f = fp16_to_float(h);
        if (exp < 0x1Fu) {
            check(std::isfinite(f), "fp16_to_float finite", static_cast<int>(bits), f);
            const std::uint16_t rt = float_to_fp16(f);
            check(rt == h, "fp16 round-trip", static_cast<int>(bits), static_cast<double>(rt));
        }
    }
    check(fp16_to_float(0x0000u) == 0.0f && !std::signbit(fp16_to_float(0x0000u)), "fp16 +0", 0,
          0.0);
    check(fp16_to_float(0x8000u) == 0.0f && std::signbit(fp16_to_float(0x8000u)), "fp16 -0", 0,
          0.0);
    check(fp16_to_float(0x7BFFu) == 65504.0f, "fp16 max finite", 0, fp16_to_float(0x7BFFu));
    check(fp16_to_float(0xFBFFu) == -65504.0f, "fp16 min finite", 0, fp16_to_float(0xFBFFu));
    check(fp16_to_float(0x0001u) == std::ldexp(1.0f, -24), "fp16 min subnormal", 0,
          fp16_to_float(0x0001u));

    // Raw IEEE-754 binary16 overflows to +/-Inf, underflow flushes cleanly to +/-0.
    for (float huge : {1e6f, 1e20f, 1e30f, std::numeric_limits<float>::max()}) {
        const std::uint16_t hp = float_to_fp16(huge);
        const std::uint16_t hn = float_to_fp16(-huge);
        check(hp == 0x7C00u, "fp16 overflow +huge", 0, hp);
        check(hn == 0xFC00u, "fp16 overflow -huge", 0, hn);
    }
    for (float tiny : {1e-20f, 1e-35f, std::numeric_limits<float>::denorm_min()}) {
        check(float_to_fp16(tiny) == 0x0000u, "fp16 flush +tiny", 0, float_to_fp16(tiny));
        check(float_to_fp16(-tiny) == 0x8000u, "fp16 flush -tiny", 0, float_to_fp16(-tiny));
    }

    // Scaled column packing edge cases: zero, subnormal, huge U entries, mixed dynamic range.
    const std::vector<std::vector<float>> edge_cols = {
        {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        {std::numeric_limits<float>::denorm_min(), -1e-40f, 0.0f, 1e-38f, -1e-39f},
        {1e25f, -3.5e24f, 0.0f, 7.25e23f, -1e25f, 1e10f, 1.0f, -2.5e24f, 4.0e24f},
        {std::numeric_limits<float>::max() * 0.25f, -1e37f, 0.0f, 5e36f, -2e36f},
    };
    for (std::size_t c = 0; c < edge_cols.size(); ++c) {
        const auto& src = edge_cols[c];
        const std::size_t len = src.size();
        std::vector<float> im(len, 0.0f);
        for (std::size_t i = 0; i < len; ++i)
            im[i] = -0.5f * src[i];
        std::vector<std::uint16_t> dst(2 * len, 0);
        const float scale = pack_scaled_fp16_column(static_cast<int>(len), src.data(), im.data(),
                                                    dst.data(), dst.data() + len);
        check(std::isfinite(scale) && scale >= 0.0f, "pack_scaled scale finite",
              static_cast<int>(c), scale);
        double max_abs = 0.0;
        double max_err = 0.0;
        for (std::size_t i = 0; i < len; ++i) {
            const float rr = fp16_to_float(dst[i]) * scale;
            const float ri = fp16_to_float(dst[len + i]) * scale;
            check(std::isfinite(rr) && std::isfinite(ri), "pack_scaled unpacked finite",
                  static_cast<int>(c), rr);
            max_abs = std::max(max_abs, std::max(std::abs(static_cast<double>(src[i])),
                                                 std::abs(static_cast<double>(im[i]))));
            max_err = std::max(max_err, std::max(std::abs(static_cast<double>(rr - src[i])),
                                                 std::abs(static_cast<double>(ri - im[i]))));
        }
        if (max_abs > 1e-35) {
            check(max_err / max_abs < 2e-3, "pack_scaled relative accuracy", static_cast<int>(c),
                  max_err / max_abs);
        }
    }
}

void test_fp16_lu_size(int n) {
    using C = std::complex<double>;
    const std::size_t ld = static_cast<std::size_t>(split_ld(n));
    const std::size_t N = static_cast<std::size_t>(n);
    std::mt19937 gen(static_cast<unsigned>(n + 777));
    std::normal_distribution<double> normal;

    std::vector<C> dense(N * N);
    std::vector<float> a(split_size(n, n), 0.0f);
    for (std::size_t j = 0; j < N; ++j) {
        for (std::size_t i = 0; i < N; ++i) {
            const double scale = (i + j + 1 == N) ? 10.0 : 0.1;
            const float re = static_cast<float>(scale * normal(gen));
            const float im = static_cast<float>(scale * normal(gen));
            a[2 * j * ld + i] = re;
            a[(2 * j + 1) * ld + i] = im;
            dense[j * N + i] = C(re, im);
        }
    }
    std::vector<float> lu = a;
    std::vector<int> perm(N);
    check(split_lu_factor(n, lu.data(), ld, perm.data()), "fp16 lu factor succeeds", n, 0.0);

    std::vector<std::uint16_t> panels(split_lu_fp16_panel_size(n), 0);
    std::vector<float> diag(split_lu_fp16_diag_size(n), 0.0f);
    std::vector<float> scale_l(N, 0.0f);
    std::vector<float> scale_u(N, 0.0f);
    split_lu_pack_fp16(n, lu.data(), ld, panels.data(), diag.data(), scale_l.data(),
                       scale_u.data());

    for (float v : diag)
        check(std::isfinite(v), "fp16 lu diag finite", n, v);
    for (float v : scale_l)
        check(std::isfinite(v) && v >= 0.0f, "fp16 lu scale_l finite", n, v);
    for (float v : scale_u)
        check(std::isfinite(v) && v >= 0.0f, "fp16 lu scale_u finite", n, v);
    for (std::uint16_t h : panels)
        check(std::isfinite(fp16_to_float(h)), "fp16 lu panel finite", n, fp16_to_float(h));

    std::vector<float> b(2 * ld, 0.0f), x(2 * ld, 0.0f), work(2 * ld, 0.0f);
    for (std::size_t i = 0; i < N; ++i) {
        b[i] = static_cast<float>(normal(gen));
        b[ld + i] = static_cast<float>(normal(gen));
    }
    x = b;
    split_lu_solve_fp16(n, panels.data(), diag.data(), scale_l.data(), scale_u.data(), ld,
                        perm.data(), x.data(), x.data() + ld, work.data(), work.data() + ld);

    double err = 0.0, ref = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        C s(-static_cast<double>(b[i]), -static_cast<double>(b[ld + i]));
        for (std::size_t j = 0; j < N; ++j)
            s += dense[j * N + i] * C(x[j], x[ld + j]);
        err += std::norm(s);
        ref += std::norm(C(b[i], b[ld + i]));
    }
    const double rel = std::sqrt(err / ref);
    check(rel < 2e-2, "fp16 lu solve residual", n, rel);
}

} // namespace

int main() {
    for (int n : {1, 2, 3, 4, 5, 7, 8, 9, 31, 32, 33, 63, 64, 65, 97, 150}) {
        test_size<float>(n);
        test_size<double>(n);
        test_fp16_lu_size(n);
    }
    test_fp16_conversion_and_packing();
    test_gemm_suite<float>();
    test_gemm_suite<double>();
    test_singular();
    if (g_failures != 0) return 1;
    std::cout << "All split-complex dense tests passed.\n";
    return 0;
}
