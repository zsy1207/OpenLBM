#ifndef OPENLBM_SPLIT_COMPLEX_DENSE_HPP
#define OPENLBM_SPLIT_COMPLEX_DENSE_HPP

// Dense complex kernels on split storage used by the zonal-mean preconditioner.
//
// A complex rows x cols matrix with leading dimension ld is stored column by column, each
// column as ld real parts followed by ld imaginary parts:
//   Re A(i, j) = a[2 * j * ld + i],   Im A(i, j) = a[(2 * j + 1) * ld + i].
// Complex vectors are a pair of real arrays (re, im). Every inner loop is then a unit-stride
// real multiply-add, which compilers vectorize without shuffles or reductions.
// ld is a multiple of kPad; padding rows must hold zeros and may be swept freely.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#endif

#include "openlbm/portability.hpp"

namespace openlbm::detail {

constexpr int kSplitPad = 8;
constexpr int kSplitBlock = 32;    // LU panel width
constexpr int kSplitRowTile = 128; // row tile of the trailing update (keeps panels in L1/L2)

constexpr int split_ld(int n) noexcept {
    return (n + kSplitPad - 1) / kSplitPad * kSplitPad;
}

constexpr std::size_t split_size(int rows, int cols) noexcept {
    return 2 * static_cast<std::size_t>(split_ld(rows)) * static_cast<std::size_t>(cols);
}

} // namespace openlbm::detail

#ifdef OPENLBM_KERNEL_NAMESPACE
namespace openlbm::kernels::OPENLBM_KERNEL_NAMESPACE {
using openlbm::detail::kSplitBlock;
using openlbm::detail::kSplitPad;
using openlbm::detail::kSplitRowTile;
using openlbm::detail::split_ld;
using openlbm::detail::split_size;
#else
namespace openlbm::detail {
#endif

// y (+)= A(:, 0:NC) * x for NC consecutive columns; a points at the first row to update.
template <int NC, bool Accumulate = true, typename R>
inline void split_axpy_columns(int len, const R* OPENLBM_RESTRICT a, std::size_t ld, const R* xr,
                               const R* xi, R* OPENLBM_RESTRICT yr,
                               R* OPENLBM_RESTRICT yi) noexcept {
    static_assert(NC == 1 || NC == 4);
    const R* OPENLBM_RESTRICT r0 = a;
    const R* OPENLBM_RESTRICT i0 = a + ld;
    const R xr0 = xr[0], xi0 = xi[0];
    if constexpr (NC == 1) {
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
        for (int t = 0; t < len; ++t) {
            const R dr = r0[t] * xr0 - i0[t] * xi0;
            const R di = r0[t] * xi0 + i0[t] * xr0;
            if constexpr (Accumulate) {
                yr[t] += dr;
                yi[t] += di;
            } else {
                yr[t] = dr;
                yi[t] = di;
            }
        }
    } else {
        const R* OPENLBM_RESTRICT r1 = a + 2 * ld;
        const R* OPENLBM_RESTRICT i1 = a + 3 * ld;
        const R* OPENLBM_RESTRICT r2 = a + 4 * ld;
        const R* OPENLBM_RESTRICT i2 = a + 5 * ld;
        const R* OPENLBM_RESTRICT r3 = a + 6 * ld;
        const R* OPENLBM_RESTRICT i3 = a + 7 * ld;
        const R xr1 = xr[1], xi1 = xi[1], xr2 = xr[2], xi2 = xi[2], xr3 = xr[3], xi3 = xi[3];
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
        for (int t = 0; t < len; ++t) {
            const R dr = r0[t] * xr0 - i0[t] * xi0 + r1[t] * xr1 - i1[t] * xi1 + r2[t] * xr2 -
                         i2[t] * xi2 + r3[t] * xr3 - i3[t] * xi3;
            const R di = r0[t] * xi0 + i0[t] * xr0 + r1[t] * xi1 + i1[t] * xr1 + r2[t] * xi2 +
                         i2[t] * xr2 + r3[t] * xi3 + i3[t] * xr3;
            if constexpr (Accumulate) {
                yr[t] += dr;
                yi[t] += di;
            } else {
                yr[t] = dr;
                yi[t] = di;
            }
        }
    }
}

// y += sign * A * x for a rows x cols block whose first element is a (row offset included).
template <typename R, bool Stream = false>
inline void split_gemv(int rows, int cols, const R* a, std::size_t ld, const R* xr, const R* xi,
                       R* yr, R* yi, R sign = R(1),
                       [[maybe_unused]] const R* end = nullptr) noexcept {
    int j = 0;
    for (; j + 4 <= cols; j += 4) {
#if defined(__GNUC__)
        if constexpr (Stream && std::is_same_v<R, float>) {
            // One 4 KiB lookahead, bounded by the end of this factor.
            constexpr int ahead = 1024;
            const R* current = a + 2 * static_cast<std::size_t>(j) * ld;
            if (end && end - current >= ahead + 8 * rows)
                for (int t = 0; t < 8 * rows; t += 16)
                    __builtin_prefetch(current + ahead + t);
        }
#endif
        const R cr[4] = {sign * xr[j], sign * xr[j + 1], sign * xr[j + 2], sign * xr[j + 3]};
        const R ci[4] = {sign * xi[j], sign * xi[j + 1], sign * xi[j + 2], sign * xi[j + 3]};
        split_axpy_columns<4>(rows, a + 2 * static_cast<std::size_t>(j) * ld, ld, cr, ci, yr, yi);
    }
    for (; j < cols; ++j) {
        const R cr = sign * xr[j];
        const R ci = sign * xi[j];
        split_axpy_columns<1>(rows, a + 2 * static_cast<std::size_t>(j) * ld, ld, &cr, &ci, yr, yi);
    }
}

// y = sign * A * x (overwrites y without requiring caller zero-fill; x and y must not alias).
template <typename R>
inline void split_gemv_assign(int rows, int cols, const R* a, std::size_t ld, const R* xr,
                              const R* xi, R* yr, R* yi, R sign = R(1)) noexcept {
    if (cols <= 0) {
        std::fill_n(yr, rows, R(0));
        std::fill_n(yi, rows, R(0));
        return;
    }
    int j = 0;
    if (cols >= 4) {
        const R cr[4] = {sign * xr[0], sign * xr[1], sign * xr[2], sign * xr[3]};
        const R ci[4] = {sign * xi[0], sign * xi[1], sign * xi[2], sign * xi[3]};
        split_axpy_columns<4, false>(rows, a, ld, cr, ci, yr, yi);
        j = 4;
    } else {
        const R cr = sign * xr[0];
        const R ci = sign * xi[0];
        split_axpy_columns<1, false>(rows, a, ld, &cr, &ci, yr, yi);
        j = 1;
    }
    for (; j + 4 <= cols; j += 4) {
        const R cr[4] = {sign * xr[j], sign * xr[j + 1], sign * xr[j + 2], sign * xr[j + 3]};
        const R ci[4] = {sign * xi[j], sign * xi[j + 1], sign * xi[j + 2], sign * xi[j + 3]};
        split_axpy_columns<4, true>(rows, a + 2 * static_cast<std::size_t>(j) * ld, ld, cr, ci, yr,
                                    yi);
    }
    for (; j < cols; ++j) {
        const R cr = sign * xr[j];
        const R ci = sign * xi[j];
        split_axpy_columns<1, true>(rows, a + 2 * static_cast<std::size_t>(j) * ld, ld, &cr, &ci,
                                    yr, yi);
    }
}

// 4-column micro-kernel: C(:, 0:4) += sign * A(:, 0:kb) * B(0:kb, 0:4) with kb <= kSplitBlock.
template <typename R>
inline void split_gemm_panel4(int len, int kb, const R* OPENLBM_RESTRICT ap, std::size_t lda,
                              const R* OPENLBM_RESTRICT b, std::size_t ldb, R* OPENLBM_RESTRICT c,
                              std::size_t ldc, R sign) noexcept {
    R bp[kSplitBlock * 8];
    const R* b0r = b;
    const R* b0i = b + ldb;
    const R* b1r = b + 2 * ldb;
    const R* b1i = b + 3 * ldb;
    const R* b2r = b + 4 * ldb;
    const R* b2i = b + 5 * ldb;
    const R* b3r = b + 6 * ldb;
    const R* b3i = b + 7 * ldb;
    for (int k = 0; k < kb; ++k) {
        R* bk = bp + 8 * k;
        bk[0] = sign * b0r[k];
        bk[1] = sign * b0i[k];
        bk[2] = sign * b1r[k];
        bk[3] = sign * b1i[k];
        bk[4] = sign * b2r[k];
        bk[5] = sign * b2i[k];
        bk[6] = sign * b3r[k];
        bk[7] = sign * b3i[k];
    }
    R* OPENLBM_RESTRICT c0r = c;
    R* OPENLBM_RESTRICT c0i = c + ldc;
    R* OPENLBM_RESTRICT c1r = c + 2 * ldc;
    R* OPENLBM_RESTRICT c1i = c + 3 * ldc;
    R* OPENLBM_RESTRICT c2r = c + 4 * ldc;
    R* OPENLBM_RESTRICT c2i = c + 5 * ldc;
    R* OPENLBM_RESTRICT c3r = c + 6 * ldc;
    R* OPENLBM_RESTRICT c3i = c + 7 * ldc;

    int i = 0;
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    if constexpr (std::is_same_v<R, float>) {
        for (; i + 8 <= len; i += 8) {
            __m256 cr0 = _mm256_loadu_ps(c0r + i);
            __m256 ci0 = _mm256_loadu_ps(c0i + i);
            __m256 cr1 = _mm256_loadu_ps(c1r + i);
            __m256 ci1 = _mm256_loadu_ps(c1i + i);
            __m256 cr2 = _mm256_loadu_ps(c2r + i);
            __m256 ci2 = _mm256_loadu_ps(c2i + i);
            __m256 cr3 = _mm256_loadu_ps(c3r + i);
            __m256 ci3 = _mm256_loadu_ps(c3i + i);
            const R* ak = ap + i;
            const R* bk = bp;
            for (int k = 0; k < kb; ++k, ak += 2 * lda, bk += 8) {
                const __m256 ar = _mm256_loadu_ps(ak);
                const __m256 ai = _mm256_loadu_ps(ak + lda);

                __m256 br = _mm256_set1_ps(bk[0]);
                __m256 bi = _mm256_set1_ps(bk[1]);
                cr0 = _mm256_fmadd_ps(ar, br, cr0);
                cr0 = _mm256_fnmadd_ps(ai, bi, cr0);
                ci0 = _mm256_fmadd_ps(ar, bi, ci0);
                ci0 = _mm256_fmadd_ps(ai, br, ci0);

                br = _mm256_set1_ps(bk[2]);
                bi = _mm256_set1_ps(bk[3]);
                cr1 = _mm256_fmadd_ps(ar, br, cr1);
                cr1 = _mm256_fnmadd_ps(ai, bi, cr1);
                ci1 = _mm256_fmadd_ps(ar, bi, ci1);
                ci1 = _mm256_fmadd_ps(ai, br, ci1);

                br = _mm256_set1_ps(bk[4]);
                bi = _mm256_set1_ps(bk[5]);
                cr2 = _mm256_fmadd_ps(ar, br, cr2);
                cr2 = _mm256_fnmadd_ps(ai, bi, cr2);
                ci2 = _mm256_fmadd_ps(ar, bi, ci2);
                ci2 = _mm256_fmadd_ps(ai, br, ci2);

                br = _mm256_set1_ps(bk[6]);
                bi = _mm256_set1_ps(bk[7]);
                cr3 = _mm256_fmadd_ps(ar, br, cr3);
                cr3 = _mm256_fnmadd_ps(ai, bi, cr3);
                ci3 = _mm256_fmadd_ps(ar, bi, ci3);
                ci3 = _mm256_fmadd_ps(ai, br, ci3);
            }
            _mm256_storeu_ps(c0r + i, cr0);
            _mm256_storeu_ps(c0i + i, ci0);
            _mm256_storeu_ps(c1r + i, cr1);
            _mm256_storeu_ps(c1i + i, ci1);
            _mm256_storeu_ps(c2r + i, cr2);
            _mm256_storeu_ps(c2i + i, ci2);
            _mm256_storeu_ps(c3r + i, cr3);
            _mm256_storeu_ps(c3i + i, ci3);
        }
    } else if constexpr (std::is_same_v<R, double>) {
        for (; i + 4 <= len; i += 4) {
            __m256d cr0 = _mm256_loadu_pd(c0r + i);
            __m256d ci0 = _mm256_loadu_pd(c0i + i);
            __m256d cr1 = _mm256_loadu_pd(c1r + i);
            __m256d ci1 = _mm256_loadu_pd(c1i + i);
            __m256d cr2 = _mm256_loadu_pd(c2r + i);
            __m256d ci2 = _mm256_loadu_pd(c2i + i);
            __m256d cr3 = _mm256_loadu_pd(c3r + i);
            __m256d ci3 = _mm256_loadu_pd(c3i + i);
            const R* ak = ap + i;
            const R* bk = bp;
            for (int k = 0; k < kb; ++k, ak += 2 * lda, bk += 8) {
                const __m256d ar = _mm256_loadu_pd(ak);
                const __m256d ai = _mm256_loadu_pd(ak + lda);

                __m256d br = _mm256_set1_pd(bk[0]);
                __m256d bi = _mm256_set1_pd(bk[1]);
                cr0 = _mm256_fmadd_pd(ar, br, cr0);
                cr0 = _mm256_fnmadd_pd(ai, bi, cr0);
                ci0 = _mm256_fmadd_pd(ar, bi, ci0);
                ci0 = _mm256_fmadd_pd(ai, br, ci0);

                br = _mm256_set1_pd(bk[2]);
                bi = _mm256_set1_pd(bk[3]);
                cr1 = _mm256_fmadd_pd(ar, br, cr1);
                cr1 = _mm256_fnmadd_pd(ai, bi, cr1);
                ci1 = _mm256_fmadd_pd(ar, bi, ci1);
                ci1 = _mm256_fmadd_pd(ai, br, ci1);

                br = _mm256_set1_pd(bk[4]);
                bi = _mm256_set1_pd(bk[5]);
                cr2 = _mm256_fmadd_pd(ar, br, cr2);
                cr2 = _mm256_fnmadd_pd(ai, bi, cr2);
                ci2 = _mm256_fmadd_pd(ar, bi, ci2);
                ci2 = _mm256_fmadd_pd(ai, br, ci2);

                br = _mm256_set1_pd(bk[6]);
                bi = _mm256_set1_pd(bk[7]);
                cr3 = _mm256_fmadd_pd(ar, br, cr3);
                cr3 = _mm256_fnmadd_pd(ai, bi, cr3);
                ci3 = _mm256_fmadd_pd(ar, bi, ci3);
                ci3 = _mm256_fmadd_pd(ai, br, ci3);
            }
            _mm256_storeu_pd(c0r + i, cr0);
            _mm256_storeu_pd(c0i + i, ci0);
            _mm256_storeu_pd(c1r + i, cr1);
            _mm256_storeu_pd(c1i + i, ci1);
            _mm256_storeu_pd(c2r + i, cr2);
            _mm256_storeu_pd(c2i + i, ci2);
            _mm256_storeu_pd(c3r + i, cr3);
            _mm256_storeu_pd(c3i + i, ci3);
        }
    }
#else
    constexpr int kChunk = std::is_same_v<R, float> ? 4 : 2;
    for (; i + kChunk <= len; i += kChunk) {
        R cr0[kChunk], ci0[kChunk], cr1[kChunk], ci1[kChunk];
        R cr2[kChunk], ci2[kChunk], cr3[kChunk], ci3[kChunk];
        for (int t = 0; t < kChunk; ++t) {
            cr0[t] = c0r[i + t];
            ci0[t] = c0i[i + t];
            cr1[t] = c1r[i + t];
            ci1[t] = c1i[i + t];
            cr2[t] = c2r[i + t];
            ci2[t] = c2i[i + t];
            cr3[t] = c3r[i + t];
            ci3[t] = c3i[i + t];
        }
        const R* ak = ap + i;
        const R* bk = bp;
        for (int k = 0; k < kb; ++k, ak += 2 * lda, bk += 8) {
            const R b0r_k = bk[0], b0i_k = bk[1];
            const R b1r_k = bk[2], b1i_k = bk[3];
            const R b2r_k = bk[4], b2i_k = bk[5];
            const R b3r_k = bk[6], b3i_k = bk[7];
            for (int t = 0; t < kChunk; ++t) {
                const R ar = ak[t];
                const R ai = ak[lda + static_cast<std::size_t>(t)];
                cr0[t] += ar * b0r_k - ai * b0i_k;
                ci0[t] += ar * b0i_k + ai * b0r_k;
                cr1[t] += ar * b1r_k - ai * b1i_k;
                ci1[t] += ar * b1i_k + ai * b1r_k;
                cr2[t] += ar * b2r_k - ai * b2i_k;
                ci2[t] += ar * b2i_k + ai * b2r_k;
                cr3[t] += ar * b3r_k - ai * b3i_k;
                ci3[t] += ar * b3i_k + ai * b3r_k;
            }
        }
        for (int t = 0; t < kChunk; ++t) {
            c0r[i + t] = cr0[t];
            c0i[i + t] = ci0[t];
            c1r[i + t] = cr1[t];
            c1i[i + t] = ci1[t];
            c2r[i + t] = cr2[t];
            c2i[i + t] = ci2[t];
            c3r[i + t] = cr3[t];
            c3i[i + t] = ci3[t];
        }
    }
#endif
    for (; i < len; ++i) {
        R cr0 = c0r[i], ci0 = c0i[i];
        R cr1 = c1r[i], ci1 = c1i[i];
        R cr2 = c2r[i], ci2 = c2i[i];
        R cr3 = c3r[i], ci3 = c3i[i];
        const R* ak = ap + i;
        const R* bk = bp;
        for (int k = 0; k < kb; ++k, ak += 2 * lda, bk += 8) {
            const R ar = ak[0];
            const R ai = ak[lda];
            cr0 += ar * bk[0] - ai * bk[1];
            ci0 += ar * bk[1] + ai * bk[0];
            cr1 += ar * bk[2] - ai * bk[3];
            ci1 += ar * bk[3] + ai * bk[2];
            cr2 += ar * bk[4] - ai * bk[5];
            ci2 += ar * bk[5] + ai * bk[4];
            cr3 += ar * bk[6] - ai * bk[7];
            ci3 += ar * bk[7] + ai * bk[6];
        }
        c0r[i] = cr0;
        c0i[i] = ci0;
        c1r[i] = cr1;
        c1i[i] = ci1;
        c2r[i] = cr2;
        c2i[i] = ci2;
        c3r[i] = cr3;
        c3i[i] = ci3;
    }
}

// C += sign * A * B with A rows x inner, B inner x cols; tiled over rows and inner dimension.
template <typename R>
inline void split_gemm(int rows, int cols, int inner, const R* a, std::size_t lda, const R* b,
                       std::size_t ldb, R* c, std::size_t ldc, R sign = R(1)) noexcept {
    if (rows <= 0 || cols <= 0 || inner <= 0) return;
    for (int i0 = 0; i0 < rows; i0 += kSplitRowTile) {
        const int len = std::min(kSplitRowTile, rows - i0);
        for (int k0 = 0; k0 < inner; k0 += kSplitBlock) {
            const int kb = std::min(kSplitBlock, inner - k0);
            const R* ap = a + 2 * static_cast<std::size_t>(k0) * lda + i0;
            int j = 0;
            for (; j + 4 <= cols; j += 4) {
                const R* bj = b + 2 * static_cast<std::size_t>(j) * ldb + k0;
                R* cj = c + 2 * static_cast<std::size_t>(j) * ldc + i0;
                split_gemm_panel4(len, kb, ap, lda, bj, ldb, cj, ldc, sign);
            }
            for (; j < cols; ++j) {
                const R* bj = b + 2 * static_cast<std::size_t>(j) * ldb + k0;
                R* cj = c + 2 * static_cast<std::size_t>(j) * ldc + i0;
                split_gemv(len, kb, ap, lda, bj, bj + ldb, cj, cj + ldc, sign);
            }
        }
    }
}

// Apply an inverted diagonal panel to NC complex RHS columns. The diagonal of
// L^-1 is implicit. U^-1 includes its diagonal. Read each element before
// overwriting it so the dot products always use the original RHS.
template <bool Lower, int NC = 1, typename R>
inline void split_apply_diagonal(int pb, const R* a, std::size_t ld, R* xr, R* xi) noexcept {
#if defined(__AVX2__) && defined(__FMA__) && !defined(_MSC_VER)
    if constexpr (std::is_same_v<R, float>) {
        static_assert(kSplitPad == 8);
        // The factorization applies one unit lower triangle to several
        // contiguous split columns at once. Solves have a single RHS.
        static_assert(NC == 1 || Lower);
        const int rows = split_ld(pb);
        for (int group = 0; group < rows; group += 8) {
            const int i = Lower ? rows - 8 - group : group;
            __m256 re[NC], im[NC];
            for (int c = 0; c < NC; ++c) {
                re[c] = Lower ? _mm256_loadu_ps(xr + 2 * c * ld + i) : _mm256_setzero_ps();
                im[c] = Lower ? _mm256_loadu_ps(xi + 2 * c * ld + i) : _mm256_setzero_ps();
            }
            auto add = [&]<bool Masked>(int j) {
                const auto* col = a + 2 * static_cast<std::size_t>(j) * ld + i;
                const auto ar = _mm256_loadu_ps(col), ai = _mm256_loadu_ps(col + ld);
                const auto mask = _mm256_castsi256_ps(_mm256_cmpgt_epi32(
                    _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(j - i)));
                for (int c = 0; c < NC; ++c) {
                    const auto br = _mm256_set1_ps(xr[2 * c * ld + j]);
                    const auto bi = _mm256_set1_ps(xi[2 * c * ld + j]);
                    const auto sr =
                        _mm256_add_ps(re[c], _mm256_fmsub_ps(ar, br, _mm256_mul_ps(ai, bi)));
                    const auto si =
                        _mm256_add_ps(im[c], _mm256_fmadd_ps(ar, bi, _mm256_mul_ps(ai, br)));
                    if constexpr (Masked) {
                        re[c] = Lower ? _mm256_blendv_ps(re[c], sr, mask)
                                      : _mm256_blendv_ps(sr, re[c], mask);
                        im[c] = Lower ? _mm256_blendv_ps(im[c], si, mask)
                                      : _mm256_blendv_ps(si, im[c], mask);
                    } else {
                        re[c] = sr;
                        im[c] = si;
                    }
                }
            };
            if constexpr (Lower)
                for (int j = 0; j < i; ++j)
                    add.template operator()<false>(j);
            for (int j = i; j < std::min(pb, i + 7); ++j)
                add.template operator()<true>(j);
            if constexpr (!Lower)
                for (int j = i + 7; j < pb; ++j)
                    add.template operator()<false>(j);
            for (int c = 0; c < NC; ++c) {
                _mm256_storeu_ps(xr + 2 * c * ld + i, re[c]);
                _mm256_storeu_ps(xi + 2 * c * ld + i, im[c]);
            }
        }
        return;
    }
#endif
    R tr[kSplitBlock], ti[kSplitBlock];
    std::copy_n(xr, pb, tr);
    std::copy_n(xi, pb, ti);
    if constexpr (!Lower) {
        std::fill_n(xr, pb, R(0));
        std::fill_n(xi, pb, R(0));
    }
    for (int j = 0; j < (Lower ? pb - 1 : pb); ++j) {
        const int first = Lower ? j + 1 : 0;
        const int len = Lower ? pb - first : j + 1;
        split_axpy_columns<1>(len, a + 2 * static_cast<std::size_t>(j) * ld + first, ld, tr + j,
                              ti + j, xr + first, xi + first);
    }
}

// Bit h gives the parity of the meridional index of entry start+h.
// Both axes consist of repeated spans of Ns degrees. A wrap reverses
// the alternating bit pattern only when Ns is odd. Start is a multiple of 32.
inline std::uint32_t schur_parities(int start, int span) noexcept {
    std::uint32_t bits = 0xaaaaaaaaU;
    if ((span & 1) != 0) {
        const int offset = start % span;
        if (offset & 1) bits = ~bits;
        for (int h = span - offset; h < 32; h += span)
            bits ^= 0xffffffffU << h;
    }
    return bits;
}

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
// A full LU panel has kSplitBlock inner terms and exactly padded rows.
// Eight rows by six columns reuse both components of L across twelve
// accumulators. Fold the minus sign into each FMA in the same k order.
inline void subtract_lu_panel(int rows, int cols, const float* OPENLBM_RESTRICT a,
                              const float* OPENLBM_RESTRICT b, float* OPENLBM_RESTRICT c,
                              std::size_t ld) noexcept {
    static_assert(kSplitPad == 8);
    // GCC benefits from a contiguous, pre-negated copy of U12. Clang
    // can fold the sign directly into FMA opcodes using the original
    // columns. Keep each compiler's original sign handling for NaNs.
#if defined(__GNUC__) && !defined(__clang__)
    constexpr bool pack_rhs = true;
#else
    constexpr bool pack_rhs = false;
#endif
    const auto block = [&]<int NC>(int j) {
        const float* bp = b + 2 * static_cast<std::size_t>(j) * ld;
        float* cp = c + 2 * static_cast<std::size_t>(j) * ld;
        [[maybe_unused]] float packed[kSplitBlock][2 * NC];
        if constexpr (pack_rhs) {
            for (int k = 0; k < kSplitBlock; ++k)
                for (int t = 0; t < 2 * NC; ++t)
                    packed[k][t] = -bp[t * ld + k];
        }
        for (int i = 0; i < rows; i += 8) {
            __m256 re[NC], im[NC];
            for (int t = 0; t < NC; ++t) {
                const auto* dst = cp + 2 * t * ld + i;
                re[t] = _mm256_loadu_ps(dst);
                im[t] = _mm256_loadu_ps(dst + ld);
            }
            const float* ap = a + i;
            for (int k = 0; k < kSplitBlock; ++k, ap += 2 * ld) {
                const auto ar = _mm256_loadu_ps(ap), ai = _mm256_loadu_ps(ap + ld);
                for (int t = 0; t < NC; ++t) {
                    if constexpr (pack_rhs) {
                        const auto br = _mm256_set1_ps(packed[k][2 * t]);
                        const auto bi = _mm256_set1_ps(packed[k][2 * t + 1]);
                        re[t] = _mm256_fmadd_ps(ar, br, re[t]);
                        re[t] = _mm256_fnmadd_ps(ai, bi, re[t]);
                        im[t] = _mm256_fmadd_ps(ar, bi, im[t]);
                        im[t] = _mm256_fmadd_ps(ai, br, im[t]);
                    } else {
                        const auto br = _mm256_set1_ps(bp[2 * t * ld + k]);
                        const auto bi = _mm256_set1_ps(bp[(2 * t + 1) * ld + k]);
                        re[t] = _mm256_fnmadd_ps(ar, br, re[t]);
                        re[t] = _mm256_fmadd_ps(ai, bi, re[t]);
                        im[t] = _mm256_fnmadd_ps(ar, bi, im[t]);
                        im[t] = _mm256_fnmadd_ps(ai, br, im[t]);
                    }
                }
            }
            for (int t = 0; t < NC; ++t) {
                auto* dst = cp + 2 * t * ld + i;
                _mm256_storeu_ps(dst, re[t]);
                _mm256_storeu_ps(dst + ld, im[t]);
            }
        }
    };
    // Preserve the exact boundary between GEMM and the differently
    // grouped four-term GEMV reduction used in the last 1..3 columns.
    const int end = cols / 4 * 4;
    int j = 0;
    for (; j + 6 <= end; j += 6)
        block.template operator()<6>(j);
    for (; j < end; j += 2)
        block.template operator()<2>(j);
    for (; j < cols; ++j) {
        const auto pos = 2 * static_cast<std::size_t>(j) * ld;
        split_gemv(rows, kSplitBlock, a, ld, b + pos, b + pos + ld, c + pos, c + pos + ld, -1.0f);
    }
}

// In an equatorially symmetric state the meridional parities decouple.
// Only U12 needs to have the pattern. Verify the actual entries after
// pivoting. On failure leave C untouched for the dense update below.
inline bool try_schur_panel(int rows, int cols, const float* a, const float* b, float* c,
                            std::size_t ld, int p, int span) noexcept {
    static_assert(kSplitBlock == 32 && kSplitPad == 8);
    if (span < 2) return false;
    constexpr int width = 6;
    constexpr unsigned flush = _MM_FLUSH_ZERO_ON | 0x40U; // FTZ and DAZ
    // With both controls enabled the first retained FMA also flushes
    // any subnormal input. Each group has at least one retained term.
    const auto mode = _mm_getcsr() & (_MM_ROUND_MASK | flush);
    if (mode != 0 && mode != flush) return false;

    // Only full groups of four columns use the GEMM summation order.
    // Test bits, so a nonzero subnormal never qualifies as a structural
    // zero, including when denormals-are-zero is active.
    const int end = cols / 4 * 4;
    const auto mask = schur_parities(p, span);
    const auto phase = [&](int j) { return ((j + p + kSplitBlock) % span) & 1; };
    const auto magnitude = _mm256_set1_epi32(0x7fffffff);
    const auto last_finite = _mm256_set1_epi32(0x7f7fffff);
    const auto bits = [&](const float* x) {
        return _mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(x)), magnitude);
    };
    auto invalid = _mm256_setzero_si256();
    for (int j = 0; j < end; ++j) {
        const auto* u = b + 2 * j * ld;
        std::uint32_t present = 0;
        for (int k = 0; k < kSplitBlock; k += 8) {
            const auto r = bits(u + k), z = bits(u + k + ld);
            invalid =
                _mm256_or_si256(invalid, _mm256_cmpgt_epi32(_mm256_max_epi32(r, z), last_finite));
            const auto nz = _mm256_cmpgt_epi32(_mm256_or_si256(r, z), _mm256_setzero_si256());
            present |= static_cast<std::uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(nz))) << k;
        }
        if (present & (phase(j) ? ~mask : mask)) return false;
    }

    // Preserve the order of k within each parity. Every skipped term
    // has an exactly zero U12 coefficient and a finite L21 multiplier.
    struct Group {
        const float* lhs[kSplitBlock];
        int index[kSplitBlock];
        int col[width];
        int count, used;
    } groups[2] = {};
    for (int k = 0; k < kSplitBlock; ++k) {
        auto& group = groups[(mask >> k) & 1U];
        const auto* l = a + 2 * k * ld;
        group.lhs[group.count] = l;
        group.index[group.count++] = k;
        for (int i = 0; i < rows; i += 8) {
            const auto mx = _mm256_max_epi32(bits(l + i), bits(l + ld + i));
            invalid = _mm256_or_si256(invalid, _mm256_cmpgt_epi32(mx, last_finite));
        }
    }
    if (!_mm256_testz_si256(invalid, invalid)) return false;

    const auto update = [&]<int N>(const Group& group, const int* js) {
        float* dst[N];
        const float* src[N];
        for (int t = 0; t < N; ++t) {
            dst[t] = c + 2 * js[t] * ld;
            src[t] = b + 2 * js[t] * ld;
        }
        float packed[kSplitBlock][2 * N];
        for (int k = 0; k < group.count; ++k)
            for (int t = 0; t < N; ++t) {
                const auto* bp = src[t] + group.index[k];
                packed[k][2 * t] = bp[0];
                packed[k][2 * t + 1] = bp[ld];
            }

        const auto tile = [&]<bool Full>(int i) {
            __m256 re[N], im[N];
            for (int t = 0; t < N; ++t) {
                const auto* cp = dst[t] + i;
                re[t] = _mm256_loadu_ps(cp);
                im[t] = _mm256_loadu_ps(cp + ld);
            }
            for (int k = 0; k < (Full ? kSplitBlock : group.count); ++k) {
                const auto* ap = Full ? a + 2 * k * ld + i : group.lhs[k] + i;
                const auto ar = _mm256_loadu_ps(ap), ai = _mm256_loadu_ps(ap + ld);
                for (int t = 0; t < N; ++t) {
                    const auto br = _mm256_set1_ps(Full ? src[t][k] : packed[k][2 * t]);
                    const auto bi = _mm256_set1_ps(Full ? src[t][ld + k] : packed[k][2 * t + 1]);
                    re[t] = _mm256_fnmadd_ps(ar, br, re[t]);
                    re[t] = _mm256_fmadd_ps(ai, bi, re[t]);
                    im[t] = _mm256_fnmadd_ps(ar, bi, im[t]);
                    im[t] = _mm256_fnmadd_ps(ai, br, im[t]);
                }
            }
            if constexpr (!Full) {
                // Under round-to-nearest, adding a signed zero can only
                // change -0 to +0. Replay any tile that could need this fix.
                const auto minus_zero = _mm256_castps_si256(_mm256_set1_ps(-0.0f));
                auto replay = _mm256_setzero_si256();
                for (int t = 0; t < N; ++t) {
                    const auto r = _mm256_cmpeq_epi32(_mm256_castps_si256(re[t]), minus_zero);
                    const auto z = _mm256_cmpeq_epi32(_mm256_castps_si256(im[t]), minus_zero);
                    replay = _mm256_or_si256(replay, _mm256_or_si256(r, z));
                }
                if (!_mm256_testz_si256(replay, replay)) return false;
            }
            for (int t = 0; t < N; ++t) {
                auto* cp = dst[t] + i;
                _mm256_storeu_ps(cp, re[t]);
                _mm256_storeu_ps(cp + ld, im[t]);
            }
            return true;
        };
        for (int i = 0; i < rows; i += 8)
            if (!tile.template operator()<false>(i)) tile.template operator()<true>(i);
    };
    // Group non-adjacent output columns, never permuting the factors.
    for (int j = 0; j < end; ++j) {
        auto& group = groups[phase(j)];
        group.col[group.used++] = j;
        if (group.used == width) {
            update.template operator()<width>(group, group.col);
            group.used = 0;
        }
    }
    for (const auto& group : groups)
        for (int j = 0; j < group.used; ++j)
            update.template operator()<1>(group, group.col + j);
    if (end < cols) subtract_lu_panel(rows, cols - end, a, b + 2 * end * ld, c + 2 * end * ld, ld);
    return true;
}
#endif

// In-place LU with partial pivoting: P A = L U, perm[i] = source row of row i.
// Each kSplitBlock diagonal block of L and U is replaced by its inverse, so that solves
// reduce to matrix-vector products. Returns false if a pivot vanished or was not finite
// (tiny pivots are replaced to keep the factors usable as an approximate inverse).
// An optional meridional parity span is only a hint for the trailing update.
template <typename R>
bool split_lu_factor(int n, R* a, std::size_t ld, int* perm,
                     [[maybe_unused]] int parity_span = 0) noexcept {
    const auto col = [&](int j) noexcept { return a + 2 * static_cast<std::size_t>(j) * ld; };
    const auto swap_rows = [&](int j0, int j1, int p, int q) noexcept {
        for (int j = j0; j < j1; ++j) {
            R* c = col(j);
            std::swap(c[p], c[q]);
            std::swap(c[ld + p], c[ld + q]);
        }
    };
    bool ok = true;
    // Only the first 'touched' swaps are read. A trivial record also keeps
    // MSVC from emitting an array constructor outside the AVX2 code section.
    struct RowSwap {
        int left, right;
    };
    RowSwap swaps[kSplitBlock];
    R tr[kSplitBlock], ti[kSplitBlock];
    const int nrow = static_cast<int>(ld);
    for (int i = 0; i < n; ++i)
        perm[i] = i;

    for (int p = 0; p < n; p += kSplitBlock) {
        const int pb = std::min(kSplitBlock, n - p);
        const int pe = p + pb;

        int touched = 0;
        // Unblocked panel factorization
        for (int k = p; k < pe; ++k) {
            R* ck = col(k);
            int piv = k;
            R best = R(-1);
            int first = k;
#if defined(__AVX2__) && defined(__FMA__) && !defined(_MSC_VER)
            if constexpr (std::is_same_v<R, float>) {
                // Reduce magnitudes together with their row indices. Strict
                // comparisons and the row-index tie break keep the first
                // maximum, including when equal pivots lie in different lanes.
                auto peak = _mm256_set1_ps(-1.0f);
                auto pos = _mm256_set1_epi32(k);
                auto rid = _mm256_add_epi32(pos, _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
                int i = k;
                for (; i + 8 <= n; i += 8) {
                    const auto re = _mm256_loadu_ps(ck + i), im = _mm256_loadu_ps(ck + ld + i);
                    const auto mag = _mm256_fmadd_ps(re, re, _mm256_mul_ps(im, im));
                    const auto take = _mm256_cmp_ps(mag, peak, _CMP_GT_OQ);
                    pos = _mm256_castps_si256(
                        _mm256_blendv_ps(_mm256_castsi256_ps(pos), _mm256_castsi256_ps(rid), take));
                    peak = _mm256_max_ps(mag, peak);
                    rid = _mm256_add_epi32(rid, _mm256_set1_epi32(8));
                }
                alignas(32) float mag8[8];
                alignas(32) int pos8[8];
                _mm256_store_ps(mag8, peak);
                _mm256_store_si256(reinterpret_cast<__m256i*>(pos8), pos);
                for (int q = 0; q < 8; ++q) {
                    if (mag8[q] > best || (mag8[q] == best && pos8[q] < piv)) {
                        best = mag8[q];
                        piv = pos8[q];
                    }
                }
                first = i;
            }
#endif
            for (int i = first; i < n; ++i) {
                const R mag = ck[i] * ck[i] + ck[ld + i] * ck[ld + i];
                if (mag > best) {
                    best = mag;
                    piv = i;
                }
            }
            if (piv != k) {
                swaps[touched++] = {k, piv};
                swap_rows(p, pe, k, piv);
                std::swap(perm[k], perm[piv]);
            }
            if (!(best > R(1e-30))) {
                ok = false;
                ck[k] = R(1e-15);
                ck[ld + k] = R(0);
                best = R(1e-30);
            }
            const R dr = ck[k] / best;
            const R di = -ck[ld + k] / best;
            for (int i = k + 1; i < n; ++i) {
                const R re = ck[i] * dr - ck[ld + i] * di;
                const R im = ck[i] * di + ck[ld + i] * dr;
                ck[i] = re;
                ck[ld + i] = im;
            }
            for (int j = k + 1; j < pe; ++j) {
                R* cj = col(j);
                const R xr = -cj[k];
                const R xi = -cj[ld + k];
                split_axpy_columns<1>(nrow - (k + 1), ck + k + 1, ld, &xr, &xi, cj + k + 1,
                                      cj + ld + k + 1);
            }
        }
        // Outside the panel each column is independent. Visit it just
        // once and replay only the actual swaps in their original order.
        if (touched) {
            for (int j = 0; j < n; ++j) {
                if (j >= p && j < pe) continue;
                R* c = col(j);
                for (int t = 0; t < touched; ++t) {
                    const auto [left, right] = swaps[t];
                    std::swap(c[left], c[right]);
                    std::swap(c[ld + left], c[ld + right]);
                }
            }
        }

        // Invert the unit lower triangle in place (strictly lower part), column by column
        for (int j = pe - 1; j >= p; --j) {
            // Column j of L^{-1}: -Linv(j+1:, j+1:) * L(j+1:, j)
            R* cj = col(j);
            const int len = pe - j - 1;
            for (int i = 0; i < len; ++i) {
                tr[i] = -cj[j + 1 + i];
                ti[i] = -cj[ld + j + 1 + i];
                cj[j + 1 + i] = tr[i];
                cj[ld + j + 1 + i] = ti[i];
            }
            for (int c = 0; c + 1 < len; ++c) {
                const R* cc = col(j + 1 + c) + j + 2 + c;
                split_axpy_columns<1>(len - c - 1, cc, ld, &tr[c], &ti[c], cj + j + 2 + c,
                                      cj + ld + j + 2 + c);
            }
        }
        // Invert the upper triangle in place (diagonal included)
        for (int j = p; j < pe; ++j) {
            R* cj = col(j);
            const R mag = cj[j] * cj[j] + cj[ld + j] * cj[ld + j];
            const R dr = cj[j] / mag;
            const R di = -cj[ld + j] / mag;
            const int len = j - p;
            for (int i = 0; i < len; ++i) {
                const R ur = cj[p + i], ui = cj[ld + p + i];
                tr[i] = -(ur * dr - ui * di);
                ti[i] = -(ur * di + ui * dr);
                cj[p + i] = R(0);
                cj[ld + p + i] = R(0);
            }
            for (int c = 0; c < len; ++c) {
                split_axpy_columns<1>(c + 1, col(p + c) + p, ld, &tr[c], &ti[c], cj + p,
                                      cj + ld + p);
            }
            cj[j] = dr;
            cj[ld + j] = di;
        }

        // U12 = L11^{-1} A12, then trailing update A22 -= L21 * U12
        int start = pe;
#if defined(__AVX2__) && defined(__FMA__) && !defined(_MSC_VER)
        if constexpr (std::is_same_v<R, float>) {
            for (; start + 3 <= n; start += 3) {
                R* cj = col(start);
                split_apply_diagonal<true, 3>(kSplitBlock, col(p) + p, ld, cj + p, cj + ld + p);
            }
        }
#endif
        for (int j = start; j < n; ++j) {
            R* cj = col(j);
            split_apply_diagonal<true>(pb, col(p) + p, ld, cj + p, cj + ld + p);
        }
        if (pe < n) {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
            if constexpr (std::is_same_v<R, float>) {
                if (n - pe >= 64 && try_schur_panel(nrow - pe, n - pe, col(p) + pe, col(pe) + p,
                                                    col(pe) + pe, ld, p, parity_span))
                    continue;
                subtract_lu_panel(nrow - pe, n - pe, col(p) + pe, col(pe) + p, col(pe) + pe, ld);
                continue;
            }
#endif
            split_gemm(nrow - pe, n - pe, pb, col(p) + pe, ld, col(pe) + p, ld, col(pe) + pe, ld,
                       R(-1));
        }
    }
    return ok;
}

// Packing small matrices costs more than streaming can save.
inline constexpr int kSchurMinDimension = 256;

// A group of four columns straddling a parity break stays uncompressed.
inline std::uint32_t schur_pair_lanes(std::uint32_t rows, std::uint32_t cols, int j) noexcept {
    const auto pattern = (cols >> j) & 15U;
    // A set bit selects the second member of a column pair.
    if (pattern == 0b1010U) return rows;
    if (pattern == 0b0101U) return ~rows;
    return 0;
}

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
inline __m256 schur_lane_mask(std::uint32_t bits, int h) noexcept {
    // Shift bit h+t to the sign bit inspected by blendv in lane t.
    const auto lanes = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    const auto v = _mm256_set1_epi32(static_cast<int>(bits >> h));
    return _mm256_castsi256_ps(_mm256_sllv_epi32(v, lanes));
}
#endif

// GCC 10 in manylinux2014 has no std::bit_cast. Copy the representation
// without type punning or floating-point conversion, including signed zeros.
template <typename To, typename From> inline To schur_bits(const From& src) noexcept {
    static_assert(sizeof(To) == sizeof(From));
    static_assert(std::is_trivially_copyable_v<To> && std::is_trivially_copyable_v<From>);
    To dst;
    std::memcpy(&dst, &src, sizeof(dst));
    return dst;
}

// Try combining two adjacent columns of a split-complex block. This is
// lossless only if the omitted lanes are exact zeros. In a lower block
// also require bit 30 of each retained float to be free (|L| < 2 for
// finite entries), and use it to store the omitted zero's sign. Upper
// blocks may have large entries, so require +0 in every omitted lane.
// Encoded words are moved as bits and decoded before any arithmetic.
template <bool Lower>
bool try_pair_schur_tile(const float* a, std::size_t ld, std::byte*& dst, std::uint32_t rows,
                         std::uint32_t cols) noexcept {
    static_assert(kSplitBlock == 32);
    for (int j = 0; j < 32; j += 2) {
        const auto lanes = schur_pair_lanes(rows, cols, j & ~3);
        if (lanes == 0) {
            for (int c = 0; c < 4; ++c) {
                std::memcpy(dst, a + (2 * j + c) * ld, 32 * sizeof(float));
                dst += 32 * sizeof(float);
            }
            continue;
        }
        for (int c = 0; c < 2; ++c) {
            const auto* x = a + (2 * j + c) * ld;
            const auto* y = x + 2 * ld;
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
            const auto no_sign = _mm256_set1_epi32(0x7fffffff);
            const auto high = _mm256_set1_epi32(0x40000000);
            for (int h = 0; h < 32; h += 8) {
                const auto a0 = _mm256_loadu_ps(x + h);
                const auto a1 = _mm256_loadu_ps(y + h);
                const auto mask = schur_lane_mask(lanes, h);
                auto value = _mm256_castps_si256(_mm256_blendv_ps(a0, a1, mask));
                const auto zero = _mm256_castps_si256(_mm256_blendv_ps(a1, a0, mask));
                if constexpr (Lower) {
                    if (!_mm256_testz_si256(zero, no_sign) || !_mm256_testz_si256(value, high))
                        return false;
                    value = _mm256_or_si256(value, _mm256_srli_epi32(zero, 1));
                } else if (!_mm256_testz_si256(zero, zero)) {
                    return false;
                }
                std::memcpy(dst, &value, sizeof(value));
                dst += sizeof(value);
            }
#else
            for (int h = 0; h < 32; ++h) {
                auto v = schur_bits<std::uint32_t>(((lanes >> h) & 1U) ? y[h] : x[h]);
                const auto z = schur_bits<std::uint32_t>(((lanes >> h) & 1U) ? x[h] : y[h]);
                if constexpr (Lower) {
                    if ((z & 0x7fffffffU) || (v & 0x40000000U)) return false;
                    v |= z >> 1;
                } else if (z != 0) {
                    return false;
                }
                std::memcpy(dst, &v, sizeof(v));
                dst += sizeof(v);
            }
#endif
        }
    }
    return true;
}

// Both buffers span split_size(n,n) floats. Store diagonal panels first,
// then the two triangles in solve order. Short tiles and the first block
// row (where U can contain signed zeros) use ordinary split columns.
// Decide the format from the actual factors, including any row swaps.
// If any lane fails the bit checks, redo both triangles uncompressed.
// The original LU remains intact until the entire pass succeeds.
inline bool pack_schur(int n, float* lu, std::size_t ld, void* workspace,
                       int parity_span = 0) noexcept {
    if (n <= 0) return false;
    const int rows = static_cast<int>(ld);
    auto* const start = static_cast<std::byte*>(workspace);
    auto* dst = start;
    const auto append = [&](int p, int first, int end, bool paired) {
        const int pb = std::min(kSplitBlock, n - p);
        const float* panel = lu + 2 * static_cast<std::size_t>(p) * ld;
        for (int i = first; i < end; i += kSplitBlock) {
            const int height = std::min(kSplitBlock, end - i);
            if (paired && i > 0 && height == kSplitBlock && pb == kSplitBlock) {
                const auto r = schur_parities(i, parity_span);
                const auto c = schur_parities(p, parity_span);
                const bool ok = i > p ? try_pair_schur_tile<true>(panel + i, ld, dst, r, c)
                                      : try_pair_schur_tile<false>(panel + i, ld, dst, r, c);
                if (!ok) return false;
            } else {
                const auto bytes = static_cast<std::size_t>(height) * sizeof(float);
                for (int j = 0; j < 2 * pb; ++j) {
                    std::memcpy(dst, panel + static_cast<std::size_t>(j) * ld + i, bytes);
                    dst += bytes;
                }
            }
        }
        return true;
    };
    for (int p = 0; p < n; p += kSplitBlock)
        append(p, p, std::min(rows, p + kSplitBlock), false);

    auto* const diagonal_end = dst;
    const auto triangles = [&](bool paired) {
        dst = diagonal_end;
        for (int p = 0; p < n; p += kSplitBlock)
            if (!append(p, p + kSplitBlock, rows, paired)) return false;
        for (int p = (n - 1) / kSplitBlock * kSplitBlock; p >= 0; p -= kSplitBlock)
            if (!append(p, 0, p, paired)) return false;
        return true;
    };
    const bool paired = parity_span >= 4 && triangles(true);
    if (!paired) triangles(false);
    std::memcpy(lu, start, static_cast<std::size_t>(dst - start));
    return paired;
}

// Reconstruct eight rows of four columns at a time in registers. Use
// exactly the same four-column complex product as ordinary packed tiles.
// Even spans have a fixed mask and no breaks within a group of four.
template <bool Lower, bool Even>
inline const float* apply_paired_schur_tile(const float* OPENLBM_RESTRICT data, const float* tr,
                                            const float* ti, float* OPENLBM_RESTRICT yr,
                                            float* OPENLBM_RESTRICT yi,
                                            [[maybe_unused]] const float* end, std::uint32_t rows,
                                            std::uint32_t cols) noexcept {
    constexpr int stride = 4 * kSplitBlock;
    for (int j = 0; j < kSplitBlock; j += 4) {
        const auto lanes = Even ? 0xaaaaaaaaU : schur_pair_lanes(rows, cols, j);
        if (!lanes) {
            split_axpy_columns<4>(32, data, 32, tr + j, ti + j, yr, yi);
            data += 2 * stride;
            continue;
        }
#if defined(__GNUC__)
        constexpr int ahead = 1024;
        if (end - data >= ahead + stride)
            for (int g = 0; g < stride; g += 16)
                __builtin_prefetch(data + ahead + g);
#endif
        for (int t = 0; t < 32; t += 8) {
            alignas(32) float full[8 * 8];
            for (int c = 0; c < 4; ++c) {
                const float* src = data + 32 * c + t;
                // c indexes real and imaginary components of two pairs.
                const int pair = c / 2, component = c % 2;
                float* even = full + 8 * (4 * pair + component);
                float* odd = even + 16;
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
                const auto mask8 = schur_lane_mask(lanes, t);
                const auto v = _mm256_loadu_ps(src);
                auto a = v, z = _mm256_setzero_ps();
                if constexpr (Lower) {
                    // 2.0f has only bit 30 set in IEEE binary32.
                    a = _mm256_andnot_ps(_mm256_set1_ps(2.0F), v);
                    z = _mm256_and_ps(_mm256_set1_ps(-0.F), _mm256_castsi256_ps(_mm256_slli_epi32(
                                                                _mm256_castps_si256(v), 1)));
                }
                _mm256_store_ps(
                    even, (Even ? _mm256_blend_ps(a, z, 0xaa) : _mm256_blendv_ps(a, z, mask8)));
                _mm256_store_ps(
                    odd, (Even ? _mm256_blend_ps(z, a, 0xaa) : _mm256_blendv_ps(z, a, mask8)));
#else
                for (int u = 0; u < 8; ++u) {
                    const auto v = schur_bits<std::uint32_t>(src[u]);
                    const float a = schur_bits<float>(Lower ? v & ~0x40000000U : v);
                    const float z = schur_bits<float>(Lower ? (v << 1) & 0x80000000U : 0U);
                    const bool swap = (lanes >> (t + u)) & 1U;
                    even[u] = swap ? z : a;
                    odd[u] = swap ? a : z;
                }
#endif
            }
            split_axpy_columns<4>(8, full, 8, tr + j, ti + j, yr + t, yi + t);
        }
        data += stride;
    }
    return data;
}

// Solve A x = b with factors from split_lu_factor, optionally passed through
// pack_schur. RHS and workspace each have split_ld(n) entries per component
// and must not alias. Packed factors use exactly ld = split_ld(n).
// Pass the same span used by pack_schur if and only if it returned true.
template <bool Packed = false, typename R>
void split_lu_solve(int n, const R* a, std::size_t ld, const int* perm, R* OPENLBM_RESTRICT br,
                    R* OPENLBM_RESTRICT bi, R* OPENLBM_RESTRICT xr, R* OPENLBM_RESTRICT xi,
                    [[maybe_unused]] int parity_span = 0) noexcept {
    if (n <= 0) return;
    const int rows = static_cast<int>(ld);
    for (int i = 0; i < n; ++i) {
        xr[i] = br[perm[i]];
        xi[i] = bi[perm[i]];
    }
    for (int i = n; i < rows; ++i)
        xr[i] = xi[i] = R(0);

    const int last = (n - 1) / kSplitBlock * kSplitBlock;
    const R* data = a;
    // Skip the diagonal panels, including padding rows of the final panel.
    if constexpr (Packed)
        data +=
            2 * static_cast<std::size_t>(last) * kSplitBlock + 2 * (n - last) * split_ld(n - last);
    const auto panel = [&]<bool Lower>(int p) {
        const int pb = std::min(n - p, kSplitBlock);
        const auto diag_ld = Packed ? static_cast<std::size_t>(split_ld(pb)) : ld;
        const R* diagonal = Packed ? a + 2 * static_cast<std::size_t>(p) * kSplitBlock
                                   : a + 2 * static_cast<std::size_t>(p) * ld + p;
        split_apply_diagonal<Lower>(pb, diagonal, diag_ld, xr + p, xi + p);
        const int first = Lower ? p + pb : 0;
        const int end = Lower ? rows : p;
        if (first >= end || first >= n) return;
        if constexpr (Packed) {
            // Negate each solved entry once before streaming through the tiles.
            // This also keeps a constant -1 out of contracted complex products.
            R tr[kSplitBlock], ti[kSplitBlock];
            for (int j = 0; j < pb; ++j) {
                tr[j] = -xr[p + j];
                ti[j] = -xi[p + j];
            }
            int i = first;
            for (; i + kSplitBlock <= end; i += kSplitBlock) {
                if constexpr (std::is_same_v<R, float>) {
                    if (parity_span && pb == kSplitBlock && i > 0) {
                        const float* end_data = a + 2 * ld * n;
                        if (parity_span & 1) {
                            data = apply_paired_schur_tile<Lower, false>(
                                data, tr, ti, xr + i, xi + i, end_data,
                                schur_parities(i, parity_span), schur_parities(p, parity_span));
                        } else {
                            data = apply_paired_schur_tile<Lower, true>(data, tr, ti, xr + i,
                                                                        xi + i, end_data, 0, 0);
                        }
                        continue;
                    }
                }
                split_gemv<R, true>(kSplitBlock, pb, data, kSplitBlock, tr, ti, xr + i, xi + i,
                                    R(1), a + 2 * ld * n);
                data += 2 * kSplitBlock * pb;
            }
            if (i < end) {
                split_gemv(end - i, pb, data, end - i, tr, ti, xr + i, xi + i, R(1));
                data += 2 * (end - i) * pb;
            }
        } else {
            split_gemv(end - first, pb, a + 2 * static_cast<std::size_t>(p) * ld + first, ld,
                       xr + p, xi + p, xr + first, xi + first, R(-1));
        }
    };
    for (int p = 0; p < n; p += kSplitBlock)
        panel.template operator()<true>(p);
    for (int p = last; p >= 0; p -= kSplitBlock)
        panel.template operator()<false>(p);
    std::copy_n(xr, n, br);
    std::copy_n(xi, n, bi);
}

// inv = A^{-1} from the factors of A; inv has the storage layout of A.
template <typename R>
void split_lu_inverse(int n, const R* a, std::size_t ld, const int* perm, R* inv,
                      R* work) noexcept {
    std::fill_n(inv, 2 * ld * static_cast<std::size_t>(n), R(0));
    for (int j = 0; j < n; ++j) {
        R* cj = inv + 2 * static_cast<std::size_t>(j) * ld;
        cj[j] = R(1);
        split_lu_solve(n, a, ld, perm, cj, cj + ld, work, work + ld);
    }
}

#ifdef OPENLBM_KERNEL_NAMESPACE
} // namespace openlbm::kernels::OPENLBM_KERNEL_NAMESPACE
#else
} // namespace openlbm::detail
#endif

#endif // OPENLBM_SPLIT_COMPLEX_DENSE_HPP
