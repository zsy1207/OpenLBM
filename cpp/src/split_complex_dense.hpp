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
template <typename R>
inline void split_gemv(int rows, int cols, const R* a, std::size_t ld, const R* xr, const R* xi,
                       R* yr, R* yi, R sign = R(1)) noexcept {
    int j = 0;
    for (; j + 4 <= cols; j += 4) {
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

// In-place LU with partial pivoting: P A = L U, perm[i] = source row of row i.
// Each kSplitBlock diagonal block of L and U is replaced by its inverse, so that solves
// reduce to matrix-vector products. Returns false if a pivot vanished or was not finite
// (tiny pivots are replaced to keep the factors usable as an approximate inverse).
template <typename R> bool split_lu_factor(int n, R* a, std::size_t ld, int* perm) noexcept {
    const auto col = [&](int j) noexcept { return a + 2 * static_cast<std::size_t>(j) * ld; };
    const auto swap_rows = [&](int j0, int j1, int p, int q) noexcept {
        for (int j = j0; j < j1; ++j) {
            R* c = col(j);
            std::swap(c[p], c[q]);
            std::swap(c[ld + p], c[ld + q]);
        }
    };
    bool ok = true;
    int swaps[kSplitBlock];
    R tr[kSplitBlock], ti[kSplitBlock];
    const int nrow = static_cast<int>(ld);
    for (int i = 0; i < n; ++i)
        perm[i] = i;

    for (int p = 0; p < n; p += kSplitBlock) {
        const int pb = std::min(kSplitBlock, n - p);
        const int pe = p + pb;

        // Unblocked panel factorization
        for (int k = p; k < pe; ++k) {
            R* ck = col(k);
            int piv = k;
            R best = R(-1);
            for (int i = k; i < n; ++i) {
                const R mag = ck[i] * ck[i] + ck[ld + i] * ck[ld + i];
                if (mag > best) {
                    best = mag;
                    piv = i;
                }
            }
            swaps[k - p] = piv;
            if (piv != k) {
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
        for (int k = p; k < pe; ++k) {
            const int piv = swaps[k - p];
            if (piv == k) continue;
            swap_rows(0, p, k, piv);
            swap_rows(pe, n, k, piv);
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
        for (int j = pe; j < n; ++j) {
            R* cj = col(j);
            for (int i = 0; i < pb; ++i) {
                tr[i] = cj[p + i];
                ti[i] = cj[ld + p + i];
            }
            for (int c = 0; c + 1 < pb; ++c) {
                split_axpy_columns<1>(pb - c - 1, col(p + c) + p + c + 1, ld, &tr[c], &ti[c],
                                      cj + p + c + 1, cj + ld + p + c + 1);
            }
        }
        if (pe < n) {
            split_gemm(nrow - pe, n - pe, pb, col(p) + pe, ld, col(pe) + p, ld, col(pe) + pe, ld,
                       R(-1));
        }
    }
    return ok;
}

// Solve A x = b with factors from split_lu_factor. x and work (each split_ld(n) long per
// component) must not alias; b is given in and the solution returned through (br, bi).
template <typename R>
void split_lu_solve(int n, const R* a, std::size_t ld, const int* perm, R* OPENLBM_RESTRICT br,
                    R* OPENLBM_RESTRICT bi, R* OPENLBM_RESTRICT xr,
                    R* OPENLBM_RESTRICT xi) noexcept {
    const auto col = [&](int j) noexcept { return a + 2 * static_cast<std::size_t>(j) * ld; };
    const int nrow = static_cast<int>(ld);
    for (int i = 0; i < n; ++i) {
        xr[i] = br[perm[i]];
        xi[i] = bi[perm[i]];
    }
    for (int i = n; i < nrow; ++i)
        xr[i] = xi[i] = R(0);

    R tr[kSplitBlock], ti[kSplitBlock];
    for (int p = 0; p < n; p += kSplitBlock) {
        const int pb = std::min(kSplitBlock, n - p);
        std::copy_n(xr + p, pb, tr);
        std::copy_n(xi + p, pb, ti);
        for (int c = 0; c + 1 < pb; ++c) {
            split_axpy_columns<1>(pb - c - 1, col(p + c) + p + c + 1, ld, &tr[c], &ti[c],
                                  xr + p + c + 1, xi + p + c + 1);
        }
        const int pe = p + pb;
        if (pe < n) {
            split_gemv(nrow - pe, pb, col(p) + pe, ld, xr + p, xi + p, xr + pe, xi + pe, R(-1));
        }
    }
    for (int p = (n - 1) / kSplitBlock * kSplitBlock; p >= 0; p -= kSplitBlock) {
        const int pb = std::min(kSplitBlock, n - p);
        std::copy_n(xr + p, pb, tr);
        std::copy_n(xi + p, pb, ti);
        std::fill_n(xr + p, pb, R(0));
        std::fill_n(xi + p, pb, R(0));
        for (int c = 0; c < pb; ++c) {
            split_axpy_columns<1>(c + 1, col(p + c) + p, ld, &tr[c], &ti[c], xr + p, xi + p);
        }
        if (p > 0) {
            split_gemv(p, pb, col(p), ld, xr + p, xi + p, xr, xi, R(-1));
        }
    }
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
