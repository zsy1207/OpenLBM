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
#include <limits>
#include <type_traits>
#include <utility>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#endif

#include "openlbm/portability.hpp"

#if !defined(OPENLBM_PORTABLE_BASELINE_TU) && defined(__AVX2__) &&                                 \
    (defined(__F16C__) || defined(_MSC_VER)) &&                                                    \
    (!defined(OPENLBM_ENABLE_AVX2_DISPATCH) || defined(OPENLBM_ZONAL_F16C_TU))
#include <immintrin.h>
#define OPENLBM_DETAIL_HAS_AVX2_F16C 1
#else
#define OPENLBM_DETAIL_HAS_AVX2_F16C 0
#endif

#if defined(OPENLBM_ENABLE_AVX2_DISPATCH) && !defined(OPENLBM_ZONAL_F16C_TU) &&                    \
    OPENLBM_DETAIL_HAS_AVX2_F16C
#error "Optional F16C intrinsics must remain confined to OPENLBM_ZONAL_F16C_TU"
#endif

#if defined(OPENLBM_ZONAL_F16C_TU) && !OPENLBM_DETAIL_HAS_AVX2_F16C
#error "OPENLBM_ZONAL_F16C_TU requires AVX2+F16C code generation"
#endif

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

// Byte size of the compact mixed-precision Schur LU layout for an n x n matrix:
//   [scale_L: n floats][scale_U: n floats]
//   [diag blocks (L11^{-1}, U11^{-1}) in FP32: sum_p 2 * pb^2 floats]
//   [L off-diagonal panels in FP16, forward block order: sum_p 2 * (nrow - pe) * pb uint16_t]
//   [U off-diagonal panels in FP16, reverse block order: sum_p 2 * p * pb uint16_t]
constexpr std::size_t split_lu_fp16_bytes(int n) noexcept {
    if (n <= 0) return 0;
    const std::size_t N = static_cast<std::size_t>(n);
    const std::size_t nrow = static_cast<std::size_t>(split_ld(n));
    const std::size_t blk = static_cast<std::size_t>(kSplitBlock);
    const std::size_t nfull = N / blk;
    const std::size_t rem = N % blk;
    const std::size_t sum_pb2 = nfull * blk * blk + rem * rem;
    const std::size_t scale_bytes = 2 * N * sizeof(float);
    const std::size_t diag_bytes = 2 * sum_pb2 * sizeof(float);
    const std::size_t offdiag_bytes = 2 * (nrow * N - sum_pb2) * sizeof(std::uint16_t);
    return scale_bytes + diag_bytes + offdiag_bytes;
}

// Portable IEEE-754 binary32 -> binary16 conversion (round-to-nearest-even).
inline std::uint16_t float_to_fp16(float value) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &value, sizeof(u));
    const std::uint16_t sign = static_cast<std::uint16_t>((u >> 16) & 0x8000u);
    const std::uint32_t exp = (u >> 23) & 0xFFu;
    const std::uint32_t mant = u & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0u) {
            return static_cast<std::uint16_t>(sign | 0x7E00u | (mant >> 13));
        }
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    int h_exp = static_cast<int>(exp) - 127 + 15;
    if (h_exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    if (h_exp <= 0) {
        if (h_exp < -10) {
            return sign;
        }
        const std::uint32_t sig = mant | 0x00800000u;
        const int shift = 14 - h_exp;
        const std::uint32_t half = std::uint32_t{1} << (shift - 1);
        const std::uint32_t lsb = (sig >> shift) & 1u;
        const std::uint32_t h_mant = (sig + (half - 1u) + lsb) >> shift;
        return static_cast<std::uint16_t>(sign | h_mant);
    }
    const std::uint32_t lsb = (mant >> 13) & 1u;
    std::uint32_t rounded = mant + 0x0FFFu + lsb;
    if ((rounded & 0x00800000u) != 0u) {
        rounded = 0u;
        ++h_exp;
        if (h_exp >= 31) {
            return static_cast<std::uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(h_exp) << 10) |
                                      (rounded >> 13));
}

// Portable IEEE-754 binary16 -> binary32 conversion (exact).
inline float fp16_to_float(std::uint16_t bits) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    const std::uint32_t exp = (bits >> 10) & 0x1Fu;
    std::uint32_t mant = bits & 0x03FFu;
    std::uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            std::uint32_t f_exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --f_exp;
            }
            mant &= 0x03FFu;
            u = sign | (f_exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

} // namespace openlbm::detail

#ifdef OPENLBM_KERNEL_NAMESPACE
namespace openlbm::kernels::OPENLBM_KERNEL_NAMESPACE {
namespace {
using openlbm::detail::float_to_fp16;
using openlbm::detail::fp16_to_float;
using openlbm::detail::kSplitBlock;
using openlbm::detail::kSplitPad;
using openlbm::detail::kSplitRowTile;
using openlbm::detail::split_ld;
using openlbm::detail::split_lu_fp16_bytes;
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

// Pack one complex column of length len into scaled IEEE-754 FP16.
// Returns the exact power-of-two FP32 scale factor such that true_val ~= scale * fp16_val.
inline float split_pack_fp16_column(int len, const float* OPENLBM_RESTRICT src_re,
                                    const float* OPENLBM_RESTRICT src_im,
                                    std::uint16_t* OPENLBM_RESTRICT dst_re,
                                    std::uint16_t* OPENLBM_RESTRICT dst_im) noexcept {
    float max_abs = 0.0f;
    bool all_finite = true;
    int scan_i = 0;
#if OPENLBM_DETAIL_HAS_AVX2_F16C
    {
        const __m256 sign_mask = _mm256_set1_ps(-0.0f);
        const __m256 vinf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
        __m256 vmax = _mm256_setzero_ps();
        __m256 vbad = _mm256_setzero_ps();
        for (; scan_i + 8 <= len; scan_i += 8) {
            const __m256 vr = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src_re + scan_i));
            const __m256 vi = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src_im + scan_i));
            const __m256 vpair = _mm256_max_ps(vr, vi);
            vmax = _mm256_max_ps(vmax, vpair);
            vbad = _mm256_or_ps(vbad, _mm256_cmp_ps(vr, vinf, _CMP_NLT_UQ));
            vbad = _mm256_or_ps(vbad, _mm256_cmp_ps(vi, vinf, _CMP_NLT_UQ));
        }
        if (_mm256_movemask_ps(vbad) != 0) {
            all_finite = false;
            // Re-scan cleanly for finite max_abs if any non-finite element appeared
            scan_i = 0;
            max_abs = 0.0f;
        } else {
            const __m128 hi = _mm256_extractf128_ps(vmax, 1);
            const __m128 lo = _mm256_castps256_ps128(vmax);
            __m128 m4 = _mm_max_ps(lo, hi);
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            max_abs = _mm_cvtss_f32(m4);
        }
    }
#endif
    for (; scan_i < len; ++scan_i) {
        const float r = src_re[scan_i];
        const float im = src_im[scan_i];
        if (std::isfinite(r)) {
            max_abs = std::max(max_abs, std::abs(r));
        } else {
            all_finite = false;
        }
        if (std::isfinite(im)) {
            max_abs = std::max(max_abs, std::abs(im));
        } else {
            all_finite = false;
        }
    }
    if (!(max_abs > 0.0f)) {
        std::fill_n(dst_re, len, std::uint16_t{0});
        std::fill_n(dst_im, len, std::uint16_t{0});
        return 0.0f;
    }
    int exp = 0;
    static_cast<void>(std::frexp(max_abs, &exp));
    // Map max_abs into [16384, 32768) (safely below FP16 max 65504) using an exact power-of-two
    // scale in [2^-126, 2^127] so scaling introduces zero mantissa rounding and never overflows.
    const int scale_exp = std::clamp(exp - 15, -126, 127);
    const float scale = std::ldexp(1.0f, scale_exp);
#if OPENLBM_DETAIL_HAS_AVX2_F16C
    if (all_finite && scale_exp >= -111) {
        const float inv_scale = std::ldexp(1.0f, -scale_exp);
        const __m256 vinv = _mm256_set1_ps(inv_scale);
        int i = 0;
        for (; i + 8 <= len; i += 8) {
            const __m256 vr = _mm256_mul_ps(_mm256_loadu_ps(src_re + i), vinv);
            const __m256 vi = _mm256_mul_ps(_mm256_loadu_ps(src_im + i), vinv);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_re + i),
                             _mm256_cvtps_ph(vr, _MM_FROUND_TO_NEAREST_INT));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_im + i),
                             _mm256_cvtps_ph(vi, _MM_FROUND_TO_NEAREST_INT));
        }
        for (; i < len; ++i) {
            dst_re[i] = float_to_fp16(src_re[i] * inv_scale);
            dst_im[i] = float_to_fp16(src_im[i] * inv_scale);
        }
        return scale;
    }
#endif
    const double inv_scale_d = std::ldexp(1.0, -scale_exp);
    if (all_finite) {
        for (int i = 0; i < len; ++i) {
            dst_re[i] =
                float_to_fp16(static_cast<float>(static_cast<double>(src_re[i]) * inv_scale_d));
            dst_im[i] =
                float_to_fp16(static_cast<float>(static_cast<double>(src_im[i]) * inv_scale_d));
        }
    } else {
        for (int i = 0; i < len; ++i) {
            const double r = std::isfinite(src_re[i]) ? static_cast<double>(src_re[i]) : 0.0;
            const double im = std::isfinite(src_im[i]) ? static_cast<double>(src_im[i]) : 0.0;
            dst_re[i] = float_to_fp16(static_cast<float>(r * inv_scale_d));
            dst_im[i] = float_to_fp16(static_cast<float>(im * inv_scale_d));
        }
    }
    return scale;
}

// Pack FP32 LU factors produced by split_lu_factor into the compact mixed-precision layout:
// diagonal kSplitBlock inverse blocks (L11^{-1}, U11^{-1}) stay in FP32, while off-diagonal
// L and U panels are stored in per-column scaled IEEE-754 FP16.
inline void split_lu_pack_fp16(int n, const float* a, std::size_t ld, unsigned char* dst) noexcept {
    if (n <= 0) return;
    const auto col = [&](int j) noexcept { return a + 2 * static_cast<std::size_t>(j) * ld; };
    const int nrow = static_cast<int>(ld);
    const std::size_t N = static_cast<std::size_t>(n);
    const std::size_t blk = static_cast<std::size_t>(kSplitBlock);
    const std::size_t nfull = N / blk;
    const std::size_t rem = N % blk;
    const std::size_t sum_pb2 = nfull * blk * blk + rem * rem;

    float* scale_L = reinterpret_cast<float*>(dst);
    float* scale_U = scale_L + N;
    float* diag_ptr = scale_U + N;
    std::uint16_t* l_ptr = reinterpret_cast<std::uint16_t*>(diag_ptr + 2 * sum_pb2);

    std::size_t l_total_u16 = 0;
    for (int p = 0; p < n; p += kSplitBlock) {
        const int pb = std::min(kSplitBlock, n - p);
        const int pe = p + pb;
        if (pe < n) {
            l_total_u16 += 2 * static_cast<std::size_t>(nrow - pe) * static_cast<std::size_t>(pb);
        }
    }
    std::uint16_t* u_ptr = l_ptr + l_total_u16;

    // Forward pass: pack FP32 diagonal blocks and FP16 L off-diagonal panels
    for (int p = 0; p < n; p += kSplitBlock) {
        const int pb = std::min(kSplitBlock, n - p);
        const int pe = p + pb;
        const std::size_t pbs = static_cast<std::size_t>(pb);
        for (int c = 0; c < pb; ++c) {
            const float* src = col(p + c);
            float* dcol = diag_ptr + 2 * static_cast<std::size_t>(c) * pbs;
            std::copy_n(src + p, pb, dcol);
            std::copy_n(src + ld + p, pb, dcol + pbs);
        }
        diag_ptr += 2 * pbs * pbs;

        if (pe < n) {
            const int l_rows = nrow - pe;
            const std::size_t l_ld = static_cast<std::size_t>(l_rows);
            for (int c = 0; c < pb; ++c) {
                const float* src = col(p + c);
                std::uint16_t* dst_col = l_ptr + 2 * static_cast<std::size_t>(c) * l_ld;
                scale_L[p + c] = split_pack_fp16_column(l_rows, src + pe, src + ld + pe, dst_col,
                                                        dst_col + l_ld);
            }
            l_ptr += 2 * l_ld * pbs;
        } else {
            for (int c = 0; c < pb; ++c) {
                scale_L[p + c] = 0.0f;
            }
        }
    }

    // Reverse pass: pack FP16 U off-diagonal panels in backward-solve order
    for (int p = (n - 1) / kSplitBlock * kSplitBlock; p >= 0; p -= kSplitBlock) {
        const int pb = std::min(kSplitBlock, n - p);
        const std::size_t pbs = static_cast<std::size_t>(pb);
        if (p > 0) {
            const std::size_t u_ld = static_cast<std::size_t>(p);
            for (int c = 0; c < pb; ++c) {
                const float* src = col(p + c);
                std::uint16_t* dst_col = u_ptr + 2 * static_cast<std::size_t>(c) * u_ld;
                scale_U[p + c] = split_pack_fp16_column(p, src, src + ld, dst_col, dst_col + u_ld);
            }
            u_ptr += 2 * u_ld * pbs;
        } else {
            for (int c = 0; c < pb; ++c) {
                scale_U[p + c] = 0.0f;
            }
        }
    }
}

// y += A_fp16(:, 0:NC) * x with FP16 off-diagonal dequantization into FP32 registers.
template <int NC>
inline void split_axpy_columns_fp16(int len, const std::uint16_t* OPENLBM_RESTRICT a,
                                    std::size_t ld, const float* xr, const float* xi,
                                    float* OPENLBM_RESTRICT yr,
                                    float* OPENLBM_RESTRICT yi) noexcept {
    static_assert(NC == 1 || NC == 4);
    const std::uint16_t* OPENLBM_RESTRICT r0 = a;
    const std::uint16_t* OPENLBM_RESTRICT i0 = a + ld;
    const float xr0 = xr[0], xi0 = xi[0];
    if constexpr (NC == 1) {
        int t = 0;
#if OPENLBM_DETAIL_HAS_AVX2_F16C
        const __m256 vxr0 = _mm256_set1_ps(xr0);
        const __m256 vxi0 = _mm256_set1_ps(xi0);
        for (; t + 8 <= len; t += 8) {
            __m256 acc_r = _mm256_loadu_ps(yr + t);
            __m256 acc_i = _mm256_loadu_ps(yi + t);
            const __m256 ar0 =
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + t)));
            const __m256 ai0 =
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(i0 + t)));
            acc_r = _mm256_fmadd_ps(ar0, vxr0, acc_r);
            acc_i = _mm256_fmadd_ps(ar0, vxi0, acc_i);
            acc_r = _mm256_fnmadd_ps(ai0, vxi0, acc_r);
            acc_i = _mm256_fmadd_ps(ai0, vxr0, acc_i);
            _mm256_storeu_ps(yr + t, acc_r);
            _mm256_storeu_ps(yi + t, acc_i);
        }
#endif
        for (; t < len; ++t) {
            const float ar0 = fp16_to_float(r0[t]);
            const float ai0 = fp16_to_float(i0[t]);
            yr[t] += ar0 * xr0 - ai0 * xi0;
            yi[t] += ar0 * xi0 + ai0 * xr0;
        }
    } else {
        const std::uint16_t* OPENLBM_RESTRICT r1 = a + 2 * ld;
        const std::uint16_t* OPENLBM_RESTRICT i1 = a + 3 * ld;
        const std::uint16_t* OPENLBM_RESTRICT r2 = a + 4 * ld;
        const std::uint16_t* OPENLBM_RESTRICT i2 = a + 5 * ld;
        const std::uint16_t* OPENLBM_RESTRICT r3 = a + 6 * ld;
        const std::uint16_t* OPENLBM_RESTRICT i3 = a + 7 * ld;
        const float xr1 = xr[1], xi1 = xi[1], xr2 = xr[2], xi2 = xi[2], xr3 = xr[3], xi3 = xi[3];
        int t = 0;
#if OPENLBM_DETAIL_HAS_AVX2_F16C
        const __m256 vxr0 = _mm256_set1_ps(xr0), vxi0 = _mm256_set1_ps(xi0);
        const __m256 vxr1 = _mm256_set1_ps(xr1), vxi1 = _mm256_set1_ps(xi1);
        const __m256 vxr2 = _mm256_set1_ps(xr2), vxi2 = _mm256_set1_ps(xi2);
        const __m256 vxr3 = _mm256_set1_ps(xr3), vxi3 = _mm256_set1_ps(xi3);
        for (; t + 8 <= len; t += 8) {
            __m256 acc_r = _mm256_loadu_ps(yr + t);
            __m256 acc_i = _mm256_loadu_ps(yi + t);

            const __m256 ar0 =
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + t)));
            const __m256 ai0 =
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(i0 + t)));
            acc_r = _mm256_fmadd_ps(ar0, vxr0, acc_r);
            acc_i = _mm256_fmadd_ps(ar0, vxi0, acc_i);
            acc_r = _mm256_fnmadd_ps(ai0, vxi0, acc_r);
            acc_i = _mm256_fmadd_ps(ai0, vxr0, acc_i);

            const __m256 ar1 =
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + t)));
            const __m256 ai1 =
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(i1 + t)));
            acc_r = _mm256_fmadd_ps(ar1, vxr1, acc_r);
            acc_i = _mm256_fmadd_ps(ar1, vxi1, acc_i);
            acc_r = _mm256_fnmadd_ps(ai1, vxi1, acc_r);
            acc_i = _mm256_fmadd_ps(ai1, vxr1, acc_i);

            const __m256 ar2 =
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r2 + t)));
            const __m256 ai2 =
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(i2 + t)));
            acc_r = _mm256_fmadd_ps(ar2, vxr2, acc_r);
            acc_i = _mm256_fmadd_ps(ar2, vxi2, acc_i);
            acc_r = _mm256_fnmadd_ps(ai2, vxi2, acc_r);
            acc_i = _mm256_fmadd_ps(ai2, vxr2, acc_i);

            const __m256 ar3 =
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r3 + t)));
            const __m256 ai3 =
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(i3 + t)));
            acc_r = _mm256_fmadd_ps(ar3, vxr3, acc_r);
            acc_i = _mm256_fmadd_ps(ar3, vxi3, acc_i);
            acc_r = _mm256_fnmadd_ps(ai3, vxi3, acc_r);
            acc_i = _mm256_fmadd_ps(ai3, vxr3, acc_i);

            _mm256_storeu_ps(yr + t, acc_r);
            _mm256_storeu_ps(yi + t, acc_i);
        }
#endif
        for (; t < len; ++t) {
            const float ar0 = fp16_to_float(r0[t]), ai0 = fp16_to_float(i0[t]);
            const float ar1 = fp16_to_float(r1[t]), ai1 = fp16_to_float(i1[t]);
            const float ar2 = fp16_to_float(r2[t]), ai2 = fp16_to_float(i2[t]);
            const float ar3 = fp16_to_float(r3[t]), ai3 = fp16_to_float(i3[t]);
            yr[t] += ar0 * xr0 - ai0 * xi0 + ar1 * xr1 - ai1 * xi1 + ar2 * xr2 - ai2 * xi2 +
                     ar3 * xr3 - ai3 * xi3;
            yi[t] += ar0 * xi0 + ai0 * xr0 + ar1 * xi1 + ai1 * xr1 + ar2 * xi2 + ai2 * xr2 +
                     ar3 * xi3 + ai3 * xr3;
        }
    }
}

// y += sign * (A_fp16 * diag(col_scale)) * x
inline void split_gemv_fp16(int rows, int cols, const std::uint16_t* a, std::size_t ld,
                            const float* col_scale, const float* xr, const float* xi, float* yr,
                            float* yi, float sign = 1.0f) noexcept {
    int j = 0;
    for (; j + 4 <= cols; j += 4) {
        const float s0 = sign * col_scale[j];
        const float s1 = sign * col_scale[j + 1];
        const float s2 = sign * col_scale[j + 2];
        const float s3 = sign * col_scale[j + 3];
        const float cr[4] = {s0 * xr[j], s1 * xr[j + 1], s2 * xr[j + 2], s3 * xr[j + 3]};
        const float ci[4] = {s0 * xi[j], s1 * xi[j + 1], s2 * xi[j + 2], s3 * xi[j + 3]};
        split_axpy_columns_fp16<4>(rows, a + 2 * static_cast<std::size_t>(j) * ld, ld, cr, ci, yr,
                                   yi);
    }
    for (; j < cols; ++j) {
        const float sj = sign * col_scale[j];
        const float cr = sj * xr[j];
        const float ci = sj * xi[j];
        split_axpy_columns_fp16<1>(rows, a + 2 * static_cast<std::size_t>(j) * ld, ld, &cr, &ci, yr,
                                   yi);
    }
}

// Solve A x = b using compact mixed-precision factors from split_lu_pack_fp16.
inline void split_lu_solve_fp16(int n, const unsigned char* packed, const int* perm,
                                float* OPENLBM_RESTRICT br, float* OPENLBM_RESTRICT bi,
                                float* OPENLBM_RESTRICT xr, float* OPENLBM_RESTRICT xi) noexcept {
    if (n <= 0) return;
    const int nrow = split_ld(n);
    for (int i = 0; i < n; ++i) {
        xr[i] = br[perm[i]];
        xi[i] = bi[perm[i]];
    }
    for (int i = n; i < nrow; ++i)
        xr[i] = xi[i] = 0.0f;

    const std::size_t N = static_cast<std::size_t>(n);
    const std::size_t blk = static_cast<std::size_t>(kSplitBlock);
    const std::size_t nfull = N / blk;
    const std::size_t rem = N % blk;
    const std::size_t sum_pb2 = nfull * blk * blk + rem * rem;

    const float* scale_L = reinterpret_cast<const float*>(packed);
    const float* scale_U = scale_L + N;
    const float* diag_base = scale_U + N;
    const std::uint16_t* l_ptr = reinterpret_cast<const std::uint16_t*>(diag_base + 2 * sum_pb2);

    float tr[kSplitBlock], ti[kSplitBlock];
    const float* diag_ptr = diag_base;
    for (int p = 0; p < n; p += kSplitBlock) {
        const int pb = std::min(kSplitBlock, n - p);
        const std::size_t pbs = static_cast<std::size_t>(pb);
        std::copy_n(xr + p, pb, tr);
        std::copy_n(xi + p, pb, ti);
        for (int c = 0; c + 1 < pb; ++c) {
            const float* cc = diag_ptr + 2 * static_cast<std::size_t>(c) * pbs + c + 1;
            split_axpy_columns<1>(pb - c - 1, cc, pbs, &tr[c], &ti[c], xr + p + c + 1,
                                  xi + p + c + 1);
        }
        diag_ptr += 2 * pbs * pbs;
        const int pe = p + pb;
        if (pe < n) {
            const int l_rows = nrow - pe;
            const std::size_t l_ld = static_cast<std::size_t>(l_rows);
            split_gemv_fp16(l_rows, pb, l_ptr, l_ld, scale_L + p, xr + p, xi + p, xr + pe, xi + pe,
                            -1.0f);
            l_ptr += 2 * l_ld * pbs;
        }
    }

    const std::uint16_t* u_ptr = l_ptr;
    for (int p = (n - 1) / kSplitBlock * kSplitBlock; p >= 0; p -= kSplitBlock) {
        const int pb = std::min(kSplitBlock, n - p);
        const std::size_t pbs = static_cast<std::size_t>(pb);
        const std::size_t block_idx = static_cast<std::size_t>(p / kSplitBlock);
        const float* dblk = diag_base + 2 * block_idx * blk * blk;
        std::copy_n(xr + p, pb, tr);
        std::copy_n(xi + p, pb, ti);
        std::fill_n(xr + p, pb, 0.0f);
        std::fill_n(xi + p, pb, 0.0f);
        for (int c = 0; c < pb; ++c) {
            const float* cc = dblk + 2 * static_cast<std::size_t>(c) * pbs;
            split_axpy_columns<1>(c + 1, cc, pbs, &tr[c], &ti[c], xr + p, xi + p);
        }
        if (p > 0) {
            const std::size_t u_ld = static_cast<std::size_t>(p);
            split_gemv_fp16(p, pb, u_ptr, u_ld, scale_U + p, xr + p, xi + p, xr, xi, -1.0f);
            u_ptr += 2 * u_ld * pbs;
        }
    }
    std::copy_n(xr, n, br);
    std::copy_n(xi, n, bi);
}

#ifdef OPENLBM_KERNEL_NAMESPACE
} // namespace
} // namespace openlbm::kernels::OPENLBM_KERNEL_NAMESPACE
#else
} // namespace openlbm::detail
#endif

#undef OPENLBM_DETAIL_HAS_AVX2_F16C

#endif // OPENLBM_SPLIT_COMPLEX_DENSE_HPP
