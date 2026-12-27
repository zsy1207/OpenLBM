#ifndef OPENLBM_KERNEL_NAMESPACE
#define OPENLBM_KERNEL_NAMESPACE baseline
#endif

#include "baseline_isa_guard.hpp"

#if defined(OPENLBM_AVX2_ANALYSIS_PANELS_TU) || defined(OPENLBM_AVX2_ANALYSIS_PACKED_TU)
#define OPENLBM_AVX2_ANALYSIS_OPTIN_TU 1
#endif

#include "openlbm/portability.hpp"
#include "spectral_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSE2__) || (defined(_MSC_VER) && !defined(_M_ARM64EC) &&                           \
                            (defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)))
#include <emmintrin.h>
#define OPENLBM_HAS_SSE2_PAIR_KERNEL 1
#endif

// OpenMP `simd` was standardized in OpenMP 4.0 (_OPENMP >= 201307).
// Stable MSVC /openmp implements OpenMP 2.0 (_OPENMP == 200203) and rejects
// `#pragma omp simd` with C7660, so fall back to plain loops when unsupported.
#if defined(_OPENMP) && (_OPENMP >= 201307) && (!defined(_MSC_VER) || defined(__clang__))
#define OPENLBM_OMP_SIMD _Pragma("omp simd")
#else
#define OPENLBM_OMP_SIMD
#endif

namespace openlbm::kernels::OPENLBM_KERNEL_NAMESPACE {

namespace {

template <bool Accumulate, int NB>
inline void gemm_synth_panel_impl(const double* OPENLBM_RESTRICT T_table, int count, int nh,
                                  const double* OPENLBM_RESTRICT C, double* OPENLBM_RESTRICT o0,
                                  [[maybe_unused]] double* OPENLBM_RESTRICT o1,
                                  [[maybe_unused]] double* OPENLBM_RESTRICT o2,
                                  [[maybe_unused]] double* OPENLBM_RESTRICT o3) noexcept {
    int jh = 0;
    for (; jh + 4 <= nh; jh += 4) {
        double a00 = 0.0, a01 = 0.0, a02 = 0.0, a03 = 0.0;
        [[maybe_unused]] double a10 = 0.0, a11 = 0.0, a12 = 0.0, a13 = 0.0;
        [[maybe_unused]] double a20 = 0.0, a21 = 0.0, a22 = 0.0, a23 = 0.0;
        [[maybe_unused]] double a30 = 0.0, a31 = 0.0, a32 = 0.0, a33 = 0.0;
        if constexpr (Accumulate) {
            a00 = o0[jh];
            a01 = o0[jh + 1];
            a02 = o0[jh + 2];
            a03 = o0[jh + 3];
            if constexpr (NB > 1) {
                a10 = o1[jh];
                a11 = o1[jh + 1];
                a12 = o1[jh + 2];
                a13 = o1[jh + 3];
            }
            if constexpr (NB > 2) {
                a20 = o2[jh];
                a21 = o2[jh + 1];
                a22 = o2[jh + 2];
                a23 = o2[jh + 3];
            }
            if constexpr (NB > 3) {
                a30 = o3[jh];
                a31 = o3[jh + 1];
                a32 = o3[jh + 2];
                a33 = o3[jh + 3];
            }
        }
        const double* OPENLBM_RESTRICT Tp = T_table + jh;
        const double* OPENLBM_RESTRICT Cp = C;
        for (int i = 0; i < count; ++i) {
            const double p0 = Tp[0];
            const double p1 = Tp[1];
            const double p2 = Tp[2];
            const double p3 = Tp[3];
            const double c0 = Cp[0];
            a00 += c0 * p0;
            a01 += c0 * p1;
            a02 += c0 * p2;
            a03 += c0 * p3;
            if constexpr (NB > 1) {
                const double c1 = Cp[1];
                a10 += c1 * p0;
                a11 += c1 * p1;
                a12 += c1 * p2;
                a13 += c1 * p3;
            }
            if constexpr (NB > 2) {
                const double c2 = Cp[2];
                a20 += c2 * p0;
                a21 += c2 * p1;
                a22 += c2 * p2;
                a23 += c2 * p3;
            }
            if constexpr (NB > 3) {
                const double c3 = Cp[3];
                a30 += c3 * p0;
                a31 += c3 * p1;
                a32 += c3 * p2;
                a33 += c3 * p3;
            }
            Tp += nh;
            Cp += NB;
        }
        o0[jh] = a00;
        o0[jh + 1] = a01;
        o0[jh + 2] = a02;
        o0[jh + 3] = a03;
        if constexpr (NB > 1) {
            o1[jh] = a10;
            o1[jh + 1] = a11;
            o1[jh + 2] = a12;
            o1[jh + 3] = a13;
        }
        if constexpr (NB > 2) {
            o2[jh] = a20;
            o2[jh + 1] = a21;
            o2[jh + 2] = a22;
            o2[jh + 3] = a23;
        }
        if constexpr (NB > 3) {
            o3[jh] = a30;
            o3[jh + 1] = a31;
            o3[jh + 2] = a32;
            o3[jh + 3] = a33;
        }
    }
    for (; jh < nh; ++jh) {
        double a0 = 0.0;
        [[maybe_unused]] double a1 = 0.0;
        [[maybe_unused]] double a2 = 0.0;
        [[maybe_unused]] double a3 = 0.0;
        if constexpr (Accumulate) {
            a0 = o0[jh];
            if constexpr (NB > 1) a1 = o1[jh];
            if constexpr (NB > 2) a2 = o2[jh];
            if constexpr (NB > 3) a3 = o3[jh];
        }
        const double* OPENLBM_RESTRICT Tp = T_table + jh;
        const double* OPENLBM_RESTRICT Cp = C;
        for (int i = 0; i < count; ++i) {
            const double p = Tp[0];
            a0 += Cp[0] * p;
            if constexpr (NB > 1) a1 += Cp[1] * p;
            if constexpr (NB > 2) a2 += Cp[2] * p;
            if constexpr (NB > 3) a3 += Cp[3] * p;
            Tp += nh;
            Cp += NB;
        }
        o0[jh] = a0;
        if constexpr (NB > 1) o1[jh] = a1;
        if constexpr (NB > 2) o2[jh] = a2;
        if constexpr (NB > 3) o3[jh] = a3;
    }
}

template <bool Accumulate, int NB>
inline void gemm_synth_panel(const double* OPENLBM_RESTRICT T_table, int count, int nh,
                             const double* OPENLBM_RESTRICT C, double* out_base,
                             std::size_t level_stride) noexcept {
    gemm_synth_panel_impl<Accumulate, NB>(T_table, count, nh, C, out_base,
                                          (NB > 1) ? (out_base + level_stride) : nullptr,
                                          (NB > 2) ? (out_base + 2 * level_stride) : nullptr,
                                          (NB > 3) ? (out_base + 3 * level_stride) : nullptr);
}

#if (defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))) || defined(__aarch64__) ||      \
    defined(OPENLBM_HAS_SSE2_PAIR_KERNEL)
template <bool Accumulate, int NB>
inline void gemm_synth_pair_panel_impl(
    const double* OPENLBM_RESTRICT T_table, int count, int nh, const double* OPENLBM_RESTRICT CR,
    const double* OPENLBM_RESTRICT CI, double* OPENLBM_RESTRICT r0,
    [[maybe_unused]] double* OPENLBM_RESTRICT r1, [[maybe_unused]] double* OPENLBM_RESTRICT r2,
    [[maybe_unused]] double* OPENLBM_RESTRICT r3, double* OPENLBM_RESTRICT i0,
    [[maybe_unused]] double* OPENLBM_RESTRICT i1, [[maybe_unused]] double* OPENLBM_RESTRICT i2,
    [[maybe_unused]] double* OPENLBM_RESTRICT i3) noexcept {
    // 2 components (Re, Im) x NB levels = 2*NB SIMD accumulators (max 8 for NB=4).
    // Sweeps T_table once for both components while staying strictly within 16-register AVX2
    // (10 ymm regs) and 32-register NEON (18 v regs) budgets with zero register spilling.
    int jh = 0;
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    for (; jh + 4 <= nh; jh += 4) {
        __m256d ar0 = Accumulate ? _mm256_loadu_pd(r0 + jh) : _mm256_setzero_pd();
        __m256d ai0 = Accumulate ? _mm256_loadu_pd(i0 + jh) : _mm256_setzero_pd();
        [[maybe_unused]] __m256d ar1 = _mm256_setzero_pd();
        [[maybe_unused]] __m256d ai1 = _mm256_setzero_pd();
        [[maybe_unused]] __m256d ar2 = _mm256_setzero_pd();
        [[maybe_unused]] __m256d ai2 = _mm256_setzero_pd();
        [[maybe_unused]] __m256d ar3 = _mm256_setzero_pd();
        [[maybe_unused]] __m256d ai3 = _mm256_setzero_pd();
        if constexpr (Accumulate) {
            if constexpr (NB > 1) {
                ar1 = _mm256_loadu_pd(r1 + jh);
                ai1 = _mm256_loadu_pd(i1 + jh);
            }
            if constexpr (NB > 2) {
                ar2 = _mm256_loadu_pd(r2 + jh);
                ai2 = _mm256_loadu_pd(i2 + jh);
            }
            if constexpr (NB > 3) {
                ar3 = _mm256_loadu_pd(r3 + jh);
                ai3 = _mm256_loadu_pd(i3 + jh);
            }
        }
        const double* OPENLBM_RESTRICT Tp = T_table + jh;
        const double* OPENLBM_RESTRICT CRp = CR;
        const double* OPENLBM_RESTRICT CIp = CI;
        for (int k = 0; k < count; ++k) {
            const __m256d p = _mm256_loadu_pd(Tp);
            ar0 = _mm256_fmadd_pd(_mm256_broadcast_sd(CRp), p, ar0);
            ai0 = _mm256_fmadd_pd(_mm256_broadcast_sd(CIp), p, ai0);
            if constexpr (NB > 1) {
                ar1 = _mm256_fmadd_pd(_mm256_broadcast_sd(CRp + 1), p, ar1);
                ai1 = _mm256_fmadd_pd(_mm256_broadcast_sd(CIp + 1), p, ai1);
            }
            if constexpr (NB > 2) {
                ar2 = _mm256_fmadd_pd(_mm256_broadcast_sd(CRp + 2), p, ar2);
                ai2 = _mm256_fmadd_pd(_mm256_broadcast_sd(CIp + 2), p, ai2);
            }
            if constexpr (NB > 3) {
                ar3 = _mm256_fmadd_pd(_mm256_broadcast_sd(CRp + 3), p, ar3);
                ai3 = _mm256_fmadd_pd(_mm256_broadcast_sd(CIp + 3), p, ai3);
            }
            Tp += nh;
            CRp += NB;
            CIp += NB;
        }
        _mm256_storeu_pd(r0 + jh, ar0);
        _mm256_storeu_pd(i0 + jh, ai0);
        if constexpr (NB > 1) {
            _mm256_storeu_pd(r1 + jh, ar1);
            _mm256_storeu_pd(i1 + jh, ai1);
        }
        if constexpr (NB > 2) {
            _mm256_storeu_pd(r2 + jh, ar2);
            _mm256_storeu_pd(i2 + jh, ai2);
        }
        if constexpr (NB > 3) {
            _mm256_storeu_pd(r3 + jh, ar3);
            _mm256_storeu_pd(i3 + jh, ai3);
        }
    }
#elif defined(__aarch64__)
    for (; jh + 4 <= nh; jh += 4) {
        float64x2_t ar0a = Accumulate ? vld1q_f64(r0 + jh) : vdupq_n_f64(0.0);
        float64x2_t ar0b = Accumulate ? vld1q_f64(r0 + jh + 2) : vdupq_n_f64(0.0);
        float64x2_t ai0a = Accumulate ? vld1q_f64(i0 + jh) : vdupq_n_f64(0.0);
        float64x2_t ai0b = Accumulate ? vld1q_f64(i0 + jh + 2) : vdupq_n_f64(0.0);
        [[maybe_unused]] float64x2_t ar1a = vdupq_n_f64(0.0), ar1b = vdupq_n_f64(0.0);
        [[maybe_unused]] float64x2_t ai1a = vdupq_n_f64(0.0), ai1b = vdupq_n_f64(0.0);
        [[maybe_unused]] float64x2_t ar2a = vdupq_n_f64(0.0), ar2b = vdupq_n_f64(0.0);
        [[maybe_unused]] float64x2_t ai2a = vdupq_n_f64(0.0), ai2b = vdupq_n_f64(0.0);
        [[maybe_unused]] float64x2_t ar3a = vdupq_n_f64(0.0), ar3b = vdupq_n_f64(0.0);
        [[maybe_unused]] float64x2_t ai3a = vdupq_n_f64(0.0), ai3b = vdupq_n_f64(0.0);
        if constexpr (Accumulate) {
            if constexpr (NB > 1) {
                ar1a = vld1q_f64(r1 + jh);
                ar1b = vld1q_f64(r1 + jh + 2);
                ai1a = vld1q_f64(i1 + jh);
                ai1b = vld1q_f64(i1 + jh + 2);
            }
            if constexpr (NB > 2) {
                ar2a = vld1q_f64(r2 + jh);
                ar2b = vld1q_f64(r2 + jh + 2);
                ai2a = vld1q_f64(i2 + jh);
                ai2b = vld1q_f64(i2 + jh + 2);
            }
            if constexpr (NB > 3) {
                ar3a = vld1q_f64(r3 + jh);
                ar3b = vld1q_f64(r3 + jh + 2);
                ai3a = vld1q_f64(i3 + jh);
                ai3b = vld1q_f64(i3 + jh + 2);
            }
        }
        const double* OPENLBM_RESTRICT Tp = T_table + jh;
        const double* OPENLBM_RESTRICT CRp = CR;
        const double* OPENLBM_RESTRICT CIp = CI;
        for (int k = 0; k < count; ++k) {
            const float64x2_t pa = vld1q_f64(Tp);
            const float64x2_t pb = vld1q_f64(Tp + 2);
            ar0a = vfmaq_n_f64(ar0a, pa, CRp[0]);
            ar0b = vfmaq_n_f64(ar0b, pb, CRp[0]);
            ai0a = vfmaq_n_f64(ai0a, pa, CIp[0]);
            ai0b = vfmaq_n_f64(ai0b, pb, CIp[0]);
            if constexpr (NB > 1) {
                ar1a = vfmaq_n_f64(ar1a, pa, CRp[1]);
                ar1b = vfmaq_n_f64(ar1b, pb, CRp[1]);
                ai1a = vfmaq_n_f64(ai1a, pa, CIp[1]);
                ai1b = vfmaq_n_f64(ai1b, pb, CIp[1]);
            }
            if constexpr (NB > 2) {
                ar2a = vfmaq_n_f64(ar2a, pa, CRp[2]);
                ar2b = vfmaq_n_f64(ar2b, pb, CRp[2]);
                ai2a = vfmaq_n_f64(ai2a, pa, CIp[2]);
                ai2b = vfmaq_n_f64(ai2b, pb, CIp[2]);
            }
            if constexpr (NB > 3) {
                ar3a = vfmaq_n_f64(ar3a, pa, CRp[3]);
                ar3b = vfmaq_n_f64(ar3b, pb, CRp[3]);
                ai3a = vfmaq_n_f64(ai3a, pa, CIp[3]);
                ai3b = vfmaq_n_f64(ai3b, pb, CIp[3]);
            }
            Tp += nh;
            CRp += NB;
            CIp += NB;
        }
        vst1q_f64(r0 + jh, ar0a);
        vst1q_f64(r0 + jh + 2, ar0b);
        vst1q_f64(i0 + jh, ai0a);
        vst1q_f64(i0 + jh + 2, ai0b);
        if constexpr (NB > 1) {
            vst1q_f64(r1 + jh, ar1a);
            vst1q_f64(r1 + jh + 2, ar1b);
            vst1q_f64(i1 + jh, ai1a);
            vst1q_f64(i1 + jh + 2, ai1b);
        }
        if constexpr (NB > 2) {
            vst1q_f64(r2 + jh, ar2a);
            vst1q_f64(r2 + jh + 2, ar2b);
            vst1q_f64(i2 + jh, ai2a);
            vst1q_f64(i2 + jh + 2, ai2b);
        }
        if constexpr (NB > 3) {
            vst1q_f64(r3 + jh, ar3a);
            vst1q_f64(r3 + jh + 2, ar3b);
            vst1q_f64(i3 + jh, ai3a);
            vst1q_f64(i3 + jh + 2, ai3b);
        }
    }
#elif defined(OPENLBM_HAS_SSE2_PAIR_KERNEL)
    // 2 components (Re, Im) x NB levels = 2*NB SSE2 xmm accumulators (max 8 for NB=4).
    // Stays within the 16-register x86-64 SSE2 budget without stack spilling while halving
    // T_table sweeps in portable builds.
    for (; jh + 2 <= nh; jh += 2) {
        __m128d ar0 = Accumulate ? _mm_loadu_pd(r0 + jh) : _mm_setzero_pd();
        __m128d ai0 = Accumulate ? _mm_loadu_pd(i0 + jh) : _mm_setzero_pd();
        [[maybe_unused]] __m128d ar1 = _mm_setzero_pd();
        [[maybe_unused]] __m128d ai1 = _mm_setzero_pd();
        [[maybe_unused]] __m128d ar2 = _mm_setzero_pd();
        [[maybe_unused]] __m128d ai2 = _mm_setzero_pd();
        [[maybe_unused]] __m128d ar3 = _mm_setzero_pd();
        [[maybe_unused]] __m128d ai3 = _mm_setzero_pd();
        if constexpr (Accumulate) {
            if constexpr (NB > 1) {
                ar1 = _mm_loadu_pd(r1 + jh);
                ai1 = _mm_loadu_pd(i1 + jh);
            }
            if constexpr (NB > 2) {
                ar2 = _mm_loadu_pd(r2 + jh);
                ai2 = _mm_loadu_pd(i2 + jh);
            }
            if constexpr (NB > 3) {
                ar3 = _mm_loadu_pd(r3 + jh);
                ai3 = _mm_loadu_pd(i3 + jh);
            }
        }
        const double* OPENLBM_RESTRICT Tp = T_table + jh;
        const double* OPENLBM_RESTRICT CRp = CR;
        const double* OPENLBM_RESTRICT CIp = CI;
        for (int k = 0; k < count; ++k) {
            const __m128d p = _mm_loadu_pd(Tp);
            ar0 = _mm_add_pd(ar0, _mm_mul_pd(_mm_load1_pd(CRp), p));
            ai0 = _mm_add_pd(ai0, _mm_mul_pd(_mm_load1_pd(CIp), p));
            if constexpr (NB > 1) {
                ar1 = _mm_add_pd(ar1, _mm_mul_pd(_mm_load1_pd(CRp + 1), p));
                ai1 = _mm_add_pd(ai1, _mm_mul_pd(_mm_load1_pd(CIp + 1), p));
            }
            if constexpr (NB > 2) {
                ar2 = _mm_add_pd(ar2, _mm_mul_pd(_mm_load1_pd(CRp + 2), p));
                ai2 = _mm_add_pd(ai2, _mm_mul_pd(_mm_load1_pd(CIp + 2), p));
            }
            if constexpr (NB > 3) {
                ar3 = _mm_add_pd(ar3, _mm_mul_pd(_mm_load1_pd(CRp + 3), p));
                ai3 = _mm_add_pd(ai3, _mm_mul_pd(_mm_load1_pd(CIp + 3), p));
            }
            Tp += nh;
            CRp += NB;
            CIp += NB;
        }
        _mm_storeu_pd(r0 + jh, ar0);
        _mm_storeu_pd(i0 + jh, ai0);
        if constexpr (NB > 1) {
            _mm_storeu_pd(r1 + jh, ar1);
            _mm_storeu_pd(i1 + jh, ai1);
        }
        if constexpr (NB > 2) {
            _mm_storeu_pd(r2 + jh, ar2);
            _mm_storeu_pd(i2 + jh, ai2);
        }
        if constexpr (NB > 3) {
            _mm_storeu_pd(r3 + jh, ar3);
            _mm_storeu_pd(i3 + jh, ai3);
        }
    }
#endif
    for (; jh < nh; ++jh) {
        double ar0 = 0.0, ai0 = 0.0;
        [[maybe_unused]] double ar1 = 0.0, ai1 = 0.0;
        [[maybe_unused]] double ar2 = 0.0, ai2 = 0.0;
        [[maybe_unused]] double ar3 = 0.0, ai3 = 0.0;
        if constexpr (Accumulate) {
            ar0 = r0[jh];
            ai0 = i0[jh];
            if constexpr (NB > 1) {
                ar1 = r1[jh];
                ai1 = i1[jh];
            }
            if constexpr (NB > 2) {
                ar2 = r2[jh];
                ai2 = i2[jh];
            }
            if constexpr (NB > 3) {
                ar3 = r3[jh];
                ai3 = i3[jh];
            }
        }
        const double* OPENLBM_RESTRICT Tp = T_table + jh;
        const double* OPENLBM_RESTRICT CRp = CR;
        const double* OPENLBM_RESTRICT CIp = CI;
        for (int k = 0; k < count; ++k) {
            const double p = Tp[0];
            ar0 += CRp[0] * p;
            ai0 += CIp[0] * p;
            if constexpr (NB > 1) {
                ar1 += CRp[1] * p;
                ai1 += CIp[1] * p;
            }
            if constexpr (NB > 2) {
                ar2 += CRp[2] * p;
                ai2 += CIp[2] * p;
            }
            if constexpr (NB > 3) {
                ar3 += CRp[3] * p;
                ai3 += CIp[3] * p;
            }
            Tp += nh;
            CRp += NB;
            CIp += NB;
        }
        r0[jh] = ar0;
        i0[jh] = ai0;
        if constexpr (NB > 1) {
            r1[jh] = ar1;
            i1[jh] = ai1;
        }
        if constexpr (NB > 2) {
            r2[jh] = ar2;
            i2[jh] = ai2;
        }
        if constexpr (NB > 3) {
            r3[jh] = ar3;
            i3[jh] = ai3;
        }
    }
}
#endif

template <bool Accumulate, int NB>
inline void gemm_synth_pair_panel(const double* OPENLBM_RESTRICT T_table, int count, int nh,
                                  const double* OPENLBM_RESTRICT CR,
                                  const double* OPENLBM_RESTRICT CI, double* outR_base,
                                  double* outI_base, std::size_t level_stride) noexcept {
#if (defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))) || defined(__aarch64__) ||      \
    defined(OPENLBM_HAS_SSE2_PAIR_KERNEL)
    gemm_synth_pair_panel_impl<Accumulate, NB>(
        T_table, count, nh, CR, CI, outR_base, (NB > 1) ? (outR_base + level_stride) : nullptr,
        (NB > 2) ? (outR_base + 2 * level_stride) : nullptr,
        (NB > 3) ? (outR_base + 3 * level_stride) : nullptr, outI_base,
        (NB > 1) ? (outI_base + level_stride) : nullptr,
        (NB > 2) ? (outI_base + 2 * level_stride) : nullptr,
        (NB > 3) ? (outI_base + 3 * level_stride) : nullptr);
#else
    gemm_synth_panel<Accumulate, NB>(T_table, count, nh, CR, outR_base, level_stride);
    gemm_synth_panel<Accumulate, NB>(T_table, count, nh, CI, outI_base, level_stride);
#endif
}

template <bool Accumulate, int NB>
inline void
gemm_synth_quad_panel(const double* OPENLBM_RESTRICT T_table, int count, int nh,
                      const double* OPENLBM_RESTRICT C0, const double* OPENLBM_RESTRICT C1,
                      const double* OPENLBM_RESTRICT C2, const double* OPENLBM_RESTRICT C3,
                      double* out0_base, double* out1_base, double* out2_base, double* out3_base,
                      std::size_t level_stride) noexcept {
    // 4 outputs (e.g. u_re, u_im, v_re, v_im) x NB levels reusing each Legendre table load once:
    // - AVX2+FMA: NB <= 3 -> <= 12 ymm accumulators (+ 2 temps <= 14 of 16 ymms, zero spilling)
    // - AArch64 NEON: NB <= 3 -> <= 24 v accumulators (+ 2 temps <= 26 of 32 v-regs)
    // - SSE2: NB <= 2 -> <= 8 xmm accumulators (+ 2 temps <= 10 of 16 xmms, zero spilling)
    // Larger NB or other targets delegate cleanly to two gemm_synth_pair_panel calls.
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    constexpr int kQuadMaxNB = 3;
#elif defined(__aarch64__)
    constexpr int kQuadMaxNB = 3;
#elif defined(OPENLBM_HAS_SSE2_PAIR_KERNEL)
    constexpr int kQuadMaxNB = 2;
#else
    constexpr int kQuadMaxNB = 0;
#endif
    if constexpr (NB <= kQuadMaxNB) {
        double* OPENLBM_RESTRICT o0_0 = out0_base;
        double* OPENLBM_RESTRICT o1_0 = out1_base;
        double* OPENLBM_RESTRICT o2_0 = out2_base;
        double* OPENLBM_RESTRICT o3_0 = out3_base;
        [[maybe_unused]] double* OPENLBM_RESTRICT o0_1 =
            (NB > 1) ? (out0_base + level_stride) : nullptr;
        [[maybe_unused]] double* OPENLBM_RESTRICT o1_1 =
            (NB > 1) ? (out1_base + level_stride) : nullptr;
        [[maybe_unused]] double* OPENLBM_RESTRICT o2_1 =
            (NB > 1) ? (out2_base + level_stride) : nullptr;
        [[maybe_unused]] double* OPENLBM_RESTRICT o3_1 =
            (NB > 1) ? (out3_base + level_stride) : nullptr;
        [[maybe_unused]] double* OPENLBM_RESTRICT o0_2 =
            (NB > 2) ? (out0_base + 2 * level_stride) : nullptr;
        [[maybe_unused]] double* OPENLBM_RESTRICT o1_2 =
            (NB > 2) ? (out1_base + 2 * level_stride) : nullptr;
        [[maybe_unused]] double* OPENLBM_RESTRICT o2_2 =
            (NB > 2) ? (out2_base + 2 * level_stride) : nullptr;
        [[maybe_unused]] double* OPENLBM_RESTRICT o3_2 =
            (NB > 2) ? (out3_base + 2 * level_stride) : nullptr;

        int jh = 0;
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
        for (; jh + 4 <= nh; jh += 4) {
            __m256d a00 = _mm256_setzero_pd();
            __m256d a10 = _mm256_setzero_pd();
            __m256d a20 = _mm256_setzero_pd();
            __m256d a30 = _mm256_setzero_pd();
            [[maybe_unused]] __m256d a01 = _mm256_setzero_pd();
            [[maybe_unused]] __m256d a11 = _mm256_setzero_pd();
            [[maybe_unused]] __m256d a21 = _mm256_setzero_pd();
            [[maybe_unused]] __m256d a31 = _mm256_setzero_pd();
            [[maybe_unused]] __m256d a02 = _mm256_setzero_pd();
            [[maybe_unused]] __m256d a12 = _mm256_setzero_pd();
            [[maybe_unused]] __m256d a22 = _mm256_setzero_pd();
            [[maybe_unused]] __m256d a32 = _mm256_setzero_pd();
            if constexpr (Accumulate) {
                a00 = _mm256_loadu_pd(o0_0 + jh);
                a10 = _mm256_loadu_pd(o1_0 + jh);
                a20 = _mm256_loadu_pd(o2_0 + jh);
                a30 = _mm256_loadu_pd(o3_0 + jh);
                if constexpr (NB > 1) {
                    a01 = _mm256_loadu_pd(o0_1 + jh);
                    a11 = _mm256_loadu_pd(o1_1 + jh);
                    a21 = _mm256_loadu_pd(o2_1 + jh);
                    a31 = _mm256_loadu_pd(o3_1 + jh);
                }
                if constexpr (NB > 2) {
                    a02 = _mm256_loadu_pd(o0_2 + jh);
                    a12 = _mm256_loadu_pd(o1_2 + jh);
                    a22 = _mm256_loadu_pd(o2_2 + jh);
                    a32 = _mm256_loadu_pd(o3_2 + jh);
                }
            }
            const double* OPENLBM_RESTRICT Tp = T_table + jh;
            const double* OPENLBM_RESTRICT c0p = C0;
            const double* OPENLBM_RESTRICT c1p = C1;
            const double* OPENLBM_RESTRICT c2p = C2;
            const double* OPENLBM_RESTRICT c3p = C3;
            for (int k = 0; k < count; ++k) {
                const __m256d p = _mm256_loadu_pd(Tp);
                a00 = _mm256_fmadd_pd(_mm256_broadcast_sd(c0p), p, a00);
                a10 = _mm256_fmadd_pd(_mm256_broadcast_sd(c1p), p, a10);
                a20 = _mm256_fmadd_pd(_mm256_broadcast_sd(c2p), p, a20);
                a30 = _mm256_fmadd_pd(_mm256_broadcast_sd(c3p), p, a30);
                if constexpr (NB > 1) {
                    a01 = _mm256_fmadd_pd(_mm256_broadcast_sd(c0p + 1), p, a01);
                    a11 = _mm256_fmadd_pd(_mm256_broadcast_sd(c1p + 1), p, a11);
                    a21 = _mm256_fmadd_pd(_mm256_broadcast_sd(c2p + 1), p, a21);
                    a31 = _mm256_fmadd_pd(_mm256_broadcast_sd(c3p + 1), p, a31);
                }
                if constexpr (NB > 2) {
                    a02 = _mm256_fmadd_pd(_mm256_broadcast_sd(c0p + 2), p, a02);
                    a12 = _mm256_fmadd_pd(_mm256_broadcast_sd(c1p + 2), p, a12);
                    a22 = _mm256_fmadd_pd(_mm256_broadcast_sd(c2p + 2), p, a22);
                    a32 = _mm256_fmadd_pd(_mm256_broadcast_sd(c3p + 2), p, a32);
                }
                Tp += nh;
                c0p += NB;
                c1p += NB;
                c2p += NB;
                c3p += NB;
            }
            _mm256_storeu_pd(o0_0 + jh, a00);
            _mm256_storeu_pd(o1_0 + jh, a10);
            _mm256_storeu_pd(o2_0 + jh, a20);
            _mm256_storeu_pd(o3_0 + jh, a30);
            if constexpr (NB > 1) {
                _mm256_storeu_pd(o0_1 + jh, a01);
                _mm256_storeu_pd(o1_1 + jh, a11);
                _mm256_storeu_pd(o2_1 + jh, a21);
                _mm256_storeu_pd(o3_1 + jh, a31);
            }
            if constexpr (NB > 2) {
                _mm256_storeu_pd(o0_2 + jh, a02);
                _mm256_storeu_pd(o1_2 + jh, a12);
                _mm256_storeu_pd(o2_2 + jh, a22);
                _mm256_storeu_pd(o3_2 + jh, a32);
            }
        }
#elif defined(__aarch64__)
        for (; jh + 4 <= nh; jh += 4) {
            float64x2_t a00a = vdupq_n_f64(0.0), a00b = vdupq_n_f64(0.0);
            float64x2_t a10a = vdupq_n_f64(0.0), a10b = vdupq_n_f64(0.0);
            float64x2_t a20a = vdupq_n_f64(0.0), a20b = vdupq_n_f64(0.0);
            float64x2_t a30a = vdupq_n_f64(0.0), a30b = vdupq_n_f64(0.0);
            [[maybe_unused]] float64x2_t a01a = vdupq_n_f64(0.0), a01b = vdupq_n_f64(0.0);
            [[maybe_unused]] float64x2_t a11a = vdupq_n_f64(0.0), a11b = vdupq_n_f64(0.0);
            [[maybe_unused]] float64x2_t a21a = vdupq_n_f64(0.0), a21b = vdupq_n_f64(0.0);
            [[maybe_unused]] float64x2_t a31a = vdupq_n_f64(0.0), a31b = vdupq_n_f64(0.0);
            [[maybe_unused]] float64x2_t a02a = vdupq_n_f64(0.0), a02b = vdupq_n_f64(0.0);
            [[maybe_unused]] float64x2_t a12a = vdupq_n_f64(0.0), a12b = vdupq_n_f64(0.0);
            [[maybe_unused]] float64x2_t a22a = vdupq_n_f64(0.0), a22b = vdupq_n_f64(0.0);
            [[maybe_unused]] float64x2_t a32a = vdupq_n_f64(0.0), a32b = vdupq_n_f64(0.0);
            if constexpr (Accumulate) {
                a00a = vld1q_f64(o0_0 + jh);
                a00b = vld1q_f64(o0_0 + jh + 2);
                a10a = vld1q_f64(o1_0 + jh);
                a10b = vld1q_f64(o1_0 + jh + 2);
                a20a = vld1q_f64(o2_0 + jh);
                a20b = vld1q_f64(o2_0 + jh + 2);
                a30a = vld1q_f64(o3_0 + jh);
                a30b = vld1q_f64(o3_0 + jh + 2);
                if constexpr (NB > 1) {
                    a01a = vld1q_f64(o0_1 + jh);
                    a01b = vld1q_f64(o0_1 + jh + 2);
                    a11a = vld1q_f64(o1_1 + jh);
                    a11b = vld1q_f64(o1_1 + jh + 2);
                    a21a = vld1q_f64(o2_1 + jh);
                    a21b = vld1q_f64(o2_1 + jh + 2);
                    a31a = vld1q_f64(o3_1 + jh);
                    a31b = vld1q_f64(o3_1 + jh + 2);
                }
                if constexpr (NB > 2) {
                    a02a = vld1q_f64(o0_2 + jh);
                    a02b = vld1q_f64(o0_2 + jh + 2);
                    a12a = vld1q_f64(o1_2 + jh);
                    a12b = vld1q_f64(o1_2 + jh + 2);
                    a22a = vld1q_f64(o2_2 + jh);
                    a22b = vld1q_f64(o2_2 + jh + 2);
                    a32a = vld1q_f64(o3_2 + jh);
                    a32b = vld1q_f64(o3_2 + jh + 2);
                }
            }
            const double* OPENLBM_RESTRICT Tp = T_table + jh;
            const double* OPENLBM_RESTRICT c0p = C0;
            const double* OPENLBM_RESTRICT c1p = C1;
            const double* OPENLBM_RESTRICT c2p = C2;
            const double* OPENLBM_RESTRICT c3p = C3;
            for (int k = 0; k < count; ++k) {
                const float64x2_t pa = vld1q_f64(Tp);
                const float64x2_t pb = vld1q_f64(Tp + 2);
                a00a = vfmaq_n_f64(a00a, pa, c0p[0]);
                a00b = vfmaq_n_f64(a00b, pb, c0p[0]);
                a10a = vfmaq_n_f64(a10a, pa, c1p[0]);
                a10b = vfmaq_n_f64(a10b, pb, c1p[0]);
                a20a = vfmaq_n_f64(a20a, pa, c2p[0]);
                a20b = vfmaq_n_f64(a20b, pb, c2p[0]);
                a30a = vfmaq_n_f64(a30a, pa, c3p[0]);
                a30b = vfmaq_n_f64(a30b, pb, c3p[0]);
                if constexpr (NB > 1) {
                    a01a = vfmaq_n_f64(a01a, pa, c0p[1]);
                    a01b = vfmaq_n_f64(a01b, pb, c0p[1]);
                    a11a = vfmaq_n_f64(a11a, pa, c1p[1]);
                    a11b = vfmaq_n_f64(a11b, pb, c1p[1]);
                    a21a = vfmaq_n_f64(a21a, pa, c2p[1]);
                    a21b = vfmaq_n_f64(a21b, pb, c2p[1]);
                    a31a = vfmaq_n_f64(a31a, pa, c3p[1]);
                    a31b = vfmaq_n_f64(a31b, pb, c3p[1]);
                }
                if constexpr (NB > 2) {
                    a02a = vfmaq_n_f64(a02a, pa, c0p[2]);
                    a02b = vfmaq_n_f64(a02b, pb, c0p[2]);
                    a12a = vfmaq_n_f64(a12a, pa, c1p[2]);
                    a12b = vfmaq_n_f64(a12b, pb, c1p[2]);
                    a22a = vfmaq_n_f64(a22a, pa, c2p[2]);
                    a22b = vfmaq_n_f64(a22b, pb, c2p[2]);
                    a32a = vfmaq_n_f64(a32a, pa, c3p[2]);
                    a32b = vfmaq_n_f64(a32b, pb, c3p[2]);
                }
                Tp += nh;
                c0p += NB;
                c1p += NB;
                c2p += NB;
                c3p += NB;
            }
            vst1q_f64(o0_0 + jh, a00a);
            vst1q_f64(o0_0 + jh + 2, a00b);
            vst1q_f64(o1_0 + jh, a10a);
            vst1q_f64(o1_0 + jh + 2, a10b);
            vst1q_f64(o2_0 + jh, a20a);
            vst1q_f64(o2_0 + jh + 2, a20b);
            vst1q_f64(o3_0 + jh, a30a);
            vst1q_f64(o3_0 + jh + 2, a30b);
            if constexpr (NB > 1) {
                vst1q_f64(o0_1 + jh, a01a);
                vst1q_f64(o0_1 + jh + 2, a01b);
                vst1q_f64(o1_1 + jh, a11a);
                vst1q_f64(o1_1 + jh + 2, a11b);
                vst1q_f64(o2_1 + jh, a21a);
                vst1q_f64(o2_1 + jh + 2, a21b);
                vst1q_f64(o3_1 + jh, a31a);
                vst1q_f64(o3_1 + jh + 2, a31b);
            }
            if constexpr (NB > 2) {
                vst1q_f64(o0_2 + jh, a02a);
                vst1q_f64(o0_2 + jh + 2, a02b);
                vst1q_f64(o1_2 + jh, a12a);
                vst1q_f64(o1_2 + jh + 2, a12b);
                vst1q_f64(o2_2 + jh, a22a);
                vst1q_f64(o2_2 + jh + 2, a22b);
                vst1q_f64(o3_2 + jh, a32a);
                vst1q_f64(o3_2 + jh + 2, a32b);
            }
        }
#elif defined(OPENLBM_HAS_SSE2_PAIR_KERNEL)
        for (; jh + 2 <= nh; jh += 2) {
            __m128d a00 = _mm_setzero_pd();
            __m128d a10 = _mm_setzero_pd();
            __m128d a20 = _mm_setzero_pd();
            __m128d a30 = _mm_setzero_pd();
            [[maybe_unused]] __m128d a01 = _mm_setzero_pd();
            [[maybe_unused]] __m128d a11 = _mm_setzero_pd();
            [[maybe_unused]] __m128d a21 = _mm_setzero_pd();
            [[maybe_unused]] __m128d a31 = _mm_setzero_pd();
            if constexpr (Accumulate) {
                a00 = _mm_loadu_pd(o0_0 + jh);
                a10 = _mm_loadu_pd(o1_0 + jh);
                a20 = _mm_loadu_pd(o2_0 + jh);
                a30 = _mm_loadu_pd(o3_0 + jh);
                if constexpr (NB > 1) {
                    a01 = _mm_loadu_pd(o0_1 + jh);
                    a11 = _mm_loadu_pd(o1_1 + jh);
                    a21 = _mm_loadu_pd(o2_1 + jh);
                    a31 = _mm_loadu_pd(o3_1 + jh);
                }
            }
            const double* OPENLBM_RESTRICT Tp = T_table + jh;
            const double* OPENLBM_RESTRICT c0p = C0;
            const double* OPENLBM_RESTRICT c1p = C1;
            const double* OPENLBM_RESTRICT c2p = C2;
            const double* OPENLBM_RESTRICT c3p = C3;
            for (int k = 0; k < count; ++k) {
                const __m128d p = _mm_loadu_pd(Tp);
                a00 = _mm_add_pd(a00, _mm_mul_pd(_mm_load1_pd(c0p), p));
                a10 = _mm_add_pd(a10, _mm_mul_pd(_mm_load1_pd(c1p), p));
                a20 = _mm_add_pd(a20, _mm_mul_pd(_mm_load1_pd(c2p), p));
                a30 = _mm_add_pd(a30, _mm_mul_pd(_mm_load1_pd(c3p), p));
                if constexpr (NB > 1) {
                    a01 = _mm_add_pd(a01, _mm_mul_pd(_mm_load1_pd(c0p + 1), p));
                    a11 = _mm_add_pd(a11, _mm_mul_pd(_mm_load1_pd(c1p + 1), p));
                    a21 = _mm_add_pd(a21, _mm_mul_pd(_mm_load1_pd(c2p + 1), p));
                    a31 = _mm_add_pd(a31, _mm_mul_pd(_mm_load1_pd(c3p + 1), p));
                }
                Tp += nh;
                c0p += NB;
                c1p += NB;
                c2p += NB;
                c3p += NB;
            }
            _mm_storeu_pd(o0_0 + jh, a00);
            _mm_storeu_pd(o1_0 + jh, a10);
            _mm_storeu_pd(o2_0 + jh, a20);
            _mm_storeu_pd(o3_0 + jh, a30);
            if constexpr (NB > 1) {
                _mm_storeu_pd(o0_1 + jh, a01);
                _mm_storeu_pd(o1_1 + jh, a11);
                _mm_storeu_pd(o2_1 + jh, a21);
                _mm_storeu_pd(o3_1 + jh, a31);
            }
        }
#endif
        for (; jh < nh; ++jh) {
            double a00 = 0.0, a10 = 0.0, a20 = 0.0, a30 = 0.0;
            [[maybe_unused]] double a01 = 0.0, a11 = 0.0, a21 = 0.0, a31 = 0.0;
            [[maybe_unused]] double a02 = 0.0, a12 = 0.0, a22 = 0.0, a32 = 0.0;
            if constexpr (Accumulate) {
                a00 = o0_0[jh];
                a10 = o1_0[jh];
                a20 = o2_0[jh];
                a30 = o3_0[jh];
                if constexpr (NB > 1) {
                    a01 = o0_1[jh];
                    a11 = o1_1[jh];
                    a21 = o2_1[jh];
                    a31 = o3_1[jh];
                }
                if constexpr (NB > 2) {
                    a02 = o0_2[jh];
                    a12 = o1_2[jh];
                    a22 = o2_2[jh];
                    a32 = o3_2[jh];
                }
            }
            const double* OPENLBM_RESTRICT Tp = T_table + jh;
            for (int k = 0; k < count; ++k) {
                const double p = Tp[0];
                a00 += C0[k * NB + 0] * p;
                a10 += C1[k * NB + 0] * p;
                a20 += C2[k * NB + 0] * p;
                a30 += C3[k * NB + 0] * p;
                if constexpr (NB > 1) {
                    a01 += C0[k * NB + 1] * p;
                    a11 += C1[k * NB + 1] * p;
                    a21 += C2[k * NB + 1] * p;
                    a31 += C3[k * NB + 1] * p;
                }
                if constexpr (NB > 2) {
                    a02 += C0[k * NB + 2] * p;
                    a12 += C1[k * NB + 2] * p;
                    a22 += C2[k * NB + 2] * p;
                    a32 += C3[k * NB + 2] * p;
                }
                Tp += nh;
            }
            o0_0[jh] = a00;
            o1_0[jh] = a10;
            o2_0[jh] = a20;
            o3_0[jh] = a30;
            if constexpr (NB > 1) {
                o0_1[jh] = a01;
                o1_1[jh] = a11;
                o2_1[jh] = a21;
                o3_1[jh] = a31;
            }
            if constexpr (NB > 2) {
                o0_2[jh] = a02;
                o1_2[jh] = a12;
                o2_2[jh] = a22;
                o3_2[jh] = a32;
            }
        }
    } else {
        gemm_synth_pair_panel<Accumulate, NB>(T_table, count, nh, C0, C1, out0_base, out1_base,
                                              level_stride);
        gemm_synth_pair_panel<Accumulate, NB>(T_table, count, nh, C2, C3, out2_base, out3_base,
                                              level_stride);
    }
}

template <bool Accumulate, int NB>
inline void gemm_anal_panel_impl(const double* OPENLBM_RESTRICT T_table, int count, int nh,
                                 double alpha, const double* OPENLBM_RESTRICT in0,
                                 [[maybe_unused]] const double* OPENLBM_RESTRICT in1,
                                 [[maybe_unused]] const double* OPENLBM_RESTRICT in2,
                                 [[maybe_unused]] const double* OPENLBM_RESTRICT in3,
                                 double* OPENLBM_RESTRICT out) noexcept {
    int i = 0;
    for (; i + 2 <= count; i += 2) {
        const double* OPENLBM_RESTRICT T0 = T_table + static_cast<std::size_t>(i) * nh;
        const double* OPENLBM_RESTRICT T1 = T0 + nh;
        double a00 = 0.0, a10 = 0.0;
        [[maybe_unused]] double a01 = 0.0, a11 = 0.0;
        [[maybe_unused]] double a02 = 0.0, a12 = 0.0;
        [[maybe_unused]] double a03 = 0.0, a13 = 0.0;
        for (int jh = 0; jh < nh; ++jh) {
            const double t0 = T0[jh];
            const double t1 = T1[jh];
            const double x0 = in0[jh];
            a00 += t0 * x0;
            a10 += t1 * x0;
            if constexpr (NB > 1) {
                const double x1 = in1[jh];
                a01 += t0 * x1;
                a11 += t1 * x1;
            }
            if constexpr (NB > 2) {
                const double x2 = in2[jh];
                a02 += t0 * x2;
                a12 += t1 * x2;
            }
            if constexpr (NB > 3) {
                const double x3 = in3[jh];
                a03 += t0 * x3;
                a13 += t1 * x3;
            }
        }
        double* dst0 = out + static_cast<std::size_t>(i) * NB;
        double* dst1 = dst0 + NB;
        if constexpr (Accumulate) {
            dst0[0] += alpha * a00;
            dst1[0] += alpha * a10;
            if constexpr (NB > 1) {
                dst0[1] += alpha * a01;
                dst1[1] += alpha * a11;
            }
            if constexpr (NB > 2) {
                dst0[2] += alpha * a02;
                dst1[2] += alpha * a12;
            }
            if constexpr (NB > 3) {
                dst0[3] += alpha * a03;
                dst1[3] += alpha * a13;
            }
        } else {
            dst0[0] = alpha * a00;
            dst1[0] = alpha * a10;
            if constexpr (NB > 1) {
                dst0[1] = alpha * a01;
                dst1[1] = alpha * a11;
            }
            if constexpr (NB > 2) {
                dst0[2] = alpha * a02;
                dst1[2] = alpha * a12;
            }
            if constexpr (NB > 3) {
                dst0[3] = alpha * a03;
                dst1[3] = alpha * a13;
            }
        }
    }
    if (i < count) {
        const double* OPENLBM_RESTRICT T0 = T_table + static_cast<std::size_t>(i) * nh;
        double a00 = 0.0;
        [[maybe_unused]] double a01 = 0.0;
        [[maybe_unused]] double a02 = 0.0;
        [[maybe_unused]] double a03 = 0.0;
        for (int jh = 0; jh < nh; ++jh) {
            const double t0 = T0[jh];
            a00 += t0 * in0[jh];
            if constexpr (NB > 1) a01 += t0 * in1[jh];
            if constexpr (NB > 2) a02 += t0 * in2[jh];
            if constexpr (NB > 3) a03 += t0 * in3[jh];
        }
        double* dst0 = out + static_cast<std::size_t>(i) * NB;
        if constexpr (Accumulate) {
            dst0[0] += alpha * a00;
            if constexpr (NB > 1) dst0[1] += alpha * a01;
            if constexpr (NB > 2) dst0[2] += alpha * a02;
            if constexpr (NB > 3) dst0[3] += alpha * a03;
        } else {
            dst0[0] = alpha * a00;
            if constexpr (NB > 1) dst0[1] = alpha * a01;
            if constexpr (NB > 2) dst0[2] = alpha * a02;
            if constexpr (NB > 3) dst0[3] = alpha * a03;
        }
    }
}

template <bool Accumulate, int NB>
inline void gemm_anal_pair_panel(const double* OPENLBM_RESTRICT T_table, int count, int nh,
                                 double alphaR, double alphaI, const double* inR_base,
                                 const double* inI_base, std::size_t level_stride,
                                 double* OPENLBM_RESTRICT outR,
                                 double* OPENLBM_RESTRICT outI) noexcept {
    // 1 mode row x 2 components (Re, Im) x NB levels = 2*NB accumulators (max 8 for NB=4).
    // Sweeps T_table once for both real and imaginary components across all NB levels.
    const double* OPENLBM_RESTRICT r0 = inR_base;
    [[maybe_unused]] const double* OPENLBM_RESTRICT r1 =
        (NB > 1) ? (inR_base + level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT r2 =
        (NB > 2) ? (inR_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT r3 =
        (NB > 3) ? (inR_base + 3 * level_stride) : nullptr;
    const double* OPENLBM_RESTRICT i0 = inI_base;
    [[maybe_unused]] const double* OPENLBM_RESTRICT i1 =
        (NB > 1) ? (inI_base + level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT i2 =
        (NB > 2) ? (inI_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT i3 =
        (NB > 3) ? (inI_base + 3 * level_stride) : nullptr;

    for (int i = 0; i < count; ++i) {
        const double* OPENLBM_RESTRICT T0 = T_table + static_cast<std::size_t>(i) * nh;
        double ar0 = 0.0, ai0 = 0.0;
        [[maybe_unused]] double ar1 = 0.0, ai1 = 0.0;
        [[maybe_unused]] double ar2 = 0.0, ai2 = 0.0;
        [[maybe_unused]] double ar3 = 0.0, ai3 = 0.0;
        for (int jh = 0; jh < nh; ++jh) {
            const double t = T0[jh];
            ar0 += t * r0[jh];
            ai0 += t * i0[jh];
            if constexpr (NB > 1) {
                ar1 += t * r1[jh];
                ai1 += t * i1[jh];
            }
            if constexpr (NB > 2) {
                ar2 += t * r2[jh];
                ai2 += t * i2[jh];
            }
            if constexpr (NB > 3) {
                ar3 += t * r3[jh];
                ai3 += t * i3[jh];
            }
        }
        double* dstR = outR + static_cast<std::size_t>(i) * NB;
        double* dstI = outI + static_cast<std::size_t>(i) * NB;
        if constexpr (Accumulate) {
            dstR[0] += alphaR * ar0;
            dstI[0] += alphaI * ai0;
            if constexpr (NB > 1) {
                dstR[1] += alphaR * ar1;
                dstI[1] += alphaI * ai1;
            }
            if constexpr (NB > 2) {
                dstR[2] += alphaR * ar2;
                dstI[2] += alphaI * ai2;
            }
            if constexpr (NB > 3) {
                dstR[3] += alphaR * ar3;
                dstI[3] += alphaI * ai3;
            }
        } else {
            dstR[0] = alphaR * ar0;
            dstI[0] = alphaI * ai0;
            if constexpr (NB > 1) {
                dstR[1] = alphaR * ar1;
                dstI[1] = alphaI * ai1;
            }
            if constexpr (NB > 2) {
                dstR[2] = alphaR * ar2;
                dstI[2] = alphaI * ai2;
            }
            if constexpr (NB > 3) {
                dstR[3] = alphaR * ar3;
                dstI[3] = alphaI * ai3;
            }
        }
    }
}

// The packed FMA analysis is validated for GCC/Clang AVX2. Keep MSVC/clang-cl on
// the existing analysis implementation: /fp:precise has different contraction
// rules, and its original summation rounding is important near solver tolerances.
#if defined(__AVX2__) && defined(__FMA__) && !defined(_MSC_VER) &&                                 \
    (defined(__GNUC__) || defined(__clang__)) && !defined(OPENLBM_AVX2_ANALYSIS_PACKED_TU)
// Pure layout transpose: each contiguous vector contains one latitude and four independent
// levels. Keep each level's increasing-latitude sum order, without a horizontal reduction.
inline void pack_anal_level4(double* OPENLBM_RESTRICT dst, const double* OPENLBM_RESTRICT src,
                             std::size_t stride, int nh) noexcept {
    int j = 0;
    for (; j + 4 <= nh; j += 4) {
        const __m256d x0 = _mm256_loadu_pd(src + j);
        const __m256d x1 = _mm256_loadu_pd(src + stride + j);
        const __m256d x2 = _mm256_loadu_pd(src + 2 * stride + j);
        const __m256d x3 = _mm256_loadu_pd(src + 3 * stride + j);
        const __m256d p0 = _mm256_unpacklo_pd(x0, x1);
        const __m256d p1 = _mm256_unpackhi_pd(x0, x1);
        const __m256d p2 = _mm256_unpacklo_pd(x2, x3);
        const __m256d p3 = _mm256_unpackhi_pd(x2, x3);
        _mm256_storeu_pd(dst + 4 * j, _mm256_permute2f128_pd(p0, p2, 0x20));
        _mm256_storeu_pd(dst + 4 * j + 4, _mm256_permute2f128_pd(p1, p3, 0x20));
        _mm256_storeu_pd(dst + 4 * j + 8, _mm256_permute2f128_pd(p0, p2, 0x31));
        _mm256_storeu_pd(dst + 4 * j + 12, _mm256_permute2f128_pd(p1, p3, 0x31));
    }
    for (; j < nh; ++j) {
        _mm256_storeu_pd(dst + 4 * j, _mm256_setr_pd(src[j], src[stride + j], src[2 * stride + j],
                                                     src[3 * stride + j]));
    }
}

// GCC 14's canonical portable Release (-O3) rounds each product before
// summing these complete latitude groups. Other flags can contract the old
// scalar loop instead; their original path must retain checkpoint identity.
#if defined(OPENLBM_GCC14_CANONICAL_SCALAR) && defined(__GNUC__) && __GNUC__ == 14 &&              \
    defined(__OPTIMIZE__) && defined(NDEBUG) && !defined(__FAST_MATH__) && !defined(__clang__)
#define OPENLBM_GCC_PACKED_SCALAR_ANALYSIS 1
template <int Rows>
__attribute__((optimize("fp-contract=off"))) inline void
scalar_analysis_rows4(const double* table, int nh, const double* packed_re, const double* packed_im,
                      double* out_re, double* out_im) noexcept {
    __m256d re[Rows], im[Rows];
    for (int q = 0; q < Rows; ++q) {
        re[q] = _mm256_setzero_pd();
        im[q] = _mm256_setzero_pd();
    }
    for (int j = 0; j < nh; ++j) {
        const __m256d r = _mm256_loadu_pd(packed_re + 4 * j);
        const __m256d v = _mm256_loadu_pd(packed_im + 4 * j);
        for (int q = 0; q < Rows; ++q) {
            const __m256d w = _mm256_set1_pd(table[static_cast<std::size_t>(q) * nh + j]);
            re[q] = _mm256_add_pd(re[q], _mm256_mul_pd(w, r));
            im[q] = _mm256_add_pd(im[q], _mm256_mul_pd(w, v));
        }
    }
    for (int q = 0; q < Rows; ++q) {
        _mm256_storeu_pd(out_re + 4 * q, re[q]);
        _mm256_storeu_pd(out_im + 4 * q, im[q]);
    }
}

// Called only for a four-level panel after its FFT has finished. The per-thread
// FFT arrays are free, so this packs without allocating or growing scratch.
inline void scalar_analysis_four(const double* table, int count, int nh, const double* re,
                                 const double* im, std::size_t stride, double* out_re,
                                 double* out_im, const detail::SpectralScratchView& sc) noexcept {
    double* pr = sc.fft_buf0_re;
    double* pi = sc.fft_buf0_im;
    pack_anal_level4(pr, re, stride, nh);
    pack_anal_level4(pi, im, stride, nh);
    auto rows = [&]<int N>(int i) {
        scalar_analysis_rows4<N>(table + static_cast<std::size_t>(i) * nh, nh, pr, pi,
                                 out_re + 4 * i, out_im + 4 * i);
    };
    int i = 0;
    for (; i + 4 <= count; i += 4)
        rows.template operator()<4>(i);
    if (i + 2 <= count) {
        rows.template operator()<2>(i);
        i += 2;
    }
    if (i < count) rows.template operator()<1>(i);
}
#endif

template <bool Accumulate, bool Quad>
inline void gemm_anal_level4(const double* OPENLBM_RESTRICT table, int count, int nh, double a0,
                             double a1, [[maybe_unused]] double a2, [[maybe_unused]] double a3,
                             const double* in0, const double* in1,
                             [[maybe_unused]] const double* in2, [[maybe_unused]] const double* in3,
                             std::size_t stride, double* OPENLBM_RESTRICT out0,
                             double* OPENLBM_RESTRICT out1,
                             [[maybe_unused]] double* OPENLBM_RESTRICT out2,
                             [[maybe_unused]] double* OPENLBM_RESTRICT out3,
                             const detail::SpectralScratchView& sc) noexcept {
    // FFTs for this batch have finished; borrow the thread-exclusive work arrays.
    // Each has 4*nlon doubles, and the caller has checked nh <= nlon.
    static_assert(detail::SpectralKernelContext::kFftBatch >= 4);
    // Both optional-output and dual-output panels use the same FMA accumulation
    // and alpha/store sequence per component, so requesting a second output
    // never changes the requested output's rounding. The single-output form
    // instantiates only two vectors and never touches the other two buffers.
    double* OPENLBM_RESTRICT p0 = sc.fft_buf0_re;
    double* OPENLBM_RESTRICT p1 = sc.fft_buf0_im;
    [[maybe_unused]] double* OPENLBM_RESTRICT p2 = sc.fft_buf1_re;
    [[maybe_unused]] double* OPENLBM_RESTRICT p3 = sc.fft_buf1_im;
    pack_anal_level4(p0, in0, stride, nh);
    pack_anal_level4(p1, in1, stride, nh);
    if constexpr (Quad) {
        pack_anal_level4(p2, in2, stride, nh);
        pack_anal_level4(p3, in3, stride, nh);
    }
    const __m256d va0 = _mm256_set1_pd(a0), va1 = _mm256_set1_pd(a1);
    [[maybe_unused]] const __m256d va2 = _mm256_set1_pd(a2), va3 = _mm256_set1_pd(a3);
    for (int i = 0; i < count;) {
        const double* row = table + static_cast<std::size_t>(i) * nh;
        __m256d v0 = _mm256_setzero_pd(), v1 = _mm256_setzero_pd();
        __m256d v2 = _mm256_setzero_pd(), v3 = _mm256_setzero_pd();
        __m256d w0 = _mm256_setzero_pd(), w1 = _mm256_setzero_pd();
        __m256d w2 = _mm256_setzero_pd(), w3 = _mm256_setzero_pd();
        // Two mode rows share the same packed inputs and provide independent accumulation chains.
        const bool two = i + 1 < count;
        if (two) {
            for (int j = 0; j < nh; ++j) {
                const __m256d t = _mm256_set1_pd(row[j]), u = _mm256_set1_pd(row[nh + j]);
                const __m256d x0 = _mm256_loadu_pd(p0 + 4 * j);
                const __m256d x1 = _mm256_loadu_pd(p1 + 4 * j);
                v0 = _mm256_fmadd_pd(t, x0, v0);
                w0 = _mm256_fmadd_pd(u, x0, w0);
                v1 = _mm256_fmadd_pd(t, x1, v1);
                w1 = _mm256_fmadd_pd(u, x1, w1);
                if constexpr (Quad) {
                    const __m256d x2 = _mm256_loadu_pd(p2 + 4 * j);
                    const __m256d x3 = _mm256_loadu_pd(p3 + 4 * j);
                    v2 = _mm256_fmadd_pd(t, x2, v2);
                    w2 = _mm256_fmadd_pd(u, x2, w2);
                    v3 = _mm256_fmadd_pd(t, x3, v3);
                    w3 = _mm256_fmadd_pd(u, x3, w3);
                }
            }
        } else {
            for (int j = 0; j < nh; ++j) {
                const __m256d t = _mm256_set1_pd(row[j]);
                v0 = _mm256_fmadd_pd(t, _mm256_loadu_pd(p0 + 4 * j), v0);
                v1 = _mm256_fmadd_pd(t, _mm256_loadu_pd(p1 + 4 * j), v1);
                if constexpr (Quad) {
                    v2 = _mm256_fmadd_pd(t, _mm256_loadu_pd(p2 + 4 * j), v2);
                    v3 = _mm256_fmadd_pd(t, _mm256_loadu_pd(p3 + 4 * j), v3);
                }
            }
        }
        auto store = [&](int r, __m256d y0, __m256d y1, [[maybe_unused]] __m256d y2,
                         [[maybe_unused]] __m256d y3) {
            const auto off = static_cast<std::size_t>(r) * 4;
            if constexpr (Accumulate) {
                y0 = _mm256_fmadd_pd(va0, y0, _mm256_loadu_pd(out0 + off));
                y1 = _mm256_fmadd_pd(va1, y1, _mm256_loadu_pd(out1 + off));
                if constexpr (Quad) {
                    y2 = _mm256_fmadd_pd(va2, y2, _mm256_loadu_pd(out2 + off));
                    y3 = _mm256_fmadd_pd(va3, y3, _mm256_loadu_pd(out3 + off));
                }
            } else {
                y0 = _mm256_mul_pd(va0, y0);
                y1 = _mm256_mul_pd(va1, y1);
                if constexpr (Quad) {
                    y2 = _mm256_mul_pd(va2, y2);
                    y3 = _mm256_mul_pd(va3, y3);
                }
            }
            _mm256_storeu_pd(out0 + off, y0);
            _mm256_storeu_pd(out1 + off, y1);
            if constexpr (Quad) {
                _mm256_storeu_pd(out2 + off, y2);
                _mm256_storeu_pd(out3 + off, y3);
            }
        };
        store(i, v0, v1, v2, v3);
        if (two) store(i + 1, w0, w1, w2, w3);
        i += two ? 2 : 1;
    }
}
#endif

#if defined(OPENLBM_AVX2_ANALYSIS_PACKED_TU) && defined(__AVX2__) &&                               \
    (defined(__FMA__) || defined(_MSC_VER))
// Minimum number of mode rows in a parity panel required to amortize the input transpose.
inline constexpr int kPackedAnalMinCount = 2;

// Pure layout transpose: each contiguous vector contains one latitude and NB independent
// levels (zero-padded for lanes >= NB). Keeps each level's increasing-latitude sum order,
// without a horizontal reduction.
template <int NB>
inline void pack_anal_levels(double* OPENLBM_RESTRICT dst, const double* OPENLBM_RESTRICT src,
                             std::size_t stride, int nh) noexcept {
    static_assert(NB >= 2 && NB <= 4);
    const __m256d zero = _mm256_setzero_pd();
    int j = 0;
    for (; j + 4 <= nh; j += 4) {
        const __m256d x0 = _mm256_loadu_pd(src + j);
        const __m256d x1 = _mm256_loadu_pd(src + stride + j);
        __m256d x2 = zero;
        __m256d x3 = zero;
        if constexpr (NB > 2) {
            x2 = _mm256_loadu_pd(src + 2 * stride + j);
        }
        if constexpr (NB > 3) {
            x3 = _mm256_loadu_pd(src + 3 * stride + j);
        }
        const __m256d p0 = _mm256_unpacklo_pd(x0, x1);
        const __m256d p1 = _mm256_unpackhi_pd(x0, x1);
        const __m256d p2 = _mm256_unpacklo_pd(x2, x3);
        const __m256d p3 = _mm256_unpackhi_pd(x2, x3);
        _mm256_storeu_pd(dst + 4 * j, _mm256_permute2f128_pd(p0, p2, 0x20));
        _mm256_storeu_pd(dst + 4 * j + 4, _mm256_permute2f128_pd(p1, p3, 0x20));
        _mm256_storeu_pd(dst + 4 * j + 8, _mm256_permute2f128_pd(p0, p2, 0x31));
        _mm256_storeu_pd(dst + 4 * j + 12, _mm256_permute2f128_pd(p1, p3, 0x31));
    }
    for (; j < nh; ++j) {
        double v2 = 0.0;
        double v3 = 0.0;
        if constexpr (NB > 2) {
            v2 = src[2 * stride + j];
        }
        if constexpr (NB > 3) {
            v3 = src[3 * stride + j];
        }
        _mm256_storeu_pd(dst + 4 * j, _mm256_setr_pd(src[j], src[stride + j], v2, v3));
    }
}

template <bool Accumulate, int NB>
inline void store_anal_packed_lane(double* OPENLBM_RESTRICT out, std::size_t off, __m256d va,
                                   __m256d y) noexcept {
    static_assert(NB >= 2 && NB <= 4);
    if constexpr (NB == 4) {
        if constexpr (Accumulate) {
            y = _mm256_fmadd_pd(va, y, _mm256_loadu_pd(out + off));
        } else {
            y = _mm256_mul_pd(va, y);
        }
        _mm256_storeu_pd(out + off, y);
    } else if constexpr (NB == 2) {
        const __m128d va128 = _mm256_castpd256_pd128(va);
        __m128d y128 = _mm256_castpd256_pd128(y);
        if constexpr (Accumulate) {
            y128 = _mm_fmadd_pd(va128, y128, _mm_loadu_pd(out + off));
        } else {
            y128 = _mm_mul_pd(va128, y128);
        }
        _mm_storeu_pd(out + off, y128);
    } else {
        // NB == 3: write active lanes [0..1] via 128-bit store and lane [2] via scalar store.
        const __m128d va128 = _mm256_castpd256_pd128(va);
        __m128d lo = _mm256_castpd256_pd128(y);
        __m128d hi = _mm256_extractf128_pd(y, 1);
        if constexpr (Accumulate) {
            lo = _mm_fmadd_pd(va128, lo, _mm_loadu_pd(out + off));
            hi = _mm_fmadd_sd(va128, hi, _mm_load_sd(out + off + 2));
        } else {
            lo = _mm_mul_pd(va128, lo);
            hi = _mm_mul_sd(va128, hi);
        }
        _mm_storeu_pd(out + off, lo);
        _mm_store_sd(out + off + 2, hi);
    }
}

inline void pack_anal_pair_nb2(double* OPENLBM_RESTRICT dst, const double* OPENLBM_RESTRICT src0,
                               const double* OPENLBM_RESTRICT src1, std::size_t stride,
                               int nh) noexcept {
    int j = 0;
    for (; j + 4 <= nh; j += 4) {
        const __m256d x0 = _mm256_loadu_pd(src0 + j);
        const __m256d x1 = _mm256_loadu_pd(src0 + stride + j);
        const __m256d x2 = _mm256_loadu_pd(src1 + j);
        const __m256d x3 = _mm256_loadu_pd(src1 + stride + j);
        const __m256d p0 = _mm256_unpacklo_pd(x0, x1);
        const __m256d p1 = _mm256_unpackhi_pd(x0, x1);
        const __m256d p2 = _mm256_unpacklo_pd(x2, x3);
        const __m256d p3 = _mm256_unpackhi_pd(x2, x3);
        _mm256_storeu_pd(dst + 4 * j, _mm256_permute2f128_pd(p0, p2, 0x20));
        _mm256_storeu_pd(dst + 4 * j + 4, _mm256_permute2f128_pd(p1, p3, 0x20));
        _mm256_storeu_pd(dst + 4 * j + 8, _mm256_permute2f128_pd(p0, p2, 0x31));
        _mm256_storeu_pd(dst + 4 * j + 12, _mm256_permute2f128_pd(p1, p3, 0x31));
    }
    for (; j < nh; ++j) {
        _mm256_storeu_pd(dst + 4 * j,
                         _mm256_setr_pd(src0[j], src0[stride + j], src1[j], src1[stride + j]));
    }
}

template <bool Accumulate>
inline void store_anal_pair_nb2(double* OPENLBM_RESTRICT out0, double* OPENLBM_RESTRICT out1,
                                std::size_t off, __m256d va01, __m256d y01) noexcept {
    const __m128d va0 = _mm256_castpd256_pd128(va01);
    const __m128d va1 = _mm256_extractf128_pd(va01, 1);
    __m128d y0 = _mm256_castpd256_pd128(y01);
    __m128d y1 = _mm256_extractf128_pd(y01, 1);
    if constexpr (Accumulate) {
        y0 = _mm_fmadd_pd(va0, y0, _mm_loadu_pd(out0 + off));
        y1 = _mm_fmadd_pd(va1, y1, _mm_loadu_pd(out1 + off));
    } else {
        y0 = _mm_mul_pd(va0, y0);
        y1 = _mm_mul_pd(va1, y1);
    }
    _mm_storeu_pd(out0 + off, y0);
    _mm_storeu_pd(out1 + off, y1);
}

template <bool Accumulate, int NB, int NumComp>
inline void gemm_anal_packed(const double* OPENLBM_RESTRICT table, int count, int nh, double a0,
                             [[maybe_unused]] double a1, [[maybe_unused]] double a2,
                             [[maybe_unused]] double a3, const double* in0,
                             [[maybe_unused]] const double* in1, [[maybe_unused]] const double* in2,
                             [[maybe_unused]] const double* in3, std::size_t stride,
                             double* OPENLBM_RESTRICT out0,
                             [[maybe_unused]] double* OPENLBM_RESTRICT out1,
                             [[maybe_unused]] double* OPENLBM_RESTRICT out2,
                             [[maybe_unused]] double* OPENLBM_RESTRICT out3,
                             const detail::SpectralScratchView& sc) noexcept {
    // FFTs for this batch have finished; borrow the thread-exclusive work arrays.
    // Each has 4*nlon doubles, and the caller has checked nh <= nlon.
    static_assert(NB >= 2 && NB <= 4);
    static_assert(NumComp == 1 || NumComp == 2 || NumComp == 4);
    static_assert(detail::SpectralKernelContext::kFftBatch >= 4);
    // Single-, pair-, and quad-output forms use the exact same increasing-latitude
    // FMA accumulation and alpha/store sequence per component, so requesting a second
    // output never changes the requested output's rounding.
    if constexpr (NB == 2 && NumComp >= 2) {
        // Pack 2 levels x 2 components into all 4 lanes of each __m256d vector
        // ([c0_L0, c0_L1, c1_L0, c1_L1]), achieving 100% AVX2 lane utilization.
        double* OPENLBM_RESTRICT p01 = sc.fft_buf0_re;
        [[maybe_unused]] double* OPENLBM_RESTRICT p23 = sc.fft_buf0_im;
        pack_anal_pair_nb2(p01, in0, in1, stride, nh);
        if constexpr (NumComp == 4) {
            pack_anal_pair_nb2(p23, in2, in3, stride, nh);
        }
        const __m256d va01 = _mm256_setr_pd(a0, a0, a1, a1);
        [[maybe_unused]] const __m256d va23 =
            (NumComp == 4) ? _mm256_setr_pd(a2, a2, a3, a3) : _mm256_setzero_pd();

        auto run_rows_nb2 = [&]<int Rows>(int i) {
            const double* row = table + static_cast<std::size_t>(i) * nh;
            __m256d acc01[Rows];
            [[maybe_unused]] __m256d acc23[Rows];
            for (int q = 0; q < Rows; ++q) {
                acc01[q] = _mm256_setzero_pd();
                if constexpr (NumComp == 4) {
                    acc23[q] = _mm256_setzero_pd();
                }
            }
            for (int j = 0; j < nh; ++j) {
                const __m256d x01 = _mm256_loadu_pd(p01 + 4 * j);
                [[maybe_unused]] __m256d x23;
                if constexpr (NumComp == 4) {
                    x23 = _mm256_loadu_pd(p23 + 4 * j);
                }
                for (int q = 0; q < Rows; ++q) {
                    const __m256d t = _mm256_set1_pd(row[static_cast<std::size_t>(q) * nh + j]);
                    acc01[q] = _mm256_fmadd_pd(t, x01, acc01[q]);
                    if constexpr (NumComp == 4) {
                        acc23[q] = _mm256_fmadd_pd(t, x23, acc23[q]);
                    }
                }
            }
            for (int q = 0; q < Rows; ++q) {
                const auto off = static_cast<std::size_t>(i + q) * 2;
                store_anal_pair_nb2<Accumulate>(out0, out1, off, va01, acc01[q]);
                if constexpr (NumComp == 4) {
                    store_anal_pair_nb2<Accumulate>(out2, out3, off, va23, acc23[q]);
                }
            }
        };

        int i = 0;
        for (; i + 4 <= count; i += 4) {
            run_rows_nb2.template operator()<4>(i);
        }
        if (i + 2 <= count) {
            run_rows_nb2.template operator()<2>(i);
            i += 2;
        }
        if (i < count) {
            run_rows_nb2.template operator()<1>(i);
        }
        return;
    } else {
        double* OPENLBM_RESTRICT p0 = sc.fft_buf0_re;
        [[maybe_unused]] double* OPENLBM_RESTRICT p1 = sc.fft_buf0_im;
        [[maybe_unused]] double* OPENLBM_RESTRICT p2 = sc.fft_buf1_re;
        [[maybe_unused]] double* OPENLBM_RESTRICT p3 = sc.fft_buf1_im;
        pack_anal_levels<NB>(p0, in0, stride, nh);
        if constexpr (NumComp >= 2) {
            pack_anal_levels<NB>(p1, in1, stride, nh);
        }
        if constexpr (NumComp == 4) {
            pack_anal_levels<NB>(p2, in2, stride, nh);
            pack_anal_levels<NB>(p3, in3, stride, nh);
        }
        const __m256d va0 = _mm256_set1_pd(a0);
        [[maybe_unused]] const __m256d va1 =
            (NumComp >= 2) ? _mm256_set1_pd(a1) : _mm256_setzero_pd();
        [[maybe_unused]] const __m256d va2 =
            (NumComp == 4) ? _mm256_set1_pd(a2) : _mm256_setzero_pd();
        [[maybe_unused]] const __m256d va3 =
            (NumComp == 4) ? _mm256_set1_pd(a3) : _mm256_setzero_pd();

        auto run_rows = [&]<int Rows>(int i) {
            const double* row = table + static_cast<std::size_t>(i) * nh;
            __m256d acc0[Rows];
            [[maybe_unused]] __m256d acc1[Rows];
            [[maybe_unused]] __m256d acc2[Rows];
            [[maybe_unused]] __m256d acc3[Rows];
            for (int q = 0; q < Rows; ++q) {
                acc0[q] = _mm256_setzero_pd();
                if constexpr (NumComp >= 2) {
                    acc1[q] = _mm256_setzero_pd();
                }
                if constexpr (NumComp == 4) {
                    acc2[q] = _mm256_setzero_pd();
                    acc3[q] = _mm256_setzero_pd();
                }
            }
            for (int j = 0; j < nh; ++j) {
                const __m256d x0 = _mm256_loadu_pd(p0 + 4 * j);
                [[maybe_unused]] __m256d x1;
                [[maybe_unused]] __m256d x2;
                [[maybe_unused]] __m256d x3;
                if constexpr (NumComp >= 2) {
                    x1 = _mm256_loadu_pd(p1 + 4 * j);
                }
                if constexpr (NumComp == 4) {
                    x2 = _mm256_loadu_pd(p2 + 4 * j);
                    x3 = _mm256_loadu_pd(p3 + 4 * j);
                }
                for (int q = 0; q < Rows; ++q) {
                    const __m256d t = _mm256_set1_pd(row[static_cast<std::size_t>(q) * nh + j]);
                    acc0[q] = _mm256_fmadd_pd(t, x0, acc0[q]);
                    if constexpr (NumComp >= 2) {
                        acc1[q] = _mm256_fmadd_pd(t, x1, acc1[q]);
                    }
                    if constexpr (NumComp == 4) {
                        acc2[q] = _mm256_fmadd_pd(t, x2, acc2[q]);
                        acc3[q] = _mm256_fmadd_pd(t, x3, acc3[q]);
                    }
                }
            }
            for (int q = 0; q < Rows; ++q) {
                const auto off = static_cast<std::size_t>(i + q) * NB;
                store_anal_packed_lane<Accumulate, NB>(out0, off, va0, acc0[q]);
                if constexpr (NumComp >= 2) {
                    store_anal_packed_lane<Accumulate, NB>(out1, off, va1, acc1[q]);
                }
                if constexpr (NumComp == 4) {
                    store_anal_packed_lane<Accumulate, NB>(out2, off, va2, acc2[q]);
                    store_anal_packed_lane<Accumulate, NB>(out3, off, va3, acc3[q]);
                }
            }
        };

        int i = 0;
        if constexpr (NumComp <= 2) {
            for (; i + 4 <= count; i += 4) {
                run_rows.template operator()<4>(i);
            }
            if (i + 2 <= count) {
                run_rows.template operator()<2>(i);
                i += 2;
            }
            if (i < count) {
                run_rows.template operator()<1>(i);
            }
        } else {
            for (; i + 2 <= count; i += 2) {
                run_rows.template operator()<2>(i);
            }
            if (i < count) {
                run_rows.template operator()<1>(i);
            }
        }
    }
}
#endif

template <bool Accumulate, int NB>
inline void gemm_anal_quad_panel(const double* OPENLBM_RESTRICT T_table, int count, int nh,
                                 double alphaAR, double alphaAI, double alphaBR, double alphaBI,
                                 const double* inAR_base, const double* inAI_base,
                                 const double* inBR_base, const double* inBI_base,
                                 std::size_t level_stride, double* OPENLBM_RESTRICT outAR,
                                 double* OPENLBM_RESTRICT outAI, double* OPENLBM_RESTRICT outBR,
                                 double* OPENLBM_RESTRICT outBI) noexcept {
    // Sweeps each row of T_table once from L2/L3 across both output pairs (A and B).
    // For NB <= 2, computes all 4*NB <= 8 accumulators in a single inner jh loop.
    // For NB > 2, runs two consecutive L1-resident passes over T0 (<= 8 accumulators each)
    // to avoid SIMD register spilling on 16-register AVX2 targets.
    const double* OPENLBM_RESTRICT ar0p = inAR_base;
    [[maybe_unused]] const double* OPENLBM_RESTRICT ar1p =
        (NB > 1) ? (inAR_base + level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT ar2p =
        (NB > 2) ? (inAR_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT ar3p =
        (NB > 3) ? (inAR_base + 3 * level_stride) : nullptr;
    const double* OPENLBM_RESTRICT ai0p = inAI_base;
    [[maybe_unused]] const double* OPENLBM_RESTRICT ai1p =
        (NB > 1) ? (inAI_base + level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT ai2p =
        (NB > 2) ? (inAI_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT ai3p =
        (NB > 3) ? (inAI_base + 3 * level_stride) : nullptr;
    const double* OPENLBM_RESTRICT br0p = inBR_base;
    [[maybe_unused]] const double* OPENLBM_RESTRICT br1p =
        (NB > 1) ? (inBR_base + level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT br2p =
        (NB > 2) ? (inBR_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT br3p =
        (NB > 3) ? (inBR_base + 3 * level_stride) : nullptr;
    const double* OPENLBM_RESTRICT bi0p = inBI_base;
    [[maybe_unused]] const double* OPENLBM_RESTRICT bi1p =
        (NB > 1) ? (inBI_base + level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT bi2p =
        (NB > 2) ? (inBI_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT bi3p =
        (NB > 3) ? (inBI_base + 3 * level_stride) : nullptr;

    for (int i = 0; i < count; ++i) {
        const double* OPENLBM_RESTRICT T0 = T_table + static_cast<std::size_t>(i) * nh;
        double ar0 = 0.0, ai0 = 0.0, br0 = 0.0, bi0 = 0.0;
        [[maybe_unused]] double ar1 = 0.0, ai1 = 0.0, br1 = 0.0, bi1 = 0.0;
        [[maybe_unused]] double ar2 = 0.0, ai2 = 0.0, br2 = 0.0, bi2 = 0.0;
        [[maybe_unused]] double ar3 = 0.0, ai3 = 0.0, br3 = 0.0, bi3 = 0.0;
        if constexpr (NB <= 2) {
            for (int jh = 0; jh < nh; ++jh) {
                const double t = T0[jh];
                ar0 += t * ar0p[jh];
                ai0 += t * ai0p[jh];
                br0 += t * br0p[jh];
                bi0 += t * bi0p[jh];
                if constexpr (NB > 1) {
                    ar1 += t * ar1p[jh];
                    ai1 += t * ai1p[jh];
                    br1 += t * br1p[jh];
                    bi1 += t * bi1p[jh];
                }
            }
        } else {
            for (int jh = 0; jh < nh; ++jh) {
                const double t = T0[jh];
                ar0 += t * ar0p[jh];
                ai0 += t * ai0p[jh];
                ar1 += t * ar1p[jh];
                ai1 += t * ai1p[jh];
                ar2 += t * ar2p[jh];
                ai2 += t * ai2p[jh];
                if constexpr (NB > 3) {
                    ar3 += t * ar3p[jh];
                    ai3 += t * ai3p[jh];
                }
            }
            for (int jh = 0; jh < nh; ++jh) {
                const double t = T0[jh];
                br0 += t * br0p[jh];
                bi0 += t * bi0p[jh];
                br1 += t * br1p[jh];
                bi1 += t * bi1p[jh];
                br2 += t * br2p[jh];
                bi2 += t * bi2p[jh];
                if constexpr (NB > 3) {
                    br3 += t * br3p[jh];
                    bi3 += t * bi3p[jh];
                }
            }
        }
        const std::size_t off = static_cast<std::size_t>(i) * NB;
        double* dstAR = outAR + off;
        double* dstAI = outAI + off;
        double* dstBR = outBR + off;
        double* dstBI = outBI + off;
        if constexpr (Accumulate) {
            dstAR[0] += alphaAR * ar0;
            dstAI[0] += alphaAI * ai0;
            dstBR[0] += alphaBR * br0;
            dstBI[0] += alphaBI * bi0;
            if constexpr (NB > 1) {
                dstAR[1] += alphaAR * ar1;
                dstAI[1] += alphaAI * ai1;
                dstBR[1] += alphaBR * br1;
                dstBI[1] += alphaBI * bi1;
            }
            if constexpr (NB > 2) {
                dstAR[2] += alphaAR * ar2;
                dstAI[2] += alphaAI * ai2;
                dstBR[2] += alphaBR * br2;
                dstBI[2] += alphaBI * bi2;
            }
            if constexpr (NB > 3) {
                dstAR[3] += alphaAR * ar3;
                dstAI[3] += alphaAI * ai3;
                dstBR[3] += alphaBR * br3;
                dstBI[3] += alphaBI * bi3;
            }
        } else {
            dstAR[0] = alphaAR * ar0;
            dstAI[0] = alphaAI * ai0;
            dstBR[0] = alphaBR * br0;
            dstBI[0] = alphaBI * bi0;
            if constexpr (NB > 1) {
                dstAR[1] = alphaAR * ar1;
                dstAI[1] = alphaAI * ai1;
                dstBR[1] = alphaBR * br1;
                dstBI[1] = alphaBI * bi1;
            }
            if constexpr (NB > 2) {
                dstAR[2] = alphaAR * ar2;
                dstAI[2] = alphaAI * ai2;
                dstBR[2] = alphaBR * br2;
                dstBI[2] = alphaBI * bi2;
            }
            if constexpr (NB > 3) {
                dstAR[3] = alphaAR * ar3;
                dstAI[3] = alphaAI * ai3;
                dstBR[3] = alphaBR * br3;
                dstBI[3] = alphaBI * bi3;
            }
        }
    }
}

template <bool Accumulate, int NB>
inline void gemm_anal_panel(const double* OPENLBM_RESTRICT T_table, int count, int nh, double alpha,
                            const double* in_base, std::size_t level_stride,
                            double* OPENLBM_RESTRICT out) noexcept {
    gemm_anal_panel_impl<Accumulate, NB>(T_table, count, nh, alpha, in_base,
                                         (NB > 1) ? (in_base + level_stride) : nullptr,
                                         (NB > 2) ? (in_base + 2 * level_stride) : nullptr,
                                         (NB > 3) ? (in_base + 3 * level_stride) : nullptr, out);
}

#if defined(OPENLBM_AVX2_ANALYSIS_PANELS_TU) && defined(__AVX2__) &&                               \
    (defined(__FMA__) || defined(_MSC_VER))
inline double hsum256_pd(__m256d v) noexcept {
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d sum2 = _mm_add_pd(lo, hi);
    const __m128d hi64 = _mm_unpackhi_pd(sum2, sum2);
    return _mm_cvtsd_f64(_mm_add_sd(sum2, hi64));
}

template <bool Accumulate, int NB>
inline void store_anal_panel_row_avx2_fma(double* OPENLBM_RESTRICT dst, double alpha, double a0,
                                          [[maybe_unused]] double a1, [[maybe_unused]] double a2,
                                          [[maybe_unused]] double a3) noexcept {
    if constexpr (Accumulate) {
        dst[0] += alpha * a0;
        if constexpr (NB > 1) dst[1] += alpha * a1;
        if constexpr (NB > 2) dst[2] += alpha * a2;
        if constexpr (NB > 3) dst[3] += alpha * a3;
    } else {
        dst[0] = alpha * a0;
        if constexpr (NB > 1) dst[1] = alpha * a1;
        if constexpr (NB > 2) dst[2] = alpha * a2;
        if constexpr (NB > 3) dst[3] = alpha * a3;
    }
}

template <int NB>
inline void reduce_anal_pair_row_avx2_fma(
    const double* OPENLBM_RESTRICT T0, int nh, const double* OPENLBM_RESTRICT r0,
    [[maybe_unused]] const double* OPENLBM_RESTRICT r1,
    [[maybe_unused]] const double* OPENLBM_RESTRICT r2,
    [[maybe_unused]] const double* OPENLBM_RESTRICT r3, const double* OPENLBM_RESTRICT i0,
    [[maybe_unused]] const double* OPENLBM_RESTRICT i1,
    [[maybe_unused]] const double* OPENLBM_RESTRICT i2,
    [[maybe_unused]] const double* OPENLBM_RESTRICT i3, double& ar0, [[maybe_unused]] double& ar1,
    [[maybe_unused]] double& ar2, [[maybe_unused]] double& ar3, double& ai0,
    [[maybe_unused]] double& ai1, [[maybe_unused]] double& ai2,
    [[maybe_unused]] double& ai3) noexcept {
    int jh = 0;
    __m256d vr0 = _mm256_setzero_pd(), vi0 = _mm256_setzero_pd();
    [[maybe_unused]] __m256d vr1 = _mm256_setzero_pd(), vi1 = _mm256_setzero_pd();
    [[maybe_unused]] __m256d vr2 = _mm256_setzero_pd(), vi2 = _mm256_setzero_pd();
    [[maybe_unused]] __m256d vr3 = _mm256_setzero_pd(), vi3 = _mm256_setzero_pd();
    for (; jh + 4 <= nh; jh += 4) {
        const __m256d t = _mm256_loadu_pd(T0 + jh);
        vr0 = _mm256_fmadd_pd(t, _mm256_loadu_pd(r0 + jh), vr0);
        vi0 = _mm256_fmadd_pd(t, _mm256_loadu_pd(i0 + jh), vi0);
        if constexpr (NB > 1) {
            vr1 = _mm256_fmadd_pd(t, _mm256_loadu_pd(r1 + jh), vr1);
            vi1 = _mm256_fmadd_pd(t, _mm256_loadu_pd(i1 + jh), vi1);
        }
        if constexpr (NB > 2) {
            vr2 = _mm256_fmadd_pd(t, _mm256_loadu_pd(r2 + jh), vr2);
            vi2 = _mm256_fmadd_pd(t, _mm256_loadu_pd(i2 + jh), vi2);
        }
        if constexpr (NB > 3) {
            vr3 = _mm256_fmadd_pd(t, _mm256_loadu_pd(r3 + jh), vr3);
            vi3 = _mm256_fmadd_pd(t, _mm256_loadu_pd(i3 + jh), vi3);
        }
    }
    double sr0 = hsum256_pd(vr0);
    double si0 = hsum256_pd(vi0);
    [[maybe_unused]] double sr1 = 0.0, si1 = 0.0;
    [[maybe_unused]] double sr2 = 0.0, si2 = 0.0;
    [[maybe_unused]] double sr3 = 0.0, si3 = 0.0;
    if constexpr (NB > 1) {
        sr1 = hsum256_pd(vr1);
        si1 = hsum256_pd(vi1);
    }
    if constexpr (NB > 2) {
        sr2 = hsum256_pd(vr2);
        si2 = hsum256_pd(vi2);
    }
    if constexpr (NB > 3) {
        sr3 = hsum256_pd(vr3);
        si3 = hsum256_pd(vi3);
    }
    for (; jh < nh; ++jh) {
        const double t = T0[jh];
        sr0 += t * r0[jh];
        si0 += t * i0[jh];
        if constexpr (NB > 1) {
            sr1 += t * r1[jh];
            si1 += t * i1[jh];
        }
        if constexpr (NB > 2) {
            sr2 += t * r2[jh];
            si2 += t * i2[jh];
        }
        if constexpr (NB > 3) {
            sr3 += t * r3[jh];
            si3 += t * i3[jh];
        }
    }
    ar0 = sr0;
    ai0 = si0;
    if constexpr (NB > 1) {
        ar1 = sr1;
        ai1 = si1;
    }
    if constexpr (NB > 2) {
        ar2 = sr2;
        ai2 = si2;
    }
    if constexpr (NB > 3) {
        ar3 = sr3;
        ai3 = si3;
    }
}

template <bool Accumulate, int NB>
inline void gemm_anal_panel_impl_avx2_fma(const double* OPENLBM_RESTRICT T_table, int count, int nh,
                                          double alpha, const double* OPENLBM_RESTRICT in0,
                                          [[maybe_unused]] const double* OPENLBM_RESTRICT in1,
                                          [[maybe_unused]] const double* OPENLBM_RESTRICT in2,
                                          [[maybe_unused]] const double* OPENLBM_RESTRICT in3,
                                          double* OPENLBM_RESTRICT out) noexcept {
    int i = 0;
    for (; i + 2 <= count; i += 2) {
        const double* OPENLBM_RESTRICT T0 = T_table + static_cast<std::size_t>(i) * nh;
        const double* OPENLBM_RESTRICT T1 = T_table + static_cast<std::size_t>(i + 1) * nh;
        double a00 = 0.0, a10 = 0.0;
        [[maybe_unused]] double a01 = 0.0, a11 = 0.0;
        [[maybe_unused]] double a02 = 0.0, a12 = 0.0;
        [[maybe_unused]] double a03 = 0.0, a13 = 0.0;
        int jh = 0;
        __m256d v00 = _mm256_setzero_pd(), v10 = _mm256_setzero_pd();
        [[maybe_unused]] __m256d v01 = _mm256_setzero_pd(), v11 = _mm256_setzero_pd();
        [[maybe_unused]] __m256d v02 = _mm256_setzero_pd(), v12 = _mm256_setzero_pd();
        [[maybe_unused]] __m256d v03 = _mm256_setzero_pd(), v13 = _mm256_setzero_pd();
        for (; jh + 4 <= nh; jh += 4) {
            const __m256d t0 = _mm256_loadu_pd(T0 + jh);
            const __m256d t1 = _mm256_loadu_pd(T1 + jh);
            const __m256d x0 = _mm256_loadu_pd(in0 + jh);
            v00 = _mm256_fmadd_pd(t0, x0, v00);
            v10 = _mm256_fmadd_pd(t1, x0, v10);
            if constexpr (NB > 1) {
                const __m256d x1 = _mm256_loadu_pd(in1 + jh);
                v01 = _mm256_fmadd_pd(t0, x1, v01);
                v11 = _mm256_fmadd_pd(t1, x1, v11);
            }
            if constexpr (NB > 2) {
                const __m256d x2 = _mm256_loadu_pd(in2 + jh);
                v02 = _mm256_fmadd_pd(t0, x2, v02);
                v12 = _mm256_fmadd_pd(t1, x2, v12);
            }
            if constexpr (NB > 3) {
                const __m256d x3 = _mm256_loadu_pd(in3 + jh);
                v03 = _mm256_fmadd_pd(t0, x3, v03);
                v13 = _mm256_fmadd_pd(t1, x3, v13);
            }
        }
        a00 = hsum256_pd(v00);
        a10 = hsum256_pd(v10);
        if constexpr (NB > 1) {
            a01 = hsum256_pd(v01);
            a11 = hsum256_pd(v11);
        }
        if constexpr (NB > 2) {
            a02 = hsum256_pd(v02);
            a12 = hsum256_pd(v12);
        }
        if constexpr (NB > 3) {
            a03 = hsum256_pd(v03);
            a13 = hsum256_pd(v13);
        }
        for (; jh < nh; ++jh) {
            const double t0 = T0[jh];
            const double t1 = T1[jh];
            const double x0 = in0[jh];
            a00 += t0 * x0;
            a10 += t1 * x0;
            if constexpr (NB > 1) {
                const double x1 = in1[jh];
                a01 += t0 * x1;
                a11 += t1 * x1;
            }
            if constexpr (NB > 2) {
                const double x2 = in2[jh];
                a02 += t0 * x2;
                a12 += t1 * x2;
            }
            if constexpr (NB > 3) {
                const double x3 = in3[jh];
                a03 += t0 * x3;
                a13 += t1 * x3;
            }
        }
        double* dst0 = out + static_cast<std::size_t>(i) * NB;
        store_anal_panel_row_avx2_fma<Accumulate, NB>(dst0, alpha, a00, a01, a02, a03);
        store_anal_panel_row_avx2_fma<Accumulate, NB>(dst0 + NB, alpha, a10, a11, a12, a13);
    }
    if (i < count) {
        const double* OPENLBM_RESTRICT T0 = T_table + static_cast<std::size_t>(i) * nh;
        double a00 = 0.0;
        [[maybe_unused]] double a01 = 0.0;
        [[maybe_unused]] double a02 = 0.0;
        [[maybe_unused]] double a03 = 0.0;
        int jh = 0;
        __m256d v00 = _mm256_setzero_pd();
        [[maybe_unused]] __m256d v01 = _mm256_setzero_pd();
        [[maybe_unused]] __m256d v02 = _mm256_setzero_pd();
        [[maybe_unused]] __m256d v03 = _mm256_setzero_pd();
        for (; jh + 4 <= nh; jh += 4) {
            const __m256d t0 = _mm256_loadu_pd(T0 + jh);
            v00 = _mm256_fmadd_pd(t0, _mm256_loadu_pd(in0 + jh), v00);
            if constexpr (NB > 1) v01 = _mm256_fmadd_pd(t0, _mm256_loadu_pd(in1 + jh), v01);
            if constexpr (NB > 2) v02 = _mm256_fmadd_pd(t0, _mm256_loadu_pd(in2 + jh), v02);
            if constexpr (NB > 3) v03 = _mm256_fmadd_pd(t0, _mm256_loadu_pd(in3 + jh), v03);
        }
        a00 = hsum256_pd(v00);
        if constexpr (NB > 1) a01 = hsum256_pd(v01);
        if constexpr (NB > 2) a02 = hsum256_pd(v02);
        if constexpr (NB > 3) a03 = hsum256_pd(v03);
        for (; jh < nh; ++jh) {
            const double t0 = T0[jh];
            a00 += t0 * in0[jh];
            if constexpr (NB > 1) a01 += t0 * in1[jh];
            if constexpr (NB > 2) a02 += t0 * in2[jh];
            if constexpr (NB > 3) a03 += t0 * in3[jh];
        }
        store_anal_panel_row_avx2_fma<Accumulate, NB>(out + static_cast<std::size_t>(i) * NB, alpha,
                                                      a00, a01, a02, a03);
    }
}

template <bool Accumulate, int NB>
inline void gemm_anal_panel_avx2_fma(const double* OPENLBM_RESTRICT T_table, int count, int nh,
                                     double alpha, const double* in_base, std::size_t level_stride,
                                     double* OPENLBM_RESTRICT out) noexcept {
    gemm_anal_panel_impl_avx2_fma<Accumulate, NB>(
        T_table, count, nh, alpha, in_base, (NB > 1) ? (in_base + level_stride) : nullptr,
        (NB > 2) ? (in_base + 2 * level_stride) : nullptr,
        (NB > 3) ? (in_base + 3 * level_stride) : nullptr, out);
}

template <bool Accumulate, int NB>
inline void gemm_anal_pair_panel_avx2_fma(const double* OPENLBM_RESTRICT T_table, int count, int nh,
                                          double alphaR, double alphaI, const double* inR_base,
                                          const double* inI_base, std::size_t level_stride,
                                          double* OPENLBM_RESTRICT outR,
                                          double* OPENLBM_RESTRICT outI) noexcept {
    const double* OPENLBM_RESTRICT r0 = inR_base;
    [[maybe_unused]] const double* OPENLBM_RESTRICT r1 =
        (NB > 1) ? (inR_base + level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT r2 =
        (NB > 2) ? (inR_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT r3 =
        (NB > 3) ? (inR_base + 3 * level_stride) : nullptr;
    const double* OPENLBM_RESTRICT i0 = inI_base;
    [[maybe_unused]] const double* OPENLBM_RESTRICT i1 =
        (NB > 1) ? (inI_base + level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT i2 =
        (NB > 2) ? (inI_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT i3 =
        (NB > 3) ? (inI_base + 3 * level_stride) : nullptr;

    for (int i = 0; i < count; ++i) {
        const double* OPENLBM_RESTRICT T0 = T_table + static_cast<std::size_t>(i) * nh;
        double ar0 = 0.0, ai0 = 0.0;
        [[maybe_unused]] double ar1 = 0.0, ai1 = 0.0;
        [[maybe_unused]] double ar2 = 0.0, ai2 = 0.0;
        [[maybe_unused]] double ar3 = 0.0, ai3 = 0.0;
        reduce_anal_pair_row_avx2_fma<NB>(T0, nh, r0, r1, r2, r3, i0, i1, i2, i3, ar0, ar1, ar2,
                                          ar3, ai0, ai1, ai2, ai3);
        const std::size_t off = static_cast<std::size_t>(i) * NB;
        store_anal_panel_row_avx2_fma<Accumulate, NB>(outR + off, alphaR, ar0, ar1, ar2, ar3);
        store_anal_panel_row_avx2_fma<Accumulate, NB>(outI + off, alphaI, ai0, ai1, ai2, ai3);
    }
}

template <bool Accumulate, int NB>
inline void gemm_anal_quad_panel_avx2_fma(
    const double* OPENLBM_RESTRICT T_table, int count, int nh, double alphaAR, double alphaAI,
    double alphaBR, double alphaBI, const double* inAR_base, const double* inAI_base,
    const double* inBR_base, const double* inBI_base, std::size_t level_stride,
    double* OPENLBM_RESTRICT outAR, double* OPENLBM_RESTRICT outAI, double* OPENLBM_RESTRICT outBR,
    double* OPENLBM_RESTRICT outBI) noexcept {
    const double* OPENLBM_RESTRICT ar0p = inAR_base;
    [[maybe_unused]] const double* OPENLBM_RESTRICT ar1p =
        (NB > 1) ? (inAR_base + level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT ar2p =
        (NB > 2) ? (inAR_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT ar3p =
        (NB > 3) ? (inAR_base + 3 * level_stride) : nullptr;
    const double* OPENLBM_RESTRICT ai0p = inAI_base;
    [[maybe_unused]] const double* OPENLBM_RESTRICT ai1p =
        (NB > 1) ? (inAI_base + level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT ai2p =
        (NB > 2) ? (inAI_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT ai3p =
        (NB > 3) ? (inAI_base + 3 * level_stride) : nullptr;
    const double* OPENLBM_RESTRICT br0p = inBR_base;
    [[maybe_unused]] const double* OPENLBM_RESTRICT br1p =
        (NB > 1) ? (inBR_base + level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT br2p =
        (NB > 2) ? (inBR_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT br3p =
        (NB > 3) ? (inBR_base + 3 * level_stride) : nullptr;
    const double* OPENLBM_RESTRICT bi0p = inBI_base;
    [[maybe_unused]] const double* OPENLBM_RESTRICT bi1p =
        (NB > 1) ? (inBI_base + level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT bi2p =
        (NB > 2) ? (inBI_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT bi3p =
        (NB > 3) ? (inBI_base + 3 * level_stride) : nullptr;

    for (int i = 0; i < count; ++i) {
        const double* OPENLBM_RESTRICT T0 = T_table + static_cast<std::size_t>(i) * nh;
        double ar0 = 0.0, ai0 = 0.0, br0 = 0.0, bi0 = 0.0;
        [[maybe_unused]] double ar1 = 0.0, ai1 = 0.0, br1 = 0.0, bi1 = 0.0;
        [[maybe_unused]] double ar2 = 0.0, ai2 = 0.0, br2 = 0.0, bi2 = 0.0;
        [[maybe_unused]] double ar3 = 0.0, ai3 = 0.0, br3 = 0.0, bi3 = 0.0;
        if constexpr (NB <= 2) {
            int jh = 0;
            __m256d var0 = _mm256_setzero_pd(), vai0 = _mm256_setzero_pd();
            __m256d vbr0 = _mm256_setzero_pd(), vbi0 = _mm256_setzero_pd();
            [[maybe_unused]] __m256d var1 = _mm256_setzero_pd(), vai1 = _mm256_setzero_pd();
            [[maybe_unused]] __m256d vbr1 = _mm256_setzero_pd(), vbi1 = _mm256_setzero_pd();
            for (; jh + 4 <= nh; jh += 4) {
                const __m256d t = _mm256_loadu_pd(T0 + jh);
                var0 = _mm256_fmadd_pd(t, _mm256_loadu_pd(ar0p + jh), var0);
                vai0 = _mm256_fmadd_pd(t, _mm256_loadu_pd(ai0p + jh), vai0);
                vbr0 = _mm256_fmadd_pd(t, _mm256_loadu_pd(br0p + jh), vbr0);
                vbi0 = _mm256_fmadd_pd(t, _mm256_loadu_pd(bi0p + jh), vbi0);
                if constexpr (NB > 1) {
                    var1 = _mm256_fmadd_pd(t, _mm256_loadu_pd(ar1p + jh), var1);
                    vai1 = _mm256_fmadd_pd(t, _mm256_loadu_pd(ai1p + jh), vai1);
                    vbr1 = _mm256_fmadd_pd(t, _mm256_loadu_pd(br1p + jh), vbr1);
                    vbi1 = _mm256_fmadd_pd(t, _mm256_loadu_pd(bi1p + jh), vbi1);
                }
            }
            ar0 = hsum256_pd(var0);
            ai0 = hsum256_pd(vai0);
            br0 = hsum256_pd(vbr0);
            bi0 = hsum256_pd(vbi0);
            if constexpr (NB > 1) {
                ar1 = hsum256_pd(var1);
                ai1 = hsum256_pd(vai1);
                br1 = hsum256_pd(vbr1);
                bi1 = hsum256_pd(vbi1);
            }
            for (; jh < nh; ++jh) {
                const double t = T0[jh];
                ar0 += t * ar0p[jh];
                ai0 += t * ai0p[jh];
                br0 += t * br0p[jh];
                bi0 += t * bi0p[jh];
                if constexpr (NB > 1) {
                    ar1 += t * ar1p[jh];
                    ai1 += t * ai1p[jh];
                    br1 += t * br1p[jh];
                    bi1 += t * bi1p[jh];
                }
            }
        } else {
            reduce_anal_pair_row_avx2_fma<NB>(T0, nh, ar0p, ar1p, ar2p, ar3p, ai0p, ai1p, ai2p,
                                              ai3p, ar0, ar1, ar2, ar3, ai0, ai1, ai2, ai3);
            reduce_anal_pair_row_avx2_fma<NB>(T0, nh, br0p, br1p, br2p, br3p, bi0p, bi1p, bi2p,
                                              bi3p, br0, br1, br2, br3, bi0, bi1, bi2, bi3);
        }
        const std::size_t off = static_cast<std::size_t>(i) * NB;
        store_anal_panel_row_avx2_fma<Accumulate, NB>(outAR + off, alphaAR, ar0, ar1, ar2, ar3);
        store_anal_panel_row_avx2_fma<Accumulate, NB>(outAI + off, alphaAI, ai0, ai1, ai2, ai3);
        store_anal_panel_row_avx2_fma<Accumulate, NB>(outBR + off, alphaBR, br0, br1, br2, br3);
        store_anal_panel_row_avx2_fma<Accumulate, NB>(outBI + off, alphaBI, bi0, bi1, bi2, bi3);
    }
}
#endif

template <bool DoCurl, bool DoDiv, int NB>
inline void accumulate_curl_div_batch_zonal_parity(
    const double* OPENLBM_RESTRICT H_table, int offset, int count, int nh, std::size_t level_stride,
    std::size_t nm, int parity, [[maybe_unused]] const double* Ar_base,
    [[maybe_unused]] const double* Br_base, [[maybe_unused]] double* curl_spec,
    [[maybe_unused]] double* div_spec, double* OPENLBM_RESTRICT c_pack) noexcept {
    if (count <= 0) return;
    const double* H = H_table + static_cast<std::size_t>(offset) * nh;
    if constexpr (DoCurl && DoDiv) {
        const std::size_t csz = static_cast<std::size_t>(count) * NB;
        double* c_buf = c_pack;
        double* d_buf = c_pack + csz;
#if defined(OPENLBM_AVX2_ANALYSIS_PANELS_TU) && defined(__AVX2__) &&                               \
    (defined(__FMA__) || defined(_MSC_VER))
        gemm_anal_pair_panel_avx2_fma<false, NB>(H, count, nh, 1.0, -1.0, Ar_base, Br_base,
                                                 level_stride, c_buf, d_buf);
#else
        gemm_anal_pair_panel<false, NB>(H, count, nh, 1.0, -1.0, Ar_base, Br_base, level_stride,
                                        c_buf, d_buf);
#endif
        for (int i = 0; i < count; ++i) {
            const int n = 2 * i + parity;
            for (int b = 0; b < NB; ++b) {
                const std::size_t off = static_cast<std::size_t>(b) * nm + n;
                curl_spec[off] = c_buf[i * NB + b];
                div_spec[off] = d_buf[i * NB + b];
            }
        }
    } else if constexpr (DoCurl) {
#if defined(OPENLBM_AVX2_ANALYSIS_PANELS_TU) && defined(__AVX2__) &&                               \
    (defined(__FMA__) || defined(_MSC_VER))
        gemm_anal_panel_avx2_fma<false, NB>(H, count, nh, 1.0, Ar_base, level_stride, c_pack);
#else
        gemm_anal_panel<false, NB>(H, count, nh, 1.0, Ar_base, level_stride, c_pack);
#endif
        for (int i = 0; i < count; ++i) {
            const int n = 2 * i + parity;
            for (int b = 0; b < NB; ++b) {
                curl_spec[static_cast<std::size_t>(b) * nm + n] = c_pack[i * NB + b];
            }
        }
    } else if constexpr (DoDiv) {
#if defined(OPENLBM_AVX2_ANALYSIS_PANELS_TU) && defined(__AVX2__) &&                               \
    (defined(__FMA__) || defined(_MSC_VER))
        gemm_anal_panel_avx2_fma<false, NB>(H, count, nh, -1.0, Br_base, level_stride, c_pack);
#else
        gemm_anal_panel<false, NB>(H, count, nh, -1.0, Br_base, level_stride, c_pack);
#endif
        for (int i = 0; i < count; ++i) {
            const int n = 2 * i + parity;
            for (int b = 0; b < NB; ++b) {
                div_spec[static_cast<std::size_t>(b) * nm + n] = c_pack[i * NB + b];
            }
        }
    }
}

template <bool DoCurl, bool DoDiv, int NB>
inline void accumulate_curl_div_batch_nonzonal_parity(
    const double* OPENLBM_RESTRICT P_table, const double* OPENLBM_RESTRICT H_table, int offset,
    int count, int nh, std::size_t level_stride, std::size_t nm, int rbase, int parity, double md,
    [[maybe_unused]] const double* pAr, [[maybe_unused]] const double* pAi,
    [[maybe_unused]] const double* hAr, [[maybe_unused]] const double* hAi,
    [[maybe_unused]] const double* pBr, [[maybe_unused]] const double* pBi,
    [[maybe_unused]] const double* hBr, [[maybe_unused]] const double* hBi,
    [[maybe_unused]] double* curl_spec, [[maybe_unused]] double* div_spec,
    double* OPENLBM_RESTRICT c_pack) noexcept {
    if (count <= 0) return;
    const std::size_t row0 = static_cast<std::size_t>(offset) * nh;
    const double* P = P_table + row0;
    const double* H = H_table + row0;
    const std::size_t csz = static_cast<std::size_t>(count) * NB;

    double* cr_buf = c_pack;
    double* ci_buf = cr_buf + csz;
    double* dr_buf = ci_buf + csz;
    double* di_buf = dr_buf + csz;

    if constexpr (DoCurl && DoDiv) {
        // Share each P and H table sweep across both curl and div outputs (re+im fused)
#if defined(OPENLBM_AVX2_ANALYSIS_PANELS_TU) && defined(__AVX2__) &&                               \
    (defined(__FMA__) || defined(_MSC_VER))
        gemm_anal_quad_panel_avx2_fma<false, NB>(P, count, nh, -md, md, -md, md, pBi, pBr, pAi, pAr,
                                                 level_stride, cr_buf, ci_buf, dr_buf, di_buf);
        gemm_anal_quad_panel_avx2_fma<true, NB>(H, count, nh, 1.0, 1.0, -1.0, -1.0, hAr, hAi, hBr,
                                                hBi, level_stride, cr_buf, ci_buf, dr_buf, di_buf);
#else
        gemm_anal_quad_panel<false, NB>(P, count, nh, -md, md, -md, md, pBi, pBr, pAi, pAr,
                                        level_stride, cr_buf, ci_buf, dr_buf, di_buf);
        gemm_anal_quad_panel<true, NB>(H, count, nh, 1.0, 1.0, -1.0, -1.0, hAr, hAi, hBr, hBi,
                                       level_stride, cr_buf, ci_buf, dr_buf, di_buf);
#endif
        for (int i = 0; i < count; ++i) {
            const int ridx = rbase + 2 * (2 * i + parity);
            for (int b = 0; b < NB; ++b) {
                const std::size_t off = static_cast<std::size_t>(b) * nm + ridx;
                curl_spec[off] = cr_buf[i * NB + b];
                curl_spec[off + 1] = ci_buf[i * NB + b];
                div_spec[off] = dr_buf[i * NB + b];
                div_spec[off + 1] = di_buf[i * NB + b];
            }
        }
    } else if constexpr (DoCurl) {
#if defined(OPENLBM_AVX2_ANALYSIS_PANELS_TU) && defined(__AVX2__) &&                               \
    (defined(__FMA__) || defined(_MSC_VER))
        gemm_anal_pair_panel_avx2_fma<false, NB>(P, count, nh, -md, md, pBi, pBr, level_stride,
                                                 cr_buf, ci_buf);
        gemm_anal_pair_panel_avx2_fma<true, NB>(H, count, nh, 1.0, 1.0, hAr, hAi, level_stride,
                                                cr_buf, ci_buf);
#else
        gemm_anal_pair_panel<false, NB>(P, count, nh, -md, md, pBi, pBr, level_stride, cr_buf,
                                        ci_buf);
        gemm_anal_pair_panel<true, NB>(H, count, nh, 1.0, 1.0, hAr, hAi, level_stride, cr_buf,
                                       ci_buf);
#endif
        for (int i = 0; i < count; ++i) {
            const int ridx = rbase + 2 * (2 * i + parity);
            for (int b = 0; b < NB; ++b) {
                double* dst = curl_spec + static_cast<std::size_t>(b) * nm + ridx;
                dst[0] = cr_buf[i * NB + b];
                dst[1] = ci_buf[i * NB + b];
            }
        }
    } else if constexpr (DoDiv) {
#if defined(OPENLBM_AVX2_ANALYSIS_PANELS_TU) && defined(__AVX2__) &&                               \
    (defined(__FMA__) || defined(_MSC_VER))
        gemm_anal_pair_panel_avx2_fma<false, NB>(P, count, nh, -md, md, pAi, pAr, level_stride,
                                                 dr_buf, di_buf);
        gemm_anal_pair_panel_avx2_fma<true, NB>(H, count, nh, -1.0, -1.0, hBr, hBi, level_stride,
                                                dr_buf, di_buf);
#else
        gemm_anal_pair_panel<false, NB>(P, count, nh, -md, md, pAi, pAr, level_stride, dr_buf,
                                        di_buf);
        gemm_anal_pair_panel<true, NB>(H, count, nh, -1.0, -1.0, hBr, hBi, level_stride, dr_buf,
                                       di_buf);
#endif
        for (int i = 0; i < count; ++i) {
            const int ridx = rbase + 2 * (2 * i + parity);
            for (int b = 0; b < NB; ++b) {
                double* dst = div_spec + static_cast<std::size_t>(b) * nm + ridx;
                dst[0] = dr_buf[i * NB + b];
                dst[1] = di_buf[i * NB + b];
            }
        }
    }
}

#if defined(__AVX2__) && defined(__FMA__) && !defined(_MSC_VER) &&                                 \
    (defined(__GNUC__) || defined(__clang__)) && !defined(OPENLBM_AVX2_ANALYSIS_PACKED_TU)
// Only complete four-level, nonzonal AVX2 panels use the packed microkernel.
// Both requested output components and each optional output follow identical rounding;
// the single-output form avoids packing/accumulating the unrequested pair.
template <bool DoCurl, bool DoDiv>
inline void accumulate_curl_div_batch_level4(
    const double* OPENLBM_RESTRICT P_table, const double* OPENLBM_RESTRICT H_table, int offset,
    int count, int nh, std::size_t level_stride, std::size_t nm, int rbase, int parity, double md,
    const double* pAr, const double* pAi, const double* hAr, const double* hAi, const double* pBr,
    const double* pBi, const double* hBr, const double* hBi, double* curl_spec, double* div_spec,
    double* OPENLBM_RESTRICT c_pack, const detail::SpectralScratchView& sc, int nlon) noexcept {
    static_assert(DoCurl || DoDiv);
    // Very short panels cannot amortize the transpose. The capacity guard also protects
    // custom grids whose half-latitude count exceeds their longitude count.
    if (count < 5 || nh > nlon) {
        accumulate_curl_div_batch_nonzonal_parity<DoCurl, DoDiv, 4>(
            P_table, H_table, offset, count, nh, level_stride, nm, rbase, parity, md, pAr, pAi, hAr,
            hAi, pBr, pBi, hBr, hBi, curl_spec, div_spec, c_pack);
        return;
    }
    constexpr int NB = 4;
    const std::size_t row0 = static_cast<std::size_t>(offset) * nh;
    const std::size_t csz = static_cast<std::size_t>(count) * NB;
    [[maybe_unused]] double* cr_buf = c_pack;
    [[maybe_unused]] double* ci_buf = cr_buf + csz;
    [[maybe_unused]] double* dr_buf = ci_buf + csz;
    [[maybe_unused]] double* di_buf = dr_buf + csz;
    if constexpr (DoCurl && DoDiv) {
        gemm_anal_level4<false, true>(P_table + row0, count, nh, -md, md, -md, md, pBi, pBr, pAi,
                                      pAr, level_stride, cr_buf, ci_buf, dr_buf, di_buf, sc);
        gemm_anal_level4<true, true>(H_table + row0, count, nh, 1.0, 1.0, -1.0, -1.0, hAr, hAi, hBr,
                                     hBi, level_stride, cr_buf, ci_buf, dr_buf, di_buf, sc);
    } else if constexpr (DoCurl) {
        gemm_anal_level4<false, false>(P_table + row0, count, nh, -md, md, 0.0, 0.0, pBi, pBr,
                                       nullptr, nullptr, level_stride, cr_buf, ci_buf, nullptr,
                                       nullptr, sc);
        gemm_anal_level4<true, false>(H_table + row0, count, nh, 1.0, 1.0, 0.0, 0.0, hAr, hAi,
                                      nullptr, nullptr, level_stride, cr_buf, ci_buf, nullptr,
                                      nullptr, sc);
    } else {
        gemm_anal_level4<false, false>(P_table + row0, count, nh, -md, md, 0.0, 0.0, pAi, pAr,
                                       nullptr, nullptr, level_stride, dr_buf, di_buf, nullptr,
                                       nullptr, sc);
        gemm_anal_level4<true, false>(H_table + row0, count, nh, -1.0, -1.0, 0.0, 0.0, hBr, hBi,
                                      nullptr, nullptr, level_stride, dr_buf, di_buf, nullptr,
                                      nullptr, sc);
    }
    for (int i = 0; i < count; ++i) {
        const int ridx = rbase + 2 * (2 * i + parity);
        for (int b = 0; b < NB; ++b) {
            const std::size_t off = static_cast<std::size_t>(b) * nm + ridx;
            if constexpr (DoCurl) {
                curl_spec[off] = cr_buf[i * NB + b];
                curl_spec[off + 1] = ci_buf[i * NB + b];
            }
            if constexpr (DoDiv) {
                div_spec[off] = dr_buf[i * NB + b];
                div_spec[off + 1] = di_buf[i * NB + b];
            }
        }
    }
}
#endif

#if defined(OPENLBM_AVX2_ANALYSIS_PACKED_TU) && defined(__AVX2__) &&                               \
    (defined(__FMA__) || defined(_MSC_VER))
template <bool DoCurl, bool DoDiv, int NB>
inline void accumulate_curl_div_batch_zonal_packed(
    const double* OPENLBM_RESTRICT H_table, int offset, int count, int nh, std::size_t level_stride,
    std::size_t nm, int parity, [[maybe_unused]] const double* Ar_base,
    [[maybe_unused]] const double* Br_base, [[maybe_unused]] double* curl_spec,
    [[maybe_unused]] double* div_spec, double* OPENLBM_RESTRICT c_pack,
    const detail::SpectralScratchView& sc, int nlon) noexcept {
    if (count <= 0) return;
    if constexpr (NB < 2) {
        accumulate_curl_div_batch_zonal_parity<DoCurl, DoDiv, NB>(
            H_table, offset, count, nh, level_stride, nm, parity, Ar_base, Br_base, curl_spec,
            div_spec, c_pack);
    } else {
        if (count < kPackedAnalMinCount || nh > nlon) {
            accumulate_curl_div_batch_zonal_parity<DoCurl, DoDiv, NB>(
                H_table, offset, count, nh, level_stride, nm, parity, Ar_base, Br_base, curl_spec,
                div_spec, c_pack);
            return;
        }
        const double* H = H_table + static_cast<std::size_t>(offset) * nh;
        if constexpr (DoCurl && DoDiv) {
            const std::size_t csz = static_cast<std::size_t>(count) * NB;
            double* c_buf = c_pack;
            double* d_buf = c_pack + csz;
            gemm_anal_packed<false, NB, 2>(H, count, nh, 1.0, -1.0, 0.0, 0.0, Ar_base, Br_base,
                                           nullptr, nullptr, level_stride, c_buf, d_buf, nullptr,
                                           nullptr, sc);
            for (int i = 0; i < count; ++i) {
                const int n = 2 * i + parity;
                for (int b = 0; b < NB; ++b) {
                    const std::size_t off = static_cast<std::size_t>(b) * nm + n;
                    curl_spec[off] = c_buf[i * NB + b];
                    div_spec[off] = d_buf[i * NB + b];
                }
            }
        } else if constexpr (DoCurl) {
            gemm_anal_packed<false, NB, 1>(H, count, nh, 1.0, 0.0, 0.0, 0.0, Ar_base, nullptr,
                                           nullptr, nullptr, level_stride, c_pack, nullptr, nullptr,
                                           nullptr, sc);
            for (int i = 0; i < count; ++i) {
                const int n = 2 * i + parity;
                for (int b = 0; b < NB; ++b) {
                    curl_spec[static_cast<std::size_t>(b) * nm + n] = c_pack[i * NB + b];
                }
            }
        } else if constexpr (DoDiv) {
            gemm_anal_packed<false, NB, 1>(H, count, nh, -1.0, 0.0, 0.0, 0.0, Br_base, nullptr,
                                           nullptr, nullptr, level_stride, c_pack, nullptr, nullptr,
                                           nullptr, sc);
            for (int i = 0; i < count; ++i) {
                const int n = 2 * i + parity;
                for (int b = 0; b < NB; ++b) {
                    div_spec[static_cast<std::size_t>(b) * nm + n] = c_pack[i * NB + b];
                }
            }
        }
    }
}

template <bool DoCurl, bool DoDiv, int NB>
inline void accumulate_curl_div_batch_packed(
    const double* OPENLBM_RESTRICT P_table, const double* OPENLBM_RESTRICT H_table, int offset,
    int count, int nh, std::size_t level_stride, std::size_t nm, int rbase, int parity, double md,
    const double* pAr, const double* pAi, const double* hAr, const double* hAi, const double* pBr,
    const double* pBi, const double* hBr, const double* hBi, double* curl_spec, double* div_spec,
    double* OPENLBM_RESTRICT c_pack, const detail::SpectralScratchView& sc, int nlon) noexcept {
    static_assert(DoCurl || DoDiv);
    static_assert(NB >= 2 && NB <= 4);
    if (count <= 0) return;
    if (count < kPackedAnalMinCount || nh > nlon) {
        accumulate_curl_div_batch_nonzonal_parity<DoCurl, DoDiv, NB>(
            P_table, H_table, offset, count, nh, level_stride, nm, rbase, parity, md, pAr, pAi, hAr,
            hAi, pBr, pBi, hBr, hBi, curl_spec, div_spec, c_pack);
        return;
    }
    const std::size_t row0 = static_cast<std::size_t>(offset) * nh;
    const std::size_t csz = static_cast<std::size_t>(count) * NB;
    [[maybe_unused]] double* cr_buf = c_pack;
    [[maybe_unused]] double* ci_buf = cr_buf + csz;
    [[maybe_unused]] double* dr_buf = ci_buf + csz;
    [[maybe_unused]] double* di_buf = dr_buf + csz;
    if constexpr (DoCurl && DoDiv) {
        gemm_anal_packed<false, NB, 4>(P_table + row0, count, nh, -md, md, -md, md, pBi, pBr, pAi,
                                       pAr, level_stride, cr_buf, ci_buf, dr_buf, di_buf, sc);
        gemm_anal_packed<true, NB, 4>(H_table + row0, count, nh, 1.0, 1.0, -1.0, -1.0, hAr, hAi,
                                      hBr, hBi, level_stride, cr_buf, ci_buf, dr_buf, di_buf, sc);
    } else if constexpr (DoCurl) {
        gemm_anal_packed<false, NB, 2>(P_table + row0, count, nh, -md, md, 0.0, 0.0, pBi, pBr,
                                       nullptr, nullptr, level_stride, cr_buf, ci_buf, nullptr,
                                       nullptr, sc);
        gemm_anal_packed<true, NB, 2>(H_table + row0, count, nh, 1.0, 1.0, 0.0, 0.0, hAr, hAi,
                                      nullptr, nullptr, level_stride, cr_buf, ci_buf, nullptr,
                                      nullptr, sc);
    } else {
        gemm_anal_packed<false, NB, 2>(P_table + row0, count, nh, -md, md, 0.0, 0.0, pAi, pAr,
                                       nullptr, nullptr, level_stride, dr_buf, di_buf, nullptr,
                                       nullptr, sc);
        gemm_anal_packed<true, NB, 2>(H_table + row0, count, nh, -1.0, -1.0, 0.0, 0.0, hBr, hBi,
                                      nullptr, nullptr, level_stride, dr_buf, di_buf, nullptr,
                                      nullptr, sc);
    }
    for (int i = 0; i < count; ++i) {
        const int ridx = rbase + 2 * (2 * i + parity);
        for (int b = 0; b < NB; ++b) {
            const std::size_t off = static_cast<std::size_t>(b) * nm + ridx;
            if constexpr (DoCurl) {
                curl_spec[off] = cr_buf[i * NB + b];
                curl_spec[off + 1] = ci_buf[i * NB + b];
            }
            if constexpr (DoDiv) {
                div_spec[off] = dr_buf[i * NB + b];
                div_spec[off + 1] = di_buf[i * NB + b];
            }
        }
    }
}
#endif

inline int choose_scalar_chunk(std::size_t rem) noexcept {
    constexpr std::size_t kScalar = static_cast<std::size_t>(SpectralTransform::kScalarBatch);
    if (rem <= kScalar) return static_cast<int>(rem);
    if (rem == kScalar + 1) return SpectralTransform::kScalarBatch - 1;
    return SpectralTransform::kScalarBatch;
}

inline int split_scalar_chunk(int nb) noexcept {
    if (nb == SpectralTransform::kVectorBatch + 1) {
        return SpectralTransform::kVectorBatch - 1;
    }
    return std::min(SpectralTransform::kVectorBatch, nb);
}

inline int choose_vector_chunk(int rem) noexcept {
    if (rem == SpectralTransform::kVectorBatch + 1) {
        return SpectralTransform::kVectorBatch - 1;
    }
    return std::min(SpectralTransform::kVectorBatch, rem);
}

template <typename Fn> inline void dispatch_nb4(int nb, Fn&& fn) {
    switch (nb) {
    case 4:
        fn.template operator()<4>();
        break;
    case 3:
        fn.template operator()<3>();
        break;
    case 2:
        fn.template operator()<2>();
        break;
    case 1:
        fn.template operator()<1>();
        break;
    default:
        break;
    }
}

template <int BatchWidth, typename Fn> inline void dispatch_fft_batches(int nh, Fn&& fn) noexcept {
    int jh = 0;
    for (; jh + BatchWidth <= nh; jh += BatchWidth) {
        fn.template operator()<BatchWidth>(jh);
    }
    int rem = nh - jh;
    if constexpr (BatchWidth >= 8) {
        if (rem >= 4) {
            fn.template operator()<4>(jh);
            jh += 4;
            rem -= 4;
        }
    }
    if (rem >= 2) {
        fn.template operator()<2>(jh);
        jh += 2;
        rem -= 2;
    }
    if (rem == 1) {
        fn.template operator()<1>(jh);
    }
}

template <bool Accumulate, int NB>
inline void accumulate_vordiv_to_uv_batch_nonzonal_parity(
    const double* OPENLBM_RESTRICT P, const double* OPENLBM_RESTRICT H, int count, int nh,
    std::size_t level_stride, std::size_t nm, int m, int rbase, int parity, double md,
    const double* OPENLBM_RESTRICT inv_lap, const double* OPENLBM_RESTRICT vor_base,
    const double* OPENLBM_RESTRICT div_base, double* p_ur, double* p_ui, double* p_vr, double* p_vi,
    double* h_ur, double* h_ui, double* h_vr, double* h_vi,
    double* OPENLBM_RESTRICT c_pack) noexcept {
    if (count <= 0) return;
    const std::size_t csz = static_cast<std::size_t>(count) * NB;
    double* c_mchii = c_pack;
    double* c_mchir = c_mchii + csz;
    double* c_mpsii = c_mchir + csz;
    double* c_mpsir = c_mpsii + csz;
    double* c_npsir = c_mpsir + csz;
    double* c_npsii = c_npsir + csz;
    double* c_chir = c_npsii + csz;
    double* c_chii = c_chir + csz;
    for (int i = 0; i < count; ++i) {
        const int n = m + 2 * i + parity;
        const int ridx = rbase + 2 * (2 * i + parity);
        const double ilap = inv_lap[static_cast<std::size_t>(n)];
        for (int b = 0; b < NB; ++b) {
            const std::size_t idx = static_cast<std::size_t>(b) * nm + ridx;
            const double psir = ilap * vor_base[idx];
            const double psii = ilap * vor_base[idx + 1];
            const double cr = ilap * div_base[idx];
            const double ci = ilap * div_base[idx + 1];
            const int off = i * NB + b;
            c_mchii[off] = -md * ci;
            c_mchir[off] = md * cr;
            c_mpsii[off] = -md * psii;
            c_mpsir[off] = md * psir;
            c_npsir[off] = -psir;
            c_npsii[off] = -psii;
            c_chir[off] = cr;
            c_chii[off] = ci;
        }
    }
    gemm_synth_quad_panel<Accumulate, NB>(P, count, nh, c_mchii, c_mchir, c_mpsii, c_mpsir, p_ur,
                                          p_ui, p_vr, p_vi, level_stride);
    gemm_synth_quad_panel<Accumulate, NB>(H, count, nh, c_npsir, c_npsii, c_chir, c_chii, h_ur,
                                          h_ui, h_vr, h_vi, level_stride);
}

inline void accumulate_grad_zonal_parity(const double* OPENLBM_RESTRICT H_table, int offset,
                                         int count, int nh, int parity,
                                         const double* OPENLBM_RESTRICT f_spec,
                                         double* OPENLBM_RESTRICT yr) noexcept {
    for (int i = 0; i < count; ++i) {
        const double c = f_spec[2 * i + parity];
        const double* OPENLBM_RESTRICT H = H_table + static_cast<std::size_t>(offset + i) * nh;
        for (int jh = 0; jh < nh; ++jh) {
            yr[jh] += c * H[jh];
        }
    }
}

inline void accumulate_grad_nonzonal_parity(
    const double* OPENLBM_RESTRICT P_table, const double* OPENLBM_RESTRICT H_table, int offset,
    int count, int nh, int rbase, int parity, double md, const double* OPENLBM_RESTRICT f_spec,
    double* OPENLBM_RESTRICT xr, double* OPENLBM_RESTRICT xi, double* OPENLBM_RESTRICT yr,
    double* OPENLBM_RESTRICT yi) noexcept {
    for (int i = 0; i < count; ++i) {
        const int ridx = rbase + 2 * (2 * i + parity);
        const double cr = f_spec[ridx];
        const double ci = f_spec[ridx + 1];
        const double mci = -md * ci;
        const double mcr = md * cr;
        const std::size_t row = static_cast<std::size_t>(offset + i) * nh;
        const double* OPENLBM_RESTRICT P = P_table + row;
        const double* OPENLBM_RESTRICT H = H_table + row;
        for (int jh = 0; jh < nh; ++jh) {
            const double p = P[jh];
            const double h = H[jh];
            xr[jh] += mci * p;
            xi[jh] += mcr * p;
            yr[jh] += cr * h;
            yi[jh] += ci * h;
        }
    }
}

inline void accumulate_vordiv_to_uv_zonal_parity(const double* OPENLBM_RESTRICT H_table, int offset,
                                                 int count, int nh, int parity,
                                                 const double* OPENLBM_RESTRICT inv_lap,
                                                 const double* OPENLBM_RESTRICT vor_spec,
                                                 const double* OPENLBM_RESTRICT div_spec,
                                                 double* OPENLBM_RESTRICT ur,
                                                 double* OPENLBM_RESTRICT vr) noexcept {
    for (int i = 0; i < count; ++i) {
        const int n = 2 * i + parity;
        const double ilap = inv_lap[static_cast<std::size_t>(n)];
        const double psi = ilap * vor_spec[n];
        const double chi = ilap * div_spec[n];
        const double* OPENLBM_RESTRICT H = H_table + static_cast<std::size_t>(offset + i) * nh;
        for (int jh = 0; jh < nh; ++jh) {
            const double h = H[jh];
            ur[jh] -= psi * h;
            vr[jh] += chi * h;
        }
    }
}

inline void accumulate_vordiv_to_uv_nonzonal_parity(
    const double* OPENLBM_RESTRICT P_table, const double* OPENLBM_RESTRICT H_table, int offset,
    int count, int nh, int m, int rbase, int parity, double md,
    const double* OPENLBM_RESTRICT inv_lap, const double* OPENLBM_RESTRICT vor_spec,
    const double* OPENLBM_RESTRICT div_spec, double* OPENLBM_RESTRICT p_ur,
    double* OPENLBM_RESTRICT p_ui, double* OPENLBM_RESTRICT h_ur, double* OPENLBM_RESTRICT h_ui,
    double* OPENLBM_RESTRICT p_vr, double* OPENLBM_RESTRICT p_vi, double* OPENLBM_RESTRICT h_vr,
    double* OPENLBM_RESTRICT h_vi) noexcept {
    for (int i = 0; i < count; ++i) {
        const int n = m + 2 * i + parity;
        const int ridx = rbase + 2 * (2 * i + parity);
        const double ilap = inv_lap[static_cast<std::size_t>(n)];
        const double psir = ilap * vor_spec[ridx];
        const double psii = ilap * vor_spec[ridx + 1];
        const double chir = ilap * div_spec[ridx];
        const double chii = ilap * div_spec[ridx + 1];
        const double m_chii = -md * chii;
        const double m_chir = md * chir;
        const double m_psii = -md * psii;
        const double m_psir = md * psir;
        const std::size_t row = static_cast<std::size_t>(offset + i) * nh;
        const double* OPENLBM_RESTRICT P = P_table + row;
        const double* OPENLBM_RESTRICT H = H_table + row;
        for (int jh = 0; jh < nh; ++jh) {
            const double p = P[jh];
            const double h = H[jh];
            p_ur[jh] += m_chii * p;
            p_ui[jh] += m_chir * p;
            h_ur[jh] -= psir * h;
            h_ui[jh] -= psii * h;
            p_vr[jh] += m_psii * p;
            p_vi[jh] += m_psir * p;
            h_vr[jh] += chir * h;
            h_vi[jh] += chii * h;
        }
    }
}

inline void fill_zonal_projection_symmetric_block(const double* OPENLBM_RESTRICT P_block, int count,
                                                  int nh, int parity, std::size_t Nm_sz,
                                                  const double* OPENLBM_RESTRICT g_sym,
                                                  double* OPENLBM_RESTRICT M_out) noexcept {
    const std::size_t p_off = static_cast<std::size_t>(parity);
    for (int i = 0; i < count; ++i) {
        const double* Pi = P_block + static_cast<std::size_t>(i) * nh;
        for (int j = i; j < count; ++j) {
            const double* Pj = P_block + static_cast<std::size_t>(j) * nh;
            double s = 0.0;
            for (int jh = 0; jh < nh; ++jh) {
                s += g_sym[static_cast<std::size_t>(jh)] * Pi[jh] * Pj[jh];
            }
            const std::size_t ri = 2 * static_cast<std::size_t>(i) + p_off;
            const std::size_t rj = 2 * static_cast<std::size_t>(j) + p_off;
            M_out[ri * Nm_sz + rj] = s;
            M_out[rj * Nm_sz + ri] = s;
        }
    }
}
template <bool DoCurl, bool DoDiv>
inline void
accumulate_curl_div_zonal_parity(const double* OPENLBM_RESTRICT H_table, int offset, int count,
                                 int nh, int parity,
                                 [[maybe_unused]] const double* OPENLBM_RESTRICT Ar,
                                 [[maybe_unused]] const double* OPENLBM_RESTRICT Br,
                                 [[maybe_unused]] double* OPENLBM_RESTRICT curl_spec,
                                 [[maybe_unused]] double* OPENLBM_RESTRICT div_spec) noexcept {
    for (int i = 0; i < count; ++i) {
        const int n = 2 * i + parity;
        const double* OPENLBM_RESTRICT H = H_table + static_cast<std::size_t>(offset + i) * nh;
        [[maybe_unused]] double c_val = 0.0;
        [[maybe_unused]] double d_val = 0.0;
        for (int jh = 0; jh < nh; ++jh) {
            const double h = H[jh];
            if constexpr (DoCurl) c_val += h * Ar[jh];
            if constexpr (DoDiv) d_val -= h * Br[jh];
        }
        if constexpr (DoCurl) curl_spec[n] = c_val;
        if constexpr (DoDiv) div_spec[n] = d_val;
    }
}

template <bool DoCurl, bool DoDiv>
inline void
accumulate_curl_div_nonzonal_parity(const double* OPENLBM_RESTRICT P_table,
                                    const double* OPENLBM_RESTRICT H_table, int offset, int count,
                                    int nh, int rbase, int parity, double md,
                                    [[maybe_unused]] const double* OPENLBM_RESTRICT pAr,
                                    [[maybe_unused]] const double* OPENLBM_RESTRICT pAi,
                                    [[maybe_unused]] const double* OPENLBM_RESTRICT hAr,
                                    [[maybe_unused]] const double* OPENLBM_RESTRICT hAi,
                                    [[maybe_unused]] const double* OPENLBM_RESTRICT pBr,
                                    [[maybe_unused]] const double* OPENLBM_RESTRICT pBi,
                                    [[maybe_unused]] const double* OPENLBM_RESTRICT hBr,
                                    [[maybe_unused]] const double* OPENLBM_RESTRICT hBi,
                                    [[maybe_unused]] double* OPENLBM_RESTRICT curl_spec,
                                    [[maybe_unused]] double* OPENLBM_RESTRICT div_spec) noexcept {
    for (int i = 0; i < count; ++i) {
        const std::size_t row = static_cast<std::size_t>(offset + i) * nh;
        const double* OPENLBM_RESTRICT P = P_table + row;
        const double* OPENLBM_RESTRICT H = H_table + row;
        [[maybe_unused]] double cr = 0.0;
        [[maybe_unused]] double ci = 0.0;
        [[maybe_unused]] double dr = 0.0;
        [[maybe_unused]] double di = 0.0;
        for (int jh = 0; jh < nh; ++jh) {
            const double p = P[jh];
            const double h = H[jh];
            if constexpr (DoCurl) {
                cr += (-md * pBi[jh]) * p + hAr[jh] * h;
                ci += (md * pBr[jh]) * p + hAi[jh] * h;
            }
            if constexpr (DoDiv) {
                dr += (-md * pAi[jh]) * p - hBr[jh] * h;
                di += (md * pAr[jh]) * p - hBi[jh] * h;
            }
        }
        const int ridx = rbase + 2 * (2 * i + parity);
        if constexpr (DoCurl) {
            curl_spec[ridx] = cr;
            curl_spec[ridx + 1] = ci;
        }
        if constexpr (DoDiv) {
            div_spec[ridx] = dr;
            div_spec[ridx + 1] = di;
        }
    }
}

template <bool Need0, bool Need3, int B>
inline void
fwd_final_r4_range(int k_begin, int k_end, std::size_t q_stride4, std::size_t sB3,
                   const double* OPENLBM_RESTRICT tw_r, const double* OPENLBM_RESTRICT tw_i,
                   const double* OPENLBM_RESTRICT src_re, const double* OPENLBM_RESTRICT src_im,
                   double* OPENLBM_RESTRICT dst_re, double* OPENLBM_RESTRICT dst_im) noexcept {
    if constexpr (!Need0 && !Need3) {
        return;
    }
    if (k_begin >= k_end) return;
    constexpr std::size_t kB = static_cast<std::size_t>(B);
    const std::size_t q_stride4_2 = 2U * q_stride4;
    const std::size_t q_stride4_3 = 3U * q_stride4;

    for (int k = k_begin; k < k_end; ++k) {
        const double w1r = tw_r[3 * k + 0];
        const double w2r = tw_r[3 * k + 1];
        const double w3r = tw_r[3 * k + 2];
        const double w1i = tw_i[3 * k + 0];
        const double w2i = tw_i[3 * k + 1];
        const double w3i = tw_i[3 * k + 2];

        const std::size_t i0 = static_cast<std::size_t>(k) * kB;
        const std::size_t i1 = i0 + q_stride4;
        const std::size_t i2 = i0 + q_stride4_2;
        const std::size_t i3 = i0 + q_stride4_3;

        OPENLBM_OMP_SIMD
        for (int b = 0; b < B; ++b) {
            const std::size_t bu = static_cast<std::size_t>(b);
            const double b0r = src_re[i0 + bu];
            const double b0i = src_im[i0 + bu];

            const double a1r = src_re[i1 + bu];
            const double a1i = src_im[i1 + bu];
            const double b1r = a1r * w1r - a1i * w1i;
            const double b1i = a1r * w1i + a1i * w1r;

            const double a2r = src_re[i2 + bu];
            const double a2i = src_im[i2 + bu];
            const double b2r = a2r * w2r - a2i * w2i;
            const double b2i = a2r * w2i + a2i * w2r;

            const double a3r = src_re[i3 + bu];
            const double a3i = src_im[i3 + bu];
            const double b3r = a3r * w3r - a3i * w3i;
            const double b3i = a3r * w3i + a3i * w3r;

            if constexpr (Need0) {
                const double t0r = b0r + b2r;
                const double t0i = b0i + b2i;
                const double t2r = b1r + b3r;
                const double t2i = b1i + b3i;
                dst_re[i0 + bu] = t0r + t2r;
                dst_im[i0 + bu] = t0i + t2i;
            }
            if constexpr (Need3) {
                const double t1r = b0r - b2r;
                const double t1i = b0i - b2i;
                const double t3r = b1r - b3r;
                const double t3i = b1i - b3i;
                dst_re[i0 + sB3 + bu] = t1r - t3i;
                dst_im[i0 + sB3 + bu] = t1i + t3r;
            }
        }
    }
}

// Pruned forward final radix-4 stage for sparse inactive-band regimes (T < s, i.e., 4 * T < N).
// All bins in [s, 3*s) are inactive (>50% of the spectrum), so only outputs 0 (bins 0..T) and
// 3 (bins N - T..N - 1) are ever computed, and k in [T + 1, s - T) is skipped when 2*T + 1 <= s.
template <int B>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void fwd_final_r4_stage(int T, int s, std::size_t q_stride4, const double* OPENLBM_RESTRICT tw_r,
                        const double* OPENLBM_RESTRICT tw_i,
                        const double* OPENLBM_RESTRICT src_re,
                        const double* OPENLBM_RESTRICT src_im, double* OPENLBM_RESTRICT dst_re,
                        double* OPENLBM_RESTRICT dst_im) noexcept {
    constexpr std::size_t kB = static_cast<std::size_t>(B);
    const std::size_t q_stride4_2 = 2U * q_stride4;
    const std::size_t q_stride4_3 = 3U * q_stride4;
    const std::size_t sB3 = 3U * static_cast<std::size_t>(s) * kB;

    // Peel twiddle-free k == 0 (since T < s, only bin 0 is active; bins s, 2*s, 3*s are inactive).
    OPENLBM_OMP_SIMD
    for (int b = 0; b < B; ++b) {
        const std::size_t bu = static_cast<std::size_t>(b);
        const double a0r = src_re[bu];
        const double a0i = src_im[bu];
        const double a1r = src_re[q_stride4 + bu];
        const double a1i = src_im[q_stride4 + bu];
        const double a2r = src_re[q_stride4_2 + bu];
        const double a2i = src_im[q_stride4_2 + bu];
        const double a3r = src_re[q_stride4_3 + bu];
        const double a3i = src_im[q_stride4_3 + bu];
        const double t0r = a0r + a2r;
        const double t0i = a0i + a2i;
        const double t2r = a1r + a3r;
        const double t2i = a1i + a3i;
        dst_re[bu] = t0r + t2r;
        dst_im[bu] = t0i + t2i;
    }

    const int m0_end = T + 1;
    const int m3_start = s - T;
    if (m0_end <= m3_start) {
        fwd_final_r4_range<true, false, B>(1, m0_end, q_stride4, sB3, tw_r, tw_i, src_re, src_im,
                                           dst_re, dst_im);
        // [m0_end, m3_start) has all 4 outputs discarded -> skipped.
        fwd_final_r4_range<false, true, B>(m3_start, s, q_stride4, sB3, tw_r, tw_i, src_re, src_im,
                                           dst_re, dst_im);
    } else {
        fwd_final_r4_range<true, false, B>(1, m3_start, q_stride4, sB3, tw_r, tw_i, src_re, src_im,
                                           dst_re, dst_im);
        fwd_final_r4_range<true, true, B>(m3_start, m0_end, q_stride4, sB3, tw_r, tw_i, src_re,
                                          src_im, dst_re, dst_im);
        fwd_final_r4_range<false, true, B>(m0_end, s, q_stride4, sB3, tw_r, tw_i, src_re, src_im,
                                           dst_re, dst_im);
    }
}

template <bool Inverse, int B>
void fft_stockham_from_s4(const detail::SpectralKernelContext& ctx, double* OPENLBM_RESTRICT in_re,
                          double* OPENLBM_RESTRICT in_im, double* OPENLBM_RESTRICT alt_re,
                          double* OPENLBM_RESTRICT alt_im, double*& out_re,
                          double*& out_im) noexcept {
    const int N = ctx.nlon;
    const std::size_t q_stride4 = static_cast<std::size_t>(N >> 2) * static_cast<std::size_t>(B);
    const std::size_t q_stride2 = static_cast<std::size_t>(N >> 1) * static_cast<std::size_t>(B);
    const double* OPENLBM_RESTRICT tw_r = ctx.stage_tw_re;
    const double* OPENLBM_RESTRICT tw_i = ctx.stage_tw_im;

    double* OPENLBM_RESTRICT src_re = in_re;
    double* OPENLBM_RESTRICT src_im = in_im;
    double* OPENLBM_RESTRICT dst_re = alt_re;
    double* OPENLBM_RESTRICT dst_im = alt_im;

    // Restrict forward final radix-4 pruning to sparse inactive-band regimes (4 * ctx.T < N,
    // i.e., ctx.T < s = N / 4, where >50% of output bins are inactive). Dense grids
    // (4 * ctx.T >= N, e.g., T85/N256, T21/N64) execute the established full radix-4 loop
    // directly with zero added branches or call overhead.
    const int r4_end = (!Inverse && 4 * ctx.T < N) ? (N - 1) : N;
    int s = 4;
    while (s * 4 <= r4_end) {
        const int q = N / (4 * s);
        const std::size_t sB = static_cast<std::size_t>(s) * static_cast<std::size_t>(B);
        const std::size_t s4B = 4U * sB;

        for (int p = 0; p < q; ++p) {
            const std::size_t in_p = static_cast<std::size_t>(p) * sB;
            const std::size_t out_p = static_cast<std::size_t>(p) * s4B;

            for (int k = 0; k < s; ++k) {
                const double w1r = tw_r[3 * k + 0];
                const double w2r = tw_r[3 * k + 1];
                const double w3r = tw_r[3 * k + 2];
                const double w1i = Inverse ? -tw_i[3 * k + 0] : tw_i[3 * k + 0];
                const double w2i = Inverse ? -tw_i[3 * k + 1] : tw_i[3 * k + 1];
                const double w3i = Inverse ? -tw_i[3 * k + 2] : tw_i[3 * k + 2];

                const std::size_t kB = static_cast<std::size_t>(k) * static_cast<std::size_t>(B);
                const std::size_t i0 = in_p + kB;
                const std::size_t i1 = i0 + q_stride4;
                const std::size_t i2 = i1 + q_stride4;
                const std::size_t i3 = i2 + q_stride4;

                const std::size_t o0 = out_p + kB;
                const std::size_t o1 = o0 + sB;
                const std::size_t o2 = o1 + sB;
                const std::size_t o3 = o2 + sB;

                OPENLBM_OMP_SIMD
                for (int b = 0; b < B; ++b) {
                    const std::size_t bu = static_cast<std::size_t>(b);
                    const double b0r = src_re[i0 + bu];
                    const double b0i = src_im[i0 + bu];

                    const double a1r = src_re[i1 + bu];
                    const double a1i = src_im[i1 + bu];
                    const double b1r = a1r * w1r - a1i * w1i;
                    const double b1i = a1r * w1i + a1i * w1r;

                    const double a2r = src_re[i2 + bu];
                    const double a2i = src_im[i2 + bu];
                    const double b2r = a2r * w2r - a2i * w2i;
                    const double b2i = a2r * w2i + a2i * w2r;

                    const double a3r = src_re[i3 + bu];
                    const double a3i = src_im[i3 + bu];
                    const double b3r = a3r * w3r - a3i * w3i;
                    const double b3i = a3r * w3i + a3i * w3r;

                    const double t0r = b0r + b2r;
                    const double t0i = b0i + b2i;
                    const double t1r = b0r - b2r;
                    const double t1i = b0i - b2i;
                    const double t2r = b1r + b3r;
                    const double t2i = b1i + b3i;
                    const double t3r = b1r - b3r;
                    const double t3i = b1i - b3i;

                    dst_re[o0 + bu] = t0r + t2r;
                    dst_im[o0 + bu] = t0i + t2i;
                    dst_re[o2 + bu] = t0r - t2r;
                    dst_im[o2 + bu] = t0i - t2i;
                    if constexpr (Inverse) {
                        dst_re[o1 + bu] = t1r - t3i;
                        dst_im[o1 + bu] = t1i + t3r;
                        dst_re[o3 + bu] = t1r + t3i;
                        dst_im[o3 + bu] = t1i - t3r;
                    } else {
                        dst_re[o1 + bu] = t1r + t3i;
                        dst_im[o1 + bu] = t1i - t3r;
                        dst_re[o3 + bu] = t1r - t3i;
                        dst_im[o3 + bu] = t1i + t3r;
                    }
                }
            }
        }

        tw_r += 3 * s;
        tw_i += 3 * s;
        std::swap(src_re, dst_re);
        std::swap(src_im, dst_im);
        s *= 4;
    }

    if constexpr (!Inverse) {
        if (s * 4 == N) {
            fwd_final_r4_stage<B>(ctx.T, s, q_stride4, tw_r, tw_i, src_re, src_im, dst_re, dst_im);
            std::swap(src_re, dst_re);
            std::swap(src_im, dst_im);
            s *= 4;
        }
    }

    if (s < N) {
        // Final radix-2 stage (s = N / 2, q = 1)
        const std::size_t sB = static_cast<std::size_t>(s) * static_cast<std::size_t>(B);
        auto run_r2_both = [&](int k_beg, int k_end) noexcept {
            const double* OPENLBM_RESTRICT sr = src_re;
            const double* OPENLBM_RESTRICT si = src_im;
            double* OPENLBM_RESTRICT dr = dst_re;
            double* OPENLBM_RESTRICT di = dst_im;
            for (int k = k_beg; k < k_end; ++k) {
                const double wr = tw_r[k];
                const double wi = Inverse ? -tw_i[k] : tw_i[k];
                const std::size_t kB = static_cast<std::size_t>(k) * static_cast<std::size_t>(B);
                OPENLBM_OMP_SIMD
                for (int b = 0; b < B; ++b) {
                    const std::size_t bu = static_cast<std::size_t>(b);
                    const double a0r = sr[kB + bu];
                    const double a0i = si[kB + bu];
                    const double a1r = sr[kB + q_stride2 + bu];
                    const double a1i = si[kB + q_stride2 + bu];
                    const double vr = a1r * wr - a1i * wi;
                    const double vi = a1r * wi + a1i * wr;
                    dr[kB + bu] = a0r + vr;
                    di[kB + bu] = a0i + vi;
                    dr[kB + sB + bu] = a0r - vr;
                    di[kB + sB + bu] = a0i - vi;
                }
            }
        };

        if constexpr (!Inverse) {
            if (2 * ctx.T + 1 < N) {
                // Forward callers only read output bins 0..T (d0) and N - T..N - 1 (d1).
                auto run_r2_d0 = [&](int k_beg, int k_end) noexcept {
                    const double* OPENLBM_RESTRICT sr = src_re;
                    const double* OPENLBM_RESTRICT si = src_im;
                    double* OPENLBM_RESTRICT dr = dst_re;
                    double* OPENLBM_RESTRICT di = dst_im;
                    for (int k = k_beg; k < k_end; ++k) {
                        const double wr = tw_r[k];
                        const double wi = tw_i[k];
                        const std::size_t kB =
                            static_cast<std::size_t>(k) * static_cast<std::size_t>(B);
                        OPENLBM_OMP_SIMD
                        for (int b = 0; b < B; ++b) {
                            const std::size_t bu = static_cast<std::size_t>(b);
                            const double a0r = sr[kB + bu];
                            const double a0i = si[kB + bu];
                            const double a1r = sr[kB + q_stride2 + bu];
                            const double a1i = si[kB + q_stride2 + bu];
                            const double vr = a1r * wr - a1i * wi;
                            const double vi = a1r * wi + a1i * wr;
                            dr[kB + bu] = a0r + vr;
                            di[kB + bu] = a0i + vi;
                        }
                    }
                };
                auto run_r2_d1 = [&](int k_beg, int k_end) noexcept {
                    const double* OPENLBM_RESTRICT sr = src_re;
                    const double* OPENLBM_RESTRICT si = src_im;
                    double* OPENLBM_RESTRICT dr = dst_re;
                    double* OPENLBM_RESTRICT di = dst_im;
                    for (int k = k_beg; k < k_end; ++k) {
                        const double wr = tw_r[k];
                        const double wi = tw_i[k];
                        const std::size_t kB =
                            static_cast<std::size_t>(k) * static_cast<std::size_t>(B);
                        OPENLBM_OMP_SIMD
                        for (int b = 0; b < B; ++b) {
                            const std::size_t bu = static_cast<std::size_t>(b);
                            const double a0r = sr[kB + bu];
                            const double a0i = si[kB + bu];
                            const double a1r = sr[kB + q_stride2 + bu];
                            const double a1i = si[kB + q_stride2 + bu];
                            const double vr = a1r * wr - a1i * wi;
                            const double vi = a1r * wi + a1i * wr;
                            dr[kB + sB + bu] = a0r - vr;
                            di[kB + sB + bu] = a0i - vi;
                        }
                    }
                };

                const int k_d0_end = ctx.T + 1;
                const int k_d1_beg = s - ctx.T;
                if (k_d0_end <= k_d1_beg) {
                    run_r2_d0(0, k_d0_end);
                    // Skip k in [k_d0_end, k_d1_beg) completely (unused middle bins).
                    run_r2_d1(k_d1_beg, s);
                } else {
                    run_r2_d0(0, k_d1_beg);
                    run_r2_both(k_d1_beg, k_d0_end);
                    run_r2_d1(k_d0_end, s);
                }
            } else {
                run_r2_both(0, s);
            }
        } else {
            run_r2_both(0, s);
        }
        std::swap(src_re, dst_re);
        std::swap(src_im, dst_im);
    }

    out_re = src_re;
    out_im = src_im;
}

template <bool Inverse, int B>
void fft_stockham_mixed(const detail::SpectralKernelContext& ctx, double* OPENLBM_RESTRICT in_re,
                        double* OPENLBM_RESTRICT in_im, double* OPENLBM_RESTRICT alt_re,
                        double* OPENLBM_RESTRICT alt_im, double*& out_re,
                        double*& out_im) noexcept {
    constexpr std::size_t kB = static_cast<std::size_t>(B);
    constexpr double kSin60 = 0.86602540378443864676372317075294;   // sqrt(3) / 2
    constexpr double kCos72 = 0.30901699437494742410229341718282;   // cos(2*pi/5)
    constexpr double kCos144 = -0.80901699437494742410229341718282; // cos(4*pi/5)
    constexpr double kSin72 = 0.95105651629515357211643933337938;   // sin(2*pi/5)
    constexpr double kSin144 = 0.58778525229247312916870595463907;  // sin(4*pi/5)
    constexpr double kDir = Inverse ? 1.0 : -1.0;

    const int N = ctx.nlon;
    double* OPENLBM_RESTRICT src_re = in_re;
    double* OPENLBM_RESTRICT src_im = in_im;
    double* OPENLBM_RESTRICT dst_re = alt_re;
    double* OPENLBM_RESTRICT dst_im = alt_im;

    for (int st_idx = 0; st_idx < ctx.num_fft_stages; ++st_idx) {
        const SpectralTransform::FftStage& st = ctx.fft_stages[st_idx];
        const int r = st.radix;
        const int s = st.s;
        const int q = st.q;
        const std::size_t sB = static_cast<std::size_t>(s) * kB;
        const std::size_t q_stride = static_cast<std::size_t>(N / r) * kB;
        const double* OPENLBM_RESTRICT tw_r = ctx.stage_tw_re + st.tw_offset;
        const double* OPENLBM_RESTRICT tw_i = ctx.stage_tw_im + st.tw_offset;

        if (r == 2) {
            const std::size_t s2B = 2U * sB;
            for (int p = 0; p < q; ++p) {
                const std::size_t in_p = static_cast<std::size_t>(p) * sB;
                const std::size_t out_p = static_cast<std::size_t>(p) * s2B;
                for (int k = 0; k < s; ++k) {
                    const double w1r = (s == 1) ? 1.0 : tw_r[k];
                    const double w1i = (s == 1) ? 0.0 : (Inverse ? -tw_i[k] : tw_i[k]);
                    const std::size_t kB_off = static_cast<std::size_t>(k) * kB;
                    const std::size_t i0 = in_p + kB_off;
                    const std::size_t i1 = i0 + q_stride;
                    const std::size_t o0 = out_p + kB_off;
                    const std::size_t o1 = o0 + sB;
                    OPENLBM_OMP_SIMD
                    for (int b = 0; b < B; ++b) {
                        const std::size_t bu = static_cast<std::size_t>(b);
                        const double a0r = src_re[i0 + bu];
                        const double a0i = src_im[i0 + bu];
                        const double a1r = src_re[i1 + bu];
                        const double a1i = src_im[i1 + bu];
                        const double b1r = (s == 1) ? a1r : (a1r * w1r - a1i * w1i);
                        const double b1i = (s == 1) ? a1i : (a1r * w1i + a1i * w1r);
                        dst_re[o0 + bu] = a0r + b1r;
                        dst_im[o0 + bu] = a0i + b1i;
                        dst_re[o1 + bu] = a0r - b1r;
                        dst_im[o1 + bu] = a0i - b1i;
                    }
                }
            }
        } else if (r == 3) {
            const std::size_t s3B = 3U * sB;
            const std::size_t q_stride2 = 2U * q_stride;
            constexpr double kS3 = kDir * kSin60;
            for (int p = 0; p < q; ++p) {
                const std::size_t in_p = static_cast<std::size_t>(p) * sB;
                const std::size_t out_p = static_cast<std::size_t>(p) * s3B;
                for (int k = 0; k < s; ++k) {
                    const double w1r = (s == 1) ? 1.0 : tw_r[2 * k + 0];
                    const double w2r = (s == 1) ? 1.0 : tw_r[2 * k + 1];
                    const double w1i =
                        (s == 1) ? 0.0 : (Inverse ? -tw_i[2 * k + 0] : tw_i[2 * k + 0]);
                    const double w2i =
                        (s == 1) ? 0.0 : (Inverse ? -tw_i[2 * k + 1] : tw_i[2 * k + 1]);
                    const std::size_t kB_off = static_cast<std::size_t>(k) * kB;
                    const std::size_t i0 = in_p + kB_off;
                    const std::size_t i1 = i0 + q_stride;
                    const std::size_t i2 = i0 + q_stride2;
                    const std::size_t o0 = out_p + kB_off;
                    const std::size_t o1 = o0 + sB;
                    const std::size_t o2 = o1 + sB;
                    OPENLBM_OMP_SIMD
                    for (int b = 0; b < B; ++b) {
                        const std::size_t bu = static_cast<std::size_t>(b);
                        const double b0r = src_re[i0 + bu];
                        const double b0i = src_im[i0 + bu];
                        const double a1r = src_re[i1 + bu];
                        const double a1i = src_im[i1 + bu];
                        const double a2r = src_re[i2 + bu];
                        const double a2i = src_im[i2 + bu];
                        const double b1r = (s == 1) ? a1r : (a1r * w1r - a1i * w1i);
                        const double b1i = (s == 1) ? a1i : (a1r * w1i + a1i * w1r);
                        const double b2r = (s == 1) ? a2r : (a2r * w2r - a2i * w2i);
                        const double b2i = (s == 1) ? a2i : (a2r * w2i + a2i * w2r);

                        const double t1r = b1r + b2r;
                        const double t1i = b1i + b2i;
                        const double t2r = b1r - b2r;
                        const double t2i = b1i - b2i;

                        const double m1r = b0r - 0.5 * t1r;
                        const double m1i = b0i - 0.5 * t1i;
                        const double s2r = kS3 * t2r;
                        const double s2i = kS3 * t2i;

                        dst_re[o0 + bu] = b0r + t1r;
                        dst_im[o0 + bu] = b0i + t1i;
                        dst_re[o1 + bu] = m1r - s2i;
                        dst_im[o1 + bu] = m1i + s2r;
                        dst_re[o2 + bu] = m1r + s2i;
                        dst_im[o2 + bu] = m1i - s2r;
                    }
                }
            }
        } else if (r == 4) {
            const std::size_t s4B = 4U * sB;
            const std::size_t q_stride2 = 2U * q_stride;
            const std::size_t q_stride3 = 3U * q_stride;
            for (int p = 0; p < q; ++p) {
                const std::size_t in_p = static_cast<std::size_t>(p) * sB;
                const std::size_t out_p = static_cast<std::size_t>(p) * s4B;
                for (int k = 0; k < s; ++k) {
                    const double w1r = (s == 1) ? 1.0 : tw_r[3 * k + 0];
                    const double w2r = (s == 1) ? 1.0 : tw_r[3 * k + 1];
                    const double w3r = (s == 1) ? 1.0 : tw_r[3 * k + 2];
                    const double w1i =
                        (s == 1) ? 0.0 : (Inverse ? -tw_i[3 * k + 0] : tw_i[3 * k + 0]);
                    const double w2i =
                        (s == 1) ? 0.0 : (Inverse ? -tw_i[3 * k + 1] : tw_i[3 * k + 1]);
                    const double w3i =
                        (s == 1) ? 0.0 : (Inverse ? -tw_i[3 * k + 2] : tw_i[3 * k + 2]);
                    const std::size_t kB_off = static_cast<std::size_t>(k) * kB;
                    const std::size_t i0 = in_p + kB_off;
                    const std::size_t i1 = i0 + q_stride;
                    const std::size_t i2 = i0 + q_stride2;
                    const std::size_t i3 = i0 + q_stride3;
                    const std::size_t o0 = out_p + kB_off;
                    const std::size_t o1 = o0 + sB;
                    const std::size_t o2 = o1 + sB;
                    const std::size_t o3 = o2 + sB;
                    OPENLBM_OMP_SIMD
                    for (int b = 0; b < B; ++b) {
                        const std::size_t bu = static_cast<std::size_t>(b);
                        const double b0r = src_re[i0 + bu];
                        const double b0i = src_im[i0 + bu];
                        const double a1r = src_re[i1 + bu];
                        const double a1i = src_im[i1 + bu];
                        const double a2r = src_re[i2 + bu];
                        const double a2i = src_im[i2 + bu];
                        const double a3r = src_re[i3 + bu];
                        const double a3i = src_im[i3 + bu];
                        const double b1r = (s == 1) ? a1r : (a1r * w1r - a1i * w1i);
                        const double b1i = (s == 1) ? a1i : (a1r * w1i + a1i * w1r);
                        const double b2r = (s == 1) ? a2r : (a2r * w2r - a2i * w2i);
                        const double b2i = (s == 1) ? a2i : (a2r * w2i + a2i * w2r);
                        const double b3r = (s == 1) ? a3r : (a3r * w3r - a3i * w3i);
                        const double b3i = (s == 1) ? a3i : (a3r * w3i + a3i * w3r);

                        const double t0r = b0r + b2r;
                        const double t0i = b0i + b2i;
                        const double t1r = b0r - b2r;
                        const double t1i = b0i - b2i;
                        const double t2r = b1r + b3r;
                        const double t2i = b1i + b3i;
                        const double t3r = b1r - b3r;
                        const double t3i = b1i - b3i;

                        dst_re[o0 + bu] = t0r + t2r;
                        dst_im[o0 + bu] = t0i + t2i;
                        dst_re[o2 + bu] = t0r - t2r;
                        dst_im[o2 + bu] = t0i - t2i;
                        if constexpr (Inverse) {
                            dst_re[o1 + bu] = t1r - t3i;
                            dst_im[o1 + bu] = t1i + t3r;
                            dst_re[o3 + bu] = t1r + t3i;
                            dst_im[o3 + bu] = t1i - t3r;
                        } else {
                            dst_re[o1 + bu] = t1r + t3i;
                            dst_im[o1 + bu] = t1i - t3r;
                            dst_re[o3 + bu] = t1r - t3i;
                            dst_im[o3 + bu] = t1i + t3r;
                        }
                    }
                }
            }
        } else {
            // Radix-5 Stockham stage
            const std::size_t s5B = 5U * sB;
            const std::size_t q_stride2 = 2U * q_stride;
            const std::size_t q_stride3 = 3U * q_stride;
            const std::size_t q_stride4 = 4U * q_stride;
            constexpr double kS51 = kDir * kSin72;
            constexpr double kS52 = kDir * kSin144;
            for (int p = 0; p < q; ++p) {
                const std::size_t in_p = static_cast<std::size_t>(p) * sB;
                const std::size_t out_p = static_cast<std::size_t>(p) * s5B;
                for (int k = 0; k < s; ++k) {
                    const double w1r = (s == 1) ? 1.0 : tw_r[4 * k + 0];
                    const double w2r = (s == 1) ? 1.0 : tw_r[4 * k + 1];
                    const double w3r = (s == 1) ? 1.0 : tw_r[4 * k + 2];
                    const double w4r = (s == 1) ? 1.0 : tw_r[4 * k + 3];
                    const double w1i =
                        (s == 1) ? 0.0 : (Inverse ? -tw_i[4 * k + 0] : tw_i[4 * k + 0]);
                    const double w2i =
                        (s == 1) ? 0.0 : (Inverse ? -tw_i[4 * k + 1] : tw_i[4 * k + 1]);
                    const double w3i =
                        (s == 1) ? 0.0 : (Inverse ? -tw_i[4 * k + 2] : tw_i[4 * k + 2]);
                    const double w4i =
                        (s == 1) ? 0.0 : (Inverse ? -tw_i[4 * k + 3] : tw_i[4 * k + 3]);
                    const std::size_t kB_off = static_cast<std::size_t>(k) * kB;
                    const std::size_t i0 = in_p + kB_off;
                    const std::size_t i1 = i0 + q_stride;
                    const std::size_t i2 = i0 + q_stride2;
                    const std::size_t i3 = i0 + q_stride3;
                    const std::size_t i4 = i0 + q_stride4;
                    const std::size_t o0 = out_p + kB_off;
                    const std::size_t o1 = o0 + sB;
                    const std::size_t o2 = o1 + sB;
                    const std::size_t o3 = o2 + sB;
                    const std::size_t o4 = o3 + sB;
                    OPENLBM_OMP_SIMD
                    for (int b = 0; b < B; ++b) {
                        const std::size_t bu = static_cast<std::size_t>(b);
                        const double b0r = src_re[i0 + bu];
                        const double b0i = src_im[i0 + bu];
                        const double a1r = src_re[i1 + bu];
                        const double a1i = src_im[i1 + bu];
                        const double a2r = src_re[i2 + bu];
                        const double a2i = src_im[i2 + bu];
                        const double a3r = src_re[i3 + bu];
                        const double a3i = src_im[i3 + bu];
                        const double a4r = src_re[i4 + bu];
                        const double a4i = src_im[i4 + bu];
                        const double b1r = (s == 1) ? a1r : (a1r * w1r - a1i * w1i);
                        const double b1i = (s == 1) ? a1i : (a1r * w1i + a1i * w1r);
                        const double b2r = (s == 1) ? a2r : (a2r * w2r - a2i * w2i);
                        const double b2i = (s == 1) ? a2i : (a2r * w2i + a2i * w2r);
                        const double b3r = (s == 1) ? a3r : (a3r * w3r - a3i * w3i);
                        const double b3i = (s == 1) ? a3i : (a3r * w3i + a3i * w3r);
                        const double b4r = (s == 1) ? a4r : (a4r * w4r - a4i * w4i);
                        const double b4i = (s == 1) ? a4i : (a4r * w4i + a4i * w4r);

                        const double t1r = b1r + b4r;
                        const double t1i = b1i + b4i;
                        const double t2r = b2r + b3r;
                        const double t2i = b2i + b3i;
                        const double t3r = b1r - b4r;
                        const double t3i = b1i - b4i;
                        const double t4r = b2r - b3r;
                        const double t4i = b2i - b3i;

                        const double m1r = b0r + kCos72 * t1r + kCos144 * t2r;
                        const double m1i = b0i + kCos72 * t1i + kCos144 * t2i;
                        const double m2r = b0r + kCos144 * t1r + kCos72 * t2r;
                        const double m2i = b0i + kCos144 * t1i + kCos72 * t2i;

                        const double u1r = kS51 * t3r + kS52 * t4r;
                        const double u1i = kS51 * t3i + kS52 * t4i;
                        const double u2r = kS52 * t3r - kS51 * t4r;
                        const double u2i = kS52 * t3i - kS51 * t4i;

                        dst_re[o0 + bu] = b0r + t1r + t2r;
                        dst_im[o0 + bu] = b0i + t1i + t2i;
                        dst_re[o1 + bu] = m1r - u1i;
                        dst_im[o1 + bu] = m1i + u1r;
                        dst_re[o4 + bu] = m1r + u1i;
                        dst_im[o4 + bu] = m1i - u1r;
                        dst_re[o2 + bu] = m2r - u2i;
                        dst_im[o2 + bu] = m2i + u2r;
                        dst_re[o3 + bu] = m2r + u2i;
                        dst_im[o3 + bu] = m2i - u2r;
                    }
                }
            }
        }

        std::swap(src_re, dst_re);
        std::swap(src_im, dst_im);
    }

    out_re = src_re;
    out_im = src_im;
}

template <int B>
void fft_forward_batch(const detail::SpectralKernelContext& ctx, int jh0,
                       const double* OPENLBM_RESTRICT weights, double inv_n,
                       const double* OPENLBM_RESTRICT grid_in,
                       const detail::SpectralScratchView& sc, double* OPENLBM_RESTRICT s_re,
                       double* OPENLBM_RESTRICT s_im, double* OPENLBM_RESTRICT a_re,
                       double* OPENLBM_RESTRICT a_im) noexcept {
    const int N = ctx.nlon;
    const int nh = ctx.nh;

    double* OPENLBM_RESTRICT buf0_re = sc.fft_buf0_re;
    double* OPENLBM_RESTRICT buf0_im = sc.fft_buf0_im;
    double* OPENLBM_RESTRICT buf1_re = sc.fft_buf1_re;
    double* OPENLBM_RESTRICT buf1_im = sc.fft_buf1_im;

    double* out_re = nullptr;
    double* out_im = nullptr;
    if (ctx.is_pow2_nlon) {
        const int q0 = N >> 2;
        const int q2 = q0 * 2;
        const int q3 = q0 * 3;

        // Fused load + twiddle-free Stockham radix-4 Stage 0 (s = 1 -> s = 4)
        for (int b = 0; b < B; ++b) {
            const int jh = jh0 + b;
            const int jn = ctx.nlat - 1 - jh;
            const double* OPENLBM_RESTRICT in_n =
                grid_in + static_cast<std::size_t>(jn) * static_cast<std::size_t>(N);
            const double* OPENLBM_RESTRICT in_s =
                grid_in + static_cast<std::size_t>(jh) * static_cast<std::size_t>(N);
            for (int p = 0; p < q0; ++p) {
                const double a0r = in_n[p];
                const double a0i = in_s[p];
                const double a1r = in_n[p + q0];
                const double a1i = in_s[p + q0];
                const double a2r = in_n[p + q2];
                const double a2i = in_s[p + q2];
                const double a3r = in_n[p + q3];
                const double a3i = in_s[p + q3];

                const double t0r = a0r + a2r;
                const double t0i = a0i + a2i;
                const double t1r = a0r - a2r;
                const double t1i = a0i - a2i;
                const double t2r = a1r + a3r;
                const double t2i = a1i + a3i;
                const double t3r = a1r - a3r;
                const double t3i = a1i - a3i;

                const std::size_t base =
                    static_cast<std::size_t>(p * 4) * static_cast<std::size_t>(B) +
                    static_cast<std::size_t>(b);
                buf0_re[base] = t0r + t2r;
                buf0_im[base] = t0i + t2i;
                buf0_re[base + B] = t1r + t3i;
                buf0_im[base + B] = t1i - t3r;
                buf0_re[base + 2 * B] = t0r - t2r;
                buf0_im[base + 2 * B] = t0i - t2i;
                buf0_re[base + 3 * B] = t1r - t3i;
                buf0_im[base + 3 * B] = t1i + t3r;
            }
        }

        fft_stockham_from_s4<false, B>(ctx, buf0_re, buf0_im, buf1_re, buf1_im, out_re, out_im);
    } else {
        for (int b = 0; b < B; ++b) {
            const int jh = jh0 + b;
            const int jn = ctx.nlat - 1 - jh;
            const double* OPENLBM_RESTRICT in_n =
                grid_in + static_cast<std::size_t>(jn) * static_cast<std::size_t>(N);
            const double* OPENLBM_RESTRICT in_s =
                grid_in + static_cast<std::size_t>(jh) * static_cast<std::size_t>(N);
            for (int k = 0; k < N; ++k) {
                const std::size_t idx = static_cast<std::size_t>(k) * static_cast<std::size_t>(B) +
                                        static_cast<std::size_t>(b);
                buf0_re[idx] = in_n[k];
                buf0_im[idx] = in_s[k];
            }
        }
        fft_stockham_mixed<false, B>(ctx, buf0_re, buf0_im, buf1_re, buf1_im, out_re, out_im);
    }

    double w05_batch[B];
    for (int b = 0; b < B; ++b) {
        const double w = weights[jh0 + b] * inv_n;
        w05_batch[b] = 0.5 * w;
        const double r0 = out_re[b];
        const double i0 = out_im[b];
        s_re[jh0 + b] = w * (r0 + i0);
        a_re[jh0 + b] = w * (r0 - i0);
    }

    for (int m = 1; m <= ctx.T; ++m) {
        const double* OPENLBM_RESTRICT rp =
            out_re + static_cast<std::size_t>(m) * static_cast<std::size_t>(B);
        const double* OPENLBM_RESTRICT ip =
            out_im + static_cast<std::size_t>(m) * static_cast<std::size_t>(B);
        const double* OPENLBM_RESTRICT rn =
            out_re + static_cast<std::size_t>(N - m) * static_cast<std::size_t>(B);
        const double* OPENLBM_RESTRICT in =
            out_im + static_cast<std::size_t>(N - m) * static_cast<std::size_t>(B);
        const std::size_t off = static_cast<std::size_t>(m) * static_cast<std::size_t>(nh) +
                                static_cast<std::size_t>(jh0);

        double* OPENLBM_RESTRICT sr = s_re + off;
        double* OPENLBM_RESTRICT si = s_im + off;
        double* OPENLBM_RESTRICT ar = a_re + off;
        double* OPENLBM_RESTRICT ai = a_im + off;

        for (int b = 0; b < B; ++b) {
            const double w05 = w05_batch[b];
            const double a = rp[b];
            const double bi = ip[b];
            const double c = rn[b];
            const double d = in[b];
            const double ac = a + c;
            const double bd = bi + d;
            const double b_d = bi - d;
            const double c_a = c - a;
            sr[b] = w05 * (ac + bd);
            ar[b] = w05 * (ac - bd);
            si[b] = w05 * (b_d + c_a);
            ai[b] = w05 * (b_d - c_a);
        }
    }
}

void fft_forward_grid(const detail::SpectralKernelContext& ctx,
                      const double* OPENLBM_RESTRICT grid_in,
                      const double* OPENLBM_RESTRICT weights, double inv_n,
                      const detail::SpectralScratchView& sc, double* OPENLBM_RESTRICT s_re,
                      double* OPENLBM_RESTRICT s_im, double* OPENLBM_RESTRICT a_re,
                      double* OPENLBM_RESTRICT a_im) noexcept {
    dispatch_fft_batches<detail::SpectralKernelContext::kFftBatch>(
        ctx.nh, [&]<int B>(int jh) noexcept {
            fft_forward_batch<B>(ctx, jh, weights, inv_n, grid_in, sc, s_re, s_im, a_re, a_im);
        });
}

#if !defined(OPENLBM_AVX2_ANALYSIS_OPTIN_TU)
template <bool Scaled, int B>
void fft_inverse_batch(const detail::SpectralKernelContext& ctx, int jh0,
                       [[maybe_unused]] const double* OPENLBM_RESTRICT scale,
                       const double* OPENLBM_RESTRICT s_re, const double* OPENLBM_RESTRICT s_im,
                       const double* OPENLBM_RESTRICT a_re, const double* OPENLBM_RESTRICT a_im,
                       const detail::SpectralScratchView& sc,
                       double* OPENLBM_RESTRICT grid_out) noexcept {
    const int N = ctx.nlon;
    const int nh = ctx.nh;
    double* OPENLBM_RESTRICT buf0_re = sc.fft_buf0_re;
    double* OPENLBM_RESTRICT buf0_im = sc.fft_buf0_im;
    double* OPENLBM_RESTRICT buf1_re = sc.fft_buf1_re;
    double* OPENLBM_RESTRICT buf1_im = sc.fft_buf1_im;

    // Pack natural-order active modes m = 0 and m = 1..T (conjugate pair at N - m)
    for (int b = 0; b < B; ++b) {
        const double sr0 = s_re[jh0 + b];
        const double ar0 = a_re[jh0 + b];
        if constexpr (Scaled) {
            const double sc_b = scale[jh0 + b];
            buf0_re[b] = sc_b * (sr0 + ar0);
            buf0_im[b] = sc_b * (sr0 - ar0);
        } else {
            buf0_re[b] = sr0 + ar0;
            buf0_im[b] = sr0 - ar0;
        }
    }

    for (int m = 1; m <= ctx.T; ++m) {
        const std::size_t off = static_cast<std::size_t>(m) * static_cast<std::size_t>(nh) +
                                static_cast<std::size_t>(jh0);
        const double* OPENLBM_RESTRICT sr = s_re + off;
        const double* OPENLBM_RESTRICT si = s_im + off;
        const double* OPENLBM_RESTRICT ar = a_re + off;
        const double* OPENLBM_RESTRICT ai = a_im + off;

        double* OPENLBM_RESTRICT rp =
            buf0_re + static_cast<std::size_t>(m) * static_cast<std::size_t>(B);
        double* OPENLBM_RESTRICT ip =
            buf0_im + static_cast<std::size_t>(m) * static_cast<std::size_t>(B);
        double* OPENLBM_RESTRICT rn =
            buf0_re + static_cast<std::size_t>(N - m) * static_cast<std::size_t>(B);
        double* OPENLBM_RESTRICT in =
            buf0_im + static_cast<std::size_t>(N - m) * static_cast<std::size_t>(B);

        for (int b = 0; b < B; ++b) {
            double xnr = sr[b] + ar[b];
            double xsr = sr[b] - ar[b];
            double xni = si[b] + ai[b];
            double xsi = si[b] - ai[b];
            if constexpr (Scaled) {
                const double sc_b = scale[jh0 + b];
                xnr *= sc_b;
                xsr *= sc_b;
                xni *= sc_b;
                xsi *= sc_b;
            }
            rp[b] = xnr - xsi;
            ip[b] = xni + xsr;
            rn[b] = xnr + xsi;
            in[b] = -xni + xsr;
        }
    }

    double* out_re = nullptr;
    double* out_im = nullptr;
    if (!ctx.is_pow2_nlon) {
        const std::size_t zero_beg =
            static_cast<std::size_t>(ctx.T + 1) * static_cast<std::size_t>(B);
        const std::size_t zero_end =
            static_cast<std::size_t>(N - ctx.T) * static_cast<std::size_t>(B);
        for (std::size_t idx = zero_beg; idx < zero_end; ++idx) {
            buf0_re[idx] = 0.0;
            buf0_im[idx] = 0.0;
        }
        fft_stockham_mixed<true, B>(ctx, buf0_re, buf0_im, buf1_re, buf1_im, out_re, out_im);
    } else {
        // Twiddle-free Stockham radix-4 Stage 0 (s = 1 -> s = 4, Inverse = true).
        // Active inputs are restricted to m in [0, T] U [N - T, N - 1]; when 2*T + 1 < N,
        // partitioning p in [0, q0) by active input subset skips the inactive zero band
        // [T + 1, N - T - 1] completely without needing to zero-fill buf0.
        const int q0 = N >> 2;
        const std::size_t b_stride = static_cast<std::size_t>(B);
        const std::size_t q_stride4 = static_cast<std::size_t>(q0) * b_stride;

        auto run_stage0_full = [&](int p_beg, int p_end) noexcept {
            const double* OPENLBM_RESTRICT sr = buf0_re;
            const double* OPENLBM_RESTRICT si = buf0_im;
            double* OPENLBM_RESTRICT dr = buf1_re;
            double* OPENLBM_RESTRICT di = buf1_im;
            for (int p = p_beg; p < p_end; ++p) {
                const std::size_t i0 = static_cast<std::size_t>(p) * b_stride;
                const std::size_t i1 = i0 + q_stride4;
                const std::size_t i2 = i1 + q_stride4;
                const std::size_t i3 = i2 + q_stride4;

                const std::size_t o0 = static_cast<std::size_t>(p * 4) * b_stride;
                const std::size_t o1 = o0 + b_stride;
                const std::size_t o2 = o1 + b_stride;
                const std::size_t o3 = o2 + b_stride;

                OPENLBM_OMP_SIMD
                for (int b = 0; b < B; ++b) {
                    const std::size_t bu = static_cast<std::size_t>(b);
                    const double a0r = sr[i0 + bu];
                    const double a0i = si[i0 + bu];
                    const double a1r = sr[i1 + bu];
                    const double a1i = si[i1 + bu];
                    const double a2r = sr[i2 + bu];
                    const double a2i = si[i2 + bu];
                    const double a3r = sr[i3 + bu];
                    const double a3i = si[i3 + bu];

                    const double t0r = a0r + a2r;
                    const double t0i = a0i + a2i;
                    const double t1r = a0r - a2r;
                    const double t1i = a0i - a2i;
                    const double t2r = a1r + a3r;
                    const double t2i = a1i + a3i;
                    const double t3r = a1r - a3r;
                    const double t3i = a1i - a3i;

                    dr[o0 + bu] = t0r + t2r;
                    di[o0 + bu] = t0i + t2i;
                    dr[o1 + bu] = t1r - t3i;
                    di[o1 + bu] = t1i + t3r;
                    dr[o2 + bu] = t0r - t2r;
                    di[o2 + bu] = t0i - t2i;
                    dr[o3 + bu] = t1r + t3i;
                    di[o3 + bu] = t1i - t3r;
                }
            }
        };

        if (2 * ctx.T + 1 < N) {
            auto run_stage0_a0 = [&](int p_beg, int p_end) noexcept {
                const double* OPENLBM_RESTRICT sr = buf0_re;
                const double* OPENLBM_RESTRICT si = buf0_im;
                double* OPENLBM_RESTRICT dr = buf1_re;
                double* OPENLBM_RESTRICT di = buf1_im;
                for (int p = p_beg; p < p_end; ++p) {
                    const std::size_t i0 = static_cast<std::size_t>(p) * b_stride;
                    const std::size_t o0 = static_cast<std::size_t>(p * 4) * b_stride;
                    const std::size_t o1 = o0 + b_stride;
                    const std::size_t o2 = o1 + b_stride;
                    const std::size_t o3 = o2 + b_stride;
                    OPENLBM_OMP_SIMD
                    for (int b = 0; b < B; ++b) {
                        const std::size_t bu = static_cast<std::size_t>(b);
                        const double a0r = sr[i0 + bu];
                        const double a0i = si[i0 + bu];
                        dr[o0 + bu] = a0r;
                        di[o0 + bu] = a0i;
                        dr[o1 + bu] = a0r;
                        di[o1 + bu] = a0i;
                        dr[o2 + bu] = a0r;
                        di[o2 + bu] = a0i;
                        dr[o3 + bu] = a0r;
                        di[o3 + bu] = a0i;
                    }
                }
            };

            auto run_stage0_zero = [&](int p_beg, int p_end) noexcept {
                double* OPENLBM_RESTRICT dr = buf1_re;
                double* OPENLBM_RESTRICT di = buf1_im;
                for (int p = p_beg; p < p_end; ++p) {
                    const std::size_t o0 = static_cast<std::size_t>(p * 4) * b_stride;
                    const std::size_t o1 = o0 + b_stride;
                    const std::size_t o2 = o1 + b_stride;
                    const std::size_t o3 = o2 + b_stride;
                    OPENLBM_OMP_SIMD
                    for (int b = 0; b < B; ++b) {
                        const std::size_t bu = static_cast<std::size_t>(b);
                        dr[o0 + bu] = 0.0;
                        di[o0 + bu] = 0.0;
                        dr[o1 + bu] = 0.0;
                        di[o1 + bu] = 0.0;
                        dr[o2 + bu] = 0.0;
                        di[o2 + bu] = 0.0;
                        dr[o3 + bu] = 0.0;
                        di[o3 + bu] = 0.0;
                    }
                }
            };

            auto run_stage0_a3 = [&](int p_beg, int p_end) noexcept {
                const double* OPENLBM_RESTRICT sr = buf0_re;
                const double* OPENLBM_RESTRICT si = buf0_im;
                double* OPENLBM_RESTRICT dr = buf1_re;
                double* OPENLBM_RESTRICT di = buf1_im;
                for (int p = p_beg; p < p_end; ++p) {
                    const std::size_t i3 = static_cast<std::size_t>(p) * b_stride + 3U * q_stride4;
                    const std::size_t o0 = static_cast<std::size_t>(p * 4) * b_stride;
                    const std::size_t o1 = o0 + b_stride;
                    const std::size_t o2 = o1 + b_stride;
                    const std::size_t o3 = o2 + b_stride;
                    OPENLBM_OMP_SIMD
                    for (int b = 0; b < B; ++b) {
                        const std::size_t bu = static_cast<std::size_t>(b);
                        const double a3r = sr[i3 + bu];
                        const double a3i = si[i3 + bu];
                        dr[o0 + bu] = a3r;
                        di[o0 + bu] = a3i;
                        dr[o1 + bu] = a3i;
                        di[o1 + bu] = -a3r;
                        dr[o2 + bu] = -a3r;
                        di[o2 + bu] = -a3i;
                        dr[o3 + bu] = -a3i;
                        di[o3 + bu] = a3r;
                    }
                }
            };

            auto run_stage0_a0_a3 = [&](int p_beg, int p_end) noexcept {
                const double* OPENLBM_RESTRICT sr = buf0_re;
                const double* OPENLBM_RESTRICT si = buf0_im;
                double* OPENLBM_RESTRICT dr = buf1_re;
                double* OPENLBM_RESTRICT di = buf1_im;
                for (int p = p_beg; p < p_end; ++p) {
                    const std::size_t i0 = static_cast<std::size_t>(p) * b_stride;
                    const std::size_t i3 = i0 + 3U * q_stride4;
                    const std::size_t o0 = static_cast<std::size_t>(p * 4) * b_stride;
                    const std::size_t o1 = o0 + b_stride;
                    const std::size_t o2 = o1 + b_stride;
                    const std::size_t o3 = o2 + b_stride;
                    OPENLBM_OMP_SIMD
                    for (int b = 0; b < B; ++b) {
                        const std::size_t bu = static_cast<std::size_t>(b);
                        const double a0r = sr[i0 + bu];
                        const double a0i = si[i0 + bu];
                        const double a3r = sr[i3 + bu];
                        const double a3i = si[i3 + bu];
                        dr[o0 + bu] = a0r + a3r;
                        di[o0 + bu] = a0i + a3i;
                        dr[o1 + bu] = a0r + a3i;
                        di[o1 + bu] = a0i - a3r;
                        dr[o2 + bu] = a0r - a3r;
                        di[o2 + bu] = a0i - a3i;
                        dr[o3 + bu] = a0r - a3i;
                        di[o3 + bu] = a0i + a3r;
                    }
                }
            };

            auto run_stage0_a0_a1_a3 = [&](int p_beg, int p_end) noexcept {
                const double* OPENLBM_RESTRICT sr = buf0_re;
                const double* OPENLBM_RESTRICT si = buf0_im;
                double* OPENLBM_RESTRICT dr = buf1_re;
                double* OPENLBM_RESTRICT di = buf1_im;
                for (int p = p_beg; p < p_end; ++p) {
                    const std::size_t i0 = static_cast<std::size_t>(p) * b_stride;
                    const std::size_t i1 = i0 + q_stride4;
                    const std::size_t i3 = i0 + 3U * q_stride4;
                    const std::size_t o0 = static_cast<std::size_t>(p * 4) * b_stride;
                    const std::size_t o1 = o0 + b_stride;
                    const std::size_t o2 = o1 + b_stride;
                    const std::size_t o3 = o2 + b_stride;
                    OPENLBM_OMP_SIMD
                    for (int b = 0; b < B; ++b) {
                        const std::size_t bu = static_cast<std::size_t>(b);
                        const double a0r = sr[i0 + bu];
                        const double a0i = si[i0 + bu];
                        const double a1r = sr[i1 + bu];
                        const double a1i = si[i1 + bu];
                        const double a3r = sr[i3 + bu];
                        const double a3i = si[i3 + bu];

                        const double t2r = a1r + a3r;
                        const double t2i = a1i + a3i;
                        const double t3r = a1r - a3r;
                        const double t3i = a1i - a3i;

                        dr[o0 + bu] = a0r + t2r;
                        di[o0 + bu] = a0i + t2i;
                        dr[o1 + bu] = a0r - t3i;
                        di[o1 + bu] = a0i + t3r;
                        dr[o2 + bu] = a0r - t2r;
                        di[o2 + bu] = a0i - t2i;
                        dr[o3 + bu] = a0r + t3i;
                        di[o3 + bu] = a0i - t3r;
                    }
                }
            };

            auto run_stage0_a0_a2_a3 = [&](int p_beg, int p_end) noexcept {
                const double* OPENLBM_RESTRICT sr = buf0_re;
                const double* OPENLBM_RESTRICT si = buf0_im;
                double* OPENLBM_RESTRICT dr = buf1_re;
                double* OPENLBM_RESTRICT di = buf1_im;
                for (int p = p_beg; p < p_end; ++p) {
                    const std::size_t i0 = static_cast<std::size_t>(p) * b_stride;
                    const std::size_t i2 = i0 + 2U * q_stride4;
                    const std::size_t i3 = i2 + q_stride4;
                    const std::size_t o0 = static_cast<std::size_t>(p * 4) * b_stride;
                    const std::size_t o1 = o0 + b_stride;
                    const std::size_t o2 = o1 + b_stride;
                    const std::size_t o3 = o2 + b_stride;
                    OPENLBM_OMP_SIMD
                    for (int b = 0; b < B; ++b) {
                        const std::size_t bu = static_cast<std::size_t>(b);
                        const double a0r = sr[i0 + bu];
                        const double a0i = si[i0 + bu];
                        const double a2r = sr[i2 + bu];
                        const double a2i = si[i2 + bu];
                        const double a3r = sr[i3 + bu];
                        const double a3i = si[i3 + bu];

                        const double t0r = a0r + a2r;
                        const double t0i = a0i + a2i;
                        const double t1r = a0r - a2r;
                        const double t1i = a0i - a2i;

                        dr[o0 + bu] = t0r + a3r;
                        di[o0 + bu] = t0i + a3i;
                        dr[o1 + bu] = t1r + a3i;
                        di[o1 + bu] = t1i - a3r;
                        dr[o2 + bu] = t0r - a3r;
                        di[o2 + bu] = t0i - a3i;
                        dr[o3 + bu] = t1r - a3i;
                        di[o3 + bu] = t1i + a3r;
                    }
                }
            };

            if (ctx.T < q0) {
                const int p_a0_end = ctx.T + 1;
                const int p_a3_beg = q0 - ctx.T;
                if (p_a0_end <= p_a3_beg) {
                    run_stage0_a0(0, p_a0_end);
                    run_stage0_zero(p_a0_end, p_a3_beg);
                    run_stage0_a3(p_a3_beg, q0);
                } else {
                    run_stage0_a0(0, p_a3_beg);
                    run_stage0_a0_a3(p_a3_beg, p_a0_end);
                    run_stage0_a3(p_a0_end, q0);
                }
            } else {
                const int p_a1_end = ctx.T - q0 + 1;
                const int p_a2_beg = 2 * q0 - ctx.T;
                if (p_a1_end <= p_a2_beg) {
                    run_stage0_a0_a1_a3(0, p_a1_end);
                    run_stage0_a0_a3(p_a1_end, p_a2_beg);
                    run_stage0_a0_a2_a3(p_a2_beg, q0);
                } else {
                    run_stage0_a0_a1_a3(0, p_a2_beg);
                    run_stage0_full(p_a2_beg, p_a1_end);
                    run_stage0_a0_a2_a3(p_a1_end, q0);
                }
            }
        } else {
            run_stage0_full(0, q0);
        }

        fft_stockham_from_s4<true, B>(ctx, buf1_re, buf1_im, buf0_re, buf0_im, out_re, out_im);
    }

    // Scatter transposed batch lanes to NH and SH grid rows
    for (int b = 0; b < B; ++b) {
        const int jh = jh0 + b;
        const int jn = ctx.nlat - 1 - jh;
        double* OPENLBM_RESTRICT row_n =
            grid_out + static_cast<std::size_t>(jn) * static_cast<std::size_t>(N);
        double* OPENLBM_RESTRICT row_s =
            grid_out + static_cast<std::size_t>(jh) * static_cast<std::size_t>(N);
        for (int k = 0; k < N; ++k) {
            const std::size_t idx = static_cast<std::size_t>(k) * static_cast<std::size_t>(B) +
                                    static_cast<std::size_t>(b);
            row_n[k] = out_re[idx];
            row_s[k] = out_im[idx];
        }
    }
}

template <bool Scaled>
void fft_inverse_grid(const detail::SpectralKernelContext& ctx,
                      const double* OPENLBM_RESTRICT scale, const double* OPENLBM_RESTRICT s_re,
                      const double* OPENLBM_RESTRICT s_im, const double* OPENLBM_RESTRICT a_re,
                      const double* OPENLBM_RESTRICT a_im, const detail::SpectralScratchView& sc,
                      double* OPENLBM_RESTRICT grid_out) noexcept {
    dispatch_fft_batches<detail::SpectralKernelContext::kFftBatch>(
        ctx.nh, [&]<int B>(int jh) noexcept {
            fft_inverse_batch<Scaled, B>(ctx, jh, scale, s_re, s_im, a_re, a_im, sc, grid_out);
        });
}
#endif // !defined(OPENLBM_AVX2_ANALYSIS_OPTIN_TU)

} // namespace

#if !defined(OPENLBM_AVX2_ANALYSIS_OPTIN_TU)
void g2s_2d_impl(const detail::SpectralKernelContext& ctx, const double* OPENLBM_RESTRICT grid_in,
                 double* OPENLBM_RESTRICT spec_out,
                 const detail::SpectralScratchView& sc) noexcept {
    const int N = ctx.nlon;
    const int nh = ctx.nh;
    const double inv_n = 1.0 / static_cast<double>(N);

    double* OPENLBM_RESTRICT s_re = sc.sA_re;
    double* OPENLBM_RESTRICT s_im = sc.sA_im;
    double* OPENLBM_RESTRICT a_re = sc.aA_re;
    double* OPENLBM_RESTRICT a_im = sc.aA_im;

    // Batched NH+SH forward FFT -> directly populate weighted symmetric/antisymmetric arrays [m *
    // nh + jh]
    fft_forward_grid(ctx, grid_in, ctx.w_half_nh, inv_n, sc, s_re, s_im, a_re, a_im);

    // Legendre integration (unit-stride over jh = 0..nh-1 for NEON SIMD)
    for (int m = 0; m <= ctx.T; ++m) {
        const int eo = ctx.even_offset[static_cast<std::size_t>(m)];
        const int oo = ctx.odd_offset[static_cast<std::size_t>(m)];
        const int ne = ctx.even_count[static_cast<std::size_t>(m)];
        const int no = ctx.odd_count[static_cast<std::size_t>(m)];
        const std::size_t moff = static_cast<std::size_t>(m) * nh;

        const double* OPENLBM_RESTRICT sr = s_re + moff;
        const double* OPENLBM_RESTRICT ar = a_re + moff;

        if (m == 0) {
            for (int ie = 0; ie < ne; ++ie) {
                const double* OPENLBM_RESTRICT P =
                    ctx.P_even + static_cast<std::size_t>(eo + ie) * nh;
                double s = 0.0;
                for (int jh = 0; jh < nh; ++jh) {
                    s += P[jh] * sr[jh];
                }
                spec_out[2 * ie] = s;
            }
            for (int io = 0; io < no; ++io) {
                const double* OPENLBM_RESTRICT P =
                    ctx.P_odd + static_cast<std::size_t>(oo + io) * nh;
                double s = 0.0;
                for (int jh = 0; jh < nh; ++jh) {
                    s += P[jh] * ar[jh];
                }
                spec_out[2 * io + 1] = s;
            }
        } else {
            const double* OPENLBM_RESTRICT si = s_im + moff;
            const double* OPENLBM_RESTRICT ai = a_im + moff;
            const int rbase = ctx.m_real_offset[static_cast<std::size_t>(m)];
            for (int ie = 0; ie < ne; ++ie) {
                const double* OPENLBM_RESTRICT P =
                    ctx.P_even + static_cast<std::size_t>(eo + ie) * nh;
                double vr = 0.0;
                double vi = 0.0;
                for (int jh = 0; jh < nh; ++jh) {
                    const double p = P[jh];
                    vr += p * sr[jh];
                    vi += p * si[jh];
                }
                const int ridx = rbase + 2 * (2 * ie);
                spec_out[ridx] = vr;
                spec_out[ridx + 1] = vi;
            }
            for (int io = 0; io < no; ++io) {
                const double* OPENLBM_RESTRICT P =
                    ctx.P_odd + static_cast<std::size_t>(oo + io) * nh;
                double vr = 0.0;
                double vi = 0.0;
                for (int jh = 0; jh < nh; ++jh) {
                    const double p = P[jh];
                    vr += p * ar[jh];
                    vi += p * ai[jh];
                }
                const int ridx = rbase + 2 * (2 * io + 1);
                spec_out[ridx] = vr;
                spec_out[ridx + 1] = vi;
            }
        }
    }
}

void s2g_2d_impl(const detail::SpectralKernelContext& ctx, const double* OPENLBM_RESTRICT spec_in,
                 double* OPENLBM_RESTRICT grid_out,
                 const detail::SpectralScratchView& sc) noexcept {
    const int nh = ctx.nh;

    double* OPENLBM_RESTRICT s_re = sc.sA_re;
    double* OPENLBM_RESTRICT s_im = sc.sA_im;
    double* OPENLBM_RESTRICT a_re = sc.aA_re;
    double* OPENLBM_RESTRICT a_im = sc.aA_im;

    for (int m = 0; m <= ctx.T; ++m) {
        const int eo = ctx.even_offset[static_cast<std::size_t>(m)];
        const int oo = ctx.odd_offset[static_cast<std::size_t>(m)];
        const int ne = ctx.even_count[static_cast<std::size_t>(m)];
        const int no = ctx.odd_count[static_cast<std::size_t>(m)];
        const std::size_t moff = static_cast<std::size_t>(m) * nh;

        double* OPENLBM_RESTRICT sr = s_re + moff;
        double* OPENLBM_RESTRICT ar = a_re + moff;
        std::fill_n(sr, static_cast<std::size_t>(nh), 0.0);
        std::fill_n(ar, static_cast<std::size_t>(nh), 0.0);

        if (m == 0) {
            for (int ie = 0; ie < ne; ++ie) {
                const double c = spec_in[2 * ie];
                const double* OPENLBM_RESTRICT P =
                    ctx.P_even + static_cast<std::size_t>(eo + ie) * nh;
                for (int jh = 0; jh < nh; ++jh) {
                    sr[jh] += c * P[jh];
                }
            }
            for (int io = 0; io < no; ++io) {
                const double c = spec_in[2 * io + 1];
                const double* OPENLBM_RESTRICT P =
                    ctx.P_odd + static_cast<std::size_t>(oo + io) * nh;
                for (int jh = 0; jh < nh; ++jh) {
                    ar[jh] += c * P[jh];
                }
            }
        } else {
            double* OPENLBM_RESTRICT si = s_im + moff;
            double* OPENLBM_RESTRICT ai = a_im + moff;
            std::fill_n(si, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(ai, static_cast<std::size_t>(nh), 0.0);
            const int rbase = ctx.m_real_offset[static_cast<std::size_t>(m)];

            for (int ie = 0; ie < ne; ++ie) {
                const int ridx = rbase + 2 * (2 * ie);
                const double cr = spec_in[ridx];
                const double ci = spec_in[ridx + 1];
                const double* OPENLBM_RESTRICT P =
                    ctx.P_even + static_cast<std::size_t>(eo + ie) * nh;
                for (int jh = 0; jh < nh; ++jh) {
                    const double p = P[jh];
                    sr[jh] += cr * p;
                    si[jh] += ci * p;
                }
            }
            for (int io = 0; io < no; ++io) {
                const int ridx = rbase + 2 * (2 * io + 1);
                const double cr = spec_in[ridx];
                const double ci = spec_in[ridx + 1];
                const double* OPENLBM_RESTRICT P =
                    ctx.P_odd + static_cast<std::size_t>(oo + io) * nh;
                for (int jh = 0; jh < nh; ++jh) {
                    const double p = P[jh];
                    ar[jh] += cr * p;
                    ai[jh] += ci * p;
                }
            }
        }
    }

    fft_inverse_grid<false>(ctx, nullptr, s_re, s_im, a_re, a_im, sc, grid_out);
}
#endif // !defined(OPENLBM_AVX2_ANALYSIS_OPTIN_TU)

#if defined(OPENLBM_AVX2_ANALYSIS_PANELS_TU)
void g2s_batch_panels_impl(const detail::SpectralKernelContext& ctx, const double* grid_in,
                           double* spec_out, int nlev, std::size_t grid_stride,
                           const detail::SpectralScratchView& sc) noexcept {
    g2s_batch_multi_panels_impl(ctx, &grid_in, &spec_out, 1, nlev, grid_stride, sc);
}

void g2s_batch_multi_panels_impl(const detail::SpectralKernelContext& ctx,
                                 const double* const* grid_in, double* const* spec_out, int nfields,
                                 int nlev, std::size_t grid_stride,
                                 const detail::SpectralScratchView& sc) noexcept {
#elif defined(OPENLBM_AVX2_ANALYSIS_PACKED_TU)
void g2s_batch_packed_impl(const detail::SpectralKernelContext& ctx, const double* grid_in,
                           double* spec_out, int nlev, std::size_t grid_stride,
                           const detail::SpectralScratchView& sc) noexcept {
    g2s_batch_multi_packed_impl(ctx, &grid_in, &spec_out, 1, nlev, grid_stride, sc);
}

void g2s_batch_multi_packed_impl(const detail::SpectralKernelContext& ctx,
                                 const double* const* grid_in, double* const* spec_out, int nfields,
                                 int nlev, std::size_t grid_stride,
                                 const detail::SpectralScratchView& sc) noexcept {
#else
void g2s_batch_impl(const detail::SpectralKernelContext& ctx, const double* grid_in,
                    double* spec_out, int nlev, std::size_t grid_stride,
                    const detail::SpectralScratchView& sc) noexcept {
    g2s_batch_multi_impl(ctx, &grid_in, &spec_out, 1, nlev, grid_stride, sc);
}

void g2s_batch_multi_impl(const detail::SpectralKernelContext& ctx, const double* const* grid_in,
                          double* const* spec_out, int nfields, int nlev, std::size_t grid_stride,
                          const detail::SpectralScratchView& sc) noexcept {
#endif
    if (nfields <= 0 || nlev <= 0 || !grid_in || !spec_out) return;
    const std::size_t nf = static_cast<std::size_t>(nfields);
    const std::size_t nl = static_cast<std::size_t>(nlev);
    if (nf > std::numeric_limits<std::size_t>::max() / nl) return;
    const std::size_t total = nf * nl;
    if (total == 1) {
        g2s_2d_impl(ctx, grid_in[0], spec_out[0], sc);
        return;
    }
    const int N = ctx.nlon;
    const int nh = ctx.nh;
    const double inv_n = 1.0 / static_cast<double>(N);
    const std::size_t gstride =
        (grid_stride != 0) ? grid_stride
                           : (static_cast<std::size_t>(ctx.nlat) * static_cast<std::size_t>(N));
    const std::size_t nm = static_cast<std::size_t>(ctx.nmodes);
    const std::size_t level_stride =
        static_cast<std::size_t>(ctx.T + 1) * static_cast<std::size_t>(nh) + 8;

    double* sA_re = sc.sA_re;
    double* sA_im = sc.sA_im;
    double* aA_re = sc.aA_re;
    double* aA_im = sc.aA_im;
    double* sB_re = sc.sB_re;
    double* sB_im = sc.sB_im;
    double* aB_re = sc.aB_re;
    double* aB_im = sc.aB_im;
    double* c_pack = sc.c_pack;

    for (std::size_t idx0 = 0; idx0 < total;) {
        const int nb = choose_scalar_chunk(total - idx0);
        const int nb0 = split_scalar_chunk(nb);
        const int nb1 = nb - nb0;

        double* spec0[detail::SpectralKernelContext::kVectorBatch] = {};
        double* spec1[detail::SpectralKernelContext::kVectorBatch] = {};

        // Batched Stockham forward FFTs into cache-compact level-major padded panel buffers
        for (int b = 0; b < nb0; ++b) {
            const std::size_t idx = idx0 + static_cast<std::size_t>(b);
            const std::size_t f = idx / nl;
            const std::size_t k = idx - f * nl;
            spec0[b] = spec_out[f] + k * nm;
            const double* gk = grid_in[f] + k * gstride;
            const std::size_t boff = static_cast<std::size_t>(b) * level_stride;
            fft_forward_grid(ctx, gk, ctx.w_half_nh, inv_n, sc, sA_re + boff, sA_im + boff,
                             aA_re + boff, aA_im + boff);
        }
        for (int b = 0; b < nb1; ++b) {
            const std::size_t idx = idx0 + static_cast<std::size_t>(nb0 + b);
            const std::size_t f = idx / nl;
            const std::size_t k = idx - f * nl;
            spec1[b] = spec_out[f] + k * nm;
            const double* gk = grid_in[f] + k * gstride;
            const std::size_t boff = static_cast<std::size_t>(b) * level_stride;
            fft_forward_grid(ctx, gk, ctx.w_half_nh, inv_n, sc, sB_re + boff, sB_im + boff,
                             aB_re + boff, aB_im + boff);
        }

        // Batched Legendre integration: 2x4 register-blocked GEMM per wavenumber m
        for (int m = 0; m <= ctx.T; ++m) {
            const int eo = ctx.even_offset[static_cast<std::size_t>(m)];
            const int oo = ctx.odd_offset[static_cast<std::size_t>(m)];
            const int ne = ctx.even_count[static_cast<std::size_t>(m)];
            const int no = ctx.odd_count[static_cast<std::size_t>(m)];
            const std::size_t moff = static_cast<std::size_t>(m) * static_cast<std::size_t>(nh);
            const double* Pe = ctx.P_even + static_cast<std::size_t>(eo) * nh;
            const double* Po = ctx.P_odd + static_cast<std::size_t>(oo) * nh;

            auto run_tile = [&](int tile_nb, double* const* spec_ptrs, const double* sr_base,
                                const double* si_base, const double* ar_base,
                                const double* ai_base) {
                dispatch_nb4(tile_nb, [&]<int NB>() {
                    if (m == 0) {
#if defined(OPENLBM_AVX2_ANALYSIS_PANELS_TU) && defined(__AVX2__) &&                               \
    (defined(__FMA__) || defined(_MSC_VER))
                        gemm_anal_panel_avx2_fma<false, NB>(Pe, ne, nh, 1.0, sr_base, level_stride,
                                                            c_pack);
#elif defined(OPENLBM_AVX2_ANALYSIS_PACKED_TU) && defined(__AVX2__) &&                             \
    (defined(__FMA__) || defined(_MSC_VER))
                        if constexpr (NB >= 2) {
                            if (ne >= kPackedAnalMinCount && nh <= N) {
                                gemm_anal_packed<false, NB, 1>(Pe, ne, nh, 1.0, 0.0, 0.0, 0.0,
                                                               sr_base, nullptr, nullptr, nullptr,
                                                               level_stride, c_pack, nullptr,
                                                               nullptr, nullptr, sc);
                            } else {
                                gemm_anal_panel<false, NB>(Pe, ne, nh, 1.0, sr_base, level_stride,
                                                           c_pack);
                            }
                        } else {
                            gemm_anal_panel<false, NB>(Pe, ne, nh, 1.0, sr_base, level_stride,
                                                       c_pack);
                        }
#else
                        gemm_anal_panel<false, NB>(Pe, ne, nh, 1.0, sr_base, level_stride, c_pack);
#endif
                        for (int ie = 0; ie < ne; ++ie) {
                            for (int b = 0; b < NB; ++b) {
                                spec_ptrs[b][2 * ie] = c_pack[ie * NB + b];
                            }
                        }
                        if (no > 0) {
#if defined(OPENLBM_AVX2_ANALYSIS_PANELS_TU) && defined(__AVX2__) &&                               \
    (defined(__FMA__) || defined(_MSC_VER))
                            gemm_anal_panel_avx2_fma<false, NB>(Po, no, nh, 1.0, ar_base,
                                                                level_stride, c_pack);
#elif defined(OPENLBM_AVX2_ANALYSIS_PACKED_TU) && defined(__AVX2__) &&                             \
    (defined(__FMA__) || defined(_MSC_VER))
                            if constexpr (NB >= 2) {
                                if (no >= kPackedAnalMinCount && nh <= N) {
                                    gemm_anal_packed<false, NB, 1>(Po, no, nh, 1.0, 0.0, 0.0, 0.0,
                                                                   ar_base, nullptr, nullptr,
                                                                   nullptr, level_stride, c_pack,
                                                                   nullptr, nullptr, nullptr, sc);
                                } else {
                                    gemm_anal_panel<false, NB>(Po, no, nh, 1.0, ar_base,
                                                               level_stride, c_pack);
                                }
                            } else {
                                gemm_anal_panel<false, NB>(Po, no, nh, 1.0, ar_base, level_stride,
                                                           c_pack);
                            }
#else
                            gemm_anal_panel<false, NB>(Po, no, nh, 1.0, ar_base, level_stride,
                                                       c_pack);
#endif
                            for (int io = 0; io < no; ++io) {
                                for (int b = 0; b < NB; ++b) {
                                    spec_ptrs[b][2 * io + 1] = c_pack[io * NB + b];
                                }
                            }
                        }
                    } else {
                        const int rbase = ctx.m_real_offset[static_cast<std::size_t>(m)];
                        double* vr_buf = c_pack;
                        double* vi_buf = c_pack + static_cast<std::size_t>(ne) * NB;
#if defined(OPENLBM_AVX2_ANALYSIS_PANELS_TU) && defined(__AVX2__) &&                               \
    (defined(__FMA__) || defined(_MSC_VER))
                        gemm_anal_pair_panel_avx2_fma<false, NB>(
                            Pe, ne, nh, 1.0, 1.0, sr_base, si_base, level_stride, vr_buf, vi_buf);
#elif defined(OPENLBM_AVX2_ANALYSIS_PACKED_TU) && defined(__AVX2__) &&                             \
    (defined(__FMA__) || defined(_MSC_VER))
                        if constexpr (NB >= 2) {
                            if (ne >= kPackedAnalMinCount && nh <= N) {
                                gemm_anal_packed<false, NB, 2>(Pe, ne, nh, 1.0, 1.0, 0.0, 0.0,
                                                               sr_base, si_base, nullptr, nullptr,
                                                               level_stride, vr_buf, vi_buf,
                                                               nullptr, nullptr, sc);
                            } else {
                                gemm_anal_pair_panel<false, NB>(Pe, ne, nh, 1.0, 1.0, sr_base,
                                                                si_base, level_stride, vr_buf,
                                                                vi_buf);
                            }
                        } else {
                            gemm_anal_pair_panel<false, NB>(Pe, ne, nh, 1.0, 1.0, sr_base, si_base,
                                                            level_stride, vr_buf, vi_buf);
                        }
#else
#if defined(OPENLBM_GCC_PACKED_SCALAR_ANALYSIS)
                        if (NB == 4 && ne >= 4 && nh % 4 == 0 && nh <= N) {
                            scalar_analysis_four(Pe, ne, nh, sr_base, si_base, level_stride, vr_buf,
                                                 vi_buf, sc);
                        } else
#endif
                            gemm_anal_pair_panel<false, NB>(Pe, ne, nh, 1.0, 1.0, sr_base, si_base,
                                                            level_stride, vr_buf, vi_buf);
#endif
                        for (int ie = 0; ie < ne; ++ie) {
                            const int ridx = rbase + 2 * (2 * ie);
                            for (int b = 0; b < NB; ++b) {
                                double* dst = spec_ptrs[b] + ridx;
                                dst[0] = vr_buf[ie * NB + b];
                                dst[1] = vi_buf[ie * NB + b];
                            }
                        }
                        if (no > 0) {
                            double* or_buf = c_pack;
                            double* oi_buf = c_pack + static_cast<std::size_t>(no) * NB;
#if defined(OPENLBM_AVX2_ANALYSIS_PANELS_TU) && defined(__AVX2__) &&                               \
    (defined(__FMA__) || defined(_MSC_VER))
                            gemm_anal_pair_panel_avx2_fma<false, NB>(Po, no, nh, 1.0, 1.0, ar_base,
                                                                     ai_base, level_stride, or_buf,
                                                                     oi_buf);
#elif defined(OPENLBM_AVX2_ANALYSIS_PACKED_TU) && defined(__AVX2__) &&                             \
    (defined(__FMA__) || defined(_MSC_VER))
                            if constexpr (NB >= 2) {
                                if (no >= kPackedAnalMinCount && nh <= N) {
                                    gemm_anal_packed<false, NB, 2>(Po, no, nh, 1.0, 1.0, 0.0, 0.0,
                                                                   ar_base, ai_base, nullptr,
                                                                   nullptr, level_stride, or_buf,
                                                                   oi_buf, nullptr, nullptr, sc);
                                } else {
                                    gemm_anal_pair_panel<false, NB>(Po, no, nh, 1.0, 1.0, ar_base,
                                                                    ai_base, level_stride, or_buf,
                                                                    oi_buf);
                                }
                            } else {
                                gemm_anal_pair_panel<false, NB>(Po, no, nh, 1.0, 1.0, ar_base,
                                                                ai_base, level_stride, or_buf,
                                                                oi_buf);
                            }
#else
#if defined(OPENLBM_GCC_PACKED_SCALAR_ANALYSIS)
                            if (NB == 4 && no >= 4 && nh % 4 == 0 && nh <= N) {
                                scalar_analysis_four(Po, no, nh, ar_base, ai_base, level_stride,
                                                     or_buf, oi_buf, sc);
                            } else
#endif
                                gemm_anal_pair_panel<false, NB>(Po, no, nh, 1.0, 1.0, ar_base,
                                                                ai_base, level_stride, or_buf,
                                                                oi_buf);
#endif
                            for (int io = 0; io < no; ++io) {
                                const int ridx = rbase + 2 * (2 * io + 1);
                                for (int b = 0; b < NB; ++b) {
                                    double* dst = spec_ptrs[b] + ridx;
                                    dst[0] = or_buf[io * NB + b];
                                    dst[1] = oi_buf[io * NB + b];
                                }
                            }
                        }
                    }
                });
            };

            run_tile(nb0, spec0, sA_re + moff, sA_im + moff, aA_re + moff, aA_im + moff);
            if (nb1 > 0) {
                run_tile(nb1, spec1, sB_re + moff, sB_im + moff, aB_re + moff, aB_im + moff);
            }
        }
        idx0 += static_cast<std::size_t>(nb);
    }
}

#if !defined(OPENLBM_AVX2_ANALYSIS_OPTIN_TU)
void s2g_batch_impl(const detail::SpectralKernelContext& ctx, const double* spec_in,
                    double* grid_out, int nlev, std::size_t grid_stride,
                    const detail::SpectralScratchView& sc) noexcept {
    s2g_batch_multi_impl(ctx, &spec_in, &grid_out, 1, nlev, grid_stride, sc);
}

void s2g_batch_multi_impl(const detail::SpectralKernelContext& ctx, const double* const* spec_in,
                          double* const* grid_out, int nfields, int nlev, std::size_t grid_stride,
                          const detail::SpectralScratchView& sc) noexcept {
    if (nfields <= 0 || nlev <= 0 || !spec_in || !grid_out) return;
    const std::size_t nf = static_cast<std::size_t>(nfields);
    const std::size_t nl = static_cast<std::size_t>(nlev);
    if (nf > std::numeric_limits<std::size_t>::max() / nl) return;
    const std::size_t total = nf * nl;
    if (total == 1) {
        s2g_2d_impl(ctx, spec_in[0], grid_out[0], sc);
        return;
    }
    const int nh = ctx.nh;
    const std::size_t gstride =
        (grid_stride != 0)
            ? grid_stride
            : (static_cast<std::size_t>(ctx.nlat) * static_cast<std::size_t>(ctx.nlon));
    const std::size_t nm = static_cast<std::size_t>(ctx.nmodes);
    const std::size_t level_stride =
        static_cast<std::size_t>(ctx.T + 1) * static_cast<std::size_t>(nh) + 8;

    double* sA_re = sc.sA_re;
    double* sA_im = sc.sA_im;
    double* aA_re = sc.aA_re;
    double* aA_im = sc.aA_im;
    double* sB_re = sc.sB_re;
    double* sB_im = sc.sB_im;
    double* aB_re = sc.aB_re;
    double* aB_im = sc.aB_im;
    double* c_pack = sc.c_pack;

    for (std::size_t idx0 = 0; idx0 < total;) {
        const int nb = choose_scalar_chunk(total - idx0);
        const int nb0 = split_scalar_chunk(nb);
        const int nb1 = nb - nb0;

        const double* spec0[detail::SpectralKernelContext::kVectorBatch] = {};
        const double* spec1[detail::SpectralKernelContext::kVectorBatch] = {};
        double* grid0[detail::SpectralKernelContext::kVectorBatch] = {};
        double* grid1[detail::SpectralKernelContext::kVectorBatch] = {};

        for (int b = 0; b < nb0; ++b) {
            const std::size_t idx = idx0 + static_cast<std::size_t>(b);
            const std::size_t f = idx / nl;
            const std::size_t k = idx - f * nl;
            spec0[b] = spec_in[f] + k * nm;
            grid0[b] = grid_out[f] + k * gstride;
        }
        for (int b = 0; b < nb1; ++b) {
            const std::size_t idx = idx0 + static_cast<std::size_t>(nb0 + b);
            const std::size_t f = idx / nl;
            const std::size_t k = idx - f * nl;
            spec1[b] = spec_in[f] + k * nm;
            grid1[b] = grid_out[f] + k * gstride;
        }

        // Batched Legendre synthesis: paired Re/Im register-blocked GEMM microkernel per m
        for (int m = 0; m <= ctx.T; ++m) {
            const int eo = ctx.even_offset[static_cast<std::size_t>(m)];
            const int oo = ctx.odd_offset[static_cast<std::size_t>(m)];
            const int ne = ctx.even_count[static_cast<std::size_t>(m)];
            const int no = ctx.odd_count[static_cast<std::size_t>(m)];
            const std::size_t moff = static_cast<std::size_t>(m) * static_cast<std::size_t>(nh);
            const double* Pe = ctx.P_even + static_cast<std::size_t>(eo) * nh;
            const double* Po = ctx.P_odd + static_cast<std::size_t>(oo) * nh;

            auto run_tile = [&](int tile_nb, const double* const* spec_ptrs, double* sr_base,
                                double* si_base, double* ar_base, double* ai_base) {
                dispatch_nb4(tile_nb, [&]<int NB>() {
                    if (m == 0) {
                        for (int ie = 0; ie < ne; ++ie) {
                            for (int b = 0; b < NB; ++b) {
                                c_pack[ie * NB + b] = spec_ptrs[b][2 * ie];
                            }
                        }
                        gemm_synth_panel<false, NB>(Pe, ne, nh, c_pack, sr_base, level_stride);

                        if (no > 0) {
                            for (int io = 0; io < no; ++io) {
                                for (int b = 0; b < NB; ++b) {
                                    c_pack[io * NB + b] = spec_ptrs[b][2 * io + 1];
                                }
                            }
                            gemm_synth_panel<false, NB>(Po, no, nh, c_pack, ar_base, level_stride);
                        } else {
                            for (int b = 0; b < NB; ++b) {
                                std::fill_n(ar_base + static_cast<std::size_t>(b) * level_stride,
                                            static_cast<std::size_t>(nh), 0.0);
                            }
                        }
                    } else {
                        const int rbase = ctx.m_real_offset[static_cast<std::size_t>(m)];
                        double* cr_buf = c_pack;
                        double* ci_buf = c_pack + static_cast<std::size_t>(ne) * NB;
                        for (int ie = 0; ie < ne; ++ie) {
                            const int ridx = rbase + 2 * (2 * ie);
                            for (int b = 0; b < NB; ++b) {
                                const double* src = spec_ptrs[b] + ridx;
                                cr_buf[ie * NB + b] = src[0];
                                ci_buf[ie * NB + b] = src[1];
                            }
                        }
                        gemm_synth_pair_panel<false, NB>(Pe, ne, nh, cr_buf, ci_buf, sr_base,
                                                         si_base, level_stride);

                        if (no > 0) {
                            double* or_buf = c_pack;
                            double* oi_buf = c_pack + static_cast<std::size_t>(no) * NB;
                            for (int io = 0; io < no; ++io) {
                                const int ridx = rbase + 2 * (2 * io + 1);
                                for (int b = 0; b < NB; ++b) {
                                    const double* src = spec_ptrs[b] + ridx;
                                    or_buf[io * NB + b] = src[0];
                                    oi_buf[io * NB + b] = src[1];
                                }
                            }
                            gemm_synth_pair_panel<false, NB>(Po, no, nh, or_buf, oi_buf, ar_base,
                                                             ai_base, level_stride);
                        } else {
                            for (int b = 0; b < NB; ++b) {
                                const std::size_t boff = static_cast<std::size_t>(b) * level_stride;
                                std::fill_n(ar_base + boff, static_cast<std::size_t>(nh), 0.0);
                                std::fill_n(ai_base + boff, static_cast<std::size_t>(nh), 0.0);
                            }
                        }
                    }
                });
            };

            run_tile(nb0, spec0, sA_re + moff, sA_im + moff, aA_re + moff, aA_im + moff);
            if (nb1 > 0) {
                run_tile(nb1, spec1, sB_re + moff, sB_im + moff, aB_re + moff, aB_im + moff);
            }
        }

        // Batched Stockham inverse FFTs from cache-compact level-major padded panel buffers
        for (int b = 0; b < nb0; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * level_stride;
            fft_inverse_grid<false>(ctx, nullptr, sA_re + boff, sA_im + boff, aA_re + boff,
                                    aA_im + boff, sc, grid0[b]);
        }
        for (int b = 0; b < nb1; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * level_stride;
            fft_inverse_grid<false>(ctx, nullptr, sB_re + boff, sB_im + boff, aB_re + boff,
                                    aB_im + boff, sc, grid1[b]);
        }
        idx0 += static_cast<std::size_t>(nb);
    }
}

void grad_2d_impl(const detail::SpectralKernelContext& ctx, const double* OPENLBM_RESTRICT f_spec,
                  double* OPENLBM_RESTRICT df_dx, double* OPENLBM_RESTRICT df_dy,
                  const detail::SpectralScratchView& sc) noexcept {
    const int nh = ctx.nh;

    double* OPENLBM_RESTRICT sx_re = sc.sA_re;
    double* OPENLBM_RESTRICT sx_im = sc.sA_im;
    double* OPENLBM_RESTRICT ax_re = sc.aA_re;
    double* OPENLBM_RESTRICT ax_im = sc.aA_im;
    double* OPENLBM_RESTRICT sy_re = sc.sB_re;
    double* OPENLBM_RESTRICT sy_im = sc.sB_im;
    double* OPENLBM_RESTRICT ay_re = sc.aB_re;
    double* OPENLBM_RESTRICT ay_im = sc.aB_im;

    for (int m = 0; m <= ctx.T; ++m) {
        const int eo = ctx.even_offset[static_cast<std::size_t>(m)];
        const int oo = ctx.odd_offset[static_cast<std::size_t>(m)];
        const int ne = ctx.even_count[static_cast<std::size_t>(m)];
        const int no = ctx.odd_count[static_cast<std::size_t>(m)];
        const std::size_t moff = static_cast<std::size_t>(m) * nh;

        double* OPENLBM_RESTRICT syr = sy_re + moff;
        double* OPENLBM_RESTRICT ayr = ay_re + moff;
        std::fill_n(syr, static_cast<std::size_t>(nh), 0.0);
        std::fill_n(ayr, static_cast<std::size_t>(nh), 0.0);

        if (m == 0) {
            std::fill_n(sx_re + moff, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(ax_re + moff, static_cast<std::size_t>(nh), 0.0);
            accumulate_grad_zonal_parity(ctx.H_even, eo, ne, nh, 0, f_spec, ayr);
            accumulate_grad_zonal_parity(ctx.H_odd, oo, no, nh, 1, f_spec, syr);
        } else {
            double* OPENLBM_RESTRICT sxr = sx_re + moff;
            double* OPENLBM_RESTRICT sxi = sx_im + moff;
            double* OPENLBM_RESTRICT axr = ax_re + moff;
            double* OPENLBM_RESTRICT axi = ax_im + moff;
            double* OPENLBM_RESTRICT syi = sy_im + moff;
            double* OPENLBM_RESTRICT ayi = ay_im + moff;
            std::fill_n(sxr, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(sxi, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(axr, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(axi, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(syi, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(ayi, static_cast<std::size_t>(nh), 0.0);

            const int rbase = ctx.m_real_offset[static_cast<std::size_t>(m)];
            const double md = static_cast<double>(m);
            accumulate_grad_nonzonal_parity(ctx.P_even, ctx.H_even, eo, ne, nh, rbase, 0, md,
                                            f_spec, sxr, sxi, ayr, ayi);
            accumulate_grad_nonzonal_parity(ctx.P_odd, ctx.H_odd, oo, no, nh, rbase, 1, md, f_spec,
                                            axr, axi, syr, syi);
        }
    }

    if (df_dx) {
        fft_inverse_grid<true>(ctx, ctx.inv_a_cos_nh, sx_re, sx_im, ax_re, ax_im, sc, df_dx);
    }

    if (df_dy) {
        fft_inverse_grid<true>(ctx, ctx.inv_a_cos_nh, sy_re, sy_im, ay_re, ay_im, sc, df_dy);
    }
}

void vordiv_to_uv_2d_impl(const detail::SpectralKernelContext& ctx,
                          const double* OPENLBM_RESTRICT vor_spec,
                          const double* OPENLBM_RESTRICT div_spec, double* OPENLBM_RESTRICT u_grid,
                          double* OPENLBM_RESTRICT v_grid,
                          const detail::SpectralScratchView& sc) noexcept {
    const int nh = ctx.nh;

    double* OPENLBM_RESTRICT su_re = sc.sA_re;
    double* OPENLBM_RESTRICT su_im = sc.sA_im;
    double* OPENLBM_RESTRICT au_re = sc.aA_re;
    double* OPENLBM_RESTRICT au_im = sc.aA_im;
    double* OPENLBM_RESTRICT sv_re = sc.sB_re;
    double* OPENLBM_RESTRICT sv_im = sc.sB_im;
    double* OPENLBM_RESTRICT av_re = sc.aB_re;
    double* OPENLBM_RESTRICT av_im = sc.aB_im;

    for (int m = 0; m <= ctx.T; ++m) {
        const int eo = ctx.even_offset[static_cast<std::size_t>(m)];
        const int oo = ctx.odd_offset[static_cast<std::size_t>(m)];
        const int ne = ctx.even_count[static_cast<std::size_t>(m)];
        const int no = ctx.odd_count[static_cast<std::size_t>(m)];
        const std::size_t moff = static_cast<std::size_t>(m) * nh;

        double* OPENLBM_RESTRICT sur = su_re + moff;
        double* OPENLBM_RESTRICT aur = au_re + moff;
        double* OPENLBM_RESTRICT svr = sv_re + moff;
        double* OPENLBM_RESTRICT avr = av_re + moff;
        std::fill_n(sur, static_cast<std::size_t>(nh), 0.0);
        std::fill_n(aur, static_cast<std::size_t>(nh), 0.0);
        std::fill_n(svr, static_cast<std::size_t>(nh), 0.0);
        std::fill_n(avr, static_cast<std::size_t>(nh), 0.0);

        if (m == 0) {
            accumulate_vordiv_to_uv_zonal_parity(ctx.H_even, eo, ne, nh, 0, ctx.inv_lap, vor_spec,
                                                 div_spec, aur, avr);
            accumulate_vordiv_to_uv_zonal_parity(ctx.H_odd, oo, no, nh, 1, ctx.inv_lap, vor_spec,
                                                 div_spec, sur, svr);
        } else {
            double* OPENLBM_RESTRICT sui = su_im + moff;
            double* OPENLBM_RESTRICT aui = au_im + moff;
            double* OPENLBM_RESTRICT svi = sv_im + moff;
            double* OPENLBM_RESTRICT avi = av_im + moff;
            std::fill_n(sui, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(aui, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(svi, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(avi, static_cast<std::size_t>(nh), 0.0);

            const int rbase = ctx.m_real_offset[static_cast<std::size_t>(m)];
            const double md = static_cast<double>(m);

            accumulate_vordiv_to_uv_nonzonal_parity(ctx.P_even, ctx.H_even, eo, ne, nh, m, rbase, 0,
                                                    md, ctx.inv_lap, vor_spec, div_spec, sur, sui,
                                                    aur, aui, svr, svi, avr, avi);
            accumulate_vordiv_to_uv_nonzonal_parity(ctx.P_odd, ctx.H_odd, oo, no, nh, m, rbase, 1,
                                                    md, ctx.inv_lap, vor_spec, div_spec, aur, aui,
                                                    sur, sui, avr, avi, svr, svi);
        }
    }

    // Batched inverse FFT for u and v
    fft_inverse_grid<true>(ctx, ctx.inv_a_cos_nh, su_re, su_im, au_re, au_im, sc, u_grid);
    fft_inverse_grid<true>(ctx, ctx.inv_a_cos_nh, sv_re, sv_im, av_re, av_im, sc, v_grid);
}

void vordiv_to_uv_batch_impl(const detail::SpectralKernelContext& ctx, const double* vor_spec,
                             const double* div_spec, double* u_grid, double* v_grid, int nlev,
                             std::size_t grid_stride,
                             const detail::SpectralScratchView& sc) noexcept {
    if (nlev <= 0) return;
    if (nlev == 1) {
        vordiv_to_uv_2d_impl(ctx, vor_spec, div_spec, u_grid, v_grid, sc);
        return;
    }
    const int nh = ctx.nh;
    const std::size_t gstride =
        (grid_stride != 0)
            ? grid_stride
            : (static_cast<std::size_t>(ctx.nlat) * static_cast<std::size_t>(ctx.nlon));
    const std::size_t nm = static_cast<std::size_t>(ctx.nmodes);
    const std::size_t level_stride =
        static_cast<std::size_t>(ctx.T + 1) * static_cast<std::size_t>(nh) + 8;

    double* su_re = sc.sA_re;
    double* su_im = sc.sA_im;
    double* au_re = sc.aA_re;
    double* au_im = sc.aA_im;
    double* sv_re = sc.sB_re;
    double* sv_im = sc.sB_im;
    double* av_re = sc.aB_re;
    double* av_im = sc.aB_im;
    double* c_pack = sc.c_pack;

    for (int k0 = 0; k0 < nlev;) {
        const int nb = choose_vector_chunk(nlev - k0);
        const double* vor_base = vor_spec + static_cast<std::size_t>(k0) * nm;
        const double* div_base = div_spec + static_cast<std::size_t>(k0) * nm;

        dispatch_nb4(nb, [&]<int NB>() {
            for (int m = 0; m <= ctx.T; ++m) {
                const int eo = ctx.even_offset[static_cast<std::size_t>(m)];
                const int oo = ctx.odd_offset[static_cast<std::size_t>(m)];
                const int ne = ctx.even_count[static_cast<std::size_t>(m)];
                const int no = ctx.odd_count[static_cast<std::size_t>(m)];
                const std::size_t moff = static_cast<std::size_t>(m) * static_cast<std::size_t>(nh);

                double* sur = su_re + moff;
                double* aur = au_re + moff;
                double* svr = sv_re + moff;
                double* avr = av_re + moff;
                const double* Pe = ctx.P_even + static_cast<std::size_t>(eo) * nh;
                const double* He = ctx.H_even + static_cast<std::size_t>(eo) * nh;
                const double* Po = ctx.P_odd + static_cast<std::size_t>(oo) * nh;
                const double* Ho = ctx.H_odd + static_cast<std::size_t>(oo) * nh;

                if (m == 0) {
                    double* c_npsi = c_pack;
                    double* c_chi = c_pack + static_cast<std::size_t>(ne) * NB;
                    for (int ie = 0; ie < ne; ++ie) {
                        const int n = 2 * ie;
                        const double ilap = ctx.inv_lap[static_cast<std::size_t>(n)];
                        for (int b = 0; b < NB; ++b) {
                            const std::size_t idx = static_cast<std::size_t>(b) * nm + n;
                            c_npsi[ie * NB + b] = -(ilap * vor_base[idx]);
                            c_chi[ie * NB + b] = ilap * div_base[idx];
                        }
                    }
                    gemm_synth_pair_panel<false, NB>(He, ne, nh, c_npsi, c_chi, aur, avr,
                                                     level_stride);

                    if (no > 0) {
                        double* o_npsi = c_pack;
                        double* o_chi = c_pack + static_cast<std::size_t>(no) * NB;
                        for (int io = 0; io < no; ++io) {
                            const int n = 2 * io + 1;
                            const double ilap = ctx.inv_lap[static_cast<std::size_t>(n)];
                            for (int b = 0; b < NB; ++b) {
                                const std::size_t idx = static_cast<std::size_t>(b) * nm + n;
                                o_npsi[io * NB + b] = -(ilap * vor_base[idx]);
                                o_chi[io * NB + b] = ilap * div_base[idx];
                            }
                        }
                        gemm_synth_pair_panel<false, NB>(Ho, no, nh, o_npsi, o_chi, sur, svr,
                                                         level_stride);
                    } else {
                        for (int b = 0; b < NB; ++b) {
                            const std::size_t boff = static_cast<std::size_t>(b) * level_stride;
                            std::fill_n(sur + boff, static_cast<std::size_t>(nh), 0.0);
                            std::fill_n(svr + boff, static_cast<std::size_t>(nh), 0.0);
                        }
                    }
                } else {
                    double* sui = su_im + moff;
                    double* aui = au_im + moff;
                    double* svi = sv_im + moff;
                    double* avi = av_im + moff;
                    const int rbase = ctx.m_real_offset[static_cast<std::size_t>(m)];
                    const double md = static_cast<double>(m);

                    // Even modes: P -> (sur, sui, svr, svi), H -> (aur, aui, avr, avi)
                    accumulate_vordiv_to_uv_batch_nonzonal_parity<false, NB>(
                        Pe, He, ne, nh, level_stride, nm, m, rbase, 0, md, ctx.inv_lap, vor_base,
                        div_base, sur, sui, svr, svi, aur, aui, avr, avi, c_pack);

                    // Odd modes: P -> accumulate into (aur, aui, avr, avi), H -> accumulate into
                    // (sur, sui, svr, svi)
                    accumulate_vordiv_to_uv_batch_nonzonal_parity<true, NB>(
                        Po, Ho, no, nh, level_stride, nm, m, rbase, 1, md, ctx.inv_lap, vor_base,
                        div_base, aur, aui, avr, avi, sur, sui, svr, svi, c_pack);
                }
            }
        });

        // Batched Stockham inverse FFTs for u and v across all levels in the active panel
        for (int b = 0; b < nb; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * level_stride;
            double* uk = u_grid + static_cast<std::size_t>(k0 + b) * gstride;
            double* vk = v_grid + static_cast<std::size_t>(k0 + b) * gstride;
            fft_inverse_grid<true>(ctx, ctx.inv_a_cos_nh, su_re + boff, su_im + boff, au_re + boff,
                                   au_im + boff, sc, uk);
            fft_inverse_grid<true>(ctx, ctx.inv_a_cos_nh, sv_re + boff, sv_im + boff, av_re + boff,
                                   av_im + boff, sc, vk);
        }
        k0 += nb;
    }
}

void curl_div_2d_impl(const detail::SpectralKernelContext& ctx,
                      const double* OPENLBM_RESTRICT A_grid, const double* OPENLBM_RESTRICT B_grid,
                      double* OPENLBM_RESTRICT curl_spec, double* OPENLBM_RESTRICT div_spec,
                      const detail::SpectralScratchView& sc) noexcept {
    const int N = ctx.nlon;
    const int nh = ctx.nh;
    const double inv_n = 1.0 / static_cast<double>(N);

    double* OPENLBM_RESTRICT sA_re = sc.sA_re;
    double* OPENLBM_RESTRICT sA_im = sc.sA_im;
    double* OPENLBM_RESTRICT aA_re = sc.aA_re;
    double* OPENLBM_RESTRICT aA_im = sc.aA_im;
    double* OPENLBM_RESTRICT sB_re = sc.sB_re;
    double* OPENLBM_RESTRICT sB_im = sc.sB_im;
    double* OPENLBM_RESTRICT aB_re = sc.aB_re;
    double* OPENLBM_RESTRICT aB_im = sc.aB_im;

    // Batched forward FFT for A and B
    fft_forward_grid(ctx, A_grid, ctx.w_vec_nh, inv_n, sc, sA_re, sA_im, aA_re, aA_im);
    fft_forward_grid(ctx, B_grid, ctx.w_vec_nh, inv_n, sc, sB_re, sB_im, aB_re, aB_im);

    auto run_quadrature = [&]<bool DoCurl, bool DoDiv>() {
        for (int m = 0; m <= ctx.T; ++m) {
            const int eo = ctx.even_offset[static_cast<std::size_t>(m)];
            const int oo = ctx.odd_offset[static_cast<std::size_t>(m)];
            const int ne = ctx.even_count[static_cast<std::size_t>(m)];
            const int no = ctx.odd_count[static_cast<std::size_t>(m)];
            const std::size_t moff = static_cast<std::size_t>(m) * nh;

            const double* OPENLBM_RESTRICT sAr = sA_re + moff;
            const double* OPENLBM_RESTRICT aAr = aA_re + moff;
            const double* OPENLBM_RESTRICT sBr = sB_re + moff;
            const double* OPENLBM_RESTRICT aBr = aB_re + moff;

            if (m == 0) {
                accumulate_curl_div_zonal_parity<DoCurl, DoDiv>(ctx.H_even, eo, ne, nh, 0, aAr, aBr,
                                                                curl_spec, div_spec);
                accumulate_curl_div_zonal_parity<DoCurl, DoDiv>(ctx.H_odd, oo, no, nh, 1, sAr, sBr,
                                                                curl_spec, div_spec);
            } else {
                const double* OPENLBM_RESTRICT sAi = sA_im + moff;
                const double* OPENLBM_RESTRICT aAi = aA_im + moff;
                const double* OPENLBM_RESTRICT sBi = sB_im + moff;
                const double* OPENLBM_RESTRICT aBi = aB_im + moff;
                const int rbase = ctx.m_real_offset[static_cast<std::size_t>(m)];
                const double md = static_cast<double>(m);

                accumulate_curl_div_nonzonal_parity<DoCurl, DoDiv>(
                    ctx.P_even, ctx.H_even, eo, ne, nh, rbase, 0, md, sAr, sAi, aAr, aAi, sBr, sBi,
                    aBr, aBi, curl_spec, div_spec);
                accumulate_curl_div_nonzonal_parity<DoCurl, DoDiv>(
                    ctx.P_odd, ctx.H_odd, oo, no, nh, rbase, 1, md, aAr, aAi, sAr, sAi, aBr, aBi,
                    sBr, sBi, curl_spec, div_spec);
            }
        }
    };

    if (curl_spec && div_spec) {
        run_quadrature.template operator()<true, true>();
    } else if (div_spec) {
        run_quadrature.template operator()<false, true>();
    } else {
        run_quadrature.template operator()<true, false>();
    }
}
#endif // !defined(OPENLBM_AVX2_ANALYSIS_OPTIN_TU)

#if defined(OPENLBM_AVX2_ANALYSIS_PANELS_TU)
void curl_div_batch_panels_impl(const detail::SpectralKernelContext& ctx, const double* A_grid,
                                const double* B_grid, double* curl_spec, double* div_spec, int nlev,
                                std::size_t grid_stride,
                                const detail::SpectralScratchView& sc) noexcept {
#elif defined(OPENLBM_AVX2_ANALYSIS_PACKED_TU)
void curl_div_batch_packed_impl(const detail::SpectralKernelContext& ctx, const double* A_grid,
                                const double* B_grid, double* curl_spec, double* div_spec, int nlev,
                                std::size_t grid_stride,
                                const detail::SpectralScratchView& sc) noexcept {
#else
void curl_div_batch_impl(const detail::SpectralKernelContext& ctx, const double* A_grid,
                         const double* B_grid, double* curl_spec, double* div_spec, int nlev,
                         std::size_t grid_stride, const detail::SpectralScratchView& sc) noexcept {
#endif
    if (nlev <= 0 || (!curl_spec && !div_spec)) return;
    const int N = ctx.nlon;
    const int nh = ctx.nh;
    const double inv_n = 1.0 / static_cast<double>(N);
    const std::size_t gstride =
        (grid_stride != 0) ? grid_stride
                           : (static_cast<std::size_t>(ctx.nlat) * static_cast<std::size_t>(N));
    const std::size_t nm = static_cast<std::size_t>(ctx.nmodes);
    const std::size_t level_stride =
        static_cast<std::size_t>(ctx.T + 1) * static_cast<std::size_t>(nh) + 8;

    double* sA_re = sc.sA_re;
    double* sA_im = sc.sA_im;
    double* aA_re = sc.aA_re;
    double* aA_im = sc.aA_im;
    double* sB_re = sc.sB_re;
    double* sB_im = sc.sB_im;
    double* aB_re = sc.aB_re;
    double* aB_im = sc.aB_im;
    double* c_pack = sc.c_pack;

    for (int k0 = 0; k0 < nlev;) {
        const int nb = choose_vector_chunk(nlev - k0);

        // Batched Stockham forward FFTs for A and B into cache-compact level-major padded buffers
        for (int b = 0; b < nb; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * level_stride;
            const double* Ak = A_grid + static_cast<std::size_t>(k0 + b) * gstride;
            const double* Bk = B_grid + static_cast<std::size_t>(k0 + b) * gstride;
            fft_forward_grid(ctx, Ak, ctx.w_vec_nh, inv_n, sc, sA_re + boff, sA_im + boff,
                             aA_re + boff, aA_im + boff);
            fft_forward_grid(ctx, Bk, ctx.w_vec_nh, inv_n, sc, sB_re + boff, sB_im + boff,
                             aB_re + boff, aB_im + boff);
        }

        double* curl_base = curl_spec ? (curl_spec + static_cast<std::size_t>(k0) * nm) : nullptr;
        double* div_base = div_spec ? (div_spec + static_cast<std::size_t>(k0) * nm) : nullptr;

        auto run_quadrature = [&]<bool DoCurl, bool DoDiv>() {
            dispatch_nb4(nb, [&]<int NB>() {
                for (int m = 0; m <= ctx.T; ++m) {
                    const int eo = ctx.even_offset[static_cast<std::size_t>(m)];
                    const int oo = ctx.odd_offset[static_cast<std::size_t>(m)];
                    const int ne = ctx.even_count[static_cast<std::size_t>(m)];
                    const int no = ctx.odd_count[static_cast<std::size_t>(m)];
                    const std::size_t moff =
                        static_cast<std::size_t>(m) * static_cast<std::size_t>(nh);

                    const double* sAr = sA_re + moff;
                    const double* aAr = aA_re + moff;
                    const double* sBr = sB_re + moff;
                    const double* aBr = aB_re + moff;

                    if (m == 0) {
#if defined(OPENLBM_AVX2_ANALYSIS_PACKED_TU) && defined(__AVX2__) &&                               \
    (defined(__FMA__) || defined(_MSC_VER))
                        accumulate_curl_div_batch_zonal_packed<DoCurl, DoDiv, NB>(
                            ctx.H_even, eo, ne, nh, level_stride, nm, 0, aAr, aBr, curl_base,
                            div_base, c_pack, sc, N);
                        accumulate_curl_div_batch_zonal_packed<DoCurl, DoDiv, NB>(
                            ctx.H_odd, oo, no, nh, level_stride, nm, 1, sAr, sBr, curl_base,
                            div_base, c_pack, sc, N);
#else
                        accumulate_curl_div_batch_zonal_parity<DoCurl, DoDiv, NB>(
                            ctx.H_even, eo, ne, nh, level_stride, nm, 0, aAr, aBr, curl_base,
                            div_base, c_pack);
                        accumulate_curl_div_batch_zonal_parity<DoCurl, DoDiv, NB>(
                            ctx.H_odd, oo, no, nh, level_stride, nm, 1, sAr, sBr, curl_base,
                            div_base, c_pack);
#endif
                    } else {
                        const double* sAi = sA_im + moff;
                        const double* aAi = aA_im + moff;
                        const double* sBi = sB_im + moff;
                        const double* aBi = aB_im + moff;
                        const int rbase = ctx.m_real_offset[static_cast<std::size_t>(m)];
                        const double md = static_cast<double>(m);

#if defined(OPENLBM_AVX2_ANALYSIS_PACKED_TU) && defined(__AVX2__) &&                               \
    (defined(__FMA__) || defined(_MSC_VER))
                        if constexpr (NB >= 2) {
                            accumulate_curl_div_batch_packed<DoCurl, DoDiv, NB>(
                                ctx.P_even, ctx.H_even, eo, ne, nh, level_stride, nm, rbase, 0, md,
                                sAr, sAi, aAr, aAi, sBr, sBi, aBr, aBi, curl_base, div_base, c_pack,
                                sc, N);
                            accumulate_curl_div_batch_packed<DoCurl, DoDiv, NB>(
                                ctx.P_odd, ctx.H_odd, oo, no, nh, level_stride, nm, rbase, 1, md,
                                aAr, aAi, sAr, sAi, aBr, aBi, sBr, sBi, curl_base, div_base, c_pack,
                                sc, N);
                        } else {
                            accumulate_curl_div_batch_nonzonal_parity<DoCurl, DoDiv, NB>(
                                ctx.P_even, ctx.H_even, eo, ne, nh, level_stride, nm, rbase, 0, md,
                                sAr, sAi, aAr, aAi, sBr, sBi, aBr, aBi, curl_base, div_base,
                                c_pack);
                            accumulate_curl_div_batch_nonzonal_parity<DoCurl, DoDiv, NB>(
                                ctx.P_odd, ctx.H_odd, oo, no, nh, level_stride, nm, rbase, 1, md,
                                aAr, aAi, sAr, sAi, aBr, aBi, sBr, sBi, curl_base, div_base,
                                c_pack);
                        }
#elif defined(__AVX2__) && defined(__FMA__) && !defined(_MSC_VER) &&                               \
    (defined(__GNUC__) || defined(__clang__)) && !defined(OPENLBM_AVX2_ANALYSIS_PACKED_TU)
                        if constexpr (NB == 4) {
                            accumulate_curl_div_batch_level4<DoCurl, DoDiv>(
                                ctx.P_even, ctx.H_even, eo, ne, nh, level_stride, nm, rbase, 0, md,
                                sAr, sAi, aAr, aAi, sBr, sBi, aBr, aBi, curl_base, div_base, c_pack,
                                sc, N);
                            accumulate_curl_div_batch_level4<DoCurl, DoDiv>(
                                ctx.P_odd, ctx.H_odd, oo, no, nh, level_stride, nm, rbase, 1, md,
                                aAr, aAi, sAr, sAi, aBr, aBi, sBr, sBi, curl_base, div_base, c_pack,
                                sc, N);
                        } else {
                            accumulate_curl_div_batch_nonzonal_parity<DoCurl, DoDiv, NB>(
                                ctx.P_even, ctx.H_even, eo, ne, nh, level_stride, nm, rbase, 0, md,
                                sAr, sAi, aAr, aAi, sBr, sBi, aBr, aBi, curl_base, div_base,
                                c_pack);
                            accumulate_curl_div_batch_nonzonal_parity<DoCurl, DoDiv, NB>(
                                ctx.P_odd, ctx.H_odd, oo, no, nh, level_stride, nm, rbase, 1, md,
                                aAr, aAi, sAr, sAi, aBr, aBi, sBr, sBi, curl_base, div_base,
                                c_pack);
                        }
#else
                        accumulate_curl_div_batch_nonzonal_parity<DoCurl, DoDiv, NB>(
                            ctx.P_even, ctx.H_even, eo, ne, nh, level_stride, nm, rbase, 0, md, sAr,
                            sAi, aAr, aAi, sBr, sBi, aBr, aBi, curl_base, div_base, c_pack);
                        accumulate_curl_div_batch_nonzonal_parity<DoCurl, DoDiv, NB>(
                            ctx.P_odd, ctx.H_odd, oo, no, nh, level_stride, nm, rbase, 1, md, aAr,
                            aAi, sAr, sAi, aBr, aBi, sBr, sBi, curl_base, div_base, c_pack);
#endif
                    }
                }
            });
        };

        if (curl_spec && div_spec) {
            run_quadrature.template operator()<true, true>();
        } else if (div_spec) {
            run_quadrature.template operator()<false, true>();
        } else {
            run_quadrature.template operator()<true, false>();
        }
        k0 += nb;
    }
}

#if !defined(OPENLBM_AVX2_ANALYSIS_OPTIN_TU)
void zonal_projection_matrix_impl(const detail::SpectralKernelContext& ctx, int m,
                                  const double* g_lat, double* M_out,
                                  const detail::SpectralScratchView& sc) noexcept {
    const int Nm = ctx.T - m + 1;
    const int nh = ctx.nh;
    const int ne = ctx.even_count[static_cast<std::size_t>(m)];
    const int no = ctx.odd_count[static_cast<std::size_t>(m)];
    const double* Pe =
        ctx.P_even + static_cast<std::size_t>(ctx.even_offset[static_cast<std::size_t>(m)]) * nh;
    const double* Po =
        ctx.P_odd + static_cast<std::size_t>(ctx.odd_offset[static_cast<std::size_t>(m)]) * nh;

    double* OPENLBM_RESTRICT g_sym = sc.g_sym;
    double* OPENLBM_RESTRICT g_asym = sc.g_asym;
    for (int jh = 0; jh < nh; ++jh) {
        const int jn = ctx.nlat - 1 - jh;
        const int js = jh;
        const double wh = ctx.w_half_nh[static_cast<std::size_t>(jh)];
        g_sym[static_cast<std::size_t>(jh)] = wh * (g_lat[jn] + g_lat[js]);
        g_asym[static_cast<std::size_t>(jh)] = wh * (g_lat[jn] - g_lat[js]);
    }

    // Even-even block (i = 2*ie, j = 2*je)
    const std::size_t Nm_sz = static_cast<std::size_t>(Nm);
    fill_zonal_projection_symmetric_block(Pe, ne, nh, 0, Nm_sz, g_sym, M_out);

    // Odd-odd block (i = 2*io + 1, j = 2*jo + 1)
    fill_zonal_projection_symmetric_block(Po, no, nh, 1, Nm_sz, g_sym, M_out);

    // Even-odd & odd-even blocks
    for (int ie = 0; ie < ne; ++ie) {
        const double* Pi = Pe + static_cast<std::size_t>(ie) * nh;
        for (int jo = 0; jo < no; ++jo) {
            const double* Pj = Po + static_cast<std::size_t>(jo) * nh;
            double s = 0.0;
            for (int jh = 0; jh < nh; ++jh) {
                s += g_asym[static_cast<std::size_t>(jh)] * Pi[jh] * Pj[jh];
            }
            const std::size_t ri = 2 * static_cast<std::size_t>(ie);
            const std::size_t rj = 2 * static_cast<std::size_t>(jo) + 1;
            M_out[ri * Nm_sz + rj] = s;
            M_out[rj * Nm_sz + ri] = s;
        }
    }
}
#endif // !defined(OPENLBM_AVX2_ANALYSIS_OPTIN_TU)

} // namespace openlbm::kernels::OPENLBM_KERNEL_NAMESPACE
