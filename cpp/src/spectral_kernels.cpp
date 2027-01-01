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

// Reduce four independent columns together. As in hsum256_pd, each
// result is exactly (lane0 + lane2) + (lane1 + lane3).
inline __m256d sum_columns(__m256d a, __m256d b, __m256d c, __m256d d) noexcept {
    const auto pair = [](__m256d x, __m256d y) noexcept {
        return _mm256_add_pd(_mm256_permute2f128_pd(x, y, 0x20),
                             _mm256_permute2f128_pd(x, y, 0x31));
    };
    const auto ac = pair(a, c), bd = pair(b, d);
    return _mm256_add_pd(_mm256_unpacklo_pd(ac, bd), _mm256_unpackhi_pd(ac, bd));
}

template <bool Accumulate, int NB>
inline void gemm_anal_pair_panel_avx2_fma(const double* OPENLBM_RESTRICT table, int count, int nh,
                                          double alphaR, double alphaI, const double* inR,
                                          const double* inI, std::size_t stride,
                                          double* OPENLBM_RESTRICT outR,
                                          double* OPENLBM_RESTRICT outI) noexcept {
    static_assert(NB >= 1 && NB <= 4);
    // With two or three levels, the table weights can feed two mode rows
    // without spilling their real and imaginary accumulators.
    constexpr int rows = NB == 4 ? 1 : 2;
    const auto tile = [&]<int Rows, bool Full>(int i) noexcept {
        __m256d re[Rows][NB] = {}, im[Rows][NB] = {};
        int j = 0;
        for (; j + 4 <= nh; j += 4) {
            __m256d w[Rows];
            for (int q = 0; q < Rows; ++q)
                w[q] = _mm256_loadu_pd(table + static_cast<std::size_t>(i + q) * nh + j);
            for (int b = 0; b < NB; ++b) {
                const auto r = _mm256_loadu_pd(inR + b * stride + j);
                for (int q = 0; q < Rows; ++q)
                    re[q][b] = _mm256_fmadd_pd(w[q], r, re[q][b]);
            }
            for (int b = 0; b < NB; ++b) {
                const auto z = _mm256_loadu_pd(inI + b * stride + j);
                for (int q = 0; q < Rows; ++q)
                    im[q][b] = _mm256_fmadd_pd(w[q], z, im[q][b]);
            }
        }
        for (int q = 0; q < Rows; ++q) {
            const auto off = static_cast<std::size_t>(i + q) * NB;
            if constexpr (!Full) {
                // Any trailing latitudes still contribute one at a time
                // after the horizontal reduction, in increasing order.
                const auto* p = table + static_cast<std::size_t>(i + q) * nh;
                for (int b = 0; b < NB; ++b) {
                    double r = hsum256_pd(re[q][b]), z = hsum256_pd(im[q][b]);
                    for (int k = j; k < nh; ++k) {
                        r += p[k] * inR[b * stride + k];
                        z += p[k] * inI[b * stride + k];
                    }
                    if constexpr (Accumulate) {
                        outR[off + b] += alphaR * r;
                        outI[off + b] += alphaI * z;
                    } else {
                        outR[off + b] = alphaR * r;
                        outI[off + b] = alphaI * z;
                    }
                }
            } else if constexpr (NB == 2) {
                auto v = sum_columns(re[q][0], re[q][1], im[q][0], im[q][1]);
                const auto a = _mm256_setr_pd(alphaR, alphaR, alphaI, alphaI);
                double* r = outR + off;
                double* z = outI + off;
                if constexpr (Accumulate)
                    v = _mm256_fmadd_pd(a, v, _mm256_loadu2_m128d(z, r));
                else
                    v = _mm256_mul_pd(a, v);
                _mm256_storeu2_m128d(z, r, v);
            } else if constexpr (NB >= 3) {
                const auto store = [&](const __m256d* x, double alpha, double* dst) noexcept {
                    // A row of three levels has no padding. Keep the last lane local
                    // and use only a two-wide store and a scalar store.
                    const auto x3 = NB == 4 ? x[3] : _mm256_setzero_pd();
                    auto v = sum_columns(x[0], x[1], x[2], x3);
                    const auto a = _mm256_set1_pd(alpha);
                    if constexpr (NB == 4) {
                        if constexpr (Accumulate)
                            v = _mm256_fmadd_pd(a, v, _mm256_loadu_pd(dst));
                        else
                            v = _mm256_mul_pd(a, v);
                        _mm256_storeu_pd(dst, v);
                    } else {
                        if constexpr (Accumulate) {
                            const auto old = _mm256_insertf128_pd(
                                _mm256_castpd128_pd256(_mm_loadu_pd(dst)), _mm_load_sd(dst + 2), 1);
                            v = _mm256_fmadd_pd(a, v, old);
                        } else
                            v = _mm256_mul_pd(a, v);
                        _mm_storeu_pd(dst, _mm256_castpd256_pd128(v));
                        _mm_store_sd(dst + 2, _mm256_extractf128_pd(v, 1));
                    }
                };
                store(re[q], alphaR, outR + off);
                store(im[q], alphaI, outI + off);
            }
        }
    };
    int i = 0;
    if (nh % 4 != 0 || NB == 1) {
        for (; i < count; ++i)
            tile.template operator()<1, false>(i);
        return;
    }
    if constexpr (NB > 1) {
        if constexpr (rows > 1)
            for (; i + rows <= count; i += rows)
                tile.template operator()<rows, true>(i);
        for (; i < count; ++i)
            tile.template operator()<1, true>(i);
    }
}

template <bool Accumulate, int NB>
inline void gemm_anal_quad_panel_avx2_fma(const double* OPENLBM_RESTRICT table, int count, int nh,
                                          double alphaAR, double alphaAI, double alphaBR,
                                          double alphaBI, const double* inAR, const double* inAI,
                                          const double* inBR, const double* inBI,
                                          std::size_t stride, double* OPENLBM_RESTRICT outAR,
                                          double* OPENLBM_RESTRICT outAI,
                                          double* OPENLBM_RESTRICT outBR,
                                          double* OPENLBM_RESTRICT outBI) noexcept {
    gemm_anal_pair_panel_avx2_fma<Accumulate, NB>(table, count, nh, alphaAR, alphaAI, inAR, inAI,
                                                  stride, outAR, outAI);
    gemm_anal_pair_panel_avx2_fma<Accumulate, NB>(table, count, nh, alphaBR, alphaBI, inBR, inBI,
                                                  stride, outBR, outBI);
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
inline void store_level4(double* dst, std::size_t nm, __m256d re, __m256d im) noexcept {
    const auto lo = _mm256_unpacklo_pd(re, im), hi = _mm256_unpackhi_pd(re, im);
    _mm_storeu_pd(dst, _mm256_castpd256_pd128(lo));
    _mm_storeu_pd(dst + nm, _mm256_castpd256_pd128(hi));
    _mm_storeu_pd(dst + 2 * nm, _mm256_extractf128_pd(lo, 1));
    _mm_storeu_pd(dst + 3 * nm, _mm256_extractf128_pd(hi, 1));
}

// Each lane follows the original increasing-latitude sum for one level.
// Mode rows share their packed input, with at most twelve accumulators.
template <bool Accumulate, int C>
inline void project_level4(const double* table, int count, int nh, const double* const* x,
                           const double* alpha, double* work, std::size_t nm, int offset,
                           double* const* outputs) noexcept {
    static_assert(C == 2 || C == 4);
    constexpr int Rows = C == 4 ? 3 : 5;
    const auto tile = [&]<int N>(int i) {
        const double* row = table + static_cast<std::size_t>(i) * nh;
        __m256d acc[N][C] = {};
        for (int j = 0; j < nh; ++j) {
            __m256d w[N];
            for (int q = 0; q < N; ++q)
                w[q] = _mm256_set1_pd(row[static_cast<std::size_t>(q) * nh + j]);
            for (int c = 0; c < C; ++c) {
                const auto v = _mm256_loadu_pd(x[c] + 4 * j);
                for (int q = 0; q < N; ++q)
                    acc[q][c] = _mm256_fmadd_pd(w[q], v, acc[q][c]);
            }
        }
        // Save the scaled P term. The H pass completes each coefficient
        // and writes the complex pair directly to the four spectra.
        for (int q = 0; q < N; ++q) {
            __m256d result[C];
            for (int c = 0; c < C; ++c) {
                auto* dst = work + 4 * (c * count + i + q);
                const auto a = _mm256_set1_pd(alpha[c]);
                if constexpr (Accumulate)
                    result[c] = _mm256_fmadd_pd(a, acc[q][c], _mm256_loadu_pd(dst));
                else
                    _mm256_storeu_pd(dst, _mm256_mul_pd(a, acc[q][c]));
            }
            if constexpr (Accumulate)
                for (int c = 0; c < C; c += 2)
                    store_level4(outputs[c / 2] + offset + 4 * (i + q), nm, result[c],
                                 result[c + 1]);
        }
    };
    int i = 0;
    for (; i + Rows <= count; i += Rows)
        tile.template operator()<Rows>(i);
    for (; i + 2 <= count; i += 2)
        tile.template operator()<2>(i);
    if (i < count) tile.template operator()<1>(i);
}

struct Level4Parity {
    const double* P;
    const double* H;
    int offset, count;
    const double* fields[4]; // A real, A imaginary, B real, B imaginary
};

template <bool DoCurl, bool DoDiv>
inline void accumulate_curl_div_batch_level4(const Level4Parity (&panel)[2], int nh, int nlon,
                                             std::size_t stride, std::size_t nm, int rbase,
                                             double md, double* curl_spec, double* div_spec,
                                             const detail::SpectralScratchView& sc) noexcept {
    static_assert(DoCurl || DoDiv);
    static_assert(detail::SpectralKernelContext::kFftBatch >= 4);
    constexpr int C = DoCurl && DoDiv ? 4 : 2;
    // In output order [curl_r, curl_i, div_r, div_i] the P pass uses
    // [B_i, B_r, A_i, A_r] and the H pass uses [A_r, A_i, B_r, B_i].
    // A single output selects just the required two columns.
    constexpr int first = DoCurl ? 0 : 2;
    const double pm[] = {-md, md, -md, md};
    const double hm[] = {1.0, 1.0, -1.0, -1.0};
    double* fft[] = {sc.fft_buf0_re, sc.fft_buf0_im, sc.fft_buf1_re, sc.fft_buf1_im};
    double* work = sc.c_pack;
    // For both outputs, the P inputs of one parity become the H inputs
    // of the other, in reverse order. Reuse each transpose when the two
    // sets fit in the four idle FFT buffers of at least 4*nlon doubles.
    constexpr int min_rows = 5;
    const bool shared =
        C == 4 && panel[0].count >= min_rows && panel[1].count >= min_rows && nh <= nlon / 2;
    if (shared) {
        for (int t = 0; t < 2; ++t)
            for (int c = 0; c < 4; ++c)
                pack_anal_level4(fft[c] + 4 * t * nh, panel[t].fields[c], stride, nh);
    }

    const auto apply = [&]<int t>() {
        const auto& part = panel[t];
        const auto& p = part.fields;
        const auto& h = panel[1 - t].fields;
        const int count = part.count;
        // Retain the original reduction of short panels and custom grids.
        if (count < min_rows || nh > nlon) {
            accumulate_curl_div_batch_nonzonal_parity<DoCurl, DoDiv, 4>(
                part.P, part.H, part.offset, count, nh, stride, nm, rbase, t, md, p[0], p[1], h[0],
                h[1], p[2], p[3], h[2], h[3], curl_spec, div_spec, work);
            return;
        }
        double* outputs[] = {DoCurl ? curl_spec : div_spec, div_spec};
        const auto pass = [&]<bool H>(const double* table, int source, const double* alpha) {
            const double* x[C];
            for (int c = 0; c < C; ++c) {
                const int field = H ? first + c : 3 - first - c;
                if (shared)
                    x[c] = fft[field] + 4 * source * nh;
                else {
                    pack_anal_level4(fft[c], panel[source].fields[field], stride, nh);
                    x[c] = fft[c];
                }
            }
            const auto offset = static_cast<std::size_t>(part.offset) * nh;
            project_level4<H, C>(table + offset, count, nh, x, alpha, work, nm, rbase + 2 * t,
                                 outputs);
        };
        pass.template operator()<false>(part.P, t, pm);
        pass.template operator()<true>(part.H, 1 - t, hm + first);
    };
    apply.template operator()<0>();
    apply.template operator()<1>();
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

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
// Synthesize a few complex columns at once. A coefficient pair advances
// by four doubles (one skipped degree in a scalar spectrum, or one U/V
// pair in the packed wind coefficients). Latitude lanes remain independent.
template <int Pairs>
inline void synth_complex_columns(int nh, const double* table, int count, const double* const* in,
                                  double* const* out, const double* next = nullptr,
                                  int extra = 0) noexcept {
    static_assert(Pairs >= 1 && Pairs <= 3);
    constexpr int columns = 2 * Pairs;
    const auto tile = [&]<int N>(int jh) {
        __m256d acc[columns][N] = {};
        const auto legendre = [&](const double* p, int offset, int n) {
            for (int k = 0; k < n; ++k) {
                const double* row = p + static_cast<std::size_t>(k) * nh + jh;
                __m256d values[N];
                for (int j = 0; j < N; ++j)
                    values[j] = _mm256_loadu_pd(row + 4 * j);
                for (int c = 0; c < columns; ++c) {
                    const double* src = in[c / 2] + 4 * (k + offset) + c % 2;
                    const auto coeff = _mm256_broadcast_sd(src);
                    for (int j = 0; j < N; ++j)
                        acc[c][j] = _mm256_fmadd_pd(coeff, values[j], acc[c][j]);
                }
            }
        };
        legendre(table, 0, count);
        if (extra > 0) legendre(next, count, extra);
        for (int c = 0; c < columns; ++c)
            for (int j = 0; j < N; ++j)
                _mm256_storeu_pd(out[c] + jh + 4 * j, acc[c][j]);
    };
    int jh = 0;
    // Use at most twelve accumulators. The caller only selects this
    // path for complete four-latitude groups.
    for (; jh + 8 <= nh; jh += 8)
        tile.template operator()<2>(jh);
    if (jh < nh) tile.template operator()<1>(jh);
}

// Read Re/Im directly from the input spectra, including across field
// boundaries. A zero count writes the required all-zero odd outputs.
template <int NB>
inline void synth_scalar_batch(const double* table, int count, int nh, std::size_t stride,
                               const double* const* spec, int offset, double* re,
                               double* im) noexcept {
    constexpr int pairs = NB == 4 ? 2 : NB;
    for (int b = 0; b < NB; b += pairs) {
        const double* in[pairs];
        double* out[2 * pairs];
        for (int j = 0; j < pairs; ++j) {
            in[j] = spec[b + j] + offset;
            out[2 * j] = re + (b + j) * stride;
            out[2 * j + 1] = im + (b + j) * stride;
        }
        synth_complex_columns<pairs>(nh, table, count, in, out);
    }
}

// In m>0 wind synthesis the even and odd degrees contribute to the
// same four outputs, with P and H exchanging roles. Carry the even sum
// through the odd terms in registers, retaining the original FMA order.
template <int NB>
inline void synth_wind_batch(const double* Pe, const double* He, const double* Po, const double* Ho,
                             int ne, int no, int nh, std::size_t stride, std::size_t nm, int m,
                             int rbase, const double* inv_lap, const double* vor_base,
                             const double* div_base, double* const* sym, double* const* anti,
                             double* scratch) noexcept {
    const auto md = static_cast<double>(m);
    const auto m_signed = _mm256_setr_pd(-md, md, -md, md);
    const auto signs = _mm256_setr_pd(-0.0, -0.0, 0.0, 0.0);
    // One level at a time, using 8*(ne+no) <= 8*T doubles of c_pack.
    double* symmetric = scratch;
    double* antisymmetric = scratch + 4 * (ne + no);
    for (int b = 0; b < NB; ++b) {
        const auto pack = [&]<bool Odd>(int count) {
            double* for_p = Odd ? antisymmetric : symmetric;
            double* for_h = Odd ? symmetric : antisymmetric;
            for (int i = 0; i < count; ++i) {
                const int n = m + 2 * i + Odd;
                const auto idx = b * nm + rbase + 2 * (2 * i + Odd);
                const auto v = _mm_loadu_pd(vor_base + idx);
                const auto d = _mm_loadu_pd(div_base + idx);
                const auto fields = _mm256_insertf128_pd(_mm256_castpd128_pd256(v), d, 1);
                const auto data = _mm256_mul_pd(_mm256_set1_pd(inv_lap[n]), fields);
                // [psi_r, psi_i, chi_r, chi_i] -> [u_r, u_i, v_r, v_i].
                const int off = 4 * (Odd ? ne + i : i);
                _mm256_storeu_pd(for_h + off, _mm256_xor_pd(data, signs));
                _mm256_storeu_pd(for_p + off,
                                 _mm256_mul_pd(m_signed, _mm256_permute4x64_pd(data, 0x1b)));
            }
        };
        pack.template operator()<false>(ne);
        pack.template operator()<true>(no);
        const double* sc[] = {symmetric, symmetric + 2};
        const double* ac[] = {antisymmetric, antisymmetric + 2};
        double* so[4];
        double* ao[4];
        for (int j = 0; j < 4; ++j) {
            so[j] = sym[j] + b * stride;
            ao[j] = anti[j] + b * stride;
        }
        synth_complex_columns<2>(nh, Pe, ne, sc, so, Ho, no);
        synth_complex_columns<2>(nh, He, ne, ac, ao, Po, no);
    }
}
#endif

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

// Each vector holds the same Fourier sample at adjacent latitudes. Explicit
// loads keep short complex butterflies vectorized on both GCC and Clang.
// Unaligned accesses also support partial batches and padded level strides.
// The scalar specialization uses the same expressions on other targets.
template <int B> struct FftLanes {
    static constexpr int step = 1;
    using Value = double;
    static Value load(const double* p) noexcept { return *p; }
    static void store(double* p, Value v) noexcept { *p = v; }
    static Value madd(Value x, double y, Value z) noexcept {
#if defined(__AVX2__) && defined(__FMA__) && !defined(_MSC_VER)
        return std::fma(x, y, z);
#else
        return x * y + z;
#endif
    }
};
#if defined(__SSE2__) && !defined(_MSC_VER) && (defined(__GNUC__) || defined(__clang__))
template <> struct FftLanes<2> {
    static constexpr int step = 2;
    using Value = __m128d;
    static Value load(const double* p) noexcept { return _mm_loadu_pd(p); }
    static void store(double* p, Value v) noexcept { _mm_storeu_pd(p, v); }
    static Value madd(Value x, double y, Value z) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
        return _mm_fmadd_pd(x, _mm_set1_pd(y), z);
#else
        return x * y + z;
#endif
    }
};
#if defined(__AVX2__) && defined(__FMA__)
template <> struct FftLanes<4> {
    static constexpr int step = 4;
    using Value = __m256d;
    static Value load(const double* p) noexcept { return _mm256_loadu_pd(p); }
    static void store(double* p, Value v) noexcept { _mm256_storeu_pd(p, v); }
    static Value madd(Value x, double y, Value z) noexcept {
        return _mm256_fmadd_pd(x, _mm256_set1_pd(y), z);
    }
};
#else
template <> struct FftLanes<4> : FftLanes<2> {};
#endif
#endif

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
// A quartet of adjacent samples from four grid rows becomes four FFT
// vectors of adjacent latitudes. The same transpose inverts this layout.
inline void transpose4x4(const double* OPENLBM_RESTRICT src, std::ptrdiff_t in_stride,
                         double* OPENLBM_RESTRICT dst, std::ptrdiff_t out_stride) noexcept {
    const auto a = _mm256_loadu_pd(src), b = _mm256_loadu_pd(src + in_stride);
    const auto c = _mm256_loadu_pd(src + 2 * in_stride), d = _mm256_loadu_pd(src + 3 * in_stride);
    const auto p = _mm256_unpacklo_pd(a, b), q = _mm256_unpackhi_pd(a, b);
    const auto r = _mm256_unpacklo_pd(c, d), s = _mm256_unpackhi_pd(c, d);
    _mm256_storeu_pd(dst, _mm256_permute2f128_pd(p, r, 0x20));
    _mm256_storeu_pd(dst + out_stride, _mm256_permute2f128_pd(q, s, 0x20));
    _mm256_storeu_pd(dst + 2 * out_stride, _mm256_permute2f128_pd(p, r, 0x31));
    _mm256_storeu_pd(dst + 3 * out_stride, _mm256_permute2f128_pd(q, s, 0x31));
}
template <bool Pack>
inline void transpose_latitudes4(const double* OPENLBM_RESTRICT in_n,
                                 const double* OPENLBM_RESTRICT in_s,
                                 double* OPENLBM_RESTRICT out_n, double* OPENLBM_RESTRICT out_s,
                                 std::ptrdiff_t N) noexcept {
    // Northern latitudes run in the opposite direction to the southern
    // ones. Keep the two row indices paired across the equator.
    const std::ptrdiff_t in_step = Pack ? 1 : 4, out_step = Pack ? 4 : 1;
    const std::ptrdiff_t south_in = Pack ? N : 4, south_out = Pack ? 4 : N;
    const std::ptrdiff_t north_in = Pack ? -N : 4, north_out = Pack ? 4 : -N;
    std::ptrdiff_t i = 0;
    for (; i + 4 <= N; i += 4) {
        transpose4x4(in_n + i * in_step, north_in, out_n + i * out_step, north_out);
        transpose4x4(in_s + i * in_step, south_in, out_s + i * out_step, south_out);
    }
    // Mixed radices need not fill the last four-longitude tile.
    for (; i < N; ++i) {
        for (int b = 0; b < 4; ++b) {
            if constexpr (Pack) {
                out_n[i * 4 + b] = in_n[i - b * N];
                out_s[i * 4 + b] = in_s[i + b * N];
            } else {
                out_n[i - b * N] = in_n[i * 4 + b];
                out_s[i + b * N] = in_s[i * 4 + b];
            }
        }
    }
}
#endif

template <bool Need0, bool Need3, int B>
inline void
fwd_final_r4_range(int k_begin, int k_end, std::size_t q_stride4, std::size_t sB3,
                   const double* OPENLBM_RESTRICT tw_r, const double* OPENLBM_RESTRICT tw_i,
                   const double* OPENLBM_RESTRICT src_re, const double* OPENLBM_RESTRICT src_im,
                   double* OPENLBM_RESTRICT dst_re, double* OPENLBM_RESTRICT dst_im) noexcept {
    using Lanes = FftLanes<B>;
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

        for (int b = 0; b < B; b += Lanes::step) {
            const std::size_t bu = static_cast<std::size_t>(b);
            const auto b0r = Lanes::load(src_re + i0 + bu);
            const auto b0i = Lanes::load(src_im + i0 + bu);

            const auto a1r = Lanes::load(src_re + i1 + bu);
            const auto a1i = Lanes::load(src_im + i1 + bu);
            const auto b1r = a1r * w1r - a1i * w1i;
            const auto b1i = a1r * w1i + a1i * w1r;

            const auto a2r = Lanes::load(src_re + i2 + bu);
            const auto a2i = Lanes::load(src_im + i2 + bu);
            const auto b2r = a2r * w2r - a2i * w2i;
            const auto b2i = a2r * w2i + a2i * w2r;

            const auto a3r = Lanes::load(src_re + i3 + bu);
            const auto a3i = Lanes::load(src_im + i3 + bu);
            const auto b3r = a3r * w3r - a3i * w3i;
            const auto b3i = a3r * w3i + a3i * w3r;

            if constexpr (Need0) {
                const auto t0r = b0r + b2r;
                const auto t0i = b0i + b2i;
                const auto t2r = b1r + b3r;
                const auto t2i = b1i + b3i;
                Lanes::store(dst_re + i0 + bu, t0r + t2r);
                Lanes::store(dst_im + i0 + bu, t0i + t2i);
            }
            if constexpr (Need3) {
                const auto t1r = b0r - b2r;
                const auto t1i = b0i - b2i;
                const auto t3r = b1r - b3r;
                const auto t3i = b1i - b3i;
                Lanes::store(dst_re + i0 + sB3 + bu, t1r - t3i);
                Lanes::store(dst_im + i0 + sB3 + bu, t1i + t3r);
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

// Both Stockham routines return true only when a final forward radix-2
// stage remains. In that case the two output pointers refer to its input.
// For an inverse transform they can initially point into the interleaved
// grid so that the last stage can write the result there directly.
template <bool Inverse, int B>
bool fft_stockham_from_s4(const detail::SpectralKernelContext& ctx, double* OPENLBM_RESTRICT in_re,
                          double* OPENLBM_RESTRICT in_im, double* OPENLBM_RESTRICT alt_re,
                          double* OPENLBM_RESTRICT alt_im, double*& out_re,
                          double*& out_im) noexcept {
    using Lanes = FftLanes<B>;
    const int N = ctx.nlon;
    const std::size_t q_stride4 = static_cast<std::size_t>(N >> 2) * static_cast<std::size_t>(B);
    const std::size_t q_stride2 = static_cast<std::size_t>(N >> 1) * static_cast<std::size_t>(B);
    const double* OPENLBM_RESTRICT tw_r = ctx.stage_tw_re;
    const double* OPENLBM_RESTRICT tw_i = ctx.stage_tw_im;

    double* OPENLBM_RESTRICT src_re = in_re;
    double* OPENLBM_RESTRICT src_im = in_im;
    double* OPENLBM_RESTRICT dst_re = alt_re;
    double* OPENLBM_RESTRICT dst_im = alt_im;

    // Prune the final forward radix-4 stage only if over half its bins
    // are inactive. Dense grids keep the full radix-4 loop.
    const int r4_end = (!Inverse && 4 * ctx.T < N) ? (N - 1) : N;
    int next_span = 4;
    const auto stage = [&]<int fixed>() noexcept {
        const int s = fixed ? fixed : next_span;
        if constexpr (Inverse && B == 4) {
            if (4 * s == N && out_re != nullptr) {
                dst_re = out_re;
                dst_im = out_im;
            }
        }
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

                for (int b = 0; b < B; b += Lanes::step) {
                    const std::size_t bu = static_cast<std::size_t>(b);
                    const auto b0r = Lanes::load(src_re + i0 + bu);
                    const auto b0i = Lanes::load(src_im + i0 + bu);

                    const auto a1r = Lanes::load(src_re + i1 + bu);
                    const auto a1i = Lanes::load(src_im + i1 + bu);
                    const auto b1r = a1r * w1r - a1i * w1i;
                    const auto b1i = a1r * w1i + a1i * w1r;

                    const auto a2r = Lanes::load(src_re + i2 + bu);
                    const auto a2i = Lanes::load(src_im + i2 + bu);
                    const auto b2r = a2r * w2r - a2i * w2i;
                    const auto b2i = a2r * w2i + a2i * w2r;

                    const auto a3r = Lanes::load(src_re + i3 + bu);
                    const auto a3i = Lanes::load(src_im + i3 + bu);
                    const auto b3r = a3r * w3r - a3i * w3i;
                    const auto b3i = a3r * w3i + a3i * w3r;

                    const auto t0r = b0r + b2r;
                    const auto t0i = b0i + b2i;
                    const auto t1r = b0r - b2r;
                    const auto t1i = b0i - b2i;
                    const auto t2r = b1r + b3r;
                    const auto t2i = b1i + b3i;
                    const auto t3r = b1r - b3r;
                    const auto t3i = b1i - b3i;

                    Lanes::store(dst_re + o0 + bu, t0r + t2r);
                    Lanes::store(dst_im + o0 + bu, t0i + t2i);
                    Lanes::store(dst_re + o2 + bu, t0r - t2r);
                    Lanes::store(dst_im + o2 + bu, t0i - t2i);
                    if constexpr (Inverse) {
                        Lanes::store(dst_re + o1 + bu, t1r - t3i);
                        Lanes::store(dst_im + o1 + bu, t1i + t3r);
                        Lanes::store(dst_re + o3 + bu, t1r + t3i);
                        Lanes::store(dst_im + o3 + bu, t1i - t3r);
                    } else {
                        Lanes::store(dst_re + o1 + bu, t1r + t3i);
                        Lanes::store(dst_im + o1 + bu, t1i - t3r);
                        Lanes::store(dst_re + o3 + bu, t1r - t3i);
                        Lanes::store(dst_im + o3 + bu, t1i + t3r);
                    }
                }
            }
        }

        tw_r += 3 * s;
        tw_i += 3 * s;
        std::swap(src_re, dst_re);
        std::swap(src_im, dst_im);
        next_span = s * 4;
    };
    // The first full-lane stages have fixed strides on every power-of-two
    // grid. Leave the final sparse stage for fwd_final_r4_stage below.
    if constexpr (B == 4 && Lanes::step == 4) {
        if (16 <= r4_end) stage.template operator()<4>();
        if (64 <= r4_end) stage.template operator()<16>();
        if (256 <= r4_end) stage.template operator()<64>();
    }
    while (next_span * 4 <= r4_end)
        stage.template operator()<0>();
    int s = next_span;

    if constexpr (!Inverse) {
        if (s * 4 == N) {
            fwd_final_r4_stage<B>(ctx.T, s, q_stride4, tw_r, tw_i, src_re, src_im, dst_re, dst_im);
            std::swap(src_re, dst_re);
            std::swap(src_im, dst_im);
            s *= 4;
        }
    }

    if constexpr (Inverse && B == 4) {
        if (out_re != nullptr && s < N) {
            dst_re = out_re;
            dst_im = out_im;
        }
    }
    out_re = src_re;
    out_im = src_im;
    if constexpr (!Inverse) {
        // Fold a remaining radix-2 stage into Fourier coefficient extraction.
        return s < N;
    }
    if (s < N) {
        for (int k = 0; k < s; ++k) {
            const double wr = tw_r[k], wi = -tw_i[k];
            for (int b = 0; b < B; b += Lanes::step) {
                const std::size_t i = static_cast<std::size_t>(k * B + b);
                const std::size_t j = i + q_stride2;
                const auto a0r = Lanes::load(src_re + i);
                const auto a0i = Lanes::load(src_im + i);
                const auto a1r = Lanes::load(src_re + j);
                const auto a1i = Lanes::load(src_im + j);
                const auto vr = a1r * wr - a1i * wi;
                const auto vi = a1r * wi + a1i * wr;
                Lanes::store(dst_re + i, a0r + vr);
                Lanes::store(dst_im + i, a0i + vi);
                Lanes::store(dst_re + j, a0r - vr);
                Lanes::store(dst_im + j, a0i - vi);
            }
        }
        out_re = dst_re;
        out_im = dst_im;
    }
    return false;
}

template <bool Inverse, int B>
bool fft_stockham_mixed(const detail::SpectralKernelContext& ctx, double* OPENLBM_RESTRICT in_re,
                        double* OPENLBM_RESTRICT in_im, double* OPENLBM_RESTRICT alt_re,
                        double* OPENLBM_RESTRICT alt_im, double*& out_re, double*& out_im,
                        const double* grid_re = nullptr, const double* grid_im = nullptr) noexcept {
#if defined(__clang__) && defined(__AVX2__) && defined(__FMA__) && !defined(_MSC_VER)
    // Packing an inverse pair changes which twiddle product Clang rounds
    // first. With native AVX-512 this also affects groups of four. Let the
    // compiler vectorize the original scalar expressions in those cases.
#if defined(__AVX512F__)
    using Lanes = FftLanes<Inverse ? 1 : B>;
#else
    using Lanes = FftLanes<B == 2 && Inverse ? 1 : B>;
#endif
#else
    using Lanes = FftLanes<B>;
#endif
    constexpr std::size_t kB = static_cast<std::size_t>(B);
    constexpr double kSin60 = 0.86602540378443864676372317075294;   // sqrt(3) / 2
    constexpr double kCos72 = 0.30901699437494742410229341718282;   // cos(2*pi/5)
    constexpr double kCos144 = -0.80901699437494742410229341718282; // cos(4*pi/5)
    constexpr double kSin72 = 0.95105651629515357211643933337938;   // sin(2*pi/5)
    constexpr double kSin144 = 0.58778525229247312916870595463907;  // sin(4*pi/5)
    constexpr double kDir = Inverse ? 1.0 : -1.0;

    const int N = ctx.nlon;
    double* OPENLBM_RESTRICT work_re = in_re;
    double* OPENLBM_RESTRICT work_im = in_im;
    double* OPENLBM_RESTRICT dst_re = alt_re;
    double* OPENLBM_RESTRICT dst_im = alt_im;

    for (int st_idx = 0; st_idx < ctx.num_fft_stages; ++st_idx) {
        const SpectralTransform::FftStage& st = ctx.fft_stages[st_idx];
        // Stage zero can read interleaved grid rows directly. Later stages
        // ping-pong only between scratch buffers, leaving the grid untouched.
        const bool direct = !Inverse && st_idx == 0 && grid_re != nullptr;
        const double* OPENLBM_RESTRICT src_re = direct ? grid_re : work_re;
        const double* OPENLBM_RESTRICT src_im = direct ? grid_im : work_im;
        if constexpr (Inverse && B == 4) {
            if (st_idx + 1 == ctx.num_fft_stages && out_re) {
                dst_re = out_re;
                dst_im = out_im;
            }
        }
        const int r = st.radix;
        const int s = st.s;
        const int q = st.q;
        const std::size_t sB = static_cast<std::size_t>(s) * kB;
        const std::size_t q_stride = static_cast<std::size_t>(N / r) * kB;
        const double* OPENLBM_RESTRICT tw_r = s == 1 ? nullptr : ctx.stage_tw_re + st.tw_offset;
        const double* OPENLBM_RESTRICT tw_i = s == 1 ? nullptr : ctx.stage_tw_im + st.tw_offset;

        if (r == 2) {
            // The mixed plan places its sole radix-2 stage last.
            if constexpr (!Inverse) {
                out_re = work_re;
                out_im = work_im;
                return true;
            }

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
                    for (int b = 0; b < B; b += Lanes::step) {
                        const std::size_t bu = static_cast<std::size_t>(b);
                        const auto a0r = Lanes::load(src_re + i0 + bu);
                        const auto a0i = Lanes::load(src_im + i0 + bu);
                        const auto a1r = Lanes::load(src_re + i1 + bu);
                        const auto a1i = Lanes::load(src_im + i1 + bu);
                        const auto b1r = (s == 1) ? a1r : (a1r * w1r - a1i * w1i);
                        const auto b1i = (s == 1) ? a1i : (a1r * w1i + a1i * w1r);
                        Lanes::store(dst_re + o0 + bu, a0r + b1r);
                        Lanes::store(dst_im + o0 + bu, a0i + b1i);
                        Lanes::store(dst_re + o1 + bu, a0r - b1r);
                        Lanes::store(dst_im + o1 + bu, a0i - b1i);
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
                    for (int b = 0; b < B; b += Lanes::step) {
                        const std::size_t bu = static_cast<std::size_t>(b);
                        const auto b0r = Lanes::load(src_re + i0 + bu);
                        const auto b0i = Lanes::load(src_im + i0 + bu);
                        const auto a1r = Lanes::load(src_re + i1 + bu);
                        const auto a1i = Lanes::load(src_im + i1 + bu);
                        const auto a2r = Lanes::load(src_re + i2 + bu);
                        const auto a2i = Lanes::load(src_im + i2 + bu);
                        const auto b1r = (s == 1) ? a1r : (a1r * w1r - a1i * w1i);
                        const auto b1i = (s == 1) ? a1i : (a1r * w1i + a1i * w1r);
                        const auto b2r = (s == 1) ? a2r : (a2r * w2r - a2i * w2i);
                        const auto b2i = (s == 1) ? a2i : (a2r * w2i + a2i * w2r);

                        const auto t1r = b1r + b2r;
                        const auto t1i = b1i + b2i;
                        const auto t2r = b1r - b2r;
                        const auto t2i = b1i - b2i;

                        const auto m1r = b0r - 0.5 * t1r;
                        const auto m1i = b0i - 0.5 * t1i;
                        const auto s2r = kS3 * t2r;
                        const auto s2i = kS3 * t2i;

                        Lanes::store(dst_re + o0 + bu, b0r + t1r);
                        Lanes::store(dst_im + o0 + bu, b0i + t1i);
                        Lanes::store(dst_re + o1 + bu, m1r - s2i);
                        Lanes::store(dst_im + o1 + bu, m1i + s2r);
                        Lanes::store(dst_re + o2 + bu, m1r + s2i);
                        Lanes::store(dst_im + o2 + bu, m1i - s2r);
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
                    for (int b = 0; b < B; b += Lanes::step) {
                        const std::size_t bu = static_cast<std::size_t>(b);
                        const auto b0r = Lanes::load(src_re + i0 + bu);
                        const auto b0i = Lanes::load(src_im + i0 + bu);
                        const auto a1r = Lanes::load(src_re + i1 + bu);
                        const auto a1i = Lanes::load(src_im + i1 + bu);
                        const auto a2r = Lanes::load(src_re + i2 + bu);
                        const auto a2i = Lanes::load(src_im + i2 + bu);
                        const auto a3r = Lanes::load(src_re + i3 + bu);
                        const auto a3i = Lanes::load(src_im + i3 + bu);
                        const auto b1r = (s == 1) ? a1r : (a1r * w1r - a1i * w1i);
                        const auto b1i = (s == 1) ? a1i : (a1r * w1i + a1i * w1r);
                        const auto b2r = (s == 1) ? a2r : (a2r * w2r - a2i * w2i);
                        const auto b2i = (s == 1) ? a2i : (a2r * w2i + a2i * w2r);
                        const auto b3r = (s == 1) ? a3r : (a3r * w3r - a3i * w3i);
                        const auto b3i = (s == 1) ? a3i : (a3r * w3i + a3i * w3r);

                        const auto t0r = b0r + b2r;
                        const auto t0i = b0i + b2i;
                        const auto t1r = b0r - b2r;
                        const auto t1i = b0i - b2i;
                        const auto t2r = b1r + b3r;
                        const auto t2i = b1i + b3i;
                        const auto t3r = b1r - b3r;
                        const auto t3i = b1i - b3i;

                        Lanes::store(dst_re + o0 + bu, t0r + t2r);
                        Lanes::store(dst_im + o0 + bu, t0i + t2i);
                        Lanes::store(dst_re + o2 + bu, t0r - t2r);
                        Lanes::store(dst_im + o2 + bu, t0i - t2i);
                        if constexpr (Inverse) {
                            Lanes::store(dst_re + o1 + bu, t1r - t3i);
                            Lanes::store(dst_im + o1 + bu, t1i + t3r);
                            Lanes::store(dst_re + o3 + bu, t1r + t3i);
                            Lanes::store(dst_im + o3 + bu, t1i - t3r);
                        } else {
                            Lanes::store(dst_re + o1 + bu, t1r + t3i);
                            Lanes::store(dst_im + o1 + bu, t1i - t3r);
                            Lanes::store(dst_re + o3 + bu, t1r - t3i);
                            Lanes::store(dst_im + o3 + bu, t1i + t3r);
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
                    for (int b = 0; b < B; b += Lanes::step) {
                        const std::size_t bu = static_cast<std::size_t>(b);
                        const auto b0r = Lanes::load(src_re + i0 + bu);
                        const auto b0i = Lanes::load(src_im + i0 + bu);
                        const auto a1r = Lanes::load(src_re + i1 + bu);
                        const auto a1i = Lanes::load(src_im + i1 + bu);
                        const auto a2r = Lanes::load(src_re + i2 + bu);
                        const auto a2i = Lanes::load(src_im + i2 + bu);
                        const auto a3r = Lanes::load(src_re + i3 + bu);
                        const auto a3i = Lanes::load(src_im + i3 + bu);
                        const auto a4r = Lanes::load(src_re + i4 + bu);
                        const auto a4i = Lanes::load(src_im + i4 + bu);
                        const auto b1r = (s == 1) ? a1r : (a1r * w1r - a1i * w1i);
                        const auto b1i = (s == 1) ? a1i : (a1r * w1i + a1i * w1r);
                        const auto b2r = (s == 1) ? a2r : (a2r * w2r - a2i * w2i);
                        const auto b2i = (s == 1) ? a2i : (a2r * w2i + a2i * w2r);
                        const auto b3r = (s == 1) ? a3r : (a3r * w3r - a3i * w3i);
                        const auto b3i = (s == 1) ? a3i : (a3r * w3i + a3i * w3r);
                        const auto b4r = (s == 1) ? a4r : (a4r * w4r - a4i * w4i);
                        const auto b4i = (s == 1) ? a4i : (a4r * w4i + a4i * w4r);

                        const auto t1r = b1r + b4r;
                        const auto t1i = b1i + b4i;
                        const auto t2r = b2r + b3r;
                        const auto t2i = b2i + b3i;
                        const auto t3r = b1r - b4r;
                        const auto t3i = b1i - b4i;
                        const auto t4r = b2r - b3r;
                        const auto t4i = b2i - b3i;

                        const auto m1r = b0r + kCos72 * t1r + kCos144 * t2r;
                        const auto m1i = b0i + kCos72 * t1i + kCos144 * t2i;
                        const auto m2r = b0r + kCos144 * t1r + kCos72 * t2r;
                        const auto m2i = b0i + kCos144 * t1i + kCos72 * t2i;

                        const auto u1r = kS51 * t3r + kS52 * t4r;
                        const auto u1i = kS51 * t3i + kS52 * t4i;
                        const auto u2r = kS52 * t3r - kS51 * t4r;
                        const auto u2i = kS52 * t3i - kS51 * t4i;

                        Lanes::store(dst_re + o0 + bu, b0r + t1r + t2r);
                        Lanes::store(dst_im + o0 + bu, b0i + t1i + t2i);
                        Lanes::store(dst_re + o1 + bu, m1r - u1i);
                        Lanes::store(dst_im + o1 + bu, m1i + u1r);
                        Lanes::store(dst_re + o4 + bu, m1r + u1i);
                        Lanes::store(dst_im + o4 + bu, m1i - u1r);
                        Lanes::store(dst_re + o2 + bu, m2r - u2i);
                        Lanes::store(dst_im + o2 + bu, m2i + u2r);
                        Lanes::store(dst_re + o3 + bu, m2r + u2i);
                        Lanes::store(dst_im + o3 + bu, m2i - u2r);
                    }
                }
            }
        }

        std::swap(work_re, dst_re);
        std::swap(work_im, dst_im);
    }

    out_re = work_re;
    out_im = work_im;
    return false;
}

// The forward FFT reads the next pair of latitude strips, while the
// inverse FFT writes the current pair in butterfly order. Request one
// cache line at a time before the non-contiguous accesses begin.
template <bool Write, int B>
inline void prefetch_fft_grid([[maybe_unused]] const detail::SpectralKernelContext& ctx,
                              [[maybe_unused]] int jh,
                              [[maybe_unused]] const double* grid) noexcept {
#if defined(__GNUC__) && defined(__AVX2__)
    const int N = ctx.nlon;
    if (B == 4 && ctx.interleaved && N > 32 && jh + B <= ctx.nh) {
        for (int k = 0; k < N * B; k += 8) {
            __builtin_prefetch(grid + jh * N + k, Write, 2);
            __builtin_prefetch(grid + (ctx.nlat - jh - B) * N + k, Write, 2);
        }
    }
#endif
}

template <int B>
void fft_forward_batch(const detail::SpectralKernelContext& ctx, int jh0,
                       const double* OPENLBM_RESTRICT weights, double inv_n,
                       const double* OPENLBM_RESTRICT grid_in,
                       const detail::SpectralScratchView& sc, double* OPENLBM_RESTRICT s_re,
                       double* OPENLBM_RESTRICT s_im, double* OPENLBM_RESTRICT a_re,
                       double* OPENLBM_RESTRICT a_im) noexcept {
    using Lanes = FftLanes<B>;
    const int N = ctx.nlon;
    const int nh = ctx.nh;

    double* OPENLBM_RESTRICT buf0_re = sc.fft_buf0_re;
    double* OPENLBM_RESTRICT buf0_im = sc.fft_buf0_im;
    double* OPENLBM_RESTRICT buf1_re = sc.fft_buf1_re;
    double* OPENLBM_RESTRICT buf1_im = sc.fft_buf1_im;

    prefetch_fft_grid<false, B>(ctx, jh0 + B, grid_in);
    bool radix2 = false;
    double* out_re = nullptr;
    double* out_im = nullptr;
    if (ctx.is_pow2_nlon) {
        const int q0 = N >> 2;
        const int q2 = q0 * 2;
        const int q3 = q0 * 3;

        // Fused load + twiddle-free Stockham radix-4 Stage 0 (s = 1 -> s = 4).
        // Batch independent latitudes together for contiguous butterfly stores.
        const auto stage0 = [&]<bool Interleaved>(const double* north,
                                                  const double* south) noexcept {
            constexpr int stride = Interleaved ? B : 1;
            for (int p = 0; p < q0; ++p) {
                using StageLanes = FftLanes<Interleaved ? B : 1>;
                for (int b = 0; b < B; b += StageLanes::step) {
                    const int x = Interleaved ? p * B + b : p;
                    const double* OPENLBM_RESTRICT in_n = north - (Interleaved ? 0 : b * N) + x;
                    const double* OPENLBM_RESTRICT in_s = south + (Interleaved ? 0 : b * N) + x;
                    const auto a0r = StageLanes::load(in_n);
                    const auto a0i = StageLanes::load(in_s);
                    const auto a1r = StageLanes::load(in_n + q0 * stride);
                    const auto a1i = StageLanes::load(in_s + q0 * stride);
                    const auto a2r = StageLanes::load(in_n + q2 * stride);
                    const auto a2i = StageLanes::load(in_s + q2 * stride);
                    const auto a3r = StageLanes::load(in_n + q3 * stride);
                    const auto a3i = StageLanes::load(in_s + q3 * stride);

                    const auto t0r = a0r + a2r;
                    const auto t0i = a0i + a2i;
                    const auto t1r = a0r - a2r;
                    const auto t1i = a0i - a2i;
                    const auto t2r = a1r + a3r;
                    const auto t2i = a1i + a3i;
                    const auto t3r = a1r - a3r;
                    const auto t3i = a1i - a3i;

                    const std::size_t base =
                        static_cast<std::size_t>(p * 4) * static_cast<std::size_t>(B) +
                        static_cast<std::size_t>(b);
                    StageLanes::store(buf0_re + base, t0r + t2r);
                    StageLanes::store(buf0_im + base, t0i + t2i);
                    StageLanes::store(buf0_re + base + B, t1r + t3i);
                    StageLanes::store(buf0_im + base + B, t1i - t3r);
                    StageLanes::store(buf0_re + base + 2 * B, t0r - t2r);
                    StageLanes::store(buf0_im + base + 2 * B, t0i - t2i);
                    StageLanes::store(buf0_re + base + 3 * B, t1r - t3i);
                    StageLanes::store(buf0_im + base + 3 * B, t1i + t3r);
                }
            }
        };
        const auto* south = grid_in + jh0 * N;
        const auto* north = grid_in + (ctx.nlat - jh0 - 1) * N;
        if (ctx.interleaved) stage0.template operator()<true>(north - (B - 1) * N, south);
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
        else if constexpr (B == 4) {
            transpose_latitudes4<true>(north, south, buf1_re, buf1_im, N);
            stage0.template operator()<true>(buf1_re, buf1_im);
        }
#endif
        else
            stage0.template operator()<false>(north, south);
        radix2 =
            fft_stockham_from_s4<false, B>(ctx, buf0_re, buf0_im, buf1_re, buf1_im, out_re, out_im);
    } else {
        const double* grid_re = nullptr;
        const double* grid_im = nullptr;
        if (ctx.interleaved) {
            grid_re = grid_in + (ctx.nlat - jh0 - B) * N;
            grid_im = grid_in + jh0 * N;
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
        } else if constexpr (B == 4) {
            transpose_latitudes4<true>(grid_in + (ctx.nlat - 1 - jh0) * N, grid_in + jh0 * N,
                                       buf0_re, buf0_im, N);
#endif
        } else {
            for (int b = 0; b < B; ++b) {
                const int jh = jh0 + b;
                const int jn = ctx.nlat - 1 - jh;
                const double* OPENLBM_RESTRICT in_n =
                    grid_in + static_cast<std::size_t>(jn) * static_cast<std::size_t>(N);
                const double* OPENLBM_RESTRICT in_s =
                    grid_in + static_cast<std::size_t>(jh) * static_cast<std::size_t>(N);
                for (int k = 0; k < N; ++k) {
                    const std::size_t idx =
                        static_cast<std::size_t>(k) * static_cast<std::size_t>(B) +
                        static_cast<std::size_t>(b);
                    buf0_re[idx] = in_n[k];
                    buf0_im[idx] = in_s[k];
                }
            }
        }
        radix2 = fft_stockham_mixed<false, B>(ctx, buf0_re, buf0_im, buf1_re, buf1_im, out_re,
                                              out_im, grid_re, grid_im);
    }

    // Each complex FFT carries the real northern and southern grids.
    // Split positive/negative orders and apply Gaussian weights exactly once.
    using V = typename Lanes::Value;
    struct Z {
        V re, im;
    };
    const auto read = [&](int m, int b) noexcept {
        return Z{Lanes::load(out_re + m * B + b), Lanes::load(out_im + m * B + b)};
    };
    const auto save_mean = [&](int b, V weight, const Z& z) noexcept {
        Lanes::store(s_re + jh0 + b, weight * (z.re + z.im));
        Lanes::store(a_re + jh0 + b, weight * (z.re - z.im));
    };
    const auto save = [&](int m, int b, V weight, const Z& pos, const Z& neg) noexcept {
        const int off = m * nh + jh0 + b;
        const V ac = pos.re + neg.re, bd = pos.im + neg.im;
        const V b_d = pos.im - neg.im, c_a = neg.re - pos.re;
        Lanes::store(s_re + off, weight * (ac + bd));
        Lanes::store(a_re + off, weight * (ac - bd));
        Lanes::store(s_im + off, weight * (b_d + c_a));
        Lanes::store(a_im + off, weight * (b_d - c_a));
    };
    double half_weights[B];
    for (int b = 0; b < B; b += Lanes::step) {
        const V w = Lanes::load(weights + jh0 + b) * inv_n;
        Lanes::store(half_weights + b, 0.5 * w);
        if (!radix2) save_mean(b, w, read(0, b));
    }
    if (!radix2) {
        for (int m = 1; m <= ctx.T; ++m)
            for (int b = 0; b < B; b += Lanes::step)
                save(m, b, Lanes::load(half_weights + b), read(m, b), read(N - m, b));
        return;
    }

    // The last radix-2 butterfly at k produces k and k+half. Pair it
    // with the butterfly at half-k to obtain both signs of each order
    // directly, without a second N-element scratch pass.
    const int half = N / 2;
    const auto offset = ctx.fft_stages[ctx.num_fft_stages - 1].tw_offset;
    const double* wr = ctx.stage_tw_re + offset;
    const double* wi = ctx.stage_tw_im + offset;
    struct Pair {
        Z low, high;
    };
    const auto butterfly = [&](int k, int b) noexcept {
        const Z a = read(k, b), y = read(k + half, b);
        const V vr = Lanes::madd(y.re, wr[k], -y.im * wi[k]);
        const V vi = Lanes::madd(y.re, wi[k], y.im * wr[k]);
        return Pair{{a.re + vr, a.im + vi}, {a.re - vr, a.im - vi}};
    };
    for (int b = 0; b < B; b += Lanes::step)
        save_mean(b, Lanes::load(weights + jh0 + b) * inv_n, butterfly(0, b).low);
    const auto range = [&]<bool Both>(int begin, int end) noexcept {
        for (int k = begin; k < end; ++k) {
            const int m = half - k;
            for (int b = 0; b < B; b += Lanes::step) {
                const V w = Lanes::load(half_weights + b);
                const auto x = butterfly(k, b), y = butterfly(m, b);
                save(k, b, w, x.low, y.high);
                if constexpr (Both) save(m, b, w, y.low, x.high);
            }
        }
    };
    const int end = std::min((half + 1) / 2, ctx.T + 1);
    const int overlap = std::min(half - ctx.T, end);
    range.template operator()<false>(1, overlap);
    range.template operator()<true>(overlap, end);
    // The midpoint is its own partner only for even half lengths.
    if (half % 2 == 0 && ctx.T >= half / 2) {
        for (int b = 0; b < B; b += Lanes::step) {
            const auto mid = butterfly(half / 2, b);
            save(half / 2, b, Lanes::load(half_weights + b), mid.low, mid.high);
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
    using Lanes = FftLanes<B>;
    const int N = ctx.nlon;
    const int nh = ctx.nh;
    double* OPENLBM_RESTRICT buf0_re = sc.fft_buf0_re;
    double* OPENLBM_RESTRICT buf0_im = sc.fft_buf0_im;
    double* OPENLBM_RESTRICT buf1_re = sc.fft_buf1_re;
    double* OPENLBM_RESTRICT buf1_im = sc.fft_buf1_im;

    prefetch_fft_grid<true, B>(ctx, jh0, grid_out);
    // Each packed spectrum carries a latitude from each hemisphere.
    using V = typename Lanes::Value;
    struct Z {
        V re, im;
    };
    struct Pair {
        Z pos, neg;
    };
    const auto mean = [&](int b) noexcept -> Z {
        const V sr = Lanes::load(s_re + jh0 + b);
        const V ar = Lanes::load(a_re + jh0 + b);
        Z z{sr + ar, sr - ar};
        if constexpr (Scaled) {
            const auto factor = Lanes::load(scale + jh0 + b);
            z.re *= factor;
            z.im *= factor;
        }
        return z;
    };
    const auto signs = [&](int m, int b) noexcept -> Pair {
        const int i = m * nh + jh0 + b;
        const V sr = Lanes::load(s_re + i), ar = Lanes::load(a_re + i);
        const V si = Lanes::load(s_im + i), ai = Lanes::load(a_im + i);
        V nr = sr + ar, ni = si + ai;
        V xr = sr - ar, xi = si - ai;
        if constexpr (Scaled) {
            const auto factor = Lanes::load(scale + jh0 + b);
#if defined(__AVX2__) && defined(__FMA__) && defined(__GNUC__) && !defined(__clang__)
            // Preserve GCC's original FMA order when fusing spectrum packing
            // with the butterfly. Round the scaled imaginary parts first.
            if constexpr (B == 4) {
                ni *= factor;
                xi *= factor;
                return {{_mm256_fmsub_pd(nr, factor, xi), _mm256_fmadd_pd(xr, factor, ni)},
                        {_mm256_fmadd_pd(nr, factor, xi), _mm256_fmsub_pd(xr, factor, ni)}};
            }
#endif
            nr *= factor;
            xr *= factor;
            ni *= factor;
            xi *= factor;
        }
        return {{nr - xi, ni + xr}, {nr + xi, -ni + xr}};
    };

    // Mixed radices need natural-order input. Keep the separate packing
    // pass for short lanes too, preserving their contraction order.
    constexpr bool fused = B == 4 && Lanes::step == 4;
    if (!ctx.is_pow2_nlon || !fused) {
        for (int b = 0; b < B; b += Lanes::step) {
            const auto z = mean(b);
            Lanes::store(buf0_re + b, z.re);
            Lanes::store(buf0_im + b, z.im);
        }
        for (int m = 1; m <= ctx.T; ++m) {
            for (int b = 0; b < B; b += Lanes::step) {
                const auto z = signs(m, b);
                const int p = m * B + b, n = (N - m) * B + b;
                Lanes::store(buf0_re + p, z.pos.re);
                Lanes::store(buf0_im + p, z.pos.im);
                Lanes::store(buf0_re + n, z.neg.re);
                Lanes::store(buf0_im + n, z.neg.im);
            }
        }
    }

    // If a final butterfly writes an entire interleaved batch, use the
    // output grid for that single stage instead of copying the scratch.
    const bool direct = B == 4 && ctx.interleaved && N > 4;
    double* out_re = direct ? grid_out + (ctx.nlat - jh0 - B) * N : nullptr;
    double* out_im = direct ? grid_out + jh0 * N : nullptr;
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
        const int q = N / 4;
        const auto load = [&]<bool Active>(int m, int b) noexcept -> Pair {
            if constexpr (!Active) {
                return {{V{}, V{}}, {V{}, V{}}};
            } else if constexpr (fused) {
                return signs(m, b);
            } else {
                return {{Lanes::load(buf0_re + m * B + b), Lanes::load(buf0_im + m * B + b)},
                        {Lanes::load(buf0_re + (N - m) * B + b),
                         Lanes::load(buf0_im + (N - m) * B + b)}};
            }
        };
        // For p in the first quarter, bit j marks the retained mode p+j*q.
        // Elide inactive inputs while preserving the original operation and
        // sign order of the unweighted radix-4 butterfly.
        const auto store = [&]<int Mask>(int p, int b, const Z& x0, const Z& x1, const Z& x2,
                                         const Z& x3) noexcept {
            const int off = p * 4 * B + b;
            const auto put = [&](int j, V re, V im) {
                Lanes::store(buf1_re + off + j * B, re);
                Lanes::store(buf1_im + off + j * B, im);
            };
            if constexpr (Mask == 0 || Mask == 1) {
                for (int j = 0; j < 4; ++j)
                    put(j, x0.re, x0.im);
            } else if constexpr (Mask == 8) {
                put(0, x3.re, x3.im);
                put(1, x3.im, -x3.re);
                put(2, -x3.re, -x3.im);
                put(3, -x3.im, x3.re);
            } else {
                static_assert((Mask & 9) == 9);
                const V t0r = (Mask & 4) ? x0.re + x2.re : x0.re;
                const V t0i = (Mask & 4) ? x0.im + x2.im : x0.im;
                const V t1r = (Mask & 4) ? x0.re - x2.re : x0.re;
                const V t1i = (Mask & 4) ? x0.im - x2.im : x0.im;
                const V t2r = (Mask & 2) ? x1.re + x3.re : x3.re;
                const V t2i = (Mask & 2) ? x1.im + x3.im : x3.im;
                const V t3r = (Mask & 2) ? x1.re - x3.re : -x3.re;
                const V t3i = (Mask & 2) ? x1.im - x3.im : -x3.im;
                put(0, t0r + t2r, t0i + t2i);
                put(1, t1r - t3i, t1i + t3r);
                put(2, t0r - t2r, t0i - t2i);
                put(3, t1r + t3i, t1i - t3r);
            }
        };
        // The mean and the pair at +/-q map to one butterfly at p=0.
        const auto first = [&]<bool Quarter>() noexcept {
            for (int b = 0; b < B; b += Lanes::step) {
                const auto z =
                    fused ? mean(b) : Z{Lanes::load(buf0_re + b), Lanes::load(buf0_im + b)};
                const auto side = load.template operator()<Quarter>(q, b);
                store.template operator()<Quarter ? 11 : 1>(0, b, z, side.pos, Z{}, side.neg);
            }
        };
        // The positive and negative orders needed at p also supply the
        // butterfly at q-p, in reverse order. Compute both in one sweep.
        const auto pairs = [&]<int Mask>(int begin, int end) noexcept {
            constexpr int rev =
                ((Mask & 1) << 3) | ((Mask & 2) << 1) | ((Mask & 4) >> 1) | ((Mask & 8) >> 3);
            for (int p = begin; p < end; ++p) {
                for (int b = 0; b < B; b += Lanes::step) {
                    const auto x0 = load.template operator()<(Mask & 1) != 0>(p, b);
                    const auto x1 = load.template operator()<(Mask & 2) != 0>(q + p, b);
                    const auto x2 = load.template operator()<(Mask & 4) != 0>(2 * q - p, b);
                    const auto x3 = load.template operator()<(Mask & 8) != 0>(q - p, b);
                    store.template operator()<Mask>(p, b, x0.pos, x1.pos, x2.neg, x3.neg);
                    if (p != q - p)
                        store.template operator()<rev>(q - p, b, x3.pos, x2.pos, x1.neg, x0.neg);
                }
            }
        };
        const int end = q / 2 + 1;
        if (ctx.T < q) {
            first.template operator()<false>();
            const int n0 = std::min(ctx.T + 1, end);
            const int n3 = std::min(q - ctx.T, end);
            pairs.template operator()<0b0001>(1, std::min(n0, n3));
            pairs.template operator()<0b0000>(n0, end);
            pairs.template operator()<0b1001>(n3, n0);
        } else {
            first.template operator()<true>();
            const int n1 = std::min(ctx.T - q + 1, end);
            const int n2 = std::min(2 * q - ctx.T, end);
            pairs.template operator()<0b1011>(1, std::min(n1, n2));
            pairs.template operator()<0b1001>(n1, end);
            pairs.template operator()<0b1111>(n2, end);
        }
        fft_stockham_from_s4<true, B>(ctx, buf1_re, buf1_im, buf0_re, buf0_im, out_re, out_im);
    }

    if (ctx.interleaved) {
        if (direct) return;
        std::copy_n(out_re, N * B, grid_out + (ctx.nlat - jh0 - B) * N);
        std::copy_n(out_im, N * B, grid_out + jh0 * N);
        return;
    }
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    if constexpr (B == 4) {
        transpose_latitudes4<false>(out_re, out_im, grid_out + (ctx.nlat - 1 - jh0) * N,
                                    grid_out + jh0 * N, N);
        return;
    }
#endif
    // Scalar fallback for a partial batch or a target without AVX2.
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
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
                        if (nh % 4 == 0) {
                            synth_scalar_batch<NB>(Pe, ne, nh, level_stride, spec_ptrs, rbase,
                                                   sr_base, si_base);
                            synth_scalar_batch<NB>(Po, no, nh, level_stride, spec_ptrs, rbase + 2,
                                                   ar_base, ai_base);
                            return;
                        }
#endif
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
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
                    if (nh % 4 == 0) {
                        double* sym[] = {sur, sui, svr, svi};
                        double* anti[] = {aur, aui, avr, avi};
                        synth_wind_batch<NB>(Pe, He, Po, Ho, ne, no, nh, level_stride, nm, m, rbase,
                                             ctx.inv_lap, vor_base, div_base, sym, anti, c_pack);
                        continue;
                    }
#endif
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
                            const Level4Parity panel[] = {
                                {ctx.P_even, ctx.H_even, eo, ne, {sAr, sAi, sBr, sBi}},
                                {ctx.P_odd, ctx.H_odd, oo, no, {aAr, aAi, aBr, aBi}}};
                            accumulate_curl_div_batch_level4<DoCurl, DoDiv>(
                                panel, nh, N, level_stride, nm, rbase, md, curl_base, div_base, sc);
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
