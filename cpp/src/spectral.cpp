#include "openlbm/spectral.hpp"
#include "omp_bounds.hpp"
#include "openlbm/portability.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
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

namespace openlbm {

namespace {
template <typename Fn>
inline void dispatch_levels_omp(const SpectralTransform& st, int nlev, Fn&& fn) {
    if (nlev <= 0) return;
    const int nthreads = SpectralTransform::active_team_size(nlev, st.num_threads());
    SpectralTransform::TeamScratchLease lease(st, nthreads);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
    {
        SpectralTransform::ScopedWorkerScratch worker_scratch(lease);
        int tid = 0;
        int nthr = 1;
#ifdef _OPENMP
        if (nthreads > 1) {
            tid = omp_get_thread_num();
            nthr = std::max(1, omp_get_num_threads());
        }
#endif
        const int k_base = nlev / nthr;
        const int k_rem = nlev % nthr;
        const int k_begin = tid * k_base + std::min(tid, k_rem);
        const int k_count = k_base + (tid < k_rem ? 1 : 0);
        if (k_count > 0) {
            fn(k_begin, k_count);
        }
    }
}

template <int NB>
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

template <int NB>
inline void gemm_synth_panel_add_impl(const double* OPENLBM_RESTRICT T_table, int count, int nh,
                                      const double* OPENLBM_RESTRICT C, double* OPENLBM_RESTRICT o0,
                                      [[maybe_unused]] double* OPENLBM_RESTRICT o1,
                                      [[maybe_unused]] double* OPENLBM_RESTRICT o2,
                                      [[maybe_unused]] double* OPENLBM_RESTRICT o3) noexcept {
    int jh = 0;
    for (; jh + 4 <= nh; jh += 4) {
        double a00 = o0[jh], a01 = o0[jh + 1], a02 = o0[jh + 2], a03 = o0[jh + 3];
        [[maybe_unused]] double a10 = 0.0, a11 = 0.0, a12 = 0.0, a13 = 0.0;
        [[maybe_unused]] double a20 = 0.0, a21 = 0.0, a22 = 0.0, a23 = 0.0;
        [[maybe_unused]] double a30 = 0.0, a31 = 0.0, a32 = 0.0, a33 = 0.0;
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
        double a0 = o0[jh];
        [[maybe_unused]] double a1 = (NB > 1) ? o1[jh] : 0.0;
        [[maybe_unused]] double a2 = (NB > 2) ? o2[jh] : 0.0;
        [[maybe_unused]] double a3 = (NB > 3) ? o3[jh] : 0.0;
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
    if constexpr (Accumulate) {
        gemm_synth_panel_add_impl<NB>(T_table, count, nh, C, out_base,
                                      (NB > 1) ? (out_base + level_stride) : nullptr,
                                      (NB > 2) ? (out_base + 2 * level_stride) : nullptr,
                                      (NB > 3) ? (out_base + 3 * level_stride) : nullptr);
    } else {
        gemm_synth_panel_impl<NB>(T_table, count, nh, C, out_base,
                                  (NB > 1) ? (out_base + level_stride) : nullptr,
                                  (NB > 2) ? (out_base + 2 * level_stride) : nullptr,
                                  (NB > 3) ? (out_base + 3 * level_stride) : nullptr);
    }
}

#if (defined(__AVX2__) && defined(__FMA__)) || defined(__aarch64__) ||                             \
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
#if defined(__AVX2__) && defined(__FMA__)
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
#if (defined(__AVX2__) && defined(__FMA__)) || defined(__aarch64__) ||                             \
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
#if defined(__AVX2__) && defined(__FMA__)
    if constexpr (NB <= 3) {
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
        for (; jh + 4 <= nh; jh += 4) {
            __m256d a00 = Accumulate ? _mm256_loadu_pd(o0_0 + jh) : _mm256_setzero_pd();
            __m256d a10 = Accumulate ? _mm256_loadu_pd(o1_0 + jh) : _mm256_setzero_pd();
            __m256d a20 = Accumulate ? _mm256_loadu_pd(o2_0 + jh) : _mm256_setzero_pd();
            __m256d a30 = Accumulate ? _mm256_loadu_pd(o3_0 + jh) : _mm256_setzero_pd();
            [[maybe_unused]] __m256d a01 = _mm256_setzero_pd();
            [[maybe_unused]] __m256d a11 = _mm256_setzero_pd();
            [[maybe_unused]] __m256d a21 = _mm256_setzero_pd();
            [[maybe_unused]] __m256d a31 = _mm256_setzero_pd();
            [[maybe_unused]] __m256d a02 = _mm256_setzero_pd();
            [[maybe_unused]] __m256d a12 = _mm256_setzero_pd();
            [[maybe_unused]] __m256d a22 = _mm256_setzero_pd();
            [[maybe_unused]] __m256d a32 = _mm256_setzero_pd();
            if constexpr (Accumulate) {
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
        for (; jh < nh; ++jh) {
            double a00 = Accumulate ? o0_0[jh] : 0.0;
            double a10 = Accumulate ? o1_0[jh] : 0.0;
            double a20 = Accumulate ? o2_0[jh] : 0.0;
            double a30 = Accumulate ? o3_0[jh] : 0.0;
            [[maybe_unused]] double a01 = 0.0, a11 = 0.0, a21 = 0.0, a31 = 0.0;
            [[maybe_unused]] double a02 = 0.0, a12 = 0.0, a22 = 0.0, a32 = 0.0;
            if constexpr (Accumulate) {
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
        return;
    }
#elif defined(__aarch64__)
    if constexpr (NB <= 3) {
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
        for (; jh + 4 <= nh; jh += 4) {
            float64x2_t a00a = Accumulate ? vld1q_f64(o0_0 + jh) : vdupq_n_f64(0.0);
            float64x2_t a00b = Accumulate ? vld1q_f64(o0_0 + jh + 2) : vdupq_n_f64(0.0);
            float64x2_t a10a = Accumulate ? vld1q_f64(o1_0 + jh) : vdupq_n_f64(0.0);
            float64x2_t a10b = Accumulate ? vld1q_f64(o1_0 + jh + 2) : vdupq_n_f64(0.0);
            float64x2_t a20a = Accumulate ? vld1q_f64(o2_0 + jh) : vdupq_n_f64(0.0);
            float64x2_t a20b = Accumulate ? vld1q_f64(o2_0 + jh + 2) : vdupq_n_f64(0.0);
            float64x2_t a30a = Accumulate ? vld1q_f64(o3_0 + jh) : vdupq_n_f64(0.0);
            float64x2_t a30b = Accumulate ? vld1q_f64(o3_0 + jh + 2) : vdupq_n_f64(0.0);
            [[maybe_unused]] float64x2_t a01a = vdupq_n_f64(0.0), a01b = vdupq_n_f64(0.0);
            [[maybe_unused]] float64x2_t a11a = vdupq_n_f64(0.0), a11b = vdupq_n_f64(0.0);
            [[maybe_unused]] float64x2_t a21a = vdupq_n_f64(0.0), a21b = vdupq_n_f64(0.0);
            [[maybe_unused]] float64x2_t a31a = vdupq_n_f64(0.0), a31b = vdupq_n_f64(0.0);
            [[maybe_unused]] float64x2_t a02a = vdupq_n_f64(0.0), a02b = vdupq_n_f64(0.0);
            [[maybe_unused]] float64x2_t a12a = vdupq_n_f64(0.0), a12b = vdupq_n_f64(0.0);
            [[maybe_unused]] float64x2_t a22a = vdupq_n_f64(0.0), a22b = vdupq_n_f64(0.0);
            [[maybe_unused]] float64x2_t a32a = vdupq_n_f64(0.0), a32b = vdupq_n_f64(0.0);
            if constexpr (Accumulate) {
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
        for (; jh < nh; ++jh) {
            double a00 = Accumulate ? o0_0[jh] : 0.0;
            double a10 = Accumulate ? o1_0[jh] : 0.0;
            double a20 = Accumulate ? o2_0[jh] : 0.0;
            double a30 = Accumulate ? o3_0[jh] : 0.0;
            [[maybe_unused]] double a01 = 0.0, a11 = 0.0, a21 = 0.0, a31 = 0.0;
            [[maybe_unused]] double a02 = 0.0, a12 = 0.0, a22 = 0.0, a32 = 0.0;
            if constexpr (Accumulate) {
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
        return;
    }
#elif defined(OPENLBM_HAS_SSE2_PAIR_KERNEL)
    if constexpr (NB <= 2) {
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

        int jh = 0;
        for (; jh + 2 <= nh; jh += 2) {
            __m128d a00 = Accumulate ? _mm_loadu_pd(o0_0 + jh) : _mm_setzero_pd();
            __m128d a10 = Accumulate ? _mm_loadu_pd(o1_0 + jh) : _mm_setzero_pd();
            __m128d a20 = Accumulate ? _mm_loadu_pd(o2_0 + jh) : _mm_setzero_pd();
            __m128d a30 = Accumulate ? _mm_loadu_pd(o3_0 + jh) : _mm_setzero_pd();
            [[maybe_unused]] __m128d a01 = _mm_setzero_pd();
            [[maybe_unused]] __m128d a11 = _mm_setzero_pd();
            [[maybe_unused]] __m128d a21 = _mm_setzero_pd();
            [[maybe_unused]] __m128d a31 = _mm_setzero_pd();
            if constexpr (Accumulate && NB > 1) {
                a01 = _mm_loadu_pd(o0_1 + jh);
                a11 = _mm_loadu_pd(o1_1 + jh);
                a21 = _mm_loadu_pd(o2_1 + jh);
                a31 = _mm_loadu_pd(o3_1 + jh);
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
        for (; jh < nh; ++jh) {
            double a00 = Accumulate ? o0_0[jh] : 0.0;
            double a10 = Accumulate ? o1_0[jh] : 0.0;
            double a20 = Accumulate ? o2_0[jh] : 0.0;
            double a30 = Accumulate ? o3_0[jh] : 0.0;
            [[maybe_unused]] double a01 = 0.0, a11 = 0.0, a21 = 0.0, a31 = 0.0;
            if constexpr (Accumulate && NB > 1) {
                a01 = o0_1[jh];
                a11 = o1_1[jh];
                a21 = o2_1[jh];
                a31 = o3_1[jh];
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
        }
        return;
    }
#endif
    gemm_synth_pair_panel<Accumulate, NB>(T_table, count, nh, C0, C1, out0_base, out1_base,
                                          level_stride);
    gemm_synth_pair_panel<Accumulate, NB>(T_table, count, nh, C2, C3, out2_base, out3_base,
                                          level_stride);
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
        gemm_anal_pair_panel<false, NB>(H, count, nh, 1.0, -1.0, Ar_base, Br_base, level_stride,
                                        c_buf, d_buf);
        for (int i = 0; i < count; ++i) {
            const int n = 2 * i + parity;
            for (int b = 0; b < NB; ++b) {
                const std::size_t off = static_cast<std::size_t>(b) * nm + n;
                curl_spec[off] = c_buf[i * NB + b];
                div_spec[off] = d_buf[i * NB + b];
            }
        }
    } else if constexpr (DoCurl) {
        gemm_anal_panel<false, NB>(H, count, nh, 1.0, Ar_base, level_stride, c_pack);
        for (int i = 0; i < count; ++i) {
            const int n = 2 * i + parity;
            for (int b = 0; b < NB; ++b) {
                curl_spec[static_cast<std::size_t>(b) * nm + n] = c_pack[i * NB + b];
            }
        }
    } else if constexpr (DoDiv) {
        gemm_anal_panel<false, NB>(H, count, nh, -1.0, Br_base, level_stride, c_pack);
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
        gemm_anal_quad_panel<false, NB>(P, count, nh, -md, md, -md, md, pBi, pBr, pAi, pAr,
                                        level_stride, cr_buf, ci_buf, dr_buf, di_buf);
        gemm_anal_quad_panel<true, NB>(H, count, nh, 1.0, 1.0, -1.0, -1.0, hAr, hAi, hBr, hBi,
                                       level_stride, cr_buf, ci_buf, dr_buf, di_buf);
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
        gemm_anal_pair_panel<false, NB>(P, count, nh, -md, md, pBi, pBr, level_stride, cr_buf,
                                        ci_buf);
        gemm_anal_pair_panel<true, NB>(H, count, nh, 1.0, 1.0, hAr, hAi, level_stride, cr_buf,
                                       ci_buf);
        for (int i = 0; i < count; ++i) {
            const int ridx = rbase + 2 * (2 * i + parity);
            for (int b = 0; b < NB; ++b) {
                double* dst = curl_spec + static_cast<std::size_t>(b) * nm + ridx;
                dst[0] = cr_buf[i * NB + b];
                dst[1] = ci_buf[i * NB + b];
            }
        }
    } else if constexpr (DoDiv) {
        gemm_anal_pair_panel<false, NB>(P, count, nh, -md, md, pAi, pAr, level_stride, dr_buf,
                                        di_buf);
        gemm_anal_pair_panel<true, NB>(H, count, nh, -1.0, -1.0, hBr, hBi, level_stride, dr_buf,
                                       di_buf);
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
} // namespace

struct SpectralTransform::ThreadScratch {
    std::vector<double> sA_re, sA_im, aA_re, aA_im; // [kVectorBatch * ((T+1) * nh + 8)]
    std::vector<double> sB_re, sB_im, aB_re, aB_im; // [kVectorBatch * ((T+1) * nh + 8)]
    std::vector<double> fft_buf0_re, fft_buf0_im;   // [nlon * kFftBatch]
    std::vector<double> fft_buf1_re, fft_buf1_im;   // [nlon * kFftBatch]
    std::vector<double> g_sym, g_asym;              // [nh]
    std::vector<double> c_pack;                     // [8 * ((T+2)/2 + 1) * kVectorBatch]
};

namespace {
thread_local const SpectralTransform* tl_bound_spec = nullptr;
thread_local SpectralTransform::ThreadScratch* tl_bound_scratch = nullptr;

inline SpectralTransform::ThreadScratch* get_bound_scratch(const SpectralTransform* self) noexcept {
    if (tl_bound_spec == self && tl_bound_scratch != nullptr) {
        return tl_bound_scratch;
    }
    return nullptr;
}
} // namespace

SpectralTransform::SpectralTransform(const SpectralTransform& other)
    : grid_(other.grid_), T_(other.T_), nlat_(other.nlat_), nh_(other.nh_), nlon_(other.nlon_),
      num_threads_(other.num_threads_), stage_tw_re_(other.stage_tw_re_),
      stage_tw_im_(other.stage_tw_im_), even_offset_(other.even_offset_),
      odd_offset_(other.odd_offset_), even_count_(other.even_count_), odd_count_(other.odd_count_),
      P_even_(other.P_even_), P_odd_(other.P_odd_), H_even_(other.H_even_), H_odd_(other.H_odd_),
      w_half_nh_(other.w_half_nh_), w_vec_nh_(other.w_vec_nh_), inv_a_cos_nh_(other.inv_a_cos_nh_),
      owned_scratch_(), free_scratch_(), scratch_mutex_() {}

SpectralTransform::SpectralTransform(SpectralTransform&& other) noexcept
    : grid_(other.grid_), T_(other.T_), nlat_(other.nlat_), nh_(other.nh_), nlon_(other.nlon_),
      num_threads_(other.num_threads_), stage_tw_re_(std::move(other.stage_tw_re_)),
      stage_tw_im_(std::move(other.stage_tw_im_)), even_offset_(std::move(other.even_offset_)),
      odd_offset_(std::move(other.odd_offset_)), even_count_(std::move(other.even_count_)),
      odd_count_(std::move(other.odd_count_)), P_even_(std::move(other.P_even_)),
      P_odd_(std::move(other.P_odd_)), H_even_(std::move(other.H_even_)),
      H_odd_(std::move(other.H_odd_)), w_half_nh_(std::move(other.w_half_nh_)),
      w_vec_nh_(std::move(other.w_vec_nh_)), inv_a_cos_nh_(std::move(other.inv_a_cos_nh_)),
      owned_scratch_(), free_scratch_(), scratch_mutex_() {}

SpectralTransform::~SpectralTransform() = default;

int SpectralTransform::active_team_size(int work_items, int requested_threads) noexcept {
#ifdef _OPENMP
    if (omp_in_parallel()) {
        return 1;
    }
    int max_t = detail::omp_capped_team_size(requested_threads);
    if (work_items > 0 && work_items < max_t) {
        return work_items;
    }
    return max_t;
#else
    (void)work_items;
    (void)requested_threads;
    return 1;
#endif
}

void SpectralTransform::init_scratch(ThreadScratch& sc) const {
    const std::size_t level_stride =
        static_cast<std::size_t>(T_ + 1) * static_cast<std::size_t>(nh_) + 8;
    const std::size_t panel_sz = static_cast<std::size_t>(kVectorBatch) * level_stride;
    sc.sA_re.assign(panel_sz, 0.0);
    sc.sA_im.assign(panel_sz, 0.0);
    sc.aA_re.assign(panel_sz, 0.0);
    sc.aA_im.assign(panel_sz, 0.0);
    sc.sB_re.assign(panel_sz, 0.0);
    sc.sB_im.assign(panel_sz, 0.0);
    sc.aB_re.assign(panel_sz, 0.0);
    sc.aB_im.assign(panel_sz, 0.0);
    const std::size_t fft_buf_sz =
        static_cast<std::size_t>(nlon_) * static_cast<std::size_t>(kFftBatch);
    sc.fft_buf0_re.assign(fft_buf_sz, 0.0);
    sc.fft_buf0_im.assign(fft_buf_sz, 0.0);
    sc.fft_buf1_re.assign(fft_buf_sz, 0.0);
    sc.fft_buf1_im.assign(fft_buf_sz, 0.0);
    sc.g_sym.assign(static_cast<std::size_t>(nh_), 0.0);
    sc.g_asym.assign(static_cast<std::size_t>(nh_), 0.0);
    const std::size_t max_modes_per_parity = static_cast<std::size_t>((T_ + 2) / 2 + 1);
    sc.c_pack.assign(8U * max_modes_per_parity * static_cast<std::size_t>(kVectorBatch), 0.0);
}

void SpectralTransform::ensure_scratch_capacity(int num_threads) const {
    if (num_threads <= 0) {
        return;
    }
    const std::size_t target = static_cast<std::size_t>(num_threads);
    std::size_t current = 0;
    {
        std::lock_guard<std::mutex> lock(scratch_mutex_);
        current = owned_scratch_.size();
    }
    if (current >= target) {
        return;
    }

    // Stage all newly required slots outside scratch_mutex_ so std::bad_alloc
    // leaves owned_scratch_, free_scratch_, and memory_bytes() completely unchanged.
    const std::size_t to_stage = target - current;
    std::vector<std::unique_ptr<ThreadScratch>> staged;
    staged.reserve(to_stage);
    for (std::size_t i = 0; i < to_stage; ++i) {
        auto ptr = std::make_unique<ThreadScratch>();
        init_scratch(*ptr);
        staged.push_back(std::move(ptr));
    }

    {
        std::lock_guard<std::mutex> lock(scratch_mutex_);
        if (owned_scratch_.size() >= target) {
            return;
        }
        const std::size_t still_needed = std::min(target - owned_scratch_.size(), staged.size());
        const std::size_t new_total = owned_scratch_.size() + still_needed;
        // Pre-reserve both vectors before mutating either so commit is noexcept.
        owned_scratch_.reserve(new_total);
        free_scratch_.reserve(new_total);
        for (std::size_t i = 0; i < still_needed; ++i) {
            ThreadScratch* raw = staged[i].get();
            owned_scratch_.push_back(std::move(staged[i]));
            free_scratch_.push_back(raw);
        }
    }
}

SpectralTransform::TeamScratchLease::TeamScratchLease(const SpectralTransform& spec, int num_slots)
    : spec_(&spec) {
    if (num_slots <= 0) {
        return;
    }
    const std::size_t count = static_cast<std::size_t>(num_slots);
    if (count > kInlineSlots) {
        heap_slots_.resize(count, nullptr);
    }
    ThreadScratch** slots = slot_data();

    try {
        // 1. Pop up to `count` idle slots from the pool.
        {
            std::lock_guard<std::mutex> lock(spec_->scratch_mutex_);
            while (!spec_->free_scratch_.empty() && num_slots_ < count) {
                slots[num_slots_++] = spec_->free_scratch_.back();
                spec_->free_scratch_.pop_back();
            }
        }

        // 2. Allocate any remaining slots needed for this active team (outside mutex).
        while (num_slots_ < count) {
            auto ptr = std::make_unique<ThreadScratch>();
            spec_->init_scratch(*ptr);
            ThreadScratch* raw = ptr.get();
            {
                std::lock_guard<std::mutex> lock(spec_->scratch_mutex_);
                // Ensure free_scratch_ can always accept all owned slots without allocating in
                // release().
                spec_->free_scratch_.reserve(spec_->owned_scratch_.size() + 1);
                spec_->owned_scratch_.push_back(std::move(ptr));
            }
            slots[num_slots_++] = raw;
        }
    } catch (...) {
        release();
        throw;
    }
}

SpectralTransform::TeamScratchLease::~TeamScratchLease() noexcept {
    release();
}

SpectralTransform::TeamScratchLease::TeamScratchLease(TeamScratchLease&& other) noexcept
    : spec_(other.spec_), num_slots_(other.num_slots_), heap_slots_(std::move(other.heap_slots_)) {
    if (heap_slots_.empty()) {
        for (std::size_t i = 0; i < num_slots_; ++i) {
            inline_slots_[i] = other.inline_slots_[i];
            other.inline_slots_[i] = nullptr;
        }
    }
    other.spec_ = nullptr;
    other.num_slots_ = 0;
    other.heap_slots_.clear();
}

SpectralTransform::TeamScratchLease&
SpectralTransform::TeamScratchLease::operator=(TeamScratchLease&& other) noexcept {
    if (this != &other) {
        release();
        spec_ = other.spec_;
        num_slots_ = other.num_slots_;
        heap_slots_ = std::move(other.heap_slots_);
        if (heap_slots_.empty()) {
            for (std::size_t i = 0; i < num_slots_; ++i) {
                inline_slots_[i] = other.inline_slots_[i];
                other.inline_slots_[i] = nullptr;
            }
        }
        other.spec_ = nullptr;
        other.num_slots_ = 0;
        other.heap_slots_.clear();
    }
    return *this;
}

void SpectralTransform::TeamScratchLease::release() noexcept {
    if (spec_ == nullptr || num_slots_ == 0) {
        num_slots_ = 0;
        heap_slots_.clear();
        spec_ = nullptr;
        return;
    }
    ThreadScratch* const* slots = slot_data();
    try {
        std::lock_guard<std::mutex> lock(spec_->scratch_mutex_);
        for (std::size_t i = 0; i < num_slots_; ++i) {
            spec_->free_scratch_.push_back(slots[i]);
        }
    } catch (...) {
        // free_scratch_ capacity is pre-reserved to >= owned_scratch_.size()
    }
    num_slots_ = 0;
    heap_slots_.clear();
    spec_ = nullptr;
}

SpectralTransform::ThreadScratch&
SpectralTransform::TeamScratchLease::for_current_thread() const noexcept {
    std::size_t idx = 0;
#ifdef _OPENMP
    if (num_slots_ > 1) {
        const int tid = omp_get_thread_num();
        if (tid > 0 && static_cast<std::size_t>(tid) < num_slots_) {
            idx = static_cast<std::size_t>(tid);
        }
    }
#endif
    return *slot_data()[idx];
}

SpectralTransform::ScopedWorkerScratch::ScopedWorkerScratch(const TeamScratchLease& lease) noexcept
    : prev_spec_(tl_bound_spec), prev_scratch_(tl_bound_scratch) {
    if (lease.spec_ != nullptr && lease.num_slots_ > 0) {
        tl_bound_spec = lease.spec_;
        tl_bound_scratch = &lease.for_current_thread();
    }
}

SpectralTransform::ScopedWorkerScratch::~ScopedWorkerScratch() noexcept {
    tl_bound_spec = prev_spec_;
    tl_bound_scratch = prev_scratch_;
}

SpectralTransform::SpectralTransform(const Grid& grid, int num_threads)
    : grid_(grid), T_(grid.T), nlat_(grid.nlat), nh_(grid.nlat / 2), nlon_(grid.nlon),
      num_threads_(num_threads > 0 ? detail::omp_capped_team_size(num_threads) : 0) {
    if (nlon_ < 4 || !std::has_single_bit(static_cast<unsigned int>(nlon_))) {
        throw std::invalid_argument("nlon must be a power of 2 >= 4");
    }

    // Stage-packed unit-stride twiddle tables for Stockham mixed radix-4 / radix-2 FFT.
    // Stage s=1 (radix-4) is twiddle-free (all twiddles are 1).
    // Each subsequent radix-4 stage s >= 4 (4*s <= nlon) packs 3*s twiddles contiguously:
    //   [W_{4s}^k, W_{4s}^{2k}, W_{4s}^{3k}] for k = 0..s-1.
    // For odd log2(nlon), a final radix-2 stage (s = nlon/2) appends s twiddles W_N^k.
    std::size_t total_tw = 0;
    int s_tw = 4;
    while (s_tw * 4 <= nlon_) {
        total_tw += static_cast<std::size_t>(3 * s_tw);
        s_tw *= 4;
    }
    if (s_tw < nlon_) {
        total_tw += static_cast<std::size_t>(s_tw);
    }
    stage_tw_re_.resize(total_tw);
    stage_tw_im_.resize(total_tw);

    std::size_t tw_pos = 0;
    int s = 4;
    while (s * 4 <= nlon_) {
        const double inv_4s = -2.0 * std::numbers::pi / static_cast<double>(4 * s);
        for (int k = 0; k < s; ++k) {
            const double ang1 = inv_4s * static_cast<double>(k);
            const double ang2 = inv_4s * static_cast<double>(2 * k);
            const double ang3 = inv_4s * static_cast<double>(3 * k);
            stage_tw_re_[tw_pos] = std::cos(ang1);
            stage_tw_im_[tw_pos] = std::sin(ang1);
            ++tw_pos;
            stage_tw_re_[tw_pos] = std::cos(ang2);
            stage_tw_im_[tw_pos] = std::sin(ang2);
            ++tw_pos;
            stage_tw_re_[tw_pos] = std::cos(ang3);
            stage_tw_im_[tw_pos] = std::sin(ang3);
            ++tw_pos;
        }
        s *= 4;
    }
    if (s < nlon_) {
        // Final radix-2 stage with s = nlon / 2
        const double inv_n = -2.0 * std::numbers::pi / static_cast<double>(nlon_);
        for (int k = 0; k < s; ++k) {
            const double ang = inv_n * static_cast<double>(k);
            stage_tw_re_[tw_pos] = std::cos(ang);
            stage_tw_im_[tw_pos] = std::sin(ang);
            ++tw_pos;
        }
    }

    // NH quadrature weights & geometric factors (jh = 0..nh-1 -> jn = nlat - 1 - jh)
    const double inv_a = 1.0 / grid_.radius;
    w_half_nh_.resize(static_cast<std::size_t>(nh_));
    w_vec_nh_.resize(static_cast<std::size_t>(nh_));
    inv_a_cos_nh_.resize(static_cast<std::size_t>(nh_));
    for (int jh = 0; jh < nh_; ++jh) {
        const std::size_t jhu = static_cast<std::size_t>(jh);
        const int jn = nlat_ - 1 - jh;
        const double wh = 0.5 * grid_.weights[static_cast<std::size_t>(jn)];
        const double ic = 1.0 / grid_.coslat[static_cast<std::size_t>(jn)];
        w_half_nh_[jhu] = wh;
        inv_a_cos_nh_[jhu] = inv_a * ic;
        w_vec_nh_[jhu] = wh * inv_a * ic;
    }

    // Mode offsets for even (n - m even) and odd (n - m odd) Legendre tables
    even_offset_.assign(static_cast<std::size_t>(T_ + 2), 0);
    odd_offset_.assign(static_cast<std::size_t>(T_ + 2), 0);
    even_count_.assign(static_cast<std::size_t>(T_ + 1), 0);
    odd_count_.assign(static_cast<std::size_t>(T_ + 1), 0);

    int e_tot = 0;
    int o_tot = 0;
    for (int m = 0; m <= T_; ++m) {
        even_offset_[static_cast<std::size_t>(m)] = e_tot;
        odd_offset_[static_cast<std::size_t>(m)] = o_tot;
        const int cnt = T_ - m + 1;
        const int ne = (cnt + 1) / 2;
        const int no = cnt / 2;
        even_count_[static_cast<std::size_t>(m)] = ne;
        odd_count_[static_cast<std::size_t>(m)] = no;
        e_tot += ne;
        o_tot += no;
    }
    even_offset_[static_cast<std::size_t>(T_ + 1)] = e_tot;
    odd_offset_[static_cast<std::size_t>(T_ + 1)] = o_tot;

    P_even_.assign(static_cast<std::size_t>(e_tot) * static_cast<std::size_t>(nh_), 0.0);
    P_odd_.assign(static_cast<std::size_t>(o_tot) * static_cast<std::size_t>(nh_), 0.0);
    H_even_.assign(static_cast<std::size_t>(e_tot) * static_cast<std::size_t>(nh_), 0.0);
    H_odd_.assign(static_cast<std::size_t>(o_tot) * static_cast<std::size_t>(nh_), 0.0);

    // Precompute orthonormal associated Legendre polynomials P_n^m(mu) and
    // H_n^m(mu) = (1 - mu^2) dP_n^m/dmu on NH Gaussian latitudes.
    std::vector<double> P_col(static_cast<std::size_t>(T_ + 2), 0.0);
    for (int jh = 0; jh < nh_; ++jh) {
        const int jn = nlat_ - 1 - jh;
        const double mu = grid_.mu[static_cast<std::size_t>(jn)];
        const double cos_phi = grid_.coslat[static_cast<std::size_t>(jn)];

        double pmm = 1.0; // P_0^0 = 1
        for (int m = 0; m <= T_; ++m) {
            if (m > 0) {
                pmm *= std::sqrt(static_cast<double>(2 * m + 1) / static_cast<double>(2 * m)) *
                       cos_phi;
            }
            P_col[static_cast<std::size_t>(m)] = pmm;
            if (m + 1 <= T_ + 1) {
                P_col[static_cast<std::size_t>(m + 1)] = (mu * pmm) / grid_.eps(m, m + 1);
            }
            for (int n = m + 2; n <= T_ + 1; ++n) {
                const double e_n = grid_.eps(m, n);
                const double e_nm1 = grid_.eps(m, n - 1);
                P_col[static_cast<std::size_t>(n)] =
                    (mu * P_col[static_cast<std::size_t>(n - 1)] -
                     e_nm1 * P_col[static_cast<std::size_t>(n - 2)]) /
                    e_n;
            }

            const int eo = even_offset_[static_cast<std::size_t>(m)];
            const int oo = odd_offset_[static_cast<std::size_t>(m)];
            for (int n = m; n <= T_; ++n) {
                const double p_nm = P_col[static_cast<std::size_t>(n)];
                const double e_np1 = grid_.eps(m, n + 1);
                const double e_n = grid_.eps(m, n);
                const double p_prev = (n > m) ? P_col[static_cast<std::size_t>(n - 1)] : 0.0;
                const double p_next = P_col[static_cast<std::size_t>(n + 1)];
                const double h_nm = static_cast<double>(n + 1) * e_n * p_prev -
                                    static_cast<double>(n) * e_np1 * p_next;

                const int diff = n - m;
                if ((diff & 1) == 0) {
                    const std::size_t idx =
                        static_cast<std::size_t>(eo + (diff >> 1)) * static_cast<std::size_t>(nh_) +
                        jh;
                    P_even_[idx] = p_nm;
                    H_even_[idx] = h_nm;
                } else {
                    const std::size_t idx =
                        static_cast<std::size_t>(oo + (diff >> 1)) * static_cast<std::size_t>(nh_) +
                        jh;
                    P_odd_[idx] = p_nm;
                    H_odd_[idx] = h_nm;
                }
            }
        }
    }

    // Per-worker scratch slots are allocated lazily on the calling thread via
    // TeamScratchLease before each active transform/team, avoiding eager allocation
    // for idle/unused visible CPUs and preventing allocations inside OpenMP workers.
}

namespace {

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

} // namespace

template <bool Inverse, int B>
void SpectralTransform::fft_stockham_from_s4(double* OPENLBM_RESTRICT in_re,
                                             double* OPENLBM_RESTRICT in_im,
                                             double* OPENLBM_RESTRICT alt_re,
                                             double* OPENLBM_RESTRICT alt_im, double*& out_re,
                                             double*& out_im) const noexcept {
    const int N = nlon_;
    const std::size_t q_stride4 = static_cast<std::size_t>(N >> 2) * static_cast<std::size_t>(B);
    const std::size_t q_stride2 = static_cast<std::size_t>(N >> 1) * static_cast<std::size_t>(B);
    const double* OPENLBM_RESTRICT tw_r = stage_tw_re_.data();
    const double* OPENLBM_RESTRICT tw_i = stage_tw_im_.data();

    double* OPENLBM_RESTRICT src_re = in_re;
    double* OPENLBM_RESTRICT src_im = in_im;
    double* OPENLBM_RESTRICT dst_re = alt_re;
    double* OPENLBM_RESTRICT dst_im = alt_im;

    // Restrict forward final radix-4 pruning to sparse inactive-band regimes (4 * T_ < N,
    // i.e., T_ < s = N / 4, where >50% of output bins are inactive). Dense grids (4 * T_ >= N,
    // e.g., T85/N256, T21/N64) execute the established full radix-4 loop directly with zero
    // added branches or call overhead.
    const int r4_end = (!Inverse && 4 * T_ < N) ? (N - 1) : N;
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
            fwd_final_r4_stage<B>(T_, s, q_stride4, tw_r, tw_i, src_re, src_im, dst_re, dst_im);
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
            if (2 * T_ + 1 < N) {
                // Forward callers only read output bins 0..T_ (d0) and N - T_..N - 1 (d1).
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

                const int k_d0_end = T_ + 1;
                const int k_d1_beg = s - T_;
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

template <int B>
void SpectralTransform::fft_forward_batch(int jh0, const double* OPENLBM_RESTRICT weights,
                                          double inv_n, const double* OPENLBM_RESTRICT grid_in,
                                          ThreadScratch& sc, double* OPENLBM_RESTRICT s_re,
                                          double* OPENLBM_RESTRICT s_im,
                                          double* OPENLBM_RESTRICT a_re,
                                          double* OPENLBM_RESTRICT a_im) const noexcept {
    const int N = nlon_;
    const int nh = nh_;
    const int q0 = N >> 2;
    const int q2 = q0 * 2;
    const int q3 = q0 * 3;

    double* OPENLBM_RESTRICT buf0_re = sc.fft_buf0_re.data();
    double* OPENLBM_RESTRICT buf0_im = sc.fft_buf0_im.data();
    double* OPENLBM_RESTRICT buf1_re = sc.fft_buf1_re.data();
    double* OPENLBM_RESTRICT buf1_im = sc.fft_buf1_im.data();

    // Fused load + twiddle-free Stockham radix-4 Stage 0 (s = 1 -> s = 4)
    for (int b = 0; b < B; ++b) {
        const int jh = jh0 + b;
        const int jn = nlat_ - 1 - jh;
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

            const std::size_t base = static_cast<std::size_t>(p * 4) * static_cast<std::size_t>(B) +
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

    double* out_re = nullptr;
    double* out_im = nullptr;
    fft_stockham_from_s4<false, B>(buf0_re, buf0_im, buf1_re, buf1_im, out_re, out_im);

    double w05_batch[B];
    for (int b = 0; b < B; ++b) {
        const double w = weights[jh0 + b] * inv_n;
        w05_batch[b] = 0.5 * w;
        const double r0 = out_re[b];
        const double i0 = out_im[b];
        s_re[jh0 + b] = w * (r0 + i0);
        a_re[jh0 + b] = w * (r0 - i0);
    }

    for (int m = 1; m <= T_; ++m) {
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

void SpectralTransform::fft_forward_grid(const double* OPENLBM_RESTRICT grid_in,
                                         const double* OPENLBM_RESTRICT weights, double inv_n,
                                         ThreadScratch& sc, double* OPENLBM_RESTRICT s_re,
                                         double* OPENLBM_RESTRICT s_im,
                                         double* OPENLBM_RESTRICT a_re,
                                         double* OPENLBM_RESTRICT a_im) const noexcept {
    int jh = 0;
    for (; jh + kFftBatch <= nh_; jh += kFftBatch) {
        fft_forward_batch<kFftBatch>(jh, weights, inv_n, grid_in, sc, s_re, s_im, a_re, a_im);
    }
    int rem = nh_ - jh;
    if constexpr (kFftBatch >= 8) {
        if (rem >= 4) {
            fft_forward_batch<4>(jh, weights, inv_n, grid_in, sc, s_re, s_im, a_re, a_im);
            jh += 4;
            rem -= 4;
        }
    }
    if (rem >= 2) {
        fft_forward_batch<2>(jh, weights, inv_n, grid_in, sc, s_re, s_im, a_re, a_im);
        jh += 2;
        rem -= 2;
    }
    if (rem == 1) {
        fft_forward_batch<1>(jh, weights, inv_n, grid_in, sc, s_re, s_im, a_re, a_im);
    }
}

template <bool Scaled, int B>
void SpectralTransform::fft_inverse_batch(int jh0,
                                          [[maybe_unused]] const double* OPENLBM_RESTRICT scale,
                                          const double* OPENLBM_RESTRICT s_re,
                                          const double* OPENLBM_RESTRICT s_im,
                                          const double* OPENLBM_RESTRICT a_re,
                                          const double* OPENLBM_RESTRICT a_im, ThreadScratch& sc,
                                          double* OPENLBM_RESTRICT grid_out) const noexcept {
    const int N = nlon_;
    const int nh = nh_;
    double* OPENLBM_RESTRICT buf0_re = sc.fft_buf0_re.data();
    double* OPENLBM_RESTRICT buf0_im = sc.fft_buf0_im.data();
    double* OPENLBM_RESTRICT buf1_re = sc.fft_buf1_re.data();
    double* OPENLBM_RESTRICT buf1_im = sc.fft_buf1_im.data();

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

    for (int m = 1; m <= T_; ++m) {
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

    // Twiddle-free Stockham radix-4 Stage 0 (s = 1 -> s = 4, Inverse = true).
    // Active inputs are restricted to m in [0, T_] U [N - T_, N - 1]; when 2*T_ + 1 < N,
    // partitioning p in [0, q0) by active input subset skips the inactive zero band
    // [T_ + 1, N - T_ - 1] completely without needing to zero-fill buf0.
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

    if (2 * T_ + 1 < N) {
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

        if (T_ < q0) {
            const int p_a0_end = T_ + 1;
            const int p_a3_beg = q0 - T_;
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
            const int p_a1_end = T_ - q0 + 1;
            const int p_a2_beg = 2 * q0 - T_;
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

    double* out_re = nullptr;
    double* out_im = nullptr;
    fft_stockham_from_s4<true, B>(buf1_re, buf1_im, buf0_re, buf0_im, out_re, out_im);

    // Scatter transposed batch lanes to NH and SH grid rows
    for (int b = 0; b < B; ++b) {
        const int jh = jh0 + b;
        const int jn = nlat_ - 1 - jh;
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
void SpectralTransform::fft_inverse_grid(const double* OPENLBM_RESTRICT scale,
                                         const double* OPENLBM_RESTRICT s_re,
                                         const double* OPENLBM_RESTRICT s_im,
                                         const double* OPENLBM_RESTRICT a_re,
                                         const double* OPENLBM_RESTRICT a_im, ThreadScratch& sc,
                                         double* OPENLBM_RESTRICT grid_out) const noexcept {
    int jh = 0;
    for (; jh + kFftBatch <= nh_; jh += kFftBatch) {
        fft_inverse_batch<Scaled, kFftBatch>(jh, scale, s_re, s_im, a_re, a_im, sc, grid_out);
    }
    int rem = nh_ - jh;
    if constexpr (kFftBatch >= 8) {
        if (rem >= 4) {
            fft_inverse_batch<Scaled, 4>(jh, scale, s_re, s_im, a_re, a_im, sc, grid_out);
            jh += 4;
            rem -= 4;
        }
    }
    if (rem >= 2) {
        fft_inverse_batch<Scaled, 2>(jh, scale, s_re, s_im, a_re, a_im, sc, grid_out);
        jh += 2;
        rem -= 2;
    }
    if (rem == 1) {
        fft_inverse_batch<Scaled, 1>(jh, scale, s_re, s_im, a_re, a_im, sc, grid_out);
    }
}

void SpectralTransform::g2s_2d(const double* OPENLBM_RESTRICT grid_in,
                               double* OPENLBM_RESTRICT spec_out) const {
    if (ThreadScratch* bound = get_bound_scratch(this)) {
        g2s_2d_impl(grid_in, spec_out, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1);
    g2s_2d_impl(grid_in, spec_out, lease.for_current_thread());
}

void SpectralTransform::g2s_2d_impl(const double* OPENLBM_RESTRICT grid_in,
                                    double* OPENLBM_RESTRICT spec_out,
                                    ThreadScratch& sc) const noexcept {
    const int N = nlon_;
    const int nh = nh_;
    const double inv_n = 1.0 / static_cast<double>(N);

    double* OPENLBM_RESTRICT s_re = sc.sA_re.data();
    double* OPENLBM_RESTRICT s_im = sc.sA_im.data();
    double* OPENLBM_RESTRICT a_re = sc.aA_re.data();
    double* OPENLBM_RESTRICT a_im = sc.aA_im.data();

    // Batched NH+SH forward FFT -> directly populate weighted symmetric/antisymmetric arrays [m *
    // nh + jh]
    fft_forward_grid(grid_in, w_half_nh_.data(), inv_n, sc, s_re, s_im, a_re, a_im);

    // Legendre integration (unit-stride over jh = 0..nh-1 for NEON SIMD)
    for (int m = 0; m <= T_; ++m) {
        const int eo = even_offset_[static_cast<std::size_t>(m)];
        const int oo = odd_offset_[static_cast<std::size_t>(m)];
        const int ne = even_count_[static_cast<std::size_t>(m)];
        const int no = odd_count_[static_cast<std::size_t>(m)];
        const std::size_t moff = static_cast<std::size_t>(m) * nh;

        const double* OPENLBM_RESTRICT sr = s_re + moff;
        const double* OPENLBM_RESTRICT ar = a_re + moff;

        if (m == 0) {
            for (int ie = 0; ie < ne; ++ie) {
                const double* OPENLBM_RESTRICT P =
                    P_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                double s = 0.0;
                for (int jh = 0; jh < nh; ++jh) {
                    s += P[jh] * sr[jh];
                }
                spec_out[2 * ie] = s;
            }
            for (int io = 0; io < no; ++io) {
                const double* OPENLBM_RESTRICT P =
                    P_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                double s = 0.0;
                for (int jh = 0; jh < nh; ++jh) {
                    s += P[jh] * ar[jh];
                }
                spec_out[2 * io + 1] = s;
            }
        } else {
            const double* OPENLBM_RESTRICT si = s_im + moff;
            const double* OPENLBM_RESTRICT ai = a_im + moff;
            const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
            for (int ie = 0; ie < ne; ++ie) {
                const double* OPENLBM_RESTRICT P =
                    P_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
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
                    P_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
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

void SpectralTransform::s2g_2d(const double* OPENLBM_RESTRICT spec_in,
                               double* OPENLBM_RESTRICT grid_out) const {
    if (ThreadScratch* bound = get_bound_scratch(this)) {
        s2g_2d_impl(spec_in, grid_out, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1);
    s2g_2d_impl(spec_in, grid_out, lease.for_current_thread());
}

void SpectralTransform::s2g_2d_impl(const double* OPENLBM_RESTRICT spec_in,
                                    double* OPENLBM_RESTRICT grid_out,
                                    ThreadScratch& sc) const noexcept {
    const int nh = nh_;

    double* OPENLBM_RESTRICT s_re = sc.sA_re.data();
    double* OPENLBM_RESTRICT s_im = sc.sA_im.data();
    double* OPENLBM_RESTRICT a_re = sc.aA_re.data();
    double* OPENLBM_RESTRICT a_im = sc.aA_im.data();

    for (int m = 0; m <= T_; ++m) {
        const int eo = even_offset_[static_cast<std::size_t>(m)];
        const int oo = odd_offset_[static_cast<std::size_t>(m)];
        const int ne = even_count_[static_cast<std::size_t>(m)];
        const int no = odd_count_[static_cast<std::size_t>(m)];
        const std::size_t moff = static_cast<std::size_t>(m) * nh;

        double* OPENLBM_RESTRICT sr = s_re + moff;
        double* OPENLBM_RESTRICT ar = a_re + moff;
        std::fill_n(sr, static_cast<std::size_t>(nh), 0.0);
        std::fill_n(ar, static_cast<std::size_t>(nh), 0.0);

        if (m == 0) {
            for (int ie = 0; ie < ne; ++ie) {
                const double c = spec_in[2 * ie];
                const double* OPENLBM_RESTRICT P =
                    P_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                for (int jh = 0; jh < nh; ++jh) {
                    sr[jh] += c * P[jh];
                }
            }
            for (int io = 0; io < no; ++io) {
                const double c = spec_in[2 * io + 1];
                const double* OPENLBM_RESTRICT P =
                    P_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                for (int jh = 0; jh < nh; ++jh) {
                    ar[jh] += c * P[jh];
                }
            }
        } else {
            double* OPENLBM_RESTRICT si = s_im + moff;
            double* OPENLBM_RESTRICT ai = a_im + moff;
            std::fill_n(si, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(ai, static_cast<std::size_t>(nh), 0.0);
            const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];

            for (int ie = 0; ie < ne; ++ie) {
                const int ridx = rbase + 2 * (2 * ie);
                const double cr = spec_in[ridx];
                const double ci = spec_in[ridx + 1];
                const double* OPENLBM_RESTRICT P =
                    P_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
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
                    P_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                for (int jh = 0; jh < nh; ++jh) {
                    const double p = P[jh];
                    ar[jh] += cr * p;
                    ai[jh] += ci * p;
                }
            }
        }
    }

    fft_inverse_grid<false>(nullptr, s_re, s_im, a_re, a_im, sc, grid_out);
}

void SpectralTransform::g2s_batch(const double* grid_in, double* spec_out, int nlev,
                                  std::size_t grid_stride) const {
    if (nlev <= 0) return;
    if (nlev == 1) {
        g2s_2d(grid_in, spec_out);
        return;
    }
    if (ThreadScratch* bound = get_bound_scratch(this)) {
        g2s_batch_impl(grid_in, spec_out, nlev, grid_stride, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1);
    g2s_batch_impl(grid_in, spec_out, nlev, grid_stride, lease.for_current_thread());
}

void SpectralTransform::g2s_batch_multi(const double* const* grid_in, double* const* spec_out,
                                        int nfields, int nlev, std::size_t grid_stride) const {
    if (nfields <= 0 || nlev <= 0 || !grid_in || !spec_out) return;
    const std::size_t total =
        checked_mul_size(static_cast<std::size_t>(nfields), static_cast<std::size_t>(nlev),
                         "g2s_batch_multi nfields * nlev");
    if (total == 1) {
        g2s_2d(grid_in[0], spec_out[0]);
        return;
    }
    if (ThreadScratch* bound = get_bound_scratch(this)) {
        g2s_batch_multi_impl(grid_in, spec_out, nfields, nlev, grid_stride, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1);
    g2s_batch_multi_impl(grid_in, spec_out, nfields, nlev, grid_stride, lease.for_current_thread());
}

void SpectralTransform::g2s_batch_impl(const double* grid_in, double* spec_out, int nlev,
                                       std::size_t grid_stride, ThreadScratch& sc) const noexcept {
    g2s_batch_multi_impl(&grid_in, &spec_out, 1, nlev, grid_stride, sc);
}

void SpectralTransform::g2s_batch_multi_impl(const double* const* grid_in, double* const* spec_out,
                                             int nfields, int nlev, std::size_t grid_stride,
                                             ThreadScratch& sc) const noexcept {
    if (nfields <= 0 || nlev <= 0 || !grid_in || !spec_out) return;
    const std::size_t nf = static_cast<std::size_t>(nfields);
    const std::size_t nl = static_cast<std::size_t>(nlev);
    if (nf > std::numeric_limits<std::size_t>::max() / nl) return;
    const std::size_t total = nf * nl;
    if (total == 1) {
        g2s_2d_impl(grid_in[0], spec_out[0], sc);
        return;
    }
    const int N = nlon_;
    const int nh = nh_;
    const double inv_n = 1.0 / static_cast<double>(N);
    const std::size_t gstride =
        (grid_stride != 0) ? grid_stride
                           : (static_cast<std::size_t>(nlat_) * static_cast<std::size_t>(N));
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const std::size_t level_stride =
        static_cast<std::size_t>(T_ + 1) * static_cast<std::size_t>(nh) + 8;

    double* sA_re = sc.sA_re.data();
    double* sA_im = sc.sA_im.data();
    double* aA_re = sc.aA_re.data();
    double* aA_im = sc.aA_im.data();
    double* sB_re = sc.sB_re.data();
    double* sB_im = sc.sB_im.data();
    double* aB_re = sc.aB_re.data();
    double* aB_im = sc.aB_im.data();
    double* c_pack = sc.c_pack.data();

    for (std::size_t idx0 = 0; idx0 < total;) {
        const int nb = choose_scalar_chunk(total - idx0);
        const int nb0 = split_scalar_chunk(nb);
        const int nb1 = nb - nb0;

        double* spec0[kVectorBatch] = {};
        double* spec1[kVectorBatch] = {};

        // Batched Stockham forward FFTs into cache-compact level-major padded panel buffers
        for (int b = 0; b < nb0; ++b) {
            const std::size_t idx = idx0 + static_cast<std::size_t>(b);
            const std::size_t f = idx / nl;
            const std::size_t k = idx - f * nl;
            spec0[b] = spec_out[f] + k * nm;
            const double* gk = grid_in[f] + k * gstride;
            const std::size_t boff = static_cast<std::size_t>(b) * level_stride;
            fft_forward_grid(gk, w_half_nh_.data(), inv_n, sc, sA_re + boff, sA_im + boff,
                             aA_re + boff, aA_im + boff);
        }
        for (int b = 0; b < nb1; ++b) {
            const std::size_t idx = idx0 + static_cast<std::size_t>(nb0 + b);
            const std::size_t f = idx / nl;
            const std::size_t k = idx - f * nl;
            spec1[b] = spec_out[f] + k * nm;
            const double* gk = grid_in[f] + k * gstride;
            const std::size_t boff = static_cast<std::size_t>(b) * level_stride;
            fft_forward_grid(gk, w_half_nh_.data(), inv_n, sc, sB_re + boff, sB_im + boff,
                             aB_re + boff, aB_im + boff);
        }

        // Batched Legendre integration: 2x4 register-blocked GEMM per wavenumber m
        for (int m = 0; m <= T_; ++m) {
            const int eo = even_offset_[static_cast<std::size_t>(m)];
            const int oo = odd_offset_[static_cast<std::size_t>(m)];
            const int ne = even_count_[static_cast<std::size_t>(m)];
            const int no = odd_count_[static_cast<std::size_t>(m)];
            const std::size_t moff = static_cast<std::size_t>(m) * static_cast<std::size_t>(nh);
            const double* Pe = P_even_.data() + static_cast<std::size_t>(eo) * nh;
            const double* Po = P_odd_.data() + static_cast<std::size_t>(oo) * nh;

            auto run_tile = [&](int tile_nb, double* const* spec_ptrs, const double* sr_base,
                                const double* si_base, const double* ar_base,
                                const double* ai_base) {
                dispatch_nb4(tile_nb, [&]<int NB>() {
                    if (m == 0) {
                        gemm_anal_panel<false, NB>(Pe, ne, nh, 1.0, sr_base, level_stride, c_pack);
                        for (int ie = 0; ie < ne; ++ie) {
                            for (int b = 0; b < NB; ++b) {
                                spec_ptrs[b][2 * ie] = c_pack[ie * NB + b];
                            }
                        }
                        if (no > 0) {
                            gemm_anal_panel<false, NB>(Po, no, nh, 1.0, ar_base, level_stride,
                                                       c_pack);
                            for (int io = 0; io < no; ++io) {
                                for (int b = 0; b < NB; ++b) {
                                    spec_ptrs[b][2 * io + 1] = c_pack[io * NB + b];
                                }
                            }
                        }
                    } else {
                        const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
                        double* vr_buf = c_pack;
                        double* vi_buf = c_pack + static_cast<std::size_t>(ne) * NB;
                        gemm_anal_pair_panel<false, NB>(Pe, ne, nh, 1.0, 1.0, sr_base, si_base,
                                                        level_stride, vr_buf, vi_buf);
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
                            gemm_anal_pair_panel<false, NB>(Po, no, nh, 1.0, 1.0, ar_base, ai_base,
                                                            level_stride, or_buf, oi_buf);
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

void SpectralTransform::s2g_batch(const double* spec_in, double* grid_out, int nlev,
                                  std::size_t grid_stride) const {
    if (nlev <= 0) return;
    if (nlev == 1) {
        s2g_2d(spec_in, grid_out);
        return;
    }
    if (ThreadScratch* bound = get_bound_scratch(this)) {
        s2g_batch_impl(spec_in, grid_out, nlev, grid_stride, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1);
    s2g_batch_impl(spec_in, grid_out, nlev, grid_stride, lease.for_current_thread());
}

void SpectralTransform::s2g_batch_multi(const double* const* spec_in, double* const* grid_out,
                                        int nfields, int nlev, std::size_t grid_stride) const {
    if (nfields <= 0 || nlev <= 0 || !spec_in || !grid_out) return;
    const std::size_t total =
        checked_mul_size(static_cast<std::size_t>(nfields), static_cast<std::size_t>(nlev),
                         "s2g_batch_multi nfields * nlev");
    if (total == 1) {
        s2g_2d(spec_in[0], grid_out[0]);
        return;
    }
    if (ThreadScratch* bound = get_bound_scratch(this)) {
        s2g_batch_multi_impl(spec_in, grid_out, nfields, nlev, grid_stride, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1);
    s2g_batch_multi_impl(spec_in, grid_out, nfields, nlev, grid_stride, lease.for_current_thread());
}

void SpectralTransform::s2g_batch_impl(const double* spec_in, double* grid_out, int nlev,
                                       std::size_t grid_stride, ThreadScratch& sc) const noexcept {
    s2g_batch_multi_impl(&spec_in, &grid_out, 1, nlev, grid_stride, sc);
}

void SpectralTransform::s2g_batch_multi_impl(const double* const* spec_in, double* const* grid_out,
                                             int nfields, int nlev, std::size_t grid_stride,
                                             ThreadScratch& sc) const noexcept {
    if (nfields <= 0 || nlev <= 0 || !spec_in || !grid_out) return;
    const std::size_t nf = static_cast<std::size_t>(nfields);
    const std::size_t nl = static_cast<std::size_t>(nlev);
    if (nf > std::numeric_limits<std::size_t>::max() / nl) return;
    const std::size_t total = nf * nl;
    if (total == 1) {
        s2g_2d_impl(spec_in[0], grid_out[0], sc);
        return;
    }
    const int nh = nh_;
    const std::size_t gstride =
        (grid_stride != 0) ? grid_stride
                           : (static_cast<std::size_t>(nlat_) * static_cast<std::size_t>(nlon_));
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const std::size_t level_stride =
        static_cast<std::size_t>(T_ + 1) * static_cast<std::size_t>(nh) + 8;

    double* sA_re = sc.sA_re.data();
    double* sA_im = sc.sA_im.data();
    double* aA_re = sc.aA_re.data();
    double* aA_im = sc.aA_im.data();
    double* sB_re = sc.sB_re.data();
    double* sB_im = sc.sB_im.data();
    double* aB_re = sc.aB_re.data();
    double* aB_im = sc.aB_im.data();
    double* c_pack = sc.c_pack.data();

    for (std::size_t idx0 = 0; idx0 < total;) {
        const int nb = choose_scalar_chunk(total - idx0);
        const int nb0 = split_scalar_chunk(nb);
        const int nb1 = nb - nb0;

        const double* spec0[kVectorBatch] = {};
        const double* spec1[kVectorBatch] = {};
        double* grid0[kVectorBatch] = {};
        double* grid1[kVectorBatch] = {};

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
        for (int m = 0; m <= T_; ++m) {
            const int eo = even_offset_[static_cast<std::size_t>(m)];
            const int oo = odd_offset_[static_cast<std::size_t>(m)];
            const int ne = even_count_[static_cast<std::size_t>(m)];
            const int no = odd_count_[static_cast<std::size_t>(m)];
            const std::size_t moff = static_cast<std::size_t>(m) * static_cast<std::size_t>(nh);
            const double* Pe = P_even_.data() + static_cast<std::size_t>(eo) * nh;
            const double* Po = P_odd_.data() + static_cast<std::size_t>(oo) * nh;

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
                        const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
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
            fft_inverse_grid<false>(nullptr, sA_re + boff, sA_im + boff, aA_re + boff, aA_im + boff,
                                    sc, grid0[b]);
        }
        for (int b = 0; b < nb1; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * level_stride;
            fft_inverse_grid<false>(nullptr, sB_re + boff, sB_im + boff, aB_re + boff, aB_im + boff,
                                    sc, grid1[b]);
        }
        idx0 += static_cast<std::size_t>(nb);
    }
}

void SpectralTransform::g2s_3d(const double* grid_in, double* spec_out) const {
    const int K = grid_.nlev;
    if (K <= 0) return;
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * nlon_;
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    dispatch_levels_omp(*this, K, [this, grid_in, spec_out, n2d, nm](int k_begin, int k_count) {
        g2s_batch(grid_in + static_cast<std::size_t>(k_begin) * n2d,
                  spec_out + static_cast<std::size_t>(k_begin) * nm, k_count);
    });
}

void SpectralTransform::s2g_3d(const double* spec_in, double* grid_out) const {
    const int K = grid_.nlev;
    if (K <= 0) return;
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * nlon_;
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    dispatch_levels_omp(*this, K, [this, spec_in, grid_out, n2d, nm](int k_begin, int k_count) {
        s2g_batch(spec_in + static_cast<std::size_t>(k_begin) * nm,
                  grid_out + static_cast<std::size_t>(k_begin) * n2d, k_count);
    });
}

void SpectralTransform::grad_2d(const double* OPENLBM_RESTRICT f_spec,
                                double* OPENLBM_RESTRICT df_dx,
                                double* OPENLBM_RESTRICT df_dy) const {
    if (!df_dx && !df_dy) return;
    if (ThreadScratch* bound = get_bound_scratch(this)) {
        grad_2d_impl(f_spec, df_dx, df_dy, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1);
    grad_2d_impl(f_spec, df_dx, df_dy, lease.for_current_thread());
}

void SpectralTransform::grad_2d_impl(const double* OPENLBM_RESTRICT f_spec,
                                     double* OPENLBM_RESTRICT df_dx, double* OPENLBM_RESTRICT df_dy,
                                     ThreadScratch& sc) const noexcept {
    const int nh = nh_;

    double* OPENLBM_RESTRICT sx_re = sc.sA_re.data();
    double* OPENLBM_RESTRICT sx_im = sc.sA_im.data();
    double* OPENLBM_RESTRICT ax_re = sc.aA_re.data();
    double* OPENLBM_RESTRICT ax_im = sc.aA_im.data();
    double* OPENLBM_RESTRICT sy_re = sc.sB_re.data();
    double* OPENLBM_RESTRICT sy_im = sc.sB_im.data();
    double* OPENLBM_RESTRICT ay_re = sc.aB_re.data();
    double* OPENLBM_RESTRICT ay_im = sc.aB_im.data();

    for (int m = 0; m <= T_; ++m) {
        const int eo = even_offset_[static_cast<std::size_t>(m)];
        const int oo = odd_offset_[static_cast<std::size_t>(m)];
        const int ne = even_count_[static_cast<std::size_t>(m)];
        const int no = odd_count_[static_cast<std::size_t>(m)];
        const std::size_t moff = static_cast<std::size_t>(m) * nh;

        double* OPENLBM_RESTRICT syr = sy_re + moff;
        double* OPENLBM_RESTRICT ayr = ay_re + moff;
        std::fill_n(syr, static_cast<std::size_t>(nh), 0.0);
        std::fill_n(ayr, static_cast<std::size_t>(nh), 0.0);

        if (m == 0) {
            std::fill_n(sx_re + moff, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(ax_re + moff, static_cast<std::size_t>(nh), 0.0);
            accumulate_grad_zonal_parity(H_even_.data(), eo, ne, nh, 0, f_spec, ayr);
            accumulate_grad_zonal_parity(H_odd_.data(), oo, no, nh, 1, f_spec, syr);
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

            const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
            const double md = static_cast<double>(m);
            accumulate_grad_nonzonal_parity(P_even_.data(), H_even_.data(), eo, ne, nh, rbase, 0,
                                            md, f_spec, sxr, sxi, ayr, ayi);
            accumulate_grad_nonzonal_parity(P_odd_.data(), H_odd_.data(), oo, no, nh, rbase, 1, md,
                                            f_spec, axr, axi, syr, syi);
        }
    }

    if (df_dx) {
        fft_inverse_grid<true>(inv_a_cos_nh_.data(), sx_re, sx_im, ax_re, ax_im, sc, df_dx);
    }

    if (df_dy) {
        fft_inverse_grid<true>(inv_a_cos_nh_.data(), sy_re, sy_im, ay_re, ay_im, sc, df_dy);
    }
}

void SpectralTransform::vordiv_to_uv_2d(const double* OPENLBM_RESTRICT vor_spec,
                                        const double* OPENLBM_RESTRICT div_spec,
                                        double* OPENLBM_RESTRICT u_grid,
                                        double* OPENLBM_RESTRICT v_grid) const {
    if (ThreadScratch* bound = get_bound_scratch(this)) {
        vordiv_to_uv_2d_impl(vor_spec, div_spec, u_grid, v_grid, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1);
    vordiv_to_uv_2d_impl(vor_spec, div_spec, u_grid, v_grid, lease.for_current_thread());
}

void SpectralTransform::vordiv_to_uv_2d_impl(const double* OPENLBM_RESTRICT vor_spec,
                                             const double* OPENLBM_RESTRICT div_spec,
                                             double* OPENLBM_RESTRICT u_grid,
                                             double* OPENLBM_RESTRICT v_grid,
                                             ThreadScratch& sc) const noexcept {
    const int nh = nh_;

    double* OPENLBM_RESTRICT su_re = sc.sA_re.data();
    double* OPENLBM_RESTRICT su_im = sc.sA_im.data();
    double* OPENLBM_RESTRICT au_re = sc.aA_re.data();
    double* OPENLBM_RESTRICT au_im = sc.aA_im.data();
    double* OPENLBM_RESTRICT sv_re = sc.sB_re.data();
    double* OPENLBM_RESTRICT sv_im = sc.sB_im.data();
    double* OPENLBM_RESTRICT av_re = sc.aB_re.data();
    double* OPENLBM_RESTRICT av_im = sc.aB_im.data();

    for (int m = 0; m <= T_; ++m) {
        const int eo = even_offset_[static_cast<std::size_t>(m)];
        const int oo = odd_offset_[static_cast<std::size_t>(m)];
        const int ne = even_count_[static_cast<std::size_t>(m)];
        const int no = odd_count_[static_cast<std::size_t>(m)];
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
            accumulate_vordiv_to_uv_zonal_parity(
                H_even_.data(), eo, ne, nh, 0, grid_.inv_lap.data(), vor_spec, div_spec, aur, avr);
            accumulate_vordiv_to_uv_zonal_parity(H_odd_.data(), oo, no, nh, 1, grid_.inv_lap.data(),
                                                 vor_spec, div_spec, sur, svr);
        } else {
            double* OPENLBM_RESTRICT sui = su_im + moff;
            double* OPENLBM_RESTRICT aui = au_im + moff;
            double* OPENLBM_RESTRICT svi = sv_im + moff;
            double* OPENLBM_RESTRICT avi = av_im + moff;
            std::fill_n(sui, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(aui, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(svi, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(avi, static_cast<std::size_t>(nh), 0.0);

            const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
            const double md = static_cast<double>(m);

            accumulate_vordiv_to_uv_nonzonal_parity(
                P_even_.data(), H_even_.data(), eo, ne, nh, m, rbase, 0, md, grid_.inv_lap.data(),
                vor_spec, div_spec, sur, sui, aur, aui, svr, svi, avr, avi);
            accumulate_vordiv_to_uv_nonzonal_parity(
                P_odd_.data(), H_odd_.data(), oo, no, nh, m, rbase, 1, md, grid_.inv_lap.data(),
                vor_spec, div_spec, aur, aui, sur, sui, avr, avi, svr, svi);
        }
    }

    // Batched inverse FFT for u and v
    fft_inverse_grid<true>(inv_a_cos_nh_.data(), su_re, su_im, au_re, au_im, sc, u_grid);
    fft_inverse_grid<true>(inv_a_cos_nh_.data(), sv_re, sv_im, av_re, av_im, sc, v_grid);
}

void SpectralTransform::vordiv_to_uv_batch(const double* vor_spec, const double* div_spec,
                                           double* u_grid, double* v_grid, int nlev,
                                           std::size_t grid_stride) const {
    if (nlev <= 0) return;
    if (nlev == 1) {
        vordiv_to_uv_2d(vor_spec, div_spec, u_grid, v_grid);
        return;
    }
    if (ThreadScratch* bound = get_bound_scratch(this)) {
        vordiv_to_uv_batch_impl(vor_spec, div_spec, u_grid, v_grid, nlev, grid_stride, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1);
    vordiv_to_uv_batch_impl(vor_spec, div_spec, u_grid, v_grid, nlev, grid_stride,
                            lease.for_current_thread());
}

void SpectralTransform::vordiv_to_uv_batch_impl(const double* vor_spec, const double* div_spec,
                                                double* u_grid, double* v_grid, int nlev,
                                                std::size_t grid_stride,
                                                ThreadScratch& sc) const noexcept {
    if (nlev <= 0) return;
    if (nlev == 1) {
        vordiv_to_uv_2d_impl(vor_spec, div_spec, u_grid, v_grid, sc);
        return;
    }
    const int nh = nh_;
    const std::size_t gstride =
        (grid_stride != 0) ? grid_stride
                           : (static_cast<std::size_t>(nlat_) * static_cast<std::size_t>(nlon_));
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const std::size_t level_stride =
        static_cast<std::size_t>(T_ + 1) * static_cast<std::size_t>(nh) + 8;

    double* su_re = sc.sA_re.data();
    double* su_im = sc.sA_im.data();
    double* au_re = sc.aA_re.data();
    double* au_im = sc.aA_im.data();
    double* sv_re = sc.sB_re.data();
    double* sv_im = sc.sB_im.data();
    double* av_re = sc.aB_re.data();
    double* av_im = sc.aB_im.data();
    double* c_pack = sc.c_pack.data();

    for (int k0 = 0; k0 < nlev;) {
        const int nb = choose_vector_chunk(nlev - k0);
        const double* vor_base = vor_spec + static_cast<std::size_t>(k0) * nm;
        const double* div_base = div_spec + static_cast<std::size_t>(k0) * nm;

        dispatch_nb4(nb, [&]<int NB>() {
            for (int m = 0; m <= T_; ++m) {
                const int eo = even_offset_[static_cast<std::size_t>(m)];
                const int oo = odd_offset_[static_cast<std::size_t>(m)];
                const int ne = even_count_[static_cast<std::size_t>(m)];
                const int no = odd_count_[static_cast<std::size_t>(m)];
                const std::size_t moff = static_cast<std::size_t>(m) * static_cast<std::size_t>(nh);

                double* sur = su_re + moff;
                double* aur = au_re + moff;
                double* svr = sv_re + moff;
                double* avr = av_re + moff;
                const double* Pe = P_even_.data() + static_cast<std::size_t>(eo) * nh;
                const double* He = H_even_.data() + static_cast<std::size_t>(eo) * nh;
                const double* Po = P_odd_.data() + static_cast<std::size_t>(oo) * nh;
                const double* Ho = H_odd_.data() + static_cast<std::size_t>(oo) * nh;

                if (m == 0) {
                    double* c_npsi = c_pack;
                    double* c_chi = c_pack + static_cast<std::size_t>(ne) * NB;
                    for (int ie = 0; ie < ne; ++ie) {
                        const int n = 2 * ie;
                        const double ilap = grid_.inv_lap[static_cast<std::size_t>(n)];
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
                            const double ilap = grid_.inv_lap[static_cast<std::size_t>(n)];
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
                    const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
                    const double md = static_cast<double>(m);

                    // Even modes: P -> (sur, sui, svr, svi), H -> (aur, aui, avr, avi)
                    const std::size_t esz = static_cast<std::size_t>(ne) * NB;
                    double* e_mchii = c_pack;
                    double* e_mchir = e_mchii + esz;
                    double* e_mpsii = e_mchir + esz;
                    double* e_mpsir = e_mpsii + esz;
                    double* e_npsir = e_mpsir + esz;
                    double* e_npsii = e_npsir + esz;
                    double* e_chir = e_npsii + esz;
                    double* e_chii = e_chir + esz;
                    for (int ie = 0; ie < ne; ++ie) {
                        const int n = m + 2 * ie;
                        const int ridx = rbase + 2 * (2 * ie);
                        const double ilap = grid_.inv_lap[static_cast<std::size_t>(n)];
                        for (int b = 0; b < NB; ++b) {
                            const std::size_t idx = static_cast<std::size_t>(b) * nm + ridx;
                            const double psir = ilap * vor_base[idx];
                            const double psii = ilap * vor_base[idx + 1];
                            const double cr = ilap * div_base[idx];
                            const double ci = ilap * div_base[idx + 1];
                            const int off = ie * NB + b;
                            e_mchii[off] = -md * ci;
                            e_mchir[off] = md * cr;
                            e_mpsii[off] = -md * psii;
                            e_mpsir[off] = md * psir;
                            e_npsir[off] = -psir;
                            e_npsii[off] = -psii;
                            e_chir[off] = cr;
                            e_chii[off] = ci;
                        }
                    }
                    gemm_synth_quad_panel<false, NB>(Pe, ne, nh, e_mchii, e_mchir, e_mpsii, e_mpsir,
                                                     sur, sui, svr, svi, level_stride);
                    gemm_synth_quad_panel<false, NB>(He, ne, nh, e_npsir, e_npsii, e_chir, e_chii,
                                                     aur, aui, avr, avi, level_stride);

                    // Odd modes: P -> accumulate into (aur, aui, avr, avi), H -> accumulate into
                    // (sur, sui, svr, svi)
                    if (no > 0) {
                        const std::size_t osz = static_cast<std::size_t>(no) * NB;
                        double* o_mchii = c_pack;
                        double* o_mchir = o_mchii + osz;
                        double* o_mpsii = o_mchir + osz;
                        double* o_mpsir = o_mpsii + osz;
                        double* o_npsir = o_mpsir + osz;
                        double* o_npsii = o_npsir + osz;
                        double* o_chir = o_npsii + osz;
                        double* o_chii = o_chir + osz;
                        for (int io = 0; io < no; ++io) {
                            const int n = m + 2 * io + 1;
                            const int ridx = rbase + 2 * (2 * io + 1);
                            const double ilap = grid_.inv_lap[static_cast<std::size_t>(n)];
                            for (int b = 0; b < NB; ++b) {
                                const std::size_t idx = static_cast<std::size_t>(b) * nm + ridx;
                                const double psir = ilap * vor_base[idx];
                                const double psii = ilap * vor_base[idx + 1];
                                const double cr = ilap * div_base[idx];
                                const double ci = ilap * div_base[idx + 1];
                                const int off = io * NB + b;
                                o_mchii[off] = -md * ci;
                                o_mchir[off] = md * cr;
                                o_mpsii[off] = -md * psii;
                                o_mpsir[off] = md * psir;
                                o_npsir[off] = -psir;
                                o_npsii[off] = -psii;
                                o_chir[off] = cr;
                                o_chii[off] = ci;
                            }
                        }
                        gemm_synth_quad_panel<true, NB>(Po, no, nh, o_mchii, o_mchir, o_mpsii,
                                                        o_mpsir, aur, aui, avr, avi, level_stride);
                        gemm_synth_quad_panel<true, NB>(Ho, no, nh, o_npsir, o_npsii, o_chir,
                                                        o_chii, sur, sui, svr, svi, level_stride);
                    }
                }
            }
        });

        // Batched Stockham inverse FFTs for u and v across all levels in the active panel
        for (int b = 0; b < nb; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * level_stride;
            double* uk = u_grid + static_cast<std::size_t>(k0 + b) * gstride;
            double* vk = v_grid + static_cast<std::size_t>(k0 + b) * gstride;
            fft_inverse_grid<true>(inv_a_cos_nh_.data(), su_re + boff, su_im + boff, au_re + boff,
                                   au_im + boff, sc, uk);
            fft_inverse_grid<true>(inv_a_cos_nh_.data(), sv_re + boff, sv_im + boff, av_re + boff,
                                   av_im + boff, sc, vk);
        }
        k0 += nb;
    }
}

void SpectralTransform::vordiv_to_uv_3d(const double* vor_spec, const double* div_spec,
                                        double* u_grid, double* v_grid) const {
    const int K = grid_.nlev;
    if (K <= 0) return;
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * nlon_;
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    dispatch_levels_omp(
        *this, K, [this, vor_spec, div_spec, u_grid, v_grid, n2d, nm](int k_begin, int k_count) {
            vordiv_to_uv_batch(vor_spec + static_cast<std::size_t>(k_begin) * nm,
                               div_spec + static_cast<std::size_t>(k_begin) * nm,
                               u_grid + static_cast<std::size_t>(k_begin) * n2d,
                               v_grid + static_cast<std::size_t>(k_begin) * n2d, k_count);
        });
}

void SpectralTransform::curl_div_2d(const double* OPENLBM_RESTRICT A_grid,
                                    const double* OPENLBM_RESTRICT B_grid,
                                    double* OPENLBM_RESTRICT curl_spec,
                                    double* OPENLBM_RESTRICT div_spec) const {
    if (!curl_spec && !div_spec) return;
    if (ThreadScratch* bound = get_bound_scratch(this)) {
        curl_div_2d_impl(A_grid, B_grid, curl_spec, div_spec, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1);
    curl_div_2d_impl(A_grid, B_grid, curl_spec, div_spec, lease.for_current_thread());
}

void SpectralTransform::curl_div_2d_impl(const double* OPENLBM_RESTRICT A_grid,
                                         const double* OPENLBM_RESTRICT B_grid,
                                         double* OPENLBM_RESTRICT curl_spec,
                                         double* OPENLBM_RESTRICT div_spec,
                                         ThreadScratch& sc) const noexcept {
    const int N = nlon_;
    const int nh = nh_;
    const double inv_n = 1.0 / static_cast<double>(N);

    double* OPENLBM_RESTRICT sA_re = sc.sA_re.data();
    double* OPENLBM_RESTRICT sA_im = sc.sA_im.data();
    double* OPENLBM_RESTRICT aA_re = sc.aA_re.data();
    double* OPENLBM_RESTRICT aA_im = sc.aA_im.data();
    double* OPENLBM_RESTRICT sB_re = sc.sB_re.data();
    double* OPENLBM_RESTRICT sB_im = sc.sB_im.data();
    double* OPENLBM_RESTRICT aB_re = sc.aB_re.data();
    double* OPENLBM_RESTRICT aB_im = sc.aB_im.data();

    // Batched forward FFT for A and B
    fft_forward_grid(A_grid, w_vec_nh_.data(), inv_n, sc, sA_re, sA_im, aA_re, aA_im);
    fft_forward_grid(B_grid, w_vec_nh_.data(), inv_n, sc, sB_re, sB_im, aB_re, aB_im);

    auto run_quadrature = [&]<bool DoCurl, bool DoDiv>() {
        for (int m = 0; m <= T_; ++m) {
            const int eo = even_offset_[static_cast<std::size_t>(m)];
            const int oo = odd_offset_[static_cast<std::size_t>(m)];
            const int ne = even_count_[static_cast<std::size_t>(m)];
            const int no = odd_count_[static_cast<std::size_t>(m)];
            const std::size_t moff = static_cast<std::size_t>(m) * nh;

            const double* OPENLBM_RESTRICT sAr = sA_re + moff;
            const double* OPENLBM_RESTRICT aAr = aA_re + moff;
            const double* OPENLBM_RESTRICT sBr = sB_re + moff;
            const double* OPENLBM_RESTRICT aBr = aB_re + moff;

            if (m == 0) {
                accumulate_curl_div_zonal_parity<DoCurl, DoDiv>(H_even_.data(), eo, ne, nh, 0, aAr,
                                                                aBr, curl_spec, div_spec);
                accumulate_curl_div_zonal_parity<DoCurl, DoDiv>(H_odd_.data(), oo, no, nh, 1, sAr,
                                                                sBr, curl_spec, div_spec);
            } else {
                const double* OPENLBM_RESTRICT sAi = sA_im + moff;
                const double* OPENLBM_RESTRICT aAi = aA_im + moff;
                const double* OPENLBM_RESTRICT sBi = sB_im + moff;
                const double* OPENLBM_RESTRICT aBi = aB_im + moff;
                const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
                const double md = static_cast<double>(m);

                accumulate_curl_div_nonzonal_parity<DoCurl, DoDiv>(
                    P_even_.data(), H_even_.data(), eo, ne, nh, rbase, 0, md, sAr, sAi, aAr, aAi,
                    sBr, sBi, aBr, aBi, curl_spec, div_spec);
                accumulate_curl_div_nonzonal_parity<DoCurl, DoDiv>(
                    P_odd_.data(), H_odd_.data(), oo, no, nh, rbase, 1, md, aAr, aAi, sAr, sAi, aBr,
                    aBi, sBr, sBi, curl_spec, div_spec);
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

void SpectralTransform::curl_div_batch(const double* A_grid, const double* B_grid,
                                       double* curl_spec, double* div_spec, int nlev,
                                       std::size_t grid_stride) const {
    if (nlev <= 0 || (!curl_spec && !div_spec)) return;
    // A worker may own just one level of a multi-level field. Keep the
    // batched P and H reductions in that case, so changing the OpenMP
    // team size does not change their summation order.
    if (nlev == 1 && grid_.nlev == 1) {
        curl_div_2d(A_grid, B_grid, curl_spec, div_spec);
        return;
    }
    if (ThreadScratch* bound = get_bound_scratch(this)) {
        curl_div_batch_impl(A_grid, B_grid, curl_spec, div_spec, nlev, grid_stride, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1);
    curl_div_batch_impl(A_grid, B_grid, curl_spec, div_spec, nlev, grid_stride,
                        lease.for_current_thread());
}

void SpectralTransform::curl_div_batch_impl(const double* A_grid, const double* B_grid,
                                            double* curl_spec, double* div_spec, int nlev,
                                            std::size_t grid_stride,
                                            ThreadScratch& sc) const noexcept {
    if (nlev <= 0 || (!curl_spec && !div_spec)) return;
    const int N = nlon_;
    const int nh = nh_;
    const double inv_n = 1.0 / static_cast<double>(N);
    const std::size_t gstride =
        (grid_stride != 0) ? grid_stride
                           : (static_cast<std::size_t>(nlat_) * static_cast<std::size_t>(N));
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const std::size_t level_stride =
        static_cast<std::size_t>(T_ + 1) * static_cast<std::size_t>(nh) + 8;

    double* sA_re = sc.sA_re.data();
    double* sA_im = sc.sA_im.data();
    double* aA_re = sc.aA_re.data();
    double* aA_im = sc.aA_im.data();
    double* sB_re = sc.sB_re.data();
    double* sB_im = sc.sB_im.data();
    double* aB_re = sc.aB_re.data();
    double* aB_im = sc.aB_im.data();
    double* c_pack = sc.c_pack.data();

    for (int k0 = 0; k0 < nlev;) {
        const int nb = choose_vector_chunk(nlev - k0);

        // Batched Stockham forward FFTs for A and B into cache-compact level-major padded buffers
        for (int b = 0; b < nb; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * level_stride;
            const double* Ak = A_grid + static_cast<std::size_t>(k0 + b) * gstride;
            const double* Bk = B_grid + static_cast<std::size_t>(k0 + b) * gstride;
            fft_forward_grid(Ak, w_vec_nh_.data(), inv_n, sc, sA_re + boff, sA_im + boff,
                             aA_re + boff, aA_im + boff);
            fft_forward_grid(Bk, w_vec_nh_.data(), inv_n, sc, sB_re + boff, sB_im + boff,
                             aB_re + boff, aB_im + boff);
        }

        double* curl_base = curl_spec ? (curl_spec + static_cast<std::size_t>(k0) * nm) : nullptr;
        double* div_base = div_spec ? (div_spec + static_cast<std::size_t>(k0) * nm) : nullptr;

        auto run_quadrature = [&]<bool DoCurl, bool DoDiv>() {
            dispatch_nb4(nb, [&]<int NB>() {
                for (int m = 0; m <= T_; ++m) {
                    const int eo = even_offset_[static_cast<std::size_t>(m)];
                    const int oo = odd_offset_[static_cast<std::size_t>(m)];
                    const int ne = even_count_[static_cast<std::size_t>(m)];
                    const int no = odd_count_[static_cast<std::size_t>(m)];
                    const std::size_t moff =
                        static_cast<std::size_t>(m) * static_cast<std::size_t>(nh);

                    const double* sAr = sA_re + moff;
                    const double* aAr = aA_re + moff;
                    const double* sBr = sB_re + moff;
                    const double* aBr = aB_re + moff;

                    if (m == 0) {
                        accumulate_curl_div_batch_zonal_parity<DoCurl, DoDiv, NB>(
                            H_even_.data(), eo, ne, nh, level_stride, nm, 0, aAr, aBr, curl_base,
                            div_base, c_pack);
                        accumulate_curl_div_batch_zonal_parity<DoCurl, DoDiv, NB>(
                            H_odd_.data(), oo, no, nh, level_stride, nm, 1, sAr, sBr, curl_base,
                            div_base, c_pack);
                    } else {
                        const double* sAi = sA_im + moff;
                        const double* aAi = aA_im + moff;
                        const double* sBi = sB_im + moff;
                        const double* aBi = aB_im + moff;
                        const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
                        const double md = static_cast<double>(m);

                        accumulate_curl_div_batch_nonzonal_parity<DoCurl, DoDiv, NB>(
                            P_even_.data(), H_even_.data(), eo, ne, nh, level_stride, nm, rbase, 0,
                            md, sAr, sAi, aAr, aAi, sBr, sBi, aBr, aBi, curl_base, div_base,
                            c_pack);
                        accumulate_curl_div_batch_nonzonal_parity<DoCurl, DoDiv, NB>(
                            P_odd_.data(), H_odd_.data(), oo, no, nh, level_stride, nm, rbase, 1,
                            md, aAr, aAi, sAr, sAi, aBr, aBi, sBr, sBi, curl_base, div_base,
                            c_pack);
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

void SpectralTransform::uv_to_vordiv_3d(const double* u_grid, const double* v_grid,
                                        double* vor_spec, double* div_spec) const {
    const int K = grid_.nlev;
    if (K <= 0 || (!vor_spec && !div_spec)) return;
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * nlon_;
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    dispatch_levels_omp(
        *this, K, [this, u_grid, v_grid, vor_spec, div_spec, n2d, nm](int k_begin, int k_count) {
            curl_div_batch(u_grid + static_cast<std::size_t>(k_begin) * n2d,
                           v_grid + static_cast<std::size_t>(k_begin) * n2d,
                           vor_spec ? (vor_spec + static_cast<std::size_t>(k_begin) * nm) : nullptr,
                           div_spec ? (div_spec + static_cast<std::size_t>(k_begin) * nm) : nullptr,
                           k_count);
        });
}

void SpectralTransform::zonal_projection_matrix(int m, const double* g_lat, double* M_out) const {
    if (ThreadScratch* bound = get_bound_scratch(this)) {
        zonal_projection_matrix_impl(m, g_lat, M_out, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1);
    zonal_projection_matrix_impl(m, g_lat, M_out, lease.for_current_thread());
}

void SpectralTransform::zonal_projection_matrix_impl(int m, const double* g_lat, double* M_out,
                                                     ThreadScratch& sc) const noexcept {
    const int Nm = T_ - m + 1;
    const int nh = nh_;
    const int ne = even_count_[static_cast<std::size_t>(m)];
    const int no = odd_count_[static_cast<std::size_t>(m)];
    const double* Pe =
        P_even_.data() + static_cast<std::size_t>(even_offset_[static_cast<std::size_t>(m)]) * nh;
    const double* Po =
        P_odd_.data() + static_cast<std::size_t>(odd_offset_[static_cast<std::size_t>(m)]) * nh;

    double* OPENLBM_RESTRICT g_sym = sc.g_sym.data();
    double* OPENLBM_RESTRICT g_asym = sc.g_asym.data();
    for (int jh = 0; jh < nh; ++jh) {
        const int jn = nlat_ - 1 - jh;
        const int js = jh;
        const double wh = w_half_nh_[static_cast<std::size_t>(jh)];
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

std::size_t SpectralTransform::memory_bytes() const noexcept {
    auto vbytes = [](const auto& v) {
        return v.capacity() * sizeof(typename std::decay_t<decltype(v)>::value_type);
    };
    std::size_t bytes = sizeof(*this) + vbytes(stage_tw_re_) + vbytes(stage_tw_im_) +
                        vbytes(even_offset_) + vbytes(odd_offset_) + vbytes(even_count_) +
                        vbytes(odd_count_) + vbytes(P_even_) + vbytes(P_odd_) + vbytes(H_even_) +
                        vbytes(H_odd_) + vbytes(w_half_nh_) + vbytes(w_vec_nh_) +
                        vbytes(inv_a_cos_nh_);
    try {
        std::lock_guard<std::mutex> lock(scratch_mutex_);
        bytes += vbytes(free_scratch_) + vbytes(owned_scratch_);
        for (const auto& sc_ptr : owned_scratch_) {
            const ThreadScratch& sc = *sc_ptr;
            bytes += sizeof(ThreadScratch) + vbytes(sc.sA_re) + vbytes(sc.sA_im) +
                     vbytes(sc.aA_re) + vbytes(sc.aA_im) + vbytes(sc.sB_re) + vbytes(sc.sB_im) +
                     vbytes(sc.aB_re) + vbytes(sc.aB_im) + vbytes(sc.fft_buf0_re) +
                     vbytes(sc.fft_buf0_im) + vbytes(sc.fft_buf1_re) + vbytes(sc.fft_buf1_im) +
                     vbytes(sc.g_sym) + vbytes(sc.g_asym) + vbytes(sc.c_pack);
        }
    } catch (...) {
        // Maintain noexcept guarantee
    }
    return bytes;
}

} // namespace openlbm
