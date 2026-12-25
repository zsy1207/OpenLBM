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
// Maximum internal batched panel widths (5 vector levels / 10 scalar slices eliminate the 1-level
// NB=1 tail pass for 20 levels across 4 OpenMP threads). When a panel exceeds kVectorBatch (4),
// NH latitudes are tiled into 2 cache-line-aligned strips so all buffers stay within the compact
// kVectorBatch=4 ThreadScratch allocation.
constexpr int kMaxVectorPanel = 5;
constexpr int kMaxScalarPanel = 10;

template <typename Fn>
inline void for_each_lat_strip(int nh, int T, int nb_max, std::size_t panel_cap, Fn&& fn) noexcept {
    const std::size_t full_stride =
        static_cast<std::size_t>(T + 1) * static_cast<std::size_t>(nh) + 8;
    if (static_cast<std::size_t>(nb_max) * full_stride <= panel_cap || nh < 2) {
        const std::size_t raw_full = static_cast<std::size_t>(T + 1) * static_cast<std::size_t>(nh);
        const std::size_t stride =
            (static_cast<std::size_t>(nb_max) * full_stride <= panel_cap) ? full_stride : raw_full;
        fn(0, nh, stride, 0);
        return;
    }
    const int nh0 = (nh >= 8) ? (((nh + 2) / 2) & ~3) : (nh / 2);
    const int nh1 = nh - nh0;
    auto calc_stride = [&](int len) noexcept -> std::size_t {
        const std::size_t raw = static_cast<std::size_t>(T + 1) * static_cast<std::size_t>(len);
        return (static_cast<std::size_t>(nb_max) * (raw + 8) <= panel_cap) ? (raw + 8) : raw;
    };
    fn(0, nh0, calc_stride(nh0), 0);
    fn(nh0, nh1, calc_stride(nh1), 1);
}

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

template <bool Accumulate, int NB>
inline void gemm_synth_panel_impl(const double* OPENLBM_RESTRICT T_table, int count, int jh_len,
                                  int table_stride, const double* OPENLBM_RESTRICT C,
                                  double* OPENLBM_RESTRICT o0,
                                  [[maybe_unused]] double* OPENLBM_RESTRICT o1,
                                  [[maybe_unused]] double* OPENLBM_RESTRICT o2,
                                  [[maybe_unused]] double* OPENLBM_RESTRICT o3,
                                  [[maybe_unused]] double* OPENLBM_RESTRICT o4) noexcept {
    int jh = 0;
    for (; jh + 4 <= jh_len; jh += 4) {
        double a00 = 0.0, a01 = 0.0, a02 = 0.0, a03 = 0.0;
        [[maybe_unused]] double a10 = 0.0, a11 = 0.0, a12 = 0.0, a13 = 0.0;
        [[maybe_unused]] double a20 = 0.0, a21 = 0.0, a22 = 0.0, a23 = 0.0;
        [[maybe_unused]] double a30 = 0.0, a31 = 0.0, a32 = 0.0, a33 = 0.0;
        [[maybe_unused]] double a40 = 0.0, a41 = 0.0, a42 = 0.0, a43 = 0.0;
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
            if constexpr (NB > 4) {
                a40 = o4[jh];
                a41 = o4[jh + 1];
                a42 = o4[jh + 2];
                a43 = o4[jh + 3];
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
            if constexpr (NB > 4) {
                const double c4 = Cp[4];
                a40 += c4 * p0;
                a41 += c4 * p1;
                a42 += c4 * p2;
                a43 += c4 * p3;
            }
            Tp += table_stride;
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
        if constexpr (NB > 4) {
            o4[jh] = a40;
            o4[jh + 1] = a41;
            o4[jh + 2] = a42;
            o4[jh + 3] = a43;
        }
    }
    for (; jh < jh_len; ++jh) {
        double a0 = Accumulate ? o0[jh] : 0.0;
        [[maybe_unused]] double a1 = (Accumulate && NB > 1) ? o1[jh] : 0.0;
        [[maybe_unused]] double a2 = (Accumulate && NB > 2) ? o2[jh] : 0.0;
        [[maybe_unused]] double a3 = (Accumulate && NB > 3) ? o3[jh] : 0.0;
        [[maybe_unused]] double a4 = (Accumulate && NB > 4) ? o4[jh] : 0.0;
        const double* OPENLBM_RESTRICT Tp = T_table + jh;
        const double* OPENLBM_RESTRICT Cp = C;
        for (int i = 0; i < count; ++i) {
            const double p = Tp[0];
            a0 += Cp[0] * p;
            if constexpr (NB > 1) a1 += Cp[1] * p;
            if constexpr (NB > 2) a2 += Cp[2] * p;
            if constexpr (NB > 3) a3 += Cp[3] * p;
            if constexpr (NB > 4) a4 += Cp[4] * p;
            Tp += table_stride;
            Cp += NB;
        }
        o0[jh] = a0;
        if constexpr (NB > 1) o1[jh] = a1;
        if constexpr (NB > 2) o2[jh] = a2;
        if constexpr (NB > 3) o3[jh] = a3;
        if constexpr (NB > 4) o4[jh] = a4;
    }
}

template <bool Accumulate, int NB>
inline void gemm_synth_panel(const double* OPENLBM_RESTRICT T_table, int count, int jh_len,
                             int table_stride, const double* OPENLBM_RESTRICT C, double* out_base,
                             std::size_t level_stride) noexcept {
    gemm_synth_panel_impl<Accumulate, NB>(T_table, count, jh_len, table_stride, C, out_base,
                                          (NB > 1) ? (out_base + level_stride) : nullptr,
                                          (NB > 2) ? (out_base + 2 * level_stride) : nullptr,
                                          (NB > 3) ? (out_base + 3 * level_stride) : nullptr,
                                          (NB > 4) ? (out_base + 4 * level_stride) : nullptr);
}

// 2-latitude strip x 2 output components x NB levels (<= 10 128-bit SIMD accumulators for NB <= 5).
template <bool Accumulate, int NB>
inline void gemm_synth_pair_strip2(const double* OPENLBM_RESTRICT T_strip, int count, int nh,
                                   const double* OPENLBM_RESTRICT C0,
                                   const double* OPENLBM_RESTRICT C1, double* out0_base,
                                   double* out1_base, int jh, std::size_t level_stride) noexcept {
    double* OPENLBM_RESTRICT o0_0 = out0_base + jh;
    [[maybe_unused]] double* OPENLBM_RESTRICT o0_1 =
        (NB > 1) ? (out0_base + level_stride + jh) : nullptr;
    [[maybe_unused]] double* OPENLBM_RESTRICT o0_2 =
        (NB > 2) ? (out0_base + 2 * level_stride + jh) : nullptr;
    [[maybe_unused]] double* OPENLBM_RESTRICT o0_3 =
        (NB > 3) ? (out0_base + 3 * level_stride + jh) : nullptr;
    [[maybe_unused]] double* OPENLBM_RESTRICT o0_4 =
        (NB > 4) ? (out0_base + 4 * level_stride + jh) : nullptr;

    double* OPENLBM_RESTRICT o1_0 = out1_base + jh;
    [[maybe_unused]] double* OPENLBM_RESTRICT o1_1 =
        (NB > 1) ? (out1_base + level_stride + jh) : nullptr;
    [[maybe_unused]] double* OPENLBM_RESTRICT o1_2 =
        (NB > 2) ? (out1_base + 2 * level_stride + jh) : nullptr;
    [[maybe_unused]] double* OPENLBM_RESTRICT o1_3 =
        (NB > 3) ? (out1_base + 3 * level_stride + jh) : nullptr;
    [[maybe_unused]] double* OPENLBM_RESTRICT o1_4 =
        (NB > 4) ? (out1_base + 4 * level_stride + jh) : nullptr;

    double a00 = 0.0, a01 = 0.0;
    [[maybe_unused]] double a10 = 0.0, a11 = 0.0;
    [[maybe_unused]] double a20 = 0.0, a21 = 0.0;
    [[maybe_unused]] double a30 = 0.0, a31 = 0.0;
    [[maybe_unused]] double a40 = 0.0, a41 = 0.0;

    double b00 = 0.0, b01 = 0.0;
    [[maybe_unused]] double b10 = 0.0, b11 = 0.0;
    [[maybe_unused]] double b20 = 0.0, b21 = 0.0;
    [[maybe_unused]] double b30 = 0.0, b31 = 0.0;
    [[maybe_unused]] double b40 = 0.0, b41 = 0.0;

    if constexpr (Accumulate) {
        a00 = o0_0[0];
        a01 = o0_0[1];
        b00 = o1_0[0];
        b01 = o1_0[1];
        if constexpr (NB > 1) {
            a10 = o0_1[0];
            a11 = o0_1[1];
            b10 = o1_1[0];
            b11 = o1_1[1];
        }
        if constexpr (NB > 2) {
            a20 = o0_2[0];
            a21 = o0_2[1];
            b20 = o1_2[0];
            b21 = o1_2[1];
        }
        if constexpr (NB > 3) {
            a30 = o0_3[0];
            a31 = o0_3[1];
            b30 = o1_3[0];
            b31 = o1_3[1];
        }
        if constexpr (NB > 4) {
            a40 = o0_4[0];
            a41 = o0_4[1];
            b40 = o1_4[0];
            b41 = o1_4[1];
        }
    }

    const double* OPENLBM_RESTRICT Tp = T_strip;
    const double* OPENLBM_RESTRICT Cp0 = C0;
    const double* OPENLBM_RESTRICT Cp1 = C1;
    for (int i = 0; i < count; ++i) {
        const double p0 = Tp[0];
        const double p1 = Tp[1];

        const double c00 = Cp0[0];
        const double c10 = Cp1[0];
        a00 += c00 * p0;
        a01 += c00 * p1;
        b00 += c10 * p0;
        b01 += c10 * p1;

        if constexpr (NB > 1) {
            const double c01 = Cp0[1];
            const double c11 = Cp1[1];
            a10 += c01 * p0;
            a11 += c01 * p1;
            b10 += c11 * p0;
            b11 += c11 * p1;
        }
        if constexpr (NB > 2) {
            const double c02 = Cp0[2];
            const double c12 = Cp1[2];
            a20 += c02 * p0;
            a21 += c02 * p1;
            b20 += c12 * p0;
            b21 += c12 * p1;
        }
        if constexpr (NB > 3) {
            const double c03 = Cp0[3];
            const double c13 = Cp1[3];
            a30 += c03 * p0;
            a31 += c03 * p1;
            b30 += c13 * p0;
            b31 += c13 * p1;
        }
        if constexpr (NB > 4) {
            const double c04 = Cp0[4];
            const double c14 = Cp1[4];
            a40 += c04 * p0;
            a41 += c04 * p1;
            b40 += c14 * p0;
            b41 += c14 * p1;
        }
        Tp += nh;
        Cp0 += NB;
        Cp1 += NB;
    }

    o0_0[0] = a00;
    o0_0[1] = a01;
    o1_0[0] = b00;
    o1_0[1] = b01;
    if constexpr (NB > 1) {
        o0_1[0] = a10;
        o0_1[1] = a11;
        o1_1[0] = b10;
        o1_1[1] = b11;
    }
    if constexpr (NB > 2) {
        o0_2[0] = a20;
        o0_2[1] = a21;
        o1_2[0] = b20;
        o1_2[1] = b21;
    }
    if constexpr (NB > 3) {
        o0_3[0] = a30;
        o0_3[1] = a31;
        o1_3[0] = b30;
        o1_3[1] = b31;
    }
    if constexpr (NB > 4) {
        o0_4[0] = a40;
        o0_4[1] = a41;
        o1_4[0] = b40;
        o1_4[1] = b41;
    }
}

#if defined(__AVX__)
// 4-latitude strip x 2 output components x NB levels (<= 10 AVX YMM accumulators for NB <= 5).
template <bool Accumulate, int NB>
inline void gemm_synth_pair_strip4(const double* OPENLBM_RESTRICT T_strip, int count, int nh,
                                   const double* OPENLBM_RESTRICT C0,
                                   const double* OPENLBM_RESTRICT C1, double* out0_base,
                                   double* out1_base, int jh, std::size_t level_stride) noexcept {
    double* OPENLBM_RESTRICT o0_0 = out0_base + jh;
    [[maybe_unused]] double* OPENLBM_RESTRICT o0_1 =
        (NB > 1) ? (out0_base + level_stride + jh) : nullptr;
    [[maybe_unused]] double* OPENLBM_RESTRICT o0_2 =
        (NB > 2) ? (out0_base + 2 * level_stride + jh) : nullptr;
    [[maybe_unused]] double* OPENLBM_RESTRICT o0_3 =
        (NB > 3) ? (out0_base + 3 * level_stride + jh) : nullptr;
    [[maybe_unused]] double* OPENLBM_RESTRICT o0_4 =
        (NB > 4) ? (out0_base + 4 * level_stride + jh) : nullptr;

    double* OPENLBM_RESTRICT o1_0 = out1_base + jh;
    [[maybe_unused]] double* OPENLBM_RESTRICT o1_1 =
        (NB > 1) ? (out1_base + level_stride + jh) : nullptr;
    [[maybe_unused]] double* OPENLBM_RESTRICT o1_2 =
        (NB > 2) ? (out1_base + 2 * level_stride + jh) : nullptr;
    [[maybe_unused]] double* OPENLBM_RESTRICT o1_3 =
        (NB > 3) ? (out1_base + 3 * level_stride + jh) : nullptr;
    [[maybe_unused]] double* OPENLBM_RESTRICT o1_4 =
        (NB > 4) ? (out1_base + 4 * level_stride + jh) : nullptr;

    double a00 = 0.0, a01 = 0.0, a02 = 0.0, a03 = 0.0;
    [[maybe_unused]] double a10 = 0.0, a11 = 0.0, a12 = 0.0, a13 = 0.0;
    [[maybe_unused]] double a20 = 0.0, a21 = 0.0, a22 = 0.0, a23 = 0.0;
    [[maybe_unused]] double a30 = 0.0, a31 = 0.0, a32 = 0.0, a33 = 0.0;
    [[maybe_unused]] double a40 = 0.0, a41 = 0.0, a42 = 0.0, a43 = 0.0;

    double b00 = 0.0, b01 = 0.0, b02 = 0.0, b03 = 0.0;
    [[maybe_unused]] double b10 = 0.0, b11 = 0.0, b12 = 0.0, b13 = 0.0;
    [[maybe_unused]] double b20 = 0.0, b21 = 0.0, b22 = 0.0, b23 = 0.0;
    [[maybe_unused]] double b30 = 0.0, b31 = 0.0, b32 = 0.0, b33 = 0.0;
    [[maybe_unused]] double b40 = 0.0, b41 = 0.0, b42 = 0.0, b43 = 0.0;

    if constexpr (Accumulate) {
        a00 = o0_0[0];
        a01 = o0_0[1];
        a02 = o0_0[2];
        a03 = o0_0[3];
        b00 = o1_0[0];
        b01 = o1_0[1];
        b02 = o1_0[2];
        b03 = o1_0[3];
        if constexpr (NB > 1) {
            a10 = o0_1[0];
            a11 = o0_1[1];
            a12 = o0_1[2];
            a13 = o0_1[3];
            b10 = o1_1[0];
            b11 = o1_1[1];
            b12 = o1_1[2];
            b13 = o1_1[3];
        }
        if constexpr (NB > 2) {
            a20 = o0_2[0];
            a21 = o0_2[1];
            a22 = o0_2[2];
            a23 = o0_2[3];
            b20 = o1_2[0];
            b21 = o1_2[1];
            b22 = o1_2[2];
            b23 = o1_2[3];
        }
        if constexpr (NB > 3) {
            a30 = o0_3[0];
            a31 = o0_3[1];
            a32 = o0_3[2];
            a33 = o0_3[3];
            b30 = o1_3[0];
            b31 = o1_3[1];
            b32 = o1_3[2];
            b33 = o1_3[3];
        }
        if constexpr (NB > 4) {
            a40 = o0_4[0];
            a41 = o0_4[1];
            a42 = o0_4[2];
            a43 = o0_4[3];
            b40 = o1_4[0];
            b41 = o1_4[1];
            b42 = o1_4[2];
            b43 = o1_4[3];
        }
    }

    const double* OPENLBM_RESTRICT Tp = T_strip;
    const double* OPENLBM_RESTRICT Cp0 = C0;
    const double* OPENLBM_RESTRICT Cp1 = C1;
    for (int i = 0; i < count; ++i) {
        const double p0 = Tp[0];
        const double p1 = Tp[1];
        const double p2 = Tp[2];
        const double p3 = Tp[3];

        const double c00 = Cp0[0];
        const double c10 = Cp1[0];
        a00 += c00 * p0;
        a01 += c00 * p1;
        a02 += c00 * p2;
        a03 += c00 * p3;
        b00 += c10 * p0;
        b01 += c10 * p1;
        b02 += c10 * p2;
        b03 += c10 * p3;

        if constexpr (NB > 1) {
            const double c01 = Cp0[1];
            const double c11 = Cp1[1];
            a10 += c01 * p0;
            a11 += c01 * p1;
            a12 += c01 * p2;
            a13 += c01 * p3;
            b10 += c11 * p0;
            b11 += c11 * p1;
            b12 += c11 * p2;
            b13 += c11 * p3;
        }
        if constexpr (NB > 2) {
            const double c02 = Cp0[2];
            const double c12 = Cp1[2];
            a20 += c02 * p0;
            a21 += c02 * p1;
            a22 += c02 * p2;
            a23 += c02 * p3;
            b20 += c12 * p0;
            b21 += c12 * p1;
            b22 += c12 * p2;
            b23 += c12 * p3;
        }
        if constexpr (NB > 3) {
            const double c03 = Cp0[3];
            const double c13 = Cp1[3];
            a30 += c03 * p0;
            a31 += c03 * p1;
            a32 += c03 * p2;
            a33 += c03 * p3;
            b30 += c13 * p0;
            b31 += c13 * p1;
            b32 += c13 * p2;
            b33 += c13 * p3;
        }
        if constexpr (NB > 4) {
            const double c04 = Cp0[4];
            const double c14 = Cp1[4];
            a40 += c04 * p0;
            a41 += c04 * p1;
            a42 += c04 * p2;
            a43 += c04 * p3;
            b40 += c14 * p0;
            b41 += c14 * p1;
            b42 += c14 * p2;
            b43 += c14 * p3;
        }
        Tp += nh;
        Cp0 += NB;
        Cp1 += NB;
    }

    o0_0[0] = a00;
    o0_0[1] = a01;
    o0_0[2] = a02;
    o0_0[3] = a03;
    o1_0[0] = b00;
    o1_0[1] = b01;
    o1_0[2] = b02;
    o1_0[3] = b03;
    if constexpr (NB > 1) {
        o0_1[0] = a10;
        o0_1[1] = a11;
        o0_1[2] = a12;
        o0_1[3] = a13;
        o1_1[0] = b10;
        o1_1[1] = b11;
        o1_1[2] = b12;
        o1_1[3] = b13;
    }
    if constexpr (NB > 2) {
        o0_2[0] = a20;
        o0_2[1] = a21;
        o0_2[2] = a22;
        o0_2[3] = a23;
        o1_2[0] = b20;
        o1_2[1] = b21;
        o1_2[2] = b22;
        o1_2[3] = b23;
    }
    if constexpr (NB > 3) {
        o0_3[0] = a30;
        o0_3[1] = a31;
        o0_3[2] = a32;
        o0_3[3] = a33;
        o1_3[0] = b30;
        o1_3[1] = b31;
        o1_3[2] = b32;
        o1_3[3] = b33;
    }
    if constexpr (NB > 4) {
        o0_4[0] = a40;
        o0_4[1] = a41;
        o0_4[2] = a42;
        o0_4[3] = a43;
        o1_4[0] = b40;
        o1_4[1] = b41;
        o1_4[2] = b42;
        o1_4[3] = b43;
    }
}
#endif

template <bool Accumulate, int NB>
inline void gemm_synth_pair_strip1(const double* OPENLBM_RESTRICT T_strip, int count, int nh,
                                   const double* OPENLBM_RESTRICT C0,
                                   const double* OPENLBM_RESTRICT C1, double* out0_base,
                                   double* out1_base, int jh, std::size_t level_stride) noexcept {
    double* OPENLBM_RESTRICT o0_0 = out0_base + jh;
    [[maybe_unused]] double* OPENLBM_RESTRICT o0_1 =
        (NB > 1) ? (out0_base + level_stride + jh) : nullptr;
    [[maybe_unused]] double* OPENLBM_RESTRICT o0_2 =
        (NB > 2) ? (out0_base + 2 * level_stride + jh) : nullptr;
    [[maybe_unused]] double* OPENLBM_RESTRICT o0_3 =
        (NB > 3) ? (out0_base + 3 * level_stride + jh) : nullptr;
    [[maybe_unused]] double* OPENLBM_RESTRICT o0_4 =
        (NB > 4) ? (out0_base + 4 * level_stride + jh) : nullptr;

    double* OPENLBM_RESTRICT o1_0 = out1_base + jh;
    [[maybe_unused]] double* OPENLBM_RESTRICT o1_1 =
        (NB > 1) ? (out1_base + level_stride + jh) : nullptr;
    [[maybe_unused]] double* OPENLBM_RESTRICT o1_2 =
        (NB > 2) ? (out1_base + 2 * level_stride + jh) : nullptr;
    [[maybe_unused]] double* OPENLBM_RESTRICT o1_3 =
        (NB > 3) ? (out1_base + 3 * level_stride + jh) : nullptr;
    [[maybe_unused]] double* OPENLBM_RESTRICT o1_4 =
        (NB > 4) ? (out1_base + 4 * level_stride + jh) : nullptr;

    double a0 = Accumulate ? o0_0[0] : 0.0;
    [[maybe_unused]] double a1 = (Accumulate && NB > 1) ? o0_1[0] : 0.0;
    [[maybe_unused]] double a2 = (Accumulate && NB > 2) ? o0_2[0] : 0.0;
    [[maybe_unused]] double a3 = (Accumulate && NB > 3) ? o0_3[0] : 0.0;
    [[maybe_unused]] double a4 = (Accumulate && NB > 4) ? o0_4[0] : 0.0;

    double b0 = Accumulate ? o1_0[0] : 0.0;
    [[maybe_unused]] double b1 = (Accumulate && NB > 1) ? o1_1[0] : 0.0;
    [[maybe_unused]] double b2 = (Accumulate && NB > 2) ? o1_2[0] : 0.0;
    [[maybe_unused]] double b3 = (Accumulate && NB > 3) ? o1_3[0] : 0.0;
    [[maybe_unused]] double b4 = (Accumulate && NB > 4) ? o1_4[0] : 0.0;

    const double* OPENLBM_RESTRICT Tp = T_strip;
    const double* OPENLBM_RESTRICT Cp0 = C0;
    const double* OPENLBM_RESTRICT Cp1 = C1;
    for (int i = 0; i < count; ++i) {
        const double p = Tp[0];
        a0 += Cp0[0] * p;
        b0 += Cp1[0] * p;
        if constexpr (NB > 1) {
            a1 += Cp0[1] * p;
            b1 += Cp1[1] * p;
        }
        if constexpr (NB > 2) {
            a2 += Cp0[2] * p;
            b2 += Cp1[2] * p;
        }
        if constexpr (NB > 3) {
            a3 += Cp0[3] * p;
            b3 += Cp1[3] * p;
        }
        if constexpr (NB > 4) {
            a4 += Cp0[4] * p;
            b4 += Cp1[4] * p;
        }
        Tp += nh;
        Cp0 += NB;
        Cp1 += NB;
    }

    o0_0[0] = a0;
    o1_0[0] = b0;
    if constexpr (NB > 1) {
        o0_1[0] = a1;
        o1_1[0] = b1;
    }
    if constexpr (NB > 2) {
        o0_2[0] = a2;
        o1_2[0] = b2;
    }
    if constexpr (NB > 3) {
        o0_3[0] = a3;
        o1_3[0] = b3;
    }
    if constexpr (NB > 4) {
        o0_4[0] = a4;
        o1_4[0] = b4;
    }
}

template <bool Accumulate, int NB>
inline void gemm_synth_pair_panel(const double* OPENLBM_RESTRICT T_table, int count, int jh_len,
                                  int table_stride, const double* OPENLBM_RESTRICT C0,
                                  const double* OPENLBM_RESTRICT C1, double* out0_base,
                                  double* out1_base, std::size_t level_stride) noexcept {
    int jh = 0;
#if defined(__AVX__)
    for (; jh + 4 <= jh_len; jh += 4) {
        gemm_synth_pair_strip4<Accumulate, NB>(T_table + jh, count, table_stride, C0, C1, out0_base,
                                               out1_base, jh, level_stride);
    }
#endif
    for (; jh + 2 <= jh_len; jh += 2) {
        gemm_synth_pair_strip2<Accumulate, NB>(T_table + jh, count, table_stride, C0, C1, out0_base,
                                               out1_base, jh, level_stride);
    }
    for (; jh < jh_len; ++jh) {
        gemm_synth_pair_strip1<Accumulate, NB>(T_table + jh, count, table_stride, C0, C1, out0_base,
                                               out1_base, jh, level_stride);
    }
}

template <bool Accumulate, int NB>
inline void
gemm_synth_quad_panel(const double* OPENLBM_RESTRICT T_table, int count, int jh_len,
                      int table_stride, const double* OPENLBM_RESTRICT C0,
                      const double* OPENLBM_RESTRICT C1, const double* OPENLBM_RESTRICT C2,
                      const double* OPENLBM_RESTRICT C3, double* out0_base, double* out1_base,
                      double* out2_base, double* out3_base, std::size_t level_stride) noexcept {
    // Tile latitude strips to match native SIMD register width (4 doubles on AVX, 2 on SSE2/NEON)
    // so active SIMD accumulators stay <= 12 registers and never spill to the stack.
    int jh = 0;
#if defined(__AVX__)
    for (; jh + 4 <= jh_len; jh += 4) {
        gemm_synth_pair_strip4<Accumulate, NB>(T_table + jh, count, table_stride, C0, C1, out0_base,
                                               out1_base, jh, level_stride);
        gemm_synth_pair_strip4<Accumulate, NB>(T_table + jh, count, table_stride, C2, C3, out2_base,
                                               out3_base, jh, level_stride);
    }
#endif
    for (; jh + 2 <= jh_len; jh += 2) {
        gemm_synth_pair_strip2<Accumulate, NB>(T_table + jh, count, table_stride, C0, C1, out0_base,
                                               out1_base, jh, level_stride);
        gemm_synth_pair_strip2<Accumulate, NB>(T_table + jh, count, table_stride, C2, C3, out2_base,
                                               out3_base, jh, level_stride);
    }
    for (; jh < jh_len; ++jh) {
        gemm_synth_pair_strip1<Accumulate, NB>(T_table + jh, count, table_stride, C0, C1, out0_base,
                                               out1_base, jh, level_stride);
        gemm_synth_pair_strip1<Accumulate, NB>(T_table + jh, count, table_stride, C2, C3, out2_base,
                                               out3_base, jh, level_stride);
    }
}

template <bool Accumulate, int NB>
inline void gemm_anal_panel_impl(const double* OPENLBM_RESTRICT T_table, int count, int jh_len,
                                 int table_stride, double alpha, const double* OPENLBM_RESTRICT in0,
                                 [[maybe_unused]] const double* OPENLBM_RESTRICT in1,
                                 [[maybe_unused]] const double* OPENLBM_RESTRICT in2,
                                 [[maybe_unused]] const double* OPENLBM_RESTRICT in3,
                                 [[maybe_unused]] const double* OPENLBM_RESTRICT in4,
                                 double* OPENLBM_RESTRICT out) noexcept {
    int i = 0;
    for (; i + 2 <= count; i += 2) {
        const double* OPENLBM_RESTRICT T0 = T_table + static_cast<std::size_t>(i) * table_stride;
        const double* OPENLBM_RESTRICT T1 = T0 + table_stride;
        double a00 = 0.0, a10 = 0.0;
        [[maybe_unused]] double a01 = 0.0, a11 = 0.0;
        [[maybe_unused]] double a02 = 0.0, a12 = 0.0;
        [[maybe_unused]] double a03 = 0.0, a13 = 0.0;
        [[maybe_unused]] double a04 = 0.0, a14 = 0.0;
        for (int jh = 0; jh < jh_len; ++jh) {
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
            if constexpr (NB > 4) {
                const double x4 = in4[jh];
                a04 += t0 * x4;
                a14 += t1 * x4;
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
            if constexpr (NB > 4) {
                dst0[4] += alpha * a04;
                dst1[4] += alpha * a14;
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
            if constexpr (NB > 4) {
                dst0[4] = alpha * a04;
                dst1[4] = alpha * a14;
            }
        }
    }
    if (i < count) {
        const double* OPENLBM_RESTRICT T0 = T_table + static_cast<std::size_t>(i) * table_stride;
        double a00 = 0.0;
        [[maybe_unused]] double a01 = 0.0;
        [[maybe_unused]] double a02 = 0.0;
        [[maybe_unused]] double a03 = 0.0;
        [[maybe_unused]] double a04 = 0.0;
        for (int jh = 0; jh < jh_len; ++jh) {
            const double t0 = T0[jh];
            a00 += t0 * in0[jh];
            if constexpr (NB > 1) a01 += t0 * in1[jh];
            if constexpr (NB > 2) a02 += t0 * in2[jh];
            if constexpr (NB > 3) a03 += t0 * in3[jh];
            if constexpr (NB > 4) a04 += t0 * in4[jh];
        }
        double* dst0 = out + static_cast<std::size_t>(i) * NB;
        if constexpr (Accumulate) {
            dst0[0] += alpha * a00;
            if constexpr (NB > 1) dst0[1] += alpha * a01;
            if constexpr (NB > 2) dst0[2] += alpha * a02;
            if constexpr (NB > 3) dst0[3] += alpha * a03;
            if constexpr (NB > 4) dst0[4] += alpha * a04;
        } else {
            dst0[0] = alpha * a00;
            if constexpr (NB > 1) dst0[1] = alpha * a01;
            if constexpr (NB > 2) dst0[2] = alpha * a02;
            if constexpr (NB > 3) dst0[3] = alpha * a03;
            if constexpr (NB > 4) dst0[4] = alpha * a04;
        }
    }
}

template <bool Accumulate, int NB>
inline void gemm_anal_pair_row(const double* OPENLBM_RESTRICT T0, int nh, double alphaR,
                               double alphaI, const double* OPENLBM_RESTRICT r0,
                               [[maybe_unused]] const double* OPENLBM_RESTRICT r1,
                               [[maybe_unused]] const double* OPENLBM_RESTRICT r2,
                               [[maybe_unused]] const double* OPENLBM_RESTRICT r3,
                               [[maybe_unused]] const double* OPENLBM_RESTRICT r4,
                               const double* OPENLBM_RESTRICT i0,
                               [[maybe_unused]] const double* OPENLBM_RESTRICT i1,
                               [[maybe_unused]] const double* OPENLBM_RESTRICT i2,
                               [[maybe_unused]] const double* OPENLBM_RESTRICT i3,
                               [[maybe_unused]] const double* OPENLBM_RESTRICT i4,
                               double* OPENLBM_RESTRICT dstR,
                               double* OPENLBM_RESTRICT dstI) noexcept {
    double ar0 = 0.0, ai0 = 0.0;
    [[maybe_unused]] double ar1 = 0.0, ai1 = 0.0;
    [[maybe_unused]] double ar2 = 0.0, ai2 = 0.0;
    [[maybe_unused]] double ar3 = 0.0, ai3 = 0.0;
    [[maybe_unused]] double ar4 = 0.0, ai4 = 0.0;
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
        if constexpr (NB > 4) {
            ar4 += t * r4[jh];
            ai4 += t * i4[jh];
        }
    }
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
        if constexpr (NB > 4) {
            dstR[4] += alphaR * ar4;
            dstI[4] += alphaI * ai4;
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
        if constexpr (NB > 4) {
            dstR[4] = alphaR * ar4;
            dstI[4] = alphaI * ai4;
        }
    }
}

template <bool Accumulate, int NB>
inline void gemm_anal_pair_panel(const double* OPENLBM_RESTRICT T_table, int count, int jh_len,
                                 int table_stride, double alphaR, double alphaI,
                                 const double* inR_base, const double* inI_base,
                                 std::size_t level_stride, double* OPENLBM_RESTRICT outR,
                                 double* OPENLBM_RESTRICT outI) noexcept {
    // 1 mode row x 2 components x NB levels = 2*NB accumulators (max 10 for NB=5).
    const double* OPENLBM_RESTRICT r0 = inR_base;
    [[maybe_unused]] const double* OPENLBM_RESTRICT r1 =
        (NB > 1) ? (inR_base + level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT r2 =
        (NB > 2) ? (inR_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT r3 =
        (NB > 3) ? (inR_base + 3 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT r4 =
        (NB > 4) ? (inR_base + 4 * level_stride) : nullptr;
    const double* OPENLBM_RESTRICT i0 = inI_base;
    [[maybe_unused]] const double* OPENLBM_RESTRICT i1 =
        (NB > 1) ? (inI_base + level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT i2 =
        (NB > 2) ? (inI_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT i3 =
        (NB > 3) ? (inI_base + 3 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT i4 =
        (NB > 4) ? (inI_base + 4 * level_stride) : nullptr;

    for (int i = 0; i < count; ++i) {
        const double* OPENLBM_RESTRICT T0 = T_table + static_cast<std::size_t>(i) * table_stride;
        gemm_anal_pair_row<Accumulate, NB>(T0, jh_len, alphaR, alphaI, r0, r1, r2, r3, r4, i0, i1,
                                           i2, i3, i4, outR + static_cast<std::size_t>(i) * NB,
                                           outI + static_cast<std::size_t>(i) * NB);
    }
}

template <bool Accumulate, int NB>
inline void gemm_anal_quad_panel(const double* OPENLBM_RESTRICT T_table, int count, int jh_len,
                                 int table_stride, double alpha0, double alpha1, double alpha2,
                                 double alpha3, const double* in0_base, const double* in1_base,
                                 const double* in2_base, const double* in3_base,
                                 std::size_t level_stride, double* OPENLBM_RESTRICT out0,
                                 double* OPENLBM_RESTRICT out1, double* OPENLBM_RESTRICT out2,
                                 double* OPENLBM_RESTRICT out3) noexcept {
    // Reuses each mode row T0[0..jh_len-1] across 4 outputs (curl_re, curl_im, div_re, div_im).
    // For NB <= 3, all 4*NB <= 12 accumulators stay in registers in a single jh sweep.
    // For NB >= 4, splits each L1-resident row T0 into two 2*NB <= 10 accumulator passes.
    const double* OPENLBM_RESTRICT x0_0 = in0_base;
    const double* OPENLBM_RESTRICT x1_0 = in1_base;
    const double* OPENLBM_RESTRICT x2_0 = in2_base;
    const double* OPENLBM_RESTRICT x3_0 = in3_base;
    [[maybe_unused]] const double* OPENLBM_RESTRICT x0_1 =
        (NB > 1) ? (in0_base + level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT x1_1 =
        (NB > 1) ? (in1_base + level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT x2_1 =
        (NB > 1) ? (in2_base + level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT x3_1 =
        (NB > 1) ? (in3_base + level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT x0_2 =
        (NB > 2) ? (in0_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT x1_2 =
        (NB > 2) ? (in1_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT x2_2 =
        (NB > 2) ? (in2_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT x3_2 =
        (NB > 2) ? (in3_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT x0_3 =
        (NB > 3) ? (in0_base + 3 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT x1_3 =
        (NB > 3) ? (in1_base + 3 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT x2_3 =
        (NB > 3) ? (in2_base + 3 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT x3_3 =
        (NB > 3) ? (in3_base + 3 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT x0_4 =
        (NB > 4) ? (in0_base + 4 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT x1_4 =
        (NB > 4) ? (in1_base + 4 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT x2_4 =
        (NB > 4) ? (in2_base + 4 * level_stride) : nullptr;
    [[maybe_unused]] const double* OPENLBM_RESTRICT x3_4 =
        (NB > 4) ? (in3_base + 4 * level_stride) : nullptr;

    for (int i = 0; i < count; ++i) {
        const double* OPENLBM_RESTRICT T0 = T_table + static_cast<std::size_t>(i) * table_stride;
        const std::size_t doff = static_cast<std::size_t>(i) * NB;
        if constexpr (NB <= 3) {
            double a0 = 0.0, b0 = 0.0, c0 = 0.0, d0 = 0.0;
            [[maybe_unused]] double a1 = 0.0, b1 = 0.0, c1 = 0.0, d1 = 0.0;
            [[maybe_unused]] double a2 = 0.0, b2 = 0.0, c2 = 0.0, d2 = 0.0;
            for (int jh = 0; jh < jh_len; ++jh) {
                const double t = T0[jh];
                a0 += t * x0_0[jh];
                b0 += t * x1_0[jh];
                c0 += t * x2_0[jh];
                d0 += t * x3_0[jh];
                if constexpr (NB > 1) {
                    a1 += t * x0_1[jh];
                    b1 += t * x1_1[jh];
                    c1 += t * x2_1[jh];
                    d1 += t * x3_1[jh];
                }
                if constexpr (NB > 2) {
                    a2 += t * x0_2[jh];
                    b2 += t * x1_2[jh];
                    c2 += t * x2_2[jh];
                    d2 += t * x3_2[jh];
                }
            }
            double* dst0 = out0 + doff;
            double* dst1 = out1 + doff;
            double* dst2 = out2 + doff;
            double* dst3 = out3 + doff;
            if constexpr (Accumulate) {
                dst0[0] += alpha0 * a0;
                dst1[0] += alpha1 * b0;
                dst2[0] += alpha2 * c0;
                dst3[0] += alpha3 * d0;
                if constexpr (NB > 1) {
                    dst0[1] += alpha0 * a1;
                    dst1[1] += alpha1 * b1;
                    dst2[1] += alpha2 * c1;
                    dst3[1] += alpha3 * d1;
                }
                if constexpr (NB > 2) {
                    dst0[2] += alpha0 * a2;
                    dst1[2] += alpha1 * b2;
                    dst2[2] += alpha2 * c2;
                    dst3[2] += alpha3 * d2;
                }
            } else {
                dst0[0] = alpha0 * a0;
                dst1[0] = alpha1 * b0;
                dst2[0] = alpha2 * c0;
                dst3[0] = alpha3 * d0;
                if constexpr (NB > 1) {
                    dst0[1] = alpha0 * a1;
                    dst1[1] = alpha1 * b1;
                    dst2[1] = alpha2 * c1;
                    dst3[1] = alpha3 * d1;
                }
                if constexpr (NB > 2) {
                    dst0[2] = alpha0 * a2;
                    dst1[2] = alpha1 * b2;
                    dst2[2] = alpha2 * c2;
                    dst3[2] = alpha3 * d2;
                }
            }
        } else {
            gemm_anal_pair_row<Accumulate, NB>(T0, jh_len, alpha0, alpha1, x0_0, x0_1, x0_2, x0_3,
                                               x0_4, x1_0, x1_1, x1_2, x1_3, x1_4, out0 + doff,
                                               out1 + doff);
            gemm_anal_pair_row<Accumulate, NB>(T0, jh_len, alpha2, alpha3, x2_0, x2_1, x2_2, x2_3,
                                               x2_4, x3_0, x3_1, x3_2, x3_3, x3_4, out2 + doff,
                                               out3 + doff);
        }
    }
}

template <bool Accumulate, int NB>
inline void gemm_anal_panel(const double* OPENLBM_RESTRICT T_table, int count, int jh_len,
                            int table_stride, double alpha, const double* in_base,
                            std::size_t level_stride, double* OPENLBM_RESTRICT out) noexcept {
    gemm_anal_panel_impl<Accumulate, NB>(T_table, count, jh_len, table_stride, alpha, in_base,
                                         (NB > 1) ? (in_base + level_stride) : nullptr,
                                         (NB > 2) ? (in_base + 2 * level_stride) : nullptr,
                                         (NB > 3) ? (in_base + 3 * level_stride) : nullptr,
                                         (NB > 4) ? (in_base + 4 * level_stride) : nullptr, out);
}

template <bool DoCurl, bool DoDiv, bool AccumulateOut, int NB>
inline void accumulate_curl_div_batch_zonal_parity(
    const double* OPENLBM_RESTRICT H_table, int offset, int count, int jh_begin, int jh_len,
    int table_stride, std::size_t level_stride, std::size_t nm, int parity,
    [[maybe_unused]] const double* Ar_base, [[maybe_unused]] const double* Br_base,
    [[maybe_unused]] double* curl_spec, [[maybe_unused]] double* div_spec,
    double* OPENLBM_RESTRICT c_pack) noexcept {
    if (count <= 0) return;
    const double* H = H_table + static_cast<std::size_t>(offset) * table_stride + jh_begin;
    if constexpr (DoCurl && DoDiv) {
        double* curl_buf = c_pack;
        double* div_buf = c_pack + static_cast<std::size_t>(count) * NB;
        gemm_anal_pair_panel<false, NB>(H, count, jh_len, table_stride, 1.0, -1.0, Ar_base, Br_base,
                                        level_stride, curl_buf, div_buf);
        for (int i = 0; i < count; ++i) {
            const int n = 2 * i + parity;
            for (int b = 0; b < NB; ++b) {
                const std::size_t off = static_cast<std::size_t>(b) * nm + n;
                if constexpr (AccumulateOut) {
                    curl_spec[off] += curl_buf[i * NB + b];
                    div_spec[off] += div_buf[i * NB + b];
                } else {
                    curl_spec[off] = curl_buf[i * NB + b];
                    div_spec[off] = div_buf[i * NB + b];
                }
            }
        }
    } else if constexpr (DoCurl) {
        gemm_anal_panel<false, NB>(H, count, jh_len, table_stride, 1.0, Ar_base, level_stride,
                                   c_pack);
        for (int i = 0; i < count; ++i) {
            const int n = 2 * i + parity;
            for (int b = 0; b < NB; ++b) {
                if constexpr (AccumulateOut) {
                    curl_spec[static_cast<std::size_t>(b) * nm + n] += c_pack[i * NB + b];
                } else {
                    curl_spec[static_cast<std::size_t>(b) * nm + n] = c_pack[i * NB + b];
                }
            }
        }
    } else if constexpr (DoDiv) {
        gemm_anal_panel<false, NB>(H, count, jh_len, table_stride, -1.0, Br_base, level_stride,
                                   c_pack);
        for (int i = 0; i < count; ++i) {
            const int n = 2 * i + parity;
            for (int b = 0; b < NB; ++b) {
                if constexpr (AccumulateOut) {
                    div_spec[static_cast<std::size_t>(b) * nm + n] += c_pack[i * NB + b];
                } else {
                    div_spec[static_cast<std::size_t>(b) * nm + n] = c_pack[i * NB + b];
                }
            }
        }
    }
}

template <bool DoCurl, bool DoDiv, bool AccumulateOut, int NB>
inline void accumulate_curl_div_batch_nonzonal_parity(
    const double* OPENLBM_RESTRICT P_table, const double* OPENLBM_RESTRICT H_table, int offset,
    int count, int jh_begin, int jh_len, int table_stride, std::size_t level_stride, std::size_t nm,
    int rbase, int parity, double md, [[maybe_unused]] const double* pAr,
    [[maybe_unused]] const double* pAi, [[maybe_unused]] const double* hAr,
    [[maybe_unused]] const double* hAi, [[maybe_unused]] const double* pBr,
    [[maybe_unused]] const double* pBi, [[maybe_unused]] const double* hBr,
    [[maybe_unused]] const double* hBi, [[maybe_unused]] double* curl_spec,
    [[maybe_unused]] double* div_spec, double* OPENLBM_RESTRICT c_pack) noexcept {
    if (count <= 0) return;
    const std::size_t row0 = static_cast<std::size_t>(offset) * table_stride + jh_begin;
    const double* P = P_table + row0;
    const double* H = H_table + row0;
    const std::size_t csz = static_cast<std::size_t>(count) * NB;

    double* cr_buf = c_pack;
    double* ci_buf = cr_buf + csz;
    double* dr_buf = ci_buf + csz;
    double* di_buf = dr_buf + csz;

    if constexpr (DoCurl && DoDiv) {
        // Single fused sweep over P and single fused sweep over H for all 4 outputs
        gemm_anal_quad_panel<false, NB>(P, count, jh_len, table_stride, -md, md, -md, md, pBi, pBr,
                                        pAi, pAr, level_stride, cr_buf, ci_buf, dr_buf, di_buf);
        gemm_anal_quad_panel<true, NB>(H, count, jh_len, table_stride, 1.0, 1.0, -1.0, -1.0, hAr,
                                       hAi, hBr, hBi, level_stride, cr_buf, ci_buf, dr_buf, di_buf);
        for (int i = 0; i < count; ++i) {
            const int ridx = rbase + 2 * (2 * i + parity);
            for (int b = 0; b < NB; ++b) {
                const std::size_t boff = static_cast<std::size_t>(b) * nm + ridx;
                double* cdst = curl_spec + boff;
                double* ddst = div_spec + boff;
                if constexpr (AccumulateOut) {
                    cdst[0] += cr_buf[i * NB + b];
                    cdst[1] += ci_buf[i * NB + b];
                    ddst[0] += dr_buf[i * NB + b];
                    ddst[1] += di_buf[i * NB + b];
                } else {
                    cdst[0] = cr_buf[i * NB + b];
                    cdst[1] = ci_buf[i * NB + b];
                    ddst[0] = dr_buf[i * NB + b];
                    ddst[1] = di_buf[i * NB + b];
                }
            }
        }
    } else if constexpr (DoCurl) {
        gemm_anal_pair_panel<false, NB>(P, count, jh_len, table_stride, -md, md, pBi, pBr,
                                        level_stride, cr_buf, ci_buf);
        gemm_anal_pair_panel<true, NB>(H, count, jh_len, table_stride, 1.0, 1.0, hAr, hAi,
                                       level_stride, cr_buf, ci_buf);
        for (int i = 0; i < count; ++i) {
            const int ridx = rbase + 2 * (2 * i + parity);
            for (int b = 0; b < NB; ++b) {
                double* dst = curl_spec + static_cast<std::size_t>(b) * nm + ridx;
                if constexpr (AccumulateOut) {
                    dst[0] += cr_buf[i * NB + b];
                    dst[1] += ci_buf[i * NB + b];
                } else {
                    dst[0] = cr_buf[i * NB + b];
                    dst[1] = ci_buf[i * NB + b];
                }
            }
        }
    } else if constexpr (DoDiv) {
        gemm_anal_pair_panel<false, NB>(P, count, jh_len, table_stride, -md, md, pAi, pAr,
                                        level_stride, dr_buf, di_buf);
        gemm_anal_pair_panel<true, NB>(H, count, jh_len, table_stride, -1.0, -1.0, hBr, hBi,
                                       level_stride, dr_buf, di_buf);
        for (int i = 0; i < count; ++i) {
            const int ridx = rbase + 2 * (2 * i + parity);
            for (int b = 0; b < NB; ++b) {
                double* dst = div_spec + static_cast<std::size_t>(b) * nm + ridx;
                if constexpr (AccumulateOut) {
                    dst[0] += dr_buf[i * NB + b];
                    dst[1] += di_buf[i * NB + b];
                } else {
                    dst[0] = dr_buf[i * NB + b];
                    dst[1] = di_buf[i * NB + b];
                }
            }
        }
    }
}

template <typename Fn> inline void dispatch_nb5(int nb, Fn&& fn) {
    switch (nb) {
    case 5:
        fn.template operator()<5>();
        break;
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

    int s = 4;
    while (s * 4 <= N) {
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
void SpectralTransform::fft_forward_batch(int jh0, int buf_jh0, int buf_nh,
                                          const double* OPENLBM_RESTRICT weights, double inv_n,
                                          const double* OPENLBM_RESTRICT grid_in, ThreadScratch& sc,
                                          double* OPENLBM_RESTRICT s_re,
                                          double* OPENLBM_RESTRICT s_im,
                                          double* OPENLBM_RESTRICT a_re,
                                          double* OPENLBM_RESTRICT a_im) const noexcept {
    const int N = nlon_;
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
        s_re[buf_jh0 + b] = w * (r0 + i0);
        a_re[buf_jh0 + b] = w * (r0 - i0);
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
        const std::size_t off = static_cast<std::size_t>(m) * static_cast<std::size_t>(buf_nh) +
                                static_cast<std::size_t>(buf_jh0);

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

void SpectralTransform::fft_forward_grid_strip(int jh_begin, int jh_len,
                                               const double* OPENLBM_RESTRICT grid_in,
                                               const double* OPENLBM_RESTRICT weights, double inv_n,
                                               ThreadScratch& sc, double* OPENLBM_RESTRICT s_re,
                                               double* OPENLBM_RESTRICT s_im,
                                               double* OPENLBM_RESTRICT a_re,
                                               double* OPENLBM_RESTRICT a_im) const noexcept {
    const int jh_end = jh_begin + jh_len;
    int jh = jh_begin;
    for (; jh + kFftBatch <= jh_end; jh += kFftBatch) {
        fft_forward_batch<kFftBatch>(jh, jh - jh_begin, jh_len, weights, inv_n, grid_in, sc, s_re,
                                     s_im, a_re, a_im);
    }
    int rem = jh_end - jh;
    if constexpr (kFftBatch >= 8) {
        if (rem >= 4) {
            fft_forward_batch<4>(jh, jh - jh_begin, jh_len, weights, inv_n, grid_in, sc, s_re, s_im,
                                 a_re, a_im);
            jh += 4;
            rem -= 4;
        }
    }
    if (rem >= 2) {
        fft_forward_batch<2>(jh, jh - jh_begin, jh_len, weights, inv_n, grid_in, sc, s_re, s_im,
                             a_re, a_im);
        jh += 2;
        rem -= 2;
    }
    if (rem == 1) {
        fft_forward_batch<1>(jh, jh - jh_begin, jh_len, weights, inv_n, grid_in, sc, s_re, s_im,
                             a_re, a_im);
    }
}

void SpectralTransform::fft_forward_grid(const double* OPENLBM_RESTRICT grid_in,
                                         const double* OPENLBM_RESTRICT weights, double inv_n,
                                         ThreadScratch& sc, double* OPENLBM_RESTRICT s_re,
                                         double* OPENLBM_RESTRICT s_im,
                                         double* OPENLBM_RESTRICT a_re,
                                         double* OPENLBM_RESTRICT a_im) const noexcept {
    fft_forward_grid_strip(0, nh_, grid_in, weights, inv_n, sc, s_re, s_im, a_re, a_im);
}

template <bool Scaled, int B>
void SpectralTransform::fft_inverse_batch(int jh0, int buf_jh0, int buf_nh,
                                          [[maybe_unused]] const double* OPENLBM_RESTRICT scale,
                                          const double* OPENLBM_RESTRICT s_re,
                                          const double* OPENLBM_RESTRICT s_im,
                                          const double* OPENLBM_RESTRICT a_re,
                                          const double* OPENLBM_RESTRICT a_im, ThreadScratch& sc,
                                          double* OPENLBM_RESTRICT grid_out) const noexcept {
    const int N = nlon_;
    double* OPENLBM_RESTRICT buf0_re = sc.fft_buf0_re.data();
    double* OPENLBM_RESTRICT buf0_im = sc.fft_buf0_im.data();
    double* OPENLBM_RESTRICT buf1_re = sc.fft_buf1_re.data();
    double* OPENLBM_RESTRICT buf1_im = sc.fft_buf1_im.data();

    // Pack natural-order active modes m = 0 and m = 1..T (conjugate pair at N - m)
    for (int b = 0; b < B; ++b) {
        const double sr0 = s_re[buf_jh0 + b];
        const double ar0 = a_re[buf_jh0 + b];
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
        const std::size_t off = static_cast<std::size_t>(m) * static_cast<std::size_t>(buf_nh) +
                                static_cast<std::size_t>(buf_jh0);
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
void SpectralTransform::fft_inverse_grid_strip(
    int jh_begin, int jh_len, const double* OPENLBM_RESTRICT scale,
    const double* OPENLBM_RESTRICT s_re, const double* OPENLBM_RESTRICT s_im,
    const double* OPENLBM_RESTRICT a_re, const double* OPENLBM_RESTRICT a_im, ThreadScratch& sc,
    double* OPENLBM_RESTRICT grid_out) const noexcept {
    const int jh_end = jh_begin + jh_len;
    int jh = jh_begin;
    for (; jh + kFftBatch <= jh_end; jh += kFftBatch) {
        fft_inverse_batch<Scaled, kFftBatch>(jh, jh - jh_begin, jh_len, scale, s_re, s_im, a_re,
                                             a_im, sc, grid_out);
    }
    int rem = jh_end - jh;
    if constexpr (kFftBatch >= 8) {
        if (rem >= 4) {
            fft_inverse_batch<Scaled, 4>(jh, jh - jh_begin, jh_len, scale, s_re, s_im, a_re, a_im,
                                         sc, grid_out);
            jh += 4;
            rem -= 4;
        }
    }
    if (rem >= 2) {
        fft_inverse_batch<Scaled, 2>(jh, jh - jh_begin, jh_len, scale, s_re, s_im, a_re, a_im, sc,
                                     grid_out);
        jh += 2;
        rem -= 2;
    }
    if (rem == 1) {
        fft_inverse_batch<Scaled, 1>(jh, jh - jh_begin, jh_len, scale, s_re, s_im, a_re, a_im, sc,
                                     grid_out);
    }
}

template <bool Scaled>
void SpectralTransform::fft_inverse_grid(const double* OPENLBM_RESTRICT scale,
                                         const double* OPENLBM_RESTRICT s_re,
                                         const double* OPENLBM_RESTRICT s_im,
                                         const double* OPENLBM_RESTRICT a_re,
                                         const double* OPENLBM_RESTRICT a_im, ThreadScratch& sc,
                                         double* OPENLBM_RESTRICT grid_out) const noexcept {
    fft_inverse_grid_strip<Scaled>(0, nh_, scale, s_re, s_im, a_re, a_im, sc, grid_out);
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
    g2s_multi_batch(grid_in, spec_out, nfields, nlev, grid_stride);
}

void SpectralTransform::g2s_batch_impl(const double* grid_in, double* spec_out, int nlev,
                                       std::size_t grid_stride, ThreadScratch& sc) const noexcept {
    g2s_multi_batch_impl(&grid_in, &spec_out, 1, nlev, grid_stride, sc);
}

void SpectralTransform::g2s_multi_batch(const double* const* grid_fields,
                                        double* const* spec_fields, int nfields, int nlev,
                                        std::size_t grid_stride) const {
    if (nfields <= 0 || nlev <= 0 || !grid_fields || !spec_fields) return;
    const std::size_t total =
        checked_mul_size(static_cast<std::size_t>(nfields), static_cast<std::size_t>(nlev),
                         "g2s_multi_batch nfields * nlev");
    if (total == 1) {
        g2s_2d(grid_fields[0], spec_fields[0]);
        return;
    }
    if (ThreadScratch* bound = get_bound_scratch(this)) {
        g2s_multi_batch_impl(grid_fields, spec_fields, nfields, nlev, grid_stride, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1);
    g2s_multi_batch_impl(grid_fields, spec_fields, nfields, nlev, grid_stride,
                         lease.for_current_thread());
}

void SpectralTransform::g2s_multi_batch_impl(const double* const* grid_fields,
                                             double* const* spec_fields, int nfields, int nlev,
                                             std::size_t grid_stride,
                                             ThreadScratch& sc) const noexcept {
    if (nfields <= 0 || nlev <= 0 || !grid_fields || !spec_fields) return;
    const std::size_t nf = static_cast<std::size_t>(nfields);
    const std::size_t nl = static_cast<std::size_t>(nlev);
    if (nf > std::numeric_limits<std::size_t>::max() / nl) return;
    const std::size_t total = nf * nl;
    if (total == 1) {
        g2s_2d_impl(grid_fields[0], spec_fields[0], sc);
        return;
    }
    const int N = nlon_;
    const int nh = nh_;
    const double inv_n = 1.0 / static_cast<double>(N);
    const std::size_t gstride =
        (grid_stride != 0) ? grid_stride
                           : (static_cast<std::size_t>(nlat_) * static_cast<std::size_t>(N));
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const std::size_t panel_cap = sc.sA_re.size();
    const int vec_panel =
        (nh >= 2 ||
         static_cast<std::size_t>(kMaxVectorPanel) * static_cast<std::size_t>(T_ + 1) <= panel_cap)
            ? kMaxVectorPanel
            : kVectorBatch;
    const int scalar_panel = 2 * vec_panel;
    const std::size_t nlev_sz = static_cast<std::size_t>(nlev);

    double* sA_re = sc.sA_re.data();
    double* sA_im = sc.sA_im.data();
    double* aA_re = sc.aA_re.data();
    double* aA_im = sc.aA_im.data();
    double* sB_re = sc.sB_re.data();
    double* sB_im = sc.sB_im.data();
    double* aB_re = sc.aB_re.data();
    double* aB_im = sc.aB_im.data();
    double* c_pack = sc.c_pack.data();

    for (std::size_t s0 = 0; s0 < total; s0 += static_cast<std::size_t>(scalar_panel)) {
        const int nb =
            static_cast<int>(std::min(static_cast<std::size_t>(scalar_panel), total - s0));
        const int nb0 = std::min(vec_panel, nb);
        const int nb1 = nb - nb0;

        const double* slice_grid[kMaxScalarPanel];
        double* slice_spec[kMaxScalarPanel];
        for (int s = 0; s < nb; ++s) {
            const std::size_t idx = s0 + static_cast<std::size_t>(s);
            const std::size_t f = idx / nlev_sz;
            const std::size_t k = idx % nlev_sz;
            slice_grid[s] = grid_fields[f] + k * gstride;
            slice_spec[s] = spec_fields[f] + k * nm;
        }

        for_each_lat_strip(
            nh, T_, std::max(nb0, nb1), panel_cap,
            [&](int jh_begin, int jh_len, std::size_t strip_stride, int strip_idx) noexcept {
                // Batched Stockham forward FFTs into cache-compact level-major padded panel buffers
                for (int b = 0; b < nb0; ++b) {
                    const std::size_t boff = static_cast<std::size_t>(b) * strip_stride;
                    fft_forward_grid_strip(jh_begin, jh_len, slice_grid[b], w_half_nh_.data(),
                                           inv_n, sc, sA_re + boff, sA_im + boff, aA_re + boff,
                                           aA_im + boff);
                }
                for (int b = 0; b < nb1; ++b) {
                    const std::size_t boff = static_cast<std::size_t>(b) * strip_stride;
                    fft_forward_grid_strip(jh_begin, jh_len, slice_grid[nb0 + b], w_half_nh_.data(),
                                           inv_n, sc, sB_re + boff, sB_im + boff, aB_re + boff,
                                           aB_im + boff);
                }

                // Batched Legendre integration per wavenumber m
                for (int m = 0; m <= T_; ++m) {
                    const int eo = even_offset_[static_cast<std::size_t>(m)];
                    const int oo = odd_offset_[static_cast<std::size_t>(m)];
                    const int ne = even_count_[static_cast<std::size_t>(m)];
                    const int no = odd_count_[static_cast<std::size_t>(m)];
                    const std::size_t moff =
                        static_cast<std::size_t>(m) * static_cast<std::size_t>(jh_len);
                    const double* Pe =
                        P_even_.data() + static_cast<std::size_t>(eo) * nh + jh_begin;
                    const double* Po = P_odd_.data() + static_cast<std::size_t>(oo) * nh + jh_begin;

                    auto run_tile = [&](int tile_nb, double* const* spec_ptrs,
                                        const double* sr_base, const double* si_base,
                                        const double* ar_base, const double* ai_base) {
                        dispatch_nb5(tile_nb, [&]<int NB>() {
                            if (m == 0) {
                                gemm_anal_panel<false, NB>(Pe, ne, jh_len, nh, 1.0, sr_base,
                                                           strip_stride, c_pack);
                                if (strip_idx == 0) {
                                    for (int ie = 0; ie < ne; ++ie) {
                                        for (int b = 0; b < NB; ++b) {
                                            spec_ptrs[b][2 * ie] = c_pack[ie * NB + b];
                                        }
                                    }
                                } else {
                                    for (int ie = 0; ie < ne; ++ie) {
                                        for (int b = 0; b < NB; ++b) {
                                            spec_ptrs[b][2 * ie] += c_pack[ie * NB + b];
                                        }
                                    }
                                }
                                if (no > 0) {
                                    gemm_anal_panel<false, NB>(Po, no, jh_len, nh, 1.0, ar_base,
                                                               strip_stride, c_pack);
                                    if (strip_idx == 0) {
                                        for (int io = 0; io < no; ++io) {
                                            for (int b = 0; b < NB; ++b) {
                                                spec_ptrs[b][2 * io + 1] = c_pack[io * NB + b];
                                            }
                                        }
                                    } else {
                                        for (int io = 0; io < no; ++io) {
                                            for (int b = 0; b < NB; ++b) {
                                                spec_ptrs[b][2 * io + 1] += c_pack[io * NB + b];
                                            }
                                        }
                                    }
                                }
                            } else {
                                const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
                                double* vr_buf = c_pack;
                                double* vi_buf = c_pack + static_cast<std::size_t>(ne) * NB;
                                gemm_anal_pair_panel<false, NB>(Pe, ne, jh_len, nh, 1.0, 1.0,
                                                                sr_base, si_base, strip_stride,
                                                                vr_buf, vi_buf);
                                if (strip_idx == 0) {
                                    for (int ie = 0; ie < ne; ++ie) {
                                        const int ridx = rbase + 2 * (2 * ie);
                                        for (int b = 0; b < NB; ++b) {
                                            double* dst = spec_ptrs[b] + ridx;
                                            dst[0] = vr_buf[ie * NB + b];
                                            dst[1] = vi_buf[ie * NB + b];
                                        }
                                    }
                                } else {
                                    for (int ie = 0; ie < ne; ++ie) {
                                        const int ridx = rbase + 2 * (2 * ie);
                                        for (int b = 0; b < NB; ++b) {
                                            double* dst = spec_ptrs[b] + ridx;
                                            dst[0] += vr_buf[ie * NB + b];
                                            dst[1] += vi_buf[ie * NB + b];
                                        }
                                    }
                                }
                                if (no > 0) {
                                    double* or_buf = c_pack;
                                    double* oi_buf = c_pack + static_cast<std::size_t>(no) * NB;
                                    gemm_anal_pair_panel<false, NB>(Po, no, jh_len, nh, 1.0, 1.0,
                                                                    ar_base, ai_base, strip_stride,
                                                                    or_buf, oi_buf);
                                    if (strip_idx == 0) {
                                        for (int io = 0; io < no; ++io) {
                                            const int ridx = rbase + 2 * (2 * io + 1);
                                            for (int b = 0; b < NB; ++b) {
                                                double* dst = spec_ptrs[b] + ridx;
                                                dst[0] = or_buf[io * NB + b];
                                                dst[1] = oi_buf[io * NB + b];
                                            }
                                        }
                                    } else {
                                        for (int io = 0; io < no; ++io) {
                                            const int ridx = rbase + 2 * (2 * io + 1);
                                            for (int b = 0; b < NB; ++b) {
                                                double* dst = spec_ptrs[b] + ridx;
                                                dst[0] += or_buf[io * NB + b];
                                                dst[1] += oi_buf[io * NB + b];
                                            }
                                        }
                                    }
                                }
                            }
                        });
                    };

                    run_tile(nb0, slice_spec, sA_re + moff, sA_im + moff, aA_re + moff,
                             aA_im + moff);
                    if (nb1 > 0) {
                        run_tile(nb1, slice_spec + nb0, sB_re + moff, sB_im + moff, aB_re + moff,
                                 aB_im + moff);
                    }
                }
            });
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
    s2g_multi_batch(spec_in, grid_out, nfields, nlev, grid_stride);
}

void SpectralTransform::s2g_batch_impl(const double* spec_in, double* grid_out, int nlev,
                                       std::size_t grid_stride, ThreadScratch& sc) const noexcept {
    s2g_multi_batch_impl(&spec_in, &grid_out, 1, nlev, grid_stride, sc);
}

void SpectralTransform::s2g_multi_batch(const double* const* spec_fields,
                                        double* const* grid_fields, int nfields, int nlev,
                                        std::size_t grid_stride) const {
    if (nfields <= 0 || nlev <= 0 || !spec_fields || !grid_fields) return;
    const std::size_t total =
        checked_mul_size(static_cast<std::size_t>(nfields), static_cast<std::size_t>(nlev),
                         "s2g_multi_batch nfields * nlev");
    if (total == 1) {
        s2g_2d(spec_fields[0], grid_fields[0]);
        return;
    }
    if (ThreadScratch* bound = get_bound_scratch(this)) {
        s2g_multi_batch_impl(spec_fields, grid_fields, nfields, nlev, grid_stride, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1);
    s2g_multi_batch_impl(spec_fields, grid_fields, nfields, nlev, grid_stride,
                         lease.for_current_thread());
}

void SpectralTransform::s2g_multi_batch_impl(const double* const* spec_fields,
                                             double* const* grid_fields, int nfields, int nlev,
                                             std::size_t grid_stride,
                                             ThreadScratch& sc) const noexcept {
    if (nfields <= 0 || nlev <= 0 || !spec_fields || !grid_fields) return;
    const std::size_t nf = static_cast<std::size_t>(nfields);
    const std::size_t nl = static_cast<std::size_t>(nlev);
    if (nf > std::numeric_limits<std::size_t>::max() / nl) return;
    const std::size_t total = nf * nl;
    if (total == 1) {
        s2g_2d_impl(spec_fields[0], grid_fields[0], sc);
        return;
    }
    const int nh = nh_;
    const std::size_t gstride =
        (grid_stride != 0) ? grid_stride
                           : (static_cast<std::size_t>(nlat_) * static_cast<std::size_t>(nlon_));
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const std::size_t panel_cap = sc.sA_re.size();
    const int vec_panel =
        (nh >= 2 ||
         static_cast<std::size_t>(kMaxVectorPanel) * static_cast<std::size_t>(T_ + 1) <= panel_cap)
            ? kMaxVectorPanel
            : kVectorBatch;
    const int scalar_panel = 2 * vec_panel;
    const std::size_t nlev_sz = static_cast<std::size_t>(nlev);

    double* sA_re = sc.sA_re.data();
    double* sA_im = sc.sA_im.data();
    double* aA_re = sc.aA_re.data();
    double* aA_im = sc.aA_im.data();
    double* sB_re = sc.sB_re.data();
    double* sB_im = sc.sB_im.data();
    double* aB_re = sc.aB_re.data();
    double* aB_im = sc.aB_im.data();
    double* c_pack = sc.c_pack.data();

    for (std::size_t s0 = 0; s0 < total; s0 += static_cast<std::size_t>(scalar_panel)) {
        const int nb =
            static_cast<int>(std::min(static_cast<std::size_t>(scalar_panel), total - s0));
        const int nb0 = std::min(vec_panel, nb);
        const int nb1 = nb - nb0;

        const double* slice_spec[kMaxScalarPanel];
        double* slice_grid[kMaxScalarPanel];
        for (int s = 0; s < nb; ++s) {
            const std::size_t idx = s0 + static_cast<std::size_t>(s);
            const std::size_t f = idx / nlev_sz;
            const std::size_t k = idx % nlev_sz;
            slice_spec[s] = spec_fields[f] + k * nm;
            slice_grid[s] = grid_fields[f] + k * gstride;
        }

        for_each_lat_strip(
            nh, T_, std::max(nb0, nb1), panel_cap,
            [&](int jh_begin, int jh_len, std::size_t strip_stride, int /*strip_idx*/) noexcept {
                // Batched Legendre synthesis per wavenumber m (Re+Im fused per table sweep)
                for (int m = 0; m <= T_; ++m) {
                    const int eo = even_offset_[static_cast<std::size_t>(m)];
                    const int oo = odd_offset_[static_cast<std::size_t>(m)];
                    const int ne = even_count_[static_cast<std::size_t>(m)];
                    const int no = odd_count_[static_cast<std::size_t>(m)];
                    const std::size_t moff =
                        static_cast<std::size_t>(m) * static_cast<std::size_t>(jh_len);
                    const double* Pe =
                        P_even_.data() + static_cast<std::size_t>(eo) * nh + jh_begin;
                    const double* Po = P_odd_.data() + static_cast<std::size_t>(oo) * nh + jh_begin;

                    auto run_tile = [&](int tile_nb, const double* const* spec_ptrs,
                                        double* sr_base, double* si_base, double* ar_base,
                                        double* ai_base) {
                        dispatch_nb5(tile_nb, [&]<int NB>() {
                            if (m == 0) {
                                for (int ie = 0; ie < ne; ++ie) {
                                    for (int b = 0; b < NB; ++b) {
                                        c_pack[ie * NB + b] = spec_ptrs[b][2 * ie];
                                    }
                                }
                                gemm_synth_panel<false, NB>(Pe, ne, jh_len, nh, c_pack, sr_base,
                                                            strip_stride);

                                if (no > 0) {
                                    for (int io = 0; io < no; ++io) {
                                        for (int b = 0; b < NB; ++b) {
                                            c_pack[io * NB + b] = spec_ptrs[b][2 * io + 1];
                                        }
                                    }
                                    gemm_synth_panel<false, NB>(Po, no, jh_len, nh, c_pack, ar_base,
                                                                strip_stride);
                                } else {
                                    for (int b = 0; b < NB; ++b) {
                                        std::fill_n(ar_base +
                                                        static_cast<std::size_t>(b) * strip_stride,
                                                    static_cast<std::size_t>(jh_len), 0.0);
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
                                gemm_synth_pair_panel<false, NB>(Pe, ne, jh_len, nh, cr_buf, ci_buf,
                                                                 sr_base, si_base, strip_stride);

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
                                    gemm_synth_pair_panel<false, NB>(Po, no, jh_len, nh, or_buf,
                                                                     oi_buf, ar_base, ai_base,
                                                                     strip_stride);
                                } else {
                                    for (int b = 0; b < NB; ++b) {
                                        const std::size_t boff =
                                            static_cast<std::size_t>(b) * strip_stride;
                                        std::fill_n(ar_base + boff,
                                                    static_cast<std::size_t>(jh_len), 0.0);
                                        std::fill_n(ai_base + boff,
                                                    static_cast<std::size_t>(jh_len), 0.0);
                                    }
                                }
                            }
                        });
                    };

                    run_tile(nb0, slice_spec, sA_re + moff, sA_im + moff, aA_re + moff,
                             aA_im + moff);
                    if (nb1 > 0) {
                        run_tile(nb1, slice_spec + nb0, sB_re + moff, sB_im + moff, aB_re + moff,
                                 aB_im + moff);
                    }
                }

                // Batched Stockham inverse FFTs from cache-compact level-major padded panel buffers
                for (int b = 0; b < nb0; ++b) {
                    const std::size_t boff = static_cast<std::size_t>(b) * strip_stride;
                    fft_inverse_grid_strip<false>(jh_begin, jh_len, nullptr, sA_re + boff,
                                                  sA_im + boff, aA_re + boff, aA_im + boff, sc,
                                                  slice_grid[b]);
                }
                for (int b = 0; b < nb1; ++b) {
                    const std::size_t boff = static_cast<std::size_t>(b) * strip_stride;
                    fft_inverse_grid_strip<false>(jh_begin, jh_len, nullptr, sB_re + boff,
                                                  sB_im + boff, aB_re + boff, aB_im + boff, sc,
                                                  slice_grid[nb0 + b]);
                }
            });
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
    const std::size_t panel_cap = sc.sA_re.size();
    const int vec_panel =
        (nh >= 2 ||
         static_cast<std::size_t>(kMaxVectorPanel) * static_cast<std::size_t>(T_ + 1) <= panel_cap)
            ? kMaxVectorPanel
            : kVectorBatch;

    double* su_re = sc.sA_re.data();
    double* su_im = sc.sA_im.data();
    double* au_re = sc.aA_re.data();
    double* au_im = sc.aA_im.data();
    double* sv_re = sc.sB_re.data();
    double* sv_im = sc.sB_im.data();
    double* av_re = sc.aB_re.data();
    double* av_im = sc.aB_im.data();
    double* c_pack = sc.c_pack.data();

    for (int k0 = 0; k0 < nlev; k0 += vec_panel) {
        const int nb = std::min(vec_panel, nlev - k0);
        const double* vor_base = vor_spec + static_cast<std::size_t>(k0) * nm;
        const double* div_base = div_spec + static_cast<std::size_t>(k0) * nm;

        for_each_lat_strip(
            nh, T_, nb, panel_cap,
            [&](int jh_begin, int jh_len, std::size_t strip_stride, int /*strip_idx*/) noexcept {
                dispatch_nb5(nb, [&]<int NB>() {
                    for (int m = 0; m <= T_; ++m) {
                        const int eo = even_offset_[static_cast<std::size_t>(m)];
                        const int oo = odd_offset_[static_cast<std::size_t>(m)];
                        const int ne = even_count_[static_cast<std::size_t>(m)];
                        const int no = odd_count_[static_cast<std::size_t>(m)];
                        const std::size_t moff =
                            static_cast<std::size_t>(m) * static_cast<std::size_t>(jh_len);

                        double* sur = su_re + moff;
                        double* aur = au_re + moff;
                        double* svr = sv_re + moff;
                        double* avr = av_re + moff;
                        const double* Pe =
                            P_even_.data() + static_cast<std::size_t>(eo) * nh + jh_begin;
                        const double* He =
                            H_even_.data() + static_cast<std::size_t>(eo) * nh + jh_begin;
                        const double* Po =
                            P_odd_.data() + static_cast<std::size_t>(oo) * nh + jh_begin;
                        const double* Ho =
                            H_odd_.data() + static_cast<std::size_t>(oo) * nh + jh_begin;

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
                            gemm_synth_pair_panel<false, NB>(He, ne, jh_len, nh, c_npsi, c_chi, aur,
                                                             avr, strip_stride);

                            if (no > 0) {
                                double* o_npsi = c_pack;
                                double* o_chi = c_pack + static_cast<std::size_t>(no) * NB;
                                for (int io = 0; io < no; ++io) {
                                    const int n = 2 * io + 1;
                                    const double ilap = grid_.inv_lap[static_cast<std::size_t>(n)];
                                    for (int b = 0; b < NB; ++b) {
                                        const std::size_t idx =
                                            static_cast<std::size_t>(b) * nm + n;
                                        o_npsi[io * NB + b] = -(ilap * vor_base[idx]);
                                        o_chi[io * NB + b] = ilap * div_base[idx];
                                    }
                                }
                                gemm_synth_pair_panel<false, NB>(Ho, no, jh_len, nh, o_npsi, o_chi,
                                                                 sur, svr, strip_stride);
                            } else {
                                for (int b = 0; b < NB; ++b) {
                                    const std::size_t boff =
                                        static_cast<std::size_t>(b) * strip_stride;
                                    std::fill_n(sur + boff, static_cast<std::size_t>(jh_len), 0.0);
                                    std::fill_n(svr + boff, static_cast<std::size_t>(jh_len), 0.0);
                                }
                            }
                        } else {
                            double* sui = su_im + moff;
                            double* aui = au_im + moff;
                            double* svi = sv_im + moff;
                            double* avi = av_im + moff;
                            const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
                            const double md = static_cast<double>(m);

                            // Even modes: pack 4 coefficients at a time (4 * ne * 5 <= 8 * ne * 4)
                            // so c_pack stays within the kVectorBatch=4 ThreadScratch allocation.
                            const std::size_t esz = static_cast<std::size_t>(ne) * NB;
                            double* e0 = c_pack;
                            double* e1 = e0 + esz;
                            double* e2 = e1 + esz;
                            double* e3 = e2 + esz;
                            for (int ie = 0; ie < ne; ++ie) {
                                const int n = m + 2 * ie;
                                const int ridx = rbase + 2 * (2 * ie);
                                const double ilap = grid_.inv_lap[static_cast<std::size_t>(n)];
                                const double m_ilap = md * ilap;
                                for (int b = 0; b < NB; ++b) {
                                    const std::size_t idx = static_cast<std::size_t>(b) * nm + ridx;
                                    const int off = ie * NB + b;
                                    e0[off] = -m_ilap * div_base[idx + 1];
                                    e1[off] = m_ilap * div_base[idx];
                                    e2[off] = -m_ilap * vor_base[idx + 1];
                                    e3[off] = m_ilap * vor_base[idx];
                                }
                            }
                            gemm_synth_quad_panel<false, NB>(Pe, ne, jh_len, nh, e0, e1, e2, e3,
                                                             sur, sui, svr, svi, strip_stride);

                            for (int ie = 0; ie < ne; ++ie) {
                                const int n = m + 2 * ie;
                                const int ridx = rbase + 2 * (2 * ie);
                                const double ilap = grid_.inv_lap[static_cast<std::size_t>(n)];
                                for (int b = 0; b < NB; ++b) {
                                    const std::size_t idx = static_cast<std::size_t>(b) * nm + ridx;
                                    const int off = ie * NB + b;
                                    e0[off] = -ilap * vor_base[idx];
                                    e1[off] = -ilap * vor_base[idx + 1];
                                    e2[off] = ilap * div_base[idx];
                                    e3[off] = ilap * div_base[idx + 1];
                                }
                            }
                            gemm_synth_quad_panel<false, NB>(He, ne, jh_len, nh, e0, e1, e2, e3,
                                                             aur, aui, avr, avi, strip_stride);

                            // Odd modes: P -> accumulate into (aur, aui, avr, avi), H -> accumulate
                            // into (sur, sui, svr, svi)
                            if (no > 0) {
                                const std::size_t osz = static_cast<std::size_t>(no) * NB;
                                double* o0 = c_pack;
                                double* o1 = o0 + osz;
                                double* o2 = o1 + osz;
                                double* o3 = o2 + osz;
                                for (int io = 0; io < no; ++io) {
                                    const int n = m + 2 * io + 1;
                                    const int ridx = rbase + 2 * (2 * io + 1);
                                    const double ilap = grid_.inv_lap[static_cast<std::size_t>(n)];
                                    const double m_ilap = md * ilap;
                                    for (int b = 0; b < NB; ++b) {
                                        const std::size_t idx =
                                            static_cast<std::size_t>(b) * nm + ridx;
                                        const int off = io * NB + b;
                                        o0[off] = -m_ilap * div_base[idx + 1];
                                        o1[off] = m_ilap * div_base[idx];
                                        o2[off] = -m_ilap * vor_base[idx + 1];
                                        o3[off] = m_ilap * vor_base[idx];
                                    }
                                }
                                gemm_synth_quad_panel<true, NB>(Po, no, jh_len, nh, o0, o1, o2, o3,
                                                                aur, aui, avr, avi, strip_stride);

                                for (int io = 0; io < no; ++io) {
                                    const int n = m + 2 * io + 1;
                                    const int ridx = rbase + 2 * (2 * io + 1);
                                    const double ilap = grid_.inv_lap[static_cast<std::size_t>(n)];
                                    for (int b = 0; b < NB; ++b) {
                                        const std::size_t idx =
                                            static_cast<std::size_t>(b) * nm + ridx;
                                        const int off = io * NB + b;
                                        o0[off] = -ilap * vor_base[idx];
                                        o1[off] = -ilap * vor_base[idx + 1];
                                        o2[off] = ilap * div_base[idx];
                                        o3[off] = ilap * div_base[idx + 1];
                                    }
                                }
                                gemm_synth_quad_panel<true, NB>(Ho, no, jh_len, nh, o0, o1, o2, o3,
                                                                sur, sui, svr, svi, strip_stride);
                            }
                        }
                    }
                });

                // Batched Stockham inverse FFTs for u and v across all levels in the active panel
                for (int b = 0; b < nb; ++b) {
                    const std::size_t boff = static_cast<std::size_t>(b) * strip_stride;
                    double* uk = u_grid + static_cast<std::size_t>(k0 + b) * gstride;
                    double* vk = v_grid + static_cast<std::size_t>(k0 + b) * gstride;
                    fft_inverse_grid_strip<true>(jh_begin, jh_len, inv_a_cos_nh_.data(),
                                                 su_re + boff, su_im + boff, au_re + boff,
                                                 au_im + boff, sc, uk);
                    fft_inverse_grid_strip<true>(jh_begin, jh_len, inv_a_cos_nh_.data(),
                                                 sv_re + boff, sv_im + boff, av_re + boff,
                                                 av_im + boff, sc, vk);
                }
            });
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
    const std::size_t panel_cap = sc.sA_re.size();
    const int vec_panel =
        (nh >= 2 ||
         static_cast<std::size_t>(kMaxVectorPanel) * static_cast<std::size_t>(T_ + 1) <= panel_cap)
            ? kMaxVectorPanel
            : kVectorBatch;

    double* sA_re = sc.sA_re.data();
    double* sA_im = sc.sA_im.data();
    double* aA_re = sc.aA_re.data();
    double* aA_im = sc.aA_im.data();
    double* sB_re = sc.sB_re.data();
    double* sB_im = sc.sB_im.data();
    double* aB_re = sc.aB_re.data();
    double* aB_im = sc.aB_im.data();
    double* c_pack = sc.c_pack.data();

    for (int k0 = 0; k0 < nlev; k0 += vec_panel) {
        const int nb = std::min(vec_panel, nlev - k0);
        double* curl_base = curl_spec ? (curl_spec + static_cast<std::size_t>(k0) * nm) : nullptr;
        double* div_base = div_spec ? (div_spec + static_cast<std::size_t>(k0) * nm) : nullptr;

        for_each_lat_strip(
            nh, T_, nb, panel_cap,
            [&](int jh_begin, int jh_len, std::size_t strip_stride, int strip_idx) noexcept {
                // Batched Stockham forward FFTs for A and B into cache-compact level-major padded
                // buffers
                for (int b = 0; b < nb; ++b) {
                    const std::size_t boff = static_cast<std::size_t>(b) * strip_stride;
                    const double* Ak = A_grid + static_cast<std::size_t>(k0 + b) * gstride;
                    const double* Bk = B_grid + static_cast<std::size_t>(k0 + b) * gstride;
                    fft_forward_grid_strip(jh_begin, jh_len, Ak, w_vec_nh_.data(), inv_n, sc,
                                           sA_re + boff, sA_im + boff, aA_re + boff, aA_im + boff);
                    fft_forward_grid_strip(jh_begin, jh_len, Bk, w_vec_nh_.data(), inv_n, sc,
                                           sB_re + boff, sB_im + boff, aB_re + boff, aB_im + boff);
                }

                auto run_quadrature = [&]<bool DoCurl, bool DoDiv, bool AccumulateOut>() {
                    dispatch_nb5(nb, [&]<int NB>() {
                        for (int m = 0; m <= T_; ++m) {
                            const int eo = even_offset_[static_cast<std::size_t>(m)];
                            const int oo = odd_offset_[static_cast<std::size_t>(m)];
                            const int ne = even_count_[static_cast<std::size_t>(m)];
                            const int no = odd_count_[static_cast<std::size_t>(m)];
                            const std::size_t moff =
                                static_cast<std::size_t>(m) * static_cast<std::size_t>(jh_len);

                            const double* sAr = sA_re + moff;
                            const double* aAr = aA_re + moff;
                            const double* sBr = sB_re + moff;
                            const double* aBr = aB_re + moff;

                            if (m == 0) {
                                accumulate_curl_div_batch_zonal_parity<DoCurl, DoDiv, AccumulateOut,
                                                                       NB>(
                                    H_even_.data(), eo, ne, jh_begin, jh_len, nh, strip_stride, nm,
                                    0, aAr, aBr, curl_base, div_base, c_pack);
                                accumulate_curl_div_batch_zonal_parity<DoCurl, DoDiv, AccumulateOut,
                                                                       NB>(
                                    H_odd_.data(), oo, no, jh_begin, jh_len, nh, strip_stride, nm,
                                    1, sAr, sBr, curl_base, div_base, c_pack);
                            } else {
                                const double* sAi = sA_im + moff;
                                const double* aAi = aA_im + moff;
                                const double* sBi = sB_im + moff;
                                const double* aBi = aB_im + moff;
                                const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
                                const double md = static_cast<double>(m);

                                accumulate_curl_div_batch_nonzonal_parity<DoCurl, DoDiv,
                                                                          AccumulateOut, NB>(
                                    P_even_.data(), H_even_.data(), eo, ne, jh_begin, jh_len, nh,
                                    strip_stride, nm, rbase, 0, md, sAr, sAi, aAr, aAi, sBr, sBi,
                                    aBr, aBi, curl_base, div_base, c_pack);
                                accumulate_curl_div_batch_nonzonal_parity<DoCurl, DoDiv,
                                                                          AccumulateOut, NB>(
                                    P_odd_.data(), H_odd_.data(), oo, no, jh_begin, jh_len, nh,
                                    strip_stride, nm, rbase, 1, md, aAr, aAi, sAr, sAi, aBr, aBi,
                                    sBr, sBi, curl_base, div_base, c_pack);
                            }
                        }
                    });
                };

                auto dispatch_acc = [&]<bool DoCurl, bool DoDiv>() {
                    if (strip_idx == 0) {
                        run_quadrature.template operator()<DoCurl, DoDiv, false>();
                    } else {
                        run_quadrature.template operator()<DoCurl, DoDiv, true>();
                    }
                };

                if (curl_spec && div_spec) {
                    dispatch_acc.template operator()<true, true>();
                } else if (div_spec) {
                    dispatch_acc.template operator()<false, true>();
                } else {
                    dispatch_acc.template operator()<true, false>();
                }
            });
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
