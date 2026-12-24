#include "openlbm/spectral.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace openlbm {

namespace {
inline int omp_num_slots() noexcept {
#ifdef _OPENMP
    return std::max(1, omp_get_max_threads());
#else
    return 1;
#endif
}

inline int omp_tid() noexcept {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

inline int omp_num_threads() noexcept {
#ifdef _OPENMP
    return std::max(1, omp_get_num_threads());
#else
    return 1;
#endif
}

template <int NB>
inline void gemm_synth_panel_impl(
    const double* __restrict__ T_table,
    int count,
    int nh,
    const double* __restrict__ C,
    double* __restrict__ o0,
    [[maybe_unused]] double* __restrict__ o1,
    [[maybe_unused]] double* __restrict__ o2,
    [[maybe_unused]] double* __restrict__ o3
) noexcept {
    int jh = 0;
    for (; jh + 4 <= nh; jh += 4) {
        double a00 = 0.0, a01 = 0.0, a02 = 0.0, a03 = 0.0;
        [[maybe_unused]] double a10 = 0.0, a11 = 0.0, a12 = 0.0, a13 = 0.0;
        [[maybe_unused]] double a20 = 0.0, a21 = 0.0, a22 = 0.0, a23 = 0.0;
        [[maybe_unused]] double a30 = 0.0, a31 = 0.0, a32 = 0.0, a33 = 0.0;
        const double* __restrict__ Tp = T_table + jh;
        const double* __restrict__ Cp = C;
        for (int i = 0; i < count; ++i) {
            const double p0 = Tp[0];
            const double p1 = Tp[1];
            const double p2 = Tp[2];
            const double p3 = Tp[3];
            const double c0 = Cp[0];
            a00 += c0 * p0; a01 += c0 * p1; a02 += c0 * p2; a03 += c0 * p3;
            if constexpr (NB > 1) {
                const double c1 = Cp[1];
                a10 += c1 * p0; a11 += c1 * p1; a12 += c1 * p2; a13 += c1 * p3;
            }
            if constexpr (NB > 2) {
                const double c2 = Cp[2];
                a20 += c2 * p0; a21 += c2 * p1; a22 += c2 * p2; a23 += c2 * p3;
            }
            if constexpr (NB > 3) {
                const double c3 = Cp[3];
                a30 += c3 * p0; a31 += c3 * p1; a32 += c3 * p2; a33 += c3 * p3;
            }
            Tp += nh;
            Cp += NB;
        }
        o0[jh] = a00; o0[jh + 1] = a01; o0[jh + 2] = a02; o0[jh + 3] = a03;
        if constexpr (NB > 1) { o1[jh] = a10; o1[jh + 1] = a11; o1[jh + 2] = a12; o1[jh + 3] = a13; }
        if constexpr (NB > 2) { o2[jh] = a20; o2[jh + 1] = a21; o2[jh + 2] = a22; o2[jh + 3] = a23; }
        if constexpr (NB > 3) { o3[jh] = a30; o3[jh + 1] = a31; o3[jh + 2] = a32; o3[jh + 3] = a33; }
    }
    for (; jh < nh; ++jh) {
        double a0 = 0.0;
        [[maybe_unused]] double a1 = 0.0;
        [[maybe_unused]] double a2 = 0.0;
        [[maybe_unused]] double a3 = 0.0;
        const double* __restrict__ Tp = T_table + jh;
        const double* __restrict__ Cp = C;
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
inline void gemm_synth_panel_add_impl(
    const double* __restrict__ T_table,
    int count,
    int nh,
    const double* __restrict__ C,
    double* __restrict__ o0,
    [[maybe_unused]] double* __restrict__ o1,
    [[maybe_unused]] double* __restrict__ o2,
    [[maybe_unused]] double* __restrict__ o3
) noexcept {
    int jh = 0;
    for (; jh + 4 <= nh; jh += 4) {
        double a00 = o0[jh], a01 = o0[jh + 1], a02 = o0[jh + 2], a03 = o0[jh + 3];
        [[maybe_unused]] double a10 = 0.0, a11 = 0.0, a12 = 0.0, a13 = 0.0;
        [[maybe_unused]] double a20 = 0.0, a21 = 0.0, a22 = 0.0, a23 = 0.0;
        [[maybe_unused]] double a30 = 0.0, a31 = 0.0, a32 = 0.0, a33 = 0.0;
        if constexpr (NB > 1) { a10 = o1[jh]; a11 = o1[jh + 1]; a12 = o1[jh + 2]; a13 = o1[jh + 3]; }
        if constexpr (NB > 2) { a20 = o2[jh]; a21 = o2[jh + 1]; a22 = o2[jh + 2]; a23 = o2[jh + 3]; }
        if constexpr (NB > 3) { a30 = o3[jh]; a31 = o3[jh + 1]; a32 = o3[jh + 2]; a33 = o3[jh + 3]; }
        const double* __restrict__ Tp = T_table + jh;
        const double* __restrict__ Cp = C;
        for (int i = 0; i < count; ++i) {
            const double p0 = Tp[0];
            const double p1 = Tp[1];
            const double p2 = Tp[2];
            const double p3 = Tp[3];
            const double c0 = Cp[0];
            a00 += c0 * p0; a01 += c0 * p1; a02 += c0 * p2; a03 += c0 * p3;
            if constexpr (NB > 1) {
                const double c1 = Cp[1];
                a10 += c1 * p0; a11 += c1 * p1; a12 += c1 * p2; a13 += c1 * p3;
            }
            if constexpr (NB > 2) {
                const double c2 = Cp[2];
                a20 += c2 * p0; a21 += c2 * p1; a22 += c2 * p2; a23 += c2 * p3;
            }
            if constexpr (NB > 3) {
                const double c3 = Cp[3];
                a30 += c3 * p0; a31 += c3 * p1; a32 += c3 * p2; a33 += c3 * p3;
            }
            Tp += nh;
            Cp += NB;
        }
        o0[jh] = a00; o0[jh + 1] = a01; o0[jh + 2] = a02; o0[jh + 3] = a03;
        if constexpr (NB > 1) { o1[jh] = a10; o1[jh + 1] = a11; o1[jh + 2] = a12; o1[jh + 3] = a13; }
        if constexpr (NB > 2) { o2[jh] = a20; o2[jh + 1] = a21; o2[jh + 2] = a22; o2[jh + 3] = a23; }
        if constexpr (NB > 3) { o3[jh] = a30; o3[jh + 1] = a31; o3[jh + 2] = a32; o3[jh + 3] = a33; }
    }
    for (; jh < nh; ++jh) {
        double a0 = o0[jh];
        [[maybe_unused]] double a1 = (NB > 1) ? o1[jh] : 0.0;
        [[maybe_unused]] double a2 = (NB > 2) ? o2[jh] : 0.0;
        [[maybe_unused]] double a3 = (NB > 3) ? o3[jh] : 0.0;
        const double* __restrict__ Tp = T_table + jh;
        const double* __restrict__ Cp = C;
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
inline void gemm_synth_panel(
    const double* __restrict__ T_table,
    int count,
    int nh,
    const double* __restrict__ C,
    double* out_base,
    std::size_t level_stride
) noexcept {
    if constexpr (Accumulate) {
        gemm_synth_panel_add_impl<NB>(
            T_table, count, nh, C,
            out_base,
            (NB > 1) ? (out_base + level_stride) : nullptr,
            (NB > 2) ? (out_base + 2 * level_stride) : nullptr,
            (NB > 3) ? (out_base + 3 * level_stride) : nullptr
        );
    } else {
        gemm_synth_panel_impl<NB>(
            T_table, count, nh, C,
            out_base,
            (NB > 1) ? (out_base + level_stride) : nullptr,
            (NB > 2) ? (out_base + 2 * level_stride) : nullptr,
            (NB > 3) ? (out_base + 3 * level_stride) : nullptr
        );
    }
}

template <bool Accumulate, int NB>
inline void gemm_anal_panel_impl(
    const double* __restrict__ T_table,
    int count,
    int nh,
    double alpha,
    const double* __restrict__ in0,
    [[maybe_unused]] const double* __restrict__ in1,
    [[maybe_unused]] const double* __restrict__ in2,
    [[maybe_unused]] const double* __restrict__ in3,
    double* __restrict__ out
) noexcept {
    int i = 0;
    for (; i + 2 <= count; i += 2) {
        const double* __restrict__ T0 = T_table + static_cast<std::size_t>(i) * nh;
        const double* __restrict__ T1 = T0 + nh;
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
            dst0[0] += alpha * a00; dst1[0] += alpha * a10;
            if constexpr (NB > 1) { dst0[1] += alpha * a01; dst1[1] += alpha * a11; }
            if constexpr (NB > 2) { dst0[2] += alpha * a02; dst1[2] += alpha * a12; }
            if constexpr (NB > 3) { dst0[3] += alpha * a03; dst1[3] += alpha * a13; }
        } else {
            dst0[0] = alpha * a00; dst1[0] = alpha * a10;
            if constexpr (NB > 1) { dst0[1] = alpha * a01; dst1[1] = alpha * a11; }
            if constexpr (NB > 2) { dst0[2] = alpha * a02; dst1[2] = alpha * a12; }
            if constexpr (NB > 3) { dst0[3] = alpha * a03; dst1[3] = alpha * a13; }
        }
    }
    if (i < count) {
        const double* __restrict__ T0 = T_table + static_cast<std::size_t>(i) * nh;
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
inline void gemm_anal_pair_panel(
    const double* __restrict__ T_table,
    int count,
    int nh,
    double alphaR,
    double alphaI,
    const double* inR_base,
    const double* inI_base,
    std::size_t level_stride,
    double* __restrict__ outR,
    double* __restrict__ outI
) noexcept {
    // 1 mode row x 2 components (Re, Im) x NB levels = 2*NB accumulators (max 8 for NB=4).
    // Sweeps T_table once for both real and imaginary components across all NB levels.
    const double* __restrict__ r0 = inR_base;
    [[maybe_unused]] const double* __restrict__ r1 = (NB > 1) ? (inR_base + level_stride) : nullptr;
    [[maybe_unused]] const double* __restrict__ r2 = (NB > 2) ? (inR_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* __restrict__ r3 = (NB > 3) ? (inR_base + 3 * level_stride) : nullptr;
    const double* __restrict__ i0 = inI_base;
    [[maybe_unused]] const double* __restrict__ i1 = (NB > 1) ? (inI_base + level_stride) : nullptr;
    [[maybe_unused]] const double* __restrict__ i2 = (NB > 2) ? (inI_base + 2 * level_stride) : nullptr;
    [[maybe_unused]] const double* __restrict__ i3 = (NB > 3) ? (inI_base + 3 * level_stride) : nullptr;

    for (int i = 0; i < count; ++i) {
        const double* __restrict__ T0 = T_table + static_cast<std::size_t>(i) * nh;
        double ar0 = 0.0, ai0 = 0.0;
        [[maybe_unused]] double ar1 = 0.0, ai1 = 0.0;
        [[maybe_unused]] double ar2 = 0.0, ai2 = 0.0;
        [[maybe_unused]] double ar3 = 0.0, ai3 = 0.0;
        for (int jh = 0; jh < nh; ++jh) {
            const double t = T0[jh];
            ar0 += t * r0[jh];
            ai0 += t * i0[jh];
            if constexpr (NB > 1) { ar1 += t * r1[jh]; ai1 += t * i1[jh]; }
            if constexpr (NB > 2) { ar2 += t * r2[jh]; ai2 += t * i2[jh]; }
            if constexpr (NB > 3) { ar3 += t * r3[jh]; ai3 += t * i3[jh]; }
        }
        double* dstR = outR + static_cast<std::size_t>(i) * NB;
        double* dstI = outI + static_cast<std::size_t>(i) * NB;
        if constexpr (Accumulate) {
            dstR[0] += alphaR * ar0; dstI[0] += alphaI * ai0;
            if constexpr (NB > 1) { dstR[1] += alphaR * ar1; dstI[1] += alphaI * ai1; }
            if constexpr (NB > 2) { dstR[2] += alphaR * ar2; dstI[2] += alphaI * ai2; }
            if constexpr (NB > 3) { dstR[3] += alphaR * ar3; dstI[3] += alphaI * ai3; }
        } else {
            dstR[0] = alphaR * ar0; dstI[0] = alphaI * ai0;
            if constexpr (NB > 1) { dstR[1] = alphaR * ar1; dstI[1] = alphaI * ai1; }
            if constexpr (NB > 2) { dstR[2] = alphaR * ar2; dstI[2] = alphaI * ai2; }
            if constexpr (NB > 3) { dstR[3] = alphaR * ar3; dstI[3] = alphaI * ai3; }
        }
    }
}

template <bool Accumulate, int NB>
inline void gemm_anal_panel(
    const double* __restrict__ T_table,
    int count,
    int nh,
    double alpha,
    const double* in_base,
    std::size_t level_stride,
    double* __restrict__ out
) noexcept {
    gemm_anal_panel_impl<Accumulate, NB>(
        T_table, count, nh, alpha,
        in_base,
        (NB > 1) ? (in_base + level_stride) : nullptr,
        (NB > 2) ? (in_base + 2 * level_stride) : nullptr,
        (NB > 3) ? (in_base + 3 * level_stride) : nullptr,
        out
    );
}

template <bool DoCurl, bool DoDiv, int NB>
inline void accumulate_curl_div_batch_zonal_parity(
    const double* __restrict__ H_table,
    int offset,
    int count,
    int nh,
    std::size_t level_stride,
    std::size_t nm,
    int parity,
    [[maybe_unused]] const double* Ar_base,
    [[maybe_unused]] const double* Br_base,
    [[maybe_unused]] double* curl_spec,
    [[maybe_unused]] double* div_spec,
    double* __restrict__ c_pack
) noexcept {
    if (count <= 0) return;
    const double* H = H_table + static_cast<std::size_t>(offset) * nh;
    if constexpr (DoCurl) {
        gemm_anal_panel<false, NB>(H, count, nh, 1.0, Ar_base, level_stride, c_pack);
        for (int i = 0; i < count; ++i) {
            const int n = 2 * i + parity;
            for (int b = 0; b < NB; ++b) {
                curl_spec[static_cast<std::size_t>(b) * nm + n] = c_pack[i * NB + b];
            }
        }
    }
    if constexpr (DoDiv) {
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
    const double* __restrict__ P_table,
    const double* __restrict__ H_table,
    int offset,
    int count,
    int nh,
    std::size_t level_stride,
    std::size_t nm,
    int rbase,
    int parity,
    double md,
    [[maybe_unused]] const double* pAr,
    [[maybe_unused]] const double* pAi,
    [[maybe_unused]] const double* hAr,
    [[maybe_unused]] const double* hAi,
    [[maybe_unused]] const double* pBr,
    [[maybe_unused]] const double* pBi,
    [[maybe_unused]] const double* hBr,
    [[maybe_unused]] const double* hBi,
    [[maybe_unused]] double* curl_spec,
    [[maybe_unused]] double* div_spec,
    double* __restrict__ c_pack
) noexcept {
    if (count <= 0) return;
    const std::size_t row0 = static_cast<std::size_t>(offset) * nh;
    const double* P = P_table + row0;
    const double* H = H_table + row0;
    const std::size_t csz = static_cast<std::size_t>(count) * NB;

    double* cr_buf = c_pack;
    double* ci_buf = cr_buf + csz;
    double* dr_buf = ci_buf + csz;
    double* di_buf = dr_buf + csz;

    // Sweep P once per output field (re+im fused), then sweep H once per output field (re+im fused)
    if constexpr (DoCurl) {
        gemm_anal_pair_panel<false, NB>(P, count, nh, -md, md, pBi, pBr, level_stride, cr_buf, ci_buf);
    }
    if constexpr (DoDiv) {
        gemm_anal_pair_panel<false, NB>(P, count, nh, -md, md, pAi, pAr, level_stride, dr_buf, di_buf);
    }
    if constexpr (DoCurl) {
        gemm_anal_pair_panel<true, NB>(H, count, nh, 1.0, 1.0, hAr, hAi, level_stride, cr_buf, ci_buf);
        for (int i = 0; i < count; ++i) {
            const int ridx = rbase + 2 * (2 * i + parity);
            for (int b = 0; b < NB; ++b) {
                double* dst = curl_spec + static_cast<std::size_t>(b) * nm + ridx;
                dst[0] = cr_buf[i * NB + b];
                dst[1] = ci_buf[i * NB + b];
            }
        }
    }
    if constexpr (DoDiv) {
        gemm_anal_pair_panel<true, NB>(H, count, nh, -1.0, -1.0, hBr, hBi, level_stride, dr_buf, di_buf);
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

template <typename Fn>
inline void dispatch_nb4(int nb, Fn&& fn) {
    switch (nb) {
        case 4: fn.template operator()<4>(); break;
        case 3: fn.template operator()<3>(); break;
        case 2: fn.template operator()<2>(); break;
        case 1: fn.template operator()<1>(); break;
        default: break;
    }
}

template <bool DoCurl, bool DoDiv>
inline void accumulate_curl_div_zonal_parity(
    const double* __restrict__ H_table,
    int offset,
    int count,
    int nh,
    int parity,
    [[maybe_unused]] const double* __restrict__ Ar,
    [[maybe_unused]] const double* __restrict__ Br,
    [[maybe_unused]] double* __restrict__ curl_spec,
    [[maybe_unused]] double* __restrict__ div_spec
) noexcept {
    for (int i = 0; i < count; ++i) {
        const int n = 2 * i + parity;
        const double* __restrict__ H = H_table + static_cast<std::size_t>(offset + i) * nh;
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
inline void accumulate_curl_div_nonzonal_parity(
    const double* __restrict__ P_table,
    const double* __restrict__ H_table,
    int offset,
    int count,
    int nh,
    int rbase,
    int parity,
    double md,
    [[maybe_unused]] const double* __restrict__ pAr,
    [[maybe_unused]] const double* __restrict__ pAi,
    [[maybe_unused]] const double* __restrict__ hAr,
    [[maybe_unused]] const double* __restrict__ hAi,
    [[maybe_unused]] const double* __restrict__ pBr,
    [[maybe_unused]] const double* __restrict__ pBi,
    [[maybe_unused]] const double* __restrict__ hBr,
    [[maybe_unused]] const double* __restrict__ hBi,
    [[maybe_unused]] double* __restrict__ curl_spec,
    [[maybe_unused]] double* __restrict__ div_spec
) noexcept {
    for (int i = 0; i < count; ++i) {
        const std::size_t row = static_cast<std::size_t>(offset + i) * nh;
        const double* __restrict__ P = P_table + row;
        const double* __restrict__ H = H_table + row;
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
}  // namespace

void SpectralTransform::init_scratch(ThreadScratch& sc) const {
    // Pad per-level stride by 8 doubles (1 cache line) to avoid 4 KiB L1d set-aliasing
    // at resolutions where (T + 1) * nh * 8 is a multiple of 4096 (e.g., T63: 64*48*8 = 24 KiB).
    const std::size_t level_stride = static_cast<std::size_t>(T_ + 1) * static_cast<std::size_t>(nh_) + 8;
    const std::size_t panel_sz = static_cast<std::size_t>(kVectorBatch) * level_stride;
    sc.sA_re.assign(panel_sz, 0.0);
    sc.sA_im.assign(panel_sz, 0.0);
    sc.aA_re.assign(panel_sz, 0.0);
    sc.aA_im.assign(panel_sz, 0.0);
    sc.sB_re.assign(panel_sz, 0.0);
    sc.sB_im.assign(panel_sz, 0.0);
    sc.aB_re.assign(panel_sz, 0.0);
    sc.aB_im.assign(panel_sz, 0.0);
    sc.tmp_re.assign(static_cast<std::size_t>(nlon_), 0.0);
    sc.tmp_im.assign(static_cast<std::size_t>(nlon_), 0.0);
    sc.g_sym.assign(static_cast<std::size_t>(nh_), 0.0);
    sc.g_asym.assign(static_cast<std::size_t>(nh_), 0.0);
    const std::size_t max_parity_modes = static_cast<std::size_t>((T_ + 2) / 2 + 1);
    sc.c_pack.assign(8 * max_parity_modes * static_cast<std::size_t>(kVectorBatch), 0.0);
}

void SpectralTransform::ensure_scratch_capacity(int nthreads) const {
    if (nthreads < 1) nthreads = 1;
    const std::size_t target = static_cast<std::size_t>(nthreads);
    if (target <= scratch_.size()) return;
    const std::size_t add_count = target - scratch_.size();
    std::vector<ThreadScratch> extra(add_count);
    for (std::size_t i = 0; i < add_count; ++i) {
        init_scratch(extra[i]);
    }
    scratch_.reserve(target);
    for (std::size_t i = 0; i < add_count; ++i) {
        scratch_.push_back(std::move(extra[i]));
    }
}

SpectralTransform::ThreadScratch& SpectralTransform::get_scratch(ThreadScratch& fallback) const {
    int tid = 0;
#ifdef _OPENMP
    tid = omp_get_thread_num();
#endif
    if (tid >= 0 && static_cast<std::size_t>(tid) < scratch_.size()) {
        return scratch_[static_cast<std::size_t>(tid)];
    }
    init_scratch(fallback);
    return fallback;
}

SpectralTransform::SpectralTransform(const Grid& grid)
    : grid_(grid),
      T_(grid.T),
      nlat_(grid.nlat),
      nh_(grid.nlat / 2),
      nlon_(grid.nlon) {
    if (nlon_ <= 0 || !std::has_single_bit(static_cast<unsigned int>(nlon_))) {
        throw std::invalid_argument("nlon must be a positive power of 2");
    }
    const int log2_nlon = std::countr_zero(static_cast<unsigned int>(nlon_));

    // Bit-reversal and twiddle tables for radix-2 Cooley-Tukey FFT
    bitrev_.resize(static_cast<std::size_t>(nlon_));
    for (int i = 0; i < nlon_; ++i) {
        int rev = 0;
        int x = i;
        for (int b = 0; b < log2_nlon; ++b) {
            rev = (rev << 1) | (x & 1);
            x >>= 1;
        }
        bitrev_[static_cast<std::size_t>(i)] = rev;
    }

    const int half_lon = nlon_ / 2;
    twiddle_re_.resize(static_cast<std::size_t>(half_lon));
    twiddle_im_.resize(static_cast<std::size_t>(half_lon));
    for (int k = 0; k < half_lon; ++k) {
        const double ang = -2.0 * std::numbers::pi * static_cast<double>(k) / static_cast<double>(nlon_);
        twiddle_re_[static_cast<std::size_t>(k)] = std::cos(ang);
        twiddle_im_[static_cast<std::size_t>(k)] = std::sin(ang);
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

        double pmm = 1.0;  // P_0^0 = 1
        for (int m = 0; m <= T_; ++m) {
            if (m > 0) {
                pmm *= std::sqrt(static_cast<double>(2 * m + 1) / static_cast<double>(2 * m)) * cos_phi;
            }
            P_col[static_cast<std::size_t>(m)] = pmm;
            if (m + 1 <= T_ + 1) {
                P_col[static_cast<std::size_t>(m + 1)] =
                    (mu * pmm) / grid_.eps(m, m + 1);
            }
            for (int n = m + 2; n <= T_ + 1; ++n) {
                const double e_n = grid_.eps(m, n);
                const double e_nm1 = grid_.eps(m, n - 1);
                P_col[static_cast<std::size_t>(n)] =
                    (mu * P_col[static_cast<std::size_t>(n - 1)]
                     - e_nm1 * P_col[static_cast<std::size_t>(n - 2)]) / e_n;
            }

            const int eo = even_offset_[static_cast<std::size_t>(m)];
            const int oo = odd_offset_[static_cast<std::size_t>(m)];
            for (int n = m; n <= T_; ++n) {
                const double p_nm = P_col[static_cast<std::size_t>(n)];
                const double e_np1 = grid_.eps(m, n + 1);
                const double e_n = grid_.eps(m, n);
                const double p_prev = (n > m) ? P_col[static_cast<std::size_t>(n - 1)] : 0.0;
                const double p_next = P_col[static_cast<std::size_t>(n + 1)];
                const double h_nm =
                    static_cast<double>(n + 1) * e_n * p_prev
                    - static_cast<double>(n) * e_np1 * p_next;

                const int diff = n - m;
                if ((diff & 1) == 0) {
                    const std::size_t idx =
                        static_cast<std::size_t>(eo + (diff >> 1)) * static_cast<std::size_t>(nh_) + jh;
                    P_even_[idx] = p_nm;
                    H_even_[idx] = h_nm;
                } else {
                    const std::size_t idx =
                        static_cast<std::size_t>(oo + (diff >> 1)) * static_cast<std::size_t>(nh_) + jh;
                    P_odd_[idx] = p_nm;
                    H_odd_[idx] = h_nm;
                }
            }
        }
    }

    // Preallocate per-thread scratch buffers so hot transforms perform zero heap allocations
    int nslots = 1;
#ifdef _OPENMP
    nslots = std::max(omp_get_max_threads(), omp_get_num_procs());
    if (nslots < 1) nslots = 1;
#endif
    scratch_.resize(static_cast<std::size_t>(nslots));
    for (int t = 0; t < nslots; ++t) {
        init_scratch(scratch_[static_cast<std::size_t>(t)]);
    }
}

template <bool Inverse>
void SpectralTransform::fft_radix2_butterflies(
    double* __restrict__ tmp_re,
    double* __restrict__ tmp_im
) const noexcept {
    const int N = nlon_;
    const double* __restrict__ tw_re = twiddle_re_.data();
    const double* __restrict__ tw_im = twiddle_im_.data();
    for (int len = 2; len <= N; len <<= 1) {
        const int half = len >> 1;
        const int step = N / len;
        for (int i = 0; i < N; i += len) {
            for (int j = 0; j < half; ++j) {
                const int tw = j * step;
                const double wr = tw_re[tw];
                double wi;
                if constexpr (Inverse) {
                    wi = -tw_im[tw];
                } else {
                    wi = tw_im[tw];
                }
                const int u = i + j;
                const int v = u + half;
                const double vr = tmp_re[v] * wr - tmp_im[v] * wi;
                const double vi = tmp_re[v] * wi + tmp_im[v] * wr;
                tmp_re[v] = tmp_re[u] - vr;
                tmp_im[v] = tmp_im[u] - vi;
                tmp_re[u] += vr;
                tmp_im[u] += vi;
            }
        }
    }
}

void SpectralTransform::fft_forward_pair(
    const double* __restrict__ in_n,
    const double* __restrict__ in_s,
    double* __restrict__ tmp_re,
    double* __restrict__ tmp_im
) const noexcept {
    const int N = nlon_;
    const int* __restrict__ br = bitrev_.data();
    for (int i = 0; i < N; ++i) {
        const int r = br[i];
        tmp_re[i] = in_n[r];
        tmp_im[i] = in_s[r];
    }
    fft_radix2_butterflies<false>(tmp_re, tmp_im);
}

void SpectralTransform::fft_inverse_pair(
    double* __restrict__ tmp_re,
    double* __restrict__ tmp_im,
    double* __restrict__ out_n,
    double* __restrict__ out_s
) const noexcept {
    const int N = nlon_;
    fft_radix2_butterflies<true>(tmp_re, tmp_im);

    if (out_n) {
        std::copy_n(tmp_re, static_cast<std::size_t>(N), out_n);
    }
    if (out_s) {
        std::copy_n(tmp_im, static_cast<std::size_t>(N), out_s);
    }
}

void SpectralTransform::fft_forward_row(
    int jh,
    double w,
    const double* __restrict__ grid_in,
    double* __restrict__ tr,
    double* __restrict__ ti,
    double* __restrict__ s_re,
    double* __restrict__ s_im,
    double* __restrict__ a_re,
    double* __restrict__ a_im
) const noexcept {
    const int N = nlon_;
    const int nh = nh_;
    const int jn = nlat_ - 1 - jh;
    const int js = jh;
    fft_forward_pair(
        grid_in + static_cast<std::size_t>(jn) * N,
        grid_in + static_cast<std::size_t>(js) * N,
        tr,
        ti
    );
    const double w05 = 0.5 * w;

    // m = 0 (real)
    s_re[jh] = w * (tr[0] + ti[0]);
    a_re[jh] = w * (tr[0] - ti[0]);

    for (int m = 1; m <= T_; ++m) {
        const double a = tr[m];
        const double b = ti[m];
        const double c = tr[N - m];
        const double d = ti[N - m];
        const double ac = a + c;
        const double bd = b + d;
        const double b_d = b - d;
        const double c_a = c - a;
        const std::size_t off = static_cast<std::size_t>(m) * nh + jh;
        s_re[off] = w05 * (ac + bd);
        a_re[off] = w05 * (ac - bd);
        s_im[off] = w05 * (b_d + c_a);
        a_im[off] = w05 * (b_d - c_a);
    }
}

template <bool Scaled>
void SpectralTransform::fft_inverse_row(
    int jh,
    double scale,
    const double* __restrict__ s_re,
    const double* __restrict__ s_im,
    const double* __restrict__ a_re,
    const double* __restrict__ a_im,
    double* __restrict__ tr,
    double* __restrict__ ti,
    double* __restrict__ grid_out
) const noexcept {
    const int N = nlon_;
    const int nh = nh_;
    const int jn = nlat_ - 1 - jh;
    const int js = jh;
    const int* __restrict__ br = bitrev_.data();

    std::fill_n(tr, static_cast<std::size_t>(N), 0.0);
    std::fill_n(ti, static_cast<std::size_t>(N), 0.0);

    if constexpr (Scaled) {
        tr[br[0]] = scale * (s_re[jh] + a_re[jh]);
        ti[br[0]] = scale * (s_re[jh] - a_re[jh]);
    } else {
        (void)scale;
        tr[br[0]] = s_re[jh] + a_re[jh];
        ti[br[0]] = s_re[jh] - a_re[jh];
    }

    for (int m = 1; m <= T_; ++m) {
        const std::size_t off = static_cast<std::size_t>(m) * nh + jh;
        double xnr = s_re[off] + a_re[off];
        double xsr = s_re[off] - a_re[off];
        double xni = s_im[off] + a_im[off];
        double xsi = s_im[off] - a_im[off];
        if constexpr (Scaled) {
            xnr *= scale;
            xsr *= scale;
            xni *= scale;
            xsi *= scale;
        }
        const int bp = br[m];
        const int bn = br[N - m];
        tr[bp] = xnr - xsi;
        ti[bp] = xni + xsr;
        tr[bn] = xnr + xsi;
        ti[bn] = -xni + xsr;
    }

    fft_inverse_pair(
        tr,
        ti,
        grid_out + static_cast<std::size_t>(jn) * N,
        grid_out + static_cast<std::size_t>(js) * N
    );
}

void SpectralTransform::g2s_2d(const double* __restrict__ grid_in, double* __restrict__ spec_out) const {
    ThreadScratch fallback;
    ThreadScratch& sc = get_scratch(fallback);
    const int N = nlon_;
    const int nh = nh_;
    const double inv_n = 1.0 / static_cast<double>(N);

    double* __restrict__ s_re = sc.sA_re.data();
    double* __restrict__ s_im = sc.sA_im.data();
    double* __restrict__ a_re = sc.aA_re.data();
    double* __restrict__ a_im = sc.aA_im.data();
    double* __restrict__ tr = sc.tmp_re.data();
    double* __restrict__ ti = sc.tmp_im.data();

    // Paired NH+SH forward FFT -> directly populate weighted symmetric/antisymmetric arrays [m * nh + jh]
    for (int jh = 0; jh < nh; ++jh) {
        const double w = w_half_nh_[static_cast<std::size_t>(jh)] * inv_n;
        fft_forward_row(jh, w, grid_in, tr, ti, s_re, s_im, a_re, a_im);
    }

    // Legendre integration (unit-stride over jh = 0..nh-1 for NEON SIMD)
    for (int m = 0; m <= T_; ++m) {
        const int eo = even_offset_[static_cast<std::size_t>(m)];
        const int oo = odd_offset_[static_cast<std::size_t>(m)];
        const int ne = even_count_[static_cast<std::size_t>(m)];
        const int no = odd_count_[static_cast<std::size_t>(m)];
        const std::size_t moff = static_cast<std::size_t>(m) * nh;

        const double* __restrict__ sr = s_re + moff;
        const double* __restrict__ ar = a_re + moff;

        if (m == 0) {
            for (int ie = 0; ie < ne; ++ie) {
                const double* __restrict__ P = P_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                double s = 0.0;
                for (int jh = 0; jh < nh; ++jh) {
                    s += P[jh] * sr[jh];
                }
                spec_out[2 * ie] = s;
            }
            for (int io = 0; io < no; ++io) {
                const double* __restrict__ P = P_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                double s = 0.0;
                for (int jh = 0; jh < nh; ++jh) {
                    s += P[jh] * ar[jh];
                }
                spec_out[2 * io + 1] = s;
            }
        } else {
            const double* __restrict__ si = s_im + moff;
            const double* __restrict__ ai = a_im + moff;
            const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
            for (int ie = 0; ie < ne; ++ie) {
                const double* __restrict__ P = P_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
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
                const double* __restrict__ P = P_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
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

void SpectralTransform::s2g_2d(const double* __restrict__ spec_in, double* __restrict__ grid_out) const {
    ThreadScratch fallback;
    ThreadScratch& sc = get_scratch(fallback);
    const int nh = nh_;

    double* __restrict__ s_re = sc.sA_re.data();
    double* __restrict__ s_im = sc.sA_im.data();
    double* __restrict__ a_re = sc.aA_re.data();
    double* __restrict__ a_im = sc.aA_im.data();

    for (int m = 0; m <= T_; ++m) {
        const int eo = even_offset_[static_cast<std::size_t>(m)];
        const int oo = odd_offset_[static_cast<std::size_t>(m)];
        const int ne = even_count_[static_cast<std::size_t>(m)];
        const int no = odd_count_[static_cast<std::size_t>(m)];
        const std::size_t moff = static_cast<std::size_t>(m) * nh;

        double* __restrict__ sr = s_re + moff;
        double* __restrict__ ar = a_re + moff;
        std::fill_n(sr, static_cast<std::size_t>(nh), 0.0);
        std::fill_n(ar, static_cast<std::size_t>(nh), 0.0);

        if (m == 0) {
            for (int ie = 0; ie < ne; ++ie) {
                const double c = spec_in[2 * ie];
                const double* __restrict__ P = P_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                for (int jh = 0; jh < nh; ++jh) {
                    sr[jh] += c * P[jh];
                }
            }
            for (int io = 0; io < no; ++io) {
                const double c = spec_in[2 * io + 1];
                const double* __restrict__ P = P_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                for (int jh = 0; jh < nh; ++jh) {
                    ar[jh] += c * P[jh];
                }
            }
        } else {
            double* __restrict__ si = s_im + moff;
            double* __restrict__ ai = a_im + moff;
            std::fill_n(si, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(ai, static_cast<std::size_t>(nh), 0.0);
            const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];

            for (int ie = 0; ie < ne; ++ie) {
                const int ridx = rbase + 2 * (2 * ie);
                const double cr = spec_in[ridx];
                const double ci = spec_in[ridx + 1];
                const double* __restrict__ P = P_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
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
                const double* __restrict__ P = P_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                for (int jh = 0; jh < nh; ++jh) {
                    const double p = P[jh];
                    ar[jh] += cr * p;
                    ai[jh] += ci * p;
                }
            }
        }
    }

    double* __restrict__ tr = sc.tmp_re.data();
    double* __restrict__ ti = sc.tmp_im.data();

    for (int jh = 0; jh < nh; ++jh) {
        fft_inverse_row<false>(jh, 1.0, s_re, s_im, a_re, a_im, tr, ti, grid_out);
    }
}

void SpectralTransform::g2s_batch(const double* grid_in, double* spec_out, int nlev) const {
    if (nlev <= 0) return;
    if (nlev == 1) {
        g2s_2d(grid_in, spec_out);
        return;
    }

    ThreadScratch fallback;
    ThreadScratch& sc = get_scratch(fallback);
    const int N = nlon_;
    const int nh = nh_;
    const double inv_n = 1.0 / static_cast<double>(N);
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * static_cast<std::size_t>(N);
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const std::size_t level_stride = static_cast<std::size_t>(T_ + 1) * static_cast<std::size_t>(nh) + 8;

    double* sA_re = sc.sA_re.data();
    double* sA_im = sc.sA_im.data();
    double* aA_re = sc.aA_re.data();
    double* aA_im = sc.aA_im.data();
    double* sB_re = sc.sB_re.data();
    double* sB_im = sc.sB_im.data();
    double* aB_re = sc.aB_re.data();
    double* aB_im = sc.aB_im.data();
    double* tr = sc.tmp_re.data();
    double* ti = sc.tmp_im.data();
    double* c_pack = sc.c_pack.data();

    for (int k0 = 0; k0 < nlev; k0 += kScalarBatch) {
        const int nb = std::min(kScalarBatch, nlev - k0);
        const int nb0 = std::min(kVectorBatch, nb);
        const int nb1 = nb - nb0;

        // Forward FFTs into cache-compact level-major padded panel buffers
        for (int b = 0; b < nb0; ++b) {
            const double* gk = grid_in + static_cast<std::size_t>(k0 + b) * n2d;
            const std::size_t boff = static_cast<std::size_t>(b) * level_stride;
            for (int jh = 0; jh < nh; ++jh) {
                const double w = w_half_nh_[static_cast<std::size_t>(jh)] * inv_n;
                fft_forward_row(jh, w, gk, tr, ti,
                                sA_re + boff, sA_im + boff, aA_re + boff, aA_im + boff);
            }
        }
        for (int b = 0; b < nb1; ++b) {
            const double* gk = grid_in + static_cast<std::size_t>(k0 + nb0 + b) * n2d;
            const std::size_t boff = static_cast<std::size_t>(b) * level_stride;
            for (int jh = 0; jh < nh; ++jh) {
                const double w = w_half_nh_[static_cast<std::size_t>(jh)] * inv_n;
                fft_forward_row(jh, w, gk, tr, ti,
                                sB_re + boff, sB_im + boff, aB_re + boff, aB_im + boff);
            }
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

            auto run_tile = [&](int tile_nb, double* spec_base,
                                const double* sr_base, const double* si_base,
                                const double* ar_base, const double* ai_base) {
                dispatch_nb4(tile_nb, [&]<int NB>() {
                    if (m == 0) {
                        gemm_anal_panel<false, NB>(Pe, ne, nh, 1.0, sr_base, level_stride, c_pack);
                        for (int ie = 0; ie < ne; ++ie) {
                            for (int b = 0; b < NB; ++b) {
                                spec_base[static_cast<std::size_t>(b) * nm + 2 * ie] = c_pack[ie * NB + b];
                            }
                        }
                        if (no > 0) {
                            gemm_anal_panel<false, NB>(Po, no, nh, 1.0, ar_base, level_stride, c_pack);
                            for (int io = 0; io < no; ++io) {
                                for (int b = 0; b < NB; ++b) {
                                    spec_base[static_cast<std::size_t>(b) * nm + 2 * io + 1] = c_pack[io * NB + b];
                                }
                            }
                        }
                    } else {
                        const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
                        double* vr_buf = c_pack;
                        double* vi_buf = c_pack + static_cast<std::size_t>(ne) * NB;
                        gemm_anal_pair_panel<false, NB>(Pe, ne, nh, 1.0, 1.0, sr_base, si_base, level_stride, vr_buf, vi_buf);
                        for (int ie = 0; ie < ne; ++ie) {
                            const int ridx = rbase + 2 * (2 * ie);
                            for (int b = 0; b < NB; ++b) {
                                double* dst = spec_base + static_cast<std::size_t>(b) * nm + ridx;
                                dst[0] = vr_buf[ie * NB + b];
                                dst[1] = vi_buf[ie * NB + b];
                            }
                        }
                        if (no > 0) {
                            double* or_buf = c_pack;
                            double* oi_buf = c_pack + static_cast<std::size_t>(no) * NB;
                            gemm_anal_pair_panel<false, NB>(Po, no, nh, 1.0, 1.0, ar_base, ai_base, level_stride, or_buf, oi_buf);
                            for (int io = 0; io < no; ++io) {
                                const int ridx = rbase + 2 * (2 * io + 1);
                                for (int b = 0; b < NB; ++b) {
                                    double* dst = spec_base + static_cast<std::size_t>(b) * nm + ridx;
                                    dst[0] = or_buf[io * NB + b];
                                    dst[1] = oi_buf[io * NB + b];
                                }
                            }
                        }
                    }
                });
            };

            run_tile(nb0, spec_out + static_cast<std::size_t>(k0) * nm,
                     sA_re + moff, sA_im + moff, aA_re + moff, aA_im + moff);
            if (nb1 > 0) {
                run_tile(nb1, spec_out + static_cast<std::size_t>(k0 + nb0) * nm,
                         sB_re + moff, sB_im + moff, aB_re + moff, aB_im + moff);
            }
        }
    }
}

void SpectralTransform::s2g_batch(const double* spec_in, double* grid_out, int nlev) const {
    if (nlev <= 0) return;
    if (nlev == 1) {
        s2g_2d(spec_in, grid_out);
        return;
    }

    ThreadScratch fallback;
    ThreadScratch& sc = get_scratch(fallback);
    const int nh = nh_;
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * static_cast<std::size_t>(nlon_);
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const std::size_t level_stride = static_cast<std::size_t>(T_ + 1) * static_cast<std::size_t>(nh) + 8;

    double* sA_re = sc.sA_re.data();
    double* sA_im = sc.sA_im.data();
    double* aA_re = sc.aA_re.data();
    double* aA_im = sc.aA_im.data();
    double* sB_re = sc.sB_re.data();
    double* sB_im = sc.sB_im.data();
    double* aB_re = sc.aB_re.data();
    double* aB_im = sc.aB_im.data();
    double* tr = sc.tmp_re.data();
    double* ti = sc.tmp_im.data();
    double* c_pack = sc.c_pack.data();

    for (int k0 = 0; k0 < nlev; k0 += kScalarBatch) {
        const int nb = std::min(kScalarBatch, nlev - k0);
        const int nb0 = std::min(kVectorBatch, nb);
        const int nb1 = nb - nb0;

        // Batched Legendre synthesis: 4x4 register-blocked GEMM microkernel per wavenumber m
        for (int m = 0; m <= T_; ++m) {
            const int eo = even_offset_[static_cast<std::size_t>(m)];
            const int oo = odd_offset_[static_cast<std::size_t>(m)];
            const int ne = even_count_[static_cast<std::size_t>(m)];
            const int no = odd_count_[static_cast<std::size_t>(m)];
            const std::size_t moff = static_cast<std::size_t>(m) * static_cast<std::size_t>(nh);
            const double* Pe = P_even_.data() + static_cast<std::size_t>(eo) * nh;
            const double* Po = P_odd_.data() + static_cast<std::size_t>(oo) * nh;

            auto run_tile = [&](int tile_nb, const double* spec_base,
                                double* sr_base, double* si_base,
                                double* ar_base, double* ai_base) {
                dispatch_nb4(tile_nb, [&]<int NB>() {
                    if (m == 0) {
                        for (int ie = 0; ie < ne; ++ie) {
                            for (int b = 0; b < NB; ++b) {
                                c_pack[ie * NB + b] = spec_base[static_cast<std::size_t>(b) * nm + 2 * ie];
                            }
                        }
                        gemm_synth_panel<false, NB>(Pe, ne, nh, c_pack, sr_base, level_stride);

                        if (no > 0) {
                            for (int io = 0; io < no; ++io) {
                                for (int b = 0; b < NB; ++b) {
                                    c_pack[io * NB + b] = spec_base[static_cast<std::size_t>(b) * nm + 2 * io + 1];
                                }
                            }
                            gemm_synth_panel<false, NB>(Po, no, nh, c_pack, ar_base, level_stride);
                        } else {
                            for (int b = 0; b < NB; ++b) {
                                std::fill_n(ar_base + static_cast<std::size_t>(b) * level_stride, static_cast<std::size_t>(nh), 0.0);
                            }
                        }
                    } else {
                        const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
                        double* cr_buf = c_pack;
                        double* ci_buf = c_pack + static_cast<std::size_t>(ne) * NB;
                        for (int ie = 0; ie < ne; ++ie) {
                            const int ridx = rbase + 2 * (2 * ie);
                            for (int b = 0; b < NB; ++b) {
                                const double* src = spec_base + static_cast<std::size_t>(b) * nm + ridx;
                                cr_buf[ie * NB + b] = src[0];
                                ci_buf[ie * NB + b] = src[1];
                            }
                        }
                        gemm_synth_panel<false, NB>(Pe, ne, nh, cr_buf, sr_base, level_stride);
                        gemm_synth_panel<false, NB>(Pe, ne, nh, ci_buf, si_base, level_stride);

                        if (no > 0) {
                            double* or_buf = c_pack;
                            double* oi_buf = c_pack + static_cast<std::size_t>(no) * NB;
                            for (int io = 0; io < no; ++io) {
                                const int ridx = rbase + 2 * (2 * io + 1);
                                for (int b = 0; b < NB; ++b) {
                                    const double* src = spec_base + static_cast<std::size_t>(b) * nm + ridx;
                                    or_buf[io * NB + b] = src[0];
                                    oi_buf[io * NB + b] = src[1];
                                }
                            }
                            gemm_synth_panel<false, NB>(Po, no, nh, or_buf, ar_base, level_stride);
                            gemm_synth_panel<false, NB>(Po, no, nh, oi_buf, ai_base, level_stride);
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

            run_tile(nb0, spec_in + static_cast<std::size_t>(k0) * nm,
                     sA_re + moff, sA_im + moff, aA_re + moff, aA_im + moff);
            if (nb1 > 0) {
                run_tile(nb1, spec_in + static_cast<std::size_t>(k0 + nb0) * nm,
                         sB_re + moff, sB_im + moff, aB_re + moff, aB_im + moff);
            }
        }

        // Inverse FFTs from cache-compact level-major padded panel buffers
        for (int b = 0; b < nb0; ++b) {
            double* gk = grid_out + static_cast<std::size_t>(k0 + b) * n2d;
            const std::size_t boff = static_cast<std::size_t>(b) * level_stride;
            for (int jh = 0; jh < nh; ++jh) {
                fft_inverse_row<false>(jh, 1.0,
                                       sA_re + boff, sA_im + boff, aA_re + boff, aA_im + boff,
                                       tr, ti, gk);
            }
        }
        for (int b = 0; b < nb1; ++b) {
            double* gk = grid_out + static_cast<std::size_t>(k0 + nb0 + b) * n2d;
            const std::size_t boff = static_cast<std::size_t>(b) * level_stride;
            for (int jh = 0; jh < nh; ++jh) {
                fft_inverse_row<false>(jh, 1.0,
                                       sB_re + boff, sB_im + boff, aB_re + boff, aB_im + boff,
                                       tr, ti, gk);
            }
        }
    }
}

void SpectralTransform::g2s_3d(const double* grid_in, double* spec_out) const {
    const int K = grid_.nlev;
    if (K <= 0) return;
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * nlon_;
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const int nthreads = std::min(omp_num_slots(), K);
    ensure_scratch_capacity(nthreads);
    #pragma omp parallel num_threads(nthreads)
    {
        const int tid = omp_tid();
        const int nthr = omp_num_threads();
        const int k_base = K / nthr;
        const int k_rem = K % nthr;
        const int k_begin = tid * k_base + std::min(tid, k_rem);
        const int k_count = k_base + (tid < k_rem ? 1 : 0);
        if (k_count > 0) {
            g2s_batch(grid_in + static_cast<std::size_t>(k_begin) * n2d,
                      spec_out + static_cast<std::size_t>(k_begin) * nm,
                      k_count);
        }
    }
}

void SpectralTransform::s2g_3d(const double* spec_in, double* grid_out) const {
    const int K = grid_.nlev;
    if (K <= 0) return;
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * nlon_;
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const int nthreads = std::min(omp_num_slots(), K);
    ensure_scratch_capacity(nthreads);
    #pragma omp parallel num_threads(nthreads)
    {
        const int tid = omp_tid();
        const int nthr = omp_num_threads();
        const int k_base = K / nthr;
        const int k_rem = K % nthr;
        const int k_begin = tid * k_base + std::min(tid, k_rem);
        const int k_count = k_base + (tid < k_rem ? 1 : 0);
        if (k_count > 0) {
            s2g_batch(spec_in + static_cast<std::size_t>(k_begin) * nm,
                      grid_out + static_cast<std::size_t>(k_begin) * n2d,
                      k_count);
        }
    }
}

void SpectralTransform::grad_2d(
    const double* __restrict__ f_spec,
    double* __restrict__ df_dx,
    double* __restrict__ df_dy
) const {
    if (!df_dx && !df_dy) return;
    ThreadScratch fallback;
    ThreadScratch& sc = get_scratch(fallback);
    const int nh = nh_;

    double* __restrict__ sx_re = sc.sA_re.data();
    double* __restrict__ sx_im = sc.sA_im.data();
    double* __restrict__ ax_re = sc.aA_re.data();
    double* __restrict__ ax_im = sc.aA_im.data();
    double* __restrict__ sy_re = sc.sB_re.data();
    double* __restrict__ sy_im = sc.sB_im.data();
    double* __restrict__ ay_re = sc.aB_re.data();
    double* __restrict__ ay_im = sc.aB_im.data();

    for (int m = 0; m <= T_; ++m) {
        const int eo = even_offset_[static_cast<std::size_t>(m)];
        const int oo = odd_offset_[static_cast<std::size_t>(m)];
        const int ne = even_count_[static_cast<std::size_t>(m)];
        const int no = odd_count_[static_cast<std::size_t>(m)];
        const std::size_t moff = static_cast<std::size_t>(m) * nh;

        double* __restrict__ syr = sy_re + moff;
        double* __restrict__ ayr = ay_re + moff;
        std::fill_n(syr, static_cast<std::size_t>(nh), 0.0);
        std::fill_n(ayr, static_cast<std::size_t>(nh), 0.0);

        if (m == 0) {
            std::fill_n(sx_re + moff, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(ax_re + moff, static_cast<std::size_t>(nh), 0.0);
            for (int ie = 0; ie < ne; ++ie) {
                const double c = f_spec[2 * ie];
                const double* __restrict__ H = H_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                for (int jh = 0; jh < nh; ++jh) {
                    ayr[jh] += c * H[jh];
                }
            }
            for (int io = 0; io < no; ++io) {
                const double c = f_spec[2 * io + 1];
                const double* __restrict__ H = H_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                for (int jh = 0; jh < nh; ++jh) {
                    syr[jh] += c * H[jh];
                }
            }
        } else {
            double* __restrict__ sxr = sx_re + moff;
            double* __restrict__ sxi = sx_im + moff;
            double* __restrict__ axr = ax_re + moff;
            double* __restrict__ axi = ax_im + moff;
            double* __restrict__ syi = sy_im + moff;
            double* __restrict__ ayi = ay_im + moff;
            std::fill_n(sxr, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(sxi, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(axr, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(axi, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(syi, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(ayi, static_cast<std::size_t>(nh), 0.0);

            const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
            const double md = static_cast<double>(m);
            for (int ie = 0; ie < ne; ++ie) {
                const int ridx = rbase + 2 * (2 * ie);
                const double cr = f_spec[ridx];
                const double ci = f_spec[ridx + 1];
                const double mci = -md * ci;
                const double mcr = md * cr;
                const double* __restrict__ P = P_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                const double* __restrict__ H = H_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                for (int jh = 0; jh < nh; ++jh) {
                    const double p = P[jh];
                    const double h = H[jh];
                    sxr[jh] += mci * p;
                    sxi[jh] += mcr * p;
                    ayr[jh] += cr * h;
                    ayi[jh] += ci * h;
                }
            }
            for (int io = 0; io < no; ++io) {
                const int ridx = rbase + 2 * (2 * io + 1);
                const double cr = f_spec[ridx];
                const double ci = f_spec[ridx + 1];
                const double mci = -md * ci;
                const double mcr = md * cr;
                const double* __restrict__ P = P_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                const double* __restrict__ H = H_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                for (int jh = 0; jh < nh; ++jh) {
                    const double p = P[jh];
                    const double h = H[jh];
                    axr[jh] += mci * p;
                    axi[jh] += mcr * p;
                    syr[jh] += cr * h;
                    syi[jh] += ci * h;
                }
            }
        }
    }

    double* __restrict__ tr = sc.tmp_re.data();
    double* __restrict__ ti = sc.tmp_im.data();

    for (int jh = 0; jh < nh; ++jh) {
        const double fac = inv_a_cos_nh_[static_cast<std::size_t>(jh)];

        if (df_dx) {
            fft_inverse_row<true>(jh, fac, sx_re, sx_im, ax_re, ax_im, tr, ti, df_dx);
        }

        if (df_dy) {
            fft_inverse_row<true>(jh, fac, sy_re, sy_im, ay_re, ay_im, tr, ti, df_dy);
        }
    }
}

void SpectralTransform::vordiv_to_uv_2d(
    const double* __restrict__ vor_spec,
    const double* __restrict__ div_spec,
    double* __restrict__ u_grid,
    double* __restrict__ v_grid
) const {
    ThreadScratch fallback;
    ThreadScratch& sc = get_scratch(fallback);
    const int nh = nh_;

    double* __restrict__ su_re = sc.sA_re.data();
    double* __restrict__ su_im = sc.sA_im.data();
    double* __restrict__ au_re = sc.aA_re.data();
    double* __restrict__ au_im = sc.aA_im.data();
    double* __restrict__ sv_re = sc.sB_re.data();
    double* __restrict__ sv_im = sc.sB_im.data();
    double* __restrict__ av_re = sc.aB_re.data();
    double* __restrict__ av_im = sc.aB_im.data();

    for (int m = 0; m <= T_; ++m) {
        const int eo = even_offset_[static_cast<std::size_t>(m)];
        const int oo = odd_offset_[static_cast<std::size_t>(m)];
        const int ne = even_count_[static_cast<std::size_t>(m)];
        const int no = odd_count_[static_cast<std::size_t>(m)];
        const std::size_t moff = static_cast<std::size_t>(m) * nh;

        double* __restrict__ sur = su_re + moff;
        double* __restrict__ aur = au_re + moff;
        double* __restrict__ svr = sv_re + moff;
        double* __restrict__ avr = av_re + moff;
        std::fill_n(sur, static_cast<std::size_t>(nh), 0.0);
        std::fill_n(aur, static_cast<std::size_t>(nh), 0.0);
        std::fill_n(svr, static_cast<std::size_t>(nh), 0.0);
        std::fill_n(avr, static_cast<std::size_t>(nh), 0.0);

        if (m == 0) {
            for (int ie = 0; ie < ne; ++ie) {
                const int n = 2 * ie;
                const double ilap = grid_.inv_lap[static_cast<std::size_t>(n)];
                const double psi = ilap * vor_spec[n];
                const double chi = ilap * div_spec[n];
                const double* __restrict__ H = H_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                for (int jh = 0; jh < nh; ++jh) {
                    const double h = H[jh];
                    aur[jh] -= psi * h;
                    avr[jh] += chi * h;
                }
            }
            for (int io = 0; io < no; ++io) {
                const int n = 2 * io + 1;
                const double ilap = grid_.inv_lap[static_cast<std::size_t>(n)];
                const double psi = ilap * vor_spec[n];
                const double chi = ilap * div_spec[n];
                const double* __restrict__ H = H_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                for (int jh = 0; jh < nh; ++jh) {
                    const double h = H[jh];
                    sur[jh] -= psi * h;
                    svr[jh] += chi * h;
                }
            }
        } else {
            double* __restrict__ sui = su_im + moff;
            double* __restrict__ aui = au_im + moff;
            double* __restrict__ svi = sv_im + moff;
            double* __restrict__ avi = av_im + moff;
            std::fill_n(sui, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(aui, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(svi, static_cast<std::size_t>(nh), 0.0);
            std::fill_n(avi, static_cast<std::size_t>(nh), 0.0);

            const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
            const double md = static_cast<double>(m);

            for (int ie = 0; ie < ne; ++ie) {
                const int n = m + 2 * ie;
                const int ridx = rbase + 2 * (2 * ie);
                const double ilap = grid_.inv_lap[static_cast<std::size_t>(n)];
                const double psir = ilap * vor_spec[ridx];
                const double psii = ilap * vor_spec[ridx + 1];
                const double chir = ilap * div_spec[ridx];
                const double chii = ilap * div_spec[ridx + 1];
                const double m_chii = -md * chii;
                const double m_chir = md * chir;
                const double m_psii = -md * psii;
                const double m_psir = md * psir;
                const double* __restrict__ P = P_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                const double* __restrict__ H = H_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                for (int jh = 0; jh < nh; ++jh) {
                    const double p = P[jh];
                    const double h = H[jh];
                    sur[jh] += m_chii * p;
                    sui[jh] += m_chir * p;
                    aur[jh] -= psir * h;
                    aui[jh] -= psii * h;
                    svr[jh] += m_psii * p;
                    svi[jh] += m_psir * p;
                    avr[jh] += chir * h;
                    avi[jh] += chii * h;
                }
            }
            for (int io = 0; io < no; ++io) {
                const int n = m + 2 * io + 1;
                const int ridx = rbase + 2 * (2 * io + 1);
                const double ilap = grid_.inv_lap[static_cast<std::size_t>(n)];
                const double psir = ilap * vor_spec[ridx];
                const double psii = ilap * vor_spec[ridx + 1];
                const double chir = ilap * div_spec[ridx];
                const double chii = ilap * div_spec[ridx + 1];
                const double m_chii = -md * chii;
                const double m_chir = md * chir;
                const double m_psii = -md * psii;
                const double m_psir = md * psir;
                const double* __restrict__ P = P_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                const double* __restrict__ H = H_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                for (int jh = 0; jh < nh; ++jh) {
                    const double p = P[jh];
                    const double h = H[jh];
                    aur[jh] += m_chii * p;
                    aui[jh] += m_chir * p;
                    sur[jh] -= psir * h;
                    sui[jh] -= psii * h;
                    avr[jh] += m_psii * p;
                    avi[jh] += m_psir * p;
                    svr[jh] += chir * h;
                    svi[jh] += chii * h;
                }
            }
        }
    }

    double* __restrict__ tr = sc.tmp_re.data();
    double* __restrict__ ti = sc.tmp_im.data();

    for (int jh = 0; jh < nh; ++jh) {
        const double fac = inv_a_cos_nh_[static_cast<std::size_t>(jh)];

        // Inverse paired FFT for u and v
        fft_inverse_row<true>(jh, fac, su_re, su_im, au_re, au_im, tr, ti, u_grid);
        fft_inverse_row<true>(jh, fac, sv_re, sv_im, av_re, av_im, tr, ti, v_grid);
    }
}

void SpectralTransform::vordiv_to_uv_batch(
    const double* vor_spec,
    const double* div_spec,
    double* u_grid,
    double* v_grid,
    int nlev
) const {
    if (nlev <= 0) return;
    if (nlev == 1) {
        vordiv_to_uv_2d(vor_spec, div_spec, u_grid, v_grid);
        return;
    }

    ThreadScratch fallback;
    ThreadScratch& sc = get_scratch(fallback);
    const int nh = nh_;
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * static_cast<std::size_t>(nlon_);
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const std::size_t level_stride = static_cast<std::size_t>(T_ + 1) * static_cast<std::size_t>(nh) + 8;

    double* su_re = sc.sA_re.data();
    double* su_im = sc.sA_im.data();
    double* au_re = sc.aA_re.data();
    double* au_im = sc.aA_im.data();
    double* sv_re = sc.sB_re.data();
    double* sv_im = sc.sB_im.data();
    double* av_re = sc.aB_re.data();
    double* av_im = sc.aB_im.data();
    double* tr = sc.tmp_re.data();
    double* ti = sc.tmp_im.data();
    double* c_pack = sc.c_pack.data();

    for (int k0 = 0; k0 < nlev; k0 += kVectorBatch) {
        const int nb = std::min(kVectorBatch, nlev - k0);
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
                    gemm_synth_panel<false, NB>(He, ne, nh, c_npsi, aur, level_stride);
                    gemm_synth_panel<false, NB>(He, ne, nh, c_chi, avr, level_stride);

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
                        gemm_synth_panel<false, NB>(Ho, no, nh, o_npsi, sur, level_stride);
                        gemm_synth_panel<false, NB>(Ho, no, nh, o_chi, svr, level_stride);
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
                    gemm_synth_panel<false, NB>(Pe, ne, nh, e_mchii, sur, level_stride);
                    gemm_synth_panel<false, NB>(Pe, ne, nh, e_mchir, sui, level_stride);
                    gemm_synth_panel<false, NB>(Pe, ne, nh, e_mpsii, svr, level_stride);
                    gemm_synth_panel<false, NB>(Pe, ne, nh, e_mpsir, svi, level_stride);
                    gemm_synth_panel<false, NB>(He, ne, nh, e_npsir, aur, level_stride);
                    gemm_synth_panel<false, NB>(He, ne, nh, e_npsii, aui, level_stride);
                    gemm_synth_panel<false, NB>(He, ne, nh, e_chir, avr, level_stride);
                    gemm_synth_panel<false, NB>(He, ne, nh, e_chii, avi, level_stride);

                    // Odd modes: P -> accumulate into (aur, aui, avr, avi), H -> accumulate into (sur, sui, svr, svi)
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
                        gemm_synth_panel<true, NB>(Po, no, nh, o_mchii, aur, level_stride);
                        gemm_synth_panel<true, NB>(Po, no, nh, o_mchir, aui, level_stride);
                        gemm_synth_panel<true, NB>(Po, no, nh, o_mpsii, avr, level_stride);
                        gemm_synth_panel<true, NB>(Po, no, nh, o_mpsir, avi, level_stride);
                        gemm_synth_panel<true, NB>(Ho, no, nh, o_npsir, sur, level_stride);
                        gemm_synth_panel<true, NB>(Ho, no, nh, o_npsii, sui, level_stride);
                        gemm_synth_panel<true, NB>(Ho, no, nh, o_chir, svr, level_stride);
                        gemm_synth_panel<true, NB>(Ho, no, nh, o_chii, svi, level_stride);
                    }
                }
            }
        });

        // Inverse paired FFTs for u and v across all levels in the active panel
        for (int b = 0; b < nb; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * level_stride;
            double* uk = u_grid + static_cast<std::size_t>(k0 + b) * n2d;
            double* vk = v_grid + static_cast<std::size_t>(k0 + b) * n2d;
            for (int jh = 0; jh < nh; ++jh) {
                const double fac = inv_a_cos_nh_[static_cast<std::size_t>(jh)];
                fft_inverse_row<true>(jh, fac, su_re + boff, su_im + boff, au_re + boff, au_im + boff, tr, ti, uk);
                fft_inverse_row<true>(jh, fac, sv_re + boff, sv_im + boff, av_re + boff, av_im + boff, tr, ti, vk);
            }
        }
    }
}

void SpectralTransform::vordiv_to_uv_3d(
    const double* vor_spec,
    const double* div_spec,
    double* u_grid,
    double* v_grid
) const {
    const int K = grid_.nlev;
    if (K <= 0) return;
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * nlon_;
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const int nthreads = std::min(omp_num_slots(), K);
    ensure_scratch_capacity(nthreads);
    #pragma omp parallel num_threads(nthreads)
    {
        const int tid = omp_tid();
        const int nthr = omp_num_threads();
        const int k_base = K / nthr;
        const int k_rem = K % nthr;
        const int k_begin = tid * k_base + std::min(tid, k_rem);
        const int k_count = k_base + (tid < k_rem ? 1 : 0);
        if (k_count > 0) {
            vordiv_to_uv_batch(
                vor_spec + static_cast<std::size_t>(k_begin) * nm,
                div_spec + static_cast<std::size_t>(k_begin) * nm,
                u_grid + static_cast<std::size_t>(k_begin) * n2d,
                v_grid + static_cast<std::size_t>(k_begin) * n2d,
                k_count
            );
        }
    }
}

void SpectralTransform::curl_div_2d(
    const double* __restrict__ A_grid,
    const double* __restrict__ B_grid,
    double* __restrict__ curl_spec,
    double* __restrict__ div_spec
) const {
    if (!curl_spec && !div_spec) return;

    ThreadScratch fallback;
    ThreadScratch& sc = get_scratch(fallback);
    const int N = nlon_;
    const int nh = nh_;
    const double inv_n = 1.0 / static_cast<double>(N);

    double* __restrict__ sA_re = sc.sA_re.data();
    double* __restrict__ sA_im = sc.sA_im.data();
    double* __restrict__ aA_re = sc.aA_re.data();
    double* __restrict__ aA_im = sc.aA_im.data();
    double* __restrict__ sB_re = sc.sB_re.data();
    double* __restrict__ sB_im = sc.sB_im.data();
    double* __restrict__ aB_re = sc.aB_re.data();
    double* __restrict__ aB_im = sc.aB_im.data();
    double* __restrict__ tr = sc.tmp_re.data();
    double* __restrict__ ti = sc.tmp_im.data();

    for (int jh = 0; jh < nh; ++jh) {
        const double w = w_vec_nh_[static_cast<std::size_t>(jh)] * inv_n;

        // Forward paired FFT for A and B
        fft_forward_row(jh, w, A_grid, tr, ti, sA_re, sA_im, aA_re, aA_im);
        fft_forward_row(jh, w, B_grid, tr, ti, sB_re, sB_im, aB_re, aB_im);
    }

    auto run_quadrature = [&]<bool DoCurl, bool DoDiv>() {
        for (int m = 0; m <= T_; ++m) {
            const int eo = even_offset_[static_cast<std::size_t>(m)];
            const int oo = odd_offset_[static_cast<std::size_t>(m)];
            const int ne = even_count_[static_cast<std::size_t>(m)];
            const int no = odd_count_[static_cast<std::size_t>(m)];
            const std::size_t moff = static_cast<std::size_t>(m) * nh;

            const double* __restrict__ sAr = sA_re + moff;
            const double* __restrict__ aAr = aA_re + moff;
            const double* __restrict__ sBr = sB_re + moff;
            const double* __restrict__ aBr = aB_re + moff;

            if (m == 0) {
                accumulate_curl_div_zonal_parity<DoCurl, DoDiv>(
                    H_even_.data(), eo, ne, nh, 0, aAr, aBr, curl_spec, div_spec);
                accumulate_curl_div_zonal_parity<DoCurl, DoDiv>(
                    H_odd_.data(), oo, no, nh, 1, sAr, sBr, curl_spec, div_spec);
            } else {
                const double* __restrict__ sAi = sA_im + moff;
                const double* __restrict__ aAi = aA_im + moff;
                const double* __restrict__ sBi = sB_im + moff;
                const double* __restrict__ aBi = aB_im + moff;
                const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
                const double md = static_cast<double>(m);

                accumulate_curl_div_nonzonal_parity<DoCurl, DoDiv>(
                    P_even_.data(), H_even_.data(), eo, ne, nh, rbase, 0, md,
                    sAr, sAi, aAr, aAi, sBr, sBi, aBr, aBi, curl_spec, div_spec);
                accumulate_curl_div_nonzonal_parity<DoCurl, DoDiv>(
                    P_odd_.data(), H_odd_.data(), oo, no, nh, rbase, 1, md,
                    aAr, aAi, sAr, sAi, aBr, aBi, sBr, sBi, curl_spec, div_spec);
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

void SpectralTransform::curl_div_batch(
    const double* A_grid,
    const double* B_grid,
    double* curl_spec,
    double* div_spec,
    int nlev
) const {
    if (nlev <= 0 || (!curl_spec && !div_spec)) return;
    if (nlev == 1) {
        curl_div_2d(A_grid, B_grid, curl_spec, div_spec);
        return;
    }

    ThreadScratch fallback;
    ThreadScratch& sc = get_scratch(fallback);
    const int N = nlon_;
    const int nh = nh_;
    const double inv_n = 1.0 / static_cast<double>(N);
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * static_cast<std::size_t>(N);
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const std::size_t level_stride = static_cast<std::size_t>(T_ + 1) * static_cast<std::size_t>(nh) + 8;

    double* sA_re = sc.sA_re.data();
    double* sA_im = sc.sA_im.data();
    double* aA_re = sc.aA_re.data();
    double* aA_im = sc.aA_im.data();
    double* sB_re = sc.sB_re.data();
    double* sB_im = sc.sB_im.data();
    double* aB_re = sc.aB_re.data();
    double* aB_im = sc.aB_im.data();
    double* tr = sc.tmp_re.data();
    double* ti = sc.tmp_im.data();
    double* c_pack = sc.c_pack.data();

    for (int k0 = 0; k0 < nlev; k0 += kVectorBatch) {
        const int nb = std::min(kVectorBatch, nlev - k0);

        // Forward paired FFTs for A and B into cache-compact level-major padded buffers
        for (int b = 0; b < nb; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * level_stride;
            const double* Ak = A_grid + static_cast<std::size_t>(k0 + b) * n2d;
            const double* Bk = B_grid + static_cast<std::size_t>(k0 + b) * n2d;
            for (int jh = 0; jh < nh; ++jh) {
                const double w = w_vec_nh_[static_cast<std::size_t>(jh)] * inv_n;
                fft_forward_row(jh, w, Ak, tr, ti, sA_re + boff, sA_im + boff, aA_re + boff, aA_im + boff);
                fft_forward_row(jh, w, Bk, tr, ti, sB_re + boff, sB_im + boff, aB_re + boff, aB_im + boff);
            }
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
                    const std::size_t moff = static_cast<std::size_t>(m) * static_cast<std::size_t>(nh);

                    const double* sAr = sA_re + moff;
                    const double* aAr = aA_re + moff;
                    const double* sBr = sB_re + moff;
                    const double* aBr = aB_re + moff;

                    if (m == 0) {
                        accumulate_curl_div_batch_zonal_parity<DoCurl, DoDiv, NB>(
                            H_even_.data(), eo, ne, nh, level_stride, nm, 0, aAr, aBr, curl_base, div_base, c_pack);
                        accumulate_curl_div_batch_zonal_parity<DoCurl, DoDiv, NB>(
                            H_odd_.data(), oo, no, nh, level_stride, nm, 1, sAr, sBr, curl_base, div_base, c_pack);
                    } else {
                        const double* sAi = sA_im + moff;
                        const double* aAi = aA_im + moff;
                        const double* sBi = sB_im + moff;
                        const double* aBi = aB_im + moff;
                        const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
                        const double md = static_cast<double>(m);

                        accumulate_curl_div_batch_nonzonal_parity<DoCurl, DoDiv, NB>(
                            P_even_.data(), H_even_.data(), eo, ne, nh, level_stride, nm, rbase, 0, md,
                            sAr, sAi, aAr, aAi, sBr, sBi, aBr, aBi, curl_base, div_base, c_pack);
                        accumulate_curl_div_batch_nonzonal_parity<DoCurl, DoDiv, NB>(
                            P_odd_.data(), H_odd_.data(), oo, no, nh, level_stride, nm, rbase, 1, md,
                            aAr, aAi, sAr, sAi, aBr, aBi, sBr, sBi, curl_base, div_base, c_pack);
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
    }
}

void SpectralTransform::uv_to_vordiv_3d(
    const double* u_grid,
    const double* v_grid,
    double* vor_spec,
    double* div_spec
) const {
    const int K = grid_.nlev;
    if (K <= 0 || (!vor_spec && !div_spec)) return;
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * nlon_;
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const int nthreads = std::min(omp_num_slots(), K);
    ensure_scratch_capacity(nthreads);
    #pragma omp parallel num_threads(nthreads)
    {
        const int tid = omp_tid();
        const int nthr = omp_num_threads();
        const int k_base = K / nthr;
        const int k_rem = K % nthr;
        const int k_begin = tid * k_base + std::min(tid, k_rem);
        const int k_count = k_base + (tid < k_rem ? 1 : 0);
        if (k_count > 0) {
            curl_div_batch(
                u_grid + static_cast<std::size_t>(k_begin) * n2d,
                v_grid + static_cast<std::size_t>(k_begin) * n2d,
                vor_spec ? (vor_spec + static_cast<std::size_t>(k_begin) * nm) : nullptr,
                div_spec ? (div_spec + static_cast<std::size_t>(k_begin) * nm) : nullptr,
                k_count
            );
        }
    }
}

void SpectralTransform::zonal_projection_matrix(int m, const double* g_lat, double* M_out) const {
    const int Nm = T_ - m + 1;
    const int nh = nh_;
    const int ne = even_count_[static_cast<std::size_t>(m)];
    const int no = odd_count_[static_cast<std::size_t>(m)];
    const double* Pe = P_even_.data() + static_cast<std::size_t>(even_offset_[static_cast<std::size_t>(m)]) * nh;
    const double* Po = P_odd_.data() + static_cast<std::size_t>(odd_offset_[static_cast<std::size_t>(m)]) * nh;

    ThreadScratch fallback;
    ThreadScratch& sc = get_scratch(fallback);
    double* __restrict__ g_sym = sc.g_sym.data();
    double* __restrict__ g_asym = sc.g_asym.data();
    for (int jh = 0; jh < nh; ++jh) {
        const int jn = nlat_ - 1 - jh;
        const int js = jh;
        const double wh = w_half_nh_[static_cast<std::size_t>(jh)];
        g_sym[static_cast<std::size_t>(jh)] = wh * (g_lat[jn] + g_lat[js]);
        g_asym[static_cast<std::size_t>(jh)] = wh * (g_lat[jn] - g_lat[js]);
    }

    // Even-even block (i = 2*ie, j = 2*je)
    const std::size_t Nm_sz = static_cast<std::size_t>(Nm);
    for (int ie = 0; ie < ne; ++ie) {
        const double* Pi = Pe + static_cast<std::size_t>(ie) * nh;
        for (int je = ie; je < ne; ++je) {
            const double* Pj = Pe + static_cast<std::size_t>(je) * nh;
            double s = 0.0;
            for (int jh = 0; jh < nh; ++jh) {
                s += g_sym[static_cast<std::size_t>(jh)] * Pi[jh] * Pj[jh];
            }
            const std::size_t ri = 2 * static_cast<std::size_t>(ie);
            const std::size_t rj = 2 * static_cast<std::size_t>(je);
            M_out[ri * Nm_sz + rj] = s;
            M_out[rj * Nm_sz + ri] = s;
        }
    }

    // Odd-odd block (i = 2*io + 1, j = 2*jo + 1)
    for (int io = 0; io < no; ++io) {
        const double* Pi = Po + static_cast<std::size_t>(io) * nh;
        for (int jo = io; jo < no; ++jo) {
            const double* Pj = Po + static_cast<std::size_t>(jo) * nh;
            double s = 0.0;
            for (int jh = 0; jh < nh; ++jh) {
                s += g_sym[static_cast<std::size_t>(jh)] * Pi[jh] * Pj[jh];
            }
            const std::size_t ri = 2 * static_cast<std::size_t>(io) + 1;
            const std::size_t rj = 2 * static_cast<std::size_t>(jo) + 1;
            M_out[ri * Nm_sz + rj] = s;
            M_out[rj * Nm_sz + ri] = s;
        }
    }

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
    std::size_t bytes = sizeof(*this)
        + vbytes(bitrev_) + vbytes(twiddle_re_) + vbytes(twiddle_im_)
        + vbytes(even_offset_) + vbytes(odd_offset_) + vbytes(even_count_) + vbytes(odd_count_)
        + vbytes(P_even_) + vbytes(P_odd_) + vbytes(H_even_) + vbytes(H_odd_)
        + vbytes(w_half_nh_) + vbytes(w_vec_nh_) + vbytes(inv_a_cos_nh_);
    for (const auto& sc : scratch_) {
        bytes += sizeof(ThreadScratch)
            + vbytes(sc.sA_re) + vbytes(sc.sA_im) + vbytes(sc.aA_re) + vbytes(sc.aA_im)
            + vbytes(sc.sB_re) + vbytes(sc.sB_im) + vbytes(sc.aB_re) + vbytes(sc.aB_im)
            + vbytes(sc.tmp_re) + vbytes(sc.tmp_im)
            + vbytes(sc.g_sym) + vbytes(sc.g_asym)
            + vbytes(sc.c_pack);
    }
    return bytes;
}

}  // namespace openlbm
