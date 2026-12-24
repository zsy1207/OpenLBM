#include "openlbm/spectral.hpp"
#include "openlbm/portability.hpp"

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

template <typename Fn>
inline void dispatch_levels_omp(const SpectralTransform& st, int nlev, Fn&& fn) {
    const int nthreads = omp_num_slots();
    st.ensure_scratch_capacity(nthreads);
#pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int k = 0; k < nlev; ++k) {
        fn(k);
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
accumulate_curl_div_zonal_parity(const double* __restrict__ H_table, int offset, int count, int nh,
                                 int parity, [[maybe_unused]] const double* __restrict__ Ar,
                                 [[maybe_unused]] const double* __restrict__ Br,
                                 [[maybe_unused]] double* __restrict__ curl_spec,
                                 [[maybe_unused]] double* __restrict__ div_spec) noexcept {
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
    const double* __restrict__ P_table, const double* __restrict__ H_table, int offset, int count,
    int nh, int rbase, int parity, double md, [[maybe_unused]] const double* __restrict__ pAr,
    [[maybe_unused]] const double* __restrict__ pAi,
    [[maybe_unused]] const double* __restrict__ hAr,
    [[maybe_unused]] const double* __restrict__ hAi,
    [[maybe_unused]] const double* __restrict__ pBr,
    [[maybe_unused]] const double* __restrict__ pBi,
    [[maybe_unused]] const double* __restrict__ hBr,
    [[maybe_unused]] const double* __restrict__ hBi,
    [[maybe_unused]] double* __restrict__ curl_spec,
    [[maybe_unused]] double* __restrict__ div_spec) noexcept {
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
} // namespace

void SpectralTransform::init_scratch(ThreadScratch& sc) const {
    const std::size_t m_nh = static_cast<std::size_t>(T_ + 1) * static_cast<std::size_t>(nh_);
    sc.sA_re.assign(m_nh, 0.0);
    sc.sA_im.assign(m_nh, 0.0);
    sc.aA_re.assign(m_nh, 0.0);
    sc.aA_im.assign(m_nh, 0.0);
    sc.sB_re.assign(m_nh, 0.0);
    sc.sB_im.assign(m_nh, 0.0);
    sc.aB_re.assign(m_nh, 0.0);
    sc.aB_im.assign(m_nh, 0.0);
    const std::size_t fft_buf_sz =
        static_cast<std::size_t>(nlon_) * static_cast<std::size_t>(kFftBatch);
    sc.fft_buf0_re.assign(fft_buf_sz, 0.0);
    sc.fft_buf0_im.assign(fft_buf_sz, 0.0);
    sc.fft_buf1_re.assign(fft_buf_sz, 0.0);
    sc.fft_buf1_im.assign(fft_buf_sz, 0.0);
    sc.g_sym.assign(static_cast<std::size_t>(nh_), 0.0);
    sc.g_asym.assign(static_cast<std::size_t>(nh_), 0.0);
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
    : grid_(grid), T_(grid.T), nlat_(grid.nlat), nh_(grid.nlat / 2), nlon_(grid.nlon) {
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

template <bool Inverse, int B>
void SpectralTransform::fft_stockham_from_s4(double* __restrict__ in_re, double* __restrict__ in_im,
                                             double* __restrict__ alt_re,
                                             double* __restrict__ alt_im, double*& out_re,
                                             double*& out_im) const noexcept {
    const int N = nlon_;
    const std::size_t q_stride4 = static_cast<std::size_t>(N >> 2) * static_cast<std::size_t>(B);
    const std::size_t q_stride2 = static_cast<std::size_t>(N >> 1) * static_cast<std::size_t>(B);
    const double* __restrict__ tw_r = stage_tw_re_.data();
    const double* __restrict__ tw_i = stage_tw_im_.data();

    double* __restrict__ src_re = in_re;
    double* __restrict__ src_im = in_im;
    double* __restrict__ dst_re = alt_re;
    double* __restrict__ dst_im = alt_im;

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

                const double* __restrict__ s0r = src_re + i0;
                const double* __restrict__ s0i = src_im + i0;
                const double* __restrict__ s1r = src_re + i1;
                const double* __restrict__ s1i = src_im + i1;
                const double* __restrict__ s2r = src_re + i2;
                const double* __restrict__ s2i = src_im + i2;
                const double* __restrict__ s3r = src_re + i3;
                const double* __restrict__ s3i = src_im + i3;

                double* __restrict__ d0r = dst_re + o0;
                double* __restrict__ d0i = dst_im + o0;
                double* __restrict__ d1r = dst_re + o1;
                double* __restrict__ d1i = dst_im + o1;
                double* __restrict__ d2r = dst_re + o2;
                double* __restrict__ d2i = dst_im + o2;
                double* __restrict__ d3r = dst_re + o3;
                double* __restrict__ d3i = dst_im + o3;

                for (int b = 0; b < B; ++b) {
                    const double b0r = s0r[b];
                    const double b0i = s0i[b];

                    const double a1r = s1r[b];
                    const double a1i = s1i[b];
                    const double b1r = a1r * w1r - a1i * w1i;
                    const double b1i = a1r * w1i + a1i * w1r;

                    const double a2r = s2r[b];
                    const double a2i = s2i[b];
                    const double b2r = a2r * w2r - a2i * w2i;
                    const double b2i = a2r * w2i + a2i * w2r;

                    const double a3r = s3r[b];
                    const double a3i = s3i[b];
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

                    d0r[b] = t0r + t2r;
                    d0i[b] = t0i + t2i;
                    d2r[b] = t0r - t2r;
                    d2i[b] = t0i - t2i;
                    if constexpr (Inverse) {
                        d1r[b] = t1r - t3i;
                        d1i[b] = t1i + t3r;
                        d3r[b] = t1r + t3i;
                        d3i[b] = t1i - t3r;
                    } else {
                        d1r[b] = t1r + t3i;
                        d1i[b] = t1i - t3r;
                        d3r[b] = t1r - t3i;
                        d3i[b] = t1i + t3r;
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
        for (int k = 0; k < s; ++k) {
            const double wr = tw_r[k];
            const double wi = Inverse ? -tw_i[k] : tw_i[k];

            const std::size_t kB = static_cast<std::size_t>(k) * static_cast<std::size_t>(B);
            const double* __restrict__ s0r = src_re + kB;
            const double* __restrict__ s0i = src_im + kB;
            const double* __restrict__ s1r = src_re + kB + q_stride2;
            const double* __restrict__ s1i = src_im + kB + q_stride2;

            double* __restrict__ d0r = dst_re + kB;
            double* __restrict__ d0i = dst_im + kB;
            double* __restrict__ d1r = dst_re + kB + sB;
            double* __restrict__ d1i = dst_im + kB + sB;

            for (int b = 0; b < B; ++b) {
                const double a0r = s0r[b];
                const double a0i = s0i[b];
                const double a1r = s1r[b];
                const double a1i = s1i[b];
                const double vr = a1r * wr - a1i * wi;
                const double vi = a1r * wi + a1i * wr;
                d0r[b] = a0r + vr;
                d0i[b] = a0i + vi;
                d1r[b] = a0r - vr;
                d1i[b] = a0i - vi;
            }
        }
        std::swap(src_re, dst_re);
        std::swap(src_im, dst_im);
    }

    out_re = src_re;
    out_im = src_im;
}

template <int B>
void SpectralTransform::fft_forward_batch(int jh0, const double* __restrict__ weights, double inv_n,
                                          const double* __restrict__ grid_in, ThreadScratch& sc,
                                          double* __restrict__ s_re, double* __restrict__ s_im,
                                          double* __restrict__ a_re,
                                          double* __restrict__ a_im) const noexcept {
    const int N = nlon_;
    const int nh = nh_;
    const int q0 = N >> 2;
    const int q2 = q0 * 2;
    const int q3 = q0 * 3;

    double* __restrict__ buf0_re = sc.fft_buf0_re.data();
    double* __restrict__ buf0_im = sc.fft_buf0_im.data();
    double* __restrict__ buf1_re = sc.fft_buf1_re.data();
    double* __restrict__ buf1_im = sc.fft_buf1_im.data();

    // Fused load + twiddle-free Stockham radix-4 Stage 0 (s = 1 -> s = 4)
    for (int b = 0; b < B; ++b) {
        const int jh = jh0 + b;
        const int jn = nlat_ - 1 - jh;
        const double* __restrict__ in_n =
            grid_in + static_cast<std::size_t>(jn) * static_cast<std::size_t>(N);
        const double* __restrict__ in_s =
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
        const double* __restrict__ rp =
            out_re + static_cast<std::size_t>(m) * static_cast<std::size_t>(B);
        const double* __restrict__ ip =
            out_im + static_cast<std::size_t>(m) * static_cast<std::size_t>(B);
        const double* __restrict__ rn =
            out_re + static_cast<std::size_t>(N - m) * static_cast<std::size_t>(B);
        const double* __restrict__ in =
            out_im + static_cast<std::size_t>(N - m) * static_cast<std::size_t>(B);
        const std::size_t off = static_cast<std::size_t>(m) * static_cast<std::size_t>(nh) +
                                static_cast<std::size_t>(jh0);

        double* __restrict__ sr = s_re + off;
        double* __restrict__ si = s_im + off;
        double* __restrict__ ar = a_re + off;
        double* __restrict__ ai = a_im + off;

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

void SpectralTransform::fft_forward_grid(const double* __restrict__ grid_in,
                                         const double* __restrict__ weights, double inv_n,
                                         ThreadScratch& sc, double* __restrict__ s_re,
                                         double* __restrict__ s_im, double* __restrict__ a_re,
                                         double* __restrict__ a_im) const noexcept {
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
                                          [[maybe_unused]] const double* __restrict__ scale,
                                          const double* __restrict__ s_re,
                                          const double* __restrict__ s_im,
                                          const double* __restrict__ a_re,
                                          const double* __restrict__ a_im, ThreadScratch& sc,
                                          double* __restrict__ grid_out) const noexcept {
    const int N = nlon_;
    const int nh = nh_;
    double* __restrict__ buf0_re = sc.fft_buf0_re.data();
    double* __restrict__ buf0_im = sc.fft_buf0_im.data();
    double* __restrict__ buf1_re = sc.fft_buf1_re.data();
    double* __restrict__ buf1_im = sc.fft_buf1_im.data();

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
        const double* __restrict__ sr = s_re + off;
        const double* __restrict__ si = s_im + off;
        const double* __restrict__ ar = a_re + off;
        const double* __restrict__ ai = a_im + off;

        double* __restrict__ rp =
            buf0_re + static_cast<std::size_t>(m) * static_cast<std::size_t>(B);
        double* __restrict__ ip =
            buf0_im + static_cast<std::size_t>(m) * static_cast<std::size_t>(B);
        double* __restrict__ rn =
            buf0_re + static_cast<std::size_t>(N - m) * static_cast<std::size_t>(B);
        double* __restrict__ in =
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

    // Zero only the inactive middle band m in [T + 1, N - T - 1]
    const std::size_t zero_start = static_cast<std::size_t>(T_ + 1) * static_cast<std::size_t>(B);
    const std::size_t zero_count =
        static_cast<std::size_t>(N - 2 * T_ - 1) * static_cast<std::size_t>(B);
    std::fill_n(buf0_re + zero_start, zero_count, 0.0);
    std::fill_n(buf0_im + zero_start, zero_count, 0.0);

    // Twiddle-free Stockham radix-4 Stage 0 (s = 1 -> s = 4, Inverse = true)
    const int q0 = N >> 2;
    const std::size_t q_stride4 = static_cast<std::size_t>(q0) * static_cast<std::size_t>(B);
    for (int p = 0; p < q0; ++p) {
        const std::size_t i0 = static_cast<std::size_t>(p) * static_cast<std::size_t>(B);
        const std::size_t i1 = i0 + q_stride4;
        const std::size_t i2 = i1 + q_stride4;
        const std::size_t i3 = i2 + q_stride4;

        const std::size_t o0 = static_cast<std::size_t>(p * 4) * static_cast<std::size_t>(B);
        const std::size_t o1 = o0 + static_cast<std::size_t>(B);
        const std::size_t o2 = o1 + static_cast<std::size_t>(B);
        const std::size_t o3 = o2 + static_cast<std::size_t>(B);

        const double* __restrict__ s0r = buf0_re + i0;
        const double* __restrict__ s0i = buf0_im + i0;
        const double* __restrict__ s1r = buf0_re + i1;
        const double* __restrict__ s1i = buf0_im + i1;
        const double* __restrict__ s2r = buf0_re + i2;
        const double* __restrict__ s2i = buf0_im + i2;
        const double* __restrict__ s3r = buf0_re + i3;
        const double* __restrict__ s3i = buf0_im + i3;

        double* __restrict__ d0r = buf1_re + o0;
        double* __restrict__ d0i = buf1_im + o0;
        double* __restrict__ d1r = buf1_re + o1;
        double* __restrict__ d1i = buf1_im + o1;
        double* __restrict__ d2r = buf1_re + o2;
        double* __restrict__ d2i = buf1_im + o2;
        double* __restrict__ d3r = buf1_re + o3;
        double* __restrict__ d3i = buf1_im + o3;

        for (int b = 0; b < B; ++b) {
            const double a0r = s0r[b];
            const double a0i = s0i[b];
            const double a1r = s1r[b];
            const double a1i = s1i[b];
            const double a2r = s2r[b];
            const double a2i = s2i[b];
            const double a3r = s3r[b];
            const double a3i = s3i[b];

            const double t0r = a0r + a2r;
            const double t0i = a0i + a2i;
            const double t1r = a0r - a2r;
            const double t1i = a0i - a2i;
            const double t2r = a1r + a3r;
            const double t2i = a1i + a3i;
            const double t3r = a1r - a3r;
            const double t3i = a1i - a3i;

            d0r[b] = t0r + t2r;
            d0i[b] = t0i + t2i;
            d1r[b] = t1r - t3i;
            d1i[b] = t1i + t3r;
            d2r[b] = t0r - t2r;
            d2i[b] = t0i - t2i;
            d3r[b] = t1r + t3i;
            d3i[b] = t1i - t3r;
        }
    }

    double* out_re = nullptr;
    double* out_im = nullptr;
    fft_stockham_from_s4<true, B>(buf1_re, buf1_im, buf0_re, buf0_im, out_re, out_im);

    // Scatter transposed batch lanes to NH and SH grid rows
    for (int b = 0; b < B; ++b) {
        const int jh = jh0 + b;
        const int jn = nlat_ - 1 - jh;
        double* __restrict__ row_n =
            grid_out + static_cast<std::size_t>(jn) * static_cast<std::size_t>(N);
        double* __restrict__ row_s =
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
void SpectralTransform::fft_inverse_grid(const double* __restrict__ scale,
                                         const double* __restrict__ s_re,
                                         const double* __restrict__ s_im,
                                         const double* __restrict__ a_re,
                                         const double* __restrict__ a_im, ThreadScratch& sc,
                                         double* __restrict__ grid_out) const noexcept {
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

void SpectralTransform::g2s_2d(const double* __restrict__ grid_in,
                               double* __restrict__ spec_out) const {
    ThreadScratch fallback;
    ThreadScratch& sc = get_scratch(fallback);
    const int N = nlon_;
    const int nh = nh_;
    const double inv_n = 1.0 / static_cast<double>(N);

    double* __restrict__ s_re = sc.sA_re.data();
    double* __restrict__ s_im = sc.sA_im.data();
    double* __restrict__ a_re = sc.aA_re.data();
    double* __restrict__ a_im = sc.aA_im.data();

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

        const double* __restrict__ sr = s_re + moff;
        const double* __restrict__ ar = a_re + moff;

        if (m == 0) {
            for (int ie = 0; ie < ne; ++ie) {
                const double* __restrict__ P =
                    P_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                double s = 0.0;
                for (int jh = 0; jh < nh; ++jh) {
                    s += P[jh] * sr[jh];
                }
                spec_out[2 * ie] = s;
            }
            for (int io = 0; io < no; ++io) {
                const double* __restrict__ P =
                    P_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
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
                const double* __restrict__ P =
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
                const double* __restrict__ P =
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

void SpectralTransform::s2g_2d(const double* __restrict__ spec_in,
                               double* __restrict__ grid_out) const {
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
                const double* __restrict__ P =
                    P_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                for (int jh = 0; jh < nh; ++jh) {
                    sr[jh] += c * P[jh];
                }
            }
            for (int io = 0; io < no; ++io) {
                const double c = spec_in[2 * io + 1];
                const double* __restrict__ P =
                    P_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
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
                const double* __restrict__ P =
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
                const double* __restrict__ P =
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

void SpectralTransform::g2s_3d(const double* grid_in, double* spec_out) const {
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * nlon_;
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    dispatch_levels_omp(*this, grid_.nlev, [this, grid_in, spec_out, n2d, nm](int k) {
        g2s_2d(grid_in + static_cast<std::size_t>(k) * n2d,
               spec_out + static_cast<std::size_t>(k) * nm);
    });
}

void SpectralTransform::s2g_3d(const double* spec_in, double* grid_out) const {
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * nlon_;
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    dispatch_levels_omp(*this, grid_.nlev, [this, spec_in, grid_out, n2d, nm](int k) {
        s2g_2d(spec_in + static_cast<std::size_t>(k) * nm,
               grid_out + static_cast<std::size_t>(k) * n2d);
    });
}

void SpectralTransform::grad_2d(const double* __restrict__ f_spec, double* __restrict__ df_dx,
                                double* __restrict__ df_dy) const {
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
            accumulate_grad_zonal_parity(H_even_.data(), eo, ne, nh, 0, f_spec, ayr);
            accumulate_grad_zonal_parity(H_odd_.data(), oo, no, nh, 1, f_spec, syr);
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

void SpectralTransform::vordiv_to_uv_2d(const double* __restrict__ vor_spec,
                                        const double* __restrict__ div_spec,
                                        double* __restrict__ u_grid,
                                        double* __restrict__ v_grid) const {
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
            accumulate_vordiv_to_uv_zonal_parity(
                H_even_.data(), eo, ne, nh, 0, grid_.inv_lap.data(), vor_spec, div_spec, aur, avr);
            accumulate_vordiv_to_uv_zonal_parity(H_odd_.data(), oo, no, nh, 1, grid_.inv_lap.data(),
                                                 vor_spec, div_spec, sur, svr);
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

void SpectralTransform::vordiv_to_uv_3d(const double* vor_spec, const double* div_spec,
                                        double* u_grid, double* v_grid) const {
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * nlon_;
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    dispatch_levels_omp(*this, grid_.nlev,
                        [this, vor_spec, div_spec, u_grid, v_grid, n2d, nm](int k) {
                            vordiv_to_uv_2d(vor_spec + static_cast<std::size_t>(k) * nm,
                                            div_spec + static_cast<std::size_t>(k) * nm,
                                            u_grid + static_cast<std::size_t>(k) * n2d,
                                            v_grid + static_cast<std::size_t>(k) * n2d);
                        });
}

void SpectralTransform::curl_div_2d(const double* __restrict__ A_grid,
                                    const double* __restrict__ B_grid,
                                    double* __restrict__ curl_spec,
                                    double* __restrict__ div_spec) const {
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

            const double* __restrict__ sAr = sA_re + moff;
            const double* __restrict__ aAr = aA_re + moff;
            const double* __restrict__ sBr = sB_re + moff;
            const double* __restrict__ aBr = aB_re + moff;

            if (m == 0) {
                accumulate_curl_div_zonal_parity<DoCurl, DoDiv>(H_even_.data(), eo, ne, nh, 0, aAr,
                                                                aBr, curl_spec, div_spec);
                accumulate_curl_div_zonal_parity<DoCurl, DoDiv>(H_odd_.data(), oo, no, nh, 1, sAr,
                                                                sBr, curl_spec, div_spec);
            } else {
                const double* __restrict__ sAi = sA_im + moff;
                const double* __restrict__ aAi = aA_im + moff;
                const double* __restrict__ sBi = sB_im + moff;
                const double* __restrict__ aBi = aB_im + moff;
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

void SpectralTransform::uv_to_vordiv_3d(const double* u_grid, const double* v_grid,
                                        double* vor_spec, double* div_spec) const {
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * nlon_;
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    dispatch_levels_omp(
        *this, grid_.nlev, [this, u_grid, v_grid, vor_spec, div_spec, n2d, nm](int k) {
            curl_div_2d(u_grid + static_cast<std::size_t>(k) * n2d,
                        v_grid + static_cast<std::size_t>(k) * n2d,
                        vor_spec ? (vor_spec + static_cast<std::size_t>(k) * nm) : nullptr,
                        div_spec ? (div_spec + static_cast<std::size_t>(k) * nm) : nullptr);
        });
}

void SpectralTransform::zonal_projection_matrix(int m, const double* g_lat, double* M_out) const {
    const int Nm = T_ - m + 1;
    const int nh = nh_;
    const int ne = even_count_[static_cast<std::size_t>(m)];
    const int no = odd_count_[static_cast<std::size_t>(m)];
    const double* Pe =
        P_even_.data() + static_cast<std::size_t>(even_offset_[static_cast<std::size_t>(m)]) * nh;
    const double* Po =
        P_odd_.data() + static_cast<std::size_t>(odd_offset_[static_cast<std::size_t>(m)]) * nh;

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
    for (const auto& sc : scratch_) {
        bytes += sizeof(ThreadScratch) + vbytes(sc.sA_re) + vbytes(sc.sA_im) + vbytes(sc.aA_re) +
                 vbytes(sc.aA_im) + vbytes(sc.sB_re) + vbytes(sc.sB_im) + vbytes(sc.aB_re) +
                 vbytes(sc.aB_im) + vbytes(sc.fft_buf0_re) + vbytes(sc.fft_buf0_im) +
                 vbytes(sc.fft_buf1_re) + vbytes(sc.fft_buf1_im) + vbytes(sc.g_sym) +
                 vbytes(sc.g_asym);
    }
    return bytes;
}

} // namespace openlbm
