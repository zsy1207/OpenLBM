#include "openlbm/spectral.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace openlbm {

namespace {
constexpr double kPi = 3.141592653589793238462643383279502884;

inline int omp_num_slots() noexcept {
#ifdef _OPENMP
    return std::max(1, omp_get_max_threads());
#else
    return 1;
#endif
}
}  // namespace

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
    sc.tmp_re.assign(static_cast<std::size_t>(nlon_), 0.0);
    sc.tmp_im.assign(static_cast<std::size_t>(nlon_), 0.0);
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
    : grid_(grid),
      T_(grid.T),
      nlat_(grid.nlat),
      nh_(grid.nlat / 2),
      nlon_(grid.nlon) {
    log2_nlon_ = 0;
    for (int n = nlon_; n > 1; n >>= 1) {
        ++log2_nlon_;
    }

    // Bit-reversal and twiddle tables for radix-2 Cooley-Tukey FFT
    bitrev_.resize(static_cast<std::size_t>(nlon_));
    for (int i = 0; i < nlon_; ++i) {
        int rev = 0;
        int x = i;
        for (int b = 0; b < log2_nlon_; ++b) {
            rev = (rev << 1) | (x & 1);
            x >>= 1;
        }
        bitrev_[static_cast<std::size_t>(i)] = rev;
    }

    const int half_lon = nlon_ / 2;
    twiddle_re_.resize(static_cast<std::size_t>(half_lon));
    twiddle_im_.resize(static_cast<std::size_t>(half_lon));
    for (int k = 0; k < half_lon; ++k) {
        const double ang = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(nlon_);
        twiddle_re_[static_cast<std::size_t>(k)] = std::cos(ang);
        twiddle_im_[static_cast<std::size_t>(k)] = std::sin(ang);
    }

    // NH quadrature weights & geometric factors (jh = 0..nh-1 -> jn = nlat - 1 - jh)
    const double inv_a = 1.0 / grid_.radius;
    w_half_nh_.resize(static_cast<std::size_t>(nh_));
    w_vec_nh_.resize(static_cast<std::size_t>(nh_));
    coslat_nh_.resize(static_cast<std::size_t>(nh_));
    inv_cos_nh_.resize(static_cast<std::size_t>(nh_));
    inv_a_cos_nh_.resize(static_cast<std::size_t>(nh_));
    inv_cos2_nh_.resize(static_cast<std::size_t>(nh_));
    for (int jh = 0; jh < nh_; ++jh) {
        const std::size_t jhu = static_cast<std::size_t>(jh);
        const int jn = nlat_ - 1 - jh;
        const double wh = 0.5 * grid_.weights[static_cast<std::size_t>(jn)];
        const double c = grid_.coslat[static_cast<std::size_t>(jn)];
        const double ic = 1.0 / c;
        w_half_nh_[jhu] = wh;
        coslat_nh_[jhu] = c;
        inv_cos_nh_[jhu] = ic;
        inv_a_cos_nh_[jhu] = inv_a * ic;
        w_vec_nh_[jhu] = wh * inv_a * ic;
        inv_cos2_nh_[jhu] = grid_.inv_cos2[static_cast<std::size_t>(jn)];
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
        const double cos_phi = coslat_nh_[static_cast<std::size_t>(jh)];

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

    const double* __restrict__ tw_re = twiddle_re_.data();
    const double* __restrict__ tw_im = twiddle_im_.data();
    for (int len = 2; len <= N; len <<= 1) {
        const int half = len >> 1;
        const int step = N / len;
        for (int i = 0; i < N; i += len) {
            for (int j = 0; j < half; ++j) {
                const int tw = j * step;
                const double wr = tw_re[tw];
                const double wi = tw_im[tw];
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

void SpectralTransform::fft_inverse_pair(
    double* __restrict__ tmp_re,
    double* __restrict__ tmp_im,
    double* __restrict__ out_n,
    double* __restrict__ out_s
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
                const double wi = -tw_im[tw];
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

    if (out_n) {
        std::memcpy(out_n, tmp_re, static_cast<std::size_t>(N) * sizeof(double));
    }
    if (out_s) {
        std::memcpy(out_s, tmp_im, static_cast<std::size_t>(N) * sizeof(double));
    }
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
        const int jn = nlat_ - 1 - jh;
        const int js = jh;
        fft_forward_pair(
            grid_in + static_cast<std::size_t>(jn) * N,
            grid_in + static_cast<std::size_t>(js) * N,
            tr,
            ti
        );
        const double w = w_half_nh_[static_cast<std::size_t>(jh)] * inv_n;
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
    const int N = nlon_;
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
        std::memset(sr, 0, static_cast<std::size_t>(nh) * sizeof(double));
        std::memset(ar, 0, static_cast<std::size_t>(nh) * sizeof(double));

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
            std::memset(si, 0, static_cast<std::size_t>(nh) * sizeof(double));
            std::memset(ai, 0, static_cast<std::size_t>(nh) * sizeof(double));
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
    const int* __restrict__ br = bitrev_.data();

    for (int jh = 0; jh < nh; ++jh) {
        const int jn = nlat_ - 1 - jh;
        const int js = jh;
        std::memset(tr, 0, static_cast<std::size_t>(N) * sizeof(double));
        std::memset(ti, 0, static_cast<std::size_t>(N) * sizeof(double));

        tr[br[0]] = s_re[jh] + a_re[jh];
        ti[br[0]] = s_re[jh] - a_re[jh];
        for (int m = 1; m <= T_; ++m) {
            const std::size_t off = static_cast<std::size_t>(m) * nh + jh;
            const double xnr = s_re[off] + a_re[off];
            const double xsr = s_re[off] - a_re[off];
            const double xni = s_im[off] + a_im[off];
            const double xsi = s_im[off] - a_im[off];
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
}

void SpectralTransform::g2s_3d(const double* grid_in, double* spec_out) const {
    const int K = grid_.nlev;
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * nlon_;
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const int nthreads = omp_num_slots();
    ensure_scratch_capacity(nthreads);
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int k = 0; k < K; ++k) {
        g2s_2d(grid_in + static_cast<std::size_t>(k) * n2d,
               spec_out + static_cast<std::size_t>(k) * nm);
    }
}

void SpectralTransform::s2g_3d(const double* spec_in, double* grid_out) const {
    const int K = grid_.nlev;
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * nlon_;
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const int nthreads = omp_num_slots();
    ensure_scratch_capacity(nthreads);
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int k = 0; k < K; ++k) {
        s2g_2d(spec_in + static_cast<std::size_t>(k) * nm,
               grid_out + static_cast<std::size_t>(k) * n2d);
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
    const int N = nlon_;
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
        std::memset(syr, 0, static_cast<std::size_t>(nh) * sizeof(double));
        std::memset(ayr, 0, static_cast<std::size_t>(nh) * sizeof(double));

        if (m == 0) {
            std::memset(sx_re + moff, 0, static_cast<std::size_t>(nh) * sizeof(double));
            std::memset(ax_re + moff, 0, static_cast<std::size_t>(nh) * sizeof(double));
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
            std::memset(sxr, 0, static_cast<std::size_t>(nh) * sizeof(double));
            std::memset(sxi, 0, static_cast<std::size_t>(nh) * sizeof(double));
            std::memset(axr, 0, static_cast<std::size_t>(nh) * sizeof(double));
            std::memset(axi, 0, static_cast<std::size_t>(nh) * sizeof(double));
            std::memset(syi, 0, static_cast<std::size_t>(nh) * sizeof(double));
            std::memset(ayi, 0, static_cast<std::size_t>(nh) * sizeof(double));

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
    const int* __restrict__ br = bitrev_.data();

    for (int jh = 0; jh < nh; ++jh) {
        const int jn = nlat_ - 1 - jh;
        const int js = jh;
        const double fac = inv_a_cos_nh_[static_cast<std::size_t>(jh)];

        if (df_dx) {
            std::memset(tr, 0, static_cast<std::size_t>(N) * sizeof(double));
            std::memset(ti, 0, static_cast<std::size_t>(N) * sizeof(double));
            for (int m = 1; m <= T_; ++m) {
                const std::size_t off = static_cast<std::size_t>(m) * nh + jh;
                const double xnr = fac * (sx_re[off] + ax_re[off]);
                const double xsr = fac * (sx_re[off] - ax_re[off]);
                const double xni = fac * (sx_im[off] + ax_im[off]);
                const double xsi = fac * (sx_im[off] - ax_im[off]);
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
                df_dx + static_cast<std::size_t>(jn) * N,
                df_dx + static_cast<std::size_t>(js) * N
            );
        }

        if (df_dy) {
            std::memset(tr, 0, static_cast<std::size_t>(N) * sizeof(double));
            std::memset(ti, 0, static_cast<std::size_t>(N) * sizeof(double));
            tr[br[0]] = fac * (sy_re[jh] + ay_re[jh]);
            ti[br[0]] = fac * (sy_re[jh] - ay_re[jh]);
            for (int m = 1; m <= T_; ++m) {
                const std::size_t off = static_cast<std::size_t>(m) * nh + jh;
                const double xnr = fac * (sy_re[off] + ay_re[off]);
                const double xsr = fac * (sy_re[off] - ay_re[off]);
                const double xni = fac * (sy_im[off] + ay_im[off]);
                const double xsi = fac * (sy_im[off] - ay_im[off]);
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
                df_dy + static_cast<std::size_t>(jn) * N,
                df_dy + static_cast<std::size_t>(js) * N
            );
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
    const int N = nlon_;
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
        std::memset(sur, 0, static_cast<std::size_t>(nh) * sizeof(double));
        std::memset(aur, 0, static_cast<std::size_t>(nh) * sizeof(double));
        std::memset(svr, 0, static_cast<std::size_t>(nh) * sizeof(double));
        std::memset(avr, 0, static_cast<std::size_t>(nh) * sizeof(double));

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
            std::memset(sui, 0, static_cast<std::size_t>(nh) * sizeof(double));
            std::memset(aui, 0, static_cast<std::size_t>(nh) * sizeof(double));
            std::memset(svi, 0, static_cast<std::size_t>(nh) * sizeof(double));
            std::memset(avi, 0, static_cast<std::size_t>(nh) * sizeof(double));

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
    const int* __restrict__ br = bitrev_.data();

    for (int jh = 0; jh < nh; ++jh) {
        const int jn = nlat_ - 1 - jh;
        const int js = jh;
        const double fac = inv_a_cos_nh_[static_cast<std::size_t>(jh)];

        // Inverse paired FFT for u
        std::memset(tr, 0, static_cast<std::size_t>(N) * sizeof(double));
        std::memset(ti, 0, static_cast<std::size_t>(N) * sizeof(double));
        tr[br[0]] = fac * (su_re[jh] + au_re[jh]);
        ti[br[0]] = fac * (su_re[jh] - au_re[jh]);
        for (int m = 1; m <= T_; ++m) {
            const std::size_t off = static_cast<std::size_t>(m) * nh + jh;
            const double xnr = fac * (su_re[off] + au_re[off]);
            const double xsr = fac * (su_re[off] - au_re[off]);
            const double xni = fac * (su_im[off] + au_im[off]);
            const double xsi = fac * (su_im[off] - au_im[off]);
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
            u_grid + static_cast<std::size_t>(jn) * N,
            u_grid + static_cast<std::size_t>(js) * N
        );

        // Inverse paired FFT for v
        std::memset(tr, 0, static_cast<std::size_t>(N) * sizeof(double));
        std::memset(ti, 0, static_cast<std::size_t>(N) * sizeof(double));
        tr[br[0]] = fac * (sv_re[jh] + av_re[jh]);
        ti[br[0]] = fac * (sv_re[jh] - av_re[jh]);
        for (int m = 1; m <= T_; ++m) {
            const std::size_t off = static_cast<std::size_t>(m) * nh + jh;
            const double xnr = fac * (sv_re[off] + av_re[off]);
            const double xsr = fac * (sv_re[off] - av_re[off]);
            const double xni = fac * (sv_im[off] + av_im[off]);
            const double xsi = fac * (sv_im[off] - av_im[off]);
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
            v_grid + static_cast<std::size_t>(jn) * N,
            v_grid + static_cast<std::size_t>(js) * N
        );
    }
}

void SpectralTransform::vordiv_to_uv_3d(
    const double* vor_spec,
    const double* div_spec,
    double* u_grid,
    double* v_grid
) const {
    const int K = grid_.nlev;
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * nlon_;
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const int nthreads = omp_num_slots();
    ensure_scratch_capacity(nthreads);
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int k = 0; k < K; ++k) {
        vordiv_to_uv_2d(
            vor_spec + static_cast<std::size_t>(k) * nm,
            div_spec + static_cast<std::size_t>(k) * nm,
            u_grid + static_cast<std::size_t>(k) * n2d,
            v_grid + static_cast<std::size_t>(k) * n2d
        );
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
        const int jn = nlat_ - 1 - jh;
        const int js = jh;
        const double w = w_vec_nh_[static_cast<std::size_t>(jh)] * inv_n;
        const double w05 = 0.5 * w;

        // Forward paired FFT for A
        fft_forward_pair(
            A_grid + static_cast<std::size_t>(jn) * N,
            A_grid + static_cast<std::size_t>(js) * N,
            tr,
            ti
        );
        sA_re[jh] = w * (tr[0] + ti[0]);
        aA_re[jh] = w * (tr[0] - ti[0]);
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
            sA_re[off] = w05 * (ac + bd);
            aA_re[off] = w05 * (ac - bd);
            sA_im[off] = w05 * (b_d + c_a);
            aA_im[off] = w05 * (b_d - c_a);
        }

        // Forward paired FFT for B
        fft_forward_pair(
            B_grid + static_cast<std::size_t>(jn) * N,
            B_grid + static_cast<std::size_t>(js) * N,
            tr,
            ti
        );
        sB_re[jh] = w * (tr[0] + ti[0]);
        aB_re[jh] = w * (tr[0] - ti[0]);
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
            sB_re[off] = w05 * (ac + bd);
            aB_re[off] = w05 * (ac - bd);
            sB_im[off] = w05 * (b_d + c_a);
            aB_im[off] = w05 * (b_d - c_a);
        }
    }

    const bool do_curl = (curl_spec != nullptr);
    const bool do_div = (div_spec != nullptr);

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
            for (int ie = 0; ie < ne; ++ie) {
                const int n = 2 * ie;
                const double* __restrict__ H = H_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                if (do_curl && do_div) {
                    double c_val = 0.0, d_val = 0.0;
                    for (int jh = 0; jh < nh; ++jh) {
                        const double h = H[jh];
                        c_val += h * aAr[jh];
                        d_val -= h * aBr[jh];
                    }
                    curl_spec[n] = c_val;
                    div_spec[n] = d_val;
                } else if (do_div) {
                    double d_val = 0.0;
                    for (int jh = 0; jh < nh; ++jh) d_val -= H[jh] * aBr[jh];
                    div_spec[n] = d_val;
                } else {
                    double c_val = 0.0;
                    for (int jh = 0; jh < nh; ++jh) c_val += H[jh] * aAr[jh];
                    curl_spec[n] = c_val;
                }
            }
            for (int io = 0; io < no; ++io) {
                const int n = 2 * io + 1;
                const double* __restrict__ H = H_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                if (do_curl && do_div) {
                    double c_val = 0.0, d_val = 0.0;
                    for (int jh = 0; jh < nh; ++jh) {
                        const double h = H[jh];
                        c_val += h * sAr[jh];
                        d_val -= h * sBr[jh];
                    }
                    curl_spec[n] = c_val;
                    div_spec[n] = d_val;
                } else if (do_div) {
                    double d_val = 0.0;
                    for (int jh = 0; jh < nh; ++jh) d_val -= H[jh] * sBr[jh];
                    div_spec[n] = d_val;
                } else {
                    double c_val = 0.0;
                    for (int jh = 0; jh < nh; ++jh) c_val += H[jh] * sAr[jh];
                    curl_spec[n] = c_val;
                }
            }
        } else {
            const double* __restrict__ sAi = sA_im + moff;
            const double* __restrict__ aAi = aA_im + moff;
            const double* __restrict__ sBi = sB_im + moff;
            const double* __restrict__ aBi = aB_im + moff;
            const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
            const double md = static_cast<double>(m);

            if (do_curl && do_div) {
                for (int ie = 0; ie < ne; ++ie) {
                    const double* __restrict__ P = P_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                    const double* __restrict__ H = H_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                    double cr = 0.0, ci = 0.0, dr = 0.0, di = 0.0;
                    for (int jh = 0; jh < nh; ++jh) {
                        const double p = P[jh];
                        const double h = H[jh];
                        cr += (-md * sBi[jh]) * p + aAr[jh] * h;
                        ci += (md * sBr[jh]) * p + aAi[jh] * h;
                        dr += (-md * sAi[jh]) * p - aBr[jh] * h;
                        di += (md * sAr[jh]) * p - aBi[jh] * h;
                    }
                    const int ridx = rbase + 2 * (2 * ie);
                    curl_spec[ridx] = cr;
                    curl_spec[ridx + 1] = ci;
                    div_spec[ridx] = dr;
                    div_spec[ridx + 1] = di;
                }
                for (int io = 0; io < no; ++io) {
                    const double* __restrict__ P = P_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                    const double* __restrict__ H = H_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                    double cr = 0.0, ci = 0.0, dr = 0.0, di = 0.0;
                    for (int jh = 0; jh < nh; ++jh) {
                        const double p = P[jh];
                        const double h = H[jh];
                        cr += (-md * aBi[jh]) * p + sAr[jh] * h;
                        ci += (md * aBr[jh]) * p + sAi[jh] * h;
                        dr += (-md * aAi[jh]) * p - sBr[jh] * h;
                        di += (md * aAr[jh]) * p - sBi[jh] * h;
                    }
                    const int ridx = rbase + 2 * (2 * io + 1);
                    curl_spec[ridx] = cr;
                    curl_spec[ridx + 1] = ci;
                    div_spec[ridx] = dr;
                    div_spec[ridx + 1] = di;
                }
            } else if (do_div) {
                for (int ie = 0; ie < ne; ++ie) {
                    const double* __restrict__ P = P_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                    const double* __restrict__ H = H_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                    double dr = 0.0, di = 0.0;
                    for (int jh = 0; jh < nh; ++jh) {
                        const double p = P[jh];
                        const double h = H[jh];
                        dr += (-md * sAi[jh]) * p - aBr[jh] * h;
                        di += (md * sAr[jh]) * p - aBi[jh] * h;
                    }
                    const int ridx = rbase + 2 * (2 * ie);
                    div_spec[ridx] = dr;
                    div_spec[ridx + 1] = di;
                }
                for (int io = 0; io < no; ++io) {
                    const double* __restrict__ P = P_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                    const double* __restrict__ H = H_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                    double dr = 0.0, di = 0.0;
                    for (int jh = 0; jh < nh; ++jh) {
                        const double p = P[jh];
                        const double h = H[jh];
                        dr += (-md * aAi[jh]) * p - sBr[jh] * h;
                        di += (md * aAr[jh]) * p - sBi[jh] * h;
                    }
                    const int ridx = rbase + 2 * (2 * io + 1);
                    div_spec[ridx] = dr;
                    div_spec[ridx + 1] = di;
                }
            } else {
                for (int ie = 0; ie < ne; ++ie) {
                    const double* __restrict__ P = P_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                    const double* __restrict__ H = H_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                    double cr = 0.0, ci = 0.0;
                    for (int jh = 0; jh < nh; ++jh) {
                        const double p = P[jh];
                        const double h = H[jh];
                        cr += (-md * sBi[jh]) * p + aAr[jh] * h;
                        ci += (md * sBr[jh]) * p + aAi[jh] * h;
                    }
                    const int ridx = rbase + 2 * (2 * ie);
                    curl_spec[ridx] = cr;
                    curl_spec[ridx + 1] = ci;
                }
                for (int io = 0; io < no; ++io) {
                    const double* __restrict__ P = P_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                    const double* __restrict__ H = H_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                    double cr = 0.0, ci = 0.0;
                    for (int jh = 0; jh < nh; ++jh) {
                        const double p = P[jh];
                        const double h = H[jh];
                        cr += (-md * aBi[jh]) * p + sAr[jh] * h;
                        ci += (md * aBr[jh]) * p + sAi[jh] * h;
                    }
                    const int ridx = rbase + 2 * (2 * io + 1);
                    curl_spec[ridx] = cr;
                    curl_spec[ridx + 1] = ci;
                }
            }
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
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * nlon_;
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const int nthreads = omp_num_slots();
    ensure_scratch_capacity(nthreads);
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int k = 0; k < K; ++k) {
        curl_div_2d(
            u_grid + static_cast<std::size_t>(k) * n2d,
            v_grid + static_cast<std::size_t>(k) * n2d,
            vor_spec ? (vor_spec + static_cast<std::size_t>(k) * nm) : nullptr,
            div_spec ? (div_spec + static_cast<std::size_t>(k) * nm) : nullptr
        );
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
    for (int ie = 0; ie < ne; ++ie) {
        const double* Pi = Pe + static_cast<std::size_t>(ie) * nh;
        for (int je = ie; je < ne; ++je) {
            const double* Pj = Pe + static_cast<std::size_t>(je) * nh;
            double s = 0.0;
            for (int jh = 0; jh < nh; ++jh) {
                s += g_sym[static_cast<std::size_t>(jh)] * Pi[jh] * Pj[jh];
            }
            M_out[(2 * ie) * Nm + (2 * je)] = s;
            M_out[(2 * je) * Nm + (2 * ie)] = s;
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
            M_out[(2 * io + 1) * Nm + (2 * jo + 1)] = s;
            M_out[(2 * jo + 1) * Nm + (2 * io + 1)] = s;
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
            M_out[(2 * ie) * Nm + (2 * jo + 1)] = s;
            M_out[(2 * jo + 1) * Nm + (2 * ie)] = s;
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
        + vbytes(w_half_nh_) + vbytes(w_vec_nh_) + vbytes(coslat_nh_)
        + vbytes(inv_cos_nh_) + vbytes(inv_a_cos_nh_) + vbytes(inv_cos2_nh_);
    for (const auto& sc : scratch_) {
        bytes += sizeof(ThreadScratch)
            + vbytes(sc.sA_re) + vbytes(sc.sA_im) + vbytes(sc.aA_re) + vbytes(sc.aA_im)
            + vbytes(sc.sB_re) + vbytes(sc.sB_im) + vbytes(sc.aB_re) + vbytes(sc.aB_im)
            + vbytes(sc.tmp_re) + vbytes(sc.tmp_im)
            + vbytes(sc.g_sym) + vbytes(sc.g_asym);
    }
    return bytes;
}

}  // namespace openlbm
