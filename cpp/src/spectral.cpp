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

struct SpectralTransform::ThreadScratch {
    std::vector<double> sA_re, sA_im, aA_re, aA_im;  // [(T+1) * nh]
    std::vector<double> sB_re, sB_im, aB_re, aB_im;  // [(T+1) * nh]
    std::vector<double> sC_re, sC_im, aC_re, aC_im;  // [(T+1) * nh] (batched only)
    std::vector<double> sD_re, sD_im, aD_re, aD_im;  // [(T+1) * nh] (batched only)
    std::vector<double> sE_re, sE_im, aE_re, aE_im;  // [(T+1) * nh] (batched only)
    std::vector<double> tmp_re, tmp_im;              // [nlon]
    std::vector<double> g_sym, g_asym;               // [nh]
    bool batched_ready = false;
};

namespace {
thread_local const SpectralTransform* tl_bound_spec = nullptr;
thread_local SpectralTransform::ThreadScratch* tl_bound_scratch = nullptr;

inline SpectralTransform::ThreadScratch* get_bound_scratch(
    const SpectralTransform* self,
    bool need_batched
) noexcept {
    if (tl_bound_spec == self && tl_bound_scratch != nullptr) {
        if (!need_batched || tl_bound_scratch->batched_ready) {
            return tl_bound_scratch;
        }
    }
    return nullptr;
}
}  // namespace

SpectralTransform::~SpectralTransform() = default;

int SpectralTransform::active_team_size(int work_items) noexcept {
#ifdef _OPENMP
    if (omp_in_parallel()) {
        return 1;
    }
    int max_t = omp_get_max_threads();
    if (max_t < 1) {
        max_t = 1;
    }
    if (work_items > 0 && work_items < max_t) {
        return work_items;
    }
    return max_t;
#else
    (void)work_items;
    return 1;
#endif
}

void SpectralTransform::init_scratch_base(ThreadScratch& sc) const {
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

void SpectralTransform::init_scratch_batched(ThreadScratch& sc) const {
    const std::size_t m_nh = static_cast<std::size_t>(T_ + 1) * static_cast<std::size_t>(nh_);
    // Allocate into local temporaries first so sc remains completely untouched if bad_alloc is thrown.
    std::vector<double> sC_re(m_nh, 0.0), sC_im(m_nh, 0.0), aC_re(m_nh, 0.0), aC_im(m_nh, 0.0);
    std::vector<double> sD_re(m_nh, 0.0), sD_im(m_nh, 0.0), aD_re(m_nh, 0.0), aD_im(m_nh, 0.0);
    std::vector<double> sE_re(m_nh, 0.0), sE_im(m_nh, 0.0), aE_re(m_nh, 0.0), aE_im(m_nh, 0.0);
    sc.sC_re.swap(sC_re);
    sc.sC_im.swap(sC_im);
    sc.aC_re.swap(aC_re);
    sc.aC_im.swap(aC_im);
    sc.sD_re.swap(sD_re);
    sc.sD_im.swap(sD_im);
    sc.aD_re.swap(aD_re);
    sc.aD_im.swap(aD_im);
    sc.sE_re.swap(sE_re);
    sc.sE_im.swap(sE_im);
    sc.aE_re.swap(aE_re);
    sc.aE_im.swap(aE_im);
    sc.batched_ready = true;
}

SpectralTransform::TeamScratchLease::TeamScratchLease(
    const SpectralTransform& spec,
    int num_slots,
    bool need_batched
) : spec_(&spec) {
    if (num_slots <= 0) {
        return;
    }
    const std::size_t count = static_cast<std::size_t>(num_slots);
    slots_.reserve(count);

    try {
        // 1. Pop up to `count` idle slots from the pool, preferring already-batched
        //    slots when `need_batched` is true so we avoid upgrading extra slots.
        {
            std::lock_guard<std::mutex> lock(spec_->scratch_mutex_);
            if (need_batched) {
                for (std::size_t i = spec_->free_scratch_.size(); i > 0 && slots_.size() < count; --i) {
                    ThreadScratch* sc = spec_->free_scratch_[i - 1];
                    if (sc->batched_ready) {
                        slots_.push_back(sc);
                        spec_->free_scratch_.erase(
                            spec_->free_scratch_.begin() + static_cast<std::ptrdiff_t>(i - 1)
                        );
                    }
                }
            }
            while (!spec_->free_scratch_.empty() && slots_.size() < count) {
                slots_.push_back(spec_->free_scratch_.back());
                spec_->free_scratch_.pop_back();
            }
        }

        // 2. Upgrade any checked-out slots that need batched buffers (outside mutex).
        if (need_batched) {
            for (ThreadScratch* sc : slots_) {
                if (!sc->batched_ready) {
                    spec_->init_scratch_batched(*sc);
                }
            }
        }

        // 3. Allocate any remaining slots needed for this active team (outside mutex).
        while (slots_.size() < count) {
            auto ptr = std::make_unique<ThreadScratch>();
            spec_->init_scratch_base(*ptr);
            if (need_batched) {
                spec_->init_scratch_batched(*ptr);
            }
            ThreadScratch* raw = ptr.get();
            {
                std::lock_guard<std::mutex> lock(spec_->scratch_mutex_);
                // Ensure free_scratch_ can always accept all owned slots without allocating in release().
                spec_->free_scratch_.reserve(spec_->owned_scratch_.size() + 1);
                spec_->owned_scratch_.push_back(std::move(ptr));
            }
            slots_.push_back(raw);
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
    : spec_(other.spec_), slots_(std::move(other.slots_)) {
    other.spec_ = nullptr;
    other.slots_.clear();
}

SpectralTransform::TeamScratchLease& SpectralTransform::TeamScratchLease::operator=(
    TeamScratchLease&& other
) noexcept {
    if (this != &other) {
        release();
        spec_ = other.spec_;
        slots_ = std::move(other.slots_);
        other.spec_ = nullptr;
        other.slots_.clear();
    }
    return *this;
}

void SpectralTransform::TeamScratchLease::release() noexcept {
    if (spec_ == nullptr || slots_.empty()) {
        slots_.clear();
        spec_ = nullptr;
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(spec_->scratch_mutex_);
        for (ThreadScratch* sc : slots_) {
            spec_->free_scratch_.push_back(sc);
        }
    } catch (...) {
        // free_scratch_ capacity is pre-reserved to >= owned_scratch_.size()
    }
    slots_.clear();
    spec_ = nullptr;
}

SpectralTransform::ThreadScratch& SpectralTransform::TeamScratchLease::for_current_thread() const noexcept {
    std::size_t idx = 0;
#ifdef _OPENMP
    if (slots_.size() > 1) {
        const int tid = omp_get_thread_num();
        if (tid > 0 && static_cast<std::size_t>(tid) < slots_.size()) {
            idx = static_cast<std::size_t>(tid);
        }
    }
#endif
    return *slots_[idx];
}

SpectralTransform::ScopedWorkerScratch::ScopedWorkerScratch(const TeamScratchLease& lease) noexcept
    : prev_spec_(tl_bound_spec), prev_scratch_(tl_bound_scratch) {
    if (lease.spec_ != nullptr && !lease.slots_.empty()) {
        tl_bound_spec = lease.spec_;
        tl_bound_scratch = &lease.for_current_thread();
    }
}

SpectralTransform::ScopedWorkerScratch::~ScopedWorkerScratch() noexcept {
    tl_bound_spec = prev_spec_;
    tl_bound_scratch = prev_scratch_;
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

    // Per-worker scratch slots are allocated lazily on the calling thread via
    // TeamScratchLease before each active transform/team, avoiding eager allocation
    // for idle/unused visible CPUs and preventing allocations inside OpenMP workers.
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

void SpectralTransform::fft_forward_grid(
    const double* __restrict__ grid_in,
    const double* __restrict__ weights,
    double inv_n,
    ThreadScratch& sc,
    double* __restrict__ s_re,
    double* __restrict__ s_im,
    double* __restrict__ a_re,
    double* __restrict__ a_im
) const noexcept {
    double* __restrict__ tr = sc.tmp_re.data();
    double* __restrict__ ti = sc.tmp_im.data();
    for (int jh = 0; jh < nh_; ++jh) {
        const double w = weights[static_cast<std::size_t>(jh)] * inv_n;
        fft_forward_row(jh, w, grid_in, tr, ti, s_re, s_im, a_re, a_im);
    }
}

void SpectralTransform::fft_forward_grid_add_neg_d_dx(
    const double* __restrict__ grid_in,
    const double* __restrict__ weights,
    double inv_n,
    ThreadScratch& sc,
    double* __restrict__ s_re,
    double* __restrict__ s_im,
    double* __restrict__ a_re,
    double* __restrict__ a_im
) const noexcept {
    const int N = nlon_;
    const int nh = nh_;
    double* __restrict__ tr = sc.tmp_re.data();
    double* __restrict__ ti = sc.tmp_im.data();
    for (int jh = 0; jh < nh; ++jh) {
        const std::size_t n_off = static_cast<std::size_t>(nlat_ - 1 - jh) * N;
        const std::size_t s_off = static_cast<std::size_t>(jh) * N;
        const double w05 = 0.5 * weights[static_cast<std::size_t>(jh)] * inv_n;
        fft_forward_pair(grid_in + n_off, grid_in + s_off, tr, ti);
        for (int m = 1; m <= T_; ++m) {
            const double a = tr[m];
            const double b = ti[m];
            const double c = tr[N - m];
            const double d = ti[N - m];
            const double ac = a + c;
            const double bd = b + d;
            const double b_d = b - d;
            const double c_a = c - a;
            const double mw = static_cast<double>(m) * w05;
            const std::size_t off = static_cast<std::size_t>(m) * nh + jh;
            s_re[off] += mw * (b_d + c_a);
            s_im[off] -= mw * (ac + bd);
            a_re[off] += mw * (b_d - c_a);
            a_im[off] -= mw * (ac - bd);
        }
    }
}

template <bool Scaled>
void SpectralTransform::fft_inverse_grid(
    const double* __restrict__ scale,
    const double* __restrict__ s_re,
    const double* __restrict__ s_im,
    const double* __restrict__ a_re,
    const double* __restrict__ a_im,
    ThreadScratch& sc,
    double* __restrict__ grid_out
) const noexcept {
    double* __restrict__ tr = sc.tmp_re.data();
    double* __restrict__ ti = sc.tmp_im.data();
    for (int jh = 0; jh < nh_; ++jh) {
        const double fac = Scaled ? scale[static_cast<std::size_t>(jh)] : 1.0;
        fft_inverse_row<Scaled>(jh, fac, s_re, s_im, a_re, a_im, tr, ti, grid_out);
    }
}

void SpectralTransform::g2s_2d(const double* __restrict__ grid_in, double* __restrict__ spec_out) const {
    if (ThreadScratch* bound = get_bound_scratch(this, false)) {
        g2s_2d_impl(grid_in, spec_out, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1, false);
    g2s_2d_impl(grid_in, spec_out, lease.for_current_thread());
}

void SpectralTransform::g2s_2d_impl(
    const double* __restrict__ grid_in,
    double* __restrict__ spec_out,
    ThreadScratch& sc
) const noexcept {
    const int N = nlon_;
    const int nh = nh_;
    const double inv_n = 1.0 / static_cast<double>(N);

    double* __restrict__ s_re = sc.sA_re.data();
    double* __restrict__ s_im = sc.sA_im.data();
    double* __restrict__ a_re = sc.aA_re.data();
    double* __restrict__ a_im = sc.aA_im.data();

    // Paired NH+SH forward FFT -> directly populate weighted symmetric/antisymmetric arrays [m * nh + jh]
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
    if (ThreadScratch* bound = get_bound_scratch(this, false)) {
        s2g_2d_impl(spec_in, grid_out, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1, false);
    s2g_2d_impl(spec_in, grid_out, lease.for_current_thread());
}

void SpectralTransform::s2g_2d_impl(
    const double* __restrict__ spec_in,
    double* __restrict__ grid_out,
    ThreadScratch& sc
) const noexcept {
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

    fft_inverse_grid<false>(nullptr, s_re, s_im, a_re, a_im, sc, grid_out);
}

void SpectralTransform::g2s_3d(const double* grid_in, double* spec_out) const {
    const int K = grid_.nlev;
    if (K <= 0) return;
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * nlon_;
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const int nthreads = active_team_size(K);
    TeamScratchLease lease(*this, nthreads, false);
    #pragma omp parallel for schedule(static) num_threads(nthreads) if(nthreads > 1)
    for (int k = 0; k < K; ++k) {
        g2s_2d_impl(
            grid_in + static_cast<std::size_t>(k) * n2d,
            spec_out + static_cast<std::size_t>(k) * nm,
            lease.for_current_thread()
        );
    }
}

void SpectralTransform::s2g_3d(const double* spec_in, double* grid_out) const {
    const int K = grid_.nlev;
    if (K <= 0) return;
    const std::size_t n2d = static_cast<std::size_t>(nlat_) * nlon_;
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
    const int nthreads = active_team_size(K);
    TeamScratchLease lease(*this, nthreads, false);
    #pragma omp parallel for schedule(static) num_threads(nthreads) if(nthreads > 1)
    for (int k = 0; k < K; ++k) {
        s2g_2d_impl(
            spec_in + static_cast<std::size_t>(k) * nm,
            grid_out + static_cast<std::size_t>(k) * n2d,
            lease.for_current_thread()
        );
    }
}

void SpectralTransform::grad_2d(
    const double* __restrict__ f_spec,
    double* __restrict__ df_dx,
    double* __restrict__ df_dy
) const {
    if (!df_dx && !df_dy) return;
    if (ThreadScratch* bound = get_bound_scratch(this, false)) {
        grad_2d_impl(f_spec, df_dx, df_dy, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1, false);
    grad_2d_impl(f_spec, df_dx, df_dy, lease.for_current_thread());
}

void SpectralTransform::grad_2d_impl(
    const double* __restrict__ f_spec,
    double* __restrict__ df_dx,
    double* __restrict__ df_dy,
    ThreadScratch& sc
) const noexcept {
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

    if (df_dx) {
        fft_inverse_grid<true>(inv_a_cos_nh_.data(), sx_re, sx_im, ax_re, ax_im, sc, df_dx);
    }

    if (df_dy) {
        fft_inverse_grid<true>(inv_a_cos_nh_.data(), sy_re, sy_im, ay_re, ay_im, sc, df_dy);
    }
}

void SpectralTransform::vordiv_to_uv_2d(
    const double* __restrict__ vor_spec,
    const double* __restrict__ div_spec,
    double* __restrict__ u_grid,
    double* __restrict__ v_grid
) const {
    if (ThreadScratch* bound = get_bound_scratch(this, false)) {
        vordiv_to_uv_2d_impl(vor_spec, div_spec, u_grid, v_grid, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1, false);
    vordiv_to_uv_2d_impl(vor_spec, div_spec, u_grid, v_grid, lease.for_current_thread());
}

void SpectralTransform::vordiv_to_uv_2d_impl(
    const double* __restrict__ vor_spec,
    const double* __restrict__ div_spec,
    double* __restrict__ u_grid,
    double* __restrict__ v_grid,
    ThreadScratch& sc
) const noexcept {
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

    fft_inverse_grid<true>(inv_a_cos_nh_.data(), su_re, su_im, au_re, au_im, sc, u_grid);
    fft_inverse_grid<true>(inv_a_cos_nh_.data(), sv_re, sv_im, av_re, av_im, sc, v_grid);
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
    const int nthreads = active_team_size(K);
    TeamScratchLease lease(*this, nthreads, false);
    #pragma omp parallel for schedule(static) num_threads(nthreads) if(nthreads > 1)
    for (int k = 0; k < K; ++k) {
        vordiv_to_uv_2d_impl(
            vor_spec + static_cast<std::size_t>(k) * nm,
            div_spec + static_cast<std::size_t>(k) * nm,
            u_grid + static_cast<std::size_t>(k) * n2d,
            v_grid + static_cast<std::size_t>(k) * n2d,
            lease.for_current_thread()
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
    if (ThreadScratch* bound = get_bound_scratch(this, false)) {
        curl_div_2d_impl(A_grid, B_grid, curl_spec, div_spec, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1, false);
    curl_div_2d_impl(A_grid, B_grid, curl_spec, div_spec, lease.for_current_thread());
}

void SpectralTransform::curl_div_2d_impl(
    const double* __restrict__ A_grid,
    const double* __restrict__ B_grid,
    double* __restrict__ curl_spec,
    double* __restrict__ div_spec,
    ThreadScratch& sc
) const noexcept {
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
    const int nthreads = active_team_size(K);
    TeamScratchLease lease(*this, nthreads, false);
    #pragma omp parallel for schedule(static) num_threads(nthreads) if(nthreads > 1)
    for (int k = 0; k < K; ++k) {
        curl_div_2d_impl(
            u_grid + static_cast<std::size_t>(k) * n2d,
            v_grid + static_cast<std::size_t>(k) * n2d,
            vor_spec ? (vor_spec + static_cast<std::size_t>(k) * nm) : nullptr,
            div_spec ? (div_spec + static_cast<std::size_t>(k) * nm) : nullptr,
            lease.for_current_thread()
        );
    }
}

void SpectralTransform::zonal_projection_matrix(int m, const double* g_lat, double* M_out) const {
    if (ThreadScratch* bound = get_bound_scratch(this, false)) {
        zonal_projection_matrix_impl(m, g_lat, M_out, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1, false);
    zonal_projection_matrix_impl(m, g_lat, M_out, lease.for_current_thread());
}

void SpectralTransform::zonal_projection_matrix_impl(
    int m,
    const double* g_lat,
    double* M_out,
    ThreadScratch& sc
) const noexcept {
    const int Nm = T_ - m + 1;
    const int nh = nh_;
    const int ne = even_count_[static_cast<std::size_t>(m)];
    const int no = odd_count_[static_cast<std::size_t>(m)];
    const double* Pe = P_even_.data() + static_cast<std::size_t>(even_offset_[static_cast<std::size_t>(m)]) * nh;
    const double* Po = P_odd_.data() + static_cast<std::size_t>(odd_offset_[static_cast<std::size_t>(m)]) * nh;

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

void SpectralTransform::apply_phase1_2d(
    const double* __restrict__ vor_spec,
    const double* __restrict__ div_spec,
    const double* __restrict__ T_spec,
    double* __restrict__ u_grid,
    double* __restrict__ v_grid,
    double* __restrict__ vor_grid,
    double* __restrict__ div_grid,
    double* __restrict__ T_grid
) const {
    if (ThreadScratch* bound = get_bound_scratch(this, true)) {
        apply_phase1_2d_impl(
            vor_spec, div_spec, T_spec, u_grid, v_grid, vor_grid, div_grid, T_grid, *bound
        );
        return;
    }
    TeamScratchLease lease(*this, 1, true);
    apply_phase1_2d_impl(
        vor_spec, div_spec, T_spec, u_grid, v_grid, vor_grid, div_grid, T_grid,
        lease.for_current_thread()
    );
}

void SpectralTransform::apply_phase1_2d_impl(
    const double* __restrict__ vor_spec,
    const double* __restrict__ div_spec,
    const double* __restrict__ T_spec,
    double* __restrict__ u_grid,
    double* __restrict__ v_grid,
    double* __restrict__ vor_grid,
    double* __restrict__ div_grid,
    double* __restrict__ T_grid,
    ThreadScratch& sc
) const noexcept {
    const int nh = nh_;

    // Slot A: u, Slot B: v, Slot C: vor, Slot D: div, Slot E: T
    double* __restrict__ su_re = sc.sA_re.data();
    double* __restrict__ su_im = sc.sA_im.data();
    double* __restrict__ au_re = sc.aA_re.data();
    double* __restrict__ au_im = sc.aA_im.data();

    double* __restrict__ sv_re = sc.sB_re.data();
    double* __restrict__ sv_im = sc.sB_im.data();
    double* __restrict__ av_re = sc.aB_re.data();
    double* __restrict__ av_im = sc.aB_im.data();

    double* __restrict__ sz_re = sc.sC_re.data();
    double* __restrict__ sz_im = sc.sC_im.data();
    double* __restrict__ az_re = sc.aC_re.data();
    double* __restrict__ az_im = sc.aC_im.data();

    double* __restrict__ sd_re = sc.sD_re.data();
    double* __restrict__ sd_im = sc.sD_im.data();
    double* __restrict__ ad_re = sc.aD_re.data();
    double* __restrict__ ad_im = sc.aD_im.data();

    double* __restrict__ sT_re = sc.sE_re.data();
    double* __restrict__ sT_im = sc.sE_im.data();
    double* __restrict__ aT_re = sc.aE_re.data();
    double* __restrict__ aT_im = sc.aE_im.data();

    // Batched Legendre synthesis:
    // loads P_even_, P_odd_, H_even_, H_odd_ contiguously once per (m, mode) across all 5 fields.
    for (int m = 0; m <= T_; ++m) {
        const int eo = even_offset_[static_cast<std::size_t>(m)];
        const int oo = odd_offset_[static_cast<std::size_t>(m)];
        const int ne = even_count_[static_cast<std::size_t>(m)];
        const int no = odd_count_[static_cast<std::size_t>(m)];
        const std::size_t moff = static_cast<std::size_t>(m) * nh;
        const std::size_t nh_count = static_cast<std::size_t>(nh);

        double* __restrict__ sur = su_re + moff;
        double* __restrict__ aur = au_re + moff;
        double* __restrict__ svr = sv_re + moff;
        double* __restrict__ avr = av_re + moff;
        double* __restrict__ szr = sz_re + moff;
        double* __restrict__ azr = az_re + moff;
        double* __restrict__ sdr = sd_re + moff;
        double* __restrict__ adr = ad_re + moff;
        double* __restrict__ sTr = sT_re + moff;
        double* __restrict__ aTr = aT_re + moff;

        std::fill_n(sur, nh_count, 0.0);
        std::fill_n(aur, nh_count, 0.0);
        std::fill_n(svr, nh_count, 0.0);
        std::fill_n(avr, nh_count, 0.0);
        std::fill_n(szr, nh_count, 0.0);
        std::fill_n(azr, nh_count, 0.0);
        std::fill_n(sdr, nh_count, 0.0);
        std::fill_n(adr, nh_count, 0.0);
        std::fill_n(sTr, nh_count, 0.0);
        std::fill_n(aTr, nh_count, 0.0);

        if (m == 0) {
            for (int ie = 0; ie < ne; ++ie) {
                const int n = 2 * ie;
                const double ilap = grid_.inv_lap[static_cast<std::size_t>(n)];
                const double vr = vor_spec[n];
                const double dr = div_spec[n];
                const double tr_c = T_spec[n];
                const double psi = ilap * vr;
                const double chi = ilap * dr;
                const double* __restrict__ P = P_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                const double* __restrict__ H = H_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                #pragma omp simd
                for (int jh = 0; jh < nh; ++jh) {
                    const double p = P[jh];
                    const double h = H[jh];
                    aur[jh] -= psi * h;
                    avr[jh] += chi * h;
                    szr[jh] += vr * p;
                    sdr[jh] += dr * p;
                    sTr[jh] += tr_c * p;
                }
            }
            for (int io = 0; io < no; ++io) {
                const int n = 2 * io + 1;
                const double ilap = grid_.inv_lap[static_cast<std::size_t>(n)];
                const double vr = vor_spec[n];
                const double dr = div_spec[n];
                const double tr_c = T_spec[n];
                const double psi = ilap * vr;
                const double chi = ilap * dr;
                const double* __restrict__ P = P_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                const double* __restrict__ H = H_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                #pragma omp simd
                for (int jh = 0; jh < nh; ++jh) {
                    const double p = P[jh];
                    const double h = H[jh];
                    sur[jh] -= psi * h;
                    svr[jh] += chi * h;
                    azr[jh] += vr * p;
                    adr[jh] += dr * p;
                    aTr[jh] += tr_c * p;
                }
            }
        } else {
            double* __restrict__ sui = su_im + moff;
            double* __restrict__ aui = au_im + moff;
            double* __restrict__ svi = sv_im + moff;
            double* __restrict__ avi = av_im + moff;
            double* __restrict__ szi = sz_im + moff;
            double* __restrict__ azi = az_im + moff;
            double* __restrict__ sdi = sd_im + moff;
            double* __restrict__ adi = ad_im + moff;
            double* __restrict__ sTi = sT_im + moff;
            double* __restrict__ aTi = aT_im + moff;

            std::fill_n(sui, nh_count, 0.0);
            std::fill_n(aui, nh_count, 0.0);
            std::fill_n(svi, nh_count, 0.0);
            std::fill_n(avi, nh_count, 0.0);
            std::fill_n(szi, nh_count, 0.0);
            std::fill_n(azi, nh_count, 0.0);
            std::fill_n(sdi, nh_count, 0.0);
            std::fill_n(adi, nh_count, 0.0);
            std::fill_n(sTi, nh_count, 0.0);
            std::fill_n(aTi, nh_count, 0.0);

            const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
            const double md = static_cast<double>(m);

            for (int ie = 0; ie < ne; ++ie) {
                const int n = m + 2 * ie;
                const int ridx = rbase + 2 * (2 * ie);
                const double ilap = grid_.inv_lap[static_cast<std::size_t>(n)];
                const double vr = vor_spec[ridx], vi = vor_spec[ridx + 1];
                const double dr = div_spec[ridx], di = div_spec[ridx + 1];
                const double tr_c = T_spec[ridx], ti_c = T_spec[ridx + 1];
                const double psir = ilap * vr, psii = ilap * vi;
                const double chir = ilap * dr, chii = ilap * di;
                const double m_chii = -md * chii, m_chir = md * chir;
                const double m_psii = -md * psii, m_psir = md * psir;
                const double* __restrict__ P = P_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                const double* __restrict__ H = H_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                #pragma omp simd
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
                    szr[jh] += vr * p;
                    szi[jh] += vi * p;
                    sdr[jh] += dr * p;
                    sdi[jh] += di * p;
                    sTr[jh] += tr_c * p;
                    sTi[jh] += ti_c * p;
                }
            }
            for (int io = 0; io < no; ++io) {
                const int n = m + 2 * io + 1;
                const int ridx = rbase + 2 * (2 * io + 1);
                const double ilap = grid_.inv_lap[static_cast<std::size_t>(n)];
                const double vr = vor_spec[ridx], vi = vor_spec[ridx + 1];
                const double dr = div_spec[ridx], di = div_spec[ridx + 1];
                const double tr_c = T_spec[ridx], ti_c = T_spec[ridx + 1];
                const double psir = ilap * vr, psii = ilap * vi;
                const double chir = ilap * dr, chii = ilap * di;
                const double m_chii = -md * chii, m_chir = md * chir;
                const double m_psii = -md * psii, m_psir = md * psir;
                const double* __restrict__ P = P_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                const double* __restrict__ H = H_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                #pragma omp simd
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
                    azr[jh] += vr * p;
                    azi[jh] += vi * p;
                    adr[jh] += dr * p;
                    adi[jh] += di * p;
                    aTr[jh] += tr_c * p;
                    aTi[jh] += ti_c * p;
                }
            }
        }
    }

    fft_inverse_grid<true>(inv_a_cos_nh_.data(), su_re, su_im, au_re, au_im, sc, u_grid);
    fft_inverse_grid<true>(inv_a_cos_nh_.data(), sv_re, sv_im, av_re, av_im, sc, v_grid);
    fft_inverse_grid<false>(nullptr, sz_re, sz_im, az_re, az_im, sc, vor_grid);
    fft_inverse_grid<false>(nullptr, sd_re, sd_im, ad_re, ad_im, sc, div_grid);
    fft_inverse_grid<false>(nullptr, sT_re, sT_im, aT_re, aT_im, sc, T_grid);
}

void SpectralTransform::apply_phase3_2d(
    const double* __restrict__ Fu_grid,
    const double* __restrict__ Fv_grid,
    const double* __restrict__ KE_grid,
    const double* __restrict__ T_flux_x_grid,
    const double* __restrict__ T_flux_y_grid,
    const double* __restrict__ T_src_grid,
    double* __restrict__ y_vor_spec,
    double* __restrict__ y_div_spec,
    double* __restrict__ ke_spec,
    double* __restrict__ y_T_spec
) const {
    if (ThreadScratch* bound = get_bound_scratch(this, true)) {
        apply_phase3_2d_impl(
            Fu_grid, Fv_grid, KE_grid, T_flux_x_grid, T_flux_y_grid, T_src_grid,
            y_vor_spec, y_div_spec, ke_spec, y_T_spec, *bound
        );
        return;
    }
    TeamScratchLease lease(*this, 1, true);
    apply_phase3_2d_impl(
        Fu_grid, Fv_grid, KE_grid, T_flux_x_grid, T_flux_y_grid, T_src_grid,
        y_vor_spec, y_div_spec, ke_spec, y_T_spec, lease.for_current_thread()
    );
}

void SpectralTransform::apply_phase3_2d_impl(
    const double* __restrict__ Fu_grid,
    const double* __restrict__ Fv_grid,
    const double* __restrict__ KE_grid,
    const double* __restrict__ T_flux_x_grid,
    const double* __restrict__ T_flux_y_grid,
    const double* __restrict__ T_src_grid,
    double* __restrict__ y_vor_spec,
    double* __restrict__ y_div_spec,
    double* __restrict__ ke_spec,
    double* __restrict__ y_T_spec,
    ThreadScratch& sc
) const noexcept {
    const int N = nlon_;
    const int nh = nh_;
    const double inv_n = 1.0 / static_cast<double>(N);

    // Slot A: Fu, Slot B: Fv, Slot C: KE_p, Slot D: T_src + (-d(T_flux_x)/dx), Slot E: T_flux_y
    double* __restrict__ sFu_re = sc.sA_re.data();
    double* __restrict__ sFu_im = sc.sA_im.data();
    double* __restrict__ aFu_re = sc.aA_re.data();
    double* __restrict__ aFu_im = sc.aA_im.data();

    double* __restrict__ sFv_re = sc.sB_re.data();
    double* __restrict__ sFv_im = sc.sB_im.data();
    double* __restrict__ aFv_re = sc.aB_re.data();
    double* __restrict__ aFv_im = sc.aB_im.data();

    double* __restrict__ sKE_re = sc.sC_re.data();
    double* __restrict__ sKE_im = sc.sC_im.data();
    double* __restrict__ aKE_re = sc.aC_re.data();
    double* __restrict__ aKE_im = sc.aC_im.data();

    double* __restrict__ sT_re = sc.sD_re.data();
    double* __restrict__ sT_im = sc.sD_im.data();
    double* __restrict__ aT_re = sc.aD_re.data();
    double* __restrict__ aT_im = sc.aD_im.data();

    double* __restrict__ sTy_re = sc.sE_re.data();
    double* __restrict__ sTy_im = sc.sE_im.data();
    double* __restrict__ aTy_re = sc.aE_re.data();
    double* __restrict__ aTy_im = sc.aE_im.data();

    fft_forward_grid(Fu_grid, w_vec_nh_.data(), inv_n, sc, sFu_re, sFu_im, aFu_re, aFu_im);
    fft_forward_grid(Fv_grid, w_vec_nh_.data(), inv_n, sc, sFv_re, sFv_im, aFv_re, aFv_im);
    fft_forward_grid(KE_grid, w_half_nh_.data(), inv_n, sc, sKE_re, sKE_im, aKE_re, aKE_im);
    fft_forward_grid(T_src_grid, w_half_nh_.data(), inv_n, sc, sT_re, sT_im, aT_re, aT_im);
    // T_flux_x: fuse -d(T_flux_x)/dx = (+m * im, -m * re) directly into sT / aT
    fft_forward_grid_add_neg_d_dx(T_flux_x_grid, w_vec_nh_.data(), inv_n, sc, sT_re, sT_im, aT_re, aT_im);
    fft_forward_grid(T_flux_y_grid, w_vec_nh_.data(), inv_n, sc, sTy_re, sTy_im, aTy_re, aTy_im);

    // Batched Legendre analysis: loads P_even_, P_odd_, H_even_, H_odd_ once per (m, mode)
    // and produces y_vor, y_div, ke_spec, and fused y_T = g2s(T_src) - div(T_flux_x, T_flux_y).
    for (int m = 0; m <= T_; ++m) {
        const int eo = even_offset_[static_cast<std::size_t>(m)];
        const int oo = odd_offset_[static_cast<std::size_t>(m)];
        const int ne = even_count_[static_cast<std::size_t>(m)];
        const int no = odd_count_[static_cast<std::size_t>(m)];
        const std::size_t moff = static_cast<std::size_t>(m) * nh;

        const double* __restrict__ sFur = sFu_re + moff;
        const double* __restrict__ aFur = aFu_re + moff;
        const double* __restrict__ sFvr = sFv_re + moff;
        const double* __restrict__ aFvr = aFv_re + moff;
        const double* __restrict__ sKEr = sKE_re + moff;
        const double* __restrict__ aKEr = aKE_re + moff;
        const double* __restrict__ sTr  = sT_re  + moff;
        const double* __restrict__ aTr  = aT_re  + moff;
        const double* __restrict__ sTyr = sTy_re + moff;
        const double* __restrict__ aTyr = aTy_re + moff;

        if (m == 0) {
            for (int ie = 0; ie < ne; ++ie) {
                const int n = 2 * ie;
                const double* __restrict__ P = P_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                const double* __restrict__ H = H_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                double vor_v = 0.0, div_v = 0.0, ke_v = 0.0, t_v = 0.0;
                for (int jh = 0; jh < nh; ++jh) {
                    const double p = P[jh];
                    const double h = H[jh];
                    vor_v += h * aFur[jh];
                    div_v -= h * aFvr[jh];
                    ke_v  += p * sKEr[jh];
                    t_v   += p * sTr[jh] + h * aTyr[jh];
                }
                y_vor_spec[n] = vor_v;
                y_div_spec[n] = div_v;
                ke_spec[n]    = ke_v;
                y_T_spec[n]   = t_v;
            }
            for (int io = 0; io < no; ++io) {
                const int n = 2 * io + 1;
                const double* __restrict__ P = P_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                const double* __restrict__ H = H_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                double vor_v = 0.0, div_v = 0.0, ke_v = 0.0, t_v = 0.0;
                for (int jh = 0; jh < nh; ++jh) {
                    const double p = P[jh];
                    const double h = H[jh];
                    vor_v += h * sFur[jh];
                    div_v -= h * sFvr[jh];
                    ke_v  += p * aKEr[jh];
                    t_v   += p * aTr[jh] + h * sTyr[jh];
                }
                y_vor_spec[n] = vor_v;
                y_div_spec[n] = div_v;
                ke_spec[n]    = ke_v;
                y_T_spec[n]   = t_v;
            }
        } else {
            const double* __restrict__ sFui = sFu_im + moff;
            const double* __restrict__ aFui = aFu_im + moff;
            const double* __restrict__ sFvi = sFv_im + moff;
            const double* __restrict__ aFvi = aFv_im + moff;
            const double* __restrict__ sKEi = sKE_im + moff;
            const double* __restrict__ aKEi = aKE_im + moff;
            const double* __restrict__ sTi  = sT_im  + moff;
            const double* __restrict__ aTi  = aT_im  + moff;
            const double* __restrict__ sTyi = sTy_im + moff;
            const double* __restrict__ aTyi = aTy_im + moff;

            const int rbase = grid_.m_real_offset[static_cast<std::size_t>(m)];
            const double md = static_cast<double>(m);

            for (int ie = 0; ie < ne; ++ie) {
                const double* __restrict__ P = P_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                const double* __restrict__ H = H_even_.data() + static_cast<std::size_t>(eo + ie) * nh;
                double vor_r = 0.0, vor_i = 0.0;
                double div_r = 0.0, div_i = 0.0;
                double ke_r  = 0.0, ke_i  = 0.0;
                double t_r   = 0.0, t_i   = 0.0;
                for (int jh = 0; jh < nh; ++jh) {
                    const double p = P[jh];
                    const double h = H[jh];
                    const double mp = md * p;
                    vor_r += aFur[jh] * h - sFvi[jh] * mp;
                    vor_i += aFui[jh] * h + sFvr[jh] * mp;
                    div_r -= aFvr[jh] * h + sFui[jh] * mp;
                    div_i += sFur[jh] * mp - aFvi[jh] * h;
                    ke_r  += sKEr[jh] * p;
                    ke_i  += sKEi[jh] * p;
                    t_r   += sTr[jh]  * p + aTyr[jh] * h;
                    t_i   += sTi[jh]  * p + aTyi[jh] * h;
                }
                const int ridx = rbase + 2 * (2 * ie);
                y_vor_spec[ridx]     = vor_r;
                y_vor_spec[ridx + 1] = vor_i;
                y_div_spec[ridx]     = div_r;
                y_div_spec[ridx + 1] = div_i;
                ke_spec[ridx]        = ke_r;
                ke_spec[ridx + 1]    = ke_i;
                y_T_spec[ridx]       = t_r;
                y_T_spec[ridx + 1]   = t_i;
            }
            for (int io = 0; io < no; ++io) {
                const double* __restrict__ P = P_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                const double* __restrict__ H = H_odd_.data() + static_cast<std::size_t>(oo + io) * nh;
                double vor_r = 0.0, vor_i = 0.0;
                double div_r = 0.0, div_i = 0.0;
                double ke_r  = 0.0, ke_i  = 0.0;
                double t_r   = 0.0, t_i   = 0.0;
                for (int jh = 0; jh < nh; ++jh) {
                    const double p = P[jh];
                    const double h = H[jh];
                    const double mp = md * p;
                    vor_r += sFur[jh] * h - aFvi[jh] * mp;
                    vor_i += sFui[jh] * h + aFvr[jh] * mp;
                    div_r -= sFvr[jh] * h + aFui[jh] * mp;
                    div_i += aFur[jh] * mp - sFvi[jh] * h;
                    ke_r  += aKEr[jh] * p;
                    ke_i  += aKEi[jh] * p;
                    t_r   += aTr[jh]  * p + sTyr[jh] * h;
                    t_i   += aTi[jh]  * p + sTyi[jh] * h;
                }
                const int ridx = rbase + 2 * (2 * io + 1);
                y_vor_spec[ridx]     = vor_r;
                y_vor_spec[ridx + 1] = vor_i;
                y_div_spec[ridx]     = div_r;
                y_div_spec[ridx + 1] = div_i;
                ke_spec[ridx]        = ke_r;
                ke_spec[ridx + 1]    = ke_i;
                y_T_spec[ridx]       = t_r;
                y_T_spec[ridx + 1]   = t_i;
            }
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
    try {
        std::lock_guard<std::mutex> lock(scratch_mutex_);
        bytes += vbytes(free_scratch_) + vbytes(owned_scratch_);
        for (const auto& sc_ptr : owned_scratch_) {
            const ThreadScratch& sc = *sc_ptr;
            bytes += sizeof(ThreadScratch)
                + vbytes(sc.sA_re) + vbytes(sc.sA_im) + vbytes(sc.aA_re) + vbytes(sc.aA_im)
                + vbytes(sc.sB_re) + vbytes(sc.sB_im) + vbytes(sc.aB_re) + vbytes(sc.aB_im)
                + vbytes(sc.sC_re) + vbytes(sc.sC_im) + vbytes(sc.aC_re) + vbytes(sc.aC_im)
                + vbytes(sc.sD_re) + vbytes(sc.sD_im) + vbytes(sc.aD_re) + vbytes(sc.aD_im)
                + vbytes(sc.sE_re) + vbytes(sc.sE_im) + vbytes(sc.aE_re) + vbytes(sc.aE_im)
                + vbytes(sc.tmp_re) + vbytes(sc.tmp_im)
                + vbytes(sc.g_sym) + vbytes(sc.g_asym);
        }
    } catch (...) {
        // Maintain noexcept guarantee
    }
    return bytes;
}

}  // namespace openlbm
