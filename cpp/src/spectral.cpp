#include "openlbm/spectral.hpp"
#include "omp_bounds.hpp"
#include "openlbm/portability.hpp"
#include "spectral_kernels.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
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

} // namespace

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

inline detail::SpectralKernelContext
make_kernel_ctx(const Grid& grid, int T, int nlat, int nh, int nlon,
                const std::vector<double>& stage_tw_re, const std::vector<double>& stage_tw_im,
                const std::vector<int>& even_offset, const std::vector<int>& odd_offset,
                const std::vector<int>& even_count, const std::vector<int>& odd_count,
                const std::vector<double>& P_even, const std::vector<double>& P_odd,
                const std::vector<double>& H_even, const std::vector<double>& H_odd,
                const std::vector<double>& w_half_nh, const std::vector<double>& w_vec_nh,
                const std::vector<double>& inv_a_cos_nh) noexcept {
    return detail::SpectralKernelContext{
        T,
        nlat,
        nh,
        nlon,
        grid.nmodes,
        stage_tw_re.data(),
        stage_tw_im.data(),
        even_offset.data(),
        odd_offset.data(),
        even_count.data(),
        odd_count.data(),
        P_even.data(),
        P_odd.data(),
        H_even.data(),
        H_odd.data(),
        w_half_nh.data(),
        w_vec_nh.data(),
        inv_a_cos_nh.data(),
        grid.m_real_offset.data(),
        grid.inv_lap.data(),
    };
}

#define OPENLBM_SPECTRAL_CTX()                                                                     \
    make_kernel_ctx(grid_, T_, nlat_, nh_, nlon_, stage_tw_re_, stage_tw_im_, even_offset_,        \
                    odd_offset_, even_count_, odd_count_, P_even_, P_odd_, H_even_, H_odd_,        \
                    w_half_nh_, w_vec_nh_, inv_a_cos_nh_)

} // namespace

void SpectralTransform::g2s_2d_impl(const double* OPENLBM_RESTRICT grid_in,
                                    double* OPENLBM_RESTRICT spec_out,
                                    ThreadScratch& sc) const noexcept {
    const auto ctx = OPENLBM_SPECTRAL_CTX();
    const auto sv = detail::make_scratch_view(sc);
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (detail::use_avx2_fma()) {
        kernels::avx2::g2s_2d_impl(ctx, grid_in, spec_out, sv);
        return;
    }
#endif
    kernels::baseline::g2s_2d_impl(ctx, grid_in, spec_out, sv);
}

void SpectralTransform::s2g_2d_impl(const double* OPENLBM_RESTRICT spec_in,
                                    double* OPENLBM_RESTRICT grid_out,
                                    ThreadScratch& sc) const noexcept {
    const auto ctx = OPENLBM_SPECTRAL_CTX();
    const auto sv = detail::make_scratch_view(sc);
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (detail::use_avx2_fma()) {
        kernels::avx2::s2g_2d_impl(ctx, spec_in, grid_out, sv);
        return;
    }
#endif
    kernels::baseline::s2g_2d_impl(ctx, spec_in, grid_out, sv);
}

void SpectralTransform::g2s_batch_impl(const double* grid_in, double* spec_out, int nlev,
                                       std::size_t grid_stride, ThreadScratch& sc) const noexcept {
    const auto ctx = OPENLBM_SPECTRAL_CTX();
    const auto sv = detail::make_scratch_view(sc);
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (detail::use_avx2_fma()) {
        kernels::avx2::g2s_batch_impl(ctx, grid_in, spec_out, nlev, grid_stride, sv);
        return;
    }
#endif
    kernels::baseline::g2s_batch_impl(ctx, grid_in, spec_out, nlev, grid_stride, sv);
}

void SpectralTransform::g2s_batch_multi_impl(const double* const* grid_in, double* const* spec_out,
                                             int nfields, int nlev, std::size_t grid_stride,
                                             ThreadScratch& sc) const noexcept {
    const auto ctx = OPENLBM_SPECTRAL_CTX();
    const auto sv = detail::make_scratch_view(sc);
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (detail::use_avx2_fma()) {
        kernels::avx2::g2s_batch_multi_impl(ctx, grid_in, spec_out, nfields, nlev, grid_stride, sv);
        return;
    }
#endif
    kernels::baseline::g2s_batch_multi_impl(ctx, grid_in, spec_out, nfields, nlev, grid_stride, sv);
}

void SpectralTransform::s2g_batch_impl(const double* spec_in, double* grid_out, int nlev,
                                       std::size_t grid_stride, ThreadScratch& sc) const noexcept {
    const auto ctx = OPENLBM_SPECTRAL_CTX();
    const auto sv = detail::make_scratch_view(sc);
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (detail::use_avx2_fma()) {
        kernels::avx2::s2g_batch_impl(ctx, spec_in, grid_out, nlev, grid_stride, sv);
        return;
    }
#endif
    kernels::baseline::s2g_batch_impl(ctx, spec_in, grid_out, nlev, grid_stride, sv);
}

void SpectralTransform::s2g_batch_multi_impl(const double* const* spec_in, double* const* grid_out,
                                             int nfields, int nlev, std::size_t grid_stride,
                                             ThreadScratch& sc) const noexcept {
    const auto ctx = OPENLBM_SPECTRAL_CTX();
    const auto sv = detail::make_scratch_view(sc);
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (detail::use_avx2_fma()) {
        kernels::avx2::s2g_batch_multi_impl(ctx, spec_in, grid_out, nfields, nlev, grid_stride, sv);
        return;
    }
#endif
    kernels::baseline::s2g_batch_multi_impl(ctx, spec_in, grid_out, nfields, nlev, grid_stride, sv);
}

void SpectralTransform::grad_2d_impl(const double* OPENLBM_RESTRICT f_spec,
                                     double* OPENLBM_RESTRICT df_dx, double* OPENLBM_RESTRICT df_dy,
                                     ThreadScratch& sc) const noexcept {
    const auto ctx = OPENLBM_SPECTRAL_CTX();
    const auto sv = detail::make_scratch_view(sc);
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (detail::use_avx2_fma()) {
        kernels::avx2::grad_2d_impl(ctx, f_spec, df_dx, df_dy, sv);
        return;
    }
#endif
    kernels::baseline::grad_2d_impl(ctx, f_spec, df_dx, df_dy, sv);
}

void SpectralTransform::vordiv_to_uv_2d_impl(const double* OPENLBM_RESTRICT vor_spec,
                                             const double* OPENLBM_RESTRICT div_spec,
                                             double* OPENLBM_RESTRICT u_grid,
                                             double* OPENLBM_RESTRICT v_grid,
                                             ThreadScratch& sc) const noexcept {
    const auto ctx = OPENLBM_SPECTRAL_CTX();
    const auto sv = detail::make_scratch_view(sc);
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (detail::use_avx2_fma()) {
        kernels::avx2::vordiv_to_uv_2d_impl(ctx, vor_spec, div_spec, u_grid, v_grid, sv);
        return;
    }
#endif
    kernels::baseline::vordiv_to_uv_2d_impl(ctx, vor_spec, div_spec, u_grid, v_grid, sv);
}

void SpectralTransform::vordiv_to_uv_batch_impl(const double* vor_spec, const double* div_spec,
                                                double* u_grid, double* v_grid, int nlev,
                                                std::size_t grid_stride,
                                                ThreadScratch& sc) const noexcept {
    const auto ctx = OPENLBM_SPECTRAL_CTX();
    const auto sv = detail::make_scratch_view(sc);
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (detail::use_avx2_fma()) {
        kernels::avx2::vordiv_to_uv_batch_impl(ctx, vor_spec, div_spec, u_grid, v_grid, nlev,
                                               grid_stride, sv);
        return;
    }
#endif
    kernels::baseline::vordiv_to_uv_batch_impl(ctx, vor_spec, div_spec, u_grid, v_grid, nlev,
                                               grid_stride, sv);
}

void SpectralTransform::curl_div_2d_impl(const double* OPENLBM_RESTRICT A_grid,
                                         const double* OPENLBM_RESTRICT B_grid,
                                         double* OPENLBM_RESTRICT curl_spec,
                                         double* OPENLBM_RESTRICT div_spec,
                                         ThreadScratch& sc) const noexcept {
    const auto ctx = OPENLBM_SPECTRAL_CTX();
    const auto sv = detail::make_scratch_view(sc);
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (detail::use_avx2_fma()) {
        kernels::avx2::curl_div_2d_impl(ctx, A_grid, B_grid, curl_spec, div_spec, sv);
        return;
    }
#endif
    kernels::baseline::curl_div_2d_impl(ctx, A_grid, B_grid, curl_spec, div_spec, sv);
}

void SpectralTransform::curl_div_batch_impl(const double* A_grid, const double* B_grid,
                                            double* curl_spec, double* div_spec, int nlev,
                                            std::size_t grid_stride,
                                            ThreadScratch& sc) const noexcept {
    const auto ctx = OPENLBM_SPECTRAL_CTX();
    const auto sv = detail::make_scratch_view(sc);
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (detail::use_avx2_fma()) {
        kernels::avx2::curl_div_batch_impl(ctx, A_grid, B_grid, curl_spec, div_spec, nlev,
                                           grid_stride, sv);
        return;
    }
#endif
    kernels::baseline::curl_div_batch_impl(ctx, A_grid, B_grid, curl_spec, div_spec, nlev,
                                           grid_stride, sv);
}

void SpectralTransform::zonal_projection_matrix_impl(int m, const double* g_lat, double* M_out,
                                                     ThreadScratch& sc) const noexcept {
    const auto ctx = OPENLBM_SPECTRAL_CTX();
    const auto sv = detail::make_scratch_view(sc);
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (detail::use_avx2_fma()) {
        kernels::avx2::zonal_projection_matrix_impl(ctx, m, g_lat, M_out, sv);
        return;
    }
#endif
    kernels::baseline::zonal_projection_matrix_impl(ctx, m, g_lat, M_out, sv);
}

#undef OPENLBM_SPECTRAL_CTX

void SpectralTransform::g2s_2d(const double* OPENLBM_RESTRICT grid_in,
                               double* OPENLBM_RESTRICT spec_out) const {
    if (ThreadScratch* bound = get_bound_scratch(this)) {
        g2s_2d_impl(grid_in, spec_out, *bound);
        return;
    }
    TeamScratchLease lease(*this, 1);
    g2s_2d_impl(grid_in, spec_out, lease.for_current_thread());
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
