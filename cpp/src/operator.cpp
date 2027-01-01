#include "baseline_isa_guard.hpp"

#include "krylov_workspace.hpp"
#include "omp_bounds.hpp"
#include "openlbm/operator.hpp"
#include "openlbm/portability.hpp"

#include "damping_floor.hpp"
#include "flush_denormals.hpp"
#include "latitude_batch.hpp"
#include "operator_kernels.hpp"
#include "ordered_kernels.hpp"
#include "pivoted_lu.hpp"
#include "spectral_kernels.hpp"
#include "zonal_preconditioner.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(OPENLBM_WHEEL_C_ABI_ONLY)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace openlbm {

namespace {

using detail::safe_imex_denom;
using detail::safe_neg_diag;

// Best-effort relative base offset (3 cache lines = 24 doubles apart, coprime to 64 sets)
// to reduce same-level conflicts when large allocations share a common page offset (e.g. mmap).
// Does not guarantee cache-set separation across independently heap-allocated buffers;
// inter-level 4 KiB aliasing within each 3D array is broken by level_stride.
inline std::size_t buffer_stagger_doubles(std::size_t idx) noexcept {
    return ((idx * 3u) % 64u) * 8u;
}

inline std::size_t compute_level_stride(std::size_t n2d) noexcept {
    return ((n2d * sizeof(double)) % 4096 == 0) ? (n2d + 8) : n2d;
}

// A full page per field amortizes level-strided loads on large grids. Keep
// smaller columns together when the working set fits in cache or the grid
// offers too few tiles for a team. The layout must not depend on team size.
inline std::size_t apply_tile_size(std::size_t n2d, std::size_t levels) noexcept {
    return (n2d >= 4096 && n2d * levels >= 65536) ? detail::kMaxApplyTile : detail::kSmallApplyTile;
}

int resolve_schur_cutoff(int T, int default_cutoff) noexcept {
    int cutoff = default_cutoff;
    const char* env_val = nullptr;
#if defined(OPENLBM_WHEEL_C_ABI_ONLY)
    // The wheel has its own static CRT environment snapshot. Python's os.environ
    // updates the process environment, not this private CRT's getenv_s table.
    // Read the live Win32 process block in one bounded call. Missing/empty,
    // truncated/failed, and non-ASCII values all retain the default cutoff.
    // The original strtol parsing and clamping below remain unchanged.
    constexpr DWORD env_capacity = 64;
    wchar_t wide_buf[env_capacity] = {};
    char env_buf[env_capacity] = {};
    const DWORD env_len = GetEnvironmentVariableW(L"OPENLBM_SCHUR_CUTOFF", wide_buf, env_capacity);
    if (env_len > 0 && env_len < env_capacity) {
        bool ascii = true;
        for (DWORD i = 0; i < env_len; ++i) {
            const auto c = static_cast<unsigned int>(wide_buf[i]);
            if (c > 0x7fU) {
                ascii = false;
                break;
            }
            env_buf[i] = static_cast<char>(c);
        }
        if (ascii) env_val = env_buf;
    }
#elif defined(_MSC_VER)
    char env_buf[64] = {};
    std::size_t env_len = 0;
    if (getenv_s(&env_len, env_buf, sizeof(env_buf), "OPENLBM_SCHUR_CUTOFF") == 0 && env_len > 1) {
        env_val = env_buf;
    }
#else
    env_val = std::getenv("OPENLBM_SCHUR_CUTOFF");
#endif
    if (env_val != nullptr && env_val[0] != '\0') {
        errno = 0;
        char* end = nullptr;
        const long parsed = std::strtol(env_val, &end, 10);
        if (end != env_val && *end == '\0' && parsed >= 0) {
            if (errno == ERANGE || parsed > static_cast<long>(T)) {
                cutoff = T;
            } else {
                cutoff = static_cast<int>(parsed);
            }
        }
    }
    return std::clamp(cutoff, 0, T);
}

// Minimum magnitude of eliminated pivots 1 + alpha*(newtonian_T[k] + hd) and
// 1 + alpha*pi_damping for using the K x K Schur complement. For alpha >= 0 all
// eliminated pivots are >= 1.0, so this threshold only triggers for negative alpha
// near or at a damping pole, switching that wavenumber to pivoted (2K+1)x(2K+1) LU.
constexpr double kImexSchurPivotTol = 0.1;
inline int omp_num_slots(int requested_threads = 0) noexcept {
    return detail::omp_capped_team_size(requested_threads);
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

// Spectral tile length (real coefficients) for level-summation kernels.
constexpr std::size_t kSpecTile = 128;

} // namespace

LinearOperator::LinearOperator(const Grid& grid, const SpectralTransform& spec, const Config& cfg)
    : grid_(grid), spec_(spec), cfg_(cfg), blk_dim_(grid.nlev + 1), schur_cutoff_(grid.T) {
    const auto validate_nonneg_finite = [](double val, const char* name) {
        if (!std::isfinite(val) || val < 0.0) {
            throw std::invalid_argument(std::string(name) + " must be finite and >= 0");
        }
    };
    if (!std::isfinite(cfg_.hdiff_efold_sec)) {
        throw std::invalid_argument("hdiff_efold_sec must be finite");
    }
    if (cfg_.hdiff_momentum_mode != 0 && cfg_.hdiff_momentum_mode != 1 &&
        cfg_.hdiff_momentum_mode != 2) {
        throw std::invalid_argument(
            "hdiff_momentum_mode must be 0 (SHIFTED), 1 (LEGACY), or 2 (HISTORICAL_SHIFTED)");
    }
    validate_nonneg_finite(cfg_.pi_damping, "pi_damping");
    for (double v : cfg_.rayleigh_vor)
        validate_nonneg_finite(v, "rayleigh_vor");
    for (double v : cfg_.rayleigh_div)
        validate_nonneg_finite(v, "rayleigh_div");
    for (double v : cfg_.newtonian_T)
        validate_nonneg_finite(v, "newtonian_T");

    const int T = grid_.T;
    pi0_damping_ = (cfg_.pi_damping > 1e-12) ? cfg_.pi_damping : 1e-6;

    hdiff_rate_.assign(static_cast<std::size_t>(T + 1), 0.0);
    hdiff_rate_mom_.assign(static_cast<std::size_t>(T + 1), 0.0);
    if (cfg_.hdiff_efold_sec > 0.0 && cfg_.hdiff_order >= 1 && T >= 1) {
        const double ref_n2 = static_cast<double>(T) * static_cast<double>(T + 1);
        const double rate_T = 1.0 / cfg_.hdiff_efold_sec;
        if (cfg_.hdiff_momentum_mode == 2 && !std::isfinite(rate_T)) {
            throw std::invalid_argument("hdiff_efold_sec has an unrepresentable inverse rate");
        }
        for (int n = 1; n <= T; ++n) {
            const double ratio = (static_cast<double>(n) * static_cast<double>(n + 1)) / ref_n2;
            const double power = std::pow(ratio, cfg_.hdiff_order);
            // The historical mode uses the same scalar rate as its shifted
            // momentum normalization. Recover representable products when
            // the intermediate normalized power is subnormal or underflows.
            // Older modes retain their exact existing computation.
            hdiff_rate_[n] = cfg_.hdiff_momentum_mode == 2 && rate_T > 1.0 &&
                                     power < std::numeric_limits<double>::min()
                                 ? std::exp(std::log(rate_T) + cfg_.hdiff_order * std::log(ratio))
                                 : rate_T * power;
        }
        if (cfg_.hdiff_momentum_mode == 1) {
            // Legacy v0.1 unshifted power law for vorticity and divergence
            hdiff_rate_mom_ = hdiff_rate_;
        } else if (cfg_.hdiff_momentum_mode == 2) {
            // Historical shifted numerator, scalar (unshifted) normalization.
            // Factor the normalized power instead of exponentiating n(n+1)
            // or dividing two potentially overflowing integer powers.
            for (int n = 2; n <= T; ++n) {
                const double n2 = static_cast<double>(n) * static_cast<double>(n + 1);
                hdiff_rate_mom_[n] = hdiff_rate_[n] * (1.0 - std::pow(2.0 / n2, cfg_.hdiff_order));
            }
        } else if (T >= 2) {
            const double ratio_1 = 2.0 / ref_n2;
            const double pow_1 = std::pow(ratio_1, cfg_.hdiff_order);
            const double inv_denom = 1.0 / (1.0 - pow_1);
            for (int n = 2; n <= T; ++n) {
                const double ratio = (static_cast<double>(n) * static_cast<double>(n + 1)) / ref_n2;
                hdiff_rate_mom_[n] =
                    rate_T * (std::pow(ratio, cfg_.hdiff_order) - pow_1) * inv_denom;
            }
        }
    }

    // Precompute exact spectral Coriolis coupling coefficients for each complex mode (m, n)
    const int nc = grid_.ncomplex;
    cor_minus_.assign(static_cast<std::size_t>(nc), 0.0);
    cor_plus_.assign(static_cast<std::size_t>(nc), 0.0);
    cor_beta_.assign(static_cast<std::size_t>(nc), 0.0);
    const double two_omega = 2.0 * grid_.omega;

    for (int m = 0; m <= T; ++m) {
        const int n_min_valid = std::max(1, m);
        for (int n = m; n <= T; ++n) {
            const int cidx = grid_.complex_idx(m, n);
            if (n >= 1) {
                const double nd = static_cast<double>(n);
                cor_beta_[cidx] = two_omega * static_cast<double>(m) / grid_.n_np1[n];
                if (n - 1 >= n_min_valid) {
                    cor_minus_[cidx] = two_omega * ((nd + 1.0) / nd) * grid_.eps(m, n);
                }
                if (n + 1 <= T) {
                    cor_plus_[cidx] = two_omega * (nd / (nd + 1.0)) * grid_.eps(m, n + 1);
                }
            }
        }
    }
}

void LinearOperator::ApplyScratch::allocate(std::size_t n2d, std::size_t K, std::size_t stride,
                                            std::size_t k_nm) {
    const std::size_t n3d = K * stride;
    u_p.allocate(n3d, buffer_stagger_doubles(0));
    v_p.allocate(n3d, buffer_stagger_doubles(1));
    vor_p.allocate(n3d, buffer_stagger_doubles(2));
    div_p.allocate(n3d, buffer_stagger_doubles(3));
    T_p.allocate(n3d, buffer_stagger_doubles(4));
    dpi_p_dx.assign(n2d, 0.0);
    dpi_p_dy.assign(n2d, 0.0);
    T_flux_y.allocate(n3d, buffer_stagger_doubles(5));
    dpi_dt_grid.assign(n2d, 0.0);
    ke_spec.assign(k_nm, 0.0);
    t_div_spec.assign(k_nm, 0.0);
}

std::size_t LinearOperator::ApplyScratch::memory_bytes() const noexcept {
    auto vbytes = [](const std::vector<double>& v) noexcept {
        return v.capacity() * sizeof(double);
    };
    return sizeof(*this) + u_p.capacity_bytes() + v_p.capacity_bytes() + vor_p.capacity_bytes() +
           div_p.capacity_bytes() + T_p.capacity_bytes() + vbytes(dpi_p_dx) + vbytes(dpi_p_dy) +
           T_flux_y.capacity_bytes() + vbytes(dpi_dt_grid) + vbytes(ke_spec) + vbytes(t_div_spec);
}

void LinearOperator::pack_basic_state_into_existing(const BasicState& bs,
                                                    PaddedBasicStateCache& dst) const noexcept {
    const std::size_t K = static_cast<std::size_t>(grid_.nlev);
    const std::size_t n2d = dst.n2d;
    const std::size_t TILE = apply_tile_size(n2d, K);
    const std::size_t ntiles = dst.ntiles;
    const std::size_t level_tile_stride = kBsPackedFields * TILE;
    const std::size_t tile_stride = K * level_tile_stride;
    double* packed = dst.packed.data();

    const bool interleaved = detail::interleave_grid(grid_);
    double* dpx = packed + ntiles * tile_stride;
    for (std::size_t tile = 0; tile < ntiles; ++tile) {
        const std::size_t i0 = tile * TILE;
        const std::size_t len = std::min(TILE, n2d - i0);
        std::size_t idx[detail::kMaxApplyTile];
        for (std::size_t t = 0; t < len; ++t) {
            idx[t] = interleaved ? detail::grid_index(grid_, i0 + t) : i0 + t;
            if (interleaved) {
                dpx[i0 + t] = bs.dpi_dx[idx[t]];
                dpx[n2d + i0 + t] = bs.dpi_dy[idx[t]];
            }
        }
        double* tile_base = packed + tile * tile_stride;
        for (std::size_t p = 0; p < K; ++p) {
            const auto k = static_cast<std::size_t>(grid_.top_to_bot[p]);
            double* lvl = tile_base + p * level_tile_stride;
            if (len < TILE) std::fill_n(lvl, level_tile_stride, 0.0);
            for (std::size_t t = 0; t < len; ++t) {
                const auto src = k * n2d + idx[t];
                lvl[t] = bs.u[src];
                lvl[1 * TILE + t] = bs.v[src];
                lvl[2 * TILE + t] = bs.abs_vor[src];
                lvl[3 * TILE + t] = bs.div[src];
                lvl[4 * TILE + t] = bs.T[src];
                lvl[5 * TILE + t] = bs.omega_over_p[src];
                double sd = 0.0;
                if (p + 1 < K) {
                    sd = bs.sigdot_half_tb[(p + 1) * n2d + idx[t]];
                    if (!bs.sigdot_over_sigma) sd /= grid_.sigma_half_tb[p + 1];
                }
                lvl[6 * TILE + t] = sd;
            }
        }
    }
}

void LinearOperator::pack_basic_state_into(const BasicState& bs, PaddedBasicStateCache& out) const {
    const std::size_t K = static_cast<std::size_t>(grid_.nlev);
    const std::size_t n2d =
        static_cast<std::size_t>(grid_.nlat) * static_cast<std::size_t>(grid_.nlon);
    const std::size_t TILE = apply_tile_size(n2d, K);
    const std::size_t ntiles = (n2d + TILE - 1) / TILE;
    const std::size_t stride = compute_level_stride(n2d);
    const std::size_t total_elems =
        ntiles * K * kBsPackedFields * TILE + (detail::interleave_grid(grid_) ? 2 * n2d : 0);

    PaddedBasicStateCache next;
    next.ntiles = ntiles;
    next.n2d = n2d;
    next.level_stride = stride;
    next.packed.allocate(total_elems, 0);

    pack_basic_state_into_existing(bs, next);
    out = std::move(next);
}

bool LinearOperator::unpack_basic_state_3d(double* u, double* v, double* T) const noexcept {
    if (!bs_ || bs_->is_rest || bs_cache_.ntiles == 0 || bs_cache_.packed.storage.empty()) {
        return false;
    }
    const std::size_t K = static_cast<std::size_t>(grid_.nlev);
    const std::size_t n2d = bs_cache_.n2d;
    const std::size_t TILE = apply_tile_size(n2d, K);
    const std::size_t ntiles = bs_cache_.ntiles;
    const std::size_t level_tile_stride = kBsPackedFields * TILE;
    const std::size_t tile_stride = K * level_tile_stride;
    const double* packed = bs_cache_.packed.data();

    for (std::size_t tile = 0; tile < ntiles; ++tile) {
        const std::size_t i0 = tile * TILE;
        const std::size_t len = std::min(TILE, n2d - i0);

        const double* tile_base = packed + tile * tile_stride;
        for (std::size_t p = 0; p < K; ++p) {
            const std::size_t k = static_cast<std::size_t>(grid_.top_to_bot[p]);
            const double* lvl = tile_base + p * level_tile_stride;
            for (std::size_t t = 0; t < len; ++t) {
                const auto col =
                    detail::interleave_grid(grid_) ? detail::grid_index(grid_, i0 + t) : i0 + t;
                const auto dst = k * n2d + col;
                if (u) u[dst] = lvl[t];
                if (v) v[dst] = lvl[TILE + t];
                if (T) T[dst] = lvl[4 * TILE + t];
            }
        }
    }
    return true;
}

LinearOperator::ScratchLease LinearOperator::lease_apply_scratch() const {
    const std::size_t K = static_cast<std::size_t>(grid_.nlev);

    std::unique_ptr<ApplyScratch> scratch;
    std::size_t old_bytes = 0;
    {
        std::lock_guard<std::mutex> lock(scratch_pool_mutex_);
        if (!scratch_pool_.empty()) {
            scratch = std::move(scratch_pool_.back());
            scratch_pool_.pop_back();
            old_bytes = scratch->memory_bytes();
            leased_scratch_bytes_ += old_bytes;
        }
    }

    if (scratch) {
        return ScratchLease(*this, std::move(scratch), old_bytes);
    }

    const std::size_t n2d =
        static_cast<std::size_t>(grid_.nlat) * static_cast<std::size_t>(grid_.nlon);
    const std::size_t k_nm = K * static_cast<std::size_t>(grid_.nmodes);
    scratch = std::make_unique<ApplyScratch>();
    scratch->allocate(n2d, K, bs_cache_.level_stride, k_nm);
    const std::size_t bytes = scratch->memory_bytes();
    {
        std::lock_guard<std::mutex> lock(scratch_pool_mutex_);
        leased_scratch_bytes_ += bytes;
    }
    return ScratchLease(*this, std::move(scratch), bytes);
}

void LinearOperator::release_apply_scratch(std::unique_ptr<ApplyScratch> scratch,
                                           std::size_t bytes) const noexcept {
    try {
        std::lock_guard<std::mutex> lock(scratch_pool_mutex_);
        leased_scratch_bytes_ =
            (leased_scratch_bytes_ >= bytes) ? (leased_scratch_bytes_ - bytes) : 0;
        if (scratch_pool_.size() < scratch_pool_.capacity()) {
            scratch_pool_.push_back(std::move(scratch));
        }
    } catch (...) {
        // noexcept destructor safety: scratch is destroyed on scope exit if locking fails
    }
}

void LinearOperator::set_basic_state(const BasicState& bs) {
    set_basic_state_impl(bs, true);
}

void LinearOperator::set_basic_state_for_transient(const BasicState& bs) {
    set_basic_state_impl(bs, false);
}

void LinearOperator::set_basic_state_impl(const BasicState& bs, bool steady_capable) {
    const std::size_t K = static_cast<std::size_t>(grid_.nlev);
    if (bs.T0.size() != K) {
        throw std::invalid_argument(
            "LinearOperator::set_basic_state: BasicState::T0 size does not match grid.nlev");
    }
    if (bs.omega_bar.size() != K) {
        throw std::invalid_argument(
            "LinearOperator::set_basic_state: BasicState::omega_bar size does not match grid.nlev");
    }
    if (!bs.is_rest) {
        const std::size_t n2d =
            static_cast<std::size_t>(grid_.nlat) * static_cast<std::size_t>(grid_.nlon);
        const std::size_t n3d = K * n2d;
        const std::size_t n3d_half = (K + 1) * n2d;
        if (bs.u.size() != n3d || bs.v.size() != n3d || bs.abs_vor.size() != n3d ||
            bs.div.size() != n3d || bs.T.size() != n3d || bs.omega_over_p.size() != n3d ||
            bs.sigdot_half_tb.size() != n3d_half || bs.dpi_dx.size() != n2d ||
            bs.dpi_dy.size() != n2d) {
            throw std::invalid_argument(
                "LinearOperator::set_basic_state: non-resting BasicState has unallocated or "
                "mismatched 2D/3D grid buffers (call allocate_3d() or allocate() before binding)");
        }
    }

    // Build all state-dependent tables and caches into local variables before touching *this,
    // preserving the strong exception guarantee on allocation or mutex lock failure.
    std::vector<double> next_C_gw;
    build_gw_matrices_for(bs, next_C_gw);
    // Reserve the scratch slots that later transforms use, so that memory_bytes() stays
    // constant after set-up across rest <-> 3D transitions.
    spec_.ensure_scratch_capacity(
        SpectralTransform::active_team_size(grid_.T + 1, cfg_.num_threads));

    PaddedBasicStateCache next_bs_cache;
    std::vector<std::unique_ptr<ApplyScratch>> next_scratch_pool;
    bool reuse_bs_cache = false;
    bool replace_scratch_pool = true;
    const std::size_t n2d =
        static_cast<std::size_t>(grid_.nlat) * static_cast<std::size_t>(grid_.nlon);
    if (!bs.is_rest) {
        const std::size_t expected_stride = compute_level_stride(n2d);
        const std::size_t TILE = apply_tile_size(n2d, K);
        const std::size_t expected_ntiles = (n2d + TILE - 1) / TILE;
        if (bs_ != nullptr && !bs_->is_rest && bs_cache_.level_stride == expected_stride &&
            bs_cache_.ntiles == expected_ntiles && bs_cache_.n2d == n2d &&
            !bs_cache_.packed.storage.empty()) {
            // Same-grid 3D-to-3D rebind: overwrite bs_cache_ in place during the noexcept commit
            // phase and reuse the existing pooled ApplyScratch without allocating duplicates.
            reuse_bs_cache = true;
            replace_scratch_pool = false;
        } else {
            pack_basic_state_into(bs, next_bs_cache);
            if (bs_ != nullptr && !bs_->is_rest &&
                bs_cache_.level_stride == next_bs_cache.level_stride) {
                replace_scratch_pool = false;
            } else {
                const std::size_t k_nm = K * static_cast<std::size_t>(grid_.nmodes);
                auto initial_scratch = std::make_unique<ApplyScratch>();
                initial_scratch->allocate(n2d, K, next_bs_cache.level_stride, k_nm);
                next_scratch_pool.reserve(kMaxPooledScratches);
                next_scratch_pool.push_back(std::move(initial_scratch));
            }
        }
    }

    // Defer preconditioner tables (resting BTD and non-resting zonal + m=0 BTD) until the
    // first apply_preconditioner() call, snapshotting OPENLBM_SCHUR_CUTOFF at binding time.
    const int next_schur_cutoff =
        steady_capable ? resolve_schur_cutoff(grid_.T, grid_.T) : kTransientOnlySchurCutoff;
    std::shared_ptr<const detail::ZonalPreconditioner> next_zonal_precond;
    std::shared_ptr<const BtdTable> next_btd_table;
    std::vector<std::unique_ptr<PrecondWorkspace>> next_precond_ws_pool;

    std::shared_ptr<const ImexLuCache> old_imex_lu_cache;
    std::vector<ImexWorkspace> old_imex_ws_pool;
    std::shared_ptr<detail::KrylovWorkspacePool> old_krylov_pool;
    {
        // Acquire all pool/cache mutexes before mutating any member so a lock failure
        // (std::system_error) leaves *this completely intact with no partial commit.
        std::scoped_lock lock(scratch_pool_mutex_, precond_ws_pool_mutex_, imex_lu_mutex_,
                              imex_ws_mutex_, btd_mutex_);
        bs_ = &bs;
        schur_cutoff_ = next_schur_cutoff;
        C_gw_.swap(next_C_gw);
        btd_table_.swap(next_btd_table);
        zonal_precond_.swap(next_zonal_precond);
        if (reuse_bs_cache) {
            pack_basic_state_into_existing(bs, bs_cache_);
        } else {
            std::swap(bs_cache_, next_bs_cache);
        }
        if (replace_scratch_pool) {
            scratch_pool_.swap(next_scratch_pool);
        } else if (scratch_pool_.size() > 1) {
            scratch_pool_.resize(1);
        }
        krylov_pool_.swap(old_krylov_pool);
        precond_ws_pool_.swap(next_precond_ws_pool);
        imex_lu_cache_.swap(old_imex_lu_cache);
        imex_ws_pool_.swap(old_imex_ws_pool);
    }
}

void LinearOperator::set_precond_max_bytes(std::size_t max_bytes) {
    const std::size_t resolved = (max_bytes == 0) ? Config::kDefaultPrecondMaxBytes : max_bytes;
    int old_cutoff = -1;
    std::shared_ptr<const detail::ZonalPreconditioner> current_zonal;
    {
        std::lock_guard<std::mutex> lock(btd_mutex_);
        if (resolved == cfg_.precond_max_bytes) {
            return;
        }
        if (!bs_ || bs_->is_rest || !has_steady_preconditioner() || !btd_table_) {
            // Commit a cold budget under the same lock that guards the first lazy
            // build. Otherwise a reader can publish old-budget tables between the
            // cold-state check and the configuration write, losing this update.
            cfg_.precond_max_bytes = resolved;
            return;
        }
        current_zonal = zonal_precond_;
        old_cutoff = current_zonal ? current_zonal->schur_cutoff() : -1;
    }

    const int T = grid_.T;
    const int new_cutoff =
        (T >= 1) ? detail::ZonalPreconditioner::cutoff_for_budget(grid_, schur_cutoff_, resolved)
                 : -1;
    if (new_cutoff == old_cutoff) {
        std::lock_guard<std::mutex> lock(btd_mutex_);
        cfg_.precond_max_bytes = resolved;
        return;
    }

    const detail::ZonalPreconditioner::BasicStateView bs_view{
        bs_cache_.packed.data(), bs_cache_.ntiles, bs_cache_.n2d,
        apply_tile_size(bs_cache_.n2d, grid_.nlev), bs_->T0};

    // When both old and new cutoffs use the zonal preconditioner, share the immutable
    // cutoff-independent level tables (vor_inv, temp_inv, vor_to_temp) and keep the unchanged
    // m=0 BTD table. Stage the long-lived PrecondWorkspace before prepare_cutoff_change() so
    // transient BuildScratch sits at the top of the heap and trims cleanly on return, and drop
    // the old immutable ZonalPreconditioner before finish_cutoff_change() faults physical pages
    // into the new contiguous cutoff_mat_ (if any external reference existed, the old instance
    // remains completely immutable and valid).
    if (current_zonal && new_cutoff >= 0) {
        const int team = omp_num_slots(cfg_.num_threads);
        const std::size_t need_zonal_floats =
            detail::ZonalPreconditioner::scratch_size_for(grid_, new_cutoff);
        bool reuse_ws_pool = false;
        {
            std::lock_guard<std::mutex> lock(precond_ws_pool_mutex_);
            if (!precond_ws_pool_.empty() && precond_ws_pool_[0]->allocated &&
                precond_ws_pool_[0]->with_zonal &&
                precond_ws_pool_[0]->threads.size() >= static_cast<std::size_t>(team) &&
                precond_ws_pool_[0]->zonal_scratch_size >= need_zonal_floats) {
                reuse_ws_pool = true;
            }
        }
        std::vector<std::unique_ptr<PrecondWorkspace>> next_precond_ws_pool;
        if (!reuse_ws_pool) {
            auto initial_ws = std::make_unique<PrecondWorkspace>();
            prepare_precond_workspace_with_zonal(*initial_ws, team, true, need_zonal_floats);
            next_precond_ws_pool.reserve(1);
            next_precond_ws_pool.push_back(std::move(initial_ws));
        }

        auto plan = current_zonal->prepare_cutoff_change(
            spec_, cfg_, bs_view,
            detail::ZonalPreconditioner::Couplings{hdiff_rate_, hdiff_rate_mom_, C_gw_, cor_minus_,
                                                   cor_plus_, cor_beta_},
            new_cutoff);
        current_zonal.reset();

        {
            std::scoped_lock lock(precond_ws_pool_mutex_, btd_mutex_);
            // Commit is strictly noexcept from here: release our reference to the old immutable
            // ZonalPreconditioner before finish_cutoff_change() faults pages into the new
            // cutoff_mat_ so old and new cutoff tables do not coexist in RSS when unshared.
            zonal_precond_.reset();
            zonal_precond_ = detail::ZonalPreconditioner::finish_cutoff_change(std::move(plan));
            cfg_.precond_max_bytes = resolved;
            if (!reuse_ws_pool) {
                precond_ws_pool_.swap(next_precond_ws_pool);
            } else if (precond_ws_pool_.size() > 1) {
                precond_ws_pool_.resize(1);
            }
        }
        return;
    }
    current_zonal.reset();

    // Build replacement preconditioner tables and workspace from the retained bs_cache_ and
    // C_gw_ before touching *this, preserving strong exception safety on allocation or lock
    // failure.
    std::shared_ptr<const detail::ZonalPreconditioner> next_zonal_precond;
    std::shared_ptr<const BtdTable> next_btd_table;
    std::vector<std::unique_ptr<PrecondWorkspace>> next_precond_ws_pool;
    build_coriolis_preconditioner_for(*bs_, bs_cache_, C_gw_, resolved, schur_cutoff_,
                                      next_zonal_precond, next_btd_table, next_precond_ws_pool);

    {
        std::scoped_lock lock(precond_ws_pool_mutex_, btd_mutex_);
        cfg_.precond_max_bytes = resolved;
        zonal_precond_.swap(next_zonal_precond);
        btd_table_.swap(next_btd_table);
        precond_ws_pool_.swap(next_precond_ws_pool);
    }
}

LinearOperator::ImexWorkspace LinearOperator::acquire_imex_workspace(int nthreads) const {
    if (nthreads < 1) nthreads = 1;
    ImexWorkspace ws;
    {
        std::lock_guard<std::mutex> lock(imex_ws_mutex_);
        if (!imex_ws_pool_.empty()) {
            ws = std::move(imex_ws_pool_.back());
            imex_ws_pool_.pop_back();
        }
    }
    if (ws.nthreads < nthreads) {
        const std::size_t nt = static_cast<std::size_t>(nthreads);
        const std::size_t K_sz = static_cast<std::size_t>(grid_.nlev);
        const std::size_t tile = static_cast<std::size_t>(kImexBatchTile);
        const std::size_t k_tile = K_sz * tile;
        // Pad per-thread inv_a_t slice to a 64-byte cache line (8 doubles) to avoid false sharing
        const std::size_t inv_stride = ((K_sz + 7u) / 8u) * 8u;

        ImexWorkspace next;
        next.buf_d.assign(nt * k_tile, 0.0);
        next.buf_t.assign(nt * k_tile, 0.0);
        next.buf_aux.assign(nt * k_tile, 0.0);
        next.buf_pi.assign(nt * tile, 0.0);
        next.inv_a_t.assign(nt * inv_stride, 0.0);
        next.mode_idx.assign(nt * tile, 0);
        next.inv_a_t_stride = inv_stride;
        next.nthreads = nthreads;
        ws = std::move(next);
    }
    return ws;
}

void LinearOperator::release_imex_workspace(ImexWorkspace&& ws) const noexcept {
    try {
        std::lock_guard<std::mutex> lock(imex_ws_mutex_);
        if (imex_ws_pool_.size() < kMaxPooledScratches) {
            imex_ws_pool_.push_back(std::move(ws));
        }
    } catch (...) {
        // Drop workspace on allocation/lock failure to keep lease destructor noexcept
    }
}

void LinearOperator::build_gw_matrices_for(const BasicState& bs,
                                           std::vector<double>& out_C_gw) const {
    const int K = grid_.nlev;
    const std::size_t K_sz = static_cast<std::size_t>(K);

    // Build linearized static-stability + adiabatic conversion matrix C_gw [K x K]
    // in user level order: (dT/dt)_gw[k] = sum_l C_gw[k, l] * D[l]
    out_C_gw.assign(K_sz * K_sz, 0.0);

    // Adiabatic conversion: +kappa * T0[k] * (omega/p)_div[k]
    // where (omega/p)_div[k] = -sum_l omega_W[k, l] * D[l]
    for (int k = 0; k < K; ++k) {
        const double coef = -grid_.kappa * bs.T0[k];
        const std::size_t k_row = static_cast<std::size_t>(k) * K_sz;
        for (int l = 0; l < K; ++l) {
            const std::size_t kl = k_row + static_cast<std::size_t>(l);
            out_C_gw[kl] = coef * grid_.omega_W[kl];
        }
    }

    // Vertical advection of T0(sigma) in canonical top-to-bottom order p = 0..K-1:
    //   (-sigdot * dT0/dsigma)_p =
    //     -1/(2*dsigma_tb[p]) * [ sigdot_{p+1/2}*(T0_{p+1}-T0_p) + sigdot_{p-1/2}*(T0_p-T0_{p-1}) ]
    // with sigdot_{p+1/2} = sum_q dsigma_tb[q] * (sigma_half_tb[p+1] - (q <= p ? 1 : 0)) * D_q
    for (int p = 0; p < K; ++p) {
        const int k = grid_.top_to_bot[p];
        const double dT_down = (p + 1 < K) ? (bs.T0[grid_.top_to_bot[p + 1]] - bs.T0[k]) : 0.0;
        const double dT_up = (p > 0) ? (bs.T0[k] - bs.T0[grid_.top_to_bot[p - 1]]) : 0.0;
        const double as_down =
            p + 1 < K && grid_.uses_as()
                ? grid_.temperature_face(p + 1).upper_jump(bs.T0[k], bs.T0[grid_.top_to_bot[p + 1]])
                : 0.0;
        const double as_up =
            p > 0 && grid_.uses_as()
                ? grid_.temperature_face(p).lower_jump(bs.T0[grid_.top_to_bot[p - 1]], bs.T0[k])
                : 0.0;

        for (int q = 0; q < K; ++q) {
            const int l = grid_.top_to_bot[q];
            const double dsq = grid_.dsigma_tb[q];
            // Form ds[q] * (h[i] - I[q<i]) / ds[p] without a tiny
            // intermediate product or an overflowing ds[q]/ds[p].
            const auto face = [&](int i) {
                const double h = grid_.sigma_half_tb[i];
                const double ds = grid_.dsigma_tb[p];
                return q < i ? (dsq / ds) * (h - 1.0) : (h / ds) * dsq;
            };
            const double contrib = grid_.uses_as()
                                       ? face(p + 1) * as_down + face(p) * as_up
                                       : 0.5 * (face(p + 1) * dT_down + face(p) * dT_up);
            out_C_gw[static_cast<std::size_t>(k) * K_sz + static_cast<std::size_t>(l)] -= contrib;
        }
    }
}

std::shared_ptr<const LinearOperator::ImexLuCache>
LinearOperator::ensure_imex_lu(double alpha) const {
    std::lock_guard<std::mutex> lock(imex_lu_mutex_);
    if (imex_lu_cache_ &&
        std::abs(alpha - imex_lu_cache_->alpha) <= 1e-15 * std::max(1.0, std::abs(alpha))) {
        return imex_lu_cache_;
    }

    const int T = grid_.T;
    const int K = grid_.nlev;
    const std::size_t K_sz = static_cast<std::size_t>(K);
    const int dim = 2 * K + 1;
    const std::size_t dim_sz = static_cast<std::size_t>(dim);
    const std::size_t n_blocks = (T >= 1) ? static_cast<std::size_t>(T) : 0u;

    auto next = std::make_shared<ImexLuCache>();
    next->alpha = alpha;
    next->lu.assign(n_blocks * K_sz * K_sz, 0.0);
    next->piv.assign(n_blocks * K_sz, 0);
    next->fallback_idx.assign(n_blocks, -1);
    std::vector<double> inv_a_T(K_sz, 0.0);

    const double a_pi = 1.0 + alpha * cfg_.pi_damping;
    const bool pi_near_pole = !(std::abs(a_pi) >= kImexSchurPivotTol);
    const double inv_a_pi = pi_near_pole ? 0.0 : (1.0 / a_pi);
    const double* OPENLBM_RESTRICT G = grid_.hydro_G.data();
    const double* OPENLBM_RESTRICT C = C_gw_.data();
    const double* OPENLBM_RESTRICT dsigma = grid_.dsigma.data();
    const double* OPENLBM_RESTRICT T0 = bs_->T0.data();

    for (int n = 1; n <= T; ++n) {
        const double lam = grid_.lap[n]; // -n*(n+1)/a^2 < 0
        const double hd_mom = hdiff_rate_mom_[n];
        const double hd_T = hdiff_rate_[n];
        const double alpha2_lam = alpha * alpha * lam;

        bool use_fallback = pi_near_pole;
        for (int m = 0; m < K; ++m) {
            const double a_T = 1.0 + alpha * (cfg_.newtonian_T[m] + hd_T);
            if (!(std::abs(a_T) >= kImexSchurPivotTol)) {
                use_fallback = true;
            } else {
                inv_a_T[m] = 1.0 / a_T;
            }
        }

        if (use_fallback) {
            const int fb_idx = static_cast<int>(next->full_piv.size() / dim_sz);
            next->fallback_idx[static_cast<std::size_t>(n - 1)] = fb_idx;
            const std::size_t mat_off = next->full_lu.size();
            const std::size_t piv_off = next->full_piv.size();
            next->full_lu.resize(mat_off + dim_sz * dim_sz, 0.0);
            next->full_piv.resize(piv_off + dim_sz, 0);

            double* LU = next->full_lu.data() + mat_off;
            int* piv = next->full_piv.data() + piv_off;
            const double alpha_lam = alpha * lam;

            // Assemble full coupled (2K+1) x (2K+1) block (I - alpha * M_n)
            for (int k = 0; k < K; ++k) {
                const std::size_t ku = static_cast<std::size_t>(k);
                double* d_row = LU + ku * dim_sz;
                d_row[ku] = 1.0 + alpha * (cfg_.rayleigh_div[k] + hd_mom);
                for (int l = 0; l < K; ++l) {
                    const std::size_t lu = static_cast<std::size_t>(l);
                    d_row[K_sz + lu] = alpha_lam * G[ku * K_sz + lu];
                }
                d_row[2 * K_sz] = alpha_lam * grid_.pressure_r(k) * T0[k];

                double* t_row = LU + (K_sz + ku) * dim_sz;
                for (int l = 0; l < K; ++l) {
                    const std::size_t lu = static_cast<std::size_t>(l);
                    t_row[lu] = -alpha * C[ku * K_sz + lu];
                }
                t_row[K_sz + ku] = 1.0 + alpha * (cfg_.newtonian_T[k] + hd_T);
            }
            double* pi_row = LU + (2 * K_sz) * dim_sz;
            for (int l = 0; l < K; ++l) {
                pi_row[static_cast<std::size_t>(l)] = alpha * dsigma[l];
            }
            pi_row[2 * K_sz] = a_pi;

            detail::lu_factor<true>(dim, LU, piv);
            continue;
        }

        double* S = next->lu.data() + static_cast<std::size_t>(n - 1) * K_sz * K_sz;
        int* piv = next->piv.data() + static_cast<std::size_t>(n - 1) * K_sz;

        // S_n = diag(1 - alpha * d_D)
        //     + (alpha^2 * lam) * (G * diag(inv_a_T) * C_gw - (r_gas * T0) * inv_a_pi * dsigma^T)
        for (int k = 0; k < K; ++k) {
            const std::size_t ku = static_cast<std::size_t>(k);
            double* OPENLBM_RESTRICT S_row = S + ku * K_sz;
            const double* OPENLBM_RESTRICT G_row = G + ku * K_sz;
            const double pi_coeff = grid_.pressure_r(k) * T0[k] * inv_a_pi;

            for (int l = 0; l < K; ++l) {
                S_row[l] = -pi_coeff * dsigma[l];
            }
            for (int m = 0; m < K; ++m) {
                const double gm = G_row[m] * inv_a_T[m];
                const double* OPENLBM_RESTRICT C_row = C + static_cast<std::size_t>(m) * K_sz;
                for (int l = 0; l < K; ++l) {
                    S_row[l] += gm * C_row[l];
                }
            }
            for (int l = 0; l < K; ++l) {
                S_row[l] *= alpha2_lam;
            }
            S_row[k] += 1.0 + alpha * (cfg_.rayleigh_div[k] + hd_mom);
        }

        detail::lu_factor<true>(K, S, piv);
    }

    imex_lu_cache_ = next;
    return next;
}

void LinearOperator::apply(const State& x, State& y) const {
    apply(x.data.data(), y.data.data());
}

void LinearOperator::apply_steady(const double* x, double* y) const {
    const std::size_t pi0_off =
        static_cast<std::size_t>(3 * grid_.nlev) * static_cast<std::size_t>(grid_.nmodes);
    const double x_pi0 = x[pi0_off];
    apply(x, y);
    if (cfg_.pi_damping <= 1e-12) {
        y[pi0_off] -= pi0_damping_ * x_pi0;
    }
}

void LinearOperator::apply_steady(const State& x, State& y) const {
    apply_steady(x.data.data(), y.data.data());
}

void LinearOperator::apply_with_forcing(const State& x, const State& f, State& y) const {
    if (&f == &y) {
        throw std::invalid_argument(
            "LinearOperator::apply_with_forcing: forcing and output overlap");
    }
    apply(x.data.data(), y.data.data());
    const std::size_t N = y.data.size();
    for (std::size_t i = 0; i < N; ++i) {
        y.data[i] += f.data[i];
    }
}

void LinearOperator::apply(const double* x, double* y) const {
    if (!bs_) {
        throw std::runtime_error("LinearOperator::apply: basic state not set");
    }
    // Valid inputs each span state_size doubles. Compare half-open ranges with the
    // pointer total order, without subtracting unrelated pointers or counting bytes.
    const auto n = static_cast<std::size_t>(grid_.state_size);
    const std::less<const double*> before;
    if (before(x, y + n) && before(y, x + n)) {
        throw std::invalid_argument("LinearOperator::apply: input and output overlap");
    }

    const int K = grid_.nlev;
    const std::size_t K_sz = static_cast<std::size_t>(K);
    const int nlat = grid_.nlat;
    const int nlon = grid_.nlon;
    const std::size_t ngrid2d = static_cast<std::size_t>(nlat) * static_cast<std::size_t>(nlon);
    const int nmodes = grid_.nmodes;
    const std::size_t nmodes_sz = static_cast<std::size_t>(nmodes);

    const double* OPENLBM_RESTRICT x_vor = x;
    const double* OPENLBM_RESTRICT x_div = x + K_sz * nmodes_sz;
    const double* OPENLBM_RESTRICT x_T = x + 2 * K_sz * nmodes_sz;
    const double* OPENLBM_RESTRICT x_pi = x + 3 * K_sz * nmodes_sz;

    double* OPENLBM_RESTRICT y_vor = y;
    double* OPENLBM_RESTRICT y_div = y + K_sz * nmodes_sz;
    double* OPENLBM_RESTRICT y_T = y + 2 * K_sz * nmodes_sz;
    double* OPENLBM_RESTRICT y_pi = y + 3 * K_sz * nmodes_sz;

    // -------------------------------------------------------------------------
    // Fast path: horizontally uniform resting basic state (pure spectral, 0 transforms!)
    // -------------------------------------------------------------------------
    if (bs_->is_rest) {
        // n = 0 (m = 0) global-mean modes (gauge-damped for vor, div; physical damping for T, pi)
        for (int k = 0; k < K; ++k) {
            const std::size_t off0 = static_cast<std::size_t>(k) * nmodes;
            y_vor[off0] = safe_neg_diag(cfg_.rayleigh_vor[k]) * x_vor[off0];
            y_div[off0] = safe_neg_diag(cfg_.rayleigh_div[k]) * x_div[off0];
            y_T[off0] = -cfg_.newtonian_T[k] * x_T[off0];
        }
        y_pi[0] = -cfg_.pi_damping * x_pi[0];

        // Keep m=0 (real only) separate. All other orders have the same
        // complex-pair stride. Zero couplings at n=m and n=T let one tile
        // span several orders without introducing any cross-order terms.
        const detail::ApplyRestContext rest_ctx{{grid_, cfg_, bs_->T0.data()},
                                                hdiff_rate_.data(),
                                                hdiff_rate_mom_.data(),
                                                cor_minus_.data(),
                                                cor_plus_.data(),
                                                cor_beta_.data(),
                                                x,
                                                y};
        // Align all tile boundaries to complete complex pairs. With odd T
        // the first tile also spans slot zero, whose mean was handled above.
        // Only the tile crossing m = 1 needs two distinct neighbour strides.
        const int nthreads = omp_num_slots(cfg_.num_threads);
        constexpr int capacity = detail::kRestTile;
        const int pairs_begin = grid_.T + 1;
        const int start = pairs_begin % 2;
        const int total = nmodes - start;
        const int batches = 1 + (total - 1) / (capacity * nthreads);
        const int width =
            nthreads == 1 ? capacity : 8 * (1 + (total - 1) / (8 * batches * nthreads));
        const int tiles = 1 + (total - 1) / width;
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1)
        for (int tile = 0; tile < tiles; ++tile) {
            const int first = std::max(1, start + tile * width);
            const int end = std::min(nmodes, start + (tile + 1) * width);
            if (first < pairs_begin)
                detail::dispatch_apply_rest_tile(rest_ctx, first,
                                                 std::min(end, pairs_begin) - first);
            if (end > pairs_begin) {
                const int pair = std::max(first, pairs_begin);
                detail::dispatch_apply_rest_tile(rest_ctx, pair, end - pair);
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // General 3D (or zonal-mean) basic state path (zero-alloc in steady state,
    // caller-exclusive leased padded scratch, immutable padded basic-state cache)
    // -------------------------------------------------------------------------
    const int nthreads = SpectralTransform::active_team_size(0, cfg_.num_threads);
    ScratchLease lease = lease_apply_scratch();
    SpectralTransform::TeamScratchLease scratch_lease(spec_, nthreads);
    ApplyScratch& ws = lease.get();
    double* OPENLBM_RESTRICT u_p = ws.u_p.data();
    double* OPENLBM_RESTRICT v_p = ws.v_p.data();
    double* OPENLBM_RESTRICT vor_p = ws.vor_p.data();
    double* OPENLBM_RESTRICT div_p = ws.div_p.data();
    double* OPENLBM_RESTRICT T_p = ws.T_p.data();
    double* OPENLBM_RESTRICT dpi_p_dx = ws.dpi_p_dx.data();
    double* OPENLBM_RESTRICT dpi_p_dy = ws.dpi_p_dy.data();
    double* OPENLBM_RESTRICT T_flux_y = ws.T_flux_y.data();
    double* OPENLBM_RESTRICT dpi_dt_grid = ws.dpi_dt_grid.data();
    double* OPENLBM_RESTRICT ke_spec = ws.ke_spec.data();
    double* OPENLBM_RESTRICT t_div_spec = ws.t_div_spec.data();

    const std::size_t level_stride = bs_cache_.level_stride;

    const double* OPENLBM_RESTRICT bs_packed = bs_cache_.packed.data();
    // Use a call-local transform context so public transforms on the same
    // SpectralTransform can use ordinary rows concurrently.
    auto ctx = spec_.kernel_context();
    ctx.interleaved = detail::interleave_grid(grid_);
    const std::size_t TILE = apply_tile_size(ngrid2d, K_sz);
    const std::size_t ntiles = bs_cache_.ntiles;
    const double* gradients = bs_packed + ntiles * K_sz * TILE * kBsPackedFields;
    const double* bs_dpx = ctx.interleaved ? gradients : bs_->dpi_dx.data();
    const double* bs_dpy = ctx.interleaved ? gradients + ngrid2d : bs_->dpi_dy.data();

#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
    {
        const auto sv = detail::make_scratch_view(scratch_lease.for_current_thread());
        const int tid_int = (nthreads > 1) ? omp_tid() : 0;
        const int nthr = (nthreads > 1) ? omp_num_threads() : 1;
        const int k_base = K / nthr;
        const int k_rem = K % nthr;
        const int k_begin = tid_int * k_base + std::min(tid_int, k_rem);
        const int k_count = k_base + (tid_int < k_rem ? 1 : 0);

        // Phase 1: Inverse spherical harmonic transforms (spectral -> grid)
        if (k_count > 0) {
            const std::size_t goff = static_cast<std::size_t>(k_begin) * level_stride;
            const std::size_t soff = static_cast<std::size_t>(k_begin) * nmodes_sz;
            detail::dispatch_vordiv_to_uv_batch(ctx, x_vor + soff, x_div + soff, u_p + goff,
                                                v_p + goff, k_count, level_stride, sv);
            const double* const s2g_spec[3] = {x_vor + soff, x_div + soff, x_T + soff};
            double* const s2g_grid[3] = {vor_p + goff, div_p + goff, T_p + goff};
            detail::dispatch_s2g_batch_multi(ctx, s2g_spec, s2g_grid, 3, k_count, level_stride, sv);
        }
#pragma omp single
        {
            detail::dispatch_grad_2d(ctx, x_pi, dpi_p_dx, dpi_p_dy, sv);
        } // implicit barrier before Phase 2

        // Phase 2: each column is independent. Split large packed tiles
        // only when assigning whole tiles would leave a large team unbalanced.
        const detail::ApplyPhase2TileContext p2_ctx{
            grid_, level_stride, TILE, bs_->T0.data(), bs_packed, bs_dpx,   bs_dpy,      u_p, v_p,
            vor_p, div_p,        T_p,  dpi_p_dx,       dpi_p_dy,  T_flux_y, dpi_dt_grid,
        };
        const auto workers = static_cast<std::size_t>(nthr);
        const bool split = ntiles < 4 * workers && ntiles % workers != 0;
        const std::size_t width = split ? detail::kSmallApplyTile : TILE;
        const auto work = static_cast<std::ptrdiff_t>((ngrid2d + width - 1) / width);
#pragma omp for schedule(static)
        for (std::ptrdiff_t tile_idx = 0; tile_idx < work; ++tile_idx) {
            const std::size_t i0 = static_cast<std::size_t>(tile_idx) * width;
            const int len = static_cast<int>(std::min(width, ngrid2d - i0));
            detail::dispatch_apply_phase2_tile(p2_ctx, i0, len);
        } // implicit barrier before Phase 3

        // Phase 3: Forward spherical harmonic transforms (grid -> spectral)
        if (k_count > 0) {
            const std::size_t goff = static_cast<std::size_t>(k_begin) * level_stride;
            const std::size_t soff = static_cast<std::size_t>(k_begin) * nmodes_sz;
            // For a single level owned by one worker of a multi-level grid,
            // retain the batched P/H summation order, as in curl_div_batch.
            if (K == 1) {
                detail::dispatch_curl_div_2d(ctx, u_p, v_p, y_vor, y_div, sv);
                detail::dispatch_curl_div_2d(ctx, T_p, T_flux_y, nullptr, t_div_spec, sv);
            } else {
                detail::dispatch_curl_div_batch(ctx, u_p + goff, v_p + goff, y_vor + soff,
                                                y_div + soff, k_count, level_stride, sv);
                detail::dispatch_curl_div_batch(ctx, T_p + goff, T_flux_y + goff, nullptr,
                                                t_div_spec + soff, k_count, level_stride, sv);
            }
            const double* const g2s_grid[2] = {vor_p + goff, div_p + goff};
            double* const g2s_spec[2] = {ke_spec + soff, y_T + soff};
            detail::dispatch_g2s_batch_multi(ctx, g2s_grid, g2s_spec, 2, k_count, level_stride, sv);
            const std::size_t total_modes = static_cast<std::size_t>(k_count) * nmodes_sz;
            double* OPENLBM_RESTRICT yTk = y_T + soff;
            const double* OPENLBM_RESTRICT tdk = t_div_spec + soff;
            for (std::size_t i = 0; i < total_modes; ++i) {
                yTk[i] -= tdk[i];
            }
        }
#pragma omp single
        { detail::dispatch_g2s_2d(ctx, dpi_dt_grid, y_pi, sv); } // implicit barrier before Phase 4

        // Phase 4: Spectral geopotential, KE Laplacian, and linear damping.
        // Tiled over spectral modes so every K x K level sum runs as unit-stride axpys.
        const detail::ApplyPhase4TileContext p4_ctx{
            grid_,
            bs_->T0.data(),
            cfg_.rayleigh_vor.data(),
            cfg_.rayleigh_div.data(),
            cfg_.newtonian_T.data(),
            cfg_.pi_damping,
            hdiff_rate_.data(),
            hdiff_rate_mom_.data(),
            x_vor,
            x_div,
            x_T,
            x_pi,
            ke_spec,
            y_vor,
            y_div,
            y_T,
            y_pi,
        };
        const std::ptrdiff_t nspec_tiles =
            static_cast<std::ptrdiff_t>((nmodes_sz + kSpecTile - 1) / kSpecTile);
#pragma omp for schedule(static)
        for (std::ptrdiff_t tile = 0; tile < nspec_tiles; ++tile) {
            const std::size_t i0 = static_cast<std::size_t>(tile) * kSpecTile;
            const std::size_t len = std::min(kSpecTile, nmodes_sz - i0);
            detail::dispatch_apply_phase4_tile(p4_ctx, i0, len);
        }
    }

    // Non-singular gauge damping for unphysical n=0 modes of vor and div
    for (int k = 0; k < K; ++k) {
        const std::size_t off0 = static_cast<std::size_t>(k) * nmodes;
        y_vor[off0] = safe_neg_diag(cfg_.rayleigh_vor[k]) * x_vor[off0];
        y_div[off0] = safe_neg_diag(cfg_.rayleigh_div[k]) * x_div[off0];
    }
}

void LinearOperator::apply_linear_gw(const double* x, double* y) const {
    if (!bs_) {
        throw std::runtime_error("LinearOperator::apply_linear_gw: basic state not set");
    }
    const int K = grid_.nlev;
    const int nmodes = grid_.nmodes;
    const int T = grid_.T;
    const std::size_t K_sz = static_cast<std::size_t>(K);
    const std::size_t nmodes_sz = static_cast<std::size_t>(nmodes);

    const double* x_vor = x;
    const double* x_div = x + K_sz * nmodes_sz;
    const double* x_T = x + (2 * K_sz) * nmodes_sz;
    const double* x_pi = x + (3 * K_sz) * nmodes_sz;

    double* y_vor = y;
    double* y_div = y + K_sz * nmodes_sz;
    double* y_T = y + (2 * K_sz) * nmodes_sz;
    double* y_pi = y + (3 * K_sz) * nmodes_sz;

    // n == 0 mode is purely diagonal (zero gravity-wave coupling)
    for (int k = 0; k < K; ++k) {
        const std::size_t off0 = static_cast<std::size_t>(k) * nmodes_sz;
        y_vor[off0] = safe_neg_diag(cfg_.rayleigh_vor[k]) * x_vor[off0];
        y_div[off0] = safe_neg_diag(cfg_.rayleigh_div[k]) * x_div[off0];
        y_T[off0] = safe_neg_diag(cfg_.newtonian_T[k]) * x_T[off0];
    }
    y_pi[0] = -cfg_.pi_damping * x_pi[0];

    if (T < 1) {
        return;
    }

    const int nthreads = omp_num_slots(cfg_.num_threads);
    ImexWorkspaceLease ws_lease(*this, nthreads);
    ImexWorkspace& imex_ws = ws_lease.ws;

    const detail::ApplyLinearGwKernelContext gw_ctx{
        grid_,
        cfg_.rayleigh_vor.data(),
        cfg_.rayleigh_div.data(),
        cfg_.newtonian_T.data(),
        cfg_.pi_damping,
        hdiff_rate_.data(),
        hdiff_rate_mom_.data(),
        C_gw_.data(),
        bs_->T0.data(),
        nthreads,
        kImexBatchTile,
        imex_ws.buf_d.data(),
        imex_ws.buf_t.data(),
        imex_ws.buf_aux.data(),
        imex_ws.buf_pi.data(),
        imex_ws.mode_idx.data(),
    };
    detail::dispatch_apply_linear_gw(gw_ctx, x, y);
}

void LinearOperator::build_coriolis_preconditioner_for(
    const BasicState& bs, const PaddedBasicStateCache& bs_cache, const std::vector<double>& C_gw,
    std::size_t precond_max_bytes, int schur_cutoff,
    std::shared_ptr<const detail::ZonalPreconditioner>& out_zonal_precond,
    std::shared_ptr<const BtdTable>& out_btd,
    std::vector<std::unique_ptr<PrecondWorkspace>>& out_ws_pool) const {
    const int T = grid_.T;

    // m >= 1 of a non-resting state is handled by the zonal-mean preconditioner; the
    // block-tridiagonal tables below cover the resting state, m == 0, and every m when the
    // zonal-mean tables exceed the memory budget.
    out_zonal_precond.reset();
    int cutoff = -1;
    if (!bs.is_rest && T >= 1) {
        const std::size_t budget =
            (precond_max_bytes == 0) ? Config::kDefaultPrecondMaxBytes : precond_max_bytes;
        cutoff = detail::ZonalPreconditioner::cutoff_for_budget(grid_, schur_cutoff, budget);
    }

    // Stage long-lived PrecondWorkspace before ZonalPreconditioner so transient BuildScratch sits
    // at the top of the heap and trims cleanly after construction.
    const bool need_zonal = cutoff >= 0;
    auto initial_ws = std::make_unique<PrecondWorkspace>();
    prepare_precond_workspace_with_zonal(
        *initial_ws, omp_num_slots(cfg_.num_threads), need_zonal,
        need_zonal ? detail::ZonalPreconditioner::scratch_size_for(grid_, cutoff) : 0);
    out_ws_pool.clear();
    out_ws_pool.reserve(1);
    out_ws_pool.push_back(std::move(initial_ws));

    if (need_zonal) {
        const detail::ZonalPreconditioner::BasicStateView bs_view{
            bs_cache.packed.data(), bs_cache.ntiles, bs_cache.n2d,
            apply_tile_size(bs_cache.n2d, grid_.nlev), bs.T0};
        out_zonal_precond = std::make_shared<const detail::ZonalPreconditioner>(
            grid_, spec_, cfg_, bs_view,
            detail::ZonalPreconditioner::Couplings{hdiff_rate_, hdiff_rate_mom_, C_gw, cor_minus_,
                                                   cor_plus_, cor_beta_},
            cutoff);
    }

    out_btd = build_btd_table_for(bs, C_gw, out_zonal_precond.get());
}

std::shared_ptr<const LinearOperator::BtdTable>
LinearOperator::build_btd_table_for(const BasicState& bs, const std::vector<double>& C_gw,
                                    const detail::ZonalPreconditioner* zonal_precond) const {
    const int K = grid_.nlev;
    const std::size_t K_sz = static_cast<std::size_t>(K);
    const int T = grid_.T;
    const int nc = grid_.ncomplex;
    const int B = blk_dim_; // K + 1
    const std::size_t B_sz = static_cast<std::size_t>(B);

    auto vor_diag = [&](int m, int n, int k) noexcept {
        const double re = safe_neg_diag(cfg_.rayleigh_vor[k] + hdiff_rate_mom_[n]);
        const double im =
            (m > 0)
                ? (cor_beta_[grid_.complex_idx(m, n)] - static_cast<double>(m) * bs.omega_bar[k])
                : 0.0;
        return cdouble(re, im);
    };
    auto div_diag = [&](int m, int n, int k) noexcept {
        const double re = safe_neg_diag(cfg_.rayleigh_div[k] + hdiff_rate_mom_[n]);
        const double im =
            (m > 0)
                ? (cor_beta_[grid_.complex_idx(m, n)] - static_cast<double>(m) * bs.omega_bar[k])
                : 0.0;
        return cdouble(re, im);
    };
    auto temp_diag = [&](int m, int n, int k) noexcept {
        const double re = safe_neg_diag(cfg_.newtonian_T[k] + hdiff_rate_[n]);
        const double im = (m > 0) ? (-static_cast<double>(m) * bs.omega_bar[k]) : 0.0;
        return cdouble(re, im);
    };

    auto table = std::make_shared<BtdTable>();
    table->idx.assign(static_cast<std::size_t>(nc), -1);
    int n_btd_modes = 0;
    const int m_btd_max = zonal_precond ? 0 : T;
    for (int m = 0; m <= m_btd_max; ++m) {
        const int n_start = std::max(1, m);
        for (int n = n_start; n <= T; ++n) {
            table->idx[static_cast<std::size_t>(grid_.complex_idx(m, n))] = n_btd_modes++;
        }
    }

    table->lu.assign(static_cast<std::size_t>(n_btd_modes) * B * B, cdouble(0.0, 0.0));
    table->lu.shrink_to_fit();
    table->piv.assign(static_cast<std::size_t>(n_btd_modes) * B, 0);
    table->piv.shrink_to_fit();
    table->sub.assign(static_cast<std::size_t>(n_btd_modes) * K, cdouble(0.0, 0.0));
    table->sub.shrink_to_fit();
    table->sup.assign(static_cast<std::size_t>(n_btd_modes) * K, cdouble(0.0, 0.0));
    table->sup.shrink_to_fit();

    struct PrecondBuildScratch {
        std::vector<cdouble> inv_t;
        std::vector<double> Wmat;
    };
    const int nthreads_build = SpectralTransform::active_team_size(m_btd_max + 1, cfg_.num_threads);
    std::vector<PrecondBuildScratch> build_scratch(static_cast<std::size_t>(nthreads_build));
    for (auto& sc : build_scratch) {
        sc.inv_t.resize(B_sz);
        sc.Wmat.resize(2 * B_sz * detail::kBtdColumns);
    }

    // Thermal Schur contribution before multiplying by lap[n]. inv_t[q]
    // is common to all receiving rows and right-hand sides of one block.
    auto thermal = [&](int m, int n, cdouble* block, cdouble* inv_t) {
        for (int q = 0; q < K; ++q)
            inv_t[q] = cdouble(1.0, 0.0) / temp_diag(m, n, q);
        for (int k = 0; k < K; ++k) {
            cdouble* OPENLBM_RESTRICT row = block + k * B_sz;
            for (int q = 0; q < K; ++q) {
                const double g = grid_.hydro_G[static_cast<std::size_t>(k) * K_sz + q];
                if (g == 0.0) continue;
                const double* OPENLBM_RESTRICT c = C_gw.data() + static_cast<std::size_t>(q) * K_sz;
                for (int l = 0; l < K; ++l) {
                    if (c[l] != 0.0) row[l] += (g * c[l]) * inv_t[q];
                }
            }
        }
    };
    auto block_for = [&](int m, int n) {
        const auto cidx = static_cast<std::size_t>(grid_.complex_idx(m, n));
        return table->lu.data() + static_cast<std::size_t>(table->idx[cidx]) * B_sz * B_sz;
    };
    // With no zonal advection, the eliminated thermal response depends
    // only on n. Use the existing zeroed LU blocks for staging.
    const bool share = m_btd_max > 0 && std::all_of(bs.omega_bar.begin(), bs.omega_bar.end(),
                                                    [](double w) { return w == 0.0; });
    if (share) {
#pragma omp parallel for num_threads(nthreads_build) schedule(dynamic, 1) if (nthreads_build > 1)
        for (int n = 1; n <= T; ++n) {
            auto* block = block_for(0, n);
            thermal(0, n, block, build_scratch[static_cast<std::size_t>(omp_tid())].inv_t.data());
            for (int m = 1; m <= n; ++m)
                std::copy_n(block, B_sz * B_sz, block_for(m, n));
        }
    }

#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads_build) if (nthreads_build > 1)
    for (int m = 0; m <= m_btd_max; ++m) {
        const std::size_t tid =
            (nthreads_build > 1) ? static_cast<std::size_t>(omp_tid()) : std::size_t{0};
        auto& sc = build_scratch[tid];
        auto& inv_t = sc.inv_t;
        auto& Wmat = sc.Wmat;
        const int n_min = std::max(1, m);

        // Exact cdouble Coriolis block-tridiagonal assembly for resting states and m == 0
        for (int parity = 0; parity < 2; ++parity) {
            detail::BtdPrevious previous{};
            for (int n = n_min + parity; n <= T; n += 2) {
                const int cidx = grid_.complex_idx(m, n);
                const int bidx = table->idx[static_cast<std::size_t>(cidx)];
                const double lam = grid_.lap[n];
                const double cm = cor_minus_[cidx];
                const double cp = cor_plus_[cidx];

                cdouble* Bmat = table->lu.data() + static_cast<std::size_t>(bidx) * B_sz * B_sz;
                if (!share) thermal(m, n, Bmat, inv_t.data());
                for (int k = 0; k < K; ++k) {
                    cdouble* row = Bmat + k * B_sz;
                    for (int l = 0; l < K; ++l)
                        row[l] = (l == k ? div_diag(m, n, k) : cdouble{}) + lam * row[l];
                    row[K] = cdouble(-lam * grid_.pressure_r(k) * bs.T0[k], 0.0);
                }

                // pi_n row
                for (int l = 0; l < K; ++l) {
                    Bmat[K_sz * B_sz + l] = cdouble(-grid_.dsigma[l], 0.0);
                }
                Bmat[K_sz * B_sz + K] = cdouble(-cfg_.pi_damping, 0.0);

                // Eliminate vorticity modes vor_{n-1} and vor_{n+1} -> block-tridiagonal in
                // D_{n-2}, D_n, D_{n+2}
                cdouble* sub_k = table->sub.data() + static_cast<std::size_t>(bidx) * K_sz;
                cdouble* sup_k = table->sup.data() + static_cast<std::size_t>(bidx) * K_sz;

                if (cm != 0.0 && n - 1 >= n_min) {
                    const int cidx_nm1 = grid_.complex_idx(m, n - 1);
                    const double cp_nm1 = cor_plus_[cidx_nm1];
                    const double cm_nm1 = cor_minus_[cidx_nm1];
                    for (int k = 0; k < K; ++k) {
                        const cdouble inv_z = cdouble(1.0, 0.0) / vor_diag(m, n - 1, k);
                        Bmat[k * B_sz + k] += (cm * cp_nm1) * inv_z;
                        if (previous.lu && cm_nm1 != 0.0) {
                            sub_k[k] = (cm * cm_nm1) * inv_z;
                        }
                    }
                }
                if (cp != 0.0 && n + 1 <= T) {
                    const int cidx_np1 = grid_.complex_idx(m, n + 1);
                    const double cm_np1 = cor_minus_[cidx_np1];
                    const double cp_np1 = cor_plus_[cidx_np1];
                    for (int k = 0; k < K; ++k) {
                        const cdouble inv_z = cdouble(1.0, 0.0) / vor_diag(m, n + 1, k);
                        Bmat[k * B_sz + k] += (cp * cm_np1) * inv_z;
                        if (n + 2 <= T && cp_np1 != 0.0) {
                            sup_k[k] = (cp * cp_np1) * inv_z;
                        }
                    }
                }

                int* piv_cur = table->piv.data() + static_cast<std::size_t>(bidx) * B_sz;
                detail::dispatch_factor_btd(K, Bmat, piv_cur, previous, sub_k, Wmat.data());
                previous = {Bmat, piv_cur, sup_k};
            }
        }
    }

    return table;
}

std::shared_ptr<const LinearOperator::BtdTable> LinearOperator::ensure_btd_table(
    std::shared_ptr<const detail::ZonalPreconditioner>* out_zonal) const {
    std::lock_guard<std::mutex> lock(btd_mutex_);
    if (!has_steady_preconditioner()) {
        throw std::runtime_error("steady preconditioner unavailable on a transient-only operator");
    }
    if (btd_table_) {
        if (out_zonal) {
            *out_zonal = zonal_precond_;
        }
        return btd_table_;
    }
    std::shared_ptr<const detail::ZonalPreconditioner> next_zonal;
    if (!bs_->is_rest && grid_.T >= 1) {
        const std::size_t budget = (cfg_.precond_max_bytes == 0) ? Config::kDefaultPrecondMaxBytes
                                                                 : cfg_.precond_max_bytes;
        const int cutoff =
            detail::ZonalPreconditioner::cutoff_for_budget(grid_, schur_cutoff_, budget);
        if (cutoff >= 0) {
            next_zonal = std::make_shared<const detail::ZonalPreconditioner>(
                grid_, spec_, cfg_,
                detail::ZonalPreconditioner::BasicStateView{
                    bs_cache_.packed.data(), bs_cache_.ntiles, bs_cache_.n2d,
                    apply_tile_size(bs_cache_.n2d, grid_.nlev), bs_->T0},
                detail::ZonalPreconditioner::Couplings{hdiff_rate_, hdiff_rate_mom_, C_gw_,
                                                       cor_minus_, cor_plus_, cor_beta_},
                cutoff);
        }
    }
    auto next_btd = build_btd_table_for(*bs_, C_gw_, next_zonal.get());
    zonal_precond_ = std::move(next_zonal);
    btd_table_ = std::move(next_btd);
    if (out_zonal) {
        *out_zonal = zonal_precond_;
    }
    return btd_table_;
}

std::unique_ptr<LinearOperator::PrecondWorkspace>
LinearOperator::acquire_precond_workspace() const {
    std::unique_ptr<PrecondWorkspace> ws;
    {
        std::lock_guard<std::mutex> lock(precond_ws_pool_mutex_);
        if (!precond_ws_pool_.empty()) {
            ws = std::move(precond_ws_pool_.back());
            precond_ws_pool_.pop_back();
        }
    }
    if (!ws) {
        ws = std::make_unique<PrecondWorkspace>();
    }
    return ws;
}

void LinearOperator::release_precond_workspace(
    std::unique_ptr<PrecondWorkspace> ws) const noexcept {
    if (!ws || !ws->allocated) return;
    try {
        std::lock_guard<std::mutex> lock(precond_ws_pool_mutex_);
        precond_ws_pool_.push_back(std::move(ws));
    } catch (...) {
        // Drop workspace on unexpected lock/allocation error to honor noexcept
    }
}

void LinearOperator::prepare_precond_workspace_for(PrecondWorkspace& ws, int nthreads,
                                                   const detail::ZonalPreconditioner* zonal) const {
    const bool need_zonal = zonal != nullptr;
    prepare_precond_workspace_with_zonal(ws, nthreads, need_zonal,
                                         need_zonal ? zonal->scratch_size() : 0);
}

void LinearOperator::prepare_precond_workspace_with_zonal(PrecondWorkspace& ws, int nthreads,
                                                          bool need_zonal,
                                                          std::size_t zonal_scratch_floats) const {
    const std::size_t need_zonal_size = need_zonal ? zonal_scratch_floats : 0;
    const std::size_t req_threads = static_cast<std::size_t>(std::max(1, nthreads));

    if (ws.allocated && ws.threads.size() >= req_threads && ws.with_zonal == need_zonal &&
        (!need_zonal || ws.zonal_scratch_size >= need_zonal_size)) {
        return;
    }

    const std::size_t B_sz = static_cast<std::size_t>(blk_dim_);
    // At most T solved blocks plus two temporary blocks and two RHS.
    const auto work_size = static_cast<std::size_t>(grid_.T + 4) * B_sz;
    const std::size_t target_threads = std::max(ws.threads.size(), req_threads);
    PrecondWorkspace next;
    next.threads.resize(target_threads);
    for (std::size_t t = 0; t < target_threads; ++t) {
        auto& tws = next.threads[t];
        // In a zonal solve only the master uses the m=0 block chain.
        if (!need_zonal || t == 0) tws.y_chain.resize(work_size);
        if (need_zonal) tws.zonal.assign(need_zonal_size, 0.0f);
    }

    next.allocated = true;
    next.with_zonal = need_zonal;
    next.zonal_scratch_size = need_zonal_size;
    ws = std::move(next);
}

LinearOperator::cdouble LinearOperator::precond_vor_diag(int m, int n, int k) const noexcept {
    const double re = safe_neg_diag(cfg_.rayleigh_vor[k] + hdiff_rate_mom_[n]);
    const double im =
        (m > 0) ? (cor_beta_[grid_.complex_idx(m, n)] - static_cast<double>(m) * bs_->omega_bar[k])
                : 0.0;
    return cdouble(re, im);
}

LinearOperator::cdouble LinearOperator::precond_div_diag(int m, int n, int k) const noexcept {
    const double re = safe_neg_diag(cfg_.rayleigh_div[k] + hdiff_rate_mom_[n]);
    const double im =
        (m > 0) ? (cor_beta_[grid_.complex_idx(m, n)] - static_cast<double>(m) * bs_->omega_bar[k])
                : 0.0;
    return cdouble(re, im);
}

LinearOperator::cdouble LinearOperator::precond_temp_diag(int m, int n, int k) const noexcept {
    const double re = safe_neg_diag(cfg_.newtonian_T[k] + hdiff_rate_[n]);
    const double im = (m > 0) ? (-static_cast<double>(m) * bs_->omega_bar[k]) : 0.0;
    return cdouble(re, im);
}

void LinearOperator::apply_preconditioner(const State& r, State& z) const {
    apply_preconditioner(r.data.data(), z.data.data());
}

void LinearOperator::apply_preconditioner(const double* r, double* z) const {
    if (!bs_) {
        throw std::runtime_error("LinearOperator::apply_preconditioner: basic state not set");
    }
    std::shared_ptr<const detail::ZonalPreconditioner> zonal_precond;
    const std::shared_ptr<const BtdTable> btd = ensure_btd_table(&zonal_precond);

    const int K = grid_.nlev;
    const int nmodes = grid_.nmodes;
    const int T = grid_.T;
    const int B = blk_dim_;
    const std::size_t K_sz = static_cast<std::size_t>(K);
    const std::size_t B_sz = static_cast<std::size_t>(B);

    const double* r_vor = r;
    const double* r_div = r + K_sz * nmodes;
    const double* r_T = r + 2 * K_sz * nmodes;
    const double* r_pi = r + 3 * K_sz * nmodes;

    double* z_vor = z;
    double* z_div = z + K_sz * nmodes;
    double* z_T = z + 2 * K_sz * nmodes;
    double* z_pi = z + 3 * K_sz * nmodes;

    // n = 0 (m = 0) global-mean modes
    for (int k = 0; k < K; ++k) {
        const std::size_t off0 = static_cast<std::size_t>(k) * nmodes;
        z_vor[off0] = r_vor[off0] / safe_neg_diag(cfg_.rayleigh_vor[k]);
        z_div[off0] = r_div[off0] / safe_neg_diag(cfg_.rayleigh_div[k]);
        z_T[off0] = r_T[off0] / safe_neg_diag(cfg_.newtonian_T[k]);
    }
    z_pi[0] = r_pi[0] / (-pi0_damping_);

    auto get_c = [&](const double* arr, int m, int n, int k) -> cdouble {
        const std::size_t base = static_cast<std::size_t>(k) * nmodes + grid_.real_idx(m, n);
        return (m == 0) ? cdouble(arr[base], 0.0) : cdouble(arr[base], arr[base + 1]);
    };
    auto get_pi = [&](const double* arr, int m, int n) -> cdouble {
        const int idx = grid_.real_idx(m, n);
        return (m == 0) ? cdouble(arr[idx], 0.0) : cdouble(arr[idx], arr[idx + 1]);
    };
    auto set_c = [&](double* arr, int m, int n, int k, cdouble v) {
        const std::size_t base = static_cast<std::size_t>(k) * nmodes + grid_.real_idx(m, n);
        arr[base] = v.real();
        if (m > 0) arr[base + 1] = v.imag();
    };
    auto set_pi = [&](double* arr, int m, int n, cdouble v) {
        const int idx = grid_.real_idx(m, n);
        arr[idx] = v.real();
        if (m > 0) arr[idx + 1] = v.imag();
    };

    struct PrecondWorkspaceLease {
        const LinearOperator* op;
        std::unique_ptr<PrecondWorkspace> ws;
        PrecondWorkspaceLease(const LinearOperator* op_in, std::unique_ptr<PrecondWorkspace> ws_in)
            : op(op_in), ws(std::move(ws_in)) {}
        ~PrecondWorkspaceLease() {
            if (ws) {
                op->release_precond_workspace(std::move(ws));
            }
        }
        PrecondWorkspaceLease(const PrecondWorkspaceLease&) = delete;
        PrecondWorkspaceLease& operator=(const PrecondWorkspaceLease&) = delete;
    };

    const int team = omp_num_slots(cfg_.num_threads);
    PrecondWorkspaceLease ws_lease(this, acquire_precond_workspace());
    prepare_precond_workspace_for(*ws_lease.ws, team, zonal_precond.get());
    auto& active_threads = ws_lease.ws->threads;

    const auto& btd_idx = btd->idx;
    const auto& btd_lu = btd->lu;
    const auto& btd_piv = btd->piv;
    const auto& btd_sub = btd->sub;
    const auto& btd_sup = btd->sup;

    auto solve_btd = [&](int m, auto& tws) {
        const int n_min = std::max(1, m);
        const int length = T - n_min + 1;
        if (length == 0) return;
        const int base = btd_idx[static_cast<std::size_t>(grid_.complex_idx(m, n_min))];
        auto row = [&](int j) { return tws.y_chain.data() + static_cast<std::size_t>(j) * B_sz; };
        auto* tmp = row(T);
        auto* rhs = tmp + 2 * B_sz;
        auto solve = [&](int j, int count, cdouble* dst) {
            const auto off = static_cast<std::size_t>(base + j) * B_sz;
            detail::dispatch_solve_btd_blocks(B, count, btd_lu.data() + off * B_sz,
                                              btd_piv.data() + off, rhs, dst);
        };

        // Adjacent degrees advance the two independent parity chains. The
        // block table follows increasing n, so a pair shares one dispatch.
        // Each chain can reuse the previous vorticity quotient at n-1.
        bool has_prev_vor[2]{};
        for (int j = 0; j < length; j += 2) {
            const int count = std::min(2, length - j);
            for (int p = 0; p < count; ++p) {
                const int n = n_min + j + p;
                const int cidx = grid_.complex_idx(m, n);
                const double lam = grid_.lap[n];
                const double cm = cor_minus_[cidx];
                const double cp = cor_plus_[cidx];

                cdouble* ycur = row(j + p);
                // L_T^{-1} r_T is independent of the receiving level k.
                // The current y row can hold it until the forward solve.
                for (int q = 0; q < K; ++q) {
                    ycur[q] = get_c(r_T, m, n, q) / precond_temp_diag(m, n, q);
                }
                // Apply G to the preconditioned temperature in user level order.
                // When the surface comes first, the last row holds all
                // full-layer coefficients, in precisely the summation order.
                // For top-first storage retain the increasing-q suffix sum.
                const bool prefix = grid_.top_to_bot.front() != 0;
                const auto* G = grid_.hydro_G.data();
                const auto* full = G + (K_sz - 1) * K_sz;
                cdouble below{};
                for (int k = 0; k < K; ++k) {
                    cdouble val = get_c(r_div, m, n, k);
                    cdouble tsum = below;
                    const auto* hydro = G + static_cast<std::size_t>(k) * K_sz;
                    if (hydro[k] != 0.0) tsum += hydro[k] * ycur[k];
                    if (prefix) {
                        if (k + 1 < K && full[k] != 0.0) below += full[k] * ycur[k];
                    } else {
                        for (int q = k + 1; q < K; ++q)
                            if (hydro[q] != 0.0) tsum += hydro[q] * ycur[q];
                    }
                    val += lam * tsum;

                    // Subtract vor_{n-1} and vor_{n+1} contributions
                    if (cm != 0.0 && n - 1 >= n_min) {
                        const cdouble vm = has_prev_vor[p] ? tmp[p * B + k]
                                                           : get_c(r_vor, m, n - 1, k) /
                                                                 precond_vor_diag(m, n - 1, k);
                        val -= cm * vm;
                    }
                    if (cp != 0.0 && n + 1 <= T) {
                        const cdouble vp =
                            get_c(r_vor, m, n + 1, k) / precond_vor_diag(m, n + 1, k);
                        tmp[p * B + k] = vp;
                        val -= cp * vp;
                    }
                    if (j >= 2) {
                        const cdouble* sub_k =
                            btd_sub.data() + static_cast<std::size_t>(base + j + p) * K_sz;
                        const cdouble* yprev = row(j + p - 2);
                        val -= sub_k[k] * yprev[k];
                    }
                    rhs[p * B + k] = val;
                }
                has_prev_vor[p] = cp != 0.0 && n + 1 <= T;
                rhs[p * B + K] = get_pi(r_pi, m, n);
            }
            solve(j, count, row(j));
        }

        // Start with the last pair (possibly a single block). Only chains
        // that have a successor contribute a back-substitution term.
        for (int next = (length - 1) / 2 * 2; next >= 2; next -= 2) {
            const int j = next - 2;
            const int count = std::min(2, length - next);
            for (int p = 0; p < count; ++p) {
                const auto* sup = btd_sup.data() + static_cast<std::size_t>(base + j + p) * K_sz;
                const auto* xnext = row(next + p);
                for (int k = 0; k < K; ++k)
                    rhs[p * B + k] = sup[k] * xnext[k];
                rhs[p * B + K] = cdouble{};
            }
            solve(j, count, tmp);
            auto* cur = row(j);
            for (int i = 0; i < count * B; ++i)
                cur[i] -= tmp[i];
        }
        for (int j = 0; j < length; ++j) {
            const int n = n_min + j;
            auto* cur = row(j);
            for (int k = 0; k < K; ++k) {
                set_c(z_div, m, n, k, cur[k]);
                // Match a read back from the real-valued m=0 state.
                if (m == 0) cur[k].imag(0.);
            }
            set_pi(z_pi, m, n, cur[K]);
        }

        // Recover temperature and vorticity directly from the solved D rows.
        for (int n = n_min; n <= T; ++n) {
            const int cidx = grid_.complex_idx(m, n);
            const double cm = cor_minus_[cidx];
            const double cp = cor_plus_[cidx];

            const auto* cur = row(n - n_min);
            for (int k = 0; k < K; ++k) {
                // T_n = (r_T - C_gw * D_n) / precond_temp_diag
                cdouble t_rhs = get_c(r_T, m, n, k);
                const double* Ck = C_gw_.data() + static_cast<std::size_t>(k) * K_sz;
                for (int l = 0; l < K; ++l) {
                    if (Ck[l] != 0.0) {
                        t_rhs -= Ck[l] * cur[l];
                    }
                }
                set_c(z_T, m, n, k, t_rhs / precond_temp_diag(m, n, k));

                // vor_n = (r_vor + cm * D_{n-1} + cp * D_{n+1}) / precond_vor_diag
                cdouble v_rhs = get_c(r_vor, m, n, k);
                if (cm != 0.0 && n - 1 >= n_min) {
                    v_rhs += cm * row(n - 1 - n_min)[k];
                }
                if (cp != 0.0 && n + 1 <= T) {
                    v_rhs += cp * row(n + 1 - n_min)[k];
                }
                set_c(z_vor, m, n, k, v_rhs / precond_vor_diag(m, n, k));
            }
        }
    };

    if (zonal_precond) {
#pragma omp parallel num_threads(team) if (team > 1)
        {
            auto& tws = active_threads[static_cast<std::size_t>(omp_tid())];
            float* scratch = tws.zonal.data();
#pragma omp master
            {
                // Run the double-precision m = 0 BTD solve on the calling thread
                // with its original FP control state (outside FTZ/DAZ), while
                // worker threads immediately begin m >= 1 under FTZ/DAZ.
                solve_btd(0, tws);
            }
            {
                const detail::ScopedFlushDenormals flush_denormals;
#pragma omp for schedule(dynamic, 1)
                for (int m = 1; m <= T; ++m) {
                    zonal_precond->apply(m, r, z, scratch);
                }
            }
        }
    } else {
#pragma omp parallel for schedule(dynamic, 1) num_threads(team) if (team > 1)
        for (int m = 0; m <= T; ++m) {
            auto& tws = active_threads[static_cast<std::size_t>(omp_tid())];
            solve_btd(m, tws);
        }
    }
}

void LinearOperator::solve_imex_step(double alpha, const double* rhs, double* x_out) const {
    if (!bs_) {
        throw std::runtime_error("LinearOperator::solve_imex_step: basic state not set");
    }
    const std::shared_ptr<const ImexLuCache> lu_cache = ensure_imex_lu(alpha);

    const int K = grid_.nlev;
    const int nmodes = grid_.nmodes;
    const int T = grid_.T;
    const std::size_t K_sz = static_cast<std::size_t>(K);
    const std::size_t nmodes_sz = static_cast<std::size_t>(nmodes);

    const double* r_vor = rhs;
    const double* r_div = rhs + K_sz * nmodes_sz;
    const double* r_T = rhs + (2 * K_sz) * nmodes_sz;
    const double* r_pi = rhs + (3 * K_sz) * nmodes_sz;

    double* x_vor = x_out;
    double* x_div = x_out + K_sz * nmodes_sz;
    double* x_T = x_out + (2 * K_sz) * nmodes_sz;
    double* x_pi = x_out + (3 * K_sz) * nmodes_sz;

    // n == 0 mode is purely diagonal (zero gravity-wave coupling)
    for (int k = 0; k < K; ++k) {
        const std::size_t off0 = static_cast<std::size_t>(k) * nmodes_sz;
        const double a_vor = safe_imex_denom(1.0 - alpha * safe_neg_diag(cfg_.rayleigh_vor[k]));
        const double a_div = safe_imex_denom(1.0 - alpha * safe_neg_diag(cfg_.rayleigh_div[k]));
        const double a_T = safe_imex_denom(1.0 - alpha * safe_neg_diag(cfg_.newtonian_T[k]));
        x_vor[off0] = r_vor[off0] / a_vor;
        x_div[off0] = r_div[off0] / a_div;
        x_T[off0] = r_T[off0] / a_T;
    }
    x_pi[0] = r_pi[0] / safe_imex_denom(1.0 + alpha * cfg_.pi_damping);

    if (T < 1) {
        return;
    }

    const int nthreads = omp_num_slots(cfg_.num_threads);
    ImexWorkspaceLease ws_lease(*this, nthreads);
    ImexWorkspace& imex_ws = ws_lease.ws;

    const std::size_t tile = static_cast<std::size_t>(kImexBatchTile);
    const std::size_t k_tile = K_sz * tile;
    const std::size_t inv_stride = imex_ws.inv_a_t_stride;
    const double* OPENLBM_RESTRICT T0 = bs_->T0.data();
    const int* OPENLBM_RESTRICT m_real_offset = grid_.m_real_offset.data();
    const double inv_a_pi = 1.0 / safe_imex_denom(1.0 + alpha * cfg_.pi_damping);
    const double alpha_inv_a_pi = alpha * inv_a_pi;

    const int dim = 2 * K + 1;
    const std::size_t dim_sz = static_cast<std::size_t>(dim);
    const ImexLuCache& lu_data = *lu_cache;

#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
    {
        // Contiguous diagonal vorticity update by level k and zonal wavenumber m
        // (independent of div/T/pi, so nowait allows immediate transition to gravity-wave solve).
#pragma omp for schedule(static) nowait
        for (int k = 0; k < K; ++k) {
            const std::size_t k_off = static_cast<std::size_t>(k) * nmodes_sz;
            const double ray_k = cfg_.rayleigh_vor[k];
            const double* rv_k = r_vor + k_off;
            double* xv_k = x_vor + k_off;

            double inv_a_vor_n[kMaxTruncation + 1];
            for (int n = 1; n <= T; ++n) {
                inv_a_vor_n[n] = 1.0 / safe_imex_denom(1.0 + alpha * (ray_k + hdiff_rate_mom_[n]));
            }

            // m == 0: contiguous indices n = 1..T
            for (int n = 1; n <= T; ++n) {
                xv_k[n] = inv_a_vor_n[n] * rv_k[n];
            }

            // m >= 1: contiguous (Re, Im) pairs for n = m..T
            for (int m = 1; m <= T; ++m) {
                const int base = m_real_offset[m];
                const double* rv_m = rv_k + base;
                double* xv_m = xv_k + base;
                const int len = T - m + 1;
                for (int j = 0; j < len; ++j) {
                    const double inv = inv_a_vor_n[m + j];
                    xv_m[2 * j] = inv * rv_m[2 * j];
                    xv_m[2 * j + 1] = inv * rv_m[2 * j + 1];
                }
            }
        }

        const std::size_t tid = static_cast<std::size_t>(omp_tid());
        double* OPENLBM_RESTRICT rD_buf = imex_ws.buf_d.data() + tid * k_tile;
        double* OPENLBM_RESTRICT rT_hat_buf = imex_ws.buf_t.data() + tid * k_tile;
        double* OPENLBM_RESTRICT D_sol_buf = imex_ws.buf_aux.data() + tid * k_tile;
        double* OPENLBM_RESTRICT rpi_hat_buf = imex_ws.buf_pi.data() + tid * tile;
        double* OPENLBM_RESTRICT inv_a_T = imex_ws.inv_a_t.data() + tid * inv_stride;
        int* OPENLBM_RESTRICT idx_buf = imex_ws.mode_idx.data() + tid * tile;
        std::vector<double> fb_rhs;
        std::vector<double> fb_sol;

#pragma omp for schedule(dynamic, 1)
        for (int n = T; n >= 1; --n) {
            const double hd_T = hdiff_rate_[n];
            const int total_comp = 2 * n + 1;
            const int fb_idx = lu_data.fallback_idx[static_cast<std::size_t>(n - 1)];

            if (fb_idx >= 0) {
                // Pivoted full (2K+1) x (2K+1) fallback for near/exact-pole eliminated pivots
                if (fb_rhs.size() < dim_sz * tile) {
                    fb_rhs.resize(dim_sz * tile);
                    fb_sol.resize(dim_sz * tile);
                }
                const double* OPENLBM_RESTRICT full_LU =
                    lu_data.full_lu.data() + static_cast<std::size_t>(fb_idx) * dim_sz * dim_sz;
                const int* OPENLBM_RESTRICT full_piv =
                    lu_data.full_piv.data() + static_cast<std::size_t>(fb_idx) * dim_sz;

                for (int pos = 0; pos < total_comp; pos += kImexBatchTile) {
                    const int B = std::min(kImexBatchTile, total_comp - pos);
                    const std::size_t B_sz = static_cast<std::size_t>(B);

                    double* OPENLBM_RESTRICT rpi_row = fb_rhs.data() + (2 * K_sz) * B_sz;
                    for (int b = 0; b < B; ++b) {
                        const int p = pos + b;
                        const int idx = (p == 0) ? n
                                                 : (m_real_offset[(p + 1) >> 1] +
                                                    2 * (n - ((p + 1) >> 1)) + ((p - 1) & 1));
                        idx_buf[b] = idx;
                        rpi_row[b] = r_pi[idx];
                    }

                    for (int k = 0; k < K; ++k) {
                        const std::size_t ku = static_cast<std::size_t>(k);
                        const std::size_t k_off = ku * nmodes_sz;
                        const double* rd_k = r_div + k_off;
                        const double* rt_k = r_T + k_off;
                        double* OPENLBM_RESTRICT rD_k = fb_rhs.data() + ku * B_sz;
                        double* OPENLBM_RESTRICT rT_k = fb_rhs.data() + (K_sz + ku) * B_sz;
                        for (int b = 0; b < B; ++b) {
                            const int idx = idx_buf[b];
                            rD_k[b] = rd_k[idx];
                            rT_k[b] = rt_k[idx];
                        }
                    }

                    detail::dispatch_lu_solve_multi(dim, B, full_LU, full_piv, fb_rhs.data(),
                                                    fb_sol.data());

                    for (int k = 0; k < K; ++k) {
                        const std::size_t ku = static_cast<std::size_t>(k);
                        const std::size_t k_off = ku * nmodes_sz;
                        const double* OPENLBM_RESTRICT D_k = fb_sol.data() + ku * B_sz;
                        const double* OPENLBM_RESTRICT T_k = fb_sol.data() + (K_sz + ku) * B_sz;
                        double* xd_k = x_div + k_off;
                        double* xt_k = x_T + k_off;
                        for (int b = 0; b < B; ++b) {
                            const int idx = idx_buf[b];
                            xd_k[idx] = D_k[b];
                            xt_k[idx] = T_k[b];
                        }
                    }
                    const double* OPENLBM_RESTRICT pi_sol = fb_sol.data() + (2 * K_sz) * B_sz;
                    for (int b = 0; b < B; ++b) {
                        x_pi[idx_buf[b]] = pi_sol[b];
                    }
                }
                continue;
            }

            const double neg_alpha_lam = -alpha * grid_.lap[n]; // +alpha * n*(n+1)/a^2
            const double* OPENLBM_RESTRICT LU =
                lu_data.lu.data() + static_cast<std::size_t>(n - 1) * K_sz * K_sz;
            const int* OPENLBM_RESTRICT piv =
                lu_data.piv.data() + static_cast<std::size_t>(n - 1) * K_sz;

            for (int k = 0; k < K; ++k) {
                inv_a_T[k] = 1.0 / (1.0 + alpha * (cfg_.newtonian_T[k] + hd_T));
            }

            // Tile so m == 0 sits at b = 0 of tile 0 and every m > 0 (Re, Im) pair stays intact
            // within a single tile.
            for (int pos = 0; pos < total_comp;) {
                const bool has_m0 = (pos == 0);
                const int max_tile = has_m0 ? (kImexBatchTile - 1) : kImexBatchTile;
                const int active = std::min(max_tile, total_comp - pos);
                // Pad only the packed work arrays. Independent zero RHS
                // columns never enter the scatter or the mode count.
                constexpr int block = 8;
                static_assert(kImexBatchTile % block == 0);
                const int B = (active + block - 1) / block * block;
                const std::size_t B_sz = static_cast<std::size_t>(B);
                const int b0 = has_m0 ? 1 : 0;
                const int npairs = (active - b0) >> 1;
                const int m_start = has_m0 ? 1 : ((pos + 1) >> 1);

                // Gather pair base indices and scaled r_pi
                if (has_m0) {
                    rpi_hat_buf[0] = inv_a_pi * r_pi[n];
                }
                for (int j = 0; j < npairs; ++j) {
                    const int m = m_start + j;
                    const int idx = m_real_offset[m] + 2 * (n - m);
                    idx_buf[j] = idx;
                    const int b = b0 + 2 * j;
                    rpi_hat_buf[b] = inv_a_pi * r_pi[idx];
                    rpi_hat_buf[b + 1] = inv_a_pi * r_pi[idx + 1];
                }
                std::fill(rpi_hat_buf + active, rpi_hat_buf + B, 0.0);

                // Gather r_div and scaled r_T_hat = inv_a_T * r_T in adjacent (Re, Im) pairs
                for (int k = 0; k < K; ++k) {
                    const std::size_t ku = static_cast<std::size_t>(k);
                    const std::size_t k_off = ku * nmodes_sz;
                    const double inv_at_k = inv_a_T[k];
                    const double* rd_k = r_div + k_off;
                    const double* rt_k = r_T + k_off;
                    double* OPENLBM_RESTRICT rD_k = rD_buf + ku * B_sz;
                    double* OPENLBM_RESTRICT rT_k = rT_hat_buf + ku * B_sz;
                    if (active < B) {
                        std::fill(rD_k + active, rD_k + B, 0.0);
                        std::fill(rT_k + active, rT_k + B, 0.0);
                    }
                    if (has_m0) {
                        rD_k[0] = rd_k[n];
                        rT_k[0] = inv_at_k * rt_k[n];
                    }
                    for (int j = 0; j < npairs; ++j) {
                        const int idx = idx_buf[j];
                        const int b = b0 + 2 * j;
                        rD_k[b] = rd_k[idx];
                        rD_k[b + 1] = rd_k[idx + 1];
                        rT_k[b] = inv_at_k * rt_k[idx];
                        rT_k[b + 1] = inv_at_k * rt_k[idx + 1];
                    }
                }

                // Form reduced divergence RHS:
                // rD_tilde[k, b] = rD[k, b] + neg_alpha_lam * (sum_m G[k, m]*rT_hat[m, b] +
                // r_gas*T0[k]*rpi_hat[b])
                detail::dispatch_add_hydrostatic_tile(grid_, B, neg_alpha_lam, T0, rpi_hat_buf,
                                                      rT_hat_buf, rD_buf);

                // Solve S_n * D_sol = rD_tilde for all B right-hand sides
                detail::dispatch_lu_solve_multi(K, B, LU, piv, rD_buf, D_sol_buf);

                // O(K) C_gw back-substitution for T and pi fused with x_div, x_T, x_pi scatters
                detail::dispatch_backsub_cgw_and_scatter_tile(
                    grid_, B, n, has_m0, npairs, idx_buf, alpha, alpha_inv_a_pi, T0, inv_a_T,
                    D_sol_buf, rT_hat_buf, rpi_hat_buf, x_div, x_T, x_pi);

                pos += active;
            }
        }
    }
}

std::size_t LinearOperator::memory_bytes() const noexcept {
    auto vbytes = [](const auto& v) {
        return v.capacity() * sizeof(typename std::decay_t<decltype(v)>::value_type);
    };
    std::size_t bytes = sizeof(*this) + vbytes(hdiff_rate_) + vbytes(hdiff_rate_mom_) +
                        vbytes(C_gw_) + vbytes(cor_minus_) + vbytes(cor_plus_) + vbytes(cor_beta_) +
                        bs_cache_.memory_bytes();
    try {
        std::shared_ptr<const BtdTable> btd;
        std::shared_ptr<const detail::ZonalPreconditioner> zonal;
        {
            std::lock_guard<std::mutex> lock(btd_mutex_);
            btd = btd_table_;
            zonal = zonal_precond_;
        }
        if (btd) {
            bytes += sizeof(BtdTable) + vbytes(btd->idx) + vbytes(btd->lu) + vbytes(btd->piv) +
                     vbytes(btd->sub) + vbytes(btd->sup);
        }
        if (zonal) {
            bytes += zonal->memory_bytes();
        }
    } catch (...) {
        // noexcept guarantee: ignore lock errors if any
    }
    try {
        std::lock_guard<std::mutex> lock(scratch_pool_mutex_);
        bytes += vbytes(scratch_pool_) + leased_scratch_bytes_;
        for (const auto& scratch : scratch_pool_) {
            if (scratch) {
                bytes += scratch->memory_bytes();
            }
        }
        if (krylov_pool_) {
            bytes += krylov_pool_->memory_bytes();
        }
    } catch (...) {
        // noexcept guarantee: ignore lock errors if any
    }
    try {
        std::shared_ptr<const ImexLuCache> lu_cache;
        {
            std::lock_guard<std::mutex> lock(imex_lu_mutex_);
            lu_cache = imex_lu_cache_;
        }
        if (lu_cache) {
            bytes += sizeof(ImexLuCache) + vbytes(lu_cache->lu) + vbytes(lu_cache->piv) +
                     vbytes(lu_cache->fallback_idx) + vbytes(lu_cache->full_lu) +
                     vbytes(lu_cache->full_piv);
        }
    } catch (...) {
        // noexcept guarantee: ignore lock errors if any
    }
    try {
        std::lock_guard<std::mutex> ws_lock(imex_ws_mutex_);
        bytes += imex_ws_pool_.capacity() * sizeof(ImexWorkspace);
        for (const auto& ws : imex_ws_pool_) {
            bytes += vbytes(ws.buf_d) + vbytes(ws.buf_t) + vbytes(ws.buf_aux) + vbytes(ws.buf_pi) +
                     vbytes(ws.inv_a_t) + vbytes(ws.mode_idx);
        }
    } catch (...) {
        // Keep memory_bytes() noexcept even if mutex lock fails
    }
    try {
        std::lock_guard<std::mutex> lock(precond_ws_pool_mutex_);
        bytes += vbytes(precond_ws_pool_);
        for (const auto& ws_ptr : precond_ws_pool_) {
            if (!ws_ptr || !ws_ptr->allocated) continue;
            bytes += sizeof(PrecondWorkspace) + vbytes(ws_ptr->threads);
            for (const auto& tws : ws_ptr->threads) {
                bytes += vbytes(tws.y_chain) + vbytes(tws.tmp_x) + vbytes(tws.rhs) +
                         vbytes(tws.n_list) + vbytes(tws.zonal);
            }
        }
    } catch (...) {
        // Ignore mutex error to preserve noexcept guarantee
    }
    return bytes;
}

} // namespace openlbm
