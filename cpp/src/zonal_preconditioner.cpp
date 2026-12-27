#include "baseline_isa_guard.hpp"

#include "zonal_preconditioner.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(OPENLBM_WHEEL_C_ABI_ONLY)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "damping_floor.hpp"
#include "flush_denormals.hpp"
#include "openlbm/portability.hpp"
#include "split_complex_dense.hpp"
#include "zonal_preconditioner_kernels.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace openlbm::detail {

namespace {

inline std::size_t usz(int v) noexcept {
    return static_cast<std::size_t>(v);
}

// First total wavenumber of m that is not covered by the dense Schur block.
inline int tail_start(int m, int n_schur) noexcept {
    return (m <= n_schur) ? n_schur + 1 : m;
}

bool equals_ignore_case(const char* a, const char* b) noexcept {
    while (*a != '\0' && *b != '\0') {
        const unsigned char ca = static_cast<unsigned char>(*a++);
        const unsigned char cb = static_cast<unsigned char>(*b++);
        if (std::tolower(ca) != std::tolower(cb)) {
            return false;
        }
    }
    return *a == '\0' && *b == '\0';
}

} // namespace

struct ZonalPreconditioner::BuildInput {
    const SpectralTransform& spec;
    const Config& cfg;
    BasicStateView bs;
    Couplings op;
    // Zonal-mean u / (a cos phi) and meridional gradients of absolute vorticity and
    // temperature divided by a cos phi [K * nlat]; column mean of the first [nlat].
    std::vector<double> omega_z, beta_eff, dTdy_eff, omega_z_mean;
};

struct ZonalPreconditioner::BuildScratch {
    std::vector<double> proj_omega, proj_beta, proj_dTdy; // [Nm * Nm]
    std::vector<double> lu, inv_v, inv_T;                 // split complex, inv_T for all levels
    std::vector<double> coupled;                          // split complex work matrix
    std::vector<double> baroc, div_entry;                 // split complex for all levels
    std::vector<double> work;
    std::vector<double> row_scale, col_scale;
    std::vector<double> coef;
    std::vector<double> blk_diag, blk_upper, blk_lower, blk_prev_lower, blk_seam, blk_tmp;
    std::vector<int> perm;
};

// Calls visit(m, parity, block, floats) for every tail group in storage order; the offsets of
// block are relative to its own first float.
template <typename Visit>
void ZonalPreconditioner::for_each_tail_block(int T, int B, int n_schur, Visit&& visit) {
    for (int m = 1; m <= T; ++m) {
        for (int parity = 0; parity < 2; ++parity) {
            const int n0 = tail_start(m, n_schur) + parity;
            const int len = (n0 <= T) ? (T - n0) / 2 + 1 : 0;
            for (int i = 0; i < len; i += 2) {
                TailBlock b;
                b.n0 = n0 + 2 * i;
                b.count = std::min(2, len - i);
                b.next_count = std::clamp(len - i - 2, 0, 2);
                b.prev_count = (i > 0) ? 2 : ((m <= n_schur) ? std::min(2, (n0 - m) / 2) : 0);
                const int dim = b.count * B;
                const int prev = b.prev_count * B;
                b.inv = 0;
                b.upper = b.inv + split_size(dim, dim);
                b.lower = b.upper + split_size(dim, b.next_count * B);
                b.seam = b.lower + split_size(dim, prev);
                visit(m, parity, b, b.seam + ((i == 0) ? split_size(prev, dim) : 0));
            }
        }
    }
}

bool ZonalPreconditioner::use_fp16_schur_from_env() noexcept {
    const char* env_val = nullptr;
#if defined(OPENLBM_WHEEL_C_ABI_ONLY)
    constexpr DWORD env_capacity = 64;
    wchar_t wide_buf[env_capacity] = {};
    char env_buf[env_capacity] = {};
    const DWORD env_len =
        GetEnvironmentVariableW(L"OPENLBM_SCHUR_PRECISION", wide_buf, env_capacity);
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
    if (getenv_s(&env_len, env_buf, sizeof(env_buf), "OPENLBM_SCHUR_PRECISION") == 0 &&
        env_len > 1) {
        env_val = env_buf;
    }
#else
    env_val = std::getenv("OPENLBM_SCHUR_PRECISION");
#endif
    if (env_val != nullptr && equals_ignore_case(env_val, "fp32")) {
        return false;
    }
    return true;
}

std::size_t ZonalPreconditioner::table_bytes(const Grid& grid, int schur_cutoff,
                                             bool use_fp16) noexcept {
    const int K = grid.nlev;
    const int B = K + 1;
    const int T = grid.T;
    const int n_schur = std::clamp(schur_cutoff, 0, T);
    std::size_t floats =
        grid.lap.size() + grid.hydro_G.size() + usz(K) * usz(K) + 2 * usz(grid.ncomplex);
    std::size_t fp16s = 0;
    std::size_t ints = usz(2 * T + 1);
    for (int m = 1; m <= T; ++m) {
        const int Nm = T - m + 1;
        floats += 5 * usz(K) * usz(split_ld(Nm)) * usz(Nm);
        const int dim = (m <= n_schur) ? B * (n_schur - m + 1) : 0;
        if (use_fp16) {
            fp16s += split_lu_fp16_panel_size(dim);
            floats += split_lu_fp16_diag_size(dim) + 4 * usz(dim);
        } else {
            floats += split_size(dim, dim) + 2 * usz(dim);
        }
        ints += usz(dim);
    }
    std::size_t blocks = 0;
    for_each_tail_block(T, B, n_schur, [&](int, int, const TailBlock&, std::size_t size) {
        floats += size;
        ++blocks;
    });
    const std::size_t offset_vecs = use_fp16 ? 4u : 3u;
    return floats * sizeof(float) + fp16s * sizeof(std::uint16_t) + ints * sizeof(int) +
           blocks * sizeof(TailBlock) + offset_vecs * usz(T + 2) * sizeof(std::size_t);
}

std::size_t ZonalPreconditioner::table_bytes(const Grid& grid, int schur_cutoff) noexcept {
    return table_bytes(grid, schur_cutoff, use_fp16_schur_from_env());
}

int ZonalPreconditioner::cutoff_for_budget(const Grid& grid, int max_cutoff,
                                           std::size_t max_bytes) noexcept {
    // The size is not monotonic for small cutoffs, where the dense block only replaces tail groups
    int cutoff = std::min(max_cutoff, grid.T);
    while (cutoff >= 0 && table_bytes(grid, cutoff) > max_bytes)
        --cutoff;
    return cutoff;
}

struct ZonalPreconditioner::LevelTables {
    // Couplings in single precision, by complex mode index and level pair
    std::vector<float> lap, cor_minus, cor_plus, hydro_G, C_gw;

    // Per (m, level): L_vor^{-1}, L_T^{-1} (split complex) and Im of the vor -> T coupling
    std::vector<std::size_t> level_offset; // per m, in units of ld * Nm floats
    UninitFloatBuffer vor_inv, temp_inv, vor_to_temp;
};

struct ZonalPreconditioner::CutoffChangePlan {
    std::shared_ptr<ZonalPreconditioner> next_zonal;
    BuildInput in;
    std::unique_ptr<SpectralTransform::TeamScratchLease> lease;
    std::vector<BuildScratch> scratch;
    DenseScratchPool dense_pool;
    LuFloatScratchPool lu_float_pool;

    CutoffChangePlan(std::shared_ptr<ZonalPreconditioner> next_in, const SpectralTransform& spec,
                     const Config& cfg, const BasicStateView& bs, const Couplings& op)
        : next_zonal(std::move(next_in)), in{spec, cfg, bs, op, {}, {}, {}, {}} {}
};

void ZonalPreconditioner::CutoffChangePlanDeleter::operator()(CutoffChangePlan* p) const noexcept {
    delete p;
}

namespace {

int choose_build_threads(int K, int B, int T, int n_schur, int cfg_num_threads) noexcept {
    const int team = SpectralTransform::active_team_size(T, cfg_num_threads);
    return choose_zonal_build_threads(team, K, B, T, n_schur);
}

} // namespace

void ZonalPreconditioner::init_build_scratch(std::vector<BuildScratch>& scratch,
                                             DenseScratchPool& dense_pool,
                                             LuFloatScratchPool& lu_float_pool, int K, int B, int T,
                                             int n_schur, bool use_fp16_schur) {
    const std::size_t dim_max = usz(B) * usz(n_schur);
    const std::size_t ld = usz(split_ld(T));
    const std::size_t level_mat = 2 * ld * usz(T);
    const std::size_t blk = (n_schur < T) ? split_size(2 * B, 2 * B) : 0;
    for (auto& sc : scratch) {
        sc.proj_omega.resize(usz(T) * usz(T));
        sc.proj_beta.resize(usz(T) * usz(T));
        sc.proj_dTdy.resize(usz(T) * usz(T));
        sc.lu.resize(level_mat);
        sc.inv_v.resize(level_mat);
        sc.coupled.resize(level_mat);
        sc.inv_T.resize(usz(K) * level_mat);
        sc.baroc.resize(usz(K) * level_mat);
        sc.div_entry.resize(usz(K) * level_mat);
        sc.work.resize(std::max(4 * ld, 4 * usz(split_ld(2 * B))));
        sc.coef.resize(usz(K) * usz(K));
        sc.perm.resize(usz(std::max(T, 2 * B)));
        sc.row_scale.resize(dim_max);
        sc.col_scale.resize(dim_max);
        for (auto* v : {&sc.blk_diag, &sc.blk_upper, &sc.blk_lower, &sc.blk_prev_lower,
                        &sc.blk_seam, &sc.blk_tmp}) {
            v->resize(blk);
        }
    }
    const int nthreads = static_cast<int>(scratch.size());
    const int pool_slots = use_fp16_schur ? ((n_schur > 0 && nthreads > 0) ? 1 : 0)
                                          : choose_dense_pool_slots(nthreads, B, n_schur);
    dense_pool.allocate(pool_slots, B, n_schur);
    if (use_fp16_schur) {
        const int lu_slots = choose_lu_float_pool_slots(nthreads, B, n_schur);
        lu_float_pool.allocate(lu_slots, B, n_schur);
    } else {
        lu_float_pool.allocate(0, B, 0);
    }
}

ZonalPreconditioner::ZonalPreconditioner(CutoffStageTag, const Grid& grid,
                                         std::shared_ptr<const LevelTables> level_tables,
                                         int schur_cutoff, bool use_fp16_schur)
    : grid_(grid), K_(grid.nlev), B_(grid.nlev + 1), T_(grid.T),
      n_schur_(std::clamp(schur_cutoff, 0, grid.T)), use_fp16_schur_(use_fp16_schur),
      level_tables_(std::move(level_tables)) {
    schur_offset_.assign(usz(T_ + 2), 0);
    scale_offset_.assign(usz(T_ + 2), 0);
    if (use_fp16_schur_) {
        schur_diag_offset_.assign(usz(T_ + 2), 0);
    }
    for (int m = 1; m <= T_; ++m) {
        const int dim = (m <= n_schur_) ? B_ * (n_schur_ - m + 1) : 0;
        if (use_fp16_schur_) {
            schur_offset_[usz(m + 1)] = schur_offset_[usz(m)] + split_lu_fp16_panel_size(dim);
            schur_diag_offset_[usz(m + 1)] =
                schur_diag_offset_[usz(m)] + split_lu_fp16_diag_size(dim);
        } else {
            schur_offset_[usz(m + 1)] = schur_offset_[usz(m)] + split_size(dim, dim);
        }
        scale_offset_[usz(m + 1)] = scale_offset_[usz(m)] + usz(dim);
    }
    schur_row_.assign(scale_offset_[usz(T_ + 1)], 1.0f);
    schur_col_.assign(scale_offset_[usz(T_ + 1)], 1.0f);
    schur_perm_.assign(scale_offset_[usz(T_ + 1)], 0);
    std::size_t cutoff_schur_floats = 0;
    if (use_fp16_schur_) {
        schur_scale_base_ = schur_diag_offset_[usz(T_ + 1)];
        cutoff_schur_floats = schur_scale_base_ + 2 * scale_offset_[usz(T_ + 1)];
        schur_fp16_.allocate(schur_offset_[usz(T_ + 1)]);
    } else {
        schur_scale_base_ = 0;
        cutoff_schur_floats = schur_offset_[usz(T_ + 1)];
    }
    layout_cutoff_mat_into(T_, B_, n_schur_, cutoff_schur_floats, tail_offset_, tail_, cutoff_mat_);
}

ZonalPreconditioner::ZonalPreconditioner(const Grid& grid, const SpectralTransform& spec,
                                         const Config& cfg, const BasicStateView& bs,
                                         const Couplings& op, int schur_cutoff)
    : grid_(grid), K_(grid.nlev), B_(grid.nlev + 1), T_(grid.T),
      n_schur_(std::clamp(schur_cutoff, 0, grid.T)), use_fp16_schur_(use_fp16_schur_from_env()) {
    BuildInput in{spec, cfg, bs, op, {}, {}, {}, {}};
    build_zonal_profiles(spec, in);

    const auto to_float = [](const std::vector<double>& src) {
        std::vector<float> dst(src.size());
        std::transform(src.begin(), src.end(), dst.begin(),
                       [](double v) { return static_cast<float>(v); });
        return dst;
    };
    auto levels = std::make_shared<LevelTables>();
    levels->lap = to_float(grid.lap);
    levels->hydro_G = to_float(grid.hydro_G);
    levels->C_gw = to_float(op.C_gw);
    levels->cor_minus = to_float(op.cor_minus);
    levels->cor_plus = to_float(op.cor_plus);

    levels->level_offset.assign(usz(T_ + 2), 0);
    schur_offset_.assign(usz(T_ + 2), 0);
    scale_offset_.assign(usz(T_ + 2), 0);
    if (use_fp16_schur_) {
        schur_diag_offset_.assign(usz(T_ + 2), 0);
    }
    for (int m = 1; m <= T_; ++m) {
        const int Nm = T_ - m + 1;
        const int dim = (m <= n_schur_) ? B_ * (n_schur_ - m + 1) : 0;
        levels->level_offset[usz(m + 1)] =
            levels->level_offset[usz(m)] + usz(K_) * usz(split_ld(Nm)) * usz(Nm);
        if (use_fp16_schur_) {
            schur_offset_[usz(m + 1)] = schur_offset_[usz(m)] + split_lu_fp16_panel_size(dim);
            schur_diag_offset_[usz(m + 1)] =
                schur_diag_offset_[usz(m)] + split_lu_fp16_diag_size(dim);
        } else {
            schur_offset_[usz(m + 1)] = schur_offset_[usz(m)] + split_size(dim, dim);
        }
        scale_offset_[usz(m + 1)] = scale_offset_[usz(m)] + usz(dim);
    }
    const std::size_t level_total = levels->level_offset[usz(T_ + 1)];
    levels->vor_inv.allocate(2 * level_total);
    levels->temp_inv.allocate(2 * level_total);
    levels->vor_to_temp.allocate(level_total);
    level_tables_ = levels;

    schur_row_.assign(scale_offset_[usz(T_ + 1)], 1.0f);
    schur_col_.assign(scale_offset_[usz(T_ + 1)], 1.0f);
    schur_perm_.assign(scale_offset_[usz(T_ + 1)], 0);
    std::size_t cutoff_schur_floats = 0;
    if (use_fp16_schur_) {
        schur_scale_base_ = schur_diag_offset_[usz(T_ + 1)];
        cutoff_schur_floats = schur_scale_base_ + 2 * scale_offset_[usz(T_ + 1)];
        schur_fp16_.allocate(schur_offset_[usz(T_ + 1)]);
    } else {
        schur_scale_base_ = 0;
        cutoff_schur_floats = schur_offset_[usz(T_ + 1)];
    }
    layout_cutoff_mat_into(T_, B_, n_schur_, cutoff_schur_floats, tail_offset_, tail_, cutoff_mat_);

    const int nthreads = choose_build_threads(K_, B_, T_, n_schur_, cfg.num_threads);
    SpectralTransform::TeamScratchLease lease(spec, nthreads);
    std::vector<BuildScratch> scratch(usz(nthreads));
    DenseScratchPool dense_pool;
    LuFloatScratchPool lu_float_pool;
    init_build_scratch(scratch, dense_pool, lu_float_pool, K_, B_, T_, n_schur_, use_fp16_schur_);
    run_build_loop(in, lease, scratch, dense_pool, lu_float_pool, levels.get());
}

ZonalPreconditioner::CutoffChangePlanPtr
ZonalPreconditioner::prepare_cutoff_change(const SpectralTransform& spec, const Config& cfg,
                                           const BasicStateView& bs, const Couplings& op,
                                           int schur_cutoff) const {
    const int clamped = std::clamp(schur_cutoff, 0, T_);
    std::shared_ptr<ZonalPreconditioner> next_zonal(
        new ZonalPreconditioner(CutoffStageTag{}, grid_, level_tables_, clamped, use_fp16_schur_));
    CutoffChangePlanPtr plan(new CutoffChangePlan(std::move(next_zonal), spec, cfg, bs, op));
    // Compute zonal profiles before acquiring plan->lease so spec does not allocate a second
    // team of worker scratches.
    build_zonal_profiles(spec, plan->in);

    const int nthreads = choose_build_threads(K_, B_, T_, clamped, cfg.num_threads);
    plan->lease = std::make_unique<SpectralTransform::TeamScratchLease>(spec, nthreads);
    plan->scratch.resize(usz(nthreads));
    // Every buffer is sized here so finish_cutoff_change() is strictly noexcept / zero-allocation.
    init_build_scratch(plan->scratch, plan->dense_pool, plan->lu_float_pool, K_, B_, T_, clamped,
                       use_fp16_schur_);
    return plan;
}

std::shared_ptr<const ZonalPreconditioner>
ZonalPreconditioner::finish_cutoff_change(CutoffChangePlanPtr plan) noexcept {
    plan->next_zonal->run_build_loop(plan->in, *plan->lease, plan->scratch, plan->dense_pool,
                                     plan->lu_float_pool, /*writable_levels=*/nullptr);
    return std::shared_ptr<const ZonalPreconditioner>(std::move(plan->next_zonal));
}

void ZonalPreconditioner::run_build_loop(const BuildInput& in,
                                         SpectralTransform::TeamScratchLease& lease,
                                         std::vector<BuildScratch>& scratch,
                                         DenseScratchPool& dense_pool,
                                         LuFloatScratchPool& lu_float_pool,
                                         LevelTables* writable_levels) noexcept {
    const int nthreads = static_cast<int>(scratch.size());
    const bool interleave_slot3 =
        use_fp16_schur_ && lu_float_pool.slots.size() >= 4 && n_schur_ >= 8;
    const int split = interleave_slot3 ? (n_schur_ - lu_float_slot_n(3, n_schur_)) : 0;
    const int pairs = interleave_slot3 ? std::min(split / 3, T_ - split) : 0;
    const int rem_large = split - 3 * pairs;
    auto schedule_m = [=](int idx) noexcept -> int {
        if (!interleave_slot3) return idx + 1;
        if (idx < 4 * pairs) {
            const int g = idx / 4;
            const int r = idx % 4;
            return (r < 3) ? (3 * g + r + 1) : (split + 1 + g);
        }
        const int rem = idx - 4 * pairs;
        if (rem < rem_large) return 3 * pairs + rem + 1;
        return split + 1 + pairs + (rem - rem_large);
    };
// Dense factorizations dominate and shrink quickly with m, so large m-blocks go first.
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
    {
        SpectralTransform::ScopedWorkerScratch worker_scratch(lease);
        const ScopedFlushDenormals flush_denormals;
#ifdef _OPENMP
        const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
#pragma omp for schedule(dynamic, 1)
        for (int idx = 0; idx < T_; ++idx) {
            const int m = schedule_m(idx);
            build_wavenumber(m, in, scratch[usz(tid)], dense_pool, lu_float_pool, writable_levels);
        }
    }
}

void ZonalPreconditioner::build_zonal_profiles(const SpectralTransform& spec,
                                               BuildInput& in) const {
    const int nlat = grid_.nlat;
    const int nlon = grid_.nlon;
    const std::size_t n2d = usz(nlat) * usz(nlon);
    const std::size_t nm = usz(grid_.nmodes);
    in.omega_z.assign(usz(K_) * usz(nlat), 0.0);
    in.beta_eff.assign(usz(K_) * usz(nlat), 0.0);
    in.dTdy_eff.assign(usz(K_) * usz(nlat), 0.0);
    in.omega_z_mean.assign(usz(nlat), 0.0);

    const int nthreads = SpectralTransform::active_team_size(K_, in.cfg.num_threads);
    SpectralTransform::TeamScratchLease lease(spec, nthreads);
    std::vector<double> coeff_all(usz(nthreads) * nm);
    std::vector<double> field_all(usz(nthreads) * n2d);
    std::vector<double> deta_all(usz(nthreads) * n2d);
    std::vector<double> dT_all(usz(nthreads) * n2d);

#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
    {
        SpectralTransform::ScopedWorkerScratch worker_scratch(lease);
#ifdef _OPENMP
        const std::size_t tid = (nthreads > 1) ? usz(omp_get_thread_num()) : 0;
#else
        const std::size_t tid = 0;
#endif
        double* coeff = coeff_all.data() + tid * nm;
        double* field = field_all.data() + tid * n2d;
        double* deta_dy = deta_all.data() + tid * n2d;
        double* dT_dy = dT_all.data() + tid * n2d;

        const std::size_t tile_size = in.bs.tile_size;
        const std::size_t ntiles = in.bs.ntiles;
        const std::size_t level_tile_stride = 7 * tile_size;
        const std::size_t tile_stride = usz(K_) * level_tile_stride;
        auto unpack_field = [&](int p, std::size_t field_idx, double* dst) noexcept {
            const std::size_t level_field_off = usz(p) * level_tile_stride + field_idx * tile_size;
            for (std::size_t tile = 0; tile < ntiles; ++tile) {
                const std::size_t i0 = tile * tile_size;
                const std::size_t len = std::min(tile_size, n2d - i0);
                std::memcpy(dst + i0, in.bs.packed + tile * tile_stride + level_field_off,
                            len * sizeof(double));
            }
        };

#pragma omp for schedule(static)
        for (int p = 0; p < K_; ++p) {
            const int k = grid_.top_to_bot[usz(p)];
            unpack_field(p, 2, field); // abs_vor
            spec.g2s_2d(field, coeff);
            spec.grad_2d(coeff, nullptr, deta_dy);
            unpack_field(p, 4, field); // T
            spec.g2s_2d(field, coeff);
            spec.grad_2d(coeff, nullptr, dT_dy);
            unpack_field(p, 0, field); // u
            for (int j = 0; j < nlat; ++j) {
                const std::size_t row = usz(j) * usz(nlon);
                double usum = 0.0, esum = 0.0, tsum = 0.0;
                for (int i = 0; i < nlon; ++i) {
                    usum += field[row + usz(i)];
                    esum += deta_dy[row + usz(i)];
                    tsum += dT_dy[row + usz(i)];
                }
                const double scale = 1.0 / (grid_.radius * grid_.coslat[usz(j)] * nlon);
                const std::size_t out = usz(k) * usz(nlat) + usz(j);
                in.omega_z[out] = usum * scale;
                in.beta_eff[out] = esum * scale;
                in.dTdy_eff[out] = tsum * scale;
            }
        }
    }
    for (int k = 0; k < K_; ++k) {
        for (int j = 0; j < nlat; ++j) {
            in.omega_z_mean[usz(j)] +=
                grid_.dsigma[usz(k)] * in.omega_z[usz(k) * usz(nlat) + usz(j)];
        }
    }
}

void ZonalPreconditioner::layout_cutoff_mat_into(int T, int B, int n_schur,
                                                 std::size_t schur_floats,
                                                 std::vector<int>& tail_offset,
                                                 std::vector<TailBlock>& tail,
                                                 UninitFloatBuffer& cutoff_mat) {
    std::vector<int> count(usz(2 * T), 0);
    std::size_t blocks = 0;
    for_each_tail_block(T, B, n_schur, [&](int m, int parity, const TailBlock&, std::size_t) {
        ++count[usz(2 * (m - 1) + parity)];
        ++blocks;
    });
    tail_offset.assign(usz(2 * T + 1), 0);
    for (std::size_t c = 0; c < count.size(); ++c)
        tail_offset[c + 1] = tail_offset[c] + count[c];

    tail.clear();
    tail.reserve(blocks);
    std::size_t total = schur_floats;
    for_each_tail_block(T, B, n_schur, [&](int, int, TailBlock b, std::size_t size) {
        b.inv += total;
        b.upper += total;
        b.lower += total;
        b.seam += total;
        total += size;
        tail.push_back(b);
    });
    cutoff_mat.allocate(total);
}

void ZonalPreconditioner::build_wavenumber(int m, const BuildInput& in, BuildScratch& sc,
                                           DenseScratchPool& dense_pool,
                                           LuFloatScratchPool& lu_float_pool,
                                           LevelTables* writable_levels) noexcept {
    const ZonalBuildKernelContext ctx{
        grid_,
        in.spec,
        K_,
        B_,
        T_,
        n_schur_,
        use_fp16_schur_,
        in.omega_z.data(),
        in.beta_eff.data(),
        in.dTdy_eff.data(),
        in.omega_z_mean.data(),
        in.bs.T0.data(),
        in.cfg.rayleigh_vor.data(),
        in.cfg.rayleigh_div.data(),
        in.cfg.newtonian_T.data(),
        in.cfg.pi_damping,
        in.op.hdiff_rate.data(),
        in.op.hdiff_rate_mom.data(),
        in.op.C_gw.data(),
        in.op.cor_minus.data(),
        in.op.cor_plus.data(),
        in.op.cor_beta.data(),
        level_tables_->level_offset.data(),
        schur_offset_.data(),
        use_fp16_schur_ ? schur_diag_offset_.data() : nullptr,
        scale_offset_.data(),
        tail_offset_.data(),
        tail_.data(),
        writable_levels ? writable_levels->vor_inv.data() : nullptr,
        writable_levels ? writable_levels->temp_inv.data() : nullptr,
        writable_levels ? writable_levels->vor_to_temp.data() : nullptr,
        use_fp16_schur_ ? nullptr : cutoff_mat_.data(),
        use_fp16_schur_ ? schur_fp16_.data() : nullptr,
        use_fp16_schur_ ? cutoff_mat_.data() : nullptr,
        use_fp16_schur_ ? (cutoff_mat_.data() + schur_scale_base_) : nullptr,
        schur_row_.data(),
        schur_col_.data(),
        schur_perm_.data(),
        cutoff_mat_.data(),
    };
    const ZonalBuildScratchView sc_view{
        sc.proj_omega.data(),
        sc.proj_beta.data(),
        sc.proj_dTdy.data(),
        sc.lu.data(),
        sc.inv_v.data(),
        sc.inv_T.data(),
        sc.coupled.data(),
        sc.baroc.data(),
        sc.div_entry.data(),
        sc.work.data(),
        &dense_pool,
        &DenseScratchPool::acquire_hook,
        &DenseScratchPool::release_hook,
        &lu_float_pool,
        &LuFloatScratchPool::acquire_hook,
        &LuFloatScratchPool::release_hook,
        sc.row_scale.data(),
        sc.col_scale.data(),
        sc.coef.data(),
        sc.blk_diag.data(),
        sc.blk_upper.data(),
        sc.blk_lower.data(),
        sc.blk_prev_lower.data(),
        sc.blk_seam.data(),
        sc.blk_tmp.data(),
        sc.perm.data(),
    };
    dispatch_zonal_build_wavenumber(m, ctx, sc_view);
}

std::size_t ZonalPreconditioner::scratch_size_for(const Grid& grid, int schur_cutoff) noexcept {
    const int K = grid.nlev;
    const int B = K + 1;
    const int T = grid.T;
    const int n_schur = std::clamp(schur_cutoff, 0, T);
    const std::size_t ld = usz(split_ld(T));
    const std::size_t dense = usz(split_ld(B * std::max(1, n_schur)));
    const std::size_t group = 2 * usz(split_ld(2 * B));
    // vor, T, their right-hand sides, div (K levels each), pi, level work, dense rhs and
    // work, one vector per tail group of both parities plus two group work vectors
    return usz(5 * K + 2) * 2 * ld + 4 * dense + usz(2 * (T / 4 + 2) + 2) * group;
}

std::size_t ZonalPreconditioner::scratch_size() const noexcept {
    return scratch_size_for(grid_, n_schur_);
}

void ZonalPreconditioner::apply(int m, const double* r, double* z, float* scratch) const noexcept {
    const LevelTables& lv = *level_tables_;
    const ZonalApplyKernelContext ctx{
        K_,
        B_,
        T_,
        n_schur_,
        use_fp16_schur_,
        grid_.nmodes,
        grid_.real_idx(m, m),
        grid_.complex_idx(m, m),
        lv.lap.data(),
        lv.cor_minus.data(),
        lv.cor_plus.data(),
        lv.hydro_G.data(),
        lv.C_gw.data(),
        lv.level_offset.data(),
        lv.vor_inv.data(),
        lv.temp_inv.data(),
        lv.vor_to_temp.data(),
        schur_offset_.data(),
        use_fp16_schur_ ? schur_diag_offset_.data() : nullptr,
        scale_offset_.data(),
        use_fp16_schur_ ? nullptr : cutoff_mat_.data(),
        use_fp16_schur_ ? schur_fp16_.data() : nullptr,
        use_fp16_schur_ ? cutoff_mat_.data() : nullptr,
        use_fp16_schur_ ? (cutoff_mat_.data() + schur_scale_base_) : nullptr,
        schur_row_.data(),
        schur_col_.data(),
        schur_perm_.data(),
        tail_offset_.data(),
        tail_.data(),
        cutoff_mat_.data(),
    };
    dispatch_zonal_apply(m, ctx, r, z, scratch);
}

std::size_t ZonalPreconditioner::memory_bytes() const noexcept {
    const auto bytes = [](const auto& v) {
        return v.capacity() * sizeof(typename std::decay_t<decltype(v)>::value_type);
    };
    const LevelTables& lv = *level_tables_;
    return sizeof(*this) + sizeof(LevelTables) + bytes(lv.lap) + bytes(lv.cor_minus) +
           bytes(lv.cor_plus) + bytes(lv.hydro_G) + bytes(lv.C_gw) + bytes(lv.level_offset) +
           bytes(lv.vor_inv) + bytes(lv.temp_inv) + bytes(lv.vor_to_temp) + bytes(schur_offset_) +
           bytes(schur_diag_offset_) + bytes(scale_offset_) + bytes(schur_row_) +
           bytes(schur_col_) + bytes(schur_perm_) + bytes(tail_offset_) + bytes(tail_) +
           bytes(cutoff_mat_) + bytes(schur_fp16_);
}

} // namespace openlbm::detail
