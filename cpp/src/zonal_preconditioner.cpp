#include "baseline_isa_guard.hpp"

#include "zonal_preconditioner.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>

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

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif
#endif

namespace openlbm::detail {

namespace {

inline std::size_t usz(int v) noexcept {
    return static_cast<std::size_t>(v);
}

// Limit for the dense double-precision work matrices of all build threads together.
constexpr std::size_t kMaxBuildScratchBytes = std::size_t{256} << 20;

#if defined(__unix__) || defined(__APPLE__)
// Large float tables (>= 1 MiB) are mapped directly via anonymous mmap so releasing them
// returns physical pages to the OS immediately rather than pinning holes in the glibc brk heap
// once glibc raises its dynamic mmap_threshold.
constexpr std::size_t kMmapThresholdBytes = std::size_t{1} << 20;
#endif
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

inline std::size_t schur_matrix_bytes(int dim, bool use_fp16) noexcept {
    return use_fp16 ? split_lu_fp16_bytes(dim) : (split_size(dim, dim) * sizeof(float));
}

} // namespace

bool ZonalPreconditioner::use_fp16_schur_precision() noexcept {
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
        if (ascii) {
            env_val = env_buf;
        }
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
    if (env_val == nullptr || env_val[0] == '\0') {
        return true;
    }
    if (equals_ignore_case(env_val, "fp32") || equals_ignore_case(env_val, "float") ||
        equals_ignore_case(env_val, "float32") || equals_ignore_case(env_val, "32")) {
        return false;
    }
    return true;
}

void ZonalPreconditioner::UninitFloatBuffer::allocate(std::size_t n) {
    if (n == 0) {
        reset();
        return;
    }
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw std::bad_alloc();
    }
    float* next = nullptr;
#if defined(__unix__) || defined(__APPLE__)
    const std::size_t bytes = n * sizeof(float);
    if (bytes >= kMmapThresholdBytes) {
        void* p =
            ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            throw std::bad_alloc();
        }
        next = static_cast<float*>(p);
    } else
#endif
    {
        next = new float[n];
    }
    reset();
    ptr = next;
    count = n;
}

void ZonalPreconditioner::UninitFloatBuffer::reset() noexcept {
    if (ptr != nullptr) {
#if defined(__unix__) || defined(__APPLE__)
        const std::size_t bytes = count * sizeof(float);
        if (bytes >= kMmapThresholdBytes) {
            ::munmap(ptr, bytes);
        } else
#endif
        {
            delete[] ptr;
        }
        ptr = nullptr;
        count = 0;
    }
}

void ZonalPreconditioner::UninitByteBuffer::allocate(std::size_t bytes) {
    if (bytes == 0) {
        reset();
        return;
    }
    unsigned char* next = nullptr;
#if defined(__unix__) || defined(__APPLE__)
    if (bytes >= kMmapThresholdBytes) {
        void* p =
            ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            throw std::bad_alloc();
        }
        next = static_cast<unsigned char*>(p);
    } else
#endif
    {
        next = new unsigned char[bytes];
    }
    reset();
    ptr = next;
    count = bytes;
}

void ZonalPreconditioner::UninitByteBuffer::reset() noexcept {
    if (ptr != nullptr) {
#if defined(__unix__) || defined(__APPLE__)
        if (count >= kMmapThresholdBytes) {
            ::munmap(ptr, count);
        } else
#endif
        {
            delete[] ptr;
        }
        ptr = nullptr;
        count = 0;
    }
}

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
    std::vector<double> dense, row_scale, col_scale;
    std::vector<double> coef;
    std::vector<double> blk_diag, blk_upper, blk_lower, blk_prev_lower, blk_seam, blk_tmp;
    UninitFloatBuffer schur_fp32;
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

std::size_t ZonalPreconditioner::table_bytes(const Grid& grid, int schur_cutoff) noexcept {
    return table_bytes(grid, schur_cutoff, use_fp16_schur_precision());
}

std::size_t ZonalPreconditioner::table_bytes(const Grid& grid, int schur_cutoff,
                                             bool use_fp16) noexcept {
    const int K = grid.nlev;
    const int B = K + 1;
    const int T = grid.T;
    const int n_schur = std::clamp(schur_cutoff, 0, T);
    std::size_t floats =
        grid.lap.size() + grid.hydro_G.size() + usz(K) * usz(K) + 2 * usz(grid.ncomplex);
    std::size_t schur_bytes = 0;
    std::size_t ints = usz(2 * T + 1);
    for (int m = 1; m <= T; ++m) {
        const int Nm = T - m + 1;
        floats += 5 * usz(K) * usz(split_ld(Nm)) * usz(Nm);
        const int dim = (m <= n_schur) ? B * (n_schur - m + 1) : 0;
        schur_bytes += schur_matrix_bytes(dim, use_fp16);
        floats += 2 * usz(dim);
        ints += usz(dim);
    }
    std::size_t blocks = 0;
    for_each_tail_block(T, B, n_schur, [&](int, int, const TailBlock&, std::size_t size) {
        floats += size;
        ++blocks;
    });
    return schur_bytes + floats * sizeof(float) + ints * sizeof(int) + blocks * sizeof(TailBlock) +
           3 * usz(T + 2) * sizeof(std::size_t);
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

    CutoffChangePlan(std::shared_ptr<ZonalPreconditioner> next_in, const SpectralTransform& spec,
                     const Config& cfg, const BasicStateView& bs, const Couplings& op)
        : next_zonal(std::move(next_in)), in{spec, cfg, bs, op, {}, {}, {}, {}} {}
};

void ZonalPreconditioner::CutoffChangePlanDeleter::operator()(CutoffChangePlan* p) const noexcept {
    delete p;
}

namespace {

int choose_build_threads(int B, int T, int n_schur, int cfg_num_threads) noexcept {
    const std::size_t dim_max = usz(B) * usz(n_schur);
    const std::size_t dense_max = split_size(static_cast<int>(dim_max), static_cast<int>(dim_max));
    const std::size_t max_workers = std::max<std::size_t>(
        1, kMaxBuildScratchBytes / std::max<std::size_t>(1, dense_max * sizeof(double)));
    return static_cast<int>(std::min<std::size_t>(
        max_workers, usz(SpectralTransform::active_team_size(T, cfg_num_threads))));
}

} // namespace

void ZonalPreconditioner::init_build_scratch(std::vector<BuildScratch>& scratch, int K, int B,
                                             int T, int n_schur, bool use_fp16_schur) {
    const std::size_t dim_max = usz(B) * usz(n_schur);
    const std::size_t dense_max = split_size(static_cast<int>(dim_max), static_cast<int>(dim_max));
    const std::size_t ld = usz(split_ld(T));
    const std::size_t level_mat = 2 * ld * usz(T);
    const std::size_t blk = split_size(2 * B, 2 * B);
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
        sc.dense.resize(dense_max);
        sc.row_scale.resize(dim_max);
        sc.col_scale.resize(dim_max);
        if (use_fp16_schur) {
            sc.schur_fp32.allocate(dense_max);
        } else {
            sc.schur_fp32.reset();
        }
        for (auto* v : {&sc.blk_diag, &sc.blk_upper, &sc.blk_lower, &sc.blk_prev_lower,
                        &sc.blk_seam, &sc.blk_tmp}) {
            v->resize(blk);
        }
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
    for (int m = 1; m <= T_; ++m) {
        const int dim = (m <= n_schur_) ? B_ * (n_schur_ - m + 1) : 0;
        schur_offset_[usz(m + 1)] =
            schur_offset_[usz(m)] + schur_matrix_bytes(dim, use_fp16_schur_);
        scale_offset_[usz(m + 1)] = scale_offset_[usz(m)] + usz(dim);
    }
    schur_row_.assign(scale_offset_[usz(T_ + 1)], 1.0f);
    schur_col_.assign(scale_offset_[usz(T_ + 1)], 1.0f);
    schur_perm_.assign(scale_offset_[usz(T_ + 1)], 0);
    tail_byte_offset_ = schur_offset_[usz(T_ + 1)];
    layout_cutoff_mat_into(T_, B_, n_schur_, tail_byte_offset_, tail_offset_, tail_, cutoff_mat_);
}

ZonalPreconditioner::ZonalPreconditioner(const Grid& grid, const SpectralTransform& spec,
                                         const Config& cfg, const BasicStateView& bs,
                                         const Couplings& op, int schur_cutoff)
    : grid_(grid), K_(grid.nlev), B_(grid.nlev + 1), T_(grid.T),
      n_schur_(std::clamp(schur_cutoff, 0, grid.T)), use_fp16_schur_(use_fp16_schur_precision()) {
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
    for (int m = 1; m <= T_; ++m) {
        const int Nm = T_ - m + 1;
        const int dim = (m <= n_schur_) ? B_ * (n_schur_ - m + 1) : 0;
        levels->level_offset[usz(m + 1)] =
            levels->level_offset[usz(m)] + usz(K_) * usz(split_ld(Nm)) * usz(Nm);
        schur_offset_[usz(m + 1)] =
            schur_offset_[usz(m)] + schur_matrix_bytes(dim, use_fp16_schur_);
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
    tail_byte_offset_ = schur_offset_[usz(T_ + 1)];
    layout_cutoff_mat_into(T_, B_, n_schur_, tail_byte_offset_, tail_offset_, tail_, cutoff_mat_);

    const int nthreads = choose_build_threads(B_, T_, n_schur_, cfg.num_threads);
    SpectralTransform::TeamScratchLease lease(spec, nthreads);
    std::vector<BuildScratch> scratch(usz(nthreads));
    init_build_scratch(scratch, K_, B_, T_, n_schur_, use_fp16_schur_);
    run_build_loop(in, lease, scratch, levels.get());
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

    const int nthreads = choose_build_threads(B_, T_, clamped, cfg.num_threads);
    plan->lease = std::make_unique<SpectralTransform::TeamScratchLease>(spec, nthreads);
    plan->scratch.resize(usz(nthreads));
    // Every buffer is sized here so finish_cutoff_change() is strictly noexcept / zero-allocation.
    init_build_scratch(plan->scratch, K_, B_, T_, clamped, use_fp16_schur_);
    return plan;
}

std::shared_ptr<const ZonalPreconditioner>
ZonalPreconditioner::finish_cutoff_change(CutoffChangePlanPtr plan) noexcept {
    plan->next_zonal->run_build_loop(plan->in, *plan->lease, plan->scratch,
                                     /*writable_levels=*/nullptr);
    return std::shared_ptr<const ZonalPreconditioner>(std::move(plan->next_zonal));
}

void ZonalPreconditioner::run_build_loop(const BuildInput& in,
                                         SpectralTransform::TeamScratchLease& lease,
                                         std::vector<BuildScratch>& scratch,
                                         LevelTables* writable_levels) noexcept {
    const int nthreads = static_cast<int>(scratch.size());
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
        for (int m = 1; m <= T_; ++m) {
            build_wavenumber(m, in, scratch[usz(tid)], writable_levels);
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

void ZonalPreconditioner::layout_cutoff_mat_into(int T, int B, int n_schur, std::size_t schur_bytes,
                                                 std::vector<int>& tail_offset,
                                                 std::vector<TailBlock>& tail,
                                                 UninitByteBuffer& cutoff_mat) {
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
    std::size_t tail_floats = 0;
    for_each_tail_block(T, B, n_schur, [&](int, int, TailBlock b, std::size_t size) {
        b.inv += tail_floats;
        b.upper += tail_floats;
        b.lower += tail_floats;
        b.seam += tail_floats;
        tail_floats += size;
        tail.push_back(b);
    });
    if (tail_floats > (std::numeric_limits<std::size_t>::max() - schur_bytes) / sizeof(float)) {
        throw std::bad_alloc();
    }
    cutoff_mat.allocate(schur_bytes + tail_floats * sizeof(float));
}

void ZonalPreconditioner::build_wavenumber(int m, const BuildInput& in, BuildScratch& sc,
                                           LevelTables* writable_levels) noexcept {
    float* tail_mat = (cutoff_mat_.size() > tail_byte_offset_)
                          ? reinterpret_cast<float*>(cutoff_mat_.data() + tail_byte_offset_)
                          : nullptr;
    const ZonalBuildKernelContext ctx{
        grid_,
        in.spec,
        K_,
        B_,
        T_,
        n_schur_,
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
        scale_offset_.data(),
        tail_offset_.data(),
        tail_.data(),
        writable_levels ? writable_levels->vor_inv.data() : nullptr,
        writable_levels ? writable_levels->temp_inv.data() : nullptr,
        writable_levels ? writable_levels->vor_to_temp.data() : nullptr,
        cutoff_mat_.data(),
        schur_row_.data(),
        schur_col_.data(),
        schur_perm_.data(),
        tail_mat,
        use_fp16_schur_,
    };
    const ZonalBuildScratchView sc_view{
        sc.proj_omega.data(), sc.proj_beta.data(),      sc.proj_dTdy.data(), sc.lu.data(),
        sc.inv_v.data(),      sc.inv_T.data(),          sc.coupled.data(),   sc.baroc.data(),
        sc.div_entry.data(),  sc.work.data(),           sc.dense.data(),     sc.row_scale.data(),
        sc.col_scale.data(),  sc.coef.data(),           sc.blk_diag.data(),  sc.blk_upper.data(),
        sc.blk_lower.data(),  sc.blk_prev_lower.data(), sc.blk_seam.data(),  sc.blk_tmp.data(),
        sc.schur_fp32.data(), sc.perm.data(),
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
    const float* tail_mat =
        (cutoff_mat_.size() > tail_byte_offset_)
            ? reinterpret_cast<const float*>(cutoff_mat_.data() + tail_byte_offset_)
            : nullptr;
    const ZonalApplyKernelContext ctx{
        K_,
        B_,
        T_,
        n_schur_,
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
        scale_offset_.data(),
        cutoff_mat_.data(),
        schur_row_.data(),
        schur_col_.data(),
        schur_perm_.data(),
        tail_offset_.data(),
        tail_.data(),
        tail_mat,
        use_fp16_schur_,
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
           bytes(scale_offset_) + bytes(schur_row_) + bytes(schur_col_) + bytes(schur_perm_) +
           bytes(tail_offset_) + bytes(tail_) + bytes(cutoff_mat_);
}

} // namespace openlbm::detail
