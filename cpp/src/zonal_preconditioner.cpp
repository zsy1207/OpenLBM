#include "zonal_preconditioner.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <type_traits>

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

} // namespace

void ZonalPreconditioner::UninitFloatBuffer::allocate(std::size_t n) {
    if (n == 0) {
        reset();
        return;
    }
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw std::bad_alloc();
    }
    const std::size_t bytes = n * sizeof(float);
    float* next = nullptr;
#if defined(__unix__) || defined(__APPLE__)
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
    const int K = grid.nlev;
    const int B = K + 1;
    const int T = grid.T;
    const int n_schur = std::clamp(schur_cutoff, 0, T);
    std::size_t floats =
        grid.lap.size() + grid.hydro_G.size() + usz(K) * usz(K) + 2 * usz(grid.ncomplex);
    std::size_t ints = usz(2 * T + 1);
    for (int m = 1; m <= T; ++m) {
        const int Nm = T - m + 1;
        floats += 5 * usz(K) * usz(split_ld(Nm)) * usz(Nm);
        const int dim = (m <= n_schur) ? B * (n_schur - m + 1) : 0;
        floats += split_size(dim, dim) + 2 * usz(dim);
        ints += usz(dim);
    }
    std::size_t blocks = 0;
    for_each_tail_block(T, B, n_schur, [&](int, int, const TailBlock&, std::size_t size) {
        floats += size;
        ++blocks;
    });
    return floats * sizeof(float) + ints * sizeof(int) + blocks * sizeof(TailBlock) +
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

struct ZonalPreconditioner::CutoffChangePlan {
    int n_schur = 0;
    BuildInput in;
    std::vector<std::size_t> schur_offset;
    std::vector<std::size_t> scale_offset;
    std::vector<float> schur_row, schur_col;
    std::vector<int> schur_perm;
    std::vector<int> tail_offset;
    std::vector<TailBlock> tail;
    UninitFloatBuffer cutoff_mat;
    std::unique_ptr<SpectralTransform::TeamScratchLease> lease;
    std::vector<BuildScratch> scratch;

    CutoffChangePlan(int n_schur_in, const SpectralTransform& spec, const Config& cfg,
                     const BasicStateView& bs, const Couplings& op)
        : n_schur(n_schur_in), in{spec, cfg, bs, op, {}, {}, {}, {}} {}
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
                                             int T, int n_schur) {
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
        for (auto* v : {&sc.blk_diag, &sc.blk_upper, &sc.blk_lower, &sc.blk_prev_lower,
                        &sc.blk_seam, &sc.blk_tmp}) {
            v->resize(blk);
        }
    }
}

ZonalPreconditioner::ZonalPreconditioner(const Grid& grid, const SpectralTransform& spec,
                                         const Config& cfg, const BasicStateView& bs,
                                         const Couplings& op, int schur_cutoff)
    : grid_(grid), K_(grid.nlev), B_(grid.nlev + 1), T_(grid.T),
      n_schur_(std::clamp(schur_cutoff, 0, grid.T)) {
    BuildInput in{spec, cfg, bs, op, {}, {}, {}, {}};
    build_zonal_profiles(spec, in);

    const auto to_float = [](const std::vector<double>& src) {
        std::vector<float> dst(src.size());
        std::transform(src.begin(), src.end(), dst.begin(),
                       [](double v) { return static_cast<float>(v); });
        return dst;
    };
    lap_ = to_float(grid.lap);
    hydro_G_ = to_float(grid.hydro_G);
    C_gw_ = to_float(op.C_gw);
    cor_minus_ = to_float(op.cor_minus);
    cor_plus_ = to_float(op.cor_plus);

    level_offset_.assign(usz(T_ + 2), 0);
    schur_offset_.assign(usz(T_ + 2), 0);
    scale_offset_.assign(usz(T_ + 2), 0);
    for (int m = 1; m <= T_; ++m) {
        const int Nm = T_ - m + 1;
        const int dim = (m <= n_schur_) ? B_ * (n_schur_ - m + 1) : 0;
        level_offset_[usz(m + 1)] = level_offset_[usz(m)] + usz(K_) * usz(split_ld(Nm)) * usz(Nm);
        schur_offset_[usz(m + 1)] = schur_offset_[usz(m)] + split_size(dim, dim);
        scale_offset_[usz(m + 1)] = scale_offset_[usz(m)] + usz(dim);
    }
    const std::size_t level_total = level_offset_[usz(T_ + 1)];
    vor_inv_.allocate(2 * level_total);
    temp_inv_.allocate(2 * level_total);
    vor_to_temp_.allocate(level_total);
    schur_row_.assign(scale_offset_[usz(T_ + 1)], 1.0f);
    schur_col_.assign(scale_offset_[usz(T_ + 1)], 1.0f);
    schur_perm_.assign(scale_offset_[usz(T_ + 1)], 0);
    layout_cutoff_mat_into(T_, B_, n_schur_, schur_offset_[usz(T_ + 1)], tail_offset_, tail_,
                           cutoff_mat_);

    const int nthreads = choose_build_threads(B_, T_, n_schur_, cfg.num_threads);
    SpectralTransform::TeamScratchLease lease(spec, nthreads);
    std::vector<BuildScratch> scratch(usz(nthreads));
    init_build_scratch(scratch, K_, B_, T_, n_schur_);
    run_build_loop(in, lease, scratch, /*write_level_tables=*/true);
}

ZonalPreconditioner::CutoffChangePlanPtr
ZonalPreconditioner::prepare_cutoff_change(const SpectralTransform& spec, const Config& cfg,
                                           const BasicStateView& bs, const Couplings& op,
                                           int schur_cutoff) const {
    const int clamped = std::clamp(schur_cutoff, 0, T_);
    CutoffChangePlanPtr plan(new CutoffChangePlan(clamped, spec, cfg, bs, op));
    // Compute zonal profiles before acquiring plan->lease so spec does not allocate a second
    // team of worker scratches.
    build_zonal_profiles(spec, plan->in);

    plan->schur_offset.assign(usz(T_ + 2), 0);
    plan->scale_offset.assign(usz(T_ + 2), 0);
    for (int m = 1; m <= T_; ++m) {
        const int dim = (m <= clamped) ? B_ * (clamped - m + 1) : 0;
        plan->schur_offset[usz(m + 1)] = plan->schur_offset[usz(m)] + split_size(dim, dim);
        plan->scale_offset[usz(m + 1)] = plan->scale_offset[usz(m)] + usz(dim);
    }
    plan->schur_row.assign(plan->scale_offset[usz(T_ + 1)], 1.0f);
    plan->schur_col.assign(plan->scale_offset[usz(T_ + 1)], 1.0f);
    plan->schur_perm.assign(plan->scale_offset[usz(T_ + 1)], 0);
    layout_cutoff_mat_into(T_, B_, clamped, plan->schur_offset[usz(T_ + 1)], plan->tail_offset,
                           plan->tail, plan->cutoff_mat);

    const int nthreads = choose_build_threads(B_, T_, clamped, cfg.num_threads);
    plan->lease = std::make_unique<SpectralTransform::TeamScratchLease>(spec, nthreads);
    plan->scratch.resize(usz(nthreads));
    // Every buffer is sized here so commit_cutoff_change() is strictly noexcept / zero-allocation.
    init_build_scratch(plan->scratch, K_, B_, T_, clamped);
    return plan;
}

void ZonalPreconditioner::commit_cutoff_change(CutoffChangePlanPtr plan) noexcept {
    // Release old cutoff_mat_ before run_build_loop() faults physical pages into the new
    // UninitFloatBuffer so old and new cutoff tables never coexist in RSS.
    cutoff_mat_.reset();
    n_schur_ = plan->n_schur;
    schur_offset_.swap(plan->schur_offset);
    scale_offset_.swap(plan->scale_offset);
    schur_row_.swap(plan->schur_row);
    schur_col_.swap(plan->schur_col);
    schur_perm_.swap(plan->schur_perm);
    tail_offset_.swap(plan->tail_offset);
    tail_.swap(plan->tail);
    cutoff_mat_.swap(plan->cutoff_mat);
    run_build_loop(plan->in, *plan->lease, plan->scratch, /*write_level_tables=*/false);
}

void ZonalPreconditioner::run_build_loop(const BuildInput& in,
                                         SpectralTransform::TeamScratchLease& lease,
                                         std::vector<BuildScratch>& scratch,
                                         bool write_level_tables) noexcept {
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
            build_wavenumber(m, in, scratch[usz(tid)], write_level_tables);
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
        double* deta_dy = deta_all.data() + tid * n2d;
        double* dT_dy = dT_all.data() + tid * n2d;

        const std::size_t stride = in.bs.level_stride;
#pragma omp for schedule(static)
        for (int k = 0; k < K_; ++k) {
            const double* uk = in.bs.u + usz(k) * stride;
            spec.g2s_2d(in.bs.abs_vor + usz(k) * stride, coeff);
            spec.grad_2d(coeff, nullptr, deta_dy);
            spec.g2s_2d(in.bs.T + usz(k) * stride, coeff);
            spec.grad_2d(coeff, nullptr, dT_dy);
            for (int j = 0; j < nlat; ++j) {
                const std::size_t row = usz(j) * usz(nlon);
                double usum = 0.0, esum = 0.0, tsum = 0.0;
                for (int i = 0; i < nlon; ++i) {
                    usum += uk[row + usz(i)];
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
                                           bool write_level_tables) noexcept {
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
        level_offset_.data(),
        schur_offset_.data(),
        scale_offset_.data(),
        tail_offset_.data(),
        tail_.data(),
        write_level_tables ? vor_inv_.data() : nullptr,
        write_level_tables ? temp_inv_.data() : nullptr,
        write_level_tables ? vor_to_temp_.data() : nullptr,
        cutoff_mat_.data(),
        schur_row_.data(),
        schur_col_.data(),
        schur_perm_.data(),
        cutoff_mat_.data(),
    };
    const ZonalBuildScratchView sc_view{
        sc.proj_omega.data(), sc.proj_beta.data(),      sc.proj_dTdy.data(), sc.lu.data(),
        sc.inv_v.data(),      sc.inv_T.data(),          sc.coupled.data(),   sc.baroc.data(),
        sc.div_entry.data(),  sc.work.data(),           sc.dense.data(),     sc.row_scale.data(),
        sc.col_scale.data(),  sc.coef.data(),           sc.blk_diag.data(),  sc.blk_upper.data(),
        sc.blk_lower.data(),  sc.blk_prev_lower.data(), sc.blk_seam.data(),  sc.blk_tmp.data(),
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
    const ZonalApplyKernelContext ctx{
        K_,
        B_,
        T_,
        n_schur_,
        grid_.nmodes,
        grid_.real_idx(m, m),
        grid_.complex_idx(m, m),
        lap_.data(),
        cor_minus_.data(),
        cor_plus_.data(),
        hydro_G_.data(),
        C_gw_.data(),
        level_offset_.data(),
        vor_inv_.data(),
        temp_inv_.data(),
        vor_to_temp_.data(),
        schur_offset_.data(),
        scale_offset_.data(),
        cutoff_mat_.data(),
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
    return sizeof(*this) + bytes(lap_) + bytes(cor_minus_) + bytes(cor_plus_) + bytes(hydro_G_) +
           bytes(C_gw_) + bytes(level_offset_) + bytes(vor_inv_) + bytes(temp_inv_) +
           bytes(vor_to_temp_) + bytes(schur_offset_) + bytes(scale_offset_) + bytes(schur_row_) +
           bytes(schur_col_) + bytes(schur_perm_) + bytes(tail_offset_) + bytes(tail_) +
           bytes(cutoff_mat_);
}

} // namespace openlbm::detail
