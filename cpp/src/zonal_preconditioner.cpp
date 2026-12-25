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

// out[i] += c[0..count) . x[q * stride + i], four sources per sweep, zero groups skipped.
template <typename R>
inline void accumulate_sources(int count, const R* c, const R* x, std::size_t stride, int len,
                               R* OPENLBM_RESTRICT out) noexcept {
    int q = 0;
    for (; q + 4 <= count; q += 4) {
        const R c0 = c[q], c1 = c[q + 1], c2 = c[q + 2], c3 = c[q + 3];
        if (c0 == R(0) && c1 == R(0) && c2 == R(0) && c3 == R(0)) continue;
        const R* OPENLBM_RESTRICT x0 = x + usz(q) * stride;
        const R* OPENLBM_RESTRICT x1 = x0 + stride;
        const R* OPENLBM_RESTRICT x2 = x1 + stride;
        const R* OPENLBM_RESTRICT x3 = x2 + stride;
        for (int i = 0; i < len; ++i) {
            out[i] += c0 * x0[i] + c1 * x1[i] + c2 * x2[i] + c3 * x3[i];
        }
    }
    for (; q < count; ++q) {
        const R cq = c[q];
        if (cq == R(0)) continue;
        const R* OPENLBM_RESTRICT xq = x + usz(q) * stride;
        for (int i = 0; i < len; ++i)
            out[i] += cq * xq[i];
    }
}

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
        sc.dense.reserve(dense_max);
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
    const int K = K_;
    const int B = B_;
    const int Nm = T_ - m + 1;
    const std::size_t N = usz(Nm);
    const std::size_t ld = usz(split_ld(Nm));
    const std::size_t mat = 2 * ld * N;
    const double md = static_cast<double>(m);
    const double* cm = in.op.cor_minus.data() + grid_.complex_idx(m, m);
    const double* cp = in.op.cor_plus.data() + grid_.complex_idx(m, m);
    const double* beta = in.op.cor_beta.data() + grid_.complex_idx(m, m);
    const double* lap = grid_.lap.data() + m;
    const double* inv_lap = grid_.inv_lap.data() + m;
    const double* hdiff_T = in.op.hdiff_rate.data() + m;
    const double* hdiff_mom = in.op.hdiff_rate_mom.data() + m;
    const double* G = grid_.hydro_G.data();
    const double* C = in.op.C_gw.data();

    // ---------------------------------------------------------------------------------
    // Level operators: L_vor^{-1}, L_T^{-1}, and the terms they induce in the div equation
    // ---------------------------------------------------------------------------------
    for (int k = 0; k < K; ++k) {
        const std::size_t lat_off = usz(k) * usz(grid_.nlat);
        in.spec.zonal_projection_matrix(m, in.omega_z.data() + lat_off, sc.proj_omega.data());
        in.spec.zonal_projection_matrix(m, in.beta_eff.data() + lat_off, sc.proj_beta.data());
        in.spec.zonal_projection_matrix(m, in.dTdy_eff.data() + lat_off, sc.proj_dTdy.data());

        const std::size_t level = level_offset_[usz(m)] + usz(k) * ld * N;
        double* inv_v = sc.inv_v.data();
        double* inv_T = sc.inv_T.data() + usz(k) * mat;

        const auto invert = [&](double rate, bool vorticity, double* inv, float* store) {
            std::fill_n(sc.lu.data(), mat, 0.0);
            for (std::size_t j = 0; j < N; ++j) {
                double* re = sc.lu.data() + 2 * j * ld;
                double* im = re + ld;
                for (std::size_t i = 0; i < N; ++i) {
                    double adv = sc.proj_omega[i * N + j];
                    if (vorticity) adv += sc.proj_beta[i * N + j] * inv_lap[j];
                    im[i] = -md * adv;
                }
                re[j] = safe_neg_diag(rate + (vorticity ? hdiff_mom : hdiff_T)[j]);
            }
            split_lu_factor(Nm, sc.lu.data(), ld, sc.perm.data());
            split_lu_inverse(Nm, sc.lu.data(), ld, sc.perm.data(), inv, sc.work.data());
            if (store) {
                for (std::size_t i = 0; i < mat; ++i)
                    store[i] = static_cast<float>(inv[i]);
            }
        };
        invert(in.cfg.rayleigh_vor[usz(k)], true, inv_v,
               write_level_tables ? vor_inv_.data() + 2 * level : nullptr);
        invert(in.cfg.newtonian_T[usz(k)], false, inv_T,
               write_level_tables ? temp_inv_.data() + 2 * level : nullptr);

        if (write_level_tables) {
            float* vor_to_temp = vor_to_temp_.data() + level;
            for (std::size_t j = 0; j < N; ++j) {
                for (std::size_t i = 0; i < N; ++i) {
                    vor_to_temp[j * ld + i] =
                        static_cast<float>(-md * sc.proj_dTdy[i * N + j] * inv_lap[j]);
                }
                for (std::size_t i = N; i < ld; ++i) {
                    vor_to_temp[j * ld + i] = 0.0f;
                }
            }
        }

        // Response of vor and T to a unit divergence in mode j, driven through the Coriolis
        // source cm(j + 1) in row j + 1 and cp(j - 1) in row j - 1 of the vorticity equation:
        //   coupled = L_vor^{-1} C_vd,   baroc = L_T^{-1} (i c) L_vor^{-1} C_vd.
        double* coupled = sc.coupled.data();
        std::fill_n(coupled, mat, 0.0);
        for (std::size_t j = 0; j < N; ++j) {
            double* dst = coupled + 2 * j * ld;
            if (j > 0) {
                const double* src = inv_v + 2 * (j - 1) * ld;
                for (std::size_t i = 0; i < 2 * ld; ++i)
                    dst[i] += cp[j - 1] * src[i];
            }
            if (j + 1 < N) {
                const double* src = inv_v + 2 * (j + 1) * ld;
                for (std::size_t i = 0; i < 2 * ld; ++i)
                    dst[i] += cm[j + 1] * src[i];
            }
        }
        double* advect = sc.lu.data(); // (i c) * coupled
        std::fill_n(advect, mat, 0.0);
        for (std::size_t j = 0; j < N; ++j) {
            const double* src = coupled + 2 * j * ld;
            double* re = advect + 2 * j * ld;
            double* im = re + ld;
            for (std::size_t q = 0; q < N; ++q) {
                const double vr = src[q];
                const double vi = src[ld + q];
                const double* c_row = sc.proj_dTdy.data() + q * N; // symmetric projection
                const double scale = -md * inv_lap[q];
                for (std::size_t i = 0; i < N; ++i) {
                    re[i] -= scale * c_row[i] * vi;
                    im[i] += scale * c_row[i] * vr;
                }
            }
        }
        double* baroc = sc.baroc.data() + usz(k) * mat;
        std::fill_n(baroc, mat, 0.0);
        split_gemm(static_cast<int>(ld), Nm, Nm, inv_T, ld, advect, ld, baroc, ld);

        // Divergence equation after eliminating vor: L_div + C_dv L_vor^{-1} C_vd
        double* entry = sc.div_entry.data() + usz(k) * mat;
        std::fill_n(entry, mat, 0.0);
        for (std::size_t j = 0; j < N; ++j) {
            const double* vr = coupled + 2 * j * ld;
            const double* vi = vr + ld;
            double* re = entry + 2 * j * ld;
            double* im = re + ld;
            for (std::size_t i = 0; i < N; ++i) {
                double a = 0.0;
                double b = -md * sc.proj_omega[i * N + j];
                if (i > 0) {
                    a += cm[i] * vr[i - 1];
                    b += cm[i] * vi[i - 1];
                }
                if (i + 1 < N) {
                    a += cp[i] * vr[i + 1];
                    b += cp[i] * vi[i + 1];
                }
                re[i] = a;
                im[i] = b;
            }
            re[j] += safe_neg_diag(in.cfg.rayleigh_div[usz(k)] + hdiff_mom[j]);
            im[j] += beta[j];
        }
    }
    in.spec.zonal_projection_matrix(m, in.omega_z_mean.data(), sc.proj_omega.data());
    const std::vector<double>& mean_adv = sc.proj_omega;

    // (div, pi) coupling block of modes (row i, column j), written with stride-one level index
    // at rows r0.. and columns c0.. of a split complex matrix with leading dimension ldb.
    const auto fill_block = [&](std::size_t i, std::size_t j, double* dst, std::size_t ldb,
                                std::size_t r0, std::size_t c0) {
        for (int l = 0; l < K; ++l) {
            double* re = dst + 2 * (c0 + usz(l)) * ldb + r0;
            double* im = re + ldb;
            const double wr = sc.baroc[usz(l) * mat + 2 * j * ld + i];
            const double wi = sc.baroc[usz(l) * mat + 2 * j * ld + ld + i];
            for (int k = 0; k < K; ++k) {
                const double* Gk = G + usz(k) * usz(K);
                double sr = Gk[l] * wr;
                double si = Gk[l] * wi;
                for (int q = 0; q < K; ++q) {
                    const double gc = Gk[q] * C[usz(q) * usz(K) + usz(l)];
                    const double* t = sc.inv_T.data() + usz(q) * mat + 2 * j * ld + i;
                    sr += gc * t[0];
                    si += gc * t[ld];
                }
                re[k] = lap[i] * sr;
                im[k] = lap[i] * si;
            }
            re[l] += sc.div_entry[usz(l) * mat + 2 * j * ld + i];
            im[l] += sc.div_entry[usz(l) * mat + 2 * j * ld + ld + i];
            re[K] = (i == j) ? -grid_.dsigma[usz(l)] : 0.0;
            im[K] = 0.0;
        }
        double* re = dst + 2 * (c0 + usz(K)) * ldb + r0;
        double* im = re + ldb;
        for (int k = 0; k < K; ++k) {
            re[k] = (i == j) ? -lap[i] * grid_.pressure_r(k) * in.bs.T0[usz(k)] : 0.0;
            im[k] = 0.0;
        }
        re[K] = (i == j) ? -in.cfg.pi_damping : 0.0;
        im[K] = -md * mean_adv[i * N + j];
    };

    // ---------------------------------------------------------------------------------
    // Dense block 1 <= m <= n <= n_schur_, unknowns ordered (level, n), pi last
    // ---------------------------------------------------------------------------------
    const int Ns = (m <= n_schur_) ? n_schur_ - m + 1 : 0;
    const int dim = B * Ns;
    const std::size_t lds = usz(split_ld(dim));
    if (Ns > 0) {
        sc.dense.assign(split_size(dim, dim), 0.0);
        for (int l = 0; l < K; ++l) {
            for (int k = 0; k < K; ++k) {
                for (int q = 0; q < K; ++q) {
                    sc.coef[usz(k) * usz(K) + usz(q)] =
                        G[usz(k) * usz(K) + usz(q)] * C[usz(q) * usz(K) + usz(l)];
                }
            }
            for (int j = 0; j < Ns; ++j) {
                double* col = sc.dense.data() + 2 * (usz(l) * usz(Ns) + usz(j)) * lds;
                for (int c = 0; c < 2; ++c) {
                    const std::size_t src = 2 * usz(j) * ld + usz(c) * ld;
                    double* part = col + usz(c) * lds;
                    const double* baroc = sc.baroc.data() + usz(l) * mat + src;
                    const double* entry = sc.div_entry.data() + usz(l) * mat + src;
                    for (int k = 0; k < K; ++k) {
                        double* dst = part + usz(k) * usz(Ns);
                        const double g_kl = G[usz(k) * usz(K) + usz(l)];
                        for (int i = 0; i < Ns; ++i)
                            dst[i] = g_kl * baroc[i];
                        accumulate_sources(K, sc.coef.data() + usz(k) * usz(K),
                                           sc.inv_T.data() + src, mat, Ns, dst);
                        for (int i = 0; i < Ns; ++i)
                            dst[i] *= lap[i];
                        if (k == l) {
                            for (int i = 0; i < Ns; ++i)
                                dst[i] += entry[i];
                        }
                    }
                }
                col[usz(K) * usz(Ns) + usz(j)] = -grid_.dsigma[usz(l)];
            }
        }
        for (int j = 0; j < Ns; ++j) {
            double* re = sc.dense.data() + 2 * (usz(K) * usz(Ns) + usz(j)) * lds;
            double* im = re + lds;
            for (int k = 0; k < K; ++k) {
                re[usz(k) * usz(Ns) + usz(j)] = -lap[j] * grid_.pressure_r(k) * in.bs.T0[usz(k)];
            }
            for (int i = 0; i < Ns; ++i) {
                im[usz(K) * usz(Ns) + usz(i)] = -md * mean_adv[usz(i) * N + usz(j)];
            }
            re[usz(K) * usz(Ns) + usz(j)] = -in.cfg.pi_damping;
        }
    }

    // ---------------------------------------------------------------------------------
    // Tail: eliminate groups from the largest n downwards and fold into the dense block
    // ---------------------------------------------------------------------------------
    const auto store = [&](const std::vector<double>& src, std::size_t off, std::size_t size) {
        for (std::size_t i = 0; i < size; ++i)
            cutoff_mat_[off + i] = static_cast<float>(src[i]);
    };
    for (int parity = 0; parity < 2; ++parity) {
        const int g0 = tail_offset_[usz(2 * (m - 1) + parity)];
        const int g1 = tail_offset_[usz(2 * (m - 1) + parity + 1)];
        for (int g = g1 - 1; g >= g0; --g) {
            const TailBlock& b = tail_[usz(g)];
            const int bdim = b.count * B;
            const std::size_t ldb = usz(split_ld(bdim));
            const auto fill = [&](std::vector<double>& dst, int nrow0, int nrows, int ncol0,
                                  int ncols) {
                const std::size_t ldd = usz(split_ld(nrows * B));
                std::fill_n(dst.data(), split_size(nrows * B, ncols * B), 0.0);
                for (int c = 0; c < ncols; ++c) {
                    for (int r = 0; r < nrows; ++r) {
                        fill_block(usz(nrow0 + 2 * r - m), usz(ncol0 + 2 * c - m), dst.data(), ldd,
                                   usz(r * B), usz(c * B));
                    }
                }
            };
            fill(sc.blk_diag, b.n0, b.count, b.n0, b.count);
            if (b.next_count > 0) {
                const int next_dim = b.next_count * B;
                fill(sc.blk_upper, b.n0, b.count, b.n0 + 4, b.next_count);
                // blk_prev_lower holds B_next^{-1} A_next [next_dim x bdim] of the previous pass
                split_gemm(static_cast<int>(ldb), bdim, next_dim, sc.blk_upper.data(), ldb,
                           sc.blk_prev_lower.data(), usz(split_ld(next_dim)), sc.blk_diag.data(),
                           ldb, -1.0);
                store(sc.blk_upper, b.upper, split_size(bdim, next_dim));
            }
            split_lu_factor(bdim, sc.blk_diag.data(), ldb, sc.perm.data());
            split_lu_inverse(bdim, sc.blk_diag.data(), ldb, sc.perm.data(), sc.blk_tmp.data(),
                             sc.work.data());
            store(sc.blk_tmp, b.inv, split_size(bdim, bdim));
            if (b.prev_count == 0) continue;

            const int prev_dim = b.prev_count * B;
            const int n_prev = b.n0 - 2 * b.prev_count;
            fill(sc.blk_lower, b.n0, b.count, n_prev, b.prev_count);
            std::fill_n(sc.blk_prev_lower.data(), split_size(bdim, prev_dim), 0.0);
            split_gemm(static_cast<int>(ldb), prev_dim, bdim, sc.blk_tmp.data(), ldb,
                       sc.blk_lower.data(), ldb, sc.blk_prev_lower.data(), ldb);
            store(sc.blk_prev_lower, b.lower, split_size(bdim, prev_dim));
            if (g != g0) continue;

            // First group: the modes below belong to the dense block
            const std::size_t ldp = usz(split_ld(prev_dim));
            fill(sc.blk_seam, n_prev, b.prev_count, b.n0, b.count);
            store(sc.blk_seam, b.seam, split_size(prev_dim, bdim));
            std::fill_n(sc.blk_tmp.data(), split_size(prev_dim, prev_dim), 0.0);
            split_gemm(static_cast<int>(ldp), prev_dim, bdim, sc.blk_seam.data(), ldp,
                       sc.blk_prev_lower.data(), ldb, sc.blk_tmp.data(), ldp);
            for (int c = 0; c < prev_dim; ++c) {
                const std::size_t col = usz(c % B) * usz(Ns) + usz(n_prev + 2 * (c / B) - m);
                for (int r = 0; r < prev_dim; ++r) {
                    const std::size_t row = usz(r % B) * usz(Ns) + usz(n_prev + 2 * (r / B) - m);
                    sc.dense[2 * col * lds + row] -= sc.blk_tmp[2 * usz(c) * ldp + usz(r)];
                    sc.dense[(2 * col + 1) * lds + row] -=
                        sc.blk_tmp[(2 * usz(c) + 1) * ldp + usz(r)];
                }
            }
        }
    }
    if (Ns == 0) return;

    // Row then column equilibration: div [s^-2] and pi [s^-1] rows differ by many orders of
    // magnitude, which would otherwise mislead pivoting and waste single precision.
    std::fill_n(sc.row_scale.data(), usz(dim), 0.0);
    std::fill_n(sc.col_scale.data(), usz(dim), 0.0);
    for (std::size_t j = 0; j < usz(dim); ++j) {
        const double* re = sc.dense.data() + 2 * j * lds;
        const double* im = re + lds;
        for (std::size_t i = 0; i < usz(dim); ++i) {
            sc.row_scale[i] = std::max(sc.row_scale[i], std::max(std::abs(re[i]), std::abs(im[i])));
        }
    }
    for (double& v : sc.row_scale)
        v = (v > 0.0) ? 1.0 / v : 1.0;
    float* lu = cutoff_mat_.data() + schur_offset_[usz(m)];
    for (std::size_t j = 0; j < usz(dim); ++j) {
        const double* re = sc.dense.data() + 2 * j * lds;
        const double* im = re + lds;
        double peak = 0.0;
        for (std::size_t i = 0; i < usz(dim); ++i) {
            peak = std::max(peak, sc.row_scale[i] * std::max(std::abs(re[i]), std::abs(im[i])));
        }
        const double scale = (peak > 0.0) ? 1.0 / peak : 1.0;
        sc.col_scale[j] = scale;
        float* dst = lu + 2 * j * lds;
        for (std::size_t i = 0; i < usz(dim); ++i) {
            dst[i] = static_cast<float>(re[i] * sc.row_scale[i] * scale);
            dst[lds + i] = static_cast<float>(im[i] * sc.row_scale[i] * scale);
        }
        for (std::size_t i = usz(dim); i < lds; ++i) {
            dst[i] = 0.0f;
            dst[lds + i] = 0.0f;
        }
    }
    const std::size_t scale_off = scale_offset_[usz(m)];
    for (std::size_t i = 0; i < usz(dim); ++i) {
        schur_row_[scale_off + i] = static_cast<float>(sc.row_scale[i]);
        schur_col_[scale_off + i] = static_cast<float>(sc.col_scale[i]);
    }
    split_lu_factor(dim, lu, lds, schur_perm_.data() + scale_off);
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

void ZonalPreconditioner::solve_vor_temp(int m, const float* vor_rhs, const float* temp_rhs,
                                         float* vor, float* temp, float* tmp) const noexcept {
    // In: right-hand sides (vor_rhs, temp_rhs); out: L_vor vor = vor_rhs,
    // L_T temp = temp_rhs - (i c) vor. Input and output buffers must not alias.
    const int Nm = T_ - m + 1;
    const std::size_t ld = usz(split_ld(Nm));
    const int len = static_cast<int>(ld);
    for (int k = 0; k < K_; ++k) {
        const std::size_t level = level_offset_[usz(m)] + usz(k) * ld * usz(Nm);
        const std::size_t off = usz(k) * 2 * ld;
        const float* vrhs = vor_rhs + off;
        const float* trhs = temp_rhs + off;
        float* v = vor + off;
        float* t = temp + off;
        split_gemv_assign(len, Nm, vor_inv_.data() + 2 * level, ld, vrhs, vrhs + ld, v, v + ld);

        const float* OPENLBM_RESTRICT c = vor_to_temp_.data() + level;
        const float* OPENLBM_RESTRICT sr = trhs;
        const float* OPENLBM_RESTRICT si = trhs + ld;
        float* OPENLBM_RESTRICT tr = tmp;
        float* OPENLBM_RESTRICT ti = tmp + ld;
        int j = 0;
        if (Nm >= 4) {
            const float vr0 = v[0], vi0 = v[ld];
            const float vr1 = v[1], vi1 = v[ld + 1];
            const float vr2 = v[2], vi2 = v[ld + 2];
            const float vr3 = v[3], vi3 = v[ld + 3];
            const float* OPENLBM_RESTRICT c0 = c;
            const float* OPENLBM_RESTRICT c1 = c + ld;
            const float* OPENLBM_RESTRICT c2 = c + 2 * ld;
            const float* OPENLBM_RESTRICT c3 = c + 3 * ld;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
            for (int i = 0; i < len; ++i) {
                tr[i] = sr[i] + c0[i] * vi0 + c1[i] * vi1 + c2[i] * vi2 + c3[i] * vi3;
                ti[i] = si[i] - c0[i] * vr0 - c1[i] * vr1 - c2[i] * vr2 - c3[i] * vr3;
            }
            j = 4;
        } else {
            const float vr0 = v[0], vi0 = v[ld];
            const float* OPENLBM_RESTRICT c0 = c;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
            for (int i = 0; i < len; ++i) {
                tr[i] = sr[i] + c0[i] * vi0;
                ti[i] = si[i] - c0[i] * vr0;
            }
            j = 1;
        }
        for (; j + 4 <= Nm; j += 4) {
            const float vr0 = v[j], vi0 = v[ld + usz(j)];
            const float vr1 = v[j + 1], vi1 = v[ld + usz(j + 1)];
            const float vr2 = v[j + 2], vi2 = v[ld + usz(j + 2)];
            const float vr3 = v[j + 3], vi3 = v[ld + usz(j + 3)];
            const float* OPENLBM_RESTRICT c0 = c + usz(j) * ld;
            const float* OPENLBM_RESTRICT c1 = c0 + ld;
            const float* OPENLBM_RESTRICT c2 = c0 + 2 * ld;
            const float* OPENLBM_RESTRICT c3 = c0 + 3 * ld;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
            for (int i = 0; i < len; ++i) {
                tr[i] = tr[i] + c0[i] * vi0 + c1[i] * vi1 + c2[i] * vi2 + c3[i] * vi3;
                ti[i] = ti[i] - c0[i] * vr0 - c1[i] * vr1 - c2[i] * vr2 - c3[i] * vr3;
            }
        }
        for (; j < Nm; ++j) {
            const float vr = v[j];
            const float vi = v[ld + usz(j)];
            const float* OPENLBM_RESTRICT cj = c + usz(j) * ld;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
            for (int i = 0; i < len; ++i) {
                tr[i] += cj[i] * vi;
                ti[i] -= cj[i] * vr;
            }
        }
        split_gemv_assign(len, Nm, temp_inv_.data() + 2 * level, ld, tmp, tmp + ld, t, t + ld);
    }
}

void ZonalPreconditioner::apply(int m, const double* r, double* z, float* scratch) const noexcept {
    const int K = K_;
    const int B = B_;
    const int Nm = T_ - m + 1;
    const int ld_i = split_ld(Nm);
    const std::size_t ld = usz(ld_i);
    const std::size_t nmodes = usz(grid_.nmodes);
    const std::size_t field = usz(K) * nmodes;
    const std::size_t ridx = usz(grid_.real_idx(m, m));
    const float* cm = cor_minus_.data() + grid_.complex_idx(m, m);
    const float* cp = cor_plus_.data() + grid_.complex_idx(m, m);
    const float* lap = lap_.data() + m;

    float* cursor = scratch;
    const auto take = [&cursor](std::size_t n) noexcept {
        float* p = cursor;
        cursor += n;
        return p;
    };
    float* vor = take(usz(K) * 2 * ld);
    float* temp = take(usz(K) * 2 * ld);
    float* rhs_vor = take(usz(K) * 2 * ld);
    float* rhs_temp = take(usz(K) * 2 * ld);
    float* div = take(usz(K) * 2 * ld);
    float* pi = take(2 * ld);
    float* tmp = take(2 * ld);

    // Narrow r / 2^e with 2^e close to max|r|, so that the magnitude of r does not matter
    double peak = 0.0;
    for (int f = 0; f <= 3 * K; ++f) {
        const double* src = r + usz(f) * nmodes + ridx;
        for (int i = 0; i < 2 * Nm; ++i)
            peak = std::max(peak, std::abs(src[i]));
    }
    int exponent = 0;
    if (std::isfinite(peak)) std::frexp(peak, &exponent);
    exponent = std::clamp(exponent, -1000, 1000);
    const double shrink = std::ldexp(1.0, -exponent);
    const double grow = std::ldexp(1.0, exponent);

    const auto load = [&](const double* src, float* dst) noexcept {
        for (int i = 0; i < Nm; ++i) {
            dst[i] = static_cast<float>(src[2 * i] * shrink);
            dst[ld_i + i] = static_cast<float>(src[2 * i + 1] * shrink);
        }
        for (int i = Nm; i < ld_i; ++i)
            dst[i] = dst[ld_i + i] = 0.0f;
    };
    const auto save = [&](const float* src, double* dst) noexcept {
        for (int i = 0; i < Nm; ++i) {
            dst[2 * i] = grow * src[i];
            dst[2 * i + 1] = grow * src[ld_i + i];
        }
    };
    for (int k = 0; k < K; ++k) {
        const std::size_t off = usz(k) * nmodes + ridx;
        load(r + off, rhs_vor + usz(k) * 2 * ld);
        load(r + field + off, div + usz(k) * 2 * ld);
        load(r + 2 * field + off, rhs_temp + usz(k) * 2 * ld);
    }
    load(r + 3 * field + ridx, pi);

    // 1. Eliminate vor and T from the divergence equation
    solve_vor_temp(m, rhs_vor, rhs_temp, vor, temp, tmp);
    for (int k = 0; k < K; ++k) {
        for (int c = 0; c < 2; ++c) {
            const std::size_t part = usz(c) * ld;
            std::fill_n(tmp, ld, 0.0f);
            accumulate_sources(K, hydro_G_.data() + usz(k) * usz(K), temp + part, 2 * ld, ld_i,
                               tmp);
            const float* OPENLBM_RESTRICT v = vor + usz(k) * 2 * ld + part;
            float* OPENLBM_RESTRICT d = div + usz(k) * 2 * ld + part;
            for (int i = 0; i < Nm; ++i)
                d[i] += lap[i] * tmp[i];
            for (int i = 1; i < Nm; ++i)
                d[i] -= cm[i] * v[i - 1];
            for (int i = 0; i + 1 < Nm; ++i)
                d[i] -= cp[i] * v[i + 1];
        }
    }

    // 2. Solve for (div, pi): tail elimination, dense block, tail back-substitution
    const std::size_t group = 2 * usz(split_ld(2 * B));
    float* tail_vec = take(usz(2 * (T_ / 4 + 2)) * group);
    float* gwork = take(2 * group);
    const auto gather = [&](int n0, int count, float* dst, std::size_t ldg) noexcept {
        std::fill_n(dst, 2 * ldg, 0.0f);
        for (int a = 0; a < count; ++a) {
            const std::size_t i = usz(n0 + 2 * a - m);
            for (int k = 0; k < K; ++k) {
                dst[usz(a * B + k)] = div[usz(k) * 2 * ld + i];
                dst[ldg + usz(a * B + k)] = div[(usz(k) * 2 + 1) * ld + i];
            }
            dst[usz(a * B + K)] = pi[i];
            dst[ldg + usz(a * B + K)] = pi[ld + i];
        }
    };
    const auto scatter = [&](int n0, int count, const float* src, std::size_t ldg) noexcept {
        for (int a = 0; a < count; ++a) {
            const std::size_t i = usz(n0 + 2 * a - m);
            for (int k = 0; k < K; ++k) {
                div[usz(k) * 2 * ld + i] = src[usz(a * B + k)];
                div[(usz(k) * 2 + 1) * ld + i] = src[ldg + usz(a * B + k)];
            }
            pi[i] = src[usz(a * B + K)];
            pi[ld + i] = src[ldg + usz(a * B + K)];
        }
    };
    for (int parity = 0; parity < 2; ++parity) {
        const int g0 = tail_offset_[usz(2 * (m - 1) + parity)];
        const int g1 = tail_offset_[usz(2 * (m - 1) + parity + 1)];
        float* y = tail_vec + usz(parity * (T_ / 4 + 2)) * group;
        for (int g = g1 - 1; g >= g0; --g) {
            const TailBlock& b = tail_[usz(g)];
            const int bdim = b.count * B;
            const int rows = split_ld(bdim);
            const std::size_t ldb = usz(rows);
            float* yg = y + usz(g - g0) * group;
            gather(b.n0, b.count, gwork, ldb);
            if (b.next_count > 0) {
                const std::size_t ldn = usz(split_ld(b.next_count * B));
                split_gemv(rows, b.next_count * B, cutoff_mat_.data() + b.upper, ldb, yg + group,
                           yg + group + ldn, gwork, gwork + ldb, -1.0f);
            }
            std::fill_n(yg, 2 * ldb, 0.0f);
            split_gemv(rows, bdim, cutoff_mat_.data() + b.inv, ldb, gwork, gwork + ldb, yg,
                       yg + ldb);
            if (g == g0 && b.prev_count > 0) {
                const int prows = split_ld(b.prev_count * B);
                const std::size_t ldp = usz(prows);
                const int n_prev = b.n0 - 2 * b.prev_count;
                gather(n_prev, b.prev_count, gwork, ldp);
                split_gemv(prows, bdim, cutoff_mat_.data() + b.seam, ldp, yg, yg + ldb, gwork,
                           gwork + ldp, -1.0f);
                scatter(n_prev, b.prev_count, gwork, ldp);
            }
        }
    }
    if (m <= n_schur_) {
        const int Ns = n_schur_ - m + 1;
        const int dim = B * Ns;
        const std::size_t lds = usz(split_ld(dim));
        const float* row = schur_row_.data() + scale_offset_[usz(m)];
        const float* col = schur_col_.data() + scale_offset_[usz(m)];
        float* x = take(2 * lds);
        float* work = take(2 * lds);
        for (int c = 0; c < 2; ++c) {
            float* part = x + usz(c) * lds;
            for (int v = 0; v < B; ++v) {
                const float* src = ((v < K) ? div + usz(v) * 2 * ld : pi) + usz(c) * ld;
                for (int i = 0; i < Ns; ++i)
                    part[v * Ns + i] = row[v * Ns + i] * src[i];
            }
        }
        split_lu_solve(dim, cutoff_mat_.data() + schur_offset_[usz(m)], lds,
                       schur_perm_.data() + scale_offset_[usz(m)], x, x + lds, work, work + lds);
        for (int c = 0; c < 2; ++c) {
            const float* part = x + usz(c) * lds;
            for (int v = 0; v < B; ++v) {
                float* dst = ((v < K) ? div + usz(v) * 2 * ld : pi) + usz(c) * ld;
                for (int i = 0; i < Ns; ++i)
                    dst[i] = col[v * Ns + i] * part[v * Ns + i];
            }
        }
    }
    for (int parity = 0; parity < 2; ++parity) {
        const int g0 = tail_offset_[usz(2 * (m - 1) + parity)];
        const int g1 = tail_offset_[usz(2 * (m - 1) + parity + 1)];
        float* y = tail_vec + usz(parity * (T_ / 4 + 2)) * group;
        for (int g = g0; g < g1; ++g) {
            const TailBlock& b = tail_[usz(g)];
            const int rows = split_ld(b.count * B);
            const std::size_t ldb = usz(rows);
            float* yg = y + usz(g - g0) * group;
            if (b.prev_count > 0) {
                const std::size_t ldp = usz(split_ld(b.prev_count * B));
                gather(b.n0 - 2 * b.prev_count, b.prev_count, gwork, ldp);
                split_gemv(rows, b.prev_count * B, cutoff_mat_.data() + b.lower, ldb, gwork,
                           gwork + ldp, yg, yg + ldb, -1.0f);
            }
            scatter(b.n0, b.count, yg, ldb);
        }
    }

    // 3. Recover vor and T from the solved divergence
    for (int k = 0; k < K; ++k) {
        const std::size_t lev = usz(k) * 2 * ld;
        for (int c = 0; c < 2; ++c) {
            const std::size_t part = usz(c) * ld;
            std::fill_n(tmp, ld, 0.0f);
            accumulate_sources(K, C_gw_.data() + usz(k) * usz(K), div + part, 2 * ld, ld_i, tmp);
            const float* OPENLBM_RESTRICT d = div + lev + part;
            float* OPENLBM_RESTRICT rt = rhs_temp + lev + part;
            float* OPENLBM_RESTRICT rv = rhs_vor + lev + part;
            for (int i = 0; i < ld_i; ++i)
                rt[i] -= tmp[i];
            for (int i = 1; i < Nm; ++i)
                rv[i] += cm[i] * d[i - 1];
            for (int i = 0; i + 1 < Nm; ++i)
                rv[i] += cp[i] * d[i + 1];
        }
    }
    solve_vor_temp(m, rhs_vor, rhs_temp, vor, temp, tmp);

    for (int k = 0; k < K; ++k) {
        const std::size_t off = usz(k) * nmodes + ridx;
        save(vor + usz(k) * 2 * ld, z + off);
        save(div + usz(k) * 2 * ld, z + field + off);
        save(temp + usz(k) * 2 * ld, z + 2 * field + off);
    }
    save(pi, z + 3 * field + ridx);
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
