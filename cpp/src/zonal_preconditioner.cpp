#include "zonal_preconditioner.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>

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

// Limit for the dense double-precision work matrices of all build threads together.
constexpr std::size_t kMaxBuildScratchBytes = std::size_t{256} << 20;

// First total wavenumber of m that is not covered by the dense Schur block.
inline int tail_start(int m, int n_schur) noexcept {
    return (m <= n_schur) ? n_schur + 1 : m;
}

} // namespace

struct ZonalPreconditioner::BuildInput {
    const SpectralTransform& spec;
    const Config& cfg;
    const BasicStateView& bs;
    const Couplings& op;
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
    schur_lu_.allocate(schur_offset_[usz(T_ + 1)]);
    schur_row_.assign(scale_offset_[usz(T_ + 1)], 1.0f);
    schur_col_.assign(scale_offset_[usz(T_ + 1)], 1.0f);
    schur_perm_.assign(scale_offset_[usz(T_ + 1)], 0);
    layout_tail();

    // Every buffer is sized here: an exception must not leave the parallel region below. Each
    // worker needs one dense double-precision block of the largest m, so large grids use fewer
    // workers.
    const std::size_t dim_max = usz(B_) * usz(n_schur_);
    const std::size_t dense_max = split_size(static_cast<int>(dim_max), static_cast<int>(dim_max));
    const std::size_t max_workers = std::max<std::size_t>(
        1, kMaxBuildScratchBytes / std::max<std::size_t>(1, dense_max * sizeof(double)));
    const int nthreads = static_cast<int>(std::min<std::size_t>(
        max_workers, usz(SpectralTransform::active_team_size(T_, cfg.num_threads))));
    SpectralTransform::TeamScratchLease lease(spec, nthreads);
    std::vector<BuildScratch> scratch(usz(nthreads));
    const std::size_t ld = usz(split_ld(T_));
    const std::size_t level_mat = 2 * ld * usz(T_);
    const std::size_t blk = split_size(2 * B_, 2 * B_);
    for (auto& sc : scratch) {
        sc.proj_omega.resize(usz(T_) * usz(T_));
        sc.proj_beta.resize(usz(T_) * usz(T_));
        sc.proj_dTdy.resize(usz(T_) * usz(T_));
        sc.lu.resize(level_mat);
        sc.inv_v.resize(level_mat);
        sc.coupled.resize(level_mat);
        sc.inv_T.resize(usz(K_) * level_mat);
        sc.baroc.resize(usz(K_) * level_mat);
        sc.div_entry.resize(usz(K_) * level_mat);
        sc.work.resize(std::max(4 * ld, 4 * usz(split_ld(2 * B_))));
        sc.coef.resize(usz(K_) * usz(K_));
        sc.perm.resize(usz(std::max(T_, 2 * B_)));
        sc.dense.resize(dense_max);
        sc.row_scale.resize(dim_max);
        sc.col_scale.resize(dim_max);
        for (auto* v : {&sc.blk_diag, &sc.blk_upper, &sc.blk_lower, &sc.blk_prev_lower,
                        &sc.blk_seam, &sc.blk_tmp}) {
            v->resize(blk);
        }
    }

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
            build_wavenumber(m, in, scratch[usz(tid)]);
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

void ZonalPreconditioner::layout_tail() {
    std::vector<int> count(usz(2 * T_), 0);
    std::size_t blocks = 0;
    for_each_tail_block(T_, B_, n_schur_, [&](int m, int parity, const TailBlock&, std::size_t) {
        ++count[usz(2 * (m - 1) + parity)];
        ++blocks;
    });
    tail_offset_.assign(usz(2 * T_ + 1), 0);
    for (std::size_t c = 0; c < count.size(); ++c)
        tail_offset_[c + 1] = tail_offset_[c] + count[c];

    tail_.reserve(blocks);
    std::size_t total = 0;
    for_each_tail_block(T_, B_, n_schur_, [&](int, int, TailBlock b, std::size_t size) {
        b.inv += total;
        b.upper += total;
        b.lower += total;
        b.seam += total;
        total += size;
        tail_.push_back(b);
    });
    tail_mat_.allocate(total);
}

void ZonalPreconditioner::build_wavenumber(int m, const BuildInput& in, BuildScratch& sc) {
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
        vor_inv_.data(),
        temp_inv_.data(),
        vor_to_temp_.data(),
        schur_lu_.data(),
        schur_row_.data(),
        schur_col_.data(),
        schur_perm_.data(),
        tail_mat_.data(),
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

std::size_t ZonalPreconditioner::scratch_size() const noexcept {
    const std::size_t ld = usz(split_ld(T_));
    const std::size_t dense = usz(split_ld(B_ * std::max(1, n_schur_)));
    const std::size_t group = 2 * usz(split_ld(2 * B_));
    // vor, T, their right-hand sides, div (K levels each), pi, level work, dense rhs and
    // work, one vector per tail group of both parities plus two group work vectors
    return usz(5 * K_ + 2) * 2 * ld + 4 * dense + usz(2 * (T_ / 4 + 2) + 2) * group;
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
        schur_lu_.data(),
        schur_row_.data(),
        schur_col_.data(),
        schur_perm_.data(),
        tail_offset_.data(),
        tail_.data(),
        tail_mat_.data(),
    };
    dispatch_zonal_apply(m, ctx, r, z, scratch);
}

std::size_t ZonalPreconditioner::memory_bytes() const noexcept {
    const auto bytes = [](const auto& v) {
        return v.capacity() * sizeof(typename std::decay_t<decltype(v)>::value_type);
    };
    return sizeof(*this) + bytes(lap_) + bytes(cor_minus_) + bytes(cor_plus_) + bytes(hydro_G_) +
           bytes(C_gw_) + bytes(level_offset_) + bytes(vor_inv_) + bytes(temp_inv_) +
           bytes(vor_to_temp_) + bytes(schur_offset_) + bytes(scale_offset_) + bytes(schur_lu_) +
           bytes(schur_row_) + bytes(schur_col_) + bytes(schur_perm_) + bytes(tail_offset_) +
           bytes(tail_) + bytes(tail_mat_);
}

} // namespace openlbm::detail
