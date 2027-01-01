#include "baseline_isa_guard.hpp"

#include "time_step.hpp"

#include "damping_floor.hpp"
#include "omp_bounds.hpp"
#include "openlbm/operator.hpp"
#include "ordered_kernels.hpp"
#include "slab_basis.hpp"
#include "vertical_recurrence_detail.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace openlbm::detail {

bool RestIntegrator::run(const LinearOperator& op, double* x, const double* forcing,
                         double* initial_gw, double dt, int nsteps, bool use_rk4) {
    const auto& grid = op.grid_;
    if (!op.bs_ || !op.bs_->is_rest || grid.T < 1) return false;
    const auto& cfg = op.cfg_;
    const ApplyRestContext ctx{{grid, cfg, op.bs_->T0.data()},
                               op.hdiff_rate_.data(),
                               op.hdiff_rate_mom_.data(),
                               op.cor_minus_.data(),
                               op.cor_plus_.data(),
                               op.cor_beta_.data(),
                               x,
                               x};

    std::array<RestLevel, Grid::kMaxNlev> levels;
    for (int p = 0; p < grid.nlev; ++p) {
        const int k = grid.top_to_bot[p];
        const auto h = make_hydrostatic_level(grid, p, k, ctx.physics.T0[k]);
        levels[p] = {
            k, grid.dsigma_tb[p], h.diag, h.full, h.c_pi, cfg.rayleigh_vor[k], cfg.rayleigh_div[k],
            {}};
    }

    auto integrate = [&](const RestImexFactors* factors) {
        const int K = grid.nlev;
        // Prefer wide solves unless they leave too few independent blocks.
        const int team = omp_capped_team_size(cfg.num_threads);
        const int preferred = use_rk4 || grid.T + 1 < 8 * team ? 8 : 16;
        const int width = grid.T + 1 < 4 * team ? 4 : preferred;
        const int groups = grid.T / (width / 2) + 1;
        const int nthreads = std::min(groups, team);
        const int fields = 3 * K + 1;
        const int stride = fields * width;

        auto make_block = [&](int group) {
            const int m0 = group * (width / 2);
            const int rows = grid.T - std::max(1, m0) + 1;
            return RestOrderBlock{ctx, m0, width, rows, fields, stride, levels.data()};
        };
        // Rows get shorter with m. Worker i starts at block i and can
        // reuse its space for every subsequent dynamically assigned block,
        // even if the OpenMP runtime supplies fewer workers than requested.
        std::size_t offsets[kMaxOmpThreadsCap + 1]{};
        for (int i = 0; i < nthreads; ++i) {
            const auto block = make_block(i);
            const auto size = static_cast<std::size_t>(stride) *
                                  (block.workspace_rows(factors) + (forcing ? block.rows : 0)) +
                              block.rows * 3 * width;
            offsets[i + 1] = offsets[i] + checked_align_up(size, kAlignDoubles);
        }
        auto storage = alloc_aligned_doubles(offsets[nthreads]);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
            const int active = omp_get_num_threads();
#else
            const int tid = 0;
            const int active = 1;
#endif
            double* scratch = storage.get() + offsets[tid];
            auto process = [&](int group) {
                const auto block = make_block(group);
                dispatch_advance_rest(block, scratch, forcing, initial_gw, dt, nsteps, factors);
            };
            process(tid);
#pragma omp for schedule(dynamic, 1)
            for (int group = active; group < groups; ++group)
                process(group);
        }
    };
    if (use_rk4) {
        integrate(nullptr);
        return true;
    }
    const int K = grid.nlev;
    const double half = dt * 0.5;
    const auto lu = op.ensure_imex_lu(half);
    if (!lu->full_lu.empty()) return false;
    if (initial_gw) op.apply_linear_gw(x, initial_gw);

    // Compute diagonal reciprocals in the baseline TU, just as solve_imex_step
    // does. Retain one immutable LU snapshot throughout this integration.
    std::vector<double> inv_v(grid.T * K), inv_t(grid.T * K);
    for (int n = 1; n <= grid.T; ++n) {
        for (int k = 0; k < K; ++k) {
            inv_v[(n - 1) * K + k] =
                1.0 / safe_imex_denom(1.0 + half * (cfg.rayleigh_vor[k] + op.hdiff_rate_mom_[n]));
            inv_t[(n - 1) * K + k] = 1.0 / (1.0 + half * (cfg.newtonian_T[k] + op.hdiff_rate_[n]));
        }
    }
    const RestImexFactors factors{grid,
                                  op.bs_->T0.data(),
                                  lu->lu.data(),
                                  lu->piv.data(),
                                  inv_v.data(),
                                  inv_t.data(),
                                  1.0 / safe_imex_denom(1.0 + half * cfg.pi_damping),
                                  half};
    integrate(&factors);
    return true;
}
} // namespace openlbm::detail
