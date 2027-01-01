#ifndef OPENLBM_OPERATOR_KERNELS_HPP
#define OPENLBM_OPERATOR_KERNELS_HPP

#include <cstddef>

#include "cpu_dispatch.hpp"
#include "openlbm/grid.hpp"
#include "openlbm/state.hpp"

namespace openlbm::detail {

struct ApplyLinearGwKernelContext {
    const Grid& grid;
    const double* rayleigh_vor;
    const double* rayleigh_div;
    const double* newtonian_T;
    double pi_damping;
    const double* hdiff_rate;
    const double* hdiff_rate_mom;
    const double* C_gw;
    const double* T0;
    int nthreads;
    int batch_tile;
    double* buf_d;
    double* buf_t;
    double* buf_aux;
    double* buf_pi;
    int* mode_idx;
};

inline constexpr std::size_t kSmallApplyTile = 128;
inline constexpr std::size_t kMaxApplyTile = 512;
static_assert(kMaxApplyTile % kSmallApplyTile == 0);

struct ApplyPhase2TileContext {
    const Grid& grid;
    std::size_t level_stride;
    std::size_t tile_size;
    const double* T0;
    const double* bs_packed; // [ntiles][K][7][tile_size], ordered by grid.top_to_bot
    const double* bs_dpx;
    const double* bs_dpy;
    double* u_p;
    double* v_p;
    double* vor_p;
    double* div_p;
    double* T_p;
    const double* dpi_p_dx;
    const double* dpi_p_dy;
    double* T_flux_y;
    double* dpi_dt_grid;
};

struct ApplyPhase4TileContext {
    const Grid& grid;
    const double* T0;
    const double* rayleigh_vor;
    const double* rayleigh_div;
    const double* newtonian_T;
    double pi_damping;
    const double* hdiff_rate;
    const double* hdiff_rate_mom;
    const double* x_vor;
    const double* x_div;
    const double* x_T;
    const double* x_pi;
    const double* ke_spec;
    double* y_vor;
    double* y_div;
    double* y_T;
    double* y_pi;
};

struct RestPhysics {
    const Grid& grid;
    const Config& cfg;
    const double* T0;
};

// Maximum number of real spectral coefficients per resting-state tile.
inline constexpr int kRestTile = 384;
static_assert(kRestTile % 8 == 0);

struct ApplyRestContext {
    RestPhysics physics;
    const double* hdiff_rate;
    const double* hdiff_rate_mom;
    const double* cor_minus;
    const double* cor_plus;
    const double* cor_beta;
    const double* x;
    double* y;
};

// Reused across orders and stages of an entire resting-state trajectory.
// Group the coefficients for one vertical iteration in one cache line.
struct alignas(64) RestLevel {
    int k;
    double ds;
    double diag, full, c_pi;
    double rayleigh_vor, rayleigh_div;
    std::byte padding[sizeof(double)]; // complete the cache line explicitly
};

// A horizontal slice through all levels. The public state holds contiguous
// ranges of one or more orders. The time stepper packs consecutive orders
// of one degree. Adjacent degrees can reside in a rolling buffer.
struct RestSlice {
    int first_m;
    int count;
    int pitch;
    int lower;
    int upper;
    const double* beta;
    const double* minus;
    const double* plus;
    const double* lap;
    const double* hd_mom;
    const double* hd_T;
    const double* x;
    double* y;
    const RestLevel* levels = nullptr; // packed orders only
};

// One IMEX solve at degree n, with B columns packed in each field.
// The predictor and corrector in a pair can have different n.
struct RestOrderSolve {
    int n;
    const double* rhs;
    double* out;
};

struct RestImexFactors {
    const Grid& grid;
    const double* T0;
    const double* lu; // Schur factors with reciprocal U diagonal
    const int* piv;
    const double* inv_vor;
    const double* inv_T;
    double inv_pi;
    double alpha;
};

} // namespace openlbm::detail

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_apply_linear_gw, apply_linear_gw_impl,
                                 (const detail::ApplyLinearGwKernelContext& ctx, const double* x,
                                  double* y),
                                 (ctx, x, y));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_apply_phase2_tile, apply_phase2_tile_impl,
                                 (const detail::ApplyPhase2TileContext& ctx, std::size_t i0,
                                  int len),
                                 (ctx, i0, len));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_apply_phase4_tile, apply_phase4_tile_impl,
                                 (const detail::ApplyPhase4TileContext& ctx, std::size_t i0,
                                  std::size_t len),
                                 (ctx, i0, len));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_apply_rest_tile, apply_rest_tile_impl,
                                 (const detail::ApplyRestContext& ctx, int first, int len),
                                 (ctx, first, len));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_apply_rest_orders, apply_rest_orders_impl,
                                 (const detail::RestPhysics& physics,
                                  const detail::RestSlice& tile),
                                 (physics, tile));
OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_solve_rest_orders, solve_rest_orders_impl,
                                 (const detail::RestImexFactors& ctx, int B, int first_m,
                                  const detail::RestOrderSolve* jobs, int count, double* work),
                                 (ctx, B, first_m, jobs, count, work));

// Both full and Schur IMEX factors store 1 / U(i,i) at LU[i*n+i].
OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_lu_solve_multi, lu_solve_multi_impl,
                                 (int n, int B, const double* LU, const int* piv, const double* rhs,
                                  double* x),
                                 (n, B, LU, piv, rhs, x));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_add_hydrostatic_tile, add_hydrostatic_tile_impl,
                                 (const Grid& grid, int B, double scale, const double* T0,
                                  const double* pi, const double* temperature, double* out),
                                 (grid, B, scale, T0, pi, temperature, out));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(
    void, dispatch_backsub_cgw_and_scatter_tile, backsub_cgw_and_scatter_tile_impl,
    (const Grid& grid, int B, int n, bool has_m0, int npairs, const int* pair_idx, double alpha,
     double alpha_inv_a_pi, const double* T0, const double* inv_a_T, const double* D_sol_buf,
     const double* rT_hat_buf, const double* rpi_hat_buf, double* x_div, double* x_T, double* x_pi),
    (grid, B, n, has_m0, npairs, pair_idx, alpha, alpha_inv_a_pi, T0, inv_a_T, D_sol_buf,
     rT_hat_buf, rpi_hat_buf, x_div, x_T, x_pi));

#endif // OPENLBM_OPERATOR_KERNELS_HPP
