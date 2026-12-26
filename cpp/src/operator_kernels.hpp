#ifndef OPENLBM_OPERATOR_KERNELS_HPP
#define OPENLBM_OPERATOR_KERNELS_HPP

#include <cstddef>

#include "cpu_dispatch.hpp"
#include "openlbm/grid.hpp"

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

struct ApplyPhase2TileContext {
    const Grid& grid;
    std::size_t level_stride;
    std::size_t tile_width;
    const double* T0;
    const double* bs_u;
    const double* bs_v;
    const double* bs_abs_vor;
    const double* bs_div;
    const double* bs_T;
    const double* bs_dpx;
    const double* bs_dpy;
    const double* bs_sd;
    const double* bs_op;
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

struct ApplyRestContext {
    const Grid& grid;
    const double* T0;
    const double* rayleigh_vor;
    const double* rayleigh_div;
    const double* newtonian_T;
    double pi_damping;
    const double* hdiff_rate;
    const double* hdiff_rate_mom;
    const double* cor_minus;
    const double* cor_plus;
    const double* cor_beta;
    const double* x_vor;
    const double* x_div;
    const double* x_T;
    const double* x_pi;
    double* y_vor;
    double* y_div;
    double* y_T;
    double* y_pi;
};

} // namespace openlbm::detail

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_apply_linear_gw, apply_linear_gw_impl,
                                 (const detail::ApplyLinearGwKernelContext& ctx, const double* x,
                                  double* y),
                                 (ctx, x, y));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_apply_phase2_tile, apply_phase2_tile_impl,
                                 (const detail::ApplyPhase2TileContext& ctx, std::size_t i0,
                                  int len, double* A_p_buf, double* DA_p_buf,
                                  double* sigdot_p_tb_buf, double* omega_p_buf),
                                 (ctx, i0, len, A_p_buf, DA_p_buf, sigdot_p_tb_buf, omega_p_buf));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_apply_phase4_tile, apply_phase4_tile_impl,
                                 (const detail::ApplyPhase4TileContext& ctx, std::size_t i0,
                                  std::size_t len),
                                 (ctx, i0, len));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_apply_rest_m, apply_rest_m_impl,
                                 (const detail::ApplyRestContext& ctx, int m), (ctx, m));

#endif // OPENLBM_OPERATOR_KERNELS_HPP
