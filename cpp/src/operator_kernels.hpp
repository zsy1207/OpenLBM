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
    const double* u_p;
    const double* v_p;
    double* vor_p;
    double* div_p;
    const double* T_p;
    const double* dpi_p_dx;
    const double* dpi_p_dy;
    double* Fu;
    double* Fv;
    double* T_flux_x;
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

namespace openlbm::kernels::baseline {

void apply_linear_gw_impl(const detail::ApplyLinearGwKernelContext& ctx, const double* x,
                          double* y) noexcept;

void apply_phase2_tile_impl(const detail::ApplyPhase2TileContext& ctx, std::size_t i0, int len,
                            double* A_p_buf, double* DA_p_buf, double* sigdot_p_tb_buf,
                            double* omega_p_buf) noexcept;

void apply_phase4_tile_impl(const detail::ApplyPhase4TileContext& ctx, std::size_t i0,
                            std::size_t len) noexcept;

void apply_rest_m_impl(const detail::ApplyRestContext& ctx, int m) noexcept;

} // namespace openlbm::kernels::baseline

#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
namespace openlbm::kernels::avx2 {

void apply_linear_gw_impl(const detail::ApplyLinearGwKernelContext& ctx, const double* x,
                          double* y) noexcept;

void apply_phase2_tile_impl(const detail::ApplyPhase2TileContext& ctx, std::size_t i0, int len,
                            double* A_p_buf, double* DA_p_buf, double* sigdot_p_tb_buf,
                            double* omega_p_buf) noexcept;

void apply_phase4_tile_impl(const detail::ApplyPhase4TileContext& ctx, std::size_t i0,
                            std::size_t len) noexcept;

void apply_rest_m_impl(const detail::ApplyRestContext& ctx, int m) noexcept;

} // namespace openlbm::kernels::avx2
#endif

namespace openlbm::detail {

inline void dispatch_apply_linear_gw(const ApplyLinearGwKernelContext& ctx, const double* x,
                                     double* y) noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (use_avx2_fma()) {
        kernels::avx2::apply_linear_gw_impl(ctx, x, y);
        return;
    }
#endif
    kernels::baseline::apply_linear_gw_impl(ctx, x, y);
}

inline void dispatch_apply_phase2_tile(const ApplyPhase2TileContext& ctx, std::size_t i0, int len,
                                       double* A_p_buf, double* DA_p_buf, double* sigdot_p_tb_buf,
                                       double* omega_p_buf) noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (use_avx2_fma()) {
        kernels::avx2::apply_phase2_tile_impl(ctx, i0, len, A_p_buf, DA_p_buf, sigdot_p_tb_buf,
                                              omega_p_buf);
        return;
    }
#endif
    kernels::baseline::apply_phase2_tile_impl(ctx, i0, len, A_p_buf, DA_p_buf, sigdot_p_tb_buf,
                                              omega_p_buf);
}

inline void dispatch_apply_phase4_tile(const ApplyPhase4TileContext& ctx, std::size_t i0,
                                       std::size_t len) noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (use_avx2_fma()) {
        kernels::avx2::apply_phase4_tile_impl(ctx, i0, len);
        return;
    }
#endif
    kernels::baseline::apply_phase4_tile_impl(ctx, i0, len);
}

inline void dispatch_apply_rest_m(const ApplyRestContext& ctx, int m) noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (use_avx2_fma()) {
        kernels::avx2::apply_rest_m_impl(ctx, m);
        return;
    }
#endif
    kernels::baseline::apply_rest_m_impl(ctx, m);
}

} // namespace openlbm::detail

#endif // OPENLBM_OPERATOR_KERNELS_HPP
