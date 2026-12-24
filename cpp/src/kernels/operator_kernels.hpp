#ifndef OPENLBM_KERNELS_OPERATOR_KERNELS_HPP
#define OPENLBM_KERNELS_OPERATOR_KERNELS_HPP

#include "cpu_dispatch.hpp"
#include "openlbm/grid.hpp"
#include "openlbm/portability.hpp"

#include <complex>
#include <cstddef>

namespace openlbm::kernels {

constexpr int kOperatorApplyTile = 64;

struct ApplyPhase2Params {
    int K = 0;
    std::size_t level_stride = 0;
    double r_gas = 0.0;
    double kappa = 0.0;
    const int* top_to_bot = nullptr;
    const double* dsigma = nullptr;
    const double* alpha_tb = nullptr;
    const Grid::MassFluxLayer* mass_flux_tb = nullptr;
    const double* T0 = nullptr;
    const double* bs_u = nullptr;
    const double* bs_v = nullptr;
    const double* bs_abs_vor = nullptr;
    const double* bs_div = nullptr;
    const double* bs_T = nullptr;
    const double* bs_dpx = nullptr;
    const double* bs_dpy = nullptr;
    const double* bs_sd = nullptr;
    const double* bs_op = nullptr;
    const double* u_p = nullptr;
    const double* v_p = nullptr;
    double* vor_p = nullptr;
    double* div_p = nullptr;
    const double* T_p = nullptr;
    const double* dpi_p_dx = nullptr;
    const double* dpi_p_dy = nullptr;
    double* dpi_dt_grid = nullptr;
    double* Fu = nullptr;
    double* Fv = nullptr;
    double* T_flux_x = nullptr;
    double* T_flux_y = nullptr;
};

#define OPENLBM_DECLARE_OPERATOR_KERNELS(NS, ATTR)                                              \
namespace NS {                                                                                  \
ATTR void lu_factor_double(int n, double* A, int* piv) noexcept;                                \
ATTR void lu_factor_cdouble(int n, std::complex<double>* A, int* piv) noexcept;                 \
ATTR void lu_factor_cfloat(int n, std::complex<float>* A, int* piv) noexcept;                   \
ATTR void lu_solve_double(                                                                      \
    int n, const double* OPENLBM_RESTRICT LU, const int* OPENLBM_RESTRICT piv,                  \
    double* OPENLBM_RESTRICT b, double* OPENLBM_RESTRICT x                                      \
) noexcept;                                                                                     \
ATTR void lu_solve_cdouble(                                                                     \
    int n, const std::complex<double>* OPENLBM_RESTRICT LU, const int* OPENLBM_RESTRICT piv,    \
    std::complex<double>* OPENLBM_RESTRICT b, std::complex<double>* OPENLBM_RESTRICT x          \
) noexcept;                                                                                     \
ATTR void lu_solve_cfloat(                                                                      \
    int n, const std::complex<float>* OPENLBM_RESTRICT LU, const int* OPENLBM_RESTRICT piv,     \
    std::complex<float>* OPENLBM_RESTRICT b, std::complex<float>* OPENLBM_RESTRICT x            \
) noexcept;                                                                                     \
ATTR void lu_solve_cfloat_to_cdouble(                                                           \
    int n, const std::complex<float>* OPENLBM_RESTRICT LU, const int* OPENLBM_RESTRICT piv,     \
    std::complex<double>* OPENLBM_RESTRICT b, std::complex<double>* OPENLBM_RESTRICT x          \
) noexcept;                                                                                     \
ATTR void lu_solve_multi_double(                                                                \
    int n, int B,                                                                               \
    const double* OPENLBM_RESTRICT LU,                                                          \
    const int* OPENLBM_RESTRICT piv,                                                            \
    const double* OPENLBM_RESTRICT rhs,                                                         \
    double* OPENLBM_RESTRICT x                                                                  \
) noexcept;                                                                                     \
ATTR void solve_zonal_vor_temp_level(                                                           \
    int Nm, int k, std::size_t m_mat_off, std::size_t m_piv_off,                                \
    const std::complex<float>* Lvor_lu, const int* Lvor_piv,                                    \
    const std::complex<float>* LT_lu, const int* LT_piv, const float* CTv_im,                   \
    std::complex<double>* OPENLBM_RESTRICT vk, std::complex<double>* OPENLBM_RESTRICT tk,       \
    std::complex<double>* OPENLBM_RESTRICT z_tmp                                                \
) noexcept;                                                                                     \
ATTR void cfloat_gemm_sub(                                                                      \
    int dc, int dn,                                                                             \
    const std::complex<float>* OPENLBM_RESTRICT C,                                              \
    const std::complex<float>* OPENLBM_RESTRICT W,                                              \
    std::complex<float>* OPENLBM_RESTRICT B                                                     \
) noexcept;                                                                                     \
ATTR void imex_row_tile_accum(                                                                  \
    int K, int B, double row_scale,                                                             \
    const double* OPENLBM_RESTRICT M_row,                                                       \
    const double* OPENLBM_RESTRICT X,                                                           \
    double* OPENLBM_RESTRICT out_row                                                            \
) noexcept;                                                                                     \
ATTR void apply_phase2_tile(                                                                    \
    const ApplyPhase2Params& params,                                                            \
    std::size_t i0,                                                                             \
    int len,                                                                                    \
    double* OPENLBM_RESTRICT A_p_buf,                                                           \
    double* OPENLBM_RESTRICT DA_p_buf,                                                          \
    double* OPENLBM_RESTRICT sigdot_p_tb_buf,                                                   \
    double* OPENLBM_RESTRICT omega_p_buf                                                        \
) noexcept;                                                                                     \
}  // namespace NS

OPENLBM_DECLARE_OPERATOR_KERNELS(baseline, OPENLBM_INTERNAL)

#if defined(OPENLBM_ENABLE_RUNTIME_AVX2) && (defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC)))
OPENLBM_DECLARE_OPERATOR_KERNELS(avx2, OPENLBM_INTERNAL OPENLBM_NOINLINE)
#endif

#undef OPENLBM_DECLARE_OPERATOR_KERNELS

}  // namespace openlbm::kernels

#endif  // OPENLBM_KERNELS_OPERATOR_KERNELS_HPP
