#ifndef OPENLBM_KERNELS_SPECTRAL_KERNELS_HPP
#define OPENLBM_KERNELS_SPECTRAL_KERNELS_HPP

#include "cpu_dispatch.hpp"
#include "openlbm/portability.hpp"

#include <cstddef>

namespace openlbm::kernels {

constexpr int kSpectralFftBatch = 4;
constexpr int kSpectralVectorBatch = 4;
constexpr int kSpectralScalarBatch = 8;

struct SpectralDataView {
    int T = 0;
    int nlat = 0;
    int nh = 0;
    int nlon = 0;
    int nmodes = 0;
    const int* m_real_offset = nullptr;
    const double* inv_lap = nullptr;
    const double* stage_tw_re = nullptr;
    const double* stage_tw_im = nullptr;
    const int* even_offset = nullptr;
    const int* odd_offset = nullptr;
    const int* even_count = nullptr;
    const int* odd_count = nullptr;
    const double* P_even = nullptr;
    const double* P_odd = nullptr;
    const double* H_even = nullptr;
    const double* H_odd = nullptr;
    const double* w_half_nh = nullptr;
    const double* w_vec_nh = nullptr;
    const double* inv_a_cos_nh = nullptr;
};

struct SpectralScratchView {
    double* sA_re = nullptr;
    double* sA_im = nullptr;
    double* aA_re = nullptr;
    double* aA_im = nullptr;
    double* sB_re = nullptr;
    double* sB_im = nullptr;
    double* aB_re = nullptr;
    double* aB_im = nullptr;
    double* fft_buf0_re = nullptr;
    double* fft_buf0_im = nullptr;
    double* fft_buf1_re = nullptr;
    double* fft_buf1_im = nullptr;
    double* g_sym = nullptr;
    double* g_asym = nullptr;
    double* c_pack = nullptr;
};

#define OPENLBM_DECLARE_SPECTRAL_KERNELS(NS, ATTR)                                              \
namespace NS {                                                                                  \
ATTR void g2s_2d_impl(                                                                          \
    const SpectralDataView& d,                                                                  \
    const double* OPENLBM_RESTRICT grid_in,                                                     \
    double* OPENLBM_RESTRICT spec_out,                                                          \
    SpectralScratchView& sc                                                                     \
) noexcept;                                                                                     \
ATTR void s2g_2d_impl(                                                                          \
    const SpectralDataView& d,                                                                  \
    const double* OPENLBM_RESTRICT spec_in,                                                     \
    double* OPENLBM_RESTRICT grid_out,                                                          \
    SpectralScratchView& sc                                                                     \
) noexcept;                                                                                     \
ATTR void g2s_batch_impl(                                                                       \
    const SpectralDataView& d,                                                                  \
    const double* grid_in,                                                                      \
    double* spec_out,                                                                           \
    int nlev,                                                                                   \
    std::size_t grid_stride,                                                                    \
    SpectralScratchView& sc                                                                     \
) noexcept;                                                                                     \
ATTR void s2g_batch_impl(                                                                       \
    const SpectralDataView& d,                                                                  \
    const double* spec_in,                                                                      \
    double* grid_out,                                                                           \
    int nlev,                                                                                   \
    std::size_t grid_stride,                                                                    \
    SpectralScratchView& sc                                                                     \
) noexcept;                                                                                     \
ATTR void grad_2d_impl(                                                                         \
    const SpectralDataView& d,                                                                  \
    const double* OPENLBM_RESTRICT f_spec,                                                      \
    double* OPENLBM_RESTRICT df_dx,                                                             \
    double* OPENLBM_RESTRICT df_dy,                                                             \
    SpectralScratchView& sc                                                                     \
) noexcept;                                                                                     \
ATTR void vordiv_to_uv_2d_impl(                                                                 \
    const SpectralDataView& d,                                                                  \
    const double* OPENLBM_RESTRICT vor_spec,                                                    \
    const double* OPENLBM_RESTRICT div_spec,                                                    \
    double* OPENLBM_RESTRICT u_grid,                                                            \
    double* OPENLBM_RESTRICT v_grid,                                                            \
    SpectralScratchView& sc                                                                     \
) noexcept;                                                                                     \
ATTR void vordiv_to_uv_batch_impl(                                                              \
    const SpectralDataView& d,                                                                  \
    const double* vor_spec,                                                                     \
    const double* div_spec,                                                                     \
    double* u_grid,                                                                             \
    double* v_grid,                                                                             \
    int nlev,                                                                                   \
    std::size_t grid_stride,                                                                    \
    SpectralScratchView& sc                                                                     \
) noexcept;                                                                                     \
ATTR void curl_div_2d_impl(                                                                     \
    const SpectralDataView& d,                                                                  \
    const double* OPENLBM_RESTRICT A_grid,                                                      \
    const double* OPENLBM_RESTRICT B_grid,                                                      \
    double* OPENLBM_RESTRICT curl_spec,                                                         \
    double* OPENLBM_RESTRICT div_spec,                                                          \
    SpectralScratchView& sc                                                                     \
) noexcept;                                                                                     \
ATTR void curl_div_batch_impl(                                                                  \
    const SpectralDataView& d,                                                                  \
    const double* A_grid,                                                                       \
    const double* B_grid,                                                                       \
    double* curl_spec,                                                                          \
    double* div_spec,                                                                           \
    int nlev,                                                                                   \
    std::size_t grid_stride,                                                                    \
    SpectralScratchView& sc                                                                     \
) noexcept;                                                                                     \
ATTR void zonal_projection_matrix_impl(                                                         \
    const SpectralDataView& d,                                                                  \
    int m,                                                                                      \
    const double* g_lat,                                                                        \
    double* M_out,                                                                              \
    SpectralScratchView& sc                                                                     \
) noexcept;                                                                                     \
}  // namespace NS

OPENLBM_DECLARE_SPECTRAL_KERNELS(baseline, OPENLBM_INTERNAL)

#if defined(OPENLBM_ENABLE_RUNTIME_AVX2) && (defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC)))
OPENLBM_DECLARE_SPECTRAL_KERNELS(avx2, OPENLBM_INTERNAL OPENLBM_NOINLINE)
#endif

#undef OPENLBM_DECLARE_SPECTRAL_KERNELS

}  // namespace openlbm::kernels

#endif  // OPENLBM_KERNELS_SPECTRAL_KERNELS_HPP
