#ifndef OPENLBM_SPECTRAL_KERNELS_HPP
#define OPENLBM_SPECTRAL_KERNELS_HPP

#include <cstddef>
#include <memory>
#include <vector>

#include "cpu_dispatch.hpp"
#include "latitude_batch.hpp"
#include "openlbm/spectral.hpp"

namespace openlbm {

struct SpectralTransform::ThreadScratch {
    static constexpr std::size_t kAlignment = 64;
    // One aligned workspace for two sets of four Legendre panels, four FFT
    // buffers, the symmetric/antisymmetric latitude vectors and packed modes.
    std::vector<double> storage;
    std::size_t panel_stride = 0, fft_stride = 0, lat_stride = 0;
};

namespace detail {

struct SpectralKernelContext {
    static constexpr int kFftBatch = kLatitudeBatch;
    static constexpr int kVectorBatch = SpectralTransform::kVectorBatch;
    static constexpr int kScalarBatch = SpectralTransform::kScalarBatch;

    int T;
    int nlat;
    int nh;
    int nlon;
    int nmodes;
    bool is_pow2_nlon;
    const SpectralTransform::FftStage* fft_stages;
    int num_fft_stages;

    const double* stage_tw_re;
    const double* stage_tw_im;
    const int* even_offset;
    const int* odd_offset;
    const int* even_count;
    const int* odd_count;
    const double* P_even;
    const double* P_odd;
    const double* H_even;
    const double* H_odd;
    const double* w_half_nh;
    const double* w_vec_nh;
    const double* inv_a_cos_nh;
    const int* m_real_offset;
    const double* inv_lap;
    bool interleaved = false;
};

struct SpectralScratchView {
    double* sA_re;
    double* sA_im;
    double* aA_re;
    double* aA_im;
    double* sB_re;
    double* sB_im;
    double* aB_re;
    double* aB_im;
    double* fft_buf0_re;
    double* fft_buf0_im;
    double* fft_buf1_re;
    double* fft_buf1_im;
    double* g_sym;
    double* g_asym;
    double* c_pack;
};

inline SpectralScratchView make_scratch_view(SpectralTransform::ThreadScratch& sc) noexcept {
    // init_scratch reserves one less than a cache line of alignment slack.
    std::size_t space = sc.storage.size() * sizeof(double);
    void* raw = sc.storage.data();
    double* panels = static_cast<double*>(
        std::align(SpectralTransform::ThreadScratch::kAlignment, sizeof(double), raw, space));
    const auto p = sc.panel_stride;
    const auto f = sc.fft_stride;
    const auto l = sc.lat_stride;
    double* fft = panels + 8 * p;
    double* sym = fft + 4 * f;
    return SpectralScratchView{
        panels,
        panels + p,
        panels + 2 * p,
        panels + 3 * p,
        panels + 4 * p,
        panels + 5 * p,
        panels + 6 * p,
        panels + 7 * p,
        fft,
        fft + f,
        fft + 2 * f,
        fft + 3 * f,
        sym,
        sym + l,
        sym + 2 * l,
    };
}

} // namespace detail
} // namespace openlbm

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_g2s_2d, g2s_2d_impl,
                                 (const detail::SpectralKernelContext& ctx, const double* grid_in,
                                  double* spec_out, const detail::SpectralScratchView& sc),
                                 (ctx, grid_in, spec_out, sc));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_s2g_2d, s2g_2d_impl,
                                 (const detail::SpectralKernelContext& ctx, const double* spec_in,
                                  double* grid_out, const detail::SpectralScratchView& sc),
                                 (ctx, spec_in, grid_out, sc));

OPENLBM_DUAL_ISA_PANEL_KERNEL_NOEXCEPT(
    void, dispatch_g2s_batch, g2s_batch_impl, g2s_batch_panels_impl, g2s_batch_packed_impl,
    (const detail::SpectralKernelContext& ctx, const double* grid_in, double* spec_out, int nlev,
     std::size_t grid_stride, const detail::SpectralScratchView& sc),
    (ctx, grid_in, spec_out, nlev, grid_stride, sc));

OPENLBM_DUAL_ISA_PANEL_KERNEL_NOEXCEPT(void, dispatch_g2s_batch_multi, g2s_batch_multi_impl,
                                       g2s_batch_multi_panels_impl, g2s_batch_multi_packed_impl,
                                       (const detail::SpectralKernelContext& ctx,
                                        const double* const* grid_in, double* const* spec_out,
                                        int nfields, int nlev, std::size_t grid_stride,
                                        const detail::SpectralScratchView& sc),
                                       (ctx, grid_in, spec_out, nfields, nlev, grid_stride, sc));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_s2g_batch, s2g_batch_impl,
                                 (const detail::SpectralKernelContext& ctx, const double* spec_in,
                                  double* grid_out, int nlev, std::size_t grid_stride,
                                  const detail::SpectralScratchView& sc),
                                 (ctx, spec_in, grid_out, nlev, grid_stride, sc));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_s2g_batch_multi, s2g_batch_multi_impl,
                                 (const detail::SpectralKernelContext& ctx,
                                  const double* const* spec_in, double* const* grid_out,
                                  int nfields, int nlev, std::size_t grid_stride,
                                  const detail::SpectralScratchView& sc),
                                 (ctx, spec_in, grid_out, nfields, nlev, grid_stride, sc));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_grad_2d, grad_2d_impl,
                                 (const detail::SpectralKernelContext& ctx, const double* f_spec,
                                  double* df_dx, double* df_dy,
                                  const detail::SpectralScratchView& sc),
                                 (ctx, f_spec, df_dx, df_dy, sc));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_vordiv_to_uv_2d, vordiv_to_uv_2d_impl,
                                 (const detail::SpectralKernelContext& ctx, const double* vor_spec,
                                  const double* div_spec, double* u_grid, double* v_grid,
                                  const detail::SpectralScratchView& sc),
                                 (ctx, vor_spec, div_spec, u_grid, v_grid, sc));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_vordiv_to_uv_batch, vordiv_to_uv_batch_impl,
                                 (const detail::SpectralKernelContext& ctx, const double* vor_spec,
                                  const double* div_spec, double* u_grid, double* v_grid, int nlev,
                                  std::size_t grid_stride, const detail::SpectralScratchView& sc),
                                 (ctx, vor_spec, div_spec, u_grid, v_grid, nlev, grid_stride, sc));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_curl_div_2d, curl_div_2d_impl,
                                 (const detail::SpectralKernelContext& ctx, const double* A_grid,
                                  const double* B_grid, double* curl_spec, double* div_spec,
                                  const detail::SpectralScratchView& sc),
                                 (ctx, A_grid, B_grid, curl_spec, div_spec, sc));

OPENLBM_DUAL_ISA_PANEL_KERNEL_NOEXCEPT(
    void, dispatch_curl_div_batch, curl_div_batch_impl, curl_div_batch_panels_impl,
    curl_div_batch_packed_impl,
    (const detail::SpectralKernelContext& ctx, const double* A_grid, const double* B_grid,
     double* curl_spec, double* div_spec, int nlev, std::size_t grid_stride,
     const detail::SpectralScratchView& sc),
    (ctx, A_grid, B_grid, curl_spec, div_spec, nlev, grid_stride, sc));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_zonal_projection_matrix,
                                 zonal_projection_matrix_impl,
                                 (const detail::SpectralKernelContext& ctx, int m,
                                  const double* g_lat, double* M_out,
                                  const detail::SpectralScratchView& sc),
                                 (ctx, m, g_lat, M_out, sc));

#endif // OPENLBM_SPECTRAL_KERNELS_HPP
