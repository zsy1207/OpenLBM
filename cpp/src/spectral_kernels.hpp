#ifndef OPENLBM_SPECTRAL_KERNELS_HPP
#define OPENLBM_SPECTRAL_KERNELS_HPP

#include <cstddef>
#include <vector>

#include "cpu_dispatch.hpp"
#include "openlbm/spectral.hpp"

namespace openlbm {

struct SpectralTransform::ThreadScratch {
    std::vector<double> sA_re, sA_im, aA_re, aA_im; // [kVectorBatch * ((T+1) * nh + 8)]
    std::vector<double> sB_re, sB_im, aB_re, aB_im; // [kVectorBatch * ((T+1) * nh + 8)]
    std::vector<double> fft_buf0_re, fft_buf0_im;   // [nlon * kFftBatch]
    std::vector<double> fft_buf1_re, fft_buf1_im;   // [nlon * kFftBatch]
    std::vector<double> g_sym, g_asym;              // [nh]
    std::vector<double> c_pack;                     // [8 * ((T+2)/2 + 1) * kVectorBatch]
};

namespace detail {

struct SpectralKernelContext {
    static constexpr int kFftBatch = 4;
    static constexpr int kVectorBatch = SpectralTransform::kVectorBatch;
    static constexpr int kScalarBatch = SpectralTransform::kScalarBatch;

    int T;
    int nlat;
    int nh;
    int nlon;
    int nmodes;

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
    return SpectralScratchView{
        sc.sA_re.data(),       sc.sA_im.data(),       sc.aA_re.data(),       sc.aA_im.data(),
        sc.sB_re.data(),       sc.sB_im.data(),       sc.aB_re.data(),       sc.aB_im.data(),
        sc.fft_buf0_re.data(), sc.fft_buf0_im.data(), sc.fft_buf1_re.data(), sc.fft_buf1_im.data(),
        sc.g_sym.data(),       sc.g_asym.data(),      sc.c_pack.data(),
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

OPENLBM_DETAIL_DECLARE_DUAL_ISA_KERNEL(void, g2s_batch_impl,
                                       (const detail::SpectralKernelContext& ctx,
                                        const double* grid_in, double* spec_out, int nlev,
                                        std::size_t grid_stride,
                                        const detail::SpectralScratchView& sc),
                                       noexcept);
OPENLBM_DETAIL_DECLARE_AVX2_KERNEL(void, g2s_batch_panels_impl,
                                   (const detail::SpectralKernelContext& ctx, const double* grid_in,
                                    double* spec_out, int nlev, std::size_t grid_stride,
                                    const detail::SpectralScratchView& sc),
                                   noexcept);
OPENLBM_DETAIL_DECLARE_AVX2_KERNEL(void, g2s_batch_packed_impl,
                                   (const detail::SpectralKernelContext& ctx, const double* grid_in,
                                    double* spec_out, int nlev, std::size_t grid_stride,
                                    const detail::SpectralScratchView& sc),
                                   noexcept);
namespace openlbm::detail {
inline void dispatch_g2s_batch(const detail::SpectralKernelContext& ctx, const double* grid_in,
                               double* spec_out, int nlev, std::size_t grid_stride,
                               const detail::SpectralScratchView& sc) noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (::openlbm::detail::use_avx2_fma_analysis_panels()) {
        ::openlbm::kernels::avx2::g2s_batch_panels_impl(ctx, grid_in, spec_out, nlev, grid_stride,
                                                        sc);
        return;
    }
    if (::openlbm::detail::use_avx2_fma_analysis_packed()) {
        ::openlbm::kernels::avx2::g2s_batch_packed_impl(ctx, grid_in, spec_out, nlev, grid_stride,
                                                        sc);
        return;
    }
#endif
    OPENLBM_DISPATCH_KERNEL(g2s_batch_impl, ctx, grid_in, spec_out, nlev, grid_stride, sc);
}
} // namespace openlbm::detail

OPENLBM_DETAIL_DECLARE_DUAL_ISA_KERNEL(void, g2s_batch_multi_impl,
                                       (const detail::SpectralKernelContext& ctx,
                                        const double* const* grid_in, double* const* spec_out,
                                        int nfields, int nlev, std::size_t grid_stride,
                                        const detail::SpectralScratchView& sc),
                                       noexcept);
OPENLBM_DETAIL_DECLARE_AVX2_KERNEL(void, g2s_batch_multi_panels_impl,
                                   (const detail::SpectralKernelContext& ctx,
                                    const double* const* grid_in, double* const* spec_out,
                                    int nfields, int nlev, std::size_t grid_stride,
                                    const detail::SpectralScratchView& sc),
                                   noexcept);
OPENLBM_DETAIL_DECLARE_AVX2_KERNEL(void, g2s_batch_multi_packed_impl,
                                   (const detail::SpectralKernelContext& ctx,
                                    const double* const* grid_in, double* const* spec_out,
                                    int nfields, int nlev, std::size_t grid_stride,
                                    const detail::SpectralScratchView& sc),
                                   noexcept);
namespace openlbm::detail {
inline void dispatch_g2s_batch_multi(const detail::SpectralKernelContext& ctx,
                                     const double* const* grid_in, double* const* spec_out,
                                     int nfields, int nlev, std::size_t grid_stride,
                                     const detail::SpectralScratchView& sc) noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (::openlbm::detail::use_avx2_fma_analysis_panels()) {
        ::openlbm::kernels::avx2::g2s_batch_multi_panels_impl(ctx, grid_in, spec_out, nfields, nlev,
                                                              grid_stride, sc);
        return;
    }
    if (::openlbm::detail::use_avx2_fma_analysis_packed()) {
        ::openlbm::kernels::avx2::g2s_batch_multi_packed_impl(ctx, grid_in, spec_out, nfields, nlev,
                                                              grid_stride, sc);
        return;
    }
#endif
    OPENLBM_DISPATCH_KERNEL(g2s_batch_multi_impl, ctx, grid_in, spec_out, nfields, nlev,
                            grid_stride, sc);
}
} // namespace openlbm::detail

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

OPENLBM_DETAIL_DECLARE_DUAL_ISA_KERNEL(void, curl_div_batch_impl,
                                       (const detail::SpectralKernelContext& ctx,
                                        const double* A_grid, const double* B_grid,
                                        double* curl_spec, double* div_spec, int nlev,
                                        std::size_t grid_stride,
                                        const detail::SpectralScratchView& sc),
                                       noexcept);
OPENLBM_DETAIL_DECLARE_AVX2_KERNEL(void, curl_div_batch_panels_impl,
                                   (const detail::SpectralKernelContext& ctx, const double* A_grid,
                                    const double* B_grid, double* curl_spec, double* div_spec,
                                    int nlev, std::size_t grid_stride,
                                    const detail::SpectralScratchView& sc),
                                   noexcept);
OPENLBM_DETAIL_DECLARE_AVX2_KERNEL(void, curl_div_batch_packed_impl,
                                   (const detail::SpectralKernelContext& ctx, const double* A_grid,
                                    const double* B_grid, double* curl_spec, double* div_spec,
                                    int nlev, std::size_t grid_stride,
                                    const detail::SpectralScratchView& sc),
                                   noexcept);
namespace openlbm::detail {
inline void dispatch_curl_div_batch(const detail::SpectralKernelContext& ctx, const double* A_grid,
                                    const double* B_grid, double* curl_spec, double* div_spec,
                                    int nlev, std::size_t grid_stride,
                                    const detail::SpectralScratchView& sc) noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (::openlbm::detail::use_avx2_fma_analysis_panels()) {
        ::openlbm::kernels::avx2::curl_div_batch_panels_impl(ctx, A_grid, B_grid, curl_spec,
                                                             div_spec, nlev, grid_stride, sc);
        return;
    }
    if (::openlbm::detail::use_avx2_fma_analysis_packed()) {
        ::openlbm::kernels::avx2::curl_div_batch_packed_impl(ctx, A_grid, B_grid, curl_spec,
                                                             div_spec, nlev, grid_stride, sc);
        return;
    }
#endif
    OPENLBM_DISPATCH_KERNEL(curl_div_batch_impl, ctx, A_grid, B_grid, curl_spec, div_spec, nlev,
                            grid_stride, sc);
}
} // namespace openlbm::detail

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_zonal_projection_matrix,
                                 zonal_projection_matrix_impl,
                                 (const detail::SpectralKernelContext& ctx, int m,
                                  const double* g_lat, double* M_out,
                                  const detail::SpectralScratchView& sc),
                                 (ctx, m, g_lat, M_out, sc));

#endif // OPENLBM_SPECTRAL_KERNELS_HPP
