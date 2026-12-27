#ifndef OPENLBM_ZONAL_PRECONDITIONER_KERNELS_HPP
#define OPENLBM_ZONAL_PRECONDITIONER_KERNELS_HPP

#include <cstddef>

#include "cpu_dispatch.hpp"
#include "zonal_preconditioner.hpp"

namespace openlbm::detail {

struct ZonalBuildKernelContext {
    const Grid& grid;
    const SpectralTransform& spec;
    int K;
    int B;
    int T;
    int n_schur;

    const double* omega_z;
    const double* beta_eff;
    const double* dTdy_eff;
    const double* omega_z_mean;
    const double* T0;
    const double* rayleigh_vor;
    const double* rayleigh_div;
    const double* newtonian_T;
    double pi_damping;

    const double* hdiff_rate;
    const double* hdiff_rate_mom;
    const double* C_gw;
    const double* cor_minus;
    const double* cor_plus;
    const double* cor_beta;

    const std::size_t* level_offset;
    const std::size_t* schur_offset;
    const std::size_t* scale_offset;
    const int* tail_offset;
    const ZonalPreconditioner::TailBlock* tail;

    float* vor_inv;
    float* temp_inv;
    float* vor_to_temp;
    unsigned char* schur_lu;
    float* schur_row;
    float* schur_col;
    int* schur_perm;
    float* tail_mat;
    bool use_fp16_schur;
};

struct ZonalBuildScratchView {
    double* proj_omega;
    double* proj_beta;
    double* proj_dTdy;
    double* lu;
    double* inv_v;
    double* inv_T;
    double* coupled;
    double* baroc;
    double* div_entry;
    double* work;
    void* dense_pool;
    double* (*acquire_dense)(void* pool, std::size_t min_elements) noexcept;
    float* (*transition_dense_to_float)(void* pool, void* buf, std::size_t float_elements) noexcept;
    void (*release_dense)(void* pool, void* buf) noexcept;
    double* row_scale;
    double* col_scale;
    double* coef;
    double* blk_diag;
    double* blk_upper;
    double* blk_lower;
    double* blk_prev_lower;
    double* blk_seam;
    double* blk_tmp;
    int* perm;
};

struct ZonalApplyKernelContext {
    int K;
    int B;
    int T;
    int n_schur;
    int nmodes;
    int ridx;
    int cidx;

    const float* lap;
    const float* cor_minus;
    const float* cor_plus;
    const float* hydro_G;
    const float* C_gw;
    const std::size_t* level_offset;
    const float* vor_inv;
    const float* temp_inv;
    const float* vor_to_temp;
    const std::size_t* schur_offset;
    const std::size_t* scale_offset;
    const unsigned char* schur_lu;
    const float* schur_row;
    const float* schur_col;
    const int* schur_perm;
    const int* tail_offset;
    const ZonalPreconditioner::TailBlock* tail;
    const float* tail_mat;
    bool use_fp16_schur;
};

} // namespace openlbm::detail

namespace openlbm::kernels::baseline {
void zonal_preconditioner_build_wavenumber(int m, const detail::ZonalBuildKernelContext& ctx,
                                           const detail::ZonalBuildScratchView& sc);
void zonal_preconditioner_apply(int m, const detail::ZonalApplyKernelContext& ctx, const double* r,
                                double* z, float* scratch) noexcept;
} // namespace openlbm::kernels::baseline

#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
namespace openlbm::kernels::avx2 {
void zonal_preconditioner_build_wavenumber(int m, const detail::ZonalBuildKernelContext& ctx,
                                           const detail::ZonalBuildScratchView& sc);
void zonal_preconditioner_build_wavenumber_f16c(int m, const detail::ZonalBuildKernelContext& ctx,
                                                const detail::ZonalBuildScratchView& sc);
void zonal_preconditioner_apply(int m, const detail::ZonalApplyKernelContext& ctx, const double* r,
                                double* z, float* scratch) noexcept;
void zonal_preconditioner_apply_f16c(int m, const detail::ZonalApplyKernelContext& ctx,
                                     const double* r, double* z, float* scratch) noexcept;
} // namespace openlbm::kernels::avx2
#endif

namespace openlbm::detail {

inline void dispatch_zonal_build_wavenumber(int m, const ZonalBuildKernelContext& ctx,
                                            const ZonalBuildScratchView& sc) {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (use_avx2_fma_f16c()) {
        ::openlbm::kernels::avx2::zonal_preconditioner_build_wavenumber_f16c(m, ctx, sc);
        return;
    }
    if (use_avx2_fma()) {
        ::openlbm::kernels::avx2::zonal_preconditioner_build_wavenumber(m, ctx, sc);
        return;
    }
#endif
    ::openlbm::kernels::baseline::zonal_preconditioner_build_wavenumber(m, ctx, sc);
}

inline void dispatch_zonal_apply(int m, const ZonalApplyKernelContext& ctx, const double* r,
                                 double* z, float* scratch) noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (use_avx2_fma_f16c()) {
        ::openlbm::kernels::avx2::zonal_preconditioner_apply_f16c(m, ctx, r, z, scratch);
        return;
    }
    if (use_avx2_fma()) {
        ::openlbm::kernels::avx2::zonal_preconditioner_apply(m, ctx, r, z, scratch);
        return;
    }
#endif
    ::openlbm::kernels::baseline::zonal_preconditioner_apply(m, ctx, r, z, scratch);
}

} // namespace openlbm::detail

#endif // OPENLBM_ZONAL_PRECONDITIONER_KERNELS_HPP
