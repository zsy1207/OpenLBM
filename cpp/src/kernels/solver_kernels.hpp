#ifndef OPENLBM_KERNELS_SOLVER_KERNELS_HPP
#define OPENLBM_KERNELS_SOLVER_KERNELS_HPP

#include "cpu_dispatch.hpp"
#include "openlbm/portability.hpp"

#include <cstddef>

namespace openlbm::kernels {

constexpr std::size_t kSolverCacheLineBytes = 64;
constexpr std::size_t kSolverBasisTileSize = 256;

namespace baseline {

OPENLBM_INTERNAL double cgs2_orthogonalize_and_normalize(
    const double* const* V_cols,
    int j,
    double* OPENLBM_RESTRICT wp,
    double* OPENLBM_RESTRICT vnext,
    double* OPENLBM_RESTRICT h_col,
    double* OPENLBM_RESTRICT dh_tmp,
    double* OPENLBM_RESTRICT tile_sq0,
    double* OPENLBM_RESTRICT tile_sq,
    std::size_t N,
    int nthreads
) noexcept;

OPENLBM_INTERNAL void accumulate_basis_linear_comb(
    const double* const* V_cols,
    const double* OPENLBM_RESTRICT coeffs,
    int count,
    double* OPENLBM_RESTRICT w,
    std::size_t N,
    int nthreads
) noexcept;

}  // namespace baseline

#if defined(OPENLBM_ENABLE_RUNTIME_AVX2) && (defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC)))
namespace avx2 {

OPENLBM_INTERNAL OPENLBM_NOINLINE double cgs2_orthogonalize_and_normalize(
    const double* const* V_cols,
    int j,
    double* OPENLBM_RESTRICT wp,
    double* OPENLBM_RESTRICT vnext,
    double* OPENLBM_RESTRICT h_col,
    double* OPENLBM_RESTRICT dh_tmp,
    double* OPENLBM_RESTRICT tile_sq0,
    double* OPENLBM_RESTRICT tile_sq,
    std::size_t N,
    int nthreads
) noexcept;

OPENLBM_INTERNAL OPENLBM_NOINLINE void accumulate_basis_linear_comb(
    const double* const* V_cols,
    const double* OPENLBM_RESTRICT coeffs,
    int count,
    double* OPENLBM_RESTRICT w,
    std::size_t N,
    int nthreads
) noexcept;

}  // namespace avx2
#endif

}  // namespace openlbm::kernels

#endif  // OPENLBM_KERNELS_SOLVER_KERNELS_HPP
