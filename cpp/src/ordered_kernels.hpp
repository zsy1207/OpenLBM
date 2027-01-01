#ifndef OPENLBM_ORDERED_KERNELS_HPP
#define OPENLBM_ORDERED_KERNELS_HPP

#include <complex>

#include "operator_kernels.hpp"

namespace openlbm::detail {

// Groups of m at fixed n advance independently of other groups.
struct RestOrderBlock {
    const ApplyRestContext& op;
    int m0, width, rows;
    int fields, stride;
    const RestLevel* levels;

    int workspace_rows(const RestImexFactors* factors) const noexcept {
        // IMEX keeps x, rhs and seven rows of scratch. RK4 needs x, nine
        // stage inputs, four sums and a single tendency row.
        return factors ? 2 * rows + 7 : rows + 14;
    }
};

// Previous diagonal block in a Thomas sweep of one parity chain.
struct BtdPrevious {
    const std::complex<double>* lu = nullptr;
    const int* piv = nullptr;
    const std::complex<double>* sup = nullptr;
};

// Bound the scratch for solving all K columns of the off-diagonal block.
// Each tile has two planes of this many right-hand sides per row.
inline constexpr int kBtdColumns = 20;

} // namespace openlbm::detail

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_advance_rest, advance_rest_impl,
                                 (const detail::RestOrderBlock& block, double* scratch,
                                  const double* forcing, const double* initial_gw, double dt,
                                  int nsteps, const detail::RestImexFactors* factors),
                                 (block, scratch, forcing, initial_gw, dt, nsteps, factors));
OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_factor_btd, factor_btd_impl,
                                 (int K, std::complex<double>* block, int* piv,
                                  const detail::BtdPrevious& prev, const std::complex<double>* sub,
                                  double* scratch),
                                 (K, block, piv, prev, sub, scratch));

// LU, pivots and right-hand sides for one or two adjacent degrees are
// stored consecutively. Each output block is distinct from its input.
OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_solve_btd_blocks, solve_btd_blocks_impl,
                                 (int n, int count, const std::complex<double>* lu, const int* piv,
                                  const std::complex<double>* rhs, std::complex<double>* out),
                                 (n, count, lu, piv, rhs, out));

#endif // OPENLBM_ORDERED_KERNELS_HPP
