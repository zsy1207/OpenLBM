#ifndef OPENLBM_SOLVER_KERNELS_HPP
#define OPENLBM_SOLVER_KERNELS_HPP

#include <cstddef>

#include "cpu_dispatch.hpp"
#include "openlbm/operator.hpp"
#include "slab_basis.hpp"

namespace openlbm::detail {

struct BicgstabKernelArgs {
    const LinearOperator& op;
    std::size_t N;
    int max_iter;
    double tol;
    double trigger_tol;
    bool use_unscaled;
    std::size_t pi0_off;
    double pin_rate;
    double b_norm;
    double b_sc_norm;
    const double* eq_w;
    const double* eq_inv_w;
    const double* b;
    const double* r_hat;
    double* r;
    double* p;
    double* v;
    double* s;
    double* t;
    double* y;
    double* z;
    double* u_tmp;
    double* x_spec;
};

struct BicgstabKernelResult {
    int iter = 0;
    int matvecs = 0;
    int pinned_converged = 0;
    double phys_abs_res = 0.0;
    double phys_rel_res = 1.0;
    double pinned_abs_res = 0.0;
    double pinned_rel_res = 1.0;
};

} // namespace openlbm::detail

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(double, dispatch_norm2, norm2_impl,
                                 (const double* a, std::size_t n), (a, n));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_axpy, axpy_impl,
                                 (double alpha, const double* x, double* y, std::size_t n),
                                 (alpha, x, y, n));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_scale_vec, scale_vec_impl,
                                 (const double* in, const double* weights, double* out,
                                  std::size_t n, int num_threads = 0),
                                 (in, weights, out, n, num_threads));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(double, dispatch_norm2_sq_tile, norm2_sq_tile_impl,
                                 (const double* a, std::size_t n), (a, n));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_dot_basis_tile, dot_basis_tile_impl,
                                 (const detail::SlabBasis& V, int count, const double* w,
                                  const double* v, std::size_t b, std::size_t len, double* out,
                                  double* out_v),
                                 (V, count, w, v, b, len, out, out_v));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_update_basis_tile_4way, update_basis_tile_4way_impl,
                                 (const detail::SlabBasis& V, const double* coeffs, int count,
                                  double* wb, std::size_t b, std::size_t len),
                                 (V, coeffs, count, wb, b, len));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_float_basis_combine_tile,
                                 float_basis_combine_tile_impl,
                                 (const detail::FloatSlabBasis& store, const double* c, int count,
                                  std::size_t b, std::size_t len, double* out),
                                 (store, c, count, b, len, out));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_dot_float_basis_tile_s, dot_float_basis_tile_s_impl,
                                 (const detail::FloatSlabBasis& V, int count, double* const* W,
                                  int s, std::size_t b, std::size_t len, double* out),
                                 (V, count, W, s, b, len, out));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_update_float_basis_tile_s,
                                 update_float_basis_tile_s_impl,
                                 (const detail::FloatSlabBasis& V, const double* C, int count,
                                  double* const* W, int s, std::size_t b, std::size_t len),
                                 (V, C, count, W, s, b, len));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(double, dispatch_dot_tile, dot_tile_impl,
                                 (const double* a, const double* b, std::size_t len), (a, b, len));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(double, dispatch_dot_float_tile, dot_float_tile_impl,
                                 (const float* a, const double* b, std::size_t len), (a, b, len));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_axpy_tile, axpy_tile_impl,
                                 (double alpha, const double* x, double* y, std::size_t len),
                                 (alpha, x, y, len));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_axpy_float_tile, axpy_float_tile_impl,
                                 (double alpha, const float* x, double* y, std::size_t len),
                                 (alpha, x, y, len));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_store_float_unit_tile, store_float_unit_tile_impl,
                                 (const double* w, double norm, double inv, bool use_inv,
                                  float* vnext, std::size_t len),
                                 (w, norm, inv, use_inv, vnext, len));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_gcrodr_cross_dot_tile, gcrodr_cross_dot_tile_impl,
                                 (const double* vi, const detail::FloatSlabBasis& V_tilde,
                                  int k_old, std::size_t b, std::size_t len, double* dst_row),
                                 (vi, V_tilde, k_old, b, len, dst_row));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(
    void, dispatch_gcrodr_update_recycled_tile, gcrodr_update_recycled_tile_impl,
    (detail::SlabBasis & V, detail::FloatSlabBasis& Z, detail::FloatSlabBasis& V_tilde, int k_old,
     int m, int k_new, const double* Q_C, int qc_cols, const double* P_k, int pk_cols,
     std::size_t b, std::size_t len, double* c_tile, double* u_tile, double* vt_tile),
    (V, Z, V_tilde, k_old, m, k_new, Q_C, qc_cols, P_k, pk_cols, b, len, c_tile, u_tile, vt_tile));

OPENLBM_DUAL_ISA_KERNEL(detail::BicgstabKernelResult, dispatch_solve_bicgstab_ex,
                        solve_bicgstab_ex_impl, (const detail::BicgstabKernelArgs& args), (args));

#endif // OPENLBM_SOLVER_KERNELS_HPP
