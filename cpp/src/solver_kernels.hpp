#ifndef OPENLBM_SOLVER_KERNELS_HPP
#define OPENLBM_SOLVER_KERNELS_HPP

#include <cstddef>

#include "cpu_dispatch.hpp"
#include "krylov_workspace.hpp"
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

namespace openlbm::kernels::baseline {

double dot_impl(const double* a, const double* b, std::size_t n) noexcept;
double norm2_impl(const double* a, std::size_t n) noexcept;
void axpy_impl(double alpha, const double* x, double* y, std::size_t n) noexcept;
void scale_vec_impl(const double* in, const double* weights, double* out, std::size_t n,
                    int num_threads = 0) noexcept;
double norm2_sq_tile_impl(const double* a, std::size_t n) noexcept;
void dot_basis_tile_impl(const detail::SlabBasis& V, int count, const double* w, const double* v,
                         std::size_t b, std::size_t len, double* out, double* out_v) noexcept;
void update_basis_tile_4way_impl(const detail::SlabBasis& V, const double* coeffs, int count,
                                 double* wb, std::size_t b, std::size_t len) noexcept;
void float_basis_combine_tile_impl(const detail::FloatSlabBasis& store, const double* c, int count,
                                   std::size_t b, std::size_t len, double* out) noexcept;
void gcrodr_cross_dot_tile_impl(const double* vi, const detail::FloatBasis& V_tilde, int k_old,
                                std::size_t b, std::size_t len, double* dst_row) noexcept;
void gcrodr_update_recycled_tile_impl(detail::SlabBasis& V, detail::FloatBasis& Z,
                                      detail::FloatBasis& V_tilde, int k_old, int m, int k_new,
                                      const double* Q_C, int qc_cols, const double* P_k,
                                      int pk_cols, std::size_t b, std::size_t len, double* c_tile,
                                      double* u_tile, double* vt_tile) noexcept;
detail::BicgstabKernelResult solve_bicgstab_ex_impl(const detail::BicgstabKernelArgs& args);

} // namespace openlbm::kernels::baseline

#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
namespace openlbm::kernels::avx2 {

double dot_impl(const double* a, const double* b, std::size_t n) noexcept;
double norm2_impl(const double* a, std::size_t n) noexcept;
void axpy_impl(double alpha, const double* x, double* y, std::size_t n) noexcept;
void scale_vec_impl(const double* in, const double* weights, double* out, std::size_t n,
                    int num_threads = 0) noexcept;
double norm2_sq_tile_impl(const double* a, std::size_t n) noexcept;
void dot_basis_tile_impl(const detail::SlabBasis& V, int count, const double* w, const double* v,
                         std::size_t b, std::size_t len, double* out, double* out_v) noexcept;
void update_basis_tile_4way_impl(const detail::SlabBasis& V, const double* coeffs, int count,
                                 double* wb, std::size_t b, std::size_t len) noexcept;
void float_basis_combine_tile_impl(const detail::FloatSlabBasis& store, const double* c, int count,
                                   std::size_t b, std::size_t len, double* out) noexcept;
void gcrodr_cross_dot_tile_impl(const double* vi, const detail::FloatBasis& V_tilde, int k_old,
                                std::size_t b, std::size_t len, double* dst_row) noexcept;
void gcrodr_update_recycled_tile_impl(detail::SlabBasis& V, detail::FloatBasis& Z,
                                      detail::FloatBasis& V_tilde, int k_old, int m, int k_new,
                                      const double* Q_C, int qc_cols, const double* P_k,
                                      int pk_cols, std::size_t b, std::size_t len, double* c_tile,
                                      double* u_tile, double* vt_tile) noexcept;
detail::BicgstabKernelResult solve_bicgstab_ex_impl(const detail::BicgstabKernelArgs& args);

} // namespace openlbm::kernels::avx2
#endif

namespace openlbm::detail {

inline double dispatch_dot(const double* a, const double* b, std::size_t n) noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (use_avx2_fma()) return kernels::avx2::dot_impl(a, b, n);
#endif
    return kernels::baseline::dot_impl(a, b, n);
}

inline double dispatch_norm2(const double* a, std::size_t n) noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (use_avx2_fma()) return kernels::avx2::norm2_impl(a, n);
#endif
    return kernels::baseline::norm2_impl(a, n);
}

inline void dispatch_axpy(double alpha, const double* x, double* y, std::size_t n) noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (use_avx2_fma()) {
        kernels::avx2::axpy_impl(alpha, x, y, n);
        return;
    }
#endif
    kernels::baseline::axpy_impl(alpha, x, y, n);
}

inline void dispatch_scale_vec(const double* in, const double* weights, double* out, std::size_t n,
                               int num_threads = 0) noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (use_avx2_fma()) {
        kernels::avx2::scale_vec_impl(in, weights, out, n, num_threads);
        return;
    }
#endif
    kernels::baseline::scale_vec_impl(in, weights, out, n, num_threads);
}

inline double dispatch_norm2_sq_tile(const double* a, std::size_t n) noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (use_avx2_fma()) return kernels::avx2::norm2_sq_tile_impl(a, n);
#endif
    return kernels::baseline::norm2_sq_tile_impl(a, n);
}

inline void dispatch_dot_basis_tile(const SlabBasis& V, int count, const double* w, const double* v,
                                    std::size_t b, std::size_t len, double* out,
                                    double* out_v) noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (use_avx2_fma()) {
        kernels::avx2::dot_basis_tile_impl(V, count, w, v, b, len, out, out_v);
        return;
    }
#endif
    kernels::baseline::dot_basis_tile_impl(V, count, w, v, b, len, out, out_v);
}

inline void dispatch_update_basis_tile_4way(const SlabBasis& V, const double* coeffs, int count,
                                            double* wb, std::size_t b, std::size_t len) noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (use_avx2_fma()) {
        kernels::avx2::update_basis_tile_4way_impl(V, coeffs, count, wb, b, len);
        return;
    }
#endif
    kernels::baseline::update_basis_tile_4way_impl(V, coeffs, count, wb, b, len);
}

inline void dispatch_float_basis_combine_tile(const FloatSlabBasis& store, const double* c,
                                              int count, std::size_t b, std::size_t len,
                                              double* out) noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (use_avx2_fma()) {
        kernels::avx2::float_basis_combine_tile_impl(store, c, count, b, len, out);
        return;
    }
#endif
    kernels::baseline::float_basis_combine_tile_impl(store, c, count, b, len, out);
}

inline void dispatch_gcrodr_cross_dot_tile(const double* vi, const FloatBasis& V_tilde, int k_old,
                                           std::size_t b, std::size_t len,
                                           double* dst_row) noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (use_avx2_fma()) {
        kernels::avx2::gcrodr_cross_dot_tile_impl(vi, V_tilde, k_old, b, len, dst_row);
        return;
    }
#endif
    kernels::baseline::gcrodr_cross_dot_tile_impl(vi, V_tilde, k_old, b, len, dst_row);
}

inline void dispatch_gcrodr_update_recycled_tile(SlabBasis& V, FloatBasis& Z, FloatBasis& V_tilde,
                                                 int k_old, int m, int k_new, const double* Q_C,
                                                 int qc_cols, const double* P_k, int pk_cols,
                                                 std::size_t b, std::size_t len, double* c_tile,
                                                 double* u_tile, double* vt_tile) noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (use_avx2_fma()) {
        kernels::avx2::gcrodr_update_recycled_tile_impl(V, Z, V_tilde, k_old, m, k_new, Q_C,
                                                        qc_cols, P_k, pk_cols, b, len, c_tile,
                                                        u_tile, vt_tile);
        return;
    }
#endif
    kernels::baseline::gcrodr_update_recycled_tile_impl(V, Z, V_tilde, k_old, m, k_new, Q_C,
                                                        qc_cols, P_k, pk_cols, b, len, c_tile,
                                                        u_tile, vt_tile);
}

inline BicgstabKernelResult dispatch_solve_bicgstab_ex(const BicgstabKernelArgs& args) {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (use_avx2_fma()) return kernels::avx2::solve_bicgstab_ex_impl(args);
#endif
    return kernels::baseline::solve_bicgstab_ex_impl(args);
}

} // namespace openlbm::detail

#endif // OPENLBM_SOLVER_KERNELS_HPP
