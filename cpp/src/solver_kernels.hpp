#ifndef OPENLBM_SOLVER_KERNELS_HPP
#define OPENLBM_SOLVER_KERNELS_HPP

#include <cstddef>
#include <vector>

#include "cpu_dispatch.hpp"
#include "openlbm/operator.hpp"
#include "slab_basis.hpp"

namespace openlbm::detail {

// Momentum weights depend on level, degree and whether m is zero. At
// positive order, each row is a suffix of the m=1 row of (Re, Im) pairs.
// T and pi have only one weight per order class.
struct EquationWeights {
    struct OrderWeights {
        double zonal, nonzonal;
    };
    const Grid& grid;
    const std::size_t pitch;
    std::vector<double> momentum;
    std::vector<OrderWeights> scalar; // K temperature levels followed by pi

    explicit EquationWeights(const Grid& g)
        : grid(g), pitch(static_cast<std::size_t>(3 * g.T + 1)), momentum(g.nlev * pitch),
          scalar(static_cast<std::size_t>(g.nlev + 1)) {}
};

// Only pointwise operations. In the residual case subtract may be out itself.
template <bool Residual>
static inline void scale_field(const EquationWeights& weights, int field, const double* in,
                               double* out, const double* subtract = nullptr) noexcept {
    const auto& grid = weights.grid;
    const int K = grid.nlev;
    const int T = grid.T;
    const auto off = static_cast<std::size_t>(field) * grid.nmodes;
    auto value = [&](int i) {
        if constexpr (Residual)
            return in[off + i] - subtract[off + i];
        else
            return in[off + i];
    };
    if (field < 2 * K) {
        const int k = field < K ? field : field - K;
        const double* row = weights.momentum.data() + static_cast<std::size_t>(k) * weights.pitch;
        for (int i = 0; i <= T; ++i)
            out[off + i] = row[i] * value(i);
        for (int m = 1; m <= T; ++m) {
            const int i0 = grid.m_real_offset[m];
            const int count = 2 * (T - m + 1);
            const double* pair = row + T + 1 + 2 * (m - 1);
            for (int i = 0; i < count; ++i)
                out[off + i0 + i] = pair[i] * value(i0 + i);
        }
    } else {
        const auto w = weights.scalar[field - 2 * K];
        for (int i = 0; i <= T; ++i)
            out[off + i] = w.zonal * value(i);
        for (int i = T + 1; i < grid.nmodes; ++i)
            out[off + i] = w.nonzonal * value(i);
    }
}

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
    const EquationWeights& eq_w;
    const EquationWeights& eq_inv_w;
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

// Note: work and res_out may alias (e.g. in-place energy-scaled residual updates).
// Internal linkage (static inline) keeps baseline SSE2 and AVX2+FMA instantiations isolated.
template <typename Norm2Fn>
static inline void eval_physical_and_pinned_residuals(
    const EquationWeights& eq_w, const LinearOperator& op, const double* x, const double* b,
    double b_norm, double b_sc_norm, bool use_unscaled, std::size_t pi0_off, double pin_rate,
    double* work, double* res_out, std::size_t N, int& matvecs, double& phys_abs_res,
    double& phys_rel_res, double& pinned_abs_res, double& pinned_rel_res, Norm2Fn&& norm2_fn) {
    op.apply(x, work);
    ++matvecs;
    if (use_unscaled) {
        for (std::size_t i = 0; i < N; ++i) {
            res_out[i] = b[i] - work[i];
        }
        phys_abs_res = norm2_fn(res_out, N);
        phys_rel_res = phys_abs_res / b_norm;
        if (pin_rate > 0.0) {
            res_out[pi0_off] += pin_rate * x[pi0_off];
            pinned_abs_res = norm2_fn(res_out, N);
            pinned_rel_res = pinned_abs_res / b_norm;
        } else {
            pinned_abs_res = phys_abs_res;
            pinned_rel_res = phys_rel_res;
        }
    } else {
        // Save raw physical pi0 residual before res_out overwrites work (work and res_out may
        // alias) so the gauge-pin cancellation happens in raw units before energy scaling.
        const double pi0_raw_phys =
            (pin_rate > 0.0 && pi0_off < N) ? (b[pi0_off] - work[pi0_off]) : 0.0;
        for (int field = 0; field <= 3 * eq_w.grid.nlev; ++field)
            scale_field<true>(eq_w, field, b, res_out, work);
        phys_abs_res = norm2_fn(res_out, N);
        phys_rel_res = phys_abs_res / b_sc_norm;
        if (pin_rate > 0.0) {
            res_out[pi0_off] = eq_w.scalar.back().zonal * (pi0_raw_phys + pin_rate * x[pi0_off]);
            pinned_abs_res = norm2_fn(res_out, N);
            pinned_rel_res = pinned_abs_res / b_sc_norm;
        } else {
            pinned_abs_res = phys_abs_res;
            pinned_rel_res = phys_rel_res;
        }
    }
}

} // namespace openlbm::detail

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(double, dispatch_norm2, norm2_impl,
                                 (const double* a, std::size_t n), (a, n));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_axpy, axpy_impl,
                                 (double alpha, const double* x, double* y, std::size_t n),
                                 (alpha, x, y, n));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_scale_vec, scale_vec_impl,
                                 (const double* in, const detail::EquationWeights& weights,
                                  double* out, int num_threads = 0),
                                 (in, weights, out, num_threads));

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

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_dot_basis_tile_s, dot_basis_tile_s_impl,
                                 (const detail::SlabBasis& V, int count, double* const* W, int s,
                                  std::size_t b, std::size_t len, double* out),
                                 (V, count, W, s, b, len, out));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_update_basis_tile_s, update_basis_tile_s_impl,
                                 (const detail::SlabBasis& V, const double* C, int count,
                                  double* const* W, int s, std::size_t b, std::size_t len),
                                 (V, C, count, W, s, b, len));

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
                                 (const detail::SlabBasis& V, int n_v_cols,
                                  const detail::FloatSlabBasis& V_tilde, int k_old, std::size_t b,
                                  std::size_t len, double* dst),
                                 (V, n_v_cols, V_tilde, k_old, b, len, dst));

OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(void, dispatch_gcrodr_update_recycled_tile,
                                 gcrodr_update_recycled_tile_impl,
                                 (detail::SlabBasis & V, detail::FloatSlabBasis& Z,
                                  detail::FloatSlabBasis& V_tilde, int k_old, int m, int k_new,
                                  const double* Q_C, int qc_cols, const double* P_k, int pk_cols,
                                  std::size_t b, std::size_t len, double* c_tile, double* u_tile,
                                  double* vt_tile, double* pack_buf),
                                 (V, Z, V_tilde, k_old, m, k_new, Q_C, qc_cols, P_k, pk_cols, b,
                                  len, c_tile, u_tile, vt_tile, pack_buf));

OPENLBM_DUAL_ISA_KERNEL(detail::BicgstabKernelResult, dispatch_solve_bicgstab_ex,
                        solve_bicgstab_ex_impl, (const detail::BicgstabKernelArgs& args), (args));

#endif // OPENLBM_SOLVER_KERNELS_HPP
