#ifndef OPENLBM_SOLVER_HPP
#define OPENLBM_SOLVER_HPP

#include "openlbm/c_api.hpp"
#include "openlbm/export.hpp"
#include "openlbm/grid.hpp"
#include "openlbm/operator.hpp"

namespace openlbm {

// For all steady spectral solvers below, f_spec and x_spec each span grid.state_size
// doubles. Their ranges may overlap; the forcing is captured before x_spec is written.

/**
 * Right-preconditioned flexible GMRES for L(x) + f = 0 (L(x) = -f).
 * Preserves the v0.1 C++ ABI symbol and uses OPENLBM_NORM_UNSCALED (legacy default);
 * see solve_gmres_ex() for extended physical-vs-pinned diagnostics.
 */
OPENLBM_API void solve_gmres(const Grid& grid, const LinearOperator& op, const double* f_spec,
                             double* x_spec, double tol, int max_iter, int restart,
                             OpenLBMSolveInfo* info);

/**
 * Right-preconditioned flexible GMRES for L(x) + f = 0 (L(x) = -f).
 * residual_norm selects OPENLBM_NORM_ENERGY_SCALED or OPENLBM_NORM_UNSCALED.
 */
OPENLBM_API void solve_gmres(const Grid& grid, const LinearOperator& op, const double* f_spec,
                             double* x_spec, double tol, int max_iter, int restart,
                             OpenLBMSolveInfo* info, int residual_norm);

/**
 * Extended right-preconditioned flexible GMRES (see solve_gmres) populating OpenLBMSolveInfoEx
 * (including physical vs. gauge-pinned residual diagnostics) with OPENLBM_NORM_UNSCALED.
 */
OPENLBM_API void solve_gmres_ex(const Grid& grid, const LinearOperator& op, const double* f_spec,
                                double* x_spec, double tol, int max_iter, int restart,
                                OpenLBMSolveInfoEx* info);

/**
 * Extended right-preconditioned flexible GMRES (see solve_gmres) populating OpenLBMSolveInfoEx
 * with explicit residual_norm (OPENLBM_NORM_ENERGY_SCALED or OPENLBM_NORM_UNSCALED)
 * scaling both physical and gauge-pinned residuals consistently.
 */
OPENLBM_API void solve_gmres_ex(const Grid& grid, const LinearOperator& op, const double* f_spec,
                                double* x_spec, double tol, int max_iter, int restart,
                                OpenLBMSolveInfoEx* info, int residual_norm);

/**
 * Opt-in low-memory right-preconditioned flexible GMRES for L(x) + f = 0 (L(x) = -f).
 * Stores the Krylov basis V and preconditioned basis Z in float32 with blocked FP64-accumulated
 * orthogonalization and outer FP64 residual refresh restarts, bounding all retained Krylov
 * buffers under 256 MiB. Uses OPENLBM_NORM_UNSCALED; see overload with residual_norm.
 */
OPENLBM_API void solve_gmres_lowmem_ex(const Grid& grid, const LinearOperator& op,
                                       const double* f_spec, double* x_spec, double tol,
                                       int max_iter, int restart, OpenLBMSolveInfoEx* info);

/**
 * Opt-in low-memory right-preconditioned flexible GMRES with explicit residual_norm
 * (OPENLBM_NORM_ENERGY_SCALED or OPENLBM_NORM_UNSCALED).
 */
OPENLBM_API void solve_gmres_lowmem_ex(const Grid& grid, const LinearOperator& op,
                                       const double* f_spec, double* x_spec, double tol,
                                       int max_iter, int restart, OpenLBMSolveInfoEx* info,
                                       int residual_norm);

/**
 * Opt-in bounded flexible GCRO-DR(m, k) with harmonic Ritz subspace recycling and pooled
 * Krylov slab reuse on LinearOperator for L(x) + f = 0 (L(x) = -f).
 * Bounds all Krylov basis, Hessenberg/Gram, and harmonic Ritz allocations under 128 MiB
 * per solve (and separately bounds aggregate retained/leased pooled bytes on LinearOperator).
 * Resting basic states preserve the lean single-column fast path without pooling.
 * Uses OPENLBM_NORM_UNSCALED; see overload with residual_norm.
 */
OPENLBM_API void solve_gcrodr_ex(const Grid& grid, const LinearOperator& op, const double* f_spec,
                                 double* x_spec, double tol, int max_iter, int restart,
                                 OpenLBMSolveInfoEx* info);

/**
 * Opt-in bounded flexible GCRO-DR(m, k) with explicit residual_norm
 * (OPENLBM_NORM_ENERGY_SCALED or OPENLBM_NORM_UNSCALED).
 */
OPENLBM_API void solve_gcrodr_ex(const Grid& grid, const LinearOperator& op, const double* f_spec,
                                 double* x_spec, double tol, int max_iter, int restart,
                                 OpenLBMSolveInfoEx* info, int residual_norm);

/**
 * Right-preconditioned BiCGSTAB for L(x) + f = 0 (L(x) = -f).
 * Preserves the v0.1 C++ ABI symbol and uses OPENLBM_NORM_UNSCALED (legacy default);
 * see solve_bicgstab_ex() for extended physical-vs-pinned diagnostics.
 */
OPENLBM_API void solve_bicgstab(const Grid& grid, const LinearOperator& op, const double* f_spec,
                                double* x_spec, double tol, int max_iter, OpenLBMSolveInfo* info);

/**
 * Right-preconditioned BiCGSTAB for L(x) + f = 0 (L(x) = -f).
 * residual_norm selects OPENLBM_NORM_ENERGY_SCALED or OPENLBM_NORM_UNSCALED.
 */
OPENLBM_API void solve_bicgstab(const Grid& grid, const LinearOperator& op, const double* f_spec,
                                double* x_spec, double tol, int max_iter, OpenLBMSolveInfo* info,
                                int residual_norm);

/**
 * Extended right-preconditioned BiCGSTAB populating OpenLBMSolveInfoEx
 * (including physical vs. gauge-pinned residual diagnostics) with OPENLBM_NORM_UNSCALED.
 */
OPENLBM_API void solve_bicgstab_ex(const Grid& grid, const LinearOperator& op, const double* f_spec,
                                   double* x_spec, double tol, int max_iter,
                                   OpenLBMSolveInfoEx* info);

/**
 * Extended right-preconditioned BiCGSTAB populating OpenLBMSolveInfoEx
 * with explicit residual_norm (OPENLBM_NORM_ENERGY_SCALED or OPENLBM_NORM_UNSCALED)
 * scaling both physical and gauge-pinned residuals consistently.
 */
OPENLBM_API void solve_bicgstab_ex(const Grid& grid, const LinearOperator& op, const double* f_spec,
                                   double* x_spec, double tol, int max_iter,
                                   OpenLBMSolveInfoEx* info, int residual_norm);

/**
 * Compute per-equation energy-scaled residuals (vor, div, T, pi) and unscaled
 * Euclidean 2-norm physical residuals for L(x) + f = 0.
 */
OPENLBM_API void compute_residual_diagnostics(const Grid& grid, const LinearOperator& op,
                                              const double* f_spec, const double* x_spec,
                                              OpenLBMResidualDiagnostics* diag);

/**
 * Time integration for dx/dt = L(x) + f over nsteps steps of size dt [s].
 * Supports OPENLBM_SCHEME_SEMI_IMPLICIT (IMEX Crank-Nicolson) and OPENLBM_SCHEME_RK4.
 * x_out_spec may overlap x0_spec or f_spec in both time-integration entry points.
 * Retains the v0.1 OpenLBMSolveInfo* signature; see integrate_time_ex() for extended diagnostics.
 * Note: trailing abs_residual and rel_residual in info use the raw (unscaled) Euclidean 2-norm
 * ||L(x) + f||_2 (with f = 0 when f_spec is nullptr, and rel_residual = abs_residual when ||f||_2
 * == 0).
 */
OPENLBM_API void integrate_time(const Grid& grid, const LinearOperator& op, const double* x0_spec,
                                const double* f_spec, double dt, int nsteps, int scheme,
                                double* x_out_spec, OpenLBMSolveInfo* info);

/**
 * Extended time integration for dx/dt = L(x) + f populating OpenLBMSolveInfoEx.
 */
OPENLBM_API void integrate_time_ex(const Grid& grid, const LinearOperator& op,
                                   const double* x0_spec, const double* f_spec, double dt,
                                   int nsteps, int scheme, double* x_out_spec,
                                   OpenLBMSolveInfoEx* info);

} // namespace openlbm

#endif // OPENLBM_SOLVER_HPP
