#ifndef OPENLBM_SOLVER_HPP
#define OPENLBM_SOLVER_HPP

#include "openlbm/c_api.hpp"
#include "openlbm/export.hpp"
#include "openlbm/grid.hpp"
#include "openlbm/operator.hpp"

namespace openlbm {

/**
 * Right-preconditioned restarted GMRES for L(x) + f = 0 (L(x) = -f).
 * Preserves the v0.1 C++ ABI symbol and uses OPENLBM_NORM_UNSCALED (legacy default);
 * see solve_gmres_ex() for extended physical-vs-pinned diagnostics.
 */
OPENLBM_API void solve_gmres(const Grid& grid, const LinearOperator& op, const double* f_spec,
                             double* x_spec, double tol, int max_iter, int restart,
                             OpenLBMSolveInfo* info);

/**
 * Right-preconditioned restarted GMRES for L(x) + f = 0 (L(x) = -f).
 * residual_norm selects OPENLBM_NORM_ENERGY_SCALED or OPENLBM_NORM_UNSCALED.
 */
OPENLBM_API void solve_gmres(const Grid& grid, const LinearOperator& op, const double* f_spec,
                             double* x_spec, double tol, int max_iter, int restart,
                             OpenLBMSolveInfo* info, int residual_norm);

/**
 * Extended right-preconditioned restarted GMRES populating OpenLBMSolveInfoEx
 * (including physical vs. gauge-pinned residual diagnostics) with OPENLBM_NORM_UNSCALED.
 */
OPENLBM_API void solve_gmres_ex(const Grid& grid, const LinearOperator& op, const double* f_spec,
                                double* x_spec, double tol, int max_iter, int restart,
                                OpenLBMSolveInfoEx* info);

/**
 * Extended right-preconditioned restarted GMRES populating OpenLBMSolveInfoEx
 * with explicit residual_norm (OPENLBM_NORM_ENERGY_SCALED or OPENLBM_NORM_UNSCALED)
 * scaling both physical and gauge-pinned residuals consistently.
 */
OPENLBM_API void solve_gmres_ex(const Grid& grid, const LinearOperator& op, const double* f_spec,
                                double* x_spec, double tol, int max_iter, int restart,
                                OpenLBMSolveInfoEx* info, int residual_norm);

/**
 * Opt-in bounded-restart flexible GCRO-DR (harmonic Ritz subspace recycling) for
 * L(x) + f = 0 (L(x) = -f), populating OpenLBMSolveInfoEx with OPENLBM_NORM_UNSCALED.
 * Each cycle is strictly bounded under a 128 MiB cap covering Krylov bases, recycled subspaces,
 * dense harmonic Ritz workspace, and per-thread worker scratch (throws std::runtime_error if
 * even minimum-width m = 1 exceeds 128 MiB).
 */
OPENLBM_API void solve_gcrodr_ex(const Grid& grid, const LinearOperator& op, const double* f_spec,
                                 double* x_spec, double tol, int max_iter, int restart,
                                 OpenLBMSolveInfoEx* info);

/**
 * Opt-in bounded-restart flexible GCRO-DR (harmonic Ritz subspace recycling) for
 * L(x) + f = 0 (L(x) = -f), populating OpenLBMSolveInfoEx with explicit residual_norm
 * (OPENLBM_NORM_ENERGY_SCALED or OPENLBM_NORM_UNSCALED).
 * Each cycle is strictly bounded under a 128 MiB cap covering Krylov bases, recycled subspaces,
 * dense harmonic Ritz workspace, and per-thread worker scratch (throws std::runtime_error if
 * even minimum-width m = 1 exceeds 128 MiB).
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
