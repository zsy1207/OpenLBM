#ifndef OPENLBM_SOLVER_HPP
#define OPENLBM_SOLVER_HPP

#include "openlbm/c_api.hpp"
#include "openlbm/export.hpp"
#include "openlbm/grid.hpp"
#include "openlbm/operator.hpp"

namespace openlbm {

/**
 * Right-preconditioned restarted GMRES(restart) for L(x) + f = 0 (L(x) = -f).
 */
OPENLBM_API void solve_gmres(const Grid& grid, const LinearOperator& op, const double* f_spec,
                             double* x_spec, double tol, int max_iter, int restart,
                             OpenLBMSolveInfo* info);

/**
 * Right-preconditioned BiCGSTAB for L(x) + f = 0 (L(x) = -f).
 */
OPENLBM_API void solve_bicgstab(const Grid& grid, const LinearOperator& op, const double* f_spec,
                                double* x_spec, double tol, int max_iter, OpenLBMSolveInfo* info);

/**
 * Time integration for dx/dt = L(x) + f over nsteps steps of size dt [s].
 * Supports OPENLBM_SCHEME_SEMI_IMPLICIT (IMEX Crank-Nicolson) and OPENLBM_SCHEME_RK4.
 */
OPENLBM_API void integrate_time(const Grid& grid, const LinearOperator& op, const double* x0_spec,
                                const double* f_spec, double dt, int nsteps, int scheme,
                                double* x_out_spec, OpenLBMSolveInfo* info);

} // namespace openlbm

#endif // OPENLBM_SOLVER_HPP
