#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

// Intentionally do NOT include "openlbm/solver.hpp": this translation unit
// simulates a downstream C++ caller compiled against the pre-PR #36 (v0.1)
// solver.hpp header where solve_gmres (8 args) and solve_bicgstab (7 args)
// had no residual_norm parameter.
#include "openlbm/c_api.hpp"
#include "openlbm/export.hpp"
#include "openlbm/grid.hpp"
#include "openlbm/operator.hpp"

namespace openlbm {

OPENLBM_API void solve_gmres(
    const Grid& grid,
    const LinearOperator& op,
    const double* f_spec,
    double* x_spec,
    double tol,
    int max_iter,
    int restart,
    OpenLBMSolveInfo* info
);

OPENLBM_API void solve_bicgstab(
    const Grid& grid,
    const LinearOperator& op,
    const double* f_spec,
    double* x_spec,
    double tol,
    int max_iter,
    OpenLBMSolveInfo* info
);

}  // namespace openlbm

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

double vec_norm2(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) {
        s += x * x;
    }
    return std::sqrt(s);
}

}  // namespace

int main() {
    using namespace openlbm;

    Config cfg = Config::make_default(7, 5);
    Grid grid = Grid::create(
        cfg.truncation,
        cfg.nlat,
        cfg.nlon,
        cfg.nlev,
        cfg.sigma.data(),
        cfg.radius,
        cfg.omega,
        cfg.gravity,
        cfg.r_gas,
        cfg.cp,
        cfg.p_ref
    );
    SpectralTransform spec(grid);

    BasicState bs;
    bs.allocate(grid);
    bs.is_rest = true;
    bs.T0 = default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;

    LinearOperator op(grid, spec, cfg);
    op.set_basic_state(bs);

    Forcing f(grid);
    for (int k = 0; k < grid.nlev; ++k) {
        f.vor(k)[1] = 1e-11 * (k + 1);
        f.temp(k)[1] = 1e-5 * (k + 1);
    }
    f.pi()[1] = 2e-5;
    const double f_norm = vec_norm2(f.data);
    CHECK(f_norm > 0.0);

    // Verify exact v0.1 function-pointer signatures resolve against exported symbols.
    using OldGmresFn = void (*)(
        const Grid&,
        const LinearOperator&,
        const double*,
        double*,
        double,
        int,
        int,
        OpenLBMSolveInfo*
    );
    using OldBicgstabFn = void (*)(
        const Grid&,
        const LinearOperator&,
        const double*,
        double*,
        double,
        int,
        OpenLBMSolveInfo*
    );

    OldGmresFn gmres_fn = &openlbm::solve_gmres;
    OldBicgstabFn bicg_fn = &openlbm::solve_bicgstab;

    // 1. Old 8-argument solve_gmres symbol
    State x_gmres(grid);
    OpenLBMSolveInfo info_gmres{};
    gmres_fn(grid, op, f.data.data(), x_gmres.data.data(), 1e-8, 50, 20, &info_gmres);
    CHECK(info_gmres.converged == 1);
    CHECK(info_gmres.rel_residual <= 1e-8);

    State r_gmres(grid);
    op.apply_with_forcing(x_gmres, f, r_gmres);
    const double gmres_unscaled_abs = vec_norm2(r_gmres.data);
    const double gmres_unscaled_rel = gmres_unscaled_abs / f_norm;
    CHECK(std::abs(info_gmres.abs_residual - gmres_unscaled_abs) <= 1e-12 * std::max(1.0, gmres_unscaled_abs));
    CHECK(std::abs(info_gmres.rel_residual - gmres_unscaled_rel) <= 1e-12 * std::max(1.0, gmres_unscaled_rel));

    // 2. Old 7-argument solve_bicgstab symbol
    State x_bicg(grid);
    OpenLBMSolveInfo info_bicg{};
    bicg_fn(grid, op, f.data.data(), x_bicg.data.data(), 1e-8, 50, &info_bicg);
    CHECK(info_bicg.converged == 1);
    CHECK(info_bicg.rel_residual <= 1e-8);

    State r_bicg(grid);
    op.apply_with_forcing(x_bicg, f, r_bicg);
    const double bicg_unscaled_abs = vec_norm2(r_bicg.data);
    const double bicg_unscaled_rel = bicg_unscaled_abs / f_norm;
    CHECK(std::abs(info_bicg.abs_residual - bicg_unscaled_abs) <= 1e-12 * std::max(1.0, bicg_unscaled_abs));
    CHECK(std::abs(info_bicg.rel_residual - bicg_unscaled_rel) <= 1e-12 * std::max(1.0, bicg_unscaled_rel));

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All C++ old-header ABI compatibility tests passed.\n";
    return 0;
}
