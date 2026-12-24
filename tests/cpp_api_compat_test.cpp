#include <cmath>
#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

#include "openlbm/operator.hpp"
#include "openlbm/portability.hpp"
#include "openlbm/solver.hpp"

#if defined(_MSC_VER) && defined(__restrict__)
#error "Downstream MSVC consumer must not inherit PRIVATE __restrict__ definition"
#endif

#ifndef OPENLBM_RESTRICT
#error "OPENLBM_RESTRICT must be defined by openlbm/portability.hpp"
#endif

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

void scale_copy_restrict(
    const double* OPENLBM_RESTRICT src,
    double* OPENLBM_RESTRICT dst,
    std::size_t n,
    double factor
) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = factor * src[i];
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

}  // namespace

int main() {
    using namespace openlbm;

    Config cfg = Config::make_default(7, 5);
    const std::vector<double> default_sigma = default_sigma_levels(cfg.nlev);
    CHECK(default_sigma.size() == static_cast<std::size_t>(cfg.nlev));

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
    CHECK(grid.memory_bytes() > 0);

    SpectralTransform spec(grid);
    CHECK(spec.memory_bytes() > 0);

    BasicState bs;
    bs.allocate(grid);
    bs.is_rest = true;
    bs.T0 = default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;
    CHECK(bs.memory_bytes() > 0);

    LinearOperator op(grid, spec, cfg);
    op.set_basic_state(bs);
    CHECK(op.memory_bytes() > 0);

    // Portable OPENLBM_RESTRICT qualifier usable in downstream translation units
    const double restrict_in[3] = {1.0, -2.0, 3.5};
    double restrict_out[3] = {0.0, 0.0, 0.0};
    scale_copy_restrict(restrict_in, restrict_out, 3, 2.0);
    CHECK(restrict_out[0] == 2.0);
    CHECK(restrict_out[1] == -4.0);
    CHECK(restrict_out[2] == 7.0);

    // State and Forcing wrappers + Grid offset helpers
    State empty_state;
    CHECK(empty_state.size() == 0);

    State x(grid);
    State y(grid);
    Forcing f(grid);
    CHECK(x.size() == static_cast<std::size_t>(grid.state_size));
    CHECK(x.memory_bytes() >= x.size() * sizeof(double));

    CHECK(grid.vor_offset(0) == 0);
    CHECK(grid.div_offset(0) == grid.nlev * grid.nmodes);
    CHECK(grid.temp_offset(0) == 2 * grid.nlev * grid.nmodes);
    CHECK(grid.pi_offset() == 3 * grid.nlev * grid.nmodes);

    CHECK(x.vor(0) == x.data.data() + grid.vor_offset(0));
    CHECK(x.div(0) == x.data.data() + grid.div_offset(0));
    CHECK(x.temp(0) == x.data.data() + grid.temp_offset(0));
    CHECK(x.pi() == x.data.data() + grid.pi_offset());

    const State& cx = x;
    CHECK(cx.vor(0) == cx.data.data() + grid.vor_offset(0));
    CHECK(cx.div(0) == cx.data.data() + grid.div_offset(0));
    CHECK(cx.temp(0) == cx.data.data() + grid.temp_offset(0));
    CHECK(cx.pi() == cx.data.data() + grid.pi_offset());

    // Populate non-trivial perturbation and forcing
    for (int k = 0; k < grid.nlev; ++k) {
        x.vor(k)[1] = 1e-6 * (k + 1);
        x.div(k)[1] = -5e-7 * (k + 1);
        x.temp(k)[0] = 0.25 * (k + 1);
        f.temp(k)[1] = 1e-5 * (k + 1);
    }
    x.pi()[1] = 1e-4;
    f.pi()[1] = 2e-5;

    // LinearOperator::apply(const State&, State&) matches raw-pointer apply()
    op.apply(x, y);
    std::vector<double> y_raw(static_cast<std::size_t>(grid.state_size), 0.0);
    op.apply(x.data.data(), y_raw.data());
    for (std::size_t i = 0; i < y.size(); ++i) {
        CHECK(std::abs(y.data[i] - y_raw[i]) <= 1e-15);
    }

    // LinearOperator::apply_with_forcing(const State&, const State&, State&)
    State y_forced(grid);
    op.apply_with_forcing(x, f, y_forced);
    for (std::size_t i = 0; i < y_forced.size(); ++i) {
        CHECK(std::abs(y_forced.data[i] - (y.data[i] + f.data[i])) <= 1e-15);
    }

    // LinearOperator::apply_preconditioner(const State&, State&) matches raw-pointer overload
    State z(grid);
    op.apply_preconditioner(f, z);
    std::vector<double> z_raw(static_cast<std::size_t>(grid.state_size), 0.0);
    op.apply_preconditioner(f.data.data(), z_raw.data());
    for (std::size_t i = 0; i < z.size(); ++i) {
        CHECK(std::abs(z.data[i] - z_raw[i]) <= 1e-15);
    }

    // LinearOperator::hdiff_rate()
    const auto& hdiff = op.hdiff_rate();
    CHECK(hdiff.size() == static_cast<std::size_t>(grid.T + 1));
    CHECK(hdiff[0] == 0.0);
    CHECK(hdiff[static_cast<std::size_t>(grid.T)] > 0.0);

    // State::zero()
    y.zero();
    for (double val : y.data) {
        CHECK(val == 0.0);
    }

    // SpectralTransform::uv_to_vordiv_2d matches curl_div_2d
    const std::size_t ngrid2d = static_cast<std::size_t>(grid.nlat) * grid.nlon;
    std::vector<double> u_grid(ngrid2d, 0.0);
    std::vector<double> v_grid(ngrid2d, 0.0);
    for (int j = 0; j < grid.nlat; ++j) {
        for (int i = 0; i < grid.nlon; ++i) {
            const std::size_t idx = static_cast<std::size_t>(j) * grid.nlon + i;
            u_grid[idx] = std::cos(grid.lat_rad[j]) * std::cos(grid.lon_rad[i]);
            v_grid[idx] = std::cos(grid.lat_rad[j]) * std::sin(2.0 * grid.lon_rad[i]);
        }
    }
    std::vector<double> vor1(static_cast<std::size_t>(grid.nmodes), 0.0);
    std::vector<double> div1(static_cast<std::size_t>(grid.nmodes), 0.0);
    std::vector<double> vor2(static_cast<std::size_t>(grid.nmodes), 0.0);
    std::vector<double> div2(static_cast<std::size_t>(grid.nmodes), 0.0);
    spec.uv_to_vordiv_2d(u_grid.data(), v_grid.data(), vor1.data(), div1.data());
    spec.curl_div_2d(u_grid.data(), v_grid.data(), vor2.data(), div2.data());
    for (std::size_t i = 0; i < vor1.size(); ++i) {
        CHECK(std::abs(vor1[i] - vor2[i]) <= 1e-15);
        CHECK(std::abs(div1[i] - div2[i]) <= 1e-15);
    }

    // Solver free functions (solver.hpp): v0.1 overloads, residual_norm overloads,
    // compute_residual_diagnostics, and time integration
    State x_gmres(grid);
    OpenLBMSolveInfo info_gmres{};
    solve_gmres(grid, op, f.data.data(), x_gmres.data.data(), 1e-8, 50, 20, &info_gmres);
    CHECK(info_gmres.converged == 1);
    CHECK(info_gmres.rel_residual < 1e-8);

    State x_gmres_scaled(grid);
    OpenLBMSolveInfo info_gmres_scaled{};
    solve_gmres(
        grid, op, f.data.data(), x_gmres_scaled.data.data(), 1e-8, 50, 20, &info_gmres_scaled,
        OPENLBM_NORM_ENERGY_SCALED
    );
    CHECK(info_gmres_scaled.converged == 1);
    CHECK(info_gmres_scaled.rel_residual < 1e-8);

    State x_bicg(grid);
    OpenLBMSolveInfo info_bicg{};
    solve_bicgstab(grid, op, f.data.data(), x_bicg.data.data(), 1e-8, 50, &info_bicg);
    CHECK(info_bicg.converged == 1);
    CHECK(info_bicg.rel_residual < 1e-8);

    State x_bicg_scaled(grid);
    OpenLBMSolveInfo info_bicg_scaled{};
    solve_bicgstab(
        grid, op, f.data.data(), x_bicg_scaled.data.data(), 1e-8, 50, &info_bicg_scaled,
        OPENLBM_NORM_ENERGY_SCALED
    );
    CHECK(info_bicg_scaled.converged == 1);
    CHECK(info_bicg_scaled.rel_residual < 1e-8);

    OpenLBMResidualDiagnostics diag{};
    compute_residual_diagnostics(grid, op, f.data.data(), x_gmres_scaled.data.data(), &diag);
    CHECK(diag.rel_scaled < 1e-8);
    CHECK(std::abs(diag.rel_scaled - info_gmres_scaled.rel_residual) <= 1e-12);
    CHECK(diag.rel_unscaled < 1e-7);

    State x_int(grid);
    OpenLBMSolveInfo info_int{};
    integrate_time(
        grid,
        op,
        nullptr,
        f.data.data(),
        1800.0,
        2,
        OPENLBM_SCHEME_SEMI_IMPLICIT,
        x_int.data.data(),
        &info_int
    );
    CHECK(info_int.converged == 1);
    CHECK(info_int.iterations == 2);

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All C++ API compatibility tests passed.\n";
    return 0;
}
