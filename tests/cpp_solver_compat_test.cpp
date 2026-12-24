#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

#include "openlbm/solver.hpp"

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

} // namespace

int main() {
    using namespace openlbm;

    Config cfg = Config::make_default(3, 2);
    cfg.pi_damping = 0.0;
    Grid g = Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(),
                          cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);

    SpectralTransform spec(g);
    BasicState bs;
    bs.allocate(g);
    bs.is_rest = true;
    bs.T0 = default_temperature_profile(g.sigma);
    bs.ps0 = g.p_ref;

    LinearOperator op(g, spec, cfg);
    op.set_basic_state(bs);

    const std::size_t N = static_cast<std::size_t>(g.state_size);
    const std::size_t pi0_off = static_cast<std::size_t>(g.pi_offset());

    // 1. Compatible physical forcing (T perturbation on non-zero mode)
    std::vector<double> f_compat(N, 0.0);
    f_compat[static_cast<std::size_t>(g.temp_offset(0)) + 1] = 1e-5;
    std::vector<double> x(N, 0.0);

    // v0.1 OpenLBMSolveInfo* signatures (and nullptr) must compile and work unambiguously
    OpenLBMSolveInfo info{};
    openlbm::solve_gmres(g, op, f_compat.data(), x.data(), 1e-8, 200, 30, &info);
    CHECK(info.converged == 1);
    CHECK(info.rel_residual <= 1e-8);
    openlbm::solve_gmres(g, op, f_compat.data(), x.data(), 1e-8, 200, 30, nullptr);

    info = OpenLBMSolveInfo{};
    openlbm::solve_bicgstab(g, op, f_compat.data(), x.data(), 1e-8, 200, &info);
    CHECK(info.converged == 1);
    CHECK(info.rel_residual <= 1e-8);
    openlbm::solve_bicgstab(g, op, f_compat.data(), x.data(), 1e-8, 200, nullptr);

    info = OpenLBMSolveInfo{};
    openlbm::integrate_time(g, op, nullptr, f_compat.data(), 1800.0, 2,
                            OPENLBM_SCHEME_SEMI_IMPLICIT, x.data(), &info);
    CHECK(info.converged == 1);
    CHECK(info.iterations == 2);
    openlbm::integrate_time(g, op, nullptr, f_compat.data(), 1800.0, 2, OPENLBM_SCHEME_RK4,
                            x.data(), nullptr);

    // 2. Incompatible global-mean mass source at pi_damping=0 via both v0.1 and *_ex entry points
    std::vector<double> f_incompat(N, 0.0);
    f_incompat[pi0_off] = 1e-8;

    info = OpenLBMSolveInfo{};
    openlbm::solve_gmres(g, op, f_incompat.data(), x.data(), 1e-8, 200, 30, &info);
    CHECK(info.converged == 0);
    CHECK(std::abs(info.rel_residual - 1.0) <= 1e-12);

    OpenLBMSolveInfoEx info_ex{};
    openlbm::solve_gmres_ex(g, op, f_incompat.data(), x.data(), 1e-8, 200, 30, &info_ex);
    CHECK(info_ex.struct_size == sizeof(OpenLBMSolveInfoEx));
    CHECK(info_ex.converged == 0);
    CHECK(std::abs(info_ex.rel_residual - 1.0) <= 1e-12);
    CHECK(info_ex.pinned_converged == 1);
    CHECK(info_ex.pinned_rel_residual <= 1e-12);

    info_ex = OpenLBMSolveInfoEx{};
    openlbm::solve_bicgstab_ex(g, op, f_incompat.data(), x.data(), 1e-8, 200, &info_ex);
    CHECK(info_ex.struct_size == sizeof(OpenLBMSolveInfoEx));
    CHECK(info_ex.converged == 0);
    CHECK(std::abs(info_ex.rel_residual - 1.0) <= 1e-12);
    CHECK(info_ex.pinned_converged == 1);
    CHECK(info_ex.pinned_rel_residual <= 1e-12);

    // Explicit energy-scaled norm overloads for *_ex entry points
    info_ex = OpenLBMSolveInfoEx{};
    openlbm::solve_gmres_ex(g, op, f_incompat.data(), x.data(), 1e-8, 200, 30, &info_ex,
                            OPENLBM_NORM_ENERGY_SCALED);
    CHECK(info_ex.struct_size == sizeof(OpenLBMSolveInfoEx));
    CHECK(info_ex.converged == 0);
    CHECK(std::abs(info_ex.rel_residual - 1.0) <= 1e-12);
    CHECK(info_ex.abs_residual > 1e-6); // scaled by c_ref (~290 m/s) * 1e-8
    CHECK(info_ex.pinned_converged == 1);
    CHECK(info_ex.pinned_rel_residual <= 1e-12);

    info_ex = OpenLBMSolveInfoEx{};
    openlbm::solve_bicgstab_ex(g, op, f_compat.data(), x.data(), 1e-8, 200, &info_ex,
                               OPENLBM_NORM_ENERGY_SCALED);
    CHECK(info_ex.struct_size == sizeof(OpenLBMSolveInfoEx));
    CHECK(info_ex.converged == 1);
    CHECK(info_ex.pinned_converged == 1);
    CHECK(info_ex.rel_residual <= 1e-8);
    CHECK(info_ex.pinned_rel_residual <= 1e-8);

    info_ex = OpenLBMSolveInfoEx{};
    openlbm::integrate_time_ex(g, op, nullptr, f_compat.data(), 1800.0, 2,
                               OPENLBM_SCHEME_SEMI_IMPLICIT, x.data(), &info_ex);
    CHECK(info_ex.struct_size == sizeof(OpenLBMSolveInfoEx));
    CHECK(info_ex.converged == 1);
    CHECK(info_ex.pinned_converged == 1);
    CHECK(info_ex.iterations == 2);

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All C++ solver compatibility tests passed.\n";
    return 0;
}
