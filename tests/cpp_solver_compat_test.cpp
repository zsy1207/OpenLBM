#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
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

    // The historical normalized rate should not form an overflowing integer
    // power or lose a representable final product to intermediate underflow.
    {
        Config historic = Config::make_default(7, 2);
        historic.hdiff_momentum_mode = 2;
        historic.hdiff_efold_sec = 1.e-300;
        historic.hdiff_order = 400;
        auto grid = Grid::create(historic.truncation, historic.nlat, historic.nlon, historic.nlev,
                                 historic.sigma.data(), historic.radius, historic.omega,
                                 historic.gravity, historic.r_gas, historic.cp, historic.p_ref);
        SpectralTransform transform(grid);
        LinearOperator hist(grid, transform, historic);
        const auto& rate = hist.hdiff_rate_mom();
        const auto& scalar = hist.hdiff_rate();
        CHECK(rate[0] == 0.0 && rate[1] == 0.0);
        // Decimal arithmetic: (2/56)^400/1e-300, (6/56)^400/1e-300,
        // and [(6/56)^400 - (2/56)^400]/1e-300.
        CHECK(std::abs(scalar[1] / 1.3702110423276524e-279 - 1.0) < 2.e-12);
        CHECK(std::abs(scalar[2] / 9.6669472991746679e-89 - 1.0) < 2.e-12);
        CHECK(std::abs(rate[2] / 9.6669472991746679e-89 - 1.0) < 2.e-12);
        CHECK(std::abs(rate[7] / 1.e300 - 1.0) < 1.e-14);
        for (std::size_t n = 0; n < rate.size(); ++n) {
            CHECK(rate[n] <= scalar[n]);
        }
    }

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

    // Stage-buffer reuse must preserve both schemes' zero-step and in-place
    // initial-state contracts, with and without a trailing diagnostic.
    std::vector<double> initial(N, 0.0), zero(N, 0.0), separate(N), aliased(N), no_info(N);
    initial[static_cast<std::size_t>(g.temp_offset(0)) + 1] = 1e-3;
    const auto check_tendency = [&](const std::vector<double>& state,
                                    const OpenLBMSolveInfoEx& diag) {
        std::vector<double> residual(N);
        op.apply(state.data(), residual.data());
        double absolute = 0.0, forcing_norm = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            absolute = std::hypot(absolute, residual[i] + f_compat[i]);
            forcing_norm = std::hypot(forcing_norm, f_compat[i]);
        }
        CHECK(absolute > 0.0);
        CHECK(forcing_norm > 0.0);
        CHECK(std::abs(diag.abs_residual - absolute) <= absolute * 1e-13);
        CHECK(std::abs(diag.rel_residual - absolute / forcing_norm) <=
              absolute / forcing_norm * 1e-13);
    };
    for (const int scheme : {OPENLBM_SCHEME_RK4, OPENLBM_SCHEME_SEMI_IMPLICIT}) {
        info_ex = OpenLBMSolveInfoEx{};
        openlbm::integrate_time_ex(g, op, initial.data(), f_compat.data(), 60.0, 0, scheme,
                                   separate.data(), &info_ex);
        CHECK(separate == initial);
        CHECK(info_ex.struct_size == sizeof(OpenLBMSolveInfoEx));
        CHECK(info_ex.converged == 1);
        CHECK(info_ex.iterations == 0);
        CHECK(info_ex.matvecs == 1);
        CHECK(std::isfinite(info_ex.abs_residual));
        CHECK(std::isfinite(info_ex.rel_residual));
        check_tendency(separate, info_ex);
        aliased = initial;
        openlbm::integrate_time_ex(g, op, aliased.data(), f_compat.data(), 60.0, 0, scheme,
                                   aliased.data(), nullptr);
        CHECK(aliased == initial);
        openlbm::integrate_time_ex(g, op, nullptr, nullptr, 60.0, 0, scheme, separate.data(),
                                   nullptr);
        CHECK(separate == zero);

        // Repeat the integration through distinct, aliased and no-info outputs.
        info_ex = OpenLBMSolveInfoEx{};
        openlbm::integrate_time_ex(g, op, initial.data(), f_compat.data(), 60.0, 3, scheme,
                                   separate.data(), &info_ex);
        CHECK(info_ex.converged == 1);
        CHECK(info_ex.iterations == 3);
        CHECK(info_ex.matvecs == 3 * (scheme == OPENLBM_SCHEME_RK4 ? 4 : 2) + 1);
        CHECK(std::isfinite(info_ex.abs_residual));
        CHECK(std::isfinite(info_ex.rel_residual));
        check_tendency(separate, info_ex);
        CHECK(separate != initial);
        const auto expected_info = info_ex;
        aliased = initial;
        info_ex = OpenLBMSolveInfoEx{};
        openlbm::integrate_time_ex(g, op, aliased.data(), f_compat.data(), 60.0, 3, scheme,
                                   aliased.data(), &info_ex);
        CHECK(aliased == separate);
        CHECK(info_ex.matvecs == expected_info.matvecs);
        CHECK(info_ex.abs_residual == expected_info.abs_residual);
        CHECK(info_ex.rel_residual == expected_info.rel_residual);
        openlbm::integrate_time_ex(g, op, initial.data(), f_compat.data(), 60.0, 3, scheme,
                                   no_info.data(), nullptr);
        CHECK(no_info == separate);
    }

    // The new named C++ binding leaves the public class layout unchanged.
    // It reuses the same L and IMEX matrices but does not build a steady preconditioner.
    LinearOperator transient(g, spec, cfg);
    transient.set_basic_state_for_transient(bs);
    CHECK(!transient.has_steady_preconditioner());
    CHECK(op.has_steady_preconditioner());
    std::vector<double> normal(N), transient_result(N);
    op.apply(initial.data(), normal.data());
    transient.apply(initial.data(), transient_result.data());
    CHECK(normal == transient_result);
    for (const int scheme : {OPENLBM_SCHEME_RK4, OPENLBM_SCHEME_SEMI_IMPLICIT}) {
        openlbm::integrate_time_ex(g, op, initial.data(), f_compat.data(), 60.0, 3, scheme,
                                   normal.data(), nullptr);
        openlbm::integrate_time_ex(g, transient, initial.data(), f_compat.data(), 60.0, 3, scheme,
                                   transient_result.data(), nullptr);
        CHECK(normal == transient_result);
    }
    const auto sentinel = transient_result;
    const std::vector<double> zero_forcing(N, 0.0);
    const std::vector<double>* const forcing_cases[] = {&zero_forcing, &f_compat};
    for (const auto* forcing : forcing_cases) {
        info_ex = OpenLBMSolveInfoEx{};
        info_ex.iterations = 12345;
        bool threw = false;
        try {
            transient.apply_preconditioner(forcing->data(), transient_result.data());
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(transient_result == sentinel);
        // Every solver is refused before it can handle even a zero RHS or modify outputs.
        const auto expect_rejection = [&](auto&& solve) {
            bool rejected = false;
            try {
                solve();
            } catch (const std::runtime_error&) {
                rejected = true;
            }
            CHECK(rejected);
            CHECK(transient_result == sentinel);
            CHECK(info_ex.iterations == 12345);
        };
        expect_rejection([&] {
            openlbm::solve_gmres_ex(g, transient, forcing->data(), transient_result.data(), 1e-8,
                                    200, 30, &info_ex);
        });
        expect_rejection([&] {
            openlbm::solve_gmres_lowmem_ex(g, transient, forcing->data(), transient_result.data(),
                                           1e-8, 200, 30, &info_ex);
        });
        expect_rejection([&] {
            openlbm::solve_gcrodr_ex(g, transient, forcing->data(), transient_result.data(), 1e-8,
                                     200, 30, &info_ex);
        });
        expect_rejection([&] {
            openlbm::solve_bicgstab_ex(g, transient, forcing->data(), transient_result.data(), 1e-8,
                                       200, &info_ex);
        });
    }

    // A second explicit transient binding stays transient. The existing named
    // steady-capable binding continues to restore the normal C++ behavior.
    transient.set_basic_state_for_transient(bs);
    CHECK(!transient.has_steady_preconditioner());
    transient.set_basic_state(bs);
    CHECK(transient.has_steady_preconditioner());
    openlbm::solve_gmres_ex(g, transient, f_compat.data(), transient_result.data(), 1e-8, 200, 30,
                            &info_ex);
    CHECK(info_ex.converged == 1);

    // Blocked s-step FP64 orthogonalization regression (N >= 16384, flexible = true):
    // T21L20 has state_size = (3 * 20 + 1) * (21 + 1)^2 = 29,524 >= kArnoldiBlockMinN.
    {
        Config blk_cfg = Config::make_default(21, 20);
        blk_cfg.pi_damping = 1e-6;
        Grid bg = Grid::create(blk_cfg.truncation, blk_cfg.nlat, blk_cfg.nlon, blk_cfg.nlev,
                               blk_cfg.sigma.data(), blk_cfg.radius, blk_cfg.omega, blk_cfg.gravity,
                               blk_cfg.r_gas, blk_cfg.cp, blk_cfg.p_ref);
        SpectralTransform bspec(bg);
        BasicState bbs;
        bbs.allocate(bg);
        bbs.is_rest = false;
        bbs.T0 = default_temperature_profile(bg.sigma);
        bbs.ps0 = bg.p_ref;
        const int bK = bg.nlev;
        const int bnlat = bg.nlat;
        const int bnlon = bg.nlon;
        for (int k = 0; k < bK; ++k) {
            const double vert =
                std::sin(3.14159265358979323846 * bg.sigma[static_cast<std::size_t>(k)]);
            for (int j = 0; j < bnlat; ++j) {
                const double phi = bg.lat_rad[static_cast<std::size_t>(j)];
                const double s2 = std::sin(2.0 * phi);
                for (int i = 0; i < bnlon; ++i) {
                    const std::size_t idx = static_cast<std::size_t>((k * bnlat + j) * bnlon + i);
                    bbs.u[idx] = 20.0 * vert * (s2 * s2);
                    bbs.v[idx] = 0.0;
                    bbs.T[idx] =
                        bbs.T0[static_cast<std::size_t>(k)] - 12.0 * std::sin(phi) * std::sin(phi);
                    bbs.T_anom[idx] = bbs.T[idx] - bbs.T0[static_cast<std::size_t>(k)];
                    bbs.vor[idx] = 0.0;
                    bbs.abs_vor[idx] = bg.coriolis[static_cast<std::size_t>(j)];
                    bbs.div[idx] = 0.0;
                }
            }
        }
        for (int j = 0; j < bnlat; ++j) {
            for (int i = 0; i < bnlon; ++i) {
                const std::size_t idx = static_cast<std::size_t>(j * bnlon + i);
                bbs.ps[idx] = bbs.ps0;
                bbs.pi[idx] = 0.0;
            }
        }

        LinearOperator bop(bg, bspec, blk_cfg);
        bop.set_basic_state(bbs);

        const std::size_t bN = static_cast<std::size_t>(bg.state_size);
        CHECK(bN >= 16384);
        std::vector<double> rhs(bN, 0.0);
        const std::size_t bnmodes = static_cast<std::size_t>(bg.nmodes);
        for (int k = 0; k < bK; ++k) {
            const std::size_t t_off = static_cast<std::size_t>(bg.temp_offset(k));
            for (std::size_t m = 1; m < std::min<std::size_t>(bnmodes, 25); ++m) {
                rhs[t_off + m] = 1e-5 * std::sin(static_cast<double>((k + 1) * (m + 1))) /
                                 static_cast<double>(m + 1);
            }
        }

        std::vector<double> x_fp64(bN, 0.0);
        std::vector<double> x_lowmem(bN, 0.0);
        OpenLBMSolveInfoEx info_fp64{};
        OpenLBMSolveInfoEx info_lowmem{};
        openlbm::solve_gmres_ex(bg, bop, rhs.data(), x_fp64.data(), 1e-9, 300, 40, &info_fp64);
        openlbm::solve_gmres_lowmem_ex(bg, bop, rhs.data(), x_lowmem.data(), 1e-9, 300, 40,
                                       &info_lowmem);
        CHECK(info_fp64.converged == 1);
        CHECK(info_fp64.rel_residual <= 1e-9);
        CHECK(info_fp64.iterations > 8); // exercised blocked s=4 path
        CHECK(info_lowmem.converged == 1);

        double diff_sq = 0.0;
        double ref_sq = 0.0;
        for (std::size_t i = 0; i < bN; ++i) {
            const double d = x_fp64[i] - x_lowmem[i];
            diff_sq += d * d;
            ref_sq += x_lowmem[i] * x_lowmem[i];
        }
        CHECK(ref_sq > 0.0);
        CHECK(std::sqrt(diff_sq / ref_sq) < 1e-7);
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All C++ solver compatibility tests passed.\n";
    return 0;
}
