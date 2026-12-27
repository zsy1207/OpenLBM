#include <atomic>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "openlbm/operator.hpp"
#include "openlbm/portability.hpp"
#include "openlbm/solver.hpp"

static_assert(std::is_copy_constructible_v<openlbm::SpectralTransform>);
static_assert(std::is_move_constructible_v<openlbm::SpectralTransform>);
static_assert(std::is_nothrow_move_constructible_v<openlbm::SpectralTransform>);
static_assert(!std::is_copy_assignable_v<openlbm::SpectralTransform>);
static_assert(!std::is_move_assignable_v<openlbm::SpectralTransform>);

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

void scale_copy_restrict(const double* OPENLBM_RESTRICT src, double* OPENLBM_RESTRICT dst,
                         std::size_t n, double factor) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = factor * src[i];
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

} // namespace

int main() {
    using namespace openlbm;

    Config cfg = Config::make_default(7, 5);
    const std::vector<double> default_sigma = default_sigma_levels(cfg.nlev);
    CHECK(default_sigma.size() == static_cast<std::size_t>(cfg.nlev));

    Grid grid = Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(),
                             cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
    CHECK(grid.memory_bytes() > 0);

    SpectralTransform spec(grid);
    const std::size_t spec_cold_bytes = spec.memory_bytes();
    CHECK(spec_cold_bytes > 0);

    BasicState bs;
    bs.allocate(grid);
    bs.is_rest = true;
    bs.T0 = default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;
    CHECK(bs.memory_bytes() > 0);

    BasicState bs_rest;
    bs_rest.is_rest = false; // Verify allocate_rest() re-establishes is_rest = true
    bs_rest.allocate_rest(grid);
    CHECK(bs_rest.is_rest);
    bs_rest.T0 = default_temperature_profile(grid.sigma);
    bs_rest.ps0 = grid.p_ref;
    CHECK(bs_rest.T0.size() == static_cast<std::size_t>(grid.nlev));
    CHECK(bs_rest.u.empty());
    CHECK(bs_rest.ps.empty());
    CHECK(bs_rest.memory_bytes() < bs.memory_bytes());

    BasicState bs_3d;
    CHECK(bs_3d.is_rest); // Default-constructed BasicState starts with is_rest == true
    bs_3d.allocate_3d(grid);
    CHECK(!bs_3d.is_rest); // Verify allocate_3d() establishes is_rest = false
    CHECK(bs_3d.u.size() == static_cast<std::size_t>(grid.nlev) * grid.nlat * grid.nlon);
    CHECK(bs_3d.vor.empty());
    CHECK(bs_3d.T_anom.empty());
    CHECK(bs_3d.v_dot_grad_pi.empty());
    CHECK(bs_3d.memory_bytes() < bs.memory_bytes());

    // In-place reuse of a BasicState across allocate_3d -> allocate_rest -> allocate_3d
    {
        BasicState bs_reuse;
        bs_reuse.allocate_3d(grid);
        CHECK(!bs_reuse.is_rest);
        CHECK(!bs_reuse.u.empty());
        bs_reuse.allocate_rest(grid);
        CHECK(bs_reuse.is_rest);
        CHECK(bs_reuse.u.empty());
        CHECK(bs_reuse.ps.empty());
        bs_reuse.allocate_3d(grid);
        CHECK(!bs_reuse.is_rest);
        CHECK(bs_reuse.u.size() == static_cast<std::size_t>(grid.nlev) * grid.nlat * grid.nlon);
    }

    // Populate non-trivial 3D fields in bs_3d and mirror them into an allocate()-backed BasicState
    const std::size_t n2d_bs = static_cast<std::size_t>(grid.nlat) * grid.nlon;
    bs_3d.T0 = default_temperature_profile(grid.sigma);
    bs_3d.ps0 = grid.p_ref;
    for (int k = 0; k < grid.nlev; ++k) {
        for (int j = 0; j < grid.nlat; ++j) {
            const double c = grid.coslat[static_cast<std::size_t>(j)];
            const double s = grid.mu[static_cast<std::size_t>(j)];
            for (int i = 0; i < grid.nlon; ++i) {
                const std::size_t idx2 = static_cast<std::size_t>(j) * grid.nlon + i;
                const std::size_t idx3 = static_cast<std::size_t>(k) * n2d_bs + idx2;
                const double lon = grid.lon_rad[static_cast<std::size_t>(i)];
                bs_3d.u[idx3] = 10.0 * c * (1.0 + 0.1 * std::cos(lon));
                bs_3d.v[idx3] = 2.0 * c * std::sin(lon);
                bs_3d.abs_vor[idx3] = grid.coriolis[static_cast<std::size_t>(j)] + 1e-6 * s;
                bs_3d.div[idx3] = 1e-7 * c * std::cos(2.0 * lon);
                bs_3d.T[idx3] =
                    bs_3d.T0[static_cast<std::size_t>(k)] + 5.0 * (c - 0.5) * std::cos(lon);
                bs_3d.omega_over_p[idx3] = -1e-7 * c * std::sin(lon);
                if (k == 0) {
                    bs_3d.dpi_dx[idx2] = 1e-9 * std::sin(lon);
                    bs_3d.dpi_dy[idx2] = -1e-9 * s;
                }
            }
        }
    }

    BasicState bs_3d_full;
    bs_3d_full.allocate(grid);
    bs_3d_full.is_rest = false;
    bs_3d_full.T0 = bs_3d.T0;
    bs_3d_full.ps0 = bs_3d.ps0;
    bs_3d_full.u = bs_3d.u;
    bs_3d_full.v = bs_3d.v;
    bs_3d_full.abs_vor = bs_3d.abs_vor;
    bs_3d_full.div = bs_3d.div;
    bs_3d_full.T = bs_3d.T;
    bs_3d_full.dpi_dx = bs_3d.dpi_dx;
    bs_3d_full.dpi_dy = bs_3d.dpi_dy;
    bs_3d_full.omega_over_p = bs_3d.omega_over_p;
    bs_3d_full.sigdot_half_tb = bs_3d.sigdot_half_tb;
    for (int k = 0; k < grid.nlev; ++k) {
        for (std::size_t idx2 = 0; idx2 < n2d_bs; ++idx2) {
            const std::size_t idx3 = static_cast<std::size_t>(k) * n2d_bs + idx2;
            bs_3d_full.T_anom[idx3] =
                bs_3d_full.T[idx3] - bs_3d_full.T0[static_cast<std::size_t>(k)];
        }
    }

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

    // Bind allocate_rest() / allocate_3d() BasicStates via LinearOperator::set_basic_state/apply,
    // verify transitions both ways (rest -> 3D -> rest -> 3D), invariant enforcement, and
    // concurrency
    {
        LinearOperator op_full_3d(grid, spec, cfg);
        op_full_3d.set_basic_state(bs_3d_full);
        State y_3d_ref(grid);
        op_full_3d.apply(x, y_3d_ref);

        LinearOperator op_trans(grid, spec, cfg);
        op_trans.set_basic_state(bs_rest);
        const std::size_t op_rest_bytes = op_trans.memory_bytes();
        State y_rest_lean(grid);
        op_trans.apply(x, y_rest_lean);
        for (std::size_t i = 0; i < y_rest_lean.size(); ++i) {
            CHECK(y_rest_lean.data[i] == y.data[i]);
        }

        // Transition rest -> 3D
        op_trans.set_basic_state(bs_3d);
        const std::size_t op_3d_bytes = op_trans.memory_bytes();
        CHECK(op_3d_bytes > op_rest_bytes);
        State y_3d_lean(grid);
        op_trans.apply(x, y_3d_lean);
        bool differs_from_rest = false;
        for (std::size_t i = 0; i < y_3d_lean.size(); ++i) {
            CHECK(std::isfinite(y_3d_lean.data[i]));
            CHECK(y_3d_lean.data[i] == y_3d_ref.data[i]);
            if (std::abs(y_3d_lean.data[i] - y_rest_lean.data[i]) > 1e-12) {
                differs_from_rest = true;
            }
        }
        CHECK(differs_from_rest);

        // Transition 3D -> rest
        op_trans.set_basic_state(bs_rest);
        CHECK(op_trans.memory_bytes() == op_rest_bytes);
        State y_rest_after(grid);
        op_trans.apply(x, y_rest_after);
        for (std::size_t i = 0; i < y_rest_after.size(); ++i) {
            CHECK(y_rest_after.data[i] == y_rest_lean.data[i]);
        }

        // Transition rest -> 3D again
        op_trans.set_basic_state(bs_3d);
        State y_3d_after(grid);
        op_trans.apply(x, y_3d_after);
        for (std::size_t i = 0; i < y_3d_after.size(); ++i) {
            CHECK(y_3d_after.data[i] == y_3d_ref.data[i]);
        }

        // Enforce invariant: non-resting BasicState with empty 3D buffers, or any BasicState
        // with empty/mismatched T0 or omega_bar, must be rejected while preserving previous
        // operator state (strong exception safety)
        State z_3d_ref(grid);
        op_trans.apply_preconditioner(f, z_3d_ref);

        BasicState bs_invalid;
        bs_invalid.allocate_rest(grid);
        bs_invalid.is_rest = false;
        bool threw_invalid = false;
        try {
            op_trans.set_basic_state(bs_invalid);
        } catch (const std::invalid_argument&) {
            threw_invalid = true;
        }
        CHECK(threw_invalid);

        BasicState bs_empty_t0;
        bool threw_empty_t0 = false;
        try {
            op_trans.set_basic_state(bs_empty_t0);
        } catch (const std::invalid_argument&) {
            threw_empty_t0 = true;
        }
        CHECK(threw_empty_t0);

        BasicState bs_empty_omega_rest = bs_rest;
        bs_empty_omega_rest.omega_bar.clear();
        bool threw_empty_omega_rest = false;
        try {
            op_trans.set_basic_state(bs_empty_omega_rest);
        } catch (const std::invalid_argument&) {
            threw_empty_omega_rest = true;
        }
        CHECK(threw_empty_omega_rest);

        BasicState bs_empty_omega_3d = bs_3d;
        bs_empty_omega_3d.omega_bar.clear();
        bool threw_empty_omega_3d = false;
        try {
            op_trans.set_basic_state(bs_empty_omega_3d);
        } catch (const std::invalid_argument&) {
            threw_empty_omega_3d = true;
        }
        CHECK(threw_empty_omega_3d);

        State y_after_failed_set(grid);
        op_trans.apply(x, y_after_failed_set);
        for (std::size_t i = 0; i < y_after_failed_set.size(); ++i) {
            CHECK(y_after_failed_set.data[i] == y_3d_ref.data[i]);
        }
        State z_after_failed_set(grid);
        op_trans.apply_preconditioner(f, z_after_failed_set);
        for (std::size_t i = 0; i < z_after_failed_set.size(); ++i) {
            CHECK(z_after_failed_set.data[i] == z_3d_ref.data[i]);
        }

        // Also verify a resting-bound operator remains usable (apply + BTD preconditioner)
        // after rejecting a resting BasicState with cleared omega_bar
        LinearOperator op_rest_guard(grid, spec, cfg);
        op_rest_guard.set_basic_state(bs_rest);
        State z_rest_ref(grid);
        op_rest_guard.apply_preconditioner(f, z_rest_ref);
        bool threw_rest_guard_omega = false;
        try {
            op_rest_guard.set_basic_state(bs_empty_omega_rest);
        } catch (const std::invalid_argument&) {
            threw_rest_guard_omega = true;
        }
        CHECK(threw_rest_guard_omega);
        State y_rest_guard_after(grid);
        op_rest_guard.apply(x, y_rest_guard_after);
        State z_rest_guard_after(grid);
        op_rest_guard.apply_preconditioner(f, z_rest_guard_after);
        for (std::size_t i = 0; i < y_rest_guard_after.size(); ++i) {
            CHECK(y_rest_guard_after.data[i] == y_rest_lean.data[i]);
            CHECK(z_rest_guard_after.data[i] == z_rest_ref.data[i]);
        }

        // Concurrent apply() calls:
        // 1) Shared const LinearOperator bound to allocate_rest() BasicState
        LinearOperator op_rest_shared(grid, spec, cfg);
        op_rest_shared.set_basic_state(bs_rest);
        constexpr int kNumThreads = 4;
        std::atomic<int> concurrent_mismatches{0};
        {
            std::vector<std::thread> threads;
            threads.reserve(kNumThreads);
            for (int t = 0; t < kNumThreads; ++t) {
                threads.emplace_back([&]() {
                    State y_local(grid);
                    for (int iter = 0; iter < 5; ++iter) {
                        op_rest_shared.apply(x, y_local);
                        for (std::size_t i = 0; i < y_local.size(); ++i) {
                            if (y_local.data[i] != y_rest_lean.data[i]) {
                                concurrent_mismatches.fetch_add(1, std::memory_order_relaxed);
                                break;
                            }
                        }
                    }
                });
            }
            for (auto& th : threads)
                th.join();
        }
        CHECK(concurrent_mismatches.load() == 0);

        // 2) Concurrent per-thread LinearOperator + SpectralTransform sharing const allocate_3d()
        // BasicState
        {
            std::vector<std::thread> threads;
            threads.reserve(kNumThreads);
            for (int t = 0; t < kNumThreads; ++t) {
                threads.emplace_back([&]() {
                    SpectralTransform spec_local(grid);
                    LinearOperator op_local(grid, spec_local, cfg);
                    op_local.set_basic_state(bs_3d);
                    State y_local(grid);
                    for (int iter = 0; iter < 3; ++iter) {
                        op_local.apply(x, y_local);
                        for (std::size_t i = 0; i < y_local.size(); ++i) {
                            if (y_local.data[i] != y_3d_ref.data[i]) {
                                concurrent_mismatches.fetch_add(1, std::memory_order_relaxed);
                                break;
                            }
                        }
                    }
                });
            }
            for (auto& th : threads)
                th.join();
        }
        CHECK(concurrent_mismatches.load() == 0);
    }

    // LinearOperator::apply_with_forcing(const State&, const State&, State&)
    State y_forced(grid);
    op.apply_with_forcing(x, f, y_forced);
    for (std::size_t i = 0; i < y_forced.size(); ++i) {
        CHECK(std::abs(y_forced.data[i] - (y.data[i] + f.data[i])) <= 1e-15);
    }

    // No operator application may overwrite one of its inputs. The two read-only
    // inputs to apply_with_forcing may, however, refer to the same State.
    const auto reject_without_write = [&](auto call, State& output) {
        const auto original = output.data;
        bool rejected = false;
        try {
            call();
        } catch (const std::invalid_argument& e) {
            rejected = std::string(e.what()).find("overlap") != std::string::npos;
        }
        CHECK(rejected);
        CHECK(output.data == original);
    };
    reject_without_write([&] { op.apply(x, x); }, x);
    reject_without_write([&] { op.apply_steady(x, x); }, x);
    reject_without_write([&] { op.apply_with_forcing(x, f, x); }, x);
    reject_without_write([&] { op.apply_with_forcing(x, f, f); }, f);
    op.apply_with_forcing(x, x, y_forced);
    for (std::size_t i = 0; i < y_forced.size(); ++i) {
        CHECK(y_forced.data[i] == y.data[i] + x.data[i]);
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

    // SpectralTransform copy and move construction:
    //  - must start with an independent empty scratch pool (never copy live lease addresses)
    //  - must produce numerically identical 2D/3D transforms and LinearOperator::apply() results
    CHECK(spec.memory_bytes() > spec_cold_bytes);
    {
        // Hold an active lease on `spec` while copying to verify isolation.
        SpectralTransform::TeamScratchLease active_lease(spec, 1);
        SpectralTransform spec_copy(spec);
        CHECK(spec_copy.memory_bytes() == spec_cold_bytes);

        std::vector<double> vor_copy(static_cast<std::size_t>(grid.nmodes), 0.0);
        std::vector<double> div_copy(static_cast<std::size_t>(grid.nmodes), 0.0);
        spec_copy.curl_div_2d(u_grid.data(), v_grid.data(), vor_copy.data(), div_copy.data());
        for (std::size_t i = 0; i < vor1.size(); ++i) {
            CHECK(std::abs(vor_copy[i] - vor1[i]) <= 1e-15);
            CHECK(std::abs(div_copy[i] - div1[i]) <= 1e-15);
        }

        std::vector<double> u_ref(ngrid2d, 0.0);
        std::vector<double> v_ref(ngrid2d, 0.0);
        std::vector<double> u_copy(ngrid2d, 0.0);
        std::vector<double> v_copy(ngrid2d, 0.0);
        spec.vordiv_to_uv_2d(vor1.data(), div1.data(), u_ref.data(), v_ref.data());
        spec_copy.vordiv_to_uv_2d(vor1.data(), div1.data(), u_copy.data(), v_copy.data());
        for (std::size_t i = 0; i < ngrid2d; ++i) {
            CHECK(std::abs(u_copy[i] - u_ref[i]) <= 1e-15);
            CHECK(std::abs(v_copy[i] - v_ref[i]) <= 1e-15);
        }

        LinearOperator op_copy(grid, spec_copy, cfg);
        op_copy.set_basic_state(bs);
        State y_copy(grid);
        op_copy.apply(x, y_copy);
        for (std::size_t i = 0; i < y_copy.size(); ++i) {
            CHECK(std::abs(y_copy.data[i] - y_raw[i]) <= 1e-15);
        }
        CHECK(spec_copy.memory_bytes() > spec_cold_bytes);
    }

    {
        SpectralTransform spec_src(grid);
        std::vector<double> tmp_spec(static_cast<std::size_t>(grid.nmodes), 0.0);
        spec_src.g2s_2d(u_grid.data(), tmp_spec.data());
        CHECK(spec_src.memory_bytes() > spec_cold_bytes);

        SpectralTransform spec_moved(std::move(spec_src));
        CHECK(spec_moved.memory_bytes() == spec_cold_bytes);

        std::vector<double> vor_moved(static_cast<std::size_t>(grid.nmodes), 0.0);
        std::vector<double> div_moved(static_cast<std::size_t>(grid.nmodes), 0.0);
        spec_moved.curl_div_2d(u_grid.data(), v_grid.data(), vor_moved.data(), div_moved.data());
        for (std::size_t i = 0; i < vor1.size(); ++i) {
            CHECK(std::abs(vor_moved[i] - vor1[i]) <= 1e-15);
            CHECK(std::abs(div_moved[i] - div1[i]) <= 1e-15);
        }

        LinearOperator op_moved(grid, spec_moved, cfg);
        op_moved.set_basic_state(bs);
        State y_moved(grid);
        op_moved.apply(x, y_moved);
        for (std::size_t i = 0; i < y_moved.size(); ++i) {
            CHECK(std::abs(y_moved.data[i] - y_raw[i]) <= 1e-15);
        }
        CHECK(spec_moved.memory_bytes() > spec_cold_bytes);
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
    solve_gmres(grid, op, f.data.data(), x_gmres_scaled.data.data(), 1e-8, 50, 20,
                &info_gmres_scaled, OPENLBM_NORM_ENERGY_SCALED);
    CHECK(info_gmres_scaled.converged == 1);
    CHECK(info_gmres_scaled.rel_residual < 1e-8);

    State x_bicg(grid);
    OpenLBMSolveInfo info_bicg{};
    solve_bicgstab(grid, op, f.data.data(), x_bicg.data.data(), 1e-8, 50, &info_bicg);
    CHECK(info_bicg.converged == 1);
    CHECK(info_bicg.rel_residual < 1e-8);

    State x_bicg_scaled(grid);
    OpenLBMSolveInfo info_bicg_scaled{};
    solve_bicgstab(grid, op, f.data.data(), x_bicg_scaled.data.data(), 1e-8, 50, &info_bicg_scaled,
                   OPENLBM_NORM_ENERGY_SCALED);
    CHECK(info_bicg_scaled.converged == 1);
    CHECK(info_bicg_scaled.rel_residual < 1e-8);

    OpenLBMResidualDiagnostics diag{};
    compute_residual_diagnostics(grid, op, f.data.data(), x_gmres_scaled.data.data(), &diag);
    CHECK(diag.rel_scaled < 1e-8);
    CHECK(std::abs(diag.rel_scaled - info_gmres_scaled.rel_residual) <= 1e-12);
    CHECK(diag.rel_unscaled < 1e-7);

    State x_int(grid);
    OpenLBMSolveInfo info_int{};
    integrate_time(grid, op, nullptr, f.data.data(), 1800.0, 2, OPENLBM_SCHEME_SEMI_IMPLICIT,
                   x_int.data.data(), &info_int);
    CHECK(info_int.converged == 1);
    CHECK(info_int.iterations == 2);

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All C++ API compatibility tests passed.\n";
    return 0;
}
