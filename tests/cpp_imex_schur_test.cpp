#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "openlbm/operator.hpp"
#include "openlbm/solver.hpp"

namespace {

using namespace openlbm;

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

double l2_norm(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

double l2_rel_err(const std::vector<double>& a, const std::vector<double>& b) {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
}

BasicState make_rest_basic_state(const Grid& grid) {
    BasicState bs;
    bs.allocate(grid);
    bs.is_rest = true;
    bs.T0 = default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;
    return bs;
}

BasicState make_3d_basic_state(const Grid& grid) {
    BasicState bs;
    bs.allocate(grid);
    bs.is_rest = false;
    bs.T0 = default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;

    const int K = grid.nlev;
    const int nlat = grid.nlat;
    const int nlon = grid.nlon;
    const std::size_t n2d = static_cast<std::size_t>(nlat) * static_cast<std::size_t>(nlon);

    for (int k = 0; k < K; ++k) {
        const double s = grid.sigma[k];
        const double vert = std::sin(3.14159265358979323846 * s);
        for (int j = 0; j < nlat; ++j) {
            const double lat = grid.lat_rad[j];
            const double c = std::cos(lat);
            const double s2 = std::sin(2.0 * lat);
            for (int i = 0; i < nlon; ++i) {
                const double lon = grid.lon_rad[i];
                const std::size_t idx =
                    static_cast<std::size_t>(k) * n2d + static_cast<std::size_t>(j) * nlon + i;
                bs.u[idx] = 25.0 * vert * s2 * s2 * (1.0 + 0.15 * std::cos(2.0 * lon));
                bs.v[idx] = 2.0 * vert * c * std::sin(2.0 * lon);
                bs.T[idx] = bs.T0[k] + 10.0 * (c * c - 0.5) + 2.0 * c * std::cos(lon);
                bs.T_anom[idx] = bs.T[idx] - bs.T0[k];
                bs.vor[idx] = 1e-5 * vert * std::sin(lat) * (1.0 + 0.1 * std::cos(lon));
                bs.abs_vor[idx] = grid.coriolis[j] + bs.vor[idx];
                bs.div[idx] = 1e-6 * vert * c * std::sin(2.0 * lon);
            }
        }
    }
    for (int j = 0; j < nlat; ++j) {
        for (int i = 0; i < nlon; ++i) {
            const std::size_t idx = static_cast<std::size_t>(j) * nlon + i;
            bs.ps[idx] = bs.ps0 * (1.0 + 0.01 * std::cos(2.0 * grid.lat_rad[j]));
            bs.pi[idx] = std::log(bs.ps[idx] / grid.p_ref);
        }
    }
    return bs;
}

std::vector<double> make_synthetic_state(const Grid& grid, double scale, double freq) {
    const std::size_t N = static_cast<std::size_t>(grid.state_size);
    const std::size_t nm = static_cast<std::size_t>(grid.nmodes);
    const int K = grid.nlev;
    std::vector<double> v(N, 0.0);

    // Physically scaled perturbations: vor/div ~ 1e-6 s^-1, T ~ 1 K, pi ~ 1e-3
    const double s_vor = scale * 1e-6;
    const double s_div = scale * 1e-6;
    const double s_T = scale * 1.0;
    const double s_pi = scale * 1e-3;

    for (int k = 0; k < K; ++k) {
        for (std::size_t m = 0; m < nm; ++m) {
            const std::size_t iv = static_cast<std::size_t>(k) * nm + m;
            const std::size_t id = (static_cast<std::size_t>(K) + static_cast<std::size_t>(k)) * nm + m;
            const std::size_t it = (2 * static_cast<std::size_t>(K) + static_cast<std::size_t>(k)) * nm + m;
            v[iv] = s_vor * std::sin(freq * static_cast<double>(iv + 1));
            v[id] = s_div * std::sin(freq * static_cast<double>(id + 1));
            v[it] = s_T * std::sin(freq * static_cast<double>(it + 1));
        }
    }
    for (std::size_t m = 0; m < nm; ++m) {
        const std::size_t ip = 3 * static_cast<std::size_t>(K) * nm + m;
        v[ip] = s_pi * std::sin(freq * static_cast<double>(ip + 1));
    }

    // Emphasize n = 0 modes across all variables to exercise safe_neg_diag parity
    for (int k = 0; k < K; ++k) {
        v[static_cast<std::size_t>(k) * nm] = s_vor * (1.0 + 0.1 * k);
        v[(static_cast<std::size_t>(K) + static_cast<std::size_t>(k)) * nm] = -0.8 * s_div * (1.0 + 0.05 * k);
        v[(2 * static_cast<std::size_t>(K) + static_cast<std::size_t>(k)) * nm] = 0.5 * s_T * (1.0 + 0.07 * k);
    }
    v[3 * static_cast<std::size_t>(K) * nm] = 0.3 * s_pi;
    return v;
}

// Reference Crank-Nicolson Heun loop using direct apply_linear_gw every stage
void reference_integrate_semi_implicit(
    const Grid& grid,
    const LinearOperator& op,
    const double* x0_spec,
    const double* f_spec,
    double dt,
    int nsteps,
    std::vector<double>& x_out
) {
    const std::size_t N = static_cast<std::size_t>(grid.state_size);
    const double half_dt = 0.5 * dt;
    std::vector<double> x(N, 0.0);
    if (x0_spec) {
        std::copy(x0_spec, x0_spec + N, x.begin());
    }
    std::vector<double> Lx(N), L0x(N), rhs(N), x_pred(N), Lx_pred(N), L0x_pred(N);
    for (int step = 0; step < nsteps; ++step) {
        op.apply(x.data(), Lx.data());
        op.apply_linear_gw(x.data(), L0x.data());
        for (std::size_t i = 0; i < N; ++i) {
            const double fi = f_spec ? f_spec[i] : 0.0;
            const double lexp = Lx[i] - L0x[i];
            rhs[i] = x[i] + dt * (lexp + fi) + half_dt * L0x[i];
        }
        op.solve_imex_step(half_dt, rhs.data(), x_pred.data());

        op.apply(x_pred.data(), Lx_pred.data());
        op.apply_linear_gw(x_pred.data(), L0x_pred.data());
        for (std::size_t i = 0; i < N; ++i) {
            const double fi = f_spec ? f_spec[i] : 0.0;
            const double lexp0 = Lx[i] - L0x[i];
            const double lexp1 = Lx_pred[i] - L0x_pred[i];
            rhs[i] = x[i] + half_dt * (lexp0 + lexp1) + dt * fi + half_dt * L0x[i];
        }
        op.solve_imex_step(half_dt, rhs.data(), x.data());
    }
    x_out = std::move(x);
}

void verify_solve_imex_residual(
    const Grid& grid,
    const LinearOperator& op,
    double alpha,
    const std::vector<double>& rhs,
    const std::string& label
) {
    const std::size_t N = static_cast<std::size_t>(grid.state_size);
    std::vector<double> x(N, 0.0);
    std::vector<double> L0x(N, 0.0);
    op.solve_imex_step(alpha, rhs.data(), x.data());
    op.apply_linear_gw(x.data(), L0x.data());

    std::vector<double> res(N, 0.0);
    for (std::size_t i = 0; i < N; ++i) {
        res[i] = (x[i] - alpha * L0x[i]) - rhs[i];
    }
    const double rel = l2_norm(res) / std::max(l2_norm(rhs), 1e-30);
    if (rel >= 1e-13) {
        std::cerr << "[" << label << "] solve_imex_step residual too large: " << rel << "\n";
    }
    CHECK(rel < 1e-13);

    // Check in-place aliasing rhs == x_out
    std::vector<double> x_inplace = rhs;
    op.solve_imex_step(alpha, x_inplace.data(), x_inplace.data());
    const double alias_err = l2_rel_err(x_inplace, x);
    CHECK(alias_err < 1e-14);
}

void verify_case(
    int truncation,
    int nlev,
    bool is_3d,
    bool zero_rayleigh,
    bool also_test_null_x0,
    const std::string& label
) {
    Config cfg = Config::make_default(truncation, nlev);
    if (zero_rayleigh) {
        std::fill(cfg.rayleigh_vor.begin(), cfg.rayleigh_vor.end(), 0.0);
        std::fill(cfg.rayleigh_div.begin(), cfg.rayleigh_div.end(), 0.0);
        std::fill(cfg.newtonian_T.begin(), cfg.newtonian_T.end(), 0.0);
        cfg.pi_damping = 0.0;
    }

    Grid grid = Grid::create(
        cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev,
        cfg.sigma.data(), cfg.radius, cfg.omega, cfg.gravity,
        cfg.r_gas, cfg.cp, cfg.p_ref
    );
    SpectralTransform spec(grid);
    BasicState bs = is_3d ? make_3d_basic_state(grid) : make_rest_basic_state(grid);

    LinearOperator op(grid, spec, cfg);
    op.set_basic_state(bs);

    const double dt = 1800.0;
    const double half_dt = 0.5 * dt;
    const std::vector<double> rhs = make_synthetic_state(grid, 1.0, 0.013);
    const std::vector<double> x0 = make_synthetic_state(grid, 0.5, 0.017);
    const std::vector<double> f = make_synthetic_state(grid, 1e-4, 0.011);

    // 1. Direct residual check against apply_linear_gw
    verify_solve_imex_residual(grid, op, half_dt, rhs, label);

    auto run_traj_checks = [&](const double* x0_ptr, const std::string& tag) {
        // 2. Single-step trajectory comparison (< 1e-13)
        std::vector<double> x_opt_1(static_cast<std::size_t>(grid.state_size), 0.0);
        std::vector<double> x_ref_1;
        OpenLBMSolveInfo info1{};
        integrate_time(grid, op, x0_ptr, f.data(), dt, 1, OPENLBM_SCHEME_SEMI_IMPLICIT, x_opt_1.data(), &info1);
        reference_integrate_semi_implicit(grid, op, x0_ptr, f.data(), dt, 1, x_ref_1);
        const double err1 = l2_rel_err(x_opt_1, x_ref_1);
        if (err1 >= 1e-13) {
            std::cerr << "[" << tag << "] 1-step L2_rel=" << err1 << "\n";
        }
        CHECK(err1 < 1e-13);
        CHECK(info1.converged == 1);
        CHECK(info1.iterations == 1);
        CHECK(info1.matvecs == 3);

        // 3. 20-step trajectory comparison (< 1e-11)
        std::vector<double> x_opt_20(static_cast<std::size_t>(grid.state_size), 0.0);
        std::vector<double> x_ref_20;
        OpenLBMSolveInfo info20{};
        integrate_time(grid, op, x0_ptr, f.data(), dt, 20, OPENLBM_SCHEME_SEMI_IMPLICIT, x_opt_20.data(), &info20);
        reference_integrate_semi_implicit(grid, op, x0_ptr, f.data(), dt, 20, x_ref_20);
        const double err20 = l2_rel_err(x_opt_20, x_ref_20);
        if (err20 >= 1e-11) {
            std::cerr << "[" << tag << "] 20-step L2_rel=" << err20 << "\n";
        }
        CHECK(err20 < 1e-11);
        CHECK(info20.converged == 1);
        CHECK(info20.iterations == 20);
        CHECK(info20.matvecs == 41);
    };

    run_traj_checks(x0.data(), label);
    if (also_test_null_x0) {
        run_traj_checks(nullptr, label + "-null-x0");
    }
}

void verify_memory_and_dynamic_resizing() {
    Config cfg = Config::make_default(42, 20);
    Grid grid = Grid::create(
        cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev,
        cfg.sigma.data(), cfg.radius, cfg.omega, cfg.gravity,
        cfg.r_gas, cfg.cp, cfg.p_ref
    );
    SpectralTransform spec(grid);
    BasicState bs = make_rest_basic_state(grid);

#ifdef _OPENMP
    const int orig_threads = omp_get_max_threads();
    omp_set_num_threads(1);
#endif

    LinearOperator op(grid, spec, cfg);
    op.set_basic_state(bs);
    const std::size_t mem_before = op.memory_bytes();

    const std::vector<double> rhs = make_synthetic_state(grid, 1e-5, 0.019);
    verify_solve_imex_residual(grid, op, 900.0, rhs, "T42L20-alpha-900");
    const std::size_t mem_after = op.memory_bytes();

    // Compare against dense (T + 1) * (2K + 1)^2 LU + pivot table
    const std::size_t T_p1 = static_cast<std::size_t>(grid.T + 1);
    const std::size_t dim = static_cast<std::size_t>(2 * grid.nlev + 1);
    const std::size_t dense_bytes = T_p1 * dim * dim * sizeof(double) + T_p1 * dim * sizeof(int);
    const std::size_t imex_lu_bytes = mem_after - mem_before;
    CHECK(dense_bytes > imex_lu_bytes);
    const std::size_t savings_bytes = dense_bytes - imex_lu_bytes;
    if (savings_bytes < 400 * 1024) {
        std::cerr << "IMEX LU savings too small: " << (savings_bytes / 1024.0) << " KiB\n";
    }
    CHECK(savings_bytes >= 400 * 1024);

    // Verify dt / alpha cache invalidation
    verify_solve_imex_residual(grid, op, 450.0, rhs, "T42L20-alpha-450");

#ifdef _OPENMP
    // Verify safe thread-count growth after initial solve
    omp_set_num_threads(4);
    verify_solve_imex_residual(grid, op, 450.0, rhs, "T42L20-threads-4");
    omp_set_num_threads(orig_threads);
#endif
}

}  // namespace

int main() {
    // T21L20 suite
    verify_case(21, 20, false, false, true, "T21L20-rest");
    verify_case(21, 20, true, false, false, "T21L20-3d");
    verify_case(21, 20, true, true, false, "T21L20-3d-zero-rayleigh");

    // T42L20 suite
    verify_case(42, 20, false, false, false, "T42L20-rest");
    verify_case(42, 20, true, false, true, "T42L20-3d");
    verify_case(42, 20, false, true, false, "T42L20-rest-zero-rayleigh");

    // Memory footprint, alpha invalidation, and OpenMP thread resizing
    verify_memory_and_dynamic_resizing();

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All IMEX Schur-complement and algebraic L0 recovery tests passed.\n";
    return 0;
}
