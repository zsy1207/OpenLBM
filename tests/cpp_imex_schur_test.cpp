#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "openlbm/c_api.hpp"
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
    for (double x : v)
        s += x * x;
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
            const std::size_t id =
                (static_cast<std::size_t>(K) + static_cast<std::size_t>(k)) * nm + m;
            const std::size_t it =
                (2 * static_cast<std::size_t>(K) + static_cast<std::size_t>(k)) * nm + m;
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
        v[(static_cast<std::size_t>(K) + static_cast<std::size_t>(k)) * nm] =
            -0.8 * s_div * (1.0 + 0.05 * k);
        v[(2 * static_cast<std::size_t>(K) + static_cast<std::size_t>(k)) * nm] =
            0.5 * s_T * (1.0 + 0.07 * k);
    }
    v[3 * static_cast<std::size_t>(K) * nm] = 0.3 * s_pi;
    return v;
}

// Reference Crank-Nicolson Heun loop using direct apply_linear_gw every stage
void reference_integrate_semi_implicit(const Grid& grid, const LinearOperator& op,
                                       const double* x0_spec, const double* f_spec, double dt,
                                       int nsteps, std::vector<double>& x_out) {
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

void verify_solve_imex_residual(const Grid& grid, const LinearOperator& op, double alpha,
                                const std::vector<double>& rhs, const std::string& label) {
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

void verify_case(int truncation, int nlev, bool is_3d, bool zero_rayleigh, bool also_test_null_x0,
                 const std::string& label,
                 VerticalScheme scheme = VerticalScheme::SimmonsBurridge) {
    Config cfg = Config::make_default(truncation, nlev);
    if (zero_rayleigh) {
        std::fill(cfg.rayleigh_vor.begin(), cfg.rayleigh_vor.end(), 0.0);
        std::fill(cfg.rayleigh_div.begin(), cfg.rayleigh_div.end(), 0.0);
        std::fill(cfg.newtonian_T.begin(), cfg.newtonian_T.end(), 0.0);
        cfg.pi_damping = 0.0;
    }

    Grid grid =
        Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(), cfg.radius,
                     cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref, nullptr, scheme);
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
        integrate_time(grid, op, x0_ptr, f.data(), dt, 1, OPENLBM_SCHEME_SEMI_IMPLICIT,
                       x_opt_1.data(), &info1);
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
        integrate_time(grid, op, x0_ptr, f.data(), dt, 20, OPENLBM_SCHEME_SEMI_IMPLICIT,
                       x_opt_20.data(), &info20);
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
    Grid grid = Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(),
                             cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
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

std::vector<double> solve_dense_pivoted(int dim, std::vector<double> A, std::vector<double> b) {
    const std::size_t d = static_cast<std::size_t>(dim);
    for (int k = 0; k < dim; ++k) {
        int piv = k;
        double max_val = std::abs(A[static_cast<std::size_t>(k) * d + static_cast<std::size_t>(k)]);
        for (int i = k + 1; i < dim; ++i) {
            const double v =
                std::abs(A[static_cast<std::size_t>(i) * d + static_cast<std::size_t>(k)]);
            if (v > max_val) {
                max_val = v;
                piv = i;
            }
        }
        CHECK(max_val > 1e-14);
        if (piv != k) {
            for (int j = k; j < dim; ++j) {
                std::swap(A[static_cast<std::size_t>(k) * d + static_cast<std::size_t>(j)],
                          A[static_cast<std::size_t>(piv) * d + static_cast<std::size_t>(j)]);
            }
            std::swap(b[static_cast<std::size_t>(k)], b[static_cast<std::size_t>(piv)]);
        }
        const double diag = A[static_cast<std::size_t>(k) * d + static_cast<std::size_t>(k)];
        for (int i = k + 1; i < dim; ++i) {
            const double mult =
                A[static_cast<std::size_t>(i) * d + static_cast<std::size_t>(k)] / diag;
            for (int j = k + 1; j < dim; ++j) {
                A[static_cast<std::size_t>(i) * d + static_cast<std::size_t>(j)] -=
                    mult * A[static_cast<std::size_t>(k) * d + static_cast<std::size_t>(j)];
            }
            b[static_cast<std::size_t>(i)] -= mult * b[static_cast<std::size_t>(k)];
        }
    }
    std::vector<double> x(d, 0.0);
    for (int i = dim - 1; i >= 0; --i) {
        double sum = b[static_cast<std::size_t>(i)];
        for (int j = i + 1; j < dim; ++j) {
            sum -= A[static_cast<std::size_t>(i) * d + static_cast<std::size_t>(j)] *
                   x[static_cast<std::size_t>(j)];
        }
        x[static_cast<std::size_t>(i)] =
            sum / A[static_cast<std::size_t>(i) * d + static_cast<std::size_t>(i)];
    }
    return x;
}

void verify_negative_alpha_poles(VerticalScheme scheme = VerticalScheme::SimmonsBurridge) {
    const int T = 7;
    const int nlev = 5;
    Config cfg = Config::make_default(T, nlev);
    // Distinct positive damping rates so the full coupled (D, T, pi) block and
    // vorticity remain nonsingular at the tested eliminated-pivot poles.
    cfg.pi_damping = 1.0 / (1.5 * 86400.0);
    for (int k = 0; k < nlev; ++k) {
        cfg.rayleigh_vor[k] = 1.0 / ((4.0 + 0.7 * k) * 86400.0);
        cfg.rayleigh_div[k] = 1.0 / ((5.0 + 0.9 * k) * 86400.0);
        cfg.newtonian_T[k] = 1.0 / ((2.5 + 0.6 * k) * 86400.0);
    }

    Grid grid =
        Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(), cfg.radius,
                     cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref, nullptr, scheme);
    SpectralTransform spec(grid);
    BasicState bs = make_rest_basic_state(grid);

    LinearOperator op(grid, spec, cfg);
    op.set_basic_state(bs);

    const std::size_t N = static_cast<std::size_t>(grid.state_size);
    const std::size_t K = static_cast<std::size_t>(grid.nlev);
    const std::size_t nmodes = static_cast<std::size_t>(grid.nmodes);
    const int dim = 2 * grid.nlev + 1;
    const std::size_t dim_sz = static_cast<std::size_t>(dim);

    // Exercise alpha == -1.0 first on a fresh operator (initial cached_alpha_ sentinel)
    const std::vector<double> rhs = make_synthetic_state(grid, 1.0, 0.021);
    verify_solve_imex_residual(grid, op, -1.0, rhs, "T7L5-alpha-neg1-first");

    // Verify apply_linear_gw in-place aliasing safety
    std::vector<double> gw_oop(N, 0.0);
    std::vector<double> gw_ip = rhs;
    op.apply_linear_gw(rhs.data(), gw_oop.data());
    op.apply_linear_gw(gw_ip.data(), gw_ip.data());
    CHECK(l2_rel_err(gw_ip, gw_oop) < 1e-14);

    // Separately assemble the dense (2K+1) x (2K+1) gravity-wave block M_n for each n = 1..T
    // by probing apply_linear_gw on unit basis vectors at mode (m=0, n).
    std::vector<std::vector<double>> M_dense(static_cast<std::size_t>(T + 1));
    std::vector<double> e_vec(N, 0.0);
    std::vector<double> col_vec(N, 0.0);
    for (int n = 1; n <= T; ++n) {
        M_dense[static_cast<std::size_t>(n)].assign(dim_sz * dim_sz, 0.0);
        const std::size_t idx = static_cast<std::size_t>(grid.real_idx(0, n));
        for (int j = 0; j < dim; ++j) {
            std::fill(e_vec.begin(), e_vec.end(), 0.0);
            if (j < grid.nlev) {
                e_vec[(K + static_cast<std::size_t>(j)) * nmodes + idx] = 1.0;
            } else if (j < 2 * grid.nlev) {
                e_vec[(2 * K + static_cast<std::size_t>(j - grid.nlev)) * nmodes + idx] = 1.0;
            } else {
                e_vec[3 * K * nmodes + idx] = 1.0;
            }
            op.apply_linear_gw(e_vec.data(), col_vec.data());
            for (int i = 0; i < grid.nlev; ++i) {
                M_dense[static_cast<std::size_t>(n)]
                       [static_cast<std::size_t>(i) * dim_sz + static_cast<std::size_t>(j)] =
                           col_vec[(K + static_cast<std::size_t>(i)) * nmodes + idx];
                M_dense[static_cast<std::size_t>(n)]
                       [(K + static_cast<std::size_t>(i)) * dim_sz + static_cast<std::size_t>(j)] =
                           col_vec[(2 * K + static_cast<std::size_t>(i)) * nmodes + idx];
            }
            M_dense[static_cast<std::size_t>(n)][(2 * K) * dim_sz + static_cast<std::size_t>(j)] =
                col_vec[3 * K * nmodes + idx];
        }
    }

    const double alpha_T_pole = -1.0 / (cfg.newtonian_T[1] + op.hdiff_rate()[2]);
    const double alpha_pi_pole = -1.0 / cfg.pi_damping;
    const double pole_alphas[] = {
        alpha_T_pole,
        alpha_T_pole * (1.0 + 1e-12),
        alpha_T_pole * (1.0 - 1e-8),
        alpha_T_pole * (1.0 + 1e-2),
        alpha_pi_pole,
        alpha_pi_pole * (1.0 + 1e-12),
        alpha_pi_pole * (1.0 - 1e-8),
    };

    std::vector<double> sol(N, 0.0);
    std::vector<double> L0_sol(N, 0.0);

    for (double alpha : pole_alphas) {
        op.solve_imex_step(alpha, rhs.data(), sol.data());
        op.apply_linear_gw(sol.data(), L0_sol.data());

        double max_rel_diff = 0.0;
        double max_rel_res = 0.0;
        for (int n = 1; n <= T; ++n) {
            std::vector<double> A_n(dim_sz * dim_sz, 0.0);
            for (std::size_t i = 0; i < dim_sz; ++i) {
                for (std::size_t j = 0; j < dim_sz; ++j) {
                    A_n[i * dim_sz + j] =
                        (i == j ? 1.0 : 0.0) -
                        alpha * M_dense[static_cast<std::size_t>(n)][i * dim_sz + j];
                }
            }

            for (int m = 0; m <= n; ++m) {
                const int ncomp = (m == 0) ? 1 : 2;
                const int ridx0 = grid.real_idx(m, n);
                for (int c = 0; c < ncomp; ++c) {
                    const std::size_t idx = static_cast<std::size_t>(ridx0 + c);
                    std::vector<double> r_blk(dim_sz, 0.0);
                    std::vector<double> s_blk(dim_sz, 0.0);
                    std::vector<double> res_blk(dim_sz, 0.0);
                    for (std::size_t k = 0; k < K; ++k) {
                        r_blk[k] = rhs[(K + k) * nmodes + idx];
                        r_blk[K + k] = rhs[(2 * K + k) * nmodes + idx];
                        s_blk[k] = sol[(K + k) * nmodes + idx];
                        s_blk[K + k] = sol[(2 * K + k) * nmodes + idx];
                        res_blk[k] =
                            (sol[(K + k) * nmodes + idx] - alpha * L0_sol[(K + k) * nmodes + idx]) -
                            r_blk[k];
                        res_blk[K + k] = (sol[(2 * K + k) * nmodes + idx] -
                                          alpha * L0_sol[(2 * K + k) * nmodes + idx]) -
                                         r_blk[K + k];
                    }
                    r_blk[2 * K] = rhs[3 * K * nmodes + idx];
                    s_blk[2 * K] = sol[3 * K * nmodes + idx];
                    res_blk[2 * K] =
                        (sol[3 * K * nmodes + idx] - alpha * L0_sol[3 * K * nmodes + idx]) -
                        r_blk[2 * K];

                    const std::vector<double> x_ref = solve_dense_pivoted(dim, A_n, r_blk);
                    double diff2 = 0.0, ref2 = 0.0, res2 = 0.0, rhs2 = 0.0;
                    for (std::size_t i = 0; i < dim_sz; ++i) {
                        CHECK(std::isfinite(s_blk[i]));
                        const double d = s_blk[i] - x_ref[i];
                        diff2 += d * d;
                        ref2 += x_ref[i] * x_ref[i];
                        res2 += res_blk[i] * res_blk[i];
                        rhs2 += r_blk[i] * r_blk[i];
                    }
                    if (ref2 > 0.0) {
                        max_rel_diff = std::max(max_rel_diff, std::sqrt(diff2 / ref2));
                    }
                    if (rhs2 > 0.0) {
                        max_rel_res = std::max(max_rel_res, std::sqrt(res2 / rhs2));
                    }
                }
            }
        }
        if (max_rel_diff >= 1e-11 || max_rel_res >= 1e-11) {
            std::cerr << "IMEX pole fallback mismatch for alpha=" << alpha
                      << " max_rel_diff=" << max_rel_diff << " max_rel_res=" << max_rel_res << "\n";
        }
        CHECK(max_rel_diff < 1e-11);
        CHECK(max_rel_res < 1e-11);
    }

    // Verify in-place aliasing safety on exact-pole fallback paths
    for (double alpha : {alpha_T_pole, alpha_pi_pole}) {
        std::vector<double> sol_oop(N, 0.0);
        std::vector<double> sol_ip = rhs;
        op.solve_imex_step(alpha, rhs.data(), sol_oop.data());
        op.solve_imex_step(alpha, sol_ip.data(), sol_ip.data());
        CHECK(l2_rel_err(sol_ip, sol_oop) < 1e-14);
    }

    // Exercise multi-tile batching (2*n + 1 = 71 > 64) on the pivoted fallback path
    {
        const int T_mt = 35;
        Config cfg_mt = Config::make_default(T_mt, nlev);
        cfg_mt.pi_damping = 1.0 / (1.5 * 86400.0);
        for (int k = 0; k < nlev; ++k) {
            cfg_mt.rayleigh_vor[k] = 1.0 / ((4.0 + 0.7 * k) * 86400.0);
            cfg_mt.rayleigh_div[k] = 1.0 / ((5.0 + 0.9 * k) * 86400.0);
            cfg_mt.newtonian_T[k] = 1.0 / ((2.5 + 0.6 * k) * 86400.0);
        }
        Grid grid_mt =
            Grid::create(cfg_mt.truncation, cfg_mt.nlat, cfg_mt.nlon, cfg_mt.nlev,
                         cfg_mt.sigma.data(), cfg_mt.radius, cfg_mt.omega, cfg_mt.gravity,
                         cfg_mt.r_gas, cfg_mt.cp, cfg_mt.p_ref, nullptr, scheme);
        SpectralTransform spec_mt(grid_mt);
        BasicState bs_mt = make_rest_basic_state(grid_mt);
        LinearOperator op_mt(grid_mt, spec_mt, cfg_mt);
        op_mt.set_basic_state(bs_mt);

        const std::size_t N_mt = static_cast<std::size_t>(grid_mt.state_size);
        const std::size_t nm_mt = static_cast<std::size_t>(grid_mt.nmodes);
        const std::vector<double> rhs_mt = make_synthetic_state(grid_mt, 1.0, 0.013);
        const double alpha_mt_pole = -1.0 / (cfg_mt.newtonian_T[1] + op_mt.hdiff_rate()[T_mt]);

        std::vector<double> sol_mt(N_mt, 0.0);
        std::vector<double> L0_mt(N_mt, 0.0);
        op_mt.solve_imex_step(alpha_mt_pole, rhs_mt.data(), sol_mt.data());
        op_mt.apply_linear_gw(sol_mt.data(), L0_mt.data());

        double res2 = 0.0, rhs2 = 0.0;
        for (int m = 0; m <= T_mt; ++m) {
            const int ncomp = (m == 0) ? 1 : 2;
            const int ridx0 = grid_mt.real_idx(m, T_mt);
            for (int c = 0; c < ncomp; ++c) {
                const std::size_t idx = static_cast<std::size_t>(ridx0 + c);
                for (std::size_t k = 0; k < K; ++k) {
                    const std::size_t d_off = (K + k) * nm_mt + idx;
                    const std::size_t t_off = (2 * K + k) * nm_mt + idx;
                    const double rd =
                        (sol_mt[d_off] - alpha_mt_pole * L0_mt[d_off]) - rhs_mt[d_off];
                    const double rt =
                        (sol_mt[t_off] - alpha_mt_pole * L0_mt[t_off]) - rhs_mt[t_off];
                    res2 += rd * rd + rt * rt;
                    rhs2 += rhs_mt[d_off] * rhs_mt[d_off] + rhs_mt[t_off] * rhs_mt[t_off];
                }
                const std::size_t p_off = 3 * K * nm_mt + idx;
                const double rp = (sol_mt[p_off] - alpha_mt_pole * L0_mt[p_off]) - rhs_mt[p_off];
                res2 += rp * rp;
                rhs2 += rhs_mt[p_off] * rhs_mt[p_off];
            }
        }
        CHECK(std::sqrt(res2 / rhs2) < 1e-11);
    }
}

double slice_l2_rel_err(const std::vector<double>& a, const std::vector<double>& b, std::size_t off,
                        std::size_t len) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = off; i < off + len; ++i) {
        const double d = a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
}

void verify_small_dt_large_background_trajectory() {
    Config cfg = Config::make_default(21, 10);
    Grid grid = Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(),
                             cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
    SpectralTransform spec(grid);

    // Large 3D background state (strong 100 m/s jet, 1.5x T0, 40 K T_anom)
    BasicState bs;
    bs.allocate(grid);
    bs.is_rest = false;
    bs.T0 = default_temperature_profile(grid.sigma);
    for (double& t : bs.T0)
        t *= 1.5;
    bs.ps0 = grid.p_ref;
    const std::size_t n2d =
        static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
    for (int k = 0; k < grid.nlev; ++k) {
        const double vert = std::sin(3.14159265358979323846 * grid.sigma[k]);
        for (int j = 0; j < grid.nlat; ++j) {
            const double lat = grid.lat_rad[j];
            const double c = std::cos(lat);
            const double s2 = std::sin(2.0 * lat);
            for (int i = 0; i < grid.nlon; ++i) {
                const double lon = grid.lon_rad[i];
                const std::size_t idx =
                    static_cast<std::size_t>(k) * n2d + static_cast<std::size_t>(j) * grid.nlon + i;
                bs.u[idx] = 100.0 * vert * s2 * s2 * (1.0 + 0.25 * std::cos(2.0 * lon));
                bs.v[idx] = 20.0 * vert * c * std::sin(2.0 * lon);
                bs.T[idx] = bs.T0[k] + 40.0 * (c * c - 0.5) + 15.0 * c * std::cos(lon);
                bs.T_anom[idx] = bs.T[idx] - bs.T0[k];
                bs.vor[idx] = 1e-4 * vert * std::sin(lat) * (1.0 + 0.2 * std::cos(lon));
                bs.abs_vor[idx] = grid.coriolis[j] + bs.vor[idx];
                bs.div[idx] = 1e-5 * vert * c * std::sin(2.0 * lon);
            }
        }
    }
    for (int j = 0; j < grid.nlat; ++j) {
        for (int i = 0; i < grid.nlon; ++i) {
            const std::size_t idx = static_cast<std::size_t>(j) * grid.nlon + i;
            bs.ps[idx] = bs.ps0 * (1.0 + 0.05 * std::cos(2.0 * grid.lat_rad[j]));
            bs.pi[idx] = std::log(bs.ps[idx] / grid.p_ref);
        }
    }

    LinearOperator op(grid, spec, cfg);
    op.set_basic_state(bs);

    const std::size_t N = static_cast<std::size_t>(grid.state_size);
    const std::size_t K = static_cast<std::size_t>(grid.nlev);
    const std::size_t nm = static_cast<std::size_t>(grid.nmodes);

    // Large initial perturbation state + forcing
    const std::vector<double> x0 = make_synthetic_state(grid, 50.0, 0.017);
    const std::vector<double> f = make_synthetic_state(grid, 1e-2, 0.011);

    // Verify very small positive dt values against direct apply_linear_gw reference
    // (including tiny dt where 1/(0.5*dt) would overflow if algebraic recovery divided by half_dt).
    for (double dt : {1.0, 1e-2, 1e-4, 1e-6, 1e-8, 1e-12}) {
        std::vector<double> x_opt(N, 0.0);
        std::vector<double> x_ref;
        OpenLBMSolveInfo info{};
        integrate_time(grid, op, x0.data(), f.data(), dt, 20, OPENLBM_SCHEME_SEMI_IMPLICIT,
                       x_opt.data(), &info);
        reference_integrate_semi_implicit(grid, op, x0.data(), f.data(), dt, 20, x_ref);

        for (double v : x_opt) {
            CHECK(std::isfinite(v));
        }
        const double err_all = l2_rel_err(x_opt, x_ref);
        const double err_vor = slice_l2_rel_err(x_opt, x_ref, 0, K * nm);
        const double err_div = slice_l2_rel_err(x_opt, x_ref, K * nm, K * nm);
        const double err_T = slice_l2_rel_err(x_opt, x_ref, 2 * K * nm, K * nm);
        const double err_pi = slice_l2_rel_err(x_opt, x_ref, 3 * K * nm, nm);
        if (err_all >= 1e-13 || err_vor >= 1e-13 || err_div >= 1e-13 || err_T >= 1e-13 ||
            err_pi >= 1e-13) {
            std::cerr << "[small-dt=" << dt << "] rel err too large: all=" << err_all
                      << " vor=" << err_vor << " div=" << err_div << " T=" << err_T
                      << " pi=" << err_pi << "\n";
        }
        CHECK(err_all < 1e-13);
        CHECK(err_vor < 1e-13);
        CHECK(err_div < 1e-13);
        CHECK(err_T < 1e-13);
        CHECK(err_pi < 1e-13);
        CHECK(info.converged == 1);
        CHECK(info.iterations == 20);
        CHECK(info.matvecs == 41);
    }
}

class TwoThreadBarrier {
public:
    explicit TwoThreadBarrier(int count) : threshold_(count), count_(count), generation_(0) {}

    bool arrive_and_wait(std::chrono::seconds timeout = std::chrono::seconds(5)) {
        std::unique_lock<std::mutex> lock(mu_);
        const int gen = generation_;
        if (--count_ == 0) {
            ++generation_;
            count_ = threshold_;
            cv_.notify_all();
            return true;
        }
        return cv_.wait_for(lock, timeout, [this, gen]() { return gen != generation_; });
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    int threshold_;
    int count_;
    int generation_;
};

void verify_concurrent_host_calls() {
    // T42L20 exercises multi-tile batching (2*n + 1 = 85 > kImexBatchTile = 64)
    Config cfg = Config::make_default(42, 20);
    Grid grid = Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(),
                             cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
    SpectralTransform spec(grid);
    BasicState bs = make_rest_basic_state(grid);

    LinearOperator op(grid, spec, cfg);
    op.set_basic_state(bs);

    const std::size_t N = static_cast<std::size_t>(grid.state_size);
    const std::vector<double> rhs_a = make_synthetic_state(grid, 1.0, 0.013);
    const std::vector<double> rhs_b = make_synthetic_state(grid, 2.3, 0.029);

    const double dt_same = 1800.0;
    const double alpha_same = 0.5 * dt_same;
    const double alpha_other = 0.5 * 900.0;

    // Single-threaded exact reference outputs (also prewarms alpha_same on `op`)
    std::vector<double> gw_ref_a(N, 0.0), gw_ref_b(N, 0.0);
    std::vector<double> sol_ref_a(N, 0.0), sol_ref_b(N, 0.0), sol_ref_b_other(N, 0.0);
    op.apply_linear_gw(rhs_a.data(), gw_ref_a.data());
    op.apply_linear_gw(rhs_b.data(), gw_ref_b.data());
    op.solve_imex_step(alpha_other, rhs_b.data(), sol_ref_b_other.data());
    op.solve_imex_step(alpha_same, rhs_a.data(), sol_ref_a.data());
    op.solve_imex_step(alpha_same, rhs_b.data(), sol_ref_b.data());

    // Phase 1: Two concurrent host threads solving the SAME prewarmed dt/alpha
    // (and concurrently calling apply_linear_gw) on the same LinearOperator.
    {
        constexpr int kIters = 16;
        TwoThreadBarrier barrier(2);
        std::atomic<int> thread_failures{0};

        auto worker = [&](const std::vector<double>& rhs, const std::vector<double>& gw_ref,
                          const std::vector<double>& sol_ref) {
#ifdef _OPENMP
            omp_set_num_threads(2);
#endif
            std::vector<double> gw_out(N, 0.0);
            std::vector<double> sol_out(N, 0.0);
            for (int iter = 0; iter < kIters; ++iter) {
                if (!barrier.arrive_and_wait()) {
                    thread_failures.fetch_add(1);
                    return;
                }
                op.apply_linear_gw(rhs.data(), gw_out.data());
                if (l2_rel_err(gw_out, gw_ref) >= 1e-14) {
                    thread_failures.fetch_add(1);
                }

                if (!barrier.arrive_and_wait()) {
                    thread_failures.fetch_add(1);
                    return;
                }
                op.solve_imex_step(alpha_same, rhs.data(), sol_out.data());
                if (l2_rel_err(sol_out, sol_ref) >= 1e-14) {
                    thread_failures.fetch_add(1);
                }
            }
        };

        std::thread t1(worker, std::cref(rhs_a), std::cref(gw_ref_a), std::cref(sol_ref_a));
        std::thread t2(worker, std::cref(rhs_b), std::cref(gw_ref_b), std::cref(sol_ref_b));
        t1.join();
        t2.join();
        CHECK(thread_failures.load() == 0);
    }

    // Phase 2: Cold-start same-dt race on a fresh LinearOperator (simultaneous first
    // alpha-cache build + workspace allocation/growth).
    {
        LinearOperator op_cold(grid, spec, cfg);
        op_cold.set_basic_state(bs);

        TwoThreadBarrier barrier(2);
        std::atomic<int> thread_failures{0};

        auto cold_worker = [&](const std::vector<double>& rhs, const std::vector<double>& sol_ref,
                               int nthreads) {
#ifdef _OPENMP
            omp_set_num_threads(nthreads);
#else
            (void)nthreads;
#endif
            std::vector<double> sol_out(N, 0.0);
            if (!barrier.arrive_and_wait()) {
                thread_failures.fetch_add(1);
                return;
            }
            op_cold.solve_imex_step(alpha_same, rhs.data(), sol_out.data());
            if (l2_rel_err(sol_out, sol_ref) >= 1e-14) {
                thread_failures.fetch_add(1);
            }
        };

        std::thread t1(cold_worker, std::cref(rhs_a), std::cref(sol_ref_a), 1);
        std::thread t2(cold_worker, std::cref(rhs_b), std::cref(sol_ref_b), 4);
        t1.join();
        t2.join();
        CHECK(thread_failures.load() == 0);
    }

    // Phase 3: Two concurrent host threads solving DIFFERENT dt/alpha values
    // simultaneously on the same LinearOperator (verifies immutable alpha-cache snapshot).
    {
        constexpr int kIters = 10;
        TwoThreadBarrier barrier(2);
        std::atomic<int> thread_failures{0};

        auto diff_worker = [&](double alpha, const std::vector<double>& rhs,
                               const std::vector<double>& sol_ref) {
#ifdef _OPENMP
            omp_set_num_threads(2);
#endif
            std::vector<double> sol_out(N, 0.0);
            for (int iter = 0; iter < kIters; ++iter) {
                if (!barrier.arrive_and_wait()) {
                    thread_failures.fetch_add(1);
                    return;
                }
                op.solve_imex_step(alpha, rhs.data(), sol_out.data());
                if (l2_rel_err(sol_out, sol_ref) >= 1e-14) {
                    thread_failures.fetch_add(1);
                }
            }
        };

        std::thread t1(diff_worker, alpha_same, std::cref(rhs_a), std::cref(sol_ref_a));
        std::thread t2(diff_worker, alpha_other, std::cref(rhs_b), std::cref(sol_ref_b_other));
        t1.join();
        t2.join();
        CHECK(thread_failures.load() == 0);
    }
}

void verify_lazy_resting_preconditioner_concurrent() {
    constexpr int T = 15;
    constexpr int L = 5;
    constexpr int kWorkers = 4;

    // 1. C API: newly created resting handle -> set_precond_max_bytes -> apply_operator ->
    //    concurrent steady solves from kWorkers threads.
    OpenLBMConfigV2 cfg_v2{};
    CHECK(openlbm_default_config_v2(&cfg_v2, sizeof(cfg_v2), T, L) == 0);
    cfg_v2.pi_damping = 1e-6;
    cfg_v2.num_threads = 1;
    OpenLBMHandle* h = openlbm_create_v2(&cfg_v2);
    CHECK(h != nullptr);
    if (!h) return;

    const std::size_t mem_initial = openlbm_memory_bytes(h);
    CHECK(mem_initial > 0);
    CHECK(openlbm_set_precond_max_bytes(h, std::size_t{64} << 20) == 0);
    CHECK(openlbm_get_precond_max_bytes(h) == (std::size_t{64} << 20));
    CHECK(openlbm_memory_bytes(h) == mem_initial);

    const std::size_t N = static_cast<std::size_t>(openlbm_get_state_size(h));
    std::vector<double> probe(N, 0.0), probe_out(N, 0.0);
    for (std::size_t i = 0; i < N; ++i) {
        probe[i] = std::sin(0.03 * static_cast<double>(i + 1)) * 1e-6;
    }
    CHECK(openlbm_apply_operator(h, probe.data(), probe_out.data()) == 0);
    // Resting apply_operator must not trigger lazy BTD preconditioner build
    CHECK(openlbm_memory_bytes(h) == mem_initial);

    // Prepare distinct forcings per worker and compute single-threaded references on a separate
    // handle
    std::vector<std::vector<double>> forcings(kWorkers, std::vector<double>(N, 0.0));
    std::vector<std::vector<double>> refs(kWorkers, std::vector<double>(N, 0.0));
    OpenLBMHandle* h_ref = openlbm_create_v2(&cfg_v2);
    CHECK(h_ref != nullptr);
    if (h_ref) {
        for (int w = 0; w < kWorkers; ++w) {
            for (std::size_t i = 0; i < N; ++i) {
                forcings[w][i] =
                    std::sin(0.017 * static_cast<double>(w + 1) * static_cast<double>(i + 1)) *
                    1e-7;
            }
            OpenLBMSolveInfoEx info{};
            info.struct_size = sizeof(OpenLBMSolveInfoEx);
            CHECK(openlbm_solve_steady_spec_with_norm(h_ref, forcings[w].data(), refs[w].data(),
                                                      1e-12, 50, 20, OPENLBM_SOLVER_GMRES,
                                                      OPENLBM_NORM_ENERGY_SCALED, &info) == 0);
            CHECK(info.converged == 1);
            CHECK(info.rel_residual < 1e-12);
        }
        openlbm_destroy(h_ref);
    }

    TwoThreadBarrier barrier(kWorkers);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(kWorkers);
    for (int w = 0; w < kWorkers; ++w) {
        workers.emplace_back([&, w]() {
            std::vector<double> x_sol(N, 0.0);
            OpenLBMSolveInfoEx info{};
            info.struct_size = sizeof(OpenLBMSolveInfoEx);
            if (!barrier.arrive_and_wait()) {
                failures.fetch_add(1);
                return;
            }
            const int rc = openlbm_solve_steady_spec_with_norm(h, forcings[w].data(), x_sol.data(),
                                                               1e-12, 50, 20, OPENLBM_SOLVER_GMRES,
                                                               OPENLBM_NORM_ENERGY_SCALED, &info);
            if (rc != 0 || info.converged != 1 || !(info.rel_residual < 1e-12) ||
                l2_rel_err(x_sol, refs[w]) >= 1e-13) {
                failures.fetch_add(1);
            }
            if (openlbm_memory_bytes(h) <= mem_initial) {
                failures.fetch_add(1);
            }
        });
    }
    for (auto& t : workers) {
        t.join();
    }
    CHECK(failures.load() == 0);
    CHECK(openlbm_memory_bytes(h) > mem_initial);
    openlbm_destroy(h);

    // 2. C++ API: unified m=0..T OpenMP apply_preconditioner matches 1-thread vs 4-thread on 3D
    //    basic state (including budget-fallback pure-BTD path).
    for (std::size_t budget : {std::size_t{0}, std::size_t{1}}) {
        Config cfg = Config::make_default(T, L);
        cfg.pi_damping = 1e-6;
        cfg.precond_max_bytes = budget;
        Grid grid = Grid::create(T, 0, 0, L, nullptr, cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas,
                                 cfg.cp, cfg.p_ref, nullptr, cfg.vertical_scheme);
        SpectralTransform spec(grid);
        BasicState bs = make_3d_basic_state(grid);
        LinearOperator op(grid, spec, cfg);
        op.set_basic_state(bs);

        const std::vector<double> r = make_synthetic_state(grid, 1.0, 1.3);
        std::vector<double> z1(static_cast<std::size_t>(grid.state_size), 0.0);
        std::vector<double> z4(static_cast<std::size_t>(grid.state_size), 0.0);
#ifdef _OPENMP
        omp_set_num_threads(1);
#endif
        op.apply_preconditioner(r.data(), z1.data());
#ifdef _OPENMP
        omp_set_num_threads(4);
#endif
        op.apply_preconditioner(r.data(), z4.data());
        CHECK(l2_rel_err(z4, z1) == 0.0);
    }
}

} // namespace

int main() {
    // T21L20 suite
    verify_case(21, 20, false, false, true, "T21L20-rest");
    verify_case(21, 20, true, false, false, "T21L20-3d");
    verify_case(21, 20, true, true, false, "T21L20-3d-zero-rayleigh");

    // T42L20 suite
    verify_case(42, 20, false, false, false, "T42L20-rest");
    verify_case(42, 20, true, false, true, "T42L20-3d");
    verify_case(42, 20, false, true, false, "T42L20-rest-zero-rayleigh");

    // AS vertical compatibility mode must use the same explicit and implicit
    // pressure/thermal coefficients, including on an arbitrary full grid.
    verify_case(7, 5, false, false, true, "AS-T7L5-rest", VerticalScheme::ArakawaSuarez);
    verify_case(7, 5, true, false, true, "AS-T7L5-3d", VerticalScheme::ArakawaSuarez);

    // Memory footprint, alpha invalidation, and OpenMP thread resizing
    verify_memory_and_dynamic_resizing();

    // Near/exact damping-pole pivoted full-block fallback against dense reference
    verify_negative_alpha_poles();
    verify_negative_alpha_poles(VerticalScheme::ArakawaSuarez);

    // Very small positive dt + large 3D background-state trajectory regression
    verify_small_dt_large_background_trajectory();

    // Concurrent two-host same-dt, cold-start, and different-dt regression
    verify_concurrent_host_calls();

    // Lazy resting BTD preconditioner concurrent cold-start + unified m=0..T OpenMP apply
    verify_lazy_resting_preconditioner_concurrent();

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All IMEX Schur-complement and algebraic L0 recovery tests passed.\n";
    return 0;
}
