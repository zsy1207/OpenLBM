#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))
#include <immintrin.h>
#define OPENLBM_TEST_HAS_X86_MXCSR 1
#else
#define OPENLBM_TEST_HAS_X86_MXCSR 0
#endif

#include "openlbm/c_api.hpp"
#include "openlbm/operator.hpp"

using namespace openlbm;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #cond << "\n";           \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

class ThreadBarrier {
public:
    explicit ThreadBarrier(int n) : target_(n) {}

    bool arrive_and_wait() {
        std::unique_lock<std::mutex> lock(mu_);
        if (++arrived_ == target_) {
            cv_.notify_all();
            return true;
        }
        return cv_.wait_for(lock, std::chrono::seconds(10),
                            [this]() { return arrived_ >= target_; });
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    int target_;
    int arrived_ = 0;
};

double l2_rel_err(const std::vector<double>& a, const std::vector<double>& b) {
    double diff2 = 0.0;
    double ref2 = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        diff2 += d * d;
        ref2 += b[i] * b[i];
    }
    if (ref2 == 0.0) {
        return std::sqrt(diff2);
    }
    return std::sqrt(diff2 / ref2);
}

BasicState make_rest_state(const Grid& grid) {
    BasicState bs;
    bs.allocate_rest(grid);
    for (int k = 0; k < grid.nlev; ++k) {
        bs.T0[static_cast<std::size_t>(k)] = 220.0 + 60.0 * grid.sigma[k];
    }
    return bs;
}

BasicState make_zonal_non_resting_state(const Grid& grid) {
    BasicState bs;
    bs.allocate(grid);
    bs.is_rest = false;
    const int K = grid.nlev;
    const int nlat = grid.nlat;
    const int nlon = grid.nlon;
    const std::size_t n2d = static_cast<std::size_t>(nlat) * static_cast<std::size_t>(nlon);
    for (int k = 0; k < K; ++k) {
        const double t0_k = 220.0 + 60.0 * grid.sigma[k];
        bs.T0[static_cast<std::size_t>(k)] = t0_k;
        const double jet = 25.0 * std::sin(3.141592653589793 * grid.sigma[k]);
        for (int j = 0; j < nlat; ++j) {
            const double lat = grid.lat_rad[j];
            const double coslat = std::cos(lat);
            const double sinlat = std::sin(lat);
            const double u_val = jet * coslat * coslat * (0.6 + 0.4 * sinlat);
            const double T_val = t0_k - 12.0 * sinlat * sinlat;
            for (int i = 0; i < nlon; ++i) {
                const std::size_t idx =
                    static_cast<std::size_t>(k) * n2d +
                    static_cast<std::size_t>(j) * static_cast<std::size_t>(nlon) +
                    static_cast<std::size_t>(i);
                bs.u[idx] = u_val;
                bs.v[idx] = 0.0;
                bs.T[idx] = T_val;
            }
        }
    }
    std::fill(bs.ps.begin(), bs.ps.end(), 101325.0);
    return bs;
}

void verify_lazy_resting_c_api_lifecycle_and_concurrency() {
    constexpr int T = 15;
    constexpr int L = 5;
    constexpr int kWorkers = 4;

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

    // apply_operator and RK4 time integration on a resting handle must not build the BTD table.
    CHECK(openlbm_apply_operator(h, probe.data(), probe_out.data()) == 0);
    CHECK(openlbm_memory_bytes(h) == mem_initial);

    OpenLBMSolveInfo int_info{};
    CHECK(openlbm_integrate_spec(h, probe.data(), nullptr, 600.0, 2, OPENLBM_SCHEME_RK4,
                                 probe_out.data(), &int_info) == 0);
    CHECK(int_info.converged == 1);
    CHECK(openlbm_memory_bytes(h) == mem_initial);

    // Prepare distinct forcings per worker and compute single-threaded reference solves.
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

    // Cold-start concurrent steady solves across kWorkers host threads.
    ThreadBarrier barrier(kWorkers);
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
    const std::size_t mem_after_solve = openlbm_memory_bytes(h);
    CHECK(mem_after_solve > mem_initial);

    // Re-binding resting state must release the lazily built BTD table and stay lazy until solved.
    CHECK(openlbm_set_basic_state_rest(h, nullptr, 101325.0) == 0);
    CHECK(openlbm_memory_bytes(h) == mem_initial);

    std::vector<double> x_after_reset(N, 0.0);
    OpenLBMSolveInfoEx reset_info{};
    reset_info.struct_size = sizeof(OpenLBMSolveInfoEx);
    CHECK(openlbm_solve_steady_spec_with_norm(h, forcings[0].data(), x_after_reset.data(), 1e-12,
                                              50, 20, OPENLBM_SOLVER_GMRES,
                                              OPENLBM_NORM_ENERGY_SCALED, &reset_info) == 0);
    CHECK(reset_info.converged == 1);
    CHECK(l2_rel_err(x_after_reset, refs[0]) < 1e-13);
    CHECK(openlbm_memory_bytes(h) > mem_initial);

    openlbm_destroy(h);
}

void verify_lazy_resting_cpp_concurrent_preconditioner() {
    constexpr int T = 11;
    constexpr int L = 5;
    constexpr int kWorkers = 4;

    Config cfg = Config::make_default(T, L);
    cfg.pi_damping = 1e-6;
    Grid grid = Grid::create(T, 0, 0, L, nullptr, cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas,
                             cfg.cp, cfg.p_ref, nullptr, cfg.vertical_scheme);
    SpectralTransform spec(grid);
    BasicState bs_rest = make_rest_state(grid);

    LinearOperator op_ref(grid, spec, cfg);
    op_ref.set_basic_state(bs_rest);
    const std::size_t mem_cold = op_ref.memory_bytes();

    std::vector<double> r(static_cast<std::size_t>(grid.state_size), 0.0);
    for (std::size_t i = 0; i < r.size(); ++i) {
        r[i] = std::sin(0.023 * static_cast<double>(i + 1)) * 1e-6;
    }
    std::vector<double> z_ref(r.size(), 0.0);
    op_ref.apply_preconditioner(r.data(), z_ref.data());
    CHECK(op_ref.memory_bytes() > mem_cold);

    // Concurrent cold-start apply_preconditioner on a fresh resting operator must be bit-identical.
    LinearOperator op(grid, spec, cfg);
    op.set_basic_state(bs_rest);
    CHECK(op.memory_bytes() == mem_cold);

    ThreadBarrier barrier(kWorkers);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(kWorkers);
    for (int w = 0; w < kWorkers; ++w) {
        workers.emplace_back([&]() {
            std::vector<double> z(r.size(), 0.0);
            if (!barrier.arrive_and_wait()) {
                failures.fetch_add(1);
                return;
            }
            op.apply_preconditioner(r.data(), z.data());
            if (std::memcmp(z.data(), z_ref.data(), r.size() * sizeof(double)) != 0) {
                failures.fetch_add(1);
            }
        });
    }
    for (auto& t : workers) {
        t.join();
    }
    CHECK(failures.load() == 0);
    CHECK(op.memory_bytes() > mem_cold);

    // Resetting to resting basic state drops the lazy BTD table back to cold footprint.
    op.set_basic_state(bs_rest);
    CHECK(op.memory_bytes() == mem_cold);
}

void verify_m0_caller_fp_semantics_with_ftz_daz_workers() {
    constexpr int T = 7;
    constexpr int L = 3;
    constexpr int kApplications = 300;

    Config cfg = Config::make_default(T, L);
    cfg.pi_damping = 1e-6;
    Grid grid = Grid::create(T, 0, 0, L, nullptr, cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas,
                             cfg.cp, cfg.p_ref, nullptr, cfg.vertical_scheme);
    SpectralTransform spec(grid);

    BasicState bs_rest = make_rest_state(grid);
    BasicState bs_zonal = make_zonal_non_resting_state(grid);

    LinearOperator op_rest(grid, spec, cfg);
    op_rest.set_basic_state(bs_rest);

    LinearOperator op_zonal(grid, spec, cfg);
    op_zonal.set_basic_state(bs_zonal);

    // Axisymmetric (m = 0, n = 2) temperature RHS of 1e-310 (double-precision subnormal).
    const int nmodes = grid.nmodes;
    const int ridx_02 = grid.real_idx(0, 2);
    const std::size_t t_idx =
        static_cast<std::size_t>(2 * L + 1) * static_cast<std::size_t>(nmodes) +
        static_cast<std::size_t>(ridx_02);
    std::vector<double> r(static_cast<std::size_t>(grid.state_size), 0.0);
    r[t_idx] = 1e-310;

#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    std::vector<double> z_rest(r.size(), 0.0);
    op_rest.apply_preconditioner(r.data(), z_rest.data());
    CHECK(z_rest[t_idx] != 0.0);
    CHECK(std::isfinite(z_rest[t_idx]));

    std::vector<double> z_zonal_1t(r.size(), 0.0);
    op_zonal.apply_preconditioner(r.data(), z_zonal_1t.data());
    CHECK(std::memcmp(&z_zonal_1t[t_idx], &z_rest[t_idx], sizeof(double)) == 0);

#ifdef _OPENMP
    omp_set_num_threads(4);
#endif

#if OPENLBM_TEST_HAS_X86_MXCSR && defined(_OPENMP)
    // Taint persistent OpenMP worker threads (tid > 0) with FTZ + DAZ while keeping gradual
    // underflow enabled on the caller thread (tid == 0).
    constexpr unsigned int kFtzDazMask = (1u << 15) | (1u << 6);
    std::vector<unsigned int> saved_csr(4, 0u);
    const unsigned int caller_csr = _mm_getcsr();
    _mm_setcsr(caller_csr & ~kFtzDazMask);
#pragma omp parallel num_threads(4)
    {
        const int tid = omp_get_thread_num();
        if (tid > 0 && tid < 4) {
            const unsigned int csr = _mm_getcsr();
            saved_csr[static_cast<std::size_t>(tid)] = csr;
            _mm_setcsr(csr | kFtzDazMask);
        }
    }
#endif

    int matched = 0;
    std::vector<double> z_zonal_4t(r.size(), 0.0);
    for (int iter = 0; iter < kApplications; ++iter) {
        std::fill(z_zonal_4t.begin(), z_zonal_4t.end(), 0.0);
        op_zonal.apply_preconditioner(r.data(), z_zonal_4t.data());
        if (z_zonal_4t[t_idx] != 0.0 &&
            std::memcmp(&z_zonal_4t[t_idx], &z_rest[t_idx], sizeof(double)) == 0) {
            ++matched;
        }
    }

#if OPENLBM_TEST_HAS_X86_MXCSR && defined(_OPENMP)
#pragma omp parallel num_threads(4)
    {
        const int tid = omp_get_thread_num();
        if (tid > 0 && tid < 4) {
            _mm_setcsr(saved_csr[static_cast<std::size_t>(tid)]);
        }
    }
    _mm_setcsr(caller_csr);
#endif

    CHECK(matched == kApplications);
}

void verify_checked_setter_commit_and_rollback_with_lazy_resting_btd() {
    constexpr int T = 15;
    constexpr int L = 5;

    OpenLBMConfigV2 cfg_v2{};
    CHECK(openlbm_default_config_v2(&cfg_v2, sizeof(cfg_v2), T, L) == 0);
    cfg_v2.pi_damping = 1e-6;
    cfg_v2.num_threads = 1;
    OpenLBMHandle* h = openlbm_create_v2(&cfg_v2);
    CHECK(h != nullptr);
    if (!h) return;

    const int nlat = openlbm_get_nlat(h);
    const int nlon = openlbm_get_nlon(h);
    const std::size_t n2d = static_cast<std::size_t>(nlat) * static_cast<std::size_t>(nlon);
    const std::size_t n3d = static_cast<std::size_t>(L) * n2d;
    const std::size_t N = static_cast<std::size_t>(openlbm_get_state_size(h));

    std::vector<double> lat_deg(static_cast<std::size_t>(nlat));
    std::vector<double> lon_deg(static_cast<std::size_t>(nlon));
    std::vector<double> weights(static_cast<std::size_t>(nlat));
    std::vector<double> sigma(static_cast<std::size_t>(L));
    CHECK(openlbm_get_grid(h, lat_deg.data(), lon_deg.data(), weights.data(), sigma.data()) == 0);

    const std::size_t mem_rest_cold = openlbm_memory_bytes(h);
    std::vector<double> probe(N, 0.0), y_rest(N, 0.0), y_cur(N, 0.0);
    for (std::size_t i = 0; i < N; ++i) {
        probe[i] = std::sin(0.029 * static_cast<double>(i + 1)) * 1e-6;
    }
    CHECK(openlbm_apply_operator(h, probe.data(), y_rest.data()) == 0);
    CHECK(openlbm_memory_bytes(h) == mem_rest_cold);

    // Prepare resolved (m = 0/2 <= T) and unresolved (m = 20 > T) basic-state fields.
    std::vector<double> u_rest(n3d, 0.0), v_rest(n3d, 0.0), T_rest(n3d, 0.0), ps_rest(n2d, 0.0);
    CHECK(openlbm_get_basic_state_grid(h, u_rest.data(), v_rest.data(), T_rest.data(),
                                       ps_rest.data()) == 0);

    constexpr double kDegToRad = 3.141592653589793 / 180.0;
    std::vector<double> u_res(n3d, 0.0), T_res = T_rest, ps_res(n2d, 0.0);
    std::vector<double> u_unres(n3d, 0.0);
    for (int j = 0; j < nlat; ++j) {
        const double lat = lat_deg[static_cast<std::size_t>(j)] * kDegToRad;
        const double coslat = std::cos(lat);
        const double env = coslat * coslat;
        for (int i = 0; i < nlon; ++i) {
            const double lon = lon_deg[static_cast<std::size_t>(i)] * kDegToRad;
            const std::size_t ij = static_cast<std::size_t>(j) * static_cast<std::size_t>(nlon) +
                                   static_cast<std::size_t>(i);
            const double m2 = env * std::cos(2.0 * lon);
            const double m20 = env * std::cos(20.0 * lon);
            ps_res[ij] = 100000.0 * std::exp(0.005 * m2);
            for (int k = 0; k < L; ++k) {
                const std::size_t idx = static_cast<std::size_t>(k) * n2d + ij;
                u_res[idx] = 10.0 * coslat;
                T_res[idx] = T_rest[idx] + 3.0 * m2;
                u_unres[idx] = 10.0 * m20;
            }
        }
    }

    // 1. Ordinary rejections on a cold resting handle must preserve lazy memory and state.
    double residuals[4] = {};
    int exceeded = 0;
    CHECK(openlbm_set_basic_state_grid_checked(h, u_res.data(), nullptr, T_res.data(),
                                               ps_res.data(), -1.0, 1, residuals, &exceeded) == -1);
    CHECK(openlbm_memory_bytes(h) == mem_rest_cold);
    CHECK(openlbm_apply_operator(h, probe.data(), y_cur.data()) == 0);
    CHECK(std::memcmp(y_cur.data(), y_rest.data(), N * sizeof(double)) == 0);

    std::vector<double> T_nan = T_res;
    T_nan[0] = std::nan("");
    CHECK(openlbm_set_basic_state_grid_checked(h, u_res.data(), nullptr, T_nan.data(),
                                               ps_res.data(), 1e-6, 1, residuals, &exceeded) == -1);
    CHECK(openlbm_memory_bytes(h) == mem_rest_cold);
    CHECK(openlbm_apply_operator(h, probe.data(), y_cur.data()) == 0);
    CHECK(std::memcmp(y_cur.data(), y_rest.data(), N * sizeof(double)) == 0);

    std::vector<double> ps_bad = ps_res;
    ps_bad[0] = -10.0;
    CHECK(openlbm_set_basic_state_grid_checked(h, u_res.data(), nullptr, T_res.data(),
                                               ps_bad.data(), 1e-6, 1, residuals, &exceeded) == -1);
    CHECK(openlbm_memory_bytes(h) == mem_rest_cold);
    CHECK(openlbm_apply_operator(h, probe.data(), y_cur.data()) == 0);
    CHECK(std::memcmp(y_cur.data(), y_rest.data(), N * sizeof(double)) == 0);

    // Sub-truncation abort_on_exceed=1 must roll back without materializing resting BTD.
    CHECK(openlbm_set_basic_state_grid_checked(h, u_unres.data(), nullptr, nullptr, nullptr, 1e-6,
                                               1, residuals, &exceeded) == 0);
    CHECK(exceeded == 1);
    CHECK(residuals[0] > 1e-6);
    CHECK(openlbm_memory_bytes(h) == mem_rest_cold);
    std::vector<double> u_check(n3d, -1.0);
    CHECK(openlbm_get_basic_state_grid(h, u_check.data(), nullptr, nullptr, nullptr) == 0);
    CHECK(std::memcmp(u_check.data(), u_rest.data(), n3d * sizeof(double)) == 0);
    CHECK(openlbm_apply_operator(h, probe.data(), y_cur.data()) == 0);
    CHECK(std::memcmp(y_cur.data(), y_rest.data(), N * sizeof(double)) == 0);

    // 2. Normal successful checked-path commit through the shared commit path.
    CHECK(openlbm_set_basic_state_grid_checked(h, u_res.data(), nullptr, T_res.data(),
                                               ps_res.data(), 1e-6, 1, residuals, &exceeded) == 0);
    CHECK(exceeded == 0);
    CHECK(residuals[0] <= 1e-6 && residuals[2] <= 1e-6 && residuals[3] <= 1e-6);
    const std::size_t mem_3d = openlbm_memory_bytes(h);
    CHECK(mem_3d > mem_rest_cold);

    std::vector<double> y_3d(N, 0.0), x_sol(N, 0.0);
    CHECK(openlbm_apply_operator(h, probe.data(), y_3d.data()) == 0);
    CHECK(std::memcmp(y_3d.data(), y_rest.data(), N * sizeof(double)) != 0);
    OpenLBMSolveInfoEx info{};
    info.struct_size = sizeof(OpenLBMSolveInfoEx);
    CHECK(openlbm_solve_steady_spec_with_norm(h, probe.data(), x_sol.data(), 1e-12, 50, 20,
                                              OPENLBM_SOLVER_GMRES, OPENLBM_NORM_ENERGY_SCALED,
                                              &info) == 0);
    CHECK(info.converged == 1);
    CHECK(info.rel_residual < 1e-12);
    const std::size_t mem_3d_after_solve = openlbm_memory_bytes(h);

    // 3. Ordinary rejection on the committed 3D handle preserves state, operator, and memory.
    CHECK(openlbm_set_basic_state_grid_checked(h, u_unres.data(), nullptr, nullptr, nullptr, 1e-6,
                                               1, residuals, &exceeded) == 0);
    CHECK(exceeded == 1);
    CHECK(openlbm_memory_bytes(h) == mem_3d_after_solve);
    CHECK(openlbm_get_basic_state_grid(h, u_check.data(), nullptr, nullptr, nullptr) == 0);
    CHECK(std::memcmp(u_check.data(), u_res.data(), n3d * sizeof(double)) == 0);
    CHECK(openlbm_apply_operator(h, probe.data(), y_cur.data()) == 0);
    CHECK(std::memcmp(y_cur.data(), y_3d.data(), N * sizeof(double)) == 0);

    CHECK(openlbm_set_basic_state_grid_checked(h, u_res.data(), nullptr, T_res.data(),
                                               ps_bad.data(), 1e-6, 1, residuals, &exceeded) == -1);
    CHECK(openlbm_memory_bytes(h) == mem_3d_after_solve);
    CHECK(openlbm_apply_operator(h, probe.data(), y_cur.data()) == 0);
    CHECK(std::memcmp(y_cur.data(), y_3d.data(), N * sizeof(double)) == 0);

    // 4. Resetting to resting state restores exact cold lazy footprint and defers BTD until solve.
    CHECK(openlbm_set_basic_state_rest(h, nullptr, 0.0) == 0);
    CHECK(openlbm_memory_bytes(h) == mem_rest_cold);
    CHECK(openlbm_apply_operator(h, probe.data(), y_cur.data()) == 0);
    CHECK(std::memcmp(y_cur.data(), y_rest.data(), N * sizeof(double)) == 0);
    CHECK(openlbm_memory_bytes(h) == mem_rest_cold);

    // First resting solve lazily materializes BTD; subsequent checked rejection preserves it.
    CHECK(openlbm_solve_steady_spec_with_norm(h, probe.data(), x_sol.data(), 1e-12, 50, 20,
                                              OPENLBM_SOLVER_GMRES, OPENLBM_NORM_ENERGY_SCALED,
                                              &info) == 0);
    CHECK(info.converged == 1);
    CHECK(info.rel_residual < 1e-12);
    const std::size_t mem_rest_warm = openlbm_memory_bytes(h);
    CHECK(mem_rest_warm > mem_rest_cold);

    CHECK(openlbm_set_basic_state_grid_checked(h, u_unres.data(), nullptr, nullptr, nullptr, 1e-6,
                                               1, residuals, &exceeded) == 0);
    CHECK(exceeded == 1);
    CHECK(openlbm_memory_bytes(h) == mem_rest_warm);
    CHECK(openlbm_apply_operator(h, probe.data(), y_cur.data()) == 0);
    CHECK(std::memcmp(y_cur.data(), y_rest.data(), N * sizeof(double)) == 0);

    openlbm_destroy(h);
}

} // namespace

int main() {
    verify_lazy_resting_c_api_lifecycle_and_concurrency();
    verify_lazy_resting_cpp_concurrent_preconditioner();
    verify_m0_caller_fp_semantics_with_ftz_daz_workers();
    verify_checked_setter_commit_and_rollback_with_lazy_resting_btd();

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All lazy resting BTD preconditioner checks passed.\n";
    return 0;
}
