#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "openlbm/operator.hpp"

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

double add_subnormal_probe(double x) noexcept {
    volatile double v = x;
    return v + 0.0;
}

openlbm::BasicState make_non_resting_state(const openlbm::Grid& grid) {
    openlbm::BasicState bs;
    bs.allocate_3d(grid);
    bs.T0 = openlbm::default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;

    const std::size_t n2d =
        static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
    for (int k = 0; k < grid.nlev; ++k) {
        for (int j = 0; j < grid.nlat; ++j) {
            const double c = grid.coslat[static_cast<std::size_t>(j)];
            const double s = grid.mu[static_cast<std::size_t>(j)];
            for (int i = 0; i < grid.nlon; ++i) {
                const std::size_t idx2 =
                    static_cast<std::size_t>(j) * static_cast<std::size_t>(grid.nlon) +
                    static_cast<std::size_t>(i);
                const std::size_t idx3 = static_cast<std::size_t>(k) * n2d + idx2;
                const double lon = grid.lon_rad[static_cast<std::size_t>(i)];
                bs.u[idx3] = 15.0 * c * (1.0 + 0.1 * std::cos(lon));
                bs.v[idx3] = 2.0 * c * std::sin(lon);
                bs.abs_vor[idx3] = grid.coriolis[static_cast<std::size_t>(j)] + 1e-6 * s;
                bs.div[idx3] = 1e-7 * c * std::cos(2.0 * lon);
                bs.T[idx3] = bs.T0[static_cast<std::size_t>(k)] + 5.0 * (c - 0.5) * std::cos(lon);
                bs.omega_over_p[idx3] = -1e-7 * c * std::sin(lon);
                if (k == 0) {
                    bs.dpi_dx[idx2] = 1e-9 * std::sin(lon);
                    bs.dpi_dy[idx2] = -1e-9 * s;
                }
            }
        }
    }
    return bs;
}

} // namespace

int main() {
    using namespace openlbm;

    // Verify the test environment has IEEE-754 gradual underflow enabled.
    constexpr double kSubnormalInput = 1e-310;
    CHECK(add_subnormal_probe(kSubnormalInput) == kSubnormalInput);

    const Config cfg = Config::make_default(7, 3);
    const Grid grid =
        Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(), cfg.radius,
                     cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
    SpectralTransform spec(grid);

    BasicState bs_rest;
    bs_rest.allocate_rest(grid);
    bs_rest.T0 = default_temperature_profile(grid.sigma);
    bs_rest.ps0 = grid.p_ref;

    const BasicState bs_3d = make_non_resting_state(grid);

    LinearOperator op_rest(grid, spec, cfg);
    op_rest.set_basic_state(bs_rest);

    LinearOperator op_3d(grid, spec, cfg);
    op_3d.set_basic_state(bs_3d);

    State r(grid);
    const int idx_02 = grid.real_idx(0, 2);
    r.temp(1)[idx_02] = kSubnormalInput;

    const int thread_counts[] = {1, 4};
    for (int nt : thread_counts) {
#ifdef _OPENMP
        omp_set_num_threads(nt);
#else
        (void)nt;
#endif
        State z_rest(grid);
        State z_3d(grid);
        op_rest.apply_preconditioner(r.data.data(), z_rest.data.data());
        op_3d.apply_preconditioner(r.data.data(), z_3d.data.data());

        // Caller FP state must retain gradual underflow after apply_preconditioner.
        CHECK(add_subnormal_probe(kSubnormalInput) == kSubnormalInput);

        const double z_rest_t = z_rest.temp(1)[idx_02];
        const double z_3d_t = z_3d.temp(1)[idx_02];
        CHECK(std::isfinite(z_rest_t));
        CHECK(std::abs(z_rest_t) > 1e-306);
        CHECK(z_3d_t == z_rest_t);

        // Axisymmetric (m = 0) modes must match the resting-state BTD solve bit-for-bit,
        // and non-axisymmetric (m > 0) modes must remain zero for a pure m = 0 input.
        const int n_m0 = grid.T + 1;
        for (int k = 0; k < grid.nlev; ++k) {
            for (int i = 0; i < grid.nmodes; ++i) {
                if (i < n_m0) {
                    CHECK(z_3d.vor(k)[i] == z_rest.vor(k)[i]);
                    CHECK(z_3d.div(k)[i] == z_rest.div(k)[i]);
                    CHECK(z_3d.temp(k)[i] == z_rest.temp(k)[i]);
                } else {
                    CHECK(z_3d.vor(k)[i] == 0.0);
                    CHECK(z_3d.div(k)[i] == 0.0);
                    CHECK(z_3d.temp(k)[i] == 0.0);
                }
            }
        }
        for (int i = 0; i < grid.nmodes; ++i) {
            if (i < n_m0) {
                CHECK(z_3d.pi()[i] == z_rest.pi()[i]);
            } else {
                CHECK(z_3d.pi()[i] == 0.0);
            }
        }
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All axisymmetric m=0 preconditioner FP semantics tests passed.\n";
    return 0;
}
