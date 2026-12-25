#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "openlbm/grid.hpp"
#include "openlbm/operator.hpp"
#include "openlbm/spectral.hpp"

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) return 1e30;
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

void test_scalar_multi_field_matches_single_field(int T, int nlev, int nfields,
                                                  std::size_t extra_stride) {
    using namespace openlbm;
    Config cfg = Config::make_default(T, nlev);
    Grid grid = Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(),
                             cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
    SpectralTransform spec(grid);

    const std::size_t nm = static_cast<std::size_t>(grid.nmodes);
    const std::size_t n2d =
        static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
    const std::size_t gstride = n2d + extra_stride;
    const std::size_t passed_stride = (extra_stride == 0) ? 0 : gstride;

    std::vector<std::vector<double>> spec_in(static_cast<std::size_t>(nfields));
    std::vector<std::vector<double>> grid_multi(static_cast<std::size_t>(nfields));
    std::vector<std::vector<double>> grid_ref(static_cast<std::size_t>(nfields));
    std::vector<std::vector<double>> spec_multi(static_cast<std::size_t>(nfields));
    std::vector<std::vector<double>> spec_ref(static_cast<std::size_t>(nfields));

    std::vector<const double*> spec_in_ptrs(static_cast<std::size_t>(nfields));
    std::vector<double*> grid_multi_ptrs(static_cast<std::size_t>(nfields));
    std::vector<const double*> grid_in_ptrs(static_cast<std::size_t>(nfields));
    std::vector<double*> spec_multi_ptrs(static_cast<std::size_t>(nfields));

    for (int f = 0; f < nfields; ++f) {
        const auto fu = static_cast<std::size_t>(f);
        spec_in[fu].resize(static_cast<std::size_t>(nlev) * nm);
        for (int k = 0; k < nlev; ++k) {
            for (std::size_t i = 0; i < nm; ++i) {
                const double arg = 0.017 * static_cast<double>(i + 1) +
                                   0.31 * static_cast<double>(k + 1) +
                                   1.13 * static_cast<double>(f + 1);
                spec_in[fu][static_cast<std::size_t>(k) * nm + i] = std::sin(arg);
            }
        }
        grid_multi[fu].assign(static_cast<std::size_t>(nlev) * gstride, -999.0);
        grid_ref[fu].assign(static_cast<std::size_t>(nlev) * gstride, -999.0);
        spec_multi[fu].assign(static_cast<std::size_t>(nlev) * nm, 0.0);
        spec_ref[fu].assign(static_cast<std::size_t>(nlev) * nm, 0.0);

        spec_in_ptrs[fu] = spec_in[fu].data();
        grid_multi_ptrs[fu] = grid_multi[fu].data();
        grid_in_ptrs[fu] = grid_multi[fu].data();
        spec_multi_ptrs[fu] = spec_multi[fu].data();
    }

    // Reference: separate 2D transforms per (field, level)
    for (int f = 0; f < nfields; ++f) {
        const auto fu = static_cast<std::size_t>(f);
        for (int k = 0; k < nlev; ++k) {
            spec.s2g_2d(spec_in[fu].data() + static_cast<std::size_t>(k) * nm,
                        grid_ref[fu].data() + static_cast<std::size_t>(k) * gstride);
        }
    }

    // Multi-field batched synthesis
    spec.s2g_batch_multi(spec_in_ptrs.data(), grid_multi_ptrs.data(), nfields, nlev, passed_stride);

    for (int f = 0; f < nfields; ++f) {
        const auto fu = static_cast<std::size_t>(f);
        CHECK(max_abs_diff(grid_multi[fu], grid_ref[fu]) < 1e-13);
        // Verify single-field s2g_batch also matches
        std::vector<double> grid_single(static_cast<std::size_t>(nlev) * gstride, -999.0);
        spec.s2g_batch(spec_in[fu].data(), grid_single.data(), nlev, passed_stride);
        CHECK(max_abs_diff(grid_single, grid_ref[fu]) < 1e-13);
    }

    // Reference: separate 2D analysis per (field, level)
    for (int f = 0; f < nfields; ++f) {
        const auto fu = static_cast<std::size_t>(f);
        for (int k = 0; k < nlev; ++k) {
            spec.g2s_2d(grid_multi[fu].data() + static_cast<std::size_t>(k) * gstride,
                        spec_ref[fu].data() + static_cast<std::size_t>(k) * nm);
        }
    }

    // Multi-field batched analysis
    spec.g2s_batch_multi(grid_in_ptrs.data(), spec_multi_ptrs.data(), nfields, nlev, passed_stride);

    for (int f = 0; f < nfields; ++f) {
        const auto fu = static_cast<std::size_t>(f);
        CHECK(max_abs_diff(spec_multi[fu], spec_ref[fu]) < 1e-13);
        // Round-trip accuracy against original spectral input
        CHECK(max_abs_diff(spec_multi[fu], spec_in[fu]) < 1e-11);
        // Verify single-field g2s_batch also matches
        std::vector<double> spec_single(static_cast<std::size_t>(nlev) * nm, 0.0);
        spec.g2s_batch(grid_multi[fu].data(), spec_single.data(), nlev, passed_stride);
        CHECK(max_abs_diff(spec_single, spec_ref[fu]) < 1e-13);
    }
}

void test_vector_batches_match_2d(int T, int nlev, std::size_t extra_stride) {
    using namespace openlbm;
    Config cfg = Config::make_default(T, nlev);
    Grid grid = Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(),
                             cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
    SpectralTransform spec(grid);

    const std::size_t nm = static_cast<std::size_t>(grid.nmodes);
    const std::size_t n2d =
        static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
    const std::size_t gstride = n2d + extra_stride;
    const std::size_t passed_stride = (extra_stride == 0) ? 0 : gstride;

    std::vector<double> vor_in(static_cast<std::size_t>(nlev) * nm, 0.0);
    std::vector<double> div_in(static_cast<std::size_t>(nlev) * nm, 0.0);
    for (int k = 0; k < nlev; ++k) {
        for (std::size_t i = 1; i < nm; ++i) {
            const double arg = 0.021 * static_cast<double>(i) + 0.37 * static_cast<double>(k + 1);
            vor_in[static_cast<std::size_t>(k) * nm + i] = 1e-5 * std::sin(arg);
            div_in[static_cast<std::size_t>(k) * nm + i] = 1e-6 * std::cos(arg * 1.3);
        }
    }

    std::vector<double> u_batch(static_cast<std::size_t>(nlev) * gstride, -777.0);
    std::vector<double> v_batch(static_cast<std::size_t>(nlev) * gstride, -777.0);
    std::vector<double> u_ref(static_cast<std::size_t>(nlev) * gstride, -777.0);
    std::vector<double> v_ref(static_cast<std::size_t>(nlev) * gstride, -777.0);

    spec.vordiv_to_uv_batch(vor_in.data(), div_in.data(), u_batch.data(), v_batch.data(), nlev,
                            passed_stride);
    for (int k = 0; k < nlev; ++k) {
        spec.vordiv_to_uv_2d(vor_in.data() + static_cast<std::size_t>(k) * nm,
                             div_in.data() + static_cast<std::size_t>(k) * nm,
                             u_ref.data() + static_cast<std::size_t>(k) * gstride,
                             v_ref.data() + static_cast<std::size_t>(k) * gstride);
    }
    CHECK(max_abs_diff(u_batch, u_ref) < 1e-12);
    CHECK(max_abs_diff(v_batch, v_ref) < 1e-12);

    // curl_div_batch: both curl+div, curl-only, div-only
    std::vector<double> curl_both(static_cast<std::size_t>(nlev) * nm, 0.0);
    std::vector<double> div_both(static_cast<std::size_t>(nlev) * nm, 0.0);
    std::vector<double> curl_only(static_cast<std::size_t>(nlev) * nm, 0.0);
    std::vector<double> div_only(static_cast<std::size_t>(nlev) * nm, 0.0);
    std::vector<double> curl_ref(static_cast<std::size_t>(nlev) * nm, 0.0);
    std::vector<double> div_ref(static_cast<std::size_t>(nlev) * nm, 0.0);

    spec.curl_div_batch(u_batch.data(), v_batch.data(), curl_both.data(), div_both.data(), nlev,
                        passed_stride);
    spec.curl_div_batch(u_batch.data(), v_batch.data(), curl_only.data(), nullptr, nlev,
                        passed_stride);
    spec.curl_div_batch(u_batch.data(), v_batch.data(), nullptr, div_only.data(), nlev,
                        passed_stride);

    for (int k = 0; k < nlev; ++k) {
        spec.curl_div_2d(u_batch.data() + static_cast<std::size_t>(k) * gstride,
                         v_batch.data() + static_cast<std::size_t>(k) * gstride,
                         curl_ref.data() + static_cast<std::size_t>(k) * nm,
                         div_ref.data() + static_cast<std::size_t>(k) * nm);
    }

    CHECK(max_abs_diff(curl_both, curl_ref) < 1e-17);
    CHECK(max_abs_diff(div_both, div_ref) < 1e-17);
    CHECK(max_abs_diff(curl_only, curl_ref) < 1e-17);
    CHECK(max_abs_diff(div_only, div_ref) < 1e-17);
    CHECK(max_abs_diff(curl_both, vor_in) < 1e-14);
    CHECK(max_abs_diff(div_both, div_in) < 1e-14);
}

void test_operator_omp_determinism_and_zero_worker_alloc(int T, int nlev) {
    using namespace openlbm;
    Config cfg = Config::make_default(T, nlev);
    Grid grid = Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(),
                             cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
    SpectralTransform spec(grid);
    LinearOperator op(grid, spec, cfg);

    BasicState bs;
    bs.allocate(grid);
    bs.is_rest = false;
    bs.T0 = default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;
    const std::size_t n2d =
        static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
    const std::size_t n3d = static_cast<std::size_t>(nlev) * n2d;
    for (std::size_t i = 0; i < n3d; ++i) {
        bs.u[i] = 12.0 * std::sin(0.013 * static_cast<double>(i));
        bs.v[i] = 2.5 * std::cos(0.017 * static_cast<double>(i));
        bs.T[i] = 250.0 + 8.0 * std::sin(0.011 * static_cast<double>(i));
    }
    for (std::size_t i = 0; i < n2d; ++i) {
        bs.pi[i] = 0.01 * std::cos(0.019 * static_cast<double>(i));
    }
    op.set_basic_state(bs);

    const std::size_t nstate = static_cast<std::size_t>(grid.state_size);
    std::vector<double> x(nstate), y1(nstate, 0.0), y4(nstate, 0.0);
    for (std::size_t i = 0; i < nstate; ++i) {
        x[i] = 1e-5 * std::sin(0.023 * static_cast<double>(i + 1));
    }

#ifdef _OPENMP
    const int saved_threads = omp_get_max_threads();
    omp_set_num_threads(1);
    op.apply(x.data(), y1.data());

    omp_set_num_threads(4);
    spec.ensure_scratch_capacity(4);
    op.apply(x.data(), y4.data());
    const std::size_t bytes_before = spec.memory_bytes();
    op.apply(x.data(), y4.data());
    const std::size_t bytes_after = spec.memory_bytes();
    omp_set_num_threads(saved_threads);

    CHECK(bytes_before == bytes_after);
    CHECK(max_abs_diff(y1, y4) < 1e-15);
#else
    op.apply(x.data(), y1.data());
    CHECK(!y1.empty());
#endif
}

} // namespace

int main() {
    // Edge-case null/empty/negative no-ops and checked size_t multiplication guard
    {
        openlbm::Config cfg = openlbm::Config::make_default(21, 5);
        openlbm::Grid grid =
            openlbm::Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(),
                                  cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
        openlbm::SpectralTransform spec(grid);
        spec.s2g_batch_multi(nullptr, nullptr, 0, 5);
        spec.g2s_batch_multi(nullptr, nullptr, 3, 0);
        spec.s2g_batch_multi(nullptr, nullptr, -1, 5);
        spec.g2s_batch_multi(nullptr, nullptr, 3, -2);
        spec.s2g_batch_multi(nullptr, nullptr, 2, 3);
        spec.g2s_batch_multi(nullptr, nullptr, 2, 3);

        bool caught_overflow = false;
        try {
            (void)openlbm::checked_mul_size(static_cast<std::size_t>(-1) / 2U + 1U, 2U,
                                            "batch_multi_overflow_test");
        } catch (const std::invalid_argument&) {
            caught_overflow = true;
        }
        CHECK(caught_overflow);
    }

    // Scalar multi-field across truncations, level counts (including 1, 5, 9, 10, 15, 20),
    // field counts (1, 2, 3), and padded/unpadded strides
    const int level_cases[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20};
    for (int nlev : level_cases) {
        for (int nfields : {1, 2, 3}) {
            test_scalar_multi_field_matches_single_field(21, nlev, nfields, 0);
        }
    }
    test_scalar_multi_field_matches_single_field(21, 5, 3, 16);
    test_scalar_multi_field_matches_single_field(42, 5, 3, 16);
    test_scalar_multi_field_matches_single_field(42, 5, 2, 16);
    test_scalar_multi_field_matches_single_field(42, 20, 3, 0);
    test_scalar_multi_field_matches_single_field(63, 5, 3, 16);
    test_scalar_multi_field_matches_single_field(63, 5, 2, 16);

    // Vector synthesis & analysis (paired synthesis + shared curl/div analysis)
    for (int nlev : {1, 2, 3, 4, 5, 6, 9}) {
        test_vector_batches_match_2d(21, nlev, 0);
    }
    test_vector_batches_match_2d(42, 5, 16);
    test_vector_batches_match_2d(63, 5, 16);

    // LinearOperator::apply() determinism across 1-thread and 4-thread OpenMP runs
    test_operator_omp_determinism_and_zero_worker_alloc(21, 5);
    test_operator_omp_determinism_and_zero_worker_alloc(42, 20);
    test_operator_omp_determinism_and_zero_worker_alloc(63, 20);

    if (g_failures == 0) {
        std::cout << "cpp_spectral_batch_test: ALL PASSED\n";
    }
    return g_failures == 0 ? 0 : 1;
}
