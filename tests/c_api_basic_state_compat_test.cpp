#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <vector>

#include "openlbm/c_api.hpp"

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

}  // namespace

int main() {
    OpenLBMConfig cfg;
    openlbm_default_config(&cfg, 3, 2);
    OpenLBMHandle* h = openlbm_create(&cfg);
    CHECK(h != nullptr);
    if (!h) return 1;

    const int nlev = openlbm_get_nlev(h);
    const int nlat = openlbm_get_nlat(h);
    const int nlon = openlbm_get_nlon(h);
    const std::size_t n3d = static_cast<std::size_t>(nlev) * nlat * nlon;

    std::vector<double> lon_deg(static_cast<std::size_t>(nlon));
    CHECK(openlbm_get_grid(h, nullptr, lon_deg.data(), nullptr, nullptr) == 0);

    // T = 280 + 5 * cos(5 * lon): wavenumber m=5 is strictly above T=3
    std::vector<double> T_raw(n3d);
    constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
    for (int k = 0; k < nlev; ++k) {
        for (int j = 0; j < nlat; ++j) {
            for (int i = 0; i < nlon; ++i) {
                const std::size_t idx = (static_cast<std::size_t>(k) * nlat + j) * nlon + i;
                T_raw[idx] = 280.0 + 5.0 * std::cos(5.0 * lon_deg[i] * kDegToRad);
            }
        }
    }

    std::vector<double> T_out(n3d);

    // 1. Legacy openlbm_set_basic_state_grid retains raw grid-space behavior
    CHECK(openlbm_set_basic_state_grid(h, nullptr, nullptr, T_raw.data(), nullptr) == 0);
    CHECK(openlbm_get_basic_state_grid(h, nullptr, nullptr, T_out.data(), nullptr) == 0);
    double max_diff_legacy = 0.0;
    for (std::size_t idx = 0; idx < n3d; ++idx) {
        max_diff_legacy = std::max(max_diff_legacy, std::abs(T_out[idx] - T_raw[idx]));
    }
    CHECK(max_diff_legacy < 1e-12);

    // 2. openlbm_set_basic_state_grid_ex(..., 1) projects m=5 out -> uniform 280 K
    CHECK(openlbm_set_basic_state_grid_ex(h, nullptr, nullptr, T_raw.data(), nullptr, 1) == 0);
    CHECK(openlbm_get_basic_state_grid(h, nullptr, nullptr, T_out.data(), nullptr) == 0);
    double max_diff_proj = 0.0;
    for (std::size_t idx = 0; idx < n3d; ++idx) {
        max_diff_proj = std::max(max_diff_proj, std::abs(T_out[idx] - 280.0));
    }
    CHECK(max_diff_proj < 1e-10);

    // 3. openlbm_set_basic_state_grid_ex(..., 0) preserves raw grid-space arrays
    CHECK(openlbm_set_basic_state_grid_ex(h, nullptr, nullptr, T_raw.data(), nullptr, 0) == 0);
    CHECK(openlbm_get_basic_state_grid(h, nullptr, nullptr, T_out.data(), nullptr) == 0);
    double max_diff_raw = 0.0;
    for (std::size_t idx = 0; idx < n3d; ++idx) {
        max_diff_raw = std::max(max_diff_raw, std::abs(T_out[idx] - T_raw[idx]));
    }
    CHECK(max_diff_raw < 1e-12);

    openlbm_destroy(h);

    // 4. Failed spectral projection (T1, 4 Gaussian latitudes, 1 Pa vs 1e308 Pa) must fail
    //    without mutating previous basic-state arrays or operator.
    OpenLBMConfigV2 cfg_t1;
    CHECK(openlbm_default_config_v2(&cfg_t1, sizeof(cfg_t1), 1, 2) == 0);
    cfg_t1.nlat = 4;
    cfg_t1.nlon = 4;
    OpenLBMHandle* h_t1 = openlbm_create_v2(&cfg_t1);
    CHECK(h_t1 != nullptr);
    if (h_t1) {
        const std::size_t n2d_t1 = 4u * 4u;
        const std::size_t n3d_t1 = 2u * n2d_t1;
        const std::size_t ss_t1 = static_cast<std::size_t>(openlbm_get_state_size(h_t1));

        std::vector<double> u_init(n3d_t1, 10.0);
        std::vector<double> v_init(n3d_t1, -1.5);
        std::vector<double> T_init(n3d_t1, 275.0);
        std::vector<double> ps_init(n2d_t1, 98000.0);
        CHECK(
            openlbm_set_basic_state_grid_ex(
                h_t1, u_init.data(), v_init.data(), T_init.data(), ps_init.data(), 0
            ) == 0
        );

        std::vector<double> x_spec(ss_t1);
        for (std::size_t i = 0; i < ss_t1; ++i) {
            x_spec[i] = 1e-5 * (static_cast<double>(i) + 1.0);
        }
        std::vector<double> y_before(ss_t1, 0.0);
        CHECK(openlbm_apply_operator(h_t1, x_spec.data(), y_before.data()) == 0);

        std::vector<double> u_bad(n3d_t1, 25.0);
        std::vector<double> v_bad(n3d_t1, 3.0);
        std::vector<double> T_bad(n3d_t1, 250.0);
        std::vector<double> ps_bad(n2d_t1, 1.0);
        for (std::size_t i = 0; i < 2u * 4u; ++i) {
            ps_bad[i] = 1e308;
        }
        CHECK(
            openlbm_set_basic_state_grid_ex(
                h_t1, u_bad.data(), v_bad.data(), T_bad.data(), ps_bad.data(), 1
            ) == -1
        );
        const char* err = openlbm_last_error(h_t1);
        CHECK(err != nullptr && err[0] != '\0');

        std::vector<double> u_after(n3d_t1, 0.0);
        std::vector<double> v_after(n3d_t1, 0.0);
        std::vector<double> T_after(n3d_t1, 0.0);
        std::vector<double> ps_after(n2d_t1, 0.0);
        CHECK(
            openlbm_get_basic_state_grid(
                h_t1, u_after.data(), v_after.data(), T_after.data(), ps_after.data()
            ) == 0
        );
        CHECK(u_after == u_init);
        CHECK(v_after == v_init);
        CHECK(T_after == T_init);
        CHECK(ps_after == ps_init);

        std::vector<double> y_after(ss_t1, 0.0);
        CHECK(openlbm_apply_operator(h_t1, x_spec.data(), y_after.data()) == 0);
        CHECK(y_after == y_before);

        // 5. Sub-1 Pa constant ps must be preserved exactly under spectral projection
        std::vector<double> ps_sub1(n2d_t1, 0.25);
        CHECK(
            openlbm_set_basic_state_grid_ex(
                h_t1, u_init.data(), v_init.data(), T_init.data(), ps_sub1.data(), 1
            ) == 0
        );
        std::vector<double> ps_sub1_out(n2d_t1, 0.0);
        CHECK(openlbm_get_basic_state_grid(h_t1, nullptr, nullptr, nullptr, ps_sub1_out.data()) == 0);
        double max_sub1_diff = 0.0;
        for (std::size_t i = 0; i < n2d_t1; ++i) {
            max_sub1_diff = std::max(max_sub1_diff, std::abs(ps_sub1_out[i] - 0.25));
        }
        CHECK(max_sub1_diff < 1e-12);

        // 6. Large finite u / T overflowing FFT sums during projection must fail without mutation
        CHECK(
            openlbm_set_basic_state_grid_ex(
                h_t1, u_init.data(), v_init.data(), T_init.data(), ps_init.data(), 0
            ) == 0
        );
        std::vector<double> u_huge(n3d_t1, 1e308);
        CHECK(
            openlbm_set_basic_state_grid_ex(
                h_t1, u_huge.data(), v_init.data(), T_init.data(), ps_init.data(), 1
            ) == -1
        );
        std::vector<double> T_huge(n3d_t1, 1e308);
        CHECK(
            openlbm_set_basic_state_grid_ex(
                h_t1, u_init.data(), v_init.data(), T_huge.data(), ps_init.data(), 1
            ) == -1
        );
        CHECK(
            openlbm_get_basic_state_grid(
                h_t1, u_after.data(), v_after.data(), T_after.data(), ps_after.data()
            ) == 0
        );
        CHECK(u_after == u_init);
        CHECK(v_after == v_init);
        CHECK(T_after == T_init);
        CHECK(ps_after == ps_init);
        CHECK(openlbm_apply_operator(h_t1, x_spec.data(), y_after.data()) == 0);
        CHECK(y_after == y_before);

        // 7. Subnormal positive ps whose area-weighted mean ps0 underflows to 0 must fail
        //    without mutating prior basic-state arrays or operator (grid and rest paths).
        const double tiny_subnormal = std::numeric_limits<double>::denorm_min();
        std::vector<double> ps_tiny(n2d_t1, tiny_subnormal);
        CHECK(
            openlbm_set_basic_state_grid_ex(
                h_t1, u_init.data(), v_init.data(), T_init.data(), ps_tiny.data(), 0
            ) == -1
        );
        CHECK(openlbm_set_basic_state_rest(h_t1, nullptr, tiny_subnormal) == -1);
        CHECK(
            openlbm_get_basic_state_grid(
                h_t1, u_after.data(), v_after.data(), T_after.data(), ps_after.data()
            ) == 0
        );
        CHECK(u_after == u_init);
        CHECK(v_after == v_init);
        CHECK(T_after == T_init);
        CHECK(ps_after == ps_init);
        CHECK(openlbm_apply_operator(h_t1, x_spec.data(), y_after.data()) == 0);
        CHECK(y_after == y_before);

        openlbm_destroy(h_t1);
    }

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }
    std::cout << "All C API basic-state compatibility tests passed.\n";
    return 0;
}
