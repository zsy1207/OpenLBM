#include <cmath>
#include <cstddef>
#include <iostream>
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
    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }
    std::cout << "All C API basic-state compatibility tests passed.\n";
    return 0;
}
