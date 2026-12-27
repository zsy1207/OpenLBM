#include "openlbm/c_api.hpp"
#include "openlbm/grid.hpp"
#include "openlbm/state.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++g_failures;
    }
}

template <typename Fn> void expect_invalid_arg(Fn&& fn, const std::string& msg) {
    try {
        fn();
        std::cerr << "FAIL (no exception): " << msg << "\n";
        ++g_failures;
    } catch (const std::invalid_argument&) {
        // expected
    } catch (const std::exception& e) {
        std::cerr << "FAIL (wrong exception '" << e.what() << "'): " << msg << "\n";
        ++g_failures;
    }
}

void test_checked_mul() {
    constexpr std::size_t kMaxSz = std::numeric_limits<std::size_t>::max();
    constexpr int kMaxInt = std::numeric_limits<int>::max();

    check(openlbm::checked_mul_size(0, kMaxSz, "zero") == 0, "0 * max == 0");
    check(openlbm::checked_mul_size(100, 200, "small") == 20000, "100 * 200 == 20000");
    expect_invalid_arg([&]() { (void)openlbm::checked_mul_size(kMaxSz / 2 + 1, 2, "sz_ovf"); },
                       "checked_mul_size overflow");

    check(openlbm::checked_mul_int(1000, 1000, "small_int") == 1000000, "1000 * 1000");
    expect_invalid_arg([&]() { (void)openlbm::checked_mul_int(65536, 65536, "k_sq"); },
                       "checked_mul_int 65536*65536 overflow");
    expect_invalid_arg(
        [&]() { (void)openlbm::checked_mul_int(static_cast<std::size_t>(kMaxInt), 2, "int_ovf"); },
        "checked_mul_int INT_MAX*2 overflow");
}

void test_valid_scientific_configs() {
    struct Case {
        int T;
        int L;
        int expected_nlat;
        int expected_nlon;
    };
    const Case smooth_cases[] = {
        {3, 2, 6, 12},
        {16, 2, 26, 54},
        {21, 20, 32, 64},
        {31, 20, 48, 96},
        {42, 20, 64, 128},
        {63, 20, 96, 192},
        {83, 2, 126, 256},
        {85, 60, 128, 256},
        {106, 20, 160, 320},
        {127, 90, 192, 384},
        {255, 137, 384, 768},
        {openlbm::kMaxTruncation, 1, 386, 800},
        {1, openlbm::kMaxNlev, 2, 8},
    };
    for (const auto& c : smooth_cases) {
        const auto dims = openlbm::validate_grid_dimensions(c.T, 0, 0, c.L);
        check(dims.T == c.T, "T matches");
        check(dims.nlev == c.L, "nlev matches");
        check(dims.nlat == c.expected_nlat, "smooth nlat matches for T" + std::to_string(c.T));
        check(dims.nlon == c.expected_nlon, "smooth nlon matches for T" + std::to_string(c.T));
        check(dims.nmodes == (c.T + 1) * (c.T + 1), "nmodes matches");
        check(dims.state_size == (3 * c.L + 1) * dims.nmodes, "state_size matches");
    }

    // Scientific aspect-ratio & quadratic-dealiasing invariant across T=1..128:
    // Smooth automatic grids must always satisfy nlon >= 2 * nlat (dlon <= dlat at equator)
    // as well as 2 * nlat >= 3 * T + 1 and nlon >= 3 * T + 1.
    for (int T = 1; T <= 128; ++T) {
        const auto dims =
            openlbm::validate_grid_dimensions(T, 0, 0, 2, openlbm::GridSizingMode::Smooth);
        check((dims.nlat % 2) == 0 && (dims.nlon % 2) == 0,
              "smooth default grid is even for T" + std::to_string(T));
        check(2 * dims.nlat >= 3 * T + 1 && dims.nlon >= 3 * T + 1,
              "smooth default grid is quadratic for T" + std::to_string(T));
        check(dims.nlon >= 2 * dims.nlat,
              "smooth default grid satisfies nlon >= 2*nlat for T" + std::to_string(T));
    }

    const Case legacy_cases[] = {
        {21, 20, 32, 64},
        {31, 20, 64, 128},
        {42, 20, 64, 128},
        {63, 20, 128, 256},
        {85, 60, 128, 256},
        {106, 20, 256, 512},
        {127, 90, 256, 512},
        {255, 137, 512, 1024},
        {openlbm::kMaxTruncation, 1, 512, 1024},
        {1, openlbm::kMaxNlev, 4, 8},
    };
    for (const auto& c : legacy_cases) {
        const auto dims =
            openlbm::validate_grid_dimensions(c.T, 0, 0, c.L, openlbm::GridSizingMode::LegacyPow2);
        check(dims.nlat == c.expected_nlat, "legacy nlat matches for T" + std::to_string(c.T));
        check(dims.nlon == c.expected_nlon, "legacy nlon matches for T" + std::to_string(c.T));
    }

    // Explicit 5-smooth nlon acceptance (including mixed radix 2/3/5 and odd 5-smooth)
    const int smooth_nlons_t5[] = {12, 15, 16, 18, 20, 24, 25, 27, 30, 36, 40, 45, 48, 60, 96};
    for (int nlon : smooth_nlons_t5) {
        const auto dims = openlbm::validate_grid_dimensions(5, 8, nlon, 2);
        check(dims.nlon == nlon, "5-smooth nlon=" + std::to_string(nlon) + " accepted for T5");
        // Automatic nlat=0 must always produce an even nlat >= T + 1 in both sizing modes
        for (const auto mode :
             {openlbm::GridSizingMode::Smooth, openlbm::GridSizingMode::LegacyPow2}) {
            const auto auto_dims = openlbm::validate_grid_dimensions(5, 0, nlon, 2, mode);
            check(auto_dims.nlon == nlon,
                  "auto-nlat preserves explicit nlon=" + std::to_string(nlon));
            check((auto_dims.nlat % 2) == 0 && auto_dims.nlat >= 6,
                  "auto-nlat is even and >= T+1 for T5 nlon=" + std::to_string(nlon));
        }
    }
    // Regression: explicit nlon=18 / 15 / 30 with LegacyPow2 must round odd nlon/2 up to even
    check(
        openlbm::validate_grid_dimensions(5, 0, 18, 2, openlbm::GridSizingMode::LegacyPow2).nlat ==
            10,
        "T5 explicit nlon=18 LegacyPow2 auto nlat == 10 (even)");
    check(
        openlbm::validate_grid_dimensions(5, 0, 15, 2, openlbm::GridSizingMode::LegacyPow2).nlat ==
            8,
        "T5 explicit nlon=15 LegacyPow2 auto nlat == 8 (even)");
    check(
        openlbm::validate_grid_dimensions(7, 0, 30, 2, openlbm::GridSizingMode::LegacyPow2).nlat ==
            16,
        "T7 explicit nlon=30 LegacyPow2 auto nlat == 16 (even)");
    // Explicit old-checkpoint power-of-two nlon compatibility path remains unchanged
    check(openlbm::validate_grid_dimensions(21, 0, 64, 20, openlbm::GridSizingMode::LegacyPow2)
                  .nlat == 32,
          "T21 explicit nlon=64 LegacyPow2 auto nlat == 32");
    check(openlbm::validate_grid_dimensions(31, 0, 128, 20, openlbm::GridSizingMode::LegacyPow2)
                  .nlat == 64,
          "T31 explicit nlon=128 LegacyPow2 auto nlat == 64");
    check(openlbm::validate_grid_dimensions(63, 0, 256, 20, openlbm::GridSizingMode::LegacyPow2)
                  .nlat == 128,
          "T63 explicit nlon=256 LegacyPow2 auto nlat == 128");
    const auto dims_t21_60 = openlbm::validate_grid_dimensions(21, 32, 60, 5);
    check(dims_t21_60.nlon == 60, "5-smooth nlon=60 accepted for T21");

    // Non-5-smooth nlon values must be rejected
    const int non_smooth_nlons[] = {14, 22, 26, 28, 34, 42, 56, 70, 112, 140};
    for (int nlon : non_smooth_nlons) {
        expect_invalid_arg([nlon]() { (void)openlbm::validate_grid_dimensions(5, 8, nlon, 2); },
                           "non-5-smooth nlon=" + std::to_string(nlon) + " rejected");
    }
    // 5-smooth nlon below 2*T + 2 or < 4 must be rejected
    expect_invalid_arg([]() { (void)openlbm::validate_grid_dimensions(21, 32, 30, 5); },
                       "5-smooth nlon=30 < 2*21+2 rejected");
    expect_invalid_arg([]() { (void)openlbm::validate_grid_dimensions(1, 4, 3, 2); },
                       "5-smooth nlon=3 < 4 rejected");

    // Full Grid::create check on T21L20 and T63L20 (smooth default 96x192)
    const auto g = openlbm::Grid::create(21, 0, 0, 20, nullptr, 6.371e6, 7.292115e-5, 9.80665,
                                         287.05, 1004.64, 100000.0);
    check(g.T == 21 && g.nlat == 32 && g.nlon == 64 && g.nlev == 20, "Grid::create T21L20");
    check(g.hydro_G.size() == 400 && g.omega_W.size() == 400, "hydro_G/omega_W size");

    const auto g63 = openlbm::Grid::create(63, 0, 0, 20, nullptr, 6.371e6, 7.292115e-5, 9.80665,
                                           287.05, 1004.64, 100000.0);
    check(g63.T == 63 && g63.nlat == 96 && g63.nlon == 192 && g63.nlev == 20,
          "Grid::create T63L20 smooth 96x192");
}

void test_overflow_and_bounds() {
    constexpr int kMaxInt = std::numeric_limits<int>::max();

    // Lower bounds
    expect_invalid_arg([]() { (void)openlbm::validate_grid_dimensions(0, 0, 0, 20); }, "T=0");
    expect_invalid_arg([]() { (void)openlbm::validate_grid_dimensions(-5, 0, 0, 20); }, "T=-5");
    expect_invalid_arg([]() { (void)openlbm::validate_grid_dimensions(21, 0, 0, 0); }, "L=0");
    expect_invalid_arg([]() { (void)openlbm::validate_grid_dimensions(21, -2, 0, 20); }, "nlat=-2");
    expect_invalid_arg([]() { (void)openlbm::validate_grid_dimensions(21, 0, -4, 20); }, "nlon=-4");

    // Upper bounds & next_power_of_two signed shift overflow
    expect_invalid_arg(
        []() { (void)openlbm::validate_grid_dimensions(openlbm::kMaxTruncation + 1, 0, 0, 1); },
        "T > kMaxTruncation");
    expect_invalid_arg([]() { (void)openlbm::validate_grid_dimensions(357913942, 0, 0, 1); },
                       "T=357913942 next_power_of_two overflow");
    expect_invalid_arg([]() { (void)openlbm::validate_grid_dimensions(kMaxInt, 0, 0, 1); },
                       "T=INT_MAX");
    expect_invalid_arg(
        []() { (void)openlbm::validate_grid_dimensions(1, 0, 0, openlbm::kMaxNlev + 1); },
        "nlev > kMaxNlev");
    expect_invalid_arg([]() { (void)openlbm::validate_grid_dimensions(1, 0, 0, 65536); },
                       "nlev=65536 K*K wraparound");
    expect_invalid_arg(
        []() { (void)openlbm::validate_grid_dimensions(21, openlbm::kMaxNlat + 2, 0, 1); },
        "nlat > kMaxNlat");
    expect_invalid_arg(
        []() { (void)openlbm::validate_grid_dimensions(21, 0, openlbm::kMaxNlon * 2, 1); },
        "nlon > kMaxNlon");

    // Combined state_size 32-bit signed int overflow (both T and L within individual bounds)
    expect_invalid_arg([]() { (void)openlbm::validate_grid_dimensions(1023, 0, 0, 1365); },
                       "T=1023 L=1365 state_size=2^32 overflow");
    expect_invalid_arg([]() { (void)openlbm::validate_grid_dimensions(4096, 0, 0, 4096); },
                       "T=4096 L=4096 state_size overflow");

    // Grid::create and Config::make_default reject cleanly
    expect_invalid_arg(
        []() {
            (void)openlbm::Grid::create(1, 0, 0, 65536, nullptr, 6.371e6, 7.292115e-5, 9.80665,
                                        287.05, 1004.64, 100000.0);
        },
        "Grid::create nlev=65536");
    expect_invalid_arg(
        []() {
            (void)openlbm::Grid::create(357913942, 0, 0, 1, nullptr, 6.371e6, 7.292115e-5, 9.80665,
                                        287.05, 1004.64, 100000.0);
        },
        "Grid::create T=357913942");
    expect_invalid_arg([]() { (void)openlbm::Config::make_default(1023, 1365); },
                       "Config::make_default T=1023 L=1365");
    expect_invalid_arg([]() { (void)openlbm::default_sigma_levels(65536); },
                       "default_sigma_levels(65536)");
}

void test_c_api() {
    // Crafted inputs through C ABI must return nullptr cleanly without crashing or hanging
    const int bad_cases[][4] = {
        {1, 0, 0, 65536},    {357913942, 0, 0, 1},
        {1023, 0, 0, 1365},  {21, 32768, 64, 20},
        {21, 32, 65536, 20}, {21, -2, 64, 20},
        {21, 32, -64, 20},   {std::numeric_limits<int>::max(), 0, 8, 1},
    };
    for (const auto& bc : bad_cases) {
        OpenLBMConfig cfg;
        openlbm_default_config(&cfg, bc[0], bc[3]);
        cfg.nlat = bc[1];
        cfg.nlon = bc[2];
        OpenLBMHandle* h = openlbm_create(&cfg);
        check(h == nullptr, "openlbm_create rejected T=" + std::to_string(bc[0]) +
                                " nlat=" + std::to_string(bc[1]) +
                                " nlon=" + std::to_string(bc[2]) + " L=" + std::to_string(bc[3]));
        if (h) openlbm_destroy(h);
    }

    // Boundary-only preflight check: nlev = kMaxNlev + 1 with 1-element profile pointers
    // must be rejected before Config::make_default or copying vertical profile vectors.
    double single_val = 0.5;
    OpenLBMConfig boundary_cfg;
    openlbm_default_config(&boundary_cfg, 1, openlbm::kMaxNlev + 1);
    boundary_cfg.sigma = &single_val;
    boundary_cfg.rayleigh_vor = &single_val;
    boundary_cfg.rayleigh_div = &single_val;
    boundary_cfg.newtonian_T = &single_val;
    OpenLBMHandle* h_boundary = openlbm_create(&boundary_cfg);
    check(h_boundary == nullptr, "openlbm_create rejected nlev=kMaxNlev+1 in preflight");
    if (h_boundary) openlbm_destroy(h_boundary);

    // Valid C ABI creation still works
    OpenLBMConfig ok_cfg;
    openlbm_default_config(&ok_cfg, 10, 5);
    OpenLBMHandle* h = openlbm_create(&ok_cfg);
    check(h != nullptr, "openlbm_create T10L5 succeeds");
    if (h) {
        check(openlbm_get_nmodes(h) == 121, "T10 nmodes == 121");
        check(openlbm_get_state_size(h) == 16 * 121, "T10L5 state_size == 16*121");
        openlbm_destroy(h);
    }

    // Legacy v0.1 C ABI with explicit legal nlon=18 and auto nlat=0 must produce even nlat=10
    OpenLBMConfig nlon18_cfg;
    openlbm_default_config(&nlon18_cfg, 5, 2);
    nlon18_cfg.nlat = 0;
    nlon18_cfg.nlon = 18;
    OpenLBMHandle* h18 = openlbm_create(&nlon18_cfg);
    check(h18 != nullptr, "openlbm_create T5 explicit nlon=18 succeeds");
    if (h18) {
        check(openlbm_get_nlat(h18) == 10, "openlbm_create T5 nlon=18 auto nlat == 10 (even)");
        check(openlbm_get_nlon(h18) == 18, "openlbm_create T5 nlon=18 preserves nlon == 18");
        openlbm_destroy(h18);
    }
}

} // namespace

int main() {
    test_checked_mul();
    test_valid_scientific_configs();
    test_overflow_and_bounds();
    test_c_api();

    if (g_failures > 0) {
        std::cerr << g_failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "All C++ grid dimension validation tests passed.\n";
    return 0;
}
