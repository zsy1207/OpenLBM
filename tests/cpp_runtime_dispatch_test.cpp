#include "cpu_dispatch.hpp"
#include "openlbm/c_api.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL at line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

openlbm::detail::CpuIdSnapshot make_full_haswell_snapshot() {
    openlbm::detail::CpuIdSnapshot snap{};
    snap.max_leaf = 7u;
    snap.leaf1_ecx = (1u << 0) |   // SSE3
                     (1u << 9) |   // SSSE3
                     (1u << 12) |  // FMA
                     (1u << 19) |  // SSE4.1
                     (1u << 20) |  // SSE4.2
                     (1u << 22) |  // MOVBE
                     (1u << 23) |  // POPCNT
                     (1u << 26) |  // XSAVE
                     (1u << 27) |  // OSXSAVE
                     (1u << 28) |  // AVX
                     (1u << 29);   // F16C
    snap.leaf7_ebx = (1u << 3) |   // BMI1
                     (1u << 5) |   // AVX2
                     (1u << 8);    // BMI2
    snap.max_ext_leaf = 0x80000001u;
    snap.ext_leaf1_ecx = (1u << 5);  // LZCNT / ABM
    snap.xcr0 = 0x6ULL;              // XMM + YMM
    return snap;
}

void test_cpuid_feature_gating() {
    using openlbm::detail::CpuIdSnapshot;
    using openlbm::detail::supports_avx2_fma_from_cpuid;

    const CpuIdSnapshot full = make_full_haswell_snapshot();
    CHECK(supports_avx2_fma_from_cpuid(full, false));
    CHECK(supports_avx2_fma_from_cpuid(full, true));

    // Missing leaf 7 support
    {
        CpuIdSnapshot s = full;
        s.max_leaf = 6u;
        CHECK(!supports_avx2_fma_from_cpuid(s, false));
        CHECK(!supports_avx2_fma_from_cpuid(s, true));
    }

    // Missing any base compiler-implied leaf 1 ECX feature bit:
    // SSE3(0), SSSE3(9), FMA(12), SSE4.1(19), SSE4.2(20), POPCNT(23),
    // XSAVE(26), OSXSAVE(27), AVX(28).
    for (unsigned int bit : {0u, 9u, 12u, 19u, 20u, 23u, 26u, 27u, 28u}) {
        CpuIdSnapshot s = full;
        s.leaf1_ecx &= ~(1u << bit);
        CHECK(!supports_avx2_fma_from_cpuid(s, false));
        CHECK(!supports_avx2_fma_from_cpuid(s, true));
    }

    // Missing AVX2 bit in leaf 7 EBX
    {
        CpuIdSnapshot s = full;
        s.leaf7_ebx &= ~(1u << 5);
        CHECK(!supports_avx2_fma_from_cpuid(s, false));
        CHECK(!supports_avx2_fma_from_cpuid(s, true));
    }

    // Missing XCR0 XMM or YMM state bits
    for (std::uint64_t bad_xcr0 : {0x0ULL, 0x2ULL, 0x4ULL}) {
        CpuIdSnapshot s = full;
        s.xcr0 = bad_xcr0;
        CHECK(!supports_avx2_fma_from_cpuid(s, false));
        CHECK(!supports_avx2_fma_from_cpuid(s, true));
    }

    // Missing each MSVC /arch:AVX2 extra feature bit must be rejected when
    // require_msvc_avx2_extras=true, while GCC/Clang (-mavx2 -mfma) does not
    // require them.
    for (unsigned int bit : {22u, 29u}) {  // MOVBE, F16C
        CpuIdSnapshot s = full;
        s.leaf1_ecx &= ~(1u << bit);
        CHECK(supports_avx2_fma_from_cpuid(s, false));
        CHECK(!supports_avx2_fma_from_cpuid(s, true));
    }
    for (unsigned int bit : {3u, 8u}) {  // BMI1, BMI2
        CpuIdSnapshot s = full;
        s.leaf7_ebx &= ~(1u << bit);
        CHECK(supports_avx2_fma_from_cpuid(s, false));
        CHECK(!supports_avx2_fma_from_cpuid(s, true));
    }
    {  // Missing extended leaf 0x80000001
        CpuIdSnapshot s = full;
        s.max_ext_leaf = 0x80000000u;
        CHECK(supports_avx2_fma_from_cpuid(s, false));
        CHECK(!supports_avx2_fma_from_cpuid(s, true));
    }
    {  // Missing LZCNT / ABM bit
        CpuIdSnapshot s = full;
        s.ext_leaf1_ecx &= ~(1u << 5);
        CHECK(supports_avx2_fma_from_cpuid(s, false));
        CHECK(!supports_avx2_fma_from_cpuid(s, true));
    }
}

void test_end_to_end_execution() {
    OpenLBMConfig cfg{};
    openlbm_default_config(&cfg, 10, 5);
    cfg.num_threads = 1;

    OpenLBMHandle* handle = openlbm_create(&cfg);
    CHECK(handle != nullptr);
    if (!handle) return;

    const int nlat = openlbm_get_nlat(handle);
    const int nlon = openlbm_get_nlon(handle);
    const int nlev = openlbm_get_nlev(handle);
    const int nmodes = openlbm_get_nmodes(handle);
    const int state_size = openlbm_get_state_size(handle);
    CHECK(nlat > 0 && nlon > 0 && nlev == 5 && nmodes > 0 && state_size > 0);

    std::vector<double> lat_deg(static_cast<std::size_t>(nlat), 0.0);
    std::vector<double> lon_deg(static_cast<std::size_t>(nlon), 0.0);
    std::vector<double> sigma(static_cast<std::size_t>(nlev), 0.0);
    CHECK(openlbm_get_grid(handle, lat_deg.data(), lon_deg.data(), nullptr, sigma.data()) == 0);

    const std::size_t n2d = static_cast<std::size_t>(nlat) * static_cast<std::size_t>(nlon);
    const std::size_t n3d = static_cast<std::size_t>(nlev) * n2d;
    std::vector<double> u(n3d, 0.0), v(n3d, 0.0), temp(n3d, 0.0), ps(n2d, 101325.0);
    constexpr double kDeg2Rad = 3.14159265358979323846 / 180.0;
    for (int k = 0; k < nlev; ++k) {
        const double s = sigma[static_cast<std::size_t>(k)];
        const double jet = 25.0 * std::exp(-std::pow((s - 0.3) / 0.25, 2));
        for (int j = 0; j < nlat; ++j) {
            const double lat = lat_deg[static_cast<std::size_t>(j)] * kDeg2Rad;
            for (int i = 0; i < nlon; ++i) {
                const double lon = lon_deg[static_cast<std::size_t>(i)] * kDeg2Rad;
                const std::size_t idx = static_cast<std::size_t>(k) * n2d +
                                        static_cast<std::size_t>(j) * static_cast<std::size_t>(nlon) +
                                        static_cast<std::size_t>(i);
                u[idx] = jet * std::pow(std::sin(2.0 * lat), 2) * (1.0 + 0.1 * std::cos(2.0 * lon));
                v[idx] = 2.0 * std::sin(lat) * std::cos(lat) * std::sin(2.0 * lon);
                temp[idx] = 285.0 * std::pow(s, 0.19) - 15.0 * std::pow(std::sin(lat), 2);
            }
        }
    }
    CHECK(openlbm_set_basic_state_grid_ex(handle, u.data(), v.data(), temp.data(), ps.data(), 1) == 0);

    std::vector<double> f_spec(static_cast<std::size_t>(state_size), 0.0);
    std::vector<double> y_spec(static_cast<std::size_t>(state_size), 0.0);
    std::vector<double> x_spec(static_cast<std::size_t>(state_size), 0.0);
    for (int k = 0; k < nlev; ++k) {
        const std::size_t t_off = static_cast<std::size_t>(2 * nlev + k) * static_cast<std::size_t>(nmodes);
        f_spec[t_off + 2] = 1e-5 * std::sin(3.14159265358979323846 * sigma[static_cast<std::size_t>(k)]);
    }

    CHECK(openlbm_apply_operator(handle, f_spec.data(), y_spec.data()) == 0);
    double y_norm = 0.0;
    for (double val : y_spec) {
        CHECK(std::isfinite(val));
        y_norm += val * val;
    }
    CHECK(y_norm > 0.0);

    OpenLBMSolveInfoEx info{};
    info.struct_size = sizeof(OpenLBMSolveInfoEx);
    CHECK(openlbm_integrate_spec_ex(
        handle, nullptr, f_spec.data(), 1800.0, 5, OPENLBM_SCHEME_SEMI_IMPLICIT, x_spec.data(), &info
    ) == 0);
    CHECK(info.converged == 1);

    info = OpenLBMSolveInfoEx{};
    info.struct_size = sizeof(OpenLBMSolveInfoEx);
    CHECK(openlbm_solve_steady_spec_ex(
        handle, f_spec.data(), x_spec.data(), 1e-8, 120, 30, OPENLBM_SOLVER_GMRES, &info
    ) == 0);
    CHECK(info.pinned_converged == 1);
    CHECK(std::isfinite(info.rel_residual));

    openlbm_destroy(handle);
}

}  // namespace

int main(int argc, char** argv) {
    test_cpuid_feature_gating();

    const bool active_avx2 = openlbm::detail::use_avx2_fma();
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--expect=avx2") == 0) {
            CHECK(active_avx2);
        } else if (std::strcmp(argv[i], "--expect=baseline") == 0) {
            CHECK(!active_avx2);
        }
    }

    test_end_to_end_execution();
    return (g_failures == 0) ? 0 : 1;
}
