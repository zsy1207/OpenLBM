#include "openlbm/c_api.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

#define REQUIRE(cond)                                                                              \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "Assertion failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

// ---------------------------------------------------------------------------
// Simulated supported caller headers
// ---------------------------------------------------------------------------

// 1. Standalone v0.1 OpenLBMConfig header (exact main layout, 128 bytes on LP64)
struct LegacyV1Config {
    int truncation;
    int nlat;
    int nlon;
    int nlev;
    const double* sigma;

    double radius;
    double omega;
    double gravity;
    double r_gas;
    double cp;
    double p_ref;

    int hdiff_order;
    double hdiff_efold_sec;
    const double* rayleigh_vor;
    const double* rayleigh_div;
    const double* newtonian_T;
    double pi_damping;

    int num_threads;
};

static_assert(sizeof(LegacyV1Config) == sizeof(OpenLBMConfig),
              "LegacyV1Config must match OpenLBMConfig size");

// 2. Minimal base V2 prefix header (ends at num_threads, omits extension fields)
struct V2BasePrefixConfig {
    size_t struct_size;
    uint32_t abi_version;
    int truncation;
    int nlat;
    int nlon;
    int nlev;
    const double* sigma;

    double radius;
    double omega;
    double gravity;
    double r_gas;
    double cp;
    double p_ref;

    int hdiff_order;
    double hdiff_efold_sec;
    const double* rayleigh_vor;
    const double* rayleigh_div;
    const double* newtonian_T;
    double pi_damping;

    int num_threads;
};

static_assert(sizeof(V2BasePrefixConfig) >= OPENLBM_CONFIG_V2_MIN_SIZE &&
                  sizeof(V2BasePrefixConfig) < sizeof(OpenLBMConfigV2),
              "V2BasePrefixConfig must be a valid smaller prefix of OpenLBMConfigV2");

// 3. Future extended V2 header (appends new fields after allow_aliased_grid)
struct V2FutureExtendedConfig {
    OpenLBMConfigV2 base;
    int future_flag;
    double future_param;
};

static_assert(sizeof(V2FutureExtendedConfig) > sizeof(OpenLBMConfigV2),
              "V2FutureExtendedConfig must be strictly larger than OpenLBMConfigV2");

void test_v1_header_caller() {
    // Poison buffer with 0xAA to verify openlbm_create never reads past v0.1 layout
    struct GuardedV1 {
        LegacyV1Config cfg;
        unsigned char canary[16];
    } guarded;
    std::memset(&guarded, 0xAA, sizeof(guarded));

    openlbm_default_config(reinterpret_cast<OpenLBMConfig*>(&guarded.cfg), 7, 20);
    for (unsigned char b : guarded.canary) {
        REQUIRE(b == 0xAA);
    }

    OpenLBMHandle* h = openlbm_create(reinterpret_cast<const OpenLBMConfig*>(&guarded.cfg));
    REQUIRE(h != nullptr);
    REQUIRE(openlbm_get_truncation(h) == 7);
    REQUIRE(openlbm_get_nlev(h) == 20);

    // v0.1 openlbm_create must preserve legacy midpoint discretization (dsigma[-1] != 0.02)
    std::vector<double> dsigma(20, 0.0);
    REQUIRE(openlbm_get_vertical_grid(h, nullptr, dsigma.data(), nullptr, nullptr) == 0);
    REQUIRE(std::abs(dsigma[19] - 0.02) > 1e-3);

    openlbm_destroy(h);
}

void test_v2_base_prefix_header_caller() {
    // Place canary bytes immediately after V2BasePrefixConfig to verify
    // openlbm_default_config_v2 does not write past caller's struct_size.
    struct GuardedBaseV2 {
        V2BasePrefixConfig cfg;
        unsigned char canary[32];
    } guarded;
    std::memset(&guarded, 0x5A, sizeof(guarded));

    const int rc = openlbm_default_config_v2(reinterpret_cast<OpenLBMConfigV2*>(&guarded.cfg),
                                             sizeof(V2BasePrefixConfig), 7, 20);
    REQUIRE(rc == 0);
    REQUIRE(guarded.cfg.struct_size == sizeof(V2BasePrefixConfig));
    REQUIRE(guarded.cfg.abi_version == OPENLBM_CONFIG_V2_ABI_VERSION);
    for (unsigned char b : guarded.canary) {
        REQUIRE(b == 0x5A);
    }

    // Creating from the smaller prefix struct must succeed and default to Simmons-Burridge L20
    OpenLBMHandle* h = openlbm_create_v2(reinterpret_cast<const OpenLBMConfigV2*>(&guarded.cfg));
    REQUIRE(h != nullptr);
    std::vector<double> dsigma(20, 0.0);
    REQUIRE(openlbm_get_vertical_grid(h, nullptr, dsigma.data(), nullptr, nullptr) == 0);
    REQUIRE(std::abs(dsigma[19] - 0.02) < 1e-12);

    openlbm_destroy(h);
}

void test_v2_current_unified_header_caller() {
    OpenLBMConfigV2 cfg;
    std::memset(&cfg, 0xCC, sizeof(cfg));
    REQUIRE(openlbm_default_config_v2(&cfg, sizeof(cfg), 7, 20) == 0);
    REQUIRE(cfg.struct_size == sizeof(OpenLBMConfigV2));
    REQUIRE(cfg.abi_version == OPENLBM_CONFIG_V2_ABI_VERSION);
    REQUIRE(cfg.sigma_half == nullptr);
    REQUIRE(cfg.vertical_scheme == OPENLBM_VERTICAL_SIMMONS_BURRIDGE);
    REQUIRE(cfg.allow_aliased_grid == 0);

    // Default Simmons-Burridge L20
    OpenLBMHandle* h_sb = openlbm_create_v2(&cfg);
    REQUIRE(h_sb != nullptr);
    std::vector<double> dsigma_sb(20, 0.0);
    REQUIRE(openlbm_get_vertical_grid(h_sb, nullptr, dsigma_sb.data(), nullptr, nullptr) == 0);
    REQUIRE(std::abs(dsigma_sb[19] - 0.02) < 1e-12);
    openlbm_destroy(h_sb);

    // Explicit legacy midpoint + allow_aliased_grid flag accepted in unified layout
    cfg.vertical_scheme = OPENLBM_VERTICAL_LEGACY_MIDPOINT;
    cfg.allow_aliased_grid = 1;
    OpenLBMHandle* h_leg = openlbm_create_v2(&cfg);
    REQUIRE(h_leg != nullptr);
    std::vector<double> dsigma_leg(20, 0.0);
    REQUIRE(openlbm_get_vertical_grid(h_leg, nullptr, dsigma_leg.data(), nullptr, nullptr) == 0);
    REQUIRE(std::abs(dsigma_leg[19] - 0.02) > 1e-3);
    openlbm_destroy(h_leg);

    // Custom sigma_half
    const double sigma3[3] = {0.85, 0.50, 0.15};
    const double sh3[4] = {1.0, 0.70, 0.30, 0.0};
    OpenLBMConfigV2 cfg_custom;
    REQUIRE(openlbm_default_config_v2(&cfg_custom, sizeof(cfg_custom), 7, 3) == 0);
    cfg_custom.sigma = sigma3;
    cfg_custom.sigma_half = sh3;
    OpenLBMHandle* h_custom = openlbm_create_v2(&cfg_custom);
    REQUIRE(h_custom != nullptr);
    std::vector<double> sh_out(4, 0.0);
    REQUIRE(openlbm_get_vertical_grid(h_custom, sh_out.data(), nullptr, nullptr, nullptr) == 0);
    for (int i = 0; i < 4; ++i) {
        REQUIRE(std::abs(sh_out[static_cast<std::size_t>(i)] - sh3[i]) < 1e-12);
    }
    openlbm_destroy(h_custom);
}

void test_v2_future_extended_header_caller() {
    V2FutureExtendedConfig future_cfg;
    std::memset(&future_cfg, 0xFF, sizeof(future_cfg));

    // openlbm_default_config_v2 must zero the entire larger buffer and preserve caller struct_size
    const int rc = openlbm_default_config_v2(reinterpret_cast<OpenLBMConfigV2*>(&future_cfg),
                                             sizeof(V2FutureExtendedConfig), 7, 20);
    REQUIRE(rc == 0);
    REQUIRE(future_cfg.base.struct_size == sizeof(V2FutureExtendedConfig));
    REQUIRE(future_cfg.base.abi_version == OPENLBM_CONFIG_V2_ABI_VERSION);
    REQUIRE(future_cfg.future_flag == 0);
    REQUIRE(future_cfg.future_param == 0.0);

    // Zero-valued unknown trailing fields are accepted for forward compatibility
    OpenLBMHandle* h_ok = openlbm_create_v2(reinterpret_cast<const OpenLBMConfigV2*>(&future_cfg));
    REQUIRE(h_ok != nullptr);
    openlbm_destroy(h_ok);

    // Non-zero unknown trailing field must be rejected rather than silently ignored
    future_cfg.future_flag = 1;
    OpenLBMHandle* h_bad = openlbm_create_v2(reinterpret_cast<const OpenLBMConfigV2*>(&future_cfg));
    REQUIRE(h_bad == nullptr);
    const std::string err = openlbm_last_error(nullptr);
    REQUIRE(err.find("trailing") != std::string::npos);
}

void test_v2_invalid_size_and_abi_version() {
    OpenLBMConfigV2 cfg;
    REQUIRE(openlbm_default_config_v2(&cfg, OPENLBM_CONFIG_V2_MIN_SIZE - 1, 7, 5) == -1);
    REQUIRE(openlbm_default_config_v2(&cfg, 0, 7, 5) == -1);

    REQUIRE(openlbm_default_config_v2(&cfg, sizeof(cfg), 7, 5) == 0);
    cfg.struct_size = OPENLBM_CONFIG_V2_MIN_SIZE - 1;
    REQUIRE(openlbm_create_v2(&cfg) == nullptr);

    REQUIRE(openlbm_default_config_v2(&cfg, sizeof(cfg), 7, 5) == 0);
    cfg.abi_version = 999u;
    REQUIRE(openlbm_create_v2(&cfg) == nullptr);
}

} // namespace

int main() {
    test_v1_header_caller();
    test_v2_base_prefix_header_caller();
    test_v2_current_unified_header_caller();
    test_v2_future_extended_header_caller();
    test_v2_invalid_size_and_abi_version();
    return 0;
}
