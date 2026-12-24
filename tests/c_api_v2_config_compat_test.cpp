#include <cstddef>
#include <cstring>
#include <iostream>
#include <string>

#include "openlbm/c_api.hpp"

// Simulate a v2 caller compiled against PR #34's OpenLBMConfigV2 layout
// (ending at vertical_scheme, before allow_aliased_grid occupies the 4-byte tail slot).
struct PR34CompatConfigV2 {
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
    const double* sigma_half;
    int vertical_scheme;
};

static_assert(
    sizeof(void*) != 8 || sizeof(size_t) != 8 || sizeof(int) != 4 || sizeof(double) != 8 ||
        (sizeof(OpenLBMConfigV2) == 160 &&
         sizeof(PR34CompatConfigV2) == sizeof(OpenLBMConfigV2) &&
         offsetof(OpenLBMConfigV2, sigma_half) == offsetof(PR34CompatConfigV2, sigma_half) &&
         offsetof(OpenLBMConfigV2, vertical_scheme) == offsetof(PR34CompatConfigV2, vertical_scheme) &&
         offsetof(OpenLBMConfigV2, allow_aliased_grid) == 156),
    "Unified OpenLBMConfigV2 layout must match PR #34 field offsets and 160-byte size on 64-bit"
);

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
    // 1. Validate struct_size and nullptr checks on openlbm_default_config_v2
    CHECK(openlbm_default_config_v2(nullptr, sizeof(OpenLBMConfigV2), 3, 2) == -1);
    OpenLBMConfigV2 cfg2;
    CHECK(openlbm_default_config_v2(&cfg2, sizeof(OpenLBMConfigV2) - 1, 3, 2) == -1);
    CHECK(openlbm_default_config_v2(&cfg2, sizeof(OpenLBMConfigV2), 3, 2) == 0);
    CHECK(cfg2.struct_size == sizeof(OpenLBMConfigV2));
    CHECK(cfg2.abi_version == OPENLBM_CONFIG_V2_ABI_VERSION);
    CHECK(cfg2.sigma_half == nullptr);
    CHECK(cfg2.vertical_scheme == 0);
    CHECK(cfg2.allow_aliased_grid == 0);

    // 2. T3L2 4x8 is rejected by default under OpenLBMConfigV2
    cfg2.nlat = 4;
    cfg2.nlon = 8;
    cfg2.num_threads = 1;
    OpenLBMHandle* h_reject = openlbm_create_v2(&cfg2);
    CHECK(h_reject == nullptr);
    if (h_reject) openlbm_destroy(h_reject);
    const std::string err = openlbm_last_error(nullptr);
    CHECK(err.find("nlat >= 6") != std::string::npos);
    CHECK(err.find("nlon >= 16") != std::string::npos);

    // 3. Explicit opt-in via allow_aliased_grid = 1 succeeds
    cfg2.allow_aliased_grid = 1;
    OpenLBMHandle* h_ok = openlbm_create_v2(&cfg2);
    CHECK(h_ok != nullptr);
    if (h_ok) {
        CHECK(openlbm_get_truncation(h_ok) == 3);
        CHECK(openlbm_get_nlat(h_ok) == 4);
        CHECK(openlbm_get_nlon(h_ok) == 8);
        CHECK(openlbm_get_nlev(h_ok) == 2);
        openlbm_destroy(h_ok);
    }

    // 4. Unsupported PR #34 fields are explicitly rejected rather than silently ignored
    OpenLBMConfigV2 bad_sh = cfg2;
    const double dummy_sh[3] = {1.0, 0.5, 0.0};
    bad_sh.sigma_half = dummy_sh;
    CHECK(openlbm_create_v2(&bad_sh) == nullptr);
    CHECK(std::string(openlbm_last_error(nullptr)).find("sigma_half") != std::string::npos);

    OpenLBMConfigV2 bad_vs = cfg2;
    bad_vs.vertical_scheme = 1;
    CHECK(openlbm_create_v2(&bad_vs) == nullptr);
    CHECK(std::string(openlbm_last_error(nullptr)).find("vertical_scheme") != std::string::npos);

    // 5. Wrong struct_size or abi_version is rejected by openlbm_create_v2
    OpenLBMConfigV2 bad_size = cfg2;
    bad_size.struct_size = sizeof(OpenLBMConfigV2) - 4;
    CHECK(openlbm_create_v2(&bad_size) == nullptr);
    CHECK(std::string(openlbm_last_error(nullptr)).find("struct_size") != std::string::npos);

    OpenLBMConfigV2 bad_ver = cfg2;
    bad_ver.abi_version = OPENLBM_CONFIG_V2_ABI_VERSION + 1;
    CHECK(openlbm_create_v2(&bad_ver) == nullptr);
    CHECK(std::string(openlbm_last_error(nullptr)).find("abi_version") != std::string::npos);

    // 6. Existing PR #34-layout v2 caller (default quadratic grid, zero-initialized tail slot)
    PR34CompatConfigV2 pr34_cfg;
    std::memset(&pr34_cfg, 0xCC, sizeof(pr34_cfg));
    CHECK(
        openlbm_default_config_v2(
            reinterpret_cast<OpenLBMConfigV2*>(&pr34_cfg), sizeof(pr34_cfg), 5, 2
        ) == 0
    );
    CHECK(pr34_cfg.struct_size == sizeof(PR34CompatConfigV2));
    CHECK(pr34_cfg.abi_version == OPENLBM_CONFIG_V2_ABI_VERSION);
    CHECK(pr34_cfg.sigma_half == nullptr);
    CHECK(pr34_cfg.vertical_scheme == 0);
    pr34_cfg.num_threads = 1;
    OpenLBMHandle* h_pr34 = openlbm_create_v2(reinterpret_cast<const OpenLBMConfigV2*>(&pr34_cfg));
    CHECK(h_pr34 != nullptr);
    if (h_pr34) {
        CHECK(openlbm_get_truncation(h_pr34) == 5);
        CHECK(openlbm_get_nlev(h_pr34) == 2);
        openlbm_destroy(h_pr34);
    }

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }
    std::cout << "All C API v2 config compatibility tests passed.\n";
    return 0;
}
