#include <cstddef>
#include <cstring>
#include <iostream>
#include <string>

#include "openlbm/c_api.hpp"

// Simulate a minimal base V2 caller ending at num_threads (OPENLBM_CONFIG_V2_MIN_SIZE).
struct MinPrefixConfigV2 {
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

// Simulate a future append-only V2 caller with extra trailing fields.
struct FutureExtendedConfigV2 {
    OpenLBMConfigV2 base;
    int future_flag;
    double future_param;
};

static_assert(
    sizeof(MinPrefixConfigV2) >= OPENLBM_CONFIG_V2_MIN_SIZE,
    "MinPrefixConfigV2 must be at least OPENLBM_CONFIG_V2_MIN_SIZE"
);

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
    // 1. Validate struct_size (< OPENLBM_CONFIG_V2_MIN_SIZE) and nullptr checks on openlbm_default_config_v2
    CHECK(openlbm_default_config_v2(nullptr, sizeof(OpenLBMConfigV2), 3, 2) == -1);
    OpenLBMConfigV2 cfg2;
    CHECK(openlbm_default_config_v2(&cfg2, OPENLBM_CONFIG_V2_MIN_SIZE - 1, 3, 2) == -1);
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

    // 4. Valid PR #34 fields are accepted; invalid sigma_half / vertical_scheme are rejected
    OpenLBMConfigV2 valid_v2 = cfg2;
    const double valid_sh[3] = {1.0, 0.5, 0.0};
    valid_v2.sigma_half = valid_sh;
    valid_v2.vertical_scheme = OPENLBM_VERTICAL_LEGACY_MIDPOINT;
    OpenLBMHandle* h_v2_leg = openlbm_create_v2(&valid_v2);
    CHECK(h_v2_leg != nullptr);
    if (h_v2_leg) openlbm_destroy(h_v2_leg);

    OpenLBMConfigV2 bad_sh = cfg2;
    const double invalid_sh[3] = {1.0, 0.99, 0.0};  // fails to bracket default L2 sigma
    bad_sh.sigma_half = invalid_sh;
    CHECK(openlbm_create_v2(&bad_sh) == nullptr);
    CHECK(std::string(openlbm_last_error(nullptr)).find("sigma_half") != std::string::npos);

    OpenLBMConfigV2 bad_vs = cfg2;
    bad_vs.vertical_scheme = 99;
    CHECK(openlbm_create_v2(&bad_vs) == nullptr);
    CHECK(std::string(openlbm_last_error(nullptr)).find("vertical_scheme") != std::string::npos);

    // 5. Too-small struct_size (< OPENLBM_CONFIG_V2_MIN_SIZE) or wrong abi_version is rejected
    OpenLBMConfigV2 bad_size = cfg2;
    bad_size.struct_size = OPENLBM_CONFIG_V2_MIN_SIZE - 1;
    CHECK(openlbm_create_v2(&bad_size) == nullptr);
    CHECK(std::string(openlbm_last_error(nullptr)).find("struct_size") != std::string::npos);

    OpenLBMConfigV2 bad_ver = cfg2;
    bad_ver.abi_version = OPENLBM_CONFIG_V2_ABI_VERSION + 1;
    CHECK(openlbm_create_v2(&bad_ver) == nullptr);
    CHECK(std::string(openlbm_last_error(nullptr)).find("abi_version") != std::string::npos);

    // 6. Minimal base V2 prefix caller (ending at num_threads): omitted trailing fields default to 0
    MinPrefixConfigV2 min_cfg;
    std::memset(&min_cfg, 0xDD, sizeof(min_cfg));
    CHECK(
        openlbm_default_config_v2(
            reinterpret_cast<OpenLBMConfigV2*>(&min_cfg), sizeof(min_cfg), 5, 2
        ) == 0
    );
    CHECK(min_cfg.struct_size == sizeof(MinPrefixConfigV2));
    CHECK(min_cfg.abi_version == OPENLBM_CONFIG_V2_ABI_VERSION);
    min_cfg.num_threads = 1;
    OpenLBMHandle* h_min = openlbm_create_v2(reinterpret_cast<const OpenLBMConfigV2*>(&min_cfg));
    CHECK(h_min != nullptr);
    if (h_min) {
        CHECK(openlbm_get_truncation(h_min) == 5);
        CHECK(openlbm_get_nlev(h_min) == 2);
        openlbm_destroy(h_min);
    }
    // Omitted allow_aliased_grid defaults to 0 (quadratic enforcement preserved)
    min_cfg.truncation = 3;
    min_cfg.nlat = 4;
    min_cfg.nlon = 8;
    CHECK(openlbm_create_v2(reinterpret_cast<const OpenLBMConfigV2*>(&min_cfg)) == nullptr);

    // 7. Existing PR #34-layout v2 caller (default quadratic grid, zero-initialized tail slot)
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

    // 8. Future extended V2 struct: zero trailing bytes accepted, non-zero trailing bytes rejected
    FutureExtendedConfigV2 fut_cfg;
    std::memset(&fut_cfg, 0xEE, sizeof(fut_cfg));
    CHECK(
        openlbm_default_config_v2(
            reinterpret_cast<OpenLBMConfigV2*>(&fut_cfg), sizeof(fut_cfg), 5, 2
        ) == 0
    );
    CHECK(fut_cfg.base.struct_size == sizeof(FutureExtendedConfigV2));
    CHECK(fut_cfg.future_flag == 0);
    CHECK(fut_cfg.future_param == 0.0);
    fut_cfg.base.num_threads = 1;
    OpenLBMHandle* h_fut = openlbm_create_v2(reinterpret_cast<const OpenLBMConfigV2*>(&fut_cfg));
    CHECK(h_fut != nullptr);
    if (h_fut) {
        CHECK(openlbm_get_truncation(h_fut) == 5);
        openlbm_destroy(h_fut);
    }

    fut_cfg.future_flag = 1;
    CHECK(openlbm_create_v2(reinterpret_cast<const OpenLBMConfigV2*>(&fut_cfg)) == nullptr);
    CHECK(
        std::string(openlbm_last_error(nullptr)).find("non-zero trailing fields") !=
        std::string::npos
    );

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }
    std::cout << "All C API v2 config compatibility tests passed.\n";
    return 0;
}
