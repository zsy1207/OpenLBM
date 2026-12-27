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

// 1. Standalone v0.1 OpenLBMConfig header (exact v0.1 layout, 128 bytes on LP64)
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
              "LegacyV1Config must match frozen v0.1 OpenLBMConfig size");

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

// 3. Coordinated #34/#35 V2 prefix header (ends at allow_aliased_grid, omits hdiff_momentum_mode)
struct V2Coord160Config {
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
    int allow_aliased_grid;
};

static_assert(sizeof(V2Coord160Config) >= OPENLBM_CONFIG_V2_MIN_SIZE &&
                  sizeof(V2Coord160Config) < sizeof(OpenLBMConfigV2),
              "V2Coord160Config must be a valid smaller prefix of OpenLBMConfigV2");

// 3b. Pre-grid_sizing_mode V2 prefix header (ends at hdiff_momentum_mode, 168 bytes on LP64)
struct V2Hdiff168Config {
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
    int allow_aliased_grid;
    int hdiff_momentum_mode;
};

static_assert(sizeof(V2Hdiff168Config) >= OPENLBM_CONFIG_V2_MIN_SIZE &&
                  sizeof(V2Hdiff168Config) < sizeof(OpenLBMConfigV2),
              "V2Hdiff168Config must be a valid smaller prefix of OpenLBMConfigV2");

// 4. Future extended V2 header (appends new fields after hdiff_momentum_mode)
struct V2FutureExtendedConfig {
    OpenLBMConfigV2 base;
    int future_flag;
    double future_param;
};

static_assert(sizeof(V2FutureExtendedConfig) > sizeof(OpenLBMConfigV2),
              "V2FutureExtendedConfig must be strictly larger than OpenLBMConfigV2");

// Measure diagonal damping rate -(L(e_idx))[idx] on a resting T=1, L=2 handle
// with zero Rayleigh/Newtonian damping for (m=0, n=1) vor, div, and T.
void measure_t1_n1_rates(OpenLBMHandle* h, double* out_vor_rate, double* out_div_rate,
                         double* out_T_rate) {
    const int nlev = openlbm_get_nlev(h);
    const int nmodes = openlbm_get_nmodes(h);
    const int state_size = openlbm_get_state_size(h);
    REQUIRE(nlev == 2);
    REQUIRE(nmodes == 4);

    const std::size_t vor_idx = 1; // level 0, (m=0, n=1)
    const std::size_t div_idx = static_cast<std::size_t>(nlev * nmodes) + 1;
    const std::size_t T_idx = static_cast<std::size_t>(2 * nlev * nmodes) + 1;

    std::vector<double> x(static_cast<std::size_t>(state_size), 0.0);
    std::vector<double> y(static_cast<std::size_t>(state_size), 0.0);

    x[vor_idx] = 1.0;
    REQUIRE(openlbm_apply_operator(h, x.data(), y.data()) == 0);
    *out_vor_rate = -y[vor_idx];
    x[vor_idx] = 0.0;

    x[div_idx] = 1.0;
    REQUIRE(openlbm_apply_operator(h, x.data(), y.data()) == 0);
    *out_div_rate = -y[div_idx];
    x[div_idx] = 0.0;

    x[T_idx] = 1.0;
    REQUIRE(openlbm_apply_operator(h, x.data(), y.data()) == 0);
    *out_T_rate = -y[T_idx];
}

void test_v1_header_caller_with_nonzero_tail_padding() {
    const double zeros[2] = {0.0, 0.0};
    const double efold_sec = 86400.0;
    const double expected_rate = 1.0 / efold_sec;

    // 1. T=1, L=2 with explicitly poisoned nonzero tail padding and trailing canary bytes
    {
        struct GuardedV1 {
            LegacyV1Config cfg;
            unsigned char canary[16];
        } guarded;
        std::memset(&guarded, 0xAA, sizeof(guarded));

        openlbm_default_config(reinterpret_cast<OpenLBMConfig*>(&guarded.cfg), 1, 2);
        for (unsigned char b : guarded.canary) {
            REQUIRE(b == 0xAA);
        }

        guarded.cfg.hdiff_order = 2;
        guarded.cfg.hdiff_efold_sec = efold_sec;
        guarded.cfg.rayleigh_vor = zeros;
        guarded.cfg.rayleigh_div = zeros;
        guarded.cfg.newtonian_T = zeros;
        guarded.cfg.pi_damping = 0.0;

        // Explicitly poison tail padding bytes inside LegacyV1Config (e.g. bytes [124..128) on
        // LP64)
        const std::size_t pad_start = offsetof(LegacyV1Config, num_threads) + sizeof(int);
        auto* raw_cfg = reinterpret_cast<unsigned char*>(&guarded.cfg);
        for (std::size_t i = pad_start; i < sizeof(LegacyV1Config); ++i) {
            raw_cfg[i] = 0xAA;
        }

        OpenLBMHandle* h = openlbm_create(reinterpret_cast<const OpenLBMConfig*>(&guarded.cfg));
        REQUIRE(h != nullptr);
        REQUIRE(openlbm_get_hdiff_momentum_mode(nullptr) == -1);
        REQUIRE(openlbm_get_hdiff_momentum_mode(h) == OPENLBM_HDIFF_MOMENTUM_LEGACY);
        for (unsigned char b : guarded.canary) {
            REQUIRE(b == 0xAA);
        }

        // Frozen v0.1 openlbm_create must preserve legacy v0.1 unshifted momentum hyper-diffusion
        double vor_rate = 0.0;
        double div_rate = 0.0;
        double T_rate = 0.0;
        measure_t1_n1_rates(h, &vor_rate, &div_rate, &T_rate);
        REQUIRE(std::abs(vor_rate - expected_rate) < 1e-15);
        REQUIRE(std::abs(div_rate - expected_rate) < 1e-15);
        REQUIRE(std::abs(T_rate - expected_rate) < 1e-15);

        openlbm_destroy(h);
    }

    // 2. T=7, L=20: v0.1 openlbm_create must also preserve legacy midpoint vertical discretization
    {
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

        std::vector<double> dsigma(20, 0.0);
        REQUIRE(openlbm_get_vertical_grid(h, nullptr, dsigma.data(), nullptr, nullptr) == 0);
        REQUIRE(std::abs(dsigma[19] - 0.02) > 1e-3);

        openlbm_destroy(h);
    }
}

void test_v2_base_prefix_header_caller() {
    const double zeros[2] = {0.0, 0.0};
    const double efold_sec = 86400.0;
    const double expected_rate = 1.0 / efold_sec;

    // 1. Minimal base V2 prefix (hdiff_momentum_mode absent) defaults to LEGACY momentum
    // hyper-diffusion
    {
        struct GuardedBaseV2 {
            V2BasePrefixConfig cfg;
            unsigned char canary[32];
        } guarded;
        std::memset(&guarded, 0x5A, sizeof(guarded));

        const int rc = openlbm_default_config_v2(reinterpret_cast<OpenLBMConfigV2*>(&guarded.cfg),
                                                 sizeof(V2BasePrefixConfig), 1, 2);
        REQUIRE(rc == 0);
        REQUIRE(guarded.cfg.struct_size == sizeof(V2BasePrefixConfig));
        REQUIRE(guarded.cfg.abi_version == OPENLBM_CONFIG_V2_ABI_VERSION);
        for (unsigned char b : guarded.canary) {
            REQUIRE(b == 0x5A);
        }

        guarded.cfg.hdiff_order = 2;
        guarded.cfg.hdiff_efold_sec = efold_sec;
        guarded.cfg.rayleigh_vor = zeros;
        guarded.cfg.rayleigh_div = zeros;
        guarded.cfg.newtonian_T = zeros;

        OpenLBMHandle* h =
            openlbm_create_v2(reinterpret_cast<const OpenLBMConfigV2*>(&guarded.cfg));
        REQUIRE(h != nullptr);
        REQUIRE(openlbm_get_hdiff_momentum_mode(h) == OPENLBM_HDIFF_MOMENTUM_LEGACY);

        double vor_rate = 0.0;
        double div_rate = 0.0;
        double T_rate = 0.0;
        measure_t1_n1_rates(h, &vor_rate, &div_rate, &T_rate);
        REQUIRE(std::abs(vor_rate - expected_rate) < 1e-15);
        REQUIRE(std::abs(div_rate - expected_rate) < 1e-15);
        REQUIRE(std::abs(T_rate - expected_rate) < 1e-15);

        openlbm_destroy(h);
    }

    // 2. Minimal base V2 prefix also defaults to Simmons-Burridge L20 vertical discretization
    {
        struct GuardedBaseV2 {
            V2BasePrefixConfig cfg;
            unsigned char canary[32];
        } guarded;
        std::memset(&guarded, 0x5A, sizeof(guarded));

        const int rc = openlbm_default_config_v2(reinterpret_cast<OpenLBMConfigV2*>(&guarded.cfg),
                                                 sizeof(V2BasePrefixConfig), 7, 20);
        REQUIRE(rc == 0);
        for (unsigned char b : guarded.canary) {
            REQUIRE(b == 0x5A);
        }

        OpenLBMHandle* h =
            openlbm_create_v2(reinterpret_cast<const OpenLBMConfigV2*>(&guarded.cfg));
        REQUIRE(h != nullptr);
        std::vector<double> dsigma(20, 0.0);
        REQUIRE(openlbm_get_vertical_grid(h, nullptr, dsigma.data(), nullptr, nullptr) == 0);
        REQUIRE(std::abs(dsigma[19] - 0.02) < 1e-12);

        openlbm_destroy(h);
    }
}

void test_v2_coord160_prefix_header_caller() {
    const double zeros[2] = {0.0, 0.0};
    const double efold_sec = 86400.0;
    const double expected_rate = 1.0 / efold_sec;

    struct GuardedCoord160V2 {
        V2Coord160Config cfg;
        unsigned char canary[16];
    } guarded;
    std::memset(&guarded, 0x3C, sizeof(guarded));

    const int rc = openlbm_default_config_v2(reinterpret_cast<OpenLBMConfigV2*>(&guarded.cfg),
                                             sizeof(V2Coord160Config), 1, 2);
    REQUIRE(rc == 0);
    REQUIRE(guarded.cfg.struct_size == sizeof(V2Coord160Config));
    REQUIRE(guarded.cfg.sigma_half == nullptr);
    REQUIRE(guarded.cfg.vertical_scheme == OPENLBM_VERTICAL_SIMMONS_BURRIDGE);
    REQUIRE(guarded.cfg.allow_aliased_grid == 0);
    for (unsigned char b : guarded.canary) {
        REQUIRE(b == 0x3C);
    }

    guarded.cfg.hdiff_order = 2;
    guarded.cfg.hdiff_efold_sec = efold_sec;
    guarded.cfg.rayleigh_vor = zeros;
    guarded.cfg.rayleigh_div = zeros;
    guarded.cfg.newtonian_T = zeros;

    // Already-compiled #34 160-byte V2 client has no hdiff_momentum_mode field:
    // absent mode must default to OPENLBM_HDIFF_MOMENTUM_LEGACY so replacing the
    // native library never silently changes scientific results.
    OpenLBMHandle* h = openlbm_create_v2(reinterpret_cast<const OpenLBMConfigV2*>(&guarded.cfg));
    REQUIRE(h != nullptr);
    REQUIRE(openlbm_get_hdiff_momentum_mode(h) == OPENLBM_HDIFF_MOMENTUM_LEGACY);

    double vor_rate = 0.0;
    double div_rate = 0.0;
    double T_rate = 0.0;
    measure_t1_n1_rates(h, &vor_rate, &div_rate, &T_rate);
    REQUIRE(std::abs(vor_rate - expected_rate) < 1e-15);
    REQUIRE(std::abs(div_rate - expected_rate) < 1e-15);
    REQUIRE(std::abs(T_rate - expected_rate) < 1e-15);

    openlbm_destroy(h);
}

void test_v2_current_unified_header_caller() {
    const double zeros[2] = {0.0, 0.0};
    const double efold_sec = 86400.0;
    const double expected_rate = 1.0 / efold_sec;

    // 1. Momentum hyper-diffusion modes (SHIFTED default, LEGACY explicit, invalid rejected)
    {
        OpenLBMConfigV2 cfg;
        std::memset(&cfg, 0xCC, sizeof(cfg));
        REQUIRE(openlbm_default_config_v2(&cfg, sizeof(cfg), 1, 2) == 0);
        REQUIRE(cfg.struct_size == sizeof(OpenLBMConfigV2));
        REQUIRE(cfg.abi_version == OPENLBM_CONFIG_V2_ABI_VERSION);
        REQUIRE(cfg.sigma_half == nullptr);
        REQUIRE(cfg.vertical_scheme == OPENLBM_VERTICAL_SIMMONS_BURRIDGE);
        REQUIRE(cfg.allow_aliased_grid == 0);
        REQUIRE(cfg.hdiff_momentum_mode == OPENLBM_HDIFF_MOMENTUM_SHIFTED);

        cfg.hdiff_order = 2;
        cfg.hdiff_efold_sec = efold_sec;
        cfg.rayleigh_vor = zeros;
        cfg.rayleigh_div = zeros;
        cfg.newtonian_T = zeros;

        // Default SHIFTED mode
        OpenLBMHandle* h_shf = openlbm_create_v2(&cfg);
        REQUIRE(h_shf != nullptr);
        REQUIRE(openlbm_get_hdiff_momentum_mode(h_shf) == OPENLBM_HDIFF_MOMENTUM_SHIFTED);
        double vor_rate = 0.0;
        double div_rate = 0.0;
        double T_rate = 0.0;
        measure_t1_n1_rates(h_shf, &vor_rate, &div_rate, &T_rate);
        REQUIRE(std::abs(vor_rate) < 1e-15);
        REQUIRE(std::abs(div_rate) < 1e-15);
        REQUIRE(std::abs(T_rate - expected_rate) < 1e-15);
        openlbm_destroy(h_shf);

        // Explicit LEGACY mode
        cfg.hdiff_momentum_mode = OPENLBM_HDIFF_MOMENTUM_LEGACY;
        OpenLBMHandle* h_leg = openlbm_create_v2(&cfg);
        REQUIRE(h_leg != nullptr);
        REQUIRE(openlbm_get_hdiff_momentum_mode(h_leg) == OPENLBM_HDIFF_MOMENTUM_LEGACY);
        measure_t1_n1_rates(h_leg, &vor_rate, &div_rate, &T_rate);
        REQUIRE(std::abs(vor_rate - expected_rate) < 1e-15);
        REQUIRE(std::abs(div_rate - expected_rate) < 1e-15);
        REQUIRE(std::abs(T_rate - expected_rate) < 1e-15);
        openlbm_destroy(h_leg);

        // Historical normalization also preserves solid body rotation at T=1.
        cfg.hdiff_momentum_mode = OPENLBM_HDIFF_MOMENTUM_HISTORICAL_SHIFTED;
        OpenLBMHandle* h_hist = openlbm_create_v2(&cfg);
        REQUIRE(h_hist != nullptr);
        REQUIRE(openlbm_get_hdiff_momentum_mode(h_hist) ==
                OPENLBM_HDIFF_MOMENTUM_HISTORICAL_SHIFTED);
        measure_t1_n1_rates(h_hist, &vor_rate, &div_rate, &T_rate);
        REQUIRE(vor_rate == 0.0);
        REQUIRE(div_rate == 0.0);
        REQUIRE(std::abs(T_rate - expected_rate) < 1e-15);
        openlbm_destroy(h_hist);

        // Invalid hdiff_momentum_mode rejected
        cfg.hdiff_momentum_mode = 3;
        REQUIRE(openlbm_create_v2(&cfg) == nullptr);
        REQUIRE(std::string(openlbm_last_error(nullptr)).find("hdiff_momentum_mode") !=
                std::string::npos);
    }

    // 2. Vertical scheme modes (Simmons-Burridge L20, legacy midpoint, custom sigma_half, invalid
    // rejected)
    {
        OpenLBMConfigV2 cfg;
        std::memset(&cfg, 0xCC, sizeof(cfg));
        REQUIRE(openlbm_default_config_v2(&cfg, sizeof(cfg), 7, 20) == 0);
        REQUIRE(cfg.struct_size == sizeof(OpenLBMConfigV2));
        REQUIRE(cfg.abi_version == OPENLBM_CONFIG_V2_ABI_VERSION);
        REQUIRE(cfg.sigma_half == nullptr);
        REQUIRE(cfg.vertical_scheme == OPENLBM_VERTICAL_SIMMONS_BURRIDGE);
        REQUIRE(cfg.allow_aliased_grid == 0);
        REQUIRE(cfg.hdiff_momentum_mode == OPENLBM_HDIFF_MOMENTUM_SHIFTED);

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
        REQUIRE(openlbm_get_vertical_grid(h_leg, nullptr, dsigma_leg.data(), nullptr, nullptr) ==
                0);
        REQUIRE(std::abs(dsigma_leg[19] - 0.02) > 1e-3);
        openlbm_destroy(h_leg);

        // Invalid vertical_scheme rejected
        cfg.vertical_scheme = 99;
        REQUIRE(openlbm_create_v2(&cfg) == nullptr);
        REQUIRE(std::string(openlbm_last_error(nullptr)).find("vertical_scheme") !=
                std::string::npos);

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
    REQUIRE(openlbm_get_hdiff_momentum_mode(h_ok) == OPENLBM_HDIFF_MOMENTUM_SHIFTED);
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

    // Reserved allow_aliased_grid slot still enforces 0/1 range for ABI compatibility
    REQUIRE(openlbm_default_config_v2(&cfg, sizeof(cfg), 7, 5) == 0);
    cfg.allow_aliased_grid = 2;
    REQUIRE(openlbm_create_v2(&cfg) == nullptr);
    REQUIRE(std::string(openlbm_last_error(nullptr)).find("allow_aliased_grid") !=
            std::string::npos);
}

void test_invalid_solver_type_and_scheme_enums() {
    OpenLBMConfigV2 cfg;
    REQUIRE(openlbm_default_config_v2(&cfg, sizeof(cfg), 4, 2) == 0);
    OpenLBMHandle* h = openlbm_create_v2(&cfg);
    REQUIRE(h != nullptr);

    const std::size_t state_size = static_cast<std::size_t>(openlbm_get_state_size(h));
    std::vector<double> f_spec(state_size, 0.0);
    std::vector<double> x_spec(state_size, 0.0);
    OpenLBMSolveInfo info{};
    OpenLBMSolveInfoEx info_ex{};
    OpenLBMResidualDiagnostics diag{};

    const int bad_solvers[2] = {-1, 4};
    const int bad_enums[2] = {-1, 2};

    for (int bad_solver : bad_solvers) {
        auto check_solver_err = [h]() {
            const std::string err = openlbm_last_error(h);
            REQUIRE(!err.empty());
            REQUIRE(err.find("OPENLBM_SOLVER_GMRES") != std::string::npos);
            REQUIRE(err.find("OPENLBM_SOLVER_BICGSTAB") != std::string::npos);
            REQUIRE(err.find("OPENLBM_SOLVER_GMRES_LOWMEM") != std::string::npos);
            REQUIRE(err.find("OPENLBM_SOLVER_GCRODR") != std::string::npos);
        };

        REQUIRE(openlbm_solve_steady_spec(h, f_spec.data(), x_spec.data(), 1e-6, 10, 5, bad_solver,
                                          &info) == -1);
        check_solver_err();

        info_ex = OpenLBMSolveInfoEx{};
        info_ex.struct_size = sizeof(OpenLBMSolveInfoEx);
        REQUIRE(openlbm_solve_steady_spec_ex(h, f_spec.data(), x_spec.data(), 1e-6, 10, 5,
                                             bad_solver, &info_ex) == -1);
        check_solver_err();

        info_ex = OpenLBMSolveInfoEx{};
        info_ex.struct_size = sizeof(OpenLBMSolveInfoEx);
        REQUIRE(openlbm_solve_steady_spec_with_norm(h, f_spec.data(), x_spec.data(), 1e-6, 10, 5,
                                                    bad_solver, OPENLBM_NORM_ENERGY_SCALED,
                                                    &info_ex) == -1);
        check_solver_err();

        REQUIRE(openlbm_solve_steady_grid(h, nullptr, nullptr, nullptr, nullptr, 1, 1e-6, 10, 5,
                                          bad_solver, nullptr, nullptr, nullptr, nullptr, nullptr,
                                          nullptr, &info) == -1);
        check_solver_err();

        info_ex = OpenLBMSolveInfoEx{};
        info_ex.struct_size = sizeof(OpenLBMSolveInfoEx);
        REQUIRE(openlbm_solve_steady_grid_ex(h, nullptr, nullptr, nullptr, nullptr, 1, 1e-6, 10, 5,
                                             bad_solver, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, nullptr, &info_ex) == -1);
        check_solver_err();

        info_ex = OpenLBMSolveInfoEx{};
        info_ex.struct_size = sizeof(OpenLBMSolveInfoEx);
        REQUIRE(openlbm_solve_steady_grid_with_norm(h, nullptr, nullptr, nullptr, nullptr, 1, 1e-6,
                                                    10, 5, bad_solver, OPENLBM_NORM_ENERGY_SCALED,
                                                    nullptr, nullptr, nullptr, nullptr, nullptr,
                                                    nullptr, &info_ex, &diag) == -1);
        check_solver_err();
    }

    // Capability probe openlbm_supports_solver_type() advertises valid solver enums
    static_assert(OPENLBM_SOLVER_GMRES_LOWMEM == 2, "OPENLBM_SOLVER_GMRES_LOWMEM must be 2");
    static_assert(OPENLBM_SOLVER_GCRODR == 3, "OPENLBM_SOLVER_GCRODR must be 3");
    REQUIRE(openlbm_supports_solver_type(OPENLBM_SOLVER_GMRES) == 1);
    REQUIRE(openlbm_supports_solver_type(OPENLBM_SOLVER_BICGSTAB) == 1);
    REQUIRE(openlbm_supports_solver_type(OPENLBM_SOLVER_GMRES_LOWMEM) == 1);
    REQUIRE(openlbm_supports_solver_type(OPENLBM_SOLVER_GCRODR) == 1);
    REQUIRE(openlbm_supports_solver_type(-1) == 0);
    REQUIRE(openlbm_supports_solver_type(4) == 0);
    REQUIRE(openlbm_supports_solver_type(999) == 0);

    // Opt-in OPENLBM_SOLVER_GMRES_LOWMEM (2) and OPENLBM_SOLVER_GCRODR (3) are accepted by steady
    // solver C APIs
    for (int opt_solver : {OPENLBM_SOLVER_GMRES_LOWMEM, OPENLBM_SOLVER_GCRODR}) {
        REQUIRE(openlbm_solve_steady_spec(h, f_spec.data(), x_spec.data(), 1e-6, 10, 5, opt_solver,
                                          &info) == 0);
        info_ex = OpenLBMSolveInfoEx{};
        info_ex.struct_size = sizeof(OpenLBMSolveInfoEx);
        REQUIRE(openlbm_solve_steady_spec_with_norm(h, f_spec.data(), x_spec.data(), 1e-6, 10, 5,
                                                    opt_solver, OPENLBM_NORM_ENERGY_SCALED,
                                                    &info_ex) == 0);
    }

    const int step_counts[2] = {0, 1};
    for (int nsteps : step_counts) {
        for (int bad_scheme : bad_enums) {
            auto check_scheme_err = [h]() {
                const std::string err = openlbm_last_error(h);
                REQUIRE(!err.empty());
                REQUIRE(err.find("OPENLBM_SCHEME_SEMI_IMPLICIT") != std::string::npos);
                REQUIRE(err.find("OPENLBM_SCHEME_RK4") != std::string::npos);
            };

            REQUIRE(openlbm_integrate_spec(h, nullptr, f_spec.data(), 1800.0, nsteps, bad_scheme,
                                           x_spec.data(), &info) == -1);
            check_scheme_err();

            info_ex = OpenLBMSolveInfoEx{};
            info_ex.struct_size = sizeof(OpenLBMSolveInfoEx);
            REQUIRE(openlbm_integrate_spec_ex(h, nullptr, f_spec.data(), 1800.0, nsteps, bad_scheme,
                                              x_spec.data(), &info_ex) == -1);
            check_scheme_err();

            REQUIRE(openlbm_integrate_grid(h, nullptr, nullptr, nullptr, nullptr, 1, 1800.0, nsteps,
                                           bad_scheme, nullptr, nullptr, nullptr, nullptr, nullptr,
                                           nullptr, &info) == -1);
            check_scheme_err();

            info_ex = OpenLBMSolveInfoEx{};
            info_ex.struct_size = sizeof(OpenLBMSolveInfoEx);
            REQUIRE(openlbm_integrate_grid_ex(h, nullptr, nullptr, nullptr, nullptr, 1, 1800.0,
                                              nsteps, bad_scheme, nullptr, nullptr, nullptr,
                                              nullptr, nullptr, nullptr, &info_ex) == -1);
            check_scheme_err();
        }
    }

    openlbm_destroy(h);
}

void test_integrate_spec_null_info_and_aliasing() {
    REQUIRE(openlbm_integrate_skips_null_info() == 1);
    OpenLBMConfigV2 cfg{};
    REQUIRE(openlbm_default_config_v2(&cfg, sizeof(cfg), 5, 3) == 0);
    cfg.num_threads = 1;
    OpenLBMHandle* h = openlbm_create_v2(&cfg);
    REQUIRE(h != nullptr);

    const std::size_t N = static_cast<std::size_t>(openlbm_get_state_size(h));
    std::vector<double> x0(N, 0.0);
    std::vector<double> f_spec(N, 0.0);
    x0[1] = 1.0e-6;
    f_spec[2] = 2.0e-9;

    const int schemes[2] = {OPENLBM_SCHEME_SEMI_IMPLICIT, OPENLBM_SCHEME_RK4};
    for (int scheme : schemes) {
        std::vector<double> x_ref(N, 0.0);
        OpenLBMSolveInfo info{};
        REQUIRE(openlbm_integrate_spec(h, x0.data(), f_spec.data(), 600.0, 3, scheme, x_ref.data(),
                                       &info) == 0);
        const int expected_matvecs = (scheme == OPENLBM_SCHEME_RK4) ? (4 * 3 + 1) : (2 * 3 + 1);
        REQUIRE(info.converged == 1);
        REQUIRE(info.iterations == 3);
        REQUIRE(info.matvecs == expected_matvecs);

        // openlbm_integrate_spec with info == nullptr (separate output and in-place aliasing)
        std::vector<double> x_null(N, 0.0);
        REQUIRE(openlbm_integrate_spec(h, x0.data(), f_spec.data(), 600.0, 3, scheme, x_null.data(),
                                       nullptr) == 0);
        REQUIRE(x_null == x_ref);

        std::vector<double> x_alias = x0;
        REQUIRE(openlbm_integrate_spec(h, x_alias.data(), f_spec.data(), 600.0, 3, scheme,
                                       x_alias.data(), nullptr) == 0);
        REQUIRE(x_alias == x_ref);

        // openlbm_integrate_spec_ex with info_ex == nullptr (separate output and in-place aliasing)
        std::vector<double> x_ref_ex(N, 0.0);
        OpenLBMSolveInfoEx info_ex{};
        info_ex.struct_size = sizeof(OpenLBMSolveInfoEx);
        REQUIRE(openlbm_integrate_spec_ex(h, x0.data(), f_spec.data(), 600.0, 3, scheme,
                                          x_ref_ex.data(), &info_ex) == 0);
        REQUIRE(x_ref_ex == x_ref);
        REQUIRE(info_ex.matvecs == expected_matvecs);

        std::vector<double> x_null_ex(N, 0.0);
        REQUIRE(openlbm_integrate_spec_ex(h, x0.data(), f_spec.data(), 600.0, 3, scheme,
                                          x_null_ex.data(), nullptr) == 0);
        REQUIRE(x_null_ex == x_ref);

        std::vector<double> x_alias_ex = x0;
        REQUIRE(openlbm_integrate_spec_ex(h, x_alias_ex.data(), f_spec.data(), 600.0, 3, scheme,
                                          x_alias_ex.data(), nullptr) == 0);
        REQUIRE(x_alias_ex == x_ref);

        // Zero-step call with nullptr info preserves x0 without requiring diagnostics
        std::vector<double> x_zero(N, 0.0);
        REQUIRE(openlbm_integrate_spec_ex(h, x0.data(), f_spec.data(), 600.0, 0, scheme,
                                          x_zero.data(), nullptr) == 0);
        REQUIRE(x_zero == x0);
    }

    openlbm_destroy(h);
}

void test_v2_grid_sizing_abi() {
    REQUIRE(openlbm_get_grid_sizing_mode(nullptr) == -1);

    // 1. Frozen v0.1 openlbm_create() at T63 preserves legacy power-of-two 128x256
    {
        LegacyV1Config cfg{};
        openlbm_default_config(reinterpret_cast<OpenLBMConfig*>(&cfg), 63, 2);
        OpenLBMHandle* h = openlbm_create(reinterpret_cast<const OpenLBMConfig*>(&cfg));
        REQUIRE(h != nullptr);
        REQUIRE(openlbm_get_nlat(h) == 128);
        REQUIRE(openlbm_get_nlon(h) == 256);
        REQUIRE(openlbm_get_grid_sizing_mode(h) == OPENLBM_GRID_SIZING_LEGACY_POW2);
        openlbm_destroy(h);
    }

    if constexpr (sizeof(void*) == 8 && sizeof(int) == 4) {
        static_assert(sizeof(V2Coord160Config) == 160,
                      "V2Coord160Config must be 160 bytes on LP64");
        static_assert(sizeof(V2Hdiff168Config) == 168,
                      "V2Hdiff168Config must be 168 bytes on LP64");
        static_assert(sizeof(OpenLBMConfigV2) == 176, "OpenLBMConfigV2 must be 176 bytes on LP64");
    }

    // 2. Truncated V2 prefixes (144B base, 160B coord, 168B pre-grid_sizing) at T63 all default
    //    to LEGACY_POW2 (128x256) and must not read past struct_size, while 144B/160B default
    //    hdiff_momentum_mode to LEGACY and 168B defaults hdiff_momentum_mode to SHIFTED.
    auto check_prefix_legacy_t63 = [](auto& guarded_cfg, int expected_hdiff_mode) {
        std::memset(&guarded_cfg, 0xCC, sizeof(guarded_cfg));
        REQUIRE(openlbm_default_config_v2(reinterpret_cast<OpenLBMConfigV2*>(&guarded_cfg.cfg),
                                          sizeof(guarded_cfg.cfg), 63, 2) == 0);
        for (unsigned char b : guarded_cfg.canary) {
            REQUIRE(b == 0xCC);
        }
        OpenLBMHandle* h =
            openlbm_create_v2(reinterpret_cast<const OpenLBMConfigV2*>(&guarded_cfg.cfg));
        REQUIRE(h != nullptr);
        REQUIRE(openlbm_get_nlat(h) == 128);
        REQUIRE(openlbm_get_nlon(h) == 256);
        REQUIRE(openlbm_get_hdiff_momentum_mode(h) == expected_hdiff_mode);
        REQUIRE(openlbm_get_grid_sizing_mode(h) == OPENLBM_GRID_SIZING_LEGACY_POW2);
        for (unsigned char b : guarded_cfg.canary) {
            REQUIRE(b == 0xCC);
        }
        openlbm_destroy(h);
    };

    {
        struct {
            V2BasePrefixConfig cfg;
            unsigned char canary[32];
        } g144;
        check_prefix_legacy_t63(g144, OPENLBM_HDIFF_MOMENTUM_LEGACY);
    }
    {
        struct {
            V2Coord160Config cfg;
            unsigned char canary[32];
        } g160;
        check_prefix_legacy_t63(g160, OPENLBM_HDIFF_MOMENTUM_LEGACY);
    }
    {
        struct {
            V2Hdiff168Config cfg;
            unsigned char canary[32];
        } g168;
        check_prefix_legacy_t63(g168, OPENLBM_HDIFF_MOMENTUM_SHIFTED);
    }

    // 3. Full OpenLBMConfigV2 defaults to OPENLBM_GRID_SIZING_SMOOTH (T63 -> 96x192)
    {
        OpenLBMConfigV2 cfg{};
        REQUIRE(openlbm_default_config_v2(&cfg, sizeof(cfg), 63, 2) == 0);
        REQUIRE(cfg.grid_sizing_mode == OPENLBM_GRID_SIZING_SMOOTH);
        OpenLBMHandle* h = openlbm_create_v2(&cfg);
        REQUIRE(h != nullptr);
        REQUIRE(openlbm_get_nlat(h) == 96);
        REQUIRE(openlbm_get_nlon(h) == 192);
        REQUIRE(openlbm_get_grid_sizing_mode(h) == OPENLBM_GRID_SIZING_SMOOTH);
        openlbm_destroy(h);
    }

    // 4. Explicit OPENLBM_GRID_SIZING_LEGACY_POW2 in OpenLBMConfigV2 gives 128x256 at T63
    {
        OpenLBMConfigV2 cfg{};
        REQUIRE(openlbm_default_config_v2(&cfg, sizeof(cfg), 63, 2) == 0);
        cfg.grid_sizing_mode = OPENLBM_GRID_SIZING_LEGACY_POW2;
        OpenLBMHandle* h = openlbm_create_v2(&cfg);
        REQUIRE(h != nullptr);
        REQUIRE(openlbm_get_nlat(h) == 128);
        REQUIRE(openlbm_get_nlon(h) == 256);
        REQUIRE(openlbm_get_grid_sizing_mode(h) == OPENLBM_GRID_SIZING_LEGACY_POW2);
        openlbm_destroy(h);
    }

    // 5. Invalid grid_sizing_mode values are rejected cleanly
    for (int bad_mode : {-1, 2, 99}) {
        OpenLBMConfigV2 cfg{};
        REQUIRE(openlbm_default_config_v2(&cfg, sizeof(cfg), 21, 2) == 0);
        cfg.grid_sizing_mode = bad_mode;
        OpenLBMHandle* h = openlbm_create_v2(&cfg);
        REQUIRE(h == nullptr);
        const std::string err = openlbm_last_error(nullptr);
        REQUIRE(err.find("grid_sizing_mode") != std::string::npos);
    }
}

} // namespace

int main() {
    test_v1_header_caller_with_nonzero_tail_padding();
    test_v2_base_prefix_header_caller();
    test_v2_coord160_prefix_header_caller();
    test_v2_current_unified_header_caller();
    test_v2_future_extended_header_caller();
    test_v2_invalid_size_and_abi_version();
    test_invalid_solver_type_and_scheme_enums();
    test_integrate_spec_null_info_and_aliasing();
    test_v2_grid_sizing_abi();
    return 0;
}
