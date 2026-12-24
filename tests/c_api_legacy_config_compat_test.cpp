#include <cstddef>
#include <cstring>
#include <iostream>

#include "openlbm/export.hpp"

// Standalone v0.1 C ABI declarations (exact main OpenLBMConfig layout, 128 bytes on 64-bit).
extern "C" {

typedef struct OpenLBMHandle OpenLBMHandle;

typedef struct OpenLBMConfig {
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
} OpenLBMConfig;

OPENLBM_API void openlbm_default_config(OpenLBMConfig* cfg, int truncation, int nlev);
OPENLBM_API OpenLBMHandle* openlbm_create(const OpenLBMConfig* cfg);
OPENLBM_API void openlbm_destroy(OpenLBMHandle* handle);
OPENLBM_API int openlbm_get_truncation(const OpenLBMHandle* handle);
OPENLBM_API int openlbm_get_nlat(const OpenLBMHandle* handle);
OPENLBM_API int openlbm_get_nlon(const OpenLBMHandle* handle);
OPENLBM_API int openlbm_get_nlev(const OpenLBMHandle* handle);

}  // extern "C"

static_assert(
    sizeof(void*) != 8 || sizeof(int) != 4 || sizeof(double) != 8 || sizeof(OpenLBMConfig) == 128,
    "Legacy v0.1 OpenLBMConfig must be 128 bytes on 64-bit platforms"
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
    // Fill raw stack buffer with non-zero bytes (including tail padding) to verify
    // openlbm_create never inspects unallocated tail padding.
    OpenLBMConfig cfg;
    std::memset(&cfg, 0xAA, sizeof(cfg));
    openlbm_default_config(&cfg, 3, 2);
    cfg.nlat = 4;
    cfg.nlon = 8;
    cfg.num_threads = 1;

    OpenLBMHandle* h = openlbm_create(&cfg);
    CHECK(h != nullptr);
    if (h) {
        CHECK(openlbm_get_truncation(h) == 3);
        CHECK(openlbm_get_nlat(h) == 4);
        CHECK(openlbm_get_nlon(h) == 8);
        CHECK(openlbm_get_nlev(h) == 2);
        openlbm_destroy(h);
    }

    // Also verify T14L5 16x32 linear grid succeeds via v0.1 openlbm_create
    OpenLBMConfig cfg14;
    std::memset(&cfg14, 0x55, sizeof(cfg14));
    openlbm_default_config(&cfg14, 14, 5);
    cfg14.nlat = 16;
    cfg14.nlon = 32;
    cfg14.num_threads = 1;
    OpenLBMHandle* h14 = openlbm_create(&cfg14);
    CHECK(h14 != nullptr);
    if (h14) {
        CHECK(openlbm_get_truncation(h14) == 14);
        CHECK(openlbm_get_nlat(h14) == 16);
        CHECK(openlbm_get_nlon(h14) == 32);
        CHECK(openlbm_get_nlev(h14) == 5);
        openlbm_destroy(h14);
    }

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }
    std::cout << "All C API legacy v1 config compatibility tests passed.\n";
    return 0;
}
