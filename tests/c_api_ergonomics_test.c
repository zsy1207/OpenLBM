/* Strict C11 test verifying:
 * 1. openlbm/c_api.h inclusion under -std=c11 -Wall -Wextra -Werror.
 * 2. Thread-local error reporting via openlbm_last_error(NULL) after failed
 *    creation, null-handle calls, and handleless failures.
 * 3. Multi-chunk grid-space transient restarts via
 *    openlbm_integrate_grid_from_state_ex() matching continuous
 *    openlbm_integrate_spec_ex().
 * 4. Configuration and mode introspection via openlbm_get_config_v2(),
 *    openlbm_is_transient_only(), and openlbm_is_basic_state_rest().
 */
#include "openlbm/c_api.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CANARY 0xDEADBEEFCAFEBABEULL

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg));                      \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

typedef struct V2BasePrefixConfig {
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
} V2BasePrefixConfig;

typedef struct GuardedBasePrefixConfig {
    V2BasePrefixConfig cfg;
    uint64_t guard_after[4];
} GuardedBasePrefixConfig;

typedef struct LargerConfigV2 {
    OpenLBMConfigV2 base;
    uint64_t future_fields[4];
} LargerConfigV2;

static double max_abs_diff(const double* a, const double* b, size_t n) {
    double max_d = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        const double d = fabs(a[i] - b[i]);
        if (!isfinite(d)) return INFINITY;
        if (d > max_d) max_d = d;
    }
    return max_d;
}

static int within_abs_tol(const double* a, const double* b, size_t n, double tol) {
    if (!isfinite(tol) || tol < 0.0) return 0;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return 0;
        const double d = fabs(a[i] - b[i]);
        if (!isfinite(d) || !(d <= tol)) return 0;
    }
    return 1;
}

static int scalar_within_abs_tol(double a, double b, double tol) {
    if (!isfinite(a) || !isfinite(b) || !isfinite(tol) || tol < 0.0) return 0;
    const double d = fabs(a - b);
    return isfinite(d) && (d <= tol);
}

static int test_error_reporting(void) {
    /* 1. Trigger a failed openlbm_create_v2() and verify openlbm_last_error(NULL). */
    OpenLBMConfigV2 bad_cfg;
    CHECK(openlbm_default_config_v2(&bad_cfg, sizeof(bad_cfg), 5, 3) == 0,
          "default_config_v2 should succeed");
    bad_cfg.abi_version = 999u;
    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "invalid abi_version must fail");
    const char* err = openlbm_last_error(NULL);
    CHECK(err != NULL && strcmp(err, "null handle") != 0 && strlen(err) > 0,
          "openlbm_last_error(NULL) should report creation error");
    CHECK(strstr(err, "abi_version") != NULL, "creation error should mention abi_version");

    /* 2. Null-handle calls must overwrite stale g_create_error with "null handle". */
    OpenLBMConfigV2 out_cfg;
    memset(&out_cfg, 0, sizeof(out_cfg));
    out_cfg.struct_size = sizeof(out_cfg);

    /* Direct null-handle guard: openlbm_get_grid */
    CHECK(openlbm_get_grid(NULL, NULL, NULL, NULL, NULL) == -1, "get_grid(NULL) must return -1");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "get_grid(NULL) must set 'null handle'");

    /* Re-seed stale creation error, then test set_err path (openlbm_apply_operator) */
    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "invalid abi_version must fail");
    CHECK(strstr(openlbm_last_error(NULL), "abi_version") != NULL,
          "stale creation error should be set");
    CHECK(openlbm_apply_operator(NULL, NULL, NULL) == -1, "apply_operator(NULL) must return -1");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "apply_operator(NULL) must set 'null handle'");

    /* Re-seed stale creation error, then test guard_call path (openlbm_set_precond_max_bytes) */
    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "invalid abi_version must fail");
    CHECK(openlbm_set_precond_max_bytes(NULL, 1024) == -1,
          "set_precond_max_bytes(NULL) must return -1");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "set_precond_max_bytes(NULL) must set 'null handle'");

    /* Test remaining direct null-handle guards */
    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_get_vertical_grid(NULL, NULL, NULL, NULL, NULL) == -1,
          "get_vertical_grid(NULL) must return -1");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "get_vertical_grid(NULL) must set 'null handle'");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_get_hdiff_momentum_mode(NULL) == -1,
          "get_hdiff_momentum_mode(NULL) must return -1");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "get_hdiff_momentum_mode(NULL) must set 'null handle'");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_get_damping_profiles(NULL, NULL, NULL, NULL) == -1,
          "get_damping_profiles(NULL) must return -1");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "get_damping_profiles(NULL) must set 'null handle'");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_get_basic_state_grid(NULL, NULL, NULL, NULL, NULL) == -1,
          "get_basic_state_grid(NULL) must return -1");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "get_basic_state_grid(NULL) must set 'null handle'");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_get_config_v2(NULL, &out_cfg) == -1, "get_config_v2(NULL) must return -1");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "get_config_v2(NULL) must set 'null handle'");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_is_transient_only(NULL) == -1, "is_transient_only(NULL) must return -1");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "is_transient_only(NULL) must set 'null handle'");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_is_basic_state_rest(NULL) == -1, "is_basic_state_rest(NULL) must return -1");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "is_basic_state_rest(NULL) must set 'null handle'");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_solve_steady_grid_with_norm(NULL, NULL, NULL, NULL, NULL, 1, 1e-8, 10, 10, 0, 0,
                                              NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL) == -1,
          "solve_steady_grid_with_norm(NULL) must return -1");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "solve_steady_grid_with_norm(NULL) must set 'null handle'");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_solve_steady_grid_ex(NULL, NULL, NULL, NULL, NULL, 1, 1e-8, 10, 10, 0, NULL, NULL,
                                       NULL, NULL, NULL, NULL, NULL) == -1,
          "solve_steady_grid_ex(NULL) must return -1");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "solve_steady_grid_ex(NULL) must set 'null handle'");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_integrate_grid_ex(NULL, NULL, NULL, NULL, NULL, 1, 600.0, 1, 0, NULL, NULL, NULL,
                                    NULL, NULL, NULL, NULL) == -1,
          "integrate_grid_ex(NULL) must return -1");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "integrate_grid_ex(NULL) must set 'null handle'");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_integrate_grid_from_state_ex(NULL, NULL, NULL, NULL, NULL, 1, NULL, NULL, NULL,
                                               NULL, 1, 600.0, 1, 0, NULL, NULL, NULL, NULL, NULL,
                                               NULL, NULL) == -1,
          "integrate_grid_from_state_ex(NULL) must return -1");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "integrate_grid_from_state_ex(NULL) must set 'null handle'");

    /* 2b. Zero-sentinel size, dimension, and capability queries must also overwrite stale
     *     thread-local error with "null handle" when called with a NULL handle. */
    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_memory_bytes(NULL) == 0, "memory_bytes(NULL) must return 0");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "memory_bytes(NULL) must set 'null handle'");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_get_precond_max_bytes(NULL) == 0, "get_precond_max_bytes(NULL) must return 0");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "get_precond_max_bytes(NULL) must set 'null handle'");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_get_truncation(NULL) == 0, "get_truncation(NULL) must return 0");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "get_truncation(NULL) must set 'null handle'");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_get_nlat(NULL) == 0, "get_nlat(NULL) must return 0");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "get_nlat(NULL) must set 'null handle'");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_get_nlon(NULL) == 0, "get_nlon(NULL) must return 0");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "get_nlon(NULL) must set 'null handle'");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_get_nlev(NULL) == 0, "get_nlev(NULL) must return 0");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "get_nlev(NULL) must set 'null handle'");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_get_nmodes(NULL) == 0, "get_nmodes(NULL) must return 0");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "get_nmodes(NULL) must set 'null handle'");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_get_state_size(NULL) == 0, "get_state_size(NULL) must return 0");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "get_state_size(NULL) must set 'null handle'");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_is_grid_quadratic(NULL) == 0, "is_grid_quadratic(NULL) must return 0");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "is_grid_quadratic(NULL) must set 'null handle'");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_get_num_threads(NULL) == 0, "get_num_threads(NULL) must return 0");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "get_num_threads(NULL) must set 'null handle'");

    /* 2c. Non-updating APIs (destructors, legacy default_config, pure process metadata, and
     *     non-NULL handle operations) must leave the thread-local NULL-handle error intact. */
    OpenLBMConfigV2 valid_cfg;
    CHECK(openlbm_default_config_v2(&valid_cfg, sizeof(valid_cfg), 5, 3) == 0,
          "default_config_v2 for valid handle should succeed");
    valid_cfg.num_threads = 1;
    OpenLBMHandle* h_valid = openlbm_create_v2_transient(&valid_cfg);
    CHECK(h_valid != NULL, "create_v2_transient for valid handle should succeed");

    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error for non-updating checks");
    CHECK(strstr(openlbm_last_error(NULL), "abi_version") != NULL,
          "seeded creation error must be present");
    openlbm_destroy(NULL);
    openlbm_free_prepared_basic_state(NULL);
    openlbm_default_config(NULL, 5, 3);
    (void)openlbm_version();
    (void)openlbm_supports_solver_type(OPENLBM_SOLVER_GMRES);
    (void)openlbm_integrate_skips_null_info();
    (void)openlbm_avx2_analysis_panels_enabled();
    (void)openlbm_avx2_analysis_packed_enabled();
    CHECK(openlbm_get_state_size(h_valid) > 0, "valid handle state_size must be positive");
    CHECK(openlbm_get_config_v2(h_valid, NULL) == -1, "valid handle NULL out_cfg must fail");
    CHECK(strstr(openlbm_last_error(h_valid), "out_cfg") != NULL,
          "valid handle error must be recorded on handle");
    CHECK(strstr(openlbm_last_error(NULL), "abi_version") != NULL,
          "non-updating APIs and valid-handle calls must preserve thread-local NULL error");
    openlbm_destroy(h_valid);

    /* 3. Handleless openlbm_experimental_weak_ft_damping_profiles() error reporting */
    CHECK(openlbm_create_v2(&bad_cfg) == NULL, "re-seed error");
    CHECK(openlbm_experimental_weak_ft_damping_profiles(0, NULL, NULL, NULL, NULL, NULL) == -1,
          "nlev=0 must fail");
    err = openlbm_last_error(NULL);
    CHECK(err != NULL && strstr(err, "nlev") != NULL,
          "invalid nlev error should mention nlev instead of stale error");

    CHECK(openlbm_experimental_weak_ft_damping_profiles(5000, NULL, NULL, NULL, NULL, NULL) == -1,
          "nlev=5000 must fail");
    err = openlbm_last_error(NULL);
    CHECK(err != NULL && strstr(err, "nlev") != NULL, "nlev > kMaxNlev should mention nlev");

    /* Trigger C++ exception inside fill_experimental_weak_ft_damping_profiles via bad sigma */
    const double bad_sigma[2] = {-0.5, 0.5};
    CHECK(openlbm_experimental_weak_ft_damping_profiles(2, bad_sigma, NULL, NULL, NULL, NULL) == -1,
          "negative sigma must fail");
    err = openlbm_last_error(NULL);
    CHECK(err != NULL && strcmp(err, "null handle") != 0 && strstr(err, "nlev") == NULL &&
              strlen(err) > 0,
          "caught C++ exception should set explicit error message");

    /* Subsequent valid call clears g_create_error (so openlbm_last_error(NULL) falls back to
     * "null handle") */
    double r_vor[2] = {0.0, 0.0};
    double efold = 0.0;
    CHECK(openlbm_experimental_weak_ft_damping_profiles(2, NULL, r_vor, NULL, NULL, &efold) == 0,
          "valid weak_ft call must succeed");
    CHECK(isfinite(efold) && efold > 0.0 && isfinite(r_vor[0]) && r_vor[0] > 0.0 &&
              isfinite(r_vor[1]) && r_vor[1] > 0.0,
          "valid weak_ft outputs must be finite and positive");
    CHECK(strcmp(openlbm_last_error(NULL), "null handle") == 0,
          "successful weak_ft call must clear g_create_error");

    return 0;
}

static int test_grid_restarts(void) {
    OpenLBMConfigV2 cfg;
    CHECK(openlbm_default_config_v2(&cfg, sizeof(cfg), 5, 3) == 0,
          "default_config_v2 should succeed");
    cfg.num_threads = 1;
    OpenLBMHandle* h = openlbm_create_v2_transient(&cfg);
    CHECK(h != NULL, "create_v2_transient should succeed");

    const int nlev = openlbm_get_nlev(h);
    const int nlat = openlbm_get_nlat(h);
    const int nlon = openlbm_get_nlon(h);
    const int state_size = openlbm_get_state_size(h);
    const size_t n2d = (size_t)nlat * (size_t)nlon;
    const size_t n3d = (size_t)nlev * n2d;

    double* f_T = (double*)calloc(n3d, sizeof(double));
    double* f_ps = (double*)calloc(n2d, sizeof(double));
    double* f_spec = (double*)calloc((size_t)state_size, sizeof(double));
    double* x_ref_spec = (double*)calloc((size_t)state_size, sizeof(double));

    double* ref_u = (double*)calloc(n3d, sizeof(double));
    double* ref_v = (double*)calloc(n3d, sizeof(double));
    double* ref_vor = (double*)calloc(n3d, sizeof(double));
    double* ref_div = (double*)calloc(n3d, sizeof(double));
    double* ref_T = (double*)calloc(n3d, sizeof(double));
    double* ref_ps = (double*)calloc(n2d, sizeof(double));

    double* c1_vor = (double*)calloc(n3d, sizeof(double));
    double* c1_div = (double*)calloc(n3d, sizeof(double));
    double* c1_T = (double*)calloc(n3d, sizeof(double));
    double* c1_ps = (double*)calloc(n2d, sizeof(double));

    double* c2_u = (double*)calloc(n3d, sizeof(double));
    double* c2_v = (double*)calloc(n3d, sizeof(double));
    double* c2_vor = (double*)calloc(n3d, sizeof(double));
    double* c2_div = (double*)calloc(n3d, sizeof(double));
    double* c2_T = (double*)calloc(n3d, sizeof(double));
    double* c2_ps = (double*)calloc(n2d, sizeof(double));

    int rc = 0;
    if (!f_T || !f_ps || !f_spec || !x_ref_spec || !ref_u || !ref_v || !ref_vor || !ref_div ||
        !ref_T || !ref_ps || !c1_vor || !c1_div || !c1_T || !c1_ps || !c2_u || !c2_v || !c2_vor ||
        !c2_div || !c2_T || !c2_ps) {
        fprintf(stderr, "FAIL: memory allocation failed\n");
        rc = 1;
        goto cleanup;
    }

    /* Smooth non-trivial thermal and surface-pressure forcing */
    for (int k = 0; k < nlev; ++k) {
        for (int j = 0; j < nlat; ++j) {
            for (int i = 0; i < nlon; ++i) {
                const size_t idx = (size_t)k * n2d + (size_t)j * (size_t)nlon + (size_t)i;
                f_T[idx] = 1e-5 * sin(0.2 * (double)(j + 1)) * cos(0.3 * (double)(i + 1)) *
                           (1.0 + 0.1 * (double)k);
            }
        }
    }
    for (int j = 0; j < nlat; ++j) {
        for (int i = 0; i < nlon; ++i) {
            const size_t idx = (size_t)j * (size_t)nlon + (size_t)i;
            f_ps[idx] = 1e-3 * cos(0.25 * (double)(j + 1)) * sin(0.25 * (double)(i + 1));
        }
    }

    const double dt = 1800.0;
    const int nsteps_chunk1 = 3;
    const int nsteps_chunk2 = 4;
    const int nsteps_total = nsteps_chunk1 + nsteps_chunk2;

    /* Continuous reference via openlbm_integrate_spec_ex */
    if (openlbm_state_grid_to_spec(h, NULL, NULL, f_T, f_ps, 1, f_spec) != 0) {
        fprintf(stderr, "FAIL: state_grid_to_spec failed: %s\n", openlbm_last_error(h));
        rc = 1;
        goto cleanup;
    }
    OpenLBMSolveInfoEx ref_info;
    memset(&ref_info, 0, sizeof(ref_info));
    ref_info.struct_size = sizeof(ref_info);
    if (openlbm_integrate_spec_ex(h, NULL, f_spec, dt, nsteps_total, OPENLBM_SCHEME_SEMI_IMPLICIT,
                                  x_ref_spec, &ref_info) != 0 ||
        ref_info.converged != 1 || ref_info.iterations != nsteps_total ||
        !isfinite(ref_info.abs_residual)) {
        fprintf(stderr, "FAIL: continuous integrate_spec_ex failed\n");
        rc = 1;
        goto cleanup;
    }
    if (openlbm_state_spec_to_grid(h, x_ref_spec, ref_u, ref_v, ref_vor, ref_div, ref_T, ref_ps) !=
        0) {
        fprintf(stderr, "FAIL: state_spec_to_grid failed\n");
        rc = 1;
        goto cleanup;
    }

    /* Two-chunk integration via openlbm_integrate_grid_from_state_ex */
    OpenLBMSolveInfoEx info1;
    memset(&info1, 0, sizeof(info1));
    info1.struct_size = sizeof(info1);
    if (openlbm_integrate_grid_from_state_ex(h, NULL, NULL, NULL, NULL, 1, NULL, NULL, f_T, f_ps, 1,
                                             dt, nsteps_chunk1, OPENLBM_SCHEME_SEMI_IMPLICIT, NULL,
                                             NULL, c1_vor, c1_div, c1_T, c1_ps, &info1) != 0 ||
        info1.converged != 1 || info1.iterations != nsteps_chunk1 ||
        !isfinite(info1.abs_residual)) {
        fprintf(stderr, "FAIL: chunk 1 integrate_grid_from_state_ex failed: %s\n",
                openlbm_last_error(h));
        rc = 1;
        goto cleanup;
    }

    OpenLBMSolveInfoEx info2;
    memset(&info2, 0, sizeof(info2));
    info2.struct_size = sizeof(info2);
    if (openlbm_integrate_grid_from_state_ex(
            h, c1_vor, c1_div, c1_T, c1_ps, 1, NULL, NULL, f_T, f_ps, 1, dt, nsteps_chunk2,
            OPENLBM_SCHEME_SEMI_IMPLICIT, c2_u, c2_v, c2_vor, c2_div, c2_T, c2_ps, &info2) != 0 ||
        info2.converged != 1 || info2.iterations != nsteps_chunk2 ||
        !isfinite(info2.abs_residual)) {
        fprintf(stderr, "FAIL: chunk 2 integrate_grid_from_state_ex failed: %s\n",
                openlbm_last_error(h));
        rc = 1;
        goto cleanup;
    }

    const double tol = 1e-11;
    if (!within_abs_tol(c2_u, ref_u, n3d, tol) || !within_abs_tol(c2_v, ref_v, n3d, tol) ||
        !within_abs_tol(c2_vor, ref_vor, n3d, tol) || !within_abs_tol(c2_div, ref_div, n3d, tol) ||
        !within_abs_tol(c2_T, ref_T, n3d, tol) || !within_abs_tol(c2_ps, ref_ps, n2d, tol) ||
        !scalar_within_abs_tol(info2.abs_residual, ref_info.abs_residual, tol)) {
        fprintf(stderr,
                "FAIL: two-chunk restart diverged or produced non-finite values: "
                "du=%.3e dv=%.3e dvor=%.3e ddiv=%.3e dT=%.3e dps=%.3e "
                "res2=%.3e res_ref=%.3e\n",
                max_abs_diff(c2_u, ref_u, n3d), max_abs_diff(c2_v, ref_v, n3d),
                max_abs_diff(c2_vor, ref_vor, n3d), max_abs_diff(c2_div, ref_div, n3d),
                max_abs_diff(c2_T, ref_T, n3d), max_abs_diff(c2_ps, ref_ps, n2d),
                info2.abs_residual, ref_info.abs_residual);
        rc = 1;
        goto cleanup;
    }

    /* Verify in-place aliasing (x0_* == out_*) and NULL info_ex */
    if (openlbm_integrate_grid_from_state_ex(
            h, c1_vor, c1_div, c1_T, c1_ps, 1, NULL, NULL, f_T, f_ps, 1, dt, nsteps_chunk2,
            OPENLBM_SCHEME_SEMI_IMPLICIT, NULL, NULL, c1_vor, c1_div, c1_T, c1_ps, NULL) != 0) {
        fprintf(stderr, "FAIL: in-place aliased integrate_grid_from_state_ex failed: %s\n",
                openlbm_last_error(h));
        rc = 1;
        goto cleanup;
    }
    if (!within_abs_tol(c1_vor, ref_vor, n3d, tol) || !within_abs_tol(c1_div, ref_div, n3d, tol) ||
        !within_abs_tol(c1_T, ref_T, n3d, tol) || !within_abs_tol(c1_ps, ref_ps, n2d, tol)) {
        fprintf(stderr,
                "FAIL: in-place aliased restart mismatch or non-finite values: "
                "dvor=%.3e ddiv=%.3e dT=%.3e dps=%.3e\n",
                max_abs_diff(c1_vor, ref_vor, n3d), max_abs_diff(c1_div, ref_div, n3d),
                max_abs_diff(c1_T, ref_T, n3d), max_abs_diff(c1_ps, ref_ps, n2d));
        rc = 1;
        goto cleanup;
    }

    /* Verify invalid info_ex->struct_size is rejected */
    OpenLBMSolveInfoEx bad_info;
    memset(&bad_info, 0, sizeof(bad_info));
    bad_info.struct_size = 0;
    if (openlbm_integrate_grid_from_state_ex(h, NULL, NULL, NULL, NULL, 1, NULL, NULL, f_T, NULL, 1,
                                             dt, 1, OPENLBM_SCHEME_RK4, NULL, NULL, NULL, NULL,
                                             c2_T, NULL, &bad_info) != -1) {
        fprintf(stderr, "FAIL: invalid info_ex->struct_size should return -1\n");
        rc = 1;
        goto cleanup;
    }

cleanup:
    free(f_T);
    free(f_ps);
    free(f_spec);
    free(x_ref_spec);
    free(ref_u);
    free(ref_v);
    free(ref_vor);
    free(ref_div);
    free(ref_T);
    free(ref_ps);
    free(c1_vor);
    free(c1_div);
    free(c1_T);
    free(c1_ps);
    free(c2_u);
    free(c2_v);
    free(c2_vor);
    free(c2_div);
    free(c2_T);
    free(c2_ps);
    openlbm_destroy(h);
    return rc;
}

static int test_config_and_mode_queries(void) {
    const double sigma[3] = {0.2, 0.5, 0.85};
    const double sigma_half[4] = {0.0, 0.35, 0.7, 1.0};
    const double r_vor[3] = {1e-6, 2e-6, 5e-6};
    const double r_div[3] = {1.5e-6, 2.5e-6, 5.5e-6};
    const double n_T[3] = {3e-6, 4e-6, 6e-6};

    OpenLBMConfigV2 cfg;
    CHECK(openlbm_default_config_v2(&cfg, sizeof(cfg), 5, 3) == 0,
          "default_config_v2 should succeed");
    cfg.nlat = 10;
    cfg.nlon = 16;
    cfg.sigma = sigma;
    cfg.sigma_half = sigma_half;
    cfg.radius = 6.37e6;
    cfg.omega = 7.29e-5;
    cfg.gravity = 9.81;
    cfg.r_gas = 287.0;
    cfg.cp = 1005.0;
    cfg.p_ref = 101325.0;
    cfg.hdiff_order = 4;
    cfg.hdiff_efold_sec = 43200.0;
    cfg.rayleigh_vor = r_vor;
    cfg.rayleigh_div = r_div;
    cfg.newtonian_T = n_T;
    cfg.pi_damping = 1e-7;
    cfg.num_threads = 1;
    cfg.vertical_scheme = OPENLBM_VERTICAL_ARAKAWA_SUAREZ;
    cfg.hdiff_momentum_mode = OPENLBM_HDIFF_MOMENTUM_HISTORICAL_SHIFTED;

    OpenLBMHandle* h_full = openlbm_create_v2(&cfg);
    CHECK(h_full != NULL, "create_v2 with custom config should succeed");
    OpenLBMHandle* h_trans = openlbm_create_v2_transient(&cfg);
    CHECK(h_trans != NULL, "create_v2_transient with custom config should succeed");

    int rc = 0;

    /* Mode flags on initial resting handles */
    if (openlbm_is_transient_only(h_full) != 0 || openlbm_is_transient_only(h_trans) != 1 ||
        openlbm_is_basic_state_rest(h_full) != 1 || openlbm_is_basic_state_rest(h_trans) != 1) {
        fprintf(stderr, "FAIL: unexpected initial mode flags\n");
        rc = 1;
        goto cleanup;
    }

    /* Switch h_full to a 3D basic state and check openlbm_is_basic_state_rest() */
    const size_t n2d = (size_t)openlbm_get_nlat(h_full) * (size_t)openlbm_get_nlon(h_full);
    const size_t n3d = (size_t)openlbm_get_nlev(h_full) * n2d;
    double* u_bs = (double*)calloc(n3d, sizeof(double));
    if (!u_bs) {
        rc = 1;
        goto cleanup;
    }
    for (size_t i = 0; i < n3d; ++i) {
        u_bs[i] = 5.0;
    }
    if (openlbm_set_basic_state_grid(h_full, u_bs, NULL, NULL, NULL) != 0) {
        fprintf(stderr, "FAIL: set_basic_state_grid failed: %s\n", openlbm_last_error(h_full));
        free(u_bs);
        rc = 1;
        goto cleanup;
    }
    free(u_bs);

    if (openlbm_is_basic_state_rest(h_full) != 0) {
        fprintf(stderr, "FAIL: is_basic_state_rest should be 0 after 3D basic state\n");
        rc = 1;
        goto cleanup;
    }
    if (openlbm_set_basic_state_rest(h_full, NULL, 100000.0) != 0 ||
        openlbm_is_basic_state_rest(h_full) != 1) {
        fprintf(stderr, "FAIL: is_basic_state_rest should return to 1 after rest basic state\n");
        rc = 1;
        goto cleanup;
    }

    /* 1. Exact struct_size openlbm_get_config_v2 */
    OpenLBMConfigV2 got;
    memset(&got, 0xCC, sizeof(got));
    got.struct_size = sizeof(got);
    if (openlbm_get_config_v2(h_full, &got) != 0) {
        fprintf(stderr, "FAIL: openlbm_get_config_v2 failed: %s\n", openlbm_last_error(h_full));
        rc = 1;
        goto cleanup;
    }
    if (got.struct_size != sizeof(OpenLBMConfigV2) ||
        got.abi_version != OPENLBM_CONFIG_V2_ABI_VERSION || got.truncation != 5 || got.nlat != 10 ||
        got.nlon != 16 || got.nlev != 3 || got.sigma != NULL || got.radius != 6.37e6 ||
        got.omega != 7.29e-5 || got.gravity != 9.81 || got.r_gas != 287.0 || got.cp != 1005.0 ||
        got.p_ref != 101325.0 || got.hdiff_order != 4 || got.hdiff_efold_sec != 43200.0 ||
        got.rayleigh_vor != NULL || got.rayleigh_div != NULL || got.newtonian_T != NULL ||
        got.pi_damping != 1e-7 || got.num_threads != 1 || got.sigma_half != NULL ||
        got.vertical_scheme != OPENLBM_VERTICAL_ARAKAWA_SUAREZ || got.allow_aliased_grid != 0 ||
        got.hdiff_momentum_mode != OPENLBM_HDIFF_MOMENTUM_HISTORICAL_SHIFTED) {
        fprintf(stderr, "FAIL: openlbm_get_config_v2 returned mismatched fields\n");
        rc = 1;
        goto cleanup;
    }

    /* 2. Smaller valid prefix struct_size with canary guard */
    GuardedBasePrefixConfig small_g;
    memset(&small_g, 0xAA, sizeof(small_g));
    small_g.cfg.struct_size = sizeof(V2BasePrefixConfig);
    for (size_t i = 0; i < 4; ++i) {
        small_g.guard_after[i] = CANARY;
    }
    if (openlbm_get_config_v2(h_trans, (OpenLBMConfigV2*)&small_g.cfg) != 0) {
        fprintf(stderr, "FAIL: smaller prefix openlbm_get_config_v2 failed\n");
        rc = 1;
        goto cleanup;
    }
    for (size_t i = 0; i < 4; ++i) {
        if (small_g.guard_after[i] != CANARY) {
            fprintf(stderr, "FAIL: smaller prefix openlbm_get_config_v2 overflowed canary\n");
            rc = 1;
            goto cleanup;
        }
    }
    if (small_g.cfg.struct_size != sizeof(V2BasePrefixConfig) ||
        small_g.cfg.abi_version != OPENLBM_CONFIG_V2_ABI_VERSION || small_g.cfg.truncation != 5 ||
        small_g.cfg.hdiff_order != 4 || small_g.cfg.sigma != NULL ||
        small_g.cfg.rayleigh_vor != NULL || small_g.cfg.pi_damping != 1e-7) {
        fprintf(stderr, "FAIL: smaller prefix openlbm_get_config_v2 field mismatch\n");
        rc = 1;
        goto cleanup;
    }

    /* 3. Larger struct_size: zero-fills trailing bytes and updates struct_size */
    LargerConfigV2 larger;
    memset(&larger, 0xFF, sizeof(larger));
    larger.base.struct_size = sizeof(LargerConfigV2);
    if (openlbm_get_config_v2(h_full, &larger.base) != 0) {
        fprintf(stderr, "FAIL: larger openlbm_get_config_v2 failed\n");
        rc = 1;
        goto cleanup;
    }
    if (larger.base.struct_size != sizeof(OpenLBMConfigV2) ||
        larger.base.vertical_scheme != OPENLBM_VERTICAL_ARAKAWA_SUAREZ ||
        larger.base.hdiff_momentum_mode != OPENLBM_HDIFF_MOMENTUM_HISTORICAL_SHIFTED) {
        fprintf(stderr, "FAIL: larger openlbm_get_config_v2 field mismatch\n");
        rc = 1;
        goto cleanup;
    }
    for (size_t i = 0; i < 4; ++i) {
        if (larger.future_fields[i] != 0) {
            fprintf(stderr, "FAIL: larger openlbm_get_config_v2 did not zero future_fields[%zu]\n",
                    i);
            rc = 1;
            goto cleanup;
        }
    }

    /* 4. Reject NULL out_cfg and struct_size < OPENLBM_CONFIG_V2_MIN_SIZE */
    if (openlbm_get_config_v2(h_full, NULL) != -1 || strlen(openlbm_last_error(h_full)) == 0) {
        fprintf(stderr, "FAIL: NULL out_cfg must return -1 with error message\n");
        rc = 1;
        goto cleanup;
    }
    OpenLBMConfigV2 too_small;
    memset(&too_small, 0, sizeof(too_small));
    too_small.struct_size = OPENLBM_CONFIG_V2_MIN_SIZE - 1;
    if (openlbm_get_config_v2(h_full, &too_small) != -1 ||
        strlen(openlbm_last_error(h_full)) == 0) {
        fprintf(stderr, "FAIL: too-small struct_size must return -1 with error message\n");
        rc = 1;
        goto cleanup;
    }

    /* 5. Auto-configured sentinels (nlat=0, nlon=0, num_threads=0) must report effective
     *    resolved values matching openlbm_get_nlat/nlon/num_threads and round-trip cleanly. */
    OpenLBMConfigV2 auto_cfg;
    if (openlbm_default_config_v2(&auto_cfg, sizeof(auto_cfg), 5, 3) != 0 || auto_cfg.nlat != 0 ||
        auto_cfg.nlon != 0 || auto_cfg.num_threads != 0) {
        fprintf(stderr, "FAIL: default_config_v2 should initialize auto sentinels to 0\n");
        rc = 1;
        goto cleanup;
    }
    OpenLBMHandle* h_auto = openlbm_create_v2_transient(&auto_cfg);
    if (!h_auto) {
        fprintf(stderr, "FAIL: create_v2_transient with auto config failed: %s\n",
                openlbm_last_error(NULL));
        rc = 1;
        goto cleanup;
    }
    OpenLBMConfigV2 got_auto;
    memset(&got_auto, 0, sizeof(got_auto));
    got_auto.struct_size = sizeof(got_auto);
    if (openlbm_get_config_v2(h_auto, &got_auto) != 0) {
        fprintf(stderr, "FAIL: openlbm_get_config_v2 on auto handle failed: %s\n",
                openlbm_last_error(h_auto));
        openlbm_destroy(h_auto);
        rc = 1;
        goto cleanup;
    }
    const int eff_nlat = openlbm_get_nlat(h_auto);
    const int eff_nlon = openlbm_get_nlon(h_auto);
    const int eff_threads = openlbm_get_num_threads(h_auto);
    if (eff_nlat != 8 || eff_nlon != 16 || eff_threads < 1 || got_auto.truncation != 5 ||
        got_auto.nlev != 3 || got_auto.nlat != eff_nlat || got_auto.nlon != eff_nlon ||
        got_auto.num_threads != eff_threads) {
        fprintf(stderr,
                "FAIL: openlbm_get_config_v2 auto handle returned (%d, %d, %d), expected effective "
                "(%d, %d, %d)\n",
                got_auto.nlat, got_auto.nlon, got_auto.num_threads, eff_nlat, eff_nlon,
                eff_threads);
        openlbm_destroy(h_auto);
        rc = 1;
        goto cleanup;
    }
    OpenLBMHandle* h_clone = openlbm_create_v2_transient(&got_auto);
    if (!h_clone) {
        fprintf(stderr, "FAIL: round-trip create_v2_transient(&got_auto) failed: %s\n",
                openlbm_last_error(NULL));
        openlbm_destroy(h_auto);
        rc = 1;
        goto cleanup;
    }
    if (openlbm_get_nlat(h_clone) != eff_nlat || openlbm_get_nlon(h_clone) != eff_nlon ||
        openlbm_get_num_threads(h_clone) != eff_threads) {
        fprintf(stderr, "FAIL: round-trip handle effective settings mismatch\n");
        openlbm_destroy(h_clone);
        openlbm_destroy(h_auto);
        rc = 1;
        goto cleanup;
    }
    openlbm_destroy(h_clone);
    openlbm_destroy(h_auto);

cleanup:
    openlbm_destroy(h_full);
    openlbm_destroy(h_trans);
    return rc;
}

int main(void) {
    if (test_error_reporting() != 0) return 1;
    if (test_grid_restarts() != 0) return 1;
    if (test_config_and_mode_queries() != 0) return 1;
    printf("c_api_ergonomics_test: ALL PASSED\n");
    return 0;
}
