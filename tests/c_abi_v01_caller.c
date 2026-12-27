/* Compiled ONLY against the literal v0.1 C ABI struct/function declarations
 * (no inclusion of current openlbm/c_api.hpp) to verify binary compatibility
 * and guard against any out-of-bounds writes past OpenLBMSolveInfo.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

typedef struct OpenLBMSolveInfo {
    int converged;
    int iterations;
    int matvecs;
    double rel_residual;
    double abs_residual;
    double elapsed_sec;
} OpenLBMSolveInfo;

void openlbm_default_config(OpenLBMConfig* cfg, int truncation, int nlev);
OpenLBMHandle* openlbm_create(const OpenLBMConfig* cfg);
void openlbm_destroy(OpenLBMHandle* handle);
int openlbm_get_nlat(const OpenLBMHandle* handle);
int openlbm_get_nlon(const OpenLBMHandle* handle);
int openlbm_get_nlev(const OpenLBMHandle* handle);
int openlbm_get_nmodes(const OpenLBMHandle* handle);
int openlbm_get_state_size(const OpenLBMHandle* handle);
int openlbm_solve_steady_spec(const OpenLBMHandle* handle, const double* f_spec, double* x_spec,
                              double tol, int max_iter, int restart, int solver_type,
                              OpenLBMSolveInfo* info);
int openlbm_solve_steady_grid(const OpenLBMHandle* handle, const double* f_vor, const double* f_div,
                              const double* f_T, const double* f_ps, int f_ps_is_pa, double tol,
                              int max_iter, int restart, int solver_type, double* out_u,
                              double* out_v, double* out_vor, double* out_div, double* out_T,
                              double* out_ps, OpenLBMSolveInfo* info);
int openlbm_integrate_spec(const OpenLBMHandle* handle, const double* x0_spec, const double* f_spec,
                           double dt, int nsteps, int scheme, double* x_out_spec,
                           OpenLBMSolveInfo* info);
int openlbm_integrate_grid(const OpenLBMHandle* handle, const double* f_vor, const double* f_div,
                           const double* f_T, const double* f_ps, int f_ps_is_pa, double dt,
                           int nsteps, int scheme, double* out_u, double* out_v, double* out_vor,
                           double* out_div, double* out_T, double* out_ps, OpenLBMSolveInfo* info);

#define CANARY 0xA5A5A5A55A5A5A5AULL

typedef struct GuardedSolveInfo {
    uint64_t guard_before[4];
    OpenLBMSolveInfo info;
    uint64_t guard_after[8];
} GuardedSolveInfo;

static void init_guarded(GuardedSolveInfo* g) {
    memset(g, 0, sizeof(*g));
    for (size_t i = 0; i < 4; ++i)
        g->guard_before[i] = CANARY;
    for (size_t i = 0; i < 8; ++i)
        g->guard_after[i] = CANARY;
}

static int check_guards(const GuardedSolveInfo* g, const char* label) {
    for (size_t i = 0; i < 4; ++i) {
        if (g->guard_before[i] != CANARY) {
            fprintf(stderr, "FAIL [%s]: guard_before[%zu] corrupted: 0x%llx\n", label, i,
                    (unsigned long long)g->guard_before[i]);
            return 1;
        }
    }
    for (size_t i = 0; i < 8; ++i) {
        if (g->guard_after[i] != CANARY) {
            fprintf(stderr, "FAIL [%s]: guard_after[%zu] corrupted: 0x%llx\n", label, i,
                    (unsigned long long)g->guard_after[i]);
            return 1;
        }
    }
    return 0;
}

size_t v01_sizeof_config(void) {
    return sizeof(OpenLBMConfig);
}
size_t v01_sizeof_solve_info(void) {
    return sizeof(OpenLBMSolveInfo);
}
size_t v01_offset_converged(void) {
    return offsetof(OpenLBMSolveInfo, converged);
}
size_t v01_offset_iterations(void) {
    return offsetof(OpenLBMSolveInfo, iterations);
}
size_t v01_offset_matvecs(void) {
    return offsetof(OpenLBMSolveInfo, matvecs);
}
size_t v01_offset_rel_residual(void) {
    return offsetof(OpenLBMSolveInfo, rel_residual);
}
size_t v01_offset_abs_residual(void) {
    return offsetof(OpenLBMSolveInfo, abs_residual);
}
size_t v01_offset_elapsed_sec(void) {
    return offsetof(OpenLBMSolveInfo, elapsed_sec);
}

int run_v01_caller_checks(void) {
    OpenLBMConfig cfg;
    openlbm_default_config(&cfg, 3, 2);
    cfg.pi_damping = 0.0;
    OpenLBMHandle* h = openlbm_create(&cfg);
    if (!h) {
        fprintf(stderr, "FAIL: openlbm_create returned NULL\n");
        return 1;
    }

    const int nlev = openlbm_get_nlev(h);
    const int nlat = openlbm_get_nlat(h);
    const int nlon = openlbm_get_nlon(h);
    const int nmodes = openlbm_get_nmodes(h);
    const int state_size = openlbm_get_state_size(h);
    const size_t n3d = (size_t)nlev * (size_t)nlat * (size_t)nlon;
    const size_t n2d = (size_t)nlat * (size_t)nlon;

    double* f_spec = (double*)calloc((size_t)state_size, sizeof(double));
    double* x_spec = (double*)calloc((size_t)state_size, sizeof(double));
    double* f_T = (double*)calloc(n3d, sizeof(double));
    double* out_T = (double*)calloc(n3d, sizeof(double));
    double* out_ps = (double*)calloc(n2d, sizeof(double));
    if (!f_spec || !x_spec || !f_T || !out_T || !out_ps) {
        fprintf(stderr, "FAIL: allocation failed\n");
        free(f_spec);
        free(x_spec);
        free(f_T);
        free(out_T);
        free(out_ps);
        openlbm_destroy(h);
        return 1;
    }

    /* Incompatible global-mean mass source at T3L2 rest */
    f_spec[(size_t)3 * (size_t)nlev * (size_t)nmodes] = 1e-8;
    GuardedSolveInfo g;
    int rc = 0;

    /* 1. openlbm_solve_steady_spec (GMRES) */
    init_guarded(&g);
    if (openlbm_solve_steady_spec(h, f_spec, x_spec, 1e-8, 100, 30, 0, &g.info) != 0) {
        rc = 1;
        goto cleanup;
    }
    if (check_guards(&g, "solve_steady_spec_gmres") != 0) {
        rc = 1;
        goto cleanup;
    }
    if (g.info.converged != 0 || fabs(g.info.rel_residual - 1.0) > 1e-12) {
        fprintf(stderr, "FAIL: GMRES expected converged=0, rel_res=1.0; got %d, %.15g\n",
                g.info.converged, g.info.rel_residual);
        rc = 1;
        goto cleanup;
    }

    /* 2. openlbm_solve_steady_spec (BiCGSTAB) */
    init_guarded(&g);
    if (openlbm_solve_steady_spec(h, f_spec, x_spec, 1e-8, 100, 30, 1, &g.info) != 0) {
        rc = 1;
        goto cleanup;
    }
    if (check_guards(&g, "solve_steady_spec_bicgstab") != 0) {
        rc = 1;
        goto cleanup;
    }
    if (g.info.converged != 0 || fabs(g.info.rel_residual - 1.0) > 1e-12) {
        fprintf(stderr, "FAIL: BiCGSTAB expected converged=0, rel_res=1.0; got %d, %.15g\n",
                g.info.converged, g.info.rel_residual);
        rc = 1;
        goto cleanup;
    }

    /* 3. openlbm_solve_steady_grid */
    f_T[0] = 1e-5;
    init_guarded(&g);
    if (openlbm_solve_steady_grid(h, NULL, NULL, f_T, NULL, 1, 1e-8, 100, 30, 0, NULL, NULL, NULL,
                                  NULL, out_T, out_ps, &g.info) != 0) {
        rc = 1;
        goto cleanup;
    }
    if (check_guards(&g, "solve_steady_grid") != 0) {
        rc = 1;
        goto cleanup;
    }
    if (g.info.converged != 1) {
        fprintf(stderr, "FAIL: solve_steady_grid expected converged=1\n");
        rc = 1;
        goto cleanup;
    }

    /* 4. openlbm_integrate_spec */
    init_guarded(&g);
    if (openlbm_integrate_spec(h, NULL, f_spec, 1800.0, 2, 0, x_spec, &g.info) != 0) {
        rc = 1;
        goto cleanup;
    }
    if (check_guards(&g, "integrate_spec") != 0) {
        rc = 1;
        goto cleanup;
    }
    if (g.info.converged != 1 || g.info.iterations != 2) {
        fprintf(stderr, "FAIL: integrate_spec unexpected info\n");
        rc = 1;
        goto cleanup;
    }

    /* 5. openlbm_integrate_grid */
    init_guarded(&g);
    if (openlbm_integrate_grid(h, NULL, NULL, f_T, NULL, 1, 1800.0, 2, 0, NULL, NULL, NULL, NULL,
                               out_T, out_ps, &g.info) != 0) {
        rc = 1;
        goto cleanup;
    }
    if (check_guards(&g, "integrate_grid") != 0) {
        rc = 1;
        goto cleanup;
    }
    if (g.info.converged != 1 || g.info.iterations != 2) {
        fprintf(stderr, "FAIL: integrate_grid unexpected info\n");
        rc = 1;
        goto cleanup;
    }

    /* 6. v0.1 openlbm_create preserves legacy power-of-two default grid sizing (T63 -> 128x256) */
    {
        OpenLBMConfig cfg63;
        openlbm_default_config(&cfg63, 63, 2);
        OpenLBMHandle* h63 = openlbm_create(&cfg63);
        if (!h63) {
            fprintf(stderr, "FAIL: v0.1 openlbm_create T63L2 returned NULL\n");
            rc = 1;
            goto cleanup;
        }
        const int lat63 = openlbm_get_nlat(h63);
        const int lon63 = openlbm_get_nlon(h63);
        openlbm_destroy(h63);
        if (lat63 != 128 || lon63 != 256) {
            fprintf(stderr, "FAIL: v0.1 T63 expected legacy 128x256, got %dx%d\n", lat63, lon63);
            rc = 1;
            goto cleanup;
        }
    }

cleanup:
    free(f_spec);
    free(x_spec);
    free(f_T);
    free(out_T);
    free(out_ps);
    openlbm_destroy(h);
    return rc;
}
