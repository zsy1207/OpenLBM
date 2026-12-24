/* Verifies struct_size negotiation on all four openlbm_*_ex() C ABI functions
 * (exact, smaller with canary guard, larger zero-filled, NULL, and invalid).
 */
#include "openlbm/c_api.hpp"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CANARY 0xDEADBEEFCAFEBABEULL

typedef struct SmallInfoEx {
    size_t struct_size;
    int converged;
    int iterations;
    int matvecs;
    double rel_residual;
    double abs_residual;
    double elapsed_sec;
} SmallInfoEx;

typedef struct GuardedSmallInfoEx {
    SmallInfoEx info;
    uint64_t guard_after[4];
} GuardedSmallInfoEx;

typedef struct LargerInfoEx {
    OpenLBMSolveInfoEx base;
    uint64_t future_fields[4];
} LargerInfoEx;

int main(void) {
    OpenLBMConfig cfg;
    openlbm_default_config(&cfg, 3, 2);
    cfg.pi_damping = 0.0;
    OpenLBMHandle* h = openlbm_create(&cfg);
    if (!h) return 1;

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
        free(f_spec);
        free(x_spec);
        free(f_T);
        free(out_T);
        free(out_ps);
        openlbm_destroy(h);
        return 1;
    }

    f_spec[(size_t)3 * (size_t)nlev * (size_t)nmodes] = 1e-8;
    f_T[0] = 1e-5;
    int rc = 0;

    /* 1. Exact struct_size on openlbm_solve_steady_spec_ex (GMRES & BiCGSTAB) */
    for (int solver_type = OPENLBM_SOLVER_GMRES; solver_type <= OPENLBM_SOLVER_BICGSTAB;
         ++solver_type) {
        OpenLBMSolveInfoEx ex;
        memset(&ex, 0xCC, sizeof(ex));
        ex.struct_size = sizeof(ex);
        if (openlbm_solve_steady_spec_ex(h, f_spec, x_spec, 1e-8, 100, 30, solver_type, &ex) != 0) {
            fprintf(stderr, "FAIL: exact openlbm_solve_steady_spec_ex failed: %s\n",
                    openlbm_last_error(h));
            rc = 1;
            goto cleanup;
        }
        if (ex.struct_size != sizeof(OpenLBMSolveInfoEx) || ex.converged != 0 ||
            fabs(ex.rel_residual - 1.0) > 1e-12 || fabs(ex.abs_residual - 1e-8) > 1e-20 ||
            ex.pinned_converged != 1 || ex.pinned_rel_residual > 1e-12) {
            fprintf(stderr, "FAIL: unexpected exact OpenLBMSolveInfoEx values for solver %d\n",
                    solver_type);
            rc = 1;
            goto cleanup;
        }
    }

    /* 2. Smaller caller struct_size: must not write past caller buffer */
    GuardedSmallInfoEx small_g;
    memset(&small_g, 0, sizeof(small_g));
    small_g.info.struct_size = sizeof(SmallInfoEx);
    for (size_t i = 0; i < 4; ++i)
        small_g.guard_after[i] = CANARY;
    if (openlbm_solve_steady_spec_ex(h, f_spec, x_spec, 1e-8, 100, 30, OPENLBM_SOLVER_GMRES,
                                     (OpenLBMSolveInfoEx*)&small_g.info) != 0) {
        fprintf(stderr, "FAIL: smaller openlbm_solve_steady_spec_ex failed\n");
        rc = 1;
        goto cleanup;
    }
    for (size_t i = 0; i < 4; ++i) {
        if (small_g.guard_after[i] != CANARY) {
            fprintf(stderr, "FAIL: smaller struct_size overflowed guard_after[%zu]\n", i);
            rc = 1;
            goto cleanup;
        }
    }
    if (small_g.info.struct_size != sizeof(SmallInfoEx) || small_g.info.converged != 0 ||
        fabs(small_g.info.rel_residual - 1.0) > 1e-12) {
        fprintf(stderr, "FAIL: smaller struct_size values mismatch\n");
        rc = 1;
        goto cleanup;
    }

    /* 3. Larger caller struct_size: must zero trailing bytes and report populated size */
    LargerInfoEx larger;
    memset(&larger, 0xFF, sizeof(larger));
    larger.base.struct_size = sizeof(LargerInfoEx);
    if (openlbm_solve_steady_spec_ex(h, f_spec, x_spec, 1e-8, 100, 30, OPENLBM_SOLVER_GMRES,
                                     &larger.base) != 0) {
        fprintf(stderr, "FAIL: larger openlbm_solve_steady_spec_ex failed\n");
        rc = 1;
        goto cleanup;
    }
    if (larger.base.struct_size != sizeof(OpenLBMSolveInfoEx) ||
        larger.base.pinned_converged != 1) {
        fprintf(stderr, "FAIL: larger struct_size header/fields mismatch\n");
        rc = 1;
        goto cleanup;
    }
    for (size_t i = 0; i < 4; ++i) {
        if (larger.future_fields[i] != 0) {
            fprintf(stderr, "FAIL: larger struct_size did not zero future_fields[%zu]\n", i);
            rc = 1;
            goto cleanup;
        }
    }

    /* 4. NULL info_ex succeeds on all four *_ex entry points */
    if (openlbm_solve_steady_spec_ex(h, f_spec, x_spec, 1e-8, 100, 30, OPENLBM_SOLVER_GMRES,
                                     NULL) != 0 ||
        openlbm_solve_steady_grid_ex(h, NULL, NULL, f_T, NULL, 1, 1e-8, 100, 30,
                                     OPENLBM_SOLVER_GMRES, NULL, NULL, NULL, NULL, out_T, out_ps,
                                     NULL) != 0 ||
        openlbm_integrate_spec_ex(h, NULL, f_spec, 1800.0, 2, OPENLBM_SCHEME_RK4, x_spec, NULL) !=
            0 ||
        openlbm_integrate_grid_ex(h, NULL, NULL, f_T, NULL, 1, 1800.0, 2, OPENLBM_SCHEME_RK4, NULL,
                                  NULL, NULL, NULL, out_T, out_ps, NULL) != 0) {
        fprintf(stderr, "FAIL: NULL info_ex failed on one of *_ex functions\n");
        rc = 1;
        goto cleanup;
    }

    /* 5. Exact struct_size on solve_steady_grid_ex, integrate_spec_ex, and integrate_grid_ex */
    OpenLBMSolveInfoEx grid_ex;
    memset(&grid_ex, 0xCC, sizeof(grid_ex));
    grid_ex.struct_size = sizeof(grid_ex);
    if (openlbm_solve_steady_grid_ex(h, NULL, NULL, f_T, NULL, 1, 1e-8, 100, 30,
                                     OPENLBM_SOLVER_GMRES, NULL, NULL, NULL, NULL, out_T, out_ps,
                                     &grid_ex) != 0 ||
        grid_ex.struct_size != sizeof(OpenLBMSolveInfoEx) || grid_ex.converged != 1 ||
        grid_ex.pinned_converged != 1) {
        fprintf(stderr, "FAIL: openlbm_solve_steady_grid_ex unexpected info\n");
        rc = 1;
        goto cleanup;
    }

    OpenLBMSolveInfoEx int_spec_ex;
    memset(&int_spec_ex, 0xCC, sizeof(int_spec_ex));
    int_spec_ex.struct_size = sizeof(int_spec_ex);
    if (openlbm_integrate_spec_ex(h, NULL, f_spec, 1800.0, 3, OPENLBM_SCHEME_RK4, x_spec,
                                  &int_spec_ex) != 0 ||
        int_spec_ex.struct_size != sizeof(OpenLBMSolveInfoEx) || int_spec_ex.converged != 1 ||
        int_spec_ex.pinned_converged != 1 || int_spec_ex.iterations != 3) {
        fprintf(stderr, "FAIL: openlbm_integrate_spec_ex unexpected info\n");
        rc = 1;
        goto cleanup;
    }

    OpenLBMSolveInfoEx int_grid_ex;
    memset(&int_grid_ex, 0xCC, sizeof(int_grid_ex));
    int_grid_ex.struct_size = sizeof(int_grid_ex);
    if (openlbm_integrate_grid_ex(h, NULL, NULL, f_T, NULL, 1, 1800.0, 4,
                                  OPENLBM_SCHEME_SEMI_IMPLICIT, NULL, NULL, NULL, NULL, out_T,
                                  out_ps, &int_grid_ex) != 0 ||
        int_grid_ex.struct_size != sizeof(OpenLBMSolveInfoEx) || int_grid_ex.converged != 1 ||
        int_grid_ex.pinned_converged != 1 || int_grid_ex.iterations != 4) {
        fprintf(stderr, "FAIL: openlbm_integrate_grid_ex unexpected info\n");
        rc = 1;
        goto cleanup;
    }

    /* 6. Invalid struct_size (0 and < sizeof(size_t)) rejected on all four *_ex entry points */
    const size_t bad_sizes[2] = {0, sizeof(size_t) - 1};
    for (size_t bi = 0; bi < 2; ++bi) {
        OpenLBMSolveInfoEx bad;
        memset(&bad, 0, sizeof(bad));
        bad.struct_size = bad_sizes[bi];
        if (openlbm_solve_steady_spec_ex(h, f_spec, x_spec, 1e-8, 100, 30, OPENLBM_SOLVER_GMRES,
                                         &bad) != -1 ||
            openlbm_solve_steady_grid_ex(h, NULL, NULL, f_T, NULL, 1, 1e-8, 100, 30,
                                         OPENLBM_SOLVER_GMRES, NULL, NULL, NULL, NULL, out_T,
                                         out_ps, &bad) != -1 ||
            openlbm_integrate_spec_ex(h, NULL, f_spec, 1800.0, 2, OPENLBM_SCHEME_RK4, x_spec,
                                      &bad) != -1 ||
            openlbm_integrate_grid_ex(h, NULL, NULL, f_T, NULL, 1, 1800.0, 2, OPENLBM_SCHEME_RK4,
                                      NULL, NULL, NULL, NULL, out_T, out_ps, &bad) != -1) {
            fprintf(stderr, "FAIL: invalid struct_size=%zu should return -1\n", bad_sizes[bi]);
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
