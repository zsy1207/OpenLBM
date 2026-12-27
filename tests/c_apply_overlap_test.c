/* Contract for the public dry linear operator: equal-length input/output ranges
 * may be adjacent, but overlap must fail before any caller storage is touched. */
#include "openlbm/c_api.hpp"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check_ranges(OpenLBMHandle* h) {
    const size_t n = (size_t)openlbm_get_state_size(h);
    const size_t bytes = 2 * n * sizeof(double);
    double* arena = (double*)malloc(bytes);
    double* before = (double*)malloc(bytes);
    double* ref = (double*)malloc(n * sizeof(double));
    int ok = 0;
    const size_t offsets[][2] = {{0, 0}, {0, 1}, {1, 0}, {0, n - 1}, {n - 1, 0}, {0, n}, {n, 0}};
    if (!arena || !before || !ref) goto done;
    for (size_t k = 0; k < sizeof(offsets) / sizeof(offsets[0]); ++k) {
        const size_t x = offsets[k][0], y = offsets[k][1];
        for (size_t i = 0; i < 2 * n; ++i)
            arena[i] = (double)(i % 37) * 0.03125 - 0.25;
        memcpy(before, arena, bytes);
        if (x == n || y == n) {
            if (openlbm_apply_operator(h, before + x, ref) != 0 ||
                openlbm_apply_operator(h, arena + x, arena + y) != 0 ||
                memcmp(before + x, arena + x, n * sizeof(double)) ||
                memcmp(ref, arena + y, n * sizeof(double)))
                goto done;
        } else {
            if (openlbm_apply_operator(h, arena + x, arena + y) != -1 ||
                !strstr(openlbm_last_error(h), "overlap") || memcmp(before, arena, bytes))
                goto done;
        }
    }
    ok = 1;
done:
    free(ref);
    free(before);
    free(arena);
    return ok;
}

int main(void) {
    OpenLBMConfig cfg;
    openlbm_default_config(&cfg, 5, 3);
    cfg.num_threads = 1;
    OpenLBMHandle* h = openlbm_create(&cfg);
    if (!h) return 1;
    int ok = check_ranges(h);
    const size_t n3d =
        (size_t)openlbm_get_nlat(h) * (size_t)openlbm_get_nlon(h) * (size_t)openlbm_get_nlev(h);
    double* u = (double*)malloc(n3d * sizeof(double));
    if (ok && u) {
        for (size_t i = 0; i < n3d; ++i)
            u[i] = (double)(i % 9) * 0.125;
        ok = openlbm_set_basic_state_grid(h, u, NULL, NULL, NULL) == 0 && check_ranges(h);
    } else {
        ok = 0;
    }
    if (!ok) fprintf(stderr, "apply_operator overlap contract failed: %s\n", openlbm_last_error(h));
    free(u);
    openlbm_destroy(h);
    return ok ? 0 : 1;
}
