/* Compiled against the current cpp/include/openlbm/c_api.hpp to verify
 * exact sizeof/offsetof agreement with the v0.1 caller translation unit.
 */
#include "openlbm/c_api.hpp"
#include <stddef.h>
#include <stdio.h>

size_t v01_sizeof_config(void);
size_t v01_sizeof_solve_info(void);
size_t v01_offset_converged(void);
size_t v01_offset_iterations(void);
size_t v01_offset_matvecs(void);
size_t v01_offset_rel_residual(void);
size_t v01_offset_abs_residual(void);
size_t v01_offset_elapsed_sec(void);
int run_v01_caller_checks(void);

int main(void) {
    if (sizeof(OpenLBMConfig) != v01_sizeof_config()) {
        fprintf(stderr, "FAIL: sizeof(OpenLBMConfig)=%zu != v0.1 %zu\n", sizeof(OpenLBMConfig),
                v01_sizeof_config());
        return 1;
    }
    if (sizeof(OpenLBMSolveInfo) != v01_sizeof_solve_info()) {
        fprintf(stderr, "FAIL: sizeof(OpenLBMSolveInfo)=%zu != v0.1 %zu\n",
                sizeof(OpenLBMSolveInfo), v01_sizeof_solve_info());
        return 1;
    }
    if (offsetof(OpenLBMSolveInfo, converged) != v01_offset_converged() ||
        offsetof(OpenLBMSolveInfo, iterations) != v01_offset_iterations() ||
        offsetof(OpenLBMSolveInfo, matvecs) != v01_offset_matvecs() ||
        offsetof(OpenLBMSolveInfo, rel_residual) != v01_offset_rel_residual() ||
        offsetof(OpenLBMSolveInfo, abs_residual) != v01_offset_abs_residual() ||
        offsetof(OpenLBMSolveInfo, elapsed_sec) != v01_offset_elapsed_sec()) {
        fprintf(stderr, "FAIL: OpenLBMSolveInfo field offset mismatch vs v0.1\n");
        return 1;
    }
    printf("sizeof_solve_info=%zu\n", sizeof(OpenLBMSolveInfo));
    printf("sizeof_solve_info_ex=%zu\n", sizeof(OpenLBMSolveInfoEx));
    return run_v01_caller_checks();
}
