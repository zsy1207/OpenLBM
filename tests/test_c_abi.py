"""C ABI binary-compatibility tests for OpenLBM.

Verifies that:
1. ``OpenLBMSolveInfo`` preserves the exact v0.1 binary layout (40 bytes on x86-64).
2. A C translation unit compiled against the v0.1 ``OpenLBMSolveInfo`` definition can
   call all four original solve/integrate symbols in ``libopenlbm.so`` without any
   out-of-bounds writes past the v0.1 struct.
3. ``openlbm_get_last_solve_info()`` exposes extended diagnostics (``pinned_*``) via
   the sized ``OpenLBMSolveInfoEx`` struct with forward/backward size negotiation.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from openlbm.core import OpenLBMSolveInfo, OpenLBMSolveInfoEx, find_library

REPO_ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIR = REPO_ROOT / "cpp" / "include"


def _find_c_compiler() -> str:
    for candidate in ("gcc", "cc", "clang"):
        found = shutil.which(candidate)
        if found:
            return found
    pytest.skip("No C compiler (gcc/cc/clang) available on PATH")


def _compile_and_run(tmp_path: Path, sources: dict[str, str], exe_name: str) -> subprocess.CompletedProcess[str]:
    cc = _find_c_compiler()
    lib_path = find_library()
    src_paths: list[str] = []
    for name, code in sources.items():
        p = tmp_path / name
        p.write_text(code, encoding="utf-8")
        src_paths.append(str(p))

    exe = tmp_path / exe_name
    cmd = [
        cc,
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{INCLUDE_DIR}",
        *src_paths,
        str(lib_path),
        f"-Wl,-rpath,{lib_path.parent}",
        "-lm",
        "-o",
        str(exe),
    ]
    build = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert build.returncode == 0, (
        f"C compilation failed (rc={build.returncode}):\n"
        f"CMD: {' '.join(cmd)}\nSTDOUT:\n{build.stdout}\nSTDERR:\n{build.stderr}"
    )

    env = os.environ.copy()
    run = subprocess.run([str(exe)], capture_output=True, text=True, env=env, check=False)
    assert run.returncode == 0, (
        f"C ABI test binary failed (rc={run.returncode}):\n"
        f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
    )
    return run


def test_v01_header_binary_compatibility(tmp_path: Path) -> None:
    """Old v0.1 C header layout matches current header and never overflows caller buffers."""
    # TU 1: compiled ONLY against the literal v0.1 struct/function declarations
    v01_caller_c = r"""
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
int openlbm_solve_steady_spec(
    const OpenLBMHandle* handle, const double* f_spec, double* x_spec,
    double tol, int max_iter, int restart, int solver_type, OpenLBMSolveInfo* info
);
int openlbm_solve_steady_grid(
    const OpenLBMHandle* handle,
    const double* f_vor, const double* f_div, const double* f_T, const double* f_ps,
    int f_ps_is_pa, double tol, int max_iter, int restart, int solver_type,
    double* out_u, double* out_v, double* out_vor, double* out_div, double* out_T, double* out_ps,
    OpenLBMSolveInfo* info
);
int openlbm_integrate_spec(
    const OpenLBMHandle* handle, const double* x0_spec, const double* f_spec,
    double dt, int nsteps, int scheme, double* x_out_spec, OpenLBMSolveInfo* info
);
int openlbm_integrate_grid(
    const OpenLBMHandle* handle,
    const double* f_vor, const double* f_div, const double* f_T, const double* f_ps,
    int f_ps_is_pa, double dt, int nsteps, int scheme,
    double* out_u, double* out_v, double* out_vor, double* out_div, double* out_T, double* out_ps,
    OpenLBMSolveInfo* info
);

#define CANARY 0xA5A5A5A55A5A5A5AULL

typedef struct GuardedSolveInfo {
    uint64_t guard_before[4];
    OpenLBMSolveInfo info;
    uint64_t guard_after[8];
} GuardedSolveInfo;

static void init_guarded(GuardedSolveInfo* g) {
    memset(g, 0, sizeof(*g));
    for (size_t i = 0; i < 4; ++i) g->guard_before[i] = CANARY;
    for (size_t i = 0; i < 8; ++i) g->guard_after[i] = CANARY;
}

static int check_guards(const GuardedSolveInfo* g, const char* label) {
    for (size_t i = 0; i < 4; ++i) {
        if (g->guard_before[i] != CANARY) {
            fprintf(stderr, "FAIL [%s]: guard_before[%zu] corrupted: 0x%llx\n",
                    label, i, (unsigned long long)g->guard_before[i]);
            return 1;
        }
    }
    for (size_t i = 0; i < 8; ++i) {
        if (g->guard_after[i] != CANARY) {
            fprintf(stderr, "FAIL [%s]: guard_after[%zu] corrupted: 0x%llx\n",
                    label, i, (unsigned long long)g->guard_after[i]);
            return 1;
        }
    }
    return 0;
}

size_t v01_sizeof_solve_info(void) { return sizeof(OpenLBMSolveInfo); }
size_t v01_offset_converged(void) { return offsetof(OpenLBMSolveInfo, converged); }
size_t v01_offset_iterations(void) { return offsetof(OpenLBMSolveInfo, iterations); }
size_t v01_offset_matvecs(void) { return offsetof(OpenLBMSolveInfo, matvecs); }
size_t v01_offset_rel_residual(void) { return offsetof(OpenLBMSolveInfo, rel_residual); }
size_t v01_offset_abs_residual(void) { return offsetof(OpenLBMSolveInfo, abs_residual); }
size_t v01_offset_elapsed_sec(void) { return offsetof(OpenLBMSolveInfo, elapsed_sec); }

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
        return 1;
    }

    /* Incompatible global-mean mass source at T3L2 rest */
    f_spec[3 * nlev * nmodes] = 1e-8;
    GuardedSolveInfo g;

    /* 1. openlbm_solve_steady_spec (GMRES) */
    init_guarded(&g);
    if (openlbm_solve_steady_spec(h, f_spec, x_spec, 1e-8, 100, 30, 0, &g.info) != 0) return 1;
    if (check_guards(&g, "solve_steady_spec_gmres") != 0) return 1;
    if (g.info.converged != 0 || fabs(g.info.rel_residual - 1.0) > 1e-12) {
        fprintf(stderr, "FAIL: GMRES expected converged=0, rel_res=1.0; got %d, %.15g\n",
                g.info.converged, g.info.rel_residual);
        return 1;
    }

    /* 2. openlbm_solve_steady_spec (BiCGSTAB) */
    init_guarded(&g);
    if (openlbm_solve_steady_spec(h, f_spec, x_spec, 1e-8, 100, 30, 1, &g.info) != 0) return 1;
    if (check_guards(&g, "solve_steady_spec_bicgstab") != 0) return 1;
    if (g.info.converged != 0 || fabs(g.info.rel_residual - 1.0) > 1e-12) {
        fprintf(stderr, "FAIL: BiCGSTAB expected converged=0, rel_res=1.0; got %d, %.15g\n",
                g.info.converged, g.info.rel_residual);
        return 1;
    }

    /* 3. openlbm_solve_steady_grid */
    f_T[0] = 1e-5;
    init_guarded(&g);
    if (openlbm_solve_steady_grid(
            h, NULL, NULL, f_T, NULL, 1, 1e-8, 100, 30, 0,
            NULL, NULL, NULL, NULL, out_T, out_ps, &g.info) != 0) return 1;
    if (check_guards(&g, "solve_steady_grid") != 0) return 1;
    if (g.info.converged != 1) {
        fprintf(stderr, "FAIL: solve_steady_grid expected converged=1\n");
        return 1;
    }

    /* 4. openlbm_integrate_spec */
    init_guarded(&g);
    if (openlbm_integrate_spec(h, NULL, f_spec, 1800.0, 2, 0, x_spec, &g.info) != 0) return 1;
    if (check_guards(&g, "integrate_spec") != 0) return 1;
    if (g.info.converged != 1 || g.info.iterations != 2) {
        fprintf(stderr, "FAIL: integrate_spec unexpected info\n");
        return 1;
    }

    /* 5. openlbm_integrate_grid */
    init_guarded(&g);
    if (openlbm_integrate_grid(
            h, NULL, NULL, f_T, NULL, 1, 1800.0, 2, 0,
            NULL, NULL, NULL, NULL, out_T, out_ps, &g.info) != 0) return 1;
    if (check_guards(&g, "integrate_grid") != 0) return 1;
    if (g.info.converged != 1 || g.info.iterations != 2) {
        fprintf(stderr, "FAIL: integrate_grid unexpected info\n");
        return 1;
    }

    free(f_spec);
    free(x_spec);
    free(f_T);
    free(out_T);
    free(out_ps);
    openlbm_destroy(h);
    return 0;
}
"""

    # TU 2: compiled against the current cpp/include/openlbm/c_api.hpp
    current_header_c = r"""
#include "openlbm/c_api.hpp"
#include <stddef.h>
#include <stdio.h>

size_t v01_sizeof_solve_info(void);
size_t v01_offset_converged(void);
size_t v01_offset_iterations(void);
size_t v01_offset_matvecs(void);
size_t v01_offset_rel_residual(void);
size_t v01_offset_abs_residual(void);
size_t v01_offset_elapsed_sec(void);
int run_v01_caller_checks(void);

int main(void) {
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
"""

    run = _compile_and_run(
        tmp_path,
        {"v01_caller.c": v01_caller_c, "current_header.c": current_header_c},
        "test_v01_abi",
    )
    sizes: dict[str, int] = {}
    for line in run.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            sizes[k.strip()] = int(v.strip())
    assert ctypes.sizeof(OpenLBMSolveInfo) == sizes["sizeof_solve_info"]
    assert ctypes.sizeof(OpenLBMSolveInfoEx) == sizes["sizeof_solve_info_ex"]
    assert sizes["sizeof_solve_info_ex"] > sizes["sizeof_solve_info"]


def test_get_last_solve_info_size_negotiation(tmp_path: Path) -> None:
    """openlbm_get_last_solve_info enforces struct_size for exact, smaller, larger, and invalid callers."""
    size_neg_c = r"""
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
    const int nmodes = openlbm_get_nmodes(h);
    const int state_size = openlbm_get_state_size(h);
    double* f_spec = (double*)calloc((size_t)state_size, sizeof(double));
    double* x_spec = (double*)calloc((size_t)state_size, sizeof(double));
    f_spec[3 * nlev * nmodes] = 1e-8;

    /* Passing NULL for v0.1 info still populates openlbm_get_last_solve_info() */
    if (openlbm_solve_steady_spec(h, f_spec, x_spec, 1e-8, 100, 30, OPENLBM_SOLVER_GMRES, NULL) != 0) {
        fprintf(stderr, "FAIL: solve_steady_spec failed\n");
        return 1;
    }

    /* 1. Exact struct_size */
    OpenLBMSolveInfoEx ex;
    memset(&ex, 0xCC, sizeof(ex));
    ex.struct_size = sizeof(ex);
    if (openlbm_get_last_solve_info(h, &ex) != 0) {
        fprintf(stderr, "FAIL: exact openlbm_get_last_solve_info failed: %s\n", openlbm_last_error(h));
        return 1;
    }
    if (ex.struct_size != sizeof(OpenLBMSolveInfoEx) ||
        ex.converged != 0 ||
        fabs(ex.rel_residual - 1.0) > 1e-12 ||
        fabs(ex.abs_residual - 1e-8) > 1e-20 ||
        ex.pinned_converged != 1 ||
        ex.pinned_rel_residual > 1e-12) {
        fprintf(stderr, "FAIL: unexpected exact OpenLBMSolveInfoEx values\n");
        return 1;
    }

    /* 2. Smaller caller struct_size: must not write past caller buffer */
    GuardedSmallInfoEx small_g;
    memset(&small_g, 0, sizeof(small_g));
    small_g.info.struct_size = sizeof(SmallInfoEx);
    for (size_t i = 0; i < 4; ++i) small_g.guard_after[i] = CANARY;
    if (openlbm_get_last_solve_info(h, (OpenLBMSolveInfoEx*)&small_g.info) != 0) {
        fprintf(stderr, "FAIL: smaller openlbm_get_last_solve_info failed\n");
        return 1;
    }
    for (size_t i = 0; i < 4; ++i) {
        if (small_g.guard_after[i] != CANARY) {
            fprintf(stderr, "FAIL: smaller struct_size overflowed guard_after[%zu]\n", i);
            return 1;
        }
    }
    if (small_g.info.struct_size != sizeof(SmallInfoEx) ||
        small_g.info.converged != 0 ||
        fabs(small_g.info.rel_residual - 1.0) > 1e-12) {
        fprintf(stderr, "FAIL: smaller struct_size values mismatch\n");
        return 1;
    }

    /* 3. Larger caller struct_size: must zero trailing bytes and report populated size */
    LargerInfoEx larger;
    memset(&larger, 0xFF, sizeof(larger));
    larger.base.struct_size = sizeof(LargerInfoEx);
    if (openlbm_get_last_solve_info(h, &larger.base) != 0) {
        fprintf(stderr, "FAIL: larger openlbm_get_last_solve_info failed\n");
        return 1;
    }
    if (larger.base.struct_size != sizeof(OpenLBMSolveInfoEx) ||
        larger.base.pinned_converged != 1) {
        fprintf(stderr, "FAIL: larger struct_size header/fields mismatch\n");
        return 1;
    }
    for (size_t i = 0; i < 4; ++i) {
        if (larger.future_fields[i] != 0) {
            fprintf(stderr, "FAIL: larger struct_size did not zero future_fields[%zu]\n", i);
            return 1;
        }
    }

    /* 4. Invalid struct_size (0 and < sizeof(size_t)) and NULL pointers */
    OpenLBMSolveInfoEx bad;
    memset(&bad, 0, sizeof(bad));
    if (openlbm_get_last_solve_info(h, &bad) != -1) {
        fprintf(stderr, "FAIL: struct_size=0 should return -1\n");
        return 1;
    }
    bad.struct_size = sizeof(size_t) - 1;
    if (openlbm_get_last_solve_info(h, &bad) != -1) {
        fprintf(stderr, "FAIL: struct_size < sizeof(size_t) should return -1\n");
        return 1;
    }
    if (openlbm_get_last_solve_info(NULL, &ex) != -1 ||
        openlbm_get_last_solve_info(h, NULL) != -1) {
        fprintf(stderr, "FAIL: NULL handle/info_ex should return -1\n");
        return 1;
    }

    free(f_spec);
    free(x_spec);
    openlbm_destroy(h);
    return 0;
}
"""
    _compile_and_run(tmp_path, {"size_neg.c": size_neg_c}, "test_size_neg")
