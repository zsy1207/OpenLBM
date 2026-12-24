"""C ABI binary-compatibility and concurrent-diagnostics tests for OpenLBM.

Verifies that:
1. ``OpenLBMSolveInfo`` preserves the exact v0.1 binary layout (40 bytes on x86-64).
2. A C translation unit compiled against the v0.1 ``OpenLBMSolveInfo`` definition can
   call all four original solve/integrate symbols in ``libopenlbm.so`` without any
   out-of-bounds writes past the v0.1 struct.
3. The single-call ``openlbm_*_ex()`` entry points expose extended diagnostics
   (``pinned_*``) directly via the sized ``OpenLBMSolveInfoEx`` struct with
   forward/backward size negotiation and no shared mutable handle record.
4. Concurrent solve and integrate calls sharing one ``DryLBM`` handle each receive
   their own isolated extended ``SolveInfo`` diagnostics and solutions.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np
import pytest

from openlbm import DryLBM, SolverType, TimeScheme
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


def test_extended_solve_and_integrate_size_negotiation(tmp_path: Path) -> None:
    """Single-call openlbm_*_ex() functions enforce struct_size for exact, smaller, larger, NULL, and invalid callers."""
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
    if (!f_spec || !x_spec || !f_T || !out_T || !out_ps) return 1;

    f_spec[3 * nlev * nmodes] = 1e-8;
    f_T[0] = 1e-5;

    /* 1. Exact struct_size on openlbm_solve_steady_spec_ex (GMRES & BiCGSTAB) */
    for (int solver_type = OPENLBM_SOLVER_GMRES; solver_type <= OPENLBM_SOLVER_BICGSTAB; ++solver_type) {
        OpenLBMSolveInfoEx ex;
        memset(&ex, 0xCC, sizeof(ex));
        ex.struct_size = sizeof(ex);
        if (openlbm_solve_steady_spec_ex(h, f_spec, x_spec, 1e-8, 100, 30, solver_type, &ex) != 0) {
            fprintf(stderr, "FAIL: exact openlbm_solve_steady_spec_ex failed: %s\n", openlbm_last_error(h));
            return 1;
        }
        if (ex.struct_size != sizeof(OpenLBMSolveInfoEx) ||
            ex.converged != 0 ||
            fabs(ex.rel_residual - 1.0) > 1e-12 ||
            fabs(ex.abs_residual - 1e-8) > 1e-20 ||
            ex.pinned_converged != 1 ||
            ex.pinned_rel_residual > 1e-12) {
            fprintf(stderr, "FAIL: unexpected exact OpenLBMSolveInfoEx values for solver %d\n", solver_type);
            return 1;
        }
    }

    /* 2. Smaller caller struct_size: must not write past caller buffer */
    GuardedSmallInfoEx small_g;
    memset(&small_g, 0, sizeof(small_g));
    small_g.info.struct_size = sizeof(SmallInfoEx);
    for (size_t i = 0; i < 4; ++i) small_g.guard_after[i] = CANARY;
    if (openlbm_solve_steady_spec_ex(
            h, f_spec, x_spec, 1e-8, 100, 30, OPENLBM_SOLVER_GMRES, (OpenLBMSolveInfoEx*)&small_g.info) != 0) {
        fprintf(stderr, "FAIL: smaller openlbm_solve_steady_spec_ex failed\n");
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
    if (openlbm_solve_steady_spec_ex(h, f_spec, x_spec, 1e-8, 100, 30, OPENLBM_SOLVER_GMRES, &larger.base) != 0) {
        fprintf(stderr, "FAIL: larger openlbm_solve_steady_spec_ex failed\n");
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

    /* 4. NULL info_ex succeeds on all four *_ex entry points */
    if (openlbm_solve_steady_spec_ex(h, f_spec, x_spec, 1e-8, 100, 30, OPENLBM_SOLVER_GMRES, NULL) != 0 ||
        openlbm_solve_steady_grid_ex(
            h, NULL, NULL, f_T, NULL, 1, 1e-8, 100, 30, OPENLBM_SOLVER_GMRES,
            NULL, NULL, NULL, NULL, out_T, out_ps, NULL) != 0 ||
        openlbm_integrate_spec_ex(h, NULL, f_spec, 1800.0, 2, OPENLBM_SCHEME_RK4, x_spec, NULL) != 0 ||
        openlbm_integrate_grid_ex(
            h, NULL, NULL, f_T, NULL, 1, 1800.0, 2, OPENLBM_SCHEME_RK4,
            NULL, NULL, NULL, NULL, out_T, out_ps, NULL) != 0) {
        fprintf(stderr, "FAIL: NULL info_ex failed on one of *_ex functions\n");
        return 1;
    }

    /* 5. Exact struct_size on solve_steady_grid_ex, integrate_spec_ex, and integrate_grid_ex */
    OpenLBMSolveInfoEx grid_ex;
    memset(&grid_ex, 0xCC, sizeof(grid_ex));
    grid_ex.struct_size = sizeof(grid_ex);
    if (openlbm_solve_steady_grid_ex(
            h, NULL, NULL, f_T, NULL, 1, 1e-8, 100, 30, OPENLBM_SOLVER_GMRES,
            NULL, NULL, NULL, NULL, out_T, out_ps, &grid_ex) != 0 ||
        grid_ex.struct_size != sizeof(OpenLBMSolveInfoEx) ||
        grid_ex.converged != 1 ||
        grid_ex.pinned_converged != 1) {
        fprintf(stderr, "FAIL: openlbm_solve_steady_grid_ex unexpected info\n");
        return 1;
    }

    OpenLBMSolveInfoEx int_spec_ex;
    memset(&int_spec_ex, 0xCC, sizeof(int_spec_ex));
    int_spec_ex.struct_size = sizeof(int_spec_ex);
    if (openlbm_integrate_spec_ex(h, NULL, f_spec, 1800.0, 3, OPENLBM_SCHEME_RK4, x_spec, &int_spec_ex) != 0 ||
        int_spec_ex.struct_size != sizeof(OpenLBMSolveInfoEx) ||
        int_spec_ex.converged != 1 ||
        int_spec_ex.pinned_converged != 1 ||
        int_spec_ex.iterations != 3) {
        fprintf(stderr, "FAIL: openlbm_integrate_spec_ex unexpected info\n");
        return 1;
    }

    OpenLBMSolveInfoEx int_grid_ex;
    memset(&int_grid_ex, 0xCC, sizeof(int_grid_ex));
    int_grid_ex.struct_size = sizeof(int_grid_ex);
    if (openlbm_integrate_grid_ex(
            h, NULL, NULL, f_T, NULL, 1, 1800.0, 4, OPENLBM_SCHEME_SEMI_IMPLICIT,
            NULL, NULL, NULL, NULL, out_T, out_ps, &int_grid_ex) != 0 ||
        int_grid_ex.struct_size != sizeof(OpenLBMSolveInfoEx) ||
        int_grid_ex.converged != 1 ||
        int_grid_ex.pinned_converged != 1 ||
        int_grid_ex.iterations != 4) {
        fprintf(stderr, "FAIL: openlbm_integrate_grid_ex unexpected info\n");
        return 1;
    }

    /* 6. Invalid struct_size (0 and < sizeof(size_t)) rejected on all four *_ex entry points */
    const size_t bad_sizes[2] = {0, sizeof(size_t) - 1};
    for (size_t bi = 0; bi < 2; ++bi) {
        OpenLBMSolveInfoEx bad;
        memset(&bad, 0, sizeof(bad));
        bad.struct_size = bad_sizes[bi];
        if (openlbm_solve_steady_spec_ex(h, f_spec, x_spec, 1e-8, 100, 30, OPENLBM_SOLVER_GMRES, &bad) != -1 ||
            openlbm_solve_steady_grid_ex(
                h, NULL, NULL, f_T, NULL, 1, 1e-8, 100, 30, OPENLBM_SOLVER_GMRES,
                NULL, NULL, NULL, NULL, out_T, out_ps, &bad) != -1 ||
            openlbm_integrate_spec_ex(h, NULL, f_spec, 1800.0, 2, OPENLBM_SCHEME_RK4, x_spec, &bad) != -1 ||
            openlbm_integrate_grid_ex(
                h, NULL, NULL, f_T, NULL, 1, 1800.0, 2, OPENLBM_SCHEME_RK4,
                NULL, NULL, NULL, NULL, out_T, out_ps, &bad) != -1) {
            fprintf(stderr, "FAIL: invalid struct_size=%zu should return -1\n", bad_sizes[bi]);
            return 1;
        }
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
    _compile_and_run(tmp_path, {"size_neg.c": size_neg_c}, "test_size_neg")


def test_concurrent_solve_and_integrate_diagnostics_isolation() -> None:
    """Concurrent solve and integrate calls on a single DryLBM handle receive isolated diagnostics."""
    with DryLBM(truncation=3, nlev=2, pi_damping=0.0, num_threads=1) as model:
        nlev = model.nlev
        nmodes = model.nmodes
        pi0_idx = 3 * nlev * nmodes

        # 1. Incompatible global-mean mass source (converged=False, pinned_converged=True)
        f_incompat = np.zeros(model.state_size, dtype=np.float64)
        f_incompat[pi0_idx] = 1e-8

        # 2. Compatible thermal forcing on n >= 1 (converged=True, pinned_converged=True)
        f_compat_T = np.zeros(model.state_size, dtype=np.float64)
        f_compat_T[2 * nlev * nmodes + 2] = 1e-5
        f_compat_T[2 * nlev * nmodes + nmodes + 3] = -5e-6

        # 3. Compatible vorticity forcing on n >= 1 (converged=True, pinned_converged=True)
        f_compat_vor = np.zeros(model.state_size, dtype=np.float64)
        f_compat_vor[1] = 2e-11
        f_compat_vor[nmodes + 2] = -1e-11

        # Compute sequential references and warm up the SEMI_IMPLICIT IMEX LU cache for dt=1800.0
        ref_incompat_gmres, ref_info_ig = model.solve_steady_spec(
            f_incompat, tol=1e-10, max_iter=100, solver=SolverType.GMRES
        )
        ref_incompat_bi, ref_info_ib = model.solve_steady_spec(
            f_incompat, tol=1e-10, max_iter=100, solver=SolverType.BICGSTAB
        )
        ref_compat_T, ref_info_ct = model.solve_steady_spec(
            f_compat_T, tol=1e-10, max_iter=100, solver=SolverType.GMRES
        )
        ref_compat_vor, ref_info_cv = model.solve_steady_spec(
            f_compat_vor, tol=1e-10, max_iter=100, solver=SolverType.BICGSTAB
        )
        ref_rk4, ref_info_rk4 = model.integrate_spec(
            f_spec=f_compat_T, dt=600.0, nsteps=3, scheme=TimeScheme.RK4
        )
        ref_imex, ref_info_imex = model.integrate_spec(
            f_spec=f_compat_vor, dt=1800.0, nsteps=5, scheme=TimeScheme.SEMI_IMPLICIT
        )

        assert ref_info_ig.converged is False and ref_info_ig.pinned_converged is True
        assert ref_info_ib.converged is False and ref_info_ib.pinned_converged is True
        assert ref_info_ct.converged is True and ref_info_ct.pinned_converged is True
        assert ref_info_cv.converged is True and ref_info_cv.pinned_converged is True
        assert ref_info_rk4.converged is True and ref_info_rk4.iterations == 3
        assert ref_info_imex.converged is True and ref_info_imex.iterations == 5

        n_workers = 6
        n_rounds = 12
        barrier = threading.Barrier(n_workers)

        def worker(wid: int) -> None:
            try:
                for _ in range(n_rounds):
                    barrier.wait(timeout=10.0)
                    if wid == 0:
                        x, info = model.solve_steady_spec(
                            f_incompat, tol=1e-10, max_iter=100, solver=SolverType.GMRES
                        )
                        assert info.converged is False
                        assert info.pinned_converged is True
                        assert info.rel_residual == pytest.approx(1.0, abs=1e-12)
                        assert info.abs_residual == pytest.approx(1e-8, abs=1e-18)
                        assert info.pinned_rel_residual < 1e-12
                        assert np.allclose(x, ref_incompat_gmres, rtol=1e-12, atol=1e-12)
                    elif wid == 1:
                        x, info = model.solve_steady_spec(
                            f_incompat, tol=1e-10, max_iter=100, solver=SolverType.BICGSTAB
                        )
                        assert info.converged is False
                        assert info.pinned_converged is True
                        assert info.rel_residual == pytest.approx(1.0, abs=1e-12)
                        assert info.abs_residual == pytest.approx(1e-8, abs=1e-18)
                        assert info.pinned_rel_residual < 1e-12
                        assert np.allclose(x, ref_incompat_bi, rtol=1e-12, atol=1e-12)
                    elif wid == 2:
                        x, info = model.solve_steady_spec(
                            f_compat_T, tol=1e-10, max_iter=100, solver=SolverType.GMRES
                        )
                        assert info.converged is True
                        assert info.pinned_converged is True
                        assert info.rel_residual < 1e-10
                        assert info.pinned_rel_residual < 1e-10
                        assert info.iterations == ref_info_ct.iterations
                        assert np.allclose(x, ref_compat_T, rtol=1e-12, atol=1e-12)
                    elif wid == 3:
                        x, info = model.solve_steady_spec(
                            f_compat_vor, tol=1e-10, max_iter=100, solver=SolverType.BICGSTAB
                        )
                        assert info.converged is True
                        assert info.pinned_converged is True
                        assert info.rel_residual < 1e-10
                        assert info.pinned_rel_residual < 1e-10
                        assert info.iterations == ref_info_cv.iterations
                        assert np.allclose(x, ref_compat_vor, rtol=1e-12, atol=1e-12)
                    elif wid == 4:
                        x, info = model.integrate_spec(
                            f_spec=f_compat_T, dt=600.0, nsteps=3, scheme=TimeScheme.RK4
                        )
                        assert info.converged is True
                        assert info.pinned_converged is True
                        assert info.iterations == 3
                        assert info.matvecs == ref_info_rk4.matvecs
                        assert np.allclose(x, ref_rk4, rtol=1e-12, atol=1e-12)
                    else:
                        x, info = model.integrate_spec(
                            f_spec=f_compat_vor, dt=1800.0, nsteps=5, scheme=TimeScheme.SEMI_IMPLICIT
                        )
                        assert info.converged is True
                        assert info.pinned_converged is True
                        assert info.iterations == 5
                        assert info.matvecs == ref_info_imex.matvecs
                        assert np.allclose(x, ref_imex, rtol=1e-12, atol=1e-12)
            except BaseException:
                barrier.abort()
                raise

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(worker, wid) for wid in range(n_workers)]
            errors: list[BaseException] = []
            for fut in futures:
                exc = fut.exception()
                if exc is not None:
                    errors.append(exc)
            for exc in errors:
                if not isinstance(exc, threading.BrokenBarrierError):
                    raise exc
            if errors:
                raise errors[0]
