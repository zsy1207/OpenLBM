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

import ctypes
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _native_helpers import find_ctest_binary, run_native_binary
from openlbm import DryLBM, SolverType, TimeScheme
from openlbm.core import OpenLBMSolveInfo, OpenLBMSolveInfoEx, find_library

REPO_ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIR = REPO_ROOT / "cpp" / "include"
TESTS_DIR = REPO_ROOT / "tests"


def _find_c_compiler() -> str:
    for candidate in ("gcc", "cc", "clang"):
        found = shutil.which(candidate)
        if found:
            return found
    pytest.skip("No C compiler (gcc/cc/clang) available on PATH")


def _run_c_abi_target(
    tmp_path: Path,
    target_name: str,
    source_files: list[Path],
    session_cmake_build: Any,
) -> subprocess.CompletedProcess[str]:
    prebuilt = find_ctest_binary(target_name)
    if prebuilt is not None:
        run = run_native_binary(prebuilt)
        assert run.returncode == 0, (
            f"Prebuilt C ABI test binary failed ({prebuilt}, rc={run.returncode}):\n"
            f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
        )
        return run

    if sys.platform == "win32":
        exe = session_cmake_build.build_ctest_target(target_name)
        run = run_native_binary(exe)
        assert run.returncode == 0, (
            f"CMake-built C ABI test binary failed ({exe}, rc={run.returncode}):\n"
            f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
        )
        return run

    cc = _find_c_compiler()
    lib_path = find_library()
    exe = tmp_path / target_name
    cmd = [
        cc,
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{INCLUDE_DIR}",
        *(str(p) for p in source_files),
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

    run = run_native_binary(exe)
    assert run.returncode == 0, (
        f"C ABI test binary failed (rc={run.returncode}):\n"
        f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
    )
    return run


def test_v01_header_binary_compatibility(tmp_path: Path, session_cmake_build: Any) -> None:
    """Old v0.1 C header layout matches current header and never overflows caller buffers."""
    run = _run_c_abi_target(
        tmp_path,
        "c_abi_v01_compat_test",
        [TESTS_DIR / "c_abi_v01_caller.c", TESTS_DIR / "c_abi_current_header.c"],
        session_cmake_build,
    )
    sizes: dict[str, int] = {}
    for line in run.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            sizes[k.strip()] = int(v.strip())
    assert ctypes.sizeof(OpenLBMSolveInfo) == sizes["sizeof_solve_info"]
    assert ctypes.sizeof(OpenLBMSolveInfoEx) == sizes["sizeof_solve_info_ex"]
    assert sizes["sizeof_solve_info_ex"] > sizes["sizeof_solve_info"]


def test_extended_solve_and_integrate_size_negotiation(
    tmp_path: Path, session_cmake_build: Any
) -> None:
    """Single-call openlbm_*_ex() functions enforce struct_size for exact, smaller, larger, NULL, and invalid callers."""
    _run_c_abi_target(
        tmp_path,
        "c_abi_size_neg_test",
        [TESTS_DIR / "c_abi_size_neg_test.c"],
        session_cmake_build,
    )


@pytest.mark.parametrize("extended", [False, True])
@pytest.mark.parametrize("scheme", [TimeScheme.SEMI_IMPLICIT, TimeScheme.RK4])
@pytest.mark.parametrize("nsteps", [0, 1])
def test_spectral_integration_output_overlap(extended, scheme, nsteps) -> None:
    """Writing the final state must not change the forcing used in the trailing residual."""
    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        n = model.state_size
        rng = np.random.default_rng(14)
        forcing = rng.normal(size=n)
        x0 = rng.normal(size=n) if nsteps else np.zeros(n)
        fn = model._lib.openlbm_integrate_spec_ex if extended else model._lib.openlbm_integrate_spec

        def run(x, f, y, want_info):
            ptr = ctypes.POINTER(ctypes.c_double)
            info = OpenLBMSolveInfoEx() if extended else OpenLBMSolveInfo()
            if extended:
                info.struct_size = ctypes.sizeof(info)
            assert (
                fn(
                    model._require_handle(),
                    x.ctypes.data_as(ptr),
                    f.ctypes.data_as(ptr),
                    1.0,
                    nsteps,
                    int(scheme),
                    y.ctypes.data_as(ptr),
                    ctypes.byref(info) if want_info else None,
                )
                == 0
            )
            if not want_info:
                return None
            # Wall time is deliberately excluded; all numerical diagnostics must match.
            return {name: getattr(info, name) for name, _ in info._fields_ if name != "elapsed_sec"}

        expected = np.empty(n)
        diagnostics = run(x0, forcing, expected, True)
        if nsteps == 0:
            np.testing.assert_array_equal(expected, x0)
            assert diagnostics is not None
            # L(0) + f = f, even when the caller reuses the original forcing buffer.
            np.testing.assert_allclose(diagnostics["abs_residual"], np.linalg.norm(forcing))
            assert diagnostics["rel_residual"] == 1.0
        for alias_forcing in (True, False):
            for src, dst in ((1, 1), (1, 2), (2, 1)):
                for want_info in (True, False):
                    backing = np.full(n + 3, -199.0)
                    source, output = backing[src : src + n], backing[dst : dst + n]
                    source[:] = forcing if alias_forcing else x0
                    before = backing.copy()
                    x, f = (x0, source) if alias_forcing else (source, forcing)
                    got = run(x, f, output, want_info)
                    assert got == (diagnostics if want_info else None)
                    np.testing.assert_array_equal(output, expected)
                    np.testing.assert_array_equal(backing[:dst], before[:dst])
                    np.testing.assert_array_equal(backing[dst + n :], before[dst + n :])


@pytest.mark.parametrize("solver", list(SolverType))
@pytest.mark.parametrize("entry", ["v1", "ex", "energy", "unscaled"])
def test_steady_forcing_output_overlap(solver, entry):
    """An aliased output must not erase the RHS and report false physical convergence."""
    pdouble = ctypes.POINTER(ctypes.c_double)
    with DryLBM(3, 2, num_threads=1, pi_damping=0.0) as m:
        n = m.state_size

        def solve(f, out):
            info = OpenLBMSolveInfo() if entry == "v1" else OpenLBMSolveInfoEx()
            args = [m._require_handle(), f.ctypes.data_as(pdouble), out.ctypes.data_as(pdouble)]
            args.extend((1e-10, 25, 12, int(solver)))
            if entry == "v1":
                fn = m._lib.openlbm_solve_steady_spec
            else:
                info.struct_size = ctypes.sizeof(info)
                if entry == "ex":
                    fn = m._lib.openlbm_solve_steady_spec_ex
                else:
                    fn = m._lib.openlbm_solve_steady_spec_with_norm
                    args.append(int(entry == "unscaled"))
            assert fn(*args, ctypes.byref(info)) == 0
            return {name: getattr(info, name) for name, _ in info._fields_ if name != "elapsed_sec"}

        for case in ("temperature", "net_mass", "endpoints"):
            forcing = np.zeros(n)
            if case == "endpoints":
                # Both one-element overlaps below must touch a nonzero RHS entry.
                forcing[0], forcing[-1] = 1e-12, 2e-10
            else:
                block = 2 if case == "temperature" else 3
                forcing[block * m.nlev * m.nmodes] = 1e-8
            expected = np.empty(n)
            reference = solve(forcing, expected)
            true_rel = np.linalg.norm(m.apply_operator(expected) + forcing) / np.linalg.norm(
                forcing
            )
            if case == "net_mass":
                assert reference["converged"] == 0 and true_rel == 1.0
            else:
                assert reference["converged"] == 1 and true_rel < 1e-10
            assert reference["iterations"] > 0
            if entry != "v1":
                assert reference["pinned_converged"] == 1
            for offset in (0, 1, -1, n - 1, 1 - n, n, -n):
                arena = np.full(2 * n + 2, -199.0)
                i = 1 + max(0, -offset)
                j = i + offset
                src, out = arena[i : i + n], arena[j : j + n]
                src[:] = forcing
                before = arena.copy()
                assert solve(src, out) == reference
                np.testing.assert_array_equal(out, expected)
                np.testing.assert_array_equal(arena[:j], before[:j])
                np.testing.assert_array_equal(arena[j + n :], before[j + n :])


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
                        assert info.abs_residual == pytest.approx(
                            ref_info_ig.abs_residual, rel=1e-12
                        )
                        assert info.unscaled_abs_residual == pytest.approx(1e-8, abs=1e-18)
                        assert info.pinned_rel_residual < 1e-12
                        assert np.allclose(x, ref_incompat_gmres, rtol=1e-12, atol=1e-12)
                    elif wid == 1:
                        x, info = model.solve_steady_spec(
                            f_incompat, tol=1e-10, max_iter=100, solver=SolverType.BICGSTAB
                        )
                        assert info.converged is False
                        assert info.pinned_converged is True
                        assert info.rel_residual == pytest.approx(1.0, abs=1e-12)
                        assert info.abs_residual == pytest.approx(
                            ref_info_ib.abs_residual, rel=1e-12
                        )
                        assert info.unscaled_abs_residual == pytest.approx(1e-8, abs=1e-18)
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
                            f_spec=f_compat_vor,
                            dt=1800.0,
                            nsteps=5,
                            scheme=TimeScheme.SEMI_IMPLICIT,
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
