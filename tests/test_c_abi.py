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
import os
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from openlbm import DryLBM, SolverType, TimeScheme
from openlbm.core import OpenLBMSolveInfo, OpenLBMSolveInfoEx, find_library

REPO_ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIR = REPO_ROOT / "cpp" / "include"
TESTS_DIR = REPO_ROOT / "tests"


def _find_ctest_binary(target_name: str, build_dir: Path | None = None) -> Path | None:
    root = build_dir if build_dir is not None else (REPO_ROOT / "build")
    exe_name = f"{target_name}.exe" if sys.platform == "win32" else target_name
    candidates = [
        root / "Release" / exe_name,
        root / exe_name,
        root / "RelWithDebInfo" / exe_name,
        root / "Debug" / exe_name,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _run_c_binary(exe_path: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if sys.platform == "win32":
        dll_dirs = [
            str(exe_path.parent),
            str(REPO_ROOT / "build" / "Release"),
            str(REPO_ROOT / "build"),
        ]
        existing_path = env.get("PATH", "")
        env["PATH"] = os.pathsep.join(dll_dirs + ([existing_path] if existing_path else []))
    return subprocess.run(
        [str(exe_path)], check=False, env=env, capture_output=True, text=True, timeout=30
    )


def _build_ctest_target_with_cmake(target_name: str, tmp_path: Path) -> Path:
    cmake = shutil.which("cmake")
    assert cmake is not None, (
        "cmake is required to build C ABI tests when prebuilt CTest binaries are absent"
    )
    build_dir = tmp_path / "cmake_build"
    cfg = subprocess.run(
        [
            cmake,
            "-S",
            str(REPO_ROOT),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_TESTING=ON",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert cfg.returncode == 0, f"CMake configure failed:\n{cfg.stdout}\n{cfg.stderr}"
    bld = subprocess.run(
        [
            cmake,
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "--target",
            target_name,
            "--parallel",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bld.returncode == 0, f"CMake build failed for {target_name}:\n{bld.stdout}\n{bld.stderr}"
    exe_path = _find_ctest_binary(target_name, build_dir=build_dir)
    assert exe_path is not None, f"Built target '{target_name}' not found under {build_dir}"
    return exe_path


def _find_c_compiler() -> str:
    for candidate in ("gcc", "cc", "clang"):
        found = shutil.which(candidate)
        if found:
            return found
    pytest.skip("No C compiler (gcc/cc/clang) available on PATH")


def _run_c_abi_target(
    tmp_path: Path, target_name: str, source_files: list[Path]
) -> subprocess.CompletedProcess[str]:
    prebuilt = _find_ctest_binary(target_name)
    if prebuilt is not None:
        run = _run_c_binary(prebuilt)
        assert run.returncode == 0, (
            f"Prebuilt C ABI test binary failed ({prebuilt}, rc={run.returncode}):\n"
            f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
        )
        return run

    if sys.platform == "win32":
        exe = _build_ctest_target_with_cmake(target_name, tmp_path)
        run = _run_c_binary(exe)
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

    run = _run_c_binary(exe)
    assert run.returncode == 0, (
        f"C ABI test binary failed (rc={run.returncode}):\n"
        f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
    )
    return run


def test_v01_header_binary_compatibility(tmp_path: Path) -> None:
    """Old v0.1 C header layout matches current header and never overflows caller buffers."""
    run = _run_c_abi_target(
        tmp_path,
        "c_abi_v01_compat_test",
        [TESTS_DIR / "c_abi_v01_caller.c", TESTS_DIR / "c_abi_current_header.c"],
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
    _run_c_abi_target(
        tmp_path,
        "c_abi_size_neg_test",
        [TESTS_DIR / "c_abi_size_neg_test.c"],
    )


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
