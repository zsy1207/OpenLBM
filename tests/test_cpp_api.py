"""Tests for source- and ABI-visible C and C++ header interfaces."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from openlbm.core import find_library


REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_library_path() -> Path:
    return find_library()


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


def _run_cpp_binary(exe_path: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if sys.platform == "win32":
        dll_dirs = [
            str(exe_path.parent),
            str(REPO_ROOT / "build" / "Release"),
            str(REPO_ROOT / "build"),
        ]
        existing_path = env.get("PATH", "")
        env["PATH"] = os.pathsep.join(dll_dirs + ([existing_path] if existing_path else []))
    return subprocess.run([str(exe_path)], env=env, capture_output=True, text=True, timeout=30)


def _build_ctest_target_with_cmake(target_name: str, tmp_path: Path) -> Path:
    cmake = shutil.which("cmake")
    assert cmake is not None, "cmake is required to build C++ tests when prebuilt CTest binaries are absent"
    build_dir = tmp_path / f"cmake_build_{target_name}"
    cfg = subprocess.run(
        [cmake, "-S", str(REPO_ROOT), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=ON"],
        capture_output=True,
        text=True,
    )
    assert cfg.returncode == 0, f"CMake configure failed:\n{cfg.stdout}\n{cfg.stderr}"
    bld = subprocess.run(
        [cmake, "--build", str(build_dir), "--config", "Release", "--target", target_name, "--parallel"],
        capture_output=True,
        text=True,
    )
    assert bld.returncode == 0, f"CMake build failed for {target_name}:\n{bld.stdout}\n{bld.stderr}"
    exe_path = _find_ctest_binary(target_name, build_dir=build_dir)
    assert exe_path is not None, f"Built target '{target_name}' not found under {build_dir}"
    return exe_path


def _run_ctest_or_compile(
    target_name: str,
    source_path: Path,
    expected_stdout: str,
    tmp_path: Path,
) -> None:
    """Execute a prebuilt CTest binary, or build it with CMake (Windows) / CXX (POSIX)."""
    prebuilt = _find_ctest_binary(target_name)
    if prebuilt is not None:
        run = _run_cpp_binary(prebuilt)
        assert run.returncode == 0, (
            f"Prebuilt test binary '{target_name}' failed ({prebuilt}):\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert expected_stdout in run.stdout
        return

    if sys.platform == "win32":
        exe_path = _build_ctest_target_with_cmake(target_name, tmp_path)
        run = _run_cpp_binary(exe_path)
        assert run.returncode == 0, (
            f"CMake-built test binary '{target_name}' failed:\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert expected_stdout in run.stdout
        return

    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        if shutil.which("cmake") is not None:
            exe_path = _build_ctest_target_with_cmake(target_name, tmp_path)
            run = _run_cpp_binary(exe_path)
            assert run.returncode == 0, f"CMake-built test '{target_name}' failed:\n{run.stdout}\n{run.stderr}"
            assert expected_stdout in run.stdout
            return
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = _resolve_library_path()
    assert lib_path.exists(), f"Shared library not found at {lib_path}; run CMake build first."

    exe_path = tmp_path / target_name
    compile_cmd = [
        cxx,
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{REPO_ROOT / 'cpp' / 'include'}",
        str(source_path),
        f"-L{lib_path.parent}",
        "-lopenlbm",
        f"-Wl,-rpath,{lib_path.parent}",
        "-o",
        str(exe_path),
    ]
    comp = subprocess.run(compile_cmd, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile '{target_name}':\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = _run_cpp_binary(exe_path)
    assert run.returncode == 0, (
        f"Test binary '{target_name}' failed:\n"
        f"stderr:\n{run.stderr}\n"
        f"stdout:\n{run.stdout}"
    )
    assert expected_stdout in run.stdout


def test_cpp_compatibility_wrappers(tmp_path: Path) -> None:
    """Verify downstream C++ translation units can use State, LinearOperator, Grid, SpectralTransform, and solver APIs."""
    _run_ctest_or_compile(
        "cpp_api_compat_test",
        REPO_ROOT / "tests" / "cpp_api_compat_test.cpp",
        "All C++ API compatibility tests passed.",
        tmp_path,
    )

    prebuilt_static = _find_ctest_binary("cpp_api_compat_test_static")
    if prebuilt_static is not None:
        run_static = _run_cpp_binary(prebuilt_static)
        assert run_static.returncode == 0, (
            f"Prebuilt static C++ compatibility test binary failed ({prebuilt_static}):\n"
            f"stderr:\n{run_static.stderr}\n"
            f"stdout:\n{run_static.stdout}"
        )
        assert "All C++ API compatibility tests passed." in run_static.stdout


def test_c_api_basic_state_grid_retains_raw_behavior_and_ex_projects(tmp_path: Path) -> None:
    """Verify legacy C openlbm_set_basic_state_grid preserves raw arrays while _ex(..., 1) projects."""
    _run_ctest_or_compile(
        "c_api_basic_state_compat_test",
        REPO_ROOT / "tests" / "c_api_basic_state_compat_test.cpp",
        "All C API basic-state compatibility tests passed.",
        tmp_path,
    )


def test_c_api_legacy_header_openlbm_create_allows_aliased_grid_and_v2_enforces_quadratic(
    tmp_path: Path,
) -> None:
    """Compiled old-header & v2 regression: v0.1 OpenLBMConfig/openlbm_create keeps accepting
    valid linear grids (e.g. T3L2 4x8), while unified OpenLBMConfigV2/openlbm_create_v2 enforces
    quadratic grids by default with explicit allow_aliased_grid opt-in and prefix-sized negotiation.
    """
    _run_ctest_or_compile(
        "c_api_legacy_config_compat_test",
        REPO_ROOT / "tests" / "c_api_legacy_config_compat_test.cpp",
        "All C API legacy v1 config compatibility tests passed.",
        tmp_path,
    )
    _run_ctest_or_compile(
        "c_api_v2_config_compat_test",
        REPO_ROOT / "tests" / "c_api_v2_config_compat_test.cpp",
        "All C API v2 config compatibility tests passed.",
        tmp_path,
    )


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="RLIMIT_AS regression requires Linux")
def test_cpp_gmres_128mib_rlimit_large_restart(tmp_path: Path) -> None:
    """Under a strict 128 MiB RLIMIT_AS, T3L2 resting GMRES with restart=max_iter=1,000,000 and INT_MAX converges in 1 step."""
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = _resolve_library_path()
    assert lib_path.exists(), f"Shared library not found at {lib_path}; run CMake build first."

    cpp_src = tmp_path / "gmres_rlimit_test.cpp"
    exe_path = tmp_path / "gmres_rlimit_test"

    cpp_src.write_text(
        r"""
#include <cassert>
#include <climits>
#include <cmath>
#include <sys/resource.h>
#include <vector>

#include "openlbm/operator.hpp"
#include "openlbm/solver.hpp"

int main() {
    using namespace openlbm;

    // Enforce a strict 128 MiB virtual address-space limit for the entire solve
    struct rlimit rl {};
    rl.rlim_cur = 128ULL * 1024ULL * 1024ULL;
    rl.rlim_max = 128ULL * 1024ULL * 1024ULL;
    assert(setrlimit(RLIMIT_AS, &rl) == 0);

    Config cfg = Config::make_default(3, 2);
    Grid grid = Grid::create(
        cfg.truncation,
        cfg.nlat,
        cfg.nlon,
        cfg.nlev,
        cfg.sigma.data(),
        cfg.radius,
        cfg.omega,
        cfg.gravity,
        cfg.r_gas,
        cfg.cp,
        cfg.p_ref
    );

    SpectralTransform spec(grid);

    BasicState bs;
    bs.allocate(grid);
    bs.is_rest = true;
    bs.T0 = default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;

    LinearOperator op(grid, spec, cfg);
    op.set_basic_state(bs);

    std::vector<double> f(static_cast<std::size_t>(grid.state_size), 0.0);
    f[static_cast<std::size_t>(grid.temp_offset(0))] = 1e-6;
    std::vector<double> x(static_cast<std::size_t>(grid.state_size), 0.0);

    for (int restart : {30, 1000000, INT_MAX}) {
        OpenLBMSolveInfo info{};
        solve_gmres(grid, op, f.data(), x.data(), 1e-10, restart, restart, &info);
        assert(info.converged == 1);
        assert(info.iterations == 1);
        assert(info.rel_residual < 1e-12);
    }

    return 0;
}
""",
        encoding="utf-8",
    )

    compile_cmd = [
        cxx,
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{REPO_ROOT / 'cpp' / 'include'}",
        str(cpp_src),
        f"-L{lib_path.parent}",
        "-lopenlbm",
        f"-Wl,-rpath,{lib_path.parent}",
        "-o",
        str(exe_path),
    ]
    comp = subprocess.run(compile_cmd, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile C++ RLIMIT_AS regression test:\n"
        f"stderr:\n{comp.stderr}\nstdout:\n{comp.stdout}"
    )

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    run = subprocess.run([str(exe_path)], capture_output=True, text=True, env=env)
    assert run.returncode == 0, (
        f"C++ 128 MiB RLIMIT_AS GMRES regression test failed:\n"
        f"stderr:\n{run.stderr}\nstdout:\n{run.stdout}"
    )


def test_cpp_slab_basis_oom_metadata_reserve(tmp_path: Path) -> None:
    """Verify SlabBasis::ensure_col releases failed slab attempts before retrying on metadata reserve OOM."""
    prebuilt = _find_ctest_binary("cpp_slab_basis_test")
    if prebuilt is not None:
        run = _run_cpp_binary(prebuilt)
        assert run.returncode == 0, (
            f"Prebuilt SlabBasis OOM test binary failed ({prebuilt}):\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert "All SlabBasis OOM tests passed." in run.stdout
        return

    if sys.platform == "win32":
        exe_path = _build_ctest_target_with_cmake("cpp_slab_basis_test", tmp_path)
        run = _run_cpp_binary(exe_path)
        assert run.returncode == 0, (
            f"CMake-built SlabBasis OOM test binary failed:\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert "All SlabBasis OOM tests passed." in run.stdout
        return

    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        if shutil.which("cmake") is not None:
            exe_path = _build_ctest_target_with_cmake("cpp_slab_basis_test", tmp_path)
            run = _run_cpp_binary(exe_path)
            assert run.returncode == 0, f"CMake-built SlabBasis OOM test failed:\n{run.stdout}\n{run.stderr}"
            assert "All SlabBasis OOM tests passed." in run.stdout
            return
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    cpp_src = REPO_ROOT / "tests" / "cpp_slab_basis_test.cpp"
    exe_path = tmp_path / "cpp_slab_basis_test"
    compile_cmd = [
        cxx,
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{REPO_ROOT / 'cpp' / 'src'}",
        str(cpp_src),
        "-o",
        str(exe_path),
    ]
    comp = subprocess.run(compile_cmd, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile SlabBasis OOM test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\nstdout:\n{comp.stdout}"
    )

    run = _run_cpp_binary(exe_path)
    assert run.returncode == 0, (
        f"SlabBasis OOM test binary failed:\n"
        f"stderr:\n{run.stderr}\nstdout:\n{run.stdout}"
    )
    assert "All SlabBasis OOM tests passed." in run.stdout
