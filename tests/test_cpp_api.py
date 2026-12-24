"""Tests for source- and ABI-visible C++ header interfaces."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_library_path() -> Path:
    env_lib = os.environ.get("OPENLBM_LIB")
    if env_lib:
        p = Path(env_lib).resolve()
        if p.exists():
            return p
    return REPO_ROOT / "build" / "libopenlbm.so"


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
    build_dir = tmp_path / "cmake_build"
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


def test_cpp_compatibility_wrappers(tmp_path: Path) -> None:
    """Verify downstream C++ translation units can use State, LinearOperator, Grid, SpectralTransform, and solver APIs."""
    prebuilt = _find_ctest_binary("cpp_api_compat_test")
    if prebuilt is not None:
        run = _run_cpp_binary(prebuilt)
        assert run.returncode == 0, (
            f"Prebuilt C++ compatibility test binary failed ({prebuilt}):\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert "All C++ API compatibility tests passed." in run.stdout

        prebuilt_static = _find_ctest_binary("cpp_api_compat_test_static")
        if prebuilt_static is not None:
            run_static = _run_cpp_binary(prebuilt_static)
            assert run_static.returncode == 0, (
                f"Prebuilt static C++ compatibility test binary failed ({prebuilt_static}):\n"
                f"stderr:\n{run_static.stderr}\n"
                f"stdout:\n{run_static.stdout}"
            )
            assert "All C++ API compatibility tests passed." in run_static.stdout
        return

    if sys.platform == "win32":
        exe_path = _build_ctest_target_with_cmake("cpp_api_compat_test", tmp_path)
        run = _run_cpp_binary(exe_path)
        assert run.returncode == 0, (
            f"CMake-built C++ compatibility test binary failed:\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert "All C++ API compatibility tests passed." in run.stdout
        return

    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        if shutil.which("cmake") is not None:
            exe_path = _build_ctest_target_with_cmake("cpp_api_compat_test", tmp_path)
            run = _run_cpp_binary(exe_path)
            assert run.returncode == 0, f"CMake-built C++ test failed:\n{run.stdout}\n{run.stderr}"
            assert "All C++ API compatibility tests passed." in run.stdout
            return
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = _resolve_library_path()
    assert lib_path.exists(), f"Shared library not found at {lib_path}; run CMake build first."

    cpp_src = REPO_ROOT / "tests" / "cpp_api_compat_test.cpp"
    exe_path = tmp_path / "cpp_api_compat_test"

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
        f"Failed to compile downstream C++ compatibility test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = _run_cpp_binary(exe_path)
    assert run.returncode == 0, (
        f"Downstream C++ compatibility test binary failed:\n"
        f"stderr:\n{run.stderr}\n"
        f"stdout:\n{run.stdout}"
    )
    assert "All C++ API compatibility tests passed." in run.stdout


def test_cpp_solver_v01_and_ex_wrappers(tmp_path: Path) -> None:
    """Verify v0.1 OpenLBMSolveInfo* and extended OpenLBMSolveInfoEx* C++ solver entry points."""
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = _resolve_library_path()
    assert lib_path.exists(), f"Shared library not found at {lib_path}; run `make` first."

    cpp_src = tmp_path / "downstream_cpp_solver_compat.cpp"
    exe_path = tmp_path / "downstream_cpp_solver_compat"

    cpp_src.write_text(
        r"""
#include <cassert>
#include <cmath>
#include <cstddef>
#include <vector>

#include "openlbm/solver.hpp"

int main() {
    using namespace openlbm;

    Config cfg = Config::make_default(3, 2);
    cfg.pi_damping = 0.0;
    Grid g = Grid::create(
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

    SpectralTransform spec(g);
    BasicState bs;
    bs.allocate(g);
    bs.is_rest = true;
    bs.T0 = default_temperature_profile(g.sigma);
    bs.ps0 = g.p_ref;

    LinearOperator op(g, spec, cfg);
    op.set_basic_state(bs);

    const std::size_t N = static_cast<std::size_t>(g.state_size);
    const std::size_t pi0_off = static_cast<std::size_t>(g.pi_offset());

    // 1. Compatible physical forcing (T perturbation on non-zero mode)
    std::vector<double> f_compat(N, 0.0);
    f_compat[static_cast<std::size_t>(g.temp_offset(0)) + 1] = 1e-5;
    std::vector<double> x(N, 0.0);

    // v0.1 OpenLBMSolveInfo* signatures (and nullptr) must compile and work unambiguously
    OpenLBMSolveInfo info{};
    openlbm::solve_gmres(g, op, f_compat.data(), x.data(), 1e-8, 200, 30, &info);
    assert(info.converged == 1);
    assert(info.rel_residual <= 1e-8);
    openlbm::solve_gmres(g, op, f_compat.data(), x.data(), 1e-8, 200, 30, nullptr);

    info = OpenLBMSolveInfo{};
    openlbm::solve_bicgstab(g, op, f_compat.data(), x.data(), 1e-8, 200, &info);
    assert(info.converged == 1);
    assert(info.rel_residual <= 1e-8);
    openlbm::solve_bicgstab(g, op, f_compat.data(), x.data(), 1e-8, 200, nullptr);

    info = OpenLBMSolveInfo{};
    openlbm::integrate_time(
        g, op, nullptr, f_compat.data(), 1800.0, 2, OPENLBM_SCHEME_SEMI_IMPLICIT, x.data(), &info
    );
    assert(info.converged == 1);
    assert(info.iterations == 2);
    openlbm::integrate_time(
        g, op, nullptr, f_compat.data(), 1800.0, 2, OPENLBM_SCHEME_RK4, x.data(), nullptr
    );

    // 2. Incompatible global-mean mass source at pi_damping=0 via both v0.1 and *_ex entry points
    std::vector<double> f_incompat(N, 0.0);
    f_incompat[pi0_off] = 1e-8;

    info = OpenLBMSolveInfo{};
    openlbm::solve_gmres(g, op, f_incompat.data(), x.data(), 1e-8, 200, 30, &info);
    assert(info.converged == 0);
    assert(std::abs(info.rel_residual - 1.0) <= 1e-12);

    OpenLBMSolveInfoEx info_ex{};
    openlbm::solve_gmres_ex(g, op, f_incompat.data(), x.data(), 1e-8, 200, 30, &info_ex);
    assert(info_ex.struct_size == sizeof(OpenLBMSolveInfoEx));
    assert(info_ex.converged == 0);
    assert(std::abs(info_ex.rel_residual - 1.0) <= 1e-12);
    assert(info_ex.pinned_converged == 1);
    assert(info_ex.pinned_rel_residual <= 1e-12);

    info_ex = OpenLBMSolveInfoEx{};
    openlbm::solve_bicgstab_ex(g, op, f_incompat.data(), x.data(), 1e-8, 200, &info_ex);
    assert(info_ex.struct_size == sizeof(OpenLBMSolveInfoEx));
    assert(info_ex.converged == 0);
    assert(std::abs(info_ex.rel_residual - 1.0) <= 1e-12);
    assert(info_ex.pinned_converged == 1);
    assert(info_ex.pinned_rel_residual <= 1e-12);

    info_ex = OpenLBMSolveInfoEx{};
    openlbm::integrate_time_ex(
        g, op, nullptr, f_compat.data(), 1800.0, 2, OPENLBM_SCHEME_SEMI_IMPLICIT, x.data(), &info_ex
    );
    assert(info_ex.struct_size == sizeof(OpenLBMSolveInfoEx));
    assert(info_ex.converged == 1);
    assert(info_ex.pinned_converged == 1);
    assert(info_ex.iterations == 2);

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
        f"Failed to compile downstream C++ solver compatibility test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = subprocess.run([str(exe_path)], capture_output=True, text=True)
    assert run.returncode == 0, (
        f"Downstream C++ solver compatibility test binary failed:\n"
        f"stderr:\n{run.stderr}\n"
        f"stdout:\n{run.stdout}"
    )
