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


def test_cpp_imex_schur_solve_equivalence(tmp_path: Path) -> None:
    """Verify (I - alpha * L0) * solve_imex_step(alpha, rhs) == rhs to machine precision."""
    if sys.platform == "win32":
        pytest.skip("POSIX C++ shared-library linking test is not applicable to MSVC DLLs on Windows")
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = _resolve_library_path()
    assert lib_path.exists(), f"Shared library not found at {lib_path}; run `make` first."

    cpp_src = tmp_path / "imex_schur_test.cpp"
    exe_path = tmp_path / "imex_schur_test"

    cpp_src.write_text(
        r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

#include "openlbm/operator.hpp"

namespace {

void verify_truncation(int T, int nlev) {
    using namespace openlbm;

    Config cfg = Config::make_default(T, nlev);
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

    const std::size_t N = static_cast<std::size_t>(grid.state_size);
    const std::size_t K = static_cast<std::size_t>(grid.nlev);
    const std::size_t nmodes = static_cast<std::size_t>(grid.nmodes);

    // Populate non-zero rhs across all fields and all modes n = 0..T (including n=0, m=0, m>=1 Re/Im)
    std::vector<double> rhs(N, 0.0);
    for (std::size_t k = 0; k < K; ++k) {
        for (std::size_t idx = 0; idx < nmodes; ++idx) {
            const double phase = 0.017 * static_cast<double>(idx + 1) + 0.31 * static_cast<double>(k + 1);
            rhs[k * nmodes + idx] = 1e-5 * std::sin(phase);
            rhs[(K + k) * nmodes + idx] = 1e-5 * std::cos(1.3 * phase);
            rhs[(2 * K + k) * nmodes + idx] = 0.5 * std::sin(0.7 * phase + 0.2);
        }
    }
    for (std::size_t idx = 0; idx < nmodes; ++idx) {
        rhs[3 * K * nmodes + idx] = 1e-3 * std::cos(0.023 * static_cast<double>(idx + 1));
    }

    double rhs_norm = 0.0;
    for (double v : rhs) rhs_norm += v * v;
    rhs_norm = std::sqrt(rhs_norm);
    assert(rhs_norm > 0.0);

    // Include -1.0 first (matches initial cached_alpha_ sentinel), 0.0, small/large positive, negative
    const double alphas[] = {-1.0, 0.0, 1.0, 900.0, 3600.0, -50.0};
    std::vector<double> sol(N, 0.0);
    std::vector<double> L0_sol(N, 0.0);

    for (double alpha : alphas) {
        op.solve_imex_step(alpha, rhs.data(), sol.data());
        op.apply_linear_gw(sol.data(), L0_sol.data());

        double err2 = 0.0;
        double max_rel_n0 = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            const double res = (sol[i] - alpha * L0_sol[i]) - rhs[i];
            assert(std::isfinite(sol[i]));
            assert(std::isfinite(res));
            err2 += res * res;
        }
        // Explicitly check n == 0 mode across all fields
        for (std::size_t k = 0; k < K; ++k) {
            for (std::size_t f = 0; f < 3; ++f) {
                const std::size_t off = (f * K + k) * nmodes;
                const double res = (sol[off] - alpha * L0_sol[off]) - rhs[off];
                const double denom = std::max(1.0, std::abs(rhs[off]));
                max_rel_n0 = std::max(max_rel_n0, std::abs(res) / denom);
            }
        }
        {
            const std::size_t off = 3 * K * nmodes;
            const double res = (sol[off] - alpha * L0_sol[off]) - rhs[off];
            const double denom = std::max(1.0, std::abs(rhs[off]));
            max_rel_n0 = std::max(max_rel_n0, std::abs(res) / denom);
        }

        const double rel_err = std::sqrt(err2) / rhs_norm;
        if (rel_err > 1e-12 || max_rel_n0 > 1e-12) {
            std::cerr << "IMEX residual failed for T=" << T << " alpha=" << alpha
                      << " rel_err=" << rel_err << " max_rel_n0=" << max_rel_n0 << "\n";
            std::abort();
        }
    }

    // Verify in-place aliasing safety for both solve_imex_step and apply_linear_gw
    const double test_alpha = 900.0;
    std::vector<double> sol_oop(N, 0.0);
    std::vector<double> sol_ip = rhs;
    op.solve_imex_step(test_alpha, rhs.data(), sol_oop.data());
    op.solve_imex_step(test_alpha, sol_ip.data(), sol_ip.data());
    for (std::size_t i = 0; i < N; ++i) {
        assert(std::abs(sol_oop[i] - sol_ip[i]) <= 1e-15 * std::max(1.0, std::abs(sol_oop[i])));
    }

    std::vector<double> gw_oop(N, 0.0);
    std::vector<double> gw_ip = rhs;
    op.apply_linear_gw(rhs.data(), gw_oop.data());
    op.apply_linear_gw(gw_ip.data(), gw_ip.data());
    for (std::size_t i = 0; i < N; ++i) {
        assert(std::abs(gw_oop[i] - gw_ip[i]) <= 1e-15 * std::max(1.0, std::abs(gw_oop[i])));
    }

    assert(op.memory_bytes() > 0);
}

}  // namespace

int main() {
    verify_truncation(7, 5);
    // T=42 has 2*42 + 1 = 85 real modes at n=42, exercising multi-tile batching (> 64)
    verify_truncation(42, 20);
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
        f"Failed to compile C++ IMEX Schur test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = subprocess.run([str(exe_path)], capture_output=True, text=True)
    assert run.returncode == 0, (
        f"C++ IMEX Schur test binary failed:\n"
        f"stderr:\n{run.stderr}\n"
        f"stdout:\n{run.stdout}"
    )
