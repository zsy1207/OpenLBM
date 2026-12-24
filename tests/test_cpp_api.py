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


def test_installed_cmake_external_consumer(tmp_path: Path) -> None:
    """Verify an external installed-package CMake consumer can use OPENLBM_RESTRICT without PRIVATE definitions."""
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake is required to test installed-package external consumers")

    build_dir = REPO_ROOT / "build"
    if not (build_dir / "CMakeCache.txt").is_file():
        build_dir = tmp_path / "openlbm_build"
        cfg_lib = subprocess.run(
            [
                cmake,
                "-S",
                str(REPO_ROOT),
                "-B",
                str(build_dir),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DBUILD_TESTING=OFF",
                "-DOPENLBM_BUILD_STATIC=OFF",
            ],
            capture_output=True,
            text=True,
        )
        assert cfg_lib.returncode == 0, f"OpenLBM CMake configure failed:\n{cfg_lib.stdout}\n{cfg_lib.stderr}"
        bld_lib = subprocess.run(
            [cmake, "--build", str(build_dir), "--config", "Release", "--parallel"],
            capture_output=True,
            text=True,
        )
        assert bld_lib.returncode == 0, f"OpenLBM CMake build failed:\n{bld_lib.stdout}\n{bld_lib.stderr}"

    install_dir = tmp_path / "install"
    inst = subprocess.run(
        [cmake, "--install", str(build_dir), "--config", "Release", "--prefix", str(install_dir)],
        capture_output=True,
        text=True,
    )
    assert inst.returncode == 0, f"CMake install failed:\n{inst.stdout}\n{inst.stderr}"
    assert (install_dir / "include" / "openlbm" / "portability.hpp").is_file(), (
        "Installed package is missing include/openlbm/portability.hpp"
    )

    consumer_src = tmp_path / "consumer_src"
    consumer_build = tmp_path / "consumer_build"
    consumer_src.mkdir()

    (consumer_src / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.18)
project(openlbm_external_consumer LANGUAGES CXX)

find_package(openlbm CONFIG REQUIRED)

add_executable(external_consumer main.cpp)
target_link_libraries(external_consumer PRIVATE openlbm::openlbm)
target_compile_features(external_consumer PRIVATE cxx_std_20)
set_target_properties(external_consumer PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
if(MSVC)
    target_compile_options(external_consumer PRIVATE /W4)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(external_consumer PRIVATE -Wall -Wextra -Werror)
endif()
""",
        encoding="utf-8",
    )

    (consumer_src / "main.cpp").write_text(
        """#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

#include "openlbm/grid.hpp"
#include "openlbm/operator.hpp"
#include "openlbm/portability.hpp"
#include "openlbm/solver.hpp"
#include "openlbm/spectral.hpp"

#if defined(_MSC_VER) && defined(__restrict__)
#error "External MSVC consumer must not inherit PRIVATE __restrict__ definition"
#endif

#ifndef OPENLBM_RESTRICT
#error "OPENLBM_RESTRICT must be defined by openlbm/portability.hpp"
#endif

namespace {

void weighted_copy(
    const double* OPENLBM_RESTRICT src,
    double* OPENLBM_RESTRICT dst,
    std::size_t n,
    double weight
) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = weight * src[i];
    }
}

}  // namespace

int main() {
    using namespace openlbm;

    Config cfg = Config::make_default(7, 5);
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

    const std::size_t ngrid2d = static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
    std::vector<double> field(ngrid2d, 0.0);
    std::vector<double> scaled(ngrid2d, 0.0);
    for (int j = 0; j < grid.nlat; ++j) {
        for (int i = 0; i < grid.nlon; ++i) {
            const std::size_t idx = static_cast<std::size_t>(j) * static_cast<std::size_t>(grid.nlon) + i;
            field[idx] = std::cos(grid.lat_rad[j]) * std::cos(grid.lon_rad[i]);
        }
    }
    weighted_copy(field.data(), scaled.data(), ngrid2d, 2.0);

    std::vector<double> spec_buf(static_cast<std::size_t>(grid.nmodes), 0.0);
    std::vector<double> roundtrip(ngrid2d, 0.0);
    spec.g2s_2d(scaled.data(), spec_buf.data());
    spec.s2g_2d(spec_buf.data(), roundtrip.data());

    for (std::size_t i = 0; i < ngrid2d; ++i) {
        if (std::abs(roundtrip[i] - scaled[i]) > 1e-12) {
            std::cerr << "Roundtrip mismatch at " << i << ": " << roundtrip[i] << " vs " << scaled[i] << "\\n";
            return 1;
        }
    }

    std::cout << "External consumer portability test passed.\\n";
    return 0;
}
""",
        encoding="utf-8",
    )

    cfg = subprocess.run(
        [
            cmake,
            "-S",
            str(consumer_src),
            "-B",
            str(consumer_build),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_PREFIX_PATH={install_dir}",
        ],
        capture_output=True,
        text=True,
    )
    assert cfg.returncode == 0, f"External consumer CMake configure failed:\n{cfg.stdout}\n{cfg.stderr}"

    bld = subprocess.run(
        [cmake, "--build", str(consumer_build), "--config", "Release", "--parallel"],
        capture_output=True,
        text=True,
    )
    assert bld.returncode == 0, f"External consumer CMake build failed:\n{bld.stdout}\n{bld.stderr}"

    exe_path = _find_ctest_binary("external_consumer", build_dir=consumer_build)
    assert exe_path is not None, f"External consumer executable not found under {consumer_build}"

    env = dict(os.environ)
    if sys.platform == "win32":
        dll_dirs = [str(install_dir / "bin"), str(exe_path.parent)]
        existing_path = env.get("PATH", "")
        env["PATH"] = os.pathsep.join(dll_dirs + ([existing_path] if existing_path else []))
    else:
        lib_dirs = [str(p) for p in (install_dir / "lib", install_dir / "lib64") if p.is_dir()]
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        if lib_dirs:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(lib_dirs + ([existing_ld] if existing_ld else []))

    run = subprocess.run([str(exe_path)], env=env, capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, (
        f"External consumer binary failed:\nstderr:\n{run.stderr}\nstdout:\n{run.stdout}"
    )
    assert "External consumer portability test passed." in run.stdout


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
