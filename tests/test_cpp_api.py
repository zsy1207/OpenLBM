"""Tests for source- and ABI-visible C++ header interfaces."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import openlbm
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_library_path() -> Path:
    return openlbm.find_library().resolve()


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
    return subprocess.run(
        [str(exe_path)], env=env, capture_output=True, text=True, timeout=30, check=False
    )


def _build_ctest_target_with_cmake(target_name: str, tmp_path: Path) -> Path:
    cmake = shutil.which("cmake")
    assert cmake is not None, (
        "cmake is required to build C++ tests when prebuilt CTest binaries are absent"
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
        capture_output=True,
        text=True,
        check=False,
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
        capture_output=True,
        text=True,
        check=False,
    )
    assert bld.returncode == 0, f"CMake build failed for {target_name}:\n{bld.stdout}\n{bld.stderr}"
    exe_path = _find_ctest_binary(target_name, build_dir=build_dir)
    assert exe_path is not None, f"Built target '{target_name}' not found under {build_dir}"
    return exe_path


def test_cpp_compatibility_wrappers(tmp_path: Path) -> None:
    """Verify downstream C++ translation units can use State, LinearOperator, Grid,
    SpectralTransform,
    and solver APIs."""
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
    assert lib_path.exists(), (
        f"Shared library not found at {lib_path}; build or install openlbm first."
    )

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
    comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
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
    prebuilt = _find_ctest_binary("cpp_solver_compat_test")
    if prebuilt is not None:
        run = _run_cpp_binary(prebuilt)
        assert run.returncode == 0, (
            f"Prebuilt C++ solver compatibility test binary failed ({prebuilt}):\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert "All C++ solver compatibility tests passed." in run.stdout

        prebuilt_static = _find_ctest_binary("cpp_solver_compat_test_static")
        if prebuilt_static is not None:
            run_static = _run_cpp_binary(prebuilt_static)
            assert run_static.returncode == 0, (
                f"Prebuilt static C++ solver compatibility test binary failed "
                f"({prebuilt_static}):\n"
                f"stderr:\n{run_static.stderr}\n"
                f"stdout:\n{run_static.stdout}"
            )
            assert "All C++ solver compatibility tests passed." in run_static.stdout
        return

    if sys.platform == "win32":
        exe_path = _build_ctest_target_with_cmake("cpp_solver_compat_test", tmp_path)
        run = _run_cpp_binary(exe_path)
        assert run.returncode == 0, (
            f"CMake-built C++ solver compatibility test binary failed:\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert "All C++ solver compatibility tests passed." in run.stdout
        return

    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        if shutil.which("cmake") is not None:
            exe_path = _build_ctest_target_with_cmake("cpp_solver_compat_test", tmp_path)
            run = _run_cpp_binary(exe_path)
            assert run.returncode == 0, (
                f"CMake-built C++ solver test failed:\n{run.stdout}\n{run.stderr}"
            )
            assert "All C++ solver compatibility tests passed." in run.stdout
            return
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = _resolve_library_path()
    assert lib_path.exists(), f"Shared library not found at {lib_path}; run CMake build first."

    cpp_src = REPO_ROOT / "tests" / "cpp_solver_compat_test.cpp"
    exe_path = tmp_path / "cpp_solver_compat_test"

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
    comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, (
        f"Failed to compile downstream C++ solver compatibility test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = _run_cpp_binary(exe_path)
    assert run.returncode == 0, (
        f"Downstream C++ solver compatibility test binary failed:\n"
        f"stderr:\n{run.stderr}\n"
        f"stdout:\n{run.stdout}"
    )
    assert "All C++ solver compatibility tests passed." in run.stdout


def test_installed_cmake_external_consumer(tmp_path: Path) -> None:
    """Verify an external installed-package CMake consumer can use OPENLBM_RESTRICT without PRIVATE
    definitions."""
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
            check=False,
        )
        assert cfg_lib.returncode == 0, (
            f"OpenLBM CMake configure failed:\n{cfg_lib.stdout}\n{cfg_lib.stderr}"
        )
        bld_lib = subprocess.run(
            [cmake, "--build", str(build_dir), "--config", "Release", "--parallel"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert bld_lib.returncode == 0, (
            f"OpenLBM CMake build failed:\n{bld_lib.stdout}\n{bld_lib.stderr}"
        )

    install_dir = tmp_path / "install"
    inst = subprocess.run(
        [cmake, "--install", str(build_dir), "--config", "Release", "--prefix", str(install_dir)],
        capture_output=True,
        text=True,
        check=False,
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
#include <type_traits>
#include <utility>
#include <vector>

#include "openlbm/grid.hpp"
#include "openlbm/operator.hpp"
#include "openlbm/portability.hpp"
#include "openlbm/solver.hpp"
#include "openlbm/spectral.hpp"

static_assert(std::is_copy_constructible_v<openlbm::SpectralTransform>);
static_assert(std::is_move_constructible_v<openlbm::SpectralTransform>);
static_assert(std::is_nothrow_move_constructible_v<openlbm::SpectralTransform>);
static_assert(!std::is_copy_assignable_v<openlbm::SpectralTransform>);
static_assert(!std::is_move_assignable_v<openlbm::SpectralTransform>);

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
    const std::size_t cold_bytes = spec.memory_bytes();

    const std::size_t ngrid2d =
        static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
    std::vector<double> field(ngrid2d, 0.0);
    std::vector<double> scaled(ngrid2d, 0.0);
    for (int j = 0; j < grid.nlat; ++j) {
        for (int i = 0; i < grid.nlon; ++i) {
            const std::size_t idx =
                static_cast<std::size_t>(j) * static_cast<std::size_t>(grid.nlon) + i;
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
            std::cerr << "Roundtrip mismatch at " << i << ": " << roundtrip[i]
                      << " vs " << scaled[i] << "\\n";
            return 1;
        }
    }

    // Verify copied and moved SpectralTransform instances link cleanly, start with
    // independent empty scratch pools, and match the original numerically.
    SpectralTransform spec_copy(spec);
    if (spec_copy.memory_bytes() != cold_bytes) {
        std::cerr << "Copied SpectralTransform did not start with empty scratch pool\\n";
        return 1;
    }
    std::vector<double> spec_buf_copy(static_cast<std::size_t>(grid.nmodes), 0.0);
    std::vector<double> roundtrip_copy(ngrid2d, 0.0);
    spec_copy.g2s_2d(scaled.data(), spec_buf_copy.data());
    spec_copy.s2g_2d(spec_buf_copy.data(), roundtrip_copy.data());
    for (std::size_t i = 0; i < ngrid2d; ++i) {
        if (std::abs(roundtrip_copy[i] - roundtrip[i]) > 1e-15) {
            std::cerr << "Copy parity mismatch at " << i << "\\n";
            return 1;
        }
    }

    SpectralTransform spec_moved(std::move(spec_copy));
    if (spec_moved.memory_bytes() != cold_bytes) {
        std::cerr << "Moved SpectralTransform did not start with empty scratch pool\\n";
        return 1;
    }
    std::vector<double> spec_buf_moved(static_cast<std::size_t>(grid.nmodes), 0.0);
    std::vector<double> roundtrip_moved(ngrid2d, 0.0);
    spec_moved.g2s_2d(scaled.data(), spec_buf_moved.data());
    spec_moved.s2g_2d(spec_buf_moved.data(), roundtrip_moved.data());
    for (std::size_t i = 0; i < ngrid2d; ++i) {
        if (std::abs(roundtrip_moved[i] - roundtrip[i]) > 1e-15) {
            std::cerr << "Move parity mismatch at " << i << "\\n";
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
        check=False,
    )
    assert cfg.returncode == 0, (
        f"External consumer CMake configure failed:\n{cfg.stdout}\n{cfg.stderr}"
    )

    bld = subprocess.run(
        [cmake, "--build", str(consumer_build), "--config", "Release", "--parallel"],
        capture_output=True,
        text=True,
        check=False,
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
            env["LD_LIBRARY_PATH"] = os.pathsep.join(
                lib_dirs + ([existing_ld] if existing_ld else [])
            )

    run = subprocess.run(
        [str(exe_path)], env=env, capture_output=True, text=True, timeout=30, check=False
    )
    assert run.returncode == 0, (
        f"External consumer binary failed:\nstderr:\n{run.stderr}\nstdout:\n{run.stdout}"
    )
    assert "External consumer portability test passed." in run.stdout


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="RLIMIT_AS regression requires Linux"
)
def test_cpp_gmres_128mib_rlimit_large_restart(tmp_path: Path) -> None:
    """Under a strict 128 MiB RLIMIT_AS, T3L2 resting GMRES with restart=max_iter=1,000,000 and
    INT_MAX
    converges in 1 step."""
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
    comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, (
        f"Failed to compile C++ RLIMIT_AS regression test:\n"
        f"stderr:\n{comp.stderr}\nstdout:\n{comp.stdout}"
    )

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    run = subprocess.run([str(exe_path)], capture_output=True, text=True, env=env, check=False)
    assert run.returncode == 0, (
        f"C++ 128 MiB RLIMIT_AS GMRES regression test failed:\n"
        f"stderr:\n{run.stderr}\nstdout:\n{run.stdout}"
    )


def test_cpp_slab_basis_oom_metadata_reserve(tmp_path: Path) -> None:
    """Verify SlabBasis::ensure_col releases failed slab attempts before retrying on metadata
    reserve
    OOM."""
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
            assert run.returncode == 0, (
                f"CMake-built SlabBasis OOM test failed:\n{run.stdout}\n{run.stderr}"
            )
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
    comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, (
        f"Failed to compile SlabBasis OOM test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\nstdout:\n{comp.stdout}"
    )

    run = _run_cpp_binary(exe_path)
    assert run.returncode == 0, (
        f"SlabBasis OOM test binary failed:\nstderr:\n{run.stderr}\nstdout:\n{run.stdout}"
    )
    assert "All SlabBasis OOM tests passed." in run.stdout


def test_cpp_batched_transforms_memory_and_zero_alloc_apply(tmp_path: Path) -> None:
    """Verify *_batch transforms across levels 1,2,3,4,5,7,8,9,20, odd/even T, both FFT radices,
    padded grid_stride, nullptr outputs, 1 & 4 threads, memory_bytes(), and zero-alloc apply()."""
    if sys.platform == "win32":
        pytest.skip(
            "Custom operator new + direct g++ link check runs on POSIX; "
            "MSVC headers tested separately"
        )

    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = _resolve_library_path()
    if not lib_path.exists():
        pytest.skip(f"Shared library not found at {lib_path}")

    cpp_src = tmp_path / "batched_spectral_test.cpp"
    exe_path = tmp_path / "batched_spectral_test"
    cpp_src.write_text(
        r"""
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <vector>

#include "openlbm/grid.hpp"
#include "openlbm/operator.hpp"
#include "openlbm/spectral.hpp"
#include "openlbm/state.hpp"

namespace {
std::atomic<bool> g_count_allocs{false};
std::atomic<std::size_t> g_alloc_count{0};
}  // namespace

void* operator new(std::size_t sz) {
    if (g_count_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz == 0 ? 1 : sz);
    if (!p) throw std::bad_alloc();
    return p;
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

static double rel_l2(const std::vector<double>& a, const std::vector<double>& b) {
    assert(a.size() == b.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return std::sqrt(num) / std::max(1e-30, std::sqrt(den));
}

int main() {
    using namespace openlbm;

    // 1. Verify levels 1,2,3,4,5,7,8,9,20 on T21 (odd T, pure radix-4 nlon=64)
    //    plus odd/even T and both FFT radices (mixed radix-4/2 nlon=32 and pure radix-4 nlon=64).
    struct Case {
        int T;
        int nlat;
        int nlon;
        int K;
        bool test_padded_stride;
    };
    const Case cases[] = {
        {21, 32, 64, 1, false},
        {21, 32, 64, 2, false},
        {21, 32, 64, 3, false},
        {21, 32, 64, 4, false},
        {21, 32, 64, 5, true},
        {21, 32, 64, 7, false},
        {21, 32, 64, 8, false},
        {21, 32, 64, 9, true},
        {21, 32, 64, 20, false},
        // Odd T, odd log2 nlon (mixed radix-4 + radix-2)
        {7, 12, 32, 9, true},
        // Even T, odd log2 nlon (mixed radix-4 + radix-2)
        {10, 16, 32, 9, true},
        // Even T, even log2 nlon (pure radix-4)
        {10, 16, 64, 9, true},
    };

    for (const auto& tc : cases) {
        Config cfg = Config::make_default(tc.T, tc.K);
        cfg.nlat = tc.nlat;
        cfg.nlon = tc.nlon;
        Grid grid = Grid::create(
            cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev,
            cfg.sigma.data(), cfg.radius, cfg.omega,
            cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref
        );
        SpectralTransform spec(grid);

        // Verify memory_bytes() accounts for batched panel, Stockham FFT, and c_pack buffers
        const std::size_t nh = static_cast<std::size_t>(grid.nlat / 2);
        const std::size_t panel_sz =
            static_cast<std::size_t>(SpectralTransform::kVectorBatch) *
            (static_cast<std::size_t>(grid.T + 1) * nh + 8);
        const std::size_t c_pack_sz =
            8U * static_cast<std::size_t>((grid.T + 2) / 2 + 1) *
            static_cast<std::size_t>(SpectralTransform::kVectorBatch);
        const std::size_t fft_buf_sz = static_cast<std::size_t>(grid.nlon) * 4U;
        const std::size_t min_one_slot_bytes =
            (8U * panel_sz + 4U * fft_buf_sz + 2U * nh + c_pack_sz) * sizeof(double);
        const std::size_t bytes_before = spec.memory_bytes();

        const int K = tc.K;
        const std::size_t nm = static_cast<std::size_t>(grid.nmodes);
        const std::size_t n2d =
            static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);

        std::vector<double> s_in(static_cast<std::size_t>(K) * nm);
        std::vector<double> vor_in(static_cast<std::size_t>(K) * nm);
        std::vector<double> div_in(static_cast<std::size_t>(K) * nm);
        for (int k = 0; k < K; ++k) {
            for (std::size_t i = 0; i < nm; ++i) {
                const double idx = static_cast<double>(k * 131 + static_cast<int>(i) + 1);
                s_in[static_cast<std::size_t>(k) * nm + i] = std::sin(0.13 * idx);
                vor_in[static_cast<std::size_t>(k) * nm + i] = 1e-5 * std::cos(0.17 * idx);
                div_in[static_cast<std::size_t>(k) * nm + i] = 1e-6 * std::sin(0.23 * idx);
            }
            vor_in[static_cast<std::size_t>(k) * nm] = 0.0;
            div_in[static_cast<std::size_t>(k) * nm] = 0.0;
        }

        // s2g_batch & s2g_3d vs s2g_2d
        std::vector<double> g_batch(static_cast<std::size_t>(K) * n2d, 0.0);
        std::vector<double> g_3d(static_cast<std::size_t>(K) * n2d, 0.0);
        std::vector<double> g_ref(static_cast<std::size_t>(K) * n2d, 0.0);
        spec.s2g_batch(s_in.data(), g_batch.data(), K);
        assert(spec.memory_bytes() - bytes_before >= min_one_slot_bytes);
        spec.s2g_3d(s_in.data(), g_3d.data());
        for (int k = 0; k < K; ++k) {
            spec.s2g_2d(s_in.data() + static_cast<std::size_t>(k) * nm,
                        g_ref.data() + static_cast<std::size_t>(k) * n2d);
        }
        assert(rel_l2(g_batch, g_ref) < 1e-13);
        assert(rel_l2(g_3d, g_ref) < 1e-13);

        // g2s_batch & g2s_3d vs g2s_2d
        std::vector<double> s_batch(static_cast<std::size_t>(K) * nm, 0.0);
        std::vector<double> s_3d(static_cast<std::size_t>(K) * nm, 0.0);
        std::vector<double> s_ref(static_cast<std::size_t>(K) * nm, 0.0);
        spec.g2s_batch(g_ref.data(), s_batch.data(), K);
        spec.g2s_3d(g_ref.data(), s_3d.data());
        for (int k = 0; k < K; ++k) {
            spec.g2s_2d(g_ref.data() + static_cast<std::size_t>(k) * n2d,
                        s_ref.data() + static_cast<std::size_t>(k) * nm);
        }
        assert(rel_l2(s_batch, s_ref) < 1e-13);
        assert(rel_l2(s_3d, s_ref) < 1e-13);

        // vordiv_to_uv_batch & vordiv_to_uv_3d vs vordiv_to_uv_2d
        std::vector<double> u_batch(static_cast<std::size_t>(K) * n2d, 0.0);
        std::vector<double> v_batch(static_cast<std::size_t>(K) * n2d, 0.0);
        std::vector<double> u_3d(static_cast<std::size_t>(K) * n2d, 0.0);
        std::vector<double> v_3d(static_cast<std::size_t>(K) * n2d, 0.0);
        std::vector<double> u_ref(static_cast<std::size_t>(K) * n2d, 0.0);
        std::vector<double> v_ref(static_cast<std::size_t>(K) * n2d, 0.0);
        spec.vordiv_to_uv_batch(vor_in.data(), div_in.data(), u_batch.data(), v_batch.data(), K);
        spec.vordiv_to_uv_3d(vor_in.data(), div_in.data(), u_3d.data(), v_3d.data());
        for (int k = 0; k < K; ++k) {
            spec.vordiv_to_uv_2d(
                vor_in.data() + static_cast<std::size_t>(k) * nm,
                div_in.data() + static_cast<std::size_t>(k) * nm,
                u_ref.data() + static_cast<std::size_t>(k) * n2d,
                v_ref.data() + static_cast<std::size_t>(k) * n2d
            );
        }
        assert(rel_l2(u_batch, u_ref) < 1e-13);
        assert(rel_l2(v_batch, v_ref) < 1e-13);
        assert(rel_l2(u_3d, u_ref) < 1e-13);
        assert(rel_l2(v_3d, v_ref) < 1e-13);

        // curl_div_batch & uv_to_vordiv_3d vs curl_div_2d (all nullptr combinations)
        std::vector<double> c_batch(static_cast<std::size_t>(K) * nm, 0.0);
        std::vector<double> d_batch(static_cast<std::size_t>(K) * nm, 0.0);
        std::vector<double> c_3d(static_cast<std::size_t>(K) * nm, 0.0);
        std::vector<double> d_3d(static_cast<std::size_t>(K) * nm, 0.0);
        std::vector<double> c_ref(static_cast<std::size_t>(K) * nm, 0.0);
        std::vector<double> d_ref(static_cast<std::size_t>(K) * nm, 0.0);
        spec.curl_div_batch(u_ref.data(), v_ref.data(), c_batch.data(), d_batch.data(), K);
        spec.uv_to_vordiv_3d(u_ref.data(), v_ref.data(), c_3d.data(), d_3d.data());
        for (int k = 0; k < K; ++k) {
            spec.curl_div_2d(
                u_ref.data() + static_cast<std::size_t>(k) * n2d,
                v_ref.data() + static_cast<std::size_t>(k) * n2d,
                c_ref.data() + static_cast<std::size_t>(k) * nm,
                d_ref.data() + static_cast<std::size_t>(k) * nm
            );
        }
        assert(rel_l2(c_batch, c_ref) < 1e-13);
        assert(rel_l2(d_batch, d_ref) < 1e-13);
        assert(rel_l2(c_3d, c_ref) < 1e-13);
        assert(rel_l2(d_3d, d_ref) < 1e-13);

        std::vector<double> d_only(static_cast<std::size_t>(K) * nm, 0.0);
        spec.curl_div_batch(u_ref.data(), v_ref.data(), nullptr, d_only.data(), K);
        assert(rel_l2(d_only, d_ref) < 1e-13);

        std::vector<double> c_only(static_cast<std::size_t>(K) * nm, 0.0);
        spec.curl_div_batch(u_ref.data(), v_ref.data(), c_only.data(), nullptr, K);
        assert(rel_l2(c_only, c_ref) < 1e-13);

        spec.curl_div_batch(u_ref.data(), v_ref.data(), nullptr, nullptr, K);
        spec.uv_to_vordiv_3d(u_ref.data(), v_ref.data(), nullptr, nullptr);

        // Verify custom padded grid_stride (as used by LinearOperator::apply's ws_.level_stride)
        if (tc.test_padded_stride) {
            const std::size_t pad_stride = n2d + 16;
            std::vector<double> g_pad(static_cast<std::size_t>(K) * pad_stride, -999.0);
            spec.s2g_batch(s_in.data(), g_pad.data(), K, pad_stride);
            for (int k = 0; k < K; ++k) {
                for (std::size_t j = 0; j < n2d; ++j) {
                    const double diff = std::abs(
                        g_pad[static_cast<std::size_t>(k) * pad_stride + j] -
                        g_ref[static_cast<std::size_t>(k) * n2d + j]
                    );
                    assert(diff < 1e-12);
                }
                for (std::size_t j = n2d; j < pad_stride; ++j) {
                    assert(g_pad[static_cast<std::size_t>(k) * pad_stride + j] == -999.0);
                }
            }
            std::vector<double> s_from_pad(static_cast<std::size_t>(K) * nm, 0.0);
            spec.g2s_batch(g_pad.data(), s_from_pad.data(), K, pad_stride);
            assert(rel_l2(s_from_pad, s_ref) < 1e-13);

            std::vector<double> u_pad(static_cast<std::size_t>(K) * pad_stride, -777.0);
            std::vector<double> v_pad(static_cast<std::size_t>(K) * pad_stride, -777.0);
            spec.vordiv_to_uv_batch(
                vor_in.data(), div_in.data(), u_pad.data(), v_pad.data(), K, pad_stride);
            std::vector<double> c_pad(static_cast<std::size_t>(K) * nm, 0.0);
            std::vector<double> d_pad(static_cast<std::size_t>(K) * nm, 0.0);
            spec.curl_div_batch(
                u_pad.data(), v_pad.data(), c_pad.data(), d_pad.data(), K, pad_stride);
            assert(rel_l2(c_pad, c_ref) < 1e-13);
            assert(rel_l2(d_pad, d_ref) < 1e-13);
        }
    }

    // 2. Verify ensure_scratch_capacity grows memory_bytes() by >= 1 ThreadScratch slot
    {
        Config cfg = Config::make_default(21, 5);
        Grid grid = Grid::create(
            cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev,
            cfg.sigma.data(), cfg.radius, cfg.omega,
            cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref
        );
        SpectralTransform spec(grid);
        const std::size_t b0 = spec.memory_bytes();
        spec.ensure_scratch_capacity(64);
        const std::size_t b1 = spec.memory_bytes();
        assert(b1 > b0);
    }

    // 3. Verify zero dynamic allocations during LinearOperator::apply on a 3D basic state
    {
        Config cfg = Config::make_default(15, 9);
        Grid grid = Grid::create(
            cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev,
            cfg.sigma.data(), cfg.radius, cfg.omega,
            cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref
        );
        SpectralTransform spec(grid);

        BasicState bs;
        bs.allocate(grid);
        bs.is_rest = false;
        bs.T0 = default_temperature_profile(grid.sigma);
        bs.ps0 = grid.p_ref;
        const std::size_t n2d =
            static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
        for (int k = 0; k < grid.nlev; ++k) {
            for (int j = 0; j < grid.nlat; ++j) {
                const double c = grid.coslat[static_cast<std::size_t>(j)];
                for (int i = 0; i < grid.nlon; ++i) {
                    const std::size_t idx =
                        static_cast<std::size_t>(k) * n2d +
                        static_cast<std::size_t>(j) * grid.nlon + i;
                    bs.u[idx] = 20.0 * c *
                        (1.0 + 0.1 * std::cos(grid.lon_rad[static_cast<std::size_t>(i)]));
                    bs.v[idx] = 2.0 * c * std::sin(grid.lon_rad[static_cast<std::size_t>(i)]);
                    bs.T[idx] = bs.T0[static_cast<std::size_t>(k)] + 5.0 * c;
                }
            }
        }
        for (std::size_t idx = 0; idx < n2d; ++idx) {
            bs.ps[idx] = bs.ps0;
        }

        LinearOperator op(grid, spec, cfg);
        op.set_basic_state(bs);

        State x(grid);
        State y(grid);
        for (std::size_t i = 0; i < x.size(); ++i) {
            x.data[i] = 1e-6 * std::sin(0.07 * static_cast<double>(i + 1));
        }

        // Warmup call (ensures OpenMP runtime and per-thread scratch are initialized)
        op.apply(x, y);

        g_alloc_count.store(0, std::memory_order_seq_cst);
        g_count_allocs.store(true, std::memory_order_seq_cst);
        for (int iter = 0; iter < 5; ++iter) {
            op.apply(x, y);
        }
        g_count_allocs.store(false, std::memory_order_seq_cst);
        assert(g_alloc_count.load(std::memory_order_seq_cst) == 0);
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
    comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, (
        f"Failed to compile downstream batched test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    for nthreads in ("1", "4"):
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = nthreads
        run = subprocess.run(
            [str(exe_path)], capture_output=True, text=True, env=env, timeout=60, check=False
        )
        assert run.returncode == 0, (
            f"Downstream batched test binary failed with OMP_NUM_THREADS={nthreads}:\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )


def test_c_api_basic_state_compat_rollback_and_ps0_underflow(tmp_path: Path) -> None:
    """Verify native C ABI basic-state raw/project, overflow rollback, sub-1 Pa, and ps0
    underflow."""
    target_name = "c_api_basic_state_compat_test"
    prebuilt = _find_ctest_binary(target_name)
    if prebuilt is not None:
        run = _run_cpp_binary(prebuilt)
        assert run.returncode == 0, (
            f"Prebuilt C API basic-state test binary failed ({prebuilt}):\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert "All C API basic-state compatibility tests passed." in run.stdout
        return

    if sys.platform == "win32":
        exe_path = _build_ctest_target_with_cmake(target_name, tmp_path)
        run = _run_cpp_binary(exe_path)
        assert run.returncode == 0, (
            f"CMake-built C API basic-state test binary failed:\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert "All C API basic-state compatibility tests passed." in run.stdout
        return

    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        if shutil.which("cmake") is not None:
            exe_path = _build_ctest_target_with_cmake(target_name, tmp_path)
            run = _run_cpp_binary(exe_path)
            assert run.returncode == 0, f"CMake-built C test failed:\n{run.stdout}\n{run.stderr}"
            assert "All C API basic-state compatibility tests passed." in run.stdout
            return
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = _resolve_library_path()
    assert lib_path.exists(), (
        f"Shared library not found at {lib_path}; build or install openlbm first."
    )

    cpp_src = REPO_ROOT / "tests" / f"{target_name}.cpp"
    exe_path = tmp_path / target_name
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
    comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, (
        f"Failed to compile {target_name}:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = _run_cpp_binary(exe_path)
    assert run.returncode == 0, (
        f"{target_name} failed:\nstderr:\n{run.stderr}\nstdout:\n{run.stdout}"
    )
    assert "All C API basic-state compatibility tests passed." in run.stdout
