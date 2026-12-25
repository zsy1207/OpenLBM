"""Tests for source- and ABI-visible C++ header interfaces."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import openlbm
import pytest
from _native_helpers import find_ctest_binary, run_native_binary

REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_library_path() -> Path:
    return openlbm.find_library().resolve()


def test_cpp_compatibility_wrappers(tmp_path: Path, session_cmake_build: Any) -> None:
    """Verify downstream C++ translation units can use State, LinearOperator, Grid, SpectralTransform, and solver APIs."""
    prebuilt = find_ctest_binary("cpp_api_compat_test")
    if prebuilt is not None:
        run = run_native_binary(prebuilt)
        assert run.returncode == 0, (
            f"Prebuilt C++ compatibility test binary failed ({prebuilt}):\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert "All C++ API compatibility tests passed." in run.stdout

        prebuilt_static = find_ctest_binary("cpp_api_compat_test_static")
        if prebuilt_static is not None:
            run_static = run_native_binary(prebuilt_static)
            assert run_static.returncode == 0, (
                f"Prebuilt static C++ compatibility test binary failed ({prebuilt_static}):\n"
                f"stderr:\n{run_static.stderr}\n"
                f"stdout:\n{run_static.stdout}"
            )
            assert "All C++ API compatibility tests passed." in run_static.stdout
        return

    if sys.platform == "win32":
        exe_path = session_cmake_build.build_ctest_target("cpp_api_compat_test")
        run = run_native_binary(exe_path)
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
            exe_path = session_cmake_build.build_ctest_target("cpp_api_compat_test")
            run = run_native_binary(exe_path)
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
    comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile downstream C++ compatibility test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = run_native_binary(exe_path)
    assert run.returncode == 0, (
        f"Downstream C++ compatibility test binary failed:\n"
        f"stderr:\n{run.stderr}\n"
        f"stdout:\n{run.stdout}"
    )
    assert "All C++ API compatibility tests passed." in run.stdout


def test_cpp_solver_old_header_abi_compatibility(tmp_path: Path, session_cmake_build: Any) -> None:
    """Verify a C++ caller compiled against the pre-PR #36 solver.hpp links and runs against libopenlbm."""
    expected_msg = "All C++ old-header ABI compatibility tests passed."
    prebuilt = find_ctest_binary("cpp_solver_old_header_abi_test")
    if prebuilt is not None:
        run = run_native_binary(prebuilt)
        assert run.returncode == 0, (
            f"Prebuilt C++ old-header ABI test failed ({prebuilt}):\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert expected_msg in run.stdout

        prebuilt_static = find_ctest_binary("cpp_solver_old_header_abi_test_static")
        if prebuilt_static is not None:
            run_static = run_native_binary(prebuilt_static)
            assert run_static.returncode == 0, (
                f"Prebuilt static C++ old-header ABI test failed ({prebuilt_static}):\n"
                f"stderr:\n{run_static.stderr}\n"
                f"stdout:\n{run_static.stdout}"
            )
            assert expected_msg in run_static.stdout
        return

    if sys.platform == "win32":
        exe_path = session_cmake_build.build_ctest_target("cpp_solver_old_header_abi_test")
        run = run_native_binary(exe_path)
        assert run.returncode == 0, (
            f"CMake-built C++ old-header ABI test failed:\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert expected_msg in run.stdout
        return

    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        if shutil.which("cmake") is not None:
            exe_path = session_cmake_build.build_ctest_target("cpp_solver_old_header_abi_test")
            run = run_native_binary(exe_path)
            assert run.returncode == 0, (
                f"CMake-built C++ old-header ABI test failed:\n{run.stdout}\n{run.stderr}"
            )
            assert expected_msg in run.stdout
            return
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = _resolve_library_path()
    assert lib_path.exists(), f"Shared library not found at {lib_path}; run CMake build first."

    cpp_src = REPO_ROOT / "tests" / "cpp_solver_old_header_abi_test.cpp"
    exe_path = tmp_path / "cpp_solver_old_header_abi_test"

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
    comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile old-header C++ ABI test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = run_native_binary(exe_path)
    assert run.returncode == 0, (
        f"Old-header C++ ABI test binary failed:\nstderr:\n{run.stderr}\nstdout:\n{run.stdout}"
    )
    assert expected_msg in run.stdout


def test_cpp_solver_v01_and_ex_wrappers(tmp_path: Path, session_cmake_build: Any) -> None:
    """Verify v0.1 OpenLBMSolveInfo* and extended OpenLBMSolveInfoEx* C++ solver entry points."""
    prebuilt = find_ctest_binary("cpp_solver_compat_test")
    if prebuilt is not None:
        run = run_native_binary(prebuilt)
        assert run.returncode == 0, (
            f"Prebuilt C++ solver compatibility test binary failed ({prebuilt}):\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert "All C++ solver compatibility tests passed." in run.stdout

        prebuilt_static = find_ctest_binary("cpp_solver_compat_test_static")
        if prebuilt_static is not None:
            run_static = run_native_binary(prebuilt_static)
            assert run_static.returncode == 0, (
                f"Prebuilt static C++ solver compatibility test binary failed ({prebuilt_static}):\n"
                f"stderr:\n{run_static.stderr}\n"
                f"stdout:\n{run_static.stdout}"
            )
            assert "All C++ solver compatibility tests passed." in run_static.stdout
        return

    if sys.platform == "win32":
        exe_path = session_cmake_build.build_ctest_target("cpp_solver_compat_test")
        run = run_native_binary(exe_path)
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
            exe_path = session_cmake_build.build_ctest_target("cpp_solver_compat_test")
            run = run_native_binary(exe_path)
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
    comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile downstream C++ solver compatibility test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = run_native_binary(exe_path)
    assert run.returncode == 0, (
        f"Downstream C++ solver compatibility test binary failed:\n"
        f"stderr:\n{run.stderr}\n"
        f"stdout:\n{run.stdout}"
    )
    assert "All C++ solver compatibility tests passed." in run.stdout


def test_zonal_precond_float32_and_zero_alloc(tmp_path: Path) -> None:
    """Verify float32 zonal factor memory savings, zero per-call heap allocations in
    apply_preconditioner, and GMRES convergence below 1e-9 on zonal-jet and 3D basic states.
    """
    if sys.platform == "win32":
        pytest.skip("ELF global operator new interposition test runs on POSIX targets")

    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = _resolve_library_path()
    assert lib_path.exists(), f"Shared library not found at {lib_path}; run CMake build first."

    cpp_code = r"""
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <new>
#include <vector>

#include "openlbm/operator.hpp"
#include "openlbm/solver.hpp"

namespace {

std::atomic<bool> g_track_allocs{false};
std::atomic<std::size_t> g_alloc_count{0};

void* tracked_alloc(std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    if (sz == 0) sz = 1;
    void* p = std::malloc(sz);
    if (!p) throw std::bad_alloc();
    return p;
}

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

openlbm::BasicState make_basic_state(
    const openlbm::Grid& grid,
    const openlbm::SpectralTransform& spec,
    bool with_3d_wave
) {
    openlbm::BasicState bs;
    bs.allocate(grid);
    bs.is_rest = false;
    bs.T0 = openlbm::default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;

    const int K = grid.nlev;
    const int nlat = grid.nlat;
    const int nlon = grid.nlon;
    const std::size_t n2d = static_cast<std::size_t>(nlat) * static_cast<std::size_t>(nlon);
    std::vector<double> spec_vor(static_cast<std::size_t>(grid.nmodes), 0.0);
    std::vector<double> spec_div(static_cast<std::size_t>(grid.nmodes), 0.0);
    std::vector<double> spec_tmp(static_cast<std::size_t>(grid.nmodes), 0.0);

    for (int k = 0; k < K; ++k) {
        const double sig = grid.sigma[static_cast<std::size_t>(k)];
        const double jet_amp = 25.0 * std::exp(-0.5 * std::pow((sig - 0.25) / 0.25, 2.0));
        double* uk = bs.u.data() + static_cast<std::size_t>(k) * n2d;
        double* vk = bs.v.data() + static_cast<std::size_t>(k) * n2d;
        double* Tk = bs.T.data() + static_cast<std::size_t>(k) * n2d;
        double* Tanomk = bs.T_anom.data() + static_cast<std::size_t>(k) * n2d;
        double* vork = bs.vor.data() + static_cast<std::size_t>(k) * n2d;
        double* divk = bs.div.data() + static_cast<std::size_t>(k) * n2d;
        double* absv = bs.abs_vor.data() + static_cast<std::size_t>(k) * n2d;

        for (int j = 0; j < nlat; ++j) {
            const double lat = grid.lat_rad[static_cast<std::size_t>(j)];
            const double s2 = std::sin(2.0 * lat);
            const double c = grid.coslat[static_cast<std::size_t>(j)];
            const double u_zonal = jet_amp * s2 * s2;
            const double t_zonal = bs.T0[static_cast<std::size_t>(k)] + 10.0 * (c * c - 0.5);
            for (int i = 0; i < nlon; ++i) {
                const std::size_t idx = static_cast<std::size_t>(j) * nlon + i;
                const double lon = grid.lon_rad[static_cast<std::size_t>(i)];
                double u_val = u_zonal;
                double v_val = 0.0;
                double t_val = t_zonal;
                if (with_3d_wave) {
                    u_val += 2.5 * c * std::cos(lon) * std::sin(2.0 * lat);
                    v_val += 1.5 * c * std::sin(2.0 * lon) * std::cos(lat);
                    t_val += 3.0 * c * c * std::cos(lon - 0.5);
                }
                uk[idx] = u_val;
                vk[idx] = v_val;
                Tk[idx] = t_val;
                Tanomk[idx] = t_val - bs.T0[static_cast<std::size_t>(k)];
            }
        }
        spec.uv_to_vordiv_2d(uk, vk, spec_vor.data(), spec_div.data());
        spec.s2g_2d(spec_vor.data(), vork);
        spec.s2g_2d(spec_div.data(), divk);
        for (int j = 0; j < nlat; ++j) {
            const double fcor = 2.0 * grid.omega * std::sin(grid.lat_rad[static_cast<std::size_t>(j)]);
            for (int i = 0; i < nlon; ++i) {
                const std::size_t idx = static_cast<std::size_t>(j) * nlon + i;
                absv[idx] = vork[idx] + fcor;
            }
        }
    }

    for (int j = 0; j < nlat; ++j) {
        const double c = grid.coslat[static_cast<std::size_t>(j)];
        for (int i = 0; i < nlon; ++i) {
            const std::size_t idx = static_cast<std::size_t>(j) * nlon + i;
            const double lon = grid.lon_rad[static_cast<std::size_t>(i)];
            const double pi_val = with_3d_wave ? (0.01 * c * c * std::cos(lon)) : 0.0;
            bs.pi[idx] = pi_val;
            bs.ps[idx] = bs.ps0 * std::exp(pi_val);
        }
    }
    spec.g2s_2d(bs.pi.data(), spec_tmp.data());
    spec.grad_2d(spec_tmp.data(), bs.dpi_dx.data(), bs.dpi_dy.data());
    for (int k = 0; k < K; ++k) {
        const double* uk = bs.u.data() + static_cast<std::size_t>(k) * n2d;
        const double* vk = bs.v.data() + static_cast<std::size_t>(k) * n2d;
        double* vgp = bs.v_dot_grad_pi.data() + static_cast<std::size_t>(k) * n2d;
        for (std::size_t idx = 0; idx < n2d; ++idx) {
            vgp[idx] = uk[idx] * bs.dpi_dx[idx] + vk[idx] * bs.dpi_dy[idx];
        }
    }
    return bs;
}

}  // namespace

void* operator new(std::size_t sz) { return tracked_alloc(sz); }
void* operator new[](std::size_t sz) { return tracked_alloc(sz); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
    using namespace openlbm;

    Config cfg = Config::make_default(21, 5);
    Grid grid = Grid::create(
        cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev,
        cfg.sigma.data(), cfg.radius, cfg.omega, cfg.gravity,
        cfg.r_gas, cfg.cp, cfg.p_ref
    );
    SpectralTransform spec(grid);

    BasicState bs_rest;
    bs_rest.allocate(grid);
    bs_rest.is_rest = true;
    bs_rest.T0 = default_temperature_profile(grid.sigma);
    bs_rest.ps0 = grid.p_ref;

    BasicState bs_zonal = make_basic_state(grid, spec, false);
    BasicState bs_3d = make_basic_state(grid, spec, true);

    Forcing f(grid);
    for (int k = 0; k < grid.nlev; ++k) {
        const double amp = 1e-5 * std::sin(3.14159265358979323846 * (k + 0.5) / grid.nlev);
        for (int m = 1; m <= 4; ++m) {
            const int ridx = grid.real_idx(m, m + 1);
            f.temp(k)[ridx] = amp / static_cast<double>(m);
            f.temp(k)[ridx + 1] = -0.5 * amp / static_cast<double>(m);
        }
    }

    State z(grid);
    LinearOperator op(grid, spec, cfg);

    // 1. Resting basic state: first apply_preconditioner lazily builds the BTD table and
    //    warms the workspace; subsequent repeated calls must perform zero heap allocations.
    op.set_basic_state(bs_rest);
    const std::size_t rest_bytes = op.memory_bytes();
    op.apply_preconditioner(f, z);
    CHECK(op.memory_bytes() > rest_bytes);
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    for (int iter = 0; iter < 5; ++iter) {
        op.apply_preconditioner(f, z);
    }
    g_track_allocs.store(false, std::memory_order_relaxed);
    CHECK(g_alloc_count.load(std::memory_order_relaxed) == 0);

    // 2. Switch resting -> zonal-jet basic state: zero heap allocations + reduced memory_bytes
    op.set_basic_state(bs_zonal);
    const std::size_t zonal_bytes = op.memory_bytes();
    CHECK(zonal_bytes > rest_bytes);

    // Verify zonal tables use float32 (20 bytes/entry) rather than double (40 bytes/entry).
    {
        Config cfg_mem = Config::make_default(21, 12);
        Grid grid_mem = Grid::create(
            cfg_mem.truncation, cfg_mem.nlat, cfg_mem.nlon, cfg_mem.nlev,
            cfg_mem.sigma.data(), cfg_mem.radius, cfg_mem.omega, cfg_mem.gravity,
            cfg_mem.r_gas, cfg_mem.cp, cfg_mem.p_ref
        );
        SpectralTransform spec_mem(grid_mem);

        BasicState bs_mem_rest;
        bs_mem_rest.allocate(grid_mem);
        bs_mem_rest.is_rest = true;
        bs_mem_rest.T0 = default_temperature_profile(grid_mem.sigma);
        bs_mem_rest.ps0 = grid_mem.p_ref;
        LinearOperator op_mem_rest(grid_mem, spec_mem, cfg_mem);
        op_mem_rest.set_basic_state(bs_mem_rest);
        // Resting BTD tables and precond workspace are built lazily on first apply_preconditioner;
        // warm them so op_mem_zonal - op_mem_rest isolates zonal tables + 3D cache/scratch.
        State f_mem(grid_mem), z_mem(grid_mem);
        op_mem_rest.apply_preconditioner(f_mem, z_mem);

        BasicState bs_mem_zonal = make_basic_state(grid_mem, spec_mem, false);
        LinearOperator op_mem_zonal(grid_mem, spec_mem, cfg_mem);
        op_mem_zonal.set_basic_state(bs_mem_zonal);

        std::size_t mat_tot_m = 0;
        std::size_t piv_tot_m = 0;
        std::size_t smat_tot_m = 0;
        std::size_t spiv_tot_m = 0;
        const std::size_t Km = static_cast<std::size_t>(grid_mem.nlev);
        const std::size_t Bm = Km + 1;
        const std::size_t Tm = static_cast<std::size_t>(grid_mem.T);
        const std::size_t n_schur_m = std::min<std::size_t>(Tm, 20);
        const std::size_t max_len_m = Tm / 2 + 2;
        for (int m = 1; m <= grid_mem.T; ++m) {
            const std::size_t Nm = static_cast<std::size_t>(grid_mem.T - m + 1);
            mat_tot_m += Km * Nm * Nm;
            piv_tot_m += Km * Nm;
        }
        for (std::size_t m = 1; m <= n_schur_m; ++m) {
            const std::size_t Nm_s = n_schur_m - m + 1;
            smat_tot_m += (Bm * Nm_s) * (Bm * Nm_s);
            spiv_tot_m += Bm * Nm_s;
        }
        const std::size_t n2d_m = static_cast<std::size_t>(grid_mem.nlat) * grid_mem.nlon;
        const std::size_t stride_m =
            ((n2d_m * sizeof(double)) % 4096 == 0) ? (n2d_m + 8) : n2d_m;
        std::size_t stagger_doubles = 0;
        for (std::size_t idx : {0u, 1u, 2u, 3u, 4u, 5u, 9u, 10u, 11u, 12u, 13u, 14u, 15u}) {
            stagger_doubles += ((idx * 3u) % 64u) * 8u;
        }
        const std::size_t apply_ws_base =
            ((13 * Km + 1) * stride_m + stagger_doubles + 3 * n2d_m
             + 2 * Km * static_cast<std::size_t>(grid_mem.nmodes)) * sizeof(double);
        const std::size_t per_thread_extra =
            (3 * Km * 64 + (Km + 1) * 64) * sizeof(double)
            + (2 * max_len_m * Bm + 6 * Bm) * 8
            + (2 * Km * (Tm + 1) + (Tm + 1)) * 16
            + 2 * Bm * n_schur_m * 8;
        const std::size_t max_threads_est = 16;
        // Slack for tail tables at n = 21; there are none at the default cutoff.
        const std::size_t p2_tables_upper =
            Tm * (4 * Bm * Bm * 8 + 2 * Bm * sizeof(int) + 64);
        const std::size_t exact_float32_delta =
            20 * mat_tot_m + 2 * piv_tot_m * sizeof(int)
            + 8 * smat_tot_m + spiv_tot_m * sizeof(int)
            + p2_tables_upper
            + 4 * (Tm + 2) * sizeof(std::size_t)
            + apply_ws_base
            + max_threads_est * per_thread_extra;
        const std::size_t actual_delta = op_mem_zonal.memory_bytes() - op_mem_rest.memory_bytes();
        // Float32 saves 20 * mat_tot_m (~794 KiB at T21L12). Actual delta must be well below double-zonal delta.
        const std::size_t double_zonal_delta_min =
            40 * mat_tot_m + 2 * piv_tot_m * sizeof(int)
            + 8 * smat_tot_m + spiv_tot_m * sizeof(int)
            + apply_ws_base;
        CHECK(actual_delta < double_zonal_delta_min);
        CHECK(actual_delta <= exact_float32_delta);
    }

    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    for (int iter = 0; iter < 5; ++iter) {
        op.apply_preconditioner(f, z);
    }
    g_track_allocs.store(false, std::memory_order_relaxed);
    CHECK(g_alloc_count.load(std::memory_order_relaxed) == 0);

    // 3. GMRES convergence below 1e-9 on zonal-jet basic state
    State x_zonal(grid);
    OpenLBMSolveInfo info_zonal{};
    solve_gmres(grid, op, f.data.data(), x_zonal.data.data(), 1e-10, 80, 30, &info_zonal);
    CHECK(info_zonal.converged == 1);
    CHECK(info_zonal.rel_residual < 1e-9);

    // 4. 3D basic state: zero heap allocations + GMRES convergence below 1e-9
    op.set_basic_state(bs_3d);
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    for (int iter = 0; iter < 5; ++iter) {
        op.apply_preconditioner(f, z);
    }
    g_track_allocs.store(false, std::memory_order_relaxed);
    CHECK(g_alloc_count.load(std::memory_order_relaxed) == 0);

    State x_3d(grid);
    OpenLBMSolveInfoEx info_3d{};
    solve_gmres_ex(grid, op, f.data.data(), x_3d.data.data(), 1e-10, 80, 30, &info_3d);
    CHECK(info_3d.pinned_converged == 1);
    CHECK(info_3d.pinned_rel_residual < 1e-9);
    {
        State res_3d(grid);
        op.apply(x_3d, res_3d);
        const std::size_t N = res_3d.data.size();
        const std::size_t pi0_idx = static_cast<std::size_t>(grid.pi_offset());
        double non_gauge_sq = 0.0;
        double f_sq = 0.0;
        for (std::size_t idx = 0; idx < N; ++idx) {
            const double r = res_3d.data[idx] + f.data[idx];
            if (idx != pi0_idx) {
                non_gauge_sq += r * r;
            }
            f_sq += f.data[idx] * f.data[idx];
        }
        CHECK(std::sqrt(non_gauge_sq / f_sq) < 1e-9);
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "Zonal float32 + zero-alloc preconditioner tests passed.\n";
    return 0;
}
"""
    cpp_src = tmp_path / "zonal_precond_test.cpp"
    cpp_src.write_text(cpp_code, encoding="utf-8")
    exe_path = tmp_path / "zonal_precond_test"

    compile_cmd = [
        cxx,
        "-std=c++20",
        "-O2",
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
    comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile zonal preconditioner regression test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = run_native_binary(exe_path)
    assert run.returncode == 0, (
        f"Zonal preconditioner regression test binary failed:\n"
        f"stderr:\n{run.stderr}\n"
        f"stdout:\n{run.stdout}"
    )
    assert "Zonal float32 + zero-alloc preconditioner tests passed." in run.stdout


def test_precond_concurrent_host_threads_and_true_residuals(tmp_path: Path) -> None:
    """Verify concurrent host-thread apply_preconditioner safety and true residuals near zero damping and strong/high-m jets."""
    if sys.platform == "win32":
        pytest.skip("Standalone POSIX -pthread compilation check runs on POSIX platforms")
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = _resolve_library_path()
    assert lib_path.exists(), f"Shared library not found at {lib_path}; run CMake build first."

    cpp_code = r"""
#include <atomic>
#include <cmath>
#include <iostream>
#include <thread>
#include <vector>

#include "openlbm/operator.hpp"
#include "openlbm/solver.hpp"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::cerr << "FAIL (" << __LINE__ << "): " << #cond << "\n";          \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

openlbm::BasicState make_zonal_jet(
    const openlbm::Grid& grid,
    const openlbm::SpectralTransform& spec,
    double u_max
) {
    using namespace openlbm;
    BasicState bs;
    bs.allocate(grid);
    bs.is_rest = false;
    bs.T0 = default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;

    const int K = grid.nlev;
    const int nlat = grid.nlat;
    const int nlon = grid.nlon;
    const std::size_t n2d = static_cast<std::size_t>(nlat) * nlon;
    std::vector<double> spec_vor(static_cast<std::size_t>(grid.nmodes), 0.0);
    std::vector<double> spec_div(static_cast<std::size_t>(grid.nmodes), 0.0);

    for (int k = 0; k < K; ++k) {
        const double sig = grid.sigma[static_cast<std::size_t>(k)];
        const double jet_vert = std::exp(-std::pow((sig - 0.25) / 0.22, 2.0));
        double* uk = bs.u.data() + static_cast<std::size_t>(k) * n2d;
        double* vk = bs.v.data() + static_cast<std::size_t>(k) * n2d;
        double* Tk = bs.T.data() + static_cast<std::size_t>(k) * n2d;
        double* Tanomk = bs.T_anom.data() + static_cast<std::size_t>(k) * n2d;
        double* vork = bs.vor.data() + static_cast<std::size_t>(k) * n2d;
        double* divk = bs.div.data() + static_cast<std::size_t>(k) * n2d;
        double* absv = bs.abs_vor.data() + static_cast<std::size_t>(k) * n2d;

        for (int j = 0; j < nlat; ++j) {
            const double lat = grid.lat_rad[static_cast<std::size_t>(j)];
            const double s2 = std::sin(2.0 * lat);
            const double c = grid.coslat[static_cast<std::size_t>(j)];
            const double u_val = u_max * jet_vert * s2 * s2;
            const double t_val = bs.T0[static_cast<std::size_t>(k)] + 25.0 * (c * c - 2.0 / 3.0);
            for (int i = 0; i < nlon; ++i) {
                const std::size_t idx = static_cast<std::size_t>(j) * nlon + i;
                uk[idx] = u_val;
                vk[idx] = 0.0;
                Tk[idx] = t_val;
                Tanomk[idx] = t_val - bs.T0[static_cast<std::size_t>(k)];
            }
        }
        spec.uv_to_vordiv_2d(uk, vk, spec_vor.data(), spec_div.data());
        spec.s2g_2d(spec_vor.data(), vork);
        spec.s2g_2d(spec_div.data(), divk);
        for (int j = 0; j < nlat; ++j) {
            const double fcor = 2.0 * grid.omega * std::sin(grid.lat_rad[static_cast<std::size_t>(j)]);
            for (int i = 0; i < nlon; ++i) {
                const std::size_t idx = static_cast<std::size_t>(j) * nlon + i;
                absv[idx] = vork[idx] + fcor;
            }
        }
    }
    for (std::size_t idx = 0; idx < n2d; ++idx) {
        bs.pi[idx] = 0.0;
        bs.ps[idx] = bs.ps0;
    }
    return bs;
}

void verify_concurrent_apply_preconditioner(
    const openlbm::Grid& grid,
    const openlbm::LinearOperator& op
) {
    using namespace openlbm;
    constexpr int kNumHosts = 4;
    constexpr int kIters = 40;

    std::vector<State> r_vecs;
    std::vector<State> z_refs;
    r_vecs.reserve(kNumHosts);
    z_refs.reserve(kNumHosts);

    for (int t = 0; t < kNumHosts; ++t) {
        State r(grid);
        for (int k = 0; k < grid.nlev; ++k) {
            for (int m = 0; m <= grid.T; ++m) {
                for (int n = std::max(1, m); n <= grid.T; ++n) {
                    const int ridx = grid.real_idx(m, n);
                    const double phase = 0.37 * (t + 1) + 0.13 * k + 0.07 * m + 0.03 * n;
                    const double scale = 1e-5 / (1.0 + 0.1 * n);
                    r.vor(k)[ridx] = scale * std::sin(phase);
                    r.div(k)[ridx] = 0.5 * scale * std::cos(phase * 1.3);
                    r.temp(k)[ridx] = 2.0 * scale * std::sin(phase * 0.7 + 0.5);
                    if (m > 0) {
                        r.vor(k)[ridx + 1] = scale * std::cos(phase * 1.1);
                        r.div(k)[ridx + 1] = -0.5 * scale * std::sin(phase * 0.9);
                        r.temp(k)[ridx + 1] = 2.0 * scale * std::cos(phase * 1.7);
                    }
                }
            }
        }
        State z_ref(grid);
        op.apply_preconditioner(r, z_ref);
        r_vecs.push_back(std::move(r));
        z_refs.push_back(std::move(z_ref));
    }

    std::atomic<int> arrived{0};
    std::atomic<int> phase{0};
    std::atomic<int> mismatches{0};
    std::vector<std::thread> threads;
    threads.reserve(kNumHosts);

    for (int t = 0; t < kNumHosts; ++t) {
        threads.emplace_back([&, t]() {
            State z_out(grid);
            for (int iter = 0; iter < kIters; ++iter) {
                const int cur_phase = iter;
                if (arrived.fetch_add(1, std::memory_order_acq_rel) == kNumHosts - 1) {
                    arrived.store(0, std::memory_order_relaxed);
                    phase.store(cur_phase + 1, std::memory_order_release);
                } else {
                    while (phase.load(std::memory_order_acquire) < cur_phase + 1) {
                        std::this_thread::yield();
                    }
                }
                op.apply_preconditioner(r_vecs[static_cast<std::size_t>(t)], z_out);
                const auto& ref = z_refs[static_cast<std::size_t>(t)].data;
                bool ok = true;
                for (std::size_t i = 0; i < ref.size(); ++i) {
                    if (z_out.data[i] != ref[i]) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) {
                    mismatches.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    CHECK(mismatches.load(std::memory_order_relaxed) == 0);
}

void verify_true_residual(
    int T,
    int K,
    double u_max,
    double damping_rate,
    double hdiff_efold,
    int m_force,
    int max_iter,
    double max_true_rel,
    openlbm::VerticalScheme vertical_scheme = openlbm::VerticalScheme::SimmonsBurridge
) {
    using namespace openlbm;
    Config cfg = Config::make_default(T, K);
    cfg.vertical_scheme = vertical_scheme;
    if (damping_rate >= 0.0) {
        for (int k = 0; k < K; ++k) {
            cfg.rayleigh_vor[k] = damping_rate;
            cfg.rayleigh_div[k] = damping_rate;
            cfg.newtonian_T[k] = damping_rate;
        }
        cfg.pi_damping = damping_rate;
    }
    if (hdiff_efold >= 0.0) {
        cfg.hdiff_efold_sec = hdiff_efold;
    }

    Grid grid = Grid::create(
        cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev,
        cfg.sigma.data(), cfg.radius, cfg.omega, cfg.gravity,
        cfg.r_gas, cfg.cp, cfg.p_ref, nullptr, cfg.vertical_scheme
    );
    SpectralTransform spec(grid);
    BasicState bs = make_zonal_jet(grid, spec, u_max);
    LinearOperator op(grid, spec, cfg);
    op.set_basic_state(bs);

    Forcing f(grid);
    for (int k = 0; k < K; ++k) {
        const double amp = 1e-5 * std::sin(3.14159265358979323846 * (k + 0.5) / K);
        const int n_mode = std::min(T, m_force + 1);
        const int ridx = grid.real_idx(m_force, n_mode);
        f.temp(k)[ridx] = amp;
        f.temp(k)[ridx + 1] = -0.5 * amp;
    }

    State x(grid), y(grid);
    OpenLBMSolveInfo info{};
    solve_gmres(grid, op, f.data.data(), x.data.data(), 1e-10, max_iter, 40, &info);

    op.apply(x.data.data(), y.data.data());
    double num2 = 0.0;
    double den2 = 0.0;
    for (int i = 0; i < grid.state_size; ++i) {
        const double r = y.data[static_cast<std::size_t>(i)] + f.data[static_cast<std::size_t>(i)];
        num2 += r * r;
        const double fi = f.data[static_cast<std::size_t>(i)];
        den2 += fi * fi;
    }
    const double true_rel = std::sqrt(num2 / den2);
    if (info.converged != 1 || !std::isfinite(true_rel) || !(true_rel < max_true_rel)) {
        std::cerr << "CASE FAIL: scheme="
                  << (vertical_scheme == VerticalScheme::SimmonsBurridge ? "SimmonsBurridge" : "LegacyMidpoint")
                  << " T=" << T << " K=" << K << " u_max=" << u_max
                  << " damp=" << damping_rate << " hdiff=" << hdiff_efold
                  << " m=" << m_force << " max_iter=" << max_iter
                  << " converged=" << info.converged << " iters=" << info.iterations
                  << " gmres_rel=" << info.rel_residual << " true_rel=" << true_rel
                  << " limit=" << max_true_rel << "\n";
    }
    CHECK(info.converged == 1);
    CHECK(std::isfinite(true_rel));
    CHECK(true_rel < max_true_rel);
}

}  // namespace

int main() {
    using namespace openlbm;

    // 1. Concurrent host-thread apply_preconditioner on shared const LinearOperator
    Config cfg = Config::make_default(21, 5);
    Grid grid = Grid::create(
        cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev,
        cfg.sigma.data(), cfg.radius, cfg.omega, cfg.gravity,
        cfg.r_gas, cfg.cp, cfg.p_ref
    );
    SpectralTransform spec(grid);

    BasicState bs_rest;
    bs_rest.allocate(grid);
    bs_rest.is_rest = true;
    bs_rest.T0 = default_temperature_profile(grid.sigma);
    bs_rest.ps0 = grid.p_ref;

    BasicState bs_jet = make_zonal_jet(grid, spec, 45.0);

    LinearOperator op(grid, spec, cfg);
    op.set_basic_state(bs_jet);
    verify_concurrent_apply_preconditioner(grid, op);

    op.set_basic_state(bs_rest);
    verify_concurrent_apply_preconditioner(grid, op);

    // 2. True residual verification near zero damping and on strong/high-m jets
    // Default Simmons-Burridge vertical scheme. By default the dense Schur block covers every n
    // at T21 (about 67 / 19 / 15 / 96 iterations at tol=1e-10, restart=40); with
    // OPENLBM_SCHUR_CUTOFF=20, n=21 uses the tail tables (about 163 / 19 / 15 / 191).
    verify_true_residual(21, 5, 30.0, 1e-9,  0.0,  3, 1500, 1e-9, VerticalScheme::SimmonsBurridge);
    verify_true_residual(21, 5, 60.0, -1.0, -1.0, 11,  120, 1e-9, VerticalScheme::SimmonsBurridge);
    verify_true_residual(21, 5, 60.0, -1.0, -1.0, 15,  120, 1e-9, VerticalScheme::SimmonsBurridge);
    verify_true_residual(21, 5, 60.0, 1e-9,  0.0, 15, 1100, 1e-9, VerticalScheme::SimmonsBurridge);

    // LegacyMidpoint vertical scheme (about 56 / 57 iterations, 139 / 139 with cutoff 20).
    verify_true_residual(21, 5, 30.0, 1e-9,  0.0,  3, 1000, 1e-9, VerticalScheme::LegacyMidpoint);
    verify_true_residual(21, 5, 60.0, 1e-9,  0.0, 15,  500, 1e-9, VerticalScheme::LegacyMidpoint);

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "Concurrent host-thread preconditioner and true residual tests passed.\n";
    return 0;
}
"""
    cpp_src = tmp_path / "precond_concurrent_residual_test.cpp"
    cpp_src.write_text(cpp_code, encoding="utf-8")
    exe_path = tmp_path / "precond_concurrent_residual_test"

    compile_cmd = [
        cxx,
        "-std=c++20",
        "-O2",
        "-pthread",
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
    comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile concurrent preconditioner regression test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    for omp_threads, cutoff in (("1", ""), ("2", ""), ("2", "20")):
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = omp_threads
        env["OPENLBM_SCHUR_CUTOFF"] = cutoff
        run = subprocess.run(
            [str(exe_path)], check=False, env=env, capture_output=True, text=True, timeout=60
        )
        assert run.returncode == 0, (
            f"Concurrent preconditioner test failed with OMP_NUM_THREADS={omp_threads}, "
            f"OPENLBM_SCHUR_CUTOFF={cutoff!r}:\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert "Concurrent host-thread preconditioner and true residual tests passed." in run.stdout


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="Global operator new interposition requires Linux ELF",
)
def test_precond_workspace_growth_alloc_failure_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify warm-1-thread -> grow -> injected bad_alloc -> successful same-size retry in apply_preconditioner."""
    monkeypatch.setenv("OPENLBM_SCHUR_CUTOFF", "20")
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = _resolve_library_path()
    assert lib_path.exists(), f"Shared library not found at {lib_path}; run CMake build first."

    cpp_code = r"""
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <new>
#include <omp.h>
#include <vector>

#include "openlbm/operator.hpp"

namespace {

std::atomic<bool> g_track_allocs{false};
std::atomic<std::size_t> g_alloc_count{0};
std::atomic<std::size_t> g_fail_on_alloc{0};

void* tracked_alloc(std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        const std::size_t idx = g_alloc_count.fetch_add(1, std::memory_order_relaxed) + 1;
        const std::size_t fail_target = g_fail_on_alloc.load(std::memory_order_relaxed);
        if (fail_target > 0 && idx == fail_target) {
            // Disarm immediately so exception unwinding and catch-block handling do not fail.
            g_fail_on_alloc.store(0, std::memory_order_relaxed);
            throw std::bad_alloc();
        }
    }
    if (sz == 0) sz = 1;
    void* p = std::malloc(sz);
    if (!p) throw std::bad_alloc();
    return p;
}

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

openlbm::BasicState make_zonal_jet(
    const openlbm::Grid& grid,
    const openlbm::SpectralTransform& spec,
    double u_max
) {
    using namespace openlbm;
    BasicState bs;
    bs.allocate(grid);
    bs.is_rest = false;
    bs.T0 = default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;

    const int K = grid.nlev;
    const int nlat = grid.nlat;
    const int nlon = grid.nlon;
    const std::size_t n2d = static_cast<std::size_t>(nlat) * nlon;
    std::vector<double> spec_vor(static_cast<std::size_t>(grid.nmodes), 0.0);
    std::vector<double> spec_div(static_cast<std::size_t>(grid.nmodes), 0.0);

    for (int k = 0; k < K; ++k) {
        const double sig = grid.sigma[static_cast<std::size_t>(k)];
        const double jet_vert = std::exp(-std::pow((sig - 0.25) / 0.22, 2.0));
        double* uk = bs.u.data() + static_cast<std::size_t>(k) * n2d;
        double* vk = bs.v.data() + static_cast<std::size_t>(k) * n2d;
        double* Tk = bs.T.data() + static_cast<std::size_t>(k) * n2d;
        double* Tanomk = bs.T_anom.data() + static_cast<std::size_t>(k) * n2d;
        double* vork = bs.vor.data() + static_cast<std::size_t>(k) * n2d;
        double* divk = bs.div.data() + static_cast<std::size_t>(k) * n2d;
        double* absv = bs.abs_vor.data() + static_cast<std::size_t>(k) * n2d;

        for (int j = 0; j < nlat; ++j) {
            const double lat = grid.lat_rad[static_cast<std::size_t>(j)];
            const double s2 = std::sin(2.0 * lat);
            const double c = grid.coslat[static_cast<std::size_t>(j)];
            const double u_val = u_max * jet_vert * s2 * s2;
            const double t_val = bs.T0[static_cast<std::size_t>(k)] + 20.0 * (c * c - 2.0 / 3.0);
            for (int i = 0; i < nlon; ++i) {
                const std::size_t idx = static_cast<std::size_t>(j) * nlon + i;
                uk[idx] = u_val;
                vk[idx] = 0.0;
                Tk[idx] = t_val;
                Tanomk[idx] = t_val - bs.T0[static_cast<std::size_t>(k)];
            }
        }
        spec.uv_to_vordiv_2d(uk, vk, spec_vor.data(), spec_div.data());
        spec.s2g_2d(spec_vor.data(), vork);
        spec.s2g_2d(spec_div.data(), divk);
        for (int j = 0; j < nlat; ++j) {
            const double fcor = 2.0 * grid.omega * std::sin(grid.lat_rad[static_cast<std::size_t>(j)]);
            for (int i = 0; i < nlon; ++i) {
                const std::size_t idx = static_cast<std::size_t>(j) * nlon + i;
                absv[idx] = vork[idx] + fcor;
            }
        }
    }
    for (std::size_t idx = 0; idx < n2d; ++idx) {
        bs.pi[idx] = 0.0;
        bs.ps[idx] = bs.ps0;
    }
    return bs;
}

bool states_equal(const openlbm::State& a, const openlbm::State& b) {
    if (a.data.size() != b.data.size()) return false;
    for (std::size_t i = 0; i < a.data.size(); ++i) {
        if (a.data[i] != b.data[i]) return false;
    }
    return true;
}

void verify_growth_failure_recovery(
    const openlbm::Grid& grid,
    openlbm::LinearOperator& op,
    const openlbm::BasicState& bs,
    const openlbm::Forcing& f,
    std::size_t expected_allocs,
    std::size_t expected_per_thread_bytes
) {
    using namespace openlbm;
    State z_ref(grid);
    State z_warm(grid);
    State z_fail(grid);
    State z_retry(grid);

    // Establish 1-thread reference
    omp_set_num_threads(1);
    op.set_basic_state(bs);
    op.apply_preconditioner(f, z_ref);

    std::size_t injected_failures = 0;
    for (std::size_t fail_at = 1; fail_at <= 64; ++fail_at) {
        // 1. Warm one-thread workspace
        omp_set_num_threads(1);
        op.set_basic_state(bs);
        op.apply_preconditioner(f, z_warm);
        CHECK(states_equal(z_warm, z_ref));
        const std::size_t mem_1t = op.memory_bytes();

        // 2. Grow to 2 threads with injected bad_alloc on allocation #fail_at
        omp_set_num_threads(2);
        bool caught_bad_alloc = false;
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_fail_on_alloc.store(fail_at, std::memory_order_relaxed);
        g_track_allocs.store(true, std::memory_order_relaxed);
        try {
            op.apply_preconditioner(f, z_fail);
        } catch (const std::bad_alloc&) {
            caught_bad_alloc = true;
        }
        g_track_allocs.store(false, std::memory_order_relaxed);
        g_fail_on_alloc.store(0, std::memory_order_relaxed);

        if (!caught_bad_alloc) {
            // Reached past the last allocation performed during growth.
            CHECK(states_equal(z_fail, z_ref));
            break;
        }
        ++injected_failures;

        // Transactional rollback: failed growth must leave the 1-thread workspace memory intact.
        CHECK(op.memory_bytes() == mem_1t);

        // 3. Verify intact warm 1-thread workspace on early and late (thread-1) failure points
        if (fail_at == 2 || fail_at == expected_allocs - 2) {
            omp_set_num_threads(1);
            g_alloc_count.store(0, std::memory_order_relaxed);
            g_track_allocs.store(true, std::memory_order_relaxed);
            op.apply_preconditioner(f, z_warm);
            g_track_allocs.store(false, std::memory_order_relaxed);
            CHECK(g_alloc_count.load(std::memory_order_relaxed) == 0);
            CHECK(states_equal(z_warm, z_ref));
            omp_set_num_threads(2);
        }

        // 4. Same-size (2-thread) retry must succeed, match reference exactly, and account for 2-thread workspace
        std::fill(z_retry.data.begin(), z_retry.data.end(), 0.0);
        op.apply_preconditioner(f, z_retry);
        CHECK(states_equal(z_retry, z_ref));
        const std::size_t mem_2t = op.memory_bytes();
        CHECK(mem_2t >= mem_1t + expected_per_thread_bytes);

        // 5. Subsequent 2-thread call must perform zero heap allocations
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_track_allocs.store(true, std::memory_order_relaxed);
        op.apply_preconditioner(f, z_retry);
        g_track_allocs.store(false, std::memory_order_relaxed);
        CHECK(g_alloc_count.load(std::memory_order_relaxed) == 0);
        CHECK(states_equal(z_retry, z_ref));
    }

    CHECK(injected_failures == expected_allocs);
}

// Every allocation failure during set_basic_state() must surface as bad_alloc and keep the old state.
void verify_set_basic_state_failure_recovery(
    const openlbm::Grid& grid,
    openlbm::LinearOperator& op,
    const openlbm::BasicState& bs_old,
    const openlbm::BasicState& bs_new,
    const openlbm::Forcing& f
) {
    using namespace openlbm;
    omp_set_num_threads(2);
    State z_ref(grid);
    State z(grid);
    op.set_basic_state(bs_old);
    op.apply_preconditioner(f, z_ref);
    bool completed = false;
    for (std::size_t fail_at = 1; fail_at <= 400 && !completed; ++fail_at) {
        bool caught_bad_alloc = false;
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_fail_on_alloc.store(fail_at, std::memory_order_relaxed);
        g_track_allocs.store(true, std::memory_order_relaxed);
        try {
            op.set_basic_state(bs_new);
        } catch (const std::bad_alloc&) {
            caught_bad_alloc = true;
        }
        g_track_allocs.store(false, std::memory_order_relaxed);
        g_fail_on_alloc.store(0, std::memory_order_relaxed);
        if (caught_bad_alloc) {
            CHECK(op.basic_state() == &bs_old);
            op.apply_preconditioner(f, z);
            CHECK(states_equal(z, z_ref));
        } else {
            CHECK(op.basic_state() == &bs_new);
            op.apply_preconditioner(f, z);
            completed = true;
        }
    }
    CHECK(completed);
}

// Every allocation failure during set_precond_max_bytes() on a 3D state with an active zonal
// preconditioner must surface as bad_alloc and keep the prior basic state and preconditioner intact.
void verify_set_precond_max_bytes_failure_recovery(
    const openlbm::Grid& grid,
    openlbm::LinearOperator& op,
    const openlbm::BasicState& bs,
    std::size_t new_budget,
    const openlbm::Forcing& f
) {
    using namespace openlbm;
    omp_set_num_threads(2);
    State z_ref(grid);
    State z(grid);
    op.set_basic_state(bs);
    op.set_precond_max_bytes(0);
    op.apply_preconditioner(f, z_ref);
    const std::size_t mem_ref = op.memory_bytes();
    bool completed = false;
    for (std::size_t fail_at = 1; fail_at <= 400 && !completed; ++fail_at) {
        bool caught_bad_alloc = false;
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_fail_on_alloc.store(fail_at, std::memory_order_relaxed);
        g_track_allocs.store(true, std::memory_order_relaxed);
        try {
            op.set_precond_max_bytes(new_budget);
        } catch (const std::bad_alloc&) {
            caught_bad_alloc = true;
        }
        g_track_allocs.store(false, std::memory_order_relaxed);
        g_fail_on_alloc.store(0, std::memory_order_relaxed);
        if (caught_bad_alloc) {
            CHECK(op.basic_state() == &bs);
            CHECK(op.memory_bytes() == mem_ref);
            op.apply_preconditioner(f, z);
            CHECK(states_equal(z, z_ref));
        } else {
            CHECK(op.basic_state() == &bs);
            op.apply_preconditioner(f, z);
            completed = true;
        }
    }
    CHECK(completed);
    op.set_precond_max_bytes(0);
}

}  // namespace

void* operator new(std::size_t sz) { return tracked_alloc(sz); }
void* operator new[](std::size_t sz) { return tracked_alloc(sz); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
    using namespace openlbm;

    // Warm up OpenMP 2-thread team before fault injection
    omp_set_num_threads(2);
    int team_seen = 0;
    #pragma omp parallel reduction(+:team_seen)
    {
        team_seen += 1;
    }
    CHECK(team_seen == 2);

    // T=24 with OPENLBM_SCHUR_CUTOFF=20 exercises both the dense Schur block (n<=20) and the
    // block-tridiagonal tail with its seam (n>20, m>20) and all PrecondThreadWorkspace buffers.
    Config cfg = Config::make_default(24, 4);
    Grid grid = Grid::create(
        cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev,
        cfg.sigma.data(), cfg.radius, cfg.omega, cfg.gravity,
        cfg.r_gas, cfg.cp, cfg.p_ref
    );
    SpectralTransform spec(grid);

    BasicState bs_rest;
    bs_rest.allocate(grid);
    bs_rest.is_rest = true;
    bs_rest.T0 = default_temperature_profile(grid.sigma);
    bs_rest.ps0 = grid.p_ref;

    BasicState bs_zonal = make_zonal_jet(grid, spec, 35.0);

    Forcing f(grid);
    for (int k = 0; k < grid.nlev; ++k) {
        const double amp = 1e-5 * std::sin(3.14159265358979323846 * (k + 0.5) / grid.nlev);
        // m=0 modes (Coriolis BTD: y_chain/tmp_x/rhs/n_list)
        for (int n = 1; n <= 4; ++n) {
            f.temp(k)[grid.real_idx(0, n)] = amp / static_cast<double>(n);
        }
        // 1<=m<=6, n<=20 (dense Schur) and n>20 (seam + block-tridiagonal tail)
        for (int m = 1; m <= 6; ++m) {
            const int ridx = grid.real_idx(m, m + 1);
            f.temp(k)[ridx] = amp / static_cast<double>(m);
            f.temp(k)[ridx + 1] = -0.5 * amp / static_cast<double>(m);
            for (int n = 21; n <= grid.T; ++n) {
                const int ridx_hi = grid.real_idx(m, n);
                f.temp(k)[ridx_hi] = 0.25 * amp / static_cast<double>(m);
                f.temp(k)[ridx_hi + 1] = -0.125 * amp / static_cast<double>(m);
            }
        }
        // m>20 modes (block-tridiagonal tail only)
        for (int m = 21; m <= 23; ++m) {
            for (int n = m; n <= grid.T; ++n) {
                const int ridx_p2 = grid.real_idx(m, n);
                f.temp(k)[ridx_p2] = 0.2 * amp / static_cast<double>(n - m + 1);
                f.temp(k)[ridx_p2 + 1] = 0.1 * amp / static_cast<double>(n - m + 1);
            }
        }
    }

    LinearOperator op(grid, spec, cfg);

    const std::size_t K_sz = static_cast<std::size_t>(grid.nlev);
    const std::size_t B_sz = K_sz + 1;
    const std::size_t T_sz = static_cast<std::size_t>(grid.T);
    const std::size_t max_nm = T_sz + 1;
    const std::size_t max_len = T_sz / 2 + 2;
    const std::size_t n_schur = std::min<std::size_t>(T_sz, 20);
    const std::size_t rest_per_thread_bytes =
        (max_len * B_sz + 2 * B_sz) * 16 + max_len * sizeof(int);
    // Lower bound of the zonal scratch: five K-level fields and two work vectors of max_nm
    // complex<float> plus the dense right-hand side and its work vector.
    const std::size_t zonal_per_thread_bytes =
        rest_per_thread_bytes
        + (5 * K_sz + 2) * max_nm * 8
        + (2 * B_sz * n_schur) * 8;

    // Resting: 1 threads vector + 2 * 4 per-thread vectors = 9 allocations
    verify_growth_failure_recovery(grid, op, bs_rest, f, 9, rest_per_thread_bytes);

    // Zonal-jet: 1 threads vector + 2 * 5 per-thread vectors (incl. the zonal scratch) = 11 allocations
    verify_growth_failure_recovery(grid, op, bs_zonal, f, 11, zonal_per_thread_bytes);

    verify_set_basic_state_failure_recovery(grid, op, make_zonal_jet(grid, spec, 20.0), bs_zonal, f);
    verify_set_precond_max_bytes_failure_recovery(grid, op, bs_zonal, 1024, f);

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PrecondWorkspace growth alloc-failure recovery tests passed.\n";
    return 0;
}
"""
    cpp_src = tmp_path / "precond_ws_growth_oom_test.cpp"
    cpp_src.write_text(cpp_code, encoding="utf-8")
    exe_path = tmp_path / "precond_ws_growth_oom_test"

    compile_cmd = [
        cxx,
        "-std=c++20",
        "-O2",
        "-fopenmp",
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
    comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile PrecondWorkspace growth OOM regression test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = run_native_binary(exe_path)
    assert run.returncode == 0, (
        f"PrecondWorkspace growth OOM regression test failed:\n"
        f"stderr:\n{run.stderr}\n"
        f"stdout:\n{run.stdout}"
    )
    assert "PrecondWorkspace growth alloc-failure recovery tests passed." in run.stdout


def test_installed_cmake_external_consumer(tmp_path: Path, session_cmake_build: Any) -> None:
    """Verify an external installed-package CMake consumer can use OPENLBM_RESTRICT without PRIVATE definitions."""
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake is required to test installed-package external consumers")

    build_dir = REPO_ROOT / "build"
    if not (build_dir / "CMakeCache.txt").is_file():
        build_dir = session_cmake_build.ensure_installable_libraries()

    install_dir = tmp_path / "install"
    inst = subprocess.run(
        [cmake, "--install", str(build_dir), "--config", "Release", "--prefix", str(install_dir)],
        check=False,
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
        check=False,
        capture_output=True,
        text=True,
    )
    assert cfg.returncode == 0, (
        f"External consumer CMake configure failed:\n{cfg.stdout}\n{cfg.stderr}"
    )

    bld = subprocess.run(
        [cmake, "--build", str(consumer_build), "--config", "Release", "--parallel"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bld.returncode == 0, f"External consumer CMake build failed:\n{bld.stdout}\n{bld.stderr}"

    exe_path = find_ctest_binary("external_consumer", build_dir=consumer_build)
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
        [str(exe_path)], check=False, env=env, capture_output=True, text=True, timeout=30
    )
    assert run.returncode == 0, (
        f"External consumer binary failed:\nstderr:\n{run.stderr}\nstdout:\n{run.stdout}"
    )
    assert "External consumer portability test passed." in run.stdout

    # Exercise the installed C ABI with a genuinely C-only downstream project.
    # The same combined package must also link its static C++ target when built.
    for language, target, suffix in (
        ("C", "openlbm::openlbm", "c"),
        ("CXX", "openlbm::openlbm_static", "cpp"),
    ):
        if language == "CXX" and not any(install_dir.rglob("*openlbm_static*")):
            continue  # A pre-existing shared-only build legitimately has no static target.
        src = tmp_path / f"consumer_{language}"
        build = tmp_path / f"consumer_{language}_build"
        src.mkdir()
        (src / "CMakeLists.txt").write_text(
            f"""cmake_minimum_required(VERSION 3.18)
project(installed_abi_probe LANGUAGES {language})
if(CMAKE_C_COMPILER_LOADED AND NOT CMAKE_CXX_COMPILER_LOADED)
    set(CMAKE_DISABLE_FIND_PACKAGE_OpenMP TRUE)
endif()
find_package(openlbm CONFIG REQUIRED)
add_executable(installed_abi_probe main.{suffix})
target_link_libraries(installed_abi_probe PRIVATE {target})
""",
            encoding="utf-8",
        )
        (src / f"main.{suffix}").write_text(
            """#include <openlbm/c_api.hpp>

int main(void) {
    OpenLBMConfigV2 cfg = {0};
    if (openlbm_default_config_v2(&cfg, sizeof(cfg), 3, 2) != 0) return 1;
    cfg.num_threads = 1;
    OpenLBMHandle* model = openlbm_create_v2(&cfg);
    if (!model) return 2;
    int size = openlbm_get_state_size(model);
    openlbm_destroy(model);
    return size == 112 ? 0 : 3;
}
""",
            encoding="utf-8",
        )
        for command in (
            [
                cmake,
                "-S",
                str(src),
                "-B",
                str(build),
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DCMAKE_PREFIX_PATH={install_dir}",
            ],
            [cmake, "--build", str(build), "--config", "Release", "--parallel"],
        ):
            proc = subprocess.run(command, check=False, capture_output=True, text=True)
            assert proc.returncode == 0, (
                f"Installed {language} ABI consumer failed: {proc.stdout}\n{proc.stderr}"
            )
        exe = find_ctest_binary("installed_abi_probe", build_dir=build)
        assert exe is not None
        proc = subprocess.run(
            [str(exe)], check=False, env=env, capture_output=True, text=True, timeout=30
        )
        assert proc.returncode == 0, (
            f"Installed {language} ABI consumer failed: {proc.stdout}\n{proc.stderr}"
        )


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="RLIMIT_AS regression requires Linux"
)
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
#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <new>
#include <sys/resource.h>
#include <vector>

#include "openlbm/operator.hpp"
#include "openlbm/solver.hpp"

namespace {
bool track_aligned = false;
std::size_t largest_aligned = 0;
std::size_t aligned_requests = 0;
}

// Track the actual aligned array requests, including any attempted and rejected
// large slab, not just the committed resident memory of a successful solve.
void* operator new[](std::size_t bytes, std::align_val_t alignment) {
    if (track_aligned) {
        largest_aligned = std::max(largest_aligned, bytes);
        ++aligned_requests;
    }
    void* ptr = nullptr;
    if (posix_memalign(&ptr, static_cast<std::size_t>(alignment), std::max(bytes, std::size_t{1})) != 0) {
        throw std::bad_alloc();
    }
    return ptr;
}

void operator delete[](void* ptr, std::align_val_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept { std::free(ptr); }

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

    // Warm the ordinary operator workspace, then inspect only solve-local requests.
    OpenLBMSolveInfo warm{};
    solve_gmres(grid, op, f.data(), x.data(), 1e-10, 30, 30, &warm);
    assert(warm.converged == 1);
    const std::size_t n = static_cast<std::size_t>(grid.state_size);
    const std::size_t stride = (n + 7U) & ~std::size_t{7};
    const std::size_t expected_column = stride * sizeof(double);
    for (int restart : {30, 1000000, INT_MAX}) {
        OpenLBMSolveInfo info{};
        largest_aligned = 0;
        aligned_requests = 0;
        track_aligned = true;
        solve_gmres(grid, op, f.data(), x.data(), 1e-10, restart, restart, &info);
        track_aligned = false;
        assert(info.converged == 1);
        assert(info.iterations == 1);
        assert(info.rel_residual < 1e-12);
        // Only w and the first Arnoldi direction are requested; the converged
        // one-iteration cycle has no use for a second direction.
        assert(largest_aligned == expected_column);
        assert(aligned_requests == 2);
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
    comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile C++ RLIMIT_AS regression test:\n"
        f"stderr:\n{comp.stderr}\nstdout:\n{comp.stdout}"
    )

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    run = subprocess.run([str(exe_path)], check=False, capture_output=True, text=True, env=env)
    assert run.returncode == 0, (
        f"C++ 128 MiB RLIMIT_AS GMRES regression test failed:\n"
        f"stderr:\n{run.stderr}\nstdout:\n{run.stdout}"
    )


def test_cpp_slab_basis_oom_metadata_reserve(tmp_path: Path, session_cmake_build: Any) -> None:
    """Verify SlabBasis::ensure_col releases failed slab attempts before retrying on metadata reserve OOM."""
    prebuilt = find_ctest_binary("cpp_slab_basis_test")
    if prebuilt is not None:
        run = run_native_binary(prebuilt)
        assert run.returncode == 0, (
            f"Prebuilt SlabBasis OOM test binary failed ({prebuilt}):\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert "All SlabBasis OOM tests passed." in run.stdout
        return

    if sys.platform == "win32":
        exe_path = session_cmake_build.build_ctest_target("cpp_slab_basis_test")
        run = run_native_binary(exe_path)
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
            exe_path = session_cmake_build.build_ctest_target("cpp_slab_basis_test")
            run = run_native_binary(exe_path)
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
        "-pthread",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{REPO_ROOT / 'cpp' / 'include'}",
        f"-I{REPO_ROOT / 'cpp' / 'src'}",
        str(cpp_src),
        "-o",
        str(exe_path),
    ]
    comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile SlabBasis OOM test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\nstdout:\n{comp.stdout}"
    )

    run = run_native_binary(exe_path)
    assert run.returncode == 0, (
        f"SlabBasis OOM test binary failed:\nstderr:\n{run.stderr}\nstdout:\n{run.stdout}"
    )
    assert "All SlabBasis OOM tests passed." in run.stdout


def test_cpp_split_complex_dense_kernels(tmp_path: Path, session_cmake_build: Any) -> None:
    """Verify the split-complex GEMV/GEMM/LU kernels of the zonal-mean preconditioner."""
    exe_path = find_ctest_binary("cpp_split_dense_test")
    cxx = os.environ.get("CXX", "g++")
    if exe_path is None and sys.platform != "win32" and shutil.which(cxx) is not None:
        exe_path = tmp_path / "cpp_split_dense_test"
        compile_cmd = [
            cxx,
            "-std=c++20",
            "-O2",
            "-fopenmp",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{REPO_ROOT / 'cpp' / 'include'}",
            f"-I{REPO_ROOT / 'cpp' / 'src'}",
            str(REPO_ROOT / "tests" / "cpp_split_dense_test.cpp"),
            "-o",
            str(exe_path),
        ]
        comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
        assert comp.returncode == 0, (
            f"Failed to compile split-dense test:\n{comp.stderr}\n{comp.stdout}"
        )
    elif exe_path is None:
        if shutil.which("cmake") is None:
            pytest.skip("Neither a C++ compiler nor CMake is available on PATH")
        exe_path = session_cmake_build.build_ctest_target("cpp_split_dense_test")

    run = run_native_binary(exe_path)
    assert run.returncode == 0, f"Split-dense test failed:\n{run.stderr}\n{run.stdout}"
    assert "All split-complex dense tests passed." in run.stdout


def test_cpp_batched_transforms_memory_and_zero_alloc_apply(tmp_path: Path) -> None:
    """Verify *_batch transforms across levels 1,2,3,4,5,7,8,9,20, odd/even T, both FFT radices,
    padded grid_stride, nullptr outputs, 1 & 4 threads, memory_bytes(), and zero-alloc apply()."""
    if sys.platform == "win32":
        pytest.skip(
            "Custom operator new + direct g++ link check runs on POSIX; MSVC headers tested separately"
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

        // Verify memory_bytes() accounts for batched panel buffers, Stockham FFT buffers, and c_pack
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
        const std::size_t n2d = static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);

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
            spec.vordiv_to_uv_batch(vor_in.data(), div_in.data(), u_pad.data(), v_pad.data(), K, pad_stride);
            std::vector<double> c_pad(static_cast<std::size_t>(K) * nm, 0.0);
            std::vector<double> d_pad(static_cast<std::size_t>(K) * nm, 0.0);
            spec.curl_div_batch(u_pad.data(), v_pad.data(), c_pad.data(), d_pad.data(), K, pad_stride);
            assert(rel_l2(c_pad, c_ref) < 1e-13);
            assert(rel_l2(d_pad, d_ref) < 1e-13);
        }
    }

    // 2. Verify ensure_scratch_capacity grows memory_bytes() by at least one full ThreadScratch slot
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

    // 3. Verify zero dynamic allocations during LinearOperator::apply on a non-resting 3D basic state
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
        const std::size_t n2d = static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
        for (int k = 0; k < grid.nlev; ++k) {
            for (int j = 0; j < grid.nlat; ++j) {
                const double c = grid.coslat[static_cast<std::size_t>(j)];
                for (int i = 0; i < grid.nlon; ++i) {
                    const std::size_t idx = static_cast<std::size_t>(k) * n2d + static_cast<std::size_t>(j) * grid.nlon + i;
                    bs.u[idx] = 20.0 * c * (1.0 + 0.1 * std::cos(grid.lon_rad[static_cast<std::size_t>(i)]));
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
    comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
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
            [str(exe_path)], check=False, capture_output=True, text=True, env=env, timeout=60
        )
        assert run.returncode == 0, (
            f"Downstream batched test binary failed with OMP_NUM_THREADS={nthreads}:\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )


def test_c_api_basic_state_compat_rollback_and_ps0_underflow(
    tmp_path: Path, session_cmake_build: Any
) -> None:
    """Verify native C ABI basic-state raw/project, overflow rollback, sub-1 Pa, and ps0 underflow."""
    target_name = "c_api_basic_state_compat_test"
    prebuilt = find_ctest_binary(target_name)
    if prebuilt is not None:
        run = run_native_binary(prebuilt)
        assert run.returncode == 0, (
            f"Prebuilt C API basic-state test binary failed ({prebuilt}):\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert "All C API basic-state compatibility tests passed." in run.stdout
        return

    if sys.platform == "win32":
        exe_path = session_cmake_build.build_ctest_target(target_name)
        run = run_native_binary(exe_path)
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
            exe_path = session_cmake_build.build_ctest_target(target_name)
            run = run_native_binary(exe_path)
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
    comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile {target_name}:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = run_native_binary(exe_path)
    assert run.returncode == 0, (
        f"{target_name} failed:\nstderr:\n{run.stderr}\nstdout:\n{run.stdout}"
    )
    assert "All C API basic-state compatibility tests passed." in run.stdout


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="Global operator new interposition requires Linux ELF",
)
def test_two_phase_rebind_zero_commit_alloc_and_fault_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify two-phase same-cutoff rebind performs zero allocations after mutation and rolls back bit-identically on every bad_alloc."""
    monkeypatch.setenv("OPENLBM_SCHUR_CUTOFF", "20")
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = _resolve_library_path()
    assert lib_path.exists(), f"Shared library not found at {lib_path}; run CMake build first."

    cpp_code = r"""
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <new>
#include <omp.h>
#include <vector>

#include "openlbm/operator.hpp"

namespace {

std::atomic<bool> g_track_allocs{false};
std::atomic<std::size_t> g_alloc_count{0};
std::atomic<std::size_t> g_alloc_bytes{0};
std::atomic<std::size_t> g_fail_on_alloc{0};

void* tracked_alloc(std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        const std::size_t idx = g_alloc_count.fetch_add(1, std::memory_order_relaxed) + 1;
        g_alloc_bytes.fetch_add(sz, std::memory_order_relaxed);
        const std::size_t fail_target = g_fail_on_alloc.load(std::memory_order_relaxed);
        if (fail_target != 0 && idx == fail_target) {
            throw std::bad_alloc();
        }
    }
    void* p = std::malloc(sz == 0 ? 1 : sz);
    if (!p) throw std::bad_alloc();
    return p;
}

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

bool states_bit_equal(const openlbm::State& a, const openlbm::State& b) {
    return a.data == b.data;
}

openlbm::BasicState make_zonal_jet(
    const openlbm::Grid& grid,
    const openlbm::SpectralTransform& spec,
    double u_max
) {
    using namespace openlbm;
    BasicState bs;
    bs.allocate(grid);
    bs.is_rest = false;
    bs.T0 = default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;

    const int K = grid.nlev;
    const int nlat = grid.nlat;
    const int nlon = grid.nlon;
    const std::size_t n2d = static_cast<std::size_t>(nlat) * nlon;
    std::vector<double> spec_vor(static_cast<std::size_t>(grid.nmodes), 0.0);
    std::vector<double> spec_div(static_cast<std::size_t>(grid.nmodes), 0.0);

    for (int k = 0; k < K; ++k) {
        const double sig = grid.sigma[static_cast<std::size_t>(k)];
        const double jet_vert = std::exp(-std::pow((sig - 0.25) / 0.22, 2.0));
        double* uk = bs.u.data() + static_cast<std::size_t>(k) * n2d;
        double* vk = bs.v.data() + static_cast<std::size_t>(k) * n2d;
        double* Tk = bs.T.data() + static_cast<std::size_t>(k) * n2d;
        double* Tanomk = bs.T_anom.data() + static_cast<std::size_t>(k) * n2d;
        double* vork = bs.vor.data() + static_cast<std::size_t>(k) * n2d;
        double* divk = bs.div.data() + static_cast<std::size_t>(k) * n2d;
        double* absv = bs.abs_vor.data() + static_cast<std::size_t>(k) * n2d;

        for (int j = 0; j < nlat; ++j) {
            const double lat = grid.lat_rad[static_cast<std::size_t>(j)];
            const double u_lat = u_max * jet_vert * std::pow(std::sin(2.0 * lat), 2.0);
            const double dT_lat = -12.0 * jet_vert * std::sin(lat) * std::sin(lat);
            for (int i = 0; i < nlon; ++i) {
                const std::size_t idx = static_cast<std::size_t>(j) * nlon + i;
                uk[idx] = u_lat;
                vk[idx] = 0.0;
                Tk[idx] = bs.T0[static_cast<std::size_t>(k)] + dT_lat;
                Tanomk[idx] = dT_lat;
            }
        }
        spec.uv_to_vordiv_2d(uk, vk, spec_vor.data(), spec_div.data());
        spec.s2g_2d(spec_vor.data(), vork);
        spec.s2g_2d(spec_div.data(), divk);
        for (int j = 0; j < nlat; ++j) {
            const double f_cor = 2.0 * grid.omega * grid.mu[static_cast<std::size_t>(j)];
            for (int i = 0; i < nlon; ++i) {
                const std::size_t idx = static_cast<std::size_t>(j) * nlon + i;
                absv[idx] = vork[idx] + f_cor;
            }
        }
    }
    std::fill(bs.ps.begin(), bs.ps.end(), grid.p_ref);
    std::fill(bs.dpi_dx.begin(), bs.dpi_dx.end(), 0.0);
    std::fill(bs.dpi_dy.begin(), bs.dpi_dy.end(), 0.0);
    std::fill(bs.omega_over_p.begin(), bs.omega_over_p.end(), 0.0);
    std::fill(bs.sigdot_half_tb.begin(), bs.sigdot_half_tb.end(), 0.0);
    return bs;
}

}  // namespace

void* operator new(std::size_t sz) { return tracked_alloc(sz); }
void* operator new[](std::size_t sz) { return tracked_alloc(sz); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
    using namespace openlbm;

    omp_set_num_threads(2);
    int team_seen = 0;
    #pragma omp parallel reduction(+:team_seen)
    {
        team_seen += 1;
    }
    CHECK(team_seen == 2);

    Config cfg = Config::make_default(24, 4);
    Grid grid = Grid::create(
        cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev,
        cfg.sigma.data(), cfg.radius, cfg.omega, cfg.gravity,
        cfg.r_gas, cfg.cp, cfg.p_ref
    );
    SpectralTransform spec(grid);

    BasicState bs_old = make_zonal_jet(grid, spec, 20.0);
    BasicState bs_new = make_zonal_jet(grid, spec, 35.0);

    Forcing f(grid);
    for (int k = 0; k < grid.nlev; ++k) {
        const double amp = 1e-5 * std::sin(3.14159265358979323846 * (k + 0.5) / grid.nlev);
        for (int n = 1; n <= 4; ++n) {
            f.temp(k)[grid.real_idx(0, n)] = amp / static_cast<double>(n);
        }
        for (int m = 1; m <= 6; ++m) {
            const int ridx = grid.real_idx(m, m + 1);
            f.temp(k)[ridx] = amp / static_cast<double>(m);
            f.temp(k)[ridx + 1] = -0.5 * amp / static_cast<double>(m);
            for (int n = 21; n <= grid.T; ++n) {
                const int ridx_hi = grid.real_idx(m, n);
                f.temp(k)[ridx_hi] = 0.25 * amp / static_cast<double>(m);
                f.temp(k)[ridx_hi + 1] = -0.125 * amp / static_cast<double>(m);
            }
        }
    }

    // Reference fresh operator bound directly to bs_new
    LinearOperator op_fresh(grid, spec, cfg);
    op_fresh.set_basic_state(bs_new);
    State y_fresh(grid), z_fresh(grid);
    op_fresh.apply(f, y_fresh);
    op_fresh.apply_preconditioner(f, z_fresh);

    // Operator bound to bs_old
    LinearOperator op(grid, spec, cfg);
    op.set_basic_state(bs_old);
    State y_old(grid), z_old(grid), gw_old(grid);
    op.apply(f, y_old);
    op.apply_preconditioner(f, z_old);
    op.apply_linear_gw(f.data.data(), gw_old.data.data());
    const std::size_t mem_old = op.memory_bytes();

    // 1. Exhaustive fault injection on same-cutoff non-resting rebind:
    // Every allocation occurs in Phase 1 (staging); Phase 2 (commit) has zero allocations,
    // so every injected bad_alloc leaves op bit-identical to bs_old.
    State y_cur(grid), z_cur(grid), gw_cur(grid);
    std::size_t injected = 0;
    bool completed = false;
    for (std::size_t fail_at = 1; fail_at <= 500 && !completed; ++fail_at) {
        bool caught = false;
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_alloc_bytes.store(0, std::memory_order_relaxed);
        g_fail_on_alloc.store(fail_at, std::memory_order_relaxed);
        g_track_allocs.store(true, std::memory_order_relaxed);
        try {
            op.set_basic_state(bs_new);
        } catch (const std::bad_alloc&) {
            caught = true;
        }
        g_track_allocs.store(false, std::memory_order_relaxed);
        g_fail_on_alloc.store(0, std::memory_order_relaxed);

        if (caught) {
            ++injected;
            CHECK(op.memory_bytes() == mem_old);
            op.apply(f, y_cur);
            op.apply_preconditioner(f, z_cur);
            op.apply_linear_gw(f.data.data(), gw_cur.data.data());
            CHECK(states_bit_equal(y_cur, y_old));
            CHECK(states_bit_equal(z_cur, z_old));
            CHECK(states_bit_equal(gw_cur, gw_old));
        } else {
            completed = true;
        }
    }
    CHECK(completed);
    CHECK(injected > 0);
    CHECK(op.memory_bytes() == mem_old);

    // Post-rebind output must be bit-identical to a fresh operator bound to bs_new
    op.apply(f, y_cur);
    op.apply_preconditioner(f, z_cur);
    CHECK(!states_bit_equal(y_cur, y_old));
    CHECK(!states_bit_equal(z_cur, z_old));
    CHECK(states_bit_equal(y_cur, y_fresh));
    CHECK(states_bit_equal(z_cur, z_fresh));

    // 2. Verify same-cutoff rebind allocates strictly fewer bytes than a fresh bind
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_alloc_bytes.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    op.set_basic_state(bs_old);
    g_track_allocs.store(false, std::memory_order_relaxed);
    const std::size_t rebind_bytes = g_alloc_bytes.load(std::memory_order_relaxed);

    LinearOperator op_fresh2(grid, spec, cfg);
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_alloc_bytes.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    op_fresh2.set_basic_state(bs_old);
    g_track_allocs.store(false, std::memory_order_relaxed);
    const std::size_t fresh_bytes = g_alloc_bytes.load(std::memory_order_relaxed);
    CHECK(rebind_bytes < fresh_bytes);

    // 3. Exhaustive fault injection on set_precond_max_bytes shrink
    const std::size_t mem_before_shrink = op.memory_bytes();
    op.apply(f, y_old);
    op.apply_preconditioner(f, z_old);
    const std::size_t small_budget = 64 * 1024;  // forces smaller cutoff or BTD fallback
    bool shrink_completed = false;
    std::size_t shrink_injected = 0;
    for (std::size_t fail_at = 1; fail_at <= 500 && !shrink_completed; ++fail_at) {
        bool caught = false;
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_fail_on_alloc.store(fail_at, std::memory_order_relaxed);
        g_track_allocs.store(true, std::memory_order_relaxed);
        try {
            op.set_precond_max_bytes(small_budget);
        } catch (const std::bad_alloc&) {
            caught = true;
        }
        g_track_allocs.store(false, std::memory_order_relaxed);
        g_fail_on_alloc.store(0, std::memory_order_relaxed);

        if (caught) {
            ++shrink_injected;
            CHECK(op.memory_bytes() == mem_before_shrink);
            op.apply(f, y_cur);
            op.apply_preconditioner(f, z_cur);
            CHECK(states_bit_equal(y_cur, y_old));
            CHECK(states_bit_equal(z_cur, z_old));
        } else {
            shrink_completed = true;
        }
    }
    CHECK(shrink_completed);
    CHECK(shrink_injected > 0);
    CHECK(op.memory_bytes() < mem_before_shrink);
    op.apply(f, y_cur);
    CHECK(states_bit_equal(y_cur, y_old));

    // 4. Ordinary T12L5 non-resting state: budget-only cutoff transitions must be bit-identical
    //    (0/2704 differing entries) and match memory_bytes() of a fresh operator at the same
    //    state and budget in every direction (full -> cutoff3, cutoff3 -> full, via BTD fallback).
    {
        Config cfg12 = Config::make_default(12, 5);
        Grid grid12 = Grid::create(
            cfg12.truncation, cfg12.nlat, cfg12.nlon, cfg12.nlev,
            cfg12.sigma.data(), cfg12.radius, cfg12.omega, cfg12.gravity,
            cfg12.r_gas, cfg12.cp, cfg12.p_ref
        );
        SpectralTransform spec12(grid12);
        BasicState bs12 = make_zonal_jet(grid12, spec12, 30.0);

        Forcing f12(grid12);
        for (std::size_t i = 0; i < f12.data.size(); ++i) {
            f12.data[i] = 1e-6 * std::sin(0.037 * static_cast<double>(i + 1));
        }
        CHECK(f12.data.size() == 2704);

        const std::size_t budget_full = 0;
        const std::size_t budget_cutoff3 = 212000;  // T12L5 cutoff=3 (211224 B) < 212000 < cutoff=4 (214392 B)
        const std::size_t budget_btd = 1024;

        // Fresh reference at full cutoff
        LinearOperator op12_fresh_full(grid12, spec12, cfg12);
        op12_fresh_full.set_basic_state(bs12);
        State z12_fresh_full(grid12), y12_fresh_full(grid12);
        op12_fresh_full.apply(f12, y12_fresh_full);
        op12_fresh_full.apply_preconditioner(f12, z12_fresh_full);
        const std::size_t mem12_full = op12_fresh_full.memory_bytes();

        // Fresh reference at cutoff=3
        Config cfg12_c3 = cfg12;
        cfg12_c3.precond_max_bytes = budget_cutoff3;
        LinearOperator op12_fresh_c3(grid12, spec12, cfg12_c3);
        op12_fresh_c3.set_basic_state(bs12);
        State z12_fresh_c3(grid12), y12_fresh_c3(grid12);
        op12_fresh_c3.apply(f12, y12_fresh_c3);
        op12_fresh_c3.apply_preconditioner(f12, z12_fresh_c3);
        const std::size_t mem12_c3 = op12_fresh_c3.memory_bytes();
        CHECK(mem12_c3 < mem12_full);
        CHECK(!states_bit_equal(z12_fresh_c3, z12_fresh_full));

        // Transition: full -> cutoff3 -> full -> BTD -> cutoff3 -> BTD -> full
        LinearOperator op12(grid12, spec12, cfg12);
        op12.set_basic_state(bs12);
        State z12(grid12), y12(grid12);

        // full -> cutoff3
        op12.set_precond_max_bytes(budget_cutoff3);
        CHECK(op12.memory_bytes() == mem12_c3);
        op12.apply(f12, y12);
        op12.apply_preconditioner(f12, z12);
        CHECK(states_bit_equal(y12, y12_fresh_c3));
        CHECK(states_bit_equal(z12, z12_fresh_c3));

        // cutoff3 -> full
        op12.set_precond_max_bytes(budget_full);
        CHECK(op12.memory_bytes() == mem12_full);
        op12.apply(f12, y12);
        op12.apply_preconditioner(f12, z12);
        CHECK(states_bit_equal(y12, y12_fresh_full));
        CHECK(states_bit_equal(z12, z12_fresh_full));

        // full -> BTD -> cutoff3
        op12.set_precond_max_bytes(budget_btd);
        CHECK(op12.memory_bytes() < mem12_c3);
        op12.set_precond_max_bytes(budget_cutoff3);
        CHECK(op12.memory_bytes() == mem12_c3);
        op12.apply_preconditioner(f12, z12);
        CHECK(states_bit_equal(z12, z12_fresh_c3));

        // cutoff3 -> BTD -> full
        op12.set_precond_max_bytes(budget_btd);
        op12.set_precond_max_bytes(budget_full);
        CHECK(op12.memory_bytes() == mem12_full);
        op12.apply_preconditioner(f12, z12);
        CHECK(states_bit_equal(z12, z12_fresh_full));
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "Two-phase rebind fault-injection tests passed.\n";
    return 0;
}
"""
    cpp_src = tmp_path / "two_phase_rebind_oom_test.cpp"
    cpp_src.write_text(cpp_code, encoding="utf-8")
    exe_path = tmp_path / "two_phase_rebind_oom_test"

    compile_cmd = [
        cxx,
        "-std=c++20",
        "-O2",
        "-fopenmp",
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
    comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile two-phase rebind OOM regression test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = run_native_binary(exe_path)
    assert run.returncode == 0, (
        f"Two-phase rebind OOM regression test failed:\n"
        f"stderr:\n{run.stderr}\n"
        f"stdout:\n{run.stdout}"
    )
    assert "Two-phase rebind fault-injection tests passed." in run.stdout


def test_linux_shared_library_symbol_visibility() -> None:
    """Verify libopenlbm.so exports public C/C++ ABI symbols without leaking internal helpers."""
    if sys.platform != "linux":
        pytest.skip("Linux ELF dynamic symbol visibility check is only supported on Linux")

    nm = shutil.which("nm")
    if nm is None:
        pytest.skip("nm is not available on PATH; skipping Linux shared library symbol check")

    lib_path = _resolve_library_path()
    assert lib_path.exists(), (
        f"Shared library not found at {lib_path}; build or install openlbm first."
    )

    proc = subprocess.run(
        [nm, "-D", "--defined-only", "-C", str(lib_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, (
        f"nm failed on {lib_path}:\nstderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    )

    exported_symbols: list[str] = []
    for line in proc.stdout.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3:
            exported_symbols.append(parts[2])

    assert exported_symbols, f"No defined dynamic symbols found in {lib_path}"

    forbidden_patterns = (
        "openlbm::detail::",
        "::ApplyScratch::",
        "::ImexWorkspace::",
        "::PaddedBasicStateCache::",
        "_impl(",
    )
    leaked = [
        sym for sym in exported_symbols if any(pattern in sym for pattern in forbidden_patterns)
    ]
    assert not leaked, f"Unexpected internal symbols exported from {lib_path}:\n" + "\n".join(
        sorted(leaked)
    )

    required_c_symbols = (
        "openlbm_version",
        "openlbm_create",
        "openlbm_destroy",
        "openlbm_solve_steady_spec",
        "openlbm_integrate_spec",
    )
    exported_set = set(exported_symbols)
    missing_c = [sym for sym in required_c_symbols if sym not in exported_set]
    assert not missing_c, f"Missing expected public C ABI symbols in {lib_path}: {missing_c}"

    required_cpp_substrings = (
        "openlbm::Grid::",
        "openlbm::SpectralTransform::",
        "openlbm::LinearOperator::",
        "openlbm::solve_gmres(",
        "openlbm::integrate_time(",
    )
    missing_cpp = [
        substr
        for substr in required_cpp_substrings
        if not any(substr in sym for sym in exported_symbols)
    ]
    assert not missing_cpp, f"Missing expected public C++ API symbols in {lib_path}: {missing_cpp}"


def test_cpp_apply_scratch_in_place_aliasing_and_zero_alloc(tmp_path: Path) -> None:
    """Verify 6-buffer ApplyScratch memory bounds, bit-exact repeatability, and zero steady-state
    heap allocations in LinearOperator::apply() across both vertical schemes and sigma orderings.
    """
    if sys.platform == "win32":
        pytest.skip("ELF global operator new interposition test runs on POSIX targets")

    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = _resolve_library_path()
    assert lib_path.exists(), f"Shared library not found at {lib_path}; run CMake build first."

    cpp_code = r"""
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <new>
#include <vector>

#include "openlbm/operator.hpp"

namespace {

std::atomic<bool> g_track_allocs{false};
std::atomic<std::size_t> g_alloc_count{0};

void* tracked_alloc(std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    if (sz == 0) sz = 1;
    void* p = std::malloc(sz);
    if (!p) throw std::bad_alloc();
    return p;
}

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

openlbm::BasicState make_3d_basic_state(
    const openlbm::Grid& grid,
    const openlbm::SpectralTransform& spec
) {
    openlbm::BasicState bs;
    bs.allocate(grid);
    bs.is_rest = false;
    bs.T0 = openlbm::default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;

    const int K = grid.nlev;
    const int nlat = grid.nlat;
    const int nlon = grid.nlon;
    const std::size_t n2d = static_cast<std::size_t>(nlat) * static_cast<std::size_t>(nlon);
    std::vector<double> spec_vor(static_cast<std::size_t>(grid.nmodes), 0.0);
    std::vector<double> spec_div(static_cast<std::size_t>(grid.nmodes), 0.0);

    for (int k = 0; k < K; ++k) {
        const double sig = grid.sigma[static_cast<std::size_t>(k)];
        const double jet_amp = 20.0 * std::sin(3.14159265358979323846 * sig);
        double* uk = bs.u.data() + static_cast<std::size_t>(k) * n2d;
        double* vk = bs.v.data() + static_cast<std::size_t>(k) * n2d;
        double* Tk = bs.T.data() + static_cast<std::size_t>(k) * n2d;
        double* Tanomk = bs.T_anom.data() + static_cast<std::size_t>(k) * n2d;
        double* vork = bs.vor.data() + static_cast<std::size_t>(k) * n2d;
        double* divk = bs.div.data() + static_cast<std::size_t>(k) * n2d;
        double* absv = bs.abs_vor.data() + static_cast<std::size_t>(k) * n2d;

        for (int j = 0; j < nlat; ++j) {
            const double lat = grid.lat_rad[static_cast<std::size_t>(j)];
            const double c = grid.coslat[static_cast<std::size_t>(j)];
            const double s = std::sin(lat);
            for (int i = 0; i < nlon; ++i) {
                const std::size_t idx = static_cast<std::size_t>(j) * nlon + i;
                const double lon = grid.lon_rad[static_cast<std::size_t>(i)];
                uk[idx] = jet_amp * c * c + 3.0 * std::cos(2.0 * lon) * c;
                vk[idx] = 2.0 * std::sin(2.0 * 3.14159265358979323846 * sig) * s * std::sin(2.0 * lon);
                Tk[idx] = bs.T0[static_cast<std::size_t>(k)] + 5.0 * c * std::cos(lon);
                Tanomk[idx] = Tk[idx] - bs.T0[static_cast<std::size_t>(k)];
            }
        }
        spec.uv_to_vordiv_2d(uk, vk, spec_vor.data(), spec_div.data());
        spec.s2g_2d(spec_vor.data(), vork);
        spec.s2g_2d(spec_div.data(), divk);
        for (int j = 0; j < nlat; ++j) {
            const double fcor = 2.0 * grid.omega * std::sin(grid.lat_rad[static_cast<std::size_t>(j)]);
            for (int i = 0; i < nlon; ++i) {
                const std::size_t idx = static_cast<std::size_t>(j) * nlon + i;
                absv[idx] = vork[idx] + fcor;
            }
        }
    }

    for (int j = 0; j < nlat; ++j) {
        const double c = grid.coslat[static_cast<std::size_t>(j)];
        for (int i = 0; i < nlon; ++i) {
            const std::size_t idx = static_cast<std::size_t>(j) * nlon + i;
            const double lon = grid.lon_rad[static_cast<std::size_t>(i)];
            const double pi_val = 0.01 * c * c * std::cos(lon);
            bs.pi[idx] = pi_val;
            bs.ps[idx] = bs.ps0 * std::exp(pi_val);
        }
    }
    std::vector<double> pi_spec(static_cast<std::size_t>(grid.nmodes), 0.0);
    spec.g2s_2d(bs.pi.data(), pi_spec.data());
    spec.grad_2d(pi_spec.data(), bs.dpi_dx.data(), bs.dpi_dy.data());
    for (int k = 0; k < K; ++k) {
        const double* uk = bs.u.data() + static_cast<std::size_t>(k) * n2d;
        const double* vk = bs.v.data() + static_cast<std::size_t>(k) * n2d;
        double* vgp = bs.v_dot_grad_pi.data() + static_cast<std::size_t>(k) * n2d;
        for (std::size_t idx = 0; idx < n2d; ++idx) {
            vgp[idx] = uk[idx] * bs.dpi_dx[idx] + vk[idx] * bs.dpi_dy[idx];
        }
    }
    return bs;
}

} // namespace

void* operator new(std::size_t sz) { return tracked_alloc(sz); }
void* operator new[](std::size_t sz) { return tracked_alloc(sz); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
    using namespace openlbm;

    const VerticalScheme schemes[2] = {
        VerticalScheme::SimmonsBurridge,
        VerticalScheme::ArakawaSuarez,
    };

    for (VerticalScheme scheme : schemes) {
        for (int reverse_sigma = 0; reverse_sigma < 2; ++reverse_sigma) {
            Config cfg = Config::make_default(21, 10);
            cfg.vertical_scheme = scheme;
            // Disable zonal preconditioner so memory delta isolates PaddedBasicStateCache + ApplyScratch.
            cfg.precond_max_bytes = 1;
            if (reverse_sigma) {
                std::reverse(cfg.sigma.begin(), cfg.sigma.end());
            }

            Grid grid = Grid::create(
                cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev,
                cfg.sigma.data(), cfg.radius, cfg.omega, cfg.gravity,
                cfg.r_gas, cfg.cp, cfg.p_ref, nullptr, cfg.vertical_scheme
            );
            SpectralTransform spec(grid);

            BasicState bs_rest;
            bs_rest.allocate(grid);
            bs_rest.is_rest = true;
            bs_rest.T0 = default_temperature_profile(grid.sigma);
            bs_rest.ps0 = grid.p_ref;

            BasicState bs_3d = make_3d_basic_state(grid, spec);

            LinearOperator op_rest(grid, spec, cfg);
            op_rest.set_basic_state(bs_rest);
            // Resting BTD tables and precond workspace are built lazily on first apply_preconditioner;
            // warm them so op_3d - op_rest cancels the shared BTD preconditioner and isolates
            // PaddedBasicStateCache + ApplyScratch.
            State x0(grid), z0(grid);
            op_rest.apply_preconditioner(x0, z0);
            const std::size_t rest_bytes = op_rest.memory_bytes();

            LinearOperator op_3d(grid, spec, cfg);
            op_3d.set_basic_state(bs_3d);
            const std::size_t nonrest_bytes = op_3d.memory_bytes();

            const std::size_t K = static_cast<std::size_t>(grid.nlev);
            const std::size_t n2d =
                static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
            const std::size_t stride = ((n2d * sizeof(double)) % 4096 == 0) ? (n2d + 8) : n2d;
            const std::size_t delta = nonrest_bytes - rest_bytes;

            const std::size_t tile_threads = static_cast<std::size_t>(
                SpectralTransform::active_team_size(0, cfg.num_threads));
            const std::size_t non_3d_scratch =
                3 * n2d * sizeof(double) +
                2 * K * static_cast<std::size_t>(grid.nmodes) * sizeof(double) +
                tile_threads * (4 * K + 1) * 64 * sizeof(double);

            // 7 PaddedBasicStateCache 3D buffers (6*K + (K+1)) + 6 ApplyScratch 3D buffers (6*K)
            // = (13*K + 1) * stride * 8 plus non-3D scratch (2D, spectral, per-thread tile buffers),
            // strictly below 14*K 3D buffers (would be >= 16*K with 9 scratch buffers).
            const std::size_t min_expected =
                (13 * K + 1) * stride * sizeof(double) + non_3d_scratch;
            const std::size_t max_expected =
                (14 * K + 1) * stride * sizeof(double) + non_3d_scratch + 64 * 1024;
            CHECK(delta >= min_expected);
            CHECK(delta < max_expected);

            State x(grid), y_ref(grid), y_chk(grid);
            for (std::size_t i = 0; i < x.data.size(); ++i) {
                x.data[i] = 1e-5 * std::sin(0.13 * static_cast<double>(i + 1));
            }

            // Warm up SpectralTransform scratch before tracking steady-state allocations.
            op_3d.apply(x, y_ref);
            const std::size_t bytes_after_warmup = op_3d.memory_bytes();

            g_alloc_count.store(0, std::memory_order_relaxed);
            g_track_allocs.store(true, std::memory_order_relaxed);
            for (int iter = 0; iter < 4; ++iter) {
                op_3d.apply(x, y_chk);
                CHECK(std::memcmp(y_ref.data.data(), y_chk.data.data(),
                                  y_ref.data.size() * sizeof(double)) == 0);
            }
            g_track_allocs.store(false, std::memory_order_relaxed);
            CHECK(g_alloc_count.load(std::memory_order_relaxed) == 0);
            CHECK(op_3d.memory_bytes() == bytes_after_warmup);
        }
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "ApplyScratch in-place aliasing and zero-alloc tests passed.\n";
    return 0;
}
"""
    cpp_src = tmp_path / "apply_scratch_aliasing_test.cpp"
    cpp_src.write_text(cpp_code, encoding="utf-8")
    exe_path = tmp_path / "apply_scratch_aliasing_test"

    compile_cmd = [
        cxx,
        "-std=c++20",
        "-O2",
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
    comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile ApplyScratch aliasing test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = run_native_binary(exe_path)
    assert run.returncode == 0, (
        f"ApplyScratch aliasing test binary failed:\nstderr:\n{run.stderr}\nstdout:\n{run.stdout}"
    )
    assert "ApplyScratch in-place aliasing and zero-alloc tests passed." in run.stdout
