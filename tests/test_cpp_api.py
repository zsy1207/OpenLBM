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

    // 1. Resting basic state: zero heap allocations across repeated apply_preconditioner calls
    op.set_basic_state(bs_rest);
    const std::size_t rest_bytes = op.memory_bytes();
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

    // Verify zonal factors (Lvor_lu_, LT_lu_, CTv_im_) use float32 (20 bytes/entry) rather than double (40 bytes/entry).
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
        for (int m = 1; m <= grid_mem.T; ++m) {
            const std::size_t Nm = static_cast<std::size_t>(grid_mem.T - m + 1);
            mat_tot_m += Km * Nm * Nm;
            piv_tot_m += Km * Nm;
            smat_tot_m += (Bm * Nm) * (Bm * Nm);
            spiv_tot_m += Bm * Nm;
        }
        const std::size_t n2d_m = static_cast<std::size_t>(grid_mem.nlat) * grid_mem.nlon;
        const std::size_t stride_m =
            ((n2d_m * sizeof(double)) % 4096 == 0) ? (n2d_m + 8) : n2d_m;
        std::size_t stagger_doubles = 0;
        for (std::size_t idx = 0; idx < 19; ++idx) {
            stagger_doubles += ((idx * 3u) % 64u) * 8u;
        }
        const std::size_t apply_ws_base =
            ((19 * Km + 1) * stride_m + stagger_doubles + 3 * n2d_m
             + 2 * Km * static_cast<std::size_t>(grid_mem.nmodes)) * sizeof(double);
        const std::size_t per_thread_extra =
            (3 * Km * 64 + (Km + 1) * 64) * sizeof(double)
            + (2 * Km * (Tm + 1) + (Tm + 1)) * 16
            + 2 * Bm * (Tm + 1) * 8;
        const std::size_t max_threads_est = 16;
        const std::size_t exact_float32_delta =
            20 * mat_tot_m + 2 * piv_tot_m * sizeof(int)
            + 8 * smat_tot_m + spiv_tot_m * sizeof(int)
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
    OpenLBMSolveInfo info_3d{};
    solve_gmres(grid, op, f.data.data(), x_3d.data.data(), 1e-10, 80, 30, &info_3d);
    CHECK(info_3d.converged == 1);
    CHECK(info_3d.rel_residual < 1e-9);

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
    comp = subprocess.run(compile_cmd, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile zonal preconditioner regression test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = _run_cpp_binary(exe_path)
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
    double max_true_rel
) {
    using namespace openlbm;
    Config cfg = Config::make_default(T, K);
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
        cfg.r_gas, cfg.cp, cfg.p_ref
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
    solve_gmres(grid, op, f.data.data(), x.data.data(), 1e-10, 120, 40, &info);
    CHECK(info.converged == 1);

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
    verify_true_residual(21, 5, 30.0, 1e-9,  0.0,  3, 1e-9);
    verify_true_residual(21, 5, 60.0, -1.0, -1.0, 11, 1e-9);
    verify_true_residual(21, 5, 60.0, -1.0, -1.0, 15, 1e-9);
    verify_true_residual(21, 5, 60.0, 1e-9,  0.0, 15, 1e-9);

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
    comp = subprocess.run(compile_cmd, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile concurrent preconditioner regression test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    for omp_threads in ("1", "2"):
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = omp_threads
        run = subprocess.run([str(exe_path)], env=env, capture_output=True, text=True, timeout=60)
        assert run.returncode == 0, (
            f"Concurrent preconditioner test failed with OMP_NUM_THREADS={omp_threads}:\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert "Concurrent host-thread preconditioner and true residual tests passed." in run.stdout


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Global operator new interposition requires Linux ELF")
def test_precond_workspace_growth_alloc_failure_recovery(tmp_path: Path) -> None:
    """Verify warm-1-thread -> grow -> injected bad_alloc -> successful same-size retry in apply_preconditioner."""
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
    std::size_t min_expected_allocs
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

        // 3. Verify intact warm 1-thread workspace on one mid-growth failure point
        if (fail_at == 2) {
            omp_set_num_threads(1);
            g_alloc_count.store(0, std::memory_order_relaxed);
            g_track_allocs.store(true, std::memory_order_relaxed);
            op.apply_preconditioner(f, z_warm);
            g_track_allocs.store(false, std::memory_order_relaxed);
            CHECK(g_alloc_count.load(std::memory_order_relaxed) == 0);
            CHECK(states_equal(z_warm, z_ref));
            omp_set_num_threads(2);
        }

        // 4. Same-size (2-thread) retry must succeed and match reference exactly
        std::fill(z_retry.data.begin(), z_retry.data.end(), 0.0);
        op.apply_preconditioner(f, z_retry);
        CHECK(states_equal(z_retry, z_ref));

        // 5. Subsequent 2-thread call must perform zero heap allocations
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_track_allocs.store(true, std::memory_order_relaxed);
        op.apply_preconditioner(f, z_retry);
        g_track_allocs.store(false, std::memory_order_relaxed);
        CHECK(g_alloc_count.load(std::memory_order_relaxed) == 0);
        CHECK(states_equal(z_retry, z_ref));
    }

    CHECK(injected_failures >= min_expected_allocs);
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

    Config cfg = Config::make_default(15, 4);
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
        for (int m = 1; m <= 6; ++m) {
            const int ridx = grid.real_idx(m, m + 1);
            f.temp(k)[ridx] = amp / static_cast<double>(m);
            f.temp(k)[ridx + 1] = -0.5 * amp / static_cast<double>(m);
        }
    }

    LinearOperator op(grid, spec, cfg);

    // Resting: 1 threads vector + 2 * 4 per-thread vectors = 9 allocations
    verify_growth_failure_recovery(grid, op, bs_rest, f, 8);

    // Zonal-jet: 1 threads vector + 2 * 9 per-thread vectors = 19 allocations
    verify_growth_failure_recovery(grid, op, bs_zonal, f, 18);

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
    comp = subprocess.run(compile_cmd, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile PrecondWorkspace growth OOM regression test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = _run_cpp_binary(exe_path)
    assert run.returncode == 0, (
        f"PrecondWorkspace growth OOM regression test failed:\n"
        f"stderr:\n{run.stderr}\n"
        f"stdout:\n{run.stdout}"
    )
    assert "PrecondWorkspace growth alloc-failure recovery tests passed." in run.stdout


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
