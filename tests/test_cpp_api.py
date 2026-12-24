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


def test_cpp_compatibility_wrappers(tmp_path: Path) -> None:
    """Verify downstream C++ translation units can use State, LinearOperator, Grid, and SpectralTransform wrappers."""
    if sys.platform == "win32":
        pytest.skip("POSIX C++ shared-library linking test is not applicable to MSVC DLLs on Windows")
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = _resolve_library_path()
    assert lib_path.exists(), f"Shared library not found at {lib_path}; run `make` first."

    cpp_src = tmp_path / "downstream_cpp_compat.cpp"
    exe_path = tmp_path / "downstream_cpp_compat"

    cpp_src.write_text(
        r"""
#include <cassert>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

#include "openlbm/operator.hpp"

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

    BasicState bs;
    bs.allocate(grid);
    bs.is_rest = true;
    bs.T0 = default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;

    LinearOperator op(grid, spec, cfg);
    op.set_basic_state(bs);

    // State and Forcing wrappers + Grid offset helpers
    State empty_state;
    assert(empty_state.size() == 0);

    State x(grid);
    State y(grid);
    Forcing f(grid);
    assert(x.size() == static_cast<std::size_t>(grid.state_size));
    assert(x.memory_bytes() >= x.size() * sizeof(double));

    assert(grid.vor_offset(0) == 0);
    assert(grid.div_offset(0) == grid.nlev * grid.nmodes);
    assert(grid.temp_offset(0) == 2 * grid.nlev * grid.nmodes);
    assert(grid.pi_offset() == 3 * grid.nlev * grid.nmodes);

    assert(x.vor(0) == x.data.data() + grid.vor_offset(0));
    assert(x.div(0) == x.data.data() + grid.div_offset(0));
    assert(x.temp(0) == x.data.data() + grid.temp_offset(0));
    assert(x.pi() == x.data.data() + grid.pi_offset());

    const State& cx = x;
    assert(cx.vor(0) == cx.data.data() + grid.vor_offset(0));
    assert(cx.div(0) == cx.data.data() + grid.div_offset(0));
    assert(cx.temp(0) == cx.data.data() + grid.temp_offset(0));
    assert(cx.pi() == cx.data.data() + grid.pi_offset());

    // Populate non-trivial perturbation and forcing
    for (int k = 0; k < grid.nlev; ++k) {
        x.vor(k)[1] = 1e-6 * (k + 1);
        x.div(k)[1] = -5e-7 * (k + 1);
        x.temp(k)[0] = 0.25 * (k + 1);
        f.temp(k)[1] = 1e-5 * (k + 1);
    }
    x.pi()[1] = 1e-4;
    f.pi()[1] = 2e-5;

    // LinearOperator::apply(const State&, State&) matches raw-pointer apply()
    op.apply(x, y);
    std::vector<double> y_raw(static_cast<std::size_t>(grid.state_size), 0.0);
    op.apply(x.data.data(), y_raw.data());
    for (std::size_t i = 0; i < y.size(); ++i) {
        assert(std::abs(y.data[i] - y_raw[i]) <= 1e-15);
    }

    // LinearOperator::apply_with_forcing(const State&, const State&, State&)
    State y_forced(grid);
    op.apply_with_forcing(x, f, y_forced);
    for (std::size_t i = 0; i < y_forced.size(); ++i) {
        assert(std::abs(y_forced.data[i] - (y.data[i] + f.data[i])) <= 1e-15);
    }

    // LinearOperator::apply_preconditioner(const State&, State&) matches raw-pointer overload
    State z(grid);
    op.apply_preconditioner(f, z);
    std::vector<double> z_raw(static_cast<std::size_t>(grid.state_size), 0.0);
    op.apply_preconditioner(f.data.data(), z_raw.data());
    for (std::size_t i = 0; i < z.size(); ++i) {
        assert(std::abs(z.data[i] - z_raw[i]) <= 1e-15);
    }

    // LinearOperator::hdiff_rate()
    const auto& hdiff = op.hdiff_rate();
    assert(hdiff.size() == static_cast<std::size_t>(grid.T + 1));
    assert(hdiff[0] == 0.0);
    assert(hdiff[static_cast<std::size_t>(grid.T)] > 0.0);

    // State::zero()
    y.zero();
    for (double val : y.data) {
        assert(val == 0.0);
    }

    // SpectralTransform::uv_to_vordiv_2d matches curl_div_2d
    const std::size_t ngrid2d = static_cast<std::size_t>(grid.nlat) * grid.nlon;
    std::vector<double> u_grid(ngrid2d, 0.0);
    std::vector<double> v_grid(ngrid2d, 0.0);
    for (int j = 0; j < grid.nlat; ++j) {
        for (int i = 0; i < grid.nlon; ++i) {
            const std::size_t idx = static_cast<std::size_t>(j) * grid.nlon + i;
            u_grid[idx] = std::cos(grid.lat_rad[j]) * std::cos(grid.lon_rad[i]);
            v_grid[idx] = std::cos(grid.lat_rad[j]) * std::sin(2.0 * grid.lon_rad[i]);
        }
    }
    std::vector<double> vor1(static_cast<std::size_t>(grid.nmodes), 0.0);
    std::vector<double> div1(static_cast<std::size_t>(grid.nmodes), 0.0);
    std::vector<double> vor2(static_cast<std::size_t>(grid.nmodes), 0.0);
    std::vector<double> div2(static_cast<std::size_t>(grid.nmodes), 0.0);
    spec.uv_to_vordiv_2d(u_grid.data(), v_grid.data(), vor1.data(), div1.data());
    spec.curl_div_2d(u_grid.data(), v_grid.data(), vor2.data(), div2.data());
    for (std::size_t i = 0; i < vor1.size(); ++i) {
        assert(std::abs(vor1[i] - vor2[i]) <= 1e-15);
        assert(std::abs(div1[i] - div2[i]) <= 1e-15);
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
        f"Failed to compile downstream C++ compatibility test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = subprocess.run([str(exe_path)], capture_output=True, text=True)
    assert run.returncode == 0, (
        f"Downstream C++ compatibility test binary failed:\n"
        f"stderr:\n{run.stderr}\n"
        f"stdout:\n{run.stdout}"
    )


def test_cpp_padded_level_stride_and_memory_bytes(tmp_path: Path) -> None:
    """Verify padded vs unpadded internal stride, rebinding, and LinearOperator::memory_bytes()."""
    if sys.platform == "win32":
        pytest.skip("POSIX C++ shared-library linking test is not applicable to MSVC DLLs on Windows")
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = _resolve_library_path()
    assert lib_path.exists(), f"Shared library not found at {lib_path}; run `make` first."

    cpp_src = tmp_path / "padded_stride_test.cpp"
    exe_path = tmp_path / "padded_stride_test"

    cpp_src.write_text(
        r"""
#include <cassert>
#include <cmath>
#include <cstddef>
#include <vector>

#include "openlbm/operator.hpp"

using namespace openlbm;

namespace {

BasicState make_nonrest_basic_state(const Grid& grid, double u_amp) {
    BasicState bs;
    bs.allocate(grid);
    bs.is_rest = false;
    bs.T0 = default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;

    const std::size_t n2d = static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
    const std::size_t K = static_cast<std::size_t>(grid.nlev);
    // Verify public BasicState 3D layout stays unpadded C-contiguous
    assert(bs.u.size() == K * n2d);
    assert(bs.v.size() == K * n2d);
    assert(bs.abs_vor.size() == K * n2d);
    assert(bs.div.size() == K * n2d);
    assert(bs.T.size() == K * n2d);
    assert(bs.T_anom.size() == K * n2d);
    assert(bs.omega_over_p.size() == K * n2d);
    assert(bs.sigdot_half_tb.size() == (K + 1) * n2d);

    for (int k = 0; k < grid.nlev; ++k) {
        const double vert = 0.4 + 0.6 * std::sin(3.14159265358979323846 * grid.sigma[k]);
        for (int j = 0; j < grid.nlat; ++j) {
            const double lat = grid.lat_rad[j];
            const double cosphi = std::cos(lat);
            const double sinphi = std::sin(lat);
            for (int i = 0; i < grid.nlon; ++i) {
                const double lon = grid.lon_rad[i];
                const std::size_t idx = static_cast<std::size_t>(k) * n2d
                    + static_cast<std::size_t>(j) * static_cast<std::size_t>(grid.nlon) + i;
                bs.u[idx] = u_amp * vert * cosphi * (1.0 + 0.15 * std::cos(2.0 * lon));
                bs.v[idx] = 0.1 * u_amp * vert * cosphi * std::sin(2.0 * lon);
                bs.abs_vor[idx] = 2.0 * grid.omega * sinphi + 1e-6 * std::sin(lat) * std::cos(lon);
                bs.div[idx] = 1e-7 * cosphi * std::sin(lon);
                bs.T_anom[idx] = 5.0 * vert * cosphi * std::cos(lon);
                bs.T[idx] = bs.T0[k] + bs.T_anom[idx];
                bs.omega_over_p[idx] = 1e-7 * vert * cosphi * std::sin(2.0 * lon);
            }
        }
    }
    for (int p = 1; p < grid.nlev; ++p) {
        for (std::size_t idx = 0; idx < n2d; ++idx) {
            bs.sigdot_half_tb[static_cast<std::size_t>(p) * n2d + idx] = 1e-7 * (p + 1);
        }
    }
    return bs;
}

double vec_norm(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

double vec_diff_norm(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        s += d * d;
    }
    return std::sqrt(s);
}

std::size_t run_case(int truncation, int nlat, int nlon, int nlev, bool expect_padded) {
    Config cfg = Config::make_default(truncation, nlev);
    cfg.nlat = nlat;
    cfg.nlon = nlon;
    cfg.num_threads = 1;

    Grid grid = Grid::create(
        cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(),
        cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref
    );
    const std::size_t n2d = static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
    assert((n2d % 512 == 0) == expect_padded);

    SpectralTransform spec(grid);
    LinearOperator op(grid, spec, cfg);

    BasicState bs_rest;
    bs_rest.allocate(grid);
    bs_rest.is_rest = true;
    bs_rest.T0 = default_temperature_profile(grid.sigma);
    bs_rest.ps0 = grid.p_ref;

    op.set_basic_state(bs_rest);
    const std::size_t mem_rest = op.memory_bytes();

    State x(grid), y(grid), xy(grid);
    for (int k = 0; k < grid.nlev; ++k) {
        x.vor(k)[1] = 1e-6 * (k + 1);
        x.div(k)[2] = -4e-7 * (k + 1);
        x.temp(k)[1] = 0.2 * (k + 1);
        y.vor(k)[2] = -7e-7 * (k + 1);
        y.div(k)[1] = 3e-7 * (k + 1);
        y.temp(k)[2] = -0.15 * (k + 1);
    }
    x.pi()[1] = 1e-4;
    y.pi()[2] = -8e-5;
    const double a = 1.75;
    const double b = -1.25;
    for (std::size_t i = 0; i < xy.size(); ++i) {
        xy.data[i] = a * x.data[i] + b * y.data[i];
    }

    BasicState bs_3d_1 = make_nonrest_basic_state(grid, 20.0);
    BasicState bs_3d_2 = make_nonrest_basic_state(grid, 35.0);

    op.set_basic_state(bs_3d_1);
    const std::size_t mem_3d = op.memory_bytes();
    assert(mem_3d > mem_rest);

    State Lx1(grid), Ly1(grid), Lab1(grid);
    op.apply(x, Lx1);
    op.apply(y, Ly1);
    op.apply(xy, Lab1);
    std::vector<double> expected(Lab1.size(), 0.0);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        expected[i] = a * Lx1.data[i] + b * Ly1.data[i];
    }
    assert(vec_diff_norm(Lab1.data, expected) / vec_norm(expected) < 1e-12);

    // Rebind to second 3D basic state -> output must change
    op.set_basic_state(bs_3d_2);
    State Lx2(grid);
    op.apply(x, Lx2);
    assert(vec_diff_norm(Lx2.data, Lx1.data) > 0.0);

    // Rebind to resting basic state -> workspace & padded_bs released
    op.set_basic_state(bs_rest);
    assert(op.memory_bytes() == mem_rest);

    // Rebind back to first 3D basic state -> exact same output and memory footprint
    op.set_basic_state(bs_3d_1);
    assert(op.memory_bytes() == mem_3d);
    State Lx1_again(grid);
    op.apply(x, Lx1_again);
    assert(vec_diff_norm(Lx1_again.data, Lx1.data) / vec_norm(Lx1.data) < 1e-14);

    return mem_3d - mem_rest;
}

}  // namespace

int main() {
    // 1. Default T42L20 (64x128, ngrid2d=8192 -> padded stride 8200)
    const std::size_t delta_t42 = run_case(42, 0, 0, 20, true);
    const std::size_t min_t42_buffers = (11 * 20 + (7 * 20 + 21)) * 8200 * sizeof(double);
    assert(delta_t42 >= min_t42_buffers);

    // 2. Compare T21L10 padded (32x64, ngrid2d=2048 -> padded) vs unpadded (34x64, ngrid2d=2176 -> unpadded).
    // Both share identical spectral truncation (T=21, K=10) so preconditioner sizes are identical;
    // the padded grid allocates 8 extra 3D basic-state buffers, so its delta exceeds the larger unpadded grid.
    const std::size_t delta_t21_padded = run_case(21, 32, 64, 10, true);
    const std::size_t delta_t21_unpadded = run_case(21, 34, 64, 10, false);
    assert(delta_t21_padded > delta_t21_unpadded);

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
        f"Failed to compile padded stride C++ test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = subprocess.run([str(exe_path)], capture_output=True, text=True)
    assert run.returncode == 0, (
        f"Padded stride C++ test binary failed:\n"
        f"stderr:\n{run.stderr}\n"
        f"stdout:\n{run.stdout}"
    )

