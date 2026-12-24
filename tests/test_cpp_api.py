"""Tests for source- and ABI-visible C++ header interfaces."""

from __future__ import annotations

import os
import shutil
import subprocess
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


def test_c_api_basic_state_grid_retains_raw_behavior_and_ex_projects(tmp_path: Path) -> None:
    """Verify legacy C openlbm_set_basic_state_grid preserves raw arrays while _ex(..., 1) projects."""
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = _resolve_library_path()
    assert lib_path.exists(), f"Shared library not found at {lib_path}; run `make` first."

    cpp_src = tmp_path / "c_api_basic_state_compat.cpp"
    exe_path = tmp_path / "c_api_basic_state_compat"

    cpp_src.write_text(
        r"""
#include <cassert>
#include <cmath>
#include <cstddef>
#include <vector>

#include "openlbm/c_api.hpp"

int main() {
    OpenLBMConfig cfg;
    openlbm_default_config(&cfg, 3, 2);
    OpenLBMHandle* h = openlbm_create(&cfg);
    assert(h != nullptr);

    const int nlev = openlbm_get_nlev(h);
    const int nlat = openlbm_get_nlat(h);
    const int nlon = openlbm_get_nlon(h);
    const std::size_t n3d = static_cast<std::size_t>(nlev) * nlat * nlon;

    std::vector<double> lon_deg(static_cast<std::size_t>(nlon));
    assert(openlbm_get_grid(h, nullptr, lon_deg.data(), nullptr, nullptr) == 0);

    // T = 280 + 5 * cos(5 * lon): wavenumber m=5 is strictly above T=3
    std::vector<double> T_raw(n3d);
    constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
    for (int k = 0; k < nlev; ++k) {
        for (int j = 0; j < nlat; ++j) {
            for (int i = 0; i < nlon; ++i) {
                const std::size_t idx = (static_cast<std::size_t>(k) * nlat + j) * nlon + i;
                T_raw[idx] = 280.0 + 5.0 * std::cos(5.0 * lon_deg[i] * kDegToRad);
            }
        }
    }

    std::vector<double> T_out(n3d);

    // 1. Legacy openlbm_set_basic_state_grid retains raw grid-space behavior
    assert(openlbm_set_basic_state_grid(h, nullptr, nullptr, T_raw.data(), nullptr) == 0);
    assert(openlbm_get_basic_state_grid(h, nullptr, nullptr, T_out.data(), nullptr) == 0);
    for (std::size_t idx = 0; idx < n3d; ++idx) {
        assert(std::abs(T_out[idx] - T_raw[idx]) < 1e-12);
    }

    // 2. openlbm_set_basic_state_grid_ex(..., 1) projects m=5 out -> uniform 280 K
    assert(openlbm_set_basic_state_grid_ex(h, nullptr, nullptr, T_raw.data(), nullptr, 1) == 0);
    assert(openlbm_get_basic_state_grid(h, nullptr, nullptr, T_out.data(), nullptr) == 0);
    for (std::size_t idx = 0; idx < n3d; ++idx) {
        assert(std::abs(T_out[idx] - 280.0) < 1e-10);
    }

    // 3. openlbm_set_basic_state_grid_ex(..., 0) preserves raw grid-space arrays
    assert(openlbm_set_basic_state_grid_ex(h, nullptr, nullptr, T_raw.data(), nullptr, 0) == 0);
    assert(openlbm_get_basic_state_grid(h, nullptr, nullptr, T_out.data(), nullptr) == 0);
    for (std::size_t idx = 0; idx < n3d; ++idx) {
        assert(std::abs(T_out[idx] - T_raw[idx]) < 1e-12);
    }

    openlbm_destroy(h);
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
        f"Failed to compile C API basic-state compatibility test:\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = subprocess.run([str(exe_path)], capture_output=True, text=True)
    assert run.returncode == 0, (
        f"C API basic-state compatibility test binary failed:\n"
        f"stderr:\n{run.stderr}\n"
        f"stdout:\n{run.stdout}"
    )

