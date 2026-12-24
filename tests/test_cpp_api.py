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

