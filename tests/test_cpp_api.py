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

