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
    assert lib_path.exists(), f"Shared library not found at {lib_path}; run CMake build first."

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

std::vector<double> solve_dense_pivoted(int dim, std::vector<double> A, std::vector<double> b) {
    const std::size_t d = static_cast<std::size_t>(dim);
    for (int k = 0; k < dim; ++k) {
        int piv = k;
        double max_val = std::abs(A[static_cast<std::size_t>(k) * d + static_cast<std::size_t>(k)]);
        for (int i = k + 1; i < dim; ++i) {
            const double v = std::abs(A[static_cast<std::size_t>(i) * d + static_cast<std::size_t>(k)]);
            if (v > max_val) {
                max_val = v;
                piv = i;
            }
        }
        assert(max_val > 1e-14);
        if (piv != k) {
            for (int j = k; j < dim; ++j) {
                std::swap(
                    A[static_cast<std::size_t>(k) * d + static_cast<std::size_t>(j)],
                    A[static_cast<std::size_t>(piv) * d + static_cast<std::size_t>(j)]
                );
            }
            std::swap(b[static_cast<std::size_t>(k)], b[static_cast<std::size_t>(piv)]);
        }
        const double diag = A[static_cast<std::size_t>(k) * d + static_cast<std::size_t>(k)];
        for (int i = k + 1; i < dim; ++i) {
            const double mult = A[static_cast<std::size_t>(i) * d + static_cast<std::size_t>(k)] / diag;
            for (int j = k + 1; j < dim; ++j) {
                A[static_cast<std::size_t>(i) * d + static_cast<std::size_t>(j)] -=
                    mult * A[static_cast<std::size_t>(k) * d + static_cast<std::size_t>(j)];
            }
            b[static_cast<std::size_t>(i)] -= mult * b[static_cast<std::size_t>(k)];
        }
    }
    std::vector<double> x(d, 0.0);
    for (int i = dim - 1; i >= 0; --i) {
        double sum = b[static_cast<std::size_t>(i)];
        for (int j = i + 1; j < dim; ++j) {
            sum -= A[static_cast<std::size_t>(i) * d + static_cast<std::size_t>(j)] * x[static_cast<std::size_t>(j)];
        }
        x[static_cast<std::size_t>(i)] =
            sum / A[static_cast<std::size_t>(i) * d + static_cast<std::size_t>(i)];
    }
    return x;
}

void verify_negative_alpha_poles() {
    using namespace openlbm;

    const int T = 7;
    const int nlev = 5;
    Config cfg = Config::make_default(T, nlev);
    // Use distinct positive damping rates so the full coupled (D, T, pi) block and
    // vorticity remain nonsingular at the tested eliminated-pivot poles.
    cfg.pi_damping = 1.0 / (1.5 * 86400.0);
    for (int k = 0; k < nlev; ++k) {
        cfg.rayleigh_vor[k] = 1.0 / ((4.0 + 0.7 * k) * 86400.0);
        cfg.rayleigh_div[k] = 1.0 / ((5.0 + 0.9 * k) * 86400.0);
        cfg.newtonian_T[k] = 1.0 / ((2.5 + 0.6 * k) * 86400.0);
    }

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
    const int dim = 2 * grid.nlev + 1;
    const std::size_t dim_sz = static_cast<std::size_t>(dim);

    // Separately assemble the dense (2K+1) x (2K+1) gravity-wave block M_n for each n = 1..T
    // by probing apply_linear_gw on unit basis vectors at mode (m=0, n).
    std::vector<std::vector<double>> M_dense(static_cast<std::size_t>(T + 1));
    std::vector<double> e_vec(N, 0.0);
    std::vector<double> col_vec(N, 0.0);
    for (int n = 1; n <= T; ++n) {
        M_dense[static_cast<std::size_t>(n)].assign(dim_sz * dim_sz, 0.0);
        const std::size_t idx = static_cast<std::size_t>(grid.real_idx(0, n));
        for (int j = 0; j < dim; ++j) {
            std::fill(e_vec.begin(), e_vec.end(), 0.0);
            if (j < grid.nlev) {
                e_vec[(K + static_cast<std::size_t>(j)) * nmodes + idx] = 1.0;
            } else if (j < 2 * grid.nlev) {
                e_vec[(2 * K + static_cast<std::size_t>(j - grid.nlev)) * nmodes + idx] = 1.0;
            } else {
                e_vec[3 * K * nmodes + idx] = 1.0;
            }
            op.apply_linear_gw(e_vec.data(), col_vec.data());
            for (int i = 0; i < grid.nlev; ++i) {
                M_dense[static_cast<std::size_t>(n)][static_cast<std::size_t>(i) * dim_sz + static_cast<std::size_t>(j)] =
                    col_vec[(K + static_cast<std::size_t>(i)) * nmodes + idx];
                M_dense[static_cast<std::size_t>(n)][(K + static_cast<std::size_t>(i)) * dim_sz + static_cast<std::size_t>(j)] =
                    col_vec[(2 * K + static_cast<std::size_t>(i)) * nmodes + idx];
            }
            M_dense[static_cast<std::size_t>(n)][(2 * K) * dim_sz + static_cast<std::size_t>(j)] =
                col_vec[3 * K * nmodes + idx];
        }
    }

    std::vector<double> rhs(N, 0.0);
    for (std::size_t k = 0; k < K; ++k) {
        for (std::size_t idx = 0; idx < nmodes; ++idx) {
            const double phase = 0.021 * static_cast<double>(idx + 1) + 0.37 * static_cast<double>(k + 1);
            rhs[k * nmodes + idx] = 1e-5 * std::sin(phase);
            rhs[(K + k) * nmodes + idx] = 1e-5 * std::cos(1.1 * phase);
            rhs[(2 * K + k) * nmodes + idx] = 0.4 * std::sin(0.8 * phase + 0.1);
        }
    }
    for (std::size_t idx = 0; idx < nmodes; ++idx) {
        rhs[3 * K * nmodes + idx] = 1e-3 * std::cos(0.029 * static_cast<double>(idx + 1));
    }

    const double alpha_T_pole = -1.0 / (cfg.newtonian_T[1] + op.hdiff_rate()[2]);
    const double alpha_pi_pole = -1.0 / cfg.pi_damping;
    const double pole_alphas[] = {
        alpha_T_pole,
        alpha_T_pole * (1.0 + 1e-12),
        alpha_T_pole * (1.0 - 1e-8),
        alpha_T_pole * (1.0 + 1e-2),
        alpha_pi_pole,
        alpha_pi_pole * (1.0 + 1e-12),
        alpha_pi_pole * (1.0 - 1e-8),
    };

    std::vector<double> sol(N, 0.0);
    std::vector<double> L0_sol(N, 0.0);

    for (double alpha : pole_alphas) {
        op.solve_imex_step(alpha, rhs.data(), sol.data());
        op.apply_linear_gw(sol.data(), L0_sol.data());

        // Compare every n >= 1 coupled (D, T, pi) block against the separately assembled dense reference
        double max_rel_diff = 0.0;
        double max_rel_res = 0.0;
        for (int n = 1; n <= T; ++n) {
            std::vector<double> A_n(dim_sz * dim_sz, 0.0);
            for (std::size_t i = 0; i < dim_sz; ++i) {
                for (std::size_t j = 0; j < dim_sz; ++j) {
                    A_n[i * dim_sz + j] =
                        (i == j ? 1.0 : 0.0) - alpha * M_dense[static_cast<std::size_t>(n)][i * dim_sz + j];
                }
            }

            for (int m = 0; m <= n; ++m) {
                const int ncomp = (m == 0) ? 1 : 2;
                const int ridx0 = grid.real_idx(m, n);
                for (int c = 0; c < ncomp; ++c) {
                    const std::size_t idx = static_cast<std::size_t>(ridx0 + c);
                    std::vector<double> r_blk(dim_sz, 0.0);
                    std::vector<double> s_blk(dim_sz, 0.0);
                    std::vector<double> res_blk(dim_sz, 0.0);
                    for (std::size_t k = 0; k < K; ++k) {
                        r_blk[k] = rhs[(K + k) * nmodes + idx];
                        r_blk[K + k] = rhs[(2 * K + k) * nmodes + idx];
                        s_blk[k] = sol[(K + k) * nmodes + idx];
                        s_blk[K + k] = sol[(2 * K + k) * nmodes + idx];
                        res_blk[k] = (sol[(K + k) * nmodes + idx] - alpha * L0_sol[(K + k) * nmodes + idx]) - r_blk[k];
                        res_blk[K + k] = (sol[(2 * K + k) * nmodes + idx] - alpha * L0_sol[(2 * K + k) * nmodes + idx]) - r_blk[K + k];
                    }
                    r_blk[2 * K] = rhs[3 * K * nmodes + idx];
                    s_blk[2 * K] = sol[3 * K * nmodes + idx];
                    res_blk[2 * K] = (sol[3 * K * nmodes + idx] - alpha * L0_sol[3 * K * nmodes + idx]) - r_blk[2 * K];

                    const std::vector<double> x_ref = solve_dense_pivoted(dim, A_n, r_blk);
                    double diff2 = 0.0;
                    double ref2 = 0.0;
                    double res2 = 0.0;
                    double rhs2 = 0.0;
                    for (std::size_t i = 0; i < dim_sz; ++i) {
                        assert(std::isfinite(s_blk[i]));
                        const double d = s_blk[i] - x_ref[i];
                        diff2 += d * d;
                        ref2 += x_ref[i] * x_ref[i];
                        res2 += res_blk[i] * res_blk[i];
                        rhs2 += r_blk[i] * r_blk[i];
                    }
                    if (ref2 > 0.0) {
                        max_rel_diff = std::max(max_rel_diff, std::sqrt(diff2 / ref2));
                    }
                    if (rhs2 > 0.0) {
                        max_rel_res = std::max(max_rel_res, std::sqrt(res2 / rhs2));
                    }
                }
            }
        }

        if (max_rel_diff > 1e-11 || max_rel_res > 1e-11) {
            std::cerr << "IMEX pole fallback mismatch for alpha=" << alpha
                      << " max_rel_diff=" << max_rel_diff
                      << " max_rel_res=" << max_rel_res << "\n";
            std::abort();
        }
    }

    // Verify in-place aliasing safety on exact-pole fallback paths
    for (double alpha : {alpha_T_pole, alpha_pi_pole}) {
        std::vector<double> sol_oop(N, 0.0);
        std::vector<double> sol_ip = rhs;
        op.solve_imex_step(alpha, rhs.data(), sol_oop.data());
        op.solve_imex_step(alpha, sol_ip.data(), sol_ip.data());
        for (std::size_t i = 0; i < N; ++i) {
            assert(std::abs(sol_oop[i] - sol_ip[i]) <= 1e-15 * std::max(1.0, std::abs(sol_oop[i])));
        }
    }

    // Also exercise multi-tile batching (2*n + 1 = 71 > 64) on the pivoted fallback path
    {
        const int T_mt = 35;
        Config cfg_mt = Config::make_default(T_mt, nlev);
        cfg_mt.pi_damping = 1.0 / (1.5 * 86400.0);
        for (int k = 0; k < nlev; ++k) {
            cfg_mt.rayleigh_vor[k] = 1.0 / ((4.0 + 0.7 * k) * 86400.0);
            cfg_mt.rayleigh_div[k] = 1.0 / ((5.0 + 0.9 * k) * 86400.0);
            cfg_mt.newtonian_T[k] = 1.0 / ((2.5 + 0.6 * k) * 86400.0);
        }
        Grid grid_mt = Grid::create(
            cfg_mt.truncation, cfg_mt.nlat, cfg_mt.nlon, cfg_mt.nlev,
            cfg_mt.sigma.data(), cfg_mt.radius, cfg_mt.omega,
            cfg_mt.gravity, cfg_mt.r_gas, cfg_mt.cp, cfg_mt.p_ref
        );
        SpectralTransform spec_mt(grid_mt);
        BasicState bs_mt;
        bs_mt.allocate(grid_mt);
        bs_mt.is_rest = true;
        bs_mt.T0 = default_temperature_profile(grid_mt.sigma);
        bs_mt.ps0 = grid_mt.p_ref;
        LinearOperator op_mt(grid_mt, spec_mt, cfg_mt);
        op_mt.set_basic_state(bs_mt);

        const std::size_t N_mt = static_cast<std::size_t>(grid_mt.state_size);
        const std::size_t nm_mt = static_cast<std::size_t>(grid_mt.nmodes);
        std::vector<double> rhs_mt(N_mt, 0.0);
        for (std::size_t k = 0; k < K; ++k) {
            for (std::size_t idx = 0; idx < nm_mt; ++idx) {
                const double phase = 0.013 * static_cast<double>(idx + 1) + 0.29 * static_cast<double>(k + 1);
                rhs_mt[k * nm_mt + idx] = 1e-5 * std::sin(phase);
                rhs_mt[(K + k) * nm_mt + idx] = 1e-5 * std::cos(phase);
                rhs_mt[(2 * K + k) * nm_mt + idx] = 0.3 * std::sin(0.9 * phase);
            }
        }
        for (std::size_t idx = 0; idx < nm_mt; ++idx) {
            rhs_mt[3 * K * nm_mt + idx] = 1e-3 * std::cos(0.019 * static_cast<double>(idx + 1));
        }

        const double alpha_mt_pole = -1.0 / (cfg_mt.newtonian_T[1] + op_mt.hdiff_rate()[T_mt]);
        std::vector<double> sol_mt(N_mt, 0.0);
        std::vector<double> L0_mt(N_mt, 0.0);
        op_mt.solve_imex_step(alpha_mt_pole, rhs_mt.data(), sol_mt.data());
        op_mt.apply_linear_gw(sol_mt.data(), L0_mt.data());

        double res2 = 0.0;
        double rhs2 = 0.0;
        for (int m = 0; m <= T_mt; ++m) {
            const int ncomp = (m == 0) ? 1 : 2;
            const int ridx0 = grid_mt.real_idx(m, T_mt);
            for (int c = 0; c < ncomp; ++c) {
                const std::size_t idx = static_cast<std::size_t>(ridx0 + c);
                for (std::size_t k = 0; k < K; ++k) {
                    const std::size_t d_off = (K + k) * nm_mt + idx;
                    const std::size_t t_off = (2 * K + k) * nm_mt + idx;
                    const double rd = (sol_mt[d_off] - alpha_mt_pole * L0_mt[d_off]) - rhs_mt[d_off];
                    const double rt = (sol_mt[t_off] - alpha_mt_pole * L0_mt[t_off]) - rhs_mt[t_off];
                    res2 += rd * rd + rt * rt;
                    rhs2 += rhs_mt[d_off] * rhs_mt[d_off] + rhs_mt[t_off] * rhs_mt[t_off];
                }
                const std::size_t p_off = 3 * K * nm_mt + idx;
                const double rp = (sol_mt[p_off] - alpha_mt_pole * L0_mt[p_off]) - rhs_mt[p_off];
                res2 += rp * rp;
                rhs2 += rhs_mt[p_off] * rhs_mt[p_off];
            }
        }
        assert(std::sqrt(res2 / rhs2) < 1e-11);
    }
}

}  // namespace

int main() {
    verify_truncation(7, 5);
    // T=42 has 2*42 + 1 = 85 real modes at n=42, exercising multi-tile batching (> 64)
    verify_truncation(42, 20);
    verify_negative_alpha_poles();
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
