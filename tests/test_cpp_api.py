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


def test_cpp_batched_transforms_memory_and_zero_alloc_apply(tmp_path: Path) -> None:
    """Verify C++ batched Legendre transforms vs 2D routines, memory_bytes(), and zero-alloc apply()."""
    if sys.platform == "win32":
        pytest.skip("POSIX C++ shared-library linking test is not applicable to MSVC DLLs on Windows")
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = _resolve_library_path()
    assert lib_path.exists(), f"Shared library not found at {lib_path}; run `make` first."

    cpp_src = tmp_path / "downstream_batched_test.cpp"
    exe_path = tmp_path / "downstream_batched_test"

    cpp_src.write_text(
        r"""
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <vector>

#include "openlbm/operator.hpp"

namespace {

std::atomic<bool> g_count_allocs{false};
std::atomic<std::size_t> g_alloc_count{0};

double rel_l2(const std::vector<double>& a, const std::vector<double>& b) {
    assert(a.size() == b.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return std::sqrt(num) / (std::sqrt(den) + 1e-30);
}

}  // namespace

void* operator new(std::size_t sz) {
    if (g_count_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    return p;
}

void* operator new[](std::size_t sz) {
    return ::operator new(sz);
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete[](void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

void operator delete[](void* p, std::size_t) noexcept {
    std::free(p);
}

int main() {
    using namespace openlbm;

    const int level_counts[] = {1, 5, 20};
    for (int K : level_counts) {
        Config cfg = Config::make_default(21, K);
        Grid grid = Grid::create(
            cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev,
            cfg.sigma.data(), cfg.radius, cfg.omega,
            cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref
        );
        SpectralTransform spec(grid);

        // Verify memory_bytes() accounts for preallocated panel scratch buffers
        const std::size_t level_stride = static_cast<std::size_t>(grid.T + 1) * static_cast<std::size_t>(grid.nlat / 2) + 8;
        const std::size_t min_panel_bytes = 8 * static_cast<std::size_t>(SpectralTransform::kVectorBatch) * level_stride * sizeof(double);
        assert(spec.memory_bytes() > min_panel_bytes);

        const std::size_t nm = static_cast<std::size_t>(grid.nmodes);
        const std::size_t n2d = static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);

        std::vector<double> spec_in(static_cast<std::size_t>(K) * nm);
        std::vector<double> vor_in(static_cast<std::size_t>(K) * nm);
        std::vector<double> div_in(static_cast<std::size_t>(K) * nm);
        for (std::size_t i = 0; i < spec_in.size(); ++i) {
            spec_in[i] = std::sin(0.13 * static_cast<double>(i + 1));
            vor_in[i] = 1e-5 * std::cos(0.17 * static_cast<double>(i + 1));
            div_in[i] = 1e-6 * std::sin(0.23 * static_cast<double>(i + 1));
        }
        for (int k = 0; k < K; ++k) {
            vor_in[static_cast<std::size_t>(k) * nm] = 0.0;
            div_in[static_cast<std::size_t>(k) * nm] = 0.0;
        }

        // s2g_batch vs s2g_2d
        std::vector<double> g_batch(static_cast<std::size_t>(K) * n2d, 0.0);
        std::vector<double> g_ref(static_cast<std::size_t>(K) * n2d, 0.0);
        spec.s2g_batch(spec_in.data(), g_batch.data(), K);
        for (int k = 0; k < K; ++k) {
            spec.s2g_2d(spec_in.data() + static_cast<std::size_t>(k) * nm,
                        g_ref.data() + static_cast<std::size_t>(k) * n2d);
        }
        assert(rel_l2(g_batch, g_ref) < 1e-13);

        // g2s_batch vs g2s_2d
        std::vector<double> s_batch(static_cast<std::size_t>(K) * nm, 0.0);
        std::vector<double> s_ref(static_cast<std::size_t>(K) * nm, 0.0);
        spec.g2s_batch(g_ref.data(), s_batch.data(), K);
        for (int k = 0; k < K; ++k) {
            spec.g2s_2d(g_ref.data() + static_cast<std::size_t>(k) * n2d,
                        s_ref.data() + static_cast<std::size_t>(k) * nm);
        }
        assert(rel_l2(s_batch, s_ref) < 1e-13);

        // vordiv_to_uv_batch vs vordiv_to_uv_2d
        std::vector<double> u_batch(static_cast<std::size_t>(K) * n2d, 0.0);
        std::vector<double> v_batch(static_cast<std::size_t>(K) * n2d, 0.0);
        std::vector<double> u_ref(static_cast<std::size_t>(K) * n2d, 0.0);
        std::vector<double> v_ref(static_cast<std::size_t>(K) * n2d, 0.0);
        spec.vordiv_to_uv_batch(vor_in.data(), div_in.data(), u_batch.data(), v_batch.data(), K);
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

        // curl_div_batch vs curl_div_2d (both, div-only, curl-only, both-nullptr)
        std::vector<double> c_batch(static_cast<std::size_t>(K) * nm, 0.0);
        std::vector<double> d_batch(static_cast<std::size_t>(K) * nm, 0.0);
        std::vector<double> c_ref(static_cast<std::size_t>(K) * nm, 0.0);
        std::vector<double> d_ref(static_cast<std::size_t>(K) * nm, 0.0);
        spec.curl_div_batch(u_ref.data(), v_ref.data(), c_batch.data(), d_batch.data(), K);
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

        std::vector<double> d_only(static_cast<std::size_t>(K) * nm, 0.0);
        spec.curl_div_batch(u_ref.data(), v_ref.data(), nullptr, d_only.data(), K);
        assert(rel_l2(d_only, d_ref) < 1e-13);

        std::vector<double> c_only(static_cast<std::size_t>(K) * nm, 0.0);
        spec.curl_div_batch(u_ref.data(), v_ref.data(), c_only.data(), nullptr, K);
        assert(rel_l2(c_only, c_ref) < 1e-13);

        spec.curl_div_batch(u_ref.data(), v_ref.data(), nullptr, nullptr, K);
    }

    // Verify zero dynamic allocations during LinearOperator::apply on a non-resting 3D basic state
    {
        Config cfg = Config::make_default(15, 5);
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
    comp = subprocess.run(compile_cmd, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile downstream batched test:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = subprocess.run([str(exe_path)], capture_output=True, text=True)
    assert run.returncode == 0, (
        f"Downstream batched test binary failed:\n"
        f"stderr:\n{run.stderr}\n"
        f"stdout:\n{run.stdout}"
    )

