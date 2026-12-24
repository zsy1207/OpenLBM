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


def test_c_api_legacy_header_openlbm_create_allows_aliased_grid_and_v2_enforces_quadratic(
    tmp_path: Path,
) -> None:
    """Compiled old-header regression: v0.1 OpenLBMConfig/openlbm_create keeps accepting
    valid linear grids (e.g. T3L2 4x8), while OpenLBMConfigV2/openlbm_create_v2 enforces
    quadratic grids by default with explicit allow_aliased_grid opt-in.
    """
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = _resolve_library_path()
    assert lib_path.exists(), f"Shared library not found at {lib_path}; run `make` first."

    # 1. Standalone v0.1 header (exact main OpenLBMConfig layout, no allow_aliased_grid field)
    legacy_inc = tmp_path / "legacy_include"
    legacy_inc.mkdir()
    (legacy_inc / "legacy_openlbm_c_api.h").write_text(
        r"""
#ifndef LEGACY_OPENLBM_C_API_H
#define LEGACY_OPENLBM_C_API_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OpenLBMHandle OpenLBMHandle;

typedef struct OpenLBMConfig {
    int truncation;
    int nlat;
    int nlon;
    int nlev;
    const double* sigma;

    double radius;
    double omega;
    double gravity;
    double r_gas;
    double cp;
    double p_ref;

    int hdiff_order;
    double hdiff_efold_sec;
    const double* rayleigh_vor;
    const double* rayleigh_div;
    const double* newtonian_T;
    double pi_damping;

    int num_threads;
} OpenLBMConfig;

void openlbm_default_config(OpenLBMConfig* cfg, int truncation, int nlev);
OpenLBMHandle* openlbm_create(const OpenLBMConfig* cfg);
void openlbm_destroy(OpenLBMHandle* handle);
int openlbm_get_truncation(const OpenLBMHandle* handle);
int openlbm_get_nlat(const OpenLBMHandle* handle);
int openlbm_get_nlon(const OpenLBMHandle* handle);
int openlbm_get_nlev(const OpenLBMHandle* handle);

#ifdef __cplusplus
}
#endif

#endif
""",
        encoding="utf-8",
    )

    legacy_src = tmp_path / "legacy_consumer.cpp"
    legacy_exe = tmp_path / "legacy_consumer"
    legacy_src.write_text(
        r"""
#include <cassert>
#include <cstring>

#include "legacy_openlbm_c_api.h"

static_assert(
    sizeof(void*) != 8 || sizeof(int) != 4 || sizeof(double) != 8 || sizeof(OpenLBMConfig) == 128,
    "Legacy v0.1 OpenLBMConfig must be 128 bytes on LP64"
);

int main() {
    // Fill raw stack buffer with non-zero bytes (including tail padding) to verify
    // openlbm_create never inspects unallocated tail padding.
    OpenLBMConfig cfg;
    std::memset(&cfg, 0xAA, sizeof(cfg));
    openlbm_default_config(&cfg, 3, 2);
    cfg.nlat = 4;
    cfg.nlon = 8;
    cfg.num_threads = 1;

    OpenLBMHandle* h = openlbm_create(&cfg);
    assert(h != nullptr);
    assert(openlbm_get_truncation(h) == 3);
    assert(openlbm_get_nlat(h) == 4);
    assert(openlbm_get_nlon(h) == 8);
    assert(openlbm_get_nlev(h) == 2);
    openlbm_destroy(h);

    // Also verify T14L5 16x32 linear grid succeeds via v0.1 openlbm_create
    OpenLBMConfig cfg14;
    openlbm_default_config(&cfg14, 14, 5);
    cfg14.nlat = 16;
    cfg14.nlon = 32;
    cfg14.num_threads = 1;
    OpenLBMHandle* h14 = openlbm_create(&cfg14);
    assert(h14 != nullptr);
    assert(openlbm_get_truncation(h14) == 14);
    assert(openlbm_get_nlat(h14) == 16);
    assert(openlbm_get_nlon(h14) == 32);
    assert(openlbm_get_nlev(h14) == 5);
    openlbm_destroy(h14);

    return 0;
}
""",
        encoding="utf-8",
    )

    legacy_compile = [
        cxx,
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{legacy_inc}",
        str(legacy_src),
        f"-L{lib_path.parent}",
        "-lopenlbm",
        f"-Wl,-rpath,{lib_path.parent}",
        "-o",
        str(legacy_exe),
    ]
    comp = subprocess.run(legacy_compile, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile legacy-header consumer:\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )
    run = subprocess.run([str(legacy_exe)], capture_output=True, text=True)
    assert run.returncode == 0, (
        f"Legacy-header consumer binary failed:\n"
        f"stderr:\n{run.stderr}\n"
        f"stdout:\n{run.stdout}"
    )

    # 2. Modern consumer compiled against cpp/include/openlbm/c_api.hpp using OpenLBMConfigV2
    v2_src = tmp_path / "v2_consumer.cpp"
    v2_exe = tmp_path / "v2_consumer"
    v2_src.write_text(
        r"""
#include <cassert>
#include <cstring>
#include <string>

#include "openlbm/c_api.hpp"

int main() {
    // Validate struct_size and nullptr checks on openlbm_default_config_v2
    assert(openlbm_default_config_v2(nullptr, sizeof(OpenLBMConfigV2), 3, 2) == -1);
    OpenLBMConfigV2 cfg2;
    assert(openlbm_default_config_v2(&cfg2, sizeof(OpenLBMConfigV2) - 1, 3, 2) == -1);
    assert(openlbm_default_config_v2(&cfg2, sizeof(OpenLBMConfigV2), 3, 2) == 0);
    assert(cfg2.struct_size == sizeof(OpenLBMConfigV2));
    assert(cfg2.abi_version == OPENLBM_CONFIG_V2_ABI_VERSION);
    assert(cfg2.allow_aliased_grid == 0);

    // T3L2 4x8 is rejected by default under OpenLBMConfigV2
    cfg2.nlat = 4;
    cfg2.nlon = 8;
    cfg2.num_threads = 1;
    OpenLBMHandle* h_reject = openlbm_create_v2(&cfg2);
    assert(h_reject == nullptr);
    std::string err = openlbm_last_error(nullptr);
    assert(err.find("nlat >= 6") != std::string::npos);
    assert(err.find("nlon >= 16") != std::string::npos);

    // Explicit opt-in via allow_aliased_grid = 1 succeeds
    cfg2.allow_aliased_grid = 1;
    OpenLBMHandle* h_ok = openlbm_create_v2(&cfg2);
    assert(h_ok != nullptr);
    assert(openlbm_get_truncation(h_ok) == 3);
    assert(openlbm_get_nlat(h_ok) == 4);
    assert(openlbm_get_nlon(h_ok) == 8);
    assert(openlbm_get_nlev(h_ok) == 2);
    openlbm_destroy(h_ok);

    // Wrong struct_size or abi_version is rejected by openlbm_create_v2
    OpenLBMConfigV2 bad_size = cfg2;
    bad_size.struct_size = sizeof(OpenLBMConfigV2) - 4;
    assert(openlbm_create_v2(&bad_size) == nullptr);
    assert(std::string(openlbm_last_error(nullptr)).find("struct_size") != std::string::npos);

    OpenLBMConfigV2 bad_ver = cfg2;
    bad_ver.abi_version = OPENLBM_CONFIG_V2_ABI_VERSION + 1;
    assert(openlbm_create_v2(&bad_ver) == nullptr);
    assert(std::string(openlbm_last_error(nullptr)).find("abi_version") != std::string::npos);

    return 0;
}
""",
        encoding="utf-8",
    )

    v2_compile = [
        cxx,
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{REPO_ROOT / 'cpp' / 'include'}",
        str(v2_src),
        f"-L{lib_path.parent}",
        "-lopenlbm",
        f"-Wl,-rpath,{lib_path.parent}",
        "-o",
        str(v2_exe),
    ]
    comp2 = subprocess.run(v2_compile, capture_output=True, text=True)
    assert comp2.returncode == 0, (
        f"Failed to compile v2 config consumer:\n"
        f"stderr:\n{comp2.stderr}\n"
        f"stdout:\n{comp2.stdout}"
    )
    run2 = subprocess.run([str(v2_exe)], capture_output=True, text=True)
    assert run2.returncode == 0, (
        f"v2 config consumer binary failed:\n"
        f"stderr:\n{run2.stderr}\n"
        f"stdout:\n{run2.stdout}"
    )


