"""Tests for checked 64-bit arithmetic and grid dimension validation."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from openlbm import DryLBM
from openlbm.core import OpenLBMConfig, find_library, get_lib
from openlbm.model import MAX_NLAT, MAX_NLEV, MAX_NLON, MAX_TRUNCATION

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_k_squared_wraparound_rejected_without_segfault() -> None:
    """K=65536 previously wrapped K*K to 0 in 32-bit int and caused SIGSEGV."""
    sigma = np.linspace(0.999, 0.001, 65536, dtype=np.float64)
    with pytest.raises(ValueError, match="nlev"):
        DryLBM(truncation=1, nlev=65536, sigma=sigma)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"truncation": 0, "nlev": 1}, "truncation"),
        ({"truncation": -1, "nlev": 1}, "truncation"),
        ({"truncation": MAX_TRUNCATION + 1, "nlev": 1}, "truncation"),
        ({"truncation": 357913942, "nlev": 1}, "truncation"),
        ({"truncation": 2**31, "nlev": 1}, "truncation"),
        ({"truncation": 2**64, "nlev": 1}, "truncation"),
        ({"truncation": True, "nlev": 1}, "truncation"),
        ({"truncation": 1, "nlev": 0}, "nlev"),
        ({"truncation": 1, "nlev": -3}, "nlev"),
        ({"truncation": 1, "nlev": MAX_NLEV + 1}, "nlev"),
        ({"truncation": 1, "nlev": 2**31}, "nlev"),
        ({"truncation": 1023, "nlev": 1365}, "truncation"),
        ({"truncation": 4096, "nlev": 4096}, "truncation"),
        ({"truncation": 21, "nlev": 20, "nlat": -2}, "nlat"),
        ({"truncation": 21, "nlev": 20, "nlat": MAX_NLAT + 2}, "nlat"),
        ({"truncation": 21, "nlev": 20, "nlat": 2**31}, "nlat"),
        ({"truncation": 21, "nlev": 20, "nlat": 31}, "nlat"),
        ({"truncation": 21, "nlev": 20, "nlon": -4}, "nlon"),
        ({"truncation": 21, "nlev": 20, "nlon": MAX_NLON * 2}, "nlon"),
        ({"truncation": 21, "nlev": 20, "nlon": 2**31}, "nlon"),
        ({"truncation": 21, "nlev": 20, "nlon": 60}, "nlon"),
    ],
)
def test_drylbm_rejects_invalid_and_overflow_dimensions(kwargs: dict, match: str) -> None:
    with pytest.raises((ValueError, RuntimeError), match=match):
        DryLBM(**kwargs)


def test_c_abi_rejects_crafted_dimensions_directly() -> None:
    """Bypass Python validation and verify C++ openlbm_create rejects overflow inputs cleanly."""
    lib = get_lib().lib
    sigma = np.linspace(0.999, 0.001, 65536, dtype=np.float64)

    bad_configs = [
        (1, 0, 0, 65536, sigma.ctypes.data_as(ctypes.POINTER(ctypes.c_double))),
        (357913942, 0, 0, 1, None),
        (1023, 0, 0, 1365, None),
        ((1 << 31) - 1, 0, 8, 1, None),
        (21, MAX_NLAT + 2, 64, 20, None),
        (21, 32, MAX_NLON * 2, 20, None),
    ]
    for trunc, nlat, nlon, nlev, sigma_ptr in bad_configs:
        cfg = OpenLBMConfig()
        lib.openlbm_default_config(ctypes.byref(cfg), trunc, nlev)
        cfg.nlat = nlat
        cfg.nlon = nlon
        if sigma_ptr is not None:
            cfg.sigma = sigma_ptr
        handle = lib.openlbm_create(ctypes.byref(cfg))
        assert not handle, (
            f"Expected openlbm_create to reject T={trunc}, L={nlev}, nlat={nlat}, nlon={nlon}"
        )


def test_cli_info_overflow_exits_fast_without_hanging() -> None:
    """`openlbm info -T 357913942 -L 1` must exit cleanly with a validation error without hanging."""
    from conftest import resolve_openlbm_cli

    cli = resolve_openlbm_cli()
    proc = subprocess.run(
        [*cli, "info", "-T", "357913942", "-L", "1"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0
    assert "ValueError" in proc.stderr or "truncation" in proc.stderr


def test_from_netcdf_rejects_crafted_overflow_dimensions(tmp_path: Path) -> None:
    """DryLBM.from_netcdf must reject out-of-range dimensions before C++ allocation."""
    from openlbm.io import write_netcdf

    nc_path = tmp_path / "crafted.nc"
    nlev, nlat, nlon = 5, 32, 64
    sigma = np.linspace(0.95, 0.05, nlev, dtype=np.float64)
    lat = np.linspace(-85.0, 85.0, nlat, dtype=np.float64)
    lon = np.linspace(0.0, 360.0 * (1.0 - 1.0 / nlon), nlon, dtype=np.float64)
    u = np.zeros((nlev, nlat, nlon), dtype=np.float64)
    write_netcdf(nc_path, {"u": u}, sigma=sigma, lat=lat, lon=lon)

    with pytest.raises(ValueError, match="truncation"):
        DryLBM.from_netcdf(nc_path, truncation=2**31)

    with pytest.raises((ValueError, RuntimeError), match="nlon"):
        DryLBM.from_netcdf(nc_path, truncation=40)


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
        [str(exe_path)], check=False, env=env, capture_output=True, text=True, timeout=30
    )


def test_cpp_grid_validation_unit_suite(tmp_path: Path) -> None:
    """Execute the standalone C++ unit test suite for Grid/C ABI validation."""
    prebuilt = _find_ctest_binary("cpp_grid_validation_test")
    if prebuilt is not None:
        run = _run_cpp_binary(prebuilt)
        assert run.returncode == 0, (
            f"Prebuilt C++ test failed ({prebuilt}):\n{run.stdout}\n{run.stderr}"
        )
        assert "All C++ grid dimension validation tests passed." in run.stdout
        return

    if sys.platform == "win32":
        cmake = shutil.which("cmake")
        assert cmake is not None, "cmake is required to build cpp_grid_validation_test on Windows"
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
            check=False,
            capture_output=True,
            text=True,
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
                "cpp_grid_validation_test",
                "--parallel",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert bld.returncode == 0, f"CMake build failed:\n{bld.stdout}\n{bld.stderr}"
        out_bin = _find_ctest_binary("cpp_grid_validation_test", build_dir=build_dir)
        assert out_bin is not None, f"Built cpp_grid_validation_test not found under {build_dir}"
        run = _run_cpp_binary(out_bin)
        assert run.returncode == 0, f"C++ test failed:\n{run.stdout}\n{run.stderr}"
        assert "All C++ grid dimension validation tests passed." in run.stdout
        return

    cxx = shutil.which("g++")
    if cxx is None:
        pytest.skip("g++ not available")

    test_src = REPO_ROOT / "tests" / "cpp_grid_validation_test.cpp"
    lib_dir = find_library().resolve().parent
    out_bin = tmp_path / "cpp_grid_validation_test"

    compile_cmd = [
        cxx,
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{REPO_ROOT / 'cpp' / 'include'}",
        str(test_src),
        f"-L{lib_dir}",
        f"-Wl,-rpath,{lib_dir}",
        "-lopenlbm",
        "-o",
        str(out_bin),
    ]
    comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
    assert comp.returncode == 0, f"C++ test compile failed:\n{comp.stderr}"

    run = _run_cpp_binary(out_bin)
    assert run.returncode == 0, f"C++ test failed:\n{run.stdout}\n{run.stderr}"
    assert "All C++ grid dimension validation tests passed." in run.stdout
