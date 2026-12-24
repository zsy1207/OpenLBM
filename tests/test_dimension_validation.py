"""Tests for checked 64-bit arithmetic and grid dimension validation."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from openlbm import DryLBM
from openlbm.core import OpenLBMConfig, get_lib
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
        ({"truncation": 1023, "nlev": 1365}, "state_size"),
        ({"truncation": 4096, "nlev": 4096}, "state_size"),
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
    with pytest.raises(ValueError, match=match):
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
    """``openlbm info -T 357913942 -L 1`` must exit cleanly with a validation error."""
    cli = shutil.which("openlbm")
    assert cli is not None, "openlbm CLI script not found on PATH"
    proc = subprocess.run(
        [cli, "info", "-T", "357913942", "-L", "1"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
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

    with pytest.raises(ValueError, match="nlon"):
        DryLBM.from_netcdf(nc_path, truncation=40)


def test_cpp_grid_validation_unit_suite(tmp_path: Path) -> None:
    """Compile and execute the standalone C++ unit test suite for Grid/C ABI validation."""
    if sys.platform == "win32":
        pytest.skip(
            "POSIX g++ shared-library linking test is not applicable to MSVC DLLs on Windows"
        )
    cxx = shutil.which("g++")
    if cxx is None:
        pytest.skip("g++ not available")

    test_src = REPO_ROOT / "tests" / "cpp_grid_validation_test.cpp"
    lib_dir = REPO_ROOT / "build"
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
    comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, f"C++ test compile failed:\n{comp.stderr}"

    run = subprocess.run([str(out_bin)], capture_output=True, text=True, timeout=10, check=False)
    assert run.returncode == 0, f"C++ test failed:\n{run.stdout}\n{run.stderr}"
    assert "All C++ grid dimension validation tests passed." in run.stdout
