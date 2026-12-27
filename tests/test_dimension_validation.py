"""Tests for checked 64-bit arithmetic and grid dimension validation."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import pytest
from _native_helpers import run_cpp_ctest_target
from openlbm import DryLBM, GridSizingMode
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
        ({"truncation": 1023, "nlev": 1365}, "truncation"),
        ({"truncation": 4096, "nlev": 4096}, "truncation"),
        ({"truncation": 21, "nlev": 20, "nlat": -2}, "nlat"),
        ({"truncation": 21, "nlev": 20, "nlat": MAX_NLAT + 2}, "nlat"),
        ({"truncation": 21, "nlev": 20, "nlat": 2**31}, "nlat"),
        ({"truncation": 21, "nlev": 20, "nlat": 31}, "nlat"),
        ({"truncation": 21, "nlev": 20, "nlon": -4}, "nlon"),
        ({"truncation": 21, "nlev": 20, "nlon": MAX_NLON * 2}, "nlon"),
        ({"truncation": 21, "nlev": 20, "nlon": 2**31}, "nlon"),
        ({"truncation": 21, "nlev": 20, "nlon": 56}, "nlon"),
        ({"truncation": 21, "nlev": 20, "nlon": 70}, "nlon"),
        ({"truncation": 5, "nlev": 2, "nlon": 14}, "nlon"),
        ({"truncation": 21, "nlev": 20, "nlon": 30}, "nlon"),
        ({"truncation": 21, "nlev": 20, "grid_sizing": "invalid_mode"}, "grid_sizing"),
    ],
)
def test_drylbm_rejects_invalid_and_overflow_dimensions(kwargs: dict, match: str) -> None:
    with pytest.raises((ValueError, RuntimeError), match=match):
        DryLBM(**kwargs)


@pytest.mark.parametrize(
    ("truncation", "smooth_grid", "legacy_grid"),
    [
        (3, (6, 12), (8, 16)),
        (16, (26, 54), (32, 64)),
        (21, (32, 64), (32, 64)),
        (31, (48, 96), (64, 128)),
        (42, (64, 128), (64, 128)),
        (63, (96, 192), (128, 256)),
        (83, (126, 256), (128, 256)),
        (85, (128, 256), (128, 256)),
        (106, (160, 320), (256, 512)),
        (127, (192, 384), (256, 512)),
    ],
)
def test_smooth_and_legacy_default_grids(
    truncation: int,
    smooth_grid: tuple[int, int],
    legacy_grid: tuple[int, int],
) -> None:
    with DryLBM(truncation=truncation, nlev=2) as m_smooth:
        assert (m_smooth.nlat, m_smooth.nlon) == smooth_grid
        assert m_smooth.grid_sizing_mode == GridSizingMode.SMOOTH
        assert m_smooth.is_quadratic_grid
        assert m_smooth.nlon >= 2 * m_smooth.nlat

    with DryLBM(truncation=truncation, nlev=2, grid_sizing="legacy_pow2") as m_legacy:
        assert (m_legacy.nlat, m_legacy.nlon) == legacy_grid
        assert m_legacy.grid_sizing_mode == GridSizingMode.LEGACY_POW2
        assert m_legacy.is_quadratic_grid


def test_smooth_default_grid_aspect_ratio_invariant() -> None:
    from openlbm.model import _min_quadratic_grid

    for truncation in range(1, 257):
        nlat, nlon = _min_quadratic_grid(truncation)
        assert nlat % 2 == 0 and nlon % 2 == 0
        assert 2 * nlat >= 3 * truncation + 1
        assert nlon >= 3 * truncation + 1
        assert nlon >= 2 * nlat


def test_five_smooth_explicit_nlon_accepted() -> None:
    for nlon in (15, 18, 24, 30, 48, 60, 96):
        with DryLBM(truncation=5, nlev=2, nlat=8, nlon=nlon) as m:
            assert m.nlon == nlon
        for mode in ("smooth", "legacy_pow2"):
            with DryLBM(truncation=5, nlev=2, nlat=0, nlon=nlon, grid_sizing=mode) as m_auto:
                assert m_auto.nlon == nlon
                assert m_auto.nlat % 2 == 0
                assert m_auto.nlat >= m_auto.truncation + 1
    with DryLBM(truncation=5, nlev=2, nlon=18, grid_sizing="legacy_pow2") as m18:
        assert (m18.nlat, m18.nlon) == (10, 18)
    with DryLBM(truncation=5, nlev=2, nlon=15, grid_sizing="legacy_pow2") as m15:
        assert (m15.nlat, m15.nlon) == (8, 15)
    # Explicit old-checkpoint power-of-two compatibility path remains unchanged
    with DryLBM(truncation=31, nlev=2, nlon=128, grid_sizing="legacy_pow2") as m_old_t31:
        assert (m_old_t31.nlat, m_old_t31.nlon) == (64, 128)
    with DryLBM(truncation=63, nlev=2, nlon=256, grid_sizing="legacy_pow2") as m_old_t63:
        assert (m_old_t63.nlat, m_old_t63.nlon) == (128, 256)
    with pytest.warns(UserWarning, match="quadratic"):
        with DryLBM(truncation=21, nlev=2, nlat=32, nlon=60) as m:
            assert m.nlon == 60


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


def test_cpp_grid_validation_unit_suite(tmp_path: Path, session_cmake_build: object) -> None:
    """Execute the standalone C++ unit test suite for Grid/C ABI validation."""
    run_cpp_ctest_target(
        "cpp_grid_validation_test",
        REPO_ROOT / "tests" / "cpp_grid_validation_test.cpp",
        "All C++ grid dimension validation tests passed.",
        tmp_path,
        session_cmake_build,
        extra_compile_flags=("-O2",),
    )
