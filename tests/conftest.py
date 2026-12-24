"""Shared pytest fixtures and synthetic atmospheric forcing/basic-state helpers."""

from __future__ import annotations

import os
import re
import sys
import sysconfig
from pathlib import Path

import numpy as np
import pytest

# Ensure openlbm python package is importable even before editable install
REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))


def make_gill_heating(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    sigma: np.ndarray,
    lon0_deg: float = 120.0,
    lat0_deg: float = 0.0,
    dlon_deg: float = 25.0,
    dlat_deg: float = 10.0,
    amplitude_k_per_day: float = 2.0,
) -> np.ndarray:
    """Create a localized Gill-type tropical diabatic heating profile Q(k, j, i) in K/s.

    Vertical structure peaks in the mid-troposphere (~sigma=0.45) and vanishes at
    the top and surface (sin(pi * sigma)), matching the classic baroclinic mode.
    """
    n_lev = len(sigma)
    n_lat = len(lat_deg)
    n_lon = len(lon_deg)

    # Periodic longitudinal distance in degrees
    dlon = ((lon_deg - lon0_deg + 180.0) % 360.0) - 180.0
    dlat = lat_deg - lat0_deg

    # Horizontal Gaussian envelope (n_lat, n_lon)
    horiz = np.exp(-0.5 * (dlat[:, None] / dlat_deg) ** 2 - 0.5 * (dlon[None, :] / dlon_deg) ** 2)

    # First baroclinic vertical structure: peak near sigma=0.45-0.5
    vert = np.sin(np.pi * np.clip(sigma, 0.0, 1.0))

    amp_k_per_sec = amplitude_k_per_day / 86400.0
    Q = amp_k_per_sec * vert[:, None, None] * horiz[None, :, :]
    assert Q.shape == (n_lev, n_lat, n_lon)
    return np.ascontiguousarray(Q, dtype=np.float64)


def make_zonal_basic_state(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    sigma: np.ndarray,
    u_jet_ms: float = 25.0,
    t_surf_k: float = 288.0,
) -> dict[str, np.ndarray]:
    """Create a smooth, physically realistic zonal-mean basic state on (lev, lat, lon)."""
    n_lev = len(sigma)
    n_lat = len(lat_deg)
    n_lon = len(lon_deg)
    lat_rad = np.deg2rad(lat_deg)

    # Mid-latitude westerly jet peaking around 35 deg N/S and sigma ~ 0.25
    vert_jet = np.exp(-0.5 * ((sigma - 0.25) / 0.18) ** 2)
    lat_jet = np.sin(2.0 * lat_rad) ** 2
    u_2d = u_jet_ms * vert_jet[:, None] * lat_jet[None, :]
    u = np.broadcast_to(u_2d[:, :, None], (n_lev, n_lat, n_lon)).copy()
    v = np.zeros((n_lev, n_lat, n_lon), dtype=np.float64)

    # Standard-atmosphere-like lapse rate + equator-to-pole gradient
    t_vert = t_surf_k * (np.clip(sigma, 0.01, 1.0) ** 0.19)
    t_lat = -20.0 * (np.sin(lat_rad) ** 2)
    T_2d = t_vert[:, None] + t_lat[None, :]
    T = np.broadcast_to(T_2d[:, :, None], (n_lev, n_lat, n_lon)).copy()

    ps = np.full((n_lat, n_lon), 101325.0, dtype=np.float64)
    return {"u": u, "v": v, "T": T, "ps": ps}


def make_3d_basic_state(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    sigma: np.ndarray,
    u_jet_ms: float = 20.0,
) -> dict[str, np.ndarray]:
    """Create a smooth 3D (zonally asymmetric) basic state with stationary wave-2 structure."""
    bs = make_zonal_basic_state(lat_deg, lon_deg, sigma, u_jet_ms=u_jet_ms)
    lat_rad = np.deg2rad(lat_deg)
    lon_rad = np.deg2rad(lon_deg)
    wave_u = 4.0 * np.exp(-0.5 * ((sigma - 0.30) / 0.20) ** 2)[:, None, None] * (
        np.sin(2.0 * lat_rad)[None, :, None] ** 2
    ) * np.cos(2.0 * lon_rad)[None, None, :]
    wave_v = 2.0 * np.exp(-0.5 * ((sigma - 0.30) / 0.20) ** 2)[:, None, None] * (
        np.cos(lat_rad)[None, :, None] ** 2
    ) * np.sin(2.0 * lon_rad)[None, None, :]
    wave_T = 3.0 * np.sin(np.pi * np.clip(sigma, 0.0, 1.0))[:, None, None] * (
        np.cos(lat_rad)[None, :, None] ** 2
    ) * np.cos(2.0 * lon_rad - 0.4)[None, None, :]
    wave_ps = 300.0 * (np.cos(lat_rad)[:, None] ** 2) * np.cos(2.0 * lon_rad)[None, :]

    bs["u"] = np.ascontiguousarray(bs["u"] + wave_u, dtype=np.float64)
    bs["v"] = np.ascontiguousarray(bs["v"] + wave_v, dtype=np.float64)
    bs["T"] = np.ascontiguousarray(bs["T"] + wave_T, dtype=np.float64)
    bs["ps"] = np.ascontiguousarray(bs["ps"] + wave_ps, dtype=np.float64)
    return bs


def find_installed_openlbm_cli() -> Path | None:
    """Locate the installed ``openlbm`` console script for the active Python environment.

    Checks the directory containing ``sys.executable`` first (covering unactivated virtualenvs),
    then ``sysconfig.get_path("scripts")``. Returns ``None`` if no executable console script
    is installed for the active interpreter.
    """
    names = ("openlbm.exe", "openlbm") if sys.platform == "win32" else ("openlbm",)
    search_dirs: list[Path] = [Path(sys.executable).parent]
    scripts_dir = sysconfig.get_path("scripts")
    if scripts_dir:
        scripts_path = Path(scripts_dir)
        if scripts_path not in search_dirs:
            search_dirs.append(scripts_path)
    for directory in search_dirs:
        for name in names:
            cli_path = directory / name
            if cli_path.is_file() and os.access(cli_path, os.X_OK):
                return cli_path
    return None


def resolve_openlbm_cli() -> list[str]:
    """Return a command prefix to invoke the OpenLBM CLI using the active Python environment.

    Prefers the console script installed alongside ``sys.executable`` and falls back to
    ``[sys.executable, "-m", "openlbm.cli"]`` when the script is not present (for example,
    in source-tree runs without an installed entry point).
    """
    cli_path = find_installed_openlbm_cli()
    if cli_path is not None:
        return [str(cli_path)]
    return [sys.executable, "-m", "openlbm.cli"]


def _smoke_official_eccodes(eccodes_mod: object) -> bool:
    """Verify the official ``eccodes`` Python package can create and release a GRIB2 sample."""
    h = None
    try:
        h = eccodes_mod.codes_grib_new_from_samples("GRIB2")
        return h is not None
    finally:
        if h is not None:
            eccodes_mod.codes_release(h)


def has_eccodes() -> bool:
    """Return True if OpenLBM's ecCodes GRIB2 backend can create a GRIB2 sample handle."""
    try:
        import openlbm.io as io_mod
    except Exception:
        return False

    import_eccodes = getattr(io_mod, "_import_eccodes", None)
    if callable(import_eccodes):
        try:
            return _smoke_official_eccodes(import_eccodes())
        except Exception:
            return False

    get_eccodes = getattr(io_mod, "_get_eccodes", None)
    if callable(get_eccodes):
        h = None
        ec = None
        try:
            ec = get_eccodes()
            h = ec.lib.codes_grib_handle_new_from_samples(None, b"GRIB2")
            return bool(h)
        except (ImportError, OSError, RuntimeError):
            return False
        finally:
            if h and ec is not None:
                try:
                    ec.lib.codes_handle_delete(h)
                except Exception:
                    pass

    try:
        import eccodes

        return _smoke_official_eccodes(eccodes)
    except Exception:
        return False


def _is_truthy_env(name: str) -> bool:
    val = os.environ.get(name, "").strip().lower()
    return bool(val) and val not in {"0", "false", "no", "off"}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip @pytest.mark.grib tests when ecCodes is absent, unless strictly required."""
    if _is_truthy_env("OPENLBM_REQUIRE_ECCODES"):
        return

    markexpr = (config.getoption("-m", default="") or "").strip()
    if re.search(r"(?<!not\s)\bgrib\b", markexpr):
        return

    if has_eccodes():
        return

    skip_grib = pytest.mark.skip(
        reason="ecCodes not available (set OPENLBM_REQUIRE_ECCODES=1 or pass -m grib to require)"
    )
    for item in items:
        if item.get_closest_marker("grib") is not None:
            item.add_marker(skip_grib)


@pytest.fixture
def tmp_io_dir(tmp_path: Path) -> Path:
    d = tmp_path / "io_artifacts"
    d.mkdir(parents=True, exist_ok=True)
    return d
