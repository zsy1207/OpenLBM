"""Shared pytest fixtures and synthetic atmospheric forcing/basic-state helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Ensure openlbm python package is importable even before editable install
REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))
if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))

from synthetic_atmosphere import (  # noqa: E402
    make_gill_heating as make_gill_heating,
)
from synthetic_atmosphere import (  # noqa: E402
    make_zonal_basic_state as make_zonal_basic_state,
)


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
    wave_u = (
        4.0
        * np.exp(-0.5 * ((sigma - 0.30) / 0.20) ** 2)[:, None, None]
        * (np.sin(2.0 * lat_rad)[None, :, None] ** 2)
        * np.cos(2.0 * lon_rad)[None, None, :]
    )
    wave_v = (
        2.0
        * np.exp(-0.5 * ((sigma - 0.30) / 0.20) ** 2)[:, None, None]
        * (np.cos(lat_rad)[None, :, None] ** 2)
        * np.sin(2.0 * lon_rad)[None, None, :]
    )
    wave_T = (
        3.0
        * np.sin(np.pi * np.clip(sigma, 0.0, 1.0))[:, None, None]
        * (np.cos(lat_rad)[None, :, None] ** 2)
        * np.cos(2.0 * lon_rad - 0.4)[None, None, :]
    )
    wave_ps = 300.0 * (np.cos(lat_rad)[:, None] ** 2) * np.cos(2.0 * lon_rad)[None, :]

    bs["u"] = np.ascontiguousarray(bs["u"] + wave_u, dtype=np.float64)
    bs["v"] = np.ascontiguousarray(bs["v"] + wave_v, dtype=np.float64)
    bs["T"] = np.ascontiguousarray(bs["T"] + wave_T, dtype=np.float64)
    bs["ps"] = np.ascontiguousarray(bs["ps"] + wave_ps, dtype=np.float64)
    return bs


@pytest.fixture
def tmp_io_dir(tmp_path: Path) -> Path:
    d = tmp_path / "io_artifacts"
    d.mkdir(parents=True, exist_ok=True)
    return d
