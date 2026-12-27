"""Tests for OpenLBM NetCDF4 (.nc) and GRIB2 (.grib2) I/O."""

from __future__ import annotations

import errno
import os
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from openlbm.io import (
    FIELD_META,
    _validate_and_infer_dims,
    from_xarray,
    is_grib_path,
    read_grib,
    read_netcdf,
    to_xarray,
    write_grib,
    write_netcdf,
)

_WINERROR_PRIVILEGE_NOT_HELD = 1314


def _symlink_or_skip(
    src: str | os.PathLike[str],
    dst: str | os.PathLike[str],
    *,
    target_is_directory: bool = False,
) -> None:
    """Create a symbolic link or skip if the host lacks symlink support/privileges."""
    symlink = getattr(os, "symlink", None)
    if symlink is None:
        pytest.skip("os.symlink is not available on this platform")
    try:
        symlink(src, dst, target_is_directory=target_is_directory)
    except NotImplementedError as exc:
        pytest.skip(f"Symbolic links are not supported on this platform: {exc}")
    except OSError as exc:
        if getattr(exc, "winerror", None) == _WINERROR_PRIVILEGE_NOT_HELD:
            pytest.skip(f"Symbolic link creation requires elevated privileges on Windows: {exc}")
        raise


def _sample_fields(nlev: int = 5, nlat: int = 16, nlon: int = 32):
    rng = np.random.default_rng(12345)
    sigma = np.linspace(0.05, 0.95, nlev, dtype=np.float64)
    lat = np.linspace(84.375, -84.375, nlat, dtype=np.float64)
    lon = np.linspace(0.0, 360.0 * (1.0 - 1.0 / nlon), nlon, dtype=np.float64)

    fields = {
        "u": rng.normal(5.0, 10.0, size=(nlev, nlat, nlon)),
        "v": rng.normal(0.0, 5.0, size=(nlev, nlat, nlon)),
        "T": rng.normal(250.0, 20.0, size=(nlev, nlat, nlon)),
        "vor": rng.normal(0.0, 1e-5, size=(nlev, nlat, nlon)),
        "div": rng.normal(0.0, 1e-6, size=(nlev, nlat, nlon)),
        "ps": rng.normal(101325.0, 500.0, size=(nlat, nlon)),
        "forcing_T": rng.normal(0.0, 2e-5, size=(nlev, nlat, nlon)),
    }
    return fields, sigma, lat, lon


def test_netcdf_roundtrip(tmp_io_dir: Path) -> None:
    fields, sigma, lat, lon = _sample_fields()
    nc_path = tmp_io_dir / "state_roundtrip.nc"

    written = write_netcdf(
        nc_path,
        fields,
        sigma=sigma,
        lat=lat,
        lon=lon,
        attrs={"experiment": "unit_test", "truncation": 21},
    )
    assert written == nc_path
    assert nc_path.exists() and nc_path.stat().st_size > 0

    data = read_netcdf(nc_path)
    np.testing.assert_allclose(data["sigma"], sigma, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(data["lat"], lat, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(data["lon"], lon, rtol=1e-12, atol=1e-12)
    assert data["attrs"]["experiment"] == "unit_test"
    assert int(data["attrs"]["truncation"]) == 21

    for name, expected in fields.items():
        assert name in data["fields"], f"Missing variable {name} in NetCDF"
        np.testing.assert_allclose(data["fields"][name], expected, rtol=1e-12, atol=1e-15)


def test_netcdf_reserved_attr_names_and_numpy_scalar_dtypes(tmp_io_dir: Path) -> None:
    """Verify write_netcdf/read_netcdf supports reserved Dataset attr names and preserves NumPy scalar dtypes."""
    fields, sigma, lat, lon = _sample_fields(nlev=3, nlat=8, nlon=16)
    nc_path = tmp_io_dir / "reserved_and_dtypes.nc"

    attrs = {
        "name": "experiment",
        "dimensions": "sigma,lat,lon",
        "i8": np.int8(-5),
        "u8": np.uint8(7),
        "i16": np.int16(12),
        "i32": np.int32(1024),
        "f32": np.float32(3.25),
        "f64": np.float64(6.5),
        "flag": np.bool_(True),
        "half": np.float16(1.5),
    }
    write_netcdf(nc_path, fields, sigma=sigma, lat=lat, lon=lon, attrs=attrs)
    data = read_netcdf(nc_path)
    out_attrs = data["attrs"]

    assert out_attrs["name"] == "experiment"
    assert out_attrs["dimensions"] == "sigma,lat,lon"
    assert isinstance(out_attrs["i8"], np.int8) and out_attrs["i8"] == np.int8(-5)
    assert isinstance(out_attrs["u8"], np.uint8) and out_attrs["u8"] == np.uint8(7)
    assert isinstance(out_attrs["i16"], np.int16) and out_attrs["i16"] == np.int16(12)
    assert isinstance(out_attrs["i32"], np.int32) and out_attrs["i32"] == np.int32(1024)
    assert isinstance(out_attrs["f32"], np.float32) and out_attrs["f32"] == np.float32(3.25)
    assert isinstance(out_attrs["f64"], np.float64) and out_attrs["f64"] == np.float64(6.5)
    assert int(out_attrs["flag"]) == 1
    assert float(out_attrs["half"]) == pytest.approx(1.5)


def test_xarray_conversion() -> None:
    fields, sigma, lat, lon = _sample_fields(nlev=4, nlat=8, nlon=16)
    ds = to_xarray(fields, sigma=sigma, lat=lat, lon=lon, attrs={"model": "openlbm"})
    assert ds.attrs["model"] == "openlbm"
    assert tuple(ds["u"].dims) == ("sigma", "lat", "lon")
    assert tuple(ds["ps"].dims) == ("lat", "lon")
    np.testing.assert_allclose(ds["T"].values, fields["T"])
    np.testing.assert_allclose(ds["ps"].values, fields["ps"])


@pytest.mark.grib
def test_grib2_roundtrip(tmp_io_dir: Path) -> None:
    fields, sigma, lat, lon = _sample_fields(nlev=4, nlat=16, nlon=32)
    grib_path = tmp_io_dir / "state_roundtrip.grib2"

    written = write_grib(
        grib_path,
        fields,
        sigma=sigma,
        lat=lat,
        lon=lon,
        bits_per_value=24,
    )
    assert written == grib_path
    assert grib_path.exists() and grib_path.stat().st_size > 0

    data = read_grib(grib_path)
    np.testing.assert_allclose(data["sigma"], sigma, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(data["lat"], lat, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(data["lon"], lon, rtol=1e-4, atol=1e-3)

    for name, expected in fields.items():
        assert name in data["fields"], f"Missing variable {name} in GRIB2"
        actual = data["fields"][name]
        assert actual.shape == expected.shape
        # 24-bit GRIB2 simple packing gives ~1e-6 relative precision across the field range
        span = max(float(np.ptp(expected)), 1e-15)
        max_err = float(np.max(np.abs(actual - expected)))
        assert max_err / span < 1e-5, (
            f"GRIB2 round-trip error too large for {name}: {max_err:.3e} / {span:.3e}"
        )

    # Also verify with eccodes CLI tool `grib_ls` if available
    grib_ls = shutil.which("grib_ls")
    if grib_ls:
        proc = subprocess.run(
            [grib_ls, str(grib_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"grib_ls failed: {proc.stderr}"
        assert "edition" in proc.stdout or "messages" in proc.stdout


@pytest.mark.grib
@pytest.mark.skipif(
    os.name == "nt",
    reason="Windows MAX_PATH limits full path length to 260 characters",
)
def test_grib2_long_basename_roundtrip(tmp_io_dir: Path) -> None:
    """Verify real GRIB2 write/read round-trip succeeds for a 240-byte basename."""
    fields, sigma, lat, lon = _sample_fields(nlev=2, nlat=16, nlon=32)
    long_name = "x" * 234 + ".grib2"
    assert len(long_name.encode("utf-8")) == 240
    grib_path = tmp_io_dir / long_name

    written = write_grib(
        grib_path,
        fields,
        sigma=sigma,
        lat=lat,
        lon=lon,
        bits_per_value=24,
    )
    assert written == grib_path
    assert not grib_path.is_symlink() and grib_path.is_file()
    assert grib_path.stat().st_size > 0
    assert {p.name for p in tmp_io_dir.iterdir()} == {long_name}

    data = read_grib(grib_path)
    np.testing.assert_allclose(data["sigma"], sigma, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(data["lat"], lat, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(data["lon"], lon, rtol=1e-4, atol=1e-3)

    for name, expected in fields.items():
        assert name in data["fields"], f"Missing variable {name} in GRIB2"
        actual = data["fields"][name]
        assert actual.shape == expected.shape
        span = max(float(np.ptp(expected)), 1e-15)
        max_err = float(np.max(np.abs(actual - expected)))
        assert max_err / span < 1e-5, (
            f"GRIB2 round-trip error too large for {name}: {max_err:.3e} / {span:.3e}"
        )


def _make_deep_parent_dir(base: Path, target_len: int) -> Path:
    """Create nested directories under ``base`` whose UTF-8 path length equals ``target_len``."""
    current = base
    while True:
        cur_len = len(str(current).encode("utf-8"))
        remaining = target_len - cur_len - 1
        if remaining <= 0:
            break
        if remaining <= 200:
            current = current / ("d" * remaining)
            break
        seg_len = min(200, remaining - 2)
        current = current / ("d" * seg_len)
    current.mkdir(parents=True, exist_ok=True)
    return current


@pytest.mark.grib
@pytest.mark.skipif(
    os.name == "nt" or not hasattr(os, "pathconf"),
    reason="POSIX PATH_MAX deep-path test requires os.pathconf",
)
def test_grib2_deep_valid_parent_path_roundtrip(tmp_io_dir: Path) -> None:
    """Verify real GRIB2 write/read round-trip succeeds when parent + temp basename exceeds PATH_MAX."""
    path_max = os.pathconf(str(tmp_io_dir), "PC_PATH_MAX")
    target_parent_len = path_max - 26  # 4070 bytes on Linux (PATH_MAX=4096)
    if path_max <= 0 or len(str(tmp_io_dir).encode("utf-8")) >= target_parent_len - 4:
        pytest.skip("PATH_MAX too small or base temp dir too deep for deep-path test")

    deep_dir = _make_deep_parent_dir(tmp_io_dir, target_parent_len)
    assert len(str(deep_dir).encode("utf-8")) == target_parent_len

    fields, sigma, lat, lon = _sample_fields(nlev=2, nlat=16, nlon=32)
    grib_path = deep_dir / "a.grib2"
    assert len(str(grib_path).encode("utf-8")) == target_parent_len + 8

    written = write_grib(
        grib_path,
        fields,
        sigma=sigma,
        lat=lat,
        lon=lon,
        bits_per_value=24,
    )
    assert written == grib_path
    assert not grib_path.is_symlink() and grib_path.is_file()
    assert grib_path.stat().st_size > 0
    assert {p.name for p in deep_dir.iterdir()} == {"a.grib2"}

    data = read_grib(grib_path)
    np.testing.assert_allclose(data["sigma"], sigma, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(data["lat"], lat, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(data["lon"], lon, rtol=1e-4, atol=1e-3)

    for name, expected in fields.items():
        assert name in data["fields"], f"Missing variable {name} in GRIB2"
        actual = data["fields"][name]
        assert actual.shape == expected.shape
        span = max(float(np.ptp(expected)), 1e-15)
        max_err = float(np.max(np.abs(actual - expected)))
        assert max_err / span < 1e-5, (
            f"GRIB2 round-trip error too large for {name}: {max_err:.3e} / {span:.3e}"
        )


@pytest.mark.grib
def test_grib2_rejects_unknown_variable(tmp_io_dir: Path) -> None:
    with pytest.raises(ValueError, match="Unknown GRIB2 field"):
        write_grib(
            tmp_io_dir / "bad.grib2",
            {"not_a_lbm_var": np.zeros((4, 8))},
        )


def test_field_metadata_covers_dry_lbm() -> None:
    for required in ("u", "v", "T", "vor", "div", "ps", "forcing_T"):
        assert required in FIELD_META


def test_field_metadata_shape() -> None:
    expected_2d = {"ps", "lnps", "forcing_ps"}
    expected_3d = {
        "u",
        "v",
        "T",
        "vor",
        "div",
        "psi",
        "chi",
        "W",
        "Z",
        "forcing_vor",
        "forcing_div",
        "forcing_T",
    }
    assert set(FIELD_META) == expected_2d | expected_3d
    assert len({meta["grib2"] for meta in FIELD_META.values()}) == len(FIELD_META)

    for name, meta in FIELD_META.items():
        assert isinstance(meta["long_name"], str) and meta["long_name"]
        assert isinstance(meta["units"], str) and meta["units"]
        assert meta["ndim"] == (2 if name in expected_2d else 3)
        grib2 = meta["grib2"]
        assert isinstance(grib2, tuple) and len(grib2) == 3
        assert all(isinstance(part, int) for part in grib2)


@pytest.mark.grib
def test_grib2_gaussian_grid_roundtrip(tmp_io_dir: Path) -> None:
    """Verify exact Gauss-Legendre latitudes round-trip via GRIB2 regular_gg."""
    rng = np.random.default_rng(2026)
    nlev, nlat, nlon = 5, 32, 64
    mu, _ = np.polynomial.legendre.leggauss(nlat)
    lat_gauss = np.rad2deg(np.arcsin(mu))  # south-to-north
    lon = np.linspace(0.0, 360.0 * (1.0 - 1.0 / nlon), nlon, dtype=np.float64)
    sigma = np.linspace(0.05, 0.95, nlev, dtype=np.float64)

    fields = {
        "u": rng.normal(10.0, 8.0, size=(nlev, nlat, nlon)),
        "v": np.zeros((nlev, nlat, nlon), dtype=np.float64),  # constant-zero edge case
        "T": rng.normal(255.0, 15.0, size=(nlev, nlat, nlon)),
        "ps": np.full((nlat, nlon), 101325.0, dtype=np.float64),  # constant field edge case
    }
    grib_path = tmp_io_dir / "gaussian.grib"
    write_grib(grib_path, fields, sigma=sigma, lat=lat_gauss, lon=lon)
    assert grib_path.exists()

    data = read_grib(grib_path)
    np.testing.assert_allclose(data["lat"], lat_gauss, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(data["lon"], lon, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(data["sigma"], sigma, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(data["fields"]["v"], 0.0, atol=1e-15)
    np.testing.assert_allclose(data["fields"]["ps"], 101325.0, atol=1e-6)

    grib_ls = shutil.which("grib_ls")
    if grib_ls:
        proc = subprocess.run(
            [grib_ls, str(grib_path)], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0
        assert "regular_gg" in proc.stdout


@pytest.mark.grib
def test_cli_convert_netcdf_grib_roundtrip(tmp_io_dir: Path) -> None:
    """Verify CLI `openlbm convert` converts NetCDF4 <-> GRIB2 cleanly."""
    from openlbm.cli import main as cli_main

    fields, sigma, lat, lon = _sample_fields(nlev=3, nlat=16, nlon=32)
    nc_in = tmp_io_dir / "in.nc"
    grb_mid = tmp_io_dir / "mid.grb"
    nc_out = tmp_io_dir / "out.nc"

    write_netcdf(nc_in, fields, sigma=sigma, lat=lat, lon=lon)
    assert cli_main(["convert", str(nc_in), str(grb_mid)]) == 0
    assert cli_main(["convert", str(grb_mid), str(nc_out)]) == 0

    data = read_netcdf(nc_out)
    for name, expected in fields.items():
        assert name in data["fields"]
        span = max(float(np.ptp(expected)), 1e-15)
        assert float(np.max(np.abs(data["fields"][name] - expected))) / span < 1e-5


def _make_flipped_basic_state(ref):
    from conftest import make_zonal_basic_state

    bs = make_zonal_basic_state(ref.lat, ref.lon, ref.sigma)
    # Flip both vertical (top-to-surface) and latitude (north-to-south)
    sigma_asc = ref.sigma[::-1].copy()
    lat_ns = ref.lat[::-1].copy()
    bs_flipped = {
        "u": np.flip(bs["u"], axis=(0, 1)).copy(),
        "v": np.flip(bs["v"], axis=(0, 1)).copy(),
        "T": np.flip(bs["T"], axis=(0, 1)).copy(),
        "ps": np.flip(bs["ps"], axis=0).copy(),
    }
    return bs, bs_flipped, sigma_asc, lat_ns


def test_from_netcdf_normalizes_sigma_and_lat_orientation(tmp_io_dir: Path) -> None:
    """Verify DryLBM.from_netcdf flips ascending sigma and N->S lat."""
    from openlbm import DryLBM

    with DryLBM(truncation=21, nlev=6) as ref:
        bs, bs_flipped, sigma_asc, lat_ns = _make_flipped_basic_state(ref)
        nc_path = tmp_io_dir / "flipped.nc"
        write_netcdf(nc_path, bs_flipped, sigma=sigma_asc, lat=lat_ns, lon=ref.lon)

        with DryLBM.from_netcdf(nc_path, truncation=21) as m_nc:
            np.testing.assert_allclose(m_nc.sigma, ref.sigma, rtol=1e-12)
            bs_nc = m_nc.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                np.testing.assert_allclose(bs_nc[key], bs[key], rtol=1e-10, atol=1e-10)


@pytest.mark.grib
def test_from_grib_normalizes_sigma_and_lat_orientation(tmp_io_dir: Path) -> None:
    """Verify DryLBM.from_grib flips ascending sigma and N->S lat."""
    from openlbm import DryLBM

    with DryLBM(truncation=21, nlev=6) as ref:
        bs, bs_flipped, sigma_asc, lat_ns = _make_flipped_basic_state(ref)
        grb_path = tmp_io_dir / "flipped.grib2"
        write_grib(grb_path, bs_flipped, sigma=sigma_asc, lat=lat_ns, lon=ref.lon)

        with DryLBM.from_grib(grb_path, truncation=21) as m_grb:
            np.testing.assert_allclose(m_grb.sigma, ref.sigma, rtol=1e-5, atol=1e-6)
            bs_grb = m_grb.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                span = max(float(np.ptp(bs[key])), 1.0)
                max_err = float(np.max(np.abs(bs_grb[key] - bs[key])))
                assert max_err / span < 1e-4


def test_solve_steady_netcdf_and_xarray_residual_metadata(tmp_io_dir: Path) -> None:
    """Verify NetCDF4 and xarray exports include per-variable and unscaled residual metadata."""
    from conftest import make_gill_heating
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=5) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=2.0)
        result = model.solve_steady(forcing_T=Q, tol=1e-6, max_iter=200, restart=30)
        info = result["info"]
        assert info.converged

        expected_keys = {
            "rel_residual": info.rel_residual,
            "abs_residual": info.abs_residual,
            "scaled_rel_residual": info.scaled_rel_residual,
            "scaled_abs_residual": info.scaled_abs_residual,
            "unscaled_rel_residual": info.unscaled_rel_residual,
            "unscaled_abs_residual": info.unscaled_abs_residual,
            "vor_rel_residual": info.vor_rel_residual,
            "div_rel_residual": info.div_rel_residual,
            "T_rel_residual": info.T_rel_residual,
            "pi_rel_residual": info.pi_rel_residual,
            "vor_abs_residual": info.vor_abs_residual,
            "div_abs_residual": info.div_abs_residual,
            "T_abs_residual": info.T_abs_residual,
            "pi_abs_residual": info.pi_abs_residual,
        }

        nc_path = tmp_io_dir / "steady_meta.nc"
        model.to_netcdf(nc_path, result)
        nc_data = read_netcdf(nc_path)
        assert nc_data["attrs"].get("residual_norm") == "energy_scaled"
        for key, val in expected_keys.items():
            assert key in nc_data["attrs"], f"Missing NetCDF attr {key}"
            np.testing.assert_allclose(float(nc_data["attrs"][key]), val, rtol=1e-12, atol=1e-25)

        ds = model.to_xarray(result)
        assert ds.attrs.get("residual_norm") == "energy_scaled"
        for key, val in expected_keys.items():
            assert key in ds.attrs, f"Missing xarray attr {key}"
            np.testing.assert_allclose(float(ds.attrs[key]), val, rtol=1e-12, atol=1e-25)

        # CLI opt-in path for legacy unscaled residual norm
        from openlbm.cli import main as cli_main

        forcing_nc = tmp_io_dir / "forcing_unscaled.nc"
        out_nc = tmp_io_dir / "out_unscaled.nc"
        write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=model.sigma, lat=model.lat, lon=model.lon)
        rc = cli_main(
            [
                "solve",
                "-T",
                "10",
                "-L",
                "5",
                "--forcing",
                str(forcing_nc),
                "--output",
                str(out_nc),
                "--residual-norm",
                "unscaled",
                "--tol",
                "1e-6",
            ]
        )
        assert rc == 0
        out_data = read_netcdf(out_nc)
        assert out_data["attrs"].get("residual_norm") == "unscaled"
        assert float(out_data["attrs"]["rel_residual"]) <= 1e-6


def test_read_forcing_rejects_unrecognized_variables(tmp_io_dir: Path) -> None:
    """DryLBM.read_forcing fails fast on unrecognized variables and lists accepted names."""
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=5) as model:
        nc_path = tmp_io_dir / "unknown_forcing.nc"
        arr = np.ones((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        write_netcdf(
            nc_path,
            {"temp_heating_unknown": arr},
            sigma=model.sigma,
            lat=model.lat,
            lon=model.lon,
        )

        with pytest.raises(ValueError) as exc_info:
            model.read_forcing(nc_path)

        msg = str(exc_info.value)
        assert "temp_heating_unknown" in msg
        for expected in (
            "forcing_vor",
            "forcing_div",
            "forcing_T",
            "forcing_ps",
            "heating",
            "diabatic_heating",
        ):
            assert expected in msg

        # Opting in via allow_empty=True returns all-None forcing dictionary
        empty_forcing = model.read_forcing(nc_path, allow_empty=True)
        assert all(v is None for v in empty_forcing.values())


def test_forcing_alias_matching(tmp_io_dir: Path) -> None:
    """DryLBM.read_forcing resolves unambiguous CF/climate forcing aliases case-insensitively."""
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=5) as model:
        shape3 = (model.nlev, model.nlat, model.nlon)
        shape2 = (model.nlat, model.nlon)
        q_arr = np.full(shape3, 1.5e-5, dtype=np.float64)
        vor_arr = np.full(shape3, 2.0e-10, dtype=np.float64)
        div_arr = np.full(shape3, -1.0e-10, dtype=np.float64)
        ps_arr = np.full(shape2, 0.5, dtype=np.float64)

        nc_path = tmp_io_dir / "forcing_aliases.nc"
        write_netcdf(
            nc_path,
            {
                "Heating": q_arr,
                "Vorticity_Forcing": vor_arr,
                "divergence_tendency": div_arr,
                "surface_pressure_forcing": ps_arr,
            },
            sigma=model.sigma,
            lat=model.lat,
            lon=model.lon,
        )

        forcing = model.read_forcing(nc_path)
        np.testing.assert_allclose(forcing["forcing_T"], q_arr)
        np.testing.assert_allclose(forcing["forcing_vor"], vor_arr)
        np.testing.assert_allclose(forcing["forcing_div"], div_arr)
        np.testing.assert_allclose(forcing["forcing_ps"], ps_arr)

        # Also verify unambiguous heating aliases without extra attributes
        for alias_name in (
            "heating",
            "diabatic_heating",
            "heating_rate",
            "temperature_tendency",
        ):
            alias_nc = tmp_io_dir / f"forcing_{alias_name}.nc"
            write_netcdf(
                alias_nc,
                {alias_name: q_arr},
                sigma=model.sigma,
                lat=model.lat,
                lon=model.lon,
            )
            f = model.read_forcing(alias_nc)
            np.testing.assert_allclose(f["forcing_T"], q_arr)
            assert f["forcing_vor"] is None


def test_basic_state_alias_matching_produces_non_resting_state(tmp_io_dir: Path) -> None:
    """DryLBM.from_netcdf loads u_wind and air_temperature aliases into a non-resting state."""
    from conftest import make_zonal_basic_state
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=5) as ref:
        bs_rest = ref.get_basic_state()
        bs = make_zonal_basic_state(ref.lat, ref.lon, ref.sigma)
        nc_path = tmp_io_dir / "bs_aliases.nc"
        write_netcdf(
            nc_path,
            {"u_wind": bs["u"], "air_temperature": bs["T"]},
            sigma=ref.sigma,
            lat=ref.lat,
            lon=ref.lon,
        )

        with DryLBM.from_netcdf(nc_path, truncation=10) as loaded:
            bs_loaded = loaded.get_basic_state()
            np.testing.assert_allclose(bs_loaded["u"], bs["u"], rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(bs_loaded["T"], bs["T"], rtol=1e-10, atol=1e-10)
            assert np.max(np.abs(bs_loaded["u"] - bs_rest["u"])) > 1.0
            assert np.max(np.abs(bs_loaded["T"] - bs_rest["T"])) > 1.0


def test_basic_state_unrecognized_and_allow_empty(tmp_io_dir: Path) -> None:
    """DryLBM.from_netcdf rejects unrecognized/empty files unless allow_empty=True."""
    import netCDF4
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=5) as ref:
        bs_rest = ref.get_basic_state()
        unknown_nc = tmp_io_dir / "unknown_bs.nc"
        write_netcdf(
            unknown_nc,
            {"unknown_var": np.ones((ref.nlev, ref.nlat, ref.nlon), dtype=np.float64)},
            sigma=ref.sigma,
            lat=ref.lat,
            lon=ref.lon,
        )

        with pytest.raises(ValueError) as exc_info:
            DryLBM.from_netcdf(unknown_nc, truncation=10)
        msg = str(exc_info.value)
        assert "unknown_var" in msg
        assert "u_wind" in msg and "air_temperature" in msg

        with DryLBM.from_netcdf(unknown_nc, truncation=10, allow_empty=True) as m_empty:
            bs_loaded = m_empty.get_basic_state()
            np.testing.assert_allclose(bs_loaded["T"], bs_rest["T"], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(bs_loaded["u"], 0.0, atol=1e-12)

        # Grid-only file (coordinates only, no data variables)
        grid_nc = tmp_io_dir / "grid_only.nc"
        with netCDF4.Dataset(str(grid_nc), "w", format="NETCDF4") as ds:
            ds.createDimension("sigma", ref.nlev)
            ds.createDimension("lat", ref.nlat)
            ds.createDimension("lon", ref.nlon)
            ds.createVariable("sigma", "f8", ("sigma",))[:] = ref.sigma
            ds.createVariable("lat", "f8", ("lat",))[:] = ref.lat
            ds.createVariable("lon", "f8", ("lon",))[:] = ref.lon

        with pytest.raises(ValueError, match="No recognized basic-state variables"):
            DryLBM.from_netcdf(grid_nc, truncation=10)

        with DryLBM.from_netcdf(grid_nc, truncation=10, allow_empty=True) as m_grid:
            assert (m_grid.nlev, m_grid.nlat, m_grid.nlon) == (ref.nlev, ref.nlat, ref.nlon)


def test_cf_standard_name_fallback_netcdf_and_xarray(tmp_io_dir: Path) -> None:
    """Variables with custom names resolve via CF standard_name in NetCDF4 and xarray."""
    import netCDF4
    import xarray as xr
    from conftest import make_zonal_basic_state
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=5) as ref:
        bs = make_zonal_basic_state(ref.lat, ref.lon, ref.sigma)

        # NetCDF4 basic state with custom names + CF standard_name attributes
        nc_bs = tmp_io_dir / "stdname_bs.nc"
        with netCDF4.Dataset(str(nc_bs), "w", format="NETCDF4") as ds:
            ds.createDimension("sigma", ref.nlev)
            ds.createDimension("lat", ref.nlat)
            ds.createDimension("lon", ref.nlon)
            ds.createVariable("sigma", "f8", ("sigma",))[:] = ref.sigma
            ds.createVariable("lat", "f8", ("lat",))[:] = ref.lat
            ds.createVariable("lon", "f8", ("lon",))[:] = ref.lon

            v_u = ds.createVariable("custom_zonal", "f8", ("sigma", "lat", "lon"))
            v_u.standard_name = "eastward_wind"
            v_u[:] = bs["u"]

            v_t = ds.createVariable("custom_temp", "f8", ("sigma", "lat", "lon"))
            v_t.standard_name = "air_temperature"
            v_t[:] = bs["T"]

        data_nc = read_netcdf(nc_bs)
        assert data_nc["var_attrs"]["custom_zonal"]["standard_name"] == "eastward_wind"
        assert data_nc["var_attrs"]["custom_temp"]["standard_name"] == "air_temperature"

        with DryLBM.from_netcdf(nc_bs, truncation=10) as m_nc:
            bs_nc = m_nc.get_basic_state()
            np.testing.assert_allclose(bs_nc["u"], bs["u"], rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(bs_nc["T"], bs["T"], rtol=1e-10, atol=1e-10)

        # xarray Dataset with custom names + CF standard_name attributes
        ds_xr = xr.Dataset(
            data_vars={
                "custom_v": (("sigma", "lat", "lon"), bs["v"], {"standard_name": "northward_wind"}),
                "custom_p": (("lat", "lon"), bs["ps"], {"standard_name": "surface_air_pressure"}),
            },
            coords={"sigma": ref.sigma, "lat": ref.lat, "lon": ref.lon},
        )
        with DryLBM.from_xarray(ds_xr, truncation=10) as m_xr:
            bs_xr = m_xr.get_basic_state()
            np.testing.assert_allclose(bs_xr["v"], bs["v"], rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(bs_xr["ps"], bs["ps"], rtol=1e-10, atol=1e-10)

        # NetCDF4 forcing with custom name + CF standard_name attribute
        nc_f = tmp_io_dir / "stdname_forcing.nc"
        vor_f = np.full((ref.nlev, ref.nlat, ref.nlon), 3.0e-10, dtype=np.float64)
        with netCDF4.Dataset(str(nc_f), "w", format="NETCDF4") as ds:
            ds.createDimension("sigma", ref.nlev)
            ds.createDimension("lat", ref.nlat)
            ds.createDimension("lon", ref.nlon)
            ds.createVariable("sigma", "f8", ("sigma",))[:] = ref.sigma
            ds.createVariable("lat", "f8", ("lat",))[:] = ref.lat
            ds.createVariable("lon", "f8", ("lon",))[:] = ref.lon
            v_f = ds.createVariable("my_vor_src", "f8", ("sigma", "lat", "lon"))
            v_f.standard_name = "tendency_of_atmosphere_relative_vorticity"
            v_f.units = "s-2"
            v_f[:] = vor_f

        forcing = ref.read_forcing(nc_f)
        np.testing.assert_allclose(forcing["forcing_vor"], vor_f)


def _write_cf_nc(
    path: Path,
    sigma: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    variables: dict[str, tuple[np.ndarray, dict[str, str]]],
) -> Path:
    """Create a NetCDF4 file on the given model grid with explicit per-variable CF attributes."""
    import netCDF4

    with netCDF4.Dataset(str(path), "w", format="NETCDF4") as ds:
        ds.Conventions = "CF-1.8"
        ds.createDimension("sigma", len(sigma))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        ds.createVariable("sigma", "f8", ("sigma",))[:] = sigma
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        for name, (arr, attrs) in variables.items():
            dims = ("sigma", "lat", "lon") if arr.ndim == 3 else ("lat", "lon")
            var = ds.createVariable(name, "f8", dims)
            for k, v in attrs.items():
                setattr(var, k, v)
            var[:] = arr
    return path


def test_read_forcing_rejects_specific_humidity_q_with_incompatible_cf_metadata(
    tmp_io_dir: Path,
) -> None:
    """Reanalysis specific humidity `q` (kg kg-1) must never be inferred as forcing_T (K s-1)."""
    from openlbm import DryLBM

    with DryLBM(7, 5) as model:
        shape3 = (model.nlev, model.nlat, model.nlon)
        q_humidity = np.full(shape3, 0.01, dtype=np.float64)

        # Full CF metadata: standard_name="specific_humidity", units="kg kg-1"
        nc_full = _write_cf_nc(
            tmp_io_dir / "specific_humidity_full.nc",
            model.sigma,
            model.lat,
            model.lon,
            {"q": (q_humidity, {"standard_name": "specific_humidity", "units": "kg kg-1"})},
        )
        with pytest.raises(ValueError) as exc_full:
            model.read_forcing(nc_full)
        msg = str(exc_full.value)
        assert "specific_humidity" in msg
        assert "kg kg-1" in msg

        # Only standard_name="specific_humidity"
        nc_std = _write_cf_nc(
            tmp_io_dir / "specific_humidity_std_only.nc",
            model.sigma,
            model.lat,
            model.lon,
            {"q": (q_humidity, {"standard_name": "specific_humidity"})},
        )
        with pytest.raises(ValueError, match="specific_humidity"):
            model.read_forcing(nc_std)

        # Only units="kg kg-1"
        nc_units = _write_cf_nc(
            tmp_io_dir / "specific_humidity_units_only.nc",
            model.sigma,
            model.lat,
            model.lon,
            {"q": (q_humidity, {"units": "kg kg-1"})},
        )
        with pytest.raises(ValueError, match="kg kg-1"):
            model.read_forcing(nc_units)

        # When specific humidity `q` coexists with a real `forcing_T`, `q` is ignored (warned),
        # not treated as an ambiguous match for `forcing_T`.
        heating = np.full(shape3, 1.0 / 86400.0, dtype=np.float64)
        nc_mixed = _write_cf_nc(
            tmp_io_dir / "heating_plus_humidity.nc",
            model.sigma,
            model.lat,
            model.lon,
            {
                "forcing_T": (
                    heating,
                    {
                        "standard_name": "tendency_of_air_temperature_due_to_diabatic_heating",
                        "units": "K s-1",
                    },
                ),
                "q": (q_humidity, {"standard_name": "specific_humidity", "units": "kg kg-1"}),
            },
        )
        with pytest.warns(UserWarning, match="q"):
            resolved_forcing = model.read_forcing(nc_mixed)
        np.testing.assert_allclose(resolved_forcing["forcing_T"], heating)
        assert resolved_forcing["forcing_vor"] is None


def test_read_forcing_rejects_metadata_free_q_aliases(tmp_io_dir: Path) -> None:
    """Metadata-free q/Q/q1/Q1 (e.g. stripped reanalysis humidity) must be rejected."""
    from openlbm import DryLBM

    with DryLBM(7, 5) as model:
        shape3 = (model.nlev, model.nlat, model.nlon)
        q_humidity = np.full(shape3, 0.01, dtype=np.float64)

        for var_name in ("q", "Q", "q1", "Q1"):
            nc_bare = _write_cf_nc(
                tmp_io_dir / f"metadata_free_{var_name}.nc",
                model.sigma,
                model.lat,
                model.lon,
                {var_name: (q_humidity, {})},
            )
            with pytest.raises(ValueError) as exc_info:
                model.read_forcing(nc_bare)
            msg = str(exc_info.value)
            assert var_name in msg
            assert "K s-1" in msg

        # Non-CF free-form long_name alone is not positive CF tendency metadata/units
        nc_long_only = _write_cf_nc(
            tmp_io_dir / "q_long_name_only.nc",
            model.sigma,
            model.lat,
            model.lon,
            {"q": (q_humidity, {"long_name": "diabatic heating"})},
        )
        with pytest.raises(ValueError, match="requires explicit CF tendency"):
            model.read_forcing(nc_long_only)

        # Metadata-free q coexisting with forcing_T is ignored (warned), not ambiguous
        heating = np.full(shape3, 1.0 / 86400.0, dtype=np.float64)
        nc_mixed_bare = _write_cf_nc(
            tmp_io_dir / "forcing_T_plus_bare_q.nc",
            model.sigma,
            model.lat,
            model.lon,
            {
                "forcing_T": (heating, {"units": "K s-1"}),
                "q": (q_humidity, {}),
            },
        )
        with pytest.warns(UserWarning, match="q"):
            resolved = model.read_forcing(nc_mixed_bare)
        np.testing.assert_allclose(resolved["forcing_T"], heating)


def test_read_forcing_legacy_bare_names_require_valid_tendency_metadata(
    tmp_io_dir: Path,
) -> None:
    """Legacy bare T/vor/div/ps require migration to forcing_* or valid CF tendency metadata."""
    from openlbm import DryLBM

    with DryLBM(7, 5) as model:
        shape3 = (model.nlev, model.nlat, model.nlon)
        shape2 = (model.nlat, model.nlon)
        t_tend = np.full(shape3, 2.0 / 86400.0, dtype=np.float64)
        vor_tend = np.full(shape3, 1.5e-10, dtype=np.float64)
        div_tend = np.full(shape3, -2.5e-10, dtype=np.float64)
        ps_tend = np.full(shape2, 0.25, dtype=np.float64)

        # 1. Bare metadata-free T/vor/div/ps are rejected with migration guidance
        for var_name, expected_target, arr in (
            ("T", "forcing_T", t_tend),
            ("vor", "forcing_vor", vor_tend),
            ("div", "forcing_div", div_tend),
            ("ps", "forcing_ps", ps_tend),
        ):
            nc_bare = _write_cf_nc(
                tmp_io_dir / f"legacy_bare_{var_name}.nc",
                model.sigma,
                model.lat,
                model.lon,
                {var_name: (arr, {})},
            )
            with pytest.raises(ValueError) as exc_info:
                model.read_forcing(nc_bare)
            msg = str(exc_info.value)
            assert "Migration note" in msg
            assert expected_target in msg

        # 2. Bare T/vor/div/ps WITH genuinely valid CF tendency metadata & SI units resolve cleanly
        nc_valid_tend = _write_cf_nc(
            tmp_io_dir / "legacy_bare_with_valid_tendency_metadata.nc",
            model.sigma,
            model.lat,
            model.lon,
            {
                "T": (
                    t_tend,
                    {
                        "standard_name": "tendency_of_air_temperature_due_to_diabatic_heating",
                        "units": "K s-1",
                    },
                ),
                "vor": (
                    vor_tend,
                    {
                        "standard_name": "tendency_of_atmosphere_relative_vorticity",
                        "units": "s-2",
                    },
                ),
                "div": (
                    div_tend,
                    {
                        "standard_name": "tendency_of_divergence_of_wind",
                        "units": "s-2",
                    },
                ),
                "ps": (
                    ps_tend,
                    {
                        "standard_name": "tendency_of_surface_air_pressure",
                        "units": "Pa s-1",
                    },
                ),
            },
        )
        forcing = model.read_forcing(nc_valid_tend)
        np.testing.assert_allclose(forcing["forcing_T"], t_tend)
        np.testing.assert_allclose(forcing["forcing_vor"], vor_tend)
        np.testing.assert_allclose(forcing["forcing_div"], div_tend)
        np.testing.assert_allclose(forcing["forcing_ps"], ps_tend)

        # 3. Valid tendency standard_name with non-SI or state units is still rejected
        nc_bad_units = _write_cf_nc(
            tmp_io_dir / "legacy_bare_bad_tendency_units.nc",
            model.sigma,
            model.lat,
            model.lon,
            {
                "T": (
                    t_tend,
                    {
                        "standard_name": "tendency_of_air_temperature_due_to_diabatic_heating",
                        "units": "K day-1",
                    },
                )
            },
        )
        with pytest.raises(ValueError, match="K day-1"):
            model.read_forcing(nc_bad_units)


def test_read_forcing_rejects_state_fields_and_non_tendency_units(tmp_io_dir: Path) -> None:
    """State variables (air_temperature, relative_vorticity, divergence, ps) are rejected as forcing."""
    from openlbm import DryLBM

    with DryLBM(7, 5) as model:
        shape3 = (model.nlev, model.nlat, model.nlon)
        shape2 = (model.nlat, model.nlon)

        state_cases = [
            (
                "air_temperature_state.nc",
                "air_temperature",
                np.full(shape3, 270.0, dtype=np.float64),
                {"standard_name": "air_temperature", "units": "K"},
            ),
            (
                "T_state.nc",
                "T",
                np.full(shape3, 270.0, dtype=np.float64),
                {"standard_name": "air_temperature", "units": "K"},
            ),
            (
                "relative_vorticity_state.nc",
                "relative_vorticity",
                np.full(shape3, 1.0e-5, dtype=np.float64),
                {"standard_name": "atmosphere_relative_vorticity", "units": "s-1"},
            ),
            (
                "vor_state.nc",
                "vor",
                np.full(shape3, 1.0e-5, dtype=np.float64),
                {"standard_name": "atmosphere_relative_vorticity", "units": "s-1"},
            ),
            (
                "divergence_state.nc",
                "divergence",
                np.full(shape3, 1.0e-6, dtype=np.float64),
                {"standard_name": "divergence_of_wind", "units": "s-1"},
            ),
            (
                "surface_air_pressure_state.nc",
                "surface_air_pressure",
                np.full(shape2, 101325.0, dtype=np.float64),
                {"standard_name": "surface_air_pressure", "units": "Pa"},
            ),
            (
                "heating_wrong_units_K.nc",
                "heating",
                np.full(shape3, 2.0, dtype=np.float64),
                {"units": "K"},
            ),
            (
                "heating_wrong_units_K_per_day.nc",
                "heating_rate",
                np.full(shape3, 2.0, dtype=np.float64),
                {
                    "standard_name": "tendency_of_air_temperature_due_to_diabatic_heating",
                    "units": "K day-1",
                },
            ),
        ]

        for filename, var_name, arr, attrs in state_cases:
            nc_path = _write_cf_nc(
                tmp_io_dir / filename,
                model.sigma,
                model.lat,
                model.lon,
                {var_name: (arr, attrs)},
            )
            with pytest.raises(ValueError, match="No recognized forcing variables"):
                model.read_forcing(nc_path)

        # Symmetry check: a temperature tendency (K s-1) must not load as a basic-state T (K).
        nc_tendency_as_bs = _write_cf_nc(
            tmp_io_dir / "tendency_as_basic_state.nc",
            model.sigma,
            model.lat,
            model.lon,
            {
                "T": (
                    np.full(shape3, 1.0e-5, dtype=np.float64),
                    {
                        "standard_name": "tendency_of_air_temperature_due_to_diabatic_heating",
                        "units": "K s-1",
                    },
                )
            },
        )
        with pytest.raises(ValueError, match="incompatible CF metadata"):
            DryLBM.from_netcdf(nc_tendency_as_bs, truncation=7)


def test_read_forcing_accepts_unambiguous_heating_rate(tmp_io_dir: Path) -> None:
    """Unambiguous heating-rate variables with CF tendency metadata (K s-1) resolve to forcing_T."""
    from openlbm import DryLBM

    with DryLBM(7, 5) as model:
        shape3 = (model.nlev, model.nlat, model.nlon)
        heating_k_per_s = np.full(shape3, 2.0 / 86400.0, dtype=np.float64)

        # 1. Explicit heating_rate variable with CF standard_name and K s-1 units
        nc_heating = _write_cf_nc(
            tmp_io_dir / "unambiguous_heating_rate.nc",
            model.sigma,
            model.lat,
            model.lon,
            {
                "heating_rate": (
                    heating_k_per_s,
                    {
                        "standard_name": "tendency_of_air_temperature_due_to_diabatic_heating",
                        "units": "K s-1",
                    },
                )
            },
        )
        forcing = model.read_forcing(nc_heating)
        np.testing.assert_allclose(forcing["forcing_T"], heating_k_per_s)
        assert forcing["forcing_vor"] is None
        assert forcing["forcing_div"] is None
        assert forcing["forcing_ps"] is None

        # 2. Variables named q/Q/Q1 with positive CF tendency metadata or SI units are accepted
        for idx, (var_name, attrs) in enumerate(
            [
                (
                    "q",
                    {
                        "standard_name": "tendency_of_air_temperature_due_to_diabatic_heating",
                        "units": "K/s",
                    },
                ),
                ("Q", {"units": "K s-1"}),
                (
                    "q",
                    {"standard_name": "tendency_of_air_temperature_due_to_diabatic_heating"},
                ),
                ("Q1", {"units": "K s^-1"}),
            ]
        ):
            nc_q_heating = _write_cf_nc(
                tmp_io_dir / f"q_heating_rate_{idx}.nc",
                model.sigma,
                model.lat,
                model.lon,
                {var_name: (heating_k_per_s, attrs)},
            )
            forcing_q = model.read_forcing(nc_q_heating)
            np.testing.assert_allclose(forcing_q["forcing_T"], heating_k_per_s)

        # 3. Custom variable name resolved purely via CF tendency_of_air_temperature_* standard_name
        nc_rad = _write_cf_nc(
            tmp_io_dir / "radiative_heating_rate.nc",
            model.sigma,
            model.lat,
            model.lon,
            {
                "dTdt_rad": (
                    heating_k_per_s,
                    {
                        "standard_name": "tendency_of_air_temperature_due_to_radiative_heating",
                        "units": "K s^-1",
                    },
                )
            },
        )
        forcing_rad = model.read_forcing(nc_rad)
        np.testing.assert_allclose(forcing_rad["forcing_T"], heating_k_per_s)


def test_ambiguous_role_matching_raises_value_error(tmp_io_dir: Path) -> None:
    """Multiple variables matching the same canonical role raise ValueError."""
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=5) as ref:
        arr = np.full((ref.nlev, ref.nlat, ref.nlon), 250.0, dtype=np.float64)

        # Basic state with both T and air_temperature
        nc_bs = tmp_io_dir / "ambiguous_bs.nc"
        write_netcdf(
            nc_bs,
            {"T": arr, "air_temperature": arr + 1.0},
            sigma=ref.sigma,
            lat=ref.lat,
            lon=ref.lon,
        )
        with pytest.raises(ValueError, match="Ambiguous") as exc_info:
            DryLBM.from_netcdf(nc_bs, truncation=10)
        msg = str(exc_info.value)
        assert "T" in msg and "air_temperature" in msg

        # Forcing with both forcing_T and Q (with valid tendency units)
        nc_f = _write_cf_nc(
            tmp_io_dir / "ambiguous_forcing.nc",
            ref.sigma,
            ref.lat,
            ref.lon,
            {
                "forcing_T": (arr * 1e-7, {"units": "K s-1"}),
                "Q": (
                    arr * 2e-7,
                    {
                        "standard_name": "tendency_of_air_temperature_due_to_diabatic_heating",
                        "units": "K s-1",
                    },
                ),
            },
        )
        with pytest.raises(ValueError, match="Ambiguous") as exc_info_f:
            ref.read_forcing(nc_f)
        msg_f = str(exc_info_f.value)
        assert "forcing_T" in msg_f and "Q" in msg_f


def test_partial_match_emits_user_warning(tmp_io_dir: Path) -> None:
    """Loading recognized + unrecognized extra variables succeeds and emits UserWarning."""
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=5) as ref:
        shape3 = (ref.nlev, ref.nlat, ref.nlon)
        q_arr = np.full(shape3, 1.0e-5, dtype=np.float64)
        extra = np.ones(shape3, dtype=np.float64)

        nc_f = tmp_io_dir / "partial_forcing.nc"
        write_netcdf(
            nc_f,
            {"forcing_T": q_arr, "typo_var": extra},
            sigma=ref.sigma,
            lat=ref.lat,
            lon=ref.lon,
        )
        with pytest.warns(UserWarning, match="typo_var"):
            forcing = ref.read_forcing(nc_f)
        np.testing.assert_allclose(forcing["forcing_T"], q_arr)

        nc_bs = tmp_io_dir / "partial_bs.nc"
        write_netcdf(
            nc_bs,
            {"u_wind": extra * 5.0, "extra_meta": extra},
            sigma=ref.sigma,
            lat=ref.lat,
            lon=ref.lon,
        )
        with pytest.warns(UserWarning, match="extra_meta"):
            with DryLBM.from_netcdf(nc_bs, truncation=10) as loaded:
                np.testing.assert_allclose(loaded.get_basic_state()["u"], extra * 5.0)


def test_cli_solve_and_integrate_fail_fast_on_unrecognized_variables(
    tmp_io_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """openlbm solve and integrate exit non-zero and write no output on invalid files."""
    from conftest import make_gill_heating
    from openlbm import DryLBM
    from openlbm.cli import main as cli_main

    with DryLBM(truncation=10, nlev=5) as model:
        shape3 = (model.nlev, model.nlat, model.nlon)
        bad_forcing = tmp_io_dir / "bad_forcing.nc"
        write_netcdf(
            bad_forcing,
            {"temp_heating_unknown": np.ones(shape3, dtype=np.float64)},
            sigma=model.sigma,
            lat=model.lat,
            lon=model.lon,
        )

        good_forcing = _write_cf_nc(
            tmp_io_dir / "good_forcing_Q.nc",
            model.sigma,
            model.lat,
            model.lon,
            {
                "Q": (
                    make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0),
                    {
                        "standard_name": "tendency_of_air_temperature_due_to_diabatic_heating",
                        "units": "K s-1",
                    },
                )
            },
        )

        bare_q_forcing = _write_cf_nc(
            tmp_io_dir / "bare_q_forcing.nc",
            model.sigma,
            model.lat,
            model.lon,
            {"q": (np.full(shape3, 0.01, dtype=np.float64), {})},
        )

        bad_bs = tmp_io_dir / "bad_bs.nc"
        write_netcdf(
            bad_bs,
            {"unknown_bs_var": np.ones(shape3, dtype=np.float64)},
            sigma=model.sigma,
            lat=model.lat,
            lon=model.lon,
        )

    # solve with unrecognized forcing -> non-zero exit, no output file, error on stderr
    out_solve_bad = tmp_io_dir / "should_not_exist_solve.nc"
    rc = cli_main(
        [
            "solve",
            "-T",
            "10",
            "-L",
            "5",
            "--forcing",
            str(bad_forcing),
            "--output",
            str(out_solve_bad),
        ]
    )
    captured = capsys.readouterr()
    assert rc != 0
    assert not out_solve_bad.exists()
    assert "temp_heating_unknown" in captured.err

    # integrate with unrecognized forcing -> non-zero exit, no output file, error on stderr
    out_int_bad = tmp_io_dir / "should_not_exist_int.nc"
    rc_int = cli_main(
        [
            "integrate",
            "-T",
            "10",
            "-L",
            "5",
            "--forcing",
            str(bad_forcing),
            "--output",
            str(out_int_bad),
            "--nsteps",
            "2",
        ]
    )
    captured_int = capsys.readouterr()
    assert rc_int != 0
    assert not out_int_bad.exists()
    assert "temp_heating_unknown" in captured_int.err

    # solve with unrecognized basic state -> non-zero exit, no output file, error on stderr
    # Omit -L when providing --basic-state so vertical levels come from the file
    # and validation actually reaches unknown_bs_var.
    out_bs_bad = tmp_io_dir / "should_not_exist_bs.nc"
    rc_bs = cli_main(
        [
            "solve",
            "-T",
            "10",
            "--basic-state",
            str(bad_bs),
            "--forcing",
            str(good_forcing),
            "--output",
            str(out_bs_bad),
        ]
    )
    captured_bs = capsys.readouterr()
    assert rc_bs != 0
    assert not out_bs_bad.exists()
    assert "unknown_bs_var" in captured_bs.err

    # --debug must propagate ValueError instead of swallowing it in solve/integrate
    with pytest.raises(ValueError, match="temp_heating_unknown"):
        cli_main(
            [
                "--debug",
                "solve",
                "-T",
                "10",
                "-L",
                "5",
                "--forcing",
                str(bad_forcing),
                "--output",
                str(out_solve_bad),
            ]
        )
    assert not out_solve_bad.exists()

    with pytest.raises(ValueError, match="temp_heating_unknown"):
        cli_main(
            [
                "--debug",
                "integrate",
                "-T",
                "10",
                "-L",
                "5",
                "--forcing",
                str(bad_forcing),
                "--output",
                str(out_int_bad),
                "--nsteps",
                "2",
            ]
        )
    assert not out_int_bad.exists()

    with pytest.raises(ValueError, match="unknown_bs_var"):
        cli_main(
            [
                "--debug",
                "solve",
                "-T",
                "10",
                "--basic-state",
                str(bad_bs),
                "--forcing",
                str(good_forcing),
                "--output",
                str(out_bs_bad),
            ]
        )
    assert not out_bs_bad.exists()

    # solve with metadata-free q fails fast and writes no output file
    out_bare_q = tmp_io_dir / "should_not_exist_bare_q.nc"
    rc_bare_q = cli_main(
        [
            "solve",
            "-T",
            "10",
            "-L",
            "5",
            "--forcing",
            str(bare_q_forcing),
            "--output",
            str(out_bare_q),
        ]
    )
    captured_bare_q = capsys.readouterr()
    assert rc_bare_q != 0
    assert not out_bare_q.exists()
    assert "q" in captured_bare_q.err

    # solve with Q carrying valid CF tendency metadata succeeds and produces non-zero physical response
    out_q = tmp_io_dir / "response_Q.nc"
    rc_q = cli_main(
        [
            "solve",
            "-T",
            "10",
            "-L",
            "5",
            "--forcing",
            str(good_forcing),
            "--output",
            str(out_q),
        ]
    )
    assert rc_q == 0
    assert out_q.exists()
    res_data = read_netcdf(out_q)
    assert float(np.max(np.abs(res_data["fields"]["T"]))) > 0.0


def _write_rotated_pole_netcdf(
    path: Path,
    sigma: np.ndarray,
    nlat: int,
    nlon: int,
    *,
    include_T_and_ps: bool = False,
    include_2d_aux_latlon: bool = True,
) -> Path:
    """Write a CF-1.8 rotated-pole NetCDF4 file with grid-relative x_wind/y_wind."""
    import netCDF4

    nlev = len(sigma)
    rlat = np.linspace(-25.0, 25.0, nlat, dtype=np.float64)
    rlon = np.linspace(-40.0, 40.0, nlon, dtype=np.float64)
    # Synthetic 2D geographic auxiliary coordinates on the rotated grid
    rlon_2d, rlat_2d = np.meshgrid(rlon, rlat)
    lat_2d = 0.8 * rlat_2d + 0.2 * rlon_2d
    lon_2d = (0.8 * rlon_2d - 0.2 * rlat_2d) % 360.0

    with netCDF4.Dataset(str(path), "w", format="NETCDF4") as ds:
        ds.Conventions = "CF-1.8"
        ds.createDimension("sigma", nlev)
        ds.createDimension("rlat", nlat)
        ds.createDimension("rlon", nlon)

        v_s = ds.createVariable("sigma", "f8", ("sigma",))
        v_s[:] = sigma
        v_rlat = ds.createVariable("rlat", "f8", ("rlat",))
        v_rlat.standard_name = "grid_latitude"
        v_rlat.units = "degrees"
        v_rlat.axis = "Y"
        v_rlat[:] = rlat
        v_rlon = ds.createVariable("rlon", "f8", ("rlon",))
        v_rlon.standard_name = "grid_longitude"
        v_rlon.units = "degrees"
        v_rlon.axis = "X"
        v_rlon[:] = rlon

        v_gm = ds.createVariable("rotated_pole", "i4")
        v_gm.grid_mapping_name = "rotated_latitude_longitude"
        v_gm.grid_north_pole_latitude = 39.25
        v_gm.grid_north_pole_longitude = -162.0

        if include_2d_aux_latlon:
            v_lat = ds.createVariable("lat", "f8", ("rlat", "rlon"))
            v_lat.standard_name = "latitude"
            v_lat.units = "degrees_north"
            v_lat[:] = lat_2d
            v_lon = ds.createVariable("lon", "f8", ("rlat", "rlon"))
            v_lon.standard_name = "longitude"
            v_lon.units = "degrees_east"
            v_lon[:] = lon_2d

        v_u = ds.createVariable("u", "f8", ("sigma", "rlat", "rlon"))
        v_u.standard_name = "x_wind"
        v_u.units = "m s-1"
        v_u.grid_mapping = "rotated_pole"
        if include_2d_aux_latlon:
            v_u.coordinates = "lat lon"
        v_u[:] = np.full((nlev, nlat, nlon), 12.0, dtype=np.float64)

        v_v = ds.createVariable("v", "f8", ("sigma", "rlat", "rlon"))
        v_v.standard_name = "y_wind"
        v_v.units = "m s-1"
        v_v.grid_mapping = "rotated_pole"
        if include_2d_aux_latlon:
            v_v.coordinates = "lat lon"
        v_v[:] = np.full((nlev, nlat, nlon), -4.0, dtype=np.float64)

        if include_T_and_ps:
            v_T = ds.createVariable("T", "f8", ("sigma", "rlat", "rlon"))
            v_T.standard_name = "air_temperature"
            v_T.units = "K"
            v_T.grid_mapping = "rotated_pole"
            v_T[:] = np.full((nlev, nlat, nlon), 260.0, dtype=np.float64)

            v_ps = ds.createVariable("ps", "f8", ("rlat", "rlon"))
            v_ps.standard_name = "surface_air_pressure"
            v_ps.units = "Pa"
            v_ps.grid_mapping = "rotated_pole"
            v_ps[:] = np.full((nlat, nlon), 101325.0, dtype=np.float64)

    return path


def test_rotated_grid_x_wind_y_wind_rejected_with_rotate_regrid_diagnostic(
    tmp_io_dir: Path,
) -> None:
    """Grid-relative CF x_wind/y_wind and 2D rotated-pole lat/lon are rejected with rotate/regrid diagnostics."""
    from conftest import make_zonal_basic_state
    from openlbm import DryLBM
    from openlbm.io import BASIC_STATE_ALIASES, read_netcdf, resolve_fields

    with DryLBM(truncation=7, nlev=5) as ref:
        # 1a. Rotated-pole NetCDF & xarray with 2D auxiliary lat/lon: rejected at
        # coordinate rank validation with an actionable regrid/rotate diagnostic.
        rot_2d_nc = _write_rotated_pole_netcdf(
            tmp_io_dir / "rotated_2d_latlon.nc",
            ref.sigma,
            ref.nlat,
            ref.nlon,
            include_T_and_ps=True,
            include_2d_aux_latlon=True,
        )
        for loader in (read_netcdf, lambda p: DryLBM.from_netcdf(p, truncation=7)):
            with pytest.raises(ValueError) as exc_2d:
                loader(rot_2d_nc)
            msg_2d = str(exc_2d.value).lower()
            assert "must be 1d" in msg_2d
            assert "regrid" in msg_2d and "rotate" in msg_2d
            assert "eastward_wind" in msg_2d and "northward_wind" in msg_2d

        xr = pytest.importorskip("xarray")
        from openlbm.io import from_xarray

        ds_2d_latlon = xr.Dataset(
            coords={
                "lat": (("rlat", "rlon"), np.zeros((ref.nlat, ref.nlon))),
                "lon": (("rlat", "rlon"), np.zeros((ref.nlat, ref.nlon))),
            }
        )
        for xr_loader in (from_xarray, lambda ds: DryLBM.from_xarray(ds, truncation=7)):
            with pytest.raises(ValueError) as exc_xr_2d:
                xr_loader(ds_2d_latlon)
            msg_xr_2d = str(exc_xr_2d.value).lower()
            assert "must be 1d" in msg_xr_2d
            assert "regrid" in msg_xr_2d and "rotate" in msg_xr_2d

        # 1b. Rotated-pole NetCDF without 2D lat/lon (1D rlat/rlon only) with x_wind/y_wind:
        # reaches resolve_fields and fails fast with x_wind/y_wind rotate/regrid diagnostic.
        rot_nc = _write_rotated_pole_netcdf(
            tmp_io_dir / "rotated_winds_only.nc",
            ref.sigma,
            ref.nlat,
            ref.nlon,
            include_T_and_ps=False,
            include_2d_aux_latlon=False,
        )
        with pytest.raises(ValueError) as exc_info:
            DryLBM.from_netcdf(rot_nc, truncation=7)
        msg = str(exc_info.value).lower()
        assert "x_wind" in msg and "y_wind" in msg
        assert "grid-relative" in msg
        assert "rotate" in msg and "regrid" in msg
        assert "eastward_wind" in msg and "northward_wind" in msg

        # 2. Rotated-pole NetCDF with x_wind/y_wind alongside valid T and ps (1D rlat/rlon):
        # must still fail fast rather than silently dropping winds.
        rot_full_nc = _write_rotated_pole_netcdf(
            tmp_io_dir / "rotated_full_state.nc",
            ref.sigma,
            ref.nlat,
            ref.nlon,
            include_T_and_ps=True,
            include_2d_aux_latlon=False,
        )
        with pytest.raises(ValueError) as exc_full:
            DryLBM.from_netcdf(rot_full_nc, truncation=7)
        msg_full = str(exc_full.value).lower()
        assert "x_wind" in msg_full and "y_wind" in msg_full
        assert "rotate" in msg_full and "regrid" in msg_full

        # 3. Rotated-pole xarray.Dataset with non-canonical variable names relying on
        # CF standard_name fallback (u_rot -> x_wind, v_rot -> y_wind)
        xr = pytest.importorskip("xarray")
        shape3 = (ref.nlev, ref.nlat, ref.nlon)
        ds_rot = xr.Dataset(
            data_vars={
                "u_rot": (
                    ("sigma", "rlat", "rlon"),
                    np.full(shape3, 10.0),
                    {
                        "standard_name": "x_wind",
                        "units": "m s-1",
                        "grid_mapping": "rotated_pole",
                    },
                ),
                "v_rot": (
                    ("sigma", "rlat", "rlon"),
                    np.full(shape3, 3.0),
                    {
                        "standard_name": "y_wind",
                        "units": "m s-1",
                        "grid_mapping": "rotated_pole",
                    },
                ),
            },
            coords={
                "sigma": ("sigma", ref.sigma),
                "rlat": ("rlat", np.linspace(-25.0, 25.0, ref.nlat)),
                "rlon": ("rlon", np.linspace(-40.0, 40.0, ref.nlon)),
            },
        )
        with pytest.raises(ValueError) as exc_xr:
            DryLBM.from_xarray(ds_rot, truncation=7)
        msg_xr = str(exc_xr.value).lower()
        assert "x_wind" in msg_xr and "y_wind" in msg_xr
        assert "rotate" in msg_xr and "regrid" in msg_xr

        # 4. Bare x_wind/y_wind variable names without CF attributes also rejected with diagnostic
        with pytest.raises(ValueError) as exc_bare:
            resolve_fields(
                {"x_wind": np.zeros(shape3), "y_wind": np.zeros(shape3)},
                BASIC_STATE_ALIASES,
                kind="basic-state",
            )
        msg_bare = str(exc_bare.value).lower()
        assert "x_wind" in msg_bare and "y_wind" in msg_bare
        assert "rotate" in msg_bare and "regrid" in msg_bare

        # 5. Geographic eastward_wind/northward_wind on a regular lat/lon grid succeeds,
        # and an extra grid-relative variable is ignored with a warning when geographic u exists.
        bs = make_zonal_basic_state(ref.lat, ref.lon, ref.sigma)
        ds_geo = xr.Dataset(
            data_vars={
                "u_geo": (
                    ("sigma", "lat", "lon"),
                    bs["u"],
                    {"standard_name": "eastward_wind", "units": "m s-1"},
                ),
                "v_geo": (
                    ("sigma", "lat", "lon"),
                    bs["v"],
                    {"standard_name": "northward_wind", "units": "m s-1"},
                ),
                "u_grid": (
                    ("sigma", "lat", "lon"),
                    np.zeros_like(bs["u"]),
                    {"standard_name": "x_wind", "units": "m s-1"},
                ),
            },
            coords={"sigma": ref.sigma, "lat": ref.lat, "lon": ref.lon},
        )
        with pytest.warns(UserWarning, match="u_grid"):
            with DryLBM.from_xarray(ds_geo, truncation=7) as loaded:
                bs_loaded = loaded.get_basic_state()
                np.testing.assert_allclose(bs_loaded["u"], bs["u"], rtol=1e-10, atol=1e-10)
                np.testing.assert_allclose(bs_loaded["v"], bs["v"], rtol=1e-10, atol=1e-10)


def test_fallback_coordinates_netcdf(tmp_io_dir: Path) -> None:
    """Verify write_netcdf applies S->N Gaussian fallback for even nlat>=2 and preserves hemispheres."""
    import netCDF4
    from openlbm import DryLBM

    for nlev, nlat, nlon, trunc in ((4, 8, 16, 4), (2, 2, 4, 1)):
        expected_sigma = np.linspace(0.05, 0.95, nlev)
        mu, _ = np.polynomial.legendre.leggauss(nlat)
        expected_lat_sn = np.rad2deg(np.arcsin(mu))  # South-to-North
        expected_lon = np.linspace(0.0, 360.0 * (1.0 - 1.0 / nlon), nlon)

        # Asymmetric hemisphere field in S->N order (row 0 = South < 0, row -1 = North > 0)
        lat_profile = np.linspace(-10.0, 20.0, nlat, dtype=np.float64)
        T_sn = np.broadcast_to(
            260.0 + lat_profile[None, :, None] + np.arange(nlev)[:, None, None],
            (nlev, nlat, nlon),
        ).copy()
        u_sn = np.broadcast_to(lat_profile[None, :, None], (nlev, nlat, nlon)).copy()
        ps_sn = np.broadcast_to(101325.0 + 100.0 * lat_profile[:, None], (nlat, nlon)).copy()

        nc_path = tmp_io_dir / f"fallback_nlat_{nlat}.nc"
        write_netcdf(nc_path, {"u": u_sn, "T": T_sn, "ps": ps_sn}, sigma=expected_sigma)
        nc_data = read_netcdf(nc_path)
        np.testing.assert_allclose(nc_data["sigma"], expected_sigma, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(nc_data["lat"], expected_lat_sn, rtol=1e-12, atol=1e-12)
        assert float(nc_data["lat"][0]) < 0.0 < float(nc_data["lat"][-1])
        np.testing.assert_allclose(nc_data["lon"], expected_lon, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(nc_data["fields"]["T"], T_sn, rtol=1e-12, atol=1e-12)

        # Writer-to-model round-trip preserves NH/SH placement without flipping latitude
        with DryLBM.from_netcdf(nc_path, truncation=trunc) as loaded:
            np.testing.assert_allclose(loaded.lat, expected_lat_sn, rtol=1e-12, atol=1e-12)
            bs = loaded.get_basic_state()
            # Sigma was ascending [0.05..0.95] -> flipped to descending; lat is already S->N
            np.testing.assert_allclose(bs["T"], T_sn[::-1, :, :], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(bs["u"], u_sn[::-1, :, :], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(bs["ps"], ps_sn, rtol=1e-12, atol=1e-12)
            # Northernmost row in model (loaded.lat > 0) has the NH (+20) value, southernmost has SH (-10)
            assert float(bs["u"][0, -1, 0]) == pytest.approx(20.0)
            assert float(bs["u"][0, 0, 0]) == pytest.approx(-10.0)

        if nlat == 8:
            with netCDF4.Dataset(str(nc_path), "r") as ds:
                assert ds.variables["sigma"].standard_name == "atmosphere_sigma_coordinate"
                assert ds.variables["sigma"].positive == "down"
                assert ds.variables["lat"].units == "degrees_north"
                assert ds.variables["lon"].units == "degrees_east"
                assert ds.variables["u"].standard_name == FIELD_META["u"]["standard_name"]
                assert ds.variables["ps"].units == FIELD_META["ps"]["units"]

    # Odd nlat uses uniform cell-centered South-to-North fallback
    for fallback_nlat in (1, 3, 5):
        fb_fields = {"ps": np.zeros((fallback_nlat, 4), dtype=np.float64)}
        fb_path = tmp_io_dir / f"fallback_odd_nlat_{fallback_nlat}.nc"
        write_netcdf(fb_path, fb_fields)
        fb_data = read_netcdf(fb_path)
        expected_uniform = np.linspace(
            -90.0 + 90.0 / fallback_nlat, 90.0 - 90.0 / fallback_nlat, fallback_nlat
        )
        np.testing.assert_allclose(fb_data["lat"], expected_uniform, rtol=1e-12, atol=1e-12)


@pytest.mark.grib
def test_fallback_coordinates_grib(tmp_io_dir: Path) -> None:
    """Verify write_grib applies S->N Gaussian fallback for even nlat>=2 (including N=1) and preserves hemispheres."""
    import eccodes as ec
    from openlbm import DryLBM

    for nlev, nlat, nlon, trunc in ((4, 8, 16, 4), (2, 2, 4, 1)):
        expected_sigma = np.linspace(0.05, 0.95, nlev)
        mu, _ = np.polynomial.legendre.leggauss(nlat)
        expected_lat_sn = np.rad2deg(np.arcsin(mu))  # South-to-North
        expected_lon = np.linspace(0.0, 360.0 * (1.0 - 1.0 / nlon), nlon)

        # Asymmetric hemisphere field in S->N order (row 0 = South < 0, row -1 = North > 0)
        lat_profile = np.linspace(-10.0, 20.0, nlat, dtype=np.float64)
        T_sn = np.broadcast_to(
            260.0 + lat_profile[None, :, None] + np.arange(nlev)[:, None, None],
            (nlev, nlat, nlon),
        ).copy()
        u_sn = np.broadcast_to(lat_profile[None, :, None], (nlev, nlat, nlon)).copy()
        ps_sn = np.broadcast_to(101325.0 + 100.0 * lat_profile[:, None], (nlat, nlon)).copy()

        grib_path = tmp_io_dir / f"fallback_nlat_{nlat}.grib2"
        write_grib(grib_path, {"u": u_sn, "T": T_sn, "ps": ps_sn}, sigma=expected_sigma)

        # Verify GRIB2 encodes regular_gg with N = nlat // 2 and jScansPositively == 1
        with open(grib_path, "rb") as fin:
            h = ec.codes_grib_new_from_file(fin)
            assert h is not None
            try:
                assert ec.codes_get_string(h, "gridType") == "regular_gg"
                assert ec.codes_get_long(h, "N") == nlat // 2
                assert ec.codes_get_long(h, "jScansPositively") == 1
            finally:
                ec.codes_release(h)

        grib_data = read_grib(grib_path)
        np.testing.assert_allclose(grib_data["sigma"], expected_sigma, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(grib_data["lat"], expected_lat_sn, rtol=1e-4, atol=1e-3)
        assert float(grib_data["lat"][0]) < 0.0 < float(grib_data["lat"][-1])
        np.testing.assert_allclose(grib_data["lon"], expected_lon, rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(grib_data["fields"]["T"], T_sn, rtol=1e-4, atol=1e-3)

        # Writer-to-model round-trip preserves NH/SH placement without flipping latitude
        with DryLBM.from_grib(grib_path, truncation=trunc) as loaded:
            np.testing.assert_allclose(loaded.lat, expected_lat_sn, rtol=1e-12, atol=1e-12)
            bs = loaded.get_basic_state()
            np.testing.assert_allclose(bs["T"], T_sn[::-1, :, :], rtol=1e-4, atol=1e-3)
            np.testing.assert_allclose(bs["u"], u_sn[::-1, :, :], rtol=1e-4, atol=1e-3)
            np.testing.assert_allclose(bs["ps"], ps_sn, rtol=1e-4, atol=1e-2)
            assert float(bs["u"][0, -1, 0]) == pytest.approx(20.0, abs=1e-3)
            assert float(bs["u"][0, 0, 0]) == pytest.approx(-10.0, abs=1e-3)

    # Odd nlat uses uniform cell-centered South-to-North fallback (nlat==1 stays [0.0], jScansPositively==0)
    for fallback_nlat in (1, 3, 5):
        fb_fields = {"ps": np.full((fallback_nlat, 4), 101325.0, dtype=np.float64)}
        fb_path = tmp_io_dir / f"fallback_odd_nlat_{fallback_nlat}.grib2"
        write_grib(fb_path, fb_fields)
        with open(fb_path, "rb") as fin:
            h = ec.codes_grib_new_from_file(fin)
            assert h is not None
            try:
                assert ec.codes_get_string(h, "gridType") == "regular_ll"
                expected_j_scan = 1 if fallback_nlat > 1 else 0
                assert ec.codes_get_long(h, "jScansPositively") == expected_j_scan
            finally:
                ec.codes_release(h)
        fb_data = read_grib(fb_path)
        expected_uniform = np.linspace(
            -90.0 + 90.0 / fallback_nlat, 90.0 - 90.0 / fallback_nlat, fallback_nlat
        )
        np.testing.assert_allclose(fb_data["lat"], expected_uniform, rtol=1e-4, atol=1e-3)


def test_drylbm_roundtrip_netcdf_omitted_lat_preserves_hemispheres(tmp_io_dir: Path) -> None:
    """Exporting DryLBM basic state and forcing via write_netcdf with lat=None preserves hemispheres."""
    from conftest import make_gill_heating
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=5) as ref:
        # Build an asymmetric NH/SH basic state on the model's S->N grid
        lat_rad = np.deg2rad(ref.lat)
        lon_rad = np.deg2rad(ref.lon)
        u_ref = np.broadcast_to(
            15.0 * np.sin(lat_rad)[None, :, None]
            + 5.0 * np.cos(lon_rad)[None, None, :]
            + ref.sigma[:, None, None],
            (ref.nlev, ref.nlat, ref.nlon),
        ).copy()
        v_ref = np.broadcast_to(
            3.0 * np.sin(lat_rad)[None, :, None] * np.sin(lon_rad)[None, None, :],
            (ref.nlev, ref.nlat, ref.nlon),
        ).copy()
        T_ref = np.broadcast_to(
            260.0 + 25.0 * np.sin(lat_rad)[None, :, None] + 20.0 * ref.sigma[:, None, None],
            (ref.nlev, ref.nlat, ref.nlon),
        ).copy()
        ps_ref = np.broadcast_to(
            101325.0 + 500.0 * np.sin(lat_rad)[:, None],
            (ref.nlat, ref.nlon),
        ).copy()
        ref.set_basic_state(u=u_ref, v=v_ref, T=T_ref, ps=ps_ref)
        bs_ref = ref.get_basic_state()

        # Off-equatorial Northern Hemisphere forcing peak
        q_ref = make_gill_heating(ref.lat, ref.lon, ref.sigma, lon0_deg=180.0, lat0_deg=25.0)
        ref_peak_lat = float(ref.lat[np.unravel_index(np.argmax(q_ref), q_ref.shape)[-2]])
        assert ref_peak_lat > 15.0

        bs_path = tmp_io_dir / "drylbm_bs_no_lat.nc"
        forcing_path = tmp_io_dir / "drylbm_forcing_no_lat.nc"
        write_netcdf(bs_path, bs_ref, sigma=ref.sigma)
        write_netcdf(forcing_path, {"forcing_T": q_ref}, sigma=ref.sigma)

        raw_bs = read_netcdf(bs_path)
        np.testing.assert_allclose(raw_bs["lat"], ref.lat, rtol=1e-12, atol=1e-12)

        with DryLBM.from_netcdf(bs_path, truncation=10) as loaded:
            bs_loaded = loaded.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                np.testing.assert_allclose(bs_loaded[key], bs_ref[key], rtol=1e-12, atol=1e-12)

            f_loaded = loaded.read_forcing(forcing_path)["forcing_T"]
            assert f_loaded is not None
            np.testing.assert_allclose(f_loaded, q_ref, rtol=1e-12, atol=1e-15)
            loaded_peak_lat = float(
                loaded.lat[np.unravel_index(np.argmax(f_loaded), f_loaded.shape)[-2]]
            )
            assert loaded_peak_lat == pytest.approx(ref_peak_lat)


@pytest.mark.grib
def test_drylbm_roundtrip_grib_omitted_lat_preserves_hemispheres(tmp_io_dir: Path) -> None:
    """Exporting DryLBM basic state and forcing via write_grib with lat=None preserves hemispheres."""
    import eccodes as ec
    from conftest import make_gill_heating
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=5) as ref:
        lat_rad = np.deg2rad(ref.lat)
        lon_rad = np.deg2rad(ref.lon)
        u_ref = np.broadcast_to(
            15.0 * np.sin(lat_rad)[None, :, None]
            + 5.0 * np.cos(lon_rad)[None, None, :]
            + ref.sigma[:, None, None],
            (ref.nlev, ref.nlat, ref.nlon),
        ).copy()
        v_ref = np.broadcast_to(
            3.0 * np.sin(lat_rad)[None, :, None] * np.sin(lon_rad)[None, None, :],
            (ref.nlev, ref.nlat, ref.nlon),
        ).copy()
        T_ref = np.broadcast_to(
            260.0 + 25.0 * np.sin(lat_rad)[None, :, None] + 20.0 * ref.sigma[:, None, None],
            (ref.nlev, ref.nlat, ref.nlon),
        ).copy()
        ps_ref = np.broadcast_to(
            101325.0 + 500.0 * np.sin(lat_rad)[:, None],
            (ref.nlat, ref.nlon),
        ).copy()
        ref.set_basic_state(u=u_ref, v=v_ref, T=T_ref, ps=ps_ref)
        bs_ref = ref.get_basic_state()

        q_ref = make_gill_heating(ref.lat, ref.lon, ref.sigma, lon0_deg=180.0, lat0_deg=25.0)
        ref_peak_lat = float(ref.lat[np.unravel_index(np.argmax(q_ref), q_ref.shape)[-2]])
        assert ref_peak_lat > 15.0

        bs_path = tmp_io_dir / "drylbm_bs_no_lat.grib2"
        forcing_path = tmp_io_dir / "drylbm_forcing_no_lat.grib2"
        write_grib(bs_path, bs_ref, sigma=ref.sigma, bits_per_value=24)
        write_grib(forcing_path, {"forcing_T": q_ref}, sigma=ref.sigma, bits_per_value=24)

        with open(bs_path, "rb") as fin:
            h = ec.codes_grib_new_from_file(fin)
            assert h is not None
            try:
                assert ec.codes_get_long(h, "jScansPositively") == 1
            finally:
                ec.codes_release(h)

        raw_bs = read_grib(bs_path)
        np.testing.assert_allclose(raw_bs["lat"], ref.lat, rtol=1e-4, atol=1e-3)

        with DryLBM.from_grib(bs_path, truncation=10) as loaded:
            bs_loaded = loaded.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                span = max(float(np.ptp(bs_ref[key])), 1.0)
                assert float(np.max(np.abs(bs_loaded[key] - bs_ref[key]))) / span < 1e-4

            f_loaded = loaded.read_forcing(forcing_path)["forcing_T"]
            assert f_loaded is not None
            span = max(float(np.ptp(q_ref)), 1e-15)
            assert float(np.max(np.abs(f_loaded - q_ref))) / span < 1e-5
            loaded_peak_lat = float(
                loaded.lat[np.unravel_index(np.argmax(f_loaded), f_loaded.shape)[-2]]
            )
            assert loaded_peak_lat == pytest.approx(ref_peak_lat)


def test_to_xarray_omits_none_coords_and_preserves_cf_attrs(tmp_io_dir: Path) -> None:
    """Verify to_xarray enforces 3D sigma, populates default 2D coords, and preserves var_attrs/attrs."""
    fields, sigma, lat, lon = _sample_fields(nlev=3, nlat=6, nlon=12)

    # 3D fields require explicit sigma, matching write_netcdf
    with pytest.raises(ValueError, match="3D fields need their sigma levels"):
        to_xarray(fields)

    # 2D fields without lat/lon receive the same default Gaussian lat and uniform lon as write_netcdf
    ds_2d_default = to_xarray({"ps": fields["ps"]})
    nc_2d_default = tmp_io_dir / "to_xarray_default_2d.nc"
    write_netcdf(nc_2d_default, {"ps": fields["ps"]})
    nc_2d_data = read_netcdf(nc_2d_default)
    assert "sigma" not in ds_2d_default.coords
    assert "lat" in ds_2d_default.coords
    assert "lon" in ds_2d_default.coords
    mu, _ = np.polynomial.legendre.leggauss(6)
    expected_lat_sn = np.rad2deg(np.arcsin(mu))
    np.testing.assert_allclose(ds_2d_default.coords["lat"].values, nc_2d_data["lat"])
    np.testing.assert_allclose(np.sort(ds_2d_default.coords["lat"].values), expected_lat_sn)
    np.testing.assert_allclose(
        ds_2d_default.coords["lon"].values, np.linspace(0.0, 360.0 * (1.0 - 1.0 / 12), 12)
    )
    assert ds_2d_default.coords["lat"].attrs["axis"] == "Y"
    assert ds_2d_default.coords["lon"].attrs["axis"] == "X"
    assert ds_2d_default["ps"].attrs["units"] == FIELD_META["ps"]["units"]

    # Compatible and incompatible var_attrs match write_netcdf behavior
    ds_with_coords = to_xarray(
        fields,
        sigma=sigma,
        lat=lat,
        lon=lon,
        var_attrs={
            "u": {"long_name": "custom zonal wind", "cell_methods": "time: mean"},
            "T": {"units": "degC", "long_name": "air temperature in Celsius"},
        },
    )
    assert ds_with_coords.coords["sigma"].attrs["positive"] == "down"
    assert ds_with_coords.coords["lat"].attrs["axis"] == "Y"
    assert ds_with_coords.coords["lon"].attrs["axis"] == "X"
    assert ds_with_coords["u"].attrs["standard_name"] == FIELD_META["u"]["standard_name"]
    assert ds_with_coords["u"].attrs["units"] == FIELD_META["u"]["units"]
    assert ds_with_coords["u"].attrs["long_name"] == "custom zonal wind"
    assert ds_with_coords["u"].attrs["cell_methods"] == "time: mean"
    assert ds_with_coords["T"].attrs["units"] == "degC"
    assert ds_with_coords["T"].attrs["long_name"] == "air temperature in Celsius"
    assert "standard_name" not in ds_with_coords["T"].attrs

    # DryLBM.to_xarray merges custom global attrs just like DryLBM.to_netcdf
    from openlbm import DryLBM

    with DryLBM(truncation=5, nlev=3) as model:
        ds_model = model.to_xarray(attrs={"experiment": "enso_parity", "run_id": 42})
        assert ds_model.attrs["experiment"] == "enso_parity"
        assert ds_model.attrs["run_id"] == 42
        assert ds_model.attrs["truncation"] == 5
        assert ds_model.attrs["Conventions"] == "CF-1.8"


def test_from_xarray_aliases_and_time_squeeze() -> None:
    """Verify from_xarray resolves coordinate aliases and squeezes singleton time."""
    xr = pytest.importorskip("xarray")

    nlev, nlat, nlon = 3, 6, 8
    fields, sigma, lat, lon = _sample_fields(nlev=nlev, nlat=nlat, nlon=nlon)
    ds = xr.Dataset(
        data_vars={
            "u": (("time", "lev", "latitude", "longitude"), fields["u"][None, ...]),
            "ps": (("time", "latitude", "longitude"), fields["ps"][None, ...]),
        },
        coords={
            "time": ("time", np.array([0.0])),
            "lev": ("lev", sigma),
            "latitude": ("latitude", lat),
            "longitude": ("longitude", lon),
        },
        attrs={"source": "alias_test"},
    )

    out = from_xarray(ds)
    np.testing.assert_allclose(out["sigma"], sigma)
    np.testing.assert_allclose(out["lat"], lat)
    np.testing.assert_allclose(out["lon"], lon)
    assert out["fields"]["u"].shape == (nlev, nlat, nlon)
    assert out["fields"]["ps"].shape == (nlat, nlon)
    assert out["fields"]["u"].flags["C_CONTIGUOUS"]
    assert out["fields"]["ps"].flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(out["fields"]["u"], fields["u"])
    np.testing.assert_allclose(out["fields"]["ps"], fields["ps"])
    assert out["attrs"]["source"] == "alias_test"


def test_read_netcdf_masked_values_aliases_and_time_squeeze(tmp_io_dir: Path) -> None:
    """Verify read_netcdf unmasks masked values to NaN, resolves aliases, and squeezes time."""
    import netCDF4

    nc_path = tmp_io_dir / "masked_alias.nc"
    nlev, nlat, nlon = 3, 4, 6
    sigma = np.array([0.2, 0.5, 0.8], dtype=np.float64)
    lat = np.linspace(60.0, -60.0, nlat, dtype=np.float64)
    lon = np.linspace(0.0, 300.0, nlon, dtype=np.float64)

    u_vals = np.arange(nlev * nlat * nlon, dtype=np.float64).reshape((1, nlev, nlat, nlon))
    ps_vals = np.full((1, nlat, nlon), 101000.0, dtype=np.float64)

    with netCDF4.Dataset(str(nc_path), "w", format="NETCDF4") as ds:
        ds.createDimension("time", 1)
        ds.createDimension("level", nlev)
        ds.createDimension("latitude", nlat)
        ds.createDimension("longitude", nlon)

        v_t = ds.createVariable("time", "f8", ("time",))
        v_t[:] = [0.0]
        v_lev = ds.createVariable("level", "f8", ("level",), fill_value=-999.0)
        v_lev[:] = np.ma.masked_array(sigma, mask=[False, True, False])
        v_lat = ds.createVariable("latitude", "f8", ("latitude",))
        v_lat[:] = lat
        v_lon = ds.createVariable("longitude", "f8", ("longitude",))
        v_lon[:] = lon

        v_u = ds.createVariable(
            "u", "f8", ("time", "level", "latitude", "longitude"), fill_value=-9999.0
        )
        u_mask = np.zeros_like(u_vals, dtype=bool)
        u_mask[0, 1, 2, 3] = True
        v_u[:] = np.ma.masked_array(u_vals, mask=u_mask)

        v_ps = ds.createVariable("ps", "f8", ("time", "latitude", "longitude"))
        v_ps[:] = ps_vals

    out = read_netcdf(nc_path)
    assert not np.ma.isMaskedArray(out["sigma"])
    assert np.isnan(out["sigma"][1])
    np.testing.assert_allclose(out["sigma"][[0, 2]], sigma[[0, 2]])
    np.testing.assert_allclose(out["lat"], lat)
    np.testing.assert_allclose(out["lon"], lon)

    u_out = out["fields"]["u"]
    assert not np.ma.isMaskedArray(u_out)
    assert u_out.shape == (nlev, nlat, nlon)
    assert np.isnan(u_out[1, 2, 3])
    assert out["fields"]["ps"].shape == (nlat, nlon)


def test_validate_and_infer_dims_errors() -> None:
    """Verify _validate_and_infer_dims reports dimension mismatches and invalid shapes."""
    u3d = np.zeros((3, 4, 5))
    ps2d = np.zeros((4, 5))

    assert _validate_and_infer_dims({"u": u3d, "ps": ps2d}, None, None, None) == (3, 4, 5)
    assert _validate_and_infer_dims({"ps": ps2d}, None, None, None) == (None, 4, 5)

    with pytest.raises(ValueError, match="Field 'u' has nlev=3, expected 4"):
        _validate_and_infer_dims({"u": u3d}, np.linspace(0.1, 0.9, 4), None, None)

    with pytest.raises(ValueError, match="Field 'u' has nlat=4, expected 6"):
        _validate_and_infer_dims({"u": u3d}, None, np.zeros(6), None)

    with pytest.raises(ValueError, match="Field 'u' has nlon=5, expected 8"):
        _validate_and_infer_dims({"u": u3d}, None, None, np.zeros(8))

    with pytest.raises(ValueError, match="Field 'ps' has nlat=7, expected 4"):
        _validate_and_infer_dims({"u": u3d, "ps": np.zeros((7, 5))}, None, None, None)

    with pytest.raises(ValueError, match="Field 'ps' has nlon=9, expected 5"):
        _validate_and_infer_dims({"u": u3d, "ps": np.zeros((4, 9))}, None, None, None)

    with pytest.raises(ValueError, match="Field 'bad' must be 2D or 3D"):
        _validate_and_infer_dims({"bad": np.zeros((2, 3, 4, 5))}, None, None, None)

    with pytest.raises(ValueError, match="Cannot infer horizontal grid dimensions"):
        _validate_and_infer_dims({}, None, None, None)


def test_is_grib_path_suffixes() -> None:
    """Verify shared GRIB suffix detection handles str/Path and case-insensitivity."""
    for name in ("a.grib", "b.grib2", "c.grb", "d.grb2", "E.GRIB2", "F.Grb"):
        assert is_grib_path(name) is True
        assert is_grib_path(Path(name)) is True
    for name in ("a.nc", "b.nc4", "c.txt", "no_suffix"):
        assert is_grib_path(name) is False
        assert is_grib_path(Path(name)) is False


def test_orientation_bidirectional_lat_and_selective_from_io_dict() -> None:
    """Verify _from_io_dict and orient_fields share bidirectional checks and skip unrelated fields."""
    from conftest import make_zonal_basic_state
    from openlbm import DryLBM

    class _NSLatDryLBM(DryLBM):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # Simulate a model whose latitude axis runs North-to-South
            self.lat = self.lat[::-1].copy()

    class _TouchGuard:
        """Raises if _from_io_dict tries to convert an unrelated field to float64."""

        def __array__(self, dtype=None, copy=None):
            raise AssertionError("Unrelated field in data['fields'] should not be converted")

    with DryLBM(truncation=10, nlev=5) as ref:
        bs = make_zonal_basic_state(ref.lat, ref.lon, ref.sigma)
        # Non-contiguous float32 views to verify contiguous float64 output
        data_sn_lat = {
            "fields": {
                "u": bs["u"].astype(np.float32)[::-1, :, :],  # sigma reversed (ascending)
                "v": bs["v"].astype(np.float32)[::-1, :, :],
                "T": bs["T"].astype(np.float32)[::-1, :, :],
                "ps": bs["ps"].astype(np.float32),
                "unrelated_extra": _TouchGuard(),
            },
            "sigma": ref.sigma[::-1].copy(),  # ascending sigma
            "lat": ref.lat.copy(),  # S->N lat (opposite to _NSLatDryLBM's N->S lat)
            "lon": ref.lon.copy(),
        }

        # 1. _from_io_dict on N->S model flips S->N input lat (bidirectional check) and ignores unrelated_extra
        with _NSLatDryLBM._from_io_dict(data_sn_lat, truncation=10) as m_ns:
            bs_loaded = m_ns.get_basic_state()
            for key in ("u", "v", "T"):
                np.testing.assert_allclose(
                    bs_loaded[key],
                    np.flip(bs[key], axis=1),
                    rtol=1e-5,
                    atol=1e-5,
                )
            np.testing.assert_allclose(
                bs_loaded["ps"],
                np.flip(bs["ps"], axis=0),
                rtol=1e-5,
                atol=1e-5,
            )

            # 2. orient_fields on the same model produces identical bidirectional flips & contiguous float64
            oriented = m_ns.orient_fields(
                {
                    "fields": {k: data_sn_lat["fields"][k] for k in ("u", "ps")},
                    "sigma": data_sn_lat["sigma"],
                    "lat": data_sn_lat["lat"],
                }
            )
            assert oriented["u"].dtype == np.float64 and oriented["u"].flags["C_CONTIGUOUS"]
            assert oriented["ps"].dtype == np.float64 and oriented["ps"].flags["C_CONTIGUOUS"]
            np.testing.assert_allclose(oriented["u"], bs_loaded["u"], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(oriented["ps"], bs_loaded["ps"], rtol=1e-12, atol=1e-12)

        # 3. Missing coordinates (sigma=None, lat=None) leave arrays unflipped but contiguous float64
        no_coord = ref.orient_fields(
            {
                "fields": {"u": bs["u"][:, ::-1, ::1], "ps": bs["ps"][::-1, :]},
                "sigma": None,
                "lat": None,
            }
        )
        assert no_coord["u"].flags["C_CONTIGUOUS"] and no_coord["u"].dtype == np.float64
        assert no_coord["ps"].flags["C_CONTIGUOUS"] and no_coord["ps"].dtype == np.float64
        np.testing.assert_array_equal(no_coord["u"], bs["u"][:, ::-1, :])
        np.testing.assert_array_equal(no_coord["ps"], bs["ps"][::-1, :])


class _StubEccodes:
    """Stub of the official eccodes methods used by the GRIB writer."""

    def __init__(
        self, *, payload: bytes = b"GRIB\x00\x00\x00\x02MOCK7777", fail_on_message: bool = False
    ) -> None:
        self.payload = payload
        self.fail_on_message = fail_on_message
        self.deleted_handles: list[int] = []

    def codes_grib_new_from_samples(self, _sample: str) -> int:
        return 1

    def codes_release(self, h: int) -> None:
        self.deleted_handles.append(h)

    def codes_set_string(self, _h: int, _key: str, _val: str) -> None:
        pass

    def codes_set_long(self, _h: int, _key: str, _val: int) -> None:
        pass

    def codes_set_double(self, _h: int, _key: str, _val: float) -> None:
        pass

    def codes_set_values(self, _h: int, _arr: np.ndarray) -> None:
        pass

    def codes_get_message(self, _h: int) -> bytes:
        if self.fail_on_message:
            raise RuntimeError("simulated GRIB2 encoding failure")
        return self.payload


def test_write_grib_does_not_follow_predictable_tmp_symlink(
    tmp_io_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """write_grib must use an exclusive randomized temp file and never follow .<name>.tmp symlinks."""
    stub = _StubEccodes()
    monkeypatch.setattr("openlbm.io._import_eccodes", lambda: stub)

    canary = tmp_io_dir / "canary.txt"
    canary.write_bytes(b"CANARY_ORIGINAL_CONTENT\n")
    out_path = tmp_io_dir / "out.grib2"
    preexisting_symlink = tmp_io_dir / f".{out_path.name}.tmp"
    _symlink_or_skip(canary, preexisting_symlink)

    written = write_grib(out_path, {"ps": np.zeros((4, 8), dtype=np.float64)})

    assert written == out_path
    assert canary.read_bytes() == b"CANARY_ORIGINAL_CONTENT\n"
    assert not out_path.is_symlink() and out_path.is_file()
    assert out_path.read_bytes() == stub.payload
    assert preexisting_symlink.is_symlink()
    assert stub.deleted_handles == [1]
    assert {p.name for p in tmp_io_dir.iterdir()} == {
        canary.name,
        out_path.name,
        preexisting_symlink.name,
    }


def test_write_grib_cleans_up_temp_file_on_error(
    tmp_io_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """write_grib removes its randomized temp file on failure without touching unrelated symlinks."""
    stub = _StubEccodes(fail_on_message=True)
    monkeypatch.setattr("openlbm.io._import_eccodes", lambda: stub)

    canary = tmp_io_dir / "canary.txt"
    canary.write_bytes(b"CANARY_ORIGINAL_CONTENT\n")
    out_path = tmp_io_dir / "out.grib2"
    preexisting_symlink = tmp_io_dir / f".{out_path.name}.tmp"
    _symlink_or_skip(canary, preexisting_symlink)

    with pytest.raises(RuntimeError, match="simulated GRIB2 encoding failure"):
        write_grib(out_path, {"ps": np.zeros((4, 8), dtype=np.float64)})

    assert not out_path.exists()
    assert canary.read_bytes() == b"CANARY_ORIGINAL_CONTENT\n"
    assert preexisting_symlink.is_symlink()
    assert stub.deleted_handles == [1]
    assert {p.name for p in tmp_io_dir.iterdir()} == {
        canary.name,
        preexisting_symlink.name,
    }


@pytest.mark.skipif(
    os.name == "nt",
    reason="POSIX umask permissions are not applicable on Windows",
)
@pytest.mark.parametrize(
    ("mask", "expected_mode"),
    [
        (0o022, 0o644),
        (0o002, 0o664),
        (0o027, 0o640),
        (0o077, 0o600),
    ],
)
def test_write_grib_preserves_umask_permissions(
    tmp_io_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    mask: int,
    expected_mode: int,
) -> None:
    """Normal new-file creation in write_grib honors the active process umask."""
    stub = _StubEccodes()
    monkeypatch.setattr("openlbm.io._import_eccodes", lambda: stub)

    out_path = tmp_io_dir / f"out_{mask:03o}.grib2"
    old_mask = os.umask(mask)
    try:
        written = write_grib(out_path, {"ps": np.zeros((4, 8), dtype=np.float64)})
    finally:
        os.umask(old_mask)

    assert written == out_path
    assert not out_path.is_symlink() and out_path.is_file()
    assert out_path.read_bytes() == stub.payload
    assert stat.S_IMODE(out_path.stat().st_mode) == expected_mode


@pytest.mark.skipif(
    os.name == "nt",
    reason="POSIX file mode permissions are not applicable on Windows",
)
@pytest.mark.parametrize("use_dir_fd", [True, False])
def test_write_grib_preserves_existing_private_regular_file_mode(
    tmp_io_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_dir_fd: bool,
) -> None:
    """Replacing an existing 0600 regular file must not widen its permissions under a 0022 umask."""
    if not use_dir_fd:
        monkeypatch.setattr("openlbm.io._supports_dir_fd", lambda: False)

    stub = _StubEccodes(payload=b"GRIB\x00\x00\x00\x02INIT7777")
    monkeypatch.setattr("openlbm.io._import_eccodes", lambda: stub)

    out_path = tmp_io_dir / f"private_{use_dir_fd}.grib2"
    write_grib(out_path, {"ps": np.ones((4, 8), dtype=np.float64)})
    os.chmod(out_path, 0o600)
    assert stat.S_IMODE(out_path.stat().st_mode) == 0o600

    updated_stub = _StubEccodes(payload=b"GRIB\x00\x00\x00\x02UPDT7777")
    monkeypatch.setattr("openlbm.io._import_eccodes", lambda: updated_stub)

    old_mask = os.umask(0o022)
    try:
        written = write_grib(out_path, {"ps": np.full((4, 8), 3.25, dtype=np.float64)})
    finally:
        os.umask(old_mask)

    assert written == out_path
    assert not out_path.is_symlink() and out_path.is_file()
    assert stat.S_IMODE(out_path.stat().st_mode) == 0o600
    assert out_path.read_bytes() == updated_stub.payload
    assert {p.name for p in tmp_io_dir.iterdir()} == {out_path.name}


@pytest.mark.skipif(
    os.name == "nt",
    reason="POSIX file mode permissions are not applicable on Windows",
)
@pytest.mark.parametrize("use_dir_fd", [True, False])
def test_write_grib_mode_preservation_does_not_follow_destination_symlink_and_respects_stricter_umask(
    tmp_io_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_dir_fd: bool,
) -> None:
    """Mode preservation ignores destination symlinks and conservatively honors stricter umasks."""
    if not use_dir_fd:
        monkeypatch.setattr("openlbm.io._supports_dir_fd", lambda: False)

    stub = _StubEccodes()
    monkeypatch.setattr("openlbm.io._import_eccodes", lambda: stub)

    # Destination symlink pointing to a 0600 target must not be followed for mode or content
    canary = tmp_io_dir / "private_canary.txt"
    canary.write_text("OPENLBM_CANARY_KEEP", encoding="utf-8")
    os.chmod(canary, 0o600)
    symlink_out = tmp_io_dir / f"symlink_out_{use_dir_fd}.grib2"
    os.symlink(canary, symlink_out)

    old_mask = os.umask(0o022)
    try:
        write_grib(symlink_out, {"ps": np.ones((4, 8), dtype=np.float64)})
    finally:
        os.umask(old_mask)

    assert canary.read_text(encoding="utf-8") == "OPENLBM_CANARY_KEEP"
    assert stat.S_IMODE(canary.stat().st_mode) == 0o600
    assert not symlink_out.is_symlink() and symlink_out.is_file()
    assert symlink_out.read_bytes() == stub.payload
    assert stat.S_IMODE(symlink_out.stat().st_mode) == 0o644

    # Existing 0644 regular file replaced under stricter 0077 umask is conservatively restricted to 0600
    existing_out = tmp_io_dir / f"widened_existing_{use_dir_fd}.grib2"
    write_grib(existing_out, {"ps": np.ones((4, 8), dtype=np.float64)})
    os.chmod(existing_out, 0o644)

    old_mask = os.umask(0o077)
    try:
        write_grib(existing_out, {"ps": np.full((4, 8), 2.0, dtype=np.float64)})
    finally:
        os.umask(old_mask)

    assert stat.S_IMODE(existing_out.stat().st_mode) == 0o600


@pytest.mark.skipif(
    os.name == "nt",
    reason="POSIX file mode permissions are not applicable on Windows",
)
@pytest.mark.parametrize("use_dir_fd", [True, False])
def test_write_grib_stages_temp_file_privately_during_write(
    tmp_io_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_dir_fd: bool,
) -> None:
    """Temporary GRIB2 staging artifacts must not be group/world accessible during writes."""
    if not use_dir_fd:
        monkeypatch.setattr("openlbm.io._supports_dir_fd", lambda: False)

    observed_entries: list[tuple[str, bool, int]] = []

    class _InspectingStubEccodes(_StubEccodes):
        def codes_get_message(self, _h: int) -> bytes:
            for entry in tmp_io_dir.iterdir():
                if entry.name.startswith(".openlbm-grib-"):
                    st = os.lstat(entry)
                    observed_entries.append(
                        (entry.name, stat.S_ISDIR(st.st_mode), stat.S_IMODE(st.st_mode))
                    )
            return super().codes_get_message(_h)

    stub = _InspectingStubEccodes()
    monkeypatch.setattr("openlbm.io._import_eccodes", lambda: stub)

    out_path = tmp_io_dir / f"staged_{use_dir_fd}.grib2"
    old_mask = os.umask(0o022)
    try:
        write_grib(out_path, {"ps": np.zeros((4, 8), dtype=np.float64)})
    finally:
        os.umask(old_mask)

    assert len(observed_entries) == 1
    _name, is_dir, mode = observed_entries[0]
    assert is_dir and mode == 0o700
    assert stat.S_IMODE(out_path.stat().st_mode) == 0o644
    assert {p.name for p in tmp_io_dir.iterdir()} == {out_path.name}


@pytest.mark.skipif(
    os.name == "nt",
    reason="POSIX umask permissions are not applicable on Windows",
)
@pytest.mark.parametrize("use_dir_fd", [True, False])
@pytest.mark.parametrize(("mask", "expected_mode"), [(0o177, 0o600), (0o137, 0o640)])
def test_write_grib_preserves_staging_dir_traversal_under_masking_umask(
    tmp_io_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_dir_fd: bool,
    mask: int,
    expected_mode: int,
) -> None:
    """Private staging dir remains owner-traversable under umasks like 0177 without changing umask."""
    if not use_dir_fd:
        monkeypatch.setattr("openlbm.io._supports_dir_fd", lambda: False)

    observed_entries: list[tuple[str, bool, int]] = []

    class _InspectingStubEccodes(_StubEccodes):
        def codes_get_message(self, _h: int) -> bytes:
            for entry in tmp_io_dir.iterdir():
                if entry.name.startswith(".openlbm-grib-"):
                    st = os.lstat(entry)
                    observed_entries.append(
                        (entry.name, stat.S_ISDIR(st.st_mode), stat.S_IMODE(st.st_mode))
                    )
            return super().codes_get_message(_h)

    stub = _InspectingStubEccodes()
    monkeypatch.setattr("openlbm.io._import_eccodes", lambda: stub)

    out_path = tmp_io_dir / f"umask_{mask:03o}_{use_dir_fd}.grib2"
    real_umask = os.umask
    old_mask = real_umask(mask)
    try:

        def _forbid_umask(_mask: int) -> int:
            raise AssertionError("write_grib must not call os.umask")

        with monkeypatch.context() as mp:
            mp.setattr("openlbm.io.os.umask", _forbid_umask)
            written = write_grib(out_path, {"ps": np.zeros((4, 8), dtype=np.float64)})
    finally:
        real_umask(old_mask)

    assert written == out_path
    assert len(observed_entries) == 1
    _name, is_dir, dir_mode = observed_entries[0]
    assert is_dir and dir_mode == 0o700
    assert not out_path.is_symlink() and out_path.is_file()
    assert out_path.read_bytes() == stub.payload
    assert stat.S_IMODE(out_path.stat().st_mode) == expected_mode
    assert {p.name for p in tmp_io_dir.iterdir()} == {out_path.name}


@pytest.mark.skipif(
    os.name == "nt",
    reason="POSIX file mode permissions are not applicable on Windows",
)
@pytest.mark.parametrize("use_dir_fd", [True, False])
@pytest.mark.parametrize("failure_stage", ["dest_stat", "tmp_stat"])
def test_write_grib_fails_closed_when_existing_regular_file_mode_cannot_be_determined(
    tmp_io_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_dir_fd: bool,
    failure_stage: str,
) -> None:
    """Replacing an existing regular file must fail closed if destination or staged mode cannot be read."""
    if not use_dir_fd:
        monkeypatch.setattr("openlbm.io._supports_dir_fd", lambda: False)

    initial_stub = _StubEccodes(payload=b"GRIB\x00\x00\x00\x02KEEP7777")
    monkeypatch.setattr("openlbm.io._import_eccodes", lambda: initial_stub)

    out_path = tmp_io_dir / f"fail_closed_{failure_stage}_{use_dir_fd}.grib2"
    write_grib(out_path, {"ps": np.ones((4, 8), dtype=np.float64)})
    os.chmod(out_path, 0o600)
    assert stat.S_IMODE(out_path.stat().st_mode) == 0o600

    updated_stub = _StubEccodes(payload=b"GRIB\x00\x00\x00\x02OVER7777")
    monkeypatch.setattr("openlbm.io._import_eccodes", lambda: updated_stub)

    old_mask = os.umask(0o022)
    try:
        with monkeypatch.context() as mp:
            if failure_stage == "dest_stat":
                if use_dir_fd:
                    real_stat = os.stat

                    def _failing_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
                        if path == out_path.name and kwargs.get("dir_fd") is not None:
                            raise PermissionError(errno.EACCES, "cannot stat destination")
                        return real_stat(path, *args, **kwargs)

                    mp.setattr("openlbm.io.os.stat", _failing_stat)
                    mp.setattr(
                        "openlbm.io.os.supports_dir_fd", os.supports_dir_fd | {_failing_stat}
                    )
                else:
                    real_lstat = os.lstat

                    def _failing_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
                        if Path(path) == out_path:
                            raise PermissionError(errno.EACCES, "cannot lstat destination")
                        return real_lstat(path, *args, **kwargs)

                    mp.setattr("openlbm.io.os.lstat", _failing_lstat)
            else:

                def _failing_fstat(_fd: int) -> os.stat_result:
                    raise OSError(errno.EIO, "cannot fstat staged file")

                mp.setattr("openlbm.io.os.fstat", _failing_fstat)

            with pytest.raises(OSError):
                write_grib(out_path, {"ps": np.full((4, 8), 2.0, dtype=np.float64)})
    finally:
        os.umask(old_mask)

    assert not out_path.is_symlink() and out_path.is_file()
    assert stat.S_IMODE(out_path.stat().st_mode) == 0o600
    assert out_path.read_bytes() == initial_stub.payload
    assert {p.name for p in tmp_io_dir.iterdir()} == {out_path.name}


def test_write_grib_retries_on_temp_name_collision_with_symlink(
    tmp_io_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exclusive creation refuses to follow a colliding temp symlink and retries."""
    stub = _StubEccodes()
    monkeypatch.setattr("openlbm.io._import_eccodes", lambda: stub)

    tokens = iter(["deadbeefcafebabe", "0123456789abcdef"])
    monkeypatch.setattr("openlbm.io.secrets.token_hex", lambda _n: next(tokens))

    canary = tmp_io_dir / "canary.txt"
    canary.write_bytes(b"CANARY_ORIGINAL_CONTENT\n")
    out_path = tmp_io_dir / "out.grib2"
    colliding_symlink = tmp_io_dir / ".openlbm-grib-deadbeefcafebabe.tmp"
    _symlink_or_skip(canary, colliding_symlink)

    written = write_grib(out_path, {"ps": np.zeros((4, 8), dtype=np.float64)})

    assert written == out_path
    assert canary.read_bytes() == b"CANARY_ORIGINAL_CONTENT\n"
    assert not out_path.is_symlink() and out_path.is_file()
    assert out_path.read_bytes() == stub.payload
    assert colliding_symlink.is_symlink()
    assert stub.deleted_handles == [1]
    assert {p.name for p in tmp_io_dir.iterdir()} == {
        canary.name,
        out_path.name,
        colliding_symlink.name,
    }


@pytest.mark.skipif(
    os.name == "nt",
    reason="Windows MAX_PATH limits full path length to 260 characters",
)
@pytest.mark.parametrize("basename", ["x" * 234 + ".grib2", "x" * 249 + ".grib2"])
def test_write_grib_long_destination_basename(
    tmp_io_dir: Path, monkeypatch: pytest.MonkeyPatch, basename: str
) -> None:
    """write_grib uses a short bounded sibling temp name so long basenames succeed."""
    stub = _StubEccodes()
    monkeypatch.setattr("openlbm.io._import_eccodes", lambda: stub)

    out_path = tmp_io_dir / basename
    written = write_grib(out_path, {"ps": np.zeros((4, 8), dtype=np.float64)})

    assert written == out_path
    assert not out_path.is_symlink() and out_path.is_file()
    assert out_path.read_bytes() == stub.payload
    assert stub.deleted_handles == [1]
    assert {p.name for p in tmp_io_dir.iterdir()} == {basename}


@pytest.mark.skipif(
    os.name == "nt" or not hasattr(os, "pathconf"),
    reason="POSIX PATH_MAX deep-path test requires os.pathconf",
)
def test_write_grib_deep_valid_parent_path(
    tmp_io_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """write_grib succeeds on a deep valid parent path where a full temp path exceeds PATH_MAX."""
    path_max = os.pathconf(str(tmp_io_dir), "PC_PATH_MAX")
    target_parent_len = path_max - 26  # 4070 bytes on Linux (PATH_MAX=4096)
    if path_max <= 0 or len(str(tmp_io_dir).encode("utf-8")) >= target_parent_len - 4:
        pytest.skip("PATH_MAX too small or base temp dir too deep for deep-path test")

    deep_dir = _make_deep_parent_dir(tmp_io_dir, target_parent_len)
    assert len(str(deep_dir).encode("utf-8")) == target_parent_len

    stub = _StubEccodes()
    monkeypatch.setattr("openlbm.io._import_eccodes", lambda: stub)

    # Verify the full-path temp sibling would exceed PATH_MAX while destination fits
    out_path = deep_dir / "a.grib2"
    assert len(str(out_path).encode("utf-8")) == target_parent_len + 8 < path_max
    assert len(str(deep_dir / ".openlbm-grib-0123456789abcdef.tmp").encode("utf-8")) >= path_max

    # Preserve symlink safety even on the deep path (both predictable and colliding temp symlinks)
    canary = tmp_io_dir / "canary.txt"
    canary.write_bytes(b"CANARY_ORIGINAL_CONTENT\n")
    predictable_symlink = deep_dir / ".a.grib2.tmp"
    os.symlink(canary, predictable_symlink)

    tokens = iter(["deadbeefcafebabe", "0123456789abcdef"])
    monkeypatch.setattr("openlbm.io.secrets.token_hex", lambda _n: next(tokens))
    dir_fd = os.open(deep_dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.symlink(str(canary), ".openlbm-grib-deadbeefcafebabe.tmp", dir_fd=dir_fd)
    finally:
        os.close(dir_fd)

    written = write_grib(out_path, {"ps": np.zeros((4, 8), dtype=np.float64)})

    assert written == out_path
    assert canary.read_bytes() == b"CANARY_ORIGINAL_CONTENT\n"
    assert not out_path.is_symlink() and out_path.is_file()
    assert out_path.read_bytes() == stub.payload
    assert {p.name for p in deep_dir.iterdir()} == {
        "a.grib2",
        ".a.grib2.tmp",
        ".openlbm-grib-deadbeefcafebabe.tmp",
    }

    # Verify relative error cleanup on the deep path leaves no stray temp files
    failing_stub = _StubEccodes(fail_on_message=True)
    monkeypatch.setattr("openlbm.io._import_eccodes", lambda: failing_stub)
    monkeypatch.setattr("openlbm.io.secrets.token_hex", lambda _n: "fedcba9876543210")
    with pytest.raises(RuntimeError, match="simulated GRIB2 encoding failure"):
        write_grib(deep_dir / "b.grib2", {"ps": np.zeros((4, 8), dtype=np.float64)})

    assert {p.name for p in deep_dir.iterdir()} == {
        "a.grib2",
        ".a.grib2.tmp",
        ".openlbm-grib-deadbeefcafebabe.tmp",
    }


def test_write_grib_portable_fallback_without_dir_fd(
    tmp_io_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Portable path-based fallback preserves symlink safety, collision retry, and cleanup."""
    monkeypatch.setattr("openlbm.io._supports_dir_fd", lambda: False)
    stub = _StubEccodes()
    monkeypatch.setattr("openlbm.io._import_eccodes", lambda: stub)

    tokens = iter(["deadbeefcafebabe", "0123456789abcdef"])
    monkeypatch.setattr("openlbm.io.secrets.token_hex", lambda _n: next(tokens))

    canary = tmp_io_dir / "canary.txt"
    canary.write_bytes(b"CANARY_ORIGINAL_CONTENT\n")
    out_path = tmp_io_dir / "fallback.grib2"
    colliding_symlink = tmp_io_dir / ".openlbm-grib-deadbeefcafebabe.tmp"
    _symlink_or_skip(canary, colliding_symlink)

    written = write_grib(out_path, {"ps": np.zeros((4, 8), dtype=np.float64)})

    assert written == out_path
    assert canary.read_bytes() == b"CANARY_ORIGINAL_CONTENT\n"
    assert not out_path.is_symlink() and out_path.is_file()
    assert out_path.read_bytes() == stub.payload
    assert {p.name for p in tmp_io_dir.iterdir()} == {
        canary.name,
        out_path.name,
        colliding_symlink.name,
    }

    failing_stub = _StubEccodes(fail_on_message=True)
    monkeypatch.setattr("openlbm.io._import_eccodes", lambda: failing_stub)
    monkeypatch.setattr("openlbm.io.secrets.token_hex", lambda _n: "fedcba9876543210")
    with pytest.raises(RuntimeError, match="simulated GRIB2 encoding failure"):
        write_grib(tmp_io_dir / "fallback_err.grib2", {"ps": np.zeros((4, 8), dtype=np.float64)})

    assert {p.name for p in tmp_io_dir.iterdir()} == {
        canary.name,
        out_path.name,
        colliding_symlink.name,
    }


def test_open_exclusive_temp_file_closes_fd_and_cleans_up_on_fdopen_base_exception(
    tmp_io_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If os.fdopen raises BaseException, raw fd is closed and staged artifacts are removed."""
    import openlbm.io as io_mod

    if not io_mod._supports_dir_fd_mkdir():
        pytest.skip("dir_fd mkdir/open support required for os.fdopen path")

    stub = _StubEccodes()
    monkeypatch.setattr("openlbm.io._import_eccodes", lambda: stub)

    opened_file_fds: list[int] = []
    closed_fds: list[int] = []
    real_open = os.open
    real_close = os.close

    def _tracking_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = real_open(path, flags, *args, **kwargs)
        if kwargs.get("dir_fd") is not None and (flags & os.O_CREAT):
            opened_file_fds.append(fd)
        return fd

    def _tracking_close(fd: int) -> None:
        closed_fds.append(fd)
        real_close(fd)

    class _SimulatedBaseError(BaseException):
        pass

    def _failing_fdopen(_fd: int, *_args: Any, **_kwargs: Any) -> Any:
        raise _SimulatedBaseError("simulated BaseException in fdopen")

    monkeypatch.setattr("openlbm.io.os.open", _tracking_open)
    monkeypatch.setattr("openlbm.io.os.supports_dir_fd", os.supports_dir_fd | {_tracking_open})
    monkeypatch.setattr("openlbm.io.os.close", _tracking_close)
    monkeypatch.setattr("openlbm.io.os.fdopen", _failing_fdopen)

    out_path = tmp_io_dir / "fdopen_fail.grib2"
    with pytest.raises(_SimulatedBaseError, match="simulated BaseException in fdopen"):
        write_grib(out_path, {"ps": np.zeros((4, 8), dtype=np.float64)})

    assert len(opened_file_fds) == 1
    assert opened_file_fds[0] in closed_fds
    assert not out_path.exists()
    assert list(tmp_io_dir.iterdir()) == []


@pytest.mark.parametrize("use_dir_fd", [True, False])
def test_atomic_staging_exhausted_retries_raises_file_exists_error(
    tmp_io_dir: Path, monkeypatch: pytest.MonkeyPatch, use_dir_fd: bool
) -> None:
    """Exhausting staging directory retries raises FileExistsError with the expected message."""
    if not use_dir_fd:
        monkeypatch.setattr("openlbm.io._supports_dir_fd", lambda: False)

    monkeypatch.setattr("openlbm.io._MAX_TEMP_ATTEMPTS", 2)
    monkeypatch.setattr("openlbm.io.secrets.token_hex", lambda _n: "0123456789abcdef")

    grib_collision = tmp_io_dir / ".openlbm-grib-0123456789abcdef.tmp"
    grib_collision.mkdir()
    nc_collision = tmp_io_dir / ".openlbm-nc-0123456789abcdef"
    nc_collision.mkdir()

    expected_msg = f"Could not create an exclusive temporary directory in {tmp_io_dir}"

    stub = _StubEccodes()
    monkeypatch.setattr("openlbm.io._import_eccodes", lambda: stub)
    with pytest.raises(FileExistsError) as grib_exc:
        write_grib(tmp_io_dir / "exhausted.grib2", {"ps": np.zeros((4, 8), dtype=np.float64)})
    assert str(grib_exc.value) == expected_msg

    with pytest.raises(FileExistsError) as nc_exc:
        write_netcdf(tmp_io_dir / "exhausted.nc", {"ps": np.zeros((4, 8), dtype=np.float64)})
    assert str(nc_exc.value) == expected_msg

    assert {p.name for p in tmp_io_dir.iterdir()} == {grib_collision.name, nc_collision.name}


@pytest.mark.grib
def test_grib2_unicode_path_roundtrip(tmp_io_dir: Path) -> None:
    """Verify write_grib and read_grib round-trip files in non-ASCII Unicode paths."""
    fields, sigma, lat, lon = _sample_fields(nlev=3, nlat=16, nlon=32)
    unicode_dir = tmp_io_dir / "気象_αβγ_données"
    grib_path = unicode_dir / "état_気象.grib2"

    written = write_grib(
        grib_path,
        fields,
        sigma=sigma,
        lat=lat,
        lon=lon,
        bits_per_value=24,
    )
    assert written == grib_path
    assert grib_path.exists() and grib_path.stat().st_size > 0

    data = read_grib(grib_path)
    np.testing.assert_allclose(data["sigma"], sigma, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(data["lat"], lat, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(data["lon"], lon, rtol=1e-4, atol=1e-3)
    for name, expected in fields.items():
        assert name in data["fields"]
        span = max(float(np.ptp(expected)), 1e-15)
        max_err = float(np.max(np.abs(data["fields"][name] - expected)))
        assert max_err / span < 1e-5


def test_grib2_missing_eccodes_raises_actionable_import_error(
    tmp_io_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify read_grib and write_grib raise ImportError with install guidance when eccodes is unavailable."""
    import importlib

    fields, sigma, lat, lon = _sample_fields(nlev=2, nlat=8, nlon=16)
    grib_path = tmp_io_dir / "missing_eccodes.grib2"

    def _raise_missing(name: str, *args, **kwargs):
        if name == "eccodes":
            raise ModuleNotFoundError("No module named 'eccodes'")
        return real_import(name, *args, **kwargs)

    install_hint = r"python -m pip install 'openlbm\[grib\]'.*python -m pip install eccodes"
    real_import = importlib.import_module
    monkeypatch.setattr(importlib, "import_module", _raise_missing)

    with pytest.raises(ImportError, match=install_hint) as exc_write:
        write_grib(grib_path, fields, sigma=sigma, lat=lat, lon=lon)
    assert "-e '.[grib]'" not in str(exc_write.value)

    with pytest.raises(ImportError, match=install_hint) as exc_read:
        read_grib(grib_path)
    assert "-e '.[grib]'" not in str(exc_read.value)

    # Also verify native library load errors (RuntimeError/OSError) translate to ImportError
    def _raise_native_error(name: str, *args, **kwargs):
        if name == "eccodes":
            raise RuntimeError("Cannot find the ecCodes library")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _raise_native_error)

    with pytest.raises(ImportError, match=install_hint):
        write_grib(grib_path, fields, sigma=sigma, lat=lat, lon=lon)

    with pytest.raises(ImportError, match=install_hint):
        read_grib(grib_path)


def test_missing_netcdf4_and_xarray_raise_actionable_import_errors(
    tmp_io_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify NetCDF4 and xarray guards include wheel-friendly pip install guidance."""
    import openlbm.io as io_mod

    fields, sigma, lat, lon = _sample_fields(nlev=2, nlat=8, nlon=16)
    nc_path = tmp_io_dir / "missing_netcdf4.nc"

    monkeypatch.setattr(io_mod, "netCDF4", None)
    netcdf_hint = r"python -m pip install netCDF4"
    with pytest.raises(ImportError, match=netcdf_hint):
        write_netcdf(nc_path, fields, sigma=sigma, lat=lat, lon=lon)
    with pytest.raises(ImportError, match=netcdf_hint):
        read_netcdf(nc_path)

    monkeypatch.setattr(io_mod, "xr", None)
    xarray_hint = r"python -m pip install 'openlbm\[xarray\]'.*python -m pip install xarray"
    with pytest.raises(ImportError, match=xarray_hint):
        to_xarray(fields, sigma=sigma, lat=lat, lon=lon)


_ZERO_LENGTH_DIMENSION_CASES = [
    ({"ps": np.empty((0, 4))}, None, None, None),
    ({"ps": np.empty((4, 0))}, None, None, None),
    ({"ps": np.empty((0, 0))}, None, None, None),
    ({"u": np.empty((0, 4, 8))}, None, None, None),
    ({"ps": np.zeros((4, 8))}, np.empty((0,)), None, None),
]


@pytest.mark.parametrize("fields,sigma,lat,lon", _ZERO_LENGTH_DIMENSION_CASES)
def test_zero_length_dimensions_rejected(
    tmp_io_dir: Path,
    fields: dict[str, np.ndarray],
    sigma: np.ndarray | None,
    lat: np.ndarray | None,
    lon: np.ndarray | None,
) -> None:
    nc_out = tmp_io_dir / "should_not_exist.nc"

    with pytest.raises(ValueError, match="must be positive"):
        write_netcdf(nc_out, fields, sigma=sigma, lat=lat, lon=lon)
    assert not nc_out.exists(), "write_netcdf must not create a truncated file on validation error"

    with pytest.raises(ValueError, match="must be positive"):
        to_xarray(fields, sigma=sigma, lat=lat, lon=lon)


@pytest.mark.grib
@pytest.mark.parametrize("fields,sigma,lat,lon", _ZERO_LENGTH_DIMENSION_CASES)
def test_zero_length_dimensions_rejected_grib(
    tmp_io_dir: Path,
    fields: dict[str, np.ndarray],
    sigma: np.ndarray | None,
    lat: np.ndarray | None,
    lon: np.ndarray | None,
) -> None:
    grb_out = tmp_io_dir / "should_not_exist.grib2"

    with pytest.raises(ValueError, match="must be positive"):
        write_grib(grb_out, fields, sigma=sigma, lat=lat, lon=lon)
    assert not grb_out.exists()


@pytest.mark.parametrize(
    "coord_kwargs",
    [
        {"sigma": np.zeros((2, 2))},
        {"lat": np.zeros((2, 2))},
        {"lon": np.zeros((2, 2))},
        {"lat": np.array(0.0)},
    ],
)
def test_non_1d_coordinates_rejected(tmp_io_dir: Path, coord_kwargs: dict[str, np.ndarray]) -> None:
    with pytest.raises(ValueError, match="must be 1D"):
        write_netcdf(tmp_io_dir / "bad_coord.nc", {"ps": np.zeros((2, 2))}, **coord_kwargs)


def test_cli_convert_rejects_zero_length_netcdf(
    tmp_io_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    netCDF4 = pytest.importorskip("netCDF4")
    from openlbm.cli import main as cli_main

    zero_nc = tmp_io_dir / "zero_dim.nc"
    out_nc = tmp_io_dir / "out.nc"
    with netCDF4.Dataset(str(zero_nc), "w", format="NETCDF4") as ds:
        ds.createDimension("lat", 0)
        ds.createDimension("lon", 0)
        ds.createVariable("ps", "f8", ("lat", "lon"))

    rc = cli_main(["convert", str(zero_nc), str(out_nc)])
    assert rc == 1
    assert "must be positive" in capsys.readouterr().err
    assert not out_nc.exists()

    with pytest.raises(ValueError, match="must be positive"):
        cli_main(["--debug", "convert", str(zero_nc), str(out_nc)])
    assert not out_nc.exists()


def test_single_point_grid_netcdf_remains_valid(tmp_io_dir: Path) -> None:
    fields = {"ps": np.array([[101325.0]], dtype=np.float64)}
    nc_path = tmp_io_dir / "single_point.nc"

    write_netcdf(nc_path, fields, lat=np.array([0.0]), lon=np.array([120.0]))
    nc_data = read_netcdf(nc_path)
    assert nc_data["fields"]["ps"].shape == (1, 1)


@pytest.mark.grib
def test_single_point_grid_grib_remains_valid(tmp_io_dir: Path) -> None:
    fields = {"ps": np.array([[101325.0]], dtype=np.float64)}
    grb_path = tmp_io_dir / "single_point.grib2"

    write_grib(grb_path, fields, lat=np.array([0.0]), lon=np.array([120.0]))
    grb_data = read_grib(grb_path)
    assert grb_data["fields"]["ps"].shape == (1, 1)
    np.testing.assert_allclose(grb_data["fields"]["ps"], fields["ps"], rtol=1e-5)


class _FakeEccodes:
    """Minimal eccodes module stub for testing read_grib metadata validation."""

    CodesInternalError = RuntimeError

    def __init__(
        self,
        longs: dict[str, int],
        values: np.ndarray,
        missing: set[str] | None = None,
    ) -> None:
        self._longs = longs
        self._values = values
        self._missing = set(missing) if missing else set()
        self._consumed = False

    def codes_grib_new_from_file(self, _fin) -> int | None:
        if self._consumed:
            return None
        self._consumed = True
        return 1

    @staticmethod
    def codes_release(_h: int) -> None:
        return None

    def codes_is_missing(self, _h: int, key: str) -> bool:
        return key in self._missing

    def codes_get_long(self, _h: int, key: str) -> int:
        return self._longs[key]

    def codes_get_string(self, _h: int, key: str) -> str:
        if key == "gridType":
            return "regular_ll"
        raise RuntimeError(f"unsupported key {key}")

    def codes_get_double(self, _h: int, key: str) -> float:
        return {
            "latitudeOfFirstGridPointInDegrees": 30.0,
            "latitudeOfLastGridPointInDegrees": -30.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 180.0,
        }[key]

    def codes_get_values(self, _h: int) -> np.ndarray:
        return self._values

    def codes_get_double_array(self, _h: int, key: str) -> np.ndarray:
        raise RuntimeError(f"unsupported key {key}")


@pytest.mark.parametrize(
    "overrides,missing,values,match",
    [
        ({"Ni": 0, "Nj": 2}, set(), np.zeros(0), "invalid grid dimensions"),
        ({"Ni": 2, "Nj": 0}, set(), np.zeros(0), "invalid grid dimensions"),
        ({"Ni": -1, "Nj": 2}, set(), np.zeros(2), "invalid grid dimensions"),
        ({}, {"Ni"}, np.zeros(2), "invalid grid dimensions"),
        ({}, {"Nj"}, np.zeros(2), "invalid grid dimensions"),
        ({"Ni": 2, "Nj": 3}, set(), np.zeros(4), "expected Ni\\*Nj=6"),
        ({}, {"scaleFactorOfFirstFixedSurface"}, np.zeros(4), "missing sigma level metadata"),
        ({}, {"scaledValueOfFirstFixedSurface"}, np.zeros(4), "missing sigma level metadata"),
        ({"scaleFactorOfFirstFixedSurface": -400}, set(), np.zeros(4), "out-of-range"),
        ({"scaleFactorOfFirstFixedSurface": 400}, set(), np.zeros(4), "out-of-range"),
        (
            {"scaleFactorOfFirstFixedSurface": -300, "scaledValueOfFirstFixedSurface": 10**10},
            set(),
            np.zeros(4),
            "non-finite sigma level",
        ),
    ],
)
def test_read_grib_rejects_invalid_metadata(
    tmp_io_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, int],
    missing: set[str],
    values: np.ndarray,
    match: str,
) -> None:
    import openlbm.io as io_mod

    dummy = tmp_io_dir / "malformed.grib2"
    dummy.write_bytes(b"GRIB")

    longs = {
        "edition": 2,
        "discipline": 0,
        "parameterCategory": 2,
        "parameterNumber": 2,
        "Ni": 2,
        "Nj": 2,
        "jScansPositively": 0,
        "typeOfFirstFixedSurface": 104,
        "scaleFactorOfFirstFixedSurface": 8,
        "scaledValueOfFirstFixedSurface": 50_000_000,
    }
    longs.update(overrides)

    monkeypatch.setattr(io_mod, "_import_eccodes", lambda: _FakeEccodes(longs, values, missing))

    with pytest.raises(ValueError, match=match):
        read_grib(dummy)


def _make_patched_sigma_grib2(
    tmp_io_dir: Path,
    filename: str,
    scale_factor_byte: int,
    scaled_value_bytes: bytes,
) -> Path:
    """Create a real ecCodes GRIB2 sigma-surface message with exact Section 4 octets."""
    from openlbm.io import _import_eccodes

    assert len(scaled_value_bytes) == 4
    ec = _import_eccodes()
    h = ec.codes_grib_new_from_samples("GRIB2")
    if h is None:
        raise RuntimeError("Failed to create GRIB2 handle from samples")
    try:
        ec.codes_set_string(h, "gridType", "regular_ll")
        ec.codes_set_long(h, "Ni", 2)
        ec.codes_set_long(h, "Nj", 2)
        ec.codes_set_double(h, "latitudeOfFirstGridPointInDegrees", 10.0)
        ec.codes_set_double(h, "latitudeOfLastGridPointInDegrees", -10.0)
        ec.codes_set_double(h, "longitudeOfFirstGridPointInDegrees", 0.0)
        ec.codes_set_double(h, "longitudeOfLastGridPointInDegrees", 180.0)
        ec.codes_set_double(h, "iDirectionIncrementInDegrees", 180.0)
        ec.codes_set_double(h, "jDirectionIncrementInDegrees", 20.0)
        ec.codes_set_long(h, "jScansPositively", 0)
        ec.codes_set_long(h, "discipline", 0)
        ec.codes_set_long(h, "parameterCategory", 2)
        ec.codes_set_long(h, "parameterNumber", 2)
        ec.codes_set_long(h, "typeOfFirstFixedSurface", 104)
        ec.codes_set_long(h, "scaleFactorOfFirstFixedSurface", 10)
        ec.codes_set_long(h, "scaledValueOfFirstFixedSurface", 0x12345678)
        ec.codes_set_long(h, "bitsPerValue", 24)
        ec.codes_set_values(h, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64))
        msg = bytearray(ec.codes_get_message(h))
    finally:
        ec.codes_release(h)

    marker = bytes([104, 10, 0x12, 0x34, 0x56, 0x78])
    idx = msg.index(marker)
    assert msg.count(marker) == 1
    msg[idx + 1] = scale_factor_byte
    msg[idx + 2 : idx + 6] = scaled_value_bytes

    out_path = tmp_io_dir / filename
    out_path.write_bytes(bytes(msg))
    return out_path


@pytest.mark.grib
def test_read_grib_accepts_present_int32_max_sigma_scaled_value(tmp_io_dir: Path) -> None:
    """Real GRIB2 message with scaleFactor=10 and 7f ff ff ff (sigma=0.2147483647) is valid."""
    grib_path = _make_patched_sigma_grib2(
        tmp_io_dir,
        "sigma_present_7fffffff.grib2",
        scale_factor_byte=10,
        scaled_value_bytes=b"\x7f\xff\xff\xff",
    )

    data = read_grib(grib_path)
    np.testing.assert_allclose(data["sigma"], [0.2147483647], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        data["fields"]["u"],
        np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float64),
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.grib
@pytest.mark.parametrize(
    "filename,scale_factor_byte,scaled_value_bytes",
    [
        ("sigma_missing_scaled_value.grib2", 10, b"\xff\xff\xff\xff"),
        ("sigma_missing_scale_factor.grib2", 0xFF, b"\x00\x00\x00\x05"),
    ],
)
def test_read_grib_rejects_real_missing_sigma_metadata(
    tmp_io_dir: Path,
    filename: str,
    scale_factor_byte: int,
    scaled_value_bytes: bytes,
) -> None:
    """Real GRIB2 message with all-0xff missing sigma surface octets is rejected."""
    grib_path = _make_patched_sigma_grib2(
        tmp_io_dir,
        filename,
        scale_factor_byte=scale_factor_byte,
        scaled_value_bytes=scaled_value_bytes,
    )

    with pytest.raises(ValueError, match="missing sigma level metadata"):
        read_grib(grib_path)


def _random_physical_state(model, rng: np.random.Generator) -> np.ndarray:
    """Return a random spectral state vector with unphysical n=0 global-mean modes zeroed."""
    x = rng.standard_normal(model.state_size)
    for block in range(3 * model.nlev + 1):
        x[block * model.nmodes] = 0.0
    return x


def test_default_l20_roundtrip_preserves_interfaces_scheme_and_operator(tmp_io_dir: Path) -> None:
    """A default L20 model survives xarray, NetCDF4, and GRIB2 round-trips with identical operator."""
    from openlbm import DryLBM, HdiffMomentumMode, VerticalScheme

    rng = np.random.default_rng(202612)
    with DryLBM(truncation=3, nlev=20) as a:
        x = _random_physical_state(a, rng)
        La = a.apply_operator(x)

        # 1. xarray round-trip
        ds = a.to_xarray()
        assert "sigma_half" in ds.coords
        assert ds.attrs.get("vertical_scheme") == "simmons_burridge"
        assert ds.attrs.get("hdiff_momentum_mode") == "shifted"
        with DryLBM.from_xarray(ds, truncation=3) as b_xr:
            assert b_xr.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
            assert b_xr.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
            np.testing.assert_allclose(b_xr.sigma, a.sigma, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(b_xr.sigma_half, a.sigma_half, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(b_xr.dsigma, a.dsigma, atol=1e-15, rtol=0.0)
            assert abs(float(b_xr.dsigma[-1]) - 0.02) < 1e-15
            np.testing.assert_allclose(b_xr.hydro_G, a.hydro_G, atol=1e-14, rtol=0.0)
            np.testing.assert_allclose(b_xr.omega_W, a.omega_W, atol=1e-14, rtol=0.0)
            Lb_xr = b_xr.apply_operator(x)
            np.testing.assert_allclose(Lb_xr, La, rtol=1e-12, atol=1e-11)
            assert np.linalg.norm(Lb_xr - La) / np.linalg.norm(La) < 1e-13

        # 2. NetCDF4 round-trip
        nc_path = tmp_io_dir / "l20_roundtrip.nc"
        a.to_netcdf(nc_path)
        with DryLBM.from_netcdf(nc_path, truncation=3) as b_nc:
            assert b_nc.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
            assert b_nc.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
            np.testing.assert_allclose(b_nc.sigma, a.sigma, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(b_nc.sigma_half, a.sigma_half, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(b_nc.dsigma, a.dsigma, atol=1e-15, rtol=0.0)
            np.testing.assert_allclose(b_nc.hydro_G, a.hydro_G, atol=1e-14, rtol=0.0)
            np.testing.assert_allclose(b_nc.omega_W, a.omega_W, atol=1e-14, rtol=0.0)
            Lb_nc = b_nc.apply_operator(x)
            np.testing.assert_allclose(Lb_nc, La, rtol=1e-12, atol=1e-11)
            assert np.linalg.norm(Lb_nc - La) / np.linalg.norm(La) < 1e-13

        # 3. GRIB2 round-trip: warns that GRIB2 drops vertical_scheme/sigma_half/hdiff_momentum_mode;
        # default from_grib falls back to LEGACY_MIDPOINT + LEGACY, while explicit kwargs restore L20.
        grb_path = tmp_io_dir / "l20_roundtrip.grib2"
        with pytest.warns(UserWarning, match="GRIB2 output does not store"):
            a.to_grib(grb_path)
        with DryLBM.from_grib(grb_path, truncation=3) as b_grb_default:
            assert b_grb_default.vertical_scheme == VerticalScheme.LEGACY_MIDPOINT
            assert b_grb_default.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
        with DryLBM.from_grib(
            grb_path,
            truncation=3,
            vertical_scheme=VerticalScheme.SIMMONS_BURRIDGE,
            hdiff_momentum_mode=HdiffMomentumMode.SHIFTED,
        ) as b_grb:
            assert b_grb.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
            assert b_grb.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
            np.testing.assert_allclose(b_grb.sigma_half, a.sigma_half, atol=1e-15, rtol=0.0)
            np.testing.assert_allclose(b_grb.dsigma, a.dsigma, atol=1e-15, rtol=0.0)
            np.testing.assert_allclose(b_grb.hydro_G, a.hydro_G, atol=1e-14, rtol=0.0)
            np.testing.assert_allclose(b_grb.omega_W, a.omega_W, atol=1e-14, rtol=0.0)
            Lb_grb = b_grb.apply_operator(x)
            np.testing.assert_allclose(Lb_grb, La, rtol=1e-4, atol=1e-6)
            assert np.linalg.norm(Lb_grb - La) / np.linalg.norm(La) < 1e-5


def test_legacy_v01_netcdf_and_xarray_without_scheme_default_to_legacy(tmp_io_dir: Path) -> None:
    """Legacy v0.1 L20 NetCDF/xarray files without scheme/mode attrs reload as LEGACY_MIDPOINT + LEGACY."""
    from openlbm import DryLBM, HdiffMomentumMode, VerticalScheme

    rng = np.random.default_rng(9001)
    with DryLBM(
        truncation=3,
        nlev=20,
        vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
        hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
    ) as legacy_ref:
        x = _random_physical_state(legacy_ref, rng)
        L_ref = legacy_ref.apply_operator(x)
        bs = legacy_ref.get_basic_state()

        # Write using exact v0.1 NetCDF schema: no vertical_scheme/hdiff_momentum_mode attrs, no sigma_half coord
        nc_path = tmp_io_dir / "legacy_v01_l20.nc"
        write_netcdf(
            nc_path,
            bs,
            sigma=legacy_ref.sigma,
            lat=legacy_ref.lat,
            lon=legacy_ref.lon,
            attrs={"truncation": 3, "nlev": 20},
        )

        # Default reload must preserve legacy midpoint and legacy momentum hyper-diffusion exactly
        with DryLBM.from_netcdf(nc_path, truncation=3) as reloaded:
            assert reloaded.vertical_scheme == VerticalScheme.LEGACY_MIDPOINT
            assert reloaded.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
            np.testing.assert_allclose(
                reloaded.sigma_half, legacy_ref.sigma_half, atol=1e-15, rtol=0.0
            )
            np.testing.assert_allclose(reloaded.dsigma, legacy_ref.dsigma, atol=1e-15, rtol=0.0)
            assert abs(float(reloaded.dsigma[-1]) - 0.016589505) < 1e-6
            np.testing.assert_allclose(reloaded.hydro_G, legacy_ref.hydro_G, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(reloaded.omega_W, legacy_ref.omega_W, atol=0.0, rtol=0.0)
            L_reloaded = reloaded.apply_operator(x)
            assert np.linalg.norm(L_reloaded - L_ref) / np.linalg.norm(L_ref) < 1e-13

        # Explicit migration to Simmons-Burridge / SHIFTED is opt-in
        with DryLBM.from_netcdf(
            nc_path,
            truncation=3,
            vertical_scheme=VerticalScheme.SIMMONS_BURRIDGE,
            hdiff_momentum_mode=HdiffMomentumMode.SHIFTED,
        ) as migrated:
            assert migrated.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
            assert migrated.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
            assert abs(float(migrated.dsigma[-1]) - 0.02) < 1e-15

        # Same for an xarray.Dataset without vertical_scheme / hdiff_momentum_mode / sigma_half
        ds_legacy = to_xarray(
            bs,
            sigma=legacy_ref.sigma,
            lat=legacy_ref.lat,
            lon=legacy_ref.lon,
            attrs={"truncation": 3, "nlev": 20},
        )
        with DryLBM.from_xarray(ds_legacy, truncation=3) as reloaded_xr:
            assert reloaded_xr.vertical_scheme == VerticalScheme.LEGACY_MIDPOINT
            assert reloaded_xr.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
            np.testing.assert_allclose(reloaded_xr.hydro_G, legacy_ref.hydro_G, atol=0.0, rtol=0.0)
            L_xr = reloaded_xr.apply_operator(x)
            assert np.linalg.norm(L_xr - L_ref) / np.linalg.norm(L_ref) < 1e-13


def test_legacy_fallback_warnings_on_untagged_io_and_suppression(tmp_io_dir: Path) -> None:
    """Untagged NetCDF/xarray/GRIB2 imports warn once on legacy fallback; explicit overrides or full attrs stay silent."""
    import warnings

    from openlbm import DryLBM, HdiffMomentumMode, VerticalScheme

    with DryLBM(truncation=3, nlev=5) as model:
        bs = model.get_basic_state()
        untagged_nc = tmp_io_dir / "untagged_bs.nc"
        write_netcdf(
            untagged_nc,
            bs,
            sigma=model.sigma,
            lat=model.lat,
            lon=model.lon,
            attrs={"truncation": 3, "nlev": 5},
        )
        tagged_nc = tmp_io_dir / "tagged_bs.nc"
        model.to_netcdf(tagged_nc)

        reanalysis_nc = tmp_io_dir / "reanalysis_bs.nc"
        write_netcdf(
            reanalysis_nc,
            bs,
            sigma=model.sigma,
            sigma_half=model.sigma_half,
            lat=model.lat,
            lon=model.lon,
            attrs={
                "vertical_coord_type": "sigma",
                "vertical_scheme": "simmons_burridge",
                "hdiff_momentum_mode": "shifted",
            },
        )

        only_vscheme_nc = tmp_io_dir / "only_vscheme_bs.nc"
        write_netcdf(
            only_vscheme_nc,
            bs,
            sigma=model.sigma,
            lat=model.lat,
            lon=model.lon,
            attrs={"vertical_scheme": "simmons_burridge"},
        )

        only_hdiff_nc = tmp_io_dir / "only_hdiff_bs.nc"
        write_netcdf(
            only_hdiff_nc,
            bs,
            sigma=model.sigma,
            lat=model.lat,
            lon=model.lon,
            attrs={"hdiff_momentum_mode": "shifted"},
        )

        untagged_ds = to_xarray(
            bs,
            sigma=model.sigma,
            lat=model.lat,
            lon=model.lon,
            attrs={"truncation": 3, "nlev": 5},
        )
        tagged_ds = model.to_xarray(bs)

        untagged_grib = tmp_io_dir / "untagged_bs.grib2"
        write_grib(untagged_grib, bs, sigma=model.sigma, lat=model.lat, lon=model.lon)

    # 1. Untagged NetCDF emits one consolidated UserWarning pointing to caller
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with DryLBM.from_netcdf(untagged_nc, truncation=3) as m_nc:
            assert m_nc.vertical_scheme == VerticalScheme.LEGACY_MIDPOINT
            assert m_nc.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
    fallback_warns = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(fallback_warns) == 1
    msg = str(fallback_warns[0].message)
    assert "vertical_scheme" in msg
    assert "hdiff_momentum_mode" in msg
    assert "VerticalScheme.LEGACY_MIDPOINT" in msg
    assert "HdiffMomentumMode.LEGACY" in msg
    assert "vertical_scheme=VerticalScheme.SIMMONS_BURRIDGE" in msg
    assert "hdiff_momentum_mode=HdiffMomentumMode.SHIFTED" in msg
    assert Path(fallback_warns[0].filename).resolve() == Path(__file__).resolve()

    # 2. Untagged xarray emits one consolidated UserWarning pointing to caller
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with DryLBM.from_xarray(untagged_ds, truncation=3) as m_xr:
            assert m_xr.vertical_scheme == VerticalScheme.LEGACY_MIDPOINT
            assert m_xr.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
    fallback_warns = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(fallback_warns) == 1
    assert "VerticalScheme.LEGACY_MIDPOINT" in str(fallback_warns[0].message)
    assert "HdiffMomentumMode.LEGACY" in str(fallback_warns[0].message)
    assert Path(fallback_warns[0].filename).resolve() == Path(__file__).resolve()

    # 3. GRIB2 without explicit overrides emits one consolidated UserWarning pointing to caller
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with DryLBM.from_grib(untagged_grib, truncation=3) as m_grb:
            assert m_grb.vertical_scheme == VerticalScheme.LEGACY_MIDPOINT
            assert m_grb.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
    fallback_warns = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(fallback_warns) == 1
    assert "VerticalScheme.LEGACY_MIDPOINT" in str(fallback_warns[0].message)
    assert "HdiffMomentumMode.LEGACY" in str(fallback_warns[0].message)
    assert Path(fallback_warns[0].filename).resolve() == Path(__file__).resolve()

    # 4. Partial metadata warns only about the missing attribute
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with DryLBM.from_netcdf(only_vscheme_nc, truncation=3) as m_part1:
            assert m_part1.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
            assert m_part1.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
    assert len(caught) == 1
    assert "hdiff_momentum_mode" in str(caught[0].message)
    assert "vertical_scheme=" not in str(caught[0].message)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with DryLBM.from_netcdf(only_hdiff_nc, truncation=3) as m_part2:
            assert m_part2.vertical_scheme == VerticalScheme.LEGACY_MIDPOINT
            assert m_part2.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
    assert len(caught) == 1
    assert "vertical_scheme" in str(caught[0].message)
    assert "hdiff_momentum_mode=" not in str(caught[0].message)

    # 5. Explicit kwargs or full metadata (to_netcdf / to_xarray / reanalysis attrs) emit NO warning
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with DryLBM.from_netcdf(tagged_nc, truncation=3) as m_tagged:
            assert m_tagged.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
            assert m_tagged.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
        with DryLBM.from_netcdf(reanalysis_nc, truncation=3) as m_rean:
            assert m_rean.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
            assert m_rean.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
        with DryLBM.from_xarray(tagged_ds, truncation=3) as m_xr_tagged:
            assert m_xr_tagged.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
            assert m_xr_tagged.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
        with DryLBM.from_netcdf(
            untagged_nc,
            truncation=3,
            vertical_scheme=VerticalScheme.SIMMONS_BURRIDGE,
            hdiff_momentum_mode=HdiffMomentumMode.SHIFTED,
        ) as m_nc_exp:
            assert m_nc_exp.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
            assert m_nc_exp.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
        with DryLBM.from_xarray(
            untagged_ds,
            truncation=3,
            vertical_scheme=VerticalScheme.SIMMONS_BURRIDGE,
            hdiff_momentum_mode=HdiffMomentumMode.SHIFTED,
        ) as m_xr_exp:
            assert m_xr_exp.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
            assert m_xr_exp.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
        with DryLBM.from_grib(
            untagged_grib,
            truncation=3,
            vertical_scheme=VerticalScheme.SIMMONS_BURRIDGE,
            hdiff_momentum_mode=HdiffMomentumMode.SHIFTED,
        ) as m_grb_exp:
            assert m_grb_exp.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
            assert m_grb_exp.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED


def test_custom_legacy_grib2_export_warns_and_supports_explicit_import(tmp_io_dir: Path) -> None:
    """Custom sigma_half GRIB2 export warns; standard legacy midpoint + legacy hdiff export does not warn."""
    import warnings

    from openlbm import DryLBM, HdiffMomentumMode, VerticalScheme

    rng = np.random.default_rng(4242)
    sigma_desc = np.array([0.8, 0.2], dtype=np.float64)
    sh_custom = np.array([1.0, 0.7, 0.0], dtype=np.float64)

    with DryLBM(
        truncation=3,
        nlev=2,
        sigma=sigma_desc,
        sigma_half=sh_custom,
        vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
        hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
    ) as custom_legacy:
        x = _random_physical_state(custom_legacy, rng)
        La = custom_legacy.apply_operator(x)
        grb_path = tmp_io_dir / "custom_legacy.grib2"

        with pytest.warns(UserWarning, match="non-midpoint sigma_half interfaces"):
            custom_legacy.to_grib(grb_path)

        # Without explicit sigma_half, GRIB2 falls back to midpoint [1.0, 0.5, 0.0]
        with DryLBM.from_grib(grb_path, truncation=3) as m_default:
            assert m_default.vertical_scheme == VerticalScheme.LEGACY_MIDPOINT
            assert m_default.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
            np.testing.assert_allclose(m_default.sigma_half, [1.0, 0.5, 0.0], atol=1e-12)

        # Explicit sigma_half on import restores G, W, and operator
        with DryLBM.from_grib(grb_path, truncation=3, sigma_half=sh_custom) as m_explicit:
            assert m_explicit.vertical_scheme == VerticalScheme.LEGACY_MIDPOINT
            assert m_explicit.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
            np.testing.assert_allclose(m_explicit.sigma_half, sh_custom, atol=1e-15)
            np.testing.assert_allclose(m_explicit.hydro_G, custom_legacy.hydro_G, atol=1e-12)
            np.testing.assert_allclose(m_explicit.omega_W, custom_legacy.omega_W, atol=1e-12)
            Lb = m_explicit.apply_operator(x)
            assert np.linalg.norm(Lb - La) / np.linalg.norm(La) < 1e-5

    # Standard legacy midpoint + legacy momentum mode (no custom interfaces) should NOT warn on to_grib()
    with DryLBM(
        truncation=3,
        nlev=2,
        sigma=sigma_desc,
        vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
        hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
    ) as std_legacy:
        grb_std = tmp_io_dir / "std_legacy.grib2"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            std_legacy.to_grib(grb_std)
        assert not caught, f"Unexpected warnings for round-trippable legacy GRIB2 export: {caught}"


@pytest.mark.parametrize(
    "vertical_scheme",
    ["simmons_burridge", "legacy_midpoint"],
)
def test_custom_sigma_half_and_scheme_roundtrip_operator(
    tmp_io_dir: Path,
    vertical_scheme: str,
) -> None:
    """Custom sigma_half and vertical_scheme survive xarray and NetCDF4 round-trips with identical operator."""
    from conftest import make_zonal_basic_state
    from openlbm import DryLBM, VerticalScheme

    scheme_enum = VerticalScheme[vertical_scheme.upper()]
    sigma_desc = np.array([0.92, 0.72, 0.45, 0.20, 0.05], dtype=np.float64)
    sh_desc = np.array([1.0, 0.84, 0.58, 0.32, 0.12, 0.0], dtype=np.float64)
    rng = np.random.default_rng(777)

    with DryLBM(
        truncation=3,
        nlev=5,
        sigma=sigma_desc,
        sigma_half=sh_desc,
        vertical_scheme=scheme_enum,
    ) as a:
        bs = make_zonal_basic_state(a.lat, a.lon, a.sigma)
        a.set_basic_state(**bs)
        x = _random_physical_state(a, rng)
        La = a.apply_operator(x)

        # xarray round-trip
        ds = a.to_xarray()
        with DryLBM.from_xarray(ds, truncation=3) as b_xr:
            assert b_xr.vertical_scheme == scheme_enum
            np.testing.assert_allclose(b_xr.sigma_half, a.sigma_half, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(b_xr.dsigma, a.dsigma, atol=1e-15, rtol=0.0)
            np.testing.assert_allclose(b_xr.hydro_G, a.hydro_G, atol=1e-14, rtol=0.0)
            np.testing.assert_allclose(b_xr.omega_W, a.omega_W, atol=1e-14, rtol=0.0)
            np.testing.assert_allclose(b_xr.apply_operator(x), La, rtol=1e-14, atol=1e-14)

        # NetCDF4 round-trip
        nc_path = tmp_io_dir / f"custom_{vertical_scheme}.nc"
        a.to_netcdf(nc_path)
        with DryLBM.from_netcdf(nc_path, truncation=3) as b_nc:
            assert b_nc.vertical_scheme == scheme_enum
            np.testing.assert_allclose(b_nc.sigma_half, a.sigma_half, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(b_nc.dsigma, a.dsigma, atol=1e-15, rtol=0.0)
            np.testing.assert_allclose(b_nc.hydro_G, a.hydro_G, atol=1e-14, rtol=0.0)
            np.testing.assert_allclose(b_nc.omega_W, a.omega_W, atol=1e-14, rtol=0.0)
            np.testing.assert_allclose(b_nc.apply_operator(x), La, rtol=1e-14, atol=1e-14)

        # Explicit caller kwargs override persisted metadata
        other = (
            VerticalScheme.LEGACY_MIDPOINT
            if scheme_enum == VerticalScheme.SIMMONS_BURRIDGE
            else VerticalScheme.SIMMONS_BURRIDGE
        )
        with DryLBM.from_xarray(ds, truncation=3, vertical_scheme=other) as b_override:
            assert b_override.vertical_scheme == other


def test_hdiff_momentum_mode_netcdf_and_xarray_roundtrip_and_override(tmp_io_dir: Path) -> None:
    """hdiff_momentum_mode is serialized and recovered in NetCDF4/xarray, with explicit override and LEGACY fallback."""
    xr = pytest.importorskip("xarray")
    from openlbm import DryLBM, HdiffMomentumMode

    # Reproduce T3/L2 resting model with explicit LEGACY (native getter 1) and default hdiff_efold_sec=86400
    with (
        DryLBM(
            truncation=3,
            nlev=2,
            hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
        ) as m_leg,
        DryLBM(
            truncation=3,
            nlev=2,
            hdiff_momentum_mode=HdiffMomentumMode.SHIFTED,
        ) as m_sh,
    ):
        assert m_leg.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
        assert m_leg._lib.openlbm_get_hdiff_momentum_mode(m_leg._handle) == 1
        assert m_sh.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
        assert m_sh._lib.openlbm_get_hdiff_momentum_mode(m_sh._handle) == 0

        # Pure m=0, n=1 vorticity coefficient at level 0
        x = np.zeros(m_leg.state_size, dtype=np.float64)
        x[1] = 1.0
        y_leg = float(m_leg.apply_operator(x)[1])
        y_sh = float(m_sh.apply_operator(x)[1])
        assert not np.isclose(y_leg, y_sh, rtol=1e-3, atol=0.0)

        # 1. LEGACY round-trip via NetCDF4 and xarray preserves mode, native getter, and exact operator action
        nc_leg = tmp_io_dir / "t3l2_legacy.nc"
        m_leg.to_netcdf(nc_leg)
        ds_leg = m_leg.to_xarray()
        assert ds_leg.attrs.get("hdiff_momentum_mode") == "legacy"
        assert read_netcdf(nc_leg)["attrs"].get("hdiff_momentum_mode") == "legacy"

        with DryLBM.from_netcdf(nc_leg, truncation=3) as r_nc_leg:
            assert r_nc_leg.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
            assert r_nc_leg._lib.openlbm_get_hdiff_momentum_mode(r_nc_leg._handle) == 1
            assert float(r_nc_leg.apply_operator(x)[1]) == pytest.approx(y_leg, rel=1e-14, abs=0.0)

        with DryLBM.from_xarray(ds_leg, truncation=3) as r_xr_leg:
            assert r_xr_leg.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
            assert r_xr_leg._lib.openlbm_get_hdiff_momentum_mode(r_xr_leg._handle) == 1
            assert float(r_xr_leg.apply_operator(x)[1]) == pytest.approx(y_leg, rel=1e-14, abs=0.0)

        # 2. SHIFTED round-trip via NetCDF4 and xarray preserves SHIFTED
        nc_sh = tmp_io_dir / "t3l2_shifted.nc"
        m_sh.to_netcdf(nc_sh)
        ds_sh = m_sh.to_xarray()
        assert ds_sh.attrs.get("hdiff_momentum_mode") == "shifted"
        assert read_netcdf(nc_sh)["attrs"].get("hdiff_momentum_mode") == "shifted"

        with DryLBM.from_netcdf(nc_sh, truncation=3) as r_nc_sh:
            assert r_nc_sh.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
            assert r_nc_sh._lib.openlbm_get_hdiff_momentum_mode(r_nc_sh._handle) == 0
            assert float(r_nc_sh.apply_operator(x)[1]) == pytest.approx(y_sh, rel=1e-14, abs=0.0)

        with DryLBM.from_xarray(ds_sh, truncation=3) as r_xr_sh:
            assert r_xr_sh.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
            assert r_xr_sh._lib.openlbm_get_hdiff_momentum_mode(r_xr_sh._handle) == 0
            assert float(r_xr_sh.apply_operator(x)[1]) == pytest.approx(y_sh, rel=1e-14, abs=0.0)

        # 3. Explicit caller override wins in both directions (NetCDF4 and xarray)
        with DryLBM.from_netcdf(nc_leg, truncation=3, hdiff_momentum_mode="shifted") as ov_nc_sh:
            assert ov_nc_sh.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
            assert ov_nc_sh._lib.openlbm_get_hdiff_momentum_mode(ov_nc_sh._handle) == 0
            assert float(ov_nc_sh.apply_operator(x)[1]) == pytest.approx(y_sh, rel=1e-14, abs=0.0)

        with DryLBM.from_xarray(ds_leg, truncation=3, hdiff_momentum_mode="shifted") as ov_xr_sh:
            assert ov_xr_sh.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
            assert ov_xr_sh._lib.openlbm_get_hdiff_momentum_mode(ov_xr_sh._handle) == 0
            assert float(ov_xr_sh.apply_operator(x)[1]) == pytest.approx(y_sh, rel=1e-14, abs=0.0)

        with DryLBM.from_netcdf(nc_sh, truncation=3, hdiff_momentum_mode="legacy") as ov_nc_leg:
            assert ov_nc_leg.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
            assert ov_nc_leg._lib.openlbm_get_hdiff_momentum_mode(ov_nc_leg._handle) == 1
            assert float(ov_nc_leg.apply_operator(x)[1]) == pytest.approx(y_leg, rel=1e-14, abs=0.0)

        with DryLBM.from_xarray(ds_sh, truncation=3, hdiff_momentum_mode="legacy") as ov_xr_leg:
            assert ov_xr_leg.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
            assert ov_xr_leg._lib.openlbm_get_hdiff_momentum_mode(ov_xr_leg._handle) == 1
            assert float(ov_xr_leg.apply_operator(x)[1]) == pytest.approx(y_leg, rel=1e-14, abs=0.0)

        # 4. Older NetCDF4/xarray files lacking hdiff_momentum_mode default to LEGACY (no silent physics change)
        bs = m_leg.get_basic_state()
        nc_old = tmp_io_dir / "t3l2_no_hdiff_attr.nc"
        write_netcdf(
            nc_old,
            bs,
            sigma=m_leg.sigma,
            sigma_half=m_leg.sigma_half,
            lat=m_leg.lat,
            lon=m_leg.lon,
            attrs={"truncation": 3, "nlev": 2, "vertical_scheme": "simmons_burridge"},
        )
        with DryLBM.from_netcdf(nc_old, truncation=3) as old_nc_default:
            assert old_nc_default.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
            assert old_nc_default._lib.openlbm_get_hdiff_momentum_mode(old_nc_default._handle) == 1
            assert float(old_nc_default.apply_operator(x)[1]) == pytest.approx(
                y_leg, rel=1e-14, abs=0.0
            )

        with DryLBM.from_netcdf(nc_old, truncation=3, hdiff_momentum_mode="shifted") as old_nc_ov:
            assert old_nc_ov.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
            assert old_nc_ov._lib.openlbm_get_hdiff_momentum_mode(old_nc_ov._handle) == 0

        ds_old = xr.Dataset(
            ds_leg.data_vars, coords=ds_leg.coords, attrs={"truncation": 3, "nlev": 2}
        )
        with DryLBM.from_xarray(ds_old, truncation=3) as old_xr_default:
            assert old_xr_default.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
            assert old_xr_default._lib.openlbm_get_hdiff_momentum_mode(old_xr_default._handle) == 1
            assert float(old_xr_default.apply_operator(x)[1]) == pytest.approx(
                y_leg, rel=1e-14, abs=0.0
            )

        # 5. Invalid hdiff_momentum_mode attribute in file/dataset raises ValueError
        nc_bad = tmp_io_dir / "t3l2_bad_hdiff_attr.nc"
        write_netcdf(
            nc_bad,
            bs,
            sigma=m_leg.sigma,
            sigma_half=m_leg.sigma_half,
            lat=m_leg.lat,
            lon=m_leg.lon,
            attrs={"truncation": 3, "nlev": 2, "hdiff_momentum_mode": "bogus_mode"},
        )
        with pytest.raises(ValueError, match="hdiff_momentum_mode"):
            DryLBM.from_netcdf(nc_bad, truncation=3)

        ds_bad = xr.Dataset(
            ds_leg.data_vars,
            coords=ds_leg.coords,
            attrs={"truncation": 3, "nlev": 2, "hdiff_momentum_mode": "bogus_mode"},
        )
        with pytest.raises(ValueError, match="hdiff_momentum_mode"):
            DryLBM.from_xarray(ds_bad, truncation=3)


def test_hdiff_momentum_mode_and_spectral_truncate_provenance_are_independent(
    tmp_io_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """hdiff_momentum_mode metadata and payload-only spectral_truncate provenance compose independently."""
    pytest.importorskip("xarray")
    from openlbm import DryLBM, HdiffMomentumMode

    with DryLBM(
        truncation=3,
        nlev=2,
        nlat=8,
        nlon=16,
        hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
    ) as m_leg:
        lam = np.deg2rad(m_leg.lon)
        T_raw = np.broadcast_to(
            (280.0 + 3.0 * np.cos(5.0 * lam))[None, None, :],
            (m_leg.nlev, m_leg.nlat, m_leg.nlon),
        ).copy()
        m_leg.set_basic_state(T=T_raw, spectral_truncate=True)
        assert m_leg.spectral_truncate is True
        assert m_leg.hdiff_momentum_mode == HdiffMomentumMode.LEGACY

        # Basic-state snapshot emits BOTH hdiff_momentum_mode and spectral_truncate=True
        ds_snap = m_leg.to_xarray()
        assert ds_snap.attrs["hdiff_momentum_mode"] == "legacy"
        assert ds_snap.attrs["spectral_truncate"] is True
        nc_snap = tmp_io_dir / "t3l2_leg_proj_snap.nc"
        m_leg.to_netcdf(nc_snap)
        nc_snap_attrs = read_netcdf(nc_snap)["attrs"]
        assert nc_snap_attrs["hdiff_momentum_mode"] == "legacy"
        assert int(nc_snap_attrs["spectral_truncate"]) == 1

        # Arbitrary unprojected result emits hdiff_momentum_mode="legacy" ONLY, never spectral_truncate
        ds_arb = m_leg.to_xarray({"T": T_raw})
        assert ds_arb.attrs["hdiff_momentum_mode"] == "legacy"
        assert "spectral_truncate" not in ds_arb.attrs
        nc_arb = tmp_io_dir / "t3l2_leg_arb_res.nc"
        m_leg.to_netcdf(nc_arb, {"T": T_raw})
        nc_arb_attrs = read_netcdf(nc_arb)["attrs"]
        assert nc_arb_attrs["hdiff_momentum_mode"] == "legacy"
        assert "spectral_truncate" not in nc_arb_attrs

        recorded_flags: list[bool] = []
        orig_set_basic_state = DryLBM.set_basic_state

        def _spy_set_basic_state(self, *args, **kwargs):
            recorded_flags.append(bool(kwargs.get("spectral_truncate", False)))
            return orig_set_basic_state(self, *args, **kwargs)

        monkeypatch.setattr(DryLBM, "set_basic_state", _spy_set_basic_state)

        # Reloading snapshot preserves saved truncation=3, spectral_truncate=True (without re-projecting),
        # and allows independent hdiff_momentum_mode override.
        with DryLBM.from_xarray(ds_snap, hdiff_momentum_mode="shifted") as r_ov:
            assert recorded_flags[-1] is False
            assert r_ov.truncation == 3
            assert r_ov.spectral_truncate is True
            assert r_ov.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED

        # Reloading arbitrary unprojected result preserves hdiff_momentum_mode=LEGACY
        # and does NOT re-project the arbitrary array or set spectral_truncate=True.
        with DryLBM.from_netcdf(nc_arb) as r_arb:
            assert recorded_flags[-1] is False
            assert r_arb.truncation == 3
            assert r_arb.spectral_truncate is False
            assert r_arb.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
            np.testing.assert_allclose(r_arb.get_basic_state()["T"], T_raw, rtol=1e-12, atol=1e-12)


def test_explicit_default_l20_sigma_recognizes_published_interfaces() -> None:
    """Explicitly passing the default L20 full sigma table (desc or asc) uses exact CCSR/NIES interfaces."""
    from openlbm import DryLBM

    rng = np.random.default_rng(31415)
    with DryLBM(truncation=3, nlev=20) as ref:
        x = _random_physical_state(ref, rng)
        L_ref = ref.apply_operator(x)

        # Descending explicit default L20 sigma without sigma_half
        with DryLBM(truncation=3, nlev=20, sigma=ref.sigma.copy()) as m_desc:
            np.testing.assert_allclose(m_desc.sigma_half, ref.sigma_half, atol=1e-15, rtol=0.0)
            np.testing.assert_allclose(m_desc.dsigma, ref.dsigma, atol=1e-15, rtol=0.0)
            np.testing.assert_allclose(m_desc.hydro_G, ref.hydro_G, atol=1e-14, rtol=0.0)
            np.testing.assert_allclose(m_desc.omega_W, ref.omega_W, atol=1e-14, rtol=0.0)
            np.testing.assert_allclose(m_desc.apply_operator(x), L_ref, rtol=1e-14, atol=1e-14)

        # Ascending explicit default L20 sigma without sigma_half
        with DryLBM(truncation=3, nlev=20, sigma=ref.sigma[::-1].copy()) as m_asc:
            np.testing.assert_allclose(m_asc.sigma_half, ref.sigma_half[::-1], atol=1e-15, rtol=0.0)
            np.testing.assert_allclose(m_asc.dsigma, ref.dsigma[::-1], atol=1e-15, rtol=0.0)
            np.testing.assert_allclose(m_asc.hydro_G, ref.hydro_G[::-1, ::-1], atol=1e-14, rtol=0.0)
            np.testing.assert_allclose(m_asc.omega_W, ref.omega_W[::-1, ::-1], atol=1e-14, rtol=0.0)


def test_write_netcdf_replaces_destination_symlink_without_modifying_target(
    tmp_io_dir: Path,
) -> None:
    """write_netcdf must atomically replace a destination symlink without modifying its target."""
    canary = tmp_io_dir / "canary.txt"
    canary.write_text("OPENLBM_CANARY_KEEP", encoding="utf-8")
    out_path = tmp_io_dir / "out.nc"
    _symlink_or_skip(canary, out_path)

    fields, sigma, lat, lon = _sample_fields(nlev=2, nlat=4, nlon=8)
    written = write_netcdf(out_path, fields, sigma=sigma, lat=lat, lon=lon)

    assert written == out_path
    assert canary.read_text(encoding="utf-8") == "OPENLBM_CANARY_KEEP"
    assert not out_path.is_symlink() and out_path.is_file()
    data = read_netcdf(out_path)
    np.testing.assert_allclose(data["fields"]["ps"], fields["ps"])
    assert {p.name for p in tmp_io_dir.iterdir()} == {canary.name, out_path.name}


def test_write_netcdf_replaces_existing_regular_file(tmp_io_dir: Path) -> None:
    """write_netcdf cleanly overwrites an existing regular file and removes temp artifacts."""
    out_path = tmp_io_dir / "existing.nc"
    write_netcdf(out_path, {"ps": np.ones((4, 8), dtype=np.float64)})

    updated = np.full((4, 8), 2.5, dtype=np.float64)
    written = write_netcdf(out_path, {"ps": updated})

    assert written == out_path
    assert not out_path.is_symlink() and out_path.is_file()
    data = read_netcdf(out_path)
    np.testing.assert_allclose(data["fields"]["ps"], updated)
    assert {p.name for p in tmp_io_dir.iterdir()} == {out_path.name}


def test_write_netcdf_retries_on_temp_dir_collision_with_symlink(
    tmp_io_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exclusive temp dir creation refuses to follow a colliding symlink and retries."""
    tokens = iter(["deadbeefcafebabe", "0123456789abcdef"])
    monkeypatch.setattr("openlbm.io.secrets.token_hex", lambda _n: next(tokens))

    canary_dir = tmp_io_dir / "canary_dir"
    canary_dir.mkdir()
    canary = canary_dir / "output.nc"
    canary.write_bytes(b"CANARY_ORIGINAL_CONTENT\n")

    colliding_symlink = tmp_io_dir / ".openlbm-nc-deadbeefcafebabe"
    _symlink_or_skip(canary_dir, colliding_symlink, target_is_directory=True)

    out_path = tmp_io_dir / "out.nc"
    ps = np.full((4, 8), 101325.0, dtype=np.float64)
    written = write_netcdf(out_path, {"ps": ps})

    assert written == out_path
    assert canary.read_bytes() == b"CANARY_ORIGINAL_CONTENT\n"
    assert colliding_symlink.is_symlink()
    assert not out_path.is_symlink() and out_path.is_file()
    data = read_netcdf(out_path)
    np.testing.assert_allclose(data["fields"]["ps"], ps)
    assert {p.name for p in tmp_io_dir.iterdir()} == {
        canary_dir.name,
        colliding_symlink.name,
        out_path.name,
    }


def test_write_netcdf_cleans_up_temp_artifacts_on_error(
    tmp_io_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """write_netcdf removes its temp file and private temp dir on mid-write failure."""
    netCDF4 = pytest.importorskip("netCDF4")
    real_dataset = netCDF4.Dataset

    class _FailingDataset:
        def __init__(self, filename: str, *args, **kwargs):
            self._ds = real_dataset(filename, *args, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self._ds.close()
            return False

        def setncattr(self, name: str, value):
            if name == "boom":
                raise RuntimeError("simulated NetCDF4 write failure")
            return self._ds.setncattr(name, value)

        def __getattr__(self, item: str):
            return getattr(self._ds, item)

    monkeypatch.setattr("openlbm.io.netCDF4.Dataset", _FailingDataset)

    canary = tmp_io_dir / "canary.txt"
    canary.write_text("OPENLBM_CANARY_KEEP", encoding="utf-8")
    out_path = tmp_io_dir / "out.nc"
    _symlink_or_skip(canary, out_path)

    with pytest.raises(RuntimeError, match="simulated NetCDF4 write failure"):
        write_netcdf(
            out_path,
            {"ps": np.zeros((4, 8), dtype=np.float64)},
            attrs={"boom": "trigger"},
        )

    # Symlink and canary must remain untouched and no temp artifacts may remain
    assert out_path.is_symlink()
    assert canary.read_text(encoding="utf-8") == "OPENLBM_CANARY_KEEP"
    assert {p.name for p in tmp_io_dir.iterdir()} == {canary.name, out_path.name}


def test_write_netcdf_portable_fallback_without_dir_fd(
    tmp_io_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Portable path-based fallback preserves symlink replacement, collision retry, and cleanup."""
    monkeypatch.setattr("openlbm.io._supports_dir_fd", lambda: False)

    tokens = iter(["deadbeefcafebabe", "0123456789abcdef"])
    monkeypatch.setattr("openlbm.io.secrets.token_hex", lambda _n: next(tokens))

    canary = tmp_io_dir / "canary.txt"
    canary.write_text("OPENLBM_CANARY_KEEP", encoding="utf-8")
    out_path = tmp_io_dir / "fallback.nc"
    _symlink_or_skip(canary, out_path)
    colliding_symlink = tmp_io_dir / ".openlbm-nc-deadbeefcafebabe"
    _symlink_or_skip(canary, colliding_symlink)

    ps = np.full((4, 8), 42.0, dtype=np.float64)
    written = write_netcdf(out_path, {"ps": ps})

    assert written == out_path
    assert canary.read_text(encoding="utf-8") == "OPENLBM_CANARY_KEEP"
    assert not out_path.is_symlink() and out_path.is_file()
    assert colliding_symlink.is_symlink()
    np.testing.assert_allclose(read_netcdf(out_path)["fields"]["ps"], ps)
    assert {p.name for p in tmp_io_dir.iterdir()} == {
        canary.name,
        out_path.name,
        colliding_symlink.name,
    }

    # Verify cleanup on error in portable fallback mode
    monkeypatch.setattr("openlbm.io.secrets.token_hex", lambda _n: "fedcba9876543210")

    def _boom_dataset(*_args, **_kwargs):
        raise RuntimeError("simulated fallback open failure")

    monkeypatch.setattr("openlbm.io.netCDF4.Dataset", _boom_dataset)
    err_path = tmp_io_dir / "fallback_err.nc"
    with pytest.raises(RuntimeError, match="simulated fallback open failure"):
        write_netcdf(err_path, {"ps": ps})

    assert not err_path.exists()
    assert {p.name for p in tmp_io_dir.iterdir()} == {
        canary.name,
        out_path.name,
        colliding_symlink.name,
    }


@pytest.mark.skipif(
    os.name == "nt",
    reason="POSIX umask permissions are not applicable on Windows",
)
@pytest.mark.parametrize(
    ("mask", "expected_mode"),
    [
        (0o022, 0o644),
        (0o002, 0o664),
        (0o027, 0o640),
        (0o077, 0o600),
    ],
)
def test_write_netcdf_preserves_umask_permissions(
    tmp_io_dir: Path,
    mask: int,
    expected_mode: int,
) -> None:
    """Normal new-file creation in write_netcdf honors the active process umask."""
    out_path = tmp_io_dir / f"out_{mask:03o}.nc"
    old_mask = os.umask(mask)
    try:
        written = write_netcdf(out_path, {"ps": np.zeros((4, 8), dtype=np.float64)})
    finally:
        os.umask(old_mask)

    assert written == out_path
    assert not out_path.is_symlink() and out_path.is_file()
    assert stat.S_IMODE(out_path.stat().st_mode) == expected_mode


@pytest.mark.skipif(
    os.name == "nt",
    reason="POSIX umask permissions are not applicable on Windows",
)
@pytest.mark.parametrize("use_dir_fd", [True, False])
def test_write_netcdf_preserves_staging_dir_traversal_under_masking_umask(
    tmp_io_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_dir_fd: bool,
) -> None:
    """NetCDF private staging dir remains owner-traversable under umask 0177 without changing umask."""
    if not use_dir_fd:
        monkeypatch.setattr("openlbm.io._supports_dir_fd", lambda: False)

    out_path = tmp_io_dir / f"out_0177_{use_dir_fd}.nc"
    real_umask = os.umask
    old_mask = real_umask(0o177)
    try:

        def _forbid_umask(_mask: int) -> int:
            raise AssertionError("write_netcdf must not call os.umask")

        with monkeypatch.context() as mp:
            mp.setattr("openlbm.io.os.umask", _forbid_umask)
            written = write_netcdf(out_path, {"ps": np.zeros((4, 8), dtype=np.float64)})
    finally:
        real_umask(old_mask)

    assert written == out_path
    assert not out_path.is_symlink() and out_path.is_file()
    assert stat.S_IMODE(out_path.stat().st_mode) == 0o600
    assert {p.name for p in tmp_io_dir.iterdir()} == {out_path.name}


@pytest.mark.skipif(
    os.name == "nt",
    reason="POSIX file mode permissions are not applicable on Windows",
)
@pytest.mark.parametrize("use_dir_fd", [True, False])
def test_write_netcdf_preserves_existing_private_regular_file_mode(
    tmp_io_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_dir_fd: bool,
) -> None:
    """Replacing an existing 0600 regular file must not widen its permissions under a 0022 umask."""
    if not use_dir_fd:
        monkeypatch.setattr("openlbm.io._supports_dir_fd", lambda: False)

    out_path = tmp_io_dir / f"private_{use_dir_fd}.nc"
    write_netcdf(out_path, {"ps": np.ones((4, 8), dtype=np.float64)})
    os.chmod(out_path, 0o600)
    assert stat.S_IMODE(out_path.stat().st_mode) == 0o600

    updated = np.full((4, 8), 3.25, dtype=np.float64)
    old_mask = os.umask(0o022)
    try:
        written = write_netcdf(out_path, {"ps": updated})
    finally:
        os.umask(old_mask)

    assert written == out_path
    assert not out_path.is_symlink() and out_path.is_file()
    assert stat.S_IMODE(out_path.stat().st_mode) == 0o600
    np.testing.assert_allclose(read_netcdf(out_path)["fields"]["ps"], updated)
    assert {p.name for p in tmp_io_dir.iterdir()} == {out_path.name}


@pytest.mark.skipif(
    os.name == "nt",
    reason="POSIX file mode permissions are not applicable on Windows",
)
def test_write_netcdf_mode_preservation_does_not_follow_destination_symlink_and_respects_stricter_umask(
    tmp_io_dir: Path,
) -> None:
    """Mode preservation ignores destination symlinks and conservatively honors stricter umasks."""
    # Destination symlink pointing to a 0600 target must not be followed for mode or content
    canary = tmp_io_dir / "private_canary.txt"
    canary.write_text("OPENLBM_CANARY_KEEP", encoding="utf-8")
    os.chmod(canary, 0o600)
    symlink_out = tmp_io_dir / "symlink_out.nc"
    os.symlink(canary, symlink_out)

    old_mask = os.umask(0o022)
    try:
        write_netcdf(symlink_out, {"ps": np.ones((4, 8), dtype=np.float64)})
    finally:
        os.umask(old_mask)

    assert canary.read_text(encoding="utf-8") == "OPENLBM_CANARY_KEEP"
    assert stat.S_IMODE(canary.stat().st_mode) == 0o600
    assert not symlink_out.is_symlink() and symlink_out.is_file()
    assert stat.S_IMODE(symlink_out.stat().st_mode) == 0o644

    # Existing 0644 regular file replaced under stricter 0077 umask is conservatively restricted to 0600
    existing_out = tmp_io_dir / "widened_existing.nc"
    write_netcdf(existing_out, {"ps": np.ones((4, 8), dtype=np.float64)})
    os.chmod(existing_out, 0o644)

    old_mask = os.umask(0o077)
    try:
        write_netcdf(existing_out, {"ps": np.full((4, 8), 2.0, dtype=np.float64)})
    finally:
        os.umask(old_mask)

    assert stat.S_IMODE(existing_out.stat().st_mode) == 0o600


@pytest.mark.skipif(
    os.name == "nt",
    reason="Windows MAX_PATH limits full path length to 260 characters",
)
@pytest.mark.parametrize("basename", ["x" * 234 + ".nc", "x" * 252 + ".nc"])
def test_write_netcdf_long_destination_basename(tmp_io_dir: Path, basename: str) -> None:
    """write_netcdf uses a short bounded sibling temp dir so long basenames succeed."""
    out_path = tmp_io_dir / basename
    ps = np.ones((4, 8), dtype=np.float64)
    written = write_netcdf(out_path, {"ps": ps})

    assert written == out_path
    assert not out_path.is_symlink() and out_path.is_file()
    np.testing.assert_allclose(read_netcdf(out_path)["fields"]["ps"], ps)
    assert {p.name for p in tmp_io_dir.iterdir()} == {basename}


def test_cli_convert_replaces_netcdf_destination_symlink(tmp_io_dir: Path) -> None:
    """openlbm convert replaces a pre-existing NetCDF4 destination symlink without touching its target."""
    from openlbm.cli import main as cli_main

    fields, sigma, lat, lon = _sample_fields(nlev=2, nlat=4, nlon=8)
    in_nc = tmp_io_dir / "input.nc"
    write_netcdf(in_nc, fields, sigma=sigma, lat=lat, lon=lon)

    canary = tmp_io_dir / "canary.txt"
    canary.write_text("OPENLBM_CANARY_KEEP", encoding="utf-8")
    out_nc = tmp_io_dir / "converted.nc"
    _symlink_or_skip(canary, out_nc)

    rc = cli_main(["convert", str(in_nc), str(out_nc)])
    assert rc == 0
    assert canary.read_text(encoding="utf-8") == "OPENLBM_CANARY_KEEP"
    assert not out_nc.is_symlink() and out_nc.is_file()
    data = read_netcdf(out_nc)
    np.testing.assert_allclose(data["fields"]["ps"], fields["ps"])
    assert {p.name for p in tmp_io_dir.iterdir()} == {
        in_nc.name,
        canary.name,
        out_nc.name,
    }


def test_symlink_or_skip_skips_on_windows_privilege_error(
    tmp_io_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_symlink_or_skip skips when Windows raises WinError 1314."""

    def _raise_winerror(*_args: Any, **_kwargs: Any) -> None:
        exc = OSError(errno.EACCES, "A required privilege is not held by the client")
        exc.winerror = _WINERROR_PRIVILEGE_NOT_HELD
        raise exc

    monkeypatch.setattr(os, "symlink", _raise_winerror, raising=False)

    with pytest.raises(pytest.skip.Exception, match="elevated privileges"):
        _symlink_or_skip(tmp_io_dir / "src", tmp_io_dir / "dst")


def test_symlink_or_skip_skips_on_not_implemented_or_missing(
    tmp_io_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_symlink_or_skip skips on NotImplementedError or when os.symlink is unavailable."""

    def _raise_not_implemented(*_args: Any, **_kwargs: Any) -> None:
        raise NotImplementedError("symlinks unsupported")

    monkeypatch.setattr(os, "symlink", _raise_not_implemented, raising=False)
    with pytest.raises(pytest.skip.Exception, match="not supported"):
        _symlink_or_skip(tmp_io_dir / "src", tmp_io_dir / "dst")

    monkeypatch.delattr(os, "symlink", raising=False)
    with pytest.raises(pytest.skip.Exception, match="not available"):
        _symlink_or_skip(tmp_io_dir / "src", tmp_io_dir / "dst")


def test_symlink_or_skip_reraises_unrelated_oserror(
    tmp_io_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_symlink_or_skip re-raises non-privilege OSError exceptions such as FileExistsError."""

    def _raise_file_exists(*_args: Any, **_kwargs: Any) -> None:
        raise FileExistsError(errno.EEXIST, "File exists")

    monkeypatch.setattr(os, "symlink", _raise_file_exists, raising=False)

    with pytest.raises(FileExistsError):
        _symlink_or_skip(tmp_io_dir / "src", tmp_io_dir / "dst")


def test_symlink_or_skip_forwards_target_is_directory(
    tmp_io_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_symlink_or_skip forwards target_is_directory to os.symlink."""
    recorded: list[tuple[Any, Any, bool]] = []

    def _record_symlink(src: Any, dst: Any, *, target_is_directory: bool = False) -> None:
        recorded.append((src, dst, target_is_directory))

    monkeypatch.setattr(os, "symlink", _record_symlink, raising=False)

    src = tmp_io_dir / "dir_target"
    dst = tmp_io_dir / "dir_link"
    _symlink_or_skip(src, dst, target_is_directory=True)

    assert recorded == [(src, dst, True)]


def _make_wave1_basic_state(
    lat_deg: np.ndarray, lon_deg: np.ndarray, sigma: np.ndarray
) -> dict[str, np.ndarray]:
    """Create a zonally asymmetric basic state with strong wave-1 eddies."""
    from conftest import make_zonal_basic_state

    bs = make_zonal_basic_state(lat_deg, lon_deg, sigma)
    lat_rad = np.deg2rad(lat_deg)
    lon_rad = np.deg2rad(lon_deg)
    vert_u = np.exp(-0.5 * ((sigma - 0.30) / 0.20) ** 2)[:, None, None]
    vert_t = np.sin(np.pi * np.clip(sigma, 0.0, 1.0))[:, None, None]
    cos_lat2 = (np.cos(lat_rad) ** 2)[None, :, None]

    bs["u"] = np.ascontiguousarray(
        bs["u"] + 8.0 * vert_u * cos_lat2 * np.cos(lon_rad)[None, None, :]
    )
    bs["v"] = np.ascontiguousarray(
        bs["v"] + 4.0 * vert_u * cos_lat2 * np.sin(lon_rad)[None, None, :]
    )
    bs["T"] = np.ascontiguousarray(
        bs["T"] + 10.0 * vert_t * cos_lat2 * np.cos(lon_rad - 0.5)[None, None, :]
    )
    bs["ps"] = np.ascontiguousarray(
        bs["ps"] + 400.0 * (np.cos(lat_rad)[:, None] ** 2) * np.cos(lon_rad)[None, :]
    )
    return bs


def test_from_io_normalizes_minus180_to_180_longitudes_and_combined_flips(
    tmp_io_dir: Path,
) -> None:
    """DryLBM.from_netcdf/from_xarray align [-180, 180) with flipped sigma/lat while raw I/O stays lossless."""
    from openlbm import DryLBM
    from openlbm.io import from_xarray

    with DryLBM(truncation=10, nlev=5) as ref:
        bs_ref = _make_wave1_basic_state(ref.lat, ref.lon, ref.sigma)
        half = ref.nlon // 2
        lon_180 = np.where(ref.lon >= 180.0, ref.lon - 360.0, ref.lon)
        lon_180 = np.roll(lon_180, half)
        assert lon_180[0] == pytest.approx(-180.0)
        assert lon_180[-1] == pytest.approx(180.0 - 360.0 / ref.nlon)

        sigma_asc = ref.sigma[::-1].copy()
        lat_ns = ref.lat[::-1].copy()
        bs_shifted = {
            "u": np.roll(np.flip(bs_ref["u"], axis=(0, 1)), half, axis=-1).copy(),
            "v": np.roll(np.flip(bs_ref["v"], axis=(0, 1)), half, axis=-1).copy(),
            "T": np.roll(np.flip(bs_ref["T"], axis=(0, 1)), half, axis=-1).copy(),
            "ps": np.roll(np.flip(bs_ref["ps"], axis=0), half, axis=-1).copy(),
        }

        nc_path = tmp_io_dir / "basic_minus180.nc"
        write_netcdf(nc_path, bs_shifted, sigma=sigma_asc, lat=lat_ns, lon=lon_180)
        ds = to_xarray(bs_shifted, sigma=sigma_asc, lat=lat_ns, lon=lon_180)

        # Low-level readers remain lossless and preserve [-180, 180) coordinates verbatim.
        np.testing.assert_allclose(read_netcdf(nc_path)["lon"], lon_180, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(from_xarray(ds)["lon"], lon_180, rtol=1e-12, atol=1e-12)

        with DryLBM.from_netcdf(nc_path, truncation=10) as m_nc:
            bs_nc = m_nc.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                np.testing.assert_allclose(bs_nc[key], bs_ref[key], rtol=1e-10, atol=1e-10)

        with DryLBM.from_xarray(ds, truncation=10) as m_xr:
            bs_xr = m_xr.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                np.testing.assert_allclose(bs_xr[key], bs_ref[key], rtol=1e-10, atol=1e-10)


@pytest.mark.grib
def test_from_grib_normalizes_minus180_to_180_longitudes_and_combined_flips(
    tmp_io_dir: Path,
) -> None:
    """DryLBM.from_grib aligns [-180, 180) with flipped sigma/lat while raw GRIB2 I/O stays lossless."""
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=5) as ref:
        bs_ref = _make_wave1_basic_state(ref.lat, ref.lon, ref.sigma)
        half = ref.nlon // 2
        lon_180 = np.where(ref.lon >= 180.0, ref.lon - 360.0, ref.lon)
        lon_180 = np.roll(lon_180, half)

        sigma_asc = ref.sigma[::-1].copy()
        lat_ns = ref.lat[::-1].copy()
        bs_shifted = {
            "u": np.roll(np.flip(bs_ref["u"], axis=(0, 1)), half, axis=-1).copy(),
            "v": np.roll(np.flip(bs_ref["v"], axis=(0, 1)), half, axis=-1).copy(),
            "T": np.roll(np.flip(bs_ref["T"], axis=(0, 1)), half, axis=-1).copy(),
            "ps": np.roll(np.flip(bs_ref["ps"], axis=0), half, axis=-1).copy(),
        }

        grb_path = tmp_io_dir / "basic_minus180.grib2"
        write_grib(
            grb_path, bs_shifted, sigma=sigma_asc, lat=lat_ns, lon=lon_180, bits_per_value=24
        )

        np.testing.assert_allclose(read_grib(grb_path)["lon"], lon_180, rtol=1e-4, atol=1e-3)

        with DryLBM.from_grib(grb_path, truncation=10) as m_grb:
            bs_grb = m_grb.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                span = max(float(np.ptp(bs_ref[key])), 1.0)
                max_err = float(np.max(np.abs(bs_grb[key] - bs_ref[key])))
                assert max_err / span < 1e-4


def test_orient_fields_and_read_forcing_preserve_peak_longitude(tmp_io_dir: Path) -> None:
    """orient_fields and NetCDF read_forcing keep tropical Pacific heating peak at 180.0 deg E."""
    from conftest import make_gill_heating
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=5) as model:
        q_ref = make_gill_heating(model.lat, model.lon, model.sigma, lon0_deg=180.0, lat0_deg=0.0)
        ref_peak_lon = float(model.lon[np.unravel_index(np.argmax(q_ref), q_ref.shape)[-1]])
        assert ref_peak_lon == pytest.approx(180.0)

        half = model.nlon // 2
        lon_180 = np.roll(np.where(model.lon >= 180.0, model.lon - 360.0, model.lon), half)
        q_180 = np.roll(q_ref, half, axis=-1)

        # 1. orient_fields on [-180, 180) and arbitrary cyclic shifts
        for shift, lon_in in (
            (half, lon_180),
            (7, np.roll(model.lon, 7)),
            (23, np.roll(model.lon, 23) - 360.0),
        ):
            q_in = np.roll(q_ref, shift, axis=-1)
            oriented = model.orient_fields(
                {
                    "fields": {"forcing_T": q_in.astype(np.float32)},
                    "sigma": model.sigma,
                    "lat": model.lat,
                    "lon": lon_in,
                }
            )
            q_out = oriented["forcing_T"]
            assert q_out.dtype == np.float64 and q_out.flags["C_CONTIGUOUS"]
            peak_lon = float(model.lon[np.unravel_index(np.argmax(q_out), q_out.shape)[-1]])
            assert peak_lon == pytest.approx(180.0)
            np.testing.assert_allclose(q_out, q_ref, rtol=1e-6, atol=1e-12)

        # 2. read_forcing via NetCDF4
        nc_path = tmp_io_dir / "forcing_minus180.nc"
        write_netcdf(nc_path, {"forcing_T": q_180}, sigma=model.sigma, lat=model.lat, lon=lon_180)

        f_nc = model.read_forcing(nc_path)["forcing_T"]
        assert f_nc is not None
        peak_nc = float(model.lon[np.unravel_index(np.argmax(f_nc), f_nc.shape)[-1]])
        assert peak_nc == pytest.approx(180.0)
        np.testing.assert_allclose(f_nc, q_ref, rtol=1e-12, atol=1e-15)


@pytest.mark.grib
def test_read_forcing_grib_preserves_peak_longitude(tmp_io_dir: Path) -> None:
    """GRIB2 read_forcing keeps tropical Pacific heating peak at 180.0 deg E."""
    from conftest import make_gill_heating
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=5) as model:
        q_ref = make_gill_heating(model.lat, model.lon, model.sigma, lon0_deg=180.0, lat0_deg=0.0)
        half = model.nlon // 2
        lon_180 = np.roll(np.where(model.lon >= 180.0, model.lon - 360.0, model.lon), half)
        q_180 = np.roll(q_ref, half, axis=-1)

        grb_path = tmp_io_dir / "forcing_minus180.grib2"
        write_grib(
            grb_path,
            {"forcing_T": q_180},
            sigma=model.sigma,
            lat=model.lat,
            lon=lon_180,
            bits_per_value=24,
        )

        f_grb = model.read_forcing(grb_path)["forcing_T"]
        assert f_grb is not None
        peak_grb = float(model.lon[np.unravel_index(np.argmax(f_grb), f_grb.shape)[-1]])
        assert peak_grb == pytest.approx(180.0)
        span = max(float(np.ptp(q_ref)), 1e-15)
        assert float(np.max(np.abs(f_grb - q_ref))) / span < 1e-5


def test_orient_fields_reversed_edge_wrapped_and_grib2_quantized_longitudes() -> None:
    """orient_fields supports reversed E->W, (0, 360], -0.0, and GRIB2 microdegree-quantized longitudes."""
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=4) as model:
        bs_ref = _make_wave1_basic_state(model.lat, model.lon, model.sigma)
        u_ref = bs_ref["u"]
        ps_ref = bs_ref["ps"]

        # 1. Reversed east-to-west [360 - dlon, ..., 0]
        lon_rev_360 = model.lon[::-1].copy()
        res_rev = model.orient_fields(
            {
                "fields": {"u": u_ref[:, :, ::-1], "ps": ps_ref[:, ::-1]},
                "sigma": model.sigma,
                "lat": model.lat,
                "lon": lon_rev_360,
            }
        )
        assert res_rev["u"].dtype == np.float64 and res_rev["u"].flags["C_CONTIGUOUS"]
        assert res_rev["ps"].dtype == np.float64 and res_rev["ps"].flags["C_CONTIGUOUS"]
        np.testing.assert_array_equal(res_rev["u"], u_ref)
        np.testing.assert_array_equal(res_rev["ps"], ps_ref)

        # 2. Reversed [-180, 180)
        half = model.nlon // 2
        lon_180 = np.roll(np.where(model.lon >= 180.0, model.lon - 360.0, model.lon), half)
        lon_rev_180 = lon_180[::-1].copy()
        u_rev_180 = np.roll(u_ref, half, axis=-1)[:, :, ::-1]
        res_rev_180 = model.orient_fields(
            {"fields": {"u": u_rev_180}, "sigma": model.sigma, "lat": model.lat, "lon": lon_rev_180}
        )
        np.testing.assert_array_equal(res_rev_180["u"], u_ref)

        # 3. (0, 360] with 360.0 wrapping cleanly to 0.0 and -0.0 normalized
        lon_0_360_closed = np.roll(model.lon, -1)
        lon_0_360_closed[-1] = 360.0
        res_closed = model.orient_fields(
            {
                "fields": {"u": np.roll(u_ref, -1, axis=-1)},
                "sigma": model.sigma,
                "lat": model.lat,
                "lon": lon_0_360_closed,
            }
        )
        np.testing.assert_array_equal(res_closed["u"], u_ref)

        lon_neg_zero = model.lon.copy()
        lon_neg_zero[0] = -0.0
        res_neg_zero = model.orient_fields(
            {"fields": {"u": u_ref}, "sigma": model.sigma, "lat": model.lat, "lon": lon_neg_zero}
        )
        np.testing.assert_array_equal(res_neg_zero["u"], u_ref)

        # 4. GRIB2 quantization jitter (< 1e-3 deg), including -5e-4 wrapping near 0/360
        jitter = np.linspace(-5e-4, 5e-4, model.nlon)
        lon_quantized = np.roll(lon_180, 3) + jitter
        u_quantized = np.roll(np.roll(u_ref, half, axis=-1), 3, axis=-1)
        res_quantized = model.orient_fields(
            {
                "fields": {"u": u_quantized},
                "sigma": model.sigma,
                "lat": model.lat,
                "lon": lon_quantized,
            }
        )
        np.testing.assert_array_equal(res_quantized["u"], u_ref)


def test_orient_fields_lon_none_is_noop_and_contiguous_float64() -> None:
    """When lon is omitted or None, orient_fields leaves axis=-1 untouched and returns contiguous float64."""
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=4) as model:
        bs_ref = _make_wave1_basic_state(model.lat, model.lon, model.sigma)
        u_rolled = np.roll(bs_ref["u"], 5, axis=-1).astype(np.float32)[:, :, ::-1]
        ps_rolled = np.roll(bs_ref["ps"], 5, axis=-1).astype(np.float32)[:, ::-1]

        out = model.orient_fields(
            {
                "fields": {"u": u_rolled, "ps": ps_rolled},
                "sigma": model.sigma,
                "lat": model.lat,
                "lon": None,
            }
        )
        assert out["u"].dtype == np.float64 and out["u"].flags["C_CONTIGUOUS"]
        assert out["ps"].dtype == np.float64 and out["ps"].flags["C_CONTIGUOUS"]
        np.testing.assert_array_equal(out["u"], u_rolled.astype(np.float64))
        np.testing.assert_array_equal(out["ps"], ps_rolled.astype(np.float64))


def test_orient_fields_and_from_netcdf_reject_misaligned_and_invalid_longitudes(
    tmp_io_dir: Path,
) -> None:
    """Misaligned, half-grid-shifted, non-finite, duplicate-seam, and wrong-shape longitudes raise ValueError."""
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=4) as model:
        bs_ref = _make_wave1_basic_state(model.lat, model.lon, model.sigma)
        dlon = 360.0 / model.nlon
        u = bs_ref["u"]

        # Half-grid offset
        lon_half = model.lon + 0.5 * dlon
        with pytest.raises(ValueError, match="does not match model"):
            model.orient_fields({"fields": {"u": u}, "lon": lon_half})

        # Non-uniform / regional subset
        lon_regional = np.linspace(-30.0, 30.0, model.nlon)
        with pytest.raises(ValueError, match="does not match model"):
            model.orient_fields({"fields": {"u": u}, "lon": lon_regional})

        # Non-finite (NaN and Inf)
        lon_nan = model.lon.copy()
        lon_nan[3] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            model.orient_fields({"fields": {"u": u}, "lon": lon_nan})

        lon_inf = model.lon.copy()
        lon_inf[3] = np.inf
        with pytest.raises(ValueError, match="non-finite"):
            model.orient_fields({"fields": {"u": u}, "lon": lon_inf})

        # Duplicate wrapped longitudes: -180 and +180 together
        lon_dup_180 = np.linspace(-180.0, 180.0, model.nlon)
        with pytest.raises(ValueError, match="duplicate wrapped longitudes"):
            model.orient_fields({"fields": {"u": u}, "lon": lon_dup_180})

        # Duplicate wrapped longitudes: 0 and 360 together
        lon_dup_360 = np.linspace(0.0, 360.0, model.nlon)
        with pytest.raises(ValueError, match="duplicate wrapped longitudes"):
            model.orient_fields({"fields": {"u": u}, "lon": lon_dup_360})

        # Length mismatch
        with pytest.raises(ValueError, match="does not match model nlon"):
            model.orient_fields({"fields": {"u": u}, "lon": model.lon[:-1]})

        # Non-1D longitude array
        with pytest.raises(ValueError, match="1D longitude coordinate"):
            model.orient_fields({"fields": {"u": u}, "lon": model.lon.reshape(2, -1)})

        # DryLBM.from_netcdf also fails fast on half-grid-offset files
        bad_nc = tmp_io_dir / "half_grid_offset.nc"
        write_netcdf(bad_nc, bs_ref, sigma=model.sigma, lat=model.lat, lon=lon_half)
        with pytest.raises(ValueError, match="does not match model"):
            DryLBM.from_netcdf(bad_nc, truncation=10)


def test_from_io_recovers_saved_truncation_and_infers_against_lat_and_lon(
    tmp_io_dir: Path,
) -> None:
    """I/O loaders recover valid saved truncation, honor explicit override, and cap inference by lat & lon."""
    import warnings

    from openlbm import DryLBM
    from openlbm.model import _resolve_io_truncation

    # Pure-metadata helper checks (compatible with lazy xarray metadata preflight)
    assert _resolve_io_truncation(None, {"truncation": 4}, 12, 16) == (4, 4)
    assert _resolve_io_truncation(3, {"truncation": 4}, 12, 16) == (3, 4)
    # Absent metadata caps by both lat (2*12-1)//3=7 and lon (16-1)//3=5 -> 5
    assert _resolve_io_truncation(None, None, 12, 16) == (5, None)
    # Latitude-limited grid: (2*8-1)//3=5 vs (32-1)//3=10 -> 5
    assert _resolve_io_truncation(None, {}, 8, 32) == (5, None)
    # Invalid / incompatible saved truncation falls back to dual-axis inference
    assert _resolve_io_truncation(None, {"truncation": True}, 12, 16) == (5, None)
    assert _resolve_io_truncation(None, {"truncation": "invalid"}, 12, 16) == (5, None)
    assert _resolve_io_truncation(None, {"truncation": 0}, 12, 16) == (5, None)
    assert _resolve_io_truncation(None, {"truncation": 20}, 12, 16) == (5, None)

    # Non-default truncation (T4 on 12x16 grid where dual-axis inference would pick T5)
    with DryLBM(truncation=4, nlev=2, nlat=12, nlon=16) as orig:
        ds = orig.to_xarray()
        assert int(ds.attrs["truncation"]) == 4

        # xarray round-trip recovers saved T4
        with DryLBM.from_xarray(ds) as reloaded_xr:
            assert reloaded_xr.truncation == 4
            assert (reloaded_xr.nlat, reloaded_xr.nlon) == (12, 16)

        # Explicit truncation override wins over saved attribute
        with DryLBM.from_xarray(ds, truncation=3) as override_xr:
            assert override_xr.truncation == 3

        # NetCDF4 round-trip recovers saved T4 and honors explicit override
        nc_path = tmp_io_dir / "saved_t4_12x16.nc"
        orig.to_netcdf(nc_path)
        with DryLBM.from_netcdf(nc_path) as reloaded_nc:
            assert reloaded_nc.truncation == 4
        with DryLBM.from_netcdf(nc_path, truncation=3) as override_nc:
            assert override_nc.truncation == 3

        # Stripped truncation metadata infers T5 (capped by lon: (16-1)//3 = 5, not lat 7)
        ds_no_t = ds.copy()
        ds_no_t.attrs.pop("truncation", None)
        with DryLBM.from_xarray(ds_no_t) as inferred_xr:
            assert inferred_xr.truncation == 5
            assert inferred_xr.is_quadratic_grid is True

    # Latitude-limited grid (8x32) without saved truncation infers T5 (capped by lat)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with DryLBM(truncation=5, nlev=2, nlat=8, nlon=32) as lat_limited:
            ds_lat = lat_limited.to_xarray()
            ds_lat.attrs.pop("truncation", None)
            with DryLBM.from_xarray(ds_lat) as inferred_lat:
                assert inferred_lat.truncation == 5
                assert inferred_lat.is_quadratic_grid is True


def test_from_io_persists_spectral_truncate_provenance_without_implicit_reprojection(
    tmp_io_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persist accurate spectral_truncate provenance and reload already-projected files without re-projecting."""
    from openlbm import DryLBM

    with DryLBM(truncation=3, nlev=2) as orig:
        lam = np.deg2rad(orig.lon)
        T_raw = np.broadcast_to(
            (280.0 + 5.0 * np.cos(5.0 * lam))[None, None, :],
            (orig.nlev, orig.nlat, orig.nlon),
        ).copy()

        # Default raw mode retains exact m=5 wave and persists spectral_truncate=False
        orig.set_basic_state(T=T_raw)
        assert orig.spectral_truncate is False
        ds_raw = orig.to_xarray()
        assert ds_raw.attrs["spectral_truncate"] is False

        with DryLBM.from_xarray(ds_raw) as reloaded_raw:
            assert reloaded_raw.spectral_truncate is False
            np.testing.assert_allclose(
                reloaded_raw.get_basic_state()["T"], T_raw, rtol=1e-12, atol=1e-12
            )

        nc_raw = tmp_io_dir / "t3l2_raw.nc"
        orig.to_netcdf(nc_raw)
        with DryLBM.from_netcdf(nc_raw) as reloaded_raw_nc:
            assert reloaded_raw_nc.spectral_truncate is False
            np.testing.assert_allclose(
                reloaded_raw_nc.get_basic_state()["T"], T_raw, rtol=1e-12, atol=1e-12
            )

        # Stripped spectral_truncate metadata retains raw default (False)
        ds_no_meta = ds_raw.copy()
        ds_no_meta.attrs.pop("spectral_truncate", None)
        with DryLBM.from_xarray(ds_no_meta) as default_raw:
            assert default_raw.spectral_truncate is False
            np.testing.assert_allclose(
                default_raw.get_basic_state()["T"], T_raw, rtol=1e-12, atol=1e-12
            )

        # Explicit opt-in projection on load projects m=5 away and sets provenance True
        with DryLBM.from_netcdf(nc_raw, spectral_truncate=True) as explicit_proj:
            assert explicit_proj.spectral_truncate is True
            np.testing.assert_allclose(
                explicit_proj.get_basic_state()["T"], 280.0, rtol=1e-12, atol=1e-12
            )

        # truncate_basic_state() also updates provenance to True
        orig.truncate_basic_state()
        assert orig.spectral_truncate is True
        proj_T_saved = orig.get_basic_state()["T"].copy()
        ds_proj = orig.to_xarray()
        assert ds_proj.attrs["spectral_truncate"] is True
        nc_proj = tmp_io_dir / "t3l2_proj.nc"
        orig.to_netcdf(nc_proj)

        # Reloading an already-projected file with default spectral_truncate=False must NOT
        # re-project implicitly, while preserving accurate provenance (spectral_truncate=True).
        recorded_flags: list[bool] = []
        orig_set_basic_state = DryLBM.set_basic_state

        def _spy_set_basic_state(self, *args, **kwargs):
            recorded_flags.append(bool(kwargs.get("spectral_truncate", False)))
            return orig_set_basic_state(self, *args, **kwargs)

        monkeypatch.setattr(DryLBM, "set_basic_state", _spy_set_basic_state)

        with DryLBM.from_xarray(ds_proj) as reloaded_proj_xr:
            assert recorded_flags[-1] is False
            assert reloaded_proj_xr.spectral_truncate is True
            np.testing.assert_array_equal(reloaded_proj_xr.get_basic_state()["T"], proj_T_saved)
            assert reloaded_proj_xr.to_xarray().attrs["spectral_truncate"] is True

        with DryLBM.from_netcdf(nc_proj) as reloaded_proj_nc:
            assert recorded_flags[-1] is False
            assert reloaded_proj_nc.spectral_truncate is True
            np.testing.assert_array_equal(reloaded_proj_nc.get_basic_state()["T"], proj_T_saved)

        # Reloading an already-projected file at a DIFFERENT explicit truncation without
        # requesting projection must neither re-project nor claim provenance for the new T.
        with DryLBM.from_xarray(ds_proj, truncation=2) as reloaded_diff_t:
            assert recorded_flags[-1] is False
            assert reloaded_diff_t.truncation == 2
            assert reloaded_diff_t.spectral_truncate is False
            np.testing.assert_array_equal(reloaded_diff_t.get_basic_state()["T"], proj_T_saved)


def test_to_xarray_and_to_netcdf_with_result_do_not_emit_false_spectral_truncate_provenance(
    tmp_io_dir: Path,
) -> None:
    """Arbitrary result=... payloads must never inherit the model's basic-state spectral_truncate=True flag."""
    from openlbm import DryLBM
    from openlbm.io import read_netcdf

    with DryLBM(truncation=3, nlev=2, nlat=8, nlon=16) as m:
        lam = np.deg2rad(m.lon)
        T_raw = np.broadcast_to(
            (280.0 + 2.0 * np.cos(5.0 * lam))[None, None, :],
            (m.nlev, m.nlat, m.nlon),
        ).copy()

        m.set_basic_state(T=T_raw, spectral_truncate=True)
        assert m.spectral_truncate is True
        assert float(np.max(np.abs(m.get_basic_state()["T"] - 280.0))) < 1e-10

        # Real basic-state snapshot (result=None) still emits trusted spectral_truncate=True
        ds_snapshot = m.to_xarray()
        assert ds_snapshot.attrs["spectral_truncate"] is True
        with DryLBM.from_xarray(ds_snapshot) as reloaded_snap_xr:
            assert reloaded_snap_xr.spectral_truncate is True
            assert float(np.max(np.abs(reloaded_snap_xr.get_basic_state()["T"] - 280.0))) < 1e-10

        nc_snapshot = tmp_io_dir / "t3l2_projected_snapshot.nc"
        m.to_netcdf(nc_snapshot)
        assert int(read_netcdf(nc_snapshot)["attrs"]["spectral_truncate"]) == 1
        with DryLBM.from_netcdf(nc_snapshot) as reloaded_snap_nc:
            assert reloaded_snap_nc.spectral_truncate is True
            assert float(np.max(np.abs(reloaded_snap_nc.get_basic_state()["T"] - 280.0))) < 1e-10

        # Arbitrary unprojected result via to_xarray({'T': T_raw}) must NOT write spectral_truncate
        ds_arb = m.to_xarray({"T": T_raw})
        assert "spectral_truncate" not in ds_arb.attrs
        with DryLBM.from_xarray(ds_arb) as reloaded_arb_xr:
            assert reloaded_arb_xr.spectral_truncate is False
            restored_xr = reloaded_arb_xr.get_basic_state()["T"]
            np.testing.assert_allclose(restored_xr, T_raw, rtol=1e-12, atol=1e-12)
            assert float(np.ptp(restored_xr)) == pytest.approx(4.0, abs=1e-12)

        # Arbitrary unprojected result via to_netcdf(path, {'T': T_raw}) must NOT write spectral_truncate
        nc_arb = tmp_io_dir / "t3l2_arbitrary_result.nc"
        m.to_netcdf(nc_arb, {"T": T_raw})
        assert "spectral_truncate" not in read_netcdf(nc_arb)["attrs"]
        with DryLBM.from_netcdf(nc_arb) as reloaded_arb_nc:
            assert reloaded_arb_nc.spectral_truncate is False
            restored_nc = reloaded_arb_nc.get_basic_state()["T"]
            np.testing.assert_allclose(restored_nc, T_raw, rtol=1e-12, atol=1e-12)
            assert float(np.ptp(restored_nc)) == pytest.approx(4.0, abs=1e-12)

        # Passing an explicit dict copied/mutated from get_basic_state() also omits spectral_truncate
        mutated_bs = m.get_basic_state()
        mutated_bs["T"] = T_raw.copy()
        ds_mut = m.to_xarray(mutated_bs)
        assert "spectral_truncate" not in ds_mut.attrs
        with DryLBM.from_xarray(ds_mut) as reloaded_mut:
            assert reloaded_mut.spectral_truncate is False
            np.testing.assert_allclose(
                reloaded_mut.get_basic_state()["T"], T_raw, rtol=1e-12, atol=1e-12
            )


def test_strict_latitude_validation_across_all_io_paths(tmp_io_dir: Path) -> None:
    """All Python I/O paths reject regular, uniform, non-monotonic, non-finite, and wrong-length latitudes."""
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=4) as model:
        bs_ref = _make_wave1_basic_state(model.lat, model.lon, model.sigma)
        q_ref = np.full((model.nlev, model.nlat, model.nlon), 1e-5, dtype=np.float64)

        lat_regular = np.linspace(-90.0, 90.0, model.nlat)
        lat_uniform = np.linspace(90.0 - 90.0 / model.nlat, -90.0 + 90.0 / model.nlat, model.nlat)
        lat_nonmono = model.lat.copy()
        lat_nonmono[2], lat_nonmono[3] = lat_nonmono[3], lat_nonmono[2]
        lat_nan = model.lat.copy()
        lat_nan[1] = np.nan
        lat_inf = model.lat.copy()
        lat_inf[1] = np.inf

        bad_cases = [
            ("regular", lat_regular, "Gauss-Legendre"),
            ("uniform", lat_uniform, "Gauss-Legendre"),
            ("nonmono", lat_nonmono, "strictly monotonic"),
            ("nan", lat_nan, "non-finite"),
            ("inf", lat_inf, "non-finite"),
        ]

        for label, bad_lat, pattern in bad_cases:
            # 1. orient_fields
            with pytest.raises(ValueError, match=pattern):
                model.orient_fields(
                    {
                        "fields": {"u": bs_ref["u"]},
                        "sigma": model.sigma,
                        "lat": bad_lat,
                        "lon": model.lon,
                    }
                )

            # 2. from_xarray
            ds = to_xarray(bs_ref, sigma=model.sigma, lat=bad_lat, lon=model.lon)
            with pytest.raises(ValueError, match=pattern):
                DryLBM.from_xarray(ds, truncation=10)

            # 3. from_netcdf
            nc_bs = tmp_io_dir / f"bad_lat_bs_{label}.nc"
            write_netcdf(nc_bs, bs_ref, sigma=model.sigma, lat=bad_lat, lon=model.lon)
            with pytest.raises(ValueError, match=pattern):
                DryLBM.from_netcdf(nc_bs, truncation=10)

            # 4. read_forcing (NetCDF)
            nc_f = tmp_io_dir / f"bad_lat_f_{label}.nc"
            write_netcdf(nc_f, {"forcing_T": q_ref}, sigma=model.sigma, lat=bad_lat, lon=model.lon)
            with pytest.raises(ValueError, match=pattern):
                model.read_forcing(nc_f)

        # Length mismatch in orient_fields
        with pytest.raises(ValueError, match="does not match model nlat"):
            model.orient_fields({"fields": {"u": bs_ref["u"]}, "lat": model.lat[:-1]})

        # Valid reversed N->S Gaussian latitudes and microdegree-quantized Gaussian latitudes succeed
        lat_ns_quant = model.lat[::-1] + np.linspace(-5e-4, 5e-4, model.nlat)
        oriented = model.orient_fields(
            {
                "fields": {"u": np.flip(bs_ref["u"], axis=1)},
                "sigma": model.sigma,
                "lat": lat_ns_quant,
                "lon": model.lon,
            }
        )
        np.testing.assert_array_equal(oriented["u"], bs_ref["u"])


@pytest.mark.grib
def test_strict_latitude_validation_grib(tmp_io_dir: Path) -> None:
    """DryLBM.from_grib and read_forcing reject regular lat-lon GRIB2 files."""
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=4) as model:
        bs_ref = _make_wave1_basic_state(model.lat, model.lon, model.sigma)
        q_ref = np.full((model.nlev, model.nlat, model.nlon), 1e-5, dtype=np.float64)

        for label, bad_lat in (
            ("regular", np.linspace(-90.0, 90.0, model.nlat)),
            (
                "uniform",
                np.linspace(90.0 - 90.0 / model.nlat, -90.0 + 90.0 / model.nlat, model.nlat),
            ),
        ):
            grb_bs = tmp_io_dir / f"bad_lat_bs_{label}.grib2"
            write_grib(grb_bs, bs_ref, sigma=model.sigma, lat=bad_lat, lon=model.lon)
            with pytest.raises(ValueError, match="Gauss-Legendre"):
                DryLBM.from_grib(grb_bs, truncation=10)

            grb_f = tmp_io_dir / f"bad_lat_f_{label}.grib2"
            write_grib(grb_f, {"forcing_T": q_ref}, sigma=model.sigma, lat=bad_lat, lon=model.lon)
            with pytest.raises(ValueError, match="Gauss-Legendre"):
                model.read_forcing(grb_f)


def test_strict_sigma_validation_across_all_io_paths(tmp_io_dir: Path) -> None:
    """All Python I/O paths reject shifted, out-of-range, non-monotonic, non-finite, and wrong-length sigma."""
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=5) as model:
        bs_ref = _make_wave1_basic_state(model.lat, model.lon, model.sigma)
        q_ref = np.full((model.nlev, model.nlat, model.nlon), 1e-5, dtype=np.float64)

        # Shifted sigma levels (valid in (0, 1) and monotonic, but misaligned with model.sigma)
        sigma_shifted = np.clip(model.sigma - 0.03, 0.01, 0.99)
        with pytest.raises(ValueError, match="do not match model.sigma"):
            model.orient_fields(
                {
                    "fields": {"forcing_T": q_ref},
                    "sigma": sigma_shifted,
                    "lat": model.lat,
                    "lon": model.lon,
                }
            )
        nc_shifted = tmp_io_dir / "shifted_sigma_forcing.nc"
        write_netcdf(
            nc_shifted, {"forcing_T": q_ref}, sigma=sigma_shifted, lat=model.lat, lon=model.lon
        )
        with pytest.raises(ValueError, match="do not match model.sigma"):
            model.read_forcing(nc_shifted)

        # Out-of-range, non-monotonic, non-finite sigma rejected across all paths
        sigma_zero = model.sigma.copy()
        sigma_zero[-1] = 0.0
        sigma_one = model.sigma.copy()
        sigma_one[0] = 1.0
        sigma_pressure_vals = np.array([1000.0, 850.0, 500.0, 250.0, 100.0])
        sigma_nonmono = model.sigma.copy()
        sigma_nonmono[1], sigma_nonmono[2] = sigma_nonmono[2], sigma_nonmono[1]
        sigma_nan = model.sigma.copy()
        sigma_nan[2] = np.nan
        sigma_inf = model.sigma.copy()
        sigma_inf[2] = np.inf

        invalid_sigmas = [
            ("zero", sigma_zero, r"inside \(0, 1\)"),
            ("one", sigma_one, r"inside \(0, 1\)"),
            ("gt1", sigma_pressure_vals, r"inside \(0, 1\)"),
            ("nonmono", sigma_nonmono, "strictly monotonic"),
            ("nan", sigma_nan, "non-finite"),
            ("inf", sigma_inf, "non-finite"),
        ]

        for label, bad_sig, pattern in invalid_sigmas:
            with pytest.raises(ValueError, match=pattern):
                model.orient_fields(
                    {
                        "fields": {"u": bs_ref["u"]},
                        "sigma": bad_sig,
                        "lat": model.lat,
                        "lon": model.lon,
                    }
                )
            ds = to_xarray(bs_ref, sigma=bad_sig, lat=model.lat, lon=model.lon)
            with pytest.raises(ValueError, match=pattern):
                DryLBM.from_xarray(ds, truncation=10)
            nc_bs = tmp_io_dir / f"bad_sig_bs_{label}.nc"
            write_netcdf(nc_bs, bs_ref, sigma=bad_sig, lat=model.lat, lon=model.lon)
            with pytest.raises(ValueError, match=pattern):
                DryLBM.from_netcdf(nc_bs, truncation=10)
            nc_f = tmp_io_dir / f"bad_sig_f_{label}.nc"
            write_netcdf(nc_f, {"forcing_T": q_ref}, sigma=bad_sig, lat=model.lat, lon=model.lon)
            with pytest.raises(ValueError, match=pattern):
                model.read_forcing(nc_f)

        # Length mismatch
        with pytest.raises(ValueError, match="does not match model nlev"):
            model.orient_fields({"fields": {"u": bs_ref["u"]}, "sigma": model.sigma[:-1]})

        # Valid ascending sigma with small GRIB2 quantization jitter succeeds
        sigma_asc_quant = model.sigma[::-1] + np.linspace(-2e-5, 2e-5, model.nlev)
        oriented = model.orient_fields(
            {
                "fields": {"u": np.flip(bs_ref["u"], axis=0)},
                "sigma": sigma_asc_quant,
                "lat": model.lat,
                "lon": model.lon,
            }
        )
        np.testing.assert_array_equal(oriented["u"], bs_ref["u"])

    # nlev == 1 uses 1e-4 tolerance
    with DryLBM(truncation=4, nlev=1) as m1:
        u1 = np.ones((1, m1.nlat, m1.nlon), dtype=np.float64)
        out_ok = m1.orient_fields(
            {"fields": {"u": u1}, "sigma": m1.sigma + 5e-5, "lat": m1.lat, "lon": m1.lon}
        )
        np.testing.assert_array_equal(out_ok["u"], u1)
        with pytest.raises(ValueError, match="do not match model.sigma"):
            m1.orient_fields(
                {"fields": {"u": u1}, "sigma": m1.sigma + 5e-4, "lat": m1.lat, "lon": m1.lon}
            )


@pytest.mark.grib
def test_strict_sigma_validation_grib_and_vertical_types(tmp_io_dir: Path) -> None:
    """read_grib separates isobaric/hybrid/mixed levels from sigma and DryLBM rejects them and shifted sigma."""
    import eccodes as ec
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=4) as model:
        q_ref = np.full((model.nlev, model.nlat, model.nlon), 1e-5, dtype=np.float64)

        # 1. Shifted sigma GRIB2 forcing rejected by read_forcing
        sigma_shifted = np.clip(model.sigma - 0.03, 0.01, 0.99)
        grb_shifted = tmp_io_dir / "shifted_sigma.grib2"
        write_grib(
            grb_shifted, {"forcing_T": q_ref}, sigma=sigma_shifted, lat=model.lat, lon=model.lon
        )
        with pytest.raises(ValueError, match="do not match model.sigma"):
            model.read_forcing(grb_shifted)

        # Helper to write a Gaussian-grid GRIB2 file with custom surface types and levels
        def _write_custom_grib2(path: Path, level_specs: list[tuple[int, int, int, int]]) -> None:
            h = ec.codes_grib_new_from_samples("GRIB2")
            try:
                ec.codes_set_string(h, "gridType", "regular_gg")
                ec.codes_set_long(h, "Ni", model.nlon)
                ec.codes_set_long(h, "Nj", model.nlat)
                ec.codes_set_long(h, "N", model.nlat // 2)
                ec.codes_set_double(h, "latitudeOfFirstGridPointInDegrees", float(model.lat[0]))
                ec.codes_set_double(h, "latitudeOfLastGridPointInDegrees", float(model.lat[-1]))
                ec.codes_set_double(h, "longitudeOfFirstGridPointInDegrees", float(model.lon[0]))
                ec.codes_set_double(h, "longitudeOfLastGridPointInDegrees", float(model.lon[-1]))
                ec.codes_set_long(h, "jScansPositively", 1)
                ec.codes_set_long(h, "discipline", 0)
                ec.codes_set_long(h, "parameterCategory", 0)
                ec.codes_set_long(h, "parameterNumber", 192)  # forcing_T
                with open(path, "wb") as fout:
                    for k, (surf_type, sf, sv, bpv) in enumerate(level_specs):
                        ec.codes_set_long(h, "typeOfFirstFixedSurface", surf_type)
                        ec.codes_set_long(h, "scaleFactorOfFirstFixedSurface", sf)
                        ec.codes_set_long(h, "scaledValueOfFirstFixedSurface", sv)
                        ec.codes_set_long(h, "bitsPerValue", bpv)
                        ec.codes_set_values(h, q_ref[k].reshape(-1))
                        fout.write(ec.codes_get_message(h))
            finally:
                ec.codes_release(h)

        # 2. Isobaric pressure levels (surf_type = 100)
        grb_iso = tmp_io_dir / "isobaric.grib2"
        _write_custom_grib2(
            grb_iso,
            [(100, 0, p, 16) for p in (100000, 85000, 50000, 20000)],
        )
        iso_data = read_grib(grb_iso)
        assert iso_data["sigma"] is None
        assert iso_data["attrs"]["vertical_coord_type"] == "isobaric"
        assert "levels" in iso_data and len(iso_data["levels"]) == 4

        with pytest.raises(ValueError, match="isobaric"):
            model.read_forcing(grb_iso)
        with pytest.raises(ValueError, match="isobaric"):
            model.orient_fields(iso_data)
        with pytest.raises(ValueError, match="isobaric"):
            DryLBM.from_grib(grb_iso, truncation=10, allow_empty=True)

        # 3. Hybrid levels (surf_type = 105)
        grb_hyb = tmp_io_dir / "hybrid.grib2"
        _write_custom_grib2(
            grb_hyb,
            [(105, 0, lvl, 16) for lvl in (1, 2, 3, 4)],
        )
        hyb_data = read_grib(grb_hyb)
        assert hyb_data["sigma"] is None
        assert hyb_data["attrs"]["vertical_coord_type"] == "hybrid"
        assert "levels" in hyb_data and len(hyb_data["levels"]) == 4

        with pytest.raises(ValueError, match="hybrid"):
            model.read_forcing(grb_hyb)
        with pytest.raises(ValueError, match="hybrid"):
            DryLBM.from_grib(grb_hyb, truncation=10, allow_empty=True)

        # 4. Mixed sigma + isobaric levels
        grb_mix = tmp_io_dir / "mixed.grib2"
        _write_custom_grib2(
            grb_mix,
            [
                (104, 8, round(float(model.sigma[0]) * 1e8), 16),
                (100, 0, 85000, 16),
                (100, 0, 50000, 16),
                (100, 0, 20000, 16),
            ],
        )
        mix_data = read_grib(grb_mix)
        assert mix_data["sigma"] is None
        assert mix_data["attrs"]["vertical_coord_type"] == "mixed"
        with pytest.raises(ValueError, match="mixed"):
            model.read_forcing(grb_mix)


def test_read_grib1_vertical_coord_types_via_stub(
    tmp_io_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GRIB1 typeOfLevel ('isobaricInhPa', 'hybrid', 'sigma') is tracked separately from sigma."""
    dummy = tmp_io_dir / "dummy.grb"
    dummy.write_bytes(b"GRIB")

    def _run_stub(lvl_types: list[tuple[str, float]]) -> dict[str, Any]:
        msgs = [
            {
                "edition": 1,
                "shortName": "t",
                "gridType": "regular_ll",
                "latitudeOfFirstGridPointInDegrees": -30.0,
                "latitudeOfLastGridPointInDegrees": 30.0,
                "longitudeOfFirstGridPointInDegrees": 0.0,
                "longitudeOfLastGridPointInDegrees": 270.0,
                "Ni": 4,
                "Nj": 2,
                "values": np.ones(8, dtype=np.float64) * (250.0 + idx),
                "jScansPositively": 1,
                "distinctLatitudes": np.array([-30.0, 30.0]),
                "distinctLongitudes": np.array([0.0, 90.0, 180.0, 270.0]),
                "typeOfLevel": lt,
                "level": lv,
            }
            for idx, (lt, lv) in enumerate(lvl_types)
        ]

        class _MultiGrib1Stub:
            CodesInternalError = RuntimeError

            def __init__(self) -> None:
                self._idx = 0

            def codes_grib_new_from_file(self, _fin: Any) -> int | None:
                if self._idx >= len(msgs):
                    return None
                self._idx += 1
                return self._idx

            def codes_get_long(self, h: int, key: str) -> int:
                return int(msgs[h - 1][key])

            def codes_get_double(self, h: int, key: str) -> float:
                return float(msgs[h - 1][key])

            def codes_get_string(self, h: int, key: str) -> str:
                return str(msgs[h - 1][key])

            def codes_get_values(self, h: int) -> np.ndarray:
                return msgs[h - 1]["values"]

            def codes_get_double_array(self, h: int, key: str) -> np.ndarray:
                return msgs[h - 1][key]

            def codes_is_missing(self, _h: int, _key: str) -> int:
                return 0

            def codes_release(self, _h: int) -> None:
                pass

        monkeypatch.setattr("openlbm.io._import_eccodes", lambda: _MultiGrib1Stub())
        return read_grib(dummy)

    iso = _run_stub([("isobaricInhPa", 850.0), ("isobaricInhPa", 500.0)])
    assert iso["sigma"] is None
    assert iso["attrs"]["vertical_coord_type"] == "isobaric"
    np.testing.assert_allclose(iso["levels"], [850.0, 500.0])

    hyb = _run_stub([("hybrid", 1.0), ("hybrid", 2.0)])
    assert hyb["sigma"] is None
    assert hyb["attrs"]["vertical_coord_type"] == "hybrid"

    sig = _run_stub([("sigma", 0.8), ("sigma", 0.3)])
    assert sig["attrs"]["vertical_coord_type"] == "sigma"
    np.testing.assert_allclose(sig["sigma"], [0.8, 0.3])


def test_cf_vertical_metadata_rejected_in_netcdf_and_xarray(tmp_io_dir: Path) -> None:
    """NetCDF and xarray files with pressure units or non-sigma standard_name are rejected by DryLBM."""
    import netCDF4

    xr = pytest.importorskip("xarray")
    from openlbm import DryLBM
    from openlbm.io import from_xarray

    with DryLBM(truncation=7, nlev=4) as model:
        bs_ref = _make_wave1_basic_state(model.lat, model.lon, model.sigma)
        q_ref = np.full((model.nlev, model.nlat, model.nlon), 1e-5, dtype=np.float64)

        cases = [
            ("pa_units", "lev", model.sigma, {"units": "Pa"}, "isobaric"),
            (
                "hpa_units",
                "level",
                np.array([1000.0, 850.0, 500.0, 200.0]),
                {"units": "hPa"},
                "isobaric",
            ),
            (
                "mb_units",
                "lev",
                np.array([1000.0, 850.0, 500.0, 200.0]),
                {"units": "mb"},
                "isobaric",
            ),
            (
                "air_pressure_std",
                "plev",
                np.array([100000.0, 85000.0, 50000.0, 20000.0]),
                {"standard_name": "air_pressure", "units": "Pa"},
                "isobaric",
            ),
            (
                "hybrid_std",
                "lev",
                model.sigma,
                {"standard_name": "atmosphere_hybrid_sigma_pressure_coordinate", "units": "1"},
                "hybrid",
            ),
            (
                "altitude_std",
                "lev",
                model.sigma,
                {"standard_name": "altitude", "units": "m"},
                "altitude",
            ),
        ]

        for label, vname, vvals, vattrs, expected_type in cases:
            # NetCDF basic state
            nc_bs = tmp_io_dir / f"cf_vert_bs_{label}.nc"
            with netCDF4.Dataset(str(nc_bs), "w", format="NETCDF4") as ds:
                ds.createDimension(vname, len(vvals))
                ds.createDimension("lat", model.nlat)
                ds.createDimension("lon", model.nlon)
                vc = ds.createVariable(vname, "f8", (vname,))
                for k, v in vattrs.items():
                    setattr(vc, k, v)
                vc[:] = vvals
                ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
                ds.createVariable("lon", "f8", ("lon",))[:] = model.lon
                ds.createVariable("u", "f8", (vname, "lat", "lon"))[:] = bs_ref["u"]

            nc_data = read_netcdf(nc_bs)
            assert nc_data["attrs"]["vertical_coord_type"] == expected_type
            with pytest.raises(ValueError, match=expected_type):
                DryLBM.from_netcdf(nc_bs, truncation=7)
            with pytest.raises(ValueError, match=expected_type):
                model.orient_fields(nc_data)

            # NetCDF forcing
            nc_f = tmp_io_dir / f"cf_vert_f_{label}.nc"
            with netCDF4.Dataset(str(nc_f), "w", format="NETCDF4") as ds:
                ds.createDimension(vname, len(vvals))
                ds.createDimension("lat", model.nlat)
                ds.createDimension("lon", model.nlon)
                vc = ds.createVariable(vname, "f8", (vname,))
                for k, v in vattrs.items():
                    setattr(vc, k, v)
                vc[:] = vvals
                ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
                ds.createVariable("lon", "f8", ("lon",))[:] = model.lon
                ds.createVariable("forcing_T", "f8", (vname, "lat", "lon"))[:] = q_ref

            with pytest.raises(ValueError, match=expected_type):
                model.read_forcing(nc_f)

            # xarray Dataset
            ds_xr = xr.Dataset(
                data_vars={"u": ((vname, "lat", "lon"), bs_ref["u"])},
                coords={
                    vname: (vname, vvals, vattrs),
                    "lat": model.lat,
                    "lon": model.lon,
                },
            )
            xr_data = from_xarray(ds_xr)
            assert xr_data["attrs"]["vertical_coord_type"] == expected_type
            with pytest.raises(ValueError, match=expected_type):
                DryLBM.from_xarray(ds_xr, truncation=7)


def test_cf_vertical_metadata_follows_selected_fields_and_ignores_aux(
    tmp_io_dir: Path,
) -> None:
    """Unrecognized pressure/hybrid aux variables must not taint attrs or reject valid selected sigma fields."""
    import netCDF4

    xr = pytest.importorskip("xarray")
    from openlbm import DryLBM
    from openlbm.io import from_xarray

    with DryLBM(truncation=7, nlev=4) as model:
        bs_ref = _make_wave1_basic_state(model.lat, model.lon, model.sigma)
        q_ref = np.full((model.nlev, model.nlat, model.nlon), 1e-5, dtype=np.float64)
        plevs = np.array([1000.0, 850.0, 500.0], dtype=np.float64)
        aux_pressure = np.ones((len(plevs), model.nlat, model.nlon), dtype=np.float64)
        aux_pressure_other_lon = np.ones((len(plevs), model.nlat, 5), dtype=np.float64)

        # 1. Valid T(sigma, lat, lon) + unrecognized unrelated_aux(pressure, lat, lon) marked air_pressure/hPa
        nc_valid_plus_aux = tmp_io_dir / "valid_T_plus_pressure_aux.nc"
        with netCDF4.Dataset(str(nc_valid_plus_aux), "w", format="NETCDF4") as ds:
            ds.createDimension("sigma", model.nlev)
            ds.createDimension("pressure", len(plevs))
            ds.createDimension("lat", model.nlat)
            ds.createDimension("lon", model.nlon)
            sc = ds.createVariable("sigma", "f8", ("sigma",))
            sc.standard_name = "atmosphere_sigma_coordinate"
            sc.units = "1"
            sc[:] = model.sigma
            pc = ds.createVariable("pressure", "f8", ("pressure",))
            pc.standard_name = "air_pressure"
            pc.units = "hPa"
            pc[:] = plevs
            ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
            ds.createVariable("lon", "f8", ("lon",))[:] = model.lon
            ds.createVariable("T", "f8", ("sigma", "lat", "lon"))[:] = bs_ref["T"]
            ds.createVariable("unrelated_aux", "f8", ("pressure", "lat", "lon"))[:] = aux_pressure

        nc_data = read_netcdf(nc_valid_plus_aux)
        assert "vertical_coord_type" not in nc_data["attrs"]
        assert nc_data["var_vertical_coord_types"] == {"unrelated_aux": "isobaric"}
        with DryLBM.from_netcdf(nc_valid_plus_aux, truncation=7) as loaded:
            np.testing.assert_allclose(
                loaded.get_basic_state()["T"], bs_ref["T"], rtol=1e-12, atol=1e-12
            )

        # Same check via xarray
        ds_xr_valid = xr.Dataset(
            data_vars={
                "T": (("sigma", "lat", "lon"), bs_ref["T"]),
                "unrelated_aux": (("pressure", "lat", "lon"), aux_pressure),
            },
            coords={
                "sigma": (
                    "sigma",
                    model.sigma,
                    {"standard_name": "atmosphere_sigma_coordinate", "units": "1"},
                ),
                "pressure": ("pressure", plevs, {"standard_name": "air_pressure", "units": "hPa"}),
                "lat": model.lat,
                "lon": model.lon,
            },
        )
        xr_data = from_xarray(ds_xr_valid)
        assert "vertical_coord_type" not in xr_data["attrs"]
        assert xr_data["var_vertical_coord_types"] == {"unrelated_aux": "isobaric"}
        with DryLBM.from_xarray(ds_xr_valid, truncation=7) as loaded:
            np.testing.assert_allclose(
                loaded.get_basic_state()["T"], bs_ref["T"], rtol=1e-12, atol=1e-12
            )

        # 2. Valid forcing_T(sigma, lat, lon) + unrecognized unrelated_aux(pressure, lat, aux_lon)
        #    with shifted longitude (-180..180) exercises selective orientation in read_forcing
        lon_shifted = np.where(model.lon >= 180.0, model.lon - 360.0, model.lon)
        lon_order = np.argsort(lon_shifted)
        lon_m180 = lon_shifted[lon_order]
        q_shifted = np.take(q_ref, lon_order, axis=-1)
        nc_forcing_plus_aux = tmp_io_dir / "valid_forcing_plus_pressure_aux.nc"
        with netCDF4.Dataset(str(nc_forcing_plus_aux), "w", format="NETCDF4") as ds:
            ds.createDimension("sigma", model.nlev)
            ds.createDimension("pressure", len(plevs))
            ds.createDimension("lat", model.nlat)
            ds.createDimension("lon", model.nlon)
            ds.createDimension("aux_lon", 5)
            ds.createVariable("sigma", "f8", ("sigma",))[:] = model.sigma
            pc = ds.createVariable("pressure", "f8", ("pressure",))
            pc.standard_name = "air_pressure"
            pc.units = "hPa"
            pc[:] = plevs
            ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
            ds.createVariable("lon", "f8", ("lon",))[:] = lon_m180
            ds.createVariable("forcing_T", "f8", ("sigma", "lat", "lon"))[:] = q_shifted
            ds.createVariable("unrelated_aux", "f8", ("pressure", "lat", "aux_lon"))[:] = (
                aux_pressure_other_lon
            )

        forcing = model.read_forcing(nc_forcing_plus_aux)
        assert forcing["forcing_T"] is not None
        np.testing.assert_allclose(forcing["forcing_T"], q_ref, rtol=1e-12, atol=1e-12)

        # 3. Valid 2D ps(lat, lon) + unrecognized unrelated_aux(pressure, lat, lon) succeeds
        nc_2d_plus_aux = tmp_io_dir / "valid_ps_plus_pressure_aux.nc"
        with netCDF4.Dataset(str(nc_2d_plus_aux), "w", format="NETCDF4") as ds:
            ds.createDimension("pressure", len(plevs))
            ds.createDimension("lat", model.nlat)
            ds.createDimension("lon", model.nlon)
            pc = ds.createVariable("pressure", "f8", ("pressure",))
            pc.standard_name = "air_pressure"
            pc.units = "hPa"
            pc[:] = plevs
            ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
            ds.createVariable("lon", "f8", ("lon",))[:] = model.lon
            ds.createVariable("ps", "f8", ("lat", "lon"))[:] = bs_ref["ps"]
            ds.createVariable("unrelated_aux", "f8", ("pressure", "lat", "lon"))[:] = aux_pressure

        with DryLBM.from_netcdf(nc_2d_plus_aux, truncation=7) as loaded:
            np.testing.assert_allclose(
                loaded.get_basic_state()["ps"], bs_ref["ps"], rtol=1e-12, atol=1e-12
            )

        # 4. Actually selected pressure/hybrid field is rejected even when valid sigma + sigma aux exist
        for label, vdim, vattrs, expected_type in (
            (
                "selected_pressure",
                "pressure",
                {"standard_name": "air_pressure", "units": "hPa"},
                "isobaric",
            ),
            (
                "selected_hybrid",
                "hybrid",
                {"standard_name": "atmosphere_hybrid_sigma_pressure_coordinate", "units": "1"},
                "hybrid",
            ),
        ):
            nc_bad_selected = tmp_io_dir / f"{label}_with_sigma_aux.nc"
            with netCDF4.Dataset(str(nc_bad_selected), "w", format="NETCDF4") as ds:
                ds.createDimension("sigma", model.nlev)
                ds.createDimension(vdim, model.nlev)
                ds.createDimension("lat", model.nlat)
                ds.createDimension("lon", model.nlon)
                sc = ds.createVariable("sigma", "f8", ("sigma",))
                sc.standard_name = "atmosphere_sigma_coordinate"
                sc[:] = model.sigma
                vc = ds.createVariable(vdim, "f8", (vdim,))
                for k, v in vattrs.items():
                    setattr(vc, k, v)
                vc[:] = (
                    np.array([1000.0, 850.0, 500.0, 200.0]) if vdim == "pressure" else model.sigma
                )
                ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
                ds.createVariable("lon", "f8", ("lon",))[:] = model.lon
                ds.createVariable("T", "f8", (vdim, "lat", "lon"))[:] = bs_ref["T"]
                ds.createVariable("forcing_T", "f8", (vdim, "lat", "lon"))[:] = q_ref
                ds.createVariable("unrelated_sigma_aux", "f8", ("sigma", "lat", "lon"))[:] = bs_ref[
                    "u"
                ]

            with pytest.raises(ValueError, match=expected_type):
                DryLBM.from_netcdf(nc_bad_selected, truncation=7)
            with pytest.raises(ValueError, match=expected_type):
                model.read_forcing(nc_bad_selected)

            ds_xr_bad = xr.Dataset(
                data_vars={
                    "T": ((vdim, "lat", "lon"), bs_ref["T"]),
                    "unrelated_sigma_aux": (("sigma", "lat", "lon"), bs_ref["u"]),
                },
                coords={
                    "sigma": (
                        "sigma",
                        model.sigma,
                        {"standard_name": "atmosphere_sigma_coordinate"},
                    ),
                    vdim: (vdim, model.sigma, vattrs),
                    "lat": model.lat,
                    "lon": model.lon,
                },
            )
            with pytest.raises(ValueError, match=expected_type):
                DryLBM.from_xarray(ds_xr_bad, truncation=7)


def test_explicit_dataset_vertical_coord_type_rejected_when_coord_untyped(
    tmp_io_dir: Path,
) -> None:
    """Explicit dataset-level attrs['vertical_coord_type'] must not be bypassed when coords are untyped."""
    import netCDF4

    xr = pytest.importorskip("xarray")
    from openlbm import DryLBM
    from openlbm.io import from_xarray

    with DryLBM(truncation=7, nlev=4) as model:
        bs_ref = _make_wave1_basic_state(model.lat, model.lon, model.sigma)
        q_ref = np.full((model.nlev, model.nlat, model.nlon), 1e-5, dtype=np.float64)

        for declared_type in ("isobaric", "hybrid"):
            # 1. NetCDF with untyped vertical coordinate and explicit global vertical_coord_type
            nc_bs = tmp_io_dir / f"explicit_global_{declared_type}_bs.nc"
            with netCDF4.Dataset(str(nc_bs), "w", format="NETCDF4") as ds:
                ds.setncattr("vertical_coord_type", declared_type)
                ds.createDimension("lev", model.nlev)
                ds.createDimension("lat", model.nlat)
                ds.createDimension("lon", model.nlon)
                ds.createVariable("lev", "f8", ("lev",))[:] = model.sigma
                ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
                ds.createVariable("lon", "f8", ("lon",))[:] = model.lon
                ds.createVariable("T", "f8", ("lev", "lat", "lon"))[:] = bs_ref["T"]

            nc_data = read_netcdf(nc_bs)
            assert nc_data["attrs"]["vertical_coord_type"] == declared_type
            assert nc_data["var_vertical_coord_types"] == {}
            assert nc_data["vertical_coord_type_derived"] is False
            with pytest.raises(ValueError, match=declared_type):
                DryLBM.from_netcdf(nc_bs, truncation=7)
            with pytest.raises(ValueError, match=declared_type):
                model.orient_fields(nc_data)

            # 2. NetCDF forcing with untyped vertical coordinate and explicit global vertical_coord_type
            nc_f = tmp_io_dir / f"explicit_global_{declared_type}_f.nc"
            with netCDF4.Dataset(str(nc_f), "w", format="NETCDF4") as ds:
                ds.setncattr("vertical_coord_type", declared_type)
                ds.createDimension("lev", model.nlev)
                ds.createDimension("lat", model.nlat)
                ds.createDimension("lon", model.nlon)
                ds.createVariable("lev", "f8", ("lev",))[:] = model.sigma
                ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
                ds.createVariable("lon", "f8", ("lon",))[:] = model.lon
                ds.createVariable("forcing_T", "f8", ("lev", "lat", "lon"))[:] = q_ref

            with pytest.raises(ValueError, match=declared_type):
                model.read_forcing(nc_f)

            # 3. xarray Dataset with untyped vertical coordinate and explicit global vertical_coord_type
            ds_xr = xr.Dataset(
                data_vars={"T": (("lev", "lat", "lon"), bs_ref["T"])},
                coords={
                    "lev": model.sigma,
                    "lat": model.lat,
                    "lon": model.lon,
                },
                attrs={"vertical_coord_type": declared_type},
            )
            xr_data = from_xarray(ds_xr)
            assert xr_data["attrs"]["vertical_coord_type"] == declared_type
            assert xr_data["var_vertical_coord_types"] == {}
            assert xr_data["vertical_coord_type_derived"] is False
            with pytest.raises(ValueError, match=declared_type):
                DryLBM.from_xarray(ds_xr, truncation=7)
            with pytest.raises(ValueError, match=declared_type):
                model.orient_fields(xr_data)

            # 4. Manual dict with explicit attrs and empty var_vertical_coord_types
            with pytest.raises(ValueError, match=declared_type):
                model.orient_fields(
                    {
                        "fields": {"T": bs_ref["T"]},
                        "sigma": model.sigma,
                        "lat": model.lat,
                        "lon": model.lon,
                        "attrs": {"vertical_coord_type": declared_type},
                        "var_vertical_coord_types": {},
                    }
                )


@pytest.mark.grib
def test_mixed_level_grib_preserves_selected_sigma_and_ignores_pressure_aux(
    tmp_io_dir: Path,
) -> None:
    """Mixed-level GRIB preserves selected sigma coordinates and ignores unrelated pressure auxiliaries."""
    import eccodes as ec
    from openlbm import DryLBM

    custom_sigma = np.array([0.92, 0.68, 0.42, 0.14], dtype=np.float64)
    with DryLBM(truncation=7, nlev=4, sigma=custom_sigma) as model:
        bs_ref = _make_wave1_basic_state(model.lat, model.lon, model.sigma)
        q_ref = np.stack(
            [
                np.full((model.nlat, model.nlon), (k + 1) * 1e-5, dtype=np.float64)
                for k in range(model.nlev)
            ],
            axis=0,
        )

        def _write_messages(
            path: Path,
            messages: list[tuple[tuple[int, int, int], int, int, int, np.ndarray]],
        ) -> None:
            h = ec.codes_grib_new_from_samples("GRIB2")
            try:
                ec.codes_set_string(h, "gridType", "regular_gg")
                ec.codes_set_long(h, "Ni", model.nlon)
                ec.codes_set_long(h, "Nj", model.nlat)
                ec.codes_set_long(h, "N", model.nlat // 2)
                ec.codes_set_double(h, "latitudeOfFirstGridPointInDegrees", float(model.lat[0]))
                ec.codes_set_double(h, "latitudeOfLastGridPointInDegrees", float(model.lat[-1]))
                ec.codes_set_double(h, "longitudeOfFirstGridPointInDegrees", float(model.lon[0]))
                ec.codes_set_double(h, "longitudeOfLastGridPointInDegrees", float(model.lon[-1]))
                ec.codes_set_long(h, "jScansPositively", 1)
                with open(path, "wb") as fout:
                    for (disc, cat, num), surf_type, sf, sv, field_2d in messages:
                        ec.codes_set_long(h, "discipline", disc)
                        ec.codes_set_long(h, "parameterCategory", cat)
                        ec.codes_set_long(h, "parameterNumber", num)
                        ec.codes_set_long(h, "typeOfFirstFixedSurface", surf_type)
                        ec.codes_set_long(h, "scaleFactorOfFirstFixedSurface", sf)
                        ec.codes_set_long(h, "scaledValueOfFirstFixedSurface", sv)
                        ec.codes_set_long(h, "bitsPerValue", 24)
                        ec.codes_set_values(h, field_2d.reshape(-1))
                        fout.write(ec.codes_get_message(h))
            finally:
                ec.codes_release(h)

        aux_triplet = (0, 3, 5)  # geopotential height (unrecognized auxiliary)
        aux_slice = np.full((model.nlat, model.nlon), 5000.0, dtype=np.float64)

        # 1. Valid T on ascending custom_sigma[::-1] + unrelated pressure auxiliary on 3 disjoint levels
        grb_bs_plus_aux = tmp_io_dir / "sigma_T_plus_pressure_aux.grib2"
        sigma_asc = custom_sigma[::-1]
        T_asc = bs_ref["T"][::-1]
        msgs_bs = [
            ((0, 0, 0), 104, 8, round(float(s) * 1e8), T_asc[k]) for k, s in enumerate(sigma_asc)
        ] + [(aux_triplet, 100, 0, p, aux_slice) for p in (100000, 85000, 50000)]
        _write_messages(grb_bs_plus_aux, msgs_bs)

        data = read_grib(grb_bs_plus_aux)
        assert data["attrs"]["vertical_coord_type"] == "mixed"
        assert data["vertical_coord_type_derived"] is True
        assert data["var_vertical_coord_types"] == {"var_0_3_5": "isobaric"}
        assert data["sigma"] is not None
        np.testing.assert_allclose(data["sigma"], sigma_asc, atol=1e-7)
        np.testing.assert_allclose(data["var_sigma"]["T"], sigma_asc, atol=1e-7)

        with pytest.warns(UserWarning, match="var_0_3_5"):
            with DryLBM.from_grib(grb_bs_plus_aux, truncation=7) as loaded:
                # Must preserve T's custom sigma levels (descending), NOT model defaults
                np.testing.assert_allclose(loaded.sigma, custom_sigma, atol=1e-7)
                np.testing.assert_allclose(
                    loaded.get_basic_state()["T"], bs_ref["T"], rtol=1e-4, atol=1e-4
                )

        # 2. Valid forcing_T on ascending model.sigma + unrelated pressure auxiliary
        grb_f_plus_aux = tmp_io_dir / "sigma_forcing_plus_pressure_aux.grib2"
        q_asc = q_ref[::-1]
        msgs_f = [
            ((0, 0, 192), 104, 8, round(float(s) * 1e8), q_asc[k]) for k, s in enumerate(sigma_asc)
        ] + [(aux_triplet, 100, 0, p, aux_slice) for p in (100000, 85000, 50000)]
        _write_messages(grb_f_plus_aux, msgs_f)
        with pytest.warns(UserWarning, match="var_0_3_5"):
            forcing = model.read_forcing(grb_f_plus_aux)
        assert forcing["forcing_T"] is not None
        np.testing.assert_allclose(forcing["forcing_T"], q_ref, rtol=1e-5, atol=1e-8)

        # 3. Shifted sigma forcing_T + unrelated pressure auxiliary MUST still be rejected
        #    (proving sigma was preserved rather than silently cleared to None)
        grb_f_shifted = tmp_io_dir / "shifted_sigma_forcing_plus_pressure_aux.grib2"
        sigma_shifted = np.array([0.85, 0.60, 0.35, 0.10], dtype=np.float64)
        msgs_f_shifted = [
            ((0, 0, 192), 104, 8, round(float(s) * 1e8), q_ref[k])
            for k, s in enumerate(sigma_shifted)
        ] + [(aux_triplet, 100, 0, p, aux_slice) for p in (100000, 85000, 50000)]
        _write_messages(grb_f_shifted, msgs_f_shifted)
        with pytest.warns(UserWarning, match="var_0_3_5"):
            with pytest.raises(ValueError, match="do not match model.sigma"):
                model.read_forcing(grb_f_shifted)

        # 4. Selected T on pressure levels + unrelated sigma auxiliary MUST be rejected
        grb_pressure_T = tmp_io_dir / "pressure_T_plus_sigma_aux.grib2"
        msgs_p_T = [
            ((0, 0, 0), 100, 0, p, bs_ref["T"][k])
            for k, p in enumerate((100000, 85000, 50000, 20000))
        ] + [(aux_triplet, 104, 8, round(float(s) * 1e8), aux_slice) for s in custom_sigma]
        _write_messages(grb_pressure_T, msgs_p_T)
        with pytest.warns(UserWarning, match="var_0_3_5"):
            with pytest.raises(ValueError, match="isobaric"):
                DryLBM.from_grib(grb_pressure_T, truncation=7)

        # 5. Valid T on 4 custom sigma levels + unrelated sigma auxiliary on 2 different sigma levels
        grb_disjoint_sigma_aux = tmp_io_dir / "disjoint_sigma_aux.grib2"
        msgs_disjoint_aux = [
            ((0, 0, 0), 104, 8, round(float(s) * 1e8), bs_ref["T"][k])
            for k, s in enumerate(custom_sigma)
        ] + [(aux_triplet, 104, 8, round(float(s) * 1e8), aux_slice) for s in (0.8, 0.3)]
        _write_messages(grb_disjoint_sigma_aux, msgs_disjoint_aux)
        with pytest.warns(UserWarning, match="var_0_3_5"):
            with DryLBM.from_grib(grb_disjoint_sigma_aux, truncation=7) as loaded:
                np.testing.assert_allclose(loaded.sigma, custom_sigma, atol=1e-7)
                np.testing.assert_allclose(
                    loaded.get_basic_state()["T"], bs_ref["T"], rtol=1e-4, atol=1e-4
                )

        # 6. Two selected 3D fields (u and T) with inconsistent sigma axes fail explicitly
        grb_inconsistent_selected = tmp_io_dir / "inconsistent_selected_sigma.grib2"
        msgs_inconsistent = [
            ((0, 2, 2), 104, 8, round(float(s) * 1e8), bs_ref["u"][k])
            for k, s in enumerate(custom_sigma)
        ] + [
            ((0, 0, 0), 104, 8, round(float(s) * 1e8), bs_ref["T"][k])
            for k, s in enumerate(custom_sigma[:3])
        ]
        _write_messages(grb_inconsistent_selected, msgs_inconsistent)
        with pytest.raises(ValueError, match="inconsistent sigma levels"):
            DryLBM.from_grib(grb_inconsistent_selected, truncation=7)


def test_damping_preset_and_scalar_hdiff_roundtrip_netcdf_and_xarray(tmp_io_dir: Path) -> None:
    """Non-default preset, hdiff_order, hdiff_efold_sec, and pi_damping round-trip to machine precision."""
    import netCDF4
    from conftest import make_gill_heating, make_zonal_basic_state
    from openlbm import DryLBM

    rng = np.random.default_rng(2026)
    with DryLBM(
        truncation=7,
        nlev=5,
        damping_preset="experimental_weak_ft",
        hdiff_order=2,
        hdiff_efold_sec=43200.0,
        pi_damping=1e-7,
    ) as orig:
        bs = make_zonal_basic_state(orig.lat, orig.lon, orig.sigma)
        orig.set_basic_state(**bs, spectral_truncate=True)
        Q = make_gill_heating(orig.lat, orig.lon, orig.sigma, amplitude_k_per_day=1.0)
        x = _random_physical_state(orig, rng)
        L_orig = orig.apply_operator(x)
        sol_orig = orig.solve_steady(forcing_T=Q, tol=1e-13, max_iter=300)
        assert sol_orig["info"].converged

        nc_path = tmp_io_dir / "damping_scalar_roundtrip.nc"
        orig.to_netcdf(nc_path)
        ds = orig.to_xarray()

        # Verify global attributes and CF-friendly 1D profile attributes in NetCDF4 and xarray
        with netCDF4.Dataset(str(nc_path), "r") as ncds:
            assert ncds.getncattr("damping_preset") == "experimental_weak_ft"
            assert int(ncds.getncattr("hdiff_order")) == 2
            assert float(ncds.getncattr("hdiff_efold_sec")) == pytest.approx(43200.0)
            assert float(ncds.getncattr("pi_damping")) == pytest.approx(1e-7)
            for pname in ("rayleigh_vor", "rayleigh_div", "newtonian_T"):
                assert pname in ncds.variables
                assert ncds.variables[pname].dimensions == ("sigma",)
                assert ncds.variables[pname].getncattr("units") == "s-1"
                assert "long_name" in ncds.variables[pname].ncattrs()

        assert ds.attrs["damping_preset"] == "experimental_weak_ft"
        assert int(ds.attrs["hdiff_order"]) == 2
        assert float(ds.attrs["hdiff_efold_sec"]) == pytest.approx(43200.0)
        assert float(ds.attrs["pi_damping"]) == pytest.approx(1e-7)
        for pname in ("rayleigh_vor", "rayleigh_div", "newtonian_T"):
            assert pname in ds.data_vars
            assert ds[pname].dims == ("sigma",)
            assert ds[pname].attrs["units"] == "s-1"
            assert "long_name" in ds[pname].attrs

        # Low-level readers exclude 1D damping profiles from fields and return them separately
        raw_nc = read_netcdf(nc_path)
        raw_xr = from_xarray(ds)
        for raw in (raw_nc, raw_xr):
            for pname in ("rayleigh_vor", "rayleigh_div", "newtonian_T"):
                assert pname not in raw["fields"]
                assert pname in raw["damping_profiles"]

        # Reload via NetCDF4 and xarray and verify operator + steady-state solution match
        with (
            DryLBM.from_netcdf(nc_path) as m_nc,
            DryLBM.from_xarray(ds) as m_xr,
        ):
            for reloaded in (m_nc, m_xr):
                assert reloaded.damping_preset == "experimental_weak_ft"
                assert reloaded.hdiff_order == 2
                assert reloaded.hdiff_efold_sec == pytest.approx(43200.0)
                assert reloaded.pi_damping == pytest.approx(1e-7)
                np.testing.assert_allclose(
                    reloaded.apply_operator(x), L_orig, rtol=1e-13, atol=1e-13
                )
                sol_re = reloaded.solve_steady(forcing_T=Q, tol=1e-13, max_iter=300)
                assert sol_re["info"].converged
                for key in ("u", "v", "T", "ps"):
                    rel_l2 = float(
                        np.linalg.norm(sol_re[key] - sol_orig[key])
                        / max(np.linalg.norm(sol_orig[key]), 1e-30)
                    )
                    assert rel_l2 < 1e-13, f"Steady-state {key} rel L2 diff={rel_l2:.3e}"

    # Also verify non-default hdiff_order=4 round-trips cleanly
    with DryLBM(
        truncation=5, nlev=4, hdiff_order=4, hdiff_efold_sec=10800.0, pi_damping=2e-6
    ) as m4:
        x4 = _random_physical_state(m4, rng)
        L4 = m4.apply_operator(x4)
        nc4 = tmp_io_dir / "hdiff_order4.nc"
        m4.to_netcdf(nc4)
        ds4 = m4.to_xarray()
        with DryLBM.from_netcdf(nc4) as r_nc4, DryLBM.from_xarray(ds4) as r_xr4:
            for r in (r_nc4, r_xr4):
                assert r.hdiff_order == 4
                assert r.hdiff_efold_sec == pytest.approx(10800.0)
                assert r.pi_damping == pytest.approx(2e-6)
                L4_re = r.apply_operator(x4)
                assert float(np.linalg.norm(L4_re - L4) / np.linalg.norm(L4)) < 1e-13


def test_custom_damping_profiles_roundtrip_both_sigma_orders(tmp_io_dir: Path) -> None:
    """Custom non-uniform 1D damping profiles round-trip identically for descending and ascending sigma."""
    from conftest import make_zonal_basic_state
    from openlbm import DryLBM

    rng = np.random.default_rng(31415)
    # Distinct non-uniform rates per level (surface-to-top)
    r_vor = np.array([1.2e-5, 4.5e-6, 1.1e-6, 3.0e-7, 8.0e-6], dtype=np.float64)
    r_div = np.array([2.0e-5, 6.0e-6, 9.0e-7, 5.0e-7, 9.5e-6], dtype=np.float64)
    n_T = np.array([1.5e-5, 3.2e-6, 2.2e-6, 7.5e-7, 6.0e-6], dtype=np.float64)

    with DryLBM(
        truncation=7,
        nlev=5,
        rayleigh_vor=r_vor,
        rayleigh_div=r_div,
        newtonian_T=n_T,
    ) as orig:
        bs = make_zonal_basic_state(orig.lat, orig.lon, orig.sigma)
        orig.set_basic_state(**bs, spectral_truncate=True)
        x = _random_physical_state(orig, rng)
        L_orig = orig.apply_operator(x)
        prof_orig = orig.get_damping_profiles()

        # 1. Surface-to-top (descending sigma) via NetCDF4 and xarray
        nc_desc = tmp_io_dir / "custom_profiles_desc.nc"
        orig.to_netcdf(nc_desc)
        ds_desc = orig.to_xarray()

        # 2. Top-to-bottom (ascending sigma) via reversed xarray and NetCDF4
        ds_asc = ds_desc.isel(sigma=slice(None, None, -1))
        assert float(ds_asc["sigma"].values[0]) < float(ds_asc["sigma"].values[-1])
        nc_asc = tmp_io_dir / "custom_profiles_asc.nc"
        asc_fields = {
            k: (v[::-1].copy() if v.ndim == 3 else v.copy())
            for k, v in orig.get_basic_state().items()
        }
        asc_profiles = {k: v[::-1].copy() for k, v in prof_orig.items()}
        write_netcdf(
            nc_asc,
            asc_fields,
            sigma=orig.sigma[::-1].copy(),
            sigma_half=orig.sigma_half[::-1].copy(),
            lat=orig.lat,
            lon=orig.lon,
            attrs=orig._extract_result_attrs(None),
            damping_profiles=asc_profiles,
        )

        for label, loader in (
            ("nc_desc", lambda: DryLBM.from_netcdf(nc_desc)),
            ("xr_desc", lambda: DryLBM.from_xarray(ds_desc)),
            ("nc_asc", lambda: DryLBM.from_netcdf(nc_asc)),
            ("xr_asc", lambda: DryLBM.from_xarray(ds_asc)),
        ):
            with loader() as reloaded:
                prof_re = reloaded.get_damping_profiles()
                for pname in ("rayleigh_vor", "rayleigh_div", "newtonian_T"):
                    np.testing.assert_allclose(
                        prof_re[pname],
                        prof_orig[pname],
                        rtol=1e-15,
                        atol=0.0,
                        err_msg=f"Mismatch for {pname} in {label}",
                    )
                np.testing.assert_allclose(
                    reloaded.apply_operator(x),
                    L_orig,
                    rtol=1e-13,
                    atol=1e-13,
                    err_msg=f"Operator mismatch in {label}",
                )


def test_damping_hdiff_override_precedence_and_legacy_fallback(tmp_io_dir: Path) -> None:
    """Explicit caller kwargs override persisted settings cleanly; legacy files load with zero warnings."""
    import warnings

    from openlbm import DryLBM

    custom_vor = np.array([3.0e-5, 2.0e-5, 1.0e-5, 5.0e-6], dtype=np.float64)
    with DryLBM(
        truncation=5,
        nlev=4,
        damping_preset="experimental_weak_ft",
        hdiff_order=4,
        hdiff_efold_sec=43200.0,
        pi_damping=1e-6,
    ) as exp_model:
        nc_exp = tmp_io_dir / "exp_saved.nc"
        exp_model.to_netcdf(nc_exp)
        ds_exp = exp_model.to_xarray()

    with DryLBM(truncation=5, nlev=4, damping_preset="default") as def_ref:
        def_profiles = def_ref.get_damping_profiles()

    # Overriding damping_preset='default' must NOT leak experimental_weak_ft's hdiff_efold_sec or profiles
    for reloaded_cm in (
        DryLBM.from_netcdf(nc_exp, damping_preset="default"),
        DryLBM.from_xarray(ds_exp, damping_preset="default"),
    ):
        with reloaded_cm as m:
            assert m.damping_preset == "default"
            assert m.hdiff_efold_sec == pytest.approx(86400.0)
            # Independent scalar attrs (hdiff_order, pi_damping) are still restored unless overridden
            assert m.hdiff_order == 4
            assert m.pi_damping == pytest.approx(1e-6)
            re_prof = m.get_damping_profiles()
            for pname in ("rayleigh_vor", "rayleigh_div", "newtonian_T"):
                np.testing.assert_allclose(re_prof[pname], def_profiles[pname], rtol=1e-14)

    # Explicit scalar and profile overrides win over persisted values
    for reloaded_cm in (
        DryLBM.from_netcdf(
            nc_exp,
            hdiff_order=2,
            hdiff_efold_sec=14400.0,
            pi_damping=0.0,
            rayleigh_vor=custom_vor,
        ),
        DryLBM.from_xarray(
            ds_exp,
            hdiff_order=2,
            hdiff_efold_sec=14400.0,
            pi_damping=0.0,
            rayleigh_vor=custom_vor,
        ),
    ):
        with reloaded_cm as m:
            assert m.damping_preset == "experimental_weak_ft"
            assert m.hdiff_order == 2
            assert m.hdiff_efold_sec == pytest.approx(14400.0)
            assert m.pi_damping == pytest.approx(0.0)
            np.testing.assert_allclose(
                m.get_damping_profiles()["rayleigh_vor"], custom_vor, rtol=1e-14
            )

    # Files without damping metadata (e.g. saved before damping persistence) load with zero warnings and defaults
    legacy_attrs = {
        "truncation": 5,
        "nlev": 4,
        "vertical_scheme": "simmons_burridge",
        "hdiff_momentum_mode": "shifted",
    }
    with DryLBM(truncation=5, nlev=4) as base:
        bs = base.get_basic_state()
        nc_legacy = tmp_io_dir / "legacy_no_damping_meta.nc"
        write_netcdf(
            nc_legacy,
            bs,
            sigma=base.sigma,
            lat=base.lat,
            lon=base.lon,
            attrs=legacy_attrs,
        )
        ds_legacy = to_xarray(
            bs,
            sigma=base.sigma,
            lat=base.lat,
            lon=base.lon,
            attrs=legacy_attrs,
        )

    for loader in (
        lambda: DryLBM.from_netcdf(nc_legacy),
        lambda: DryLBM.from_xarray(ds_legacy),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with loader() as m_leg:
                assert m_leg.damping_preset == "default"
                assert m_leg.hdiff_order == 2
                assert m_leg.hdiff_efold_sec == pytest.approx(86400.0)
                assert m_leg.pi_damping == pytest.approx(0.0)
                for pname in ("rayleigh_vor", "rayleigh_div", "newtonian_T"):
                    np.testing.assert_allclose(
                        m_leg.get_damping_profiles()[pname], def_profiles[pname], rtol=1e-14
                    )
        assert not caught, f"Unexpected warnings loading legacy dataset: {caught}"


def test_malformed_persisted_damping_metadata_rejected(tmp_io_dir: Path) -> None:
    """Malformed persisted damping/hyper-diffusion attrs or 1D profiles raise ValueError."""
    xr = pytest.importorskip("xarray")
    import netCDF4
    from openlbm import DryLBM

    with DryLBM(truncation=5, nlev=4) as base:
        base_ds = base.to_xarray()
        base_nc = tmp_io_dir / "base_valid.nc"
        base.to_netcdf(base_nc)

    bad_attr_cases = [
        ({"damping_preset": "nonexistent_preset"}, "damping_preset"),
        ({"damping_preset": 123}, "damping_preset"),
        ({"hdiff_order": -1}, "hdiff_order"),
        ({"hdiff_order": 2.5}, "hdiff_order"),
        ({"hdiff_order": "two"}, "hdiff_order"),
        ({"hdiff_efold_sec": float("nan")}, "hdiff_efold_sec"),
        ({"hdiff_efold_sec": float("inf")}, "hdiff_efold_sec"),
        ({"pi_damping": -1e-6}, "pi_damping"),
        ({"pi_damping": float("nan")}, "pi_damping"),
        ({"pi_damping": float("inf")}, "pi_damping"),
    ]

    for bad_attrs, match in bad_attr_cases:
        ds_bad = base_ds.copy()
        ds_bad.attrs = {**base_ds.attrs, **bad_attrs}
        with pytest.raises(ValueError, match=match):
            DryLBM.from_xarray(ds_bad)

    # Also verify NetCDF4 path rejects malformed global attrs
    nc_bad_attr = tmp_io_dir / "bad_attr.nc"
    nc_bad_attr.write_bytes(base_nc.read_bytes())
    with netCDF4.Dataset(str(nc_bad_attr), "a") as ncds:
        ncds.setncattr("damping_preset", "bogus_preset")
    with pytest.raises(ValueError, match="damping_preset"):
        DryLBM.from_netcdf(nc_bad_attr)

    # Bad 1D damping profiles: wrong length, NaN, negative
    ds_wrong_len = base_ds.drop_vars("rayleigh_vor").assign(
        rayleigh_vor=xr.DataArray(np.ones(3, dtype=np.float64), dims=("bad_lev",))
    )
    with pytest.raises(ValueError, match="rayleigh_vor"):
        DryLBM.from_xarray(ds_wrong_len)

    for bad_vals in (
        np.array([1e-5, np.nan, 1e-5, 1e-5], dtype=np.float64),
        np.array([1e-5, -1e-6, 1e-5, 1e-5], dtype=np.float64),
    ):
        ds_bad_prof = base_ds.copy(deep=True)
        ds_bad_prof["newtonian_T"] = (("sigma",), bad_vals)
        with pytest.raises(ValueError, match="newtonian_T"):
            DryLBM.from_xarray(ds_bad_prof)

        nc_bad_prof = tmp_io_dir / f"bad_prof_{int(np.isnan(bad_vals).any())}.nc"
        nc_bad_prof.write_bytes(base_nc.read_bytes())
        with netCDF4.Dataset(str(nc_bad_prof), "a") as ncds:
            ncds.variables["newtonian_T"][:] = bad_vals
        with pytest.raises(ValueError, match="newtonian_T"):
            DryLBM.from_netcdf(nc_bad_prof)


def test_from_xarray_budgets_damping_profiles_before_materialization() -> None:
    """from_xarray budgets 1D damping profiles under max_bytes without touching lazy .values."""
    from openlbm.io import from_xarray

    class _ExplodingLazyArray:
        def __init__(self, shape: tuple[int, ...], dims: tuple[str, ...]) -> None:
            self.shape = shape
            self.dims = dims
            self.attrs: dict[str, str] = {}

        @property
        def values(self) -> np.ndarray:
            raise AssertionError(
                "Lazy DataArray.values must not be materialized before max_bytes check"
            )

    class _FakeDataset:
        def __init__(self) -> None:
            self.coords = {
                "sigma": _ExplodingLazyArray((4,), ("sigma",)),
                "lat": _ExplodingLazyArray((4,), ("lat",)),
                "lon": _ExplodingLazyArray((8,), ("lon",)),
            }
            self.data_vars = {
                "ps": _ExplodingLazyArray((4, 8), ("lat", "lon")),
                "rayleigh_vor": _ExplodingLazyArray((4,), ("sigma",)),
                "rayleigh_div": _ExplodingLazyArray((4,), ("sigma",)),
                "newtonian_T": _ExplodingLazyArray((4,), ("sigma",)),
            }
            self.attrs: dict[str, object] = {}

    # Total bytes: sigma(32) + lat(32) + lon(64) + 3*damping(96) + ps(256) = 480 bytes.
    # Budget of 200 bytes allows coords (128) + 2 damping profiles (64) = 192, then fails on 3rd profile!
    with pytest.raises(ValueError, match="exceeds max_bytes"):
        from_xarray(_FakeDataset(), max_bytes=200)


def test_grib2_warns_on_non_default_damping_and_hdiff(tmp_io_dir: Path) -> None:
    """to_grib warns when non-default damping or hyper-diffusion settings are present, and stays silent for default legacy models."""
    import warnings

    from openlbm import DryLBM, HdiffMomentumMode, VerticalScheme

    legacy_base = {
        "truncation": 3,
        "nlev": 2,
        "sigma": np.array([0.8, 0.2], dtype=np.float64),
        "vertical_scheme": VerticalScheme.LEGACY_MIDPOINT,
        "hdiff_momentum_mode": HdiffMomentumMode.LEGACY,
    }

    cases = [
        ("preset", {"damping_preset": "experimental_weak_ft"}, "damping_preset"),
        ("hdiff_order", {"hdiff_order": 4}, "hdiff_order=4"),
        ("hdiff_efold", {"hdiff_efold_sec": 43200.0}, "hdiff_efold_sec"),
        ("pi_damping", {"pi_damping": 1e-6}, "pi_damping"),
        (
            "custom_prof",
            {"rayleigh_vor": np.array([5e-5, 1e-5], dtype=np.float64)},
            "custom 1D damping profiles",
        ),
    ]
    for label, extra, match in cases:
        with DryLBM(**legacy_base, **extra) as model:
            with pytest.warns(UserWarning, match=match):
                model.to_grib(tmp_io_dir / f"warn_{label}.grib2")

    # Round-tripping a standard default legacy model through NetCDF4 must NOT trigger spurious GRIB2 warnings
    with DryLBM(**legacy_base) as std_legacy:
        nc_std = tmp_io_dir / "std_legacy_roundtrip.nc"
        std_legacy.to_netcdf(nc_std)
    with DryLBM.from_netcdf(nc_std, truncation=3) as reloaded_std:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            reloaded_std.to_grib(tmp_io_dir / "std_legacy_roundtrip.grib2")
        assert not caught, (
            f"Unexpected warnings after NetCDF round-trip of default legacy model: {caught}"
        )


def test_persisted_damping_profile_rate_units_validated_netcdf_and_xarray(
    tmp_io_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Both NetCDF4 and xarray paths reject non-s-1 damping rate units (e.g. day-1) and accept s-1 equivalents."""
    xr = pytest.importorskip("xarray")
    import netCDF4
    from openlbm import DryLBM
    from openlbm.cli import main as cli_main

    custom_vor = np.array([1.2e-5, 4.5e-6, 1.1e-6, 3.0e-7], dtype=np.float64)
    with DryLBM(truncation=5, nlev=4, rayleigh_vor=custom_vor) as base:
        base_ds = base.to_xarray()
        base_nc = tmp_io_dir / "damping_units_base.nc"
        base.to_netcdf(base_nc)

    # Non-s-1 units (including explicit day-1) must be rejected on both xarray and NetCDF4 paths
    for bad_unit in ("day-1", "d-1", "1/day", "hr-1", "days", "K", "m s-1", "1", "", 123):
        ds_bad = base_ds.copy(deep=True)
        ds_bad["rayleigh_vor"].attrs = {"units": bad_unit}
        with pytest.raises(ValueError, match="unsupported units"):
            DryLBM.from_xarray(ds_bad)

        nc_bad = tmp_io_dir / f"damping_bad_unit_{abs(hash(str(bad_unit))) % 100000}.nc"
        nc_bad.write_bytes(base_nc.read_bytes())
        with netCDF4.Dataset(str(nc_bad), "a") as ncds:
            ncds.variables["rayleigh_vor"].setncattr("units", bad_unit)
        with pytest.raises(ValueError, match="unsupported units"):
            DryLBM.from_netcdf(nc_bad)

    # CLI convert must also reject day-1 damping profiles instead of silently relabeling them as s-1
    nc_day = tmp_io_dir / "damping_day_inv.nc"
    nc_day.write_bytes(base_nc.read_bytes())
    with netCDF4.Dataset(str(nc_day), "a") as ncds:
        ncds.variables["rayleigh_vor"].setncattr("units", "day-1")
    rc = cli_main(["convert", str(nc_day), str(tmp_io_dir / "converted_bad_unit.nc")])
    assert rc != 0
    assert "unsupported units" in capsys.readouterr().err

    # Equivalent SI s-1 spellings and absent units attribute are accepted on both paths
    for ok_unit in ("s-1", "1/s", "s^-1", "s**-1", "Hz", None):
        ds_ok = base_ds.copy(deep=True)
        if ok_unit is None:
            ds_ok["rayleigh_vor"].attrs.pop("units", None)
        else:
            ds_ok["rayleigh_vor"].attrs["units"] = ok_unit
        with DryLBM.from_xarray(ds_ok) as m_xr:
            np.testing.assert_allclose(
                m_xr.get_damping_profiles()["rayleigh_vor"], custom_vor, rtol=1e-15
            )

        nc_ok = tmp_io_dir / f"damping_ok_unit_{ok_unit or 'none'}".replace("/", "_").replace(
            "*", "x"
        ).replace("^", "p")
        nc_ok = nc_ok.with_suffix(".nc")
        nc_ok.write_bytes(base_nc.read_bytes())
        with netCDF4.Dataset(str(nc_ok), "a") as ncds:
            if ok_unit is None:
                ncds.variables["rayleigh_vor"].delncattr("units")
            else:
                ncds.variables["rayleigh_vor"].setncattr("units", ok_unit)
        with DryLBM.from_netcdf(nc_ok) as m_nc:
            np.testing.assert_allclose(
                m_nc.get_damping_profiles()["rayleigh_vor"], custom_vor, rtol=1e-15
            )

    # Explicitly overriding the profile or damping_preset bypasses the persisted profile
    ds_day_override = base_ds.copy(deep=True)
    ds_day_override["rayleigh_vor"] = xr.DataArray(
        custom_vor * 86400.0, dims=("sigma",), attrs={"units": "day-1"}
    )
    with DryLBM.from_xarray(ds_day_override, damping_preset="default") as m_ov:
        assert m_ov.damping_preset == "default"


def test_persisted_damping_profile_axis_identity_validated_netcdf_and_xarray(
    tmp_io_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Both NetCDF4 and xarray paths reject damping profiles on reversed/alternate vertical axes."""
    xr = pytest.importorskip("xarray")
    import netCDF4
    from openlbm import DryLBM
    from openlbm.cli import main as cli_main

    custom_vor = np.array([1.2e-5, 4.5e-6, 1.1e-6, 3.0e-7], dtype=np.float64)
    with DryLBM(truncation=5, nlev=4, rayleigh_vor=custom_vor) as base:
        base_ds = base.to_xarray()
        base_nc = tmp_io_dir / "damping_axis_base.nc"
        base.to_netcdf(base_nc)
        sigma_desc = base.sigma.copy()

    # 1. Same-length independently reversed sigma dimension (sigma_rev = sigma[::-1])
    ds_rev_dim = base_ds.drop_vars("rayleigh_vor").assign_coords(
        sigma_rev=("sigma_rev", sigma_desc[::-1].copy(), {"units": "1"})
    )
    ds_rev_dim["rayleigh_vor"] = xr.DataArray(
        custom_vor[::-1].copy(), dims=("sigma_rev",), attrs={"units": "s-1"}
    )
    with pytest.raises(ValueError, match="dimension mismatch"):
        DryLBM.from_xarray(ds_rev_dim)

    nc_rev_dim = tmp_io_dir / "damping_reversed_dim.nc"
    with (
        netCDF4.Dataset(str(base_nc), "r") as src,
        netCDF4.Dataset(str(nc_rev_dim), "w", format="NETCDF4") as dst,
    ):
        for k in src.ncattrs():
            dst.setncattr(k, src.getncattr(k))
        for dname, dim in src.dimensions.items():
            dst.createDimension(dname, len(dim))
        dst.createDimension("sigma_rev", len(sigma_desc))
        srev = dst.createVariable("sigma_rev", "f8", ("sigma_rev",))
        srev.units = "1"
        srev[:] = sigma_desc[::-1]
        for vname, var in src.variables.items():
            if vname == "rayleigh_vor":
                pvar = dst.createVariable("rayleigh_vor", "f8", ("sigma_rev",))
                pvar.units = "s-1"
                pvar[:] = custom_vor[::-1]
            else:
                outv = dst.createVariable(vname, var.datatype, var.dimensions)
                for ak in var.ncattrs():
                    outv.setncattr(ak, var.getncattr(ak))
                outv[:] = var[:]

    with pytest.raises(ValueError, match="dimension mismatch"):
        DryLBM.from_netcdf(nc_rev_dim)

    # CLI convert must also reject a reversed-sigma damping profile dimension
    rc = cli_main(["convert", str(nc_rev_dim), str(tmp_io_dir / "converted_rev_dim.nc")])
    assert rc != 0
    assert "dimension mismatch" in capsys.readouterr().err

    # 2. Same-length unrelated dimension (no coordinate variable) and 2D profile
    ds_unlabeled = base_ds.drop_vars("rayleigh_vor")
    ds_unlabeled["rayleigh_vor"] = xr.DataArray(
        custom_vor.copy(), dims=("alt_z",), attrs={"units": "s-1"}
    )
    with pytest.raises(ValueError, match="dimension mismatch"):
        DryLBM.from_xarray(ds_unlabeled)

    ds_2d_prof = base_ds.drop_vars("rayleigh_vor")
    ds_2d_prof["rayleigh_vor"] = xr.DataArray(
        np.broadcast_to(custom_vor[:, None], (len(sigma_desc), base_ds.sizes["lat"])).copy(),
        dims=("sigma", "lat"),
        attrs={"units": "s-1"},
    )
    with pytest.raises(ValueError, match="must be 1D"):
        DryLBM.from_xarray(ds_2d_prof)

    # 3. Explicit CF coordinates attribute pointing to an alternate sigma coordinate
    ds_alt_ref = base_ds.assign_coords(
        sigma_alt=(
            "sigma",
            sigma_desc[::-1].copy(),
            {"standard_name": "atmosphere_sigma_coordinate", "units": "1"},
        )
    )
    ds_alt_ref["rayleigh_vor"].attrs["coordinates"] = "sigma_alt"
    with pytest.raises(ValueError, match="alternate sigma coordinate"):
        DryLBM.from_xarray(ds_alt_ref)

    nc_alt_ref = tmp_io_dir / "damping_alt_coord_ref.nc"
    nc_alt_ref.write_bytes(base_nc.read_bytes())
    with netCDF4.Dataset(str(nc_alt_ref), "a") as ncds:
        salt = ncds.createVariable("sigma_alt", "f8", ("sigma",))
        salt.standard_name = "atmosphere_sigma_coordinate"
        salt.units = "1"
        salt[:] = sigma_desc[::-1]
        ncds.variables["rayleigh_vor"].setncattr("coordinates", "sigma_alt")
    with pytest.raises(ValueError, match="alternate sigma coordinate"):
        DryLBM.from_netcdf(nc_alt_ref)

    # 4. Positive control: selected sigma alias ('lev', ascending) works on both NetCDF4 and xarray
    ds_lev_asc = base_ds.rename({"sigma": "lev"}).isel(lev=slice(None, None, -1))
    with DryLBM.from_xarray(ds_lev_asc) as m_lev_xr:
        np.testing.assert_allclose(
            m_lev_xr.get_damping_profiles()["rayleigh_vor"], custom_vor, rtol=1e-15
        )

    nc_lev_asc = tmp_io_dir / "damping_lev_alias_asc.nc"
    with (
        netCDF4.Dataset(str(base_nc), "r") as src,
        netCDF4.Dataset(str(nc_lev_asc), "w", format="NETCDF4") as dst,
    ):
        for k in src.ncattrs():
            dst.setncattr(k, src.getncattr(k))
        for dname, dim in src.dimensions.items():
            dst.createDimension("lev" if dname == "sigma" else dname, len(dim))
        for vname, var in src.variables.items():
            out_name = "lev" if vname == "sigma" else vname
            out_dims = tuple("lev" if d == "sigma" else d for d in var.dimensions)
            outv = dst.createVariable(out_name, var.datatype, out_dims)
            for ak in var.ncattrs():
                outv.setncattr(ak, var.getncattr(ak))
            arr = np.asarray(var[:])
            if "lev" in out_dims:
                arr = arr[::-1]
            outv[:] = arr
    with DryLBM.from_netcdf(nc_lev_asc) as m_lev_nc:
        np.testing.assert_allclose(
            m_lev_nc.get_damping_profiles()["rayleigh_vor"], custom_vor, rtol=1e-15
        )


def test_read_forcing_xarray_parity_and_orientation(tmp_io_dir: Path) -> None:
    """DryLBM.read_forcing_xarray matches read_forcing for orientation, aliases, allow_empty, and max_bytes."""
    from openlbm import DryLBM

    xr = pytest.importorskip("xarray")

    with DryLBM(truncation=5, nlev=3) as model:
        rng = np.random.default_rng(7)
        q_model = rng.standard_normal((model.nlev, model.nlat, model.nlon)) * 1e-5
        fps_model = rng.standard_normal((model.nlat, model.nlon)) * 1e-3

        # Reorder to ascending sigma, N->S lat, and [-180, 180) lon
        sigma_asc = model.sigma[::-1]
        lat_ns = model.lat[::-1]
        lon_180 = np.where(model.lon >= 180.0, model.lon - 360.0, model.lon)
        lon_order = np.argsort(lon_180)
        lon_shifted = lon_180[lon_order]

        q_shifted = q_model[::-1, ::-1, :][:, :, lon_order]
        fps_shifted = fps_model[::-1, :][:, lon_order]

        ds = xr.Dataset(
            data_vars={
                "Q": (
                    ("sigma", "lat", "lon"),
                    q_shifted,
                    {
                        "standard_name": "tendency_of_air_temperature",
                        "units": "K s-1",
                    },
                ),
                "forcing_ps": (("lat", "lon"), fps_shifted, {"units": "Pa s-1"}),
                "extra_unused": (("lat", "lon"), np.zeros_like(fps_shifted)),
            },
            coords={
                "sigma": ("sigma", sigma_asc),
                "lat": ("lat", lat_ns),
                "lon": ("lon", lon_shifted),
            },
        )
        nc_path = tmp_io_dir / "forcing_parity.nc"
        ds.to_netcdf(nc_path)

        with pytest.warns(UserWarning, match="Ignoring unrecognized forcing variable") as rec_xr:
            forcing_xr = model.read_forcing_xarray(ds)
        with pytest.warns(UserWarning, match="Ignoring unrecognized forcing variable"):
            forcing_nc = model.read_forcing(nc_path)

        assert rec_xr[0].filename == __file__
        np.testing.assert_allclose(forcing_xr["forcing_T"], q_model, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(forcing_xr["forcing_ps"], fps_model, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(forcing_xr["forcing_T"], forcing_nc["forcing_T"])
        np.testing.assert_allclose(forcing_xr["forcing_ps"], forcing_nc["forcing_ps"])
        assert forcing_xr["forcing_vor"] is None
        assert forcing_xr["forcing_div"] is None

        # allow_empty=True on unrecognized variables
        ds_empty = xr.Dataset(
            data_vars={"unrelated": (("lat", "lon"), np.zeros((model.nlat, model.nlon)))},
            coords={"lat": ("lat", model.lat), "lon": ("lon", model.lon)},
        )
        with pytest.raises(ValueError, match="No recognized forcing variables"):
            model.read_forcing_xarray(ds_empty)
        empty = model.read_forcing_xarray(ds_empty, allow_empty=True)
        assert all(v is None for v in empty.values())

        # max_bytes is enforced
        with pytest.raises(ValueError, match="max_bytes"):
            model.read_forcing_xarray(ds, max_bytes=64)


@pytest.mark.parametrize(
    ("time_dim", "time_attrs"),
    [
        ("valid_time", {}),
        ("t", {"axis": "T"}),
        ("forecast_time", {"standard_name": "time"}),
    ],
)
def test_singleton_valid_time_and_cf_time_coords_netcdf_and_xarray(
    tmp_io_dir: Path,
    time_dim: str,
    time_attrs: dict[str, str],
) -> None:
    """Singleton valid_time and CF axis='T'/standard_name='time' dims are squeezed in NetCDF and xarray."""
    import netCDF4
    from openlbm import DryLBM

    xr = pytest.importorskip("xarray")

    with DryLBM(truncation=5, nlev=3) as ref:
        bs = ref.get_basic_state()
        q_ref = np.full_like(bs["T"], 1e-5)

        # 1. NetCDF basic state & forcing with singleton custom/ERA5 time coordinate
        nc_path = tmp_io_dir / f"singleton_{time_dim}.nc"
        with netCDF4.Dataset(str(nc_path), "w", format="NETCDF4") as ds_nc:
            ds_nc.createDimension(time_dim, 1)
            ds_nc.createDimension("sigma", ref.nlev)
            ds_nc.createDimension("lat", ref.nlat)
            ds_nc.createDimension("lon", ref.nlon)

            v_t = ds_nc.createVariable(time_dim, "f8", (time_dim,))
            for k, v in time_attrs.items():
                setattr(v_t, k, v)
            v_t[:] = [0.0]

            ds_nc.createVariable("sigma", "f8", ("sigma",))[:] = ref.sigma
            ds_nc.createVariable("lat", "f8", ("lat",))[:] = ref.lat
            ds_nc.createVariable("lon", "f8", ("lon",))[:] = ref.lon

            v_u = ds_nc.createVariable("u", "f8", (time_dim, "sigma", "lat", "lon"))
            v_u[:] = bs["u"][None, ...]
            v_ps = ds_nc.createVariable("ps", "f8", (time_dim, "lat", "lon"))
            v_ps[:] = bs["ps"][None, ...]

        nc_io = read_netcdf(nc_path)
        assert time_dim not in nc_io["fields"]
        assert time_dim in nc_io["time_dims"]
        assert nc_io["fields"]["u"].shape == bs["u"].shape
        assert nc_io["fields"]["ps"].shape == bs["ps"].shape

        with DryLBM.from_netcdf(nc_path, truncation=5) as loaded_nc:
            np.testing.assert_allclose(loaded_nc.get_basic_state()["u"], bs["u"])
            np.testing.assert_allclose(loaded_nc.get_basic_state()["ps"], bs["ps"])

        # 2. xarray basic state & forcing with singleton custom/ERA5 time coordinate
        ds_xr = xr.Dataset(
            data_vars={
                "u": ((time_dim, "sigma", "lat", "lon"), bs["u"][None, ...]),
                "ps": ((time_dim, "lat", "lon"), bs["ps"][None, ...]),
            },
            coords={
                time_dim: (time_dim, np.array([0.0]), dict(time_attrs)),
                "sigma": ("sigma", ref.sigma),
                "lat": ("lat", ref.lat),
                "lon": ("lon", ref.lon),
            },
        )
        xr_io = from_xarray(ds_xr)
        assert time_dim in xr_io["time_dims"]
        assert xr_io["fields"]["u"].shape == bs["u"].shape
        assert xr_io["fields"]["ps"].shape == bs["ps"].shape

        with DryLBM.from_xarray(ds_xr, truncation=5) as loaded_xr:
            np.testing.assert_allclose(loaded_xr.get_basic_state()["u"], bs["u"])
            np.testing.assert_allclose(loaded_xr.get_basic_state()["ps"], bs["ps"])

        ds_forcing = xr.Dataset(
            data_vars={
                "forcing_T": (
                    (time_dim, "sigma", "lat", "lon"),
                    q_ref[None, ...],
                    {"units": "K s-1"},
                ),
            },
            coords={
                time_dim: (time_dim, np.array([0.0]), dict(time_attrs)),
                "sigma": ("sigma", ref.sigma),
                "lat": ("lat", ref.lat),
                "lon": ("lon", ref.lon),
            },
        )
        forcing = ref.read_forcing_xarray(ds_forcing)
        np.testing.assert_allclose(forcing["forcing_T"], q_ref)


def test_cli_convert_grib2_warnings_and_silent_default_legacy(tmp_io_dir: Path) -> None:
    """CLI convert to GRIB2 stays silent for default legacy files and warns on non-default or malformed metadata."""
    import warnings

    import netCDF4
    from openlbm import DryLBM, HdiffMomentumMode, VerticalScheme
    from openlbm.cli import main as cli_main

    legacy_base = {
        "truncation": 3,
        "nlev": 2,
        "sigma": np.array([0.8, 0.2], dtype=np.float64),
        "vertical_scheme": VerticalScheme.LEGACY_MIDPOINT,
        "hdiff_momentum_mode": HdiffMomentumMode.LEGACY,
    }

    # 1. Default legacy NetCDF4 export (including descending midpoint sigma_half) converts silently
    with DryLBM(**legacy_base) as std_legacy:
        nc_std = tmp_io_dir / "cli_std_legacy.nc"
        std_legacy.to_netcdf(nc_std)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rc = cli_main(["convert", str(nc_std), str(tmp_io_dir / "cli_std_legacy.grib2")])
    assert rc == 0
    assert not caught, f"Unexpected warnings converting default legacy NetCDF to GRIB2: {caught}"

    # Descending midpoint sigma_half (bottom-to-top [1.0, 0.5, 0.0]) must also stay silent
    nc_desc_mid = tmp_io_dir / "cli_std_legacy_desc_sh.nc"
    nc_desc_mid.write_bytes(nc_std.read_bytes())
    with netCDF4.Dataset(str(nc_desc_mid), "a") as ds_nc:
        ds_nc.variables["sigma_half"][:] = np.array([1.0, 0.5, 0.0], dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught_desc:
        warnings.simplefilter("always")
        rc = cli_main(["convert", str(nc_desc_mid), str(tmp_io_dir / "cli_std_legacy_desc.grib2")])
    assert rc == 0
    assert not caught_desc, f"Unexpected warnings for descending midpoint sigma_half: {caught_desc}"

    # 2. Each non-default model setting emits the GRIB2 configuration warning on CLI convert
    non_default_cases = [
        ("vscheme", {"vertical_scheme": VerticalScheme.SIMMONS_BURRIDGE}),
        ("sigma_half", {"sigma_half": np.array([1.0, 0.55, 0.0], dtype=np.float64)}),
        ("hdiff_mode", {"hdiff_momentum_mode": HdiffMomentumMode.SHIFTED}),
        ("preset", {"damping_preset": "experimental_weak_ft"}),
        ("hdiff_order", {"hdiff_order": 4}),
        ("hdiff_efold", {"hdiff_efold_sec": 43200.0}),
        ("pi_damping", {"pi_damping": 1e-6}),
        ("custom_prof", {"rayleigh_vor": np.array([5e-5, 1e-5], dtype=np.float64)}),
    ]
    for label, overrides in non_default_cases:
        cfg = {**legacy_base, **overrides}
        nc_case = tmp_io_dir / f"cli_nondefault_{label}.nc"
        grb_case = tmp_io_dir / f"cli_nondefault_{label}.grib2"
        with DryLBM(**cfg) as model:
            model.to_netcdf(nc_case)
        with pytest.warns(UserWarning, match="GRIB2 output does not store"):
            rc = cli_main(["convert", str(nc_case), str(grb_case)])
        assert rc == 0

    # 3. Malformed or non-finite numeric attributes are conservatively treated as non-default
    malformed_attrs: list[tuple[str, str, object]] = [
        ("hdiff_order_str", "hdiff_order", "not_an_int"),
        ("hdiff_order_float", "hdiff_order", 2.5),
        ("hdiff_efold_str", "hdiff_efold_sec", "not_a_float"),
        ("hdiff_efold_nan", "hdiff_efold_sec", float("nan")),
        ("hdiff_efold_inf", "hdiff_efold_sec", float("inf")),
        ("pi_damping_str", "pi_damping", "bad"),
        ("pi_damping_nan", "pi_damping", float("nan")),
    ]
    for label, attr_name, bad_val in malformed_attrs:
        nc_bad = tmp_io_dir / f"cli_malformed_{label}.nc"
        grb_bad = tmp_io_dir / f"cli_malformed_{label}.grib2"
        nc_bad.write_bytes(nc_std.read_bytes())
        with netCDF4.Dataset(str(nc_bad), "a") as ds_nc:
            ds_nc.setncattr(attr_name, bad_val)
        with pytest.warns(UserWarning, match="GRIB2 output does not store"):
            rc = cli_main(["convert", str(nc_bad), str(grb_bad)])
        assert rc == 0


def test_check_grib_nonroundtrippable_config_edge_cases() -> None:
    """Shared GRIB2 config helper handles descending sigma_half, malformed values, and shape mismatches."""
    from openlbm.model import _check_grib_nonroundtrippable_config

    sigma = np.array([0.8, 0.2], dtype=np.float64)

    # Default legacy config with descending midpoint sigma_half -> all flags False
    flags_default = _check_grib_nonroundtrippable_config(
        vertical_scheme="legacy_midpoint",
        hdiff_momentum_mode="legacy",
        sigma=sigma,
        sigma_half=np.array([1.0, 0.5, 0.0], dtype=np.float64),
        damping_preset="default",
        hdiff_order=2,
        hdiff_efold_sec=86400.0,
        pi_damping=0.0,
    )
    assert not any(flags_default.values())

    # Descending non-midpoint sigma_half -> flagged
    flags_non_mid = _check_grib_nonroundtrippable_config(
        sigma=sigma,
        sigma_half=np.array([1.0, 0.6, 0.0], dtype=np.float64),
    )
    assert flags_non_mid["has_non_midpoint_interfaces"]

    # Mismatched sigma_half shape -> flagged instead of raising
    flags_bad_sh = _check_grib_nonroundtrippable_config(
        sigma=sigma,
        sigma_half=np.array([0.0, 1.0], dtype=np.float64),
    )
    assert flags_bad_sh["has_non_midpoint_interfaces"]

    # Mismatched damping_profiles shape -> flagged instead of raising
    flags_bad_prof = _check_grib_nonroundtrippable_config(
        sigma=sigma,
        damping_profiles={"rayleigh_vor": np.array([1e-5, 2e-5, 3e-5], dtype=np.float64)},
    )
    assert flags_bad_prof["has_custom_damping_profiles"]

    # Explicit has_custom_damping_profiles=False takes precedence over raw profiles
    flags_override = _check_grib_nonroundtrippable_config(
        sigma=sigma,
        damping_profiles={"rayleigh_vor": np.array([1e-5, 2e-5, 3e-5], dtype=np.float64)},
        has_custom_damping_profiles=False,
    )
    assert not flags_override["has_custom_damping_profiles"]

    # Non-parseable / non-finite numeric values -> conservatively flagged
    flags_malformed = _check_grib_nonroundtrippable_config(
        hdiff_order="abc",
        hdiff_efold_sec=float("nan"),
        pi_damping=float("inf"),
    )
    assert flags_malformed["is_non_default_hdiff_order"]
    assert flags_malformed["is_non_default_hdiff_efold"]
    assert flags_malformed["is_non_default_pi_damping"]


def test_cli_convert_trajectory_netcdf_to_netcdf(tmp_io_dir: Path) -> None:
    """CLI convert preserves full trajectory, 3D ps, and time coordinate for NetCDF4 output."""
    from openlbm import DryLBM, HdiffMomentumMode, VerticalScheme
    from openlbm.cli import main as cli_main
    from openlbm.io import read_netcdf

    with DryLBM(
        truncation=3,
        nlev=2,
        sigma=np.array([0.8, 0.2], dtype=np.float64),
        vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
        hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
    ) as model:
        forcing_T = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        forcing_T[0] = 1e-5 * np.cos(np.deg2rad(model.lat))[:, None]
        res = model.integrate(forcing_T=forcing_T, dt=1800.0, nsteps=4, output_interval=2)
        traj_nc = tmp_io_dir / "traj_in.nc"
        model.to_netcdf(traj_nc, res)

    out_nc = tmp_io_dir / "traj_out.nc"
    assert cli_main(["convert", str(traj_nc), str(out_nc)]) == 0

    loaded = read_netcdf(out_nc)
    assert loaded["time"] is not None
    np.testing.assert_allclose(loaded["time"], res["time"])
    assert loaded["fields"]["ps"].shape == res["ps"].shape
    np.testing.assert_allclose(loaded["fields"]["ps"], res["ps"])
    for key in ("vor", "div", "T", "u", "v"):
        assert loaded["fields"][key].shape == res[key].shape
        np.testing.assert_allclose(loaded["fields"][key], res[key])

    # Explicit --time-index extracts a single snapshot to NetCDF4 without a time coordinate
    snap_nc = tmp_io_dir / "traj_snap1.nc"
    assert cli_main(["convert", str(traj_nc), str(snap_nc), "--time-index", "1"]) == 0
    snap = read_netcdf(snap_nc)
    assert snap["time"] is None
    assert snap["fields"]["ps"].shape == res["ps"][1].shape
    np.testing.assert_allclose(snap["fields"]["ps"], res["ps"][1])
    for key in ("vor", "div", "T", "u", "v"):
        assert snap["fields"][key].shape == res[key][1].shape
        np.testing.assert_allclose(snap["fields"][key], res[key][1])


@pytest.mark.grib
def test_cli_convert_trajectory_netcdf_to_grib2_and_time_index(tmp_io_dir: Path) -> None:
    """CLI convert warns and exports final or selected snapshot for GRIB2 while keeping static fields."""
    import netCDF4
    from openlbm import DryLBM, HdiffMomentumMode, VerticalScheme
    from openlbm.cli import main as cli_main
    from openlbm.io import read_grib

    with DryLBM(
        truncation=3,
        nlev=2,
        sigma=np.array([0.8, 0.2], dtype=np.float64),
        vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
        hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
    ) as model:
        forcing_T = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        forcing_T[0] = 1e-5 * np.cos(np.deg2rad(model.lat))[:, None]
        res = model.integrate(forcing_T=forcing_T, dt=1800.0, nsteps=4, output_interval=2)
        traj_nc = tmp_io_dir / "traj_grib_in.nc"
        model.to_netcdf(traj_nc, res)
        lat = model.lat.copy()
        lon = model.lon.copy()
        sigma = model.sigma.copy()

    # Default GRIB2 export warns and writes the final snapshot
    grib_final = tmp_io_dir / "traj_final.grib2"
    with pytest.warns(UserWarning, match="GRIB2 output does not support multi-step trajectories"):
        assert cli_main(["convert", str(traj_nc), str(grib_final)]) == 0
    loaded_final = read_grib(grib_final)
    np.testing.assert_allclose(loaded_final["fields"]["ps"], res["ps"][-1], rtol=1e-4, atol=1e-5)
    for key in ("vor", "div", "T", "u", "v"):
        np.testing.assert_allclose(loaded_final["fields"][key], res[key][-1], rtol=1e-4, atol=1e-5)

    # Explicit --time-index (positive and negative) exports the requested snapshot
    for idx_arg, expected_idx in (("1", 1), ("-2", 1), ("0", 0)):
        grib_idx = tmp_io_dir / f"traj_idx_{idx_arg}.grib2"
        with pytest.warns(
            UserWarning, match="GRIB2 output does not support multi-step trajectories"
        ):
            assert cli_main(["convert", str(traj_nc), str(grib_idx), "--time-index", idx_arg]) == 0
        loaded_idx = read_grib(grib_idx)
        np.testing.assert_allclose(
            loaded_idx["fields"]["ps"], res["ps"][expected_idx], rtol=1e-4, atol=1e-5
        )
        np.testing.assert_allclose(
            loaded_idx["fields"]["T"], res["T"][expected_idx], rtol=1e-4, atol=1e-5
        )

    # Static 2D and 3D fields remain intact when slicing time-bearing fields for GRIB2
    mixed_nc = tmp_io_dir / "traj_mixed_static.nc"
    t_4d = np.stack(
        [
            np.full((len(sigma), len(lat), len(lon)), 250.0 + 5.0 * step, dtype=np.float64)
            for step in range(3)
        ],
        axis=0,
    )
    u_static_3d = np.full((len(sigma), len(lat), len(lon)), 12.5, dtype=np.float64)
    ps_static_2d = np.full((len(lat), len(lon)), 101325.0, dtype=np.float64)
    with netCDF4.Dataset(str(mixed_nc), "w", format="NETCDF4") as ds:
        ds.createDimension("time", 3)
        ds.createDimension("sigma", len(sigma))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        v_time = ds.createVariable("time", "f8", ("time",))
        v_time.units = "seconds"
        v_time[:] = [0.0, 1800.0, 3600.0]
        v_sig = ds.createVariable("sigma", "f8", ("sigma",))
        v_sig[:] = sigma
        v_lat = ds.createVariable("lat", "f8", ("lat",))
        v_lat[:] = lat
        v_lon = ds.createVariable("lon", "f8", ("lon",))
        v_lon[:] = lon
        v_t = ds.createVariable("T", "f8", ("time", "sigma", "lat", "lon"))
        v_t.units = "K"
        v_t[:] = t_4d
        v_u = ds.createVariable("u", "f8", ("sigma", "lat", "lon"))
        v_u.units = "m s-1"
        v_u[:] = u_static_3d
        v_ps = ds.createVariable("ps", "f8", ("lat", "lon"))
        v_ps.units = "Pa"
        v_ps[:] = ps_static_2d

    mixed_grib = tmp_io_dir / "traj_mixed_static.grib2"
    with pytest.warns(UserWarning, match="GRIB2 output does not support multi-step trajectories"):
        assert cli_main(["convert", str(mixed_nc), str(mixed_grib), "--time-index", "1"]) == 0
    loaded_mixed = read_grib(mixed_grib)
    np.testing.assert_allclose(loaded_mixed["fields"]["T"], t_4d[1], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(loaded_mixed["fields"]["u"], u_static_3d, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(loaded_mixed["fields"]["ps"], ps_static_2d, rtol=1e-4, atol=1e-5)


def test_cli_convert_trajectory_time_index_errors_and_singleton_time(tmp_io_dir: Path) -> None:
    """CLI convert rejects invalid --time-index values and omits time when no kept field has time."""
    import netCDF4
    from openlbm import DryLBM, HdiffMomentumMode, VerticalScheme
    from openlbm.cli import main as cli_main
    from openlbm.io import read_netcdf

    with DryLBM(
        truncation=3,
        nlev=2,
        sigma=np.array([0.8, 0.2], dtype=np.float64),
        vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
        hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
    ) as model:
        forcing_T = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        forcing_T[0] = 1e-5 * np.cos(np.deg2rad(model.lat))[:, None]
        res = model.integrate(forcing_T=forcing_T, dt=1800.0, nsteps=4, output_interval=2)
        traj_nc = tmp_io_dir / "traj_err.nc"
        model.to_netcdf(traj_nc, res)
        single_nc = tmp_io_dir / "single_err.nc"
        model.to_netcdf(single_nc)
        lat = model.lat.copy()
        lon = model.lon.copy()
        sigma = model.sigma.copy()

    # Out-of-range --time-index on trajectory file
    for bad_idx in ("3", "-4"):
        assert (
            cli_main(["convert", str(traj_nc), str(tmp_io_dir / "bad.nc"), "--time-index", bad_idx])
            == 1
        )
        with pytest.raises(ValueError, match="out of bounds"):
            cli_main(
                [
                    "--debug",
                    "convert",
                    str(traj_nc),
                    str(tmp_io_dir / "bad.nc"),
                    "--time-index",
                    bad_idx,
                ]
            )

    # --time-index on non-trajectory file (even 0 or -1) is rejected
    for idx_arg in ("0", "-1"):
        assert (
            cli_main(
                [
                    "convert",
                    str(single_nc),
                    str(tmp_io_dir / "bad_single.nc"),
                    "--time-index",
                    idx_arg,
                ]
            )
            == 1
        )
        with pytest.raises(ValueError, match="non-trajectory"):
            cli_main(
                [
                    "--debug",
                    "convert",
                    str(single_nc),
                    str(tmp_io_dir / "bad_single.nc"),
                    "--time-index",
                    idx_arg,
                ]
            )

    # Singleton-time NetCDF (squeezed on read) omits time on NetCDF output
    singleton_nc = tmp_io_dir / "singleton_time.nc"
    with netCDF4.Dataset(str(singleton_nc), "w", format="NETCDF4") as ds:
        ds.createDimension("time", 1)
        ds.createDimension("sigma", len(sigma))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        v_time = ds.createVariable("time", "f8", ("time",))
        v_time.units = "seconds"
        v_time[:] = [0.0]
        ds.createVariable("sigma", "f8", ("sigma",))[:] = sigma
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        v_t = ds.createVariable("T", "f8", ("time", "sigma", "lat", "lon"))
        v_t.units = "K"
        v_t[:] = np.full((1, len(sigma), len(lat), len(lon)), 260.0, dtype=np.float64)
        v_ps = ds.createVariable("ps", "f8", ("time", "lat", "lon"))
        v_ps.units = "Pa"
        v_ps[:] = np.full((1, len(lat), len(lon)), 101325.0, dtype=np.float64)

    singleton_out = tmp_io_dir / "singleton_out.nc"
    assert cli_main(["convert", str(singleton_nc), str(singleton_out)]) == 0
    loaded_singleton = read_netcdf(singleton_out)
    assert loaded_singleton["time"] is None
    assert loaded_singleton["fields"]["T"].shape == (len(sigma), len(lat), len(lon))
    assert loaded_singleton["fields"]["ps"].shape == (len(lat), len(lon))


def test_cli_convert_trajectory_rejects_4d_non_sigma_and_bad_spatial_axes(tmp_io_dir: Path) -> None:
    """CLI convert rejects 4D non-sigma fields and swapped spatial axes on trajectory fields."""
    import netCDF4
    from openlbm.cli import main as cli_main

    lat = np.linspace(-60.0, 60.0, 4, dtype=np.float64)
    lon = np.linspace(0.0, 270.0, 4, dtype=np.float64)
    plev = np.array([850.0, 500.0], dtype=np.float64)
    sigma = np.array([0.8, 0.2], dtype=np.float64)

    # 1. 4D pressure-level model field T(time, plev, lat, lon) must be rejected
    plev_nc = tmp_io_dir / "traj_plev.nc"
    with netCDF4.Dataset(str(plev_nc), "w", format="NETCDF4") as ds:
        ds.createDimension("time", 3)
        ds.createDimension("plev", len(plev))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        v_time = ds.createVariable("time", "f8", ("time",))
        v_time.units = "seconds"
        v_time[:] = [0.0, 1800.0, 3600.0]
        v_plev = ds.createVariable("plev", "f8", ("plev",))
        v_plev.units = "hPa"
        v_plev.standard_name = "air_pressure"
        v_plev[:] = plev
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        v_t = ds.createVariable("T", "f8", ("time", "plev", "lat", "lon"))
        v_t.units = "K"
        v_t[:] = np.full((3, len(plev), len(lat), len(lon)), 250.0, dtype=np.float64)
        v_ps = ds.createVariable("ps", "f8", ("time", "lat", "lon"))
        v_ps.units = "Pa"
        v_ps[:] = np.full((3, len(lat), len(lon)), 101325.0, dtype=np.float64)

    assert cli_main(["convert", str(plev_nc), str(tmp_io_dir / "traj_plev_out.nc")]) == 1
    with pytest.raises(ValueError, match="pressure|sigma"):
        cli_main(["--debug", "convert", str(plev_nc), str(tmp_io_dir / "traj_plev_out.nc")])

    # 2. 4D trajectory field with swapped spatial axes (time, sigma, lon, lat) must be rejected
    swapped_4d_nc = tmp_io_dir / "traj_swapped_4d.nc"
    with netCDF4.Dataset(str(swapped_4d_nc), "w", format="NETCDF4") as ds:
        ds.createDimension("time", 2)
        ds.createDimension("sigma", len(sigma))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        v_time = ds.createVariable("time", "f8", ("time",))
        v_time.units = "seconds"
        v_time[:] = [0.0, 1800.0]
        ds.createVariable("sigma", "f8", ("sigma",))[:] = sigma
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        v_t = ds.createVariable("T", "f8", ("time", "sigma", "lon", "lat"))
        v_t.units = "K"
        v_t[:] = np.full((2, len(sigma), len(lon), len(lat)), 250.0, dtype=np.float64)

    with pytest.raises(ValueError, match="dimension order|coordinate axis mismatch"):
        cli_main(["--debug", "convert", str(swapped_4d_nc), str(tmp_io_dir / "swapped_4d_out.nc")])

    # 3. 3D trajectory surface field with swapped spatial axes (time, lon, lat) must be rejected
    swapped_3d_nc = tmp_io_dir / "traj_swapped_3d.nc"
    with netCDF4.Dataset(str(swapped_3d_nc), "w", format="NETCDF4") as ds:
        ds.createDimension("time", 2)
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        v_time = ds.createVariable("time", "f8", ("time",))
        v_time.units = "seconds"
        v_time[:] = [0.0, 1800.0]
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        v_ps = ds.createVariable("ps", "f8", ("time", "lon", "lat"))
        v_ps.units = "Pa"
        v_ps[:] = np.full((2, len(lon), len(lat)), 101325.0, dtype=np.float64)

    with pytest.raises(ValueError, match="dimension order|coordinate axis mismatch"):
        cli_main(["--debug", "convert", str(swapped_3d_nc), str(tmp_io_dir / "swapped_3d_out.nc")])


def test_cli_convert_preserves_cf_time_origin_and_calendar(tmp_io_dir: Path) -> None:
    """CLI convert normalizes CF time units to seconds while preserving epoch and calendar."""
    import netCDF4
    from openlbm.cli import main as cli_main

    sigma = np.array([0.8, 0.2], dtype=np.float64)
    lat = np.linspace(-60.0, 60.0, 4, dtype=np.float64)
    lon = np.linspace(0.0, 270.0, 4, dtype=np.float64)
    hours = np.array([0.0, 6.0, 59.0 * 24.0], dtype=np.float64)
    t_vals = np.stack(
        [np.full((len(sigma), len(lat), len(lon)), 250.0 + 2.0 * i) for i in range(len(hours))],
        axis=0,
    )

    # 1. CF reference epoch with hours + 360_day calendar
    in_nc = tmp_io_dir / "cf_360day_in.nc"
    with netCDF4.Dataset(str(in_nc), "w", format="NETCDF4") as ds:
        ds.createDimension("time", len(hours))
        ds.createDimension("sigma", len(sigma))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        vt = ds.createVariable("time", "f8", ("time",))
        vt.units = "hours since 2000-01-01 00:00:00"
        vt.calendar = "360_day"
        vt[:] = hours
        ds.createVariable("sigma", "f8", ("sigma",))[:] = sigma
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        v_t = ds.createVariable("T", "f8", ("time", "sigma", "lat", "lon"))
        v_t.units = "K"
        v_t[:] = t_vals

    out_nc = tmp_io_dir / "cf_360day_out.nc"
    assert cli_main(["convert", str(in_nc), str(out_nc)]) == 0

    with netCDF4.Dataset(str(in_nc), "r") as ds_in, netCDF4.Dataset(str(out_nc), "r") as ds_out:
        out_t = ds_out.variables["time"]
        assert out_t.getncattr("units") == "seconds since 2000-01-01 00:00:00"
        assert out_t.getncattr("calendar") == "360_day"
        assert out_t.getncattr("standard_name") == "time"
        assert out_t.getncattr("axis") == "T"
        np.testing.assert_allclose(out_t[:], hours * 3600.0)
        dates_in = netCDF4.num2date(
            ds_in.variables["time"][:],
            ds_in.variables["time"].units,
            calendar=ds_in.variables["time"].calendar,
        )
        dates_out = netCDF4.num2date(out_t[:], out_t.units, calendar=out_t.calendar)
        assert list(dates_out) == list(dates_in)
        assert ds_out.variables["T"].dimensions == ("time", "sigma", "lat", "lon")
        np.testing.assert_allclose(ds_out.variables["T"][:], t_vals)

    # 2. Omitted CF calendar defaults to "standard" per CF-1.8 §4.4.1, negative offsets allowed
    neg_hours = np.array([-6.0, 0.0, 6.0], dtype=np.float64)
    in_std = tmp_io_dir / "cf_default_cal_in.nc"
    with netCDF4.Dataset(str(in_std), "w", format="NETCDF4") as ds:
        ds.createDimension("valid_time", len(neg_hours))
        ds.createDimension("sigma", len(sigma))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        vt = ds.createVariable("valid_time", "f8", ("valid_time",))
        vt.units = "hours since 2000-01-01 00:00:00"
        vt[:] = neg_hours
        ds.createVariable("sigma", "f8", ("sigma",))[:] = sigma
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        v_t = ds.createVariable("T", "f8", ("valid_time", "sigma", "lat", "lon"))
        v_t.units = "K"
        v_t[:] = t_vals

    out_std = tmp_io_dir / "cf_default_cal_out.nc"
    assert cli_main(["convert", str(in_std), str(out_std)]) == 0
    with netCDF4.Dataset(str(out_std), "r") as ds_out:
        out_t = ds_out.variables["time"]
        assert out_t.getncattr("units") == "seconds since 2000-01-01 00:00:00"
        assert out_t.getncattr("calendar") == "standard"
        np.testing.assert_allclose(out_t[:], neg_hours * 3600.0)

    # 3. Duration units without epoch (hours) normalize to seconds without calendar/epoch
    in_dur = tmp_io_dir / "cf_dur_hours_in.nc"
    with netCDF4.Dataset(str(in_dur), "w", format="NETCDF4") as ds:
        ds.createDimension("time", len(hours))
        ds.createDimension("sigma", len(sigma))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        vt = ds.createVariable("time", "f8", ("time",))
        vt.units = "hours"
        vt[:] = hours
        ds.createVariable("sigma", "f8", ("sigma",))[:] = sigma
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        v_t = ds.createVariable("T", "f8", ("time", "sigma", "lat", "lon"))
        v_t.units = "K"
        v_t[:] = t_vals

    out_dur = tmp_io_dir / "cf_dur_hours_out.nc"
    assert cli_main(["convert", str(in_dur), str(out_dur)]) == 0
    with netCDF4.Dataset(str(out_dur), "r") as ds_out:
        out_t = ds_out.variables["time"]
        assert out_t.getncattr("units") == "seconds"
        assert "calendar" not in out_t.ncattrs()
        assert "standard_name" not in out_t.ncattrs()
        np.testing.assert_allclose(out_t[:], hours * 3600.0)

    # 4. Unsupported CF time units fail closed instead of silently rewriting as seconds
    in_bad = tmp_io_dir / "cf_months_in.nc"
    with netCDF4.Dataset(str(in_bad), "w", format="NETCDF4") as ds:
        ds.createDimension("time", len(hours))
        ds.createDimension("sigma", len(sigma))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        vt = ds.createVariable("time", "f8", ("time",))
        vt.units = "months since 2000-01-01 00:00:00"
        vt[:] = [0.0, 1.0, 2.0]
        ds.createVariable("sigma", "f8", ("sigma",))[:] = sigma
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        v_t = ds.createVariable("T", "f8", ("time", "sigma", "lat", "lon"))
        v_t.units = "K"
        v_t[:] = t_vals

    with pytest.raises(ValueError, match="Unsupported CF time units"):
        cli_main(["--debug", "convert", str(in_bad), str(tmp_io_dir / "cf_months_out.nc")])


@pytest.mark.parametrize(("ntime", "nlev"), [(2, 2), (3, 2), (2, 3)])
def test_cli_convert_mixed_static_3d_and_trajectory_netcdf(
    tmp_io_dir: Path, ntime: int, nlev: int
) -> None:
    """CLI convert distinguishes static u(sigma,lat,lon) from time-varying fields regardless of lengths."""
    import netCDF4
    from openlbm.cli import main as cli_main

    sigma = np.linspace(0.9, 0.2, nlev, dtype=np.float64)
    lat = np.linspace(-60.0, 60.0, 4, dtype=np.float64)
    lon = np.linspace(0.0, 270.0, 4, dtype=np.float64)
    hours = np.arange(ntime, dtype=np.float64) * 6.0

    t_4d = np.stack(
        [
            np.full((nlev, len(lat), len(lon)), 250.0 + 3.0 * step, dtype=np.float64)
            for step in range(ntime)
        ],
        axis=0,
    )
    u_static_3d = np.stack(
        [np.full((len(lat), len(lon)), 10.0 + lev, dtype=np.float64) for lev in range(nlev)],
        axis=0,
    )
    ps_time_3d = np.stack(
        [
            np.full((len(lat), len(lon)), 101000.0 + 50.0 * step, dtype=np.float64)
            for step in range(ntime)
        ],
        axis=0,
    )
    orog_static_2d = np.full((len(lat), len(lon)), 500.0, dtype=np.float64)

    in_nc = tmp_io_dir / f"mixed_t{ntime}_k{nlev}_in.nc"
    with netCDF4.Dataset(str(in_nc), "w", format="NETCDF4") as ds:
        ds.createDimension("time", ntime)
        ds.createDimension("sigma", nlev)
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        vt = ds.createVariable("time", "f8", ("time",))
        vt.units = "hours since 2000-01-01 00:00:00"
        vt.calendar = "360_day"
        vt[:] = hours
        ds.createVariable("sigma", "f8", ("sigma",))[:] = sigma
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        v_t = ds.createVariable("T", "f8", ("time", "sigma", "lat", "lon"))
        v_t.units = "K"
        v_t[:] = t_4d
        v_u = ds.createVariable("u", "f8", ("sigma", "lat", "lon"))
        v_u.units = "m s-1"
        v_u[:] = u_static_3d
        v_ps = ds.createVariable("ps", "f8", ("time", "lat", "lon"))
        v_ps.units = "Pa"
        v_ps[:] = ps_time_3d
        v_z = ds.createVariable("orog", "f8", ("lat", "lon"))
        v_z.units = "m"
        v_z[:] = orog_static_2d

    out_nc = tmp_io_dir / f"mixed_t{ntime}_k{nlev}_out.nc"
    assert cli_main(["convert", str(in_nc), str(out_nc)]) == 0

    with netCDF4.Dataset(str(out_nc), "r") as ds_out:
        assert ds_out.variables["time"].getncattr("units") == "seconds since 2000-01-01 00:00:00"
        assert ds_out.variables["time"].getncattr("calendar") == "360_day"
        np.testing.assert_allclose(ds_out.variables["time"][:], hours * 3600.0)
        assert ds_out.variables["T"].dimensions == ("time", "sigma", "lat", "lon")
        assert ds_out.variables["u"].dimensions == ("sigma", "lat", "lon")
        assert ds_out.variables["ps"].dimensions == ("time", "lat", "lon")
        assert ds_out.variables["orog"].dimensions == ("lat", "lon")
        np.testing.assert_allclose(ds_out.variables["T"][:], t_4d)
        np.testing.assert_allclose(ds_out.variables["u"][:], u_static_3d)
        np.testing.assert_allclose(ds_out.variables["ps"][:], ps_time_3d)
        np.testing.assert_allclose(ds_out.variables["orog"][:], orog_static_2d)

    # Extracting a single snapshot slices only time-bearing fields and keeps static 3D/2D intact
    snap_nc = tmp_io_dir / f"mixed_t{ntime}_k{nlev}_snap.nc"
    assert cli_main(["convert", str(in_nc), str(snap_nc), "--time-index", "1"]) == 0
    with netCDF4.Dataset(str(snap_nc), "r") as ds_snap:
        assert "time" not in ds_snap.variables
        assert ds_snap.variables["T"].dimensions == ("sigma", "lat", "lon")
        assert ds_snap.variables["u"].dimensions == ("sigma", "lat", "lon")
        assert ds_snap.variables["ps"].dimensions == ("lat", "lon")
        assert ds_snap.variables["orog"].dimensions == ("lat", "lon")
        np.testing.assert_allclose(ds_snap.variables["T"][:], t_4d[1])
        np.testing.assert_allclose(ds_snap.variables["u"][:], u_static_3d)
        np.testing.assert_allclose(ds_snap.variables["ps"][:], ps_time_3d[1])
        np.testing.assert_allclose(ds_snap.variables["orog"][:], orog_static_2d)


def test_normalize_cf_time_for_write_integrates_cf_origin_and_calendar_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_normalize_cf_time_for_write shares _CF_SINCE_RE, _cf_num2date, and calendar helpers."""
    import openlbm.io as io_mod

    # Arbitrary whitespace around 'since' and gregorian -> standard calendar normalization
    t_sec, origin, cal = io_mod._normalize_cf_time_for_write(
        np.array([0.0, 6.0], dtype=np.float64),
        {"units": "hours\tsince  2000-01-01 00:00:00", "calendar": "gregorian"},
    )
    assert t_sec is not None
    np.testing.assert_allclose(t_sec, [0.0, 21600.0])
    assert origin == "2000-01-01 00:00:00"
    assert cal == "standard"

    # Missing origin after 'since' fails closed
    with pytest.raises(ValueError, match="Invalid CF time units"):
        io_mod._normalize_cf_time_for_write(
            np.array([0.0], dtype=np.float64),
            {"units": "hours since   "},
        )

    # Stdlib fallback (no cftime, no netCDF4) still validates origins and fails closed on non-Gregorian calendars
    monkeypatch.setattr(io_mod, "cftime", None)
    monkeypatch.setattr(io_mod, "netCDF4", None)

    t_std, origin_std, cal_std = io_mod._normalize_cf_time_for_write(
        np.array([-1.0, 1.0], dtype=np.float64),
        {"units": "days since 2000-01-01T00:00:00Z", "calendar": "proleptic_gregorian"},
    )
    assert t_std is not None
    np.testing.assert_allclose(t_std, [-86400.0, 86400.0])
    assert origin_std == "2000-01-01T00:00:00Z"
    assert cal_std == "proleptic_gregorian"

    for bad_origin in ("not-a-date", "2000-02-30 00:00:00"):
        with pytest.raises(ValueError, match=r"Invalid CF-1\.8 time_origin/calendar"):
            io_mod._normalize_cf_time_for_write(
                np.array([0.0], dtype=np.float64),
                {"units": f"hours since {bad_origin}", "calendar": "proleptic_gregorian"},
            )

    with pytest.raises(ValueError, match=r"Invalid CF-1\.8 time_origin/calendar"):
        io_mod._normalize_cf_time_for_write(
            np.array([0.0], dtype=np.float64),
            {"units": "hours since 2000-01-01 00:00:00", "calendar": "360_day"},
        )


@pytest.mark.parametrize("explicit_coordinates_attr", [True, False])
def test_cli_convert_selects_field_referenced_valid_time_over_unrelated_time(
    tmp_io_dir: Path,
    explicit_coordinates_attr: bool,
) -> None:
    """CLI convert uses the field's valid_time coordinate, never an unrelated same-length time coord."""
    import warnings

    import netCDF4
    from openlbm.cli import main as cli_main

    lat = np.array([-30.0, 30.0], dtype=np.float64)
    lon = np.array([0.0, 90.0, 180.0, 270.0], dtype=np.float64)
    valid_hours = np.array([0.0, 24.0, 48.0], dtype=np.float64)
    unrelated_hours = np.array([0.0, 12.0, 24.0], dtype=np.float64)
    ps_data = 101325.0 + np.arange(3 * len(lat) * len(lon), dtype=np.float64).reshape(
        3, len(lat), len(lon)
    )

    tag = "with_coords" if explicit_coordinates_attr else "dim_only"
    in_nc = tmp_io_dir / f"unrelated_time_{tag}.nc"
    with netCDF4.Dataset(str(in_nc), "w", format="NETCDF4") as ds:
        ds.createDimension("time", len(unrelated_hours))
        ds.createDimension("valid_time", len(valid_hours))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))

        v_t = ds.createVariable("time", "f8", ("time",))
        v_t.units = "hours since 1900-01-01 00:00:00"
        v_t.standard_name = "time"
        v_t.axis = "T"
        v_t[:] = unrelated_hours

        v_vt = ds.createVariable("valid_time", "f8", ("valid_time",))
        v_vt.units = "hours since 2000-01-01 00:00:00"
        v_vt.standard_name = "time"
        v_vt.axis = "T"
        v_vt[:] = valid_hours

        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon

        v_ps = ds.createVariable("ps", "f8", ("valid_time", "lat", "lon"))
        v_ps.units = "Pa"
        if explicit_coordinates_attr:
            v_ps.coordinates = "valid_time"
        v_ps[:] = ps_data

    # NetCDF4 conversion must use valid_time (2000 epoch, 24h spacing), not unrelated time
    out_nc = tmp_io_dir / f"unrelated_time_{tag}_out.nc"
    assert cli_main(["convert", str(in_nc), str(out_nc)]) == 0
    with netCDF4.Dataset(str(in_nc), "r") as ds_in, netCDF4.Dataset(str(out_nc), "r") as ds_out:
        out_t = ds_out.variables["time"]
        assert out_t.getncattr("units") == "seconds since 2000-01-01 00:00:00"
        assert out_t.getncattr("calendar") == "standard"
        np.testing.assert_allclose(out_t[:], valid_hours * 3600.0)
        in_dates = netCDF4.num2date(
            ds_in.variables["valid_time"][:],
            ds_in.variables["valid_time"].getncattr("units"),
            calendar="standard",
        )
        out_dates = netCDF4.num2date(
            out_t[:], out_t.getncattr("units"), calendar=out_t.getncattr("calendar")
        )
        assert list(out_dates) == list(in_dates)
        assert ds_out.variables["ps"].dimensions == ("time", "lat", "lon")
        np.testing.assert_allclose(ds_out.variables["ps"][:], ps_data)

    # GRIB2 warning must also reflect valid_time (48h = 172800s), not unrelated time (24h = 86400s)
    out_grib = tmp_io_dir / f"unrelated_time_{tag}_out.grib2"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert cli_main(["convert", str(in_nc), str(out_grib)]) == 0
    traj_warnings = [str(w.message) for w in caught if "multi-step trajectories" in str(w.message)]
    assert len(traj_warnings) == 1
    assert "t=172800s" in traj_warnings[0]

    # Missing valid_time variable alongside unrelated time must fail closed, never fall back to time
    missing_vt_nc = tmp_io_dir / f"missing_vt_{tag}.nc"
    with netCDF4.Dataset(str(missing_vt_nc), "w", format="NETCDF4") as ds:
        ds.createDimension("time", len(unrelated_hours))
        ds.createDimension("valid_time", len(valid_hours))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        v_t = ds.createVariable("time", "f8", ("time",))
        v_t.units = "hours since 1900-01-01 00:00:00"
        v_t[:] = unrelated_hours
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        v_ps = ds.createVariable("ps", "f8", ("valid_time", "lat", "lon"))
        v_ps.units = "Pa"
        v_ps[:] = ps_data

    assert (
        cli_main(["convert", str(missing_vt_nc), str(tmp_io_dir / f"missing_vt_{tag}_out.nc")]) != 0
    )


def test_cli_convert_supports_auxiliary_valid_time_on_step_index(tmp_io_dir: Path) -> None:
    """CLI convert accepts valid CF auxiliary valid_time(step_index) coordinates."""
    import netCDF4
    from openlbm.cli import main as cli_main

    sigma = np.array([0.75, 0.25], dtype=np.float64)
    lat = np.array([-30.0, 30.0], dtype=np.float64)
    lon = np.array([0.0, 90.0, 180.0, 270.0], dtype=np.float64)
    valid_hours = np.array([0.0, 24.0, 48.0], dtype=np.float64)
    unrelated_hours = np.array([0.0, 12.0, 24.0], dtype=np.float64)
    ps_data = 101325.0 + np.arange(3 * len(lat) * len(lon), dtype=np.float64).reshape(
        3, len(lat), len(lon)
    )
    t_4d = 250.0 + np.arange(3 * len(sigma) * len(lat) * len(lon), dtype=np.float64).reshape(
        3, len(sigma), len(lat), len(lon)
    )
    u_static_3d = 10.0 + np.arange(len(sigma) * len(lat) * len(lon), dtype=np.float64).reshape(
        len(sigma), len(lat), len(lon)
    )

    # 1. Auxiliary valid_time(step_index) without step_index variable, plus unrelated time(time)
    in_aux = tmp_io_dir / "aux_valid_time_step_index.nc"
    with netCDF4.Dataset(str(in_aux), "w", format="NETCDF4") as ds:
        ds.createDimension("step_index", len(valid_hours))
        ds.createDimension("time", len(unrelated_hours))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))

        v_t = ds.createVariable("time", "f8", ("time",))
        v_t.units = "hours since 1900-01-01 00:00:00"
        v_t[:] = unrelated_hours

        v_vt = ds.createVariable("valid_time", "f8", ("step_index",))
        v_vt.units = "hours since 2000-01-01 00:00:00"
        v_vt.standard_name = "time"
        v_vt[:] = valid_hours

        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon

        v_ps = ds.createVariable("ps", "f8", ("step_index", "lat", "lon"))
        v_ps.units = "Pa"
        v_ps.coordinates = "valid_time"
        v_ps[:] = ps_data

    out_aux = tmp_io_dir / "aux_valid_time_step_index_out.nc"
    assert cli_main(["convert", str(in_aux), str(out_aux)]) == 0
    with netCDF4.Dataset(str(out_aux), "r") as ds_out:
        out_t = ds_out.variables["time"]
        assert out_t.getncattr("units") == "seconds since 2000-01-01 00:00:00"
        assert out_t.getncattr("calendar") == "standard"
        np.testing.assert_allclose(out_t[:], valid_hours * 3600.0)
        assert ds_out.variables["ps"].dimensions == ("time", "lat", "lon")
        np.testing.assert_allclose(ds_out.variables["ps"][:], ps_data)

    # 2. Auxiliary valid_time(step_index) with integer step_index(step_index) + mixed static 3D u
    in_mixed_aux = tmp_io_dir / "aux_valid_time_mixed_static.nc"
    with netCDF4.Dataset(str(in_mixed_aux), "w", format="NETCDF4") as ds:
        ds.createDimension("step_index", len(valid_hours))
        ds.createDimension("sigma", len(sigma))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))

        ds.createVariable("step_index", "i4", ("step_index",))[:] = [0, 1, 2]
        v_vt = ds.createVariable("valid_time", "f8", ("step_index",))
        v_vt.units = "hours since 2000-01-01 00:00:00"
        v_vt.calendar = "360_day"
        v_vt[:] = valid_hours

        ds.createVariable("sigma", "f8", ("sigma",))[:] = sigma
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon

        v_T = ds.createVariable("T", "f8", ("step_index", "sigma", "lat", "lon"))
        v_T.units = "K"
        v_T.coordinates = "valid_time"
        v_T[:] = t_4d

        v_u = ds.createVariable("u", "f8", ("sigma", "lat", "lon"))
        v_u.units = "m s-1"
        v_u[:] = u_static_3d

        v_ps = ds.createVariable("ps", "f8", ("step_index", "lat", "lon"))
        v_ps.units = "Pa"
        v_ps.coordinates = "valid_time"
        v_ps[:] = ps_data

    out_mixed_aux = tmp_io_dir / "aux_valid_time_mixed_static_out.nc"
    assert cli_main(["convert", str(in_mixed_aux), str(out_mixed_aux)]) == 0
    with netCDF4.Dataset(str(out_mixed_aux), "r") as ds_out:
        out_t = ds_out.variables["time"]
        assert out_t.getncattr("units") == "seconds since 2000-01-01 00:00:00"
        assert out_t.getncattr("calendar") == "360_day"
        np.testing.assert_allclose(out_t[:], valid_hours * 3600.0)
        assert ds_out.variables["T"].dimensions == ("time", "sigma", "lat", "lon")
        assert ds_out.variables["u"].dimensions == ("sigma", "lat", "lon")
        assert ds_out.variables["ps"].dimensions == ("time", "lat", "lon")
        np.testing.assert_allclose(ds_out.variables["T"][:], t_4d)
        np.testing.assert_allclose(ds_out.variables["u"][:], u_static_3d)
        np.testing.assert_allclose(ds_out.variables["ps"][:], ps_data)

    # 3. Custom-named auxiliary time coordinate identified solely by CF reference-time units
    in_custom_aux = tmp_io_dir / "aux_custom_time_step_index.nc"
    with netCDF4.Dataset(str(in_custom_aux), "w", format="NETCDF4") as ds:
        ds.createDimension("step_index", len(valid_hours))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))

        v_ft = ds.createVariable("forecast_valid_time", "f8", ("step_index",))
        v_ft.units = "hours since 2000-01-01 00:00:00"
        v_ft[:] = valid_hours

        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon

        v_ps = ds.createVariable("ps", "f8", ("step_index", "lat", "lon"))
        v_ps.units = "Pa"
        v_ps.coordinates = "forecast_valid_time"
        v_ps[:] = ps_data

    out_custom_aux = tmp_io_dir / "aux_custom_time_step_index_out.nc"
    assert cli_main(["convert", str(in_custom_aux), str(out_custom_aux)]) == 0
    with netCDF4.Dataset(str(out_custom_aux), "r") as ds_out:
        assert ds_out.variables["time"].getncattr("units") == "seconds since 2000-01-01 00:00:00"
        np.testing.assert_allclose(ds_out.variables["time"][:], valid_hours * 3600.0)
        assert ds_out.variables["ps"].dimensions == ("time", "lat", "lon")
        np.testing.assert_allclose(ds_out.variables["ps"][:], ps_data)


def test_cli_convert_time_coord_consistency_and_ambiguity_rejection(tmp_io_dir: Path) -> None:
    """CLI convert accepts provably equivalent multi-field time coords and rejects inconsistency/ambiguity."""
    import netCDF4
    from openlbm.cli import main as cli_main

    sigma = np.array([0.75, 0.25], dtype=np.float64)
    lat = np.array([-30.0, 30.0], dtype=np.float64)
    lon = np.array([0.0, 90.0, 180.0, 270.0], dtype=np.float64)
    valid_hours = np.array([0.0, 24.0, 48.0], dtype=np.float64)
    ps_data = np.full((3, len(lat), len(lon)), 101325.0, dtype=np.float64)
    t_4d = np.full((3, len(sigma), len(lat), len(lon)), 250.0, dtype=np.float64)

    # 1. Two fields on differently named but provably equivalent time coordinates -> accepted
    in_equiv = tmp_io_dir / "equiv_multi_field_time.nc"
    with netCDF4.Dataset(str(in_equiv), "w", format="NETCDF4") as ds:
        ds.createDimension("time", 3)
        ds.createDimension("valid_time", 3)
        ds.createDimension("sigma", len(sigma))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))

        v_t = ds.createVariable("time", "f8", ("time",))
        v_t.units = "seconds since 2000-01-01 00:00:00"
        v_t[:] = valid_hours * 3600.0

        v_vt = ds.createVariable("valid_time", "f8", ("valid_time",))
        v_vt.units = "hours since 2000-01-01 00:00:00"
        v_vt[:] = valid_hours

        ds.createVariable("sigma", "f8", ("sigma",))[:] = sigma
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon

        v_T = ds.createVariable("T", "f8", ("time", "sigma", "lat", "lon"))
        v_T.units = "K"
        v_T[:] = t_4d
        v_ps = ds.createVariable("ps", "f8", ("valid_time", "lat", "lon"))
        v_ps.units = "Pa"
        v_ps[:] = ps_data

    out_equiv = tmp_io_dir / "equiv_multi_field_time_out.nc"
    assert cli_main(["convert", str(in_equiv), str(out_equiv)]) == 0
    with netCDF4.Dataset(str(out_equiv), "r") as ds_out:
        assert ds_out.variables["time"].getncattr("units") == "seconds since 2000-01-01 00:00:00"
        np.testing.assert_allclose(ds_out.variables["time"][:], valid_hours * 3600.0)

    # 2. Two fields on incompatible time coordinates -> rejected explicitly
    in_incompat = tmp_io_dir / "incompat_multi_field_time.nc"
    with netCDF4.Dataset(str(in_incompat), "w", format="NETCDF4") as ds:
        ds.createDimension("time", 3)
        ds.createDimension("valid_time", 3)
        ds.createDimension("sigma", len(sigma))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))

        v_t = ds.createVariable("time", "f8", ("time",))
        v_t.units = "hours since 1900-01-01 00:00:00"
        v_t[:] = [0.0, 12.0, 24.0]

        v_vt = ds.createVariable("valid_time", "f8", ("valid_time",))
        v_vt.units = "hours since 2000-01-01 00:00:00"
        v_vt[:] = valid_hours

        ds.createVariable("sigma", "f8", ("sigma",))[:] = sigma
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon

        v_T = ds.createVariable("T", "f8", ("time", "sigma", "lat", "lon"))
        v_T.units = "K"
        v_T[:] = t_4d
        v_ps = ds.createVariable("ps", "f8", ("valid_time", "lat", "lon"))
        v_ps.units = "Pa"
        v_ps[:] = ps_data

    assert cli_main(["convert", str(in_incompat), str(tmp_io_dir / "incompat_out.nc")]) != 0

    # 3. Single field referencing two incompatible 1D auxiliary time coordinates -> rejected explicitly
    in_ambig = tmp_io_dir / "ambig_single_field_time.nc"
    with netCDF4.Dataset(str(in_ambig), "w", format="NETCDF4") as ds:
        ds.createDimension("step_index", 3)
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))

        v_vt = ds.createVariable("valid_time", "f8", ("step_index",))
        v_vt.units = "hours since 2000-01-01 00:00:00"
        v_vt[:] = valid_hours

        v_alt = ds.createVariable("alt_time", "f8", ("step_index",))
        v_alt.units = "hours since 1900-01-01 00:00:00"
        v_alt[:] = [0.0, 12.0, 24.0]

        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon

        v_ps = ds.createVariable("ps", "f8", ("step_index", "lat", "lon"))
        v_ps.units = "Pa"
        v_ps.coordinates = "valid_time alt_time"
        v_ps[:] = ps_data

    assert cli_main(["convert", str(in_ambig), str(tmp_io_dir / "ambig_out.nc")]) != 0


def test_read_netcdf_time_slices_validation_budgeting_and_contiguity(tmp_io_dir: Path) -> None:
    """read_netcdf supports time_slices with validation, post-slice budgeting, and contiguous arrays."""
    netCDF4 = pytest.importorskip("netCDF4")

    ntime, nlev, nlat, nlon = 5, 3, 4, 8
    sigma = np.linspace(0.9, 0.2, nlev, dtype=np.float64)
    lat = np.linspace(-60.0, 60.0, nlat, dtype=np.float64)
    lon = np.linspace(0.0, 360.0 * (1.0 - 1.0 / nlon), nlon, dtype=np.float64)
    times = np.arange(ntime, dtype=np.float64) * 3600.0
    t_4d = np.arange(ntime * nlev * nlat * nlon, dtype=np.float64).reshape(ntime, nlev, nlat, nlon)
    ps_3d = 101000.0 + np.arange(ntime * nlat * nlon, dtype=np.float64).reshape(ntime, nlat, nlon)
    u_static = np.full((nlev, nlat, nlon), 12.0, dtype=np.float64)

    nc_path = tmp_io_dir / "traj_time_slices.nc"
    with netCDF4.Dataset(str(nc_path), "w", format="NETCDF4") as ds:
        ds.createDimension("time", ntime)
        ds.createDimension("sigma", nlev)
        ds.createDimension("lat", nlat)
        ds.createDimension("lon", nlon)
        vt = ds.createVariable("time", "f8", ("time",))
        vt.units = "seconds since 2000-01-01 00:00:00"
        vt[:] = times
        ds.createVariable("sigma", "f8", ("sigma",))[:] = sigma
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        ds.createVariable("T", "f8", ("time", "sigma", "lat", "lon"))[:] = t_4d
        ds.createVariable("ps", "f8", ("time", "lat", "lon"))[:] = ps_3d
        ds.createVariable("u", "f8", ("sigma", "lat", "lon"))[:] = u_static

    # Backward compatibility when time_slices is omitted
    full = read_netcdf(nc_path)
    assert full["fields"]["T"].shape == (ntime, nlev, nlat, nlon)
    assert full["fields"]["ps"].shape == (ntime, nlat, nlon)
    assert full["fields"]["u"].shape == (nlev, nlat, nlon)

    # Positive and negative indices with variables allow-list
    sliced = read_netcdf(
        nc_path,
        variables=("T", "ps", "u"),
        time_slices={"T": 2, "ps": -1},
    )
    assert set(sliced["fields"]) == {"T", "ps", "u"}
    assert sliced["fields"]["T"].flags["C_CONTIGUOUS"]
    assert sliced["fields"]["ps"].flags["C_CONTIGUOUS"]
    assert sliced["var_dims"]["T"] == ("sigma", "lat", "lon")
    assert sliced["var_dims"]["ps"] == ("lat", "lon")
    np.testing.assert_array_equal(sliced["fields"]["T"], t_4d[2])
    np.testing.assert_array_equal(sliced["fields"]["ps"], ps_3d[-1])
    np.testing.assert_array_equal(sliced["fields"]["u"], u_static)

    # Post-slice byte budgeting: budget fits a single slice of T+ps but not the full 5-step file
    slice_bytes = (nlev + nlat + nlon + ntime + t_4d[0].size + ps_3d[0].size) * 8
    full_bytes = (nlev + nlat + nlon + ntime + t_4d.size + ps_3d.size) * 8
    assert slice_bytes < full_bytes
    budgeted = read_netcdf(
        nc_path,
        variables=("T", "ps"),
        time_slices={"T": 0, "ps": 0},
        max_bytes=slice_bytes,
    )
    np.testing.assert_array_equal(budgeted["fields"]["T"], t_4d[0])
    np.testing.assert_array_equal(budgeted["fields"]["ps"], ps_3d[0])
    with pytest.raises(ValueError, match="max_bytes"):
        read_netcdf(nc_path, variables=("T", "ps"), max_bytes=slice_bytes)

    # Validation errors on malformed time_slices
    with pytest.raises(TypeError, match="time_slices must be a mapping"):
        read_netcdf(nc_path, time_slices=[("T", 0)])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be an integer"):
        read_netcdf(nc_path, variables=("T",), time_slices={"T": True})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="not selected"):
        read_netcdf(nc_path, variables=("T",), time_slices={"ps": 0})
    with pytest.raises(ValueError, match="missing leading time dimension"):
        read_netcdf(nc_path, variables=("u",), time_slices={"u": 0})
    with pytest.raises(ValueError, match="out of bounds"):
        read_netcdf(nc_path, variables=("T",), time_slices={"T": ntime})
    with pytest.raises(ValueError, match="out of bounds"):
        read_netcdf(nc_path, variables=("T",), time_slices={"T": -ntime - 1})


def test_cli_prepare_conversion_filters_non_sigma_before_unit_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_prepare_conversion drops non-sigma fields before convert_fields_to_si runs."""
    import openlbm.cli as cli_mod
    import openlbm.io as io_mod

    sigma = np.array([0.8, 0.2], dtype=np.float64)
    seen_in_si: list[list[str]] = []
    orig_convert = io_mod.convert_fields_to_si

    def _spy_convert(fields, var_attrs):
        seen_in_si.append(sorted(fields))
        return orig_convert(fields, var_attrs)

    monkeypatch.setattr(io_mod, "convert_fields_to_si", _spy_convert)

    data = {
        "fields": {
            "T": np.full((2, 2, 4), 20.0, dtype=np.float64),
            "t_plev": np.full((3, 2, 4), 10.0, dtype=np.float64),
        },
        "var_attrs": {
            "T": {"units": "degC", "standard_name": "air_temperature"},
            "t_plev": {"units": "degC", "standard_name": "soil_temperature"},
        },
        "var_dims": {
            "T": ("sigma", "lat", "lon"),
            "t_plev": ("plev", "lat", "lon"),
        },
        "var_vertical_coord_types": {"t_plev": "isobaric"},
        "sigma": sigma,
        "lat": np.array([-30.0, 30.0], dtype=np.float64),
        "lon": np.array([0.0, 90.0, 180.0, 270.0], dtype=np.float64),
        "attrs": {},
    }

    with pytest.warns(UserWarning, match=r"\['t_plev'\]"):
        out = cli_mod._prepare_conversion(data, to_grib=False)

    assert seen_in_si == [["T"]]
    assert list(out["fields"]) == ["T"]
    np.testing.assert_allclose(out["fields"]["T"], 293.15)


def test_write_netcdf_default_time1_chunking_and_lossless_roundtrip(tmp_io_dir: Path) -> None:
    """Default trajectory writes use time-1 chunks, zlib=4, shuffle=True, and lossless float64."""
    netCDF4 = pytest.importorskip("netCDF4")
    from openlbm import DryLBM

    with DryLBM(truncation=7, nlev=5) as model:
        rng = np.random.default_rng(2026)
        ntime = 6
        shape_4d = (ntime, model.nlev, model.nlat, model.nlon)
        shape_3d = (ntime, model.nlat, model.nlon)
        fields = {
            "vor": rng.normal(0.0, 1e-5, size=shape_4d),
            "div": rng.normal(0.0, 1e-6, size=shape_4d),
            "T": rng.normal(0.0, 2.0, size=shape_4d),
            "ps": rng.normal(0.0, 100.0, size=shape_3d),
        }
        time_coord = np.arange(ntime, dtype=np.float64) * 3600.0
        dp = model.get_damping_profiles()
        out_nc = tmp_io_dir / "traj_default.nc"

        write_netcdf(
            out_nc,
            fields,
            sigma=model.sigma,
            sigma_half=model.sigma_half,
            lat=model.lat,
            lon=model.lon,
            time=time_coord,
            damping_profiles=dp,
        )

        with netCDF4.Dataset(str(out_nc), "r") as ds:
            for name in ("vor", "div", "T"):
                v = ds.variables[name]
                assert v.chunking() == [1, model.nlev, model.nlat, model.nlon]
                filt = v.filters()
                assert filt["zlib"] is True
                assert filt["complevel"] == 4
                assert filt["shuffle"] is True

            v_ps = ds.variables["ps"]
            assert v_ps.chunking() == [1, model.nlat, model.nlon]
            ps_filt = v_ps.filters()
            assert ps_filt["zlib"] is True
            assert ps_filt["complevel"] == 4
            assert ps_filt["shuffle"] is True

            for pname in dp:
                pv = ds.variables[pname]
                pfilt = pv.filters()
                assert pfilt["zlib"] is True
                assert pfilt["complevel"] == 4
                assert pfilt["shuffle"] is True

            for cname in ("time", "sigma", "sigma_half", "lat", "lon"):
                cv = ds.variables[cname]
                assert cv.chunking() == "contiguous"
                assert cv.filters()["zlib"] is False

        # Bit-exact lossless float64 round-trip via read_netcdf
        loaded = read_netcdf(out_nc)
        for name, expected in fields.items():
            assert loaded["fields"][name].dtype == np.float64
            assert np.array_equal(loaded["fields"][name], expected)

        # Bit-exact single-step round-trip via DryLBM.read_state
        state = model.read_state(out_nc, time_index=4)
        for name in ("vor", "div", "T", "ps"):
            assert state[name].dtype == np.float64
            assert np.array_equal(state[name], fields[name][4])


def test_write_netcdf_uncompressed_and_custom_compression_and_chunking(tmp_io_dir: Path) -> None:
    """Verify zlib=False contiguous output, custom complevel/shuffle, and explicit chunksizes."""
    netCDF4 = pytest.importorskip("netCDF4")

    rng = np.random.default_rng(777)
    ntime, nlev, nlat, nlon = 6, 4, 8, 16
    sigma = np.linspace(0.1, 0.9, nlev)
    lat = np.linspace(-78.75, 78.75, nlat)
    lon = np.linspace(0.0, 360.0 * (1.0 - 1.0 / nlon), nlon)
    time_coord = np.arange(ntime, dtype=np.float64) * 1800.0
    dp = {"rayleigh_vor": np.full(nlev, 1e-6, dtype=np.float64)}
    fields = {
        "T": rng.normal(250.0, 5.0, size=(ntime, nlev, nlat, nlon)),
        "ps": rng.normal(1e5, 500.0, size=(ntime, nlat, nlon)),
    }

    # 1. zlib=False with chunksizes=None -> contiguous uncompressed variables & damping profiles
    p_uncomp = tmp_io_dir / "uncomp.nc"
    write_netcdf(
        p_uncomp,
        fields,
        sigma=sigma,
        lat=lat,
        lon=lon,
        time=time_coord,
        damping_profiles=dp,
        zlib=False,
    )
    with netCDF4.Dataset(str(p_uncomp), "r") as ds:
        for name in ("T", "ps", "rayleigh_vor"):
            v = ds.variables[name]
            assert v.chunking() == "contiguous"
            filt = v.filters()
            assert filt["zlib"] is False
            assert filt["shuffle"] is False
            assert filt["complevel"] == 0
    rt = read_netcdf(p_uncomp)
    assert np.array_equal(rt["fields"]["T"], fields["T"])
    assert np.array_equal(rt["fields"]["ps"], fields["ps"])

    # 2. zlib=False with explicit per-variable chunksizes -> chunked uncompressed
    p_uncomp_chunked = tmp_io_dir / "uncomp_chunked.nc"
    write_netcdf(
        p_uncomp_chunked,
        fields,
        sigma=sigma,
        lat=lat,
        lon=lon,
        time=time_coord,
        zlib=False,
        chunksizes={"T": (2, nlev, nlat, nlon)},
    )
    with netCDF4.Dataset(str(p_uncomp_chunked), "r") as ds:
        assert ds.variables["T"].chunking() == [2, nlev, nlat, nlon]
        assert ds.variables["T"].filters()["zlib"] is False
        assert ds.variables["ps"].chunking() == "contiguous"
        assert ds.variables["ps"].filters()["zlib"] is False

    # 3. Custom complevel, shuffle=False, and per-variable mapping chunksizes + static fields
    p_custom = tmp_io_dir / "custom.nc"
    mixed_fields = {
        "T": fields["T"],
        "ps": fields["ps"],
        "u": rng.normal(0.0, 10.0, size=(nlev, nlat, nlon)),
        "orog": rng.normal(0.0, 100.0, size=(nlat, nlon)),
    }
    write_netcdf(
        p_custom,
        mixed_fields,
        sigma=sigma,
        lat=lat,
        lon=lon,
        time=time_coord,
        var_dims={
            "T": ("time", "sigma", "lat", "lon"),
            "ps": ("time", "lat", "lon"),
            "u": ("sigma", "lat", "lon"),
            "orog": ("lat", "lon"),
        },
        damping_profiles=dp,
        zlib=True,
        complevel=1,
        shuffle=False,
        chunksizes={"T": (3, 2, nlat, nlon), "ps": None, "rayleigh_vor": (2,)},
    )
    with netCDF4.Dataset(str(p_custom), "r") as ds:
        v_t = ds.variables["T"]
        assert v_t.chunking() == [3, 2, nlat, nlon]
        assert v_t.filters()["zlib"] is True
        assert v_t.filters()["complevel"] == 1
        assert v_t.filters()["shuffle"] is False

        # ps had explicit None -> falls back to default time-1 chunking
        assert ds.variables["ps"].chunking() == [1, nlat, nlon]
        # damping profile got explicit chunksize and custom compression
        v_dp = ds.variables["rayleigh_vor"]
        assert v_dp.chunking() == [2]
        assert v_dp.filters()["zlib"] is True
        assert v_dp.filters()["complevel"] == 1
        assert v_dp.filters()["shuffle"] is False
        # static 3D/2D fields succeed with HDF5 defaults (no time-1 synthesis)
        assert ds.variables["u"].filters()["zlib"] is True
        assert ds.variables["orog"].filters()["zlib"] is True

    # 4. Global sequence chunksizes on homogeneous 4D fields + complevel=0
    p_seq = tmp_io_dir / "seq_chunks.nc"
    write_netcdf(
        p_seq,
        {"T": fields["T"]},
        sigma=sigma,
        lat=lat,
        lon=lon,
        time=time_coord,
        zlib=True,
        complevel=0,
        shuffle=True,
        chunksizes=(2, 2, 4, 8),
    )
    with netCDF4.Dataset(str(p_seq), "r") as ds:
        assert ds.variables["T"].chunking() == [2, 2, 4, 8]
        assert ds.variables["T"].filters()["complevel"] == 0


def test_write_netcdf_compression_and_chunking_validation_errors(tmp_io_dir: Path) -> None:
    """Invalid compression or chunking arguments fail fast before writing output."""
    from openlbm.io import _default_field_chunksizes

    fields, sigma, lat, lon = _sample_fields(nlev=3, nlat=4, nlon=8)
    time_coord = np.array([0.0, 3600.0, 7200.0], dtype=np.float64)
    traj_fields = {
        "T": np.broadcast_to(fields["T"], (3, 3, 4, 8)).copy(),
        "ps": np.broadcast_to(fields["ps"], (3, 4, 8)).copy(),
    }
    out_nc = tmp_io_dir / "should_not_exist.nc"

    # Non-bool zlib / shuffle
    with pytest.raises(TypeError, match="zlib must be a bool"):
        write_netcdf(out_nc, traj_fields, sigma=sigma, lat=lat, lon=lon, time=time_coord, zlib=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="shuffle must be a bool"):
        write_netcdf(
            out_nc,
            traj_fields,
            sigma=sigma,
            lat=lat,
            lon=lon,
            time=time_coord,
            shuffle="no",  # type: ignore[arg-type]
        )

    # bool, float, or out-of-range complevel
    for bad_cl in (True, False, 1.5, "4"):
        with pytest.raises(TypeError, match="complevel must be an integer"):
            write_netcdf(
                out_nc,
                traj_fields,
                sigma=sigma,
                lat=lat,
                lon=lon,
                time=time_coord,
                complevel=bad_cl,  # type: ignore[arg-type]
            )
    for oob_cl in (-1, 10):
        with pytest.raises(ValueError, match="complevel must be between 0 and 9"):
            write_netcdf(
                out_nc,
                traj_fields,
                sigma=sigma,
                lat=lat,
                lon=lon,
                time=time_coord,
                complevel=oob_cl,
            )

    # Invalid chunksizes types and values
    for bad_chunks in (10, "123", {1: (1, 3, 4, 8)}, {"T": "1234"}):
        with pytest.raises(TypeError, match="chunksizes"):
            write_netcdf(
                out_nc,
                traj_fields,
                sigma=sigma,
                lat=lat,
                lon=lon,
                time=time_coord,
                chunksizes=bad_chunks,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match="Unknown variable 'missing'"):
        write_netcdf(
            out_nc,
            traj_fields,
            sigma=sigma,
            lat=lat,
            lon=lon,
            time=time_coord,
            chunksizes={"missing": (1, 3, 4, 8)},
        )
    with pytest.raises(ValueError, match="must have length 4"):
        write_netcdf(
            out_nc,
            traj_fields,
            sigma=sigma,
            lat=lat,
            lon=lon,
            time=time_coord,
            chunksizes={"T": (1, 4, 8)},
        )
    with pytest.raises(ValueError, match="must be positive"):
        write_netcdf(
            out_nc,
            traj_fields,
            sigma=sigma,
            lat=lat,
            lon=lon,
            time=time_coord,
            chunksizes={"T": (0, 3, 4, 8)},
        )
    with pytest.raises(ValueError, match="must be positive"):
        write_netcdf(
            out_nc,
            traj_fields,
            sigma=sigma,
            lat=lat,
            lon=lon,
            time=time_coord,
            chunksizes={"T": (-1, 3, 4, 8)},
        )
    with pytest.raises(TypeError, match="must be an integer"):
        write_netcdf(
            out_nc,
            traj_fields,
            sigma=sigma,
            lat=lat,
            lon=lon,
            time=time_coord,
            chunksizes={"T": (True, 3, 4, 8)},
        )
    with pytest.raises(ValueError, match="exceeds dimension length"):
        write_netcdf(
            out_nc,
            traj_fields,
            sigma=sigma,
            lat=lat,
            lon=lon,
            time=time_coord,
            chunksizes={"T": (4, 3, 4, 8)},
        )
    assert not out_nc.exists()

    # Edge cases for default chunk synthesis: 0-length time or static 2D/3D skip time-1 chunking
    assert (
        _default_field_chunksizes(("time", "sigma", "lat", "lon"), (0, 3, 4, 8), zlib=True) is None
    )
    assert _default_field_chunksizes(("sigma", "lat", "lon"), (3, 4, 8), zlib=True) is None
    assert _default_field_chunksizes(("lat", "lon"), (4, 8), zlib=True) is None
    assert (
        _default_field_chunksizes(("time", "sigma", "lat", "lon"), (3, 3, 4, 8), zlib=False) is None
    )
    assert _default_field_chunksizes(("time", "sigma", "lat", "lon"), (3, 3, 4, 8), zlib=True) == (
        1,
        3,
        4,
        8,
    )


def test_write_netcdf_float32_multi_field_peak_memory_does_not_retain_all_conversions(
    tmp_io_dir: Path,
) -> None:
    """Writing multiple float32 fields converts and writes each field without retaining all copies."""
    import gc
    import tracemalloc

    netCDF4 = pytest.importorskip("netCDF4")

    # 5 float32 fields, each 4.0 MiB when promoted to float64 (20.0 MiB if all 5 retained at once).
    shape = (8, 16, 64, 64)
    single_f64_bytes = int(np.prod(shape)) * np.dtype(np.float64).itemsize
    fields = {f"field_{idx}": np.full(shape, float(idx + 1), dtype=np.float32) for idx in range(5)}
    sigma = np.linspace(0.95, 0.05, shape[1], dtype=np.float64)
    time_coord = np.arange(shape[0], dtype=np.float64) * 3600.0
    out_nc = tmp_io_dir / "multi_f32_peak_mem.nc"

    gc.collect()
    tracemalloc.start()
    try:
        write_netcdf(out_nc, fields, sigma=sigma, time=time_coord)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_bytes < 3 * single_f64_bytes, (
        f"write_netcdf peak traced memory {peak_bytes / (1024**2):.2f} MiB exceeded "
        f"3x single float64 field size ({3 * single_f64_bytes / (1024**2):.2f} MiB)"
    )

    with netCDF4.Dataset(str(out_nc), "r") as ds:
        for idx in range(5):
            var = ds.variables[f"field_{idx}"]
            assert var.shape == shape
            assert var.dtype == np.float64
            assert float(var[0, 0, 0, 0]) == float(idx + 1)


def test_write_netcdf_large_spatial_shape_bounds_default_chunks_for_netcdf4(
    tmp_io_dir: Path,
) -> None:
    """Large spatial shapes keep time=1 chunking while staying within NetCDF4's 4 GiB chunk cap."""
    import math

    netCDF4 = pytest.importorskip("netCDF4")
    from openlbm.io import (
        _NETCDF4_MAX_CHUNK_BYTES,
        _default_field_chunksizes,
        _resolve_netcdf_chunksizes,
    )

    cases = [
        ("T", ("time", "sigma", "lat", "lon"), (2, 100, 2048, 4096)),
        ("U", ("time", "sigma", "lat", "lon"), (2, 1, 16384, 32768)),
        ("ps", ("time", "lat", "lon"), (5, 32768, 32768)),
    ]

    for idx, (var_name, dims, shape) in enumerate(cases):
        default_chunks = _default_field_chunksizes(dims, shape, zlib=True)
        assert default_chunks is not None
        assert len(default_chunks) == len(shape)
        assert default_chunks[0] == 1
        assert all(1 <= c <= s for c, s in zip(default_chunks, shape, strict=True))
        assert math.prod(default_chunks) * 8 <= _NETCDF4_MAX_CHUNK_BYTES

        field_chunks, _ = _resolve_netcdf_chunksizes(None, [(var_name, dims, shape)], {}, zlib=True)
        assert field_chunks[var_name] == default_chunks

        # Verify NetCDF4/HDF5 accepts the synthesized chunks when creating variable metadata.
        meta_nc = tmp_io_dir / f"large_meta_{idx}.nc"
        with netCDF4.Dataset(str(meta_nc), "w", format="NETCDF4") as ds:
            for dname, dlen in zip(dims, shape, strict=True):
                ds.createDimension(dname, dlen)
            var = ds.createVariable(
                var_name,
                "f8",
                dims,
                zlib=True,
                complevel=4,
                shuffle=True,
                chunksizes=default_chunks,
            )
            assert var.chunking() == list(default_chunks)
            assert var.chunking()[0] == 1

    # Explicit chunksizes exceeding NetCDF4's 4 GiB chunk byte limit fail fast with ValueError.
    with pytest.raises(ValueError, match="maximum chunk size"):
        _resolve_netcdf_chunksizes(
            {"T": (1, 100, 2048, 4096)},
            [("T", ("time", "sigma", "lat", "lon"), (2, 100, 2048, 4096))],
            {},
            zlib=True,
        )


def test_drylbm_to_netcdf_forwards_compression_and_chunking(tmp_io_dir: Path) -> None:
    """DryLBM.to_netcdf forwards zlib, complevel, shuffle, and chunksizes while keeping metadata."""
    netCDF4 = pytest.importorskip("netCDF4")
    from openlbm import DryLBM

    with DryLBM(truncation=7, nlev=5) as model:
        forcing_T = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        forcing_T[2, model.nlat // 2, model.nlon // 2] = 1e-5
        traj = model.integrate(forcing_T=forcing_T, dt=1800.0, nsteps=3, output_interval=1)

        p_uncomp = tmp_io_dir / "model_uncomp.nc"
        model.to_netcdf(p_uncomp, traj, zlib=False)
        with netCDF4.Dataset(str(p_uncomp), "r") as ds:
            assert ds.variables["T"].chunking() == "contiguous"
            assert ds.variables["T"].filters()["zlib"] is False
            assert ds.variables["ps"].chunking() == "contiguous"
            assert ds.variables["rayleigh_vor"].filters()["zlib"] is False
            assert ds.getncattr("vertical_scheme") == model.vertical_scheme.name.lower()

        p_custom = tmp_io_dir / "model_custom.nc"
        model.to_netcdf(
            p_custom,
            traj,
            zlib=True,
            complevel=2,
            shuffle=False,
            chunksizes={"T": (2, model.nlev, model.nlat, model.nlon)},
        )
        with netCDF4.Dataset(str(p_custom), "r") as ds:
            assert ds.variables["T"].chunking() == [2, model.nlev, model.nlat, model.nlon]
            assert ds.variables["T"].filters()["zlib"] is True
            assert ds.variables["T"].filters()["complevel"] == 2
            assert ds.variables["T"].filters()["shuffle"] is False
            assert ds.variables["ps"].chunking() == [1, model.nlat, model.nlon]
            assert ds.variables["rayleigh_vor"].filters()["complevel"] == 2
            assert ds.variables["rayleigh_vor"].filters()["shuffle"] is False

        snap = model.read_state(p_custom, time_index=2)
        assert np.array_equal(snap["T"], traj["T"][2])
        assert np.array_equal(snap["ps"], traj["ps"][2])


def test_cli_netcdf_compression_flags_and_grib2_rejection(
    tmp_io_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI solve, integrate, and convert forward NetCDF compression flags and reject them on GRIB2."""
    netCDF4 = pytest.importorskip("netCDF4")
    from openlbm import DryLBM
    from openlbm.cli import _write_any, _write_model_output
    from openlbm.cli import main as cli_main

    with DryLBM(truncation=7, nlev=5) as model:
        forcing_T = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        forcing_T[2, model.nlat // 2, model.nlon // 2] = 1e-5
        forcing_nc = tmp_io_dir / "forcing_cli.nc"
        write_netcdf(
            forcing_nc,
            {"forcing_T": forcing_T},
            sigma=model.sigma,
            lat=model.lat,
            lon=model.lon,
        )

        # 1. solve with --no-zlib
        solve_nc = tmp_io_dir / "solve_uncomp.nc"
        rc = cli_main(
            [
                "solve",
                "-T",
                "7",
                "-L",
                "5",
                "--forcing",
                str(forcing_nc),
                "--output",
                str(solve_nc),
                "--no-zlib",
            ]
        )
        assert rc == 0
        with netCDF4.Dataset(str(solve_nc), "r") as ds:
            assert ds.variables["T"].chunking() == "contiguous"
            assert ds.variables["T"].filters()["zlib"] is False
            assert ds.variables["rayleigh_vor"].filters()["zlib"] is False

        # 2. integrate with --complevel 2 --no-shuffle (trajectory -> time-1 chunks)
        int_nc = tmp_io_dir / "int_custom.nc"
        rc = cli_main(
            [
                "integrate",
                "-T",
                "7",
                "-L",
                "5",
                "--forcing",
                str(forcing_nc),
                "--output",
                str(int_nc),
                "--dt",
                "1800",
                "--nsteps",
                "2",
                "--output-interval",
                "1",
                "--complevel",
                "2",
                "--no-shuffle",
            ]
        )
        assert rc == 0
        with netCDF4.Dataset(str(int_nc), "r") as ds:
            assert ds.variables["T"].chunking() == [1, model.nlev, model.nlat, model.nlon]
            assert ds.variables["T"].filters()["zlib"] is True
            assert ds.variables["T"].filters()["complevel"] == 2
            assert ds.variables["T"].filters()["shuffle"] is False
            assert ds.variables["ps"].chunking() == [1, model.nlat, model.nlon]

        # 3. convert with --no-zlib and with --complevel 6 --no-shuffle
        conv_uncomp = tmp_io_dir / "conv_uncomp.nc"
        assert cli_main(["convert", str(int_nc), str(conv_uncomp), "--no-zlib"]) == 0
        with netCDF4.Dataset(str(conv_uncomp), "r") as ds:
            assert ds.variables["T"].chunking() == "contiguous"
            assert ds.variables["T"].filters()["zlib"] is False

        conv_custom = tmp_io_dir / "conv_custom.nc"
        assert (
            cli_main(["convert", str(int_nc), str(conv_custom), "--complevel", "6", "--no-shuffle"])
            == 0
        )
        with netCDF4.Dataset(str(conv_custom), "r") as ds:
            assert ds.variables["T"].chunking() == [1, model.nlev, model.nlat, model.nlon]
            assert ds.variables["T"].filters()["complevel"] == 6
            assert ds.variables["T"].filters()["shuffle"] is False

        # 4. Non-default NetCDF compression flags rejected on GRIB2 paths
        grib_out = tmp_io_dir / "rejected.grib2"
        for flag_args in (["--no-zlib"], ["--complevel", "2"], ["--no-shuffle"]):
            assert (
                cli_main(
                    [
                        "solve",
                        "-T",
                        "7",
                        "-L",
                        "5",
                        "--forcing",
                        str(forcing_nc),
                        "--output",
                        str(grib_out),
                        *flag_args,
                    ]
                )
                == 1
            )
            assert (
                "GRIB2 output does not support NetCDF4 compression options"
                in capsys.readouterr().err
            )

            assert (
                cli_main(
                    [
                        "integrate",
                        "-T",
                        "7",
                        "-L",
                        "5",
                        "--forcing",
                        str(forcing_nc),
                        "--output",
                        str(grib_out),
                        "--nsteps",
                        "1",
                        *flag_args,
                    ]
                )
                == 1
            )
            assert (
                "GRIB2 output does not support NetCDF4 compression options"
                in capsys.readouterr().err
            )

            assert cli_main(["convert", str(solve_nc), str(grib_out), *flag_args]) == 1
            assert (
                "GRIB2 output does not support NetCDF4 compression options"
                in capsys.readouterr().err
            )

        # Direct helper calls raise ValueError on GRIB2 paths
        data = read_netcdf(solve_nc)
        with pytest.raises(ValueError, match="GRIB2 output does not support NetCDF4 compression"):
            _write_any(grib_out, data, zlib=False)
        with pytest.raises(ValueError, match="GRIB2 output does not support NetCDF4 compression"):
            _write_model_output(model, grib_out, data["fields"], complevel=1)
        with pytest.raises(ValueError, match="GRIB2 output does not support NetCDF4 compression"):
            _write_model_output(model, grib_out, data["fields"], shuffle=False)
        assert not grib_out.exists()


def test_from_xarray_rejects_compressed_s1_time_and_valid_time_without_materializing(
    tmp_io_dir: Path,
) -> None:
    """File-backed non-numeric time coords with S1/VLType/CompoundType/uninspectable backends fail closed."""
    import tracemalloc

    import netCDF4

    xr = pytest.importorskip("xarray")
    from xarray.backends import BackendArray
    from xarray.core import indexing

    payload_bytes = 8 * 2 * 1024 * 1024  # 16 MiB uncompressed

    # 1. Compressed NetCDF4 S1 UTF-8 character array on lazy primary 'time'
    primary_s1_path = tmp_io_dir / "compressed_s1_primary_time.nc"
    with netCDF4.Dataset(str(primary_s1_path), "w", format="NETCDF4") as nc:
        nc.createDimension("step", 8)
        nc.createDimension("strlen", 2 * 1024 * 1024)
        nc.createDimension("lat", 2)
        nc.createDimension("lon", 2)
        v_t = nc.createVariable("time", "S1", ("step", "strlen"), zlib=True, complevel=9)
        v_t._Encoding = "utf-8"
        v_t[:, :] = b"A"
        v_ps = nc.createVariable("ps", "f8", ("step", "lat", "lon"))
        v_ps.coordinates = "time"
        v_ps[:] = 1.0

    with xr.open_dataset(primary_s1_path) as ds:
        assert not ds.coords["time"].variable._in_memory
        assert ds.coords["time"].dtype == np.dtype("O")
        tracemalloc.start()
        try:
            with pytest.raises(ValueError, match="time"):
                from_xarray(ds, max_bytes=65536)
            _, peak_primary = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak_primary < payload_bytes // 16, (
            f"from_xarray materialized primary S1 time: peak={peak_primary} bytes"
        )

    # 2. Compressed NetCDF4 S1 UTF-8 character array on lazy auxiliary 'valid_time'
    aux_s1_path = tmp_io_dir / "compressed_s1_aux_valid_time.nc"
    with netCDF4.Dataset(str(aux_s1_path), "w", format="NETCDF4") as nc:
        nc.createDimension("time", 8)
        nc.createDimension("strlen", 2 * 1024 * 1024)
        nc.createDimension("lat", 2)
        nc.createDimension("lon", 2)
        v_t = nc.createVariable("valid_time", "S1", ("time", "strlen"), zlib=True, complevel=9)
        v_t._Encoding = "utf-8"
        v_t.standard_name = "time"
        v_t.setncattr("datatype", "float64")  # spoofed user attr must not bypass backend check
        v_t[:, :] = b"A"
        v_ps = nc.createVariable("ps", "f8", ("time", "lat", "lon"))
        v_ps.coordinates = "valid_time"
        v_ps[:] = 1.0

    with xr.open_dataset(aux_s1_path) as ds:
        assert not ds["valid_time"].variable._in_memory
        assert ds["valid_time"].dtype == np.dtype("O")
        tracemalloc.start()
        try:
            with pytest.raises(ValueError, match="valid_time"):
                from_xarray(ds, max_bytes=65536)
            _, peak_aux = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak_aux < payload_bytes // 16, (
            f"from_xarray materialized auxiliary S1 valid_time: peak={peak_aux} bytes"
        )

    # 3. NetCDF4 vlen string, VLType, and CompoundType on lazy auxiliary valid_time
    from openlbm.io import _validate_time_coord_backend_dtype

    vlen_str_path = tmp_io_dir / "vlen_str_valid_time.nc"
    with netCDF4.Dataset(str(vlen_str_path), "w", format="NETCDF4") as nc:
        nc.createDimension("time", 2)
        nc.createDimension("lat", 2)
        nc.createDimension("lon", 2)
        v_t = nc.createVariable("valid_time", str, ("time",))
        v_t.standard_name = "time"
        v_t[0] = "2000-01-01"
        v_t[1] = "2000-01-02"
        v_ps = nc.createVariable("ps", "f8", ("time", "lat", "lon"))
        v_ps.coordinates = "valid_time"
        v_ps[:] = 1.0
    with netCDF4.Dataset(str(vlen_str_path), "r") as nc:
        with pytest.raises(ValueError, match="valid_time"):
            _validate_time_coord_backend_dtype(nc.variables["valid_time"], name="valid_time")

    cmp_path = tmp_io_dir / "compound_valid_time.nc"
    with netCDF4.Dataset(str(cmp_path), "w", format="NETCDF4") as nc:
        nc.createDimension("time", 2)
        nc.createDimension("lat", 2)
        nc.createDimension("lon", 2)
        cmp_t = nc.createCompoundType(np.dtype([("a", "f8"), ("buf", "S1024")]), "wide_cmp")
        v_t = nc.createVariable("valid_time", cmp_t, ("time",))
        v_t.standard_name = "time"
        v_ps = nc.createVariable("ps", "f8", ("time", "lat", "lon"))
        v_ps.coordinates = "valid_time"
        v_ps[:] = 1.0
    with xr.open_dataset(cmp_path) as ds:
        with pytest.raises(ValueError, match="valid_time"):
            _validate_time_coord_backend_dtype(ds["valid_time"], name="valid_time")

    vl_path = tmp_io_dir / "vltype_valid_time.nc"
    with netCDF4.Dataset(str(vl_path), "w", format="NETCDF4") as nc:
        nc.createDimension("time", 2)
        nc.createDimension("lat", 2)
        nc.createDimension("lon", 2)
        vl_t = nc.createVLType(np.int32, "vl_i4")
        v_t = nc.createVariable("valid_time", vl_t, ("time",), zlib=True)
        v_t.standard_name = "time"
        v_t[0] = np.zeros(500_000, dtype=np.int32)
        v_t[1] = np.zeros(500_000, dtype=np.int32)
        v_ps = nc.createVariable("ps", "f8", ("time", "lat", "lon"))
        v_ps.coordinates = "valid_time"
        v_ps[:] = 1.0
    with xr.open_dataset(vl_path) as ds:
        with pytest.raises(ValueError, match="valid_time"):
            _validate_time_coord_backend_dtype(ds["valid_time"], name="valid_time")
        tracemalloc.start()
        try:
            out_vl = from_xarray(ds, max_bytes=65536)
            _, peak_vl = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert out_vl["time_coords"]["valid_time"]["kind"] == "non_numeric"
        assert out_vl["time_coords"]["valid_time"]["values"] is None
        assert peak_vl < 1_000_000, f"from_xarray materialized VLType valid_time: peak={peak_vl}"

    # 4. Scipy NetCDF3 S1 ('c') UTF-8 character array on lazy auxiliary valid_time
    scipy_io = pytest.importorskip("scipy.io")
    nc3_s1_path = tmp_io_dir / "scipy_s1_valid_time.nc"
    with scipy_io.netcdf_file(str(nc3_s1_path), "w") as nc:
        nc.createDimension("step", 3)
        nc.createDimension("strlen", 16)
        nc.createDimension("lat", 2)
        nc.createDimension("lon", 2)
        v_t = nc.createVariable("valid_time", "c", ("step", "strlen"))
        v_t[:] = np.full((3, 16), b"A", dtype="S1")
        v_t._Encoding = "utf-8"
        v_t.standard_name = "time"
        v_ps = nc.createVariable("ps", "d", ("step", "lat", "lon"))
        v_ps.coordinates = "valid_time"
        v_ps[:] = 1.0
    with xr.open_dataset(nc3_s1_path, engine="scipy") as ds:
        assert not ds["valid_time"].variable._in_memory
        with pytest.raises(ValueError, match="valid_time"):
            from_xarray(ds, max_bytes=65536)

    # 5. Uninspectable file-backed BackendArray on lazy time / valid_time fails closed without indexing
    reads: list[str] = []

    class _UninspectableTimeBackend(BackendArray):
        def __init__(self, name: str, dtype: np.dtype) -> None:
            self._name = name
            self.datastore = object()
            self.shape = (3,)
            self.dtype = np.dtype(dtype)

        def get_array(self):
            raise RuntimeError("backend datastore unavailable")

        def __getitem__(self, key: indexing.ExplicitIndexer):
            reads.append(self._name)
            raise AssertionError(f"Uninspectable lazy time coord {self._name!r} was materialized")

    for dt in (np.dtype("O"), np.dtype("datetime64[ns]"), np.dtype("timedelta64[ns]")):
        ds_primary = xr.Dataset(
            data_vars={"ps": (("step", "lat", "lon"), np.ones((3, 2, 2)))},
            coords={
                "time": xr.Variable(
                    ("step",),
                    indexing.LazilyIndexedArray(_UninspectableTimeBackend("time", dt)),
                )
            },
        )
        with pytest.raises(ValueError, match="time"):
            from_xarray(ds_primary, max_bytes=65536)
        assert reads == []

        ds_aux = xr.Dataset(
            data_vars={
                "ps": (
                    ("step", "lat", "lon"),
                    np.ones((3, 2, 2)),
                    {"coordinates": "valid_time"},
                )
            },
            coords={
                "valid_time": xr.Variable(
                    ("step",),
                    indexing.LazilyIndexedArray(_UninspectableTimeBackend("valid_time", dt)),
                    {"standard_name": "time"},
                )
            },
        )
        with pytest.raises(ValueError, match="valid_time"):
            from_xarray(ds_aux, max_bytes=65536)
        assert reads == []


def test_from_xarray_preserves_legitimate_file_backed_and_in_memory_time_coords(
    tmp_io_dir: Path,
) -> None:
    """Legitimate file-backed datetime64/timedelta64/cftime and in-memory object time coords still load."""
    import netCDF4

    xr = pytest.importorskip("xarray")
    cftime = pytest.importorskip("cftime")

    # 1. File-backed NetCDF4 numeric datetime64 (non-dimension time) and cftime (360_day valid_time)
    nc_path = tmp_io_dir / "legit_file_backed_times.nc"
    with netCDF4.Dataset(str(nc_path), "w", format="NETCDF4") as nc:
        nc.createDimension("step", 3)
        nc.createDimension("lat", 2)
        nc.createDimension("lon", 2)

        v_time = nc.createVariable("time", "f8", ("step",))
        v_time.units = "hours since 2000-01-01 00:00:00"
        v_time[:] = [0.0, 6.0, 12.0]

        v_vt = nc.createVariable("valid_time", "i8", ("step",))
        v_vt.units = "hours since 2000-01-01 00:00:00"
        v_vt.calendar = "360_day"
        v_vt.standard_name = "time"
        v_vt[:] = [0, 6, 12]

        v_ps = nc.createVariable("ps", "f8", ("step", "lat", "lon"))
        v_ps.coordinates = "valid_time"
        v_ps[:] = 1.0

    with xr.open_dataset(nc_path) as raw_ds:
        ds = raw_ds.set_coords("time")
        assert not ds.coords["time"].variable._in_memory
        assert not ds.coords["valid_time"].variable._in_memory
        out = from_xarray(ds, max_bytes=65536)

    assert out["time"] is not None
    assert np.issubdtype(out["time"].dtype, np.datetime64)
    assert len(out["time"]) == 3
    assert out["time_coords"]["valid_time"]["kind"] == "cftime"
    assert len(out["time_coords"]["valid_time"]["values"]) == 3

    # 2. In-memory cftime primary time + auxiliary valid_time
    cf_vals = np.array(
        [
            cftime.DatetimeNoLeap(2000, 1, 1, 0),
            cftime.DatetimeNoLeap(2000, 1, 2, 0),
        ],
        dtype=object,
    )
    ds_cf = xr.Dataset(
        data_vars={
            "ps": (("time", "lat", "lon"), np.ones((2, 2, 2)), {"coordinates": "valid_time"})
        },
        coords={
            "time": ("time", cf_vals),
            "valid_time": ("time", cf_vals, {"standard_name": "time"}),
        },
    )
    out_cf = from_xarray(ds_cf, max_bytes=65536)
    assert out_cf["time"] is not None
    assert len(out_cf["time"]) == 2
    assert out_cf["time_coords"]["valid_time"]["kind"] == "cftime"

    # 3. In-memory non-cftime object array is still safely filtered by hasattr(v, "calendar")
    ds_obj = xr.Dataset(
        data_vars={
            "ps": (("step", "lat", "lon"), np.ones((2, 2, 2)), {"coordinates": "valid_time"})
        },
        coords={
            "time": ("step", np.array(["label0", "label1"], dtype=object)),
            "valid_time": (
                "step",
                np.array(["label0", "label1"], dtype=object),
                {"standard_name": "time"},
            ),
        },
    )
    out_obj = from_xarray(ds_obj, max_bytes=65536)
    assert out_obj["time"] is None
    assert out_obj["time_coords"]["valid_time"]["kind"] == "non_numeric"
    assert out_obj["time_coords"]["valid_time"]["values"] is None
