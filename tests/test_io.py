"""Tests for OpenLBM NetCDF4 (.nc) and GRIB2 (.grib2) I/O."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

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
    expected_3d = {"u", "v", "T", "vor", "div", "forcing_vor", "forcing_div", "forcing_T"}
    assert set(FIELD_META) == expected_2d | expected_3d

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
        proc = subprocess.run([grib_ls, str(grib_path)], capture_output=True, text=True, check=False)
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
        ref.set_basic_state(**bs)
        bs_trunc = ref.get_basic_state()
        nc_path = tmp_io_dir / "flipped.nc"
        write_netcdf(nc_path, bs_flipped, sigma=sigma_asc, lat=lat_ns, lon=ref.lon)

        with DryLBM.from_netcdf(nc_path, truncation=21) as m_nc:
            np.testing.assert_allclose(m_nc.sigma, ref.sigma, rtol=1e-12)
            bs_nc = m_nc.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                np.testing.assert_allclose(bs_nc[key], bs_trunc[key], rtol=1e-10, atol=1e-10)

        with DryLBM.from_netcdf(nc_path, truncation=21, spectral_truncate=False) as m_nc_raw:
            np.testing.assert_allclose(m_nc_raw.sigma, ref.sigma, rtol=1e-12)
            bs_nc_raw = m_nc_raw.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                np.testing.assert_allclose(bs_nc_raw[key], bs[key], rtol=1e-10, atol=1e-10)


@pytest.mark.grib
def test_from_grib_normalizes_sigma_and_lat_orientation(tmp_io_dir: Path) -> None:
    """Verify DryLBM.from_grib flips ascending sigma and N->S lat."""
    from openlbm import DryLBM

    with DryLBM(truncation=21, nlev=6) as ref:
        bs, bs_flipped, sigma_asc, lat_ns = _make_flipped_basic_state(ref)
        ref.set_basic_state(**bs)
        bs_trunc = ref.get_basic_state()
        grb_path = tmp_io_dir / "flipped.grib2"
        write_grib(grb_path, bs_flipped, sigma=sigma_asc, lat=lat_ns, lon=ref.lon)

        with DryLBM.from_grib(grb_path, truncation=21) as m_grb:
            np.testing.assert_allclose(m_grb.sigma, ref.sigma, rtol=1e-5, atol=1e-6)
            bs_grb = m_grb.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                span = max(float(np.ptp(bs_trunc[key])), 1.0)
                max_err = float(np.max(np.abs(bs_grb[key] - bs_trunc[key])))
                assert max_err / span < 1e-4


def test_fallback_coordinates_netcdf(tmp_io_dir: Path) -> None:
    """Verify write_netcdf applies shared fallback coordinates and CF-1.8 metadata."""
    import netCDF4

    nlev, nlat, nlon = 4, 8, 16
    fields, _, _, _ = _sample_fields(nlev=nlev, nlat=nlat, nlon=nlon)
    expected_sigma = np.linspace(0.05, 0.95, nlev)
    expected_lat = np.linspace(90.0 - 90.0 / nlat, -90.0 + 90.0 / nlat, nlat)
    expected_lon = np.linspace(0.0, 360.0 * (1.0 - 1.0 / nlon), nlon)

    nc_path = tmp_io_dir / "fallback.nc"
    write_netcdf(nc_path, fields)
    nc_data = read_netcdf(nc_path)
    np.testing.assert_allclose(nc_data["sigma"], expected_sigma, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(nc_data["lat"], expected_lat, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(nc_data["lon"], expected_lon, rtol=1e-12, atol=1e-12)

    with netCDF4.Dataset(str(nc_path), "r") as ds:
        assert ds.variables["sigma"].standard_name == "atmosphere_sigma_coordinate"
        assert ds.variables["sigma"].positive == "down"
        assert ds.variables["lat"].units == "degrees_north"
        assert ds.variables["lon"].units == "degrees_east"
        assert ds.variables["u"].standard_name == FIELD_META["u"]["standard_name"]
        assert ds.variables["ps"].units == FIELD_META["ps"]["units"]


@pytest.mark.grib
def test_fallback_coordinates_grib(tmp_io_dir: Path) -> None:
    """Verify write_grib applies the same fallback coordinates as write_netcdf."""
    nlev, nlat, nlon = 4, 8, 16
    fields, _, _, _ = _sample_fields(nlev=nlev, nlat=nlat, nlon=nlon)
    expected_sigma = np.linspace(0.05, 0.95, nlev)
    expected_lat = np.linspace(90.0 - 90.0 / nlat, -90.0 + 90.0 / nlat, nlat)
    expected_lon = np.linspace(0.0, 360.0 * (1.0 - 1.0 / nlon), nlon)

    grib_path = tmp_io_dir / "fallback.grib2"
    write_grib(grib_path, fields)
    grib_data = read_grib(grib_path)
    np.testing.assert_allclose(grib_data["sigma"], expected_sigma, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(grib_data["lat"], expected_lat, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(grib_data["lon"], expected_lon, rtol=1e-4, atol=1e-3)


def test_to_xarray_omits_none_coords_and_preserves_cf_attrs() -> None:
    """Verify to_xarray omits None coords and attaches CF-1.8 metadata when provided."""
    fields, sigma, lat, lon = _sample_fields(nlev=3, nlat=6, nlon=12)

    ds_no_coords = to_xarray(fields)
    assert "sigma" not in ds_no_coords.coords
    assert "lat" not in ds_no_coords.coords
    assert "lon" not in ds_no_coords.coords
    assert ds_no_coords["u"].attrs["standard_name"] == FIELD_META["u"]["standard_name"]
    assert ds_no_coords["ps"].attrs["units"] == FIELD_META["ps"]["units"]

    ds_with_coords = to_xarray(fields, sigma=sigma, lat=lat, lon=lon)
    assert ds_with_coords.coords["sigma"].attrs["positive"] == "down"
    assert ds_with_coords.coords["lat"].attrs["axis"] == "Y"
    assert ds_with_coords.coords["lon"].attrs["axis"] == "X"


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

        v_u = ds.createVariable("u", "f8", ("time", "level", "latitude", "longitude"), fill_value=-9999.0)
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
        with _NSLatDryLBM._from_io_dict(
            data_sn_lat, truncation=10, spectral_truncate=False
        ) as m_ns:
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

    def __init__(self, *, payload: bytes = b"GRIB\x00\x00\x00\x02MOCK7777", fail_on_message: bool = False) -> None:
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
    os.symlink(canary, preexisting_symlink)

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
    os.symlink(canary, preexisting_symlink)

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
    os.symlink(canary, colliding_symlink)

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
    os.symlink(canary, colliding_symlink)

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

    install_hint = r"python -m pip install -e '\.\[grib\]'.*python -m pip install eccodes"
    real_import = importlib.import_module
    monkeypatch.setattr(importlib, "import_module", _raise_missing)

    with pytest.raises(ImportError, match=install_hint):
        write_grib(grib_path, fields, sigma=sigma, lat=lat, lon=lon)

    with pytest.raises(ImportError, match=install_hint):
        read_grib(grib_path)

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

    def codes_get_double(self, _h: int, key: str) -> float:
        return {
            "latitudeOfFirstGridPointInDegrees": 0.0,
            "latitudeOfLastGridPointInDegrees": 0.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 0.0,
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


def test_from_io_preserves_saved_truncation_and_caps_by_lat_and_lon(tmp_io_dir: Path) -> None:
    """Round-trip non-standard quadratic grids through xarray, NetCDF4, and GRIB2."""
    import warnings
    from openlbm import DryLBM

    # 1. Exact reviewer case: T5 on 12x16 quadratic grid (2*nlat=24 >= 16, nlon=16 >= 16)
    with DryLBM(truncation=5, nlev=2, nlat=12, nlon=16) as orig:
        ds = orig.to_xarray()
        assert int(ds.attrs["truncation"]) == 5

        # xarray round-trip using saved truncation attribute (no alias opt-in, no warning)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with DryLBM.from_xarray(ds) as reloaded:
                assert reloaded.truncation == 5
                assert reloaded.nlat == 12
                assert reloaded.nlon == 16
        assert not any(issubclass(w.category, UserWarning) for w in caught)

        # NetCDF4 round-trip using saved truncation attribute
        nc_path = tmp_io_dir / "t5_12x16.nc"
        orig.to_netcdf(nc_path)
        with DryLBM.from_netcdf(nc_path) as reloaded_nc:
            assert reloaded_nc.truncation == 5
            assert reloaded_nc.nlat == 12
            assert reloaded_nc.nlon == 16

        # Fallback inference without saved truncation attr (capped by min(lat, lon) -> T5)
        ds_no_attr = ds.copy()
        ds_no_attr.attrs.pop("truncation", None)
        with DryLBM.from_xarray(ds_no_attr) as inferred_xr:
            assert inferred_xr.truncation == 5
            assert inferred_xr.nlat == 12
            assert inferred_xr.nlon == 16

        # GRIB2 round-trip (no truncation attribute in GRIB2 -> capped by both lat & lon)
        from conftest import has_eccodes

        if has_eccodes():
            grb_path = tmp_io_dir / "t5_12x16.grib2"
            orig.to_grib(grb_path)
            with DryLBM.from_grib(grb_path) as inferred_grb:
                assert inferred_grb.truncation == 5
                assert inferred_grb.nlat == 12
                assert inferred_grb.nlon == 16

    # 2. Saved truncation strictly smaller than grid maximum is preserved; explicit overrides it
    with DryLBM(truncation=4, nlev=2, nlat=12, nlon=16) as orig_t4:
        ds_t4 = orig_t4.to_xarray()
        with DryLBM.from_xarray(ds_t4) as preserved:
            assert preserved.truncation == 4
        with DryLBM.from_xarray(ds_t4, truncation=3) as overridden:
            assert overridden.truncation == 3

        ds_t4_no_attr = ds_t4.copy()
        ds_t4_no_attr.attrs.pop("truncation", None)
        with DryLBM.from_xarray(ds_t4_no_attr) as inferred_max:
            assert inferred_max.truncation == 5

    # 3. Latitude-limited asymmetric quadratic grid (nlat=8 -> T5, nlon=32 -> T10)
    with DryLBM(truncation=5, nlev=2, nlat=8, nlon=32) as lat_lim:
        ds_lat_lim = lat_lim.to_xarray()
        ds_lat_lim.attrs.pop("truncation", None)
        with DryLBM.from_xarray(ds_lat_lim) as inferred_lat:
            assert inferred_lat.truncation == 5
            assert inferred_lat.nlat == 8
            assert inferred_lat.nlon == 32


def test_from_io_persists_and_restores_spectral_truncate_mode(tmp_io_dir: Path) -> None:
    """Persist and restore raw vs projected basic-state mode across xarray and NetCDF4."""
    from openlbm import DryLBM

    with DryLBM(truncation=3, nlev=2) as orig:
        lam = np.deg2rad(orig.lon)
        T_raw = np.broadcast_to(
            (280.0 + 5.0 * np.cos(5.0 * lam))[None, None, :],
            (orig.nlev, orig.nlat, orig.nlon),
        ).copy()

        # Set raw field with spectral_truncate=False (m=5 > T=3 would otherwise be removed)
        orig.set_basic_state(T=T_raw, spectral_truncate=False)
        assert orig.spectral_truncate is False
        np.testing.assert_allclose(orig.get_basic_state()["T"], T_raw, rtol=1e-12, atol=1e-12)

        # xarray round-trip with default arguments preserves raw mode and exact 5 K wave
        ds_raw = orig.to_xarray()
        assert ds_raw.attrs["spectral_truncate"] is False
        with DryLBM.from_xarray(ds_raw) as reloaded_xr:
            assert reloaded_xr.spectral_truncate is False
            np.testing.assert_allclose(
                reloaded_xr.get_basic_state()["T"], T_raw, rtol=1e-12, atol=1e-12
            )

        # Explicit spectral_truncate=True overrides saved raw mode and projects m=5 away
        with DryLBM.from_xarray(ds_raw, spectral_truncate=True) as forced_proj_xr:
            assert forced_proj_xr.spectral_truncate is True
            np.testing.assert_allclose(
                forced_proj_xr.get_basic_state()["T"], 280.0, rtol=1e-12, atol=1e-12
            )

        # NetCDF4 round-trip with default arguments preserves raw mode and exact 5 K wave
        nc_raw = tmp_io_dir / "t3l2_raw.nc"
        orig.to_netcdf(nc_raw)
        with DryLBM.from_netcdf(nc_raw) as reloaded_nc:
            assert reloaded_nc.spectral_truncate is False
            np.testing.assert_allclose(
                reloaded_nc.get_basic_state()["T"], T_raw, rtol=1e-12, atol=1e-12
            )

        # Explicit spectral_truncate=True overrides saved NetCDF raw mode
        with DryLBM.from_netcdf(nc_raw, spectral_truncate=True) as forced_proj_nc:
            assert forced_proj_nc.spectral_truncate is True
            np.testing.assert_allclose(
                forced_proj_nc.get_basic_state()["T"], 280.0, rtol=1e-12, atol=1e-12
            )

        # Stripping spectral_truncate metadata falls back to default projected mode (True)
        ds_no_mode = ds_raw.copy()
        ds_no_mode.attrs.pop("spectral_truncate", None)
        with DryLBM.from_xarray(ds_no_mode) as default_proj:
            assert default_proj.spectral_truncate is True
            np.testing.assert_allclose(
                default_proj.get_basic_state()["T"], 280.0, rtol=1e-12, atol=1e-12
            )

        # Projected mode is also persisted and restored
        orig.set_basic_state(T=T_raw, spectral_truncate=True)
        assert orig.spectral_truncate is True
        ds_proj = orig.to_xarray()
        assert ds_proj.attrs["spectral_truncate"] is True
        with DryLBM.from_xarray(ds_proj) as reloaded_proj:
            assert reloaded_proj.spectral_truncate is True
            np.testing.assert_allclose(
                reloaded_proj.get_basic_state()["T"], 280.0, rtol=1e-12, atol=1e-12
            )


def _random_physical_state(model, rng: np.random.Generator) -> np.ndarray:
    """Return a random spectral state vector with unphysical n=0 global-mean modes zeroed."""
    x = rng.standard_normal(model.state_size)
    for block in range(3 * model.nlev + 1):
        x[block * model.nmodes] = 0.0
    return x


def test_default_l20_roundtrip_preserves_interfaces_scheme_and_operator(tmp_io_dir: Path) -> None:
    """A default L20 model survives xarray, NetCDF4, and GRIB2 round-trips with identical operator."""
    from openlbm import DryLBM, VerticalScheme

    rng = np.random.default_rng(202612)
    with DryLBM(truncation=3, nlev=20) as a:
        x = _random_physical_state(a, rng)
        La = a.apply_operator(x)

        # 1. xarray round-trip
        ds = a.to_xarray()
        assert "sigma_half" in ds.coords
        assert ds.attrs.get("vertical_scheme") == "simmons_burridge"
        with DryLBM.from_xarray(ds, truncation=3) as b_xr:
            assert b_xr.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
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
            np.testing.assert_allclose(b_nc.sigma, a.sigma, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(b_nc.sigma_half, a.sigma_half, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(b_nc.dsigma, a.dsigma, atol=1e-15, rtol=0.0)
            np.testing.assert_allclose(b_nc.hydro_G, a.hydro_G, atol=1e-14, rtol=0.0)
            np.testing.assert_allclose(b_nc.omega_W, a.omega_W, atol=1e-14, rtol=0.0)
            Lb_nc = b_nc.apply_operator(x)
            np.testing.assert_allclose(Lb_nc, La, rtol=1e-12, atol=1e-11)
            assert np.linalg.norm(Lb_nc - La) / np.linalg.norm(La) < 1e-13

        # 3. GRIB2 round-trip: warns that GRIB2 drops vertical_scheme/sigma_half;
        # default from_grib falls back to LEGACY_MIDPOINT, while explicit scheme restores L20.
        grb_path = tmp_io_dir / "l20_roundtrip.grib2"
        with pytest.warns(UserWarning, match="GRIB2 output does not store"):
            a.to_grib(grb_path)
        with DryLBM.from_grib(grb_path, truncation=3) as b_grb_default:
            assert b_grb_default.vertical_scheme == VerticalScheme.LEGACY_MIDPOINT
        with DryLBM.from_grib(
            grb_path, truncation=3, vertical_scheme=VerticalScheme.SIMMONS_BURRIDGE
        ) as b_grb:
            assert b_grb.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
            np.testing.assert_allclose(b_grb.sigma_half, a.sigma_half, atol=1e-15, rtol=0.0)
            np.testing.assert_allclose(b_grb.dsigma, a.dsigma, atol=1e-15, rtol=0.0)
            np.testing.assert_allclose(b_grb.hydro_G, a.hydro_G, atol=1e-14, rtol=0.0)
            np.testing.assert_allclose(b_grb.omega_W, a.omega_W, atol=1e-14, rtol=0.0)
            Lb_grb = b_grb.apply_operator(x)
            np.testing.assert_allclose(Lb_grb, La, rtol=1e-4, atol=1e-6)
            assert np.linalg.norm(Lb_grb - La) / np.linalg.norm(La) < 1e-5


def test_legacy_v01_netcdf_and_xarray_without_scheme_default_to_legacy(tmp_io_dir: Path) -> None:
    """Legacy v0.1 L20 NetCDF/xarray files without vertical_scheme/sigma_half reload as LEGACY_MIDPOINT."""
    from openlbm import DryLBM, VerticalScheme

    rng = np.random.default_rng(9001)
    with DryLBM(truncation=3, nlev=20, vertical_scheme=VerticalScheme.LEGACY_MIDPOINT) as legacy_ref:
        x = _random_physical_state(legacy_ref, rng)
        L_ref = legacy_ref.apply_operator(x)
        bs = legacy_ref.get_basic_state()

        # Write using exact v0.1 NetCDF schema: no vertical_scheme attr, no sigma_half coord
        nc_path = tmp_io_dir / "legacy_v01_l20.nc"
        write_netcdf(
            nc_path,
            bs,
            sigma=legacy_ref.sigma,
            lat=legacy_ref.lat,
            lon=legacy_ref.lon,
            attrs={"truncation": 3, "nlev": 20},
        )

        # Default reload must preserve legacy midpoint discretization exactly (no silent change)
        with DryLBM.from_netcdf(nc_path, truncation=3) as reloaded:
            assert reloaded.vertical_scheme == VerticalScheme.LEGACY_MIDPOINT
            np.testing.assert_allclose(reloaded.sigma_half, legacy_ref.sigma_half, atol=1e-15, rtol=0.0)
            np.testing.assert_allclose(reloaded.dsigma, legacy_ref.dsigma, atol=1e-15, rtol=0.0)
            assert abs(float(reloaded.dsigma[-1]) - 0.016589505) < 1e-6
            np.testing.assert_allclose(reloaded.hydro_G, legacy_ref.hydro_G, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(reloaded.omega_W, legacy_ref.omega_W, atol=0.0, rtol=0.0)
            L_reloaded = reloaded.apply_operator(x)
            assert np.linalg.norm(L_reloaded - L_ref) / np.linalg.norm(L_ref) < 1e-12

        # Explicit migration to Simmons-Burridge is opt-in
        with DryLBM.from_netcdf(
            nc_path, truncation=3, vertical_scheme=VerticalScheme.SIMMONS_BURRIDGE
        ) as migrated:
            assert migrated.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
            assert abs(float(migrated.dsigma[-1]) - 0.02) < 1e-15

        # Same for an xarray.Dataset without vertical_scheme / sigma_half
        ds_legacy = to_xarray(
            bs,
            sigma=legacy_ref.sigma,
            lat=legacy_ref.lat,
            lon=legacy_ref.lon,
            attrs={"truncation": 3, "nlev": 20},
        )
        with DryLBM.from_xarray(ds_legacy, truncation=3) as reloaded_xr:
            assert reloaded_xr.vertical_scheme == VerticalScheme.LEGACY_MIDPOINT
            np.testing.assert_allclose(reloaded_xr.hydro_G, legacy_ref.hydro_G, atol=0.0, rtol=0.0)
            L_xr = reloaded_xr.apply_operator(x)
            assert np.linalg.norm(L_xr - L_ref) / np.linalg.norm(L_ref) < 1e-12


def test_custom_legacy_grib2_export_warns_and_supports_explicit_import(tmp_io_dir: Path) -> None:
    """Custom sigma_half GRIB2 export warns; standard legacy midpoint export does not warn."""
    import warnings
    from openlbm import DryLBM, VerticalScheme

    rng = np.random.default_rng(4242)
    sigma_desc = np.array([0.8, 0.2], dtype=np.float64)
    sh_custom = np.array([1.0, 0.7, 0.0], dtype=np.float64)

    with DryLBM(
        truncation=3,
        nlev=2,
        sigma=sigma_desc,
        sigma_half=sh_custom,
        vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
    ) as custom_legacy:
        x = _random_physical_state(custom_legacy, rng)
        La = custom_legacy.apply_operator(x)
        grb_path = tmp_io_dir / "custom_legacy.grib2"

        with pytest.warns(UserWarning, match="non-midpoint sigma_half interfaces"):
            custom_legacy.to_grib(grb_path)

        # Without explicit sigma_half, GRIB2 falls back to midpoint [1.0, 0.5, 0.0]
        with DryLBM.from_grib(grb_path, truncation=3) as m_default:
            assert m_default.vertical_scheme == VerticalScheme.LEGACY_MIDPOINT
            np.testing.assert_allclose(m_default.sigma_half, [1.0, 0.5, 0.0], atol=1e-12)

        # Explicit sigma_half on import restores G, W, and operator
        with DryLBM.from_grib(grb_path, truncation=3, sigma_half=sh_custom) as m_explicit:
            assert m_explicit.vertical_scheme == VerticalScheme.LEGACY_MIDPOINT
            np.testing.assert_allclose(m_explicit.sigma_half, sh_custom, atol=1e-15)
            np.testing.assert_allclose(m_explicit.hydro_G, custom_legacy.hydro_G, atol=1e-12)
            np.testing.assert_allclose(m_explicit.omega_W, custom_legacy.omega_W, atol=1e-12)
            Lb = m_explicit.apply_operator(x)
            assert np.linalg.norm(Lb - La) / np.linalg.norm(La) < 1e-5

    # Standard legacy midpoint (no custom interfaces) should NOT warn on to_grib()
    with DryLBM(
        truncation=3,
        nlev=2,
        sigma=sigma_desc,
        vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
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
            np.testing.assert_allclose(b_xr.apply_operator(x), La, rtol=1e-11, atol=1e-10)

        # NetCDF4 round-trip
        nc_path = tmp_io_dir / f"custom_{vertical_scheme}.nc"
        a.to_netcdf(nc_path)
        with DryLBM.from_netcdf(nc_path, truncation=3) as b_nc:
            assert b_nc.vertical_scheme == scheme_enum
            np.testing.assert_allclose(b_nc.sigma_half, a.sigma_half, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(b_nc.dsigma, a.dsigma, atol=1e-15, rtol=0.0)
            np.testing.assert_allclose(b_nc.hydro_G, a.hydro_G, atol=1e-14, rtol=0.0)
            np.testing.assert_allclose(b_nc.omega_W, a.omega_W, atol=1e-14, rtol=0.0)
            np.testing.assert_allclose(b_nc.apply_operator(x), La, rtol=1e-11, atol=1e-10)

        # Explicit caller kwargs override persisted metadata
        other = (
            VerticalScheme.LEGACY_MIDPOINT
            if scheme_enum == VerticalScheme.SIMMONS_BURRIDGE
            else VerticalScheme.SIMMONS_BURRIDGE
        )
        with DryLBM.from_xarray(ds, truncation=3, vertical_scheme=other) as b_override:
            assert b_override.vertical_scheme == other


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
    os.symlink(canary, out_path)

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
    os.symlink(canary_dir, colliding_symlink)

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
    os.symlink(canary, out_path)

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
    os.symlink(canary, out_path)
    colliding_symlink = tmp_io_dir / ".openlbm-nc-deadbeefcafebabe"
    os.symlink(canary, colliding_symlink)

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
def test_write_netcdf_long_destination_basename(
    tmp_io_dir: Path, basename: str
) -> None:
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
    os.symlink(canary, out_nc)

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

    bs["u"] = np.ascontiguousarray(bs["u"] + 8.0 * vert_u * cos_lat2 * np.cos(lon_rad)[None, None, :])
    bs["v"] = np.ascontiguousarray(bs["v"] + 4.0 * vert_u * cos_lat2 * np.sin(lon_rad)[None, None, :])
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

        ref.set_basic_state(**bs_ref)
        bs_ref_proj = ref.get_basic_state()

        with DryLBM.from_netcdf(nc_path, truncation=10) as m_nc:
            bs_nc = m_nc.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                np.testing.assert_allclose(bs_nc[key], bs_ref_proj[key], rtol=1e-10, atol=1e-10)

        with DryLBM.from_netcdf(nc_path, truncation=10, spectral_truncate=False) as m_nc_raw:
            bs_nc_raw = m_nc_raw.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                np.testing.assert_allclose(bs_nc_raw[key], bs_ref[key], rtol=1e-10, atol=1e-10)

        with DryLBM.from_xarray(ds, truncation=10) as m_xr:
            bs_xr = m_xr.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                np.testing.assert_allclose(bs_xr[key], bs_ref_proj[key], rtol=1e-10, atol=1e-10)


@pytest.mark.grib
def test_from_grib_normalizes_minus180_to_180_longitudes_and_combined_flips(
    tmp_io_dir: Path,
) -> None:
    """DryLBM.from_grib aligns [-180, 180) with flipped sigma/lat while raw GRIB2 I/O stays lossless."""
    from openlbm import DryLBM

    with DryLBM(truncation=10, nlev=5) as ref:
        bs_ref = _make_wave1_basic_state(ref.lat, ref.lon, ref.sigma)
        ref.set_basic_state(**bs_ref)
        bs_ref_proj = ref.get_basic_state()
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
        write_grib(grb_path, bs_shifted, sigma=sigma_asc, lat=lat_ns, lon=lon_180, bits_per_value=24)

        np.testing.assert_allclose(read_grib(grb_path)["lon"], lon_180, rtol=1e-4, atol=1e-3)

        with DryLBM.from_grib(grb_path, truncation=10) as m_grb:
            bs_grb = m_grb.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                span = max(float(np.ptp(bs_ref_proj[key])), 1.0)
                max_err = float(np.max(np.abs(bs_grb[key] - bs_ref_proj[key])))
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
            {"fields": {"u": u_rolled, "ps": ps_rolled}, "sigma": model.sigma, "lat": model.lat, "lon": None}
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
