"""Tests for OpenLBM NetCDF4 (.nc) and GRIB2 (.grib2) I/O."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from openlbm.io import (
    FIELD_META,
    _EccodesLib,
    _validate_and_infer_dims,
    from_xarray,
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


def test_xarray_conversion() -> None:
    fields, sigma, lat, lon = _sample_fields(nlev=4, nlat=8, nlon=16)
    ds = to_xarray(fields, sigma=sigma, lat=lat, lon=lon, attrs={"model": "openlbm"})
    assert ds.attrs["model"] == "openlbm"
    assert tuple(ds["u"].dims) == ("sigma", "lat", "lon")
    assert tuple(ds["ps"].dims) == ("lat", "lon")
    np.testing.assert_allclose(ds["T"].values, fields["T"])
    np.testing.assert_allclose(ds["ps"].values, fields["ps"])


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


def test_grib2_rejects_unknown_variable(tmp_io_dir: Path) -> None:
    with pytest.raises(ValueError, match="Unknown GRIB2 field"):
        write_grib(
            tmp_io_dir / "bad.grib2",
            {"not_a_lbm_var": np.zeros((4, 8))},
        )


def test_field_metadata_covers_dry_lbm() -> None:
    for required in ("u", "v", "T", "vor", "div", "ps", "forcing_T"):
        assert required in FIELD_META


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


def test_from_netcdf_and_grib_normalizes_sigma_and_lat_orientation(tmp_io_dir: Path) -> None:
    """Verify DryLBM.from_netcdf / from_grib flips ascending sigma and N->S lat."""
    from conftest import make_zonal_basic_state
    from openlbm import DryLBM

    with DryLBM(truncation=21, nlev=6) as ref:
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

        nc_path = tmp_io_dir / "flipped.nc"
        grb_path = tmp_io_dir / "flipped.grib2"
        write_netcdf(nc_path, bs_flipped, sigma=sigma_asc, lat=lat_ns, lon=ref.lon)
        write_grib(grb_path, bs_flipped, sigma=sigma_asc, lat=lat_ns, lon=ref.lon)

        with DryLBM.from_netcdf(nc_path, truncation=21) as m_nc:
            np.testing.assert_allclose(m_nc.sigma, ref.sigma, rtol=1e-12)
            bs_nc = m_nc.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                np.testing.assert_allclose(bs_nc[key], bs[key], rtol=1e-10, atol=1e-10)

        with DryLBM.from_grib(grb_path, truncation=21) as m_grb:
            np.testing.assert_allclose(m_grb.sigma, ref.sigma, rtol=1e-5, atol=1e-6)
            bs_grb = m_grb.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                span = max(float(np.ptp(bs[key])), 1.0)
                max_err = float(np.max(np.abs(bs_grb[key] - bs[key])))
                assert max_err / span < 1e-4


def test_fallback_coordinates_netcdf_and_grib(tmp_io_dir: Path) -> None:
    """Verify write_netcdf and write_grib share identical fallback coordinates."""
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


def test_eccodes_check_helper() -> None:
    """Verify _EccodesLib._check is a no-op on 0 and raises RuntimeError on non-zero."""
    stub = object.__new__(_EccodesLib)
    stub._has_err_msg = False
    stub._check(0, "codes_set_long('Ni', 16)")
    with pytest.raises(RuntimeError, match=r"eccodes codes_set_long\('Ni', 16\) failed: -1"):
        stub._check(-1, "codes_set_long('Ni', 16)")

