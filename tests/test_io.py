"""Tests for OpenLBM NetCDF4 (.nc) and GRIB2 (.grib2) I/O."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from openlbm.io import (
    FIELD_META,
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

        ref.set_basic_state(**bs)
        bs_trunc = ref.get_basic_state()

        nc_path = tmp_io_dir / "flipped.nc"
        grb_path = tmp_io_dir / "flipped.grib2"
        write_netcdf(nc_path, bs_flipped, sigma=sigma_asc, lat=lat_ns, lon=ref.lon)
        write_grib(grb_path, bs_flipped, sigma=sigma_asc, lat=lat_ns, lon=ref.lon)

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

        with DryLBM.from_grib(grb_path, truncation=21) as m_grb:
            np.testing.assert_allclose(m_grb.sigma, ref.sigma, rtol=1e-5, atol=1e-6)
            bs_grb = m_grb.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                span = max(float(np.ptp(bs_trunc[key])), 1.0)
                max_err = float(np.max(np.abs(bs_grb[key] - bs_trunc[key])))
                assert max_err / span < 1e-4


@pytest.mark.parametrize(
    "fields,sigma,lat,lon",
    [
        ({"ps": np.empty((0, 4))}, None, None, None),
        ({"ps": np.empty((4, 0))}, None, None, None),
        ({"ps": np.empty((0, 0))}, None, None, None),
        ({"u": np.empty((0, 4, 8))}, None, None, None),
        ({"ps": np.zeros((4, 8))}, np.empty((0,)), None, None),
    ],
)
def test_zero_length_dimensions_rejected(
    tmp_io_dir: Path,
    fields: dict[str, np.ndarray],
    sigma: np.ndarray | None,
    lat: np.ndarray | None,
    lon: np.ndarray | None,
) -> None:
    nc_out = tmp_io_dir / "should_not_exist.nc"
    grb_out = tmp_io_dir / "should_not_exist.grib2"

    with pytest.raises(ValueError, match="must be positive"):
        write_netcdf(nc_out, fields, sigma=sigma, lat=lat, lon=lon)
    assert not nc_out.exists(), "write_netcdf must not create a truncated file on validation error"

    with pytest.raises(ValueError, match="must be positive"):
        write_grib(grb_out, fields, sigma=sigma, lat=lat, lon=lon)
    assert not grb_out.exists()

    with pytest.raises(ValueError, match="must be positive"):
        to_xarray(fields, sigma=sigma, lat=lat, lon=lon)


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


def test_cli_convert_rejects_zero_length_netcdf(tmp_io_dir: Path) -> None:
    netCDF4 = pytest.importorskip("netCDF4")
    from openlbm.cli import main as cli_main

    zero_nc = tmp_io_dir / "zero_dim.nc"
    out_nc = tmp_io_dir / "out.nc"
    with netCDF4.Dataset(str(zero_nc), "w", format="NETCDF4") as ds:
        ds.createDimension("lat", 0)
        ds.createDimension("lon", 0)
        ds.createVariable("ps", "f8", ("lat", "lon"))

    with pytest.raises(ValueError, match="must be positive"):
        cli_main(["convert", str(zero_nc), str(out_nc)])
    assert not out_nc.exists()


def test_single_point_grid_remains_valid(tmp_io_dir: Path) -> None:
    fields = {"ps": np.array([[101325.0]], dtype=np.float64)}
    nc_path = tmp_io_dir / "single_point.nc"
    grb_path = tmp_io_dir / "single_point.grib2"

    write_netcdf(nc_path, fields, lat=np.array([0.0]), lon=np.array([120.0]))
    nc_data = read_netcdf(nc_path)
    assert nc_data["fields"]["ps"].shape == (1, 1)

    write_grib(grb_path, fields, lat=np.array([0.0]), lon=np.array([120.0]))
    grb_data = read_grib(grb_path)
    assert grb_data["fields"]["ps"].shape == (1, 1)
    np.testing.assert_allclose(grb_data["fields"]["ps"], fields["ps"], rtol=1e-5)


class _FakeEccodes:
    """Minimal _EccodesLib stub for testing read_grib metadata validation."""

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

        class _FakeLibc:
            @staticmethod
            def fopen(_path: bytes, _mode: bytes) -> int:
                return 1

            @staticmethod
            def fclose(_fp: int) -> int:
                return 0

        class _FakeLib:
            def __init__(self, outer: _FakeEccodes) -> None:
                self._outer = outer

            def codes_handle_new_from_file(self, _ctx, _fp, _prod, _err_ref) -> int:
                if self._outer._consumed:
                    return 0
                self._outer._consumed = True
                return 1

            @staticmethod
            def codes_handle_delete(_h: int) -> int:
                return 0

        self.libc = _FakeLibc()
        self.lib = _FakeLib(self)

    def is_missing(self, _h: int, key: str) -> bool:
        return key in self._missing

    def get_long(self, _h: int, key: str) -> int:
        return self._longs[key]

    def get_double(self, _h: int, key: str) -> float:
        return {
            "latitudeOfFirstGridPointInDegrees": 0.0,
            "latitudeOfLastGridPointInDegrees": 0.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 0.0,
        }[key]

    def get_double_array(self, _h: int, key: str) -> np.ndarray:
        if key == "values":
            return self._values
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

    monkeypatch.setattr(io_mod, "_get_eccodes", lambda: _FakeEccodes(longs, values, missing))

    with pytest.raises(ValueError, match=match):
        read_grib(dummy)


def _make_patched_sigma_grib2(
    tmp_io_dir: Path,
    filename: str,
    scale_factor_byte: int,
    scaled_value_bytes: bytes,
) -> Path:
    """Create a real ecCodes GRIB2 sigma-surface message with exact Section 4 octets."""
    from openlbm.io import _get_eccodes

    assert len(scaled_value_bytes) == 4
    ec = _get_eccodes()
    h = ec.lib.codes_grib_handle_new_from_samples(None, b"GRIB2")
    if not h:
        raise RuntimeError("Failed to create GRIB2 handle from samples")
    try:
        ec.set_string(h, "gridType", "regular_ll")
        ec.set_long(h, "Ni", 2)
        ec.set_long(h, "Nj", 2)
        ec.set_double(h, "latitudeOfFirstGridPointInDegrees", 10.0)
        ec.set_double(h, "latitudeOfLastGridPointInDegrees", -10.0)
        ec.set_double(h, "longitudeOfFirstGridPointInDegrees", 0.0)
        ec.set_double(h, "longitudeOfLastGridPointInDegrees", 180.0)
        ec.set_double(h, "iDirectionIncrementInDegrees", 180.0)
        ec.set_double(h, "jDirectionIncrementInDegrees", 20.0)
        ec.set_long(h, "jScansPositively", 0)
        ec.set_long(h, "discipline", 0)
        ec.set_long(h, "parameterCategory", 2)
        ec.set_long(h, "parameterNumber", 2)
        ec.set_long(h, "typeOfFirstFixedSurface", 104)
        ec.set_long(h, "scaleFactorOfFirstFixedSurface", 10)
        ec.set_long(h, "scaledValueOfFirstFixedSurface", 0x12345678)
        ec.set_long(h, "bitsPerValue", 24)
        ec.set_double_array(h, "values", np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64))
        msg = bytearray(ec.get_message_bytes(h))
    finally:
        ec.lib.codes_handle_delete(h)

    marker = bytes([104, 10, 0x12, 0x34, 0x56, 0x78])
    idx = msg.index(marker)
    assert msg.count(marker) == 1
    msg[idx + 1] = scale_factor_byte
    msg[idx + 2 : idx + 6] = scaled_value_bytes

    out_path = tmp_io_dir / filename
    out_path.write_bytes(bytes(msg))
    return out_path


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



