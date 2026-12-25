"""Small real NetCDF/xarray/GRIB scientific data-preservation regressions."""

from types import SimpleNamespace

import numpy as np
import pytest
from openlbm import DryLBM
from openlbm.io import from_xarray, read_grib, read_netcdf, to_xarray, write_grib, write_netcdf

SIG = np.array([0.9, 0.7, 0.4, 0.1])
T = (
    250.0
    + 10 * np.arange(4)[:, None, None]
    + 2 * np.arange(4)[None, :, None]
    + np.arange(8)[None, None, :]
)


@pytest.fixture
def grid():
    with DryLBM(1, 4, nlat=4, nlon=8, sigma=SIG, num_threads=1) as m:
        return m.lat.copy(), m.lon.copy()


def _dataset(grid, transposed=False):
    xr = pytest.importorskip("xarray")
    lat, lon = grid
    dims = ("lat", "sigma", "lon") if transposed else ("sigma", "lat", "lon")
    data = T.transpose(1, 0, 2) if transposed else T
    return xr.Dataset(
        {"T": (dims, data, {"units": "K"})}, coords={"sigma": SIG, "lat": lat, "lon": lon}
    )


@pytest.mark.parametrize("backend", ["netcdf", "xarray"])
def test_square_lon_lat_axes_are_not_interchangeable(tmp_path, backend):
    xr = pytest.importorskip("xarray")
    with DryLBM(2, 3, nlat=8, nlon=8, num_threads=1) as m:
        a = (
            250
            + np.arange(3)[:, None, None]
            + 2 * np.arange(8)[None, :, None]
            + np.arange(8)[None, None, :]
        )
        ds = xr.Dataset(
            {"T": (("sigma", "lon", "lat"), a.transpose(0, 2, 1), {"units": "K"})},
            coords={"sigma": m.sigma, "lat": m.lat, "lon": m.lon},
        )
    with pytest.raises(ValueError, match=r"axis mismatch"):
        if backend == "netcdf":
            path = tmp_path / "swap.nc"
            ds.to_netcdf(path)
            DryLBM.from_netcdf(path, truncation=2, num_threads=1)
        else:
            DryLBM.from_xarray(ds, truncation=2, num_threads=1)


def test_named_axis_guard_shared_with_forcing_and_cli(tmp_path):
    from openlbm.cli import main as cli_main

    xr = pytest.importorskip("xarray")
    with DryLBM(2, 3, nlat=8, nlon=8, num_threads=1) as m:
        a = np.full((3, 8, 8), 1e-5)
        ds = xr.Dataset(
            {"forcing_T": (("sigma", "lon", "lat"), a, {"units": "K s-1"})},
            coords={"sigma": m.sigma, "lat": m.lat, "lon": m.lon},
        )
        p = tmp_path / "bad.nc"
        ds.to_netcdf(p)
        with pytest.raises(ValueError, match="axis mismatch"):
            m.read_forcing(p)
    out = tmp_path / "out.nc"
    assert cli_main(["convert", str(p), str(out)]) == 1 and not out.exists()


def test_masked_payload_not_used_as_finite_temperature(grid, tmp_path):
    lat, lon = grid
    data = np.ma.array(T.copy(), mask=np.zeros(T.shape, dtype=bool))
    data.mask[0, 1, 0] = True
    with DryLBM(1, 4, nlat=4, nlon=8, sigma=SIG, num_threads=1) as m:
        with pytest.raises(ValueError, match="non-finite"):
            m.set_basic_state(T=data)
    assert np.isnan(to_xarray({"T": data}, sigma=SIG, lat=lat, lon=lon).T.values[0, 1, 0])
    p = tmp_path / "masked.nc"
    write_netcdf(p, {"T": data}, sigma=SIG, lat=lat, lon=lon)
    assert np.isnan(read_netcdf(p)["fields"]["T"][0, 1, 0])
    with pytest.raises(ValueError, match="NaN or Inf"):
        write_grib(tmp_path / "masked.grib2", {"T": data}, sigma=SIG, lat=lat, lon=lon)


@pytest.mark.parametrize("encoding", ["scaled", "unsigned"])
def test_raw_cf_encoding_requires_decode(grid, tmp_path, encoding):
    xr = pytest.importorskip("xarray")
    nc = pytest.importorskip("netCDF4")
    p = tmp_path / "packed.nc"
    if encoding == "scaled":
        _dataset(grid).to_netcdf(
            p,
            encoding={
                "T": {"dtype": "i2", "scale_factor": 0.1, "add_offset": 200.0, "_FillValue": -32768}
            },
        )
        expected = T
    else:
        lat, lon = grid
        with nc.Dataset(p, "w") as f:
            for name, values in (("sigma", SIG), ("lat", lat), ("lon", lon)):
                f.createDimension(name, len(values))
                c = f.createVariable(name, "f8", (name,))
                c[:] = values
            v = f.createVariable("T", "i1", ("sigma", "lat", "lon"), fill_value=False)
            v.set_auto_maskandscale(False)
            v.setncatts({"_Unsigned": "true", "units": "K"})
            v[:] = np.full(T.shape, -6, dtype=np.int8)
        expected = np.full(T.shape, 250.0)
    with xr.open_dataset(p) as good, xr.open_dataset(p, decode_cf=False) as raw:
        with DryLBM.from_xarray(good, truncation=1, num_threads=1) as m:
            np.testing.assert_allclose(m.get_basic_state()["T"], expected)
        with pytest.raises(ValueError, match="undecoded CF packing"):
            DryLBM.from_xarray(raw, truncation=1, num_threads=1)


def test_alt_sigma_budget_before_any_read_and_exact_cache():
    reads = []

    class Lazy:
        def __init__(self, name, arr, dims, attrs=None):
            self.name = name
            self.arr = np.asarray(arr)
            self.shape = self.arr.shape
            self.dims = dims
            self.attrs = attrs or {}

        @property
        def values(self):
            reads.append(self.name)
            return self.arr.copy()

    coords = {
        "sigma": Lazy("sigma", SIG, ("sigma",), {"units": "1"}),
        "sigma_T": Lazy("sigma_T", SIG.astype(np.float32), ("sigma_T",), {"units": "1"}),
        "lat": Lazy("lat", np.arange(4.0), ("lat",)),
        "lon": Lazy("lon", np.arange(8.0), ("lon",)),
    }
    data = {"T": Lazy("T", T, ("sigma_T", "lat", "lon"), {"units": "K"})}
    ds = SimpleNamespace(coords=coords, data_vars=data, variables={**coords, **data}, attrs={})
    cap = (4 * 4 * 8 + 4 + 4 + 8) * 8
    with pytest.raises(ValueError, match="Cumulative xarray dataset size"):
        from_xarray(ds, max_bytes=cap)
    assert reads == []
    result = from_xarray(ds, max_bytes=cap + 32)
    assert result["equivalent_sigma_fields"] == {"T"}
    assert sorted(reads) == ["T", "lat", "lon", "sigma", "sigma_T"]


@pytest.mark.parametrize("backend", ["netcdf", "xarray"])
def test_alternate_sigma_units_not_silently_ignored(grid, tmp_path, backend):
    ds = _dataset(grid)
    ds = ds.rename({"T": "u"})
    ds["u"].attrs["units"] = "m s-1"
    ds = ds.assign_coords(sigma_T=("sigma_T", SIG, {"units": "m"}))
    ds["T"] = (("sigma_T", "lat", "lon"), T, {"units": "K"})
    with pytest.raises(ValueError, match="sigma units"):
        if backend == "netcdf":
            p = tmp_path / "bad.nc"
            ds.to_netcdf(p)
            DryLBM.from_netcdf(p, truncation=1, num_threads=1)
        else:
            DryLBM.from_xarray(ds, truncation=1, num_threads=1)


def _grib(path, grid, fields, sigma=SIG):
    pytest.importorskip("eccodes")
    lat, lon = grid
    write_grib(path, fields, sigma=sigma, lat=lat, lon=lon)


def _edit_grib(src, dst, edit):
    ec = pytest.importorskip("eccodes")
    with src.open("rb") as fi, dst.open("wb") as fo:
        i = 0
        while (h := ec.codes_grib_new_from_file(fi)) is not None:
            try:
                edit(ec, h, i)
                fo.write(ec.codes_get_message(h))
                i += 1
            finally:
                ec.codes_release(h)


def test_grib_per_message_coordinates(grid, tmp_path):
    lat, lon = grid
    a, b, p = tmp_path / "a.grib2", tmp_path / "b.grib2", tmp_path / "joined.grib2"
    _grib(a, grid, {"T": T})
    _grib(b, (lat, lon + 22.5), {"u": np.zeros_like(T)})
    p.write_bytes(a.read_bytes() + b.read_bytes())
    with pytest.raises(ValueError, match="grid coordinates differ"):
        read_grib(p)


@pytest.mark.parametrize("variant", ["reverse_i", "bitmap", "mixed_time", "sigma_layer"])
def test_grib_invalid_scan_missing_times_and_layer(grid, tmp_path, variant):
    src, dst = tmp_path / "a.grib2", tmp_path / "b.grib2"
    _grib(src, grid, {"T": T})

    def edit(ec, h, i):
        if variant == "reverse_i":
            ec.codes_set_long(h, "iScansNegatively", 1)
            ec.codes_set_double(h, "longitudeOfFirstGridPointInDegrees", 315.0)
            ec.codes_set_double(h, "longitudeOfLastGridPointInDegrees", 0.0)
        elif variant == "bitmap" and i == 0:
            a = ec.codes_get_values(h).copy()
            ec.codes_set_long(h, "bitmapPresent", 1)
            a[0] = ec.codes_get_double(h, "missingValue")
            ec.codes_set_values(h, a)
            assert ec.codes_get_long(h, "numberOfMissing") == 1
        elif variant == "mixed_time":
            ec.codes_set_long(h, "dataDate", 20240101 if i == 0 else 20240102)
        elif variant == "sigma_layer":
            ec.codes_set_long(h, "typeOfSecondFixedSurface", 104)
            ec.codes_set_long(h, "scaleFactorOfSecondFixedSurface", 8)
            ec.codes_set_long(h, "scaledValueOfSecondFixedSurface", 95000000)

    _edit_grib(src, dst, edit)
    if variant == "sigma_layer":
        with pytest.raises(ValueError, match="sigma_layer"):
            DryLBM.from_grib(dst, truncation=1, num_threads=1)
    else:
        expected = {"reverse_i": "scan order", "bitmap": "missing", "mixed_time": "snapshot times"}[
            variant
        ]
        with pytest.raises(ValueError, match=expected):
            read_grib(dst)


def test_grib_selected_fields_same_grid_different_times(grid, tmp_path):
    a, b, _p = tmp_path / "a.grib2", tmp_path / "b.grib2", tmp_path / "joined.grib2"
    _grib(a, grid, {"T": T, "u": np.zeros_like(T)})

    def edit(ec, h, i):
        ec.codes_set_long(h, "dataDate", 20240101 if i < 4 else 20240102)

    _edit_grib(a, b, edit)
    with pytest.raises(ValueError, match="snapshot times"):
        DryLBM.from_grib(b, truncation=1, num_threads=1)


@pytest.mark.parametrize("surface", [101, 103])
def test_non_ground_pressure_not_used_as_surface_pressure(grid, tmp_path, surface):
    a, b = tmp_path / "a.grib2", tmp_path / "b.grib2"
    _grib(a, grid, {"ps": np.full((4, 8), 100000.0)})

    def edit(ec, h, i):
        ec.codes_set_long(h, "typeOfFirstFixedSurface", surface)

    _edit_grib(a, b, edit)
    assert "ps" not in read_grib(b)["fields"]
    with pytest.raises(ValueError, match="No recognized"):
        DryLBM.from_grib(b, truncation=1, num_threads=1)


@pytest.mark.parametrize("bad", ["lat", "lon", "reverse_lon", "thin_sigma"])
def test_grib_writer_rejects_unrepresentable_coordinates(grid, tmp_path, bad):
    lat, lon = grid
    sig = SIG
    if bad == "lat":
        lat = np.array([60.0, 25.0, -20.0, -60.0])
    elif bad == "lon":
        lon = lon.copy()
        lon[2] += 5.0
    elif bad == "reverse_lon":
        lon = lon[::-1]
    else:
        sig = np.array([0.700000000001, 0.7, 0.2, 0.05])
    p = tmp_path / "bad.grib2"
    with pytest.raises(ValueError, match=r"latitude|longitude|sigma"):
        write_grib(p, {"T": T}, sigma=sig, lat=lat, lon=lon)
    assert not p.exists()
