"""Tests for memory, dimension, thread, preconditioner, and GMRES bounds."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from unittest import mock

import netCDF4
import numpy as np
import pytest
from conftest import resolve_openlbm_cli, run_rlimit_as_subprocess
from openlbm import DryLBM, read_grib, read_netcdf, write_grib, write_netcdf
from openlbm.core import _SIZE_T_MAX, OpenLBMConfig, OpenLBMLib, get_lib
from openlbm.io import _eccodes_checked_array, from_xarray
from openlbm.model import MAX_NLEV, MAX_TRUNCATION


def _create_compressed_bomb_nc(path: Path, shape: tuple[int, ...] = (64, 1024, 2048)) -> Path:
    """Create a tiny zlib-compressed NetCDF4 file whose uncompressed float64 size is 1.00 GiB."""
    with netCDF4.Dataset(str(path), "w", format="NETCDF4") as ds:
        for idx, dim_size in enumerate(shape):
            ds.createDimension(f"d{idx}", dim_size)
        var = ds.createVariable(
            "u",
            "f8",
            tuple(f"d{i}" for i in range(len(shape))),
            zlib=True,
            complevel=9,
            fill_value=0.0,
        )
        # Touch a single element so the file is valid and tiny on disk
        var[(0,) * len(shape)] = 1.0
    return path


def _create_highres_basic_state_nc(
    path: Path,
    *,
    nlev: int = 20,
    nlat: int = 256,
    nlon: int = 512,
) -> Path:
    """Create a compressed basic-state NetCDF4 file with nlat=256, nlon=512, nlev=20 (auto T=170)."""
    mu, _ = np.polynomial.legendre.leggauss(nlat)
    lat = np.rad2deg(np.arcsin(mu))
    lon = np.linspace(0.0, 360.0 * (1.0 - 1.0 / nlon), nlon, dtype=np.float64)
    sigma = np.linspace(0.95, 0.05, nlev, dtype=np.float64)

    with netCDF4.Dataset(str(path), "w", format="NETCDF4") as ds:
        ds.createDimension("sigma", nlev)
        ds.createDimension("lat", nlat)
        ds.createDimension("lon", nlon)

        v_sig = ds.createVariable("sigma", "f8", ("sigma",))
        v_lat = ds.createVariable("lat", "f8", ("lat",))
        v_lon = ds.createVariable("lon", "f8", ("lon",))
        v_sig[:] = sigma
        v_lat[:] = lat
        v_lon[:] = lon

        # Non-zero zonal wind triggers the zonal-advection / Schur preconditioner path
        v_u = ds.createVariable("u", "f8", ("sigma", "lat", "lon"), zlib=True, complevel=9)
        v_v = ds.createVariable("v", "f8", ("sigma", "lat", "lon"), zlib=True, complevel=9)
        v_T = ds.createVariable("T", "f8", ("sigma", "lat", "lon"), zlib=True, complevel=9)
        v_ps = ds.createVariable("ps", "f8", ("lat", "lon"), zlib=True, complevel=9)
        v_u[:] = 10.0
        v_v[:] = 0.0
        v_T[:] = 250.0
        v_ps[:] = 101325.0
    return path


def _make_lazy_xarray_var_factory(
    reads: list[str],
    *,
    dtype: object = np.float64,
):
    """Build a factory for lazy xarray.Variable instances backed by a tracking BackendArray."""
    import xarray as xr
    from xarray.backends import BackendArray
    from xarray.core import indexing

    class _TrackingLazyArray(BackendArray):
        def __init__(self, name: str, data: np.ndarray) -> None:
            self._name = name
            self._data = np.asarray(data) if dtype is None else np.asarray(data, dtype=dtype)
            self.shape = self._data.shape
            self.dtype = self._data.dtype

        def _raw_indexing_method(self, key):
            reads.append(self._name)
            return self._data[key]

        def __getitem__(self, key: indexing.ExplicitIndexer):
            return indexing.explicit_indexing_adapter(
                key,
                self.shape,
                indexing.IndexingSupport.BASIC,
                self._raw_indexing_method,
            )

    def _lazy_var(
        name: str,
        dims: tuple[str, ...],
        arr: np.ndarray,
        attrs: dict[str, str] | None = None,
    ):
        return xr.Variable(
            dims,
            indexing.LazilyIndexedArray(_TrackingLazyArray(name, arr)),
            attrs=attrs or {},
        )

    return _lazy_var


class _NetCDFDatasetSpy:
    """Spy wrapper around netCDF4.Dataset that records variable reads and dataset opens."""

    def __init__(self, real_dataset_cls: type[netCDF4.Dataset] | None = None) -> None:
        self._real_dataset_cls = netCDF4.Dataset if real_dataset_cls is None else real_dataset_cls
        self.reads: list[str] = []
        self.open_count: int = 0
        spy = self

        class _SpyVar:
            def __init__(self, name: str, inner: object) -> None:
                self._name = name
                self._inner = inner

            def __getattr__(self, item: str):
                return getattr(self._inner, item)

            def __getitem__(self, item):
                spy.reads.append(self._name)
                return self._inner[item]

        class _SpyDataset:
            def __init__(self, *args, **kwargs) -> None:
                spy.open_count += 1
                self._inner = spy._real_dataset_cls(*args, **kwargs)
                self.variables = {k: _SpyVar(k, v) for k, v in self._inner.variables.items()}

            def __getattr__(self, item: str):
                return getattr(self._inner, item)

            def __enter__(self):
                self._inner.__enter__()
                return self

            def __exit__(self, *args):
                return self._inner.__exit__(*args)

        self.dataset_cls = _SpyDataset

    def reset(self) -> None:
        self.reads.clear()
        self.open_count = 0


def test_read_netcdf_rejects_oversized_variable_before_allocation(tmp_path: Path) -> None:
    bomb = _create_compressed_bomb_nc(tmp_path / "bomb.nc", shape=(64, 1024, 2048))
    assert bomb.stat().st_size < 5 * 1024 * 1024  # tiny compressed file

    with pytest.raises(ValueError, match="exceeding max_bytes"):
        read_netcdf(bomb)


def test_read_netcdf_rejects_cumulative_size_and_supports_override(tmp_path: Path) -> None:
    nc_path = tmp_path / "multi.nc"
    sigma = np.linspace(0.95, 0.05, 5, dtype=np.float64)
    lat = np.linspace(-80.0, 80.0, 16, dtype=np.float64)
    lon = np.linspace(0.0, 360.0 * (1.0 - 1.0 / 32), 32, dtype=np.float64)
    # Each 3D field is 5 * 16 * 32 * 8 = 20,480 bytes
    fields = {
        "u": np.ones((5, 16, 32), dtype=np.float64),
        "v": np.ones((5, 16, 32), dtype=np.float64),
        "T": np.full((5, 16, 32), 250.0, dtype=np.float64),
    }
    write_netcdf(nc_path, fields, sigma=sigma, lat=lat, lon=lon)

    # Single variable (20,480 B) fits in 30,000 B, but cumulative 3 variables (61,440 B) do not
    with pytest.raises(ValueError, match="Cumulative NetCDF dataset size"):
        read_netcdf(nc_path, max_bytes=30_000)

    # Raising max_bytes explicitly succeeds
    data = read_netcdf(nc_path, max_bytes=128_000)
    assert set(data["fields"]) == {"u", "v", "T"}

    # max_bytes=None disables the cap
    data_unbounded = read_netcdf(nc_path, max_bytes=None)
    assert set(data_unbounded["fields"]) == {"u", "v", "T"}

    with pytest.raises(ValueError, match="max_bytes must be a positive integer"):
        read_netcdf(nc_path, max_bytes=0)


def test_cli_convert_rejects_netcdf_bomb(tmp_path: Path) -> None:
    bomb = _create_compressed_bomb_nc(tmp_path / "bomb.nc", shape=(64, 1024, 2048))
    out = tmp_path / "bomb_out.nc"
    cli = resolve_openlbm_cli()

    proc = subprocess.run(
        [*cli, "convert", str(bomb), str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "openlbm: error:" in proc.stderr
    assert "max_bytes" in proc.stderr
    assert "MemoryError" not in proc.stderr
    assert not out.exists()


def test_eccodes_checked_array_rejects_oversized_before_decode() -> None:
    class _FakeEccodesSizeOnly:
        def __init__(self, reported_size: int) -> None:
            self.reported_size = reported_size
            self.get_values_called = False
            self.get_double_array_called = False

        def codes_get_size(self, _h, _key) -> int:
            return self.reported_size

        def codes_get_values(self, _h) -> np.ndarray:
            self.get_values_called = True
            return np.zeros(0, dtype=np.float64)

        def codes_get_double_array(self, _h, _key) -> np.ndarray:
            self.get_double_array_called = True
            return np.zeros(0, dtype=np.float64)

    # 100M doubles = 800 MB > 512 MiB default
    fake_ec = _FakeEccodesSizeOnly(100_000_000)
    with pytest.raises(ValueError, match="exceeding max_bytes"):
        _eccodes_checked_array(fake_ec, 1, "values")
    assert not fake_ec.get_values_called

    # Respects custom max_bytes for coordinate double arrays
    fake_ec_small = _FakeEccodesSizeOnly(1000)  # 8,000 bytes
    with pytest.raises(ValueError, match="exceeding max_bytes"):
        _eccodes_checked_array(fake_ec_small, 1, "distinctLatitudes", max_bytes=4096)
    assert not fake_ec_small.get_double_array_called

    # Negative reported size rejected before decode
    fake_ec_neg = _FakeEccodesSizeOnly(-4)
    with pytest.raises(ValueError, match="negative size"):
        _eccodes_checked_array(fake_ec_neg, 1, "values")
    assert not fake_ec_neg.get_values_called


def test_read_grib_rejects_invalid_dims_oversized_and_cumulative(tmp_path: Path) -> None:
    dummy_grib = tmp_path / "dummy.grib2"
    dummy_grib.write_bytes(b"GRIB")

    class _FakeEccodes:
        CodesInternalError = RuntimeError

        def __init__(self, messages: list[dict]) -> None:
            self._messages = list(messages)
            self._idx = 0
            self.alloc_calls = 0
            self.released: list[int] = []

        def codes_grib_new_from_file(self, _fin) -> int | None:
            if self._idx >= len(self._messages):
                return None
            self._idx += 1
            return self._idx

        def codes_release(self, h: int) -> None:
            self.released.append(h)

        def _msg(self, h: int) -> dict:
            return self._messages[h - 1]

        def codes_is_missing(self, h: int, key: str) -> bool:
            return key not in self._msg(h)

        def codes_get_long(self, h: int, key: str) -> int:
            m = self._msg(h)
            if key not in m:
                raise RuntimeError(f"missing {key}")
            return m[key]

        def codes_get_double(self, h: int, key: str) -> float:
            return float(self._msg(h)[key])

        def codes_get_string(self, h: int, key: str) -> str:
            return str(self._msg(h).get(key, "regular_ll" if key == "gridType" else "u"))

        def codes_get_size(self, h: int, key: str) -> int:
            m = self._msg(h)
            if key == "values":
                return int(m.get("_values_size", m["Ni"] * m["Nj"]))
            raise RuntimeError("no distinct coords")

        def codes_get_values(self, h: int) -> np.ndarray:
            m = self._msg(h)
            self.alloc_calls += 1
            return np.zeros(m["Ni"] * m["Nj"], dtype=np.float64)

        def codes_get_double_array(self, h: int, key: str) -> np.ndarray:
            raise RuntimeError("no distinct coords")

    # 1. Negative Ni rejected before codes_get_values
    ec_neg = _FakeEccodes(
        [
            {
                "edition": 2,
                "discipline": 0,
                "parameterCategory": 2,
                "parameterNumber": 2,
                "Ni": -10,
                "Nj": 16,
            }
        ]
    )
    with mock.patch("openlbm.io._import_eccodes", return_value=ec_neg):
        with pytest.raises(ValueError, match="invalid grid dimensions"):
            read_grib(dummy_grib)
    assert ec_neg.alloc_calls == 0
    assert ec_neg.released == [1]

    # 2. Single oversized Ni*Nj rejected before codes_get_values
    ec_big = _FakeEccodes(
        [
            {
                "edition": 2,
                "discipline": 0,
                "parameterCategory": 2,
                "parameterNumber": 2,
                "Ni": 32768,
                "Nj": 32768,
            }
        ]
    )
    with mock.patch("openlbm.io._import_eccodes", return_value=ec_big):
        with pytest.raises(ValueError, match="exceeding max_bytes"):
            read_grib(dummy_grib)
    assert ec_big.alloc_calls == 0
    assert ec_big.released == [1]

    # 3. Mismatched oversized codes_get_size("values") rejected before codes_get_values
    ec_sz = _FakeEccodes(
        [
            {
                "edition": 2,
                "discipline": 0,
                "parameterCategory": 2,
                "parameterNumber": 2,
                "Ni": 4,
                "Nj": 4,
                "_values_size": 100_000_000,
            }
        ]
    )
    with mock.patch("openlbm.io._import_eccodes", return_value=ec_sz):
        with pytest.raises(ValueError, match="exceeding max_bytes"):
            read_grib(dummy_grib)
    assert ec_sz.alloc_calls == 0
    assert ec_sz.released == [1]

    # 4. Cumulative bytes across messages (including 384 B of lat/lon coordinates)
    #    rejected before allocating the overflowing message
    msg_ok = {
        "edition": 2,
        "discipline": 0,
        "parameterCategory": 2,
        "parameterNumber": 2,
        "Ni": 32,
        "Nj": 16,  # 512 * 8 = 4096 bytes; coords = (16 + 32) * 8 = 384 bytes
        "jScansPositively": 0,
        "latitudeOfFirstGridPointInDegrees": 80.0,
        "latitudeOfLastGridPointInDegrees": -80.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 350.0,
        "typeOfFirstFixedSurface": 1,
    }
    ec_cum = _FakeEccodes([msg_ok, msg_ok, msg_ok])
    with mock.patch("openlbm.io._import_eccodes", return_value=ec_cum):
        with pytest.raises(ValueError, match="Cumulative GRIB dataset size"):
            read_grib(dummy_grib, max_bytes=8192 + 384)
    assert ec_cum.alloc_calls == 2  # 3rd message rejected before allocation
    assert ec_cum.released == [1, 2, 3]

    # 5. max_messages cap enforced
    ec_cnt = _FakeEccodes([msg_ok, msg_ok, msg_ok])
    with mock.patch("openlbm.io._import_eccodes", return_value=ec_cnt):
        with pytest.raises(ValueError, match="max_messages"):
            read_grib(dummy_grib, max_messages=2)
    assert ec_cnt.released == [1, 2, 3]


def test_read_grib_real_roundtrip_coordinate_byte_boundaries(tmp_path: Path) -> None:
    """Verify real GRIB2 round-trip enforces max_bytes consistently across values + coordinates."""
    # 8x16 surface field: 8*16*8 = 1,024 B of values + (8 + 16)*8 = 192 B of lat/lon = 1,216 B
    nlat, nlon = 8, 16
    lat = np.linspace(78.75, -78.75, nlat, dtype=np.float64)
    lon = np.linspace(0.0, 360.0 * (1.0 - 1.0 / nlon), nlon, dtype=np.float64)
    ps = np.full((nlat, nlon), 101325.0, dtype=np.float64)

    grib_2d = tmp_path / "surface_8x16.grib2"
    write_grib(grib_2d, {"ps": ps}, lat=lat, lon=lon)

    for cap in (1024, 1152, 1215):
        with pytest.raises(ValueError, match="Cumulative GRIB dataset size"):
            read_grib(grib_2d, max_bytes=cap)

    data_2d = read_grib(grib_2d, max_bytes=1216)
    assert data_2d["fields"]["ps"].shape == (nlat, nlon)
    np.testing.assert_allclose(data_2d["fields"]["ps"], ps, atol=1e-4)
    np.testing.assert_allclose(data_2d["lat"], lat, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(data_2d["lon"], lon, rtol=1e-4, atol=1e-3)

    # 3D field (2x8x16): 2,048 B values + 192 B lat/lon + 16 B var_sigma["u"] + 16 B sigma = 2,272 B
    sigma = np.array([0.85, 0.25], dtype=np.float64)
    u = np.full((2, nlat, nlon), 12.5, dtype=np.float64)
    grib_3d = tmp_path / "upper_2x8x16.grib2"
    write_grib(grib_3d, {"u": u}, sigma=sigma, lat=lat, lon=lon)

    for cap in (2255, 2256, 2271):
        with pytest.raises(ValueError, match="Cumulative GRIB dataset size"):
            read_grib(grib_3d, max_bytes=cap)

    data_3d = read_grib(grib_3d, max_bytes=2272)
    assert data_3d["fields"]["u"].shape == (2, nlat, nlon)
    np.testing.assert_allclose(data_3d["fields"]["u"], u, atol=1e-4)
    np.testing.assert_allclose(data_3d["sigma"], sigma, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(data_3d["var_sigma"]["u"], sigma, rtol=1e-5, atol=1e-6)

    # Multi-variable shared-sigma (2 fields x 2x8x16):
    # 4,096 B values + 192 B lat/lon + 16 B var_sigma["u"] + 16 B var_sigma["T"] + 16 B sigma = 4,336 B
    T = np.full((2, nlat, nlon), 255.0, dtype=np.float64)
    grib_shared = tmp_path / "shared_sigma_2x8x16.grib2"
    write_grib(grib_shared, {"u": u, "T": T}, sigma=sigma, lat=lat, lon=lon)
    with pytest.raises(ValueError, match="Cumulative GRIB dataset size"):
        read_grib(grib_shared, max_bytes=4335)
    data_shared = read_grib(grib_shared, max_bytes=4336)
    np.testing.assert_allclose(data_shared["sigma"], sigma, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(data_shared["var_sigma"]["u"], sigma, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(data_shared["var_sigma"]["T"], sigma, rtol=1e-5, atol=1e-6)

    # Mixed-level GRIB2: u on 2 sigma levels, T on 3 sigma levels (distinct -> global sigma=None),
    # and v on 2 isobaric levels (global levels populated):
    # 7,168 B values + 192 B lat/lon + 16 B var_sigma["u"] + 24 B var_sigma["T"] + 16 B levels = 7,416 B
    eccodes = pytest.importorskip("eccodes")
    sigma_u = np.array([0.85, 0.25], dtype=np.float64)
    sigma_t = np.array([0.9, 0.5, 0.1], dtype=np.float64)
    press_v = np.array([850.0, 500.0], dtype=np.float64)
    grib_u = tmp_path / "part_u.grib2"
    grib_t = tmp_path / "part_t.grib2"
    write_grib(grib_u, {"u": u}, sigma=sigma_u, lat=lat, lon=lon)
    write_grib(
        grib_t,
        {"T": np.full((3, nlat, nlon), 250.0, dtype=np.float64)},
        sigma=sigma_t,
        lat=lat,
        lon=lon,
    )
    grib_mixed = tmp_path / "mixed_levels.grib2"
    raw_bytes = grib_u.read_bytes() + grib_t.read_bytes()
    with open(grib_mixed, "wb") as fout:
        fout.write(raw_bytes)
        for p_hpa in press_v:
            h = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
            try:
                eccodes.codes_set_long(h, "Ni", nlon)
                eccodes.codes_set_long(h, "Nj", nlat)
                eccodes.codes_set_double(h, "latitudeOfFirstGridPointInDegrees", float(lat[0]))
                eccodes.codes_set_double(h, "latitudeOfLastGridPointInDegrees", float(lat[-1]))
                eccodes.codes_set_double(h, "longitudeOfFirstGridPointInDegrees", float(lon[0]))
                eccodes.codes_set_double(h, "longitudeOfLastGridPointInDegrees", float(lon[-1]))
                eccodes.codes_set_double(
                    h, "iDirectionIncrementInDegrees", float(abs(lon[1] - lon[0]))
                )
                eccodes.codes_set_double(
                    h, "jDirectionIncrementInDegrees", float(abs(lat[1] - lat[0]))
                )
                eccodes.codes_set_long(h, "jScansPositively", 0)
                eccodes.codes_set_long(h, "discipline", 0)
                eccodes.codes_set_long(h, "parameterCategory", 2)
                eccodes.codes_set_long(h, "parameterNumber", 3)  # v
                eccodes.codes_set_long(h, "typeOfFirstFixedSurface", 100)  # isobaric
                eccodes.codes_set_long(h, "level", int(p_hpa))
                eccodes.codes_set_long(h, "bitsPerValue", 16)
                eccodes.codes_set_values(h, np.full(nlat * nlon, 3.0, dtype=np.float64))
                fout.write(eccodes.codes_get_message(h))
            finally:
                eccodes.codes_release(h)

    with pytest.raises(ValueError, match="Cumulative GRIB dataset size"):
        read_grib(grib_mixed, max_bytes=7415)

    data_mixed = read_grib(grib_mixed, max_bytes=7416)
    assert data_mixed["sigma"] is None
    assert data_mixed["attrs"]["vertical_coord_type"] == "mixed"
    assert data_mixed["vertical_coord_type_derived"] is True
    assert data_mixed["var_vertical_coord_types"] == {"v": "isobaric"}
    np.testing.assert_allclose(data_mixed["var_sigma"]["u"], sigma_u, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(data_mixed["var_sigma"]["T"], sigma_t, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(data_mixed["levels"], press_v, rtol=1e-5, atol=1e-6)


def test_openlbm_config_v010_abi_and_precond_budget_setter() -> None:
    """Verify v0.1.0 OpenLBMConfig ABI is preserved and precond budget uses setter/getter."""
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(OpenLBMConfig) == 128

    # Passing precond_max_bytes through DryLBM uses lazily bound openlbm_set_precond_max_bytes
    with DryLBM(truncation=21, nlev=10, num_threads=1, precond_max_bytes=1_000_000) as m:
        assert m._core.get_precond_max_bytes(m._handle) == 1_000_000

        # Non-resting basic state defers preconditioner build until first steady solve
        u = np.full((m.nlev, m.nlat, m.nlon), 10.0, dtype=np.float64)
        m.set_basic_state(u=u)
        mem_cold = m.memory_bytes

        # Updating budget while cold updates the stored limit without building tables
        assert m._core.set_precond_max_bytes(m._handle, 2_000_000) == 0
        assert m._core.get_precond_max_bytes(m._handle) == 2_000_000
        assert m.memory_bytes == mem_cold

        # Restore tight budget while cold, then warm the preconditioner with a 1-iter solve
        assert m._core.set_precond_max_bytes(m._handle, 1_000_000) == 0
        assert m._core.get_precond_max_bytes(m._handle) == 1_000_000
        assert m.memory_bytes == mem_cold
        f_warm = np.zeros(m.state_size, dtype=np.float64)
        f_warm[0] = 1e-5
        m.solve_steady_spec(f_warm, max_iter=1)
        mem_tight = m.memory_bytes
        assert mem_tight > mem_cold

        # Resetting to 0 restores the 1 GiB default and rebuilds the warm preconditioner
        assert m._core.set_precond_max_bytes(m._handle, 0) == 0
        assert m._core.get_precond_max_bytes(m._handle) == (1 << 30)
        mem_default = m.memory_bytes
        assert mem_default > mem_tight

        # Shrinking back down releases preconditioner memory
        assert m._core.set_precond_max_bytes(m._handle, 1_000_000) == 0
        assert m.memory_bytes <= mem_tight + 4096

    with pytest.raises(ValueError, match="precond_max_bytes must be a positive integer"):
        DryLBM(truncation=21, nlev=10, precond_max_bytes=0)


def test_v010_native_library_lazy_precond_binding() -> None:
    """Verify Python wrapper works with a v0.1.0 native lib lacking precond_max_bytes symbols."""
    real_core = get_lib()
    real_cdll = ctypes.CDLL(str(real_core.path))
    destroyed_handles: list[int] = []

    class _V010CDLLProxy:
        """Proxy around a real CDLL that hides post-v0.1.0 precond_max_bytes symbols."""

        def __getattr__(self, name: str):
            if name in ("openlbm_set_precond_max_bytes", "openlbm_get_precond_max_bytes"):
                raise AttributeError(f"undefined symbol: {name}")
            if name == "openlbm_destroy":
                real_destroy = getattr(real_cdll, name)
                real_destroy.argtypes = [ctypes.c_void_p]
                real_destroy.restype = None

                def _tracked_destroy(handle):
                    destroyed_handles.append(int(handle))
                    return real_destroy(ctypes.c_void_p(handle))

                return _tracked_destroy
            return getattr(real_cdll, name)

    with mock.patch("openlbm.core.ctypes.CDLL", return_value=_V010CDLLProxy()):
        v010_core = OpenLBMLib(real_core.path)

    with mock.patch("openlbm.model.get_lib", return_value=v010_core):
        # Default construction (no custom budget) succeeds cleanly against v0.1.0 library
        with DryLBM(truncation=10, nlev=5, num_threads=1) as m:
            assert m.truncation == 10
            assert m.nlev == 5

        # Requesting a custom precond_max_bytes fails with a clear RuntimeError and cleans up handle
        destroyed_before = len(destroyed_handles)
        with pytest.raises(RuntimeError, match="openlbm_set_precond_max_bytes"):
            DryLBM(truncation=10, nlev=5, num_threads=1, precond_max_bytes=1_000_000)
        assert len(destroyed_handles) == destroyed_before + 1


def test_openlbm_create_preflight_nlev_boundary_before_profile_copy() -> None:
    """Small boundary-only test: openlbm_create rejects nlev=MAX_NLEV+1 before copying profiles."""
    lib = get_lib().lib
    one_elem = np.array([0.5], dtype=np.float64)
    ptr = one_elem.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    cfg = OpenLBMConfig()
    lib.openlbm_default_config(ctypes.byref(cfg), 1, MAX_NLEV + 1)
    cfg.sigma = ptr
    cfg.rayleigh_vor = ptr
    cfg.rayleigh_div = ptr
    cfg.newtonian_T = ptr
    assert not lib.openlbm_create(ctypes.byref(cfg))

    cfg_t = OpenLBMConfig()
    lib.openlbm_default_config(ctypes.byref(cfg_t), MAX_TRUNCATION + 1, 1)
    assert not lib.openlbm_create(ctypes.byref(cfg_t))


def test_thread_count_clamped_for_excessive_num_threads() -> None:
    with DryLBM(truncation=21, nlev=20, num_threads=1) as m1:
        mem_1 = m1.memory_bytes

    with DryLBM(truncation=21, nlev=20, num_threads=20000) as m_huge:
        mem_huge = m_huge.memory_bytes

    # Clamped scratch memory must stay well below 25 MiB (vs ~459 MiB unclamped)
    assert mem_huge < 25 * 1024 * 1024, (
        f"Excessive memory with num_threads=20000: {mem_huge / (1024**2):.2f} MiB "
        f"(single-thread baseline: {mem_1 / (1024**2):.2f} MiB)"
    )

    # Negative num_threads rejected by Python validation and C ABI
    with pytest.raises(ValueError, match="num_threads"):
        DryLBM(truncation=21, nlev=20, num_threads=-1)
    lib = get_lib().lib
    cfg_neg = OpenLBMConfig()
    lib.openlbm_default_config(ctypes.byref(cfg_neg), 21, 20)
    cfg_neg.num_threads = -1
    assert not lib.openlbm_create(ctypes.byref(cfg_neg))


def test_cli_info_clamps_extreme_threads() -> None:
    cli = resolve_openlbm_cli()
    proc = subprocess.run(
        [*cli, "info", "-T", "21", "-L", "20", "-j", "20000"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"openlbm info failed: {proc.stderr}"
    # Parse "mem=X.XX MB" from output
    import re

    m = re.search(r"mem=([0-9.]+)\s*MB", proc.stdout)
    assert m is not None, f"Unexpected info output: {proc.stdout}"
    mem_mb = float(m.group(1))
    assert mem_mb < 25.0, f"openlbm info -j 20000 allocated too much memory: {mem_mb:.2f} MB"


def test_grid_dimension_upper_bounds_and_highres_basic_state(tmp_path: Path) -> None:
    # Python & C++ preflight reject truncation / nlev above MAX_TRUNCATION / MAX_NLEV
    with pytest.raises(ValueError, match="truncation"):
        DryLBM(truncation=1000, nlev=20)
    with pytest.raises(ValueError, match="nlev"):
        DryLBM(truncation=21, nlev=1000)

    # High-resolution basic-state file (nlat=256, nlon=512, nlev=20 -> auto T=170)
    nc_path = _create_highres_basic_state_nc(tmp_path / "schur_basic_state.nc")

    # Default max_truncation=128 rejects T=170 cleanly with ValueError
    with pytest.raises(ValueError, match="exceeds max_truncation"):
        DryLBM.from_netcdf(nc_path, num_threads=1)

    # Explicitly raising max_truncation=256 exercises the C++ preconditioner budget cap
    # without hitting std::bad_alloc (previously tried to allocate ~5.83 GiB for schur_lu_)
    # for the default budget (1 GiB) and for an explicit smaller one. All other buffers of the
    # handle together stay below 768 MiB.
    for budget, threads in ((None, 4), (256 << 20, 1)):
        with DryLBM.from_netcdf(
            nc_path, num_threads=threads, max_truncation=256, precond_max_bytes=budget
        ) as model:
            assert model.truncation == 170
            assert model.nlev == 20
            mem_cold = model.memory_bytes
            f_warm = np.zeros(model.state_size, dtype=np.float64)
            f_warm[0] = 1e-5
            model.solve_steady_spec(f_warm, max_iter=1)
            assert model.memory_bytes > mem_cold
            assert model.memory_bytes < (budget or (1 << 30)) + (768 << 20)


def test_gmres_large_restart_stays_bounded_and_matches_normal_solution() -> None:
    with DryLBM(truncation=10, nlev=5, num_threads=1) as model:
        forcing_T = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        forcing_T[2, model.nlat // 2, model.nlon // 2] = 1e-4

        res_normal = model.solve_steady(
            forcing_T=forcing_T, tol=1e-8, max_iter=100, restart=30, solver="gmres"
        )
        res_huge_restart = model.solve_steady(
            forcing_T=forcing_T, tol=1e-8, max_iter=100, restart=100_000, solver="gmres"
        )
        assert res_normal["info"].converged
        assert res_huge_restart["info"].converged
        np.testing.assert_allclose(res_huge_restart["T"], res_normal["T"], rtol=1e-6, atol=1e-8)


def test_gmres_lowmem_float32_basis_outer_fp64_refinement_converges_to_1e9_and_1e12() -> None:
    """Opt-in low-memory GMRES (float32 V + outer FP64 refresh) reaches tol=1e-9 and 1e-12
    cleanly and agrees with default FP64-basis GMRES."""
    with DryLBM(truncation=10, nlev=5, num_threads=2) as model:
        lat_rad = np.deg2rad(model.lat)
        lon_rad = np.deg2rad(model.lon)
        forcing_T = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        forcing_T[2, :, :] = 1e-5 * np.cos(lat_rad)[:, None] * np.cos(lon_rad)[None, :]

        # Resting state (exact FP64 single-column fast path)
        model.set_basic_state_rest()
        for tol in (1e-9, 1e-12):
            res = model.solve_steady(
                forcing_T=forcing_T,
                tol=tol,
                max_iter=100,
                restart=20,
                solver="gmres_lowmem",
                residual_norm="energy_scaled",
            )
            assert res["info"].pinned_converged, res["info"]
            assert res["info"].pinned_rel_residual <= tol
            assert res["info"].iterations == 1

        # Zonal jet basic state (float32 V + outer FP64 refinement)
        u_zonal = np.broadcast_to(
            (20.0 * np.sin(2.0 * lat_rad) ** 2)[None, :, None],
            (model.nlev, model.nlat, model.nlon),
        ).copy()
        model.set_basic_state(u=u_zonal)
        for tol in (1e-9, 1e-12):
            res_lm = model.solve_steady(
                forcing_T=forcing_T,
                tol=tol,
                max_iter=200,
                restart=30,
                solver="gmres_lowmem",
                residual_norm="energy_scaled",
            )
            res_fp64 = model.solve_steady(
                forcing_T=forcing_T,
                tol=tol,
                max_iter=200,
                restart=30,
                solver="gmres",
                residual_norm="energy_scaled",
            )
            assert res_lm["info"].pinned_converged, res_lm["info"]
            assert res_lm["info"].pinned_rel_residual <= tol
            assert res_fp64["info"].pinned_converged, res_fp64["info"]
            np.testing.assert_allclose(res_lm["T"], res_fp64["T"], rtol=1e-7, atol=1e-10)

        # 3D basic state (zonal jet + planetary wave)
        u_3d = u_zonal + (
            4.0 * np.cos(lat_rad)[None, :, None] * np.cos(2.0 * lon_rad)[None, None, :]
        )
        v_3d = np.broadcast_to(
            (2.0 * np.cos(lat_rad)[:, None] * np.sin(2.0 * lon_rad)[None, :])[None, :, :],
            (model.nlev, model.nlat, model.nlon),
        ).copy()
        model.set_basic_state(u=u_3d, v=v_3d)
        for tol in (1e-9, 1e-12):
            res_lm = model.solve_steady(
                forcing_T=forcing_T,
                tol=tol,
                max_iter=300,
                restart=30,
                solver="gmres_lowmem",
                residual_norm="energy_scaled",
            )
            res_fp64 = model.solve_steady(
                forcing_T=forcing_T,
                tol=tol,
                max_iter=300,
                restart=30,
                solver="gmres",
                residual_norm="energy_scaled",
            )
            assert res_lm["info"].pinned_converged, res_lm["info"]
            assert res_lm["info"].pinned_rel_residual <= tol
            assert res_fp64["info"].pinned_converged, res_fp64["info"]
            np.testing.assert_allclose(res_lm["T"], res_fp64["T"], rtol=1e-7, atol=1e-10)

        # Default solver="gmres" preserves single-cycle FP64 convergence under its exact
        # double-precision iteration budget (no forced float32 refresh restart).
        from openlbm import SolverType

        res_tight_fp64 = model.solve_steady(
            forcing_T=forcing_T,
            tol=1e-12,
            max_iter=res_fp64["info"].iterations,
            restart=30,
            solver=SolverType.GMRES,
            residual_norm="energy_scaled",
        )
        assert res_tight_fp64["info"].pinned_converged, res_tight_fp64["info"]
        assert res_tight_fp64["info"].pinned_rel_residual <= 1e-12

        # Enum form SolverType.GMRES_LOWMEM also works and agrees with string form
        res_enum_lm = model.solve_steady(
            forcing_T=forcing_T,
            tol=1e-9,
            max_iter=300,
            restart=30,
            solver=SolverType.GMRES_LOWMEM,
            residual_norm="energy_scaled",
        )
        assert res_enum_lm["info"].pinned_converged, res_enum_lm["info"]
        assert res_enum_lm["info"].pinned_rel_residual <= 1e-9


def test_gmres_quadratic_krylov_memory_stays_bounded_on_small_grid() -> None:
    """Small grids must cap Krylov dimension by N and quadratic H/gram/workspace memory instead
    of growing unboundedly via automatic subspace extension or large restart (for both default
    gmres and opt-in gmres_lowmem)."""
    import os

    repo_python = str(Path(__file__).resolve().parent.parent / "python")
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{repo_python}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else repo_python
    )

    script = """
import sys
import numpy as np
from openlbm import DryLBM

def get_hwm_mib():
    if sys.platform != "linux":
        return None
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    return None

with DryLBM(truncation=4, nlev=1, num_threads=1) as m:
    rng = np.random.default_rng(42)
    u = 20.0 + 15.0 * rng.standard_normal((1, m.nlat, m.nlon))
    v = 10.0 * rng.standard_normal((1, m.nlat, m.nlon))
    T = 280.0 + 10.0 * rng.standard_normal((1, m.nlat, m.nlon))
    ps = 100000.0 + 1000.0 * rng.standard_normal((m.nlat, m.nlon))
    m.set_basic_state(u=u, v=v, T=T, ps=ps, spectral_truncate=True)
    f = rng.standard_normal(m.state_size)

    for solver_name in ("gmres", "gmres_lowmem"):
        hwm_before = get_hwm_mib()
        x, info = m.solve_steady_spec(f, tol=1e-15, max_iter=3000, restart=30, solver=solver_name)
        hwm_after = get_hwm_mib()

        assert info.iterations <= 3000
        assert np.all(np.isfinite(x))
        if hwm_before is not None and hwm_after is not None:
            delta_mib = hwm_after - hwm_before
            # Previously, auto-extension on N=100 grew m to 3000 (~72 MiB in H + gram_ alone);
            # with the N and quadratic budget cap, m_mem_cap == 100 and HWM delta stays < 16 MiB.
            assert delta_mib < 16.0, (
                f"Unexpected {solver_name} HWM delta on T=4, nlev=1: {delta_mib:.2f} MiB"
            )
"""

    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Small-grid GMRES quadratic memory bound test failed:\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_xarray_bounds_reject_without_materializing_lazy_fields() -> None:
    """from_xarray and DryLBM.from_xarray must enforce limits before touching lazy .values."""
    from openlbm.io import from_xarray

    reads: list[str] = []

    class _LazyDataArray:
        def __init__(self, name: str, arr: np.ndarray, dims: tuple[str, ...]) -> None:
            self._name = name
            self._arr = np.asarray(arr, dtype=np.float64)
            self.shape = self._arr.shape
            self.dims = dims
            self.ndim = self._arr.ndim

        @property
        def values(self) -> np.ndarray:
            reads.append(self._name)
            return self._arr

    class _LazyDataset:
        def __init__(
            self,
            coords: dict[str, _LazyDataArray],
            data_vars: dict[str, _LazyDataArray],
        ) -> None:
            self.coords = coords
            self.data_vars = data_vars
            self.attrs: dict[str, str] = {"source": "lazy-test"}

    sigma = np.array([0.85, 0.5, 0.15], dtype=np.float64)
    lat = np.rad2deg(np.arcsin(np.polynomial.legendre.leggauss(4)[0])).astype(np.float64)
    lon = np.linspace(0.0, 315.0, 8, dtype=np.float64)
    T = np.full((3, 4, 8), 250.0, dtype=np.float64)
    exact_bytes = (sigma.size + lat.size + lon.size + T.size) * 8  # (3+4+8+96)*8 = 888

    ds = _LazyDataset(
        coords={
            "sigma": _LazyDataArray("sigma", sigma, ("sigma",)),
            "lat": _LazyDataArray("lat", lat, ("lat",)),
            "lon": _LazyDataArray("lon", lon, ("lon",)),
        },
        data_vars={
            "T": _LazyDataArray("T", T, ("sigma", "lat", "lon")),
        },
    )

    # 1. max_nlev rejection must not materialize any coordinate or field
    with pytest.raises(ValueError, match="max_nlev"):
        DryLBM.from_xarray(ds, max_nlev=1)
    assert reads == [], f"Unexpected materialization on max_nlev rejection: {reads}"

    # 2. max_truncation rejection must not materialize any coordinate or field
    with pytest.raises(ValueError, match="max_truncation"):
        DryLBM.from_xarray(ds, max_truncation=1)
    assert reads == [], f"Unexpected materialization on max_truncation rejection: {reads}"

    # 3. max_bytes=64 and exact_bytes-1 must raise ValueError without materializing
    for bad_limit in (64, exact_bytes - 1):
        with pytest.raises(ValueError, match="max_bytes"):
            DryLBM.from_xarray(ds, max_bytes=bad_limit)
        assert reads == [], (
            f"Unexpected materialization on DryLBM.from_xarray(max_bytes={bad_limit}): {reads}"
        )

        with pytest.raises(ValueError, match="max_bytes"):
            from_xarray(ds, max_bytes=bad_limit)
        assert reads == [], (
            f"Unexpected materialization on from_xarray(max_bytes={bad_limit}): {reads}"
        )

    # 4. Leading singleton time dimension still checks nlev before materializing
    ds_time = _LazyDataset(
        coords={
            "lat": _LazyDataArray("lat", lat, ("lat",)),
            "lon": _LazyDataArray("lon", lon, ("lon",)),
        },
        data_vars={
            "T": _LazyDataArray("T", T[np.newaxis, ...], ("time", "sigma", "lat", "lon")),
        },
    )
    with pytest.raises(ValueError, match="max_nlev"):
        DryLBM.from_xarray(ds_time, max_nlev=1)
    assert reads == [], f"Unexpected materialization on time-dim dataset: {reads}"

    # 5. Exact budget succeeds and materializes the expected arrays
    with DryLBM.from_xarray(ds, max_bytes=exact_bytes, num_threads=1) as model:
        assert model.nlev == 3
        assert model.nlat == 4
        assert model.nlon == 8
        assert model.truncation == 2
    assert set(reads) == {"sigma", "lat", "lon", "T"}
    assert len(reads) == 4


def test_real_xarray_lazy_backend_rejects_without_materializing() -> None:
    """Verify real xarray.Dataset with lazy BackendArray data never materializes on rejection."""
    xr = pytest.importorskip("xarray")
    from openlbm.io import from_xarray

    reads: list[str] = []
    _lazy = _make_lazy_xarray_var_factory(reads)

    sigma = np.array([0.85, 0.5, 0.15], dtype=np.float64)
    lat = np.rad2deg(np.arcsin(np.polynomial.legendre.leggauss(4)[0])).astype(np.float64)
    lon = np.linspace(0.0, 315.0, 8, dtype=np.float64)
    T = np.full((3, 4, 8), 250.0, dtype=np.float64)
    exact_bytes = (sigma.size + lat.size + lon.size + T.size) * 8

    ds = xr.Dataset(
        data_vars={
            "T": _lazy("T", ("sigma", "lat", "lon"), T),
        },
        coords={
            "sigma": ("sigma", sigma),
            "lat": ("lat", lat),
            "lon": ("lon", lon),
        },
    )

    with pytest.raises(ValueError, match="max_nlev"):
        DryLBM.from_xarray(ds, max_nlev=1)
    assert reads == []

    with pytest.raises(ValueError, match="max_bytes"):
        DryLBM.from_xarray(ds, max_bytes=64)
    assert reads == []

    with pytest.raises(ValueError, match="max_bytes"):
        from_xarray(ds, max_bytes=exact_bytes - 1)
    assert reads == []

    with DryLBM.from_xarray(ds, max_bytes=exact_bytes, num_threads=1) as model:
        assert model.nlev == 3
        assert model.nlat == 4
        assert model.nlon == 8
    assert reads == ["T"]


def test_xarray_aux_first_no_coords_lazy_preflight_and_bounds() -> None:
    """Aux-first, no-coordinate lazy datasets infer dims from resolved selected fields
    while preserving lazy max_nlev/max_truncation/max_bytes bounds and allow_empty fallback.
    """
    xr = pytest.importorskip("xarray")

    reads: list[str] = []
    _lazy_var = _make_lazy_xarray_var_factory(reads)

    # 1. No-coordinate dataset with unrelated_bnds (1, 2) first and valid T (3, 32, 64) second
    bnds = np.zeros((1, 2), dtype=np.float64)
    T = np.full((3, 32, 64), 250.0, dtype=np.float64)
    required_bytes = T.size * 8

    ds_aux_first = xr.Dataset(
        data_vars={
            "unrelated_bnds": _lazy_var("unrelated_bnds", ("nb0", "nb1"), bnds),
            "T": _lazy_var("T", ("z", "y", "x"), T),
        }
    )

    with pytest.raises(ValueError, match="max_nlev"):
        DryLBM.from_xarray(ds_aux_first, max_nlev=2)
    assert reads == []

    with pytest.raises(ValueError, match="max_truncation"):
        DryLBM.from_xarray(ds_aux_first, max_truncation=10)
    assert reads == []

    # Memory budget accounts only for selected fields (not unused unrelated_bnds)
    with pytest.raises(ValueError, match="max_bytes"):
        DryLBM.from_xarray(ds_aux_first, max_bytes=required_bytes - 1)
    assert reads == []

    with pytest.warns(UserWarning, match="unrelated_bnds") as rec:
        with DryLBM.from_xarray(ds_aux_first, max_bytes=required_bytes, num_threads=1) as model:
            assert model.nlev == 3
            assert model.nlat == 32
            assert model.nlon == 64
            assert model.truncation == 21
    assert len(rec) == 3
    assert sum("unrelated_bnds" in str(w.message) for w in rec) == 1
    assert sum("No sigma coordinate found" in str(w.message) for w in rec) == 1
    assert sum("Input metadata is missing" in str(w.message) for w in rec) == 1
    assert reads == ["T"]

    # 2. Metadata-only CF standard_name/attrs resolution ignores aux + incompatible-metadata vars
    reads.clear()
    T_small = np.full((2, 8, 16), 250.0, dtype=np.float64)
    ds_cf = xr.Dataset(
        data_vars={
            "unrelated_bnds": _lazy_var("unrelated_bnds", ("nb0", "nb1"), bnds),
            "T": _lazy_var(
                "T_bad",
                ("nb0", "nb1"),
                bnds,
                attrs={"standard_name": "specific_humidity", "units": "kg kg-1"},
            ),
            "temp_cf": _lazy_var(
                "temp_cf",
                ("z", "y", "x"),
                T_small,
                attrs={"standard_name": "air_temperature", "units": "K"},
            ),
        }
    )

    with pytest.raises(ValueError, match="max_nlev"):
        DryLBM.from_xarray(ds_cf, max_nlev=1)
    assert reads == []

    with pytest.warns(UserWarning, match="unrelated_bnds") as rec_cf:
        with DryLBM.from_xarray(ds_cf, num_threads=1) as model_cf:
            assert model_cf.nlev == 2
            assert model_cf.nlat == 8
            assert model_cf.nlon == 16
            assert model_cf.truncation == 5
    assert len(rec_cf) == 3
    assert sum("unrelated_bnds" in str(w.message) for w in rec_cf) == 1
    assert sum("No sigma coordinate found" in str(w.message) for w in rec_cf) == 1
    assert sum("Input metadata is missing" in str(w.message) for w in rec_cf) == 1
    assert reads == ["temp_cf"]

    # 3. Unrecognized-only dataset: no fallback when allow_empty=False, metadata fallback when allow_empty=True
    reads.clear()
    ds_unrec = xr.Dataset(
        data_vars={
            "unrelated_bnds": _lazy_var("unrelated_bnds", ("nb0", "nb1"), bnds),
        }
    )
    with pytest.raises(ValueError, match="No recognized basic-state"):
        DryLBM.from_xarray(ds_unrec)
    assert reads == []

    ds_unrec_grid = xr.Dataset(
        data_vars={
            "unrelated_grid": _lazy_var("unrelated_grid", ("z", "y", "x"), T_small),
        }
    )
    with pytest.raises(ValueError, match="max_nlev"):
        DryLBM.from_xarray(ds_unrec_grid, allow_empty=True, max_nlev=1)
    assert reads == []

    with DryLBM.from_xarray(
        ds_unrec_grid, allow_empty=True, max_bytes=64, num_threads=1
    ) as model_empty:
        assert model_empty.nlev == 2
        assert model_empty.nlat == 8
        assert model_empty.nlon == 16
        assert model_empty.truncation == 5
    assert reads == []


@pytest.mark.parametrize("headroom_mib", [1, 4, 8])
def test_set_precond_max_bytes_strong_exception_safety_and_reuse(headroom_mib: int) -> None:
    """If openlbm_set_precond_max_bytes fails during rebuild (e.g. OOM), the prior
    budget, basic state, and operator must remain valid and reusable, and subsequent
    successful calls must clear last_error and commit the new budget cleanly.
    """
    script = f"""
import resource
import numpy as np
from openlbm import DryLBM

initial_budget = 1024
target_budget = 256 * 1024 * 1024

with DryLBM(truncation=42, nlev=20, num_threads=2, precond_max_bytes=initial_budget) as model:
    u = np.full((model.nlev, model.nlat, model.nlon), 10.0, dtype=np.float64)
    v = np.zeros_like(u)
    T = np.full_like(u, 250.0)
    ps = np.full((model.nlat, model.nlon), 1e5, dtype=np.float64)
    model.set_basic_state(u=u, v=v, T=T, ps=ps)

    # Warm the lazy preconditioner so subsequent set_precond_max_bytes triggers a transactional rebuild.
    f_warm = np.zeros(model.state_size, dtype=np.float64)
    f_warm[0] = 1e-5
    model.solve_steady_spec(f_warm, max_iter=1)

    probe = np.zeros(model.state_size, dtype=np.float64)
    probe[0] = 1e-4
    probe[model.nlev * model.nmodes + 1] = 1e-6
    y_before = model.apply_operator(probe).copy()
    bs_before = {{k: val.copy() for k, val in model.get_basic_state().items()}}
    mem_before = model.memory_bytes
    assert model._core.get_precond_max_bytes(model._handle) == initial_budget

    soft, hard = _apply_rlimit_as({headroom_mib} * 1024 * 1024)
    try:
        # Raising the budget to the 1 GiB default triggers a ~105 MiB Schur rebuild and must fail cleanly.
        rc = model._core.set_precond_max_bytes(model._handle, 0)
        err = model._lib.openlbm_last_error(model._handle).decode("utf-8", errors="replace")
        budget_after_fail = model._core.get_precond_max_bytes(model._handle)
    finally:
        # Restore RLIMIT_AS before running reuse assertions.
        resource.setrlimit(resource.RLIMIT_AS, (soft, hard))

    assert rc == -1, f"Expected rc=-1 on OOM rebuild, got {{rc}}"
    assert "bad_alloc" in err, f"Expected bad_alloc diagnostic in last_error, got {{err!r}}"
    assert budget_after_fail == initial_budget, (
        f"Budget was mutated on failed rebuild: expected {{initial_budget}}, got {{budget_after_fail}}"
    )
    print(f"CAUGHT_SETTER_OOM: {{err}}", flush=True)

    # Prior basic state and operator must remain intact and usable.
    bs_after = model.get_basic_state()
    for key in ("u", "v", "T", "ps"):
        assert np.array_equal(bs_after[key], bs_before[key]), f"basic state {{key}} mutated on OOM"

    # A subsequent successful call to the setter must clear last_error.
    assert model._core.set_precond_max_bytes(model._handle, initial_budget) == 0
    assert model._lib.openlbm_last_error(model._handle) == b""

    y_after = model.apply_operator(probe)
    assert np.array_equal(y_after, y_before), "operator output changed after failed setter rebuild"

    f_spec = np.zeros(model.state_size, dtype=np.float64)
    f_spec[0] = 1e-5
    x_spec, _ = model.solve_steady_spec(f_spec, max_iter=1)
    assert np.all(np.isfinite(x_spec)), "solve_steady_spec returned non-finite values after OOM"

    # With memory restored, raising the budget must now commit cleanly and expand the preconditioner.
    assert model._core.set_precond_max_bytes(model._handle, target_budget) == 0
    assert model._lib.openlbm_last_error(model._handle) == b""
    assert model._core.get_precond_max_bytes(model._handle) == target_budget
    assert model.memory_bytes > mem_before, (
        f"Expected preconditioner memory to grow after raising budget: {{model.memory_bytes}} <= {{mem_before}}"
    )
    assert np.array_equal(model.apply_operator(probe), y_before)
    x_spec2, _ = model.solve_steady_spec(f_spec, max_iter=1)
    assert np.all(np.isfinite(x_spec2)), "solve_steady_spec failed after successful budget raise"
    print("SETTER_REUSE_OK", flush=True)
"""
    run_rlimit_as_subprocess(
        script,
        expected_stdout=("CAUGHT_SETTER_OOM:", "SETTER_REUSE_OK"),
        failure_context=f"headroom=+{headroom_mib} MiB: expected exit 0 after failed set_precond_max_bytes reuse",
    )


def test_precond_max_bytes_rejects_bool_fractional_and_size_t_overflow() -> None:
    """precond_max_bytes must require an actual integer in [1, SIZE_MAX] (no wraparound)."""
    size_t_wrap_zero = _SIZE_T_MAX + 1  # 2**(8*sizeof(size_t)); would wrap to 0 in c_size_t

    bad_type_inputs = [
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        1.5,
        1024.0,
        float("inf"),
        float("nan"),
        Fraction(3, 2),
        Decimal("1.5"),
        Decimal("1024"),
        "1024",
    ]
    for bad in bad_type_inputs:
        with pytest.raises(ValueError, match="precond_max_bytes must be an integer"):
            DryLBM(truncation=7, nlev=5, num_threads=1, precond_max_bytes=bad)  # type: ignore[arg-type]

    out_of_range_inputs = [
        0,
        -1,
        -1024,
        size_t_wrap_zero,
        size_t_wrap_zero + 4096,
        1 << 128,
    ]
    for bad in out_of_range_inputs:
        with pytest.raises(ValueError, match="precond_max_bytes must be a positive integer"):
            DryLBM(truncation=7, nlev=5, num_threads=1, precond_max_bytes=bad)

    # Exact upper bound SIZE_MAX and numpy integer types succeed without wrapping to default
    with DryLBM(truncation=7, nlev=5, num_threads=1, precond_max_bytes=_SIZE_T_MAX) as m:
        assert m._core.get_precond_max_bytes(m._handle) == _SIZE_T_MAX

        # Low-level OpenLBMLib.set_precond_max_bytes also rejects bool/fractional/overflow
        for bad in bad_type_inputs:
            with pytest.raises(ValueError, match="max_bytes must be an integer"):
                m._core.set_precond_max_bytes(m._handle, bad)  # type: ignore[arg-type]
        for bad in (-1, size_t_wrap_zero, size_t_wrap_zero + 1, 1 << 128):
            with pytest.raises(ValueError, match="max_bytes must be an integer in"):
                m._core.set_precond_max_bytes(m._handle, bad)

        # Low-level setter accepts 0 (reset to 1 GiB default), np.int64, and SIZE_MAX
        assert m._core.set_precond_max_bytes(m._handle, 0) == 0
        assert m._core.get_precond_max_bytes(m._handle) == (1 << 30)
        assert m._core.set_precond_max_bytes(m._handle, np.int64(2_000_000)) == 0
        assert m._core.get_precond_max_bytes(m._handle) == 2_000_000
        assert m._core.set_precond_max_bytes(m._handle, _SIZE_T_MAX) == 0
        assert m._core.get_precond_max_bytes(m._handle) == _SIZE_T_MAX

    with DryLBM(truncation=7, nlev=5, num_threads=1, precond_max_bytes=np.int64(1_000_000)) as m_np:
        assert m_np._core.get_precond_max_bytes(m_np._handle) == 1_000_000


def test_io_and_model_limits_reject_bool_fractional_and_nonpositive(tmp_path: Path) -> None:
    """max_bytes, max_messages, max_nlev, and max_truncation must reject bool/fractional/<=0."""
    nc_path = tmp_path / "tiny.nc"
    lat = np.rad2deg(np.arcsin(np.polynomial.legendre.leggauss(4)[0])).astype(np.float64)
    lon = np.linspace(0.0, 315.0, 8, dtype=np.float64)
    sigma = np.array([0.85, 0.25], dtype=np.float64)
    T = np.full((2, 4, 8), 250.0, dtype=np.float64)
    write_netcdf(nc_path, {"T": T}, sigma=sigma, lat=lat, lon=lon)

    grib_path = tmp_path / "tiny.grib2"
    write_grib(grib_path, {"T": T}, sigma=sigma, lat=lat, lon=lon)

    class _SimpleDA:
        def __init__(self, arr: np.ndarray, dims: tuple[str, ...]) -> None:
            self._arr = arr
            self.shape = arr.shape
            self.dims = dims

        @property
        def values(self) -> np.ndarray:
            return self._arr

    class _SimpleDS:
        def __init__(self) -> None:
            self.coords = {
                "sigma": _SimpleDA(sigma, ("sigma",)),
                "lat": _SimpleDA(lat, ("lat",)),
                "lon": _SimpleDA(lon, ("lon",)),
            }
            self.data_vars = {"T": _SimpleDA(T, ("sigma", "lat", "lon"))}
            self.attrs: dict[str, str] = {}

    ds = _SimpleDS()

    bad_limits = [
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        1.5,
        1024.0,
        Fraction(3, 2),
        Decimal("1024"),
        "1024",
        0,
        -1,
    ]
    for bad in bad_limits:
        with pytest.raises(ValueError, match="max_bytes"):
            read_netcdf(nc_path, max_bytes=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_bytes"):
            from_xarray(ds, max_bytes=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_bytes"):
            read_grib(grib_path, max_bytes=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_messages"):
            read_grib(grib_path, max_messages=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_nlev"):
            DryLBM.from_xarray(ds, max_nlev=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_truncation"):
            DryLBM.from_xarray(ds, max_truncation=bad)  # type: ignore[arg-type]

    # Genuine integer types such as numpy.int64 remain accepted
    data_nc = read_netcdf(nc_path, max_bytes=np.int64(100_000))
    assert "T" in data_nc["fields"]
    data_grib = read_grib(grib_path, max_bytes=np.int64(100_000), max_messages=np.int64(10))
    assert "T" in data_grib["fields"]
    with DryLBM.from_xarray(
        ds,
        max_bytes=np.int64(100_000),
        max_nlev=np.int64(10),
        max_truncation=np.int64(10),
        num_threads=1,
    ) as m:
        assert m.nlev == 2


def test_numpy_bool_rejected_before_operator_index_all_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject both bool and np.bool_ before operator.index even when index(np.bool_) returns int."""
    import operator as _operator

    from openlbm.core import _validate_size_t
    from openlbm.io import _validate_positive_int_limit
    from openlbm.model import _require_int

    bool_inputs = (True, False, np.bool_(True), np.bool_(False))

    def _assert_all_reject() -> None:
        for val in bool_inputs:
            with pytest.raises(ValueError, match="not bool"):
                _validate_size_t(val, "precond_max_bytes", min_value=1)
            with pytest.raises(ValueError, match="not bool"):
                _validate_size_t(val, "max_bytes", min_value=0)
            with pytest.raises(ValueError, match="not bool"):
                _validate_positive_int_limit(val, "max_bytes")
            with pytest.raises(ValueError, match="not bool"):
                _validate_positive_int_limit(val, "max_messages")
            with pytest.raises(ValueError, match="not bool"):
                _require_int(val, "max_nlev")

    # 1. Native environment (CI NumPy)
    _assert_all_reject()

    # 2. Simulated older NumPy (e.g. NumPy 1.24..2.2.4) where operator.index(np.bool_(True)) == 1
    orig_index = _operator.index

    def _legacy_numpy_index(obj: object) -> int:
        if isinstance(obj, np.bool_):
            return int(obj)
        return orig_index(obj)  # type: ignore[arg-type]

    monkeypatch.setattr(_operator, "index", _legacy_numpy_index)
    assert _operator.index(np.bool_(True)) == 1
    assert _operator.index(np.bool_(False)) == 0
    _assert_all_reject()

    # Genuine numpy integer types still work under both paths
    assert _validate_size_t(np.int64(42), "precond_max_bytes", min_value=1) == 42
    assert _validate_positive_int_limit(np.int64(42), "max_bytes") == 42
    assert _require_int(np.int64(42), "max_nlev") == 42


@pytest.mark.parametrize("schur_precision", ["fp16", "fp32"])
def test_precond_budget_exact_float32_zonal_and_paired_accounting(
    monkeypatch: pytest.MonkeyPatch, schur_precision: str
) -> None:
    """Verify precond_max_bytes accounts for exact level-operator + dense Schur + tail tables."""
    monkeypatch.setenv("OPENLBM_SCHUR_PRECISION", schur_precision)

    class _TailBlock(ctypes.Structure):
        _fields_ = [
            ("n0", ctypes.c_int),
            ("count", ctypes.c_int),
            ("prev_count", ctypes.c_int),
            ("next_count", ctypes.c_int),
            ("inv", ctypes.c_size_t),
            ("upper", ctypes.c_size_t),
            ("lower", ctypes.c_size_t),
            ("seam", ctypes.c_size_t),
        ]

    sz_float = ctypes.sizeof(ctypes.c_float)
    sz_u16 = ctypes.sizeof(ctypes.c_uint16)
    sz_cdouble = 2 * ctypes.sizeof(ctypes.c_double)
    sz_double = ctypes.sizeof(ctypes.c_double)
    sz_int = ctypes.sizeof(ctypes.c_int)
    sz_size_t = ctypes.sizeof(ctypes.c_size_t)
    sz_tail_block = ctypes.sizeof(_TailBlock)

    T = 12
    K = 2
    B = K + 1
    ncomplex = (T + 1) * (T + 2) // 2

    def padded(n: int) -> int:
        return (n + 7) // 8 * 8  # split-complex columns are padded to 8 entries

    def split_floats(rows: int, cols: int) -> int:
        return 2 * padded(rows) * cols

    def schur_lu_bytes(dim: int) -> int:
        if dim <= 0:
            return 0
        if schur_precision == "fp32":
            return split_floats(dim, dim) * sz_float
        nrow = padded(dim)
        nfull, rem = divmod(dim, 32)
        sum_pb2 = nfull * 32 * 32 + rem * rem
        return 2 * dim * sz_float + 2 * sum_pb2 * sz_float + 2 * (nrow * dim - sum_pb2) * sz_u16

    # lap, hydro_G, C_gw, cor_minus, cor_plus and three per-m offset tables
    zonal_bytes_f32 = ((T + 1) + K * K + K * K + 2 * ncomplex) * sz_float + 3 * (T + 2) * sz_size_t
    # L_vor^{-1}, L_T^{-1} (complex) and the imaginary vorticity -> temperature coupling
    zonal_bytes_f32 += (
        sum(5 * K * padded(T - m + 1) * (T - m + 1) for m in range(1, T + 1)) * sz_float
    )
    zonal_mat_tot = sum(K * (T - m + 1) ** 2 for m in range(1, T + 1))
    zonal_piv_tot = sum(K * (T - m + 1) for m in range(1, T + 1))
    old_zonal_bytes_f64 = zonal_mat_tot * (2 * sz_cdouble + sz_double) + zonal_piv_tot * (
        2 * sz_int
    )

    def tail_bytes(ns: int) -> int:
        total = (2 * T + 1) * sz_int
        for m in range(1, ns + 1):
            mdim = B * (ns - m + 1)
            # schur_lu_ (compact FP16 or FP32) + schur_row_/schur_col_ (float) + schur_perm_ (int)
            total += schur_lu_bytes(mdim) + 2 * mdim * sz_float + mdim * sz_int
        for m in range(1, T + 1):
            n_btd_start = (ns + 1) if m <= ns else m
            for parity in (0, 1):
                n0 = n_btd_start + parity
                if n0 > T:
                    continue
                nlen = (T - n0) // 2 + 1
                ng = (nlen + 1) // 2
                n_seam = min(2, (n0 - m) // 2) if (m <= ns and n0 - 2 >= m) else 0
                for g in range(ng):
                    dim = min(2, nlen - 2 * g) * B
                    prev_dim = (2 * B) if g > 0 else (n_seam * B)
                    next_dim = min(2, nlen - 2 * (g + 1)) * B if (g + 1 < ng) else 0
                    floats = (
                        split_floats(dim, dim)
                        + split_floats(dim, next_dim)
                        + split_floats(dim, prev_dim)
                    )
                    if g == 0:
                        floats += split_floats(prev_dim, dim)
                    total += floats * sz_float + sz_tail_block
        return total

    min_nonrest = min(zonal_bytes_f32 + tail_bytes(ns) for ns in range(0, T + 1))
    exact_full = zonal_bytes_f32 + tail_bytes(T)
    # The single-precision level operators stay below the double-precision estimate
    assert zonal_bytes_f32 < old_zonal_bytes_f64

    with DryLBM(truncation=T, nlev=K, num_threads=1, precond_max_bytes=min_nonrest - 1) as m:
        u = np.full((m.nlev, m.nlat, m.nlon), 10.0, dtype=np.float64)
        m.set_basic_state(u=u)
        f_warm = np.zeros(m.state_size, dtype=np.float64)
        f_warm[0] = 1e-5
        m.solve_steady_spec(f_warm, max_iter=1)
        mem_fallback = m.memory_bytes

        # Exact minimum budget: level operators + tail tables without a dense block
        assert m._core.set_precond_max_bytes(m._handle, min_nonrest) == 0
        mem_min_nonrest = m.memory_bytes
        assert mem_min_nonrest > mem_fallback

        # One byte below full Schur budget selects a smaller cutoff than full Schur
        assert m._core.set_precond_max_bytes(m._handle, exact_full - 1) == 0
        mem_below_full = m.memory_bytes

        # Exact full budget matches the unconstrained default (1 GiB) persistent footprint
        assert m._core.set_precond_max_bytes(m._handle, exact_full) == 0
        mem_exact_full = m.memory_bytes
        assert mem_exact_full > mem_below_full

        assert m._core.set_precond_max_bytes(m._handle, 0) == 0
        mem_default = m.memory_bytes
        assert mem_exact_full == mem_default

        # Steady solve remains accurate under fallback, min-budget, and full-Schur budgets
        forcing_T = np.zeros((m.nlev, m.nlat, m.nlon), dtype=np.float64)
        forcing_T[0, m.nlat // 2, m.nlon // 2] = 1e-4
        res_full = m.solve_steady(forcing_T=forcing_T, tol=1e-10, max_iter=200)
        assert res_full["info"].converged

        assert m._core.set_precond_max_bytes(m._handle, min_nonrest) == 0
        res_min = m.solve_steady(forcing_T=forcing_T, tol=1e-10, max_iter=200)
        assert res_min["info"].converged
        np.testing.assert_allclose(res_min["T"], res_full["T"], rtol=1e-5, atol=1e-7)

        assert m._core.set_precond_max_bytes(m._handle, min_nonrest - 1) == 0
        res_fb = m.solve_steady(forcing_T=forcing_T, tol=1e-10, max_iter=200)
        assert res_fb["info"].converged
        np.testing.assert_allclose(res_fb["T"], res_full["T"], rtol=1e-5, atol=1e-7)


def test_schur_fp16_memory_reduction_t42_to_t85() -> None:
    """Verify compact FP16 Schur storage cuts schur_lu memory by >= 45% across T42L20..T85L20."""
    for T, K in ((42, 20), (63, 20), (85, 20)):
        B = K + 1
        fp32_schur = 0
        fp16_schur = 0
        for m in range(1, T + 1):
            dim = B * (T - m + 1)
            nrow = (dim + 7) // 8 * 8
            nfull, rem = divmod(dim, 32)
            sum_pb2 = nfull * 32 * 32 + rem * rem
            fp32_schur += 2 * nrow * dim * 4
            fp16_schur += 2 * dim * 4 + 2 * sum_pb2 * 4 + 2 * (nrow * dim - sum_pb2) * 2
        reduction = 1.0 - fp16_schur / fp32_schur
        assert reduction >= 0.45, (
            f"T{T}L{K} schur_lu reduction {reduction:.4f} < 0.45 "
            f"(fp32={fp32_schur}, fp16={fp16_schur})"
        )


def test_precond_budget_rebind_respects_handle_precision_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing OPENLBM_SCHUR_PRECISION after creating a handle must not break budget enforcement.

    A warm handle estimates and enforces set_precond_max_bytes() using its actual
    ZonalPreconditioner precision snapshot (matching a fresh handle at that precision), while
    cold handles and BTD-only -> zonal transitions consistently capture the live precision for
    both cutoff estimation and storage allocation.
    """
    budget_64 = 64 * 1024 * 1024
    budget_48 = 48 * 1024 * 1024

    def _make_and_warm(budget: int | None = None) -> tuple[DryLBM, np.ndarray]:
        kwargs: dict[str, int] = {"truncation": 42, "nlev": 20, "num_threads": 2}
        if budget is not None:
            kwargs["precond_max_bytes"] = budget
        model = DryLBM(**kwargs)
        lat = np.deg2rad(model.lat)
        u2d = 15.0 * (np.cos(lat) ** 2)[:, None] * np.ones((1, model.nlon))
        u = np.broadcast_to(u2d, (model.nlev, model.nlat, model.nlon)).copy()
        model.set_basic_state(u=u, spectral_truncate=True)
        f = np.zeros(model.state_size, dtype=np.float64)
        f[2 * model.nlev * model.nmodes + 5] = 1e-6
        model.solve_steady_spec(f, max_iter=1)
        return model, f

    # Baseline fresh handles at 64 MiB (FP32 and FP16) and 48 MiB (FP16)
    monkeypatch.setenv("OPENLBM_SCHUR_PRECISION", "fp32")
    with _make_and_warm(budget_64)[0] as fresh_fp32_64:
        mem_fresh_fp32_64 = fresh_fp32_64.memory_bytes

    monkeypatch.setenv("OPENLBM_SCHUR_PRECISION", "fp16")
    with _make_and_warm(budget_64)[0] as fresh_fp16_64:
        mem_fresh_fp16_64 = fresh_fp16_64.memory_bytes
    with _make_and_warm(budget_48)[0] as fresh_fp16_48:
        mem_fresh_fp16_48 = fresh_fp16_48.memory_bytes

    assert mem_fresh_fp16_48 < mem_fresh_fp16_64 < mem_fresh_fp32_64

    # 1. FP32 warm handle -> process flips to FP16 -> rebind 64 MiB must shrink FP32 Schur
    #    storage to fit 64 MiB (matching fresh FP32 64 MiB), not retain 86.59 MiB FP32 full.
    monkeypatch.setenv("OPENLBM_SCHUR_PRECISION", "fp32")
    model, f = _make_and_warm()
    with model:
        mem_fp32_full = model.memory_bytes
        assert mem_fp32_full > mem_fresh_fp32_64 + (25 << 20)

        monkeypatch.setenv("OPENLBM_SCHUR_PRECISION", "fp16")
        assert model._core.set_precond_max_bytes(model._handle, budget_64) == 0
        # Reused PrecondWorkspace retains its slightly larger apply scratch (< 64 KiB);
        # the persistent ZonalPreconditioner tables match the fresh FP32 64 MiB handle.
        assert abs(model.memory_bytes - mem_fresh_fp32_64) < (64 << 10)
        assert model.memory_bytes < mem_fp32_full - (25 << 20)

        _, info = model.solve_steady_spec(f, tol=1e-6, max_iter=150)
        assert info.converged

        # Dropping to BTD-only (no zonal tables) and re-enabling 64 MiB adopts live FP16 cleanly
        # for both cutoff estimation and storage allocation.
        assert model._core.set_precond_max_bytes(model._handle, 1024) == 0
        assert model.memory_bytes < mem_fresh_fp16_48
        assert model._core.set_precond_max_bytes(model._handle, budget_64) == 0
        assert model.memory_bytes == mem_fresh_fp16_64

    # 2. Reverse direction: FP16 warm handle -> process flips to FP32 -> rebind 64 MiB keeps
    #    full FP16 cutoff (already <= 64 MiB), and 48 MiB shrinks accurately to fresh FP16 48 MiB.
    monkeypatch.setenv("OPENLBM_SCHUR_PRECISION", "fp16")
    model_fp16, _ = _make_and_warm()
    with model_fp16:
        mem_fp16_full = model_fp16.memory_bytes
        assert mem_fp16_full == mem_fresh_fp16_64

        monkeypatch.setenv("OPENLBM_SCHUR_PRECISION", "fp32")
        assert model_fp16._core.set_precond_max_bytes(model_fp16._handle, budget_64) == 0
        assert model_fp16.memory_bytes == mem_fresh_fp16_64

        assert model_fp16._core.set_precond_max_bytes(model_fp16._handle, budget_48) == 0
        assert abs(model_fp16.memory_bytes - mem_fresh_fp16_48) < (64 << 10)

    # 3. Cold handle created under FP32 -> process flips to FP16 -> rebind 64 MiB before warming
    #    -> first lazy build consistently uses live FP16 for both cutoff and storage.
    monkeypatch.setenv("OPENLBM_SCHUR_PRECISION", "fp32")
    with DryLBM(truncation=42, nlev=20, num_threads=2) as cold_model:
        lat = np.deg2rad(cold_model.lat)
        u2d = 15.0 * (np.cos(lat) ** 2)[:, None] * np.ones((1, cold_model.nlon))
        u = np.broadcast_to(u2d, (cold_model.nlev, cold_model.nlat, cold_model.nlon)).copy()
        cold_model.set_basic_state(u=u, spectral_truncate=True)

        monkeypatch.setenv("OPENLBM_SCHUR_PRECISION", "fp16")
        assert cold_model._core.set_precond_max_bytes(cold_model._handle, budget_64) == 0
        f_cold = np.zeros(cold_model.state_size, dtype=np.float64)
        f_cold[2 * cold_model.nlev * cold_model.nmodes + 5] = 1e-6
        cold_model.solve_steady_spec(f_cold, max_iter=1)
        assert cold_model.memory_bytes == mem_fresh_fp16_64


def test_omp_regions_bounded_for_auto_num_threads_and_cross_thread_caller() -> None:
    """Every C++ OpenMP parallel region must use a bounded num_threads(...) team cap,
    including num_threads=0 (caller ICV) and cross-thread callers on resting operator + GMRES.
    """
    import os

    repo_root = Path(__file__).resolve().parent.parent
    for cpp_rel in ("cpp/src/operator.cpp", "cpp/src/solver.cpp", "cpp/src/spectral.cpp"):
        text = (repo_root / cpp_rel).read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#pragma omp parallel"):
                assert "num_threads(" in stripped, (
                    f"Unbounded OpenMP parallel region at {cpp_rel}:{lineno}: {stripped}"
                )

    if hasattr(os, "sched_getaffinity"):
        hw_procs = max(1, len(os.sched_getaffinity(0)))
    else:
        hw_procs = max(1, os.cpu_count() or 1)
    cap = min(256, hw_procs * 2)
    requested = cap + 4  # small controlled overshoot above the cap (never thousands)

    script = (
        "import os, sys, threading\n"
        "import numpy as np\n"
        "from openlbm import DryLBM, SolverType\n"
        f"cap = {cap}\n"
        "def proc_threads():\n"
        "    if sys.platform != 'linux':\n"
        "        return None\n"
        "    with open('/proc/self/status', encoding='utf-8') as f:\n"
        "        for line in f:\n"
        "            if line.startswith('Threads:'):\n"
        "                return int(line.split()[1])\n"
        "    return None\n"
        "with DryLBM(truncation=21, nlev=20, num_threads=0) as m:\n"
        "    assert m.state_size >= 4096\n"
        "    f_spec = np.zeros(m.state_size, dtype=np.float64)\n"
        "    f_spec[2 * m.nlev * m.nmodes + 5] = 1e-5\n"
        "    f_spec[2 * m.nlev * m.nmodes + 17] = -5e-6\n"
        "    t_before_main = proc_threads()\n"
        "    y_main = m.apply_operator(f_spec)\n"
        "    x_main, info_main = m.solve_steady_spec(f_spec, tol=1e-10, max_iter=80, solver=SolverType.GMRES)\n"
        "    assert info_main.converged\n"
        "    t_after_main = proc_threads()\n"
        "    if t_before_main is not None and t_after_main is not None:\n"
        "        spawned_main = t_after_main - t_before_main\n"
        "        assert spawned_main <= cap - 1, (\n"
        "            f'main OpenMP team spawned {spawned_main} workers > cap-1 ({cap - 1})'\n"
        "        )\n"
        "    out = {}\n"
        "    t_before_worker = proc_threads()\n"
        "    def worker():\n"
        "        out['y'] = m.apply_operator(f_spec)\n"
        "        out['x'], out['info'] = m.solve_steady_spec(f_spec, tol=1e-10, max_iter=80, solver=SolverType.GMRES)\n"
        "        out['threads'] = proc_threads()\n"
        "    th = threading.Thread(target=worker)\n"
        "    th.start()\n"
        "    th.join()\n"
        "    assert out['info'].converged\n"
        "    np.testing.assert_allclose(out['y'], y_main, rtol=1e-12, atol=1e-12)\n"
        "    np.testing.assert_allclose(out['x'], x_main, rtol=1e-10, atol=1e-12)\n"
        "    if t_before_worker is not None and out['threads'] is not None:\n"
        "        spawned_worker = out['threads'] - t_before_worker\n"
        "        assert spawned_worker <= cap, (\n"
        "            f'cross-thread OpenMP spawned {spawned_worker} threads > cap ({cap})'\n"
        "        )\n"
        "with DryLBM(truncation=21, nlev=20, num_threads=1) as m1:\n"
        "    x_ref, info_ref = m1.solve_steady_spec(f_spec, tol=1e-10, max_iter=80, solver=SolverType.GMRES)\n"
        "    assert info_ref.converged\n"
        "    np.testing.assert_allclose(x_main, x_ref, rtol=1e-10, atol=1e-12)\n"
    )
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(requested)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Controlled OpenMP cap check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


def test_rejects_nc_string_payload_before_materializing(tmp_path: Path) -> None:
    """NC_STRING variables must be rejected before materializing variable-length payloads."""
    import tracemalloc

    xr = pytest.importorskip("xarray")
    nc_path = tmp_path / "nc_string_bomb.nc"
    payload_bytes = 2 * 1024 * 1024
    with netCDF4.Dataset(str(nc_path), "w", format="NETCDF4") as ds:
        ds.createDimension("x", 1)
        v = ds.createVariable("payload", str, ("x",), zlib=True)
        v[0] = "A" * payload_bytes

    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="payload"):
            read_netcdf(nc_path, max_bytes=1024)
        _, peak_nc = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_nc < payload_bytes // 2, f"read_netcdf materialized NC_STRING: peak={peak_nc} bytes"

    # Also rejected when max_bytes is disabled
    with pytest.raises(ValueError, match="payload"):
        read_netcdf(nc_path, max_bytes=None)

    with xr.open_dataset(nc_path) as xds:
        tracemalloc.start()
        try:
            with pytest.raises(ValueError, match="payload"):
                from_xarray(xds, max_bytes=1024)
            _, peak_xr = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak_xr < payload_bytes // 2, (
            f"from_xarray materialized NC_STRING: peak={peak_xr} bytes"
        )
        with pytest.raises(ValueError, match="payload"):
            from_xarray(xds, max_bytes=None)


def test_rejects_vltype_compound_and_fixed_width_string_dtypes(tmp_path: Path) -> None:
    """NetCDF4 VLType, CompoundType, and fixed-width char/string variables must be rejected."""
    import tracemalloc

    xr = pytest.importorskip("xarray")

    # 1. Variable-length integer array (VLType) with 2 MiB compressed payload
    vl_path = tmp_path / "vltype.nc"
    vl_payload_bytes = 500_000 * 4  # 2,000,000 bytes
    with netCDF4.Dataset(str(vl_path), "w", format="NETCDF4") as ds:
        ds.createDimension("x", 1)
        vl_t = ds.createVLType(np.int32, "vl_i4")
        v = ds.createVariable("payload", vl_t, ("x",), zlib=True)
        v[0] = np.zeros(500_000, dtype=np.int32)

    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="payload"):
            read_netcdf(vl_path, max_bytes=1024)
        _, peak_nc = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_nc < vl_payload_bytes // 2, f"read_netcdf materialized VLType: peak={peak_nc} bytes"

    with xr.open_dataset(vl_path) as xds:
        tracemalloc.start()
        try:
            with pytest.raises(ValueError, match="payload"):
                from_xarray(xds, max_bytes=1024)
            _, peak_xr = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak_xr < vl_payload_bytes // 2, (
            f"from_xarray materialized VLType: peak={peak_xr} bytes"
        )

    # 2. Wide CompoundType variable
    cmp_path = tmp_path / "compound.nc"
    with netCDF4.Dataset(str(cmp_path), "w", format="NETCDF4") as ds:
        ds.createDimension("x", 1)
        cmp_dt = np.dtype([("a", "f8"), ("buf", "S1024")])
        cmp_t = ds.createCompoundType(cmp_dt, "wide_cmp")
        ds.createVariable("payload", cmp_t, ("x",))

    with pytest.raises(ValueError, match="payload"):
        read_netcdf(cmp_path, max_bytes=1024)
    with xr.open_dataset(cmp_path) as xds:
        with pytest.raises(ValueError, match="payload"):
            from_xarray(xds, max_bytes=1024)

    # 3. Fixed-width character array (S1 with char dim -> S1024 in xarray)
    char_path = tmp_path / "fixed_char.nc"
    with netCDF4.Dataset(str(char_path), "w", format="NETCDF4") as ds:
        ds.createDimension("x", 1)
        ds.createDimension("strlen", 1024)
        v_char = ds.createVariable("payload", "S1", ("x", "strlen"), zlib=True)
        v_char[0, :] = np.frombuffer(b"A" * 1024, dtype="S1")

    with pytest.raises(ValueError, match="payload"):
        read_netcdf(char_path, max_bytes=1024)
    with xr.open_dataset(char_path) as xds:
        with pytest.raises(ValueError, match="payload"):
            from_xarray(xds, max_bytes=1024)


def test_xarray_rejects_non_numeric_dtypes_without_materializing() -> None:
    """Lazy xarray DataArrays with non-numeric dtypes must fail before indexing."""
    xr = pytest.importorskip("xarray")
    from xarray.backends import BackendArray
    from xarray.core import indexing

    reads: list[str] = []

    class _TrackingLazyTypedArray(BackendArray):
        def __init__(self, name: str, shape: tuple[int, ...], dtype: np.dtype) -> None:
            self._name = name
            self.shape = shape
            self.dtype = np.dtype(dtype)

        def __getitem__(self, key: indexing.ExplicitIndexer):
            reads.append(self._name)
            raise AssertionError(f"Lazy array {self._name!r} should not be materialized")

    bad_dtypes = [
        np.dtype("complex64"),
        np.dtype("complex128"),
        np.dtype("datetime64[ns]"),
        np.dtype("timedelta64[ns]"),
        np.dtype("S1024"),
        np.dtype("U1024"),
        np.dtype("O"),
        np.dtype([("x", "f8"), ("y", "i4")]),
    ]
    for dt in bad_dtypes:
        ds = xr.Dataset(
            data_vars={
                "bad": xr.Variable(
                    ("x",),
                    indexing.LazilyIndexedArray(_TrackingLazyTypedArray("bad", (2,), dt)),
                )
            }
        )
        with pytest.raises(ValueError, match="bad"):
            from_xarray(ds, max_bytes=1024)
        assert reads == [], f"Unexpected materialization for dtype={dt!r}: {reads}"


def test_xarray_budgets_wide_numeric_dtype_by_itemsize() -> None:
    """Numeric dtypes wider than float64 must be budgeted using max(8, dtype.itemsize)."""
    xr = pytest.importorskip("xarray")
    from xarray.backends import BackendArray
    from xarray.core import indexing

    wide_dt = np.dtype(np.longdouble)
    if wide_dt.itemsize <= 8:
        pytest.skip("Platform longdouble is not wider than 8 bytes")

    reads: list[str] = []

    class _TrackingWideArray(BackendArray):
        def __init__(self, data: np.ndarray) -> None:
            self._data = data
            self.shape = data.shape
            self.dtype = data.dtype

        def _raw_indexing_method(self, key):
            reads.append("wide")
            return self._data[key]

        def __getitem__(self, key: indexing.ExplicitIndexer):
            return indexing.explicit_indexing_adapter(
                key,
                self.shape,
                indexing.IndexingSupport.BASIC,
                self._raw_indexing_method,
            )

    arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=wide_dt)
    ds = xr.Dataset(
        data_vars={
            "wide": xr.Variable(
                ("x",),
                indexing.LazilyIndexedArray(_TrackingWideArray(arr)),
            )
        }
    )

    # 4 * 8 = 32 bytes would pass under a float64-only check, but 4 * itemsize exceeds 32
    with pytest.raises(ValueError, match="exceeding max_bytes"):
        from_xarray(ds, max_bytes=arr.size * 8)
    assert reads == []

    # Exact itemsize budget succeeds
    out = from_xarray(ds, max_bytes=arr.size * wide_dt.itemsize)
    assert reads == ["wide"]
    np.testing.assert_allclose(out["fields"]["wide"], [1.0, 2.0, 3.0, 4.0])


def test_valid_numeric_and_enum_dtypes_remain_supported(tmp_path: Path) -> None:
    """Numeric dtypes, masked arrays, bool, and integer-backed EnumType remain supported."""
    xr = pytest.importorskip("xarray")
    nc_path = tmp_path / "valid_numeric.nc"
    with netCDF4.Dataset(str(nc_path), "w", format="NETCDF4") as ds:
        ds.createDimension("x", 3)
        v_f32 = ds.createVariable("f32", "f4", ("x",), fill_value=-999.0)
        v_f32[:] = np.ma.masked_array([1.5, -999.0, 3.5], mask=[False, True, False])

        v_f64 = ds.createVariable("f64", "f8", ("x",))
        v_f64[:] = [10.0, 20.0, 30.0]

        v_i16 = ds.createVariable("i16", "i2", ("x",))
        v_i16[:] = [-1, 0, 2]

        v_u8 = ds.createVariable("u8", "u1", ("x",))
        v_u8[:] = [0, 1, 2]

        enum_t = ds.createEnumType(np.int16, "flag_enum", {"OFF": 0, "ON": 1})
        v_enum = ds.createVariable("enum_var", enum_t, ("x",))
        v_enum[:] = [0, 1, 0]

    nc_data = read_netcdf(nc_path, max_bytes=4096)
    assert np.isnan(nc_data["fields"]["f32"][1])
    np.testing.assert_allclose(nc_data["fields"]["f64"], [10.0, 20.0, 30.0])
    np.testing.assert_allclose(nc_data["fields"]["i16"], [-1.0, 0.0, 2.0])
    np.testing.assert_allclose(nc_data["fields"]["u8"], [0.0, 1.0, 2.0])
    np.testing.assert_allclose(nc_data["fields"]["enum_var"], [0.0, 1.0, 0.0])

    with xr.open_dataset(nc_path) as xds:
        xr_data = from_xarray(xds, max_bytes=4096)
    assert np.isnan(xr_data["fields"]["f32"][1])
    np.testing.assert_allclose(xr_data["fields"]["enum_var"], [0.0, 1.0, 0.0])

    # Explicit boolean DataArray in xarray
    ds_bool = xr.Dataset(data_vars={"flag": ("x", np.array([True, False, True], dtype=np.bool_))})
    bool_data = from_xarray(ds_bool, max_bytes=1024)
    np.testing.assert_allclose(bool_data["fields"]["flag"], [1.0, 0.0, 1.0])


def test_annotated_int32_dataarray_ignores_user_datatype_metadata(tmp_path: Path) -> None:
    """User-defined ``attrs['datatype']`` must never be mistaken for backend schema."""
    import tracemalloc

    xr = pytest.importorskip("xarray")
    from openlbm.io import _extract_backend_datatype

    # 1. Benign ordinary in-memory int32 DataArray carrying a user datatype label
    for user_label in ("user-defined-label", str):
        da = xr.DataArray(
            np.array([10, 20, 30], dtype=np.int32),
            dims=("x",),
            attrs={"datatype": user_label},
        )
        assert _extract_backend_datatype(da) is None
        out = from_xarray(xr.Dataset({"obs": da}), max_bytes=1024)
        np.testing.assert_allclose(out["fields"]["obs"], [10.0, 20.0, 30.0])

    # 2. Benign file-backed NetCDF4 int32 variable carrying a user datatype attribute
    nc_ok = tmp_path / "annotated_int32.nc"
    with netCDF4.Dataset(str(nc_ok), "w", format="NETCDF4") as ds:
        ds.createDimension("x", 3)
        v = ds.createVariable("obs", "i4", ("x",))
        v[:] = [4, 5, 6]
        v.setncattr("datatype", "user-defined-label")

    with xr.open_dataset(nc_ok) as xds:
        assert xds["obs"].attrs["datatype"] == "user-defined-label"
        assert _extract_backend_datatype(xds["obs"]) == np.dtype("int32")
        out_nc = from_xarray(xds, max_bytes=1024)
    np.testing.assert_allclose(out_nc["fields"]["obs"], [4.0, 5.0, 6.0])

    # 3. Adversarial NetCDF4 VLType carrying datatype='float64' attr must still be rejected
    nc_vl = tmp_path / "vl_spoofed_datatype_attr.nc"
    payload_bytes = 500_000 * 4
    with netCDF4.Dataset(str(nc_vl), "w", format="NETCDF4") as ds:
        ds.createDimension("x", 1)
        vl_t = ds.createVLType(np.int32, "vl_i4")
        v = ds.createVariable("payload", vl_t, ("x",), zlib=True)
        v[0] = np.zeros(500_000, dtype=np.int32)
        v.setncattr("datatype", "float64")

    with xr.open_dataset(nc_vl) as xds:
        assert xds["payload"].attrs["datatype"] == "float64"
        assert isinstance(_extract_backend_datatype(xds["payload"]), netCDF4.VLType)
        tracemalloc.start()
        try:
            with pytest.raises(ValueError, match="payload"):
                from_xarray(xds, max_bytes=1024)
            _, peak_xr = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak_xr < payload_bytes // 2, (
            f"from_xarray materialized spoofed VLType: peak={peak_xr} bytes"
        )


def test_annotated_int32_scipy_netcdf3_roundtrip(tmp_path: Path) -> None:
    """scipy/NetCDF3 netcdf_variable exposes file attrs on __dict__; use real numeric layout."""
    xr = pytest.importorskip("xarray")
    scipy_io = pytest.importorskip("scipy.io")
    from openlbm.io import _extract_backend_datatype

    # 1. Benign annotated int32 NetCDF3 roundtrip (three values) via xarray's scipy engine
    nc3_ok = tmp_path / "annotated_int32_nc3.nc"
    with scipy_io.netcdf_file(str(nc3_ok), "w") as ds:
        ds.createDimension("x", 3)
        v = ds.createVariable("obs", "i", ("x",))
        v[:] = np.array([7, 8, 9], dtype=np.int32)
        v.datatype = "user-defined-label"
        v.dtype = "user-defined-dtype"

    with xr.open_dataset(nc3_ok, engine="scipy") as xds:
        assert xds["obs"].attrs["datatype"] == "user-defined-label"
        assert xds["obs"].attrs["dtype"] == "user-defined-dtype"
        backend_dt = _extract_backend_datatype(xds["obs"])
        assert isinstance(backend_dt, np.dtype)
        assert backend_dt.kind == "i"
        assert backend_dt.itemsize == 4
        out_scipy = from_xarray(xds, max_bytes=1024)
    np.testing.assert_allclose(out_scipy["fields"]["obs"], [7.0, 8.0, 9.0])

    # 2. Adversarial non-numeric char variable carrying datatype='float64' attr is still rejected
    nc3_char = tmp_path / "char_spoofed_datatype_nc3.nc"
    with scipy_io.netcdf_file(str(nc3_char), "w") as ds:
        ds.createDimension("x", 3)
        v_char = ds.createVariable("payload", "c", ("x",))
        v_char[:] = np.array([b"a", b"b", b"c"], dtype="S1")
        v_char.datatype = "float64"
        v_char.dtype = "float64"

    with xr.open_dataset(nc3_char, engine="scipy") as xds:
        assert xds["payload"].attrs["datatype"] == "float64"
        backend_dt = _extract_backend_datatype(xds["payload"])
        assert isinstance(backend_dt, np.dtype)
        assert backend_dt.kind == "S"
        with pytest.raises(ValueError, match="payload"):
            from_xarray(xds, max_bytes=1024)


def test_file_backed_xarray_fails_closed_when_schema_cannot_be_established() -> None:
    """File-backed lazy arrays must fail closed if backend variable inspection fails."""
    xr = pytest.importorskip("xarray")
    from xarray.backends import BackendArray
    from xarray.core import indexing

    reads: list[str] = []

    class _FailingGetArrayBackend(BackendArray):
        def __init__(self) -> None:
            self.datastore = object()
            self.variable_name = "bad"
            self.shape = (2,)
            self.dtype = np.dtype("int32")

        def get_array(self):
            raise RuntimeError("datastore closed")

        def __getitem__(self, key: indexing.ExplicitIndexer):
            reads.append("failing")
            raise AssertionError("Should not materialize when schema inspection fails")

    class _OpaqueVarBackend(BackendArray):
        def __init__(self) -> None:
            self.datastore = object()
            self.variable_name = "bad"
            self.shape = (2,)
            self.dtype = np.dtype("int32")

        def get_array(self):
            return object()

        def __getitem__(self, key: indexing.ExplicitIndexer):
            reads.append("opaque")
            raise AssertionError("Should not materialize when backend variable lacks schema")

    class _NoGetterDatastoreBackend(BackendArray):
        def __init__(self) -> None:
            self.datastore = object()
            self.variable_name = "bad"
            self.shape = (2,)
            self.dtype = np.dtype("int32")

        def __getitem__(self, key: indexing.ExplicitIndexer):
            reads.append("nogetter")
            raise AssertionError("Should not materialize when backend cannot be inspected")

    for backend in (
        _FailingGetArrayBackend(),
        _OpaqueVarBackend(),
        _NoGetterDatastoreBackend(),
    ):
        ds = xr.Dataset(
            data_vars={
                "bad": xr.Variable(
                    ("x",),
                    indexing.LazilyIndexedArray(backend),
                    attrs={"datatype": "int32"},
                )
            }
        )
        with pytest.raises(ValueError, match="bad"):
            from_xarray(ds, max_bytes=1024)
        assert reads == []


def test_bounded_fgcro_dr_3d_memory_reuse_and_convergence() -> None:
    """Verify opt-in GCRO-DR bounded memory, pooled slab reuse, basic-state release, and convergence."""
    from conftest import make_3d_basic_state, make_gill_heating
    from openlbm import SolverType

    with DryLBM(truncation=21, nlev=10, pi_damping=1e-6, num_threads=2) as m:
        m.set_basic_state_rest()
        rest_mem = m.memory_bytes

        bs = make_3d_basic_state(m.lat, m.lon, m.sigma, u_jet_ms=35.0)
        m.set_basic_state(**bs, warn_subtruncation=False)
        init_3d_mem = m.memory_bytes

        Q = make_gill_heating(m.lat, m.lon, m.sigma, amplitude_k_per_day=2.0)
        f_spec = m.state_grid_to_spec(T=Q)

        # Default GMRES remains on the legacy FP64-basis path and does not populate GCRO-DR pool.
        x_gmres, info_gmres = m.solve_steady_spec(
            f_spec, tol=1e-9, max_iter=600, restart=60, solver=SolverType.GMRES
        )
        assert info_gmres.converged
        assert info_gmres.pinned_converged
        assert info_gmres.rel_residual <= 1e-9
        mem_after_gmres = m.memory_bytes

        # Opt-in GCRO-DR converges to the same solution with bounded pooled Krylov reuse.
        x1, info1 = m.solve_steady_spec(
            f_spec, tol=1e-9, max_iter=600, restart=60, solver=SolverType.GCRODR
        )
        assert info1.converged
        assert info1.pinned_converged
        assert info1.rel_residual <= 1e-9
        np.testing.assert_allclose(x1, x_gmres, rtol=1e-7, atol=1e-10)
        mem_after_first = m.memory_bytes
        # Pooled Krylov workspace must be accounted for in memory_bytes and stay bounded.
        assert mem_after_first > mem_after_gmres
        krylov_delta = mem_after_first - mem_after_gmres
        assert krylov_delta < 128 * 1024 * 1024

        # Second opt-in GCRO-DR solve reuses the pooled slabs with no additional memory growth.
        x2, info2 = m.solve_steady_spec(f_spec, tol=1e-9, max_iter=600, restart=60, solver="gcrodr")
        assert info2.converged
        assert info2.iterations == info1.iterations
        assert m.memory_bytes == mem_after_first
        np.testing.assert_array_equal(x2, x1)

        # Thread-count invariance: 1-thread GCRO-DR solve must match 2-thread GCRO-DR solve.
        with DryLBM(truncation=21, nlev=10, pi_damping=1e-6, num_threads=1) as m1:
            m1.set_basic_state(**bs, warn_subtruncation=False)
            x_1t, info_1t = m1.solve_steady_spec(
                f_spec, tol=1e-9, max_iter=600, restart=60, solver=SolverType.GCRODR
            )
            assert info_1t.converged
            assert info_1t.iterations == info1.iterations
            np.testing.assert_allclose(x_1t, x1, rtol=1e-11, atol=1e-12)

        # Switching back to resting state must release the pooled flexible Krylov workspace.
        m.set_basic_state_rest()
        assert m.memory_bytes <= rest_mem + 1024 * 1024
        assert init_3d_mem > rest_mem


def test_io_loaders_variable_allowlist_selective_materialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """read_netcdf and from_xarray with variables=... materialize only requested variables."""
    xr = pytest.importorskip("xarray")
    import openlbm.io as io_mod
    from openlbm.io import from_xarray, read_netcdf

    sigma = np.array([0.85, 0.5, 0.15], dtype=np.float64)
    lat = np.rad2deg(np.arcsin(np.polynomial.legendre.leggauss(4)[0])).astype(np.float64)
    lon = np.linspace(0.0, 315.0, 8, dtype=np.float64)
    T = np.full((3, 4, 8), 250.0, dtype=np.float64)
    u = np.full((3, 4, 8), 5.0, dtype=np.float64)
    unused_big = np.zeros((3, 4, 8), dtype=np.float64)

    xr_reads: list[str] = []
    _lazy = _make_lazy_xarray_var_factory(xr_reads, dtype=None)

    ds = xr.Dataset(
        coords={
            "sigma": _lazy("sigma", ("sigma",), sigma),
            "lat": _lazy("lat", ("lat",), lat),
            "lon": _lazy("lon", ("lon",), lon),
        },
        data_vars={
            "T": _lazy("T", ("sigma", "lat", "lon"), T),
            "u": _lazy("u", ("sigma", "lat", "lon"), u),
            "unused_big": _lazy("unused_big", ("sigma", "lat", "lon"), unused_big),
        },
    )
    # xarray eagerly indexes 1D dimension coords on Dataset construction; track data reads from here
    xr_reads.clear()

    # Invalid variables types and missing names fail before any materialization
    with pytest.raises(TypeError, match="not str or bytes"):
        from_xarray(ds, variables="T")
    with pytest.raises(ValueError, match="not found"):
        from_xarray(ds, variables=("T", "does_not_exist"))
    with pytest.raises(ValueError, match="not found"):
        from_xarray(ds, variables=("lat",))
    assert xr_reads == []

    # Selective xarray load materializes only requested data variables
    out_xr = from_xarray(ds, variables=("T",))
    assert set(out_xr["fields"].keys()) == {"T"}
    assert xr_reads == ["T"]
    assert "u" not in xr_reads and "unused_big" not in xr_reads

    # Mock netCDF4.Dataset read counter for read_netcdf(..., variables=...)
    nc_reads: list[str] = []

    class _MockNCVar:
        def __init__(self, name: str, arr: np.ndarray, dims: tuple[str, ...]) -> None:
            self._name = name
            self._arr = np.asarray(arr)
            self.shape = self._arr.shape
            self.dtype = self._arr.dtype
            self.datatype = self._arr.dtype
            self.dimensions = dims

        def ncattrs(self) -> list[str]:
            return []

        def getncattr(self, _k: str):
            raise AttributeError(_k)

        def __getitem__(self, item):
            nc_reads.append(self._name)
            return self._arr[item]

    class _MockNCDataset:
        def __init__(self, _path: str, _mode: str = "r") -> None:
            self.variables = {
                "sigma": _MockNCVar("sigma", sigma, ("sigma",)),
                "lat": _MockNCVar("lat", lat, ("lat",)),
                "lon": _MockNCVar("lon", lon, ("lon",)),
                "T": _MockNCVar("T", T, ("sigma", "lat", "lon")),
                "u": _MockNCVar("u", u, ("sigma", "lat", "lon")),
                "unused_str": _MockNCVar("unused_str", np.array(["a", "b"]), ("s",)),
            }

        def ncattrs(self) -> list[str]:
            return []

        def getncattr(self, _k: str):
            raise AttributeError(_k)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(io_mod.netCDF4, "Dataset", _MockNCDataset)
    dummy_nc = tmp_path / "dummy.nc"

    with pytest.raises(TypeError, match="not str or bytes"):
        read_netcdf(dummy_nc, variables="T")
    with pytest.raises(ValueError, match="not found"):
        read_netcdf(dummy_nc, variables=("missing_var",))
    assert nc_reads == []

    # Tight budget sized for coords + T only succeeds and ignores unused_str
    t_budget = (sigma.size + lat.size + lon.size + T.size) * 8
    out_nc = read_netcdf(dummy_nc, max_bytes=t_budget, variables=("T",))
    assert set(out_nc["fields"].keys()) == {"T"}
    assert set(nc_reads) == {"sigma", "lat", "lon", "T"}
    assert "u" not in nc_reads and "unused_str" not in nc_reads


def test_io_loaders_variable_allowlist_preserves_alt_vertical_coord(tmp_path: Path) -> None:
    """1D alternate vertical coords stored as ordinary data vars are still validated outside variables."""
    xr = pytest.importorskip("xarray")
    netCDF4 = pytest.importorskip("netCDF4")
    from openlbm.io import from_xarray, read_netcdf

    sigma = np.array([0.85, 0.5, 0.15], dtype=np.float64)
    alt_same = sigma.copy()
    alt_diff = np.array([0.9, 0.4, 0.1], dtype=np.float64)
    lat = np.rad2deg(np.arcsin(np.polynomial.legendre.leggauss(4)[0])).astype(np.float64)
    lon = np.linspace(0.0, 315.0, 8, dtype=np.float64)
    T = np.full((3, 4, 8), 250.0, dtype=np.float64)

    # 1. Equivalent sigma values stored as ordinary data_var outside variables
    ds_eq = xr.Dataset(
        coords={"sigma": ("sigma", sigma), "lat": ("lat", lat), "lon": ("lon", lon)},
        data_vars={
            "alt_lev": ("alt_lev", alt_same),
            "T": (("alt_lev", "lat", "lon"), T),
        },
    )
    out_eq = from_xarray(ds_eq, variables=("T",))
    assert set(out_eq["fields"].keys()) == {"T"}
    assert "T" in out_eq["equivalent_sigma_fields"]
    assert "T" not in out_eq["var_vertical_coord_types"]

    # 2. Mismatched alternate vertical coordinate stored as ordinary data_var outside variables
    ds_diff = xr.Dataset(
        coords={"sigma": ("sigma", sigma), "lat": ("lat", lat), "lon": ("lon", lon)},
        data_vars={
            "alt_lev": ("alt_lev", alt_diff),
            "T": (("alt_lev", "lat", "lon"), T),
        },
    )
    out_diff = from_xarray(ds_diff, variables=("T",))
    assert set(out_diff["fields"].keys()) == {"T"}
    assert "T" in out_diff["var_vertical_coord_types"]
    with pytest.raises(ValueError, match="first dimension"):
        DryLBM.from_xarray(ds_diff, truncation=2, num_threads=1)

    # 3. Same check via NetCDF
    nc_diff = tmp_path / "alt_lev_diff.nc"
    with netCDF4.Dataset(nc_diff, "w") as ds:
        ds.createDimension("sigma", len(sigma))
        ds.createDimension("alt_lev", len(alt_diff))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        ds.createVariable("sigma", "f8", ("sigma",))[:] = sigma
        ds.createVariable("alt_lev", "f8", ("alt_lev",))[:] = alt_diff
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        ds.createVariable("T", "f8", ("alt_lev", "lat", "lon"))[:] = T

    out_nc_diff = read_netcdf(nc_diff, variables=("T",))
    assert set(out_nc_diff["fields"].keys()) == {"T"}
    assert "T" in out_nc_diff["var_vertical_coord_types"]
    with pytest.raises(ValueError, match="first dimension"):
        DryLBM.from_netcdf(nc_diff, truncation=2, num_threads=1)


def test_io_loaders_alt_vertical_coord_budgeted_before_any_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Alternate 1D vertical coordinates must be budgeted before any array slicing or reads."""
    xr = pytest.importorskip("xarray")
    netCDF4 = pytest.importorskip("netCDF4")
    import openlbm.io as io_mod
    from openlbm.io import from_xarray, read_netcdf

    sigma = np.array([0.85, 0.5, 0.15], dtype=np.float64)
    alt_same = sigma.copy()
    lat = np.rad2deg(np.arcsin(np.polynomial.legendre.leggauss(4)[0])).astype(np.float64)
    lon = np.linspace(0.0, 315.0, 8, dtype=np.float64)
    T = np.full((3, 4, 8), 250.0, dtype=np.float64)
    u = np.full((3, 4, 8), 5.0, dtype=np.float64)
    # 3*8 + 4*8 + 8*8 + 96*8 + 3*8 = 912 bytes
    exact_budget = (sigma.size + lat.size + lon.size + T.size + alt_same.size) * 8
    assert exact_budget == 912

    # 1. NetCDF: ordinary data variable alternate vertical coord outside variables
    nc_alt = tmp_path / "alt_lev_budget.nc"
    with netCDF4.Dataset(nc_alt, "w") as ds:
        ds.createDimension("sigma", len(sigma))
        ds.createDimension("alt_lev", len(alt_same))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        ds.createVariable("sigma", "f8", ("sigma",))[:] = sigma
        ds.createVariable("alt_lev", "f8", ("alt_lev",))[:] = alt_same
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        ds.createVariable("T", "f8", ("alt_lev", "lat", "lon"))[:] = T
        ds.createVariable("u", "f8", ("sigma", "lat", "lon"))[:] = u

    # 2. NetCDF: alternate vertical coord using a secondary sigma alias ("lev")
    nc_alias = tmp_path / "alt_lev_alias_budget.nc"
    with netCDF4.Dataset(nc_alias, "w") as ds:
        ds.createDimension("sigma", len(sigma))
        ds.createDimension("lev", len(alt_same))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        ds.createVariable("sigma", "f8", ("sigma",))[:] = sigma
        ds.createVariable("lev", "f8", ("lev",))[:] = alt_same
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        ds.createVariable("T", "f8", ("lev", "lat", "lon"))[:] = T

    nc_spy = _NetCDFDatasetSpy(netCDF4.Dataset)
    nc_reads = nc_spy.reads
    monkeypatch.setattr(io_mod.netCDF4, "Dataset", nc_spy.dataset_cls)

    # max_bytes=911 must reject BEFORE reading sigma, lat, lon, T, or alt_lev
    with pytest.raises(ValueError, match="exceeds max_bytes=911"):
        read_netcdf(nc_alt, max_bytes=exact_budget - 1, variables=("T",))
    assert nc_reads == []

    # max_bytes=912 succeeds and reads only required coords + T + alt_lev (not u)
    out_nc = read_netcdf(nc_alt, max_bytes=exact_budget, variables=("T",))
    assert set(out_nc["fields"].keys()) == {"T"}
    assert "T" in out_nc["equivalent_sigma_fields"]
    assert set(nc_reads) == {"sigma", "lat", "lon", "T", "alt_lev"}
    assert "u" not in nc_reads

    # Same zero-read guarantee with variables=None and a secondary sigma alias ("lev")
    nc_reads.clear()
    with pytest.raises(ValueError, match="exceeds max_bytes=911"):
        read_netcdf(nc_alias, max_bytes=exact_budget - 1)
    assert nc_reads == []

    out_nc_alias = read_netcdf(nc_alias, max_bytes=exact_budget)
    assert set(out_nc_alias["fields"].keys()) == {"T"}
    assert "T" in out_nc_alias["equivalent_sigma_fields"]
    assert set(nc_reads) == {"sigma", "lat", "lon", "T", "lev"}

    # 3. xarray: lazy DataArrays with alternate vertical coord outside variables
    xr_reads: list[str] = []
    _lazy = _make_lazy_xarray_var_factory(xr_reads)

    ds_xr = xr.Dataset(
        coords={
            "sigma": _lazy("sigma", ("sigma",), sigma),
            "lat": _lazy("lat", ("lat",), lat),
            "lon": _lazy("lon", ("lon",), lon),
        },
        data_vars={
            "alt_lev": _lazy("alt_lev", ("alt_lev",), alt_same),
            "T": _lazy("T", ("alt_lev", "lat", "lon"), T),
            "u": _lazy("u", ("sigma", "lat", "lon"), u),
        },
    )
    xr_reads.clear()

    with pytest.raises(ValueError, match="exceeds max_bytes=911"):
        from_xarray(ds_xr, max_bytes=exact_budget - 1, variables=("T",))
    assert xr_reads == []

    out_xr = from_xarray(ds_xr, max_bytes=exact_budget, variables=("T",))
    assert set(out_xr["fields"].keys()) == {"T"}
    assert "T" in out_xr["equivalent_sigma_fields"]
    # xarray eagerly indexes 1D dimension coords (sigma/lat/lon/alt_lev) on Dataset construction
    assert xr_reads == ["T"]
    assert "u" not in xr_reads

    # 4. Fully lazy xarray-like dataset where 1D coords and alt_lev are also lazy
    lazy_reads: list[str] = []

    class _LazyDA:
        def __init__(self, name: str, arr: np.ndarray, dims: tuple[str, ...]) -> None:
            self._name = name
            self._arr = np.asarray(arr, dtype=np.float64)
            self.shape = self._arr.shape
            self.dtype = self._arr.dtype
            self.dims = dims
            self.attrs: dict[str, str] = {}

        @property
        def values(self) -> np.ndarray:
            lazy_reads.append(self._name)
            return self._arr

    class _LazyDS:
        def __init__(self) -> None:
            self.coords = {
                "sigma": _LazyDA("sigma", sigma, ("sigma",)),
                "lat": _LazyDA("lat", lat, ("lat",)),
                "lon": _LazyDA("lon", lon, ("lon",)),
            }
            self.data_vars = {
                "alt_lev": _LazyDA("alt_lev", alt_same, ("alt_lev",)),
                "T": _LazyDA("T", T, ("alt_lev", "lat", "lon")),
                "u": _LazyDA("u", u, ("sigma", "lat", "lon")),
            }
            self.attrs: dict[str, str] = {}

    lazy_ds = _LazyDS()
    with pytest.raises(ValueError, match="exceeds max_bytes=911"):
        from_xarray(lazy_ds, max_bytes=exact_budget - 1, variables=("T",))
    assert lazy_reads == []

    out_lazy = from_xarray(lazy_ds, max_bytes=exact_budget, variables=("T",))
    assert set(out_lazy["fields"].keys()) == {"T"}
    assert "T" in out_lazy["equivalent_sigma_fields"]
    assert set(lazy_reads) == {"sigma", "lat", "lon", "T", "alt_lev"}
    assert "u" not in lazy_reads


def test_drylbm_20_var_metadata_first_selective_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DryLBM loaders materialize only 1-4 resolved fields on a 20-var dataset with single NC open."""
    xr = pytest.importorskip("xarray")
    netCDF4 = pytest.importorskip("netCDF4")
    import openlbm.io as io_mod

    with DryLBM(truncation=5, nlev=3, num_threads=1) as ref:
        sigma = ref.sigma.copy()
        lat = ref.lat.copy()
        lon = ref.lon.copy()

    nlev, nlat, nlon = len(sigma), len(lat), len(lon)
    rng = np.random.default_rng(123)
    u = rng.standard_normal((nlev, nlat, nlon)) * 5.0
    v = rng.standard_normal((nlev, nlat, nlon)) * 2.0
    T = 250.0 + rng.standard_normal((nlev, nlat, nlon)) * 5.0
    ps = 101325.0 + rng.standard_normal((nlat, nlon)) * 100.0
    forcing_T = rng.standard_normal((nlev, nlat, nlon)) * 1e-5

    xr_reads: list[str] = []
    _lazy = _make_lazy_xarray_var_factory(xr_reads)

    data_vars: dict[str, object] = {
        "u": _lazy(
            "u", ("sigma", "lat", "lon"), u, {"standard_name": "eastward_wind", "units": "m s-1"}
        ),
        "v": _lazy(
            "v", ("sigma", "lat", "lon"), v, {"standard_name": "northward_wind", "units": "m s-1"}
        ),
        "T": _lazy(
            "T", ("sigma", "lat", "lon"), T, {"standard_name": "air_temperature", "units": "K"}
        ),
        "ps": _lazy(
            "ps", ("lat", "lon"), ps, {"standard_name": "surface_air_pressure", "units": "Pa"}
        ),
        "forcing_T": _lazy(
            "forcing_T",
            ("sigma", "lat", "lon"),
            forcing_T,
            {"standard_name": "tendency_of_air_temperature", "units": "K s-1"},
        ),
    }
    for i in range(15):
        data_vars[f"aux_{i:02d}"] = _lazy(
            f"aux_{i:02d}", ("sigma", "lat", "lon"), np.zeros((nlev, nlat, nlon))
        )

    ds = xr.Dataset(
        coords={
            "sigma": _lazy("sigma", ("sigma",), sigma),
            "lat": _lazy("lat", ("lat",), lat),
            "lon": _lazy("lon", ("lon",), lon),
        },
        data_vars=data_vars,
    )
    xr_reads.clear()

    # 1. DryLBM.from_xarray materializes only 4 basic-state vars and warns once
    with pytest.warns(UserWarning, match="Ignoring unrecognized basic-state") as rec_bs:
        with DryLBM.from_xarray(ds, truncation=5, num_threads=1) as model:
            assert set(xr_reads) == {"u", "v", "T", "ps"}
            assert sum("Ignoring unrecognized basic-state" in str(w.message) for w in rec_bs) == 1
            bs_warn = next(
                w for w in rec_bs if "Ignoring unrecognized basic-state" in str(w.message)
            )
            assert bs_warn.filename == __file__

            # 2. DryLBM.read_forcing_xarray materializes only forcing_T and warns once
            xr_reads.clear()
            with pytest.warns(UserWarning, match="Ignoring unrecognized forcing") as rec_f:
                forcing = model.read_forcing_xarray(ds)
            assert forcing["forcing_T"] is not None
            assert xr_reads == ["forcing_T"]
            assert sum("Ignoring unrecognized forcing" in str(w.message) for w in rec_f) == 1
            assert rec_f[0].filename == __file__

    # 3. NetCDF single-open and selective variable read verification
    nc_path = tmp_path / "twenty_vars.nc"
    ds.to_netcdf(nc_path)

    nc_spy = _NetCDFDatasetSpy(netCDF4.Dataset)
    monkeypatch.setattr(io_mod.netCDF4, "Dataset", nc_spy.dataset_cls)

    with pytest.warns(UserWarning, match="Ignoring unrecognized basic-state") as rec_nc_bs:
        with DryLBM.from_netcdf(nc_path, truncation=5, num_threads=1) as model_nc:
            assert nc_spy.open_count == 1
            assert set(nc_spy.reads) == {"sigma", "lat", "lon", "u", "v", "T", "ps"}
            assert (
                sum("Ignoring unrecognized basic-state" in str(w.message) for w in rec_nc_bs) == 1
            )

            nc_spy.reset()
            with pytest.warns(UserWarning, match="Ignoring unrecognized forcing") as rec_nc_f:
                forcing_nc = model_nc.read_forcing(nc_path)
            assert nc_spy.open_count == 1
            assert forcing_nc["forcing_T"] is not None
            assert set(nc_spy.reads) == {"sigma", "lat", "lon", "forcing_T"}
            assert sum("Ignoring unrecognized forcing" in str(w.message) for w in rec_nc_f) == 1
            assert rec_nc_f[0].filename == __file__


def test_drylbm_ignores_unused_oversized_and_string_variables_under_tight_budget(
    tmp_path: Path,
) -> None:
    """Unused 50 MiB and string variables must not fail max_bytes or dtype checks in DryLBM loaders."""
    xr = pytest.importorskip("xarray")
    netCDF4 = pytest.importorskip("netCDF4")

    with DryLBM(truncation=5, nlev=3, num_threads=1) as ref:
        sigma = ref.sigma.copy()
        lat = ref.lat.copy()
        lon = ref.lon.copy()

    nlev, nlat, nlon = len(sigma), len(lat), len(lon)
    T = np.full((nlev, nlat, nlon), 250.0, dtype=np.float64)
    forcing_T = np.full((nlev, nlat, nlon), 1e-5, dtype=np.float64)
    # 50 MiB float64 equivalent: 6,553,600 elements (stored compactly as uint8)
    oversized_shape = (256, 256, 100)
    oversized_u8 = np.zeros(oversized_shape, dtype=np.uint8)
    labels = np.array(["era5", "daily", "sigma"], dtype="<U8")

    # Budget sized strictly for coords + 1 required 3D field (T or forcing_T)
    tight_budget = (sigma.size + lat.size + lon.size + T.size) * 8

    ds = xr.Dataset(
        coords={
            "sigma": ("sigma", sigma),
            "lat": ("lat", lat),
            "lon": ("lon", lon),
        },
        data_vars={
            "T": (("sigma", "lat", "lon"), T, {"standard_name": "air_temperature", "units": "K"}),
            "forcing_T": (
                ("sigma", "lat", "lon"),
                forcing_T,
                {"standard_name": "tendency_of_air_temperature", "units": "K s-1"},
            ),
            "unused_50mib": (("a", "b", "c"), oversized_u8),
            "unused_labels": (("lbl",), labels),
        },
    )

    nc_path = tmp_path / "tight_budget_unused_vars.nc"
    with netCDF4.Dataset(nc_path, "w") as nc:
        nc.createDimension("sigma", nlev)
        nc.createDimension("lat", nlat)
        nc.createDimension("lon", nlon)
        nc.createDimension("a", oversized_shape[0])
        nc.createDimension("b", oversized_shape[1])
        nc.createDimension("c", oversized_shape[2])
        nc.createDimension("lbl", len(labels))
        nc.createVariable("sigma", "f8", ("sigma",))[:] = sigma
        nc.createVariable("lat", "f8", ("lat",))[:] = lat
        nc.createVariable("lon", "f8", ("lon",))[:] = lon
        v_t = nc.createVariable("T", "f8", ("sigma", "lat", "lon"))
        v_t.standard_name = "air_temperature"
        v_t.units = "K"
        v_t[:] = T
        v_f = nc.createVariable("forcing_T", "f8", ("sigma", "lat", "lon"))
        v_f.standard_name = "tendency_of_air_temperature"
        v_f.units = "K s-1"
        v_f[:] = forcing_T
        v_big = nc.createVariable("unused_50mib", "u1", ("a", "b", "c"), zlib=True)
        v_big[:] = 0
        v_str = nc.createVariable("unused_labels", str, ("lbl",))
        v_str[:] = labels

    # All 4 DryLBM loaders succeed under tight_budget despite unused 50 MiB + string variables
    with pytest.warns(UserWarning, match="Ignoring unrecognized basic-state"):
        with DryLBM.from_xarray(ds, truncation=5, max_bytes=tight_budget, num_threads=1) as m_xr:
            assert m_xr.nlev == nlev
            with pytest.warns(UserWarning, match="Ignoring unrecognized forcing"):
                f_xr = m_xr.read_forcing_xarray(ds, max_bytes=tight_budget)
            assert f_xr["forcing_T"] is not None

    with pytest.warns(UserWarning, match="Ignoring unrecognized basic-state"):
        with DryLBM.from_netcdf(
            nc_path, truncation=5, max_bytes=tight_budget, num_threads=1
        ) as m_nc:
            assert m_nc.nlev == nlev
            with pytest.warns(UserWarning, match="Ignoring unrecognized forcing"):
                f_nc = m_nc.read_forcing(nc_path, max_bytes=tight_budget)
            assert f_nc["forcing_T"] is not None

    # allow_empty=True NetCDF grid-shape fallback works without materializing unused 3D variables
    nc_empty = tmp_path / "empty_fallback.nc"
    with netCDF4.Dataset(nc_empty, "w") as nc:
        nc.createDimension("z", nlev)
        nc.createDimension("y", nlat)
        nc.createDimension("x", nlon)
        v_aux = nc.createVariable("unrelated_grid", "f8", ("z", "y", "x"))
        v_aux[:] = T
    with DryLBM.from_netcdf(nc_empty, allow_empty=True, max_bytes=64, num_threads=1) as m_empty:
        assert (m_empty.nlev, m_empty.nlat, m_empty.nlon) == (nlev, nlat, nlon)


def test_selective_allowlist_preserves_mandatory_damping_and_preflights_all_deps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Selective allow-lists preserve mandatory damping profiles and preflight all deps before reads."""
    pytest.importorskip("xarray")
    netCDF4 = pytest.importorskip("netCDF4")
    import openlbm.io as io_mod
    from openlbm import HdiffMomentumMode, VerticalScheme
    from openlbm.io import DAMPING_PROFILE_NAMES, from_xarray, read_netcdf

    with DryLBM(truncation=5, nlev=3, num_threads=1) as ref:
        sigma = ref.sigma.copy()
        sigma_half = np.array([1.0, 0.7, 0.35, 0.0], dtype=np.float64)
        lat = ref.lat.copy()
        lon = ref.lon.copy()

    nlev, nlat, nlon = len(sigma), len(lat), len(lon)
    alt_same = sigma.copy()
    T = np.full((nlev, nlat, nlon), 250.0, dtype=np.float64)
    u = np.full((nlev, nlat, nlon), 5.0, dtype=np.float64)
    damp_vor = np.array([1.0 / 86400.0, 1.0 / (20.0 * 86400.0), 1.0 / (5.0 * 86400.0)])
    damp_div = np.array([1.0 / 86400.0, 1.0 / (15.0 * 86400.0), 1.0 / (4.0 * 86400.0)])
    damp_T = np.array([1.0 / (2.0 * 86400.0), 1.0 / (25.0 * 86400.0), 1.0 / (6.0 * 86400.0)])
    damping_map = {
        "rayleigh_vor": damp_vor,
        "rayleigh_div": damp_div,
        "newtonian_T": damp_T,
    }

    exact_budget = (
        sigma.size
        + lat.size
        + lon.size
        + sigma_half.size
        + sum(arr.size for arr in damping_map.values())
        + T.size
        + alt_same.size
    ) * 8

    # 1. Combined NetCDF fixture: coords + sigma_half + damping profiles + alt_lev + T + unused vars
    nc_combined = tmp_path / "combined_damping_alt_lev.nc"
    with netCDF4.Dataset(nc_combined, "w") as ds:
        ds.createDimension("sigma", nlev)
        ds.createDimension("sigma_half", len(sigma_half))
        ds.createDimension("alt_lev", nlev)
        ds.createDimension("lat", nlat)
        ds.createDimension("lon", nlon)
        ds.createDimension("lbl", 2)
        ds.createVariable("sigma", "f8", ("sigma",))[:] = sigma
        ds.createVariable("sigma_half", "f8", ("sigma_half",))[:] = sigma_half
        ds.createVariable("alt_lev", "f8", ("alt_lev",))[:] = alt_same
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        for pname, parr in damping_map.items():
            pv = ds.createVariable(pname, "f8", ("sigma",))
            pv.units = "s-1"
            pv[:] = parr
        ds.createVariable("T", "f8", ("alt_lev", "lat", "lon"))[:] = T
        ds.createVariable("u", "f8", ("sigma", "lat", "lon"))[:] = u
        v_str = ds.createVariable("unused_str", str, ("lbl",))
        v_str[:] = np.array(["a", "b"], dtype=object)

    nc_spy = _NetCDFDatasetSpy(netCDF4.Dataset)
    nc_reads = nc_spy.reads
    monkeypatch.setattr(io_mod.netCDF4, "Dataset", nc_spy.dataset_cls)

    # max_bytes = exact_budget - 1 must reject with ZERO NetCDF reads
    with pytest.raises(ValueError, match=f"exceeds max_bytes={exact_budget - 1}"):
        read_netcdf(nc_combined, max_bytes=exact_budget - 1, variables=("T",))
    assert nc_reads == []

    # max_bytes = exact_budget succeeds, preserves mandatory damping + alt_lev, skips u/unused_str
    out_nc = read_netcdf(nc_combined, max_bytes=exact_budget, variables=("T",))
    assert set(out_nc["fields"].keys()) == {"T"}
    assert "T" in out_nc["equivalent_sigma_fields"]
    assert set(out_nc["damping_profiles"].keys()) == set(DAMPING_PROFILE_NAMES)
    for pname, parr in damping_map.items():
        np.testing.assert_allclose(out_nc["damping_profiles"][pname], parr)
    np.testing.assert_allclose(out_nc["sigma_half"], sigma_half)
    assert set(nc_reads) == {
        "sigma",
        "lat",
        "lon",
        "sigma_half",
        *DAMPING_PROFILE_NAMES,
        "T",
        "alt_lev",
    }
    assert "u" not in nc_reads and "unused_str" not in nc_reads

    # 2. Fully lazy xarray-like dataset with mandatory damping + alt_lev + unused vars
    lazy_reads: list[str] = []

    class _LazyDA:
        def __init__(
            self,
            name: str,
            arr: np.ndarray,
            dims: tuple[str, ...],
            attrs: dict[str, str] | None = None,
        ) -> None:
            self._name = name
            self._arr = np.asarray(arr)
            self.shape = self._arr.shape
            self.dtype = self._arr.dtype
            self.dims = dims
            self.attrs = dict(attrs or {})

        @property
        def values(self) -> np.ndarray:
            lazy_reads.append(self._name)
            return self._arr

    class _LazyDS:
        def __init__(self) -> None:
            self.coords = {
                "sigma": _LazyDA("sigma", sigma, ("sigma",)),
                "sigma_half": _LazyDA("sigma_half", sigma_half, ("sigma_half",)),
                "lat": _LazyDA("lat", lat, ("lat",)),
                "lon": _LazyDA("lon", lon, ("lon",)),
            }
            self.data_vars = {
                "alt_lev": _LazyDA("alt_lev", alt_same, ("alt_lev",)),
                "T": _LazyDA("T", T, ("alt_lev", "lat", "lon")),
                "u": _LazyDA("u", u, ("sigma", "lat", "lon")),
                "unused_str": _LazyDA("unused_str", np.array(["a", "b"], dtype="<U4"), ("lbl",)),
                **{
                    pname: _LazyDA(pname, parr, ("sigma",), {"units": "s-1"})
                    for pname, parr in damping_map.items()
                },
            }
            self.attrs: dict[str, str] = {}

    lazy_ds = _LazyDS()
    with pytest.raises(ValueError, match=f"exceeds max_bytes={exact_budget - 1}"):
        from_xarray(lazy_ds, max_bytes=exact_budget - 1, variables=("T",))
    assert lazy_reads == []

    out_lazy = from_xarray(lazy_ds, max_bytes=exact_budget, variables=("T",))
    assert set(out_lazy["fields"].keys()) == {"T"}
    assert "T" in out_lazy["equivalent_sigma_fields"]
    assert set(out_lazy["damping_profiles"].keys()) == set(DAMPING_PROFILE_NAMES)
    assert set(lazy_reads) == {
        "sigma",
        "lat",
        "lon",
        "sigma_half",
        *DAMPING_PROFILE_NAMES,
        "T",
        "alt_lev",
    }
    assert "u" not in lazy_reads and "unused_str" not in lazy_reads

    # 3. DryLBM.from_netcdf & DryLBM.from_xarray roundtrip preserves damping/hdiff despite unused vars
    monkeypatch.undo()
    nc_model_path = tmp_path / "model_with_damping_and_unused.nc"
    with DryLBM(
        truncation=5,
        nlev=nlev,
        num_threads=1,
        vertical_scheme=VerticalScheme.SIMMONS_BURRIDGE,
        hdiff_momentum_mode=HdiffMomentumMode.SHIFTED,
        hdiff_order=6,
        hdiff_efold_sec=12.0 * 3600.0,
        rayleigh_vor=damp_vor,
        rayleigh_div=damp_div,
        newtonian_T=damp_T,
    ) as orig:
        orig.set_basic_state(T=T)
        orig.to_netcdf(nc_model_path)
        xr_model_ds = orig.to_xarray()
        expected_profiles = orig.get_damping_profiles()

    # Append unused oversized & string variables to both NetCDF and xarray datasets
    with netCDF4.Dataset(nc_model_path, "a") as ds:
        ds.createDimension("big_a", 256)
        ds.createDimension("big_b", 256)
        ds.createDimension("big_c", 100)
        ds.createDimension("lbl", 2)
        v_big = ds.createVariable("unused_50mib", "u1", ("big_a", "big_b", "big_c"), zlib=True)
        v_big[:] = 0
        v_str = ds.createVariable("unused_labels", str, ("lbl",))
        v_str[:] = np.array(["x", "y"], dtype=object)

    xr_model_ds = xr_model_ds.assign(
        unused_50mib=(("big_a", "big_b", "big_c"), np.zeros((256, 256, 100), dtype=np.uint8)),
        unused_labels=(("lbl",), np.array(["x", "y"], dtype="<U4")),
    )

    # Budget enough for coords + sigma_half + damping profiles + 4 basic state fields, far below 50 MiB
    tight_model_budget = 64 * 1024
    monkeypatch.setattr(io_mod.netCDF4, "Dataset", nc_spy.dataset_cls)
    nc_spy.reset()
    with pytest.warns(UserWarning, match="Ignoring unrecognized basic-state"):
        with DryLBM.from_netcdf(
            nc_model_path, max_bytes=tight_model_budget, num_threads=1
        ) as loaded_nc:
            assert nc_spy.open_count == 1
            assert "unused_50mib" not in nc_reads and "unused_labels" not in nc_reads
            assert loaded_nc.hdiff_order == 6
            assert loaded_nc.hdiff_efold_sec == pytest.approx(12.0 * 3600.0)
            assert loaded_nc.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
            assert loaded_nc.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
            loaded_nc_profiles = loaded_nc.get_damping_profiles()
            for pname in DAMPING_PROFILE_NAMES:
                np.testing.assert_allclose(loaded_nc_profiles[pname], expected_profiles[pname])

    with pytest.warns(UserWarning, match="Ignoring unrecognized basic-state"):
        with DryLBM.from_xarray(
            xr_model_ds, max_bytes=tight_model_budget, num_threads=1
        ) as loaded_xr:
            assert loaded_xr.hdiff_order == 6
            assert loaded_xr.hdiff_efold_sec == pytest.approx(12.0 * 3600.0)
            assert loaded_xr.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
            assert loaded_xr.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
            loaded_xr_profiles = loaded_xr.get_damping_profiles()
            for pname in DAMPING_PROFILE_NAMES:
                np.testing.assert_allclose(loaded_xr_profiles[pname], expected_profiles[pname])


def test_warm_budget_alternation_t42l20_peak_rss_bounded() -> None:
    """Alternating precond_max_bytes (48 MiB <-> 1 GiB) interleaved with converged T42L20
    4-thread GMRES solves must not grow VmHWM by ~43 MiB from old/new cutoff-table coexistence
    or glibc brk-heap pinning."""
    if not Path("/proc/self/status").exists():
        pytest.skip("VmHWM check requires Linux /proc/self/status")

    script = """
import numpy as np
from openlbm import DryLBM

def read_hwm_mib() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    raise RuntimeError("VmHWM not found")

with DryLBM(truncation=42, nlev=20, num_threads=4) as model:
    lat_rad = np.deg2rad(model.lat)
    cos_lat = np.cos(lat_rad)
    u2d = 15.0 * (cos_lat ** 3)[:, None] * np.ones((1, model.nlon))
    u = np.broadcast_to(u2d, (model.nlev, model.nlat, model.nlon)).copy()
    v = np.zeros_like(u)
    T2d = 250.0 + 10.0 * (cos_lat ** 2)[:, None] * np.ones((1, model.nlon))
    T = np.broadcast_to(T2d, (model.nlev, model.nlat, model.nlon)).copy()
    ps = 1e5 * np.exp(0.01 * (cos_lat ** 2)[:, None] * np.ones((1, model.nlon)))
    model.set_basic_state(u=u, v=v, T=T, ps=ps)

    f = np.zeros(model.state_size, dtype=np.float64)
    f[2 * model.nlev * model.nmodes + 5] = 1e-6
    f[2 * model.nlev * model.nmodes + 12] = -0.5e-6
    _, info0 = model.solve_steady_spec(f, max_iter=300, tol=1e-6)
    assert info0.converged

    hwm0 = read_hwm_mib()
    mem0 = model.memory_bytes
    for budget in (48 * 1024 * 1024, 1024 * 1024 * 1024) * 2:
        rc = model._core.set_precond_max_bytes(model._handle, budget)
        assert rc == 0, f"set_precond_max_bytes failed: {rc}"
        _, info = model.solve_steady_spec(f, max_iter=300, tol=1e-6)
        assert info.converged
        if budget == 1024 * 1024 * 1024:
            assert info.iterations == info0.iterations
            assert model.memory_bytes == mem0

    hwm1 = read_hwm_mib()
    growth_mib = hwm1 - hwm0
    assert growth_mib < 16.0, f"Warm-budget VmHWM grew by {growth_mib:.3f} MiB (expected < 16 MiB)"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Warm-budget alternation VmHWM test failed:\nstderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    )


def test_cli_convert_pushes_variables_and_time_slices_and_handles_over_512mib_trajectory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI convert pushes variable filtering and single-step time_slices into _read_netcdf_dataset."""
    import warnings

    import openlbm.io as io_mod
    from openlbm.cli import main as cli_main
    from openlbm.io import read_grib

    # 1. Verify with a spy that convert --time-index and GRIB2 skip non-sigma reads and pass time_slices
    small_nc = tmp_path / "small_traj_with_diag.nc"
    ntime_s, nlev_s, nlat_s, nlon_s = 4, 2, 4, 8
    sigma_s = np.array([0.8, 0.2], dtype=np.float64)
    lat_s = np.linspace(-60.0, 60.0, nlat_s, dtype=np.float64)
    lon_s = np.linspace(0.0, 360.0 * (1.0 - 1.0 / nlon_s), nlon_s, dtype=np.float64)
    t_s = np.stack(
        [np.full((nlev_s, nlat_s, nlon_s), 250.0 + k, dtype=np.float64) for k in range(ntime_s)]
    )
    ps_s = np.stack(
        [np.full((nlat_s, nlon_s), 101000.0 + 10.0 * k, dtype=np.float64) for k in range(ntime_s)]
    )
    with netCDF4.Dataset(str(small_nc), "w", format="NETCDF4") as ds:
        ds.createDimension("time", ntime_s)
        ds.createDimension("sigma", nlev_s)
        ds.createDimension("plev", 3)
        ds.createDimension("lat", nlat_s)
        ds.createDimension("lon", nlon_s)
        vt = ds.createVariable("time", "f8", ("time",))
        vt.units = "seconds since 2000-01-01 00:00:00"
        vt[:] = np.arange(ntime_s, dtype=np.float64) * 3600.0
        ds.createVariable("sigma", "f8", ("sigma",))[:] = sigma_s
        vp = ds.createVariable("plev", "f8", ("plev",))
        vp.units = "hPa"
        vp.standard_name = "air_pressure"
        vp[:] = [850.0, 500.0, 200.0]
        ds.createVariable("lat", "f8", ("lat",))[:] = lat_s
        ds.createVariable("lon", "f8", ("lon",))[:] = lon_s
        vT = ds.createVariable("T", "f8", ("time", "sigma", "lat", "lon"))
        vT.units = "K"
        vT[:] = t_s
        vps = ds.createVariable("ps", "f8", ("time", "lat", "lon"))
        vps.units = "Pa"
        vps[:] = ps_s
        vz = ds.createVariable("z_p", "f8", ("time", "plev", "lat", "lon"))
        vz.units = "m"
        vz[:] = 5000.0

    calls: list[dict[str, object]] = []
    orig_read_ds = io_mod._read_netcdf_dataset

    def _spy_read_ds(
        ds, *, max_bytes=io_mod.DEFAULT_MAX_IO_BYTES, variables=None, time_slices=None
    ):
        calls.append(
            {
                "variables": tuple(variables) if variables is not None else None,
                "time_slices": dict(time_slices) if time_slices is not None else None,
            }
        )
        return orig_read_ds(ds, max_bytes=max_bytes, variables=variables, time_slices=time_slices)

    monkeypatch.setattr(io_mod, "_read_netcdf_dataset", _spy_read_ds)

    spy = _NetCDFDatasetSpy()
    monkeypatch.setattr(netCDF4, "Dataset", spy.dataset_cls)

    snap_nc = tmp_path / "small_snap1.nc"
    with warnings.catch_warnings(record=True) as caught_nc:
        warnings.simplefilter("always")
        assert cli_main(["convert", str(small_nc), str(snap_nc), "--time-index", "1"]) == 0
    assert spy.open_count == 2  # 1 read (small_nc) + 1 write (snap_nc)
    assert "z_p" not in spy.reads
    assert calls[-1] == {"variables": ("T", "ps"), "time_slices": {"T": 1, "ps": 1}}
    assert any("z_p" in str(w.message) for w in caught_nc)
    loaded_snap = read_netcdf(snap_nc)
    np.testing.assert_array_equal(loaded_snap["fields"]["T"], t_s[1])
    np.testing.assert_array_equal(loaded_snap["fields"]["ps"], ps_s[1])

    spy.reset()
    snap_grib = tmp_path / "small_final.grib2"
    with warnings.catch_warnings(record=True) as caught_grib:
        warnings.simplefilter("always")
        assert cli_main(["convert", str(small_nc), str(snap_grib)]) == 0
    assert spy.open_count == 1
    assert "z_p" not in spy.reads
    assert calls[-1] == {"variables": ("T", "ps"), "time_slices": {"T": 3, "ps": 3}}
    assert any("z_p" in str(w.message) for w in caught_grib)
    assert any(
        "multi-step trajectories (4 time steps)" in str(w.message) and "t=10800s" in str(w.message)
        for w in caught_grib
    )

    monkeypatch.undo()

    # 2. Multi-step trajectory exceeding 512 MiB uncompressed (50-step T63L20, ~705 MiB)
    large_nc = tmp_path / "t63l20_50step.nc"
    ntime, nlev, nlat, nlon = 50, 20, 96, 192
    sigma = np.linspace(0.95, 0.05, nlev, dtype=np.float64)
    lat = np.linspace(-87.0, 87.0, nlat, dtype=np.float64)
    lon = np.linspace(0.0, 360.0 * (1.0 - 1.0 / nlon), nlon, dtype=np.float64)
    with netCDF4.Dataset(str(large_nc), "w", format="NETCDF4") as ds:
        ds.createDimension("time", ntime)
        ds.createDimension("sigma", nlev)
        ds.createDimension("lat", nlat)
        ds.createDimension("lon", nlon)
        vt = ds.createVariable("time", "f8", ("time",))
        vt.units = "seconds since 2000-01-01 00:00:00"
        vt[:] = np.arange(ntime, dtype=np.float64) * 3600.0
        ds.createVariable("sigma", "f8", ("sigma",))[:] = sigma
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        for name, base, units in (
            ("u", 10.0, "m s-1"),
            ("v", -2.0, "m s-1"),
            ("T", 250.0, "K"),
            ("vor", 1e-5, "s-1"),
            ("div", -1e-6, "s-1"),
        ):
            v = ds.createVariable(
                name, "f8", ("time", "sigma", "lat", "lon"), zlib=True, complevel=1
            )
            v.units = units
            v[0] = np.full((nlev, nlat, nlon), base, dtype=np.float64)
            v[-1] = np.full((nlev, nlat, nlon), base + 1.0, dtype=np.float64)
        vps = ds.createVariable("ps", "f8", ("time", "lat", "lon"), zlib=True, complevel=1)
        vps.units = "Pa"
        vps[0] = np.full((nlat, nlon), 101325.0, dtype=np.float64)
        vps[-1] = np.full((nlat, nlon), 101375.0, dtype=np.float64)

    # Confirm full read exceeds the default 512 MiB cap
    with pytest.raises(ValueError, match="max_bytes"):
        read_netcdf(large_nc)

    # Single-snapshot NetCDF4 conversion succeeds within default 512 MiB cap
    large_snap_nc = tmp_path / "t63l20_snap0.nc"
    assert cli_main(["convert", str(large_nc), str(large_snap_nc), "--time-index", "0"]) == 0
    loaded_large_nc = read_netcdf(large_snap_nc)
    assert loaded_large_nc["time"] is None
    assert loaded_large_nc["fields"]["T"].shape == (nlev, nlat, nlon)
    np.testing.assert_array_equal(loaded_large_nc["fields"]["T"], 250.0)
    np.testing.assert_array_equal(loaded_large_nc["fields"]["ps"], 101325.0)

    # Single-snapshot GRIB2 conversion succeeds within default 512 MiB cap
    large_snap_grib = tmp_path / "t63l20_final.grib2"
    with warnings.catch_warnings(record=True) as caught_large:
        warnings.simplefilter("always")
        assert cli_main(["convert", str(large_nc), str(large_snap_grib)]) == 0
    assert any(
        "multi-step trajectories (50 time steps)" in str(w.message)
        and "t=176400s" in str(w.message)
        for w in caught_large
    )
    loaded_large_grib = read_grib(large_snap_grib)
    np.testing.assert_allclose(loaded_large_grib["fields"]["T"], 251.0, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(loaded_large_grib["fields"]["ps"], 101375.0, rtol=1e-4, atol=1.0)


def test_integrate_trajectory_rejects_over_budget_before_allocation() -> None:
    """Over-budget multi-step trajectories raise ValueError in O(1) before any allocation."""
    with DryLBM(truncation=21, nlev=20, num_threads=1) as model:
        forcing_T = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        progress_events: list[dict[str, object]] = []

        with (
            mock.patch.object(
                model, "_initial_state_to_spec", side_effect=AssertionError("must not run")
            ),
            mock.patch.object(
                model, "state_grid_to_spec", side_effect=AssertionError("must not run")
            ),
        ):
            # 2,000,001 snapshots on T21L20 (~610 GiB) must raise ValueError, not MemoryError
            with pytest.raises(ValueError, match="exceeding max_bytes"):
                model.integrate(
                    forcing_T=forcing_T,
                    nsteps=2_000_000,
                    output_interval=1,
                    progress=progress_events.append,
                )

            # INT32_MAX steps with output_interval=1 must fail in O(1) without building a list
            with pytest.raises(ValueError, match="exceeding max_bytes"):
                model.integrate(
                    forcing_T=forcing_T,
                    nsteps=2_147_483_647,
                    output_interval=1,
                    progress=progress_events.append,
                )

        assert progress_events == []


def test_integrate_trajectory_max_bytes_boundary_and_edge_cases() -> None:
    """Verify exact trajectory byte accounting, max_bytes=None opt-out, and edge cases."""
    with DryLBM(truncation=7, nlev=5, num_threads=1) as model:
        forcing_T = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        forcing_T[2, model.nlat // 2, 0] = 1e-5
        per_snap_bytes = (((5 * model.nlev + 1) * model.nlat * model.nlon) + 1) * 8

        # Uneven final chunk: nsteps=10, output_interval=4 -> chunks 4, 4, 2 (nchunks=3, ntime=4)
        exact_bytes_incl = 4 * per_snap_bytes
        with pytest.raises(ValueError, match="exceeding max_bytes"):
            model.integrate(
                forcing_T=forcing_T,
                dt=1800.0,
                nsteps=10,
                output_interval=4,
                include_initial=True,
                max_bytes=exact_bytes_incl - 1,
            )

        res_exact = model.integrate(
            forcing_T=forcing_T,
            dt=1800.0,
            nsteps=10,
            output_interval=4,
            include_initial=True,
            max_bytes=exact_bytes_incl,
        )
        res_unbounded = model.integrate(
            forcing_T=forcing_T,
            dt=1800.0,
            nsteps=10,
            output_interval=4,
            include_initial=True,
            max_bytes=None,
        )
        assert res_exact["u"].shape == (4, model.nlev, model.nlat, model.nlon)
        np.testing.assert_array_equal(res_exact["time"], np.array([0.0, 7200.0, 14400.0, 18000.0]))
        for key in ("u", "v", "vor", "div", "T", "ps", "time"):
            np.testing.assert_array_equal(res_exact[key], res_unbounded[key])
        actual_nbytes = sum(
            res_exact[k].nbytes for k in ("u", "v", "vor", "div", "T", "ps", "time")
        )
        assert actual_nbytes == exact_bytes_incl

        # include_initial=False -> ntime=3
        exact_bytes_excl = 3 * per_snap_bytes
        with pytest.raises(ValueError, match="exceeding max_bytes"):
            model.integrate(
                forcing_T=forcing_T,
                dt=1800.0,
                nsteps=10,
                output_interval=4,
                include_initial=False,
                max_bytes=exact_bytes_excl - 1,
            )
        res_excl = model.integrate(
            forcing_T=forcing_T,
            dt=1800.0,
            nsteps=10,
            output_interval=4,
            include_initial=False,
            max_bytes=exact_bytes_excl,
        )
        assert res_excl["u"].shape == (3, model.nlev, model.nlat, model.nlon)
        np.testing.assert_array_equal(res_excl["time"], np.array([7200.0, 14400.0, 18000.0]))

        # nsteps=0 edge cases
        with pytest.raises(ValueError, match="exceeding max_bytes"):
            model.integrate(
                forcing_T=forcing_T,
                dt=1800.0,
                nsteps=0,
                output_interval=4,
                include_initial=True,
                max_bytes=per_snap_bytes - 1,
            )
        res_zero = model.integrate(
            forcing_T=forcing_T,
            dt=1800.0,
            nsteps=0,
            output_interval=4,
            include_initial=True,
            max_bytes=per_snap_bytes,
        )
        assert res_zero["u"].shape == (1, model.nlev, model.nlat, model.nlon)
        np.testing.assert_array_equal(res_zero["time"], np.array([0.0]))

        with pytest.raises(ValueError, match="nsteps must be >= 1"):
            model.integrate(
                forcing_T=forcing_T,
                dt=1800.0,
                nsteps=0,
                output_interval=4,
                include_initial=False,
            )

        # Single-snapshot mode (output_interval=None) is unaffected by trajectory max_bytes
        res_single = model.integrate(
            forcing_T=forcing_T,
            dt=1800.0,
            nsteps=2,
            output_interval=None,
            max_bytes=1,
        )
        assert res_single["u"].shape == (model.nlev, model.nlat, model.nlon)

        # Invalid max_bytes values are rejected
        for bad_limit in (0, -1, True, False, 1.5, "100"):
            with pytest.raises(ValueError, match="max_bytes must be a positive integer"):
                model.integrate(
                    forcing_T=forcing_T,
                    dt=1800.0,
                    nsteps=2,
                    output_interval=1,
                    max_bytes=bad_limit,  # type: ignore[arg-type]
                )


def test_cli_integrate_trajectory_memory_budget(tmp_path: Path) -> None:
    """CLI `openlbm integrate` rejects over-budget trajectories cleanly and supports --max-bytes."""
    cli = resolve_openlbm_cli()

    # 1) T21L20 proof check: nsteps=2_000_000, output_interval=1 exits 1 without MemoryError
    forcing_t21 = tmp_path / "forcing_t21l20.nc"
    with DryLBM(truncation=21, nlev=20, num_threads=1) as m21:
        q21 = np.zeros((m21.nlev, m21.nlat, m21.nlon), dtype=np.float64)
        write_netcdf(forcing_t21, {"forcing_T": q21}, sigma=m21.sigma, lat=m21.lat, lon=m21.lon)

    out_big = tmp_path / "out_big.nc"
    proc_big = subprocess.run(
        [
            *cli,
            "integrate",
            "-T",
            "21",
            "-L",
            "20",
            "-j",
            "1",
            "--forcing",
            str(forcing_t21),
            "--nsteps",
            "2000000",
            "--output-interval",
            "1",
            "--output",
            str(out_big),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_big.returncode == 1
    assert "openlbm: error:" in proc_big.stderr
    assert "max_bytes" in proc_big.stderr
    assert "MemoryError" not in proc_big.stderr
    assert "Traceback" not in proc_big.stderr
    assert not out_big.exists()

    # 2) T7L5 --max-bytes override: too small fails, exact succeeds, invalid <= 0 fails
    forcing_t7 = tmp_path / "forcing_t7l5.nc"
    with DryLBM(truncation=7, nlev=5, num_threads=1) as m7:
        q7 = np.zeros((m7.nlev, m7.nlat, m7.nlon), dtype=np.float64)
        q7[2, m7.nlat // 2, 0] = 1e-5
        write_netcdf(forcing_t7, {"forcing_T": q7}, sigma=m7.sigma, lat=m7.lat, lon=m7.lon)
        per_snap_bytes = (((5 * m7.nlev + 1) * m7.nlat * m7.nlon) + 1) * 8

    # nsteps=4, output_interval=2, include_initial=True -> 3 snapshots
    exact_bytes = 3 * per_snap_bytes
    out_small_fail = tmp_path / "out_small_fail.nc"
    proc_too_small = subprocess.run(
        [
            *cli,
            "integrate",
            "-T",
            "7",
            "-L",
            "5",
            "-j",
            "1",
            "--forcing",
            str(forcing_t7),
            "--nsteps",
            "4",
            "--output-interval",
            "2",
            "--max-bytes",
            str(exact_bytes - 1),
            "--output",
            str(out_small_fail),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_too_small.returncode == 1
    assert "openlbm: error:" in proc_too_small.stderr
    assert "max_bytes" in proc_too_small.stderr
    assert not out_small_fail.exists()

    out_ok = tmp_path / "out_ok.nc"
    proc_ok = subprocess.run(
        [
            *cli,
            "integrate",
            "-T",
            "7",
            "-L",
            "5",
            "-j",
            "1",
            "--forcing",
            str(forcing_t7),
            "--nsteps",
            "4",
            "--output-interval",
            "2",
            "--max-bytes",
            str(exact_bytes),
            "--output",
            str(out_ok),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, f"stderr:\n{proc_ok.stderr}\nstdout:\n{proc_ok.stdout}"
    assert out_ok.exists()

    for bad_flag in ("0", "-1"):
        proc_bad = subprocess.run(
            [
                *cli,
                "integrate",
                "-T",
                "7",
                "-L",
                "5",
                "-j",
                "1",
                "--forcing",
                str(forcing_t7),
                "--nsteps",
                "2",
                "--max-bytes",
                bad_flag,
                "--output",
                str(tmp_path / f"out_bad_{bad_flag}.nc"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_bad.returncode == 1
        assert "openlbm: error:" in proc_bad.stderr
        assert "max_bytes" in proc_bad.stderr


def test_prepare_basic_state_rejects_over_budget_before_read_with_spies(
    tmp_path: Path,
) -> None:
    """prepare_basic_state rejects over-budget inputs pre-read using small files and metadata spies."""
    import openlbm
    import xarray as xr

    # 1. Small controlled compressed NetCDF4 file with a test-local budget and NetCDF4 read spy.
    nc_path = tmp_path / "reanalysis_small_compressed.nc"
    nlev_in, nlat_in, nlon_in = 4, 8, 16
    plev = np.linspace(100.0, 1000.0, nlev_in, dtype=np.float64)
    lat = np.linspace(90.0, -90.0, nlat_in, dtype=np.float64)
    lon = np.linspace(0.0, 360.0, nlon_in, endpoint=False, dtype=np.float64)

    with netCDF4.Dataset(str(nc_path), "w", format="NETCDF4") as ds:
        ds.createDimension("level", nlev_in)
        ds.createDimension("latitude", nlat_in)
        ds.createDimension("longitude", nlon_in)

        v_lev = ds.createVariable("level", "f8", ("level",))
        v_lev.units = "hPa"
        v_lev[:] = plev
        v_lat = ds.createVariable("latitude", "f8", ("latitude",))
        v_lat.units = "degrees_north"
        v_lat[:] = lat
        v_lon = ds.createVariable("longitude", "f8", ("longitude",))
        v_lon.units = "degrees_east"
        v_lon[:] = lon

        for name, units, val in (
            ("u", "m s-1", 10.0),
            ("v", "m s-1", 0.0),
            ("t", "K", 260.0),
        ):
            v = ds.createVariable(
                name,
                "f4",
                ("level", "latitude", "longitude"),
                zlib=True,
            )
            v.units = units
            v[:] = val

        v_ps = ds.createVariable(
            "sp",
            "f4",
            ("latitude", "longitude"),
            zlib=True,
        )
        v_ps.units = "Pa"
        v_ps[:] = 101325.0

    # Cumulative float64 size of u, v, t is 3 * (4 * 8 * 16 * 8) = 12,288 bytes (+ sp = 13,312 B).
    from xarray.backends.netCDF4_ import NetCDF4ArrayWrapper

    single_3d_bytes = nlev_in * nlat_in * nlon_in * 8
    nc_reads: list[str] = []
    real_getitem = NetCDF4ArrayWrapper.__getitem__

    def _spy_getitem(self, key):
        nc_reads.append(self.variable_name)
        return real_getitem(self, key)

    # Budget fits two 3D fields but not the full request (late-stage sp / 3rd field pushes over):
    # whole-request preflight must deny before reading ANY data variable.
    with mock.patch.object(NetCDF4ArrayWrapper, "__getitem__", _spy_getitem):
        with pytest.raises(ValueError, match="max_bytes"):
            openlbm.prepare_basic_state(
                nc_path, truncation=7, nlev=5, max_bytes=2 * single_3d_bytes
            )
    assert not ({"u", "v", "t", "sp"} & set(nc_reads))

    # Budget fits all 3D fields + coords, but late-stage `sp` pushes cumulative size over budget:
    # whole-request preflight must still deny before reading ANY of u/v/t/sp.
    nc_reads.clear()
    coords_bytes = (nlev_in + nlat_in + nlon_in) * 8
    with mock.patch.object(NetCDF4ArrayWrapper, "__getitem__", _spy_getitem):
        with pytest.raises(ValueError, match="max_bytes"):
            openlbm.prepare_basic_state(
                nc_path,
                truncation=7,
                nlev=5,
                max_bytes=3 * single_3d_bytes + coords_bytes + 64,
            )
    assert not ({"u", "v", "t", "sp"} & set(nc_reads))

    # Sanity-check that the spy observes reads when the budget is sufficient.
    nc_reads.clear()
    with mock.patch.object(NetCDF4ArrayWrapper, "__getitem__", _spy_getitem):
        openlbm.prepare_basic_state(nc_path, truncation=7, nlev=5, max_bytes=64 * 1024)
    assert {"u", "v", "t", "sp"}.issubset(set(nc_reads))

    with pytest.raises(ValueError, match="max_bytes must be a positive integer"):
        openlbm.prepare_basic_state(nc_path, truncation=7, nlev=5, max_bytes=0)

    with pytest.raises(ValueError, match="max_bytes must be a positive integer"):
        openlbm.prepare_basic_state(nc_path, truncation=7, nlev=5, max_bytes=True)

    # 2. Metadata-only lazy xarray spy verifying DEFAULT_MAX_IO_BYTES (512 MiB) with 0 allocation.
    from xarray.backends import BackendArray
    from xarray.core import indexing

    spy_reads: list[str] = []

    class _MetadataOnlySpyArray(BackendArray):
        def __init__(self, name: str, shape: tuple[int, ...], dtype: np.dtype) -> None:
            self._name = name
            self.shape = shape
            self.dtype = dtype

        def __getitem__(self, key):
            spy_reads.append(self._name)
            raise AssertionError(f"Unexpected data read on '{self._name}' during preflight")

    big_shape = (12, 1024, 2048)  # 3 * 192 MiB + 16 MiB = 592 MiB float64 > 512 MiB default
    f4 = np.dtype(np.float32)
    ds_big_meta = xr.Dataset(
        data_vars={
            "u": xr.Variable(
                ("level", "latitude", "longitude"),
                indexing.LazilyIndexedArray(_MetadataOnlySpyArray("u", big_shape, f4)),
                {"units": "m s-1"},
            ),
            "v": xr.Variable(
                ("level", "latitude", "longitude"),
                indexing.LazilyIndexedArray(_MetadataOnlySpyArray("v", big_shape, f4)),
                {"units": "m s-1"},
            ),
            "t": xr.Variable(
                ("level", "latitude", "longitude"),
                indexing.LazilyIndexedArray(_MetadataOnlySpyArray("t", big_shape, f4)),
                {"units": "K"},
            ),
            "sp": xr.Variable(
                ("latitude", "longitude"),
                indexing.LazilyIndexedArray(_MetadataOnlySpyArray("sp", (1024, 2048), f4)),
                {"units": "Pa"},
            ),
        },
        coords={
            "level": ("level", np.linspace(100.0, 1000.0, 12), {"units": "hPa"}),
            "latitude": ("latitude", np.linspace(90.0, -90.0, 1024)),
            "longitude": ("longitude", np.linspace(0.0, 360.0, 2048, endpoint=False)),
        },
    )
    with pytest.raises(ValueError, match="max_bytes"):
        openlbm.prepare_basic_state(ds_big_meta, truncation=21, nlev=5)
    assert spy_reads == []


def test_prepare_basic_state_max_bytes_override_and_none(tmp_path: Path) -> None:
    """prepare_basic_state enforces tight max_bytes and allows explicit higher limit or None."""
    import openlbm
    from openlbm.reanalysis import make_synthetic_reanalysis_dataset

    nc_path = tmp_path / "small_reanalysis.nc"
    ds_syn = make_synthetic_reanalysis_dataset(n_lat=19, n_lon=36)
    ds_syn.to_netcdf(nc_path)

    with pytest.raises(ValueError, match="max_bytes"):
        openlbm.prepare_basic_state(nc_path, truncation=7, nlev=5, max_bytes=1024)

    out_override = openlbm.prepare_basic_state(
        nc_path, truncation=7, nlev=5, max_bytes=8 * 1024 * 1024
    )
    assert set(out_override.data_vars) >= {"u", "v", "T", "ps"}

    out_unbounded = openlbm.prepare_basic_state(nc_path, truncation=7, nlev=5, max_bytes=None)
    np.testing.assert_allclose(out_override["u"].values, out_unbounded["u"].values)


def test_prepare_basic_state_rejects_vlen_compound_and_non_numeric_before_read(
    tmp_path: Path,
) -> None:
    """prepare_basic_state rejects VLType, CompoundType, and non-numeric variables pre-read."""
    import openlbm
    import xarray as xr
    from xarray.backends.netCDF4_ import NetCDF4ArrayWrapper

    nc_reads: list[str] = []
    real_getitem = NetCDF4ArrayWrapper.__getitem__

    def _spy_getitem(self, key):
        nc_reads.append(self.variable_name)
        return real_getitem(self, key)

    # 1. NetCDF4 VLType variable 'u'
    vlen_path = tmp_path / "reanalysis_vlen.nc"
    with netCDF4.Dataset(str(vlen_path), "w", format="NETCDF4") as ds:
        ds.createDimension("level", 2)
        ds.createDimension("latitude", 4)
        ds.createDimension("longitude", 4)
        v_lev = ds.createVariable("level", "f8", ("level",))
        v_lev.units = "hPa"
        v_lev[:] = [200.0, 1000.0]
        v_lat = ds.createVariable("latitude", "f8", ("latitude",))
        v_lat[:] = np.linspace(90.0, -90.0, 4)
        v_lon = ds.createVariable("longitude", "f8", ("longitude",))
        v_lon[:] = np.linspace(0.0, 270.0, 4)
        vlen_t = ds.createVLType(np.float64, "vlen_f64")
        v_u = ds.createVariable("u", vlen_t, ("level", "latitude", "longitude"))
        v_u[0, 0, 0] = np.array([1.0, 2.0])
        v_v = ds.createVariable("v", "f8", ("level", "latitude", "longitude"))
        v_v[:] = 0.0
        v_t = ds.createVariable("t", "f8", ("level", "latitude", "longitude"))
        v_t.units = "K"
        v_t[:] = 260.0
        v_ps = ds.createVariable("sp", "f8", ("latitude", "longitude"))
        v_ps.units = "Pa"
        v_ps[:] = 101325.0

    with mock.patch.object(NetCDF4ArrayWrapper, "__getitem__", _spy_getitem):
        with pytest.raises(ValueError, match="variable-length"):
            openlbm.prepare_basic_state(vlen_path, truncation=7, nlev=5)
    assert not ({"u", "v", "t", "sp"} & set(nc_reads))

    # 2. NetCDF4 CompoundType variable on late-stage 'sp' must fail before reading u/v/t/sp
    compound_path = tmp_path / "reanalysis_compound.nc"
    with netCDF4.Dataset(str(compound_path), "w", format="NETCDF4") as ds:
        ds.createDimension("level", 2)
        ds.createDimension("latitude", 4)
        ds.createDimension("longitude", 4)
        v_lev = ds.createVariable("level", "f8", ("level",))
        v_lev.units = "hPa"
        v_lev[:] = [200.0, 1000.0]
        v_lat = ds.createVariable("latitude", "f8", ("latitude",))
        v_lat[:] = np.linspace(90.0, -90.0, 4)
        v_lon = ds.createVariable("longitude", "f8", ("longitude",))
        v_lon[:] = np.linspace(0.0, 270.0, 4)
        v_u = ds.createVariable("u", "f8", ("level", "latitude", "longitude"))
        v_u[:] = 10.0
        v_v = ds.createVariable("v", "f8", ("level", "latitude", "longitude"))
        v_v[:] = 0.0
        v_t = ds.createVariable("t", "f8", ("level", "latitude", "longitude"))
        v_t.units = "K"
        v_t[:] = 260.0
        comp_dtype = np.dtype([("a", "f8"), ("b", "f8")])
        comp_t = ds.createCompoundType(comp_dtype, "pair_t")
        v_ps = ds.createVariable("sp", comp_t, ("latitude", "longitude"))
        v_ps.units = "Pa"
        v_ps[:] = np.zeros((4, 4), dtype=comp_dtype)

    nc_reads.clear()
    with mock.patch.object(NetCDF4ArrayWrapper, "__getitem__", _spy_getitem):
        with pytest.raises(ValueError, match="compound"):
            openlbm.prepare_basic_state(compound_path, truncation=7, nlev=5)
    assert not ({"u", "v", "t", "sp"} & set(nc_reads))

    # 3. Lazy xarray non-numeric string variable must fail before any .values read
    reads: list[str] = []
    lazy_num = _make_lazy_xarray_var_factory(reads, dtype=np.float64)
    lazy_str = _make_lazy_xarray_var_factory(reads, dtype=None)
    ds_str = xr.Dataset(
        data_vars={
            "u": lazy_str(
                "u", ("level", "latitude", "longitude"), np.full((2, 4, 4), "bad", dtype="<U3")
            ),
            "v": lazy_num("v", ("level", "latitude", "longitude"), np.zeros((2, 4, 4))),
            "t": lazy_num(
                "t", ("level", "latitude", "longitude"), np.full((2, 4, 4), 260.0), {"units": "K"}
            ),
            "sp": lazy_num(
                "sp", ("latitude", "longitude"), np.full((4, 4), 101325.0), {"units": "Pa"}
            ),
        },
        coords={
            "level": ("level", np.array([200.0, 1000.0]), {"units": "hPa"}),
            "latitude": ("latitude", np.linspace(90.0, -90.0, 4)),
            "longitude": ("longitude", np.linspace(0.0, 270.0, 4)),
        },
    )
    with pytest.raises(ValueError, match="non-numeric"):
        openlbm.prepare_basic_state(ds_str, truncation=7, nlev=5)
    assert reads == []


def test_prepare_basic_state_cumulative_split_sources_and_lazy_time_slice() -> None:
    """Cumulative budget spans split sources without reads; time_index charges post-slice shape."""
    import openlbm
    import xarray as xr
    from openlbm.reanalysis import make_synthetic_reanalysis_dataset

    base = make_synthetic_reanalysis_dataset(n_lat=19, n_lon=36)
    u_arr = base["u"].values
    v_arr = base["v"].values
    t_arr = base["t"].values
    ps_arr = base["sp"].values
    single_3d_bytes = u_arr.size * 8

    # 1. Split sources where each variable fits in 2 * single_3d_bytes, but cumulative 3x does not.
    reads: list[str] = []
    lazy_var = _make_lazy_xarray_var_factory(reads, dtype=np.float64)
    coords = {
        "level": base.coords["level"],
        "latitude": base.coords["latitude"],
        "longitude": base.coords["longitude"],
    }
    ds_u = xr.Dataset(
        {"u": lazy_var("u", ("level", "latitude", "longitude"), u_arr, {"units": "m s-1"})},
        coords=coords,
    )
    ds_v = xr.Dataset(
        {"v": lazy_var("v", ("level", "latitude", "longitude"), v_arr, {"units": "m s-1"})},
        coords=coords,
    )
    ds_t = xr.Dataset(
        {"t": lazy_var("t", ("level", "latitude", "longitude"), t_arr, {"units": "K"})},
        coords=coords,
    )
    ds_ps = xr.Dataset(
        {"sp": lazy_var("sp", ("latitude", "longitude"), ps_arr, {"units": "Pa"})},
        coords={"latitude": base.coords["latitude"], "longitude": base.coords["longitude"]},
    )

    with pytest.raises(ValueError, match=r"Cumulative reanalysis dataset size.*max_bytes"):
        openlbm.prepare_basic_state(
            u_source=ds_u,
            v_source=ds_v,
            t_source=ds_t,
            ps_source=ds_ps,
            truncation=7,
            nlev=5,
            max_bytes=2 * single_3d_bytes,
        )
    assert reads == []

    # 2. Multi-timestep 4D dataset: full 4D exceeds max_bytes, but single time_index snapshot fits.
    ntime = 4
    times = np.array(
        ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"], dtype="datetime64[ns]"
    )
    reads_4d: list[str] = []
    lazy_4d = _make_lazy_xarray_var_factory(reads_4d, dtype=np.float64)
    ds_4d = xr.Dataset(
        data_vars={
            "u": lazy_4d(
                "u",
                ("time", "level", "latitude", "longitude"),
                np.repeat(u_arr[None], ntime, axis=0),
                {"units": "m s-1"},
            ),
            "v": lazy_4d(
                "v",
                ("time", "level", "latitude", "longitude"),
                np.repeat(v_arr[None], ntime, axis=0),
                {"units": "m s-1"},
            ),
            "t": lazy_4d(
                "t",
                ("time", "level", "latitude", "longitude"),
                np.repeat(t_arr[None], ntime, axis=0),
                {"units": "K"},
            ),
            "sp": lazy_4d(
                "sp",
                ("time", "latitude", "longitude"),
                np.repeat(ps_arr[None], ntime, axis=0),
                {"units": "Pa"},
            ),
        },
        coords={"time": times, **coords},
    )
    # Full 4D size is ~12 * single_3d_bytes; single snapshot is ~3.1 * single_3d_bytes.
    budget_one_step = 4 * single_3d_bytes
    out = openlbm.prepare_basic_state(
        ds_4d, truncation=7, nlev=5, time_index=1, max_bytes=budget_one_step
    )
    assert set(out.data_vars) >= {"u", "v", "T", "ps"}


def test_prepare_basic_state_hybrid_and_anchor_preflight() -> None:
    """Hybrid coefficients and surface anchors are dtype- and budget-checked before reading."""
    import openlbm
    import xarray as xr
    from openlbm.reanalysis import make_synthetic_hybrid_dataset, make_synthetic_reanalysis_dataset

    # 1. Hybrid dataset with non-numeric 'b' coefficient fails before reading any 3D array
    hyb = make_synthetic_hybrid_dataset(n_lat=19, n_lon=36, use_a_p0=False)
    reads_hyb: list[str] = []
    lazy_num = _make_lazy_xarray_var_factory(reads_hyb, dtype=np.float64)
    lazy_str = _make_lazy_xarray_var_factory(reads_hyb, dtype=None)
    ds_bad_hyb = xr.Dataset(
        data_vars={
            "ua": lazy_num("ua", ("lev", "lat", "lon"), hyb["ua"].values, dict(hyb["ua"].attrs)),
            "va": lazy_num("va", ("lev", "lat", "lon"), hyb["va"].values, dict(hyb["va"].attrs)),
            "ta": lazy_num("ta", ("lev", "lat", "lon"), hyb["ta"].values, dict(hyb["ta"].attrs)),
            "ps": lazy_num("ps", ("lat", "lon"), hyb["ps"].values, dict(hyb["ps"].attrs)),
            "ap": lazy_num("ap", ("lev",), hyb["ap"].values, dict(hyb["ap"].attrs)),
            "b": lazy_str(
                "b", ("lev",), np.full(hyb["b"].shape, "bad", dtype="<U3"), dict(hyb["b"].attrs)
            ),
        },
        coords=hyb.coords,
    )
    with pytest.raises(ValueError, match="non-numeric"):
        openlbm.prepare_basic_state(ds_bad_hyb, truncation=7, nlev=5)
    assert reads_hyb == []

    # 2. Surface anchors charged against shared budget before any .values read
    base = make_synthetic_reanalysis_dataset(n_lat=19, n_lon=36)
    reads_sfc: list[str] = []
    lazy_sfc = _make_lazy_xarray_var_factory(reads_sfc, dtype=np.float64)
    ds_sfc = xr.Dataset(
        data_vars={
            name: lazy_sfc(name, tuple(da.dims), da.values, dict(da.attrs))
            for name, da in base.data_vars.items()
        },
        coords=base.coords,
    )
    core_bytes = (
        base["u"].size
        + base["v"].size
        + base["t"].size
        + base["sp"].size
        + base.coords["level"].size
        + base.coords["latitude"].size
        + base.coords["longitude"].size
    ) * 8
    # Fits core variables, but adding t2m/u10/v10 (3 * 19 * 36 * 8 = 16,416 B) exceeds budget.
    with pytest.raises(ValueError, match="max_bytes"):
        openlbm.prepare_basic_state(
            ds_sfc,
            truncation=7,
            nlev=5,
            use_surface_anchors=True,
            max_bytes=core_bytes + 1024,
        )
    assert reads_sfc == []


def test_open_sources_closes_previously_opened_datasets_on_partial_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_open_sources closes all previously opened datasets if a later open_dataset fails."""
    import xarray as xr
    from openlbm import reanalysis

    ds_syn = reanalysis.make_synthetic_reanalysis_dataset(n_lat=19, n_lon=36)
    u_path = tmp_path / "u.nc"
    v_path = tmp_path / "v.nc"
    missing_path = tmp_path / "missing.nc"
    ds_syn[["u"]].to_netcdf(u_path)
    ds_syn[["v"]].to_netcdf(v_path)

    closed_sources: list[Path] = []
    real_close = xr.Dataset.close

    def _tracked_close(self: xr.Dataset) -> None:
        src = self.encoding.get("source")
        if src is not None:
            closed_sources.append(Path(src).resolve())
        real_close(self)

    monkeypatch.setattr(xr.Dataset, "close", _tracked_close)

    with pytest.raises(FileNotFoundError):
        reanalysis._open_sources(
            {"u": u_path, "v": v_path, "t": missing_path, "ps": u_path, "sfc": None}
        )

    assert closed_sources == [v_path.resolve(), u_path.resolve()]
