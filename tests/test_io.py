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
        for expected in ("forcing_vor", "forcing_div", "forcing_T", "forcing_ps", "heating", "q"):
            assert expected in msg

        # Opting in via allow_empty=True returns all-None forcing dictionary
        empty_forcing = model.read_forcing(nc_path, allow_empty=True)
        assert all(v is None for v in empty_forcing.values())


def test_forcing_alias_matching(tmp_io_dir: Path) -> None:
    """DryLBM.read_forcing resolves CF and climate forcing aliases case-insensitively."""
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
                "Q": q_arr,
                "Vorticity": vor_arr,
                "divergence": div_arr,
                "surface_air_pressure": ps_arr,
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

        # Also verify diabatic_heating, heating, and q1
        for alias_name in ("heating", "diabatic_heating", "Q1"):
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
            v_f.standard_name = "atmosphere_relative_vorticity"
            v_f[:] = vor_f

        forcing = ref.read_forcing(nc_f)
        np.testing.assert_allclose(forcing["forcing_vor"], vor_f)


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

        # Forcing with both forcing_T and Q
        nc_f = tmp_io_dir / "ambiguous_forcing.nc"
        write_netcdf(
            nc_f,
            {"forcing_T": arr * 1e-7, "Q": arr * 2e-7},
            sigma=ref.sigma,
            lat=ref.lat,
            lon=ref.lon,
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

        good_forcing = tmp_io_dir / "good_forcing_Q.nc"
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        write_netcdf(
            good_forcing,
            {"Q": Q},
            sigma=model.sigma,
            lat=model.lat,
            lon=model.lon,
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
    out_bs_bad = tmp_io_dir / "should_not_exist_bs.nc"
    rc_bs = cli_main(
        [
            "solve",
            "-T",
            "10",
            "-L",
            "5",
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

    # solve with Q forcing alias succeeds and produces non-zero physical response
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

