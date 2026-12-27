"""Tests for public unit conversion API, opt-in loader convert_units, and openlbm.reanalysis."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import openlbm
import pytest
import xarray as xr
from openlbm import (
    DryLBM,
    convert_fields_to_si,
    interpolate_hybrid_to_sigma,
    interpolate_pressure_to_sigma,
    prepare_basic_state,
    reanalysis,
    regrid_horizontal_to_gaussian,
)
from openlbm.io import write_grib, write_netcdf


def _make_si_basic_state_dataset(model: DryLBM) -> tuple[xr.Dataset, dict[str, np.ndarray]]:
    rng = np.random.default_rng(42)
    shape_3d = (model.nlev, model.nlat, model.nlon)
    shape_2d = (model.nlat, model.nlon)
    u = rng.normal(5.0, 2.0, size=shape_3d)
    v = rng.normal(0.0, 1.5, size=shape_3d)
    t = 260.0 + rng.normal(0.0, 5.0, size=shape_3d)
    ps = 100000.0 + rng.normal(0.0, 500.0, size=shape_2d)
    fields = {"u": u, "v": v, "T": t, "ps": ps}
    ds = model.to_xarray(fields)
    return ds, fields


def test_public_exports() -> None:
    """Top-level openlbm exports convert_fields_to_si, reanalysis, and primary helpers."""
    assert openlbm.convert_fields_to_si is convert_fields_to_si
    assert openlbm.reanalysis is reanalysis
    assert openlbm.prepare_basic_state is prepare_basic_state
    assert openlbm.regrid_horizontal_to_gaussian is regrid_horizontal_to_gaussian
    assert openlbm.interpolate_pressure_to_sigma is interpolate_pressure_to_sigma
    assert openlbm.interpolate_hybrid_to_sigma is interpolate_hybrid_to_sigma

    out_fields, out_attrs = convert_fields_to_si(
        {
            "T": np.array([0.0, 20.0]),
            "ps": np.array([1013.25]),
            "forcing_T": np.array([8.64]),
        },
        {
            "T": {"units": "degC"},
            "ps": {"units": "hPa"},
            "forcing_T": {"units": "K day-1"},
        },
    )
    np.testing.assert_allclose(out_fields["T"], [273.15, 293.15])
    np.testing.assert_allclose(out_fields["ps"], [101325.0])
    np.testing.assert_allclose(out_fields["forcing_T"], [1e-4])
    assert out_attrs["T"]["units"] == "K"
    assert out_attrs["ps"]["units"] == "Pa"
    assert out_attrs["forcing_T"]["units"] == "K s-1"


def test_from_xarray_and_from_netcdf_convert_units(tmp_path: Path) -> None:
    """convert_units=True matches pre-converted SI arrays while default False raises ValueError."""
    with DryLBM(truncation=5, nlev=4) as ref:
        ds_si, si_fields = _make_si_basic_state_dataset(ref)

    ds_non_si = ds_si.copy(deep=True)
    ds_non_si["u"] = (ds_si["u"].dims, si_fields["u"] * 3.6, {"units": "km h-1"})
    ds_non_si["v"] = (ds_si["v"].dims, si_fields["v"], {"units": "m s-1"})
    ds_non_si["T"] = (
        ds_si["T"].dims,
        si_fields["T"] - 273.15,
        {"units": "degC", "standard_name": "air_temperature"},
    )
    ds_non_si["ps"] = (
        ds_si["ps"].dims,
        si_fields["ps"] / 100.0,
        {"units": "hPa", "standard_name": "surface_air_pressure"},
    )

    # Default strict behavior must still raise ValueError with actionable hints.
    with pytest.raises(ValueError, match="convert_units=True") as exc_xr:
        DryLBM.from_xarray(ds_non_si, truncation=5)
    assert "convert_fields_to_si" in str(exc_xr.value)
    assert "openlbm convert" in str(exc_xr.value)

    # Opt-in convert_units=True on from_xarray matches SI inputs identically.
    with DryLBM.from_xarray(ds_si, truncation=5) as m_si:
        bs_si = m_si.get_basic_state()
    with DryLBM.from_xarray(ds_non_si, truncation=5, convert_units=True) as m_conv:
        bs_conv = m_conv.get_basic_state()
    for name in ("u", "v", "T", "ps"):
        np.testing.assert_allclose(bs_conv[name], bs_si[name], rtol=1e-13, atol=1e-12)

    # Same check through NetCDF4 file on disk.
    nc_path = tmp_path / "non_si_basic.nc"
    write_netcdf(
        nc_path,
        {
            "u": si_fields["u"] * 3.6,
            "v": si_fields["v"],
            "T": si_fields["T"] - 273.15,
            "ps": si_fields["ps"] / 100.0,
        },
        sigma=ds_si["sigma"].values,
        sigma_half=ds_si["sigma_half"].values,
        lat=ds_si["lat"].values,
        lon=ds_si["lon"].values,
        attrs={
            "truncation": 5,
            "vertical_coord_type": "sigma",
            "vertical_scheme": "simmons_burridge",
            "hdiff_momentum_mode": "shifted",
        },
        var_attrs={
            "u": {"units": "km h-1"},
            "v": {"units": "m s-1"},
            "T": {"units": "degC", "standard_name": "air_temperature"},
            "ps": {"units": "hPa", "standard_name": "surface_air_pressure"},
        },
    )
    with pytest.raises(ValueError, match="Unsupported units"):
        DryLBM.from_netcdf(nc_path, truncation=5)
    with DryLBM.from_netcdf(nc_path, truncation=5, convert_units=True) as m_nc:
        bs_nc = m_nc.get_basic_state()
    for name in ("u", "v", "T", "ps"):
        np.testing.assert_allclose(bs_nc[name], bs_si[name], rtol=1e-13, atol=1e-12)


@pytest.mark.grib
def test_from_grib_accepts_convert_units_flag(tmp_path: Path) -> None:
    """DryLBM.from_grib accepts convert_units=True and matches default loading."""
    pytest.importorskip("eccodes")
    with DryLBM(truncation=5, nlev=4) as ref:
        _, si_fields = _make_si_basic_state_dataset(ref)
        grib_path = tmp_path / "basic.grib2"
        write_grib(grib_path, si_fields, sigma=ref.sigma, lat=ref.lat, lon=ref.lon)

    with (
        DryLBM.from_grib(
            grib_path,
            truncation=5,
            vertical_scheme="simmons_burridge",
            hdiff_momentum_mode="shifted",
        ) as m_default,
        DryLBM.from_grib(
            grib_path,
            truncation=5,
            vertical_scheme="simmons_burridge",
            hdiff_momentum_mode="shifted",
            convert_units=True,
        ) as m_conv,
    ):
        for name in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(
                m_conv.get_basic_state()[name], m_default.get_basic_state()[name]
            )


def test_read_forcing_and_read_state_convert_units(tmp_path: Path) -> None:
    """read_forcing_xarray, read_forcing, and read_state convert units only when opted in."""
    with DryLBM(truncation=5, nlev=4) as model:
        heating_si = np.full((model.nlev, model.nlat, model.nlon), 2.0 / 86400.0, dtype=np.float64)
        ds_si = model.to_xarray({"forcing_T": heating_si})

        ds_kday = xr.Dataset(
            data_vars={
                "forcing_T": (
                    ("sigma", "lat", "lon"),
                    heating_si * 86400.0,
                    {"units": "K day-1", "standard_name": "tendency_of_air_temperature"},
                )
            },
            coords={"sigma": model.sigma, "lat": model.lat, "lon": model.lon},
            attrs={"vertical_coord_type": "sigma"},
        )

        # Default False raises ValueError with updated hints.
        with pytest.raises(ValueError, match="convert_units=True"):
            model.read_forcing_xarray(ds_kday)

        # Opt-in True produces identical arrays to SI input.
        f_si = model.read_forcing_xarray(ds_si)
        f_conv = model.read_forcing_xarray(ds_kday, convert_units=True)
        assert f_si["forcing_T"] is not None and f_conv["forcing_T"] is not None
        np.testing.assert_allclose(f_conv["forcing_T"], f_si["forcing_T"], rtol=1e-14)

        # Metadata-gated alias `q` with K day-1 is accepted with convert_units=True,
        # while specific humidity `q` in kg kg-1 is still rejected.
        ds_q_heat = xr.Dataset(
            data_vars={"q": (("sigma", "lat", "lon"), heating_si * 86400.0, {"units": "K day-1"})},
            coords={"sigma": model.sigma, "lat": model.lat, "lon": model.lon},
            attrs={"vertical_coord_type": "sigma"},
        )
        with pytest.raises(ValueError):
            model.read_forcing_xarray(ds_q_heat)
        f_q = model.read_forcing_xarray(ds_q_heat, convert_units=True)
        assert f_q["forcing_T"] is not None
        np.testing.assert_allclose(f_q["forcing_T"], heating_si, rtol=1e-14)

        ds_q_humid = xr.Dataset(
            data_vars={
                "q": (("sigma", "lat", "lon"), np.full_like(heating_si, 0.01), {"units": "kg kg-1"})
            },
            coords={"sigma": model.sigma, "lat": model.lat, "lon": model.lon},
            attrs={"vertical_coord_type": "sigma"},
        )
        with pytest.raises(ValueError):
            model.read_forcing_xarray(ds_q_humid, convert_units=True)

        # NetCDF read_forcing with convert_units=True
        f_nc = tmp_path / "forcing_kday.nc"
        write_netcdf(
            f_nc,
            {"forcing_T": heating_si * 86400.0},
            sigma=model.sigma,
            lat=model.lat,
            lon=model.lon,
            var_attrs={"forcing_T": {"units": "K day-1"}},
        )
        with pytest.raises(ValueError):
            model.read_forcing(f_nc)
        f_nc_conv = model.read_forcing(f_nc, convert_units=True)
        assert f_nc_conv["forcing_T"] is not None
        np.testing.assert_allclose(f_nc_conv["forcing_T"], heating_si, rtol=1e-14)

        # NetCDF read_state with convert_units=True uses scale-only conversion for
        # perturbations: 0.0 degC -> 0.0 K (not 273.15 K), while hPa and km h-1 scale.
        t_pert_c = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        t_pert_c[0, 0, 0] = 0.0
        t_pert_c[1, 0, 0] = 2.5
        t_pert_c[2, 0, 0] = -1.5
        ps_pert_pa = np.full((model.nlat, model.nlon), 150.0, dtype=np.float64)
        ps_pert_pa[0, 0] = 0.0
        u_pert_ms = np.full((model.nlev, model.nlat, model.nlon), 1.0, dtype=np.float64)
        s_nc = tmp_path / "state_non_si.nc"
        write_netcdf(
            s_nc,
            {"T": t_pert_c, "ps": ps_pert_pa / 100.0, "u": u_pert_ms * 3.6},
            sigma=model.sigma,
            lat=model.lat,
            lon=model.lon,
            var_attrs={
                "T": {"units": "degC"},
                "ps": {"units": "hPa"},
                "u": {"units": "km h-1"},
            },
        )
        with pytest.raises(ValueError):
            model.read_state(s_nc)
        st = model.read_state(s_nc, convert_units=True)
        assert st["T"] is not None and st["ps"] is not None and st["u"] is not None
        np.testing.assert_allclose(st["T"], t_pert_c, rtol=1e-14, atol=1e-14)
        assert st["T"][0, 0, 0] == 0.0
        np.testing.assert_allclose(st["ps"], ps_pert_pa, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(st["u"], u_pert_ms, rtol=1e-14, atol=1e-14)


def test_convert_units_still_rejects_grid_relative_winds() -> None:
    """x_wind and y_wind remain rejected even when convert_units=True."""
    with DryLBM(truncation=5, nlev=4) as model:
        ds = xr.Dataset(
            data_vars={
                "u": (
                    ("sigma", "lat", "lon"),
                    np.ones((model.nlev, model.nlat, model.nlon)),
                    {"units": "km h-1", "standard_name": "x_wind"},
                ),
            },
            coords={"sigma": model.sigma, "lat": model.lat, "lon": model.lon},
            attrs={
                "vertical_coord_type": "sigma",
                "vertical_scheme": "simmons_burridge",
                "hdiff_momentum_mode": "shifted",
            },
        )
        with pytest.raises(ValueError, match="grid-relative CF wind 'x_wind'"):
            DryLBM.from_xarray(ds, truncation=5, convert_units=True)


def test_regrid_horizontal_to_gaussian_and_mask_propagation() -> None:
    """Horizontal regridding handles descending lat, [-180, 180) lon, NaN propagation, and regional rejection."""
    src_lat = np.linspace(90.0, -90.0, 19, dtype=np.float64)
    src_lon = np.linspace(-180.0, 180.0, 36, endpoint=False, dtype=np.float64)
    field = np.cos(np.deg2rad(src_lat))[:, None] * np.cos(np.deg2rad(src_lon))[None, :]

    with DryLBM(truncation=5, nlev=4) as model:
        remapped = regrid_horizontal_to_gaussian(field, src_lat, src_lon, model.lat, model.lon)
        assert remapped.shape == (model.nlat, model.nlon)
        expected = np.cos(np.deg2rad(model.lat))[:, None] * np.cos(np.deg2rad(model.lon))[None, :]
        np.testing.assert_allclose(remapped, expected, atol=0.03)

        # Single NaN at lat=+10 deg propagates strictly to the affected T5 stencil (~10.57 deg).
        field_nan = field.copy()
        field_nan[8, 18] = np.nan
        remapped_nan = regrid_horizontal_to_gaussian(
            field_nan, src_lat, src_lon, model.lat, model.lon
        )
        assert np.any(np.isnan(remapped_nan))

        # Regional latitude subset must be rejected.
        reg_lat = np.linspace(-30.0, 30.0, 13, dtype=np.float64)
        reg_field = np.ones((reg_lat.size, src_lon.size), dtype=np.float64)
        with pytest.raises(ValueError, match="global latitude coverage is required"):
            regrid_horizontal_to_gaussian(reg_field, reg_lat, src_lon, model.lat, model.lon)


def test_interpolate_pressure_to_sigma_exact_and_guardrails() -> None:
    """Pressure-to-sigma reproduces linear-in-ln(p) profiles and enforces top/underground guards."""
    plev_pa = np.array([1000.0, 10000.0, 50000.0, 85000.0, 95000.0, 100000.0], dtype=np.float64)
    ps_pa = np.array([[98000.0, 101000.0]], dtype=np.float64)
    # Field is exact linear function of ln(p): f(p) = 200 + 20 * ln(p / 1000)
    field_p = np.broadcast_to(
        (200.0 + 20.0 * np.log(plev_pa / 1000.0))[:, None, None], (plev_pa.size, 1, 2)
    ).copy()

    target_sigma = np.array([0.05, 0.5, 0.99], dtype=np.float64)
    # Also test descending plev_pa auto-orientation.
    out, anchored = interpolate_pressure_to_sigma(field_p[::-1], plev_pa[::-1], ps_pa, target_sigma)
    assert not np.any(anchored)
    for k in (0, 1):
        expected = 200.0 + 20.0 * np.log((target_sigma[k] * ps_pa) / 1000.0)
        np.testing.assert_allclose(out[k], expected, rtol=1e-13)
    # Near-surface sigma=0.99 is unbracketed without anchors (970.2 hPa > 950 hPa; 999.9 hPa <= 1000 hPa).
    assert np.isnan(out[2, 0, 0])
    assert np.isfinite(out[2, 0, 1])

    # With anchor, sigma=0.99 at column 0 is cleanly bracketed and marked anchored.
    anchor_p = ps_pa * np.exp(-reanalysis.GRAVITY * 2.0 / (reanalysis.RD_DRY * 290.0))
    anchor_val = 200.0 + 20.0 * np.log(anchor_p / 1000.0)
    out_a, anchored_a = interpolate_pressure_to_sigma(
        field_p, plev_pa, ps_pa, target_sigma, anchor_field=anchor_val, anchor_pressure_pa=anchor_p
    )
    assert anchored_a[2, 0, 0] and not anchored_a[2, 0, 1]
    expected_2 = 200.0 + 20.0 * np.log((target_sigma[2] * ps_pa) / 1000.0)
    np.testing.assert_allclose(out_a[2], expected_2, rtol=1e-13)

    # Top extrapolation must yield NaN.
    out_top, _ = interpolate_pressure_to_sigma(
        field_p, plev_pa, ps_pa, np.array([0.001], dtype=np.float64)
    )
    assert np.all(np.isnan(out_top))


def test_interpolate_hybrid_to_sigma_ap_and_a_p0() -> None:
    """Hybrid-sigma-pressure interpolation handles ap/b and a/b/p0, reversed levels, anchors, and NaNs."""
    p0 = 100000.0
    a = np.array([0.005, 0.05, 0.15, 0.10, 0.02, 0.0], dtype=np.float64)
    b = np.array([0.0, 0.0, 0.10, 0.45, 0.80, 0.96], dtype=np.float64)
    ap = a * p0
    ps_pa = np.array([[90000.0, 101325.0]], dtype=np.float64)

    p_3d = ap[:, None, None] + b[:, None, None] * ps_pa[None, :, :]
    # Exact linear function of ln(p)
    field_hyb = 210.0 + 15.0 * np.log(p_3d / 1000.0)
    target_sigma = np.array([0.05, 0.5, 0.90], dtype=np.float64)

    out_ap, anchored_ap = interpolate_hybrid_to_sigma(field_hyb, ps_pa, target_sigma, ap=ap, b=b)
    out_a, anchored_a = interpolate_hybrid_to_sigma(
        field_hyb[::-1], ps_pa, target_sigma, a=a[::-1], b=b[::-1], p0=p0
    )
    assert not np.any(anchored_ap)
    assert not np.any(anchored_a)
    np.testing.assert_allclose(out_ap, out_a, rtol=1e-14)
    for k in range(target_sigma.size):
        expected = 210.0 + 15.0 * np.log((target_sigma[k] * ps_pa) / 1000.0)
        np.testing.assert_allclose(out_ap[k], expected, rtol=1e-13)

    # Near-surface sigma=0.99 is deeper than b[-1]=0.96 -> NaN without anchor, exact with anchor.
    sigma_deep = np.array([0.99], dtype=np.float64)
    out_no_anc, _ = interpolate_hybrid_to_sigma(field_hyb, ps_pa, sigma_deep, ap=ap, b=b)
    assert np.all(np.isnan(out_no_anc))

    anchor_p = ps_pa * np.exp(-reanalysis.GRAVITY * 2.0 / (reanalysis.RD_DRY * 290.0))
    anchor_val = 210.0 + 15.0 * np.log(anchor_p / 1000.0)
    out_anc, is_anc = interpolate_hybrid_to_sigma(
        field_hyb,
        ps_pa,
        sigma_deep,
        ap=ap,
        b=b,
        anchor_field=anchor_val,
        anchor_pressure_pa=anchor_p,
    )
    assert np.all(is_anc)
    np.testing.assert_allclose(
        out_anc[0], 210.0 + 15.0 * np.log((0.99 * ps_pa) / 1000.0), rtol=1e-13
    )

    # Top extrapolation yields NaN.
    out_top, _ = interpolate_hybrid_to_sigma(
        field_hyb, ps_pa, np.array([0.001], dtype=np.float64), ap=ap, b=b
    )
    assert np.all(np.isnan(out_top))

    # Missing p0 when a is provided raises clear ValueError.
    with pytest.raises(ValueError, match="p0"):
        interpolate_hybrid_to_sigma(field_hyb, ps_pa, target_sigma, a=a, b=b)


def test_prepare_basic_state_pressure_and_hybrid_load_zero_warnings(tmp_path: Path) -> None:
    """prepare_basic_state returns an xarray.Dataset that loads into DryLBM.from_xarray with zero warnings."""
    # 1. Pressure-level dataset (in-memory xarray.Dataset + optional NetCDF output)
    ds_pl = reanalysis.make_synthetic_reanalysis_dataset(n_lat=37, n_lon=72)
    out_nc = tmp_path / "prepared_pl.nc"
    ds_native_pl = prepare_basic_state(
        ds_pl,
        truncation=7,
        nlev=5,
        use_surface_anchors=True,
        output_path=out_nc,
    )
    assert isinstance(ds_native_pl, xr.Dataset)
    assert out_nc.exists()

    with warnings.catch_warnings(record=True) as caught_pl:
        warnings.simplefilter("always")
        with DryLBM.from_xarray(ds_native_pl, spectral_truncate=True) as model_pl:
            assert (model_pl.truncation, model_pl.nlev) == (7, 5)
            bs_pl = model_pl.get_basic_state()
            assert all(np.isfinite(arr).all() for arr in bs_pl.values())
    assert not caught_pl, f"Unexpected warnings: {[str(w.message) for w in caught_pl]}"

    # 2. Hybrid-sigma-pressure datasets (both ap/b and a/b/p0 forms)
    for use_a_p0 in (False, True):
        ds_hyb = reanalysis.make_synthetic_hybrid_dataset(n_lat=37, n_lon=72, use_a_p0=use_a_p0)
        ds_native_hyb = prepare_basic_state(ds_hyb, truncation=7, nlev=5)
        assert isinstance(ds_native_hyb, xr.Dataset)
        with warnings.catch_warnings(record=True) as caught_hyb:
            warnings.simplefilter("always")
            with DryLBM.from_xarray(ds_native_hyb, spectral_truncate=True) as model_hyb:
                assert (model_hyb.truncation, model_hyb.nlev) == (7, 5)
                bs_hyb = model_hyb.get_basic_state()
                assert all(np.isfinite(arr).all() for arr in bs_hyb.values())
        assert not caught_hyb, f"Unexpected warnings: {[str(w.message) for w in caught_hyb]}"


def test_prepare_basic_state_guardrails_mslp_regional_and_top() -> None:
    """prepare_basic_state rejects MSLP, regional latitude subsets, and unbracketed top sigma."""
    ds_pl = reanalysis.make_synthetic_reanalysis_dataset(n_lat=37, n_lon=72)

    # 1. MSLP instead of true ps -> ValueError
    ds_mslp = ds_pl.drop_vars("sp").assign(
        msl=(
            ("latitude", "longitude"),
            ds_pl["sp"].values.copy(),
            {"units": "Pa", "standard_name": "air_pressure_at_mean_sea_level"},
        )
    )
    with pytest.raises(ValueError, match="mean sea-level pressure"):
        prepare_basic_state(ds_mslp, truncation=7, nlev=5, use_surface_anchors=True)

    # 2. Regional latitude subset -> ValueError
    ds_regional = ds_pl.sel(latitude=slice(40.0, -40.0))
    with pytest.raises(ValueError, match="global latitude coverage is required"):
        prepare_basic_state(ds_regional, truncation=7, nlev=5, use_surface_anchors=True)

    # 3. Unbracketed top sigma level -> ValueError
    ds_low_top = ds_pl.sel(level=ds_pl["level"] >= 200.0)
    with pytest.raises(ValueError, match="top extrapolation is disallowed"):
        prepare_basic_state(ds_low_top, truncation=7, nlev=20, use_surface_anchors=True)


def test_model_grid_and_sigma_error_hints_reference_reanalysis() -> None:
    """DryLBM latitude and sigma mismatch errors point callers to openlbm.reanalysis."""
    with DryLBM(truncation=5, nlev=4) as model:
        reg_lat = np.linspace(-90.0, 90.0, model.nlat, dtype=np.float64)
        ds_bad_lat = xr.Dataset(
            data_vars={
                "T": (
                    ("sigma", "lat", "lon"),
                    np.full((model.nlev, model.nlat, model.nlon), 270.0),
                    {"units": "K"},
                )
            },
            coords={"sigma": model.sigma, "lat": reg_lat, "lon": model.lon},
            attrs={
                "vertical_coord_type": "sigma",
                "vertical_scheme": "simmons_burridge",
                "hdiff_momentum_mode": "shifted",
            },
        )
        with pytest.raises(ValueError, match=r"openlbm\.reanalysis\.regrid_horizontal_to_gaussian"):
            DryLBM.from_xarray(ds_bad_lat, truncation=5)

        wrong_sigma = np.linspace(0.9, 0.1, model.nlev, dtype=np.float64)
        ds_bad_sigma = xr.Dataset(
            data_vars={
                "forcing_T": (
                    ("sigma", "lat", "lon"),
                    np.zeros((model.nlev, model.nlat, model.nlon)),
                    {"units": "K s-1"},
                )
            },
            coords={"sigma": wrong_sigma, "lat": model.lat, "lon": model.lon},
            attrs={"vertical_coord_type": "sigma"},
        )
        with pytest.raises(ValueError, match=r"openlbm\.reanalysis\.interpolate_pressure_to_sigma"):
            model.read_forcing_xarray(ds_bad_sigma)


def test_prepare_basic_state_hybrid_formula_terms_ps_resolution_and_validation() -> None:
    """CF hybrid formula_terms resolves and validates the declared ps variable instead of fallback."""
    ds_base = reanalysis.make_synthetic_hybrid_dataset(n_lat=37, n_lon=72, use_a_p0=False)

    # 1. Dataset contains both `ps` (distractor) and `ps_hyb` (declared in formula_terms).
    ps_hyb_vals = ds_base["ps"].values.copy()
    distractor_ps_vals = ps_hyb_vals * 0.85
    ds_declared = ds_base.assign(
        ps_hyb=(
            ("lat", "lon"),
            ps_hyb_vals,
            {"units": "Pa", "long_name": "hybrid_surface_pressure"},
        ),
        ps=(
            ("lat", "lon"),
            distractor_ps_vals,
            {"units": "Pa", "standard_name": "surface_air_pressure"},
        ),
    )
    ds_declared["lev"] = ds_declared["lev"].assign_attrs(formula_terms="ap: ap b: b ps: ps_hyb")
    ds_out = prepare_basic_state(ds_declared, truncation=7, nlev=5)
    # Output ps must match ps_hyb (mean ~1000 hPa), NOT the 0.85x distractor ps.
    assert float(ds_out["ps"].mean()) > 95000.0
    assert abs(float(ds_out["ps"].mean()) - float(ps_hyb_vals.mean())) < 500.0

    # 2. Declared ps missing in dataset must raise ValueError rather than silently selecting `ps`.
    ds_missing_ps = ds_base.copy(deep=True)
    ds_missing_ps["lev"] = ds_missing_ps["lev"].assign_attrs(
        formula_terms="ap: ap b: b ps: missing_ps"
    )
    with pytest.raises(ValueError, match="missing_ps"):
        prepare_basic_state(ds_missing_ps, truncation=7, nlev=5)

    # 3. Declared ps pointing to an MSLP variable must be rejected rather than selecting `ps`.
    ds_mslp_term = ds_base.assign(
        msl=(
            ("lat", "lon"),
            ps_hyb_vals.copy(),
            {"units": "Pa", "standard_name": "air_pressure_at_mean_sea_level"},
        )
    )
    ds_mslp_term["lev"] = ds_mslp_term["lev"].assign_attrs(formula_terms="ap: ap b: b ps: msl")
    with pytest.raises(ValueError, match="mean sea-level pressure"):
        prepare_basic_state(ds_mslp_term, truncation=7, nlev=5)

    # 4. Explicit ps_var conflicting with formula_terms on the same dataset must be rejected.
    with pytest.raises(ValueError, match="conflicts with CF hybrid-coordinate formula_terms"):
        prepare_basic_state(ds_declared, truncation=7, nlev=5, ps_var="ps")


def test_prepare_basic_state_multi_source_hybrid_ps_consistency() -> None:
    """Multi-source hybrid inputs validate normalized ps arrays, grid, time, and declared sources."""
    ds_base = reanalysis.make_synthetic_hybrid_dataset(n_lat=37, n_lon=72, use_a_p0=False)
    ref_out = prepare_basic_state(ds_base, truncation=7, nlev=5)

    # Split into distinct u/v/T datasets, each declaring `ps: ps` in formula_terms.
    ds_u = ds_base[["ua", "ap", "b", "ps"]].copy(deep=True)
    ds_v = ds_base[["va", "ap", "b", "ps"]].copy(deep=True)
    ds_t = ds_base[["ta", "ap", "b", "ps"]].copy(deep=True)

    # 1. Consistent multi-source: ds_v stores ps in hPa on ascending lat and [0, 360) lon.
    lat_asc = ds_v["lat"].values[::-1].copy()
    lon_360 = np.mod(ds_v["lon"].values, 360.0)
    lon_order = np.argsort(lon_360, kind="mergesort")
    ds_v_norm = xr.Dataset(
        data_vars={
            "va": (
                ("lev", "lat", "lon"),
                np.take(ds_v["va"].values[:, ::-1, :], lon_order, axis=-1),
                dict(ds_v["va"].attrs),
            ),
            "ap": (("lev",), ds_v["ap"].values.copy(), dict(ds_v["ap"].attrs)),
            "b": (("lev",), ds_v["b"].values.copy(), dict(ds_v["b"].attrs)),
            "ps": (
                ("lat", "lon"),
                np.take(ds_v["ps"].values[::-1, :], lon_order, axis=-1) / 100.0,
                {"units": "hPa", "standard_name": "surface_air_pressure"},
            ),
        },
        coords={
            "lev": ("lev", ds_v["lev"].values.copy(), dict(ds_v["lev"].attrs)),
            "lat": ("lat", lat_asc, dict(ds_v["lat"].attrs)),
            "lon": ("lon", lon_360[lon_order], dict(ds_v["lon"].attrs)),
        },
    )
    ds_ps_ext = xr.Dataset(
        data_vars={
            "sp": (
                ("lat", "lon"),
                ds_base["ps"].values / 100.0,
                {"units": "hPa", "standard_name": "surface_air_pressure"},
            )
        },
        coords={"lat": ds_base["lat"], "lon": ds_base["lon"]},
    )
    out_consistent = prepare_basic_state(
        u_source=ds_u,
        v_source=ds_v_norm,
        t_source=ds_t,
        ps_source=ds_ps_ext,
        ps_var="sp",
        truncation=7,
        nlev=5,
    )
    for var in ("u", "v", "T", "ps"):
        np.testing.assert_allclose(out_consistent[var].values, ref_out[var].values, rtol=1e-13)

    # Also succeeds with ps_var=None when external ps_source uses alias `sp` matching declared `ps`.
    out_consistent_alias = prepare_basic_state(
        u_source=ds_u,
        v_source=ds_v_norm,
        t_source=ds_t,
        ps_source=ds_ps_ext,
        truncation=7,
        nlev=5,
    )
    np.testing.assert_allclose(out_consistent_alias["ps"].values, ref_out["ps"].values, rtol=1e-13)

    # 2. Consistent split-file CMIP style: 3D datasets declare `ps: ps` without bundling `ps`.
    ds_ps_only = ds_base[["ps"]].copy(deep=True)
    out_split = prepare_basic_state(
        u_source=ds_u.drop_vars("ps"),
        v_source=ds_v.drop_vars("ps"),
        t_source=ds_t.drop_vars("ps"),
        ps_source=ds_ps_only,
        truncation=7,
        nlev=5,
    )
    np.testing.assert_allclose(out_split["ps"].values, ref_out["ps"].values, rtol=1e-13)

    # 3. Inconsistent values: distinct T dataset declares identically named `ps` with different values.
    ds_t_bad_val = ds_t.copy(deep=True)
    ds_t_bad_val["ps"] = (
        ("lat", "lon"),
        ds_t["ps"].values * 0.92,
        dict(ds_t["ps"].attrs),
    )
    with pytest.raises(ValueError, match="Surface pressure values conflict"):
        prepare_basic_state(
            u_source=ds_u,
            v_source=ds_v,
            t_source=ds_t_bad_val,
            ps_source=ds_u,
            truncation=7,
            nlev=5,
        )

    # 4. Inconsistent timestamps on identically named declared `ps` across datasets.
    t0 = np.array([np.datetime64("2020-01-01T00:00:00")])
    t1 = np.array([np.datetime64("2020-01-02T00:00:00")])
    ds_u_t = ds_u.expand_dims(time=t0)
    ds_v_t = ds_v.expand_dims(time=t0)
    # Keep `ta` on t0 while giving declared `ps` a conflicting valid_time coordinate (t1):
    ds_t_bad_ps_time = xr.Dataset(
        data_vars={
            "ta": (("time", "lev", "lat", "lon"), ds_t["ta"].values[None], dict(ds_t["ta"].attrs)),
            "ap": ds_t["ap"],
            "b": ds_t["b"],
            "ps": (
                ("valid_time", "lat", "lon"),
                ds_t["ps"].values[None],
                dict(ds_t["ps"].attrs),
            ),
        },
        coords={
            "time": t0,
            "valid_time": t1,
            "lev": ds_t["lev"],
            "lat": ds_t["lat"],
            "lon": ds_t["lon"],
        },
    )
    with pytest.raises(ValueError, match="Surface pressure timestamp conflict"):
        prepare_basic_state(
            u_source=ds_u_t,
            v_source=ds_v_t,
            t_source=ds_t_bad_ps_time,
            ps_source=ds_u_t,
            time_index=0,
            truncation=7,
            nlev=5,
        )

    # 5. Inconsistent horizontal grid on identically named declared `ps` in T dataset.
    ds_t_bad_grid = xr.Dataset(
        data_vars={
            "ta": ds_t["ta"],
            "ap": ds_t["ap"],
            "b": ds_t["b"],
            "ps": (
                ("latitude", "longitude"),
                ds_t["ps"].values[::2, ::2],
                dict(ds_t["ps"].attrs),
            ),
        },
        coords={
            "lev": ds_t["lev"],
            "lat": ds_t["lat"],
            "lon": ds_t["lon"],
            "latitude": ("latitude", ds_t["lat"].values[::2], dict(ds_t["lat"].attrs)),
            "longitude": ("longitude", ds_t["lon"].values[::2], dict(ds_t["lon"].attrs)),
        },
    )
    with pytest.raises(ValueError, match="Surface pressure horizontal grid conflict"):
        prepare_basic_state(
            u_source=ds_u,
            v_source=ds_v,
            t_source=ds_t_bad_grid,
            ps_source=ds_u,
            truncation=7,
            nlev=5,
        )

    # 6. Externally supplied ps_source disagreeing with declared ps (same name, explicit ps_var,
    #    timestamp mismatch, grid mismatch, and split-file ps_var conflict).
    ds_ext_bad_same_name = xr.Dataset(
        data_vars={
            "ps": (
                ("lat", "lon"),
                ds_base["ps"].values + 500.0,
                dict(ds_base["ps"].attrs),
            )
        },
        coords={"lat": ds_base["lat"], "lon": ds_base["lon"]},
    )
    with pytest.raises(ValueError, match="Surface pressure values conflict"):
        prepare_basic_state(
            ds_base,
            ps_source=ds_ext_bad_same_name,
            truncation=7,
            nlev=5,
        )

    ds_ext_bad_sp = xr.Dataset(
        data_vars={
            "sp": (
                ("lat", "lon"),
                ds_base["ps"].values * 0.95,
                {"units": "Pa", "standard_name": "surface_air_pressure"},
            )
        },
        coords={"lat": ds_base["lat"], "lon": ds_base["lon"]},
    )
    with pytest.raises(ValueError, match="Surface pressure values conflict"):
        prepare_basic_state(
            ds_base,
            ps_source=ds_ext_bad_sp,
            ps_var="sp",
            truncation=7,
            nlev=5,
        )

    ds_ext_bad_time = ds_ps_ext.expand_dims(time=t1)
    with pytest.raises(ValueError, match="Surface pressure timestamp conflict"):
        prepare_basic_state(
            ds_base.expand_dims(time=t0),
            ps_source=ds_ext_bad_time,
            ps_var="sp",
            time_index=0,
            truncation=7,
            nlev=5,
        )

    ds_ext_bad_grid = xr.Dataset(
        data_vars={
            "sp": (
                ("lat", "lon"),
                ds_base["ps"].values[::2, ::2],
                {"units": "Pa", "standard_name": "surface_air_pressure"},
            )
        },
        coords={
            "lat": ("lat", ds_base["lat"].values[::2], dict(ds_base["lat"].attrs)),
            "lon": ("lon", ds_base["lon"].values[::2], dict(ds_base["lon"].attrs)),
        },
    )
    with pytest.raises(ValueError, match="Surface pressure horizontal grid conflict"):
        prepare_basic_state(
            ds_base,
            ps_source=ds_ext_bad_grid,
            ps_var="sp",
            truncation=7,
            nlev=5,
        )

    ds_split_conflict = ds_ps_only.assign(
        sp=(
            ("lat", "lon"),
            ds_base["ps"].values * 0.94,
            {"units": "Pa", "standard_name": "surface_air_pressure"},
        )
    )
    with pytest.raises(ValueError, match="Surface pressure values conflict"):
        prepare_basic_state(
            u_source=ds_u.drop_vars("ps"),
            v_source=ds_v.drop_vars("ps"),
            t_source=ds_t.drop_vars("ps"),
            ps_source=ds_split_conflict,
            ps_var="sp",
            truncation=7,
            nlev=5,
        )


def test_remap_apis_preserve_masked_array_missingness() -> None:
    """Horizontal and vertical remap APIs preserve MaskedArray missingness without interpolating fill values."""
    fill = 1.0e20

    # 1. Horizontal regridding: MaskedArray with extreme fill value matches NaN-masked input.
    src_lat = np.linspace(90.0, -90.0, 19, dtype=np.float64)
    src_lon = np.linspace(-180.0, 180.0, 36, endpoint=False, dtype=np.float64)
    base_h = np.cos(np.deg2rad(src_lat))[:, None] * np.cos(np.deg2rad(src_lon))[None, :]

    mask_h = np.zeros_like(base_h, dtype=bool)
    mask_h[8, 18] = True
    field_h_masked = np.ma.array(np.where(mask_h, fill, base_h), mask=mask_h)
    field_h_nan = np.where(mask_h, np.nan, base_h)

    with DryLBM(truncation=5, nlev=4) as model:
        out_h_masked = regrid_horizontal_to_gaussian(
            field_h_masked, src_lat, src_lon, model.lat, model.lon
        )
        out_h_nan = regrid_horizontal_to_gaussian(
            field_h_nan, src_lat, src_lon, model.lat, model.lon
        )
        assert np.any(np.isnan(out_h_masked))
        np.testing.assert_allclose(out_h_masked, out_h_nan, equal_nan=True)
        finite_vals = out_h_masked[np.isfinite(out_h_masked)]
        assert finite_vals.size > 0
        assert float(np.max(np.abs(finite_vals))) < 10.0

        bad_lat = np.ma.array(src_lat.copy(), mask=np.arange(src_lat.size) == 0)
        with pytest.raises(ValueError, match="non-finite"):
            regrid_horizontal_to_gaussian(base_h, bad_lat, src_lon, model.lat, model.lon)

    # 2. Pressure-to-sigma interpolation: masked field level, masked ps column, and masked anchor.
    plev_pa = np.array([1000.0, 10000.0, 50000.0, 85000.0, 95000.0, 100000.0], dtype=np.float64)
    ps_pa = np.array([[98000.0, 101000.0]], dtype=np.float64)
    field_p = np.broadcast_to(
        (200.0 + 20.0 * np.log(plev_pa / 1000.0))[:, None, None], (plev_pa.size, 1, 2)
    ).copy()
    target_sigma = np.array([0.05, 0.5, 0.99], dtype=np.float64)

    mask_p = np.zeros_like(field_p, dtype=bool)
    mask_p[2, 0, 0] = True  # Mask 500 hPa in column 0 with huge fill value.
    field_p_masked = np.ma.array(np.where(mask_p, fill, field_p), mask=mask_p)
    out_p, _ = interpolate_pressure_to_sigma(field_p_masked, plev_pa, ps_pa, target_sigma)
    # Column 0 at sigma=0.5 (490 hPa) brackets 500 hPa -> must be NaN, not ~1e20.
    assert np.isnan(out_p[1, 0, 0])
    # Column 1 at sigma=0.5 (505 hPa) is unaffected and exact.
    expected_c1 = 200.0 + 20.0 * np.log((0.5 * ps_pa[0, 1]) / 1000.0)
    np.testing.assert_allclose(out_p[1, 0, 1], expected_c1, rtol=1e-13)
    assert float(np.nanmax(np.abs(out_p))) < 1000.0

    # Masked ps column -> entire masked column is NaN.
    ps_masked = np.ma.array([[fill, 101000.0]], mask=[[True, False]])
    out_ps_m, _ = interpolate_pressure_to_sigma(field_p, plev_pa, ps_masked, target_sigma)
    assert np.all(np.isnan(out_ps_m[:, 0, 0]))
    assert np.all(np.isfinite(out_ps_m[:, 0, 1]))

    # Masked anchor field -> must not interpolate hidden anchor fill value.
    anchor_p = ps_pa * np.exp(-reanalysis.GRAVITY * 2.0 / (reanalysis.RD_DRY * 290.0))
    anchor_masked = np.ma.array([[fill, 290.0]], mask=[[True, False]])
    out_anc_p, is_anc_p = interpolate_pressure_to_sigma(
        field_p,
        plev_pa,
        ps_pa,
        target_sigma,
        anchor_field=anchor_masked,
        anchor_pressure_pa=anchor_p,
    )
    assert np.isnan(out_anc_p[2, 0, 0])
    assert not is_anc_p[2, 0, 0]

    # Masked plev_pa / target_sigma must be rejected.
    plev_masked = np.ma.array(plev_pa.copy(), mask=[False, True, False, False, False, False])
    with pytest.raises(ValueError, match="plev_pa"):
        interpolate_pressure_to_sigma(field_p, plev_masked, ps_pa, target_sigma)

    # 3. Hybrid-to-sigma interpolation: masked field level, masked anchor, and masked ps/coeffs.
    p0 = 100000.0
    a = np.array([0.005, 0.05, 0.15, 0.10, 0.02, 0.0], dtype=np.float64)
    b = np.array([0.0, 0.0, 0.10, 0.45, 0.80, 0.96], dtype=np.float64)
    ap = a * p0
    ps_hyb = np.array([[90000.0, 101325.0]], dtype=np.float64)
    p_3d = ap[:, None, None] + b[:, None, None] * ps_hyb[None, :, :]
    field_hyb = 210.0 + 15.0 * np.log(p_3d / 1000.0)
    sigma_hyb = np.array([0.05, 0.5, 0.99], dtype=np.float64)

    mask_hyb = np.zeros_like(field_hyb, dtype=bool)
    mask_hyb[3, 0, 0] = True  # Mask mid-tropospheric level in column 0.
    field_hyb_masked = np.ma.array(np.where(mask_hyb, fill, field_hyb), mask=mask_hyb)
    out_hyb, _ = interpolate_hybrid_to_sigma(field_hyb_masked, ps_hyb, sigma_hyb, ap=ap, b=b)
    assert np.isnan(out_hyb[1, 0, 0])
    expected_hyb_c1 = 210.0 + 15.0 * np.log((0.5 * ps_hyb[0, 1]) / 1000.0)
    np.testing.assert_allclose(out_hyb[1, 0, 1], expected_hyb_c1, rtol=1e-13)
    assert float(np.nanmax(np.abs(out_hyb))) < 1000.0

    # Masked anchor in hybrid interpolation -> stays NaN and unanchored.
    anc_p_hyb = ps_hyb * np.exp(-reanalysis.GRAVITY * 2.0 / (reanalysis.RD_DRY * 290.0))
    anc_f_hyb = np.ma.array([[fill, 290.0]], mask=[[True, False]])
    out_hyb_anc, is_hyb_anc = interpolate_hybrid_to_sigma(
        field_hyb,
        ps_hyb,
        np.array([0.99], dtype=np.float64),
        ap=ap,
        b=b,
        anchor_field=anc_f_hyb,
        anchor_pressure_pa=anc_p_hyb,
    )
    assert np.isnan(out_hyb_anc[0, 0, 0])
    assert not is_hyb_anc[0, 0, 0]
    assert np.isfinite(out_hyb_anc[0, 0, 1])
    assert is_hyb_anc[0, 0, 1]

    # Masked ps_pa and masked hybrid coefficients must be rejected.
    ps_hyb_masked = np.ma.array([[fill, 101325.0]], mask=[[True, False]])
    with pytest.raises(ValueError, match="ps_pa"):
        interpolate_hybrid_to_sigma(field_hyb, ps_hyb_masked, sigma_hyb, ap=ap, b=b)
    b_masked = np.ma.array(b.copy(), mask=[False, True, False, False, False, False])
    with pytest.raises(ValueError, match="finite"):
        interpolate_hybrid_to_sigma(field_hyb, ps_hyb, sigma_hyb, ap=ap, b=b_masked)


def _reference_interpolate_hybrid_to_sigma(
    field_hybrid: np.ndarray,
    ps_pa: np.ndarray,
    target_sigma: np.ndarray,
    *,
    ap: np.ndarray,
    b: np.ndarray,
    anchor_field: np.ndarray | None = None,
    anchor_pressure_pa: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Explicit 3D-materialized reference matching the pre-optimization baseline."""
    field_arr = np.asarray(
        np.ma.filled(np.ma.asarray(field_hybrid, dtype=np.float64), np.nan)
        if np.ma.isMaskedArray(field_hybrid)
        else field_hybrid,
        dtype=np.float64,
    )
    ps_arr = np.asarray(ps_pa, dtype=np.float64)
    ap_pa = np.asarray(ap, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    sigma_arr = np.asarray(target_sigma, dtype=np.float64)

    p_3d = ap_pa[:, None, None] + b_arr[:, None, None] * ps_arr[None, :, :]
    dp = np.diff(p_3d, axis=0)
    if np.all(dp < 0.0):
        p_3d = p_3d[::-1, :, :]
        field_arr = field_arr[::-1, :, :]

    n_hyb, n_lat, n_lon = field_arr.shape
    n_sigma = sigma_arr.shape[0]
    log_p3d = np.log(p_3d)
    geom_above = p_3d <= ps_arr[None, :, :]
    masked_field = np.where(geom_above & np.isfinite(field_arr), field_arr, np.nan)
    has_any = np.any(geom_above, axis=0)
    deepest_idx = (n_hyb - 1) - np.argmax(geom_above[::-1, :, :], axis=0)
    jj, ii = np.meshgrid(np.arange(n_lat), np.arange(n_lon), indexing="ij")
    p_deepest = np.where(has_any, p_3d[deepest_idx, jj, ii], np.nan)
    val_deepest = np.where(has_any, masked_field[deepest_idx, jj, ii], np.nan)
    deepest_valid = has_any & np.isfinite(val_deepest)

    out = np.full((n_sigma, n_lat, n_lon), np.nan, dtype=np.float64)
    anchored = np.zeros((n_sigma, n_lat, n_lon), dtype=bool)
    use_anchor = anchor_field is not None and anchor_pressure_pa is not None
    if use_anchor:
        assert anchor_field is not None and anchor_pressure_pa is not None
        af = np.asarray(anchor_field, dtype=np.float64)
        ap_a = np.asarray(anchor_pressure_pa, dtype=np.float64)
        valid_anchor = (
            deepest_valid
            & np.isfinite(af)
            & np.isfinite(ap_a)
            & (ap_a > p_deepest)
            & (ap_a <= ps_arr)
        )
        log_p_deepest = np.where(valid_anchor, np.log(p_deepest), np.nan)
        log_p_anchor = np.where(valid_anchor, np.log(ap_a), np.nan)

    p_top = p_3d[0]
    for k in range(n_sigma):
        p_t = sigma_arr[k] * ps_arr
        valid_pt = np.isfinite(p_t) & (p_t > 0.0)
        log_pt = np.where(valid_pt, np.log(np.where(valid_pt, p_t, 1.0)), np.nan)
        cnt = np.sum(p_3d <= p_t[None, :, :], axis=0)
        idx_lo = np.clip(cnt - 1, 0, n_hyb - 2)
        idx_hi = idx_lo + 1
        in_range = valid_pt & (p_t >= p_top) & (p_t <= p_deepest)
        val_lo = masked_field[idx_lo, jj, ii]
        val_hi = masked_field[idx_hi, jj, ii]
        both_valid = in_range & np.isfinite(val_lo) & np.isfinite(val_hi)
        w = (log_pt - log_p3d[idx_lo, jj, ii]) / (log_p3d[idx_hi, jj, ii] - log_p3d[idx_lo, jj, ii])
        level_out = np.where(both_valid, (1.0 - w) * val_lo + w * val_hi, np.nan)

        idx_fl = np.clip(cnt - 1, 0, n_hyb - 1)
        fl_hit = valid_pt & (cnt >= 1) & np.isclose(p_t, p_3d[idx_fl, jj, ii], rtol=0.0, atol=1e-9)
        fl_val = masked_field[idx_fl, jj, ii]
        level_out = np.where(fl_hit & np.isfinite(fl_val), fl_val, level_out)

        idx_cl = np.clip(cnt, 0, n_hyb - 1)
        cl_hit = (
            valid_pt & (cnt < n_hyb) & np.isclose(p_t, p_3d[idx_cl, jj, ii], rtol=0.0, atol=1e-9)
        )
        cl_val = masked_field[idx_cl, jj, ii]
        level_out = np.where(cl_hit & np.isfinite(cl_val), cl_val, level_out)

        if use_anchor:
            assert anchor_field is not None and anchor_pressure_pa is not None
            need_anc = (
                valid_pt
                & ~np.isfinite(level_out)
                & valid_anchor
                & (p_t > p_deepest)
                & (p_t <= ap_a)
            )
            w_anc = np.where(
                need_anc,
                (log_pt - log_p_deepest) / np.where(need_anc, log_p_anchor - log_p_deepest, 1.0),
                0.0,
            )
            level_out = np.where(need_anc, (1.0 - w_anc) * val_deepest + w_anc * af, level_out)
            anchored[k] = need_anc

        out[k] = level_out
    return out, anchored


def test_hybrid_binary_search_parity_exact_hits_descending_and_anchors() -> None:
    """Binary-search hybrid interpolation matches 3D reference across ascending/descending, exact hits, holes, and anchors."""
    rng = np.random.default_rng(1234)
    n_hyb, n_lat, n_lon = 15, 6, 8
    # Include an underground level at the bottom (b[-1] = 1.05 -> p > ps) to test deepest-above-ground logic.
    ap = np.array(
        [
            100.0,
            500.0,
            1500.0,
            3500.0,
            6000.0,
            8000.0,
            9000.0,
            8500.0,
            7000.0,
            5000.0,
            3000.0,
            1500.0,
            500.0,
            0.0,
            0.0,
        ],
        dtype=np.float64,
    )
    b = np.array(
        [0.0, 0.0, 0.0, 0.01, 0.05, 0.12, 0.22, 0.35, 0.50, 0.65, 0.78, 0.88, 0.94, 0.97, 1.05],
        dtype=np.float64,
    )
    ps = 95000.0 + rng.uniform(0.0, 7000.0, size=(n_lat, n_lon))
    p_3d = ap[:, None, None] + b[:, None, None] * ps[None, :, :]
    field = 220.0 + 18.0 * np.log(p_3d / 1000.0) + rng.normal(0.0, 2.5, size=(n_hyb, n_lat, n_lon))

    # Inject NaN holes including an interior level and a deepest above-ground level.
    field[5, 1, 2] = np.nan
    field[13, 2, 3] = np.nan  # deepest above-ground level missing -> must block anchoring there

    # Target sigmas include top extrapolation, exact top hit, exact interior hit (within 1e-9),
    # exact deepest above-ground hit (0.97), and anchor zone (0.99).
    sigma_exact_top = float(p_3d[0, 0, 0] / ps[0, 0])
    sigma_exact_mid = float((p_3d[7, 0, 0] + 5e-10) / ps[0, 0])
    target_sigma = np.array(
        [0.0005, sigma_exact_top, 0.15, sigma_exact_mid, 0.5, 0.97, 0.99], dtype=np.float64
    )

    anchor_p = ps * np.exp(-reanalysis.GRAVITY * 2.0 / (reanalysis.RD_DRY * 285.0))
    anchor_val = 285.0 + rng.normal(0.0, 1.0, size=(n_lat, n_lon))
    anchor_val[4, 5] = np.nan

    for flip in (False, True):
        f_in = field[::-1].copy() if flip else field
        ap_in = ap[::-1].copy() if flip else ap
        b_in = b[::-1].copy() if flip else b

        out, anc = interpolate_hybrid_to_sigma(
            f_in,
            ps,
            target_sigma,
            ap=ap_in,
            b=b_in,
            anchor_field=anchor_val,
            anchor_pressure_pa=anchor_p,
        )
        ref_out, ref_anc = _reference_interpolate_hybrid_to_sigma(
            f_in,
            ps,
            target_sigma,
            ap=ap_in,
            b=b_in,
            anchor_field=anchor_val,
            anchor_pressure_pa=anchor_p,
        )

        np.testing.assert_array_equal(np.isnan(out), np.isnan(ref_out))
        np.testing.assert_array_equal(anc, ref_anc)
        finite = np.isfinite(ref_out)
        assert float(np.max(np.abs(out[finite] - ref_out[finite]))) <= 1e-12

        # Also verify shared bracket plan matches the reference identically.
        plan = reanalysis._build_hybrid_bracket_plan(ap_in, b_in, ps, target_sigma)
        plan_out, plan_anc = reanalysis._apply_vertical_bracket_plan(
            plan,
            f_in,
            anchor_field=anchor_val,
            anchor_pressure_pa=anchor_p,
        )
        np.testing.assert_array_equal(np.isnan(plan_out), np.isnan(ref_out))
        np.testing.assert_array_equal(plan_anc, ref_anc)
        assert float(np.max(np.abs(plan_out[finite] - ref_out[finite]))) <= 1e-12


def test_shared_vertical_brackets_isolate_nans_and_preserve_separate_anchors() -> None:
    """Shared bracket plans isolate NaN holes per variable and keep separate p_anchor_uv and p_anchor_t."""
    ds_hyb = reanalysis.make_synthetic_hybrid_dataset(n_lat=19, n_lon=36, use_a_p0=False)
    ps = ds_hyb["ps"].values
    ap = ds_hyb["ap"].values
    b = ds_hyb["b"].values
    u = ds_hyb["ua"].values.copy()
    v = ds_hyb["va"].values.copy()
    t = ds_hyb["ta"].values.copy()

    # Inject a NaN hole in u only; v and T must remain completely finite at that column.
    u[8, 5, 10] = np.nan

    # Use sigma levels including a near-surface level that requires anchoring (0.999 > 0.998).
    target_sigma = np.array([0.05, 0.3, 0.7, 0.999], dtype=np.float64)
    t2m = np.full_like(ps, 285.0)
    u10 = np.full_like(ps, 3.0)
    v10 = np.full_like(ps, -2.0)
    p_anchor_t = ps * np.exp(-reanalysis.GRAVITY * 2.0 / (reanalysis.RD_DRY * t2m))
    p_anchor_uv = ps * np.exp(-reanalysis.GRAVITY * 10.0 / (reanalysis.RD_DRY * t2m))

    plan = reanalysis._build_hybrid_bracket_plan(ap, b, ps, target_sigma)
    u_out, u_anc = reanalysis._apply_vertical_bracket_plan(
        plan, u, anchor_field=u10, anchor_pressure_pa=p_anchor_uv
    )
    v_out, v_anc = reanalysis._apply_vertical_bracket_plan(
        plan, v, anchor_field=v10, anchor_pressure_pa=p_anchor_uv
    )
    t_out, t_anc = reanalysis._apply_vertical_bracket_plan(
        plan, t, anchor_field=t2m, anchor_pressure_pa=p_anchor_t
    )

    # u has a NaN from its hole; v and T are unaffected by u's NaN hole.
    assert np.any(np.isnan(u_out[:, 5, 10]))
    assert np.all(np.isfinite(v_out[:3]))
    assert np.all(np.isfinite(t_out))

    # Separate anchor pressures: 10 m p_anchor_uv (~0.9988*ps) < 0.999*ps < 2 m p_anchor_t (~0.99976*ps),
    # so sigma=0.999 is anchored for T (2 m) but NOT for u/v (10 m)!
    assert np.all(t_anc[3])
    assert not np.any(u_anc[3])
    assert not np.any(v_anc[3])


def test_noop_unit_converters_and_sorted_grid_avoid_copy_and_mutation() -> None:
    """Already-normalized SI arrays and sorted [0, 360) grids skip redundant copies without mutating caller arrays."""
    p_pa = np.array([10000.0, 50000.0, 100000.0], dtype=np.float64)
    t_k = np.array([250.0, 270.0, 290.0], dtype=np.float64)
    u_ms = np.array([-5.0, 0.0, 15.0], dtype=np.float64)

    p_orig = p_pa.copy()
    t_orig = t_k.copy()
    u_orig = u_ms.copy()

    p_out = reanalysis._convert_pressure_to_pa(p_pa, "Pa", "p")
    t_out = reanalysis._convert_temperature_to_k(t_k, "K", "T")
    u_out = reanalysis._convert_wind_to_ms(u_ms, "m s-1", "u")

    assert p_out is p_pa
    assert t_out is t_k
    assert u_out is u_ms

    lat = np.linspace(-90.0, 90.0, 19, dtype=np.float64)
    lon = np.linspace(0.0, 360.0, 36, endpoint=False, dtype=np.float64)
    field = np.ones((4, 19, 36), dtype=np.float64)
    field_orig = field.copy()

    arr_norm, lat_norm, lon_norm = reanalysis._normalize_lat_lon_grid(field, lat, lon)
    assert arr_norm is field
    np.testing.assert_array_equal(lat_norm, lat)
    np.testing.assert_array_equal(lon_norm, lon)

    # End-to-end prepare_basic_state with SI [0, 360) inputs must not mutate caller arrays.
    ds_base = reanalysis.make_synthetic_hybrid_dataset(n_lat=19, n_lon=36)
    lat_asc = ds_base["lat"].values[::-1].copy()
    lon_360 = np.linspace(0.0, 360.0, 36, endpoint=False, dtype=np.float64)
    u_arr = ds_base["ua"].values[:, ::-1, :].copy()
    v_arr = ds_base["va"].values[:, ::-1, :].copy()
    t_arr = ds_base["ta"].values[:, ::-1, :].copy()
    ps_arr = ds_base["ps"].values[::-1, :].copy()
    u_snap, v_snap, t_snap, ps_snap = u_arr.copy(), v_arr.copy(), t_arr.copy(), ps_arr.copy()

    ds_si = xr.Dataset(
        data_vars={
            "u": (("lev", "lat", "lon"), u_arr, {"units": "m s-1"}),
            "v": (("lev", "lat", "lon"), v_arr, {"units": "m s-1"}),
            "t": (("lev", "lat", "lon"), t_arr, {"units": "K"}),
            "ps": (("lat", "lon"), ps_arr, {"units": "Pa"}),
            "ap": (("lev",), ds_base["ap"].values.copy(), {"units": "Pa"}),
            "b": (("lev",), ds_base["b"].values.copy(), {"units": "1"}),
        },
        coords={"lev": ds_base["lev"].values.copy(), "lat": lat_asc, "lon": lon_360},
    )
    ds_prepared = prepare_basic_state(ds_si, truncation=7, nlev=5)
    assert all(np.isfinite(ds_prepared[k].values).all() for k in ("u", "v", "T", "ps"))
    np.testing.assert_array_equal(u_arr, u_snap)
    np.testing.assert_array_equal(v_arr, v_snap)
    np.testing.assert_array_equal(t_arr, t_snap)
    np.testing.assert_array_equal(ps_arr, ps_snap)
    np.testing.assert_array_equal(p_pa, p_orig)
    np.testing.assert_array_equal(t_k, t_orig)
    np.testing.assert_array_equal(u_ms, u_orig)
    np.testing.assert_array_equal(field, field_orig)


def test_interpolate_hybrid_to_sigma_memory_budget_1deg_l137() -> None:
    """tracemalloc peak in interpolate_hybrid_to_sigma on 1 deg L137 stays at or below 30 MiB."""
    import tracemalloc

    n_hyb, n_lat, n_lon = 137, 181, 360
    eta = np.linspace(0.0001, 0.998, n_hyb, dtype=np.float64)
    b = np.clip((eta - 0.1) / 0.9, 0.0, 1.0) ** 1.5
    ap = np.maximum(eta - b, 0.0) * 100000.0
    lat = np.linspace(90.0, -90.0, n_lat, dtype=np.float64)
    ps = np.full((n_lat, n_lon), 101325.0, dtype=np.float64) - 5000.0 * (
        np.cos(np.deg2rad(lat))[:, None] ** 2
    )
    field = np.full((n_hyb, n_lat, n_lon), 260.0, dtype=np.float64)
    target_sigma = np.linspace(0.05, 0.99, 20, dtype=np.float64)

    tracemalloc.start()
    try:
        out, anchored = interpolate_hybrid_to_sigma(field, ps, target_sigma, ap=ap, b=b)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert out.shape == (20, n_lat, n_lon)
    assert not np.any(anchored)
    assert peak_bytes / (1024**2) <= 30.0


def test_hybrid_realized_float64_monotonicity_regression() -> None:
    """Nearly identical hybrid coefficients collapsing in float64 must be rejected."""
    ps = np.array([[50000.0, 100000.0], [100000.0, 100000.0]], dtype=np.float64)
    # dap = 1e-12 > 0, db = 0, so dap + db * ps > 0 in 1D, but at ps = 100000 Pa
    # fl(10000.0 + 0.5 * 100000.0) == fl((10000.0 + 1e-12) + 0.5 * 100000.0) == 60000.0.
    ap = np.array([10000.0, 10000.0 + 1e-12, 50000.0], dtype=np.float64)
    b = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    field = np.ones((3, 2, 2), dtype=np.float64)
    target_sigma = np.array([0.5, 0.8], dtype=np.float64)

    with pytest.raises(ValueError, match="strictly monotonic"):
        interpolate_hybrid_to_sigma(field, ps, target_sigma, ap=ap, b=b)

    with pytest.raises(ValueError, match="strictly monotonic"):
        interpolate_hybrid_to_sigma(field[::-1], ps, target_sigma, ap=ap[::-1], b=b[::-1])

    with pytest.raises(ValueError, match="strictly monotonic"):
        reanalysis._build_hybrid_bracket_plan(ap, b, ps, target_sigma)

    # Also verify a case strictly monotonic at ps_min and ps_max (1 ULP apart in float64)
    # where np.log(p_hi) == np.log(p_lo) does not trigger divide-by-zero / invalid warnings.
    p_lo = 60000.0
    p_hi = float(np.nextafter(p_lo, np.inf))
    assert p_hi > p_lo
    ap_1ulp = np.array([p_lo, p_hi, 90000.0], dtype=np.float64)
    b_zero = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    ps_uni = np.full((2, 2), 100000.0, dtype=np.float64)
    with np.errstate(invalid="raise", divide="raise"):
        out_1ulp, anc_1ulp = interpolate_hybrid_to_sigma(
            field, ps_uni, np.array([0.6, 0.75]), ap=ap_1ulp, b=b_zero
        )
        plan_1ulp = reanalysis._build_hybrid_bracket_plan(
            ap_1ulp, b_zero, ps_uni, np.array([0.6, 0.75])
        )
        out_plan, anc_plan = reanalysis._apply_vertical_bracket_plan(plan_1ulp, field)
    np.testing.assert_allclose(out_1ulp, 1.0)
    np.testing.assert_allclose(out_plan, 1.0)
    assert not np.any(anc_1ulp)
    assert not np.any(anc_plan)


def test_interpolation_nonfinite_endpoints_no_invalid_warnings() -> None:
    """Missing/non-finite endpoints preserve NaN output without invalid arithmetic warnings."""
    ps = np.full((2, 3), 100000.0, dtype=np.float64)
    plev = np.array([10000.0, 50000.0, 90000.0, 105000.0], dtype=np.float64)
    ap = plev.copy()
    b = np.zeros_like(plev)
    target_sigma = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 0.95], dtype=np.float64)

    field = np.full((4, 2, 3), 250.0, dtype=np.float64)
    # Place inf, -inf, and NaN at endpoints, exact hits, deepest above-ground, and underground.
    field[0, 0, 0] = np.inf  # top endpoint = +inf (triggers 0 * inf at sigma=0.5)
    field[1, 0, 1] = -np.inf  # interior endpoint = -inf (triggers 0 * -inf at sigma=0.1)
    field[0, 0, 2] = np.inf
    field[1, 0, 2] = -np.inf  # opposing infinities (triggers inf + (-inf))
    field[1, 1, 0] = np.nan  # NaN endpoint
    field[2, 1, 1] = np.inf  # deepest above-ground = +inf
    field[3, :, :] = np.inf  # underground level = +inf

    anchor_field = np.full((2, 3), 280.0, dtype=np.float64)
    anchor_field[0, 0] = np.inf  # non-finite anchor at column with valid deepest level
    anchor_field[0, 1] = -np.inf
    anchor_field[1, 0] = np.nan
    anchor_p = np.full((2, 3), 99000.0, dtype=np.float64)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(invalid="raise", divide="raise"):
            out_p, anc_p = interpolate_pressure_to_sigma(
                field,
                plev,
                ps,
                target_sigma,
                anchor_field=anchor_field,
                anchor_pressure_pa=anchor_p,
            )
            out_h, anc_h = interpolate_hybrid_to_sigma(
                field,
                ps,
                target_sigma,
                ap=ap,
                b=b,
                anchor_field=anchor_field,
                anchor_pressure_pa=anchor_p,
            )
            plan_p = reanalysis._build_pressure_bracket_plan(plev, ps, target_sigma)
            out_pp, anc_pp = reanalysis._apply_vertical_bracket_plan(
                plan_p, field, anchor_field=anchor_field, anchor_pressure_pa=anchor_p
            )
            plan_h = reanalysis._build_hybrid_bracket_plan(ap, b, ps, target_sigma)
            out_hp, anc_hp = reanalysis._apply_vertical_bracket_plan(
                plan_h, field, anchor_field=anchor_field, anchor_pressure_pa=anchor_p
            )

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []

    # All four code paths must match identically (including NaN and anchored masks).
    for out_cand, anc_cand in ((out_h, anc_h), (out_pp, anc_pp), (out_hp, anc_hp)):
        np.testing.assert_array_equal(np.isnan(out_cand), np.isnan(out_p))
        np.testing.assert_allclose(out_cand, out_p, equal_nan=True, rtol=0.0, atol=1e-12)
        np.testing.assert_array_equal(anc_cand, anc_p)

    # Non-finite endpoints yield NaN in their adjacent brackets, while finite exact hits survive.
    assert np.isnan(out_p[0, 0, 0])  # exact hit on +inf level -> NaN
    assert np.isnan(out_p[1, 0, 0])  # bracket (0, 1) with +inf endpoint -> NaN
    assert out_p[2, 0, 0] == pytest.approx(250.0)  # exact hit on finite level 1 -> 250.0
    assert np.isnan(out_p[1, 0, 2])  # opposing infinities -> NaN
    assert np.isnan(out_p[5, 0, 0])  # +inf anchor -> NaN (not anchored)
    assert not anc_p[5, 0, 0]
    assert np.isnan(out_p[5, 1, 1])  # +inf deepest above-ground -> NaN (not anchored)
    assert not anc_p[5, 1, 1]
    assert np.isfinite(out_p[5, 1, 2])  # valid column uses anchor
    assert anc_p[5, 1, 2]


def test_import_openlbm_and_numpy_reanalysis_helpers_without_xarray() -> None:
    """import openlbm and pure-NumPy reanalysis helpers work when xarray is unavailable."""
    import os
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parent.parent
    python_dir = repo_root / "python"
    env = os.environ.copy()
    existing_pypath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{python_dir}{os.pathsep}{existing_pypath}" if existing_pypath else str(python_dir)
    )

    code = """
import inspect
import sys
sys.modules["xarray"] = None

import numpy as np
import openlbm

# Signature inspection must not eagerly import xarray.
assert "source" in inspect.signature(openlbm.prepare_basic_state).parameters

# Pure-NumPy reanalysis helpers must work without xarray.
src_lat = np.linspace(90.0, -90.0, 5)
src_lon = np.linspace(0.0, 360.0, 8, endpoint=False)
dst_lat = np.array([45.0, 0.0, -45.0])
dst_lon = np.linspace(0.0, 360.0, 4, endpoint=False)
field = np.ones((5, 8), dtype=np.float64) * 280.0
regridded = openlbm.regrid_horizontal_to_gaussian(field, src_lat, src_lon, dst_lat, dst_lon)
assert regridded.shape == (3, 4)
assert np.allclose(regridded, 280.0)

plev_pa = np.array([10000.0, 50000.0, 100000.0], dtype=np.float64)
ps_pa = np.full((1, 2), 100000.0, dtype=np.float64)
p_field = np.broadcast_to(np.array([220.0, 260.0, 290.0])[:, None, None], (3, 1, 2)).copy()
sigma = np.array([0.2, 0.5, 0.9], dtype=np.float64)
interp_p, _ = openlbm.interpolate_pressure_to_sigma(p_field, plev_pa, ps_pa, sigma)
assert interp_p.shape == (3, 1, 2)
assert np.all(np.isfinite(interp_p))

ap = np.array([10000.0, 5000.0, 0.0], dtype=np.float64)
b = np.array([0.0, 0.45, 1.0], dtype=np.float64)
interp_h, _ = openlbm.interpolate_hybrid_to_sigma(p_field, ps_pa, sigma, ap=ap, b=b)
assert interp_h.shape == (3, 1, 2)
assert np.all(np.isfinite(interp_h))

# xarray-dependent reanalysis entry points must raise actionable ImportError.
for fn in (
    lambda: openlbm.prepare_basic_state(source="nonexistent.nc"),
    openlbm.reanalysis.make_synthetic_reanalysis_dataset,
    openlbm.reanalysis.make_synthetic_hybrid_dataset,
):
    try:
        fn()
    except ImportError as exc:
        msg = str(exc)
        assert "python -m pip install 'openlbm[xarray]'" in msg, msg
        assert "python -m pip install xarray" in msg, msg
    else:
        raise AssertionError("Expected ImportError when xarray is unavailable")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_reconstruct_fu_forcing_help_and_missing_scipy_error(tmp_path: Path) -> None:
    """examples/reconstruct_fu_forcing.py --help works without SciPy and errors clearly when run."""
    import subprocess
    import sys

    script = Path(__file__).resolve().parent.parent / "examples" / "reconstruct_fu_forcing.py"

    help_code = f"""
import runpy, sys
sys.modules["scipy"] = None
sys.modules["scipy.optimize"] = None
sys.argv = [{str(script)!r}, "--help"]
runpy.run_path({str(script)!r}, run_name="__main__")
"""
    proc_help = subprocess.run(
        [sys.executable, "-c", help_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_help.returncode == 0, f"stdout:\n{proc_help.stdout}\nstderr:\n{proc_help.stderr}"
    assert "--eps" in proc_help.stdout
    assert "--output" in proc_help.stdout

    run_code = f"""
import runpy, sys
sys.modules["scipy"] = None
sys.modules["scipy.optimize"] = None
sys.argv = [
    {str(script)!r},
    "--eps",
    {str(tmp_path / "dummy.eps")!r},
    "--output",
    {str(tmp_path / "out")!r},
]
try:
    runpy.run_path({str(script)!r}, run_name="__main__")
except ImportError as exc:
    msg = str(exc)
    assert "python -m pip install 'openlbm[aim]'" in msg, msg
    assert "python -m pip install scipy" in msg, msg
else:
    raise AssertionError("Expected ImportError when scipy is unavailable")
"""
    proc_run = subprocess.run(
        [sys.executable, "-c", run_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_run.returncode == 0, f"stdout:\n{proc_run.stdout}\nstderr:\n{proc_run.stderr}"


def test_public_reanalysis_type_hints_resolve_at_runtime() -> None:
    """Public reanalysis annotations resolve via typing.get_type_hints() when xarray is installed."""
    import os
    import typing

    import openlbm

    prepare_hints = typing.get_type_hints(openlbm.prepare_basic_state)
    assert prepare_hints["return"] is xr.Dataset
    expected_source_args = {xr.Dataset, str, os.PathLike[str], type(None)}
    for param in ("source", "u_source", "v_source", "t_source", "ps_source", "surface_source"):
        assert set(typing.get_args(prepare_hints[param])) == expected_source_args

    for fn in (
        openlbm.reanalysis.make_synthetic_reanalysis_dataset,
        openlbm.reanalysis.make_synthetic_hybrid_dataset,
    ):
        assert typing.get_type_hints(fn)["return"] is xr.Dataset

    for fn in (
        openlbm.regrid_horizontal_to_gaussian,
        openlbm.interpolate_pressure_to_sigma,
        openlbm.interpolate_hybrid_to_sigma,
    ):
        hints = typing.get_type_hints(fn)
        assert "return" in hints
