"""Units and vertical coordinates must survive reading, writing and converting files."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from openlbm import DryLBM, read_grib, read_netcdf, write_grib, write_netcdf
from openlbm.cli import main as cli_main
from openlbm.io import _parse_unit, convert_fields_to_si

pytest.importorskip("netCDF4")

NLEV = 4


@pytest.fixture(scope="module")
def model():
    with DryLBM(truncation=5, nlev=NLEV) as m:
        yield m


@pytest.fixture(scope="module")
def state(model: DryLBM) -> dict[str, np.ndarray]:
    lat = np.deg2rad(model.lat)[None, :, None]
    shape = (NLEV, model.nlat, model.nlon)
    level = np.arange(NLEV)[:, None, None]
    return {
        "u": np.broadcast_to((10.0 + 5.0 * level) * np.cos(lat), shape).copy(),
        "v": np.zeros(shape),
        "T": np.broadcast_to(290.0 - 20.0 * level - 10.0 * np.sin(lat) ** 2, shape).copy(),
        "ps": np.broadcast_to(1.0e5 + 500.0 * np.cos(lat[0]), shape[1:]).copy(),
    }


def _write_nc(
    path: Path,
    model: DryLBM,
    variables: Mapping[str, tuple[np.ndarray, Mapping[str, Any]]],
    *,
    vertical: tuple[str, np.ndarray, Mapping[str, Any]] | None = None,
) -> Path:
    import netCDF4

    if vertical is None:
        vertical = ("sigma", model.sigma, {"standard_name": "atmosphere_sigma_coordinate"})
    lev_name, lev, lev_attrs = vertical
    with netCDF4.Dataset(str(path), "w") as ds:
        for name, values, attrs in (
            (lev_name, lev, lev_attrs),
            ("lat", model.lat, {"units": "degrees_north"}),
            ("lon", model.lon, {"units": "degrees_east"}),
        ):
            ds.createDimension(name, len(values))
            if attrs is not None:
                var = ds.createVariable(name, "f8", (name,))
                var.setncatts(dict(attrs))
                var[:] = values
        for name, (values, attrs) in variables.items():
            dims = (lev_name, "lat", "lon") if values.ndim == 3 else ("lat", "lon")
            var = ds.createVariable(name, "f8", dims)
            var.setncatts(dict(attrs))
            var[:] = values
    return path


def _write_grib_levels(path: Path, model: DryLBM, state, surface: int, scale: int, values) -> Path:
    """Write u, v and T on the given GRIB2 fixed-surface type."""
    ec = pytest.importorskip("eccodes")
    sigma_path = path.with_name("sigma_" + path.name)
    fields = {k: state[k] for k in ("u", "v", "T")}
    write_grib(sigma_path, fields, sigma=model.sigma, lat=model.lat, lon=model.lon)
    with open(sigma_path, "rb") as fin, open(path, "wb") as fout:
        for i in range(3 * NLEV):
            h = ec.codes_grib_new_from_file(fin)
            ec.codes_set_long(h, "typeOfFirstFixedSurface", surface)
            ec.codes_set_long(h, "scaleFactorOfFirstFixedSurface", scale)
            ec.codes_set_long(h, "scaledValueOfFirstFixedSurface", int(values[i % NLEV]))
            fout.write(ec.codes_get_message(h))
            ec.codes_release(h)
    return path


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("K", ("K", 1.0, 0.0)),
        ("degrees_K", ("K", 1.0, 0.0)),
        ("deg K", ("K", 1.0, 0.0)),
        ("N/m^2", ("Pa", 1.0, 0.0)),
        ("m\N{MIDDLE DOT}s-1", ("m s-1", 1.0, 0.0)),
        ("rad s^{-1}", ("s-1", 1.0, 0.0)),
        ("/s", ("s-1", 1.0, 0.0)),
        ("dimensionless", ("1", 1.0, 0.0)),
        ("Numeric", ("1", 1.0, 0.0)),
        ("s ** -1", ("s-1", 1.0, 0.0)),
        ("meters per second", ("m s-1", 1.0, 0.0)),
        ("m s\N{SUPERSCRIPT MINUS}\N{SUPERSCRIPT ONE}", ("m s-1", 1.0, 0.0)),
        ("(m/s)", ("m s-1", 1.0, 0.0)),
        ("kg m**-1 s**-2", ("Pa", 1.0, 0.0)),
        ("degC", ("K", 1.0, 273.15)),
        ("degrees Celsius", ("K", 1.0, 273.15)),
        ("hPa", ("Pa", 100.0, 0.0)),
        ("millibars", ("Pa", 100.0, 0.0)),
        ("0.01 Pa", ("Pa", 0.01, 0.0)),
        ("m s**-1", ("m s-1", 1.0, 0.0)),
        ("m.s-1", ("m s-1", 1.0, 0.0)),
        ("km/h", ("m s-1", 1000.0 / 3600.0, 0.0)),
        ("knots", ("m s-1", 1852.0 / 3600.0, 0.0)),
        ("K day-1", ("K s-1", 1.0 / 86400.0, 0.0)),
        ("degC/day", ("K s-1", 1.0 / 86400.0, 0.0)),
        ("hPa day^-1", ("Pa s-1", 100.0 / 86400.0, 0.0)),
        ("1e-5 s-1", ("s-1", 1.0e-5, 0.0)),
        ("10^-5 s^-1", ("s-1", 1.0e-5, 0.0)),
        ("s-1 day-1", ("s-2", 1.0 / 86400.0, 0.0)),
        ("1/s2", ("s-2", 1.0, 0.0)),
        ("1", ("1", 1.0, 0.0)),
    ],
)
def test_parse_unit(raw: str, expected: tuple[str, float, float]) -> None:
    parsed = _parse_unit(raw)
    assert parsed is not None and parsed[0] == expected[0]
    assert parsed[1:] == pytest.approx(expected[1:], rel=1e-15)


@pytest.mark.parametrize(
    "raw",
    [
        "kg kg-1",
        "W m-2",
        "m2 s-2",
        "K m-1",
        "K/",
        "K K",
        "0 Pa",
        "degF",
        "1 degC",
        "0.1 degC",
        "degC^1",
        "K (6h)-1",
        "s-99",
    ],
)
def test_parse_unit_does_not_guess(raw: str) -> None:
    parsed = _parse_unit(raw)
    assert parsed is None or parsed[0] not in {
        "K",
        "Pa",
        "m s-1",
        "K s-1",
        "Pa s-1",
        "s-1",
        "s-2",
        "1",
    }


def test_convert_fields_to_si_keeps_what_it_does_not_know() -> None:
    values = np.array([[10.0, 20.0]])
    fields = {"T": values, "T_anomaly": values, "theta": values, "heating": values, "temp": values}
    attrs = {
        "T": {"units": "degC", "long_name": "my temperature"},
        "T_anomaly": {"units": "degC"},
        "theta": {"units": "degC", "standard_name": "air_potential_temperature"},
        "heating": {"units": "W m-2"},
    }
    for marker in (
        {"units_metadata": "temperature: difference"},
        {"cell_methods": "time: standard_deviation"},
    ):
        out, out_attrs = convert_fields_to_si({"T": values}, {"T": {"units": "degC", **marker}})
        np.testing.assert_array_equal(out["T"], values)
        assert out_attrs["T"] == {"units": "K", **marker}
    comment = {"cell_methods": "time: mean (comment: over the range 1979-2000)"}
    out, _ = convert_fields_to_si({"T": values}, {"T": {"units": "degC", **comment}})
    np.testing.assert_allclose(out["T"], values + 273.15)
    std = {"units": "1e-5 s-1", "standard_name": "atmosphere_upward_relative_vorticity"}
    out, _ = convert_fields_to_si({"zeta": values}, {"zeta": std})
    np.testing.assert_allclose(out["zeta"], values * 1e-5)
    out, out_attrs = convert_fields_to_si(fields, attrs)
    np.testing.assert_allclose(out["T"], values + 273.15)
    assert out_attrs["T"] == {"units": "K", "long_name": "my temperature"}
    for name in ("T_anomaly", "theta", "heating"):
        assert out[name] is values and out_attrs[name] == attrs[name]
    assert out["temp"] is values and "temp" not in out_attrs
    assert attrs["T"]["units"] == "degC"


@pytest.mark.grib
@pytest.mark.parametrize("suffix", [".nc", ".grib2"])
def test_convert_changes_values_together_with_units(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray], suffix: str
) -> None:
    if suffix == ".grib2":
        pytest.importorskip("eccodes")
    heating = state["T"] * 1.0e-7
    src = _write_nc(
        tmp_path / "src.nc",
        model,
        {
            "u": (state["u"] * 3.6, {"units": "km h-1"}),
            "v": (state["v"], {"units": "m s-1"}),
            "T": (state["T"] - 273.15, {"units": "degC", "standard_name": "air_temperature"}),
            "ps": (state["ps"] / 100.0, {"units": "hPa"}),
            "forcing_T": (heating * 86400.0, {"units": "K day-1"}),
        },
    )
    dst = tmp_path / f"dst{suffix}"
    assert cli_main(["convert", str(src), str(dst)]) == 0
    data = read_netcdf(dst) if suffix == ".nc" else read_grib(dst)
    for name, expected in {**state, "forcing_T": heating}.items():
        scale = max(1.0e-30, float(np.max(np.abs(expected))))
        np.testing.assert_allclose(data["fields"][name] / scale, expected / scale, atol=1e-6)
    if suffix == ".nc":
        units = {name: attrs["units"] for name, attrs in data["var_attrs"].items()}
        assert units == {"u": "m s-1", "v": "m s-1", "T": "K", "ps": "Pa", "forcing_T": "K s-1"}


def test_convert_to_netcdf_keeps_units_it_cannot_convert(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray]
) -> None:
    src = _write_nc(
        tmp_path / "src.nc",
        model,
        {
            "u": (state["u"], {"units": "m s-1"}),
            "T": (state["T"], {"units": "degF"}),
            "ta": (state["T"], {}),
            "forcing_T": (state["T"], {"units": "W m-2"}),
            "q": (state["u"], {"units": "g kg-1", "long_name": "humidity"}),
        },
    )
    dst = tmp_path / "dst.nc"
    assert cli_main(["convert", str(src), str(dst)]) == 0
    data = read_netcdf(dst)
    assert data["var_attrs"]["T"]["units"] == "degF"
    assert data["var_attrs"]["ta"] == {}
    assert data["var_attrs"]["forcing_T"]["units"] == "W m-2"
    assert data["var_attrs"]["q"] == {"units": "g kg-1", "long_name": "humidity"}
    np.testing.assert_array_equal(data["fields"]["T"], state["T"])


@pytest.mark.grib
def test_convert_to_grib_rejects_units_it_cannot_convert(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray], capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("eccodes")
    for i, attrs in enumerate(
        (
            {"units": "degF"},
            {"units": "K day-1", "standard_name": "tendency_of_air_temperature"},
            {"units": "K", "standard_name": "air_potential_temperature"},
            {"standard_name": "tendency_of_air_temperature"},
        )
    ):
        src = _write_nc(tmp_path / f"src{i}.nc", model, {"T": (state["T"], attrs)})
        dst = tmp_path / f"dst{i}.grib2"
        assert cli_main(["convert", str(src), str(dst)]) == 1
        assert "Cannot write 'T'" in capsys.readouterr().err
        assert not dst.exists()


@pytest.mark.grib
@pytest.mark.parametrize("suffix", [".nc", ".grib2"])
@pytest.mark.parametrize(
    ("surface", "scale", "values", "kind"),
    [
        (100, 0, (100000, 70000, 50000, 20000), "isobaric"),
        (105, 0, (1, 2, 3, 4), "hybrid"),
        (107, 0, (280, 300, 320, 340), "GRIB2 surface type 107"),
        (111, 2, (95, 70, 50, 20), "GRIB2 surface type 111"),
    ],
)
def test_convert_rejects_grib_that_is_not_on_sigma_levels(
    tmp_path: Path, model: DryLBM, state, capsys, suffix: str, surface, scale, values, kind: str
) -> None:
    src = _write_grib_levels(tmp_path / "src.grib2", model, state, surface, scale, values)
    dst = tmp_path / f"dst{suffix}"
    assert cli_main(["convert", str(src), str(dst)]) == 1
    assert f"Unsupported vertical coordinate type '{kind}'" in capsys.readouterr().err
    assert not dst.exists()


@pytest.mark.grib
@pytest.mark.parametrize("suffix", [".nc", ".grib2"])
@pytest.mark.parametrize(
    ("vertical", "message"),
    [
        (("level", [1000.0, 700.0, 500.0, 200.0], {"units": "hPa"}), "isobaric"),
        (("level", [1000.0, 700.0, 500.0, 200.0], {}), "not sigma levels in [0, 1]"),
        (("pressure_level", [1000.0, 700.0, 500.0, 200.0], {}), "no sigma levels"),
        (("z", [0.0, 0.0, 0.0, 0.0], None), "no sigma levels"),
    ],
)
def test_convert_rejects_netcdf_that_is_not_on_sigma_levels(
    tmp_path: Path, model: DryLBM, state, capsys, suffix: str, vertical, message: str
) -> None:
    src = _write_nc(
        tmp_path / "src.nc", model, {"T": (state["T"], {"units": "K"})}, vertical=vertical
    )
    dst = tmp_path / f"dst{suffix}"
    assert cli_main(["convert", str(src), str(dst)]) == 1
    assert message in capsys.readouterr().err
    assert not dst.exists()


@pytest.mark.grib
def test_convert_of_surface_fields_needs_no_levels(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray]
) -> None:
    pytest.importorskip("eccodes")
    src, mid, dst = (tmp_path / name for name in ("a.nc", "b.grib2", "c.nc"))
    write_netcdf(src, {"ps": state["ps"]}, lat=model.lat, lon=model.lon)
    assert cli_main(["convert", str(src), str(mid)]) == 0
    assert cli_main(["convert", str(mid), str(dst)]) == 0
    data = read_netcdf(dst)
    assert data["sigma"] is None and data["var_attrs"]["ps"]["units"] == "Pa"
    np.testing.assert_allclose(data["fields"]["ps"], state["ps"], rtol=1e-6)


@pytest.mark.grib
def test_writers_require_sigma_for_3d_fields(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray]
) -> None:
    out = tmp_path / "state.nc"
    with pytest.raises(ValueError, match="need their sigma levels"):
        write_netcdf(out, state, lat=model.lat, lon=model.lon)
    assert not out.exists()

    write_netcdf(out, state, sigma=model.sigma, lat=model.lat, lon=model.lon)
    with DryLBM.from_netcdf(out, truncation=5) as loaded:
        np.testing.assert_array_equal(loaded.get_basic_state()["T"], state["T"])

    pytest.importorskip("eccodes")
    out = tmp_path / "state.grib2"
    with pytest.raises(ValueError, match="need their sigma levels"):
        write_grib(out, state, lat=model.lat, lon=model.lon)
    assert not out.exists()


def test_reading_3d_fields_without_sigma_warns(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray]
) -> None:
    vertical = ("z", model.sigma, None)
    path = _write_nc(
        tmp_path / "bs.nc", model, {"T": (state["T"], {"units": "K"})}, vertical=vertical
    )
    with pytest.warns(
        UserWarning, match=r"No sigma coordinate found for 3D field\(s\) \['T'\]"
    ) as rec:
        DryLBM.from_netcdf(path, truncation=5).close()
    assert rec[0].filename == __file__
    path = _write_nc(
        tmp_path / "f.nc", model, {"forcing_T": (state["T"], {"units": "K s-1"})}, vertical=vertical
    )
    with pytest.warns(UserWarning, match="No sigma coordinate found") as rec:
        model.read_forcing(path)
    assert rec[0].filename == __file__


@pytest.mark.parametrize(
    ("name", "scale", "offset", "units"),
    [("T", 1.0, -273.15, "degC"), ("ps", 0.01, 0.0, "hPa"), ("u", 3.6, 0.0, "km h-1")],
)
def test_basic_state_with_wrong_units_is_an_error(
    tmp_path: Path, model: DryLBM, state, capsys, name: str, scale: float, offset: float, units: str
) -> None:
    si = {"u": "m s-1", "v": "m s-1", "T": "K", "ps": "Pa"}
    variables = {k: (state[k], {"units": si[k]}) for k in state}
    variables[name] = (state[name] * scale + offset, {"units": units})
    path = _write_nc(tmp_path / "bs.nc", model, variables)
    with pytest.raises(ValueError, match="Unsupported units in basic-state") as exc:
        DryLBM.from_netcdf(path, truncation=5)
    assert f"units='{units}'" in str(exc.value) and "openlbm convert" in str(exc.value)

    # The CLI stops too, and the suggested conversion yields the intended state.
    forcing = tmp_path / "f.nc"
    write_netcdf(
        forcing, {"forcing_T": state["T"] * 1e-9}, sigma=model.sigma, lat=model.lat, lon=model.lon
    )
    args = ["solve", "-T", "5", "--forcing", str(forcing), "--output", str(tmp_path / "out.nc")]
    assert cli_main([*args, "--basic-state", str(path)]) == 1
    assert "Unsupported units" in capsys.readouterr().err
    fixed = tmp_path / "fixed.nc"
    assert cli_main(["convert", str(path), str(fixed)]) == 0
    with DryLBM.from_netcdf(fixed, truncation=5) as loaded:
        for key, expected in state.items():
            np.testing.assert_allclose(
                loaded.get_basic_state()[key], expected, rtol=1e-13, atol=1e-12
            )


def test_forcing_with_wrong_units_is_an_error(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray]
) -> None:
    vor = (state["u"] * 1e-12, {"units": "s-2"})
    path = _write_nc(
        tmp_path / "f.nc",
        model,
        {"forcing_vor": vor, "heating": (state["T"], {"units": "K day-1"})},
    )
    with pytest.raises(ValueError, match="Unsupported units in forcing.*\n.*heating.*K day-1"):
        model.read_forcing(path)
    fixed = tmp_path / "fixed.nc"
    assert cli_main(["convert", str(path), str(fixed)]) == 0
    np.testing.assert_allclose(
        model.read_forcing(fixed)["forcing_T"], state["T"] / 86400.0, rtol=1e-14
    )

    with pytest.raises(ValueError, match="q: incompatible CF metadata.*K day-1"):
        attrs = {"units": "K day-1", "standard_name": "tendency_of_air_temperature"}
        model.read_forcing(
            _write_nc(tmp_path / "q.nc", model, {"forcing_vor": vor, "q": (state["T"], attrs)})
        )

    with pytest.warns(UserWarning, match="heating: incompatible CF metadata.*K day-1"):
        assert model.read_forcing(path, allow_empty=True)["forcing_T"] is None

    path = _write_nc(
        tmp_path / "w.nc", model, {"forcing_vor": vor, "heating": (state["T"], {"units": "W m-2"})}
    )
    with pytest.raises(ValueError, match="Unsupported units") as exc:
        model.read_forcing(path)
    assert "openlbm convert" not in str(exc.value)


def test_wrong_units_do_not_block_other_variables(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray]
) -> None:
    """A second variable for the role, or a different quantity, only triggers a warning."""
    path = _write_nc(
        tmp_path / "bs.nc",
        model,
        {
            "T": (state["T"], {"units": "kelvin"}),
            "u": (state["u"], {"units": "metre second-1"}),
            "ta": (state["T"] - 273.15, {"units": "degC"}),
            "pres": (state["T"], {"units": "hPa", "standard_name": "air_pressure"}),
        },
    )
    with pytest.warns(UserWarning) as rec:
        with DryLBM.from_netcdf(path, truncation=5) as loaded:
            np.testing.assert_array_equal(loaded.get_basic_state()["T"], state["T"])
            np.testing.assert_array_equal(loaded.get_basic_state()["u"], state["u"])
    message = str(rec[0].message)
    assert "ta: incompatible CF metadata" in message and "standard_name='air_pressure'" in message


def test_ignored_only_variable_is_reported(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray]
) -> None:
    path = _write_nc(tmp_path / "bs.nc", model, {"T": (state["T"], {"units": "degC"})})
    with pytest.raises(ValueError, match="No recognized basic-state(.|\n)*openlbm convert"):
        DryLBM.from_netcdf(path, truncation=5)
    with pytest.warns(UserWarning, match="No basic-state variable was used. T: incompatible"):
        DryLBM.from_netcdf(path, truncation=5, allow_empty=True).close()


@pytest.mark.parametrize("name", ["t", "t2m", "pres"])
def test_auxiliary_variables_of_other_rank_do_not_block_loading(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray], name: str
) -> None:
    import netCDF4

    path = _write_nc(
        tmp_path / "bs.nc", model, {"u": (state["u"], {"units": "m s-1"}), "v": (state["v"], {})}
    )
    dims, attrs = {
        "t": ((), {"units": "days since 2000-01-01"}),
        "t2m": (("lat", "lon"), {"units": "degC", "standard_name": "air_temperature"}),
        "pres": (("sigma", "lat", "lon"), {"units": "hPa"}),
    }[name]
    with netCDF4.Dataset(str(path), "a") as ds:
        var = ds.createVariable(name, "f8", dims)
        var.setncatts(attrs)
        var[...] = 1.0
    with pytest.warns(UserWarning, match="Ignoring unrecognized"):
        with DryLBM.from_netcdf(path, truncation=5) as loaded:
            np.testing.assert_array_equal(loaded.get_basic_state()["u"], state["u"])


@pytest.mark.parametrize("levels", [None, [0.1, 0.3, 0.6, 0.9], "same"])
def test_field_on_another_dimension_does_not_get_the_sigma_levels(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray], capsys, levels
) -> None:
    import netCDF4

    path = _write_nc(tmp_path / "bs.nc", model, {"u": (state["u"], {"units": "m s-1"})})
    with netCDF4.Dataset(str(path), "a") as ds:
        ds.createDimension("z", NLEV)
        if levels is not None:
            ds.createVariable("z", "f8", ("z",))[:] = (
                np.float32(model.sigma) if levels == "same" else levels
            )
        ds.createVariable("T", "f8", ("z", "lat", "lon"))[:] = state["T"]
    if levels == "same":
        with pytest.warns(UserWarning, match="Ignoring unrecognized"):
            DryLBM.from_netcdf(path, truncation=5).close()
        return
    xr = pytest.importorskip("xarray")
    with pytest.raises(ValueError, match="not the dimension of 'sigma'"):
        DryLBM.from_netcdf(path, truncation=5)
    with (
        xr.open_dataset(path) as ds,
        pytest.raises(ValueError, match="not the dimension of 'sigma'"),
    ):
        DryLBM.from_xarray(ds, truncation=5)
    if levels is None:
        assert cli_main(["convert", str(path), str(tmp_path / "out.nc")]) == 1
        assert "not the dimension of 'sigma'" in capsys.readouterr().err


def test_convert_keeps_sigma_levels_the_model_does_not_accept(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray]
) -> None:
    sigma = np.array([1.0, 0.5, 0.7, 0.0])
    src, dst = tmp_path / "a.nc", tmp_path / "b.nc"
    write_netcdf(src, {"T": state["T"]}, sigma=sigma, lat=model.lat, lon=model.lon)
    assert cli_main(["convert", str(src), str(dst)]) == 0
    data = read_netcdf(dst)
    np.testing.assert_array_equal(data["sigma"], sigma)
    np.testing.assert_array_equal(data["fields"]["T"], state["T"])


@pytest.mark.grib
@pytest.mark.parametrize("surface", [7, 104])  # tropopause, sigma level
def test_read_grib_takes_ps_from_the_ground_surface(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray], surface: int
) -> None:
    ec = pytest.importorskip("eccodes")
    ground, path = tmp_path / "ps.grib2", tmp_path / "both.grib2"
    write_grib(ground, {"ps": state["ps"]}, lat=model.lat, lon=model.lon)
    with open(ground, "rb") as fin, open(path, "wb") as fout:
        h = ec.codes_grib_new_from_file(fin)
        fout.write(ec.codes_get_message(h))
        ec.codes_set_long(h, "typeOfFirstFixedSurface", surface)
        ec.codes_set_long(h, "scaleFactorOfFirstFixedSurface", 1)
        ec.codes_set_long(h, "scaledValueOfFirstFixedSurface", 5)
        ec.codes_set_values(h, state["ps"].ravel() * 0.2)
        fout.write(ec.codes_get_message(h))
        ec.codes_release(h)
    np.testing.assert_allclose(read_grib(path)["fields"]["ps"], state["ps"], rtol=1e-6)


@pytest.mark.grib
def test_convert_accepts_current_cf_name_of_vorticity(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray]
) -> None:
    pytest.importorskip("eccodes")
    attrs = {"units": "s-1", "standard_name": "atmosphere_upward_relative_vorticity"}
    src = _write_nc(tmp_path / "a.nc", model, {"vor": (state["u"] * 1e-6, attrs)})
    assert cli_main(["convert", str(src), str(tmp_path / "b.grib2")]) == 0
    np.testing.assert_allclose(
        read_grib(tmp_path / "b.grib2")["fields"]["vor"], state["u"] * 1e-6, atol=1e-11
    )


def test_converted_file_with_2m_temperature_still_loads(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray]
) -> None:
    std = {"units": "degC", "standard_name": "air_temperature"}
    src = _write_nc(
        tmp_path / "a.nc",
        model,
        {"T": (state["T"] - 273.15, std), "t2m": (state["T"][0] - 273.15, std)},
    )
    dst = tmp_path / "b.nc"
    assert cli_main(["convert", str(src), str(dst)]) == 0
    with pytest.warns(UserWarning, match="t2m: 2D, but role 'T' is 3D"):
        with DryLBM.from_netcdf(dst, truncation=5) as loaded:
            np.testing.assert_allclose(loaded.get_basic_state()["T"], state["T"], rtol=1e-14)


def test_convert_adds_missing_metadata_of_known_fields(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray]
) -> None:
    src = _write_nc(
        tmp_path / "a.nc", model, {"u": (state["u"], {}), "T": (state["T"], {"units": "kelvin"})}
    )
    dst = tmp_path / "b.nc"
    assert cli_main(["convert", str(src), str(dst)]) == 0
    attrs = read_netcdf(dst)["var_attrs"]
    assert attrs["u"]["units"] == "m s-1" and attrs["u"]["standard_name"] == "eastward_wind"
    assert attrs["T"]["units"] == "K" and attrs["T"]["standard_name"] == "air_temperature"


def _write_with_extra_levels(
    path: Path, model: DryLBM, fields: Mapping[str, np.ndarray], triplet, surface: int, levels
) -> Path:
    """Write ``fields`` on sigma levels plus one more variable on the given levels."""
    ec = pytest.importorskip("eccodes")
    first = path.with_name("first_" + path.name)
    write_grib(first, fields, sigma=model.sigma, lat=model.lat, lon=model.lon)
    with open(first, "rb") as fin, open(path, "wb") as fout:
        while (h := ec.codes_grib_new_from_file(fin)) is not None:
            fout.write(ec.codes_get_message(h))
            extra = ec.codes_clone(h)
            ec.codes_release(h)
        for key, value in zip(
            ("discipline", "parameterCategory", "parameterNumber"), triplet, strict=False
        ):
            ec.codes_set_long(extra, key, value)
        for scale, level in levels:
            ec.codes_set_long(extra, "typeOfFirstFixedSurface", surface)
            ec.codes_set_long(extra, "scaleFactorOfFirstFixedSurface", scale)
            ec.codes_set_long(extra, "scaledValueOfFirstFixedSurface", level)
            fout.write(ec.codes_get_message(extra))
        ec.codes_release(extra)
    return path


@pytest.mark.grib
@pytest.mark.parametrize("only_ps", [False, True])
@pytest.mark.parametrize(
    ("triplet", "surface", "levels"),
    [
        ((2, 0, 2), 106, [(1, 0), (1, 1)]),  # soil temperature
        ((0, 3, 5), 100, [(0, 50000)]),  # one pressure level
        ((0, 3, 5), 100, [(0, 85000), (0, 70000), (0, 50000), (0, 20000)]),
        ((0, 2, 8), 104, [(2, 100), (2, 75), (2, 50), (2, 25)]),  # sigma half levels
    ],
)
def test_convert_leaves_out_variables_on_other_levels(
    tmp_path: Path, model: DryLBM, state, only_ps: bool, triplet, surface: int, levels
) -> None:
    fields = {"ps": state["ps"]} if only_ps else state
    path = _write_with_extra_levels(tmp_path / "a.grib2", model, fields, triplet, surface, levels)
    dst = tmp_path / "out.nc"
    if only_ps and surface == 104:
        assert cli_main(["convert", str(path), str(dst)]) == 0
        np.testing.assert_allclose(read_netcdf(dst)["sigma"], [1.0, 0.75, 0.5, 0.25])
        return
    with pytest.warns(UserWarning, match="not on the sigma levels of the output"):
        assert cli_main(["convert", str(path), str(dst)]) == 0
    assert set(read_netcdf(dst)["fields"]) == set(fields)
    with DryLBM.from_netcdf(dst, truncation=5) as loaded:
        for name, expected in fields.items():
            np.testing.assert_allclose(
                loaded.get_basic_state()[name], expected, rtol=1e-6, atol=1e-5
            )


@pytest.mark.grib
def test_read_grib_keeps_pressure_levels_next_to_soil_levels(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray]
) -> None:
    pressures = (100000, 70000, 50000, 20000)
    path = _write_grib_levels(tmp_path / "p.grib2", model, state, 100, 0, pressures)
    soil = _write_with_extra_levels(
        tmp_path / "s.grib2", model, {"ps": state["ps"]}, (2, 0, 2), 106, [(1, 0), (1, 1)]
    )
    both = tmp_path / "both.grib2"
    both.write_bytes(path.read_bytes() + soil.read_bytes())
    data = read_grib(both)
    assert data["levels"].shape == (NLEV,)
    assert data["attrs"]["vertical_coord_type"] == "isobaric"


def test_convert_leaves_out_netcdf_soil_levels(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray]
) -> None:
    import netCDF4

    path = _write_nc(tmp_path / "a.nc", model, {k: (v, {}) for k, v in state.items()})
    with netCDF4.Dataset(str(path), "a") as ds:
        ds.createDimension("depth", 3)
        ds.createVariable("depth", "f8", ("depth",))[:] = [0.1, 0.3, 0.6]
        ds.createVariable("tsoil", "f8", ("depth", "lat", "lon"))[:] = 280.0
    dst = tmp_path / "b.nc"
    with pytest.warns(UserWarning, match=r"\['depth', 'tsoil'\]"):
        assert cli_main(["convert", str(path), str(dst)]) == 0
    with DryLBM.from_netcdf(dst, truncation=5) as loaded:
        np.testing.assert_array_equal(loaded.get_basic_state()["T"], state["T"])


def test_multi_time_field_is_not_replaced_by_a_2d_field(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray]
) -> None:
    xr = pytest.importorskip("xarray")
    attrs = {"units": "K", "standard_name": "air_temperature"}
    ds = xr.Dataset(
        {
            "T": (("time", "z", "lat", "lon"), np.stack([state["T"]] * NLEV), attrs),
            "t2m": (("time", "lat", "lon"), state["T"], attrs),
        },
        coords={"lat": model.lat, "lon": model.lon},
    )
    with pytest.raises(ValueError, match="Ambiguous basic-state"):
        DryLBM.from_xarray(ds, truncation=5)


def test_xarray_time_axis_as_long_as_sigma(model: DryLBM, state: dict[str, np.ndarray]) -> None:
    xr = pytest.importorskip("xarray")
    ds = xr.Dataset(
        {"T": (("sigma", "lat", "lon"), state["T"]), "pr": (("time", "lat", "lon"), state["T"])},
        coords={
            "sigma": model.sigma,
            "lat": model.lat,
            "lon": model.lon,
            "time": np.arange(NLEV).astype("datetime64[D]").astype("datetime64[ns]"),
        },
    )
    with pytest.warns(UserWarning, match="pr"):
        with DryLBM.from_xarray(ds, truncation=5) as loaded:
            np.testing.assert_array_equal(loaded.get_basic_state()["T"], state["T"])


@pytest.mark.parametrize("reset", [False, True])
def test_xarray_pressure_levels_are_refused_without_an_index(
    model: DryLBM, state: dict[str, np.ndarray], reset: bool
) -> None:
    """The level variable counts even when it is stored as an ordinary data variable."""
    xr = pytest.importorskip("xarray")
    ds = xr.Dataset(
        {name: (("plev", "lat", "lon"), state[name]) for name in ("u", "v", "T")},
        coords={"plev": 1e5 * model.sigma, "lat": model.lat, "lon": model.lon},
    )
    ds["plev"].attrs.update(units="Pa", standard_name="air_pressure")
    if reset:
        ds = ds.drop_indexes("plev").reset_coords("plev")
        assert "plev" in ds.data_vars
    with pytest.raises(ValueError, match="isobaric"):
        DryLBM.from_xarray(ds, truncation=5)


@pytest.mark.parametrize("fmt", ["nc", "xarray", pytest.param("grib2", marks=pytest.mark.grib)])
def test_allow_empty_ignores_unrelated_variables_on_other_levels(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray], fmt: str
) -> None:
    """Soil levels of an unused variable say nothing about the file as a whole."""
    if fmt == "grib2":
        path = _write_with_extra_levels(
            tmp_path / "a.grib2", model, {"ps": state["ps"]}, (2, 0, 2), 106, [(1, 0), (1, 1)]
        )
        data = read_grib(path)
    else:
        import netCDF4

        path = _write_nc(tmp_path / "a.nc", model, {"ps": (state["ps"], {"units": "Pa"})})
        with netCDF4.Dataset(str(path), "a") as ds:
            ds.createDimension("z", 3)
            ds.createVariable("soil", "f8", ("z", "lat", "lon"))[:] = 280.0
        data = read_netcdf(path)
    assert "vertical_coord_type" not in data["attrs"]
    assert len(data["var_vertical_coord_types"]) == 1
    if fmt == "xarray":
        xr = pytest.importorskip("xarray")
        with xr.open_dataset(path) as ds:
            DryLBM.from_xarray(ds.drop_vars("ps"), truncation=5, allow_empty=True).close()
        return
    forcing = model.read_forcing(path, allow_empty=True)
    assert all(value is None for value in forcing.values())


@pytest.mark.grib
def test_local_grib_parameters_of_other_centres_are_not_forcing(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray]
) -> None:
    """NCEP uses 0/3/192, the number of forcing_ps in OpenLBM files, for sea-level pressure."""
    ec = pytest.importorskip("eccodes")
    own = tmp_path / "own.grib2"
    fields = {"forcing_ps": 1e-3 * state["ps"] / 1e5, "forcing_T": 1e-5 * state["T"] / 300.0}
    write_grib(own, fields, sigma=model.sigma, lat=model.lat, lon=model.lon)
    assert set(read_grib(own)["fields"]) == set(fields)

    other = tmp_path / "ncep.grib2"
    with open(own, "rb") as fin, open(other, "wb") as fout:
        while (h := ec.codes_grib_new_from_file(fin)) is not None:
            ec.codes_set_long(h, "centre", 7)
            fout.write(ec.codes_get_message(h))
            ec.codes_release(h)
    assert set(read_grib(other)["fields"]) == {"var_0_3_192", "var_0_0_192"}
    with pytest.raises(ValueError, match="No recognized forcing"):
        model.read_forcing(other)


@pytest.mark.grib
@pytest.mark.parametrize("key", ["dataDate", "step"])
def test_grib_with_several_times_is_refused(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray], key: str
) -> None:
    """Messages of a second time used to replace those of the first one silently."""
    ec = pytest.importorskip("eccodes")
    value = {"dataDate": 20200102, "step": 6}[key]

    def add(path: Path, source: dict[str, np.ndarray]) -> None:
        extra = tmp_path / "extra.grib2"
        write_grib(extra, source, sigma=model.sigma, lat=model.lat, lon=model.lon)
        with open(extra, "rb") as fin, open(path, "ab") as fout:
            while (h := ec.codes_grib_new_from_file(fin)) is not None:
                ec.codes_set_long(h, key, value)
                fout.write(ec.codes_get_message(h))
                ec.codes_release(h)

    path = tmp_path / "a.grib2"
    for fields, name in (
        (state, "u"),
        (state, "ps"),
        ({"forcing_T": 1e-7 * state["T"]}, "forcing_T"),
    ):
        write_grib(path, fields, sigma=model.sigma, lat=model.lat, lon=model.lon)
        add(path, {name: fields[name]})  # an exact copy does no harm
        assert set(read_grib(path)["fields"]) == set(fields)
        add(path, {name: 1.01 * fields[name]})
        with pytest.raises(ValueError, match=f"several different messages for field '{name}'"):
            read_grib(path)


@pytest.mark.grib
def test_repeated_auxiliary_grib_field_does_not_block_loading(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray]
) -> None:
    """Two different 2 m temperatures next to T on sigma levels are not used and do not matter."""
    paths = [
        _write_with_extra_levels(
            tmp_path / f"{i}.grib2",
            model,
            {**state, "ps": state["ps"] + i},
            (0, 0, 0),
            103,
            [(0, 2)],
        )
        for i in range(2)
    ]
    ec = pytest.importorskip("eccodes")
    path = tmp_path / "both.grib2"
    with open(paths[1], "rb") as fin:
        messages = []
        while (h := ec.codes_grib_new_from_file(fin)) is not None:
            messages.append(ec.codes_get_message(h))
            ec.codes_release(h)
    assert messages[-1] not in paths[0].read_bytes()
    path.write_bytes(paths[0].read_bytes() + messages[-1])
    np.testing.assert_allclose(read_grib(path)["fields"]["T"], state["T"], rtol=1e-6)


def test_time_dimension_is_not_called_a_vertical_coordinate(
    tmp_path: Path, model: DryLBM, state: dict[str, np.ndarray]
) -> None:
    import netCDF4

    path = _write_nc(tmp_path / "bs.nc", model, {"u": (state["u"], {"units": "m s-1"})})
    with netCDF4.Dataset(str(path), "a") as ds:
        ds.createDimension("time", 2)
        ds.createVariable("ps", "f8", ("time", "lat", "lon"))[:] = state["ps"]
    with pytest.raises(ValueError, match="for field 'ps' is time .*select one entry"):
        DryLBM.from_netcdf(path, truncation=5)


@pytest.mark.parametrize(
    ("time_dim", "time_attrs"),
    [
        ("time", {}),
        ("valid_time", {}),
        ("t", {"axis": "T"}),
        ("forecast_time", {"standard_name": "time"}),
    ],
)
def test_multi_timestep_4d_raises_actionable_error_netcdf_and_xarray(
    tmp_path: Path,
    model: DryLBM,
    state: dict[str, np.ndarray],
    time_dim: str,
    time_attrs: dict[str, str],
) -> None:
    import netCDF4

    xr = pytest.importorskip("xarray")

    u4d = np.stack([state["u"], state["u"]], axis=0)
    q4d = np.stack([state["T"] * 1e-6, state["T"] * 2e-6], axis=0)

    # 1. NetCDF basic state & forcing
    nc_bs = tmp_path / f"multi4d_bs_{time_dim}.nc"
    with netCDF4.Dataset(str(nc_bs), "w", format="NETCDF4") as ds:
        ds.createDimension(time_dim, 2)
        ds.createDimension("sigma", model.nlev)
        ds.createDimension("lat", model.nlat)
        ds.createDimension("lon", model.nlon)
        vt = ds.createVariable(time_dim, "f8", (time_dim,))
        for k, v in time_attrs.items():
            setattr(vt, k, v)
        vt[:] = [0.0, 1.0]
        ds.createVariable("sigma", "f8", ("sigma",))[:] = model.sigma
        ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
        ds.createVariable("lon", "f8", ("lon",))[:] = model.lon
        vu = ds.createVariable("u", "f8", (time_dim, "sigma", "lat", "lon"))
        vu.units = "m s-1"
        vu[:] = u4d

    expected_re = (
        rf"multi-timestep leading time dimension '{time_dim}' of length 2.*isel\({time_dim}=0\)"
    )
    with pytest.raises(ValueError, match=expected_re):
        DryLBM.from_netcdf(nc_bs, truncation=5)

    nc_f = tmp_path / f"multi4d_f_{time_dim}.nc"
    with netCDF4.Dataset(str(nc_f), "w", format="NETCDF4") as ds:
        ds.createDimension(time_dim, 2)
        ds.createDimension("sigma", model.nlev)
        ds.createDimension("lat", model.nlat)
        ds.createDimension("lon", model.nlon)
        vt = ds.createVariable(time_dim, "f8", (time_dim,))
        for k, v in time_attrs.items():
            setattr(vt, k, v)
        vt[:] = [0.0, 1.0]
        ds.createVariable("sigma", "f8", ("sigma",))[:] = model.sigma
        ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
        ds.createVariable("lon", "f8", ("lon",))[:] = model.lon
        vq = ds.createVariable("forcing_T", "f8", (time_dim, "sigma", "lat", "lon"))
        vq.units = "K s-1"
        vq[:] = q4d

    with pytest.raises(ValueError, match=expected_re):
        model.read_forcing(nc_f)

    # 2. xarray basic state & forcing
    ds_bs_xr = xr.Dataset(
        data_vars={"u": ((time_dim, "sigma", "lat", "lon"), u4d, {"units": "m s-1"})},
        coords={
            time_dim: (time_dim, np.array([0.0, 1.0]), dict(time_attrs)),
            "sigma": ("sigma", model.sigma),
            "lat": ("lat", model.lat),
            "lon": ("lon", model.lon),
        },
    )
    with pytest.raises(ValueError, match=expected_re):
        DryLBM.from_xarray(ds_bs_xr, truncation=5)

    ds_f_xr = xr.Dataset(
        data_vars={"forcing_T": ((time_dim, "sigma", "lat", "lon"), q4d, {"units": "K s-1"})},
        coords={
            time_dim: (time_dim, np.array([0.0, 1.0]), dict(time_attrs)),
            "sigma": ("sigma", model.sigma),
            "lat": ("lat", model.lat),
            "lon": ("lon", model.lon),
        },
    )
    with pytest.raises(ValueError, match=expected_re):
        model.read_forcing_xarray(ds_f_xr)


def test_from_xarray_4d_time_error_is_lazy(model: DryLBM) -> None:
    """DryLBM.from_xarray rejects multi-timestep 4D arrays from metadata without touching .values."""

    class _ExplodingArray:
        def __init__(self, shape: tuple[int, ...], dims: tuple[str, ...], attrs: dict[str, str]):
            self.shape = shape
            self.dims = dims
            self.attrs = attrs

        @property
        def values(self) -> np.ndarray:
            raise AssertionError("Lazy DataArray.values should not be accessed")

    class _LazyDataset:
        def __init__(self) -> None:
            self.coords = {
                "valid_time": _ExplodingArray((3,), ("valid_time",), {}),
                "sigma": _ExplodingArray((model.nlev,), ("sigma",), {}),
                "lat": _ExplodingArray((model.nlat,), ("lat",), {}),
                "lon": _ExplodingArray((model.nlon,), ("lon",), {}),
            }
            self.data_vars = {
                "u": _ExplodingArray(
                    (3, model.nlev, model.nlat, model.nlon),
                    ("valid_time", "sigma", "lat", "lon"),
                    {"units": "m s-1"},
                )
            }
            self.attrs: dict[str, object] = {}

    with pytest.raises(
        ValueError,
        match=r"multi-timestep leading time dimension 'valid_time' of length 3.*isel\(valid_time=0\)",
    ):
        DryLBM.from_xarray(_LazyDataset(), truncation=5)


@pytest.mark.parametrize(
    ("time_dim", "time_attrs", "with_coord"),
    [
        ("valid_time", {}, False),
        ("time", {}, False),
        ("valid_time", {}, True),
        ("t", {"axis": "T"}, True),
        ("forecast_time", {"standard_name": "time"}, True),
    ],
)
def test_multi_timestep_3d_leading_time_rejected_netcdf_and_xarray(
    tmp_path: Path,
    model: DryLBM,
    state: dict[str, np.ndarray],
    time_dim: str,
    time_attrs: dict[str, str],
    with_coord: bool,
) -> None:
    """A known multi-timestep leading dim on a rank-3 field is rejected before accepting 3D shapes."""
    import netCDF4

    xr = pytest.importorskip("xarray")

    u3d = np.stack(
        [
            np.ones((model.nlat, model.nlon), dtype=np.float64),
            np.full((model.nlat, model.nlon), 2.0, dtype=np.float64),
        ],
        axis=0,
    )
    ps3d = np.stack([state["ps"], state["ps"] + 10.0], axis=0)
    q3d = np.stack(
        [
            np.full((model.nlat, model.nlon), 1e-6, dtype=np.float64),
            np.full((model.nlat, model.nlon), 2e-6, dtype=np.float64),
        ],
        axis=0,
    )
    fps3d = np.stack(
        [
            np.full((model.nlat, model.nlon), 1e-3, dtype=np.float64),
            np.full((model.nlat, model.nlon), 2e-3, dtype=np.float64),
        ],
        axis=0,
    )
    expected_re = (
        rf"multi-timestep leading time dimension '{time_dim}' of length 2.*isel\({time_dim}=0\)"
    )

    def _write_rank3_nc(path: Path, var_name: str, arr: np.ndarray, units: str) -> None:
        with netCDF4.Dataset(str(path), "w", format="NETCDF4") as ds:
            ds.createDimension(time_dim, 2)
            ds.createDimension("lat", model.nlat)
            ds.createDimension("lon", model.nlon)
            if with_coord:
                vt = ds.createVariable(time_dim, "f8", (time_dim,))
                for k, v in time_attrs.items():
                    setattr(vt, k, v)
                vt[:] = [0.0, 1.0]
            ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
            ds.createVariable("lon", "f8", ("lon",))[:] = model.lon
            v = ds.createVariable(var_name, "f8", (time_dim, "lat", "lon"))
            v.units = units
            v[:] = arr

    def _make_rank3_xr(var_name: str, arr: np.ndarray, units: str):
        coords: dict[str, object] = {
            "lat": ("lat", model.lat),
            "lon": ("lon", model.lon),
        }
        if with_coord:
            coords[time_dim] = (time_dim, np.array([0.0, 1.0]), dict(time_attrs))
        return xr.Dataset(
            data_vars={var_name: ((time_dim, "lat", "lon"), arr, {"units": units})},
            coords=coords,
        )

    # Basic state: wind u(time_dim, lat, lon) and surface pressure ps(time_dim, lat, lon)
    for var_name, arr, units in (("u", u3d, "m s-1"), ("ps", ps3d, "Pa")):
        nc_bs = tmp_path / f"multi3d_bs_{var_name}_{time_dim}_{with_coord}.nc"
        _write_rank3_nc(nc_bs, var_name, arr, units)
        with pytest.raises(ValueError, match=expected_re):
            DryLBM.from_netcdf(nc_bs, truncation=5)

        ds_bs = _make_rank3_xr(var_name, arr, units)
        with pytest.raises(ValueError, match=expected_re):
            DryLBM.from_xarray(ds_bs, truncation=5)

    # Forcing: forcing_T(time_dim, lat, lon) and forcing_ps(time_dim, lat, lon)
    for var_name, arr, units in (("forcing_T", q3d, "K s-1"), ("forcing_ps", fps3d, "Pa s-1")):
        nc_f = tmp_path / f"multi3d_f_{var_name}_{time_dim}_{with_coord}.nc"
        _write_rank3_nc(nc_f, var_name, arr, units)
        with pytest.raises(ValueError, match=expected_re):
            model.read_forcing(nc_f)

        ds_f = _make_rank3_xr(var_name, arr, units)
        with pytest.raises(ValueError, match=expected_re):
            model.read_forcing_xarray(ds_f)


def test_from_xarray_3d_time_error_is_lazy(model: DryLBM) -> None:
    """DryLBM.from_xarray rejects multi-timestep rank-3 (valid_time, lat, lon) lazily."""

    class _ExplodingArray:
        def __init__(self, shape: tuple[int, ...], dims: tuple[str, ...], attrs: dict[str, str]):
            self.shape = shape
            self.dims = dims
            self.attrs = attrs

        @property
        def values(self) -> np.ndarray:
            raise AssertionError("Lazy DataArray.values should not be accessed")

    class _LazyDataset:
        def __init__(self) -> None:
            self.coords = {
                "lat": _ExplodingArray((model.nlat,), ("lat",), {}),
                "lon": _ExplodingArray((model.nlon,), ("lon",), {}),
            }
            self.data_vars = {
                "u": _ExplodingArray(
                    (2, model.nlat, model.nlon),
                    ("valid_time", "lat", "lon"),
                    {"units": "m s-1"},
                )
            }
            self.attrs: dict[str, object] = {}

    with pytest.raises(
        ValueError,
        match=r"multi-timestep leading time dimension 'valid_time' of length 2.*isel\(valid_time=0\)",
    ):
        DryLBM.from_xarray(_LazyDataset(), truncation=5)


def test_singleton_valid_time_without_coord_retained_netcdf_and_xarray(
    tmp_path: Path,
    model: DryLBM,
    state: dict[str, np.ndarray],
) -> None:
    """Singleton valid_time without an explicit coordinate is still squeezed for state and forcing."""
    import netCDF4

    xr = pytest.importorskip("xarray")

    q_ref = np.full_like(state["T"], 1e-5)
    fps_ref = np.full_like(state["ps"], 1e-3)

    # NetCDF basic state & forcing with singleton valid_time and no valid_time coord variable
    nc_bs = tmp_path / "singleton_valid_time_no_coord_bs.nc"
    with netCDF4.Dataset(str(nc_bs), "w", format="NETCDF4") as ds:
        ds.createDimension("valid_time", 1)
        ds.createDimension("sigma", model.nlev)
        ds.createDimension("lat", model.nlat)
        ds.createDimension("lon", model.nlon)
        ds.createVariable("sigma", "f8", ("sigma",))[:] = model.sigma
        ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
        ds.createVariable("lon", "f8", ("lon",))[:] = model.lon
        ds.createVariable("u", "f8", ("valid_time", "sigma", "lat", "lon"))[:] = state["u"][
            None, ...
        ]
        ds.createVariable("ps", "f8", ("valid_time", "lat", "lon"))[:] = state["ps"][None, ...]

    with DryLBM.from_netcdf(nc_bs, truncation=5) as loaded_nc:
        np.testing.assert_allclose(loaded_nc.get_basic_state()["u"], state["u"])
        np.testing.assert_allclose(loaded_nc.get_basic_state()["ps"], state["ps"])

    nc_f = tmp_path / "singleton_valid_time_no_coord_f.nc"
    with netCDF4.Dataset(str(nc_f), "w", format="NETCDF4") as ds:
        ds.createDimension("valid_time", 1)
        ds.createDimension("sigma", model.nlev)
        ds.createDimension("lat", model.nlat)
        ds.createDimension("lon", model.nlon)
        ds.createVariable("sigma", "f8", ("sigma",))[:] = model.sigma
        ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
        ds.createVariable("lon", "f8", ("lon",))[:] = model.lon
        vq = ds.createVariable("forcing_T", "f8", ("valid_time", "sigma", "lat", "lon"))
        vq.units = "K s-1"
        vq[:] = q_ref[None, ...]
        vfps = ds.createVariable("forcing_ps", "f8", ("valid_time", "lat", "lon"))
        vfps.units = "Pa s-1"
        vfps[:] = fps_ref[None, ...]

    forcing_nc = model.read_forcing(nc_f)
    np.testing.assert_allclose(forcing_nc["forcing_T"], q_ref)
    np.testing.assert_allclose(forcing_nc["forcing_ps"], fps_ref)

    # xarray basic state & forcing with singleton valid_time and no valid_time coord variable
    ds_bs = xr.Dataset(
        data_vars={
            "u": (("valid_time", "sigma", "lat", "lon"), state["u"][None, ...]),
            "ps": (("valid_time", "lat", "lon"), state["ps"][None, ...]),
        },
        coords={
            "sigma": ("sigma", model.sigma),
            "lat": ("lat", model.lat),
            "lon": ("lon", model.lon),
        },
    )
    with DryLBM.from_xarray(ds_bs, truncation=5) as loaded_xr:
        np.testing.assert_allclose(loaded_xr.get_basic_state()["u"], state["u"])
        np.testing.assert_allclose(loaded_xr.get_basic_state()["ps"], state["ps"])

    ds_f = xr.Dataset(
        data_vars={
            "forcing_T": (
                ("valid_time", "sigma", "lat", "lon"),
                q_ref[None, ...],
                {"units": "K s-1"},
            ),
            "forcing_ps": (("valid_time", "lat", "lon"), fps_ref[None, ...], {"units": "Pa s-1"}),
        },
        coords={
            "sigma": ("sigma", model.sigma),
            "lat": ("lat", model.lat),
            "lon": ("lon", model.lon),
        },
    )
    forcing_xr = model.read_forcing_xarray(ds_f)
    np.testing.assert_allclose(forcing_xr["forcing_T"], q_ref)
    np.testing.assert_allclose(forcing_xr["forcing_ps"], fps_ref)


@pytest.mark.grib
@pytest.mark.parametrize("same_levels", [False, True])
@pytest.mark.parametrize("conflict", ["duplicate", "snapshot"])
def test_optional_historical_grib_diagnostic_conflicts_are_selection_scoped(
    tmp_path: Path, model: DryLBM, state, same_levels, conflict
):
    """Ignore off-grid optional diagnostics but refuse ambiguous selected W."""
    ec = pytest.importorskip("eccodes")
    sigma = model.sigma if same_levels else np.array([1.0, 0.75, 0.5, 0.25])
    core = tmp_path / "core.grib2"
    extra = tmp_path / "extra.grib2"
    write_grib(core, state, sigma=model.sigma, lat=model.lat, lon=model.lon)
    write_grib(
        extra,
        {"W": np.full_like(state["T"], 1e-3)},
        sigma=sigma,
        lat=model.lat,
        lon=model.lon,
    )
    with extra.open("rb") as fin, core.open("ab") as fout:
        i = 0
        while (h := ec.codes_grib_new_from_file(fin)) is not None:
            if conflict == "snapshot" and i:
                ec.codes_set_long(h, "dataDate", 20200102)
            fout.write(ec.codes_get_message(h))
            if conflict == "duplicate":
                ec.codes_set_values(h, np.full(model.nlat * model.nlon, 2e-3))
                fout.write(ec.codes_get_message(h))
            ec.codes_release(h)
            i += 1
    key = (
        "var_diagnostic_duplicate_conflicts"
        if conflict == "duplicate"
        else "var_snapshot_conflicts"
    )
    with pytest.warns(UserWarning, match="Optional GRIB diagnostic fields"):
        assert "W" in read_grib(core)[key]
    dst = tmp_path / "converted.nc"
    with pytest.warns(UserWarning) as rec:
        status = cli_main(["convert", str(core), str(dst)])
    if same_levels:
        assert status != 0 and not dst.exists()
    else:
        assert status == 0
        assert "W" not in read_netcdf(dst)["fields"]
        assert any("not on the sigma levels of the output" in str(w.message) for w in rec)
