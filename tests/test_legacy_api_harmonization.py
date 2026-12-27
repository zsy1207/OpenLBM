"""Tests for harmonized legacy APIs, compatibility aliases, I/O export, and __all__ hygiene."""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import typing
import warnings

import netCDF4
import numpy as np
import pytest
from openlbm import DryLBM, read_grib, read_netcdf, to_xarray, write_grib, write_netcdf
from openlbm.core import HdiffMomentumMode, VerticalScheme
from openlbm.legacy_aim import LegacyAIMDry
from openlbm.legacy_aim_steady import LegacyAIMSteadyDry, scalar_zonal_basic_state
from openlbm.legacy_history import LegacyTwoLevelTime
from openlbm.legacy_time import LegacyVerticalDiffusion
from openlbm.legacy_tintgr import (
    LegacyDryDay,
    LegacyTintgrDry,
    historical_dry_gravity_split,
    historical_dry_rates,
)


def _make_legacy_model(*, zonal: bool = False) -> DryLBM:
    sigma = np.array([0.86, 0.51, 0.14])
    half = np.array([1.0, 0.70, 0.30, 0.0])
    model = DryLBM(
        truncation=3,
        nlev=3,
        sigma=sigma,
        sigma_half=half,
        num_threads=1,
        vertical_scheme=VerticalScheme.ARAKAWA_SUAREZ,
        hdiff_order=2,
        hdiff_efold_sec=86400.0,
        hdiff_momentum_mode=HdiffMomentumMode.HISTORICAL_SHIFTED,
        rayleigh_vor=np.full(3, 2e-6),
        rayleigh_div=np.full(3, 3e-6),
        newtonian_T=np.array([4e-6, 5e-6, 6e-6]),
        pi_damping=0.0,
        transient_only=True,
    )
    lat, lon = np.meshgrid(np.deg2rad(model.lat), np.deg2rad(model.lon), indexing="ij")
    temp = (
        220.0
        + 50.0 * model.sigma[:, None, None]
        + np.broadcast_to(3.0 * np.sin(lat), (3, model.nlat, model.nlon))
    )
    u = np.broadcast_to((4.0 + model.sigma[:, None, None]) * np.cos(lat), temp.shape).copy()
    v = np.zeros_like(u)
    ps = np.full(lat.shape, 100000.0)
    if not zonal:
        u += 0.4 * np.cos(lat) * np.cos(lon)
        v += 0.3 * np.cos(lat) * np.sin(lon)
        ps += 500.0 * np.cos(lat) * np.cos(lon)
    model.set_basic_state(u=u, v=v, T=temp, ps=ps, warn_subtruncation=False)
    return model


def _projected_state(model: DryLBM, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scale = np.repeat([1e-6] * 6 + [1.0] * 3 + [1e-3], model.nmodes)
    x = scale * rng.normal(size=model.state_size)
    x[:: model.nmodes] = 0.0
    return x


def _projected_forcing(model: DryLBM, seed: int = 11) -> np.ndarray:
    x = _projected_state(model, seed=seed) * 1e-6
    x[-model.nmodes :] = 0.0
    return x


def test_legacy_modules_define_public_only_all() -> None:
    expected = {
        "openlbm.legacy_aim": ["LegacyAIMDry"],
        "openlbm.legacy_aim_steady": [
            "LegacyAIMSteadyDry",
            "LegacyAIMSteadyResult",
            "scalar_zonal_basic_state",
        ],
        "openlbm.legacy_tintgr": [
            "LegacyDryCheckpoint",
            "LegacyDryDay",
            "LegacyTintgrDry",
            "historical_dry_gravity_split",
            "historical_dry_rates",
        ],
        "openlbm.legacy_history": [
            "LegacyDailySample",
            "LegacyTimeHistory",
            "LegacyTwoLevelTime",
        ],
        "openlbm.legacy_time": [
            "LegacyVerticalDiffusion",
            "LegacyVerticalDiffusionStep",
        ],
    }
    for mod_name, expected_names in expected.items():
        mod = importlib.import_module(mod_name)
        assert hasattr(mod, "__all__")
        exported = list(mod.__all__)
        assert exported == sorted(expected_names)
        for symbol in exported:
            assert not symbol.startswith("_")
            assert hasattr(mod, symbol)


def test_legacy_public_annotations_resolvable_at_runtime() -> None:
    modules = (
        "openlbm.legacy_aim",
        "openlbm.legacy_aim_steady",
        "openlbm.legacy_tintgr",
        "openlbm.legacy_history",
        "openlbm.legacy_time",
    )
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        for symbol in mod.__all__:
            obj = getattr(mod, symbol)
            if inspect.isclass(obj):
                if dataclasses.is_dataclass(obj):
                    hints = typing.get_type_hints(obj)
                    assert hints
                for attr_name, member in vars(obj).items():
                    if attr_name.startswith("_") and attr_name != "__init__":
                        continue
                    if isinstance(member, property) and member.fget is not None:
                        typing.get_type_hints(member.fget)
                    elif isinstance(member, (classmethod, staticmethod)):
                        typing.get_type_hints(member.__func__)
                    elif callable(member):
                        typing.get_type_hints(member)
            elif callable(obj):
                typing.get_type_hints(obj)


def test_legacy_aim_grid_response_io_and_ps_alias(tmp_path) -> None:
    with _make_legacy_model() as model:
        aim = LegacyAIMDry(
            model,
            dt=2400.0,
            classic_omit_cross_ke=True,
            subtract_arithmetic_temperature_mean=True,
        )
        x = _projected_state(model)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = aim.grid_response(x)
            assert isinstance(out, dict)
            assert list(out) == ["u", "v", "T", "ps"]
            assert len(out) == 4
            assert "ps" in out
            ps_canonical = out["ps"]
            assert aim.update_norm(np.zeros_like(x), x) > 0.0
        assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]

        # Deprecated ps_Pa alias resolves to canonical ps with DeprecationWarning
        with pytest.warns(DeprecationWarning, match="ps"):
            ps_alias = out["ps_Pa"]
        np.testing.assert_array_equal(ps_alias, ps_canonical)
        assert ps_alias is ps_canonical

        with pytest.warns(DeprecationWarning, match="ps"):
            assert "ps_Pa" in out

        with pytest.warns(DeprecationWarning, match="ps"):
            assert out.get("ps_Pa") is ps_canonical

        assert out.get("nonexistent", None) is None
        with pytest.raises(KeyError):
            _ = out["nonexistent"]

        # Full dict compatibility: copy, assignment, update, pop, setdefault
        copied = out.copy()
        assert isinstance(copied, dict)
        assert copied is not out
        extra = np.zeros_like(ps_canonical)
        copied["extra"] = extra
        assert "extra" not in out
        assert copied["extra"] is extra
        copied.update({"extra2": extra})
        assert copied.pop("extra2") is extra
        new_ps = ps_canonical * 2.0
        with pytest.warns(DeprecationWarning, match="ps"):
            copied["ps_Pa"] = new_ps
        assert copied["ps"] is new_ps
        with pytest.warns(DeprecationWarning, match="ps"):
            assert copied.setdefault("ps_Pa", extra) is new_ps
        with pytest.warns(DeprecationWarning, match="ps"):
            copied.update(ps_Pa=ps_canonical)
        assert copied["ps"] is ps_canonical
        with pytest.warns(DeprecationWarning, match="ps"):
            popped = copied.pop("ps_Pa")
        assert popped is ps_canonical
        assert "ps" not in copied
        assert copied.pop("ps_Pa", None) is None

        # Direct NetCDF4 export with CF metadata
        nc_path = tmp_path / "aim_response.nc"
        write_netcdf(nc_path, out, sigma=model.sigma, lat=model.lat, lon=model.lon)
        with netCDF4.Dataset(nc_path) as nc:
            assert "ps" in nc.variables
            assert "ps_Pa" not in nc.variables
            assert nc.variables["ps"].getncattr("standard_name") == "surface_air_pressure"
            assert nc.variables["ps"].getncattr("units") == "Pa"
        loaded_nc = read_netcdf(nc_path)
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(loaded_nc["fields"][key], out[key])

        # Direct xarray export with CF metadata
        ds = to_xarray(out, sigma=model.sigma, lat=model.lat, lon=model.lon)
        assert "ps" in ds.data_vars
        assert ds["ps"].attrs["standard_name"] == "surface_air_pressure"
        assert ds["ps"].attrs["units"] == "Pa"
        np.testing.assert_array_equal(ds["ps"].values, out["ps"])

        # Direct GRIB2 export (previously raised ValueError on ps_Pa)
        grib_path = tmp_path / "aim_response.grib2"
        write_grib(grib_path, out, sigma=model.sigma, lat=model.lat, lon=model.lon)
        loaded_grib = read_grib(grib_path)
        for key in ("u", "v", "T", "ps"):
            assert key in loaded_grib["fields"]
            np.testing.assert_allclose(loaded_grib["fields"][key], out[key], rtol=1e-4, atol=1e-5)


def test_legacy_aim_grid_response_dict_union_alias_consistency() -> None:
    with _make_legacy_model() as model:
        aim = LegacyAIMDry(
            model,
            dt=2400.0,
            classic_omit_cross_ke=True,
            subtract_arithmetic_temperature_mean=True,
        )
        out = aim.grid_response(_projected_state(model, seed=7))
        out2 = aim.grid_response(_projected_state(model, seed=13))
        orig_ps = out["ps"]
        ps_a = orig_ps * 2.0
        ps_b = orig_ps * 3.0
        extra = np.zeros_like(orig_ps)

        # In-place union (|=) with legacy alias updates canonical "ps" without creating "ps_Pa"
        mut = out.copy()
        with pytest.warns(DeprecationWarning, match="ps"):
            mut |= {"ps_Pa": ps_a}
        assert list(mut) == ["u", "v", "T", "ps"]
        assert mut["ps"] is ps_a
        with pytest.warns(DeprecationWarning, match="ps"):
            assert mut["ps_Pa"] is ps_a

        # In-place union (|=) with iterable of pairs
        with pytest.warns(DeprecationWarning, match="ps"):
            mut |= [("ps_Pa", ps_b), ("extra", extra)]
        assert "ps_Pa" not in list(mut)
        assert mut["ps"] is ps_b
        assert mut["extra"] is extra

        # In-place union (|=) overwrite precedence when both canonical and legacy keys appear
        with pytest.warns(DeprecationWarning, match="ps"):
            mut |= {"ps": ps_a, "ps_Pa": ps_b}
        assert "ps_Pa" not in list(mut)
        assert mut["ps"] is ps_b
        with pytest.warns(DeprecationWarning, match="ps"):
            mut |= {"ps_Pa": ps_a, "ps": ps_b}
        assert "ps_Pa" not in list(mut)
        assert mut["ps"] is ps_b

        # Non-mutating union (|) with legacy alias updates canonical "ps" and preserves alias access
        with pytest.warns(DeprecationWarning, match="ps"):
            merged = out | {"ps_Pa": ps_a}
        assert isinstance(merged, dict)
        assert out["ps"] is orig_ps
        assert list(merged) == ["u", "v", "T", "ps"]
        assert merged["ps"] is ps_a
        with pytest.warns(DeprecationWarning, match="ps"):
            assert merged["ps_Pa"] is ps_a

        # Non-mutating union (|) overwrite precedence when both canonical and legacy keys appear
        with pytest.warns(DeprecationWarning, match="ps"):
            merged_alias_last = out | {"ps": ps_a, "ps_Pa": ps_b}
        assert "ps_Pa" not in list(merged_alias_last)
        assert merged_alias_last["ps"] is ps_b
        with pytest.warns(DeprecationWarning, match="ps"):
            merged_canonical_last = out | {"ps_Pa": ps_a, "ps": ps_b}
        assert "ps_Pa" not in list(merged_canonical_last)
        assert merged_canonical_last["ps"] is ps_b

        # Reflected union (dict | out): RHS canonical "ps" takes precedence over LHS "ps_Pa"
        with pytest.warns(DeprecationWarning, match="ps"):
            reflected = {"ps_Pa": ps_a, "extra": extra} | out
        assert isinstance(reflected, dict)
        assert "ps_Pa" not in list(reflected)
        assert reflected["ps"] is orig_ps
        assert reflected["extra"] is extra
        with pytest.warns(DeprecationWarning, match="ps"):
            assert reflected["ps_Pa"] is orig_ps

        # Reflected union when RHS lacks "ps": LHS "ps_Pa" populates canonical "ps"
        without_ps = out.copy()
        del without_ps["ps"]
        with pytest.warns(DeprecationWarning, match="ps"):
            reflected_fallback = {"ps_Pa": ps_a} | without_ps
        assert "ps_Pa" not in list(reflected_fallback)
        assert reflected_fallback["ps"] is ps_a
        with pytest.warns(DeprecationWarning, match="ps"):
            assert reflected_fallback["ps_Pa"] is ps_a

        # Canonical unions emit no DeprecationWarning and respect RHS precedence
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            canon_r = out | {"ps": ps_a}
            canon_l = {"ps": ps_a, "extra": extra} | out
            canon_both = out | out2
            canon_inplace = out.copy()
            canon_inplace |= out2
        assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert canon_r["ps"] is ps_a
        assert canon_l["ps"] is orig_ps
        assert canon_l["extra"] is extra
        assert canon_both["ps"] is out2["ps"]
        assert canon_inplace["ps"] is out2["ps"]

        # Merged output exports cleanly via to_xarray with updated canonical ps
        ds = to_xarray(merged, sigma=model.sigma, lat=model.lat, lon=model.lon)
        assert "ps" in ds.data_vars
        assert "ps_Pa" not in ds.data_vars
        np.testing.assert_array_equal(ds["ps"].values, ps_a)

        # Unsupported operand types match dict union behavior
        with pytest.raises(TypeError):
            _ = out | 123  # type: ignore[operator]
        with pytest.raises(TypeError):
            _ = 123 | out  # type: ignore[operator]


def test_legacy_dry_day_ps_to_grid_dict_and_io(tmp_path) -> None:
    with _make_legacy_model() as model:
        f_spec = _projected_forcing(model)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            stepper = LegacyTintgrDry(model, dt=2400, f_spec=f_spec, historic_ke=True)
            day = next(stepper.days(total_days=1))
            grid = day.to_grid_dict()
            ps_canonical = day.ps
        assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]

        assert list(grid) == ["u", "v", "T", "ps"]
        assert not ps_canonical.flags.writeable
        assert grid["ps"] is ps_canonical
        assert day.ps_Pa is ps_canonical

        # Preserve existing dataclass contract: LegacyDryDay(ps_Pa=...), replace, asdict
        rebuilt = LegacyDryDay(
            day_index=day.day_index,
            sample_count=day.sample_count,
            duration_seconds=day.duration_seconds,
            nominal_midpoint_seconds=day.nominal_midpoint_seconds,
            u=day.u,
            v=day.v,
            T=day.T,
            ps_Pa=day.ps_Pa,
            terminal_history=day.terminal_history,
        )
        assert rebuilt.ps is day.ps_Pa
        scaled_ps = day.ps_Pa * 2.0
        replaced = dataclasses.replace(day, ps_Pa=scaled_ps)
        assert replaced.ps is scaled_ps
        assert replaced.ps_Pa is scaled_ps
        day_dict = dataclasses.asdict(day)
        assert "ps_Pa" in day_dict
        np.testing.assert_array_equal(day_dict["ps_Pa"], ps_canonical)

        # Direct NetCDF4 export with CF metadata
        nc_path = tmp_path / "tintgr_day.nc"
        write_netcdf(nc_path, grid, sigma=model.sigma, lat=model.lat, lon=model.lon)
        with netCDF4.Dataset(nc_path) as nc:
            assert "ps" in nc.variables
            assert nc.variables["ps"].getncattr("standard_name") == "surface_air_pressure"
            assert nc.variables["ps"].getncattr("units") == "Pa"
        loaded_nc = read_netcdf(nc_path)
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(loaded_nc["fields"][key], grid[key])

        # Direct xarray export with CF metadata
        ds = to_xarray(grid, sigma=model.sigma, lat=model.lat, lon=model.lon)
        assert ds["ps"].attrs["standard_name"] == "surface_air_pressure"
        assert ds["ps"].attrs["units"] == "Pa"

        # Direct GRIB2 export
        grib_path = tmp_path / "tintgr_day.grib2"
        write_grib(grib_path, grid, sigma=model.sigma, lat=model.lat, lon=model.lon)
        loaded_grib = read_grib(grib_path)
        for key in ("u", "v", "T", "ps"):
            assert key in loaded_grib["fields"]
            np.testing.assert_allclose(loaded_grib["fields"][key], grid[key], rtol=1e-4, atol=1e-5)


def test_legacy_vertical_diffusion_aliases_and_conflicts() -> None:
    with _make_legacy_model() as model:
        x = _projected_state(model)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            vd_dt = LegacyVerticalDiffusion(
                truncation=model.truncation,
                sigma=model.sigma,
                sigma_half=model.sigma_half,
                dt=1800.0,
                vor_tau_days=1000.0,
            )
            vd_model_dt = LegacyVerticalDiffusion.from_model(model, dt=1800.0, vor_tau_days=1000.0)
            y_pos = vd_dt.apply(x)
            y_kw = vd_dt.apply(x_spec=x)
        assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert vd_dt.dt == vd_dt.delta == 1800.0
        assert vd_model_dt.dt == vd_model_dt.delta == 1800.0
        np.testing.assert_array_equal(y_pos, y_kw)

        with pytest.warns(DeprecationWarning, match="dt"):
            vd_delta = LegacyVerticalDiffusion(
                truncation=model.truncation,
                sigma=model.sigma,
                sigma_half=model.sigma_half,
                delta=1800.0,
                vor_tau_days=1000.0,
            )
        with pytest.warns(DeprecationWarning, match="dt"):
            vd_model_delta = LegacyVerticalDiffusion.from_model(
                model, delta=1800.0, vor_tau_days=1000.0
            )
        with pytest.warns(DeprecationWarning, match="x_spec"):
            y_alias = vd_delta.apply(state_spec=x)
        np.testing.assert_array_equal(y_alias, y_pos)
        np.testing.assert_array_equal(vd_model_delta.apply(x), y_pos)

        with pytest.raises(TypeError):
            LegacyVerticalDiffusion(
                truncation=model.truncation,
                sigma=model.sigma,
                sigma_half=model.sigma_half,
                dt=1800.0,
                delta=1800.0,
            )
        with pytest.raises(TypeError):
            LegacyVerticalDiffusion(
                truncation=model.truncation,
                sigma=model.sigma,
                sigma_half=model.sigma_half,
            )
        with pytest.raises(TypeError):
            LegacyVerticalDiffusion.from_model(model, dt=1800.0, delta=1800.0)
        with pytest.raises(TypeError):
            vd_dt.apply(x, state_spec=x)
        with pytest.raises(TypeError):
            vd_dt.apply(x_spec=x, state_spec=x)
        with pytest.raises(TypeError):
            vd_dt.apply()


def test_legacy_two_level_time_aliases_and_conflicts() -> None:
    with _make_legacy_model() as model:
        cfg = model.get_physical_config()
        basic = model.get_basic_state()
        H, M, g, ds, _ = historical_dry_gravity_split(
            model.sigma, model.sigma_half, basic["T"], r_gas=cfg["r_gas"], cp=cfg["cp"]
        )
        scalar, historic = historical_dry_rates(
            model.truncation, cfg["hdiff_order"], cfg["hdiff_efold_sec"]
        )
        drag = model.get_damping_profiles()
        split = dict(
            radius=cfg["radius"],
            hydro=H,
            temperature_divergence=M,
            pressure_geopotential=g,
            sigma_thickness=ds,
            rayleigh_vor=drag["rayleigh_vor"][:, None] + historic,
            rayleigh_div=drag["rayleigh_div"][:, None] + historic,
            newtonian_T=drag["newtonian_T"][:, None] + scalar,
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            t_dt = LegacyTwoLevelTime.from_model(model, dt=2400, **split)
        assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert t_dt.dt == t_dt.delta == 2400

        with pytest.warns(DeprecationWarning, match="dt"):
            t_delta = LegacyTwoLevelTime.from_model(model, delta=2400, **split)
        assert t_delta.dt == t_delta.delta == 2400

        with pytest.raises(TypeError):
            LegacyTwoLevelTime.from_model(model, dt=2400, delta=2400, **split)
        with pytest.raises(TypeError):
            LegacyTwoLevelTime.from_model(model, **split)
        with pytest.raises(TypeError):
            LegacyTwoLevelTime(
                truncation=model.truncation,
                dt=2400,
                delta=2400,
                basic_pressure_pa=basic["ps"],
                synthesize_log_pressure=model.spec_to_grid_2d,
                analyze_log_pressure=model.grid_to_spec_2d,
                **split,
            )


def test_legacy_tintgr_aliases_and_conflicts() -> None:
    with _make_legacy_model() as model:
        f_spec = _projected_forcing(model)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            s_dt = LegacyTintgrDry(model, dt=2400, f_spec=f_spec, historic_ke=True)
            h0 = s_dt.start()
            h1_pos = s_dt.advance(h0)
            h1_kw = s_dt.advance(history=h0)
            c_pos = s_dt.checkpoint(h1_pos)
            c_kw = s_dt.checkpoint(history=h1_pos)
        assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert s_dt.dt == s_dt.delta == 2400
        np.testing.assert_array_equal(h1_pos.current_spec, h1_kw.current_spec)
        np.testing.assert_array_equal(c_pos.current_spec, c_kw.current_spec)

        with pytest.warns(DeprecationWarning, match="dt"):
            s_delta = LegacyTintgrDry(model, delta=2400, f_spec=f_spec, historic_ke=True)
        assert s_delta.dt == s_delta.delta == 2400

        with pytest.warns(DeprecationWarning, match="history"):
            h1_alias = s_dt.advance(state=h0)
        np.testing.assert_array_equal(h1_alias.current_spec, h1_pos.current_spec)

        with pytest.warns(DeprecationWarning, match="history"):
            c_alias = s_dt.checkpoint(state=h1_pos)
        np.testing.assert_array_equal(c_alias.current_spec, c_pos.current_spec)

        with pytest.raises(TypeError):
            LegacyTintgrDry(model, dt=2400, delta=2400, f_spec=f_spec, historic_ke=True)
        with pytest.raises(TypeError):
            LegacyTintgrDry(model, f_spec=f_spec, historic_ke=True)
        with pytest.raises(TypeError):
            s_dt.advance(h0, state=h0)
        with pytest.raises(TypeError):
            s_dt.advance(history=h0, state=h0)
        with pytest.raises(TypeError):
            s_dt.advance()
        with pytest.raises(TypeError):
            s_dt.checkpoint(h0, state=h0)
        with pytest.raises(TypeError):
            s_dt.checkpoint(history=h0, state=h0)
        with pytest.raises(TypeError):
            s_dt.checkpoint()


def test_legacy_aim_and_steady_aliases_and_conflicts() -> None:
    with _make_legacy_model(zonal=False) as full, _make_legacy_model(zonal=True) as zonal:
        zonal_fields = scalar_zonal_basic_state(full)
        zonal.set_basic_state(**zonal_fields, warn_subtruncation=False)

        x = _projected_state(zonal)
        x_m0 = x.copy()
        x_m0.reshape(3 * zonal.nlev + 1, zonal.nmodes)[:, zonal.truncation + 1 :] = 0.0
        f = _projected_forcing(full)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            aim_full = LegacyAIMDry(
                full,
                dt=2400.0,
                classic_omit_cross_ke=True,
                subtract_arithmetic_temperature_mean=True,
            )
            aim_zonal = LegacyAIMDry(
                zonal,
                dt=2400.0,
                classic_omit_cross_ke=True,
                subtract_arithmetic_temperature_mean=True,
                fast_reference_temperature=aim_full.reference_temperature,
            )
            op_can = aim_zonal.apply_operator(x_spec=x)
            zf_can = aim_zonal.sample_zonal_full_tendency(x_spec=x)
            zm_can = aim_zonal.sample_zonal_matrix_tendency(x_spec=x_m0, zonal_order=0)
            az_can = aim_zonal.apply_zonal_matrix_tendency(x_spec=x)
            mf_can = aim_full.modify_forcing(f_spec=f)
            gr_can = aim_full.grid_response(x_spec=x)
            solver = LegacyAIMSteadyDry(aim_full, aim_zonal)
            res_can = solver.solve(f_spec=f, tol=1e-6, restart=16, max_iter=32)
        assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert aim_full.dt == aim_full.delta == 2400.0

        with pytest.warns(DeprecationWarning, match="dt"):
            aim_delta = LegacyAIMDry(
                full,
                delta=2400.0,
                classic_omit_cross_ke=True,
                subtract_arithmetic_temperature_mean=True,
            )
        assert aim_delta.dt == aim_delta.delta == 2400.0

        with pytest.warns(DeprecationWarning, match="x_spec"):
            np.testing.assert_array_equal(aim_zonal.apply_operator(state_spec=x), op_can)
        with pytest.warns(DeprecationWarning, match="x_spec"):
            np.testing.assert_array_equal(
                aim_zonal.sample_zonal_full_tendency(state_spec=x), zf_can
            )
        with pytest.warns(DeprecationWarning, match="x_spec"):
            np.testing.assert_array_equal(
                aim_zonal.sample_zonal_matrix_tendency(state_spec=x_m0, zonal_order=0), zm_can
            )
        with pytest.warns(DeprecationWarning, match="x_spec"):
            np.testing.assert_array_equal(
                aim_zonal.apply_zonal_matrix_tendency(state_spec=x), az_can
            )
        with pytest.warns(DeprecationWarning, match="f_spec"):
            np.testing.assert_array_equal(aim_full.modify_forcing(forcing_spec=f), mf_can)
        with pytest.warns(DeprecationWarning, match="x_spec"):
            gr_alias = aim_full.grid_response(state_spec=x)
        np.testing.assert_array_equal(gr_alias["ps"], gr_can["ps"])
        with pytest.warns(DeprecationWarning, match="f_spec"):
            res_alias = solver.solve(forcing_spec=f, tol=1e-6, restart=16, max_iter=32)
        np.testing.assert_array_equal(res_alias.state_spec, res_can.state_spec)

        # Conflicting canonical + alias raises TypeError
        with pytest.raises(TypeError):
            LegacyAIMDry(
                full,
                dt=2400.0,
                delta=2400.0,
                classic_omit_cross_ke=True,
                subtract_arithmetic_temperature_mean=True,
            )
        with pytest.raises(TypeError):
            LegacyAIMDry(
                full,
                classic_omit_cross_ke=True,
                subtract_arithmetic_temperature_mean=True,
            )
        with pytest.raises(TypeError):
            aim_zonal.apply_operator(x, state_spec=x)
        with pytest.raises(TypeError):
            aim_zonal.apply_operator()
        with pytest.raises(TypeError):
            aim_zonal.sample_zonal_full_tendency(x, state_spec=x)
        with pytest.raises(TypeError):
            aim_zonal.sample_zonal_matrix_tendency(x_m0, zonal_order=0, state_spec=x_m0)
        with pytest.raises(TypeError):
            aim_zonal.apply_zonal_matrix_tendency(x, state_spec=x)
        with pytest.raises(TypeError):
            aim_full.modify_forcing(f, forcing_spec=f)
        with pytest.raises(TypeError):
            aim_full.modify_forcing()
        with pytest.raises(TypeError):
            aim_full.grid_response(x, state_spec=x)
        with pytest.raises(TypeError):
            solver.solve(f, forcing_spec=f)
        with pytest.raises(TypeError):
            solver.solve()
