"""In-package reanalysis basic-state preparation for OpenLBM.

Provides composable pure-NumPy/xarray helpers to prepare pressure-level and
hybrid-sigma-pressure atmospheric datasets (ERA5, NCEP, CMIP, CF-1.8) onto any
:class:`~openlbm.DryLBM` native Gaussian latitude/longitude and sigma grid:

- :func:`regrid_horizontal_to_gaussian`: Regular-to-Gaussian bilinear regridding
  with global coverage enforcement and strict ``NaN`` mask propagation.
- :func:`interpolate_pressure_to_sigma`: Log-pressure interpolation from 1D
  isobaric levels onto ``sigma * ps`` with underground masking, no top
  extrapolation, no underground bridging, and optional near-surface anchors.
- :func:`interpolate_hybrid_to_sigma`: Log-pressure interpolation from 3D
  hybrid-sigma-pressure levels (``p = ap + b * ps`` or ``p = a * p0 + b * ps``)
  onto ``sigma * ps`` with the same physical guardrails.
- :func:`prepare_basic_state`: End-to-end preparation from ``xarray.Dataset``
  objects or NetCDF file paths into a native-sigma ``xarray.Dataset`` ready for
  :meth:`~openlbm.DryLBM.from_xarray` (and optional NetCDF4 output).
"""

from __future__ import annotations

import contextlib
import math
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, Union, overload

import numpy as np

from .core import HdiffMomentumMode, VerticalScheme
from .io import (
    _GRID_RELATIVE_WIND_STANDARD_NAMES,
    DEFAULT_MAX_IO_BYTES,
    _DatasetByteBudget,
    _extract_backend_datatype,
    _grid_relative_wind_reason,
    _import_xarray,
    _loaded_netcdf4,
    _parse_unit,
    _validate_max_bytes,
    _validate_numeric_dtype,
    to_xarray,
    write_netcdf,
)
from .model import DryLBM

GRAVITY: float = 9.80665
RD_DRY: float = 287.05


def _require_xarray() -> Any:
    """Import and return ``xarray`` on demand with actionable install guidance."""
    return _import_xarray("reanalysis dataset operations")


if TYPE_CHECKING:
    import xarray as xr

    DatasetOrPath: TypeAlias = xr.Dataset | str | os.PathLike[str]
    _SurfacePressureRecord: TypeAlias = tuple[
        str, xr.Dataset, str, np.ndarray, np.ndarray, np.ndarray, object | None
    ]
else:

    class _LazyXarray:
        """Resolve ``xr.<attr>`` lazily so runtime type hints work without eager imports."""

        def __getattr__(self, name: str) -> Any:
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return getattr(_require_xarray(), name)

    xr = _LazyXarray()
    DatasetOrPath: TypeAlias = Union["xr.Dataset", str, os.PathLike[str]]
_PLEV_COORD_ALIASES: tuple[str, ...] = (
    "level",
    "plev",
    "pressure_level",
    "isobaricInhPa",
    "lev",
    "p",
)
_HYBRID_COORD_ALIASES: tuple[str, ...] = (
    "lev",
    "level",
    "model_level",
    "hybrid",
    "eta",
    "nhym",
    "mid_levels",
)
_LAT_COORD_ALIASES: tuple[str, ...] = ("latitude", "lat")
_LON_COORD_ALIASES: tuple[str, ...] = ("longitude", "lon")
_TIME_COORD_ALIASES: tuple[str, ...] = ("time", "valid_time")

_U_ALIASES: tuple[str, ...] = ("u", "uwnd", "ua", "u_component_of_wind", "eastward_wind")
_V_ALIASES: tuple[str, ...] = ("v", "vwnd", "va", "v_component_of_wind", "northward_wind")
_T_ALIASES: tuple[str, ...] = ("T", "t", "air", "ta", "temperature", "air_temperature")
_PS_ALIASES: tuple[str, ...] = ("ps", "sp", "pres", "surface_pressure", "surface_air_pressure")
_T2M_ALIASES: tuple[str, ...] = ("t2m", "2t", "tas", "T2m", "t_2m", "air_2m")
_U10_ALIASES: tuple[str, ...] = ("u10", "10u", "uas", "U10", "u_10m", "uwnd_10m")
_V10_ALIASES: tuple[str, ...] = ("v10", "10v", "vas", "V10", "v_10m", "vwnd_10m")

_AP_ALIASES: tuple[str, ...] = ("ap", "ap_mid", "a_coeff", "hyam")
_A_ALIASES: tuple[str, ...] = ("a", "a_mid", "hyam")
_B_ALIASES: tuple[str, ...] = ("b", "b_mid", "b_coeff", "hybm")
_P0_ALIASES: tuple[str, ...] = ("p0", "P0", "p_ref", "pref")

_MSLP_NAMES: frozenset[str] = frozenset({"msl", "mslp", "slp", "prmsl", "psl"})
_MSLP_STANDARD_NAMES: frozenset[str] = frozenset(
    {
        "air_pressure_at_mean_sea_level",
        "air_pressure_at_sea_level",
    }
)
_DIMENSIONLESS_STRINGS: frozenset[str] = frozenset(
    {"", "1", "-", "~", "none", "dimensionless", "unitless", "numeric"}
)
_LENGTH_UNIT_FACTORS_M: dict[str, float] = {
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "metre": 1.0,
    "metres": 1.0,
    "km": 1000.0,
    "kilometer": 1000.0,
    "kilometers": 1000.0,
    "kilometre": 1000.0,
    "kilometres": 1000.0,
    "hm": 100.0,
    "hectometer": 100.0,
    "hectometers": 100.0,
    "hectometre": 100.0,
    "hectometres": 100.0,
    "dam": 10.0,
    "decameter": 10.0,
    "decameters": 10.0,
    "decametre": 10.0,
    "decametres": 10.0,
    "dm": 0.1,
    "decimeter": 0.1,
    "decimeters": 0.1,
    "decimetre": 0.1,
    "decimetres": 0.1,
    "cm": 0.01,
    "centimeter": 0.01,
    "centimeters": 0.01,
    "centimetre": 0.01,
    "centimetres": 0.01,
    "mm": 0.001,
    "millimeter": 0.001,
    "millimeters": 0.001,
    "millimetre": 0.001,
    "millimetres": 0.001,
    "ft": 0.3048,
    "foot": 0.3048,
    "feet": 0.3048,
}
_NON_HEIGHT_VERTICAL_STANDARD_NAMES: frozenset[str] = frozenset(
    {
        "altitude",
        "height_above_mean_sea_level",
        "height_above_geopotential_datum",
        "height_above_reference_ellipsoid",
        "geopotential_height",
        "depth",
        "air_pressure",
        "atmosphere_sigma_coordinate",
        "atmosphere_hybrid_sigma_pressure_coordinate",
        "atmosphere_hybrid_height_coordinate",
    }
)
_HEIGHT_COORD_NAME_RE = re.compile(r"^height(?:[_\-\s].*|\d.*|aboveground.*)?$")

__all__ = [
    "GRAVITY",
    "RD_DRY",
    "interpolate_hybrid_to_sigma",
    "interpolate_pressure_to_sigma",
    "make_synthetic_hybrid_dataset",
    "make_synthetic_reanalysis_dataset",
    "prepare_basic_state",
    "regrid_horizontal_to_gaussian",
]


def _normalize_unit_str(unit: object | None) -> str:
    if unit is None:
        return ""
    return " ".join(str(unit).strip().lower().split())


def _is_mslp_variable(name: str, attrs: dict[str, object]) -> bool:
    if name.strip().lower() in _MSLP_NAMES:
        return True
    std_name = str(attrs.get("standard_name", "")).strip().lower()
    if std_name in _MSLP_STANDARD_NAMES:
        return True
    long_name = str(attrs.get("long_name", "")).strip().lower()
    return "sea level pressure" in long_name or "sea-level pressure" in long_name


def _reject_grid_relative_wind(name: str, attrs: dict[str, object]) -> None:
    std_name = str(attrs.get("standard_name", "")).strip().lower()
    if std_name in _GRID_RELATIVE_WIND_STANDARD_NAMES:
        raise ValueError(f"Variable '{name}': {_grid_relative_wind_reason(std_name)}")


def _convert_pressure_to_pa(values: np.ndarray, units: object | None, label: str) -> np.ndarray:
    u = _normalize_unit_str(units)
    if u == "":
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            raise ValueError(f"{label} contains no finite values")
        max_val = float(np.max(finite))
        if max_val <= 2000.0:
            raise ValueError(
                f"{label} has no 'units' attribute and max value {max_val:g} looks like hPa; "
                "set explicit pressure units ('Pa' or 'hPa') on the input variable."
            )
        return np.asarray(values, dtype=np.float64)
    parsed = _parse_unit(str(units))
    if parsed is not None and parsed[0] == "Pa":
        _, factor, offset = parsed
        arr = np.asarray(values, dtype=np.float64)
        if factor == 1.0 and offset == 0.0:
            return arr
        if offset == 0.0:
            return arr * factor
        if factor == 1.0:
            return arr + offset
        return arr * factor + offset
    raise ValueError(f"Unsupported pressure units {units!r} for {label}")


def _convert_temperature_to_k(values: np.ndarray, units: object | None, label: str) -> np.ndarray:
    u = _normalize_unit_str(units)
    if u == "":
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            raise ValueError(f"{label} contains no finite values")
        min_val = float(np.min(finite))
        max_val = float(np.max(finite))
        if min_val <= 0.0 or max_val < 150.0:
            raise ValueError(
                f"{label} has no 'units' attribute and values in [{min_val:g}, {max_val:g}] "
                "look like Celsius rather than Kelvin; "
                "set explicit temperature units ('K' or 'degC') on the input variable."
            )
        return np.asarray(values, dtype=np.float64)
    parsed = _parse_unit(str(units))
    if parsed is not None and parsed[0] == "K":
        _, factor, offset = parsed
        arr = np.asarray(values, dtype=np.float64)
        if factor == 1.0 and offset == 0.0:
            return arr
        if offset == 0.0:
            return arr * factor
        if factor == 1.0:
            return arr + offset
        return arr * factor + offset
    raise ValueError(f"Unsupported temperature units {units!r} for {label}")


def _convert_wind_to_ms(values: np.ndarray, units: object | None, label: str) -> np.ndarray:
    u = _normalize_unit_str(units)
    if u == "":
        return np.asarray(values, dtype=np.float64)
    parsed = _parse_unit(str(units))
    if parsed is not None and parsed[0] == "m s-1":
        _, factor, offset = parsed
        arr = np.asarray(values, dtype=np.float64)
        if factor == 1.0 and offset == 0.0:
            return arr
        if offset == 0.0:
            return arr * factor
        if factor == 1.0:
            return arr + offset
        return arr * factor + offset
    raise ValueError(f"Unsupported wind units {units!r} for {label}")


def _convert_height_to_m(value: float, units: object | None, label: str) -> float:
    u = _normalize_unit_str(units)
    if u == "":
        raise ValueError(f"{label} is missing length units (e.g. 'm')")
    factor = _LENGTH_UNIT_FACTORS_M.get(u)
    if factor is not None:
        return float(value) * factor
    parsed = _parse_unit(str(units))
    if parsed is not None and parsed[0] == "m":
        _, parsed_factor, offset = parsed
        return float(value) * parsed_factor + offset
    raise ValueError(f"Unsupported height units {units!r} for {label}")


def _classify_vertical_coord(
    name: str, coord: xr.DataArray
) -> Literal["height", "non_height_vertical", "other"]:
    name_l = name.strip().lower()
    std_l = str(coord.attrs.get("standard_name", "")).strip().lower()
    long_l = str(coord.attrs.get("long_name", "")).strip().lower()
    axis_u = str(coord.attrs.get("axis", "")).strip().upper()
    pos_l = str(coord.attrs.get("positive", "")).strip().lower()
    units_raw = coord.attrs.get("units")
    units_l = _normalize_unit_str(units_raw)

    if std_l in _NON_HEIGHT_VERTICAL_STANDARD_NAMES:
        return "non_height_vertical"
    if std_l == "height":
        return "height"
    if name_l in _PLEV_COORD_ALIASES:
        return "non_height_vertical"
    if units_l != "":
        parsed = _parse_unit(str(units_raw))
        if parsed is not None and parsed[0] == "Pa":
            return "non_height_vertical"
    if axis_u == "Z" or pos_l in {"up", "down"}:
        return "height"
    if _HEIGHT_COORD_NAME_RE.match(name_l):
        return "height"
    if "height" in long_l and "geopotential" not in long_l and "sea level" not in long_l:
        return "height"
    return "other"


def _find_singleton_height_dim(ds: xr.Dataset, da: xr.DataArray) -> str | None:
    lat_aliases = {a.lower() for a in _LAT_COORD_ALIASES}
    lon_aliases = {a.lower() for a in _LON_COORD_ALIASES}
    time_aliases = {a.lower() for a in _TIME_COORD_ALIASES}
    non_time_dims = [str(dim) for dim in da.dims if str(dim).lower() not in time_aliases]
    if len(non_time_dims) != 3:
        return None
    has_lat = any(dim.lower() in lat_aliases for dim in non_time_dims)
    has_lon = any(dim.lower() in lon_aliases for dim in non_time_dims)
    if not (has_lat and has_lon):
        return None
    extra_dims = [
        dim
        for dim in non_time_dims
        if dim.lower() not in lat_aliases and dim.lower() not in lon_aliases
    ]
    if len(extra_dims) != 1:
        return None
    zdim = extra_dims[0]
    if int(da.sizes[zdim]) != 1:
        return None
    coord = da.coords.get(zdim)
    if coord is None:
        coord = ds.coords.get(zdim)
    if coord is None:
        return None
    if _classify_vertical_coord(zdim, coord) != "height":
        return None
    return zdim


def _is_surface_anchor_candidate_shape(ds: xr.Dataset, da: xr.DataArray) -> bool:
    time_aliases = {a.lower() for a in _TIME_COORD_ALIASES}
    non_time_dims = [str(dim) for dim in da.dims if str(dim).lower() not in time_aliases]
    if len(non_time_dims) == 2:
        return True
    return _find_singleton_height_dim(ds, da) is not None


def _charge_numeric_var(
    da: xr.DataArray,
    name: str,
    *,
    budget: _DatasetByteBudget | None,
    charged: set[tuple[int, str]] | None = None,
    ds: xr.Dataset | None = None,
    shape: tuple[int, ...] | None = None,
) -> None:
    """Validate fixed-width numeric dtype and charge ``budget`` before reading ``da.values``."""
    key = (id(ds) if ds is not None else id(da), name)
    if charged is not None and key in charged:
        return
    resolved_shape = tuple(int(d) for d in getattr(da, "shape", ())) if shape is None else shape
    if budget is not None:
        budget.charge(name, da, shape=resolved_shape)
    else:
        _validate_numeric_dtype(da, name=name)
    if charged is not None:
        charged.add(key)


def _is_unsupported_netcdf4_backend_dtype(dtype_candidate: Any) -> bool:
    """Return True if ``dtype_candidate`` is a variable-length or compound NetCDF4 type."""
    if dtype_candidate is str:
        return True
    nc_mod = _loaded_netcdf4()
    if nc_mod is None:
        return False
    vl_type = getattr(nc_mod, "VLType", None)
    if vl_type is not None and isinstance(dtype_candidate, vl_type):
        return True
    compound_type = getattr(nc_mod, "CompoundType", None)
    return compound_type is not None and isinstance(dtype_candidate, compound_type)


def _charge_time_coord(
    tcoord: xr.DataArray,
    tdim: str,
    *,
    budget: _DatasetByteBudget | None,
    charged: set[tuple[int, str]] | None = None,
    ds: xr.Dataset | None = None,
) -> None:
    """Validate time-coordinate shape/dtype and charge ``budget`` before reading ``.values``."""
    key = (id(ds) if ds is not None else id(tcoord), tdim)
    if charged is not None and key in charged:
        return

    backend_dt = _extract_backend_datatype(tcoord, name=tdim)
    if _is_unsupported_netcdf4_backend_dtype(backend_dt):
        _validate_numeric_dtype(tcoord, name=tdim)

    tshape = tuple(int(d) for d in getattr(tcoord, "shape", ()))
    raw_dtype = getattr(tcoord, "dtype", None)
    if raw_dtype is not None and (
        np.issubdtype(raw_dtype, np.datetime64)
        or np.issubdtype(raw_dtype, np.timedelta64)
        or np.dtype(raw_dtype).kind == "O"
    ):
        if budget is not None:
            budget.charge(tdim, shape=tshape)
        if charged is not None:
            charged.add(key)
        return

    _charge_numeric_var(tcoord, tdim, budget=budget, charged=charged, ds=ds, shape=tshape)


def _inspect_surface_anchor_height(
    ds: xr.Dataset,
    da: xr.DataArray,
    *,
    budget: _DatasetByteBudget | None = None,
    charged: set[tuple[int, str]] | None = None,
) -> tuple[Literal["height", "none", "invalid", "ambiguous"], float | None, str]:
    lat_aliases = {a.lower() for a in _LAT_COORD_ALIASES}
    lon_aliases = {a.lower() for a in _LON_COORD_ALIASES}
    time_aliases = {a.lower() for a in _TIME_COORD_ALIASES}
    skip_names = lat_aliases | lon_aliases | time_aliases | {str(d).lower() for d in da.dims}

    bound_coords: list[tuple[str, xr.DataArray]] = []
    seen_names: set[str] = set()

    # 1. Singleton height dimension on the variable itself.
    zdim = _find_singleton_height_dim(ds, da)
    if zdim is not None:
        zcoord = da.coords.get(zdim)
        if zcoord is None:
            zcoord = ds.coords.get(zdim)
        if zcoord is not None:
            bound_coords.append((zdim, zcoord))
            seen_names.add(zdim)

    # 2. Explicit CF `coordinates` attribute or NetCDF encoding on the variable.
    raw_coord_specs: list[str] = []
    for raw_spec in (da.attrs.get("coordinates"), da.encoding.get("coordinates")):
        if raw_spec is not None:
            raw_coord_specs.extend(str(raw_spec).split())
    for cname in raw_coord_specs:
        if cname in seen_names or cname.lower() in skip_names:
            continue
        coord: xr.DataArray | None = None
        if cname in da.coords:
            coord = da.coords[cname]
        elif cname in ds.coords:
            coord = ds.coords[cname]
        elif cname in ds.data_vars:
            coord = ds.data_vars[cname]
        if coord is None:
            continue
        if _classify_vertical_coord(cname, coord) != "other":
            bound_coords.append((cname, coord))
            seen_names.add(cname)

    # 3. Unclaimed 0D scalar vertical coordinate(s) in da.coords (when none bound above),
    #    ignoring scalar coordinates explicitly claimed by other variables' `coordinates` attrs.
    using_unbound_scalar = False
    if not bound_coords:
        claimed_by_others: set[str] = set()
        for other_name, other_da in ds.data_vars.items():
            if other_name == da.name:
                continue
            for raw_spec in (
                other_da.attrs.get("coordinates"),
                other_da.encoding.get("coordinates"),
            ):
                if raw_spec is not None:
                    claimed_by_others.update(str(raw_spec).split())
        scalar_vertical: list[tuple[str, xr.DataArray]] = []
        for cname_obj, coord in da.coords.items():
            cname = str(cname_obj)
            if (
                cname in seen_names
                or cname in claimed_by_others
                or cname.lower() in skip_names
                or coord.ndim != 0
            ):
                continue
            if _classify_vertical_coord(cname, coord) != "other":
                scalar_vertical.append((cname, coord))
        if scalar_vertical:
            scalar_vertical.sort(key=lambda item: item[0])
            bound_coords.extend(scalar_vertical)
            using_unbound_scalar = True

    if not bound_coords:
        return "none", None, ""

    def _evaluate_vertical_coord(cname: str, coord: xr.DataArray) -> tuple[bool, float | None, str]:
        kind = _classify_vertical_coord(cname, coord)
        if kind != "height":
            std_name = coord.attrs.get("standard_name")
            units = coord.attrs.get("units")
            return (
                False,
                None,
                f"vertical coordinate '{cname}' (standard_name={std_name!r}, units={units!r}) "
                "is not a height-above-surface coordinate",
            )
        backend_dt = _extract_backend_datatype(coord, name=cname)
        if _is_unsupported_netcdf4_backend_dtype(backend_dt):
            _validate_numeric_dtype(coord, name=cname)
        cshape = tuple(int(d) for d in getattr(coord, "shape", ()))
        if math.prod(cshape) != 1:
            return (
                False,
                None,
                f"height coordinate '{cname}' must be a single numeric value",
            )
        try:
            _validate_numeric_dtype(coord, name=cname)
        except ValueError:
            return (
                False,
                None,
                f"height coordinate '{cname}' must be a single numeric value",
            )
        _charge_numeric_var(coord, cname, budget=budget, charged=charged, ds=ds, shape=cshape)
        arr = np.asarray(coord.values)
        if arr.size != 1 or not np.issubdtype(arr.dtype, np.number):
            return (
                False,
                None,
                f"height coordinate '{cname}' must be a single numeric value",
            )
        raw_val = float(arr.reshape(()).item())
        if not np.isfinite(raw_val):
            return (
                False,
                None,
                f"height coordinate '{cname}' is non-finite ({raw_val!r})",
            )
        units = coord.attrs.get("units")
        try:
            height_m = _convert_height_to_m(raw_val, units, f"height coordinate '{cname}'")
        except ValueError as exc:
            return False, None, str(exc)
        pos_l = str(coord.attrs.get("positive", "")).strip().lower()
        if pos_l == "down":
            height_m = -height_m
        elif pos_l not in {"", "up"}:
            return (
                False,
                None,
                f"height coordinate '{cname}' has unsupported "
                f"positive={coord.attrs.get('positive')!r}",
            )
        pos_suffix = ", positive='down'" if pos_l == "down" else ""
        desc = f"{cname}={raw_val:g} {units} ({height_m:g} m{pos_suffix})"
        return True, height_m, desc

    resolved_heights: list[tuple[str, float, str]] = []
    invalid_reasons: list[str] = []
    for cname, coord in bound_coords:
        ok, height_m, detail = _evaluate_vertical_coord(cname, coord)
        if ok and height_m is not None:
            resolved_heights.append((cname, height_m, detail))
        else:
            if not (using_unbound_scalar and len(bound_coords) > 1):
                return "invalid", None, detail
            invalid_reasons.append(detail)

    if using_unbound_scalar and len(bound_coords) > 1:
        if not resolved_heights:
            return "invalid", None, invalid_reasons[0]
        if invalid_reasons:
            details = "; ".join([*(desc for _, _, desc in resolved_heights), *invalid_reasons])
            return (
                "ambiguous",
                None,
                f"ambiguous unbound scalar vertical coordinates ({details}); "
                "bind a coordinate via 'coordinates' attribute or pass explicit "
                "t2m_var/u10_var/v10_var",
            )
        ref_height = resolved_heights[0][1]
        if any(
            not np.isclose(h, ref_height, rtol=1e-4, atol=1e-4) for _, h, _ in resolved_heights[1:]
        ):
            details = ", ".join(desc for _, _, desc in resolved_heights)
            return (
                "ambiguous",
                None,
                f"ambiguous unbound scalar height coordinates ({details}); "
                "bind a coordinate via 'coordinates' attribute or pass explicit "
                "t2m_var/u10_var/v10_var",
            )
        return "height", ref_height, resolved_heights[0][2]

    ref_height = resolved_heights[0][1]
    if any(not np.isclose(h, ref_height, rtol=1e-4, atol=1e-4) for _, h, _ in resolved_heights[1:]):
        details = ", ".join(desc for _, _, desc in resolved_heights)
        return "invalid", None, f"conflicting height coordinates: {details}"

    return "height", ref_height, resolved_heights[0][2]


def _height_matches(height_m: float, expected_height_m: float) -> bool:
    return bool(np.isclose(height_m, expected_height_m, rtol=1e-4, atol=1e-4))


def _resolve_surface_anchor_var(
    ds: xr.Dataset,
    explicit: str | None,
    aliases: tuple[str, ...],
    standard_names: tuple[str, ...],
    role: str,
    *,
    expected_height_m: float,
    excluded_names: set[str],
    budget: _DatasetByteBudget | None = None,
    charged: set[tuple[int, str]] | None = None,
) -> str | None:
    if explicit is not None:
        if explicit not in ds.data_vars:
            raise ValueError(
                f"Requested {role} variable {explicit!r} not found; "
                f"available variables: {list(ds.data_vars)}"
            )
        status, height_m, detail = _inspect_surface_anchor_height(
            ds, ds[explicit], budget=budget, charged=charged
        )
        if status == "invalid":
            raise ValueError(
                f"Requested {role} variable {explicit!r} has invalid CF height metadata: {detail}"
            )
        if (
            status == "height"
            and height_m is not None
            and not _height_matches(height_m, expected_height_m)
        ):
            raise ValueError(
                f"Requested {role} variable {explicit!r} has CF height {height_m:g} m "
                f"({detail}), expected {expected_height_m:g} m"
            )
        return explicit

    rejected_reasons: list[str] = []
    rejected_names: set[str] = set()

    # 1. Check alias candidates in fixed priority order (independent of dataset iteration order).
    lower_vars = {str(k).lower(): str(k) for k in ds.data_vars}
    alias_candidates: list[str] = []
    seen_alias_vars: set[str] = set()
    for alias in aliases:
        matched = alias if alias in ds.data_vars else lower_vars.get(alias.lower())
        if matched is None or matched in seen_alias_vars:
            continue
        seen_alias_vars.add(matched)
        if matched in excluded_names or not _is_surface_anchor_candidate_shape(ds, ds[matched]):
            continue
        alias_candidates.append(matched)

    for cand in alias_candidates:
        status, height_m, detail = _inspect_surface_anchor_height(
            ds, ds[cand], budget=budget, charged=charged
        )
        if status == "height":
            if height_m is not None and _height_matches(height_m, expected_height_m):
                return cand
            rejected_reasons.append(f"'{cand}' ({detail}, expected {expected_height_m:g} m)")
            rejected_names.add(cand)
        elif status in {"invalid", "ambiguous"}:
            rejected_reasons.append(f"'{cand}' ({detail})")
            rejected_names.add(cand)
        else:
            return cand

    # 2. Check all CF standard_name candidates and resolve deterministically without order bias.
    exact_height_matches: list[str] = []
    unspecified_height_matches: list[str] = []
    for name_obj, da in ds.data_vars.items():
        name = str(name_obj)
        if name in excluded_names or name in rejected_names:
            continue
        if not _is_surface_anchor_candidate_shape(ds, da):
            continue
        std = str(da.attrs.get("standard_name", "")).strip().lower()
        if std not in standard_names:
            continue
        status, height_m, detail = _inspect_surface_anchor_height(
            ds, da, budget=budget, charged=charged
        )
        if status == "height":
            if height_m is not None and _height_matches(height_m, expected_height_m):
                exact_height_matches.append(name)
            else:
                rejected_reasons.append(f"'{name}' ({detail}, expected {expected_height_m:g} m)")
        elif status in {"invalid", "ambiguous"}:
            rejected_reasons.append(f"'{name}' ({detail})")
        else:
            unspecified_height_matches.append(name)

    if len(exact_height_matches) == 1:
        return exact_height_matches[0]
    if len(exact_height_matches) > 1:
        names_str = ", ".join(repr(n) for n in sorted(exact_height_matches))
        raise ValueError(
            f"Ambiguous {role} candidates matching standard_name {standard_names} "
            f"at {expected_height_m:g} m: {names_str}; "
            "pass explicit t2m_var/u10_var/v10_var to disambiguate."
        )
    if len(unspecified_height_matches) > 1:
        names_str = ", ".join(repr(n) for n in sorted(unspecified_height_matches))
        raise ValueError(
            f"Ambiguous {role} candidates matching standard_name {standard_names} "
            f"without CF height metadata to identify {expected_height_m:g} m: {names_str}; "
            "add CF height coordinates with length units or pass explicit "
            "t2m_var/u10_var/v10_var."
        )
    if len(unspecified_height_matches) == 1:
        if rejected_reasons:
            raise ValueError(
                f"Ambiguous {role} candidate {unspecified_height_matches[0]!r} lacks CF height "
                f"metadata while other candidate(s) were rejected ({'; '.join(rejected_reasons)}); "
                f"add CF height coordinates with length units confirming {expected_height_m:g} m "
                "or pass explicit t2m_var/u10_var/v10_var."
            )
        return unspecified_height_matches[0]
    if rejected_reasons:
        raise ValueError(
            f"No valid {role} ({expected_height_m:g} m) variable found; "
            f"rejected candidate(s): {'; '.join(rejected_reasons)}. "
            "Supply a valid 2 m T / 10 m u,v surface_source or explicit "
            "t2m_var/u10_var/v10_var."
        )
    return None


def _find_dim_name(da: xr.DataArray, candidates: tuple[str, ...], role: str) -> str:
    for cand in candidates:
        if cand in da.dims:
            return cand
    lower_map = {str(dim).lower(): str(dim) for dim in da.dims}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise ValueError(
        f"Could not find {role} dimension on variable '{da.name}' (dims={tuple(da.dims)})"
    )


def _select_time_slice(
    da: xr.DataArray,
    time_index: int | None,
    *,
    budget: _DatasetByteBudget | None = None,
    charged: set[tuple[int, str]] | None = None,
    ds: xr.Dataset | None = None,
    read_timestamp: bool = True,
) -> tuple[xr.DataArray, object | None]:
    timestamp: object | None = None
    for tdim in _TIME_COORD_ALIASES:
        if tdim in da.dims:
            size = int(da.sizes[tdim])
            if size == 1 and time_index is None:
                idx = 0
            elif time_index is not None:
                if not (-size <= time_index < size):
                    raise ValueError(
                        f"time_index {time_index} is out of bounds for '{da.name}' "
                        f"dimension '{tdim}' of length {size}"
                    )
                idx = time_index
            else:
                raise ValueError(
                    f"Variable '{da.name}' has '{tdim}' dimension of length {size}; "
                    "pass time_index to select a single snapshot."
                )
            if read_timestamp and timestamp is None and tdim in da.coords:
                tcoord = da.coords[tdim].isel({tdim: idx})
                _charge_time_coord(tcoord, tdim, budget=budget, charged=charged, ds=ds)
                timestamp = tcoord.values
            da = da.isel({tdim: idx}, drop=True)
        elif (
            read_timestamp and timestamp is None and tdim in da.coords and da.coords[tdim].ndim == 0
        ):
            tcoord = da.coords[tdim]
            _charge_time_coord(tcoord, tdim, budget=budget, charged=charged, ds=ds)
            timestamp = tcoord.values
    return da, timestamp


def _timestamps_equal(ts_a: object, ts_b: object) -> bool:
    a_arr = np.asarray(ts_a)
    b_arr = np.asarray(ts_b)
    a_is_dt = np.issubdtype(a_arr.dtype, np.datetime64)
    b_is_dt = np.issubdtype(b_arr.dtype, np.datetime64)
    if a_is_dt != b_is_dt:
        return False
    if a_is_dt and b_is_dt:
        if np.isnat(a_arr) or np.isnat(b_arr):
            return False
        return bool(a_arr == b_arr)
    a_is_num = np.issubdtype(a_arr.dtype, np.number)
    b_is_num = np.issubdtype(b_arr.dtype, np.number)
    if a_is_num and b_is_num:
        a_val = float(a_arr.item())
        b_val = float(b_arr.item())
        if not (np.isfinite(a_val) and np.isfinite(b_val)):
            return False
        return bool(np.isclose(a_val, b_val, rtol=0.0, atol=1e-9))
    try:
        return bool(a_arr.item() == b_arr.item())
    except TypeError:
        return False


def _assert_same_timestamp(timestamps: list[tuple[str, object | None]]) -> None:
    ref_label: str | None = None
    ref_ts: object | None = None
    for label, ts in timestamps:
        if ts is None:
            continue
        if ref_ts is None:
            ref_label = label
            ref_ts = ts
            continue
        if not _timestamps_equal(ref_ts, ts):
            raise ValueError(
                f"Timestamp mismatch between {ref_label} ({ref_ts}) and {label} ({ts}); "
                "all input datasets must select the same valid time."
            )


def _find_var_name(
    ds: xr.Dataset,
    explicit: str | None,
    aliases: tuple[str, ...],
    standard_names: tuple[str, ...],
    role: str,
    *,
    exclude_predicate: Callable[[str, xr.DataArray], bool] | None = None,
) -> str | None:
    if explicit is not None:
        if explicit not in ds.data_vars:
            raise ValueError(
                f"Requested {role} variable {explicit!r} not found; "
                f"available variables: {list(ds.data_vars)}"
            )
        return explicit
    for alias in aliases:
        if alias in ds.data_vars:
            if exclude_predicate is not None and exclude_predicate(alias, ds[alias]):
                continue
            return alias
    lower_vars = {str(k).lower(): str(k) for k in ds.data_vars}
    for alias in aliases:
        if alias.lower() in lower_vars:
            matched = lower_vars[alias.lower()]
            if exclude_predicate is not None and exclude_predicate(matched, ds[matched]):
                continue
            return matched
    for name, da in ds.data_vars.items():
        if exclude_predicate is not None and exclude_predicate(str(name), da):
            continue
        std = str(da.attrs.get("standard_name", "")).strip().lower()
        if std in standard_names:
            return str(name)
    return None


def _find_var_or_coord(
    ds: xr.Dataset,
    explicit: str | None,
    aliases: tuple[str, ...],
    role: str,
    *,
    required_dim: str | None = None,
) -> xr.DataArray | None:
    """Locate a variable or coordinate in ``ds`` (optionally constrained to ``required_dim``)."""
    all_vars = {**ds.coords, **ds.data_vars}
    if explicit is not None:
        if explicit not in all_vars:
            raise ValueError(
                f"Requested {role} variable {explicit!r} not found; "
                f"available variables/coords: {list(all_vars)}"
            )
        da = all_vars[explicit]
        if required_dim is not None and da.dims != (required_dim,):
            raise ValueError(
                f"Hybrid coefficient {role} variable {explicit!r} must have dims "
                f"({required_dim!r},), got {tuple(da.dims)}"
            )
        return da

    lower_map = {str(k).lower(): str(k) for k in all_vars}
    for alias in aliases:
        key = alias if alias in all_vars else lower_map.get(alias.lower())
        if key is None:
            continue
        da = all_vars[key]
        if required_dim is None or da.dims == (required_dim,):
            return da
    return None


def _parse_formula_terms(raw: object | None) -> dict[str, str]:
    if not raw:
        return {}
    terms: dict[str, str] = {}
    for match in re.finditer(r"([A-Za-z0-9_]+)\s*:\s*([A-Za-z0-9_.-]+)", str(raw)):
        terms[match.group(1).strip().lower()] = match.group(2).strip()
    return terms


def _as_float64_preserving_mask(arr: Any) -> np.ndarray:
    """Convert array-like to float64 ndarray, replacing MaskedArray masked entries with NaN."""
    if np.ma.isMaskedArray(arr):
        return np.asarray(
            np.ma.filled(np.ma.asarray(arr, dtype=np.float64), np.nan),
            dtype=np.float64,
        )
    return np.asarray(arr, dtype=np.float64)


def _normalize_lat_lon_coords(
    lat: np.ndarray,
    lon: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and normalize 1D ``(lat, lon)`` coordinates without touching 3D data arrays."""
    lat = _as_float64_preserving_mask(lat)
    lon = _as_float64_preserving_mask(lon)
    if lat.ndim != 1 or lon.ndim != 1:
        raise ValueError("Latitude and longitude coordinates must be 1D")
    if not (np.all(np.isfinite(lat)) and np.all(np.isfinite(lon))):
        raise ValueError("Latitude/longitude coordinates contain non-finite values")
    if lat.size < 2 or lon.size < 2:
        raise ValueError("Latitude and longitude coordinates must have at least 2 points")

    dlat = np.diff(lat)
    if np.all(dlat < 0.0):
        lat = lat[::-1]
    elif not np.all(dlat > 0.0):
        raise ValueError("Latitude coordinate must be strictly monotonic")

    if float(lat[0]) < -90.0 - 1e-6 or float(lat[-1]) > 90.0 + 1e-6:
        raise ValueError(f"Latitude values out of [-90, 90] range: [{lat[0]}, {lat[-1]}]")

    if lon.size >= 2 and np.isclose(
        abs(float(lon[-1]) - float(lon[0])), 360.0, rtol=0.0, atol=1e-6
    ):
        lon = lon[:-1]
    if lon.size < 2:
        raise ValueError(
            "Longitude coordinate must have at least 2 unique points after removing cyclic endpoint"
        )

    lon_wrapped = np.mod(lon, 360.0)
    lon_wrapped = np.where(np.isclose(lon_wrapped, 360.0, rtol=0.0, atol=1e-9), 0.0, lon_wrapped)
    if np.all(np.diff(lon_wrapped) > 1e-9):
        lon_sorted = lon_wrapped
    else:
        order = np.argsort(lon_wrapped, kind="mergesort")
        lon_sorted = lon_wrapped[order]
        if np.any(np.diff(lon_sorted) <= 1e-9):
            raise ValueError(
                "Longitude coordinate contains duplicate values after wrapping to [0, 360)"
            )

    if float(lon_sorted[0]) + 360.0 - float(lon_sorted[-1]) <= 1e-9:
        raise ValueError(
            "Longitude coordinate contains duplicate values after wrapping to [0, 360)"
        )

    return lat, lon_sorted


def _normalize_lat_lon_grid(
    arr: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orient trailing ``(..., lat, lon)`` to ascending lat and unique ``[0, 360)`` lon."""
    arr = _as_float64_preserving_mask(arr)
    lat = _as_float64_preserving_mask(lat)
    lon = _as_float64_preserving_mask(lon)
    if arr.ndim < 2:
        raise ValueError(
            f"Expected array with at least 2 dimensions (..., lat, lon), got {arr.ndim}D"
        )
    if lat.ndim != 1 or lon.ndim != 1:
        raise ValueError("Latitude and longitude coordinates must be 1D")
    if arr.shape[-2] != lat.size or arr.shape[-1] != lon.size:
        raise ValueError(
            f"Array trailing shape {arr.shape[-2:]} does not match "
            f"(nlat={lat.size}, nlon={lon.size})"
        )
    if not (np.all(np.isfinite(lat)) and np.all(np.isfinite(lon))):
        raise ValueError("Latitude/longitude coordinates contain non-finite values")
    if lat.size < 2 or lon.size < 2:
        raise ValueError("Latitude and longitude coordinates must have at least 2 points")

    dlat = np.diff(lat)
    if np.all(dlat < 0.0):
        lat = lat[::-1]
        arr = np.flip(arr, axis=-2)
    elif not np.all(dlat > 0.0):
        raise ValueError("Latitude coordinate must be strictly monotonic")

    if float(lat[0]) < -90.0 - 1e-6 or float(lat[-1]) > 90.0 + 1e-6:
        raise ValueError(f"Latitude values out of [-90, 90] range: [{lat[0]}, {lat[-1]}]")

    # Drop duplicate cyclic endpoint (e.g. both 0 and 360, or -180 and 180) before wrap/sort.
    if lon.size >= 2 and np.isclose(
        abs(float(lon[-1]) - float(lon[0])), 360.0, rtol=0.0, atol=1e-6
    ):
        lon = lon[:-1]
        arr = arr[..., :-1]
    if lon.size < 2:
        raise ValueError(
            "Longitude coordinate must have at least 2 unique points after removing cyclic endpoint"
        )

    lon_wrapped = np.mod(lon, 360.0)
    lon_wrapped = np.where(np.isclose(lon_wrapped, 360.0, rtol=0.0, atol=1e-9), 0.0, lon_wrapped)
    if np.all(np.diff(lon_wrapped) > 1e-9):
        lon_sorted = lon_wrapped
    else:
        order = np.argsort(lon_wrapped, kind="mergesort")
        lon_sorted = lon_wrapped[order]
        if np.any(np.diff(lon_sorted) <= 1e-9):
            raise ValueError(
                "Longitude coordinate contains duplicate values after wrapping to [0, 360)"
            )
        arr = np.take(arr, order, axis=-1)

    if float(lon_sorted[0]) + 360.0 - float(lon_sorted[-1]) <= 1e-9:
        raise ValueError(
            "Longitude coordinate contains duplicate values after wrapping to [0, 360)"
        )

    return arr, lat, lon_sorted


def _assert_same_grid(
    lat_ref: np.ndarray,
    lon_ref: np.ndarray,
    lat_other: np.ndarray,
    lon_other: np.ndarray,
    label: str,
) -> None:
    if (
        lat_ref.shape != lat_other.shape
        or lon_ref.shape != lon_other.shape
        or not np.allclose(lat_ref, lat_other, rtol=0.0, atol=1e-5)
        or not np.allclose(lon_ref, lon_other, rtol=0.0, atol=1e-5)
    ):
        raise ValueError(
            f"Horizontal grid of {label} does not match 3D atmospheric fields "
            f"(expected {(lat_ref.size, lon_ref.size)}, got {(lat_other.size, lon_other.size)})"
        )


def _validate_target_sigma(target_sigma: np.ndarray) -> np.ndarray:
    sigma_arr = _as_float64_preserving_mask(target_sigma)
    if sigma_arr.ndim != 1 or sigma_arr.size < 1:
        raise ValueError("target_sigma must be a non-empty 1D array")
    if not np.all(np.isfinite(sigma_arr)):
        raise ValueError("target_sigma contains non-finite values")
    if np.any((sigma_arr <= 0.0) | (sigma_arr > 1.0)):
        raise ValueError("target_sigma values must lie in (0, 1]")
    return sigma_arr


def _validate_anchor_inputs(
    anchor_field: np.ndarray | None,
    anchor_pressure_pa: np.ndarray | None,
    horiz_shape: tuple[int, int],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if (anchor_field is None) != (anchor_pressure_pa is None):
        raise ValueError(
            "Both anchor_field and anchor_pressure_pa must be provided together (or both omitted)"
        )
    if anchor_field is None or anchor_pressure_pa is None:
        return None, None
    af = _as_float64_preserving_mask(anchor_field)
    ap = _as_float64_preserving_mask(anchor_pressure_pa)
    if af.shape != horiz_shape or ap.shape != horiz_shape:
        raise ValueError(
            f"Anchor arrays must match horizontal shape {horiz_shape}, "
            f"got anchor_field={af.shape}, anchor_pressure_pa={ap.shape}"
        )
    return af, ap


@dataclass
class _VerticalBracketPlan:
    """Precomputed vertical interpolation brackets shared across u, v, and T."""

    n_in: int
    n_sigma: int
    n_lat: int
    n_lon: int
    flip_vertical: bool
    ps_arr: np.ndarray
    sigma_arr: np.ndarray
    has_any_geom_above: np.ndarray
    deepest_geom_idx: np.ndarray
    p_deepest_geom: np.ndarray
    idx_lo_safe: np.ndarray
    weight: np.ndarray
    in_bracket: np.ndarray
    floor_hit: np.ndarray
    floor_at_hi: np.ndarray
    ceil_hit: np.ndarray
    ceil_at_lo: np.ndarray


def _log_pressure_weight(
    log_pt: np.ndarray,
    log_p_lo: np.ndarray,
    log_p_hi: np.ndarray,
    p_t: np.ndarray,
    p_lo: np.ndarray,
    p_hi: np.ndarray,
) -> np.ndarray:
    """Compute ``(log_pt - log_p_lo) / (log_p_hi - log_p_lo)`` with safe 1-ULP linear fallback."""
    denom = log_p_hi - log_p_lo
    denom_pos = denom > 0.0
    if np.all(denom_pos):
        return (log_pt - log_p_lo) / denom
    return np.where(
        denom_pos,
        (log_pt - log_p_lo) / np.where(denom_pos, denom, 1.0),
        (p_t - p_lo) / (p_hi - p_lo),
    )


def _validate_hybrid_levels(
    ap_pa: np.ndarray,
    b_arr: np.ndarray,
    ps_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Validate strict monotonicity and positivity of realized float64 hybrid pressures."""
    ps_min = float(np.min(ps_arr))
    ps_max = float(np.max(ps_arr))
    p_at_min = ap_pa + b_arr * ps_min
    p_at_max = ap_pa + b_arr * ps_max
    if not (np.all(np.isfinite(p_at_min)) and np.all(np.isfinite(p_at_max))):
        raise ValueError("Hybrid level pressures p = ap + b * ps must be finite and positive")

    dp_at_min = np.diff(p_at_min)
    dp_at_max = np.diff(p_at_max)

    flip_vertical = False
    if np.all(dp_at_min < 0.0) and np.all(dp_at_max < 0.0):
        ap_pa = ap_pa[::-1]
        b_arr = b_arr[::-1]
        p_at_min = p_at_min[::-1]
        p_at_max = p_at_max[::-1]
        dp_at_min = -dp_at_min[::-1]
        dp_at_max = -dp_at_max[::-1]
        flip_vertical = True
    elif not (np.all(dp_at_min > 0.0) and np.all(dp_at_max > 0.0)):
        raise ValueError(
            "Hybrid level pressures p = ap + b * ps must be strictly monotonic in every column"
        )

    # For any adjacent level pair whose endpoint gap is close enough to float64
    # precision that an intermediate ps value could collapse realized pressures,
    # verify strict monotonicity directly on 2D realized pressures (O(nlat*nlon)).
    finfo = np.finfo(np.float64)
    p_scale = np.maximum(p_at_max[:-1], p_at_max[1:])
    safe_margin = 64.0 * finfo.eps * p_scale + 64.0 * finfo.tiny
    suspect_levels = np.flatnonzero(np.minimum(dp_at_min, dp_at_max) <= safe_margin)
    for k in suspect_levels:
        p_lo_2d = ap_pa[k] + b_arr[k] * ps_arr
        p_hi_2d = ap_pa[k + 1] + b_arr[k + 1] * ps_arr
        if not np.all(p_hi_2d > p_lo_2d):
            raise ValueError(
                "Hybrid level pressures p = ap + b * ps must be strictly monotonic in every column"
            )

    p_min = float(p_at_min[0])
    p_max = float(p_at_max[-1])
    if not (np.isfinite(p_min) and np.isfinite(p_max)) or p_min <= 0.0:
        raise ValueError("Hybrid level pressures p = ap + b * ps must be finite and positive")

    return ap_pa, b_arr, flip_vertical


def _hybrid_searchsorted_right(
    ap_pa: np.ndarray,
    b_arr: np.ndarray,
    ps_arr: np.ndarray,
    target_p: np.ndarray,
) -> np.ndarray:
    """Return ``cnt[j, i]`` = count of levels with ``ap[k] + b[k] * ps[j, i] <= target_p[j, i]``."""
    n_hyb = ap_pa.size
    lo = np.zeros(ps_arr.shape, dtype=np.int32)
    hi = np.full(ps_arr.shape, n_hyb, dtype=np.int32)
    n_iter = int(n_hyb).bit_length()
    for _ in range(n_iter):
        active = lo < hi
        mid = (lo + hi) >> 1
        mid_safe = np.where(active, mid, 0)
        p_mid = ap_pa[mid_safe] + b_arr[mid_safe] * ps_arr
        le = p_mid <= target_p
        lo = np.where(active & le, mid + 1, lo)
        hi = np.where(active & ~le, mid, hi)
    return lo


def _build_pressure_bracket_plan(
    plev_arr: np.ndarray,
    ps_arr: np.ndarray,
    sigma_arr: np.ndarray,
) -> _VerticalBracketPlan:
    """Precompute vertical brackets for 1D ascending pressure levels onto ``sigma * ps``."""
    n_plev = plev_arr.size
    n_lat, n_lon = ps_arr.shape
    n_sigma = sigma_arr.shape[0]
    log_plev = np.log(plev_arr)

    valid_ps = np.isfinite(ps_arr) & (ps_arr > 0.0)
    cnt_above = np.where(
        valid_ps,
        np.searchsorted(plev_arr, np.where(valid_ps, ps_arr, -1.0), side="right"),
        0,
    ).astype(np.int32)
    has_any_geom_above = cnt_above > 0
    deepest_geom_idx = np.maximum(cnt_above - 1, 0)
    p_deepest_geom = np.where(has_any_geom_above, plev_arr[deepest_geom_idx], np.nan)

    idx_lo_all = np.empty((n_sigma, n_lat, n_lon), dtype=np.int32)
    weight_all = np.empty((n_sigma, n_lat, n_lon), dtype=np.float64)
    in_bracket_all = np.empty((n_sigma, n_lat, n_lon), dtype=bool)
    floor_hit_all = np.zeros((n_sigma, n_lat, n_lon), dtype=bool)
    floor_at_hi_all = np.zeros((n_sigma, n_lat, n_lon), dtype=bool)
    ceil_hit_all = np.empty((n_sigma, n_lat, n_lon), dtype=bool)
    ceil_at_lo_all = np.empty((n_sigma, n_lat, n_lon), dtype=bool)

    for k in range(n_sigma):
        p_t = sigma_arr[k] * ps_arr
        valid_pt = np.isfinite(p_t) & (p_t > 0.0)
        log_pt = np.where(valid_pt, np.log(np.where(valid_pt, p_t, 1.0)), np.nan)

        idx_hi = np.searchsorted(plev_arr, np.where(valid_pt, p_t, -1.0), side="left").astype(
            np.int32
        )
        idx_hi_safe = np.clip(idx_hi, 1, n_plev - 1)
        idx_lo_safe = idx_hi_safe - 1

        in_p_range = valid_pt & (p_t >= plev_arr[0]) & (p_t <= p_deepest_geom)
        in_bracket_all[k] = in_p_range & has_any_geom_above & (idx_hi_safe <= deepest_geom_idx)

        idx_exact = np.clip(idx_hi, 0, n_plev - 1)
        ceil_hit_all[k] = (
            valid_pt
            & (idx_hi < n_plev)
            & has_any_geom_above
            & (idx_exact <= deepest_geom_idx)
            & np.isclose(p_t, plev_arr[idx_exact], rtol=0.0, atol=1e-9)
        )
        ceil_at_lo_all[k] = idx_hi == 0

        p_lo_k = plev_arr[idx_lo_safe]
        p_t_safe = np.where(valid_pt, p_t, p_lo_k)
        weight_all[k] = np.where(
            valid_pt,
            _log_pressure_weight(
                log_pt,
                log_plev[idx_lo_safe],
                log_plev[idx_hi_safe],
                p_t_safe,
                p_lo_k,
                plev_arr[idx_hi_safe],
            ),
            np.nan,
        )
        idx_lo_all[k] = idx_lo_safe

    return _VerticalBracketPlan(
        n_in=n_plev,
        n_sigma=n_sigma,
        n_lat=n_lat,
        n_lon=n_lon,
        flip_vertical=False,
        ps_arr=ps_arr,
        sigma_arr=sigma_arr,
        has_any_geom_above=has_any_geom_above,
        deepest_geom_idx=deepest_geom_idx,
        p_deepest_geom=p_deepest_geom,
        idx_lo_safe=idx_lo_all,
        weight=weight_all,
        in_bracket=in_bracket_all,
        floor_hit=floor_hit_all,
        floor_at_hi=floor_at_hi_all,
        ceil_hit=ceil_hit_all,
        ceil_at_lo=ceil_at_lo_all,
    )


def _build_hybrid_bracket_plan(
    ap_pa: np.ndarray,
    b_arr: np.ndarray,
    ps_arr: np.ndarray,
    sigma_arr: np.ndarray,
) -> _VerticalBracketPlan:
    """Precompute vertical brackets for hybrid-sigma-pressure levels onto ``sigma * ps``."""
    ap_pa = _as_float64_preserving_mask(ap_pa)
    b_arr = _as_float64_preserving_mask(b_arr)
    ps_arr = _as_float64_preserving_mask(ps_arr)
    sigma_arr = _validate_target_sigma(sigma_arr)

    if not np.all(np.isfinite(ps_arr)) or float(np.min(ps_arr)) <= 0.0:
        raise ValueError("True surface pressure ps_pa must be finite and strictly positive")
    n_hyb = ap_pa.size
    if n_hyb < 2:
        raise ValueError("Hybrid-sigma-pressure input must have at least 2 vertical levels")
    if ap_pa.shape != (n_hyb,) or b_arr.shape != (n_hyb,):
        raise ValueError(
            f"Hybrid coefficients must be 1D with length {n_hyb}, "
            f"got ap={ap_pa.shape}, b={b_arr.shape}"
        )
    if not (np.all(np.isfinite(ap_pa)) and np.all(np.isfinite(b_arr))):
        raise ValueError("Hybrid coefficients ap/a and b must be finite")
    if np.any(ap_pa < 0.0) or np.any(b_arr < 0.0):
        raise ValueError("Hybrid coefficients ap/a and b must be non-negative")

    ap_pa, b_arr, flip_vertical = _validate_hybrid_levels(ap_pa, b_arr, ps_arr)
    n_lat, n_lon = ps_arr.shape
    n_sigma = sigma_arr.shape[0]

    cnt_above = _hybrid_searchsorted_right(ap_pa, b_arr, ps_arr, ps_arr)
    has_any_geom_above = cnt_above > 0
    deepest_geom_idx = np.maximum(cnt_above - 1, 0)
    p_deepest_geom = np.where(
        has_any_geom_above,
        ap_pa[deepest_geom_idx] + b_arr[deepest_geom_idx] * ps_arr,
        np.nan,
    )
    p_top = ap_pa[0] + b_arr[0] * ps_arr

    idx_lo_all = np.empty((n_sigma, n_lat, n_lon), dtype=np.int32)
    weight_all = np.empty((n_sigma, n_lat, n_lon), dtype=np.float64)
    in_bracket_all = np.empty((n_sigma, n_lat, n_lon), dtype=bool)
    floor_hit_all = np.empty((n_sigma, n_lat, n_lon), dtype=bool)
    floor_at_hi_all = np.empty((n_sigma, n_lat, n_lon), dtype=bool)
    ceil_hit_all = np.empty((n_sigma, n_lat, n_lon), dtype=bool)
    ceil_at_lo_all = np.empty((n_sigma, n_lat, n_lon), dtype=bool)

    for k in range(n_sigma):
        p_t = sigma_arr[k] * ps_arr
        valid_pt = np.isfinite(p_t) & (p_t > 0.0)
        log_pt = np.where(valid_pt, np.log(np.where(valid_pt, p_t, 1.0)), np.nan)

        cnt = _hybrid_searchsorted_right(ap_pa, b_arr, ps_arr, p_t)
        idx_lo_safe = np.clip(cnt - 1, 0, n_hyb - 2)
        idx_hi_safe = idx_lo_safe + 1

        in_p_range = valid_pt & (p_t >= p_top) & (p_t <= p_deepest_geom)
        in_bracket_all[k] = in_p_range & has_any_geom_above & (idx_hi_safe <= deepest_geom_idx)

        p_lo = ap_pa[idx_lo_safe] + b_arr[idx_lo_safe] * ps_arr
        p_hi = ap_pa[idx_hi_safe] + b_arr[idx_hi_safe] * ps_arr
        log_p_lo = np.log(p_lo)
        log_p_hi = np.log(p_hi)
        weight_all[k] = _log_pressure_weight(log_pt, log_p_lo, log_p_hi, p_t, p_lo, p_hi)
        idx_lo_all[k] = idx_lo_safe

        at_bottom = cnt == n_hyb
        idx_floor = np.where(at_bottom, idx_hi_safe, idx_lo_safe)
        p_floor = np.where(at_bottom, p_hi, p_lo)
        floor_hit_all[k] = (
            valid_pt
            & (cnt >= 1)
            & has_any_geom_above
            & (idx_floor <= deepest_geom_idx)
            & np.isclose(p_t, p_floor, rtol=0.0, atol=1e-9)
        )
        floor_at_hi_all[k] = at_bottom

        at_top = cnt == 0
        idx_ceil = np.where(at_top, idx_lo_safe, idx_hi_safe)
        p_ceil = np.where(at_top, p_lo, p_hi)
        ceil_hit_all[k] = (
            valid_pt
            & (cnt < n_hyb)
            & has_any_geom_above
            & (idx_ceil <= deepest_geom_idx)
            & np.isclose(p_t, p_ceil, rtol=0.0, atol=1e-9)
        )
        ceil_at_lo_all[k] = at_top

    return _VerticalBracketPlan(
        n_in=n_hyb,
        n_sigma=n_sigma,
        n_lat=n_lat,
        n_lon=n_lon,
        flip_vertical=flip_vertical,
        ps_arr=ps_arr,
        sigma_arr=sigma_arr,
        has_any_geom_above=has_any_geom_above,
        deepest_geom_idx=deepest_geom_idx,
        p_deepest_geom=p_deepest_geom,
        idx_lo_safe=idx_lo_all,
        weight=weight_all,
        in_bracket=in_bracket_all,
        floor_hit=floor_hit_all,
        floor_at_hi=floor_at_hi_all,
        ceil_hit=ceil_hit_all,
        ceil_at_lo=ceil_at_lo_all,
    )


def _apply_vertical_bracket_plan(
    plan: _VerticalBracketPlan,
    field_arr: np.ndarray,
    *,
    anchor_field: np.ndarray | None = None,
    anchor_pressure_pa: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a precomputed vertical bracket plan to a single 3D field with isolated NaN masks."""
    if plan.flip_vertical:
        field_arr = field_arr[::-1, :, :]

    af, ap_anchor = _validate_anchor_inputs(
        anchor_field, anchor_pressure_pa, (plan.n_lat, plan.n_lon)
    )
    jj = np.arange(plan.n_lat, dtype=np.intp)[:, None]
    ii = np.arange(plan.n_lon, dtype=np.intp)[None, :]

    out = np.full((plan.n_sigma, plan.n_lat, plan.n_lon), np.nan, dtype=np.float64)
    anchored = np.zeros((plan.n_sigma, plan.n_lat, plan.n_lon), dtype=bool)

    use_anchor = af is not None and ap_anchor is not None
    if use_anchor:
        assert af is not None and ap_anchor is not None  # noqa: S101
        val_deepest_geom = np.where(
            plan.has_any_geom_above,
            field_arr[plan.deepest_geom_idx, jj, ii],
            np.nan,
        )
        deepest_geom_valid = plan.has_any_geom_above & np.isfinite(val_deepest_geom)
        valid_anchor = (
            deepest_geom_valid
            & np.isfinite(af)
            & np.isfinite(ap_anchor)
            & (ap_anchor > plan.p_deepest_geom)
            & (ap_anchor <= plan.ps_arr)
        )
        log_p_deepest = np.where(
            valid_anchor,
            np.log(np.where(valid_anchor, plan.p_deepest_geom, 1.0)),
            np.nan,
        )
        log_p_anchor = np.where(
            valid_anchor,
            np.log(np.where(valid_anchor, ap_anchor, 1.0)),
            np.nan,
        )

    for k in range(plan.n_sigma):
        idx_lo_k = plan.idx_lo_safe[k]
        idx_hi_k = idx_lo_k + 1
        val_lo = field_arr[idx_lo_k, jj, ii]
        val_hi = field_arr[idx_hi_k, jj, ii]
        both_valid = plan.in_bracket[k] & np.isfinite(val_lo) & np.isfinite(val_hi)

        level_out = np.full((plan.n_lat, plan.n_lon), np.nan, dtype=np.float64)
        if np.any(both_valid):
            w_v = plan.weight[k][both_valid]
            level_out[both_valid] = (1.0 - w_v) * val_lo[both_valid] + w_v * val_hi[both_valid]

        floor_hit_k = plan.floor_hit[k]
        if np.any(floor_hit_k):
            idx_floor = np.where(plan.floor_at_hi[k], idx_hi_k, idx_lo_k)
            floor_val = field_arr[idx_floor, jj, ii]
            level_out = np.where(floor_hit_k & np.isfinite(floor_val), floor_val, level_out)

        ceil_hit_k = plan.ceil_hit[k]
        if np.any(ceil_hit_k):
            idx_ceil = np.where(plan.ceil_at_lo[k], idx_lo_k, idx_hi_k)
            ceil_val = field_arr[idx_ceil, jj, ii]
            level_out = np.where(ceil_hit_k & np.isfinite(ceil_val), ceil_val, level_out)

        if use_anchor:
            assert af is not None and ap_anchor is not None  # noqa: S101
            p_t = plan.sigma_arr[k] * plan.ps_arr
            valid_pt = np.isfinite(p_t) & (p_t > 0.0)
            need_anchor = (
                valid_pt
                & ~np.isfinite(level_out)
                & valid_anchor
                & (p_t > plan.p_deepest_geom)
                & (p_t <= ap_anchor)
            )
            if np.any(need_anchor):
                p_t_a = p_t[need_anchor]
                w_anchor = _log_pressure_weight(
                    np.log(p_t_a),
                    log_p_deepest[need_anchor],
                    log_p_anchor[need_anchor],
                    p_t_a,
                    plan.p_deepest_geom[need_anchor],
                    ap_anchor[need_anchor],
                )
                level_out[need_anchor] = (1.0 - w_anchor) * val_deepest_geom[
                    need_anchor
                ] + w_anchor * af[need_anchor]
                anchored[k] = need_anchor

        out[k] = level_out

    return out, anchored


def interpolate_pressure_to_sigma(
    field_p: np.ndarray,
    plev_pa: np.ndarray,
    ps_pa: np.ndarray,
    target_sigma: np.ndarray,
    *,
    anchor_field: np.ndarray | None = None,
    anchor_pressure_pa: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate a 3D pressure-level field in ``ln(p)`` onto ``sigma * ps``.

    Parameters
    ----------
    field_p : np.ndarray
        Shape ``(nplev, nlat, nlon)``.
    plev_pa : np.ndarray
        Strictly monotonic positive pressure levels in Pa, shape ``(nplev,)``.
        Descending (bottom-to-top) pressure coordinates are automatically
        oriented to ascending (top-to-bottom) order.
    ps_pa : np.ndarray
        True surface pressure in Pa, shape ``(nlat, nlon)``.
    target_sigma : np.ndarray
        Target model sigma levels in ``(0, 1]``, shape ``(nlev,)``.
    anchor_field : np.ndarray, optional
        Near-surface anchor field (2 m T or 10 m u/v), shape ``(nlat, nlon)``.
    anchor_pressure_pa : np.ndarray, optional
        Anchor pressure in Pa, shape ``(nlat, nlon)``.

    Returns
    -------
    out : np.ndarray
        Interpolated field of shape ``(nlev, nlat, nlon)`` with ``NaN`` at any
        unbracketed point (no top extrapolation and no underground bridging).
    anchored : np.ndarray
        Boolean array of shape ``(nlev, nlat, nlon)`` marking points that used
        the near-surface anchor bracket.
    """
    field_arr = _as_float64_preserving_mask(field_p)
    plev_arr = _as_float64_preserving_mask(plev_pa)
    ps_arr = _as_float64_preserving_mask(ps_pa)
    sigma_arr = _validate_target_sigma(target_sigma)

    if field_arr.ndim != 3:
        raise ValueError(f"Expected 3D field_p (nplev, nlat, nlon), got shape {field_arr.shape}")
    if plev_arr.ndim != 1 or plev_arr.size < 2 or not np.all(np.isfinite(plev_arr)):
        raise ValueError("plev_pa must be a finite 1D array with at least 2 pressure levels")
    if plev_arr.size != field_arr.shape[0]:
        raise ValueError(
            f"plev_pa length ({plev_arr.size}) does not match field_p.shape[0] "
            f"({field_arr.shape[0]})"
        )
    if np.any(plev_arr <= 0.0):
        raise ValueError("plev_pa must be strictly positive")
    if ps_arr.shape != field_arr.shape[1:]:
        raise ValueError(
            f"ps_pa shape {ps_arr.shape} does not match horizontal shape {field_arr.shape[1:]}"
        )

    dp = np.diff(plev_arr)
    if np.all(dp < 0.0):
        plev_arr = plev_arr[::-1]
        field_arr = field_arr[::-1, :, :]
    elif not np.all(dp > 0.0):
        raise ValueError("plev_pa must be strictly monotonic")

    af, ap = _validate_anchor_inputs(anchor_field, anchor_pressure_pa, field_arr.shape[1:])

    n_plev, n_lat, n_lon = field_arr.shape
    n_sigma = sigma_arr.shape[0]
    log_plev = np.log(plev_arr)

    # Track the deepest geometrically above-ground source level at each column
    # without materializing 3D mask arrays.
    valid_ps = np.isfinite(ps_arr) & (ps_arr > 0.0)
    cnt_above = np.where(
        valid_ps,
        np.searchsorted(plev_arr, np.where(valid_ps, ps_arr, -1.0), side="right"),
        0,
    ).astype(np.int32)
    has_any_geom_above = cnt_above > 0
    deepest_geom_idx = np.maximum(cnt_above - 1, 0)
    jj = np.arange(n_lat, dtype=np.intp)[:, None]
    ii = np.arange(n_lon, dtype=np.intp)[None, :]
    p_deepest_geom = np.where(has_any_geom_above, plev_arr[deepest_geom_idx], np.nan)
    val_deepest_geom = np.where(has_any_geom_above, field_arr[deepest_geom_idx, jj, ii], np.nan)
    deepest_geom_valid = has_any_geom_above & np.isfinite(val_deepest_geom)

    out = np.full((n_sigma, n_lat, n_lon), np.nan, dtype=np.float64)
    anchored = np.zeros((n_sigma, n_lat, n_lon), dtype=bool)

    use_anchor = af is not None and ap is not None
    if use_anchor:
        assert af is not None and ap is not None  # noqa: S101
        valid_anchor = (
            deepest_geom_valid
            & np.isfinite(af)
            & np.isfinite(ap)
            & (ap > p_deepest_geom)
            & (ap <= ps_arr)
        )
        log_p_deepest = np.where(
            valid_anchor,
            np.log(np.where(valid_anchor, p_deepest_geom, 1.0)),
            np.nan,
        )
        log_p_anchor = np.where(
            valid_anchor,
            np.log(np.where(valid_anchor, ap, 1.0)),
            np.nan,
        )

    for k in range(n_sigma):
        p_t = sigma_arr[k] * ps_arr
        valid_pt = np.isfinite(p_t) & (p_t > 0.0)
        log_pt = np.where(valid_pt, np.log(np.where(valid_pt, p_t, 1.0)), np.nan)

        # Find upper/lower bracket indices in ascending plev_arr:
        # plev_arr[idx_hi - 1] <= p_t <= plev_arr[idx_hi]
        idx_hi = np.searchsorted(plev_arr, np.where(valid_pt, p_t, -1.0), side="left").astype(
            np.int32
        )
        in_p_range = valid_pt & (p_t >= plev_arr[0]) & (p_t <= p_deepest_geom)

        idx_hi_safe = np.clip(idx_hi, 1, n_plev - 1)
        idx_lo_safe = idx_hi_safe - 1

        val_lo = field_arr[idx_lo_safe, jj, ii]
        val_hi = field_arr[idx_hi_safe, jj, ii]
        both_valid = (
            in_p_range
            & has_any_geom_above
            & (idx_hi_safe <= deepest_geom_idx)
            & np.isfinite(val_lo)
            & np.isfinite(val_hi)
        )

        level_out = np.full((n_lat, n_lon), np.nan, dtype=np.float64)
        if np.any(both_valid):
            idx_lo_v = idx_lo_safe[both_valid]
            idx_hi_v = idx_hi_safe[both_valid]
            w_v = _log_pressure_weight(
                log_pt[both_valid],
                log_plev[idx_lo_v],
                log_plev[idx_hi_v],
                p_t[both_valid],
                plev_arr[idx_lo_v],
                plev_arr[idx_hi_v],
            )
            level_out[both_valid] = (1.0 - w_v) * val_lo[both_valid] + w_v * val_hi[both_valid]

        # Exact match on any valid above-ground level (including top or deepest level).
        idx_exact = np.clip(idx_hi, 0, n_plev - 1)
        exact_hit = (
            valid_pt
            & (idx_hi < n_plev)
            & has_any_geom_above
            & (idx_exact <= deepest_geom_idx)
            & np.isclose(p_t, plev_arr[idx_exact], rtol=0.0, atol=1e-9)
        )
        if np.any(exact_hit):
            exact_val = field_arr[idx_exact, jj, ii]
            level_out = np.where(exact_hit & np.isfinite(exact_val), exact_val, level_out)

        if use_anchor:
            assert af is not None and ap is not None  # noqa: S101
            need_anchor = (
                valid_pt
                & ~np.isfinite(level_out)
                & valid_anchor
                & (p_t > p_deepest_geom)
                & (p_t <= ap)
            )
            if np.any(need_anchor):
                w_anchor = _log_pressure_weight(
                    log_pt[need_anchor],
                    log_p_deepest[need_anchor],
                    log_p_anchor[need_anchor],
                    p_t[need_anchor],
                    p_deepest_geom[need_anchor],
                    ap[need_anchor],
                )
                level_out[need_anchor] = (1.0 - w_anchor) * val_deepest_geom[
                    need_anchor
                ] + w_anchor * af[need_anchor]
                anchored[k] = need_anchor

        out[k] = level_out

    return out, anchored


def interpolate_hybrid_to_sigma(
    field_hybrid: np.ndarray,
    ps_pa: np.ndarray,
    target_sigma: np.ndarray,
    *,
    b: np.ndarray,
    ap: np.ndarray | None = None,
    a: np.ndarray | None = None,
    p0: float | None = None,
    anchor_field: np.ndarray | None = None,
    anchor_pressure_pa: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate a 3D hybrid-sigma-pressure field in ``ln(p)`` onto ``sigma * ps``.

    Computes level pressures on demand from true surface pressure ``ps_pa`` using
    either ``p(k, j, i) = ap(k) + b(k) * ps(j, i)`` (when ``ap`` in Pa is
    supplied) or ``p(k, j, i) = a(k) * p0 + b(k) * ps(j, i)`` (when
    dimensionless ``a`` and reference pressure ``p0`` in Pa are supplied), then
    interpolates each column in ``ln(p)`` onto ``target_sigma * ps_pa`` with
    the same physical guardrails as :func:`interpolate_pressure_to_sigma`.

    Parameters
    ----------
    field_hybrid : np.ndarray
        Shape ``(nlev_in, nlat, nlon)``.
    ps_pa : np.ndarray
        True surface pressure in Pa, shape ``(nlat, nlon)``.
    target_sigma : np.ndarray
        Target model sigma levels in ``(0, 1]``, shape ``(nlev,)``.
    b : np.ndarray
        Dimensionless hybrid ``b`` coefficient, shape ``(nlev_in,)``.
    ap : np.ndarray, optional
        Hybrid pressure-term coefficient in Pa, shape ``(nlev_in,)``.
    a : np.ndarray, optional
        Dimensionless hybrid ``a`` coefficient, shape ``(nlev_in,)`` (requires
        ``p0``).
    p0 : float, optional
        Reference pressure in Pa for ``p = a * p0 + b * ps``.
    anchor_field : np.ndarray, optional
        Near-surface anchor field (2 m T or 10 m u/v), shape ``(nlat, nlon)``.
    anchor_pressure_pa : np.ndarray, optional
        Anchor pressure in Pa, shape ``(nlat, nlon)``.

    Returns
    -------
    out : np.ndarray
        Interpolated field of shape ``(nlev, nlat, nlon)`` with ``NaN`` at any
        unbracketed point (no top extrapolation and no underground bridging).
    anchored : np.ndarray
        Boolean array of shape ``(nlev, nlat, nlon)`` marking points that used
        the near-surface anchor bracket.
    """
    field_arr = _as_float64_preserving_mask(field_hybrid)
    ps_arr = _as_float64_preserving_mask(ps_pa)
    b_arr = _as_float64_preserving_mask(b)
    sigma_arr = _validate_target_sigma(target_sigma)

    if field_arr.ndim != 3:
        raise ValueError(
            f"Expected 3D field_hybrid (nlev_in, nlat, nlon), got shape {field_arr.shape}"
        )
    if ps_arr.shape != field_arr.shape[1:]:
        raise ValueError(
            f"ps_pa shape {ps_arr.shape} does not match horizontal shape {field_arr.shape[1:]}"
        )
    if not np.all(np.isfinite(ps_arr)) or float(np.min(ps_arr)) <= 0.0:
        raise ValueError("True surface pressure ps_pa must be finite and strictly positive")

    if ap is not None and a is not None:
        raise ValueError("Provide either 'ap' (in Pa) or 'a' with 'p0', not both")
    if ap is not None:
        ap_pa = _as_float64_preserving_mask(ap)
    elif a is not None:
        if p0 is None:
            raise ValueError(
                "When 'a' is provided without 'ap', reference pressure 'p0' (Pa) is required; "
                "pass 'ap' directly if your hybrid coefficient is already in Pa."
            )
        p0_val = float(p0)
        if not np.isfinite(p0_val) or p0_val <= 0.0:
            raise ValueError(f"Reference pressure p0 must be finite and positive, got {p0!r}")
        ap_pa = _as_float64_preserving_mask(a) * p0_val
    else:
        raise ValueError("Hybrid-sigma-pressure interpolation requires 'ap' (Pa) or 'a' and 'p0'")

    n_hyb, n_lat, n_lon = field_arr.shape
    if n_hyb < 2:
        raise ValueError("Hybrid-sigma-pressure input must have at least 2 vertical levels")
    if ap_pa.shape != (n_hyb,) or b_arr.shape != (n_hyb,):
        raise ValueError(
            f"Hybrid coefficients must be 1D with length {n_hyb}, "
            f"got ap={ap_pa.shape}, b={b_arr.shape}"
        )
    if not (np.all(np.isfinite(ap_pa)) and np.all(np.isfinite(b_arr))):
        raise ValueError("Hybrid coefficients ap/a and b must be finite")
    if np.any(ap_pa < 0.0) or np.any(b_arr < 0.0):
        raise ValueError("Hybrid coefficients ap/a and b must be non-negative")

    ap_pa, b_arr, flip_vertical = _validate_hybrid_levels(ap_pa, b_arr, ps_arr)
    if flip_vertical:
        field_arr = field_arr[::-1, :, :]

    af, ap_anchor = _validate_anchor_inputs(anchor_field, anchor_pressure_pa, (n_lat, n_lon))

    n_sigma = sigma_arr.shape[0]
    cnt_above = _hybrid_searchsorted_right(ap_pa, b_arr, ps_arr, ps_arr)
    has_any_geom_above = cnt_above > 0
    deepest_geom_idx = np.maximum(cnt_above - 1, 0)
    jj = np.arange(n_lat, dtype=np.intp)[:, None]
    ii = np.arange(n_lon, dtype=np.intp)[None, :]
    p_deepest_geom = np.where(
        has_any_geom_above,
        ap_pa[deepest_geom_idx] + b_arr[deepest_geom_idx] * ps_arr,
        np.nan,
    )

    out = np.full((n_sigma, n_lat, n_lon), np.nan, dtype=np.float64)
    anchored = np.zeros((n_sigma, n_lat, n_lon), dtype=bool)

    use_anchor = af is not None and ap_anchor is not None
    if use_anchor:
        assert af is not None and ap_anchor is not None  # noqa: S101
        val_deepest_geom = np.where(has_any_geom_above, field_arr[deepest_geom_idx, jj, ii], np.nan)
        deepest_geom_valid = has_any_geom_above & np.isfinite(val_deepest_geom)
        valid_anchor = (
            deepest_geom_valid
            & np.isfinite(af)
            & np.isfinite(ap_anchor)
            & (ap_anchor > p_deepest_geom)
            & (ap_anchor <= ps_arr)
        )
        log_p_deepest = np.where(
            valid_anchor,
            np.log(np.where(valid_anchor, p_deepest_geom, 1.0)),
            np.nan,
        )
        log_p_anchor = np.where(
            valid_anchor,
            np.log(np.where(valid_anchor, ap_anchor, 1.0)),
            np.nan,
        )

    p_top = ap_pa[0] + b_arr[0] * ps_arr

    for k in range(n_sigma):
        p_t = sigma_arr[k] * ps_arr
        valid_pt = np.isfinite(p_t) & (p_t > 0.0)
        log_pt = np.where(valid_pt, np.log(np.where(valid_pt, p_t, 1.0)), np.nan)

        cnt = _hybrid_searchsorted_right(ap_pa, b_arr, ps_arr, p_t)
        idx_lo_safe = np.clip(cnt - 1, 0, n_hyb - 2)
        idx_hi_safe = idx_lo_safe + 1

        in_p_range = valid_pt & (p_t >= p_top) & (p_t <= p_deepest_geom)
        val_lo = field_arr[idx_lo_safe, jj, ii]
        val_hi = field_arr[idx_hi_safe, jj, ii]
        both_valid = (
            in_p_range
            & has_any_geom_above
            & (idx_hi_safe <= deepest_geom_idx)
            & np.isfinite(val_lo)
            & np.isfinite(val_hi)
        )

        p_lo = ap_pa[idx_lo_safe] + b_arr[idx_lo_safe] * ps_arr
        p_hi = ap_pa[idx_hi_safe] + b_arr[idx_hi_safe] * ps_arr
        level_out = np.full((n_lat, n_lon), np.nan, dtype=np.float64)
        if np.any(both_valid):
            p_lo_v = p_lo[both_valid]
            p_hi_v = p_hi[both_valid]
            w_v = _log_pressure_weight(
                log_pt[both_valid],
                np.log(p_lo_v),
                np.log(p_hi_v),
                p_t[both_valid],
                p_lo_v,
                p_hi_v,
            )
            level_out[both_valid] = (1.0 - w_v) * val_lo[both_valid] + w_v * val_hi[both_valid]

        # Exact hits on either the floor (cnt - 1) or ceiling (cnt) level.
        at_bottom = cnt == n_hyb
        idx_floor = np.where(at_bottom, idx_hi_safe, idx_lo_safe)
        p_floor = np.where(at_bottom, p_hi, p_lo)
        floor_hit = (
            valid_pt
            & (cnt >= 1)
            & has_any_geom_above
            & (idx_floor <= deepest_geom_idx)
            & np.isclose(p_t, p_floor, rtol=0.0, atol=1e-9)
        )
        if np.any(floor_hit):
            floor_val = field_arr[idx_floor, jj, ii]
            level_out = np.where(floor_hit & np.isfinite(floor_val), floor_val, level_out)

        at_top = cnt == 0
        idx_ceil = np.where(at_top, idx_lo_safe, idx_hi_safe)
        p_ceil = np.where(at_top, p_lo, p_hi)
        ceil_hit = (
            valid_pt
            & (cnt < n_hyb)
            & has_any_geom_above
            & (idx_ceil <= deepest_geom_idx)
            & np.isclose(p_t, p_ceil, rtol=0.0, atol=1e-9)
        )
        if np.any(ceil_hit):
            ceil_val = field_arr[idx_ceil, jj, ii]
            level_out = np.where(ceil_hit & np.isfinite(ceil_val), ceil_val, level_out)

        if use_anchor:
            assert af is not None and ap_anchor is not None  # noqa: S101
            need_anchor = (
                valid_pt
                & ~np.isfinite(level_out)
                & valid_anchor
                & (p_t > p_deepest_geom)
                & (p_t <= ap_anchor)
            )
            if np.any(need_anchor):
                w_anchor = _log_pressure_weight(
                    log_pt[need_anchor],
                    log_p_deepest[need_anchor],
                    log_p_anchor[need_anchor],
                    p_t[need_anchor],
                    p_deepest_geom[need_anchor],
                    ap_anchor[need_anchor],
                )
                level_out[need_anchor] = (1.0 - w_anchor) * val_deepest_geom[
                    need_anchor
                ] + w_anchor * af[need_anchor]
                anchored[k] = need_anchor

        out[k] = level_out

    return out, anchored


def _regrid_horizontal_to_gaussian_impl(
    field: np.ndarray,
    src_lat: np.ndarray,
    src_lon: np.ndarray,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    *,
    normalized: bool = False,
) -> np.ndarray:
    if normalized:
        field_norm = _as_float64_preserving_mask(field)
        lat_norm = _as_float64_preserving_mask(src_lat)
        lon_norm = _as_float64_preserving_mask(src_lon)
    else:
        field_norm, lat_norm, lon_norm = _normalize_lat_lon_grid(field, src_lat, src_lon)
    dst_lat_arr = _as_float64_preserving_mask(dst_lat)
    dst_lon_arr = _as_float64_preserving_mask(dst_lon)

    if dst_lat_arr.ndim != 1 or dst_lat_arr.size < 1 or not np.all(np.isfinite(dst_lat_arr)):
        raise ValueError("Target latitude coordinate must be a finite 1D array")
    if dst_lon_arr.ndim != 1 or dst_lon_arr.size < 1 or not np.all(np.isfinite(dst_lon_arr)):
        raise ValueError("Target longitude coordinate must be a finite 1D array")

    if float(np.min(dst_lat_arr)) < float(lat_norm[0]) - 1e-9 or float(np.max(dst_lat_arr)) > (
        float(lat_norm[-1]) + 1e-9
    ):
        raise ValueError(
            f"Target Gaussian latitudes [{dst_lat_arr.min():.4f}, {dst_lat_arr.max():.4f}] exceed "
            f"input latitude coverage [{lat_norm[0]:.4f}, {lat_norm[-1]:.4f}]; "
            "global latitude coverage is required without poleward extrapolation."
        )

    wrap_gap = (float(lon_norm[0]) + 360.0) - float(lon_norm[-1])
    if wrap_gap <= 0.0:
        raise ValueError(
            "Source longitude coordinate must span less than 360 degrees without duplicates"
        )
    lon_gaps = np.concatenate([np.diff(lon_norm), [wrap_gap]])
    expected_dlon = 360.0 / float(lon_norm.size)
    if not np.allclose(lon_gaps, expected_dlon, rtol=1e-3, atol=1e-4):
        raise ValueError(
            "Source longitude grid must have global regular periodic coverage on [0, 360) "
            f"(expected uniform spacing {expected_dlon:.4f} deg, got gap range "
            f"[{float(np.min(lon_gaps)):.4f}, {float(np.max(lon_gaps)):.4f}] deg); "
            "regional longitude extrapolation is disallowed."
        )

    dst_lat_clipped = np.clip(dst_lat_arr, lat_norm[0], lat_norm[-1])
    j1 = np.searchsorted(lat_norm, dst_lat_clipped, side="right")
    j1 = np.clip(j1, 1, lat_norm.size - 1)
    j0 = j1 - 1
    wy = (dst_lat_clipped - lat_norm[j0]) / (lat_norm[j1] - lat_norm[j0])

    # Extend longitude periodically by one wrap point at lon_norm[0] + 360.
    lon_ext = np.concatenate([lon_norm, [lon_norm[0] + 360.0]])
    dst_lon_mod = np.mod(dst_lon_arr, 360.0)
    dst_lon_shifted = np.where(dst_lon_mod < lon_norm[0], dst_lon_mod + 360.0, dst_lon_mod)
    i1_ext = np.searchsorted(lon_ext, dst_lon_shifted, side="right")
    i1_ext = np.clip(i1_ext, 1, lon_ext.size - 1)
    i0 = i1_ext - 1
    wx = (dst_lon_shifted - lon_ext[i0]) / (lon_ext[i1_ext] - lon_ext[i0])
    i1 = np.mod(i1_ext, lon_norm.size)

    f_y0 = np.take(field_norm, j0, axis=-2)
    f_y1 = np.take(field_norm, j1, axis=-2)

    c00 = np.take(f_y0, i0, axis=-1)
    c01 = np.take(f_y0, i1, axis=-1)
    c10 = np.take(f_y1, i0, axis=-1)
    c11 = np.take(f_y1, i1, axis=-1)

    wy_b = wy.reshape((1,) * (field_norm.ndim - 2) + (dst_lat_arr.size, 1))
    wx_b = wx.reshape((1,) * (field_norm.ndim - 2) + (1, dst_lon_arr.size))

    out = (1.0 - wy_b) * ((1.0 - wx_b) * c00 + wx_b * c01) + wy_b * (
        (1.0 - wx_b) * c10 + wx_b * c11
    )
    return np.ascontiguousarray(out, dtype=np.float64)


def regrid_horizontal_to_gaussian(
    field: np.ndarray,
    src_lat: np.ndarray,
    src_lon: np.ndarray,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
) -> np.ndarray:
    """Bilinearly regrid ``(..., nlat, nlon)`` onto ``(dst_lat, dst_lon)`` in pure NumPy.

    Accepts strictly ascending or descending source latitudes and ``[0, 360)``,
    ``[-180, 180)``, or cyclic-endpoint longitudes. Requires verified global
    latitude coverage (no poleward extrapolation) and global regular periodic
    longitude coverage on ``[0, 360)`` (no regional longitude extrapolation).
    Any ``NaN`` corner in the 2x2 source stencil propagates as ``NaN`` so masks
    are strictly retained.
    """
    return _regrid_horizontal_to_gaussian_impl(
        field, src_lat, src_lon, dst_lat, dst_lon, normalized=False
    )


def _preflight_time_slice(
    da: xr.DataArray,
    time_index: int | None,
    *,
    budget: _DatasetByteBudget | None = None,
    charged: set[tuple[int, str]] | None = None,
    ds: xr.Dataset | None = None,
) -> xr.DataArray:
    """Lazily slice time dims and preflight-charge any time coord without reading ``.values``."""
    charged_ts = False
    for tdim in _TIME_COORD_ALIASES:
        if tdim in da.dims:
            size = int(da.sizes[tdim])
            if size == 1 and time_index is None:
                idx = 0
            elif time_index is not None:
                if not (-size <= time_index < size):
                    raise ValueError(
                        f"time_index {time_index} is out of bounds for '{da.name}' "
                        f"dimension '{tdim}' of length {size}"
                    )
                idx = time_index
            else:
                raise ValueError(
                    f"Variable '{da.name}' has '{tdim}' dimension of length {size}; "
                    "pass time_index to select a single snapshot."
                )
            if not charged_ts and tdim in da.coords:
                tcoord = da.coords[tdim].isel({tdim: idx})
                _charge_time_coord(tcoord, tdim, budget=budget, charged=charged, ds=ds)
                charged_ts = True
            da = da.isel({tdim: idx}, drop=True)
        elif not charged_ts and tdim in da.coords and da.coords[tdim].ndim == 0:
            tcoord = da.coords[tdim]
            _charge_time_coord(tcoord, tdim, budget=budget, charged=charged, ds=ds)
            charged_ts = True
    return da


def _preflight_2d_field(
    ds: xr.Dataset,
    var_name: str,
    *,
    time_index: int | None,
    budget: _DatasetByteBudget | None = None,
    charged: set[tuple[int, str]] | None = None,
) -> None:
    """Validate 2D variable/coord metadata and charge ``budget`` without reading ``.values``."""
    da = _preflight_time_slice(ds[var_name], time_index, budget=budget, charged=charged, ds=ds)
    zdim = _find_singleton_height_dim(ds, da)
    if zdim is not None:
        da = da.isel({zdim: 0}, drop=True)
    latdim = _find_dim_name(da, _LAT_COORD_ALIASES, "latitude")
    londim = _find_dim_name(da, _LON_COORD_ALIASES, "longitude")
    if da.ndim != 2:
        raise ValueError(
            f"Expected 2D surface variable for '{var_name}' after time selection, "
            f"got dims={tuple(da.dims)}"
        )
    _charge_numeric_var(da, var_name, budget=budget, charged=charged, ds=ds)
    _charge_numeric_var(da.coords[latdim], latdim, budget=budget, charged=charged, ds=ds)
    _charge_numeric_var(da.coords[londim], londim, budget=budget, charged=charged, ds=ds)


def _preflight_3d_pressure_field(
    ds: xr.Dataset,
    var_name: str,
    *,
    time_index: int | None,
    budget: _DatasetByteBudget | None = None,
    charged: set[tuple[int, str]] | None = None,
) -> None:
    """Validate 3D pressure metadata and charge ``budget`` without reading ``.values``."""
    da = _preflight_time_slice(ds[var_name], time_index, budget=budget, charged=charged, ds=ds)
    pdim = _find_dim_name(da, _PLEV_COORD_ALIASES, "pressure level")
    latdim = _find_dim_name(da, _LAT_COORD_ALIASES, "latitude")
    londim = _find_dim_name(da, _LON_COORD_ALIASES, "longitude")
    if da.ndim != 3:
        raise ValueError(
            f"Expected 3D pressure-level variable for '{var_name}' after time selection, "
            f"got dims={tuple(da.dims)}"
        )
    plev_coord = ds.coords[pdim] if pdim in ds.coords else da.coords[pdim]
    _charge_numeric_var(plev_coord, pdim, budget=budget, charged=charged, ds=ds)
    _charge_numeric_var(da, var_name, budget=budget, charged=charged, ds=ds)
    _charge_numeric_var(da.coords[latdim], latdim, budget=budget, charged=charged, ds=ds)
    _charge_numeric_var(da.coords[londim], londim, budget=budget, charged=charged, ds=ds)


def _preflight_hybrid_coefficients(
    ds: xr.Dataset,
    vdim: str,
    *,
    ap_var: str | None = None,
    a_var: str | None = None,
    b_var: str | None = None,
    p0_var: str | None = None,
    p0: float | None = None,
    budget: _DatasetByteBudget | None = None,
    charged: set[tuple[int, str]] | None = None,
) -> None:
    """Validate hybrid coefficient dtypes and charge ``budget`` without reading ``.values``.

    Structural/missing-coefficient errors are deferred to ``_resolve_hybrid_coefficients``
    so existing validation error ordering (e.g. surface-pressure consistency checks) is
    preserved while still guaranteeing pre-read dtype and budget enforcement.
    """
    all_vars = {**ds.coords, **ds.data_vars}
    lower_map = {str(k).lower(): str(k) for k in all_vars}

    def _lookup_for_preflight(
        explicit: str | None,
        aliases: tuple[str, ...],
        *,
        prefer_dim: str | None = None,
    ) -> xr.DataArray | None:
        if explicit is not None:
            return all_vars.get(explicit)
        fallback: xr.DataArray | None = None
        for alias in aliases:
            key = alias if alias in all_vars else lower_map.get(alias.lower())
            if key is None:
                continue
            da = all_vars[key]
            if prefer_dim is None or da.dims == (prefer_dim,):
                return da
            if fallback is None:
                fallback = da
        return fallback

    vcoord = ds.coords[vdim] if vdim in ds.coords else None
    formula_terms = _parse_formula_terms(
        vcoord.attrs.get("formula_terms") if vcoord is not None else None
    )

    eff_b_var = b_var or formula_terms.get("b")
    b_da = _lookup_for_preflight(eff_b_var, _B_ALIASES, prefer_dim=vdim)
    if b_da is not None:
        _charge_numeric_var(b_da, str(b_da.name or "b"), budget=budget, charged=charged, ds=ds)

    eff_ap_var = ap_var or formula_terms.get("ap")
    eff_a_var = a_var or formula_terms.get("a")
    eff_p0_var = p0_var or formula_terms.get("p0")

    if eff_ap_var is not None and eff_a_var is not None:
        return

    ap_da: xr.DataArray | None = None
    a_da: xr.DataArray | None = None
    if eff_ap_var is not None:
        ap_da = _lookup_for_preflight(eff_ap_var, _AP_ALIASES, prefer_dim=vdim)
    elif eff_a_var is not None:
        a_da = _lookup_for_preflight(eff_a_var, _A_ALIASES, prefer_dim=vdim)
    else:
        ap_da = _lookup_for_preflight(None, ("ap", "ap_mid", "a_coeff"), prefer_dim=vdim)
        if ap_da is None:
            a_da = _lookup_for_preflight(None, _A_ALIASES, prefer_dim=vdim)

    if ap_da is not None:
        _charge_numeric_var(ap_da, str(ap_da.name or "ap"), budget=budget, charged=charged, ds=ds)
        return

    if a_da is not None:
        _charge_numeric_var(a_da, str(a_da.name or "a"), budget=budget, charged=charged, ds=ds)
        a_units = _normalize_unit_str(a_da.attrs.get("units"))
        if a_units in _DIMENSIONLESS_STRINGS and p0 is None:
            p0_da = _lookup_for_preflight(eff_p0_var, _P0_ALIASES)
            if p0_da is not None:
                _charge_numeric_var(
                    p0_da, str(p0_da.name or "p0"), budget=budget, charged=charged, ds=ds
                )


def _preflight_3d_hybrid_field(
    ds: xr.Dataset,
    var_name: str,
    *,
    time_index: int | None,
    ap_var: str | None = None,
    a_var: str | None = None,
    b_var: str | None = None,
    p0_var: str | None = None,
    p0: float | None = None,
    budget: _DatasetByteBudget | None = None,
    charged: set[tuple[int, str]] | None = None,
) -> None:
    """Validate 3D hybrid metadata/coeffs and charge ``budget`` without reading ``.values``."""
    da = _preflight_time_slice(ds[var_name], time_index, budget=budget, charged=charged, ds=ds)
    latdim = _find_dim_name(da, _LAT_COORD_ALIASES, "latitude")
    londim = _find_dim_name(da, _LON_COORD_ALIASES, "longitude")
    if da.ndim != 3:
        raise ValueError(
            f"Expected 3D hybrid-level variable for '{var_name}' after time selection, "
            f"got dims={tuple(da.dims)}"
        )
    remaining = [str(d) for d in da.dims if d not in (latdim, londim)]
    if len(remaining) != 1:
        raise ValueError(
            f"Could not uniquely identify vertical hybrid dimension on '{var_name}' "
            f"(dims={tuple(da.dims)})"
        )
    vdim = remaining[0]
    _preflight_hybrid_coefficients(
        ds,
        vdim,
        ap_var=ap_var,
        a_var=a_var,
        b_var=b_var,
        p0_var=p0_var,
        p0=p0,
        budget=budget,
        charged=charged,
    )
    _charge_numeric_var(da, var_name, budget=budget, charged=charged, ds=ds)
    _charge_numeric_var(da.coords[latdim], latdim, budget=budget, charged=charged, ds=ds)
    _charge_numeric_var(da.coords[londim], londim, budget=budget, charged=charged, ds=ds)


def _extract_2d_field(
    ds: xr.Dataset,
    var_name: str,
    *,
    time_index: int | None,
    unit_converter: Callable[[np.ndarray, object | None, str], np.ndarray],
    budget: _DatasetByteBudget | None = None,
    charged: set[tuple[int, str]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, object | None]:
    da, timestamp = _select_time_slice(
        ds[var_name], time_index, budget=budget, charged=charged, ds=ds
    )
    zdim = _find_singleton_height_dim(ds, da)
    if zdim is not None:
        da = da.isel({zdim: 0}, drop=True)
    latdim = _find_dim_name(da, _LAT_COORD_ALIASES, "latitude")
    londim = _find_dim_name(da, _LON_COORD_ALIASES, "longitude")
    if da.ndim != 2:
        raise ValueError(
            f"Expected 2D surface variable for '{var_name}' after time selection, "
            f"got dims={tuple(da.dims)}"
        )
    _charge_numeric_var(da, var_name, budget=budget, charged=charged, ds=ds)
    _charge_numeric_var(da.coords[latdim], latdim, budget=budget, charged=charged, ds=ds)
    _charge_numeric_var(da.coords[londim], londim, budget=budget, charged=charged, ds=ds)
    da = da.transpose(latdim, londim)
    arr = unit_converter(
        np.asarray(da.values, dtype=np.float64), da.attrs.get("units"), f"'{var_name}'"
    )
    lat_vals = np.asarray(da.coords[latdim].values, dtype=np.float64)
    lon_vals = np.asarray(da.coords[londim].values, dtype=np.float64)
    arr, lat_vals, lon_vals = _normalize_lat_lon_grid(arr, lat_vals, lon_vals)
    return arr, lat_vals, lon_vals, timestamp


def _inspect_3d_pressure_meta(
    ds: xr.Dataset,
    var_name: str,
    *,
    time_index: int | None,
    budget: _DatasetByteBudget | None = None,
    charged: set[tuple[int, str]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, object | None]:
    """Validate 3D pressure-level variable metadata and return ``(plev_pa, lat, lon, ts)``."""
    da, timestamp = _select_time_slice(
        ds[var_name], time_index, budget=budget, charged=charged, ds=ds
    )
    pdim = _find_dim_name(da, _PLEV_COORD_ALIASES, "pressure level")
    latdim = _find_dim_name(da, _LAT_COORD_ALIASES, "latitude")
    londim = _find_dim_name(da, _LON_COORD_ALIASES, "longitude")
    if da.ndim != 3:
        raise ValueError(
            f"Expected 3D pressure-level variable for '{var_name}' after time selection, "
            f"got dims={tuple(da.dims)}"
        )
    plev_coord = ds.coords[pdim] if pdim in ds.coords else da.coords[pdim]
    _charge_numeric_var(plev_coord, pdim, budget=budget, charged=charged, ds=ds)
    _charge_numeric_var(da.coords[latdim], latdim, budget=budget, charged=charged, ds=ds)
    _charge_numeric_var(da.coords[londim], londim, budget=budget, charged=charged, ds=ds)
    plev_pa = _convert_pressure_to_pa(
        np.asarray(plev_coord.values, dtype=np.float64),
        plev_coord.attrs.get("units"),
        f"pressure coordinate '{pdim}'",
    )
    if plev_pa.ndim != 1 or plev_pa.size < 2 or not np.all(np.isfinite(plev_pa)):
        raise ValueError(f"Pressure coordinate '{pdim}' must be a finite 1D array with >= 2 levels")
    if np.any(plev_pa <= 0.0):
        raise ValueError(f"Pressure coordinate '{pdim}' must be strictly positive")
    dp = np.diff(plev_pa)
    if np.all(dp < 0.0):
        plev_pa = plev_pa[::-1]
    elif not np.all(dp > 0.0):
        raise ValueError(f"Pressure coordinate '{pdim}' must be strictly monotonic")

    lat_vals = np.asarray(da.coords[latdim].values, dtype=np.float64)
    lon_vals = np.asarray(da.coords[londim].values, dtype=np.float64)
    lat_vals, lon_vals = _normalize_lat_lon_coords(lat_vals, lon_vals)
    return plev_pa, lat_vals, lon_vals, timestamp


def _extract_3d_pressure_field(
    ds: xr.Dataset,
    var_name: str,
    *,
    time_index: int | None,
    unit_converter: Callable[[np.ndarray, object | None, str], np.ndarray],
    budget: _DatasetByteBudget | None = None,
    charged: set[tuple[int, str]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, object | None]:
    da, timestamp = _select_time_slice(
        ds[var_name], time_index, budget=budget, charged=charged, ds=ds
    )
    pdim = _find_dim_name(da, _PLEV_COORD_ALIASES, "pressure level")
    latdim = _find_dim_name(da, _LAT_COORD_ALIASES, "latitude")
    londim = _find_dim_name(da, _LON_COORD_ALIASES, "longitude")
    if da.ndim != 3:
        raise ValueError(
            f"Expected 3D pressure-level variable for '{var_name}' after time selection, "
            f"got dims={tuple(da.dims)}"
        )
    plev_coord = ds.coords[pdim] if pdim in ds.coords else da.coords[pdim]
    _charge_numeric_var(plev_coord, pdim, budget=budget, charged=charged, ds=ds)
    _charge_numeric_var(da, var_name, budget=budget, charged=charged, ds=ds)
    _charge_numeric_var(da.coords[latdim], latdim, budget=budget, charged=charged, ds=ds)
    _charge_numeric_var(da.coords[londim], londim, budget=budget, charged=charged, ds=ds)
    da = da.transpose(pdim, latdim, londim)

    plev_pa = _convert_pressure_to_pa(
        np.asarray(plev_coord.values, dtype=np.float64),
        plev_coord.attrs.get("units"),
        f"pressure coordinate '{pdim}'",
    )
    if plev_pa.ndim != 1 or plev_pa.size < 2 or not np.all(np.isfinite(plev_pa)):
        raise ValueError(f"Pressure coordinate '{pdim}' must be a finite 1D array with >= 2 levels")
    if np.any(plev_pa <= 0.0):
        raise ValueError(f"Pressure coordinate '{pdim}' must be strictly positive")

    arr = unit_converter(
        np.asarray(da.values, dtype=np.float64), da.attrs.get("units"), f"'{var_name}'"
    )
    dp = np.diff(plev_pa)
    if np.all(dp < 0.0):
        plev_pa = plev_pa[::-1]
        arr = arr[::-1, :, :]
    elif not np.all(dp > 0.0):
        raise ValueError(f"Pressure coordinate '{pdim}' must be strictly monotonic")

    lat_vals = np.asarray(da.coords[latdim].values, dtype=np.float64)
    lon_vals = np.asarray(da.coords[londim].values, dtype=np.float64)
    arr, lat_vals, lon_vals = _normalize_lat_lon_grid(arr, lat_vals, lon_vals)
    return arr, plev_pa, lat_vals, lon_vals, timestamp


def _resolve_hybrid_coefficients(
    ds: xr.Dataset,
    vdim: str,
    *,
    ap_var: str | None = None,
    a_var: str | None = None,
    b_var: str | None = None,
    p0_var: str | None = None,
    p0: float | None = None,
    budget: _DatasetByteBudget | None = None,
    charged: set[tuple[int, str]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(ap_pa, b)`` 1D hybrid-sigma-pressure coefficients along ``vdim``."""
    vcoord = ds.coords[vdim] if vdim in ds.coords else None
    formula_terms = _parse_formula_terms(
        vcoord.attrs.get("formula_terms") if vcoord is not None else None
    )

    eff_b_var = b_var or formula_terms.get("b")
    b_da = _find_var_or_coord(ds, eff_b_var, _B_ALIASES, "b", required_dim=vdim)
    if b_da is None:
        raise ValueError(
            f"Hybrid-sigma-pressure dataset is missing 'b' coefficient along dimension '{vdim}'; "
            "pass b_var=... explicitly."
        )
    _charge_numeric_var(b_da, str(b_da.name or "b"), budget=budget, charged=charged, ds=ds)
    b_arr = np.asarray(b_da.values, dtype=np.float64)

    eff_ap_var = ap_var or formula_terms.get("ap")
    eff_a_var = a_var or formula_terms.get("a")
    eff_p0_var = p0_var or formula_terms.get("p0")

    if eff_ap_var is not None and eff_a_var is not None:
        raise ValueError("Provide either ap_var or a_var for hybrid coordinates, not both")

    ap_da: xr.DataArray | None = None
    a_da: xr.DataArray | None = None
    if eff_ap_var is not None:
        ap_da = _find_var_or_coord(ds, eff_ap_var, _AP_ALIASES, "ap", required_dim=vdim)
    elif eff_a_var is not None:
        a_da = _find_var_or_coord(ds, eff_a_var, _A_ALIASES, "a", required_dim=vdim)
    else:
        # Auto-discover: prefer explicit 'ap' aliases first, then 'a' aliases.
        ap_da = _find_var_or_coord(ds, None, ("ap", "ap_mid", "a_coeff"), "ap", required_dim=vdim)
        if ap_da is None:
            a_da = _find_var_or_coord(ds, None, _A_ALIASES, "a", required_dim=vdim)

    def _resolve_p0_pa() -> float | None:
        if p0 is not None:
            val = float(p0)
            if not np.isfinite(val) or val <= 0.0:
                raise ValueError(f"Reference pressure p0 must be finite and positive, got {p0!r}")
            return val
        p0_da = _find_var_or_coord(ds, eff_p0_var, _P0_ALIASES, "p0")
        if p0_da is not None:
            _charge_numeric_var(
                p0_da, str(p0_da.name or "p0"), budget=budget, charged=charged, ds=ds
            )
            raw = np.asarray(p0_da.values, dtype=np.float64).reshape(-1)
            if raw.size != 1:
                raise ValueError(f"Hybrid reference pressure '{p0_da.name}' must be scalar")
            converted = _convert_pressure_to_pa(
                raw, p0_da.attrs.get("units"), f"hybrid reference pressure '{p0_da.name}'"
            )
            return float(converted[0])
        return None

    if ap_da is not None:
        _charge_numeric_var(ap_da, str(ap_da.name or "ap"), budget=budget, charged=charged, ds=ds)
        ap_pa = _convert_pressure_to_pa(
            np.asarray(ap_da.values, dtype=np.float64),
            ap_da.attrs.get("units"),
            f"hybrid coefficient '{ap_da.name}'",
        )
        return ap_pa, b_arr

    if a_da is not None:
        _charge_numeric_var(a_da, str(a_da.name or "a"), budget=budget, charged=charged, ds=ds)
        a_units = _normalize_unit_str(a_da.attrs.get("units"))
        if a_units not in _DIMENSIONLESS_STRINGS:
            # ERA5 / model-level files often store pressure-valued 'a' with units='Pa'/'hPa'.
            ap_pa = _convert_pressure_to_pa(
                np.asarray(a_da.values, dtype=np.float64),
                a_da.attrs.get("units"),
                f"hybrid coefficient '{a_da.name}'",
            )
            return ap_pa, b_arr
        p0_pa = _resolve_p0_pa()
        if p0_pa is None:
            raise ValueError(
                f"Hybrid coefficient '{a_da.name}' is dimensionless and requires reference "
                "pressure p0 (in Pa); supply p0=... or include a 'p0' variable in the dataset."
            )
        return np.asarray(a_da.values, dtype=np.float64) * p0_pa, b_arr

    raise ValueError(
        f"Hybrid-sigma-pressure dataset is missing 'ap' or 'a' coefficient along dimension "
        f"'{vdim}'; pass ap_var=... or a_var=... with p0=...."
    )


def _detect_is_hybrid(
    ds: xr.Dataset,
    var_name: str,
    *,
    time_index: int | None,
    vertical_coord: Literal["auto", "pressure", "hybrid"],
    ap_var: str | None,
    a_var: str | None,
    b_var: str | None,
) -> bool:
    if vertical_coord == "hybrid":
        return True
    if vertical_coord == "pressure":
        return False
    if any(v is not None for v in (ap_var, a_var, b_var)):
        return True

    da, _ = _select_time_slice(ds[var_name], time_index, read_timestamp=False)
    if da.ndim != 3:
        return False
    latdim = _find_dim_name(da, _LAT_COORD_ALIASES, "latitude")
    londim = _find_dim_name(da, _LON_COORD_ALIASES, "longitude")
    remaining = [str(d) for d in da.dims if d not in (latdim, londim)]
    if len(remaining) != 1:
        return False
    vdim = remaining[0]
    vcoord = ds.coords[vdim] if vdim in ds.coords else None
    if vcoord is not None:
        std_name = str(vcoord.attrs.get("standard_name", "")).strip().lower()
        if "hybrid_sigma_pressure" in std_name:
            return True
        terms = _parse_formula_terms(vcoord.attrs.get("formula_terms"))
        if "b" in terms and ("ap" in terms or "a" in terms):
            return True

    has_b = _find_var_or_coord(ds, None, _B_ALIASES, "b", required_dim=vdim) is not None
    has_a_or_ap = (
        _find_var_or_coord(ds, None, _AP_ALIASES + _A_ALIASES, "ap/a", required_dim=vdim)
        is not None
    )
    return has_b and has_a_or_ap


def _extract_formula_terms_ps(
    ds: xr.Dataset,
    var_name: str,
    *,
    time_index: int | None,
) -> str | None:
    """Return the ``ps`` variable name declared in CF ``formula_terms`` on ``var_name``'s vdim."""
    da, _ = _select_time_slice(ds[var_name], time_index, read_timestamp=False)
    if da.ndim != 3:
        return None
    latdim = _find_dim_name(da, _LAT_COORD_ALIASES, "latitude")
    londim = _find_dim_name(da, _LON_COORD_ALIASES, "longitude")
    remaining = [str(d) for d in da.dims if d not in (latdim, londim)]
    if len(remaining) != 1:
        return None
    vdim = remaining[0]
    vcoord = ds.coords[vdim] if vdim in ds.coords else None
    if vcoord is None:
        return None
    terms = _parse_formula_terms(vcoord.attrs.get("formula_terms"))
    return terms.get("ps")


def _extract_validated_surface_pressure(
    ds: xr.Dataset,
    var_name: str,
    *,
    time_index: int | None,
    cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, np.ndarray, object | None]],
    budget: _DatasetByteBudget | None = None,
    charged: set[tuple[int, str]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, object | None]:
    """Validate and extract normalized 2D true surface pressure in Pa."""
    key = (id(ds), var_name)
    if key in cache:
        return cache[key]
    if _is_mslp_variable(var_name, dict(ds[var_name].attrs)):
        raise ValueError(
            f"Variable '{var_name}' is mean sea-level pressure, not true surface pressure. "
            "OpenLBM requires true surface pressure (sp / ps in Pa) so terrain and sigma "
            "levels match the atmosphere."
        )
    ps_src, lat_ps, lon_ps, ts_ps = _extract_2d_field(
        ds,
        var_name,
        time_index=time_index,
        unit_converter=_convert_pressure_to_pa,
        budget=budget,
        charged=charged,
    )
    if not np.all(np.isfinite(ps_src)) or float(np.min(ps_src)) <= 0.0:
        raise ValueError(f"True surface pressure '{var_name}' must be finite and strictly positive")
    result = (ps_src, lat_ps, lon_ps, ts_ps)
    cache[key] = result
    return result


def _assert_consistent_surface_pressure(
    ref_label: str,
    ref_arr: np.ndarray,
    ref_lat: np.ndarray,
    ref_lon: np.ndarray,
    ref_ts: object | None,
    other_label: str,
    other_arr: np.ndarray,
    other_lat: np.ndarray,
    other_lon: np.ndarray,
    other_ts: object | None,
) -> None:
    """Validate grid, timestamp, and normalized Pa values match between two surface pressures."""
    if (
        ref_lat.shape != other_lat.shape
        or ref_lon.shape != other_lon.shape
        or not np.allclose(ref_lat, other_lat, rtol=0.0, atol=1e-5)
        or not np.allclose(ref_lon, other_lon, rtol=0.0, atol=1e-5)
    ):
        raise ValueError(
            f"Surface pressure horizontal grid conflict between {ref_label} "
            f"{(ref_lat.size, ref_lon.size)} and {other_label} "
            f"{(other_lat.size, other_lon.size)}"
        )
    if ref_ts is not None and other_ts is not None and not _timestamps_equal(ref_ts, other_ts):
        raise ValueError(
            f"Surface pressure timestamp conflict between {ref_label} ({ref_ts}) "
            f"and {other_label} ({other_ts}); all surface-pressure sources must select "
            "the same valid time."
        )
    if not np.allclose(ref_arr, other_arr, rtol=1e-6, atol=0.1):
        max_diff = float(np.max(np.abs(ref_arr - other_arr)))
        raise ValueError(
            f"Surface pressure values conflict between {ref_label} and {other_label}: "
            f"max absolute difference is {max_diff:.3g} Pa."
        )


def _inspect_3d_hybrid_meta(
    ds: xr.Dataset,
    var_name: str,
    *,
    time_index: int | None,
    ap_var: str | None = None,
    a_var: str | None = None,
    b_var: str | None = None,
    p0_var: str | None = None,
    p0: float | None = None,
    budget: _DatasetByteBudget | None = None,
    charged: set[tuple[int, str]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, object | None]:
    """Validate 3D hybrid-level variable metadata and return ``(ap_pa, b, lat, lon, ts)``."""
    da, timestamp = _select_time_slice(
        ds[var_name], time_index, budget=budget, charged=charged, ds=ds
    )
    latdim = _find_dim_name(da, _LAT_COORD_ALIASES, "latitude")
    londim = _find_dim_name(da, _LON_COORD_ALIASES, "longitude")
    if da.ndim != 3:
        raise ValueError(
            f"Expected 3D hybrid-level variable for '{var_name}' after time selection, "
            f"got dims={tuple(da.dims)}"
        )
    remaining = [str(d) for d in da.dims if d not in (latdim, londim)]
    if len(remaining) != 1:
        raise ValueError(
            f"Could not uniquely identify vertical hybrid dimension on '{var_name}' "
            f"(dims={tuple(da.dims)})"
        )
    vdim = remaining[0]
    ap_pa, b_arr = _resolve_hybrid_coefficients(
        ds,
        vdim,
        ap_var=ap_var,
        a_var=a_var,
        b_var=b_var,
        p0_var=p0_var,
        p0=p0,
        budget=budget,
        charged=charged,
    )
    _charge_numeric_var(da.coords[latdim], latdim, budget=budget, charged=charged, ds=ds)
    _charge_numeric_var(da.coords[londim], londim, budget=budget, charged=charged, ds=ds)
    lat_vals = np.asarray(da.coords[latdim].values, dtype=np.float64)
    lon_vals = np.asarray(da.coords[londim].values, dtype=np.float64)
    lat_vals, lon_vals = _normalize_lat_lon_coords(lat_vals, lon_vals)
    return ap_pa, b_arr, lat_vals, lon_vals, timestamp


def _extract_3d_hybrid_field(
    ds: xr.Dataset,
    var_name: str,
    *,
    time_index: int | None,
    unit_converter: Callable[[np.ndarray, object | None, str], np.ndarray],
    ap_var: str | None = None,
    a_var: str | None = None,
    b_var: str | None = None,
    p0_var: str | None = None,
    p0: float | None = None,
    budget: _DatasetByteBudget | None = None,
    charged: set[tuple[int, str]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, object | None]:
    da, timestamp = _select_time_slice(
        ds[var_name], time_index, budget=budget, charged=charged, ds=ds
    )
    latdim = _find_dim_name(da, _LAT_COORD_ALIASES, "latitude")
    londim = _find_dim_name(da, _LON_COORD_ALIASES, "longitude")
    if da.ndim != 3:
        raise ValueError(
            f"Expected 3D hybrid-level variable for '{var_name}' after time selection, "
            f"got dims={tuple(da.dims)}"
        )
    remaining = [str(d) for d in da.dims if d not in (latdim, londim)]
    if len(remaining) != 1:
        raise ValueError(
            f"Could not uniquely identify vertical hybrid dimension on '{var_name}' "
            f"(dims={tuple(da.dims)})"
        )
    vdim = remaining[0]
    _charge_numeric_var(da, var_name, budget=budget, charged=charged, ds=ds)
    _charge_numeric_var(da.coords[latdim], latdim, budget=budget, charged=charged, ds=ds)
    _charge_numeric_var(da.coords[londim], londim, budget=budget, charged=charged, ds=ds)
    da = da.transpose(vdim, latdim, londim)

    ap_pa, b_arr = _resolve_hybrid_coefficients(
        ds,
        vdim,
        ap_var=ap_var,
        a_var=a_var,
        b_var=b_var,
        p0_var=p0_var,
        p0=p0,
        budget=budget,
        charged=charged,
    )
    arr = unit_converter(
        np.asarray(da.values, dtype=np.float64), da.attrs.get("units"), f"'{var_name}'"
    )
    lat_vals = np.asarray(da.coords[latdim].values, dtype=np.float64)
    lon_vals = np.asarray(da.coords[londim].values, dtype=np.float64)
    arr, lat_vals, lon_vals = _normalize_lat_lon_grid(arr, lat_vals, lon_vals)
    return arr, ap_pa, b_arr, lat_vals, lon_vals, timestamp


def make_synthetic_reanalysis_dataset(
    n_lat: int = 91,
    n_lon: int = 180,
) -> xr.Dataset:
    """Synthesize a regular-grid pressure-level reanalysis ``xarray.Dataset`` in memory."""
    xr_mod = _require_xarray()
    plev_hpa = np.array(
        [
            1.0,
            2.0,
            5.0,
            10.0,
            20.0,
            30.0,
            50.0,
            70.0,
            100.0,
            150.0,
            200.0,
            250.0,
            300.0,
            400.0,
            500.0,
            600.0,
            700.0,
            750.0,
            800.0,
            850.0,
            900.0,
            925.0,
            950.0,
            975.0,
            1000.0,
        ],
        dtype=np.float64,
    )
    # Regular latitude grid (north-to-south, like ERA5) and [-180, 180) longitude.
    lat = np.linspace(90.0, -90.0, n_lat, dtype=np.float64)
    lon = np.linspace(-180.0, 180.0, n_lon, endpoint=False, dtype=np.float64)

    lat_rad = np.deg2rad(lat)
    lon_rad = np.deg2rad(lon)

    # Synthetic surface pressure with smooth spherical-harmonic orography (~900-1025 hPa).
    cos_lat = np.cos(lat_rad)
    sin_lat = np.sin(lat_rad)
    orog = (
        (cos_lat[:, None] ** 2)
        * (0.5 + 0.5 * np.sin(lat_rad)[:, None])
        * (0.5 + 0.5 * np.cos(lon_rad - np.deg2rad(90.0))[None, :])
    )
    ps = (
        101325.0
        - 10000.0 * orog
        - 1200.0 * np.cos(2.0 * lat_rad)[:, None] * np.ones_like(lon_rad)[None, :]
    )

    sigma_ref = np.clip((plev_hpa * 100.0) / 101325.0, 1e-4, 1.0)
    vert_jet = np.exp(-0.5 * ((sigma_ref - 0.25) / 0.35) ** 2)
    u_zonal = 40.0 * cos_lat * (sin_lat**2)
    u_wave = (
        -2.0 * (cos_lat**3 - 2.0 * cos_lat * (sin_lat**2))[:, None] * np.cos(2.0 * lon_rad)[None, :]
    )
    v_wave = -4.0 * (cos_lat * sin_lat)[:, None] * np.sin(2.0 * lon_rad)[None, :]
    u_horiz = u_zonal[:, None] + u_wave
    u = vert_jet[:, None, None] * u_horiz[None, :, :]
    v = vert_jet[:, None, None] * v_wave[None, :, :]

    t_vert = 288.0 * (sigma_ref**0.19)
    t_lat = -20.0 * (sin_lat**2)
    temperature = np.broadcast_to(
        (t_vert[:, None] + t_lat[None, :])[:, :, None],
        (plev_hpa.size, n_lat, n_lon),
    ).copy()

    # Physically consistent near-surface 2 m T and 10 m u/v anchors.
    sigma_sfc = np.clip(ps / 101325.0, 0.5, 1.05)
    vert_sfc = np.exp(-0.5 * ((sigma_sfc - 0.25) / 0.35) ** 2)
    t2m = 288.0 * (sigma_sfc**0.19) + t_lat[:, None]
    u10 = vert_sfc * u_horiz
    v10 = vert_sfc * v_wave

    return xr_mod.Dataset(
        data_vars={
            "u": (
                ("level", "latitude", "longitude"),
                u,
                {"units": "m s-1", "standard_name": "eastward_wind"},
            ),
            "v": (
                ("level", "latitude", "longitude"),
                v,
                {"units": "m s-1", "standard_name": "northward_wind"},
            ),
            "t": (
                ("level", "latitude", "longitude"),
                temperature,
                {"units": "K", "standard_name": "air_temperature"},
            ),
            "sp": (
                ("latitude", "longitude"),
                ps,
                {"units": "Pa", "standard_name": "surface_air_pressure"},
            ),
            "t2m": (
                ("latitude", "longitude"),
                t2m,
                {"units": "K", "long_name": "2 metre temperature"},
            ),
            "u10": (
                ("latitude", "longitude"),
                u10,
                {"units": "m s-1", "long_name": "10 metre U wind component"},
            ),
            "v10": (
                ("latitude", "longitude"),
                v10,
                {"units": "m s-1", "long_name": "10 metre V wind component"},
            ),
        },
        coords={
            "level": ("level", plev_hpa, {"units": "hPa", "long_name": "pressure_level"}),
            "latitude": ("latitude", lat, {"units": "degrees_north"}),
            "longitude": ("longitude", lon, {"units": "degrees_east"}),
        },
    )


def make_synthetic_hybrid_dataset(
    n_lat: int = 37,
    n_lon: int = 72,
    *,
    use_a_p0: bool = False,
) -> xr.Dataset:
    """Synthesize a regular-grid hybrid-sigma-pressure ``xarray.Dataset`` in memory."""
    xr_mod = _require_xarray()
    # Hybrid levels spanning from ~1 hPa aloft down to sigma=0.998 near the surface.
    eta = np.array(
        [
            0.001,
            0.003,
            0.007,
            0.015,
            0.03,
            0.06,
            0.10,
            0.15,
            0.22,
            0.30,
            0.40,
            0.50,
            0.60,
            0.70,
            0.78,
            0.85,
            0.90,
            0.94,
            0.97,
            0.99,
            0.998,
        ],
        dtype=np.float64,
    )
    # Pure pressure at top (b=0), pure sigma near surface (a=0).
    b = np.clip((eta - 0.1) / 0.9, 0.0, 1.0) ** 1.5
    p0_val = 100000.0
    a_dimless = np.maximum(eta - b, 0.0)
    ap_pa = a_dimless * p0_val

    lat = np.linspace(90.0, -90.0, n_lat, dtype=np.float64)
    lon = np.linspace(-180.0, 180.0, n_lon, endpoint=False, dtype=np.float64)
    lat_rad = np.deg2rad(lat)
    lon_rad = np.deg2rad(lon)

    cos_lat = np.cos(lat_rad)
    sin_lat = np.sin(lat_rad)
    orog = (cos_lat[:, None] ** 2) * (0.5 + 0.5 * np.cos(lon_rad)[None, :])
    ps = 101325.0 - 8000.0 * orog

    p_3d = ap_pa[:, None, None] + b[:, None, None] * ps[None, :, :]
    sigma_3d = np.clip(p_3d / ps[None, :, :], 1e-4, 1.0)

    vert_jet = np.exp(-0.5 * ((sigma_3d - 0.25) / 0.35) ** 2)
    u_zonal = 35.0 * cos_lat * (sin_lat**2)
    u = vert_jet * u_zonal[None, :, None]
    v = -3.0 * vert_jet * (cos_lat * sin_lat)[None, :, None] * np.sin(2.0 * lon_rad)[None, None, :]
    temperature = 288.0 * (sigma_3d**0.19) - 20.0 * (sin_lat**2)[None, :, None]

    data_vars: dict[str, Any] = {
        "ua": (("lev", "lat", "lon"), u, {"units": "m s-1", "standard_name": "eastward_wind"}),
        "va": (("lev", "lat", "lon"), v, {"units": "m s-1", "standard_name": "northward_wind"}),
        "ta": (
            ("lev", "lat", "lon"),
            temperature,
            {"units": "K", "standard_name": "air_temperature"},
        ),
        "ps": (("lat", "lon"), ps, {"units": "Pa", "standard_name": "surface_air_pressure"}),
        "b": (("lev",), b, {"units": "1", "long_name": "vertical coordinate formula term: b(k)"}),
    }
    if use_a_p0:
        data_vars["a"] = (
            ("lev",),
            a_dimless,
            {"units": "1", "long_name": "vertical coordinate formula term: a(k)"},
        )
        data_vars["p0"] = ((), p0_val, {"units": "Pa", "long_name": "reference pressure"})
        formula = "a: a b: b p0: p0 ps: ps"
    else:
        data_vars["ap"] = (
            ("lev",),
            ap_pa,
            {"units": "Pa", "long_name": "vertical coordinate formula term: ap(k)"},
        )
        formula = "ap: ap b: b ps: ps"

    return xr_mod.Dataset(
        data_vars=data_vars,
        coords={
            "lev": (
                "lev",
                eta,
                {
                    "standard_name": "atmosphere_hybrid_sigma_pressure_coordinate",
                    "formula_terms": formula,
                },
            ),
            "lat": ("lat", lat, {"units": "degrees_north"}),
            "lon": ("lon", lon, {"units": "degrees_east"}),
        },
    )


def _open_sources(
    sources: dict[str, DatasetOrPath | None],
) -> tuple[dict[str, xr.Dataset | None], list[xr.Dataset]]:
    xr_mod = _require_xarray()
    opened_by_path: dict[Path, xr.Dataset] = {}
    resolved: dict[str, xr.Dataset | None] = {}
    try:
        for key, src in sources.items():
            if src is None:
                resolved[key] = None
            elif isinstance(src, xr_mod.Dataset):
                resolved[key] = src
            else:
                p = Path(src).resolve()
                if p not in opened_by_path:
                    opened_by_path[p] = xr_mod.open_dataset(p)
                resolved[key] = opened_by_path[p]
    except BaseException:
        for ds in opened_by_path.values():
            with contextlib.suppress(Exception):
                ds.close()
        raise
    return resolved, list(opened_by_path.values())


def _prepare_basic_state_with_diagnostics(
    source: DatasetOrPath | None = None,
    *,
    u_source: DatasetOrPath | None = None,
    v_source: DatasetOrPath | None = None,
    t_source: DatasetOrPath | None = None,
    ps_source: DatasetOrPath | None = None,
    surface_source: DatasetOrPath | None = None,
    target_model: DryLBM | None = None,
    truncation: int | None = None,
    nlev: int | None = None,
    nlat: int | None = None,
    nlon: int | None = None,
    sigma: np.ndarray | Sequence[float] | None = None,
    sigma_half: np.ndarray | Sequence[float] | None = None,
    vertical_scheme: str | VerticalScheme | None = None,
    hdiff_momentum_mode: str | HdiffMomentumMode | None = None,
    use_surface_anchors: bool | None = None,
    vertical_coord: Literal["auto", "pressure", "hybrid"] = "auto",
    output_path: str | os.PathLike[str] | None = None,
    time_index: int | None = None,
    u_var: str | None = None,
    v_var: str | None = None,
    t_var: str | None = None,
    ps_var: str | None = None,
    t2m_var: str | None = None,
    u10_var: str | None = None,
    v10_var: str | None = None,
    ap_var: str | None = None,
    a_var: str | None = None,
    b_var: str | None = None,
    p0_var: str | None = None,
    p0: float | None = None,
    max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
) -> tuple[xr.Dataset, dict[str, Any]]:
    limit_bytes = _validate_max_bytes(max_bytes)
    if vertical_coord not in ("auto", "pressure", "hybrid"):
        raise ValueError(
            f"vertical_coord must be 'auto', 'pressure', or 'hybrid', got {vertical_coord!r}"
        )

    eff_truncation: int = 21
    eff_nlev: int = 20
    eff_nlat: int = 0
    eff_nlon: int = 0
    eff_vertical_scheme: str | VerticalScheme = "simmons_burridge"
    eff_hdiff_mode: str | HdiffMomentumMode = "shifted"
    sigma_arr: np.ndarray | None = None
    sigma_half_arr: np.ndarray | None = None

    if target_model is not None:
        if not isinstance(target_model, DryLBM):
            raise TypeError(
                f"target_model must be a DryLBM instance, got {type(target_model).__name__}"
            )
        conflicting = [
            name
            for name, val in (
                ("truncation", truncation),
                ("nlev", nlev),
                ("nlat", nlat),
                ("nlon", nlon),
                ("sigma", sigma),
                ("sigma_half", sigma_half),
                ("vertical_scheme", vertical_scheme),
                ("hdiff_momentum_mode", hdiff_momentum_mode),
            )
            if val is not None
        ]
        if conflicting:
            raise ValueError(
                "Cannot specify target_model together with explicit grid/model arguments: "
                f"{', '.join(conflicting)}"
            )
    else:
        sigma_arr = None if sigma is None else np.asarray(sigma, dtype=np.float64)
        sigma_half_arr = None if sigma_half is None else np.asarray(sigma_half, dtype=np.float64)
        if sigma_arr is not None and sigma_arr.ndim != 1:
            raise ValueError(f"sigma must be a 1D array, got shape {sigma_arr.shape}")
        if sigma_half_arr is not None and sigma_half_arr.ndim != 1:
            raise ValueError(f"sigma_half must be a 1D array, got shape {sigma_half_arr.shape}")
        if (
            sigma_arr is not None
            and sigma_half_arr is not None
            and sigma_half_arr.size != sigma_arr.size + 1
        ):
            raise ValueError(
                f"sigma_half length ({sigma_half_arr.size}) conflicts with "
                f"sigma length ({sigma_arr.size}); expected {sigma_arr.size + 1}"
            )
        if nlev is not None:
            if sigma_arr is not None and sigma_arr.size != nlev:
                raise ValueError(f"nlev={nlev} conflicts with len(sigma)={sigma_arr.size}")
            if sigma_half_arr is not None and sigma_half_arr.size != nlev + 1:
                raise ValueError(
                    f"nlev={nlev} conflicts with len(sigma_half)={sigma_half_arr.size} "
                    f"(expected {nlev + 1})"
                )
            eff_nlev = nlev
        elif sigma_arr is not None:
            eff_nlev = int(sigma_arr.size)
        elif sigma_half_arr is not None:
            eff_nlev = int(sigma_half_arr.size) - 1
        eff_truncation = 21 if truncation is None else truncation
        eff_nlat = 0 if nlat is None else nlat
        eff_nlon = 0 if nlon is None else nlon
        eff_vertical_scheme = "simmons_burridge" if vertical_scheme is None else vertical_scheme
        eff_hdiff_mode = "shifted" if hdiff_momentum_mode is None else hdiff_momentum_mode

    raw_u = u_source if u_source is not None else source
    raw_v = v_source if v_source is not None else source
    raw_t = t_source if t_source is not None else source
    raw_ps = ps_source if ps_source is not None else source
    effective_use_surface_anchors = (
        surface_source is not None if use_surface_anchors is None else bool(use_surface_anchors)
    )
    raw_sfc = (
        (surface_source if surface_source is not None else raw_ps)
        if effective_use_surface_anchors
        else None
    )

    if any(src is None for src in (raw_u, raw_v, raw_t, raw_ps)):
        raise ValueError(
            "Provide 'source' (or explicit u_source, v_source, t_source, and ps_source)."
        )

    datasets, to_close = _open_sources(
        {"u": raw_u, "v": raw_v, "t": raw_t, "ps": raw_ps, "sfc": raw_sfc}
    )
    try:
        budget = _DatasetByteBudget("reanalysis", limit_bytes)
        charged: set[tuple[int, str]] = set()

        ds_u = datasets["u"]
        ds_v = datasets["v"]
        ds_t = datasets["t"]
        ds_ps = datasets["ps"]
        ds_sfc = datasets["sfc"]
        assert ds_u is not None and ds_v is not None and ds_t is not None and ds_ps is not None  # noqa: S101

        resolved_u = _find_var_name(ds_u, u_var, _U_ALIASES, ("eastward_wind",), "zonal wind u")
        resolved_v = _find_var_name(
            ds_v, v_var, _V_ALIASES, ("northward_wind",), "meridional wind v"
        )
        resolved_t = _find_var_name(ds_t, t_var, _T_ALIASES, ("air_temperature",), "temperature T")
        if resolved_u is None or resolved_v is None or resolved_t is None:
            # Check for grid-relative winds before reporting missing u/v.
            for ds_check in (ds_u, ds_v):
                for vname, da in ds_check.data_vars.items():
                    _reject_grid_relative_wind(str(vname), dict(da.attrs))
            missing = [
                role
                for role, val in (("u", resolved_u), ("v", resolved_v), ("T", resolved_t))
                if val is None
            ]
            raise ValueError(f"Missing required 3D atmospheric variables: {', '.join(missing)}")

        _reject_grid_relative_wind(resolved_u, dict(ds_u[resolved_u].attrs))
        _reject_grid_relative_wind(resolved_v, dict(ds_v[resolved_v].attrs))

        is_hybrid = _detect_is_hybrid(
            ds_u,
            resolved_u,
            time_index=time_index,
            vertical_coord=vertical_coord,
            ap_var=ap_var,
            a_var=a_var,
            b_var=b_var,
        )

        # Whole-request metadata & aggregate byte-budget preflight:
        # Resolve all target variables (3D fields, surface pressure / CF formula_terms ps,
        # coordinates, hybrid coefficients, and optional surface anchors) and validate their
        # metadata, dtypes, and cumulative post-slice byte budget BEFORE decoding any field.
        declared_ps_entries: list[tuple[str, xr.Dataset, str]] = []
        declared_ps_to_extract: list[tuple[str, xr.Dataset, str]] = []
        external_only_declarations: list[tuple[str, xr.Dataset, str]] = []

        if is_hybrid:
            for label, ds_3d, vname in (
                ("u", ds_u, resolved_u),
                ("v", ds_v, resolved_v),
                ("T", ds_t, resolved_t),
            ):
                ps_term = _extract_formula_terms_ps(ds_3d, vname, time_index=time_index)
                if ps_term is None:
                    continue
                declared_ps_entries.append((label, ds_3d, ps_term))
                if ps_term in ds_3d.data_vars or ps_term in ds_3d.coords:
                    declared_ps_to_extract.append((label, ds_3d, ps_term))
                elif ds_3d is ds_ps:
                    if ps_var is not None and ps_var != ps_term:
                        raise ValueError(
                            f"Requested surface pressure variable ps_var={ps_var!r} conflicts "
                            f"with CF hybrid-coordinate formula_terms declaration ps: {ps_term!r}"
                        )
                    raise ValueError(
                        f"CF hybrid-coordinate formula_terms for {label} declares surface "
                        f"pressure variable {ps_term!r}, which was not found in the "
                        f"surface-pressure dataset (available variables: {list(ds_ps.data_vars)})."
                    )
                else:
                    external_only_declarations.append((label, ds_3d, ps_term))

        def _discover_ps_var(ds_target: xr.Dataset) -> str:
            found = _find_var_name(
                ds_target,
                None,
                _PS_ALIASES,
                ("surface_air_pressure",),
                "surface pressure",
                exclude_predicate=lambda name, da: _is_mslp_variable(name, dict(da.attrs)),
            )
            if found is None:
                mslp_found = [
                    str(name)
                    for name, da in ds_target.data_vars.items()
                    if _is_mslp_variable(str(name), dict(da.attrs))
                ]
                if mslp_found:
                    raise ValueError(
                        f"Only mean sea-level pressure ({', '.join(mslp_found)}) was found; "
                        "true surface pressure (sp / ps) is required and MSLP cannot be "
                        "substituted."
                    )
                raise ValueError(
                    "True surface pressure (ps / sp) is required but was not found in the input "
                    f"dataset (available variables: {list(ds_target.data_vars)}). Pass ps_source "
                    "or ps_var to supply true surface pressure."
                )
            return found

        # Validate true surface pressure presence and reject mean sea-level pressure.
        resolved_ps: str
        if ps_var is not None:
            for lbl, ds_src, ps_term in declared_ps_entries:
                if ds_ps is ds_src and ps_var != ps_term:
                    raise ValueError(
                        f"Requested surface pressure variable ps_var={ps_var!r} conflicts with "
                        f"CF hybrid-coordinate formula_terms declaration ps: {ps_term!r} on {lbl}"
                    )
            if ps_var not in ds_ps.data_vars and ps_var not in ds_ps.coords:
                raise ValueError(
                    f"Requested surface pressure variable {ps_var!r} not found; "
                    f"available variables: {list(ds_ps.data_vars)}"
                )
            resolved_ps = ps_var
            for lbl, _, ps_term in external_only_declarations:
                if ps_term in ds_ps.data_vars or ps_term in ds_ps.coords:
                    declared_ps_to_extract.append((lbl, ds_ps, ps_term))
        elif declared_ps_entries:
            for lbl, _, ps_term in external_only_declarations:
                if ps_term not in ds_ps.data_vars and ps_term not in ds_ps.coords:
                    raise ValueError(
                        f"CF hybrid-coordinate formula_terms for {lbl} declares surface "
                        f"pressure variable {ps_term!r}, which was not found in the {lbl} "
                        f"dataset or the surface-pressure dataset "
                        f"(available variables: {list(ds_ps.data_vars)})."
                    )
                declared_ps_to_extract.append((lbl, ds_ps, ps_term))

            same_ds_terms = [
                ps_term for _, ds_src, ps_term in declared_ps_entries if ds_src is ds_ps
            ]
            if same_ds_terms:
                resolved_ps = same_ds_terms[0]
            else:
                unique_declared_names = list(
                    dict.fromkeys(ps_term for _, _, ps_term in declared_ps_entries)
                )
                present_in_ps = [
                    name
                    for name in unique_declared_names
                    if name in ds_ps.data_vars or name in ds_ps.coords
                ]
                if present_in_ps:
                    resolved_ps = present_in_ps[0]
                else:
                    resolved_ps = _discover_ps_var(ds_ps)
        else:
            resolved_ps = _discover_ps_var(ds_ps)

        # Preflight 3D atmospheric variables, coordinates, and hybrid coefficients.
        for ds_3d, vname_3d in ((ds_u, resolved_u), (ds_v, resolved_v), (ds_t, resolved_t)):
            if is_hybrid:
                _preflight_3d_hybrid_field(
                    ds_3d,
                    vname_3d,
                    time_index=time_index,
                    ap_var=ap_var,
                    a_var=a_var,
                    b_var=b_var,
                    p0_var=p0_var,
                    p0=p0,
                    budget=budget,
                    charged=charged,
                )
            else:
                _preflight_3d_pressure_field(
                    ds_3d,
                    vname_3d,
                    time_index=time_index,
                    budget=budget,
                    charged=charged,
                )

        # Preflight all declared and resolved surface-pressure fields before decoding any field.
        for ds_ps_target, ps_name_target in [
            *((ds_d, name) for _, ds_d, name in declared_ps_to_extract),
            (ds_ps, resolved_ps),
        ]:
            if _is_mslp_variable(ps_name_target, dict(ds_ps_target[ps_name_target].attrs)):
                raise ValueError(
                    f"Variable '{ps_name_target}' is mean sea-level pressure, not true surface "
                    "pressure. OpenLBM requires true surface pressure (sp / ps in Pa) so terrain "
                    "and sigma levels match the atmosphere."
                )
            _preflight_2d_field(
                ds_ps_target,
                ps_name_target,
                time_index=time_index,
                budget=budget,
                charged=charged,
            )

        # Resolve and preflight optional near-surface anchors before decoding any field.
        sfc_ds: xr.Dataset | None = None
        resolved_t2m: str | None = None
        resolved_u10: str | None = None
        resolved_v10: str | None = None
        if effective_use_surface_anchors:
            sfc_ds = ds_sfc if ds_sfc is not None else ds_ps
            resolved_3d_on_sfc: set[str] = set()
            if sfc_ds is ds_u:
                resolved_3d_on_sfc.add(resolved_u)
            if sfc_ds is ds_v:
                resolved_3d_on_sfc.add(resolved_v)
            if sfc_ds is ds_t:
                resolved_3d_on_sfc.add(resolved_t)

            resolved_t2m = _resolve_surface_anchor_var(
                sfc_ds,
                t2m_var,
                _T2M_ALIASES,
                ("air_temperature",),
                "2 m temperature",
                expected_height_m=2.0,
                excluded_names=resolved_3d_on_sfc,
                budget=budget,
                charged=charged,
            )
            resolved_u10 = _resolve_surface_anchor_var(
                sfc_ds,
                u10_var,
                _U10_ALIASES,
                ("eastward_wind",),
                "10 m zonal wind",
                expected_height_m=10.0,
                excluded_names=resolved_3d_on_sfc,
                budget=budget,
                charged=charged,
            )
            resolved_v10 = _resolve_surface_anchor_var(
                sfc_ds,
                v10_var,
                _V10_ALIASES,
                ("northward_wind",),
                "10 m meridional wind",
                expected_height_m=10.0,
                excluded_names=resolved_3d_on_sfc,
                budget=budget,
                charged=charged,
            )
            if resolved_t2m is None or resolved_u10 is None or resolved_v10 is None:
                missing_sfc = [
                    role
                    for role, val in (
                        ("2 m T (t2m)", resolved_t2m),
                        ("10 m u (u10)", resolved_u10),
                        ("10 m v (v10)", resolved_v10),
                    )
                    if val is None
                ]
                raise ValueError(
                    f"use_surface_anchors=True requires {', '.join(missing_sfc)}; "
                    "supply surface_source or explicit t2m_var/u10_var/v10_var."
                )
            _reject_grid_relative_wind(resolved_u10, dict(sfc_ds[resolved_u10].attrs))
            _reject_grid_relative_wind(resolved_v10, dict(sfc_ds[resolved_v10].attrs))

            for vname_sfc in (resolved_t2m, resolved_u10, resolved_v10):
                _preflight_2d_field(
                    sfc_ds,
                    vname_sfc,
                    time_index=time_index,
                    budget=budget,
                    charged=charged,
                )

        # Decode surface pressure(s) after whole-request preflight has succeeded.
        ps_cache: dict[
            tuple[int, str], tuple[np.ndarray, np.ndarray, np.ndarray, object | None]
        ] = {}
        declared_ps_records: list[_SurfacePressureRecord] = []
        for label, ds_d, ps_term in declared_ps_to_extract:
            arr_d, lat_d, lon_d, ts_d = _extract_validated_surface_pressure(
                ds_d,
                ps_term,
                time_index=time_index,
                cache=ps_cache,
                budget=budget,
                charged=charged,
            )
            declared_ps_records.append((label, ds_d, ps_term, arr_d, lat_d, lon_d, ts_d))

        if len(declared_ps_records) > 1:
            ref_lbl, ref_ds, ref_name, ref_arr, ref_lat, ref_lon, ref_ts = declared_ps_records[0]
            for lbl, ds_d, name, arr_d, lat_d, lon_d, ts_d in declared_ps_records[1:]:
                if ds_d is ref_ds and name == ref_name:
                    continue
                _assert_consistent_surface_pressure(
                    f"{ref_lbl} (formula_terms ps: {ref_name!r})",
                    ref_arr,
                    ref_lat,
                    ref_lon,
                    ref_ts,
                    f"{lbl} (formula_terms ps: {name!r})",
                    arr_d,
                    lat_d,
                    lon_d,
                    ts_d,
                )

        ps_src, lat_ps, lon_ps, ts_ps = _extract_validated_surface_pressure(
            ds_ps,
            resolved_ps,
            time_index=time_index,
            cache=ps_cache,
            budget=budget,
            charged=charged,
        )

        # Validate that the resolved surface pressure agrees with every declared CF source
        # (normalized Pa arrays, horizontal grid alignment, and timestamps).
        for lbl, ds_d, name, arr_d, lat_d, lon_d, ts_d in declared_ps_records:
            if ds_d is ds_ps and name == resolved_ps:
                continue
            _assert_consistent_surface_pressure(
                f"surface-pressure source ({resolved_ps!r})",
                ps_src,
                lat_ps,
                lon_ps,
                ts_ps,
                f"{lbl} (formula_terms ps: {name!r})",
                arr_d,
                lat_d,
                lon_d,
                ts_d,
            )

        if is_hybrid:
            ap_u, b_u, lat_u, lon_u, ts_u = _inspect_3d_hybrid_meta(
                ds_u,
                resolved_u,
                time_index=time_index,
                ap_var=ap_var,
                a_var=a_var,
                b_var=b_var,
                p0_var=p0_var,
                p0=p0,
                budget=budget,
                charged=charged,
            )
            ap_v, b_v, lat_v, lon_v, ts_v = _inspect_3d_hybrid_meta(
                ds_v,
                resolved_v,
                time_index=time_index,
                ap_var=ap_var,
                a_var=a_var,
                b_var=b_var,
                p0_var=p0_var,
                p0=p0,
                budget=budget,
                charged=charged,
            )
            ap_t, b_t, lat_t, lon_t, ts_t = _inspect_3d_hybrid_meta(
                ds_t,
                resolved_t,
                time_index=time_index,
                ap_var=ap_var,
                a_var=a_var,
                b_var=b_var,
                p0_var=p0_var,
                p0=p0,
                budget=budget,
                charged=charged,
            )
            if not (
                np.allclose(ap_u, ap_v)
                and np.allclose(ap_u, ap_t)
                and np.allclose(b_u, b_v)
                and np.allclose(b_u, b_t)
            ):
                raise ValueError("Hybrid level coefficients (ap/a, b) of u, v, and T must match")
            plev_u: np.ndarray | None = None
            src_nlev = ap_u.size
        else:
            plev_u, lat_u, lon_u, ts_u = _inspect_3d_pressure_meta(
                ds_u, resolved_u, time_index=time_index, budget=budget, charged=charged
            )
            plev_v, lat_v, lon_v, ts_v = _inspect_3d_pressure_meta(
                ds_v, resolved_v, time_index=time_index, budget=budget, charged=charged
            )
            plev_t, lat_t, lon_t, ts_t = _inspect_3d_pressure_meta(
                ds_t, resolved_t, time_index=time_index, budget=budget, charged=charged
            )
            if not (np.allclose(plev_u, plev_v) and np.allclose(plev_u, plev_t)):
                raise ValueError("Pressure levels of u, v, and T must match")
            ap_u = np.empty(0, dtype=np.float64)
            b_u = np.empty(0, dtype=np.float64)
            src_nlev = plev_u.size

        timestamps: list[tuple[str, object | None]] = [
            (f"'{resolved_u}'", ts_u),
            (f"'{resolved_v}'", ts_v),
            (f"'{resolved_t}'", ts_t),
            (f"'{resolved_ps}'", ts_ps),
        ]
        for lbl, ds_d, name, _, _, _, ts_d in declared_ps_records:
            if ds_d is ds_ps and name == resolved_ps:
                continue
            timestamps.append((f"{lbl} formula_terms '{name}'", ts_d))

        _assert_same_grid(lat_u, lon_u, lat_v, lon_v, f"'{resolved_v}'")
        _assert_same_grid(lat_u, lon_u, lat_t, lon_t, f"'{resolved_t}'")
        _assert_same_grid(lat_u, lon_u, lat_ps, lon_ps, f"'{resolved_ps}'")

        anchor_t: np.ndarray | None = None
        anchor_u: np.ndarray | None = None
        anchor_v: np.ndarray | None = None
        p_anchor_t: np.ndarray | None = None
        p_anchor_uv: np.ndarray | None = None

        if effective_use_surface_anchors:
            assert sfc_ds is not None  # noqa: S101
            assert resolved_t2m is not None  # noqa: S101
            assert resolved_u10 is not None  # noqa: S101
            assert resolved_v10 is not None  # noqa: S101
            anchor_t, lat_a, lon_a, ts_t2m = _extract_2d_field(
                sfc_ds,
                resolved_t2m,
                time_index=time_index,
                unit_converter=_convert_temperature_to_k,
                budget=budget,
                charged=charged,
            )
            anchor_u, lat_au, lon_au, ts_u10 = _extract_2d_field(
                sfc_ds,
                resolved_u10,
                time_index=time_index,
                unit_converter=_convert_wind_to_ms,
                budget=budget,
                charged=charged,
            )
            anchor_v, lat_av, lon_av, ts_v10 = _extract_2d_field(
                sfc_ds,
                resolved_v10,
                time_index=time_index,
                unit_converter=_convert_wind_to_ms,
                budget=budget,
                charged=charged,
            )
            timestamps.extend(
                [
                    (f"'{resolved_t2m}'", ts_t2m),
                    (f"'{resolved_u10}'", ts_u10),
                    (f"'{resolved_v10}'", ts_v10),
                ]
            )
            _assert_same_grid(lat_u, lon_u, lat_a, lon_a, f"'{resolved_t2m}'")
            _assert_same_grid(lat_u, lon_u, lat_au, lon_au, f"'{resolved_u10}'")
            _assert_same_grid(lat_u, lon_u, lat_av, lon_av, f"'{resolved_v10}'")
            if not np.all(np.isfinite(anchor_t)) or float(np.min(anchor_t)) <= 0.0:
                raise ValueError("2 m anchor temperature must be finite and strictly positive (K)")
            p_anchor_t = ps_src * np.exp(-GRAVITY * 2.0 / (RD_DRY * anchor_t))
            p_anchor_uv = ps_src * np.exp(-GRAVITY * 10.0 / (RD_DRY * anchor_t))

        _assert_same_timestamp(timestamps)

        if target_model is not None:
            target_truncation = int(target_model.truncation)
            target_sigma = target_model.sigma.copy()
            target_sigma_half = target_model.sigma_half.copy()
            target_lat = target_model.lat.copy()
            target_lon = target_model.lon.copy()
            target_scheme = target_model.vertical_scheme.name.lower()
            target_hdiff_mode = target_model.hdiff_momentum_mode.name.lower()
        else:
            with DryLBM(
                truncation=eff_truncation,
                nlev=eff_nlev,
                nlat=eff_nlat,
                nlon=eff_nlon,
                sigma=sigma_arr,
                sigma_half=sigma_half_arr,
                vertical_scheme=eff_vertical_scheme,
                hdiff_momentum_mode=eff_hdiff_mode,
            ) as template:
                target_truncation = int(template.truncation)
                target_sigma = template.sigma.copy()
                target_sigma_half = template.sigma_half.copy()
                target_lat = template.lat.copy()
                target_lon = template.lon.copy()
                target_scheme = template.vertical_scheme.name.lower()
                target_hdiff_mode = template.hdiff_momentum_mode.name.lower()

        if is_hybrid:
            bracket_plan = _build_hybrid_bracket_plan(ap_u, b_u, ps_src, target_sigma)
            p_3d_top = float(
                np.max(np.minimum(ap_u[0] + b_u[0] * ps_src, ap_u[-1] + b_u[-1] * ps_src))
            )
        else:
            assert plev_u is not None  # noqa: S101
            bracket_plan = _build_pressure_bracket_plan(plev_u, ps_src, target_sigma)
            p_3d_top = float(plev_u[0])

        def _extract_3d_var(
            ds_var: xr.Dataset,
            var_name: str,
            unit_converter: Callable[[np.ndarray, object | None, str], np.ndarray],
        ) -> np.ndarray:
            if is_hybrid:
                arr_3d, _, _, _, _, _ = _extract_3d_hybrid_field(
                    ds_var,
                    var_name,
                    time_index=time_index,
                    unit_converter=unit_converter,
                    ap_var=ap_var,
                    a_var=a_var,
                    b_var=b_var,
                    p0_var=p0_var,
                    p0=p0,
                    budget=budget,
                    charged=charged,
                )
                return arr_3d
            arr_3d, _, _, _, _ = _extract_3d_pressure_field(
                ds_var,
                var_name,
                time_index=time_index,
                unit_converter=unit_converter,
                budget=budget,
                charged=charged,
            )
            return arr_3d

        # Process u, v, and T sequentially using the shared vertical bracket plan,
        # releasing each full-resolution 3D input array as soon as vertical
        # interpolation finishes for that variable.
        u_in = _extract_3d_var(ds_u, resolved_u, _convert_wind_to_ms)
        u_sig, anchored_any = _apply_vertical_bracket_plan(
            bracket_plan,
            u_in,
            anchor_field=anchor_u,
            anchor_pressure_pa=p_anchor_uv,
        )
        del u_in
        u_native = _regrid_horizontal_to_gaussian_impl(
            u_sig, lat_u, lon_u, target_lat, target_lon, normalized=True
        )
        del u_sig

        v_in = _extract_3d_var(ds_v, resolved_v, _convert_wind_to_ms)
        v_sig, anchored_v = _apply_vertical_bracket_plan(
            bracket_plan,
            v_in,
            anchor_field=anchor_v,
            anchor_pressure_pa=p_anchor_uv,
        )
        del v_in
        anchored_any |= anchored_v
        del anchored_v
        v_native = _regrid_horizontal_to_gaussian_impl(
            v_sig, lat_u, lon_u, target_lat, target_lon, normalized=True
        )
        del v_sig

        t_in = _extract_3d_var(ds_t, resolved_t, _convert_temperature_to_k)
        t_sig, anchored_t = _apply_vertical_bracket_plan(
            bracket_plan,
            t_in,
            anchor_field=anchor_t,
            anchor_pressure_pa=p_anchor_t,
        )
        del t_in
        del bracket_plan
        anchored_any |= anchored_t
        del anchored_t
        t_native = _regrid_horizontal_to_gaussian_impl(
            t_sig, lat_u, lon_u, target_lat, target_lon, normalized=True
        )
        del t_sig

        ps_native = _regrid_horizontal_to_gaussian_impl(
            ps_src, lat_u, lon_u, target_lat, target_lon, normalized=True
        )

        anchor_pct_by_level = [
            100.0 * float(np.mean(anchored_any[k])) for k in range(target_sigma.size)
        ]

        # Enforce complete support (reject top extrapolation or unbracketed near-surface points).
        missing_reports: list[str] = []
        for name, arr in (("u", u_native), ("v", v_native), ("T", t_native), ("ps", ps_native)):
            n_bad = int(np.count_nonzero(~np.isfinite(arr)))
            if n_bad > 0:
                if arr.ndim == 3:
                    bad_levels = [
                        (
                            f"k={k} (sigma={target_sigma[k]:.4f}): "
                            f"{int(np.count_nonzero(~np.isfinite(arr[k])))}"
                        )
                        for k in range(arr.shape[0])
                        if not np.all(np.isfinite(arr[k]))
                    ]
                    missing_reports.append(
                        f"{name}: {n_bad} unsupported points [{', '.join(bad_levels[:5])}"
                        f"{', ...' if len(bad_levels) > 5 else ''}]"
                    )
                else:
                    missing_reports.append(f"{name}: {n_bad} unsupported points")

        if missing_reports:
            p_top_needed = float(np.min(target_sigma) * np.min(ps_src))
            hints: list[str] = []
            if p_top_needed < p_3d_top:
                hints.append(
                    f"top model pressure ({p_top_needed / 100.0:.2f} hPa) is above the highest "
                    f"input level ({p_3d_top / 100.0:.2f} hPa); top extrapolation is disallowed"
                )
            if not effective_use_surface_anchors:
                hints.append(
                    "underground pressure levels are not bridged without explicit near-surface "
                    "anchors; re-run with use_surface_anchors=True and "
                    "2 m T / 10 m u,v inputs"
                )
            hint_text = f" ({'; '.join(hints)})" if hints else ""
            raise ValueError(
                "Output basic state contains unsupported masked points: "
                f"{'; '.join(missing_reports)}{hint_text}"
            )

        vertical_coord_used = "hybrid" if is_hybrid else "pressure"
        total_anchored = int(np.count_nonzero(anchored_any))
        out_attrs: dict[str, Any] = {
            "truncation": target_truncation,
            "vertical_coord_type": "sigma",
            "vertical_scheme": target_scheme,
            "hdiff_momentum_mode": target_hdiff_mode,
            "reanalysis_vertical_coord": vertical_coord_used,
            "reanalysis_use_surface_anchors": int(effective_use_surface_anchors),
            "reanalysis_total_anchored": total_anchored,
            "reanalysis_anchor_pct_by_level": np.asarray(anchor_pct_by_level, dtype=np.float64),
        }
        out_fields = {"u": u_native, "v": v_native, "T": t_native, "ps": ps_native}
        ds_out = to_xarray(
            out_fields,
            sigma=target_sigma,
            sigma_half=target_sigma_half,
            lat=target_lat,
            lon=target_lon,
            attrs=out_attrs,
        )

        out_path_resolved: Path | None = None
        if output_path is not None:
            out_path_resolved = Path(output_path)
            write_netcdf(
                out_path_resolved,
                out_fields,
                sigma=target_sigma,
                sigma_half=target_sigma_half,
                lat=target_lat,
                lon=target_lon,
                attrs=out_attrs,
            )

        diagnostics: dict[str, Any] = {
            "output_path": out_path_resolved,
            "src_shape": (src_nlev, lat_u.size, lon_u.size),
            "dst_shape": (target_sigma.size, target_lat.size, target_lon.size),
            "target_sigma": target_sigma,
            "vertical_coord": vertical_coord_used,
            "use_surface_anchors": effective_use_surface_anchors,
            "anchor_pct_by_level": anchor_pct_by_level,
            "total_anchored": total_anchored,
        }
        return ds_out, diagnostics
    finally:
        for ds in to_close:
            ds.close()


@overload
def prepare_basic_state(
    source: DatasetOrPath | None = None,
    *,
    u_source: DatasetOrPath | None = None,
    v_source: DatasetOrPath | None = None,
    t_source: DatasetOrPath | None = None,
    ps_source: DatasetOrPath | None = None,
    surface_source: DatasetOrPath | None = None,
    target_model: DryLBM | None = None,
    truncation: int | None = None,
    nlev: int | None = None,
    nlat: int | None = None,
    nlon: int | None = None,
    sigma: np.ndarray | Sequence[float] | None = None,
    sigma_half: np.ndarray | Sequence[float] | None = None,
    vertical_scheme: str | VerticalScheme | None = None,
    hdiff_momentum_mode: str | HdiffMomentumMode | None = None,
    use_surface_anchors: bool | None = None,
    vertical_coord: Literal["auto", "pressure", "hybrid"] = "auto",
    output_path: str | os.PathLike[str] | None = None,
    time_index: int | None = None,
    u_var: str | None = None,
    v_var: str | None = None,
    t_var: str | None = None,
    ps_var: str | None = None,
    t2m_var: str | None = None,
    u10_var: str | None = None,
    v10_var: str | None = None,
    ap_var: str | None = None,
    a_var: str | None = None,
    b_var: str | None = None,
    p0_var: str | None = None,
    p0: float | None = None,
    max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
    return_diagnostics: Literal[False] = False,
) -> xr.Dataset: ...


@overload
def prepare_basic_state(
    source: DatasetOrPath | None = None,
    *,
    u_source: DatasetOrPath | None = None,
    v_source: DatasetOrPath | None = None,
    t_source: DatasetOrPath | None = None,
    ps_source: DatasetOrPath | None = None,
    surface_source: DatasetOrPath | None = None,
    target_model: DryLBM | None = None,
    truncation: int | None = None,
    nlev: int | None = None,
    nlat: int | None = None,
    nlon: int | None = None,
    sigma: np.ndarray | Sequence[float] | None = None,
    sigma_half: np.ndarray | Sequence[float] | None = None,
    vertical_scheme: str | VerticalScheme | None = None,
    hdiff_momentum_mode: str | HdiffMomentumMode | None = None,
    use_surface_anchors: bool | None = None,
    vertical_coord: Literal["auto", "pressure", "hybrid"] = "auto",
    output_path: str | os.PathLike[str] | None = None,
    time_index: int | None = None,
    u_var: str | None = None,
    v_var: str | None = None,
    t_var: str | None = None,
    ps_var: str | None = None,
    t2m_var: str | None = None,
    u10_var: str | None = None,
    v10_var: str | None = None,
    ap_var: str | None = None,
    a_var: str | None = None,
    b_var: str | None = None,
    p0_var: str | None = None,
    p0: float | None = None,
    max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
    return_diagnostics: Literal[True],
) -> tuple[xr.Dataset, dict[str, Any]]: ...


def prepare_basic_state(
    source: DatasetOrPath | None = None,
    *,
    u_source: DatasetOrPath | None = None,
    v_source: DatasetOrPath | None = None,
    t_source: DatasetOrPath | None = None,
    ps_source: DatasetOrPath | None = None,
    surface_source: DatasetOrPath | None = None,
    target_model: DryLBM | None = None,
    truncation: int | None = None,
    nlev: int | None = None,
    nlat: int | None = None,
    nlon: int | None = None,
    sigma: np.ndarray | Sequence[float] | None = None,
    sigma_half: np.ndarray | Sequence[float] | None = None,
    vertical_scheme: str | VerticalScheme | None = None,
    hdiff_momentum_mode: str | HdiffMomentumMode | None = None,
    use_surface_anchors: bool | None = None,
    vertical_coord: Literal["auto", "pressure", "hybrid"] = "auto",
    output_path: str | os.PathLike[str] | None = None,
    time_index: int | None = None,
    u_var: str | None = None,
    v_var: str | None = None,
    t_var: str | None = None,
    ps_var: str | None = None,
    t2m_var: str | None = None,
    u10_var: str | None = None,
    v10_var: str | None = None,
    ap_var: str | None = None,
    a_var: str | None = None,
    b_var: str | None = None,
    p0_var: str | None = None,
    p0: float | None = None,
    max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
    return_diagnostics: bool = False,
) -> xr.Dataset | tuple[xr.Dataset, dict[str, Any]]:
    """Prepare a pressure-level or hybrid-sigma-pressure basic state for :class:`~openlbm.DryLBM`.

    Accepts ``xarray.Dataset`` objects or NetCDF file paths, converts recognized
    CF units to SI, interpolates vertically in ``ln(p)`` using true surface
    pressure ``ps`` (rejecting mean sea-level pressure), and bilinearly regrids
    horizontally onto the target ``DryLBM`` Gaussian grid. Providing
    ``surface_source`` automatically enables 2 m / 10 m near-surface anchors
    unless ``use_surface_anchors=False`` is explicitly passed.

    Returns a native-sigma ``xarray.Dataset`` (with ``sigma``, ``sigma_half``,
    ``lat``, ``lon``, ``vertical_scheme``, ``hdiff_momentum_mode``, and
    reanalysis provenance/anchor-coverage metadata) that loads directly into
    :meth:`~openlbm.DryLBM.from_xarray` with zero warnings. Pass
    ``target_model`` to reuse an existing :class:`~openlbm.DryLBM` grid directly,
    or pass custom ``sigma``/``sigma_half``/``nlat``/``nlon`` grid parameters.
    Enforces a cumulative uncompressed byte limit of ``max_bytes`` (default
    :data:`~openlbm.io.DEFAULT_MAX_IO_BYTES`, 512 MiB; pass a higher integer or
    ``None`` to disable) and validates fixed-width numeric dtypes before reading
    data. If ``output_path`` is provided, also writes the prepared basic state to
    NetCDF4. When ``return_diagnostics=True``, returns ``(dataset, diagnostics)``.
    """
    ds_out, diagnostics = _prepare_basic_state_with_diagnostics(
        source,
        u_source=u_source,
        v_source=v_source,
        t_source=t_source,
        ps_source=ps_source,
        surface_source=surface_source,
        target_model=target_model,
        truncation=truncation,
        nlev=nlev,
        nlat=nlat,
        nlon=nlon,
        sigma=sigma,
        sigma_half=sigma_half,
        vertical_scheme=vertical_scheme,
        hdiff_momentum_mode=hdiff_momentum_mode,
        use_surface_anchors=use_surface_anchors,
        vertical_coord=vertical_coord,
        output_path=output_path,
        time_index=time_index,
        u_var=u_var,
        v_var=v_var,
        t_var=t_var,
        ps_var=ps_var,
        t2m_var=t2m_var,
        u10_var=u10_var,
        v10_var=v10_var,
        ap_var=ap_var,
        a_var=a_var,
        b_var=b_var,
        p0_var=p0_var,
        p0=p0,
        max_bytes=max_bytes,
    )
    if return_diagnostics:
        return ds_out, diagnostics
    return ds_out
