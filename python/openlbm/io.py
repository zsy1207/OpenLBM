"""NetCDF4 and GRIB2 I/O for OpenLBM basic states, forcings, and dry-LBM outputs.

Supports:
- NetCDF4 (``.nc``) via ``netCDF4`` (and optional ``xarray`` conversion helpers).
- GRIB2 (``.grib``, ``.grb``, ``.grib2``) via the official ``eccodes`` Python package.
"""

from __future__ import annotations

import importlib
import inspect
import math
import operator
import os
import re
import secrets
import stat
import sys
import warnings
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np


def _import_netcdf4() -> Any:
    """Import and return the ``netCDF4`` package, respecting module-level overrides."""
    err_msg = "netCDF4 is required for NetCDF I/O; install it with `python -m pip install netCDF4`."
    if "netCDF4" in globals():
        mod = globals()["netCDF4"]
        if mod is None:
            raise ImportError(err_msg)
        return mod
    try:
        mod = importlib.import_module("netCDF4")
    except ImportError as exc:
        raise ImportError(err_msg) from exc
    globals()["netCDF4"] = mod
    return mod


def _import_xarray(context: str = "to_xarray()") -> Any:
    """Import and return the ``xarray`` package, respecting module-level overrides."""
    err_msg = (
        f"xarray is required for {context}; install it with "
        "`python -m pip install 'openlbm[xarray]'` or `python -m pip install xarray`."
    )
    if "xr" in globals():
        mod = globals()["xr"]
        if mod is None:
            raise ImportError(err_msg)
        return mod
    try:
        mod = importlib.import_module("xarray")
    except ImportError as exc:
        raise ImportError(err_msg) from exc
    globals()["xr"] = mod
    return mod


def _get_optional_module(attr_name: str, module_name: str) -> Any:
    """Lazily import an optional dependency, returning ``None`` if unavailable or disabled."""
    if attr_name in globals():
        return globals()[attr_name]
    try:
        mod = importlib.import_module(module_name)
    except ImportError:
        return None
    globals()[attr_name] = mod
    return mod


def _loaded_xarray() -> Any:
    """Return the already-loaded ``xarray`` module without triggering an import."""
    if "xr" in globals():
        return globals()["xr"]
    return sys.modules.get("xarray")


def _loaded_netcdf4() -> Any:
    """Return the already-loaded ``netCDF4`` module without triggering an import."""
    if "netCDF4" in globals():
        return globals()["netCDF4"]
    return sys.modules.get("netCDF4")


# Default resource limits to prevent OOM DoS from untrusted NetCDF4/GRIB2 files
DEFAULT_MAX_IO_BYTES: int = 512 * 1024 * 1024  # 512 MiB
DEFAULT_MAX_GRIB_MESSAGES: int = 100_000


def _validate_positive_int_limit(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer or None, not bool")
    try:
        val = operator.index(value)
    except TypeError as exc:
        raise ValueError(
            f"{name} must be a positive integer or None, got {type(value).__name__}"
        ) from exc
    if val <= 0:
        raise ValueError(f"{name} must be a positive integer or None, got {val}")
    return val


def _validate_max_bytes(max_bytes: int | None) -> int | None:
    return _validate_positive_int_limit(max_bytes, "max_bytes")


def _validate_max_messages(max_messages: int | None) -> int | None:
    return _validate_positive_int_limit(max_messages, "max_messages")


_ALLOWED_NUMERIC_DTYPE_KINDS: tuple[str, ...] = ("b", "i", "u", "f")
_MISSING: Any = object()


def _is_xarray_object(obj: Any) -> bool:
    """Return True if ``obj`` is an xarray DataArray, Variable, or Dataset (no import)."""
    xr_mod = _loaded_xarray()
    if xr_mod is None:
        return False
    xr_types = tuple(
        cls
        for cls in (
            getattr(xr_mod, "DataArray", None),
            getattr(xr_mod, "Variable", None),
            getattr(xr_mod, "Dataset", None),
        )
        if isinstance(cls, type)
    )
    return bool(xr_types) and isinstance(obj, xr_types)


def _is_xarray_variable(obj: Any) -> bool:
    """Return True if ``obj`` is an ``xarray.Variable`` without importing xarray."""
    xr_mod = _loaded_xarray()
    if xr_mod is None:
        return False
    var_cls = getattr(xr_mod, "Variable", None)
    return isinstance(var_cls, type) and isinstance(obj, var_cls)


def _is_netcdf4_variable(obj: Any) -> bool:
    """Return True if ``obj`` is a ``netCDF4.Variable`` without importing netCDF4."""
    nc_mod = _loaded_netcdf4()
    if nc_mod is None:
        return False
    var_cls = getattr(nc_mod, "Variable", None)
    return isinstance(var_cls, type) and isinstance(obj, var_cls)


def _is_scipy_netcdf_variable(obj: Any) -> bool:
    """Return True if ``obj`` is a ``scipy.io.netcdf_variable`` without importing scipy."""
    for mod_name in ("scipy.io", "scipy.io._netcdf"):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            nc_var_cls = getattr(mod, "netcdf_variable", None)
            if nc_var_cls is not None and isinstance(obj, nc_var_cls):
                return True
    return False


def _extract_scipy_netcdf_dtype(var: Any, *, label: str) -> np.dtype[Any]:
    """Return the authoritative NumPy dtype of a ``scipy.io.netcdf_variable``.

    ``scipy.io.netcdf_variable`` exposes NetCDF3 file attributes as ordinary
    instance attributes in ``__dict__`` (including any user-defined ``datatype``
    or ``dtype`` attribute), so we inspect the underlying ndarray layout
    (``var.data.dtype``) rather than user-controlled attributes.
    """
    attrs = _get_static_attr(var, "_attributes")
    if isinstance(attrs, Mapping) and "data" in attrs:
        raise ValueError(
            f"{label} scipy netcdf_variable has a file attribute shadowing 'data'; "
            f"cannot establish authoritative dtype"
        )
    data = _get_static_attr(var, "data")
    if isinstance(data, np.ndarray):
        return data.dtype
    raise ValueError(
        f"{label} scipy netcdf_variable does not expose an authoritative ndarray layout"
    )


def _get_static_attr(obj: Any, attr: str) -> Any:
    """Read ``attr`` only if defined on ``obj`` or its class, never via ``__getattr__``."""
    if inspect.getattr_static(obj, attr, _MISSING) is _MISSING:
        return _MISSING
    try:
        return getattr(obj, attr)
    except AttributeError:
        return _MISSING


def _extract_backend_datatype(obj: Any, *, name: str | None = None) -> Any:
    """Return authoritative backend datatype metadata without materializing lazy arrays.

    Distinguishes authoritative backend schema (such as ``netCDF4.Variable.datatype``)
    from xarray user-defined ``attrs`` exposed via dynamic ``__getattr__``. For
    file-backed xarray arrays, inspects the underlying backend variable and fails
    closed with ``ValueError`` if a fixed-width layout cannot be established.
    """
    label = f"Variable '{name}'" if name is not None else "Variable"

    if _is_netcdf4_variable(obj):
        return obj.datatype

    if _is_scipy_netcdf_variable(obj):
        return _extract_scipy_netcdf_dtype(obj, label=label)

    if not _is_xarray_object(obj):
        static_dt = _get_static_attr(obj, "datatype")
        if static_dt is not _MISSING and static_dt is not None:
            return static_dt

    # xarray's DataArray.__getattr__ delegates unknown attributes (including
    # ``datatype``) to user-defined ``attrs``, and NetCDF4ArrayWrapper exposes
    # var.dtype (e.g. int32) for VLType variables rather than var.datatype.
    # Unwrap lazy array adapters without indexing to inspect the real backend
    # variable's schema.
    if _is_xarray_variable(obj):
        variable: Any = obj
    else:
        variable = _get_static_attr(obj, "variable")
        if variable is _MISSING:
            variable = None

    cur = _get_static_attr(variable, "_data") if variable is not None else _MISSING
    if cur is _MISSING:
        cur = None

    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))

        if _is_netcdf4_variable(cur):
            return cur.datatype

        if _is_scipy_netcdf_variable(cur):
            return _extract_scipy_netcdf_dtype(cur, label=label)

        if not _is_xarray_object(cur):
            cur_dt = _get_static_attr(cur, "datatype")
            if cur_dt is not _MISSING and cur_dt is not None:
                return cur_dt

        has_datastore = _get_static_attr(cur, "datastore") is not _MISSING
        has_manager = _get_static_attr(cur, "manager") is not _MISSING
        get_array = _get_static_attr(cur, "get_array")
        get_variable = _get_static_attr(cur, "get_variable")
        if has_datastore or has_manager or callable(get_array) or callable(get_variable):
            getter = (
                get_array
                if callable(get_array)
                else (get_variable if callable(get_variable) else None)
            )
            if getter is None:
                raise ValueError(
                    f"{label} is backed by {type(cur).__name__} whose backend schema "
                    f"cannot be inspected without materializing data"
                )
            try:
                backend_var = getter()
            except Exception as exc:
                raise ValueError(
                    f"{label} failed backend schema inspection via {type(cur).__name__}: {exc}"
                ) from exc

            if _is_netcdf4_variable(backend_var):
                return backend_var.datatype

            if _is_scipy_netcdf_variable(backend_var):
                return _extract_scipy_netcdf_dtype(backend_var, label=label)

            backend_dt = _get_static_attr(backend_var, "datatype")
            if backend_dt is not _MISSING and backend_dt is not None:
                return backend_dt

            backend_dtype = _get_static_attr(backend_var, "dtype")
            if backend_dtype is not _MISSING and backend_dtype is not None:
                return backend_dtype

            backend_data = _get_static_attr(backend_var, "data")
            if backend_data is not _MISSING and backend_data is not None:
                data_dtype = _get_static_attr(backend_data, "dtype")
                if data_dtype is not _MISSING and data_dtype is not None:
                    return data_dtype

            raise ValueError(
                f"{label} backend variable {type(backend_var).__name__} does not expose "
                f"an authoritative datatype or dtype"
            )

        next_cur = _get_static_attr(cur, "array")
        cur = None if next_cur is _MISSING else next_cur

    return None


def _has_numeric_dtype(obj: Any) -> bool:
    """Return True if ``obj`` passes :func:`_validate_numeric_dtype`."""
    try:
        _validate_numeric_dtype(obj, name="<coord>")
    except ValueError:
        return False
    return True


def _resolve_numeric_np_dtype(dtype_candidate: Any, *, name: str) -> np.dtype[Any]:
    """Validate a single dtype candidate as fixed-width numeric and return ``np.dtype``."""
    if dtype_candidate is str:
        raise ValueError(
            f"Variable '{name}' has unsupported non-numeric variable-length string dtype {str!r}"
        )

    nc_mod = _loaded_netcdf4()
    if nc_mod is not None:
        vl_type = getattr(nc_mod, "VLType", None)
        if vl_type is not None and isinstance(dtype_candidate, vl_type):
            raise ValueError(
                f"Variable '{name}' has unsupported variable-length NetCDF4 datatype "
                f"{dtype_candidate!r}"
            )
        compound_type = getattr(nc_mod, "CompoundType", None)
        if compound_type is not None and isinstance(dtype_candidate, compound_type):
            raise ValueError(
                f"Variable '{name}' has unsupported compound NetCDF4 datatype {dtype_candidate!r}"
            )
        enum_type = getattr(nc_mod, "EnumType", None)
        if enum_type is not None and isinstance(dtype_candidate, enum_type):
            dtype_candidate = getattr(dtype_candidate, "dtype", None)

    try:
        resolved = np.dtype(dtype_candidate)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Variable '{name}' has unsupported non-numeric dtype {dtype_candidate!r}"
        ) from exc

    if resolved.kind not in _ALLOWED_NUMERIC_DTYPE_KINDS:
        raise ValueError(
            f"Variable '{name}' has unsupported non-numeric dtype {resolved!r} "
            f"(kind={resolved.kind!r}); expected boolean, integer, or real floating-point"
        )

    return resolved


def _validate_numeric_dtype(obj: Any, *, name: str) -> int:
    """Validate that ``obj`` has a fixed-width numeric dtype and return budgeted itemsize.

    Rejects variable-length, compound, string, bytes, complex, datetime,
    timedelta, object, and void dtypes before any data is materialized.
    Returns ``max(8, dtype.itemsize)`` bytes per element.
    """
    datatype = _extract_backend_datatype(obj, name=name)
    raw_dtype_attr = _MISSING if _is_scipy_netcdf_variable(obj) else _get_static_attr(obj, "dtype")
    raw_dtype = None if raw_dtype_attr is _MISSING else raw_dtype_attr

    if raw_dtype is None and datatype is None:
        return 8

    element_bytes = 8
    if datatype is not None:
        resolved_backend = _resolve_numeric_np_dtype(datatype, name=name)
        element_bytes = max(element_bytes, int(resolved_backend.itemsize))
    if raw_dtype is not None:
        resolved_raw = _resolve_numeric_np_dtype(raw_dtype, name=name)
        element_bytes = max(element_bytes, int(resolved_raw.itemsize))

    return element_bytes


def _validate_time_coord_backend_dtype(obj: Any, *, name: str) -> int:
    """Validate backend storage of a non-numeric time coordinate without materializing data.

    For file-backed lazy time coordinates (``datetime64``, ``timedelta64``, or
    ``object``/``cftime``), ensures the underlying backend variable uses fixed-width
    numeric storage (such as ``float64`` or ``int64``) and fails closed with
    ``ValueError`` on ``S1``, ``str``, ``VLType``, ``CompoundType``, or uninspectable
    backends. Returns ``max(8, backend_dtype.itemsize)`` for valid file-backed
    coordinates, or ``8`` for in-memory arrays where no backend datatype is present.
    """
    datatype = _extract_backend_datatype(obj, name=name)
    if datatype is None:
        return 8
    resolved_backend = _resolve_numeric_np_dtype(datatype, name=name)
    return max(8, int(resolved_backend.itemsize))


def _checked_var_bytes(
    obj: Any,
    shape: tuple[int, ...],
    *,
    name: str,
    max_bytes: int | None,
    element_bytes: int | None = None,
) -> int:
    """Validate numeric dtype and compute budgeted byte size of ``shape``."""
    resolved_element_bytes = (
        element_bytes
        if element_bytes is not None
        else (_validate_numeric_dtype(obj, name=name) if obj is not None else 8)
    )
    nelem = 1
    for dim in shape:
        d = int(dim)
        if d < 0:
            raise ValueError(f"Variable '{name}' has negative dimension {d} in shape {shape}")
        nelem *= d
    nbytes = nelem * resolved_element_bytes
    if max_bytes is not None and nbytes > max_bytes:
        unit_desc = (
            "as float64"
            if resolved_element_bytes == 8
            else f"at {resolved_element_bytes} bytes/element"
        )
        raise ValueError(
            f"Variable '{name}' with shape {shape} requires {nbytes} bytes "
            f"({nbytes / (1024**2):.2f} MiB) {unit_desc}, exceeding max_bytes={max_bytes} "
            f"({max_bytes / (1024**2):.2f} MiB)"
        )
    return nbytes


# Standard dry-LBM variable metadata
# Optional historical diagnostics, not required prognostic model fields.
_DRY_DIAGNOSTIC_FIELDS = frozenset({"psi", "chi", "W", "Z"})

FIELD_META: dict[str, dict[str, Any]] = {
    "u": {
        "long_name": "zonal wind",
        "standard_name": "eastward_wind",
        "units": "m s-1",
        "ndim": 3,
        "grib2": (0, 2, 2),  # discipline, parameterCategory, parameterNumber
    },
    "v": {
        "long_name": "meridional wind",
        "standard_name": "northward_wind",
        "units": "m s-1",
        "ndim": 3,
        "grib2": (0, 2, 3),
    },
    "T": {
        "long_name": "temperature",
        "standard_name": "air_temperature",
        "units": "K",
        "ndim": 3,
        "grib2": (0, 0, 0),
    },
    "vor": {
        "long_name": "relative vorticity",
        "standard_name": "atmosphere_relative_vorticity",
        "units": "s-1",
        "ndim": 3,
        "grib2": (0, 2, 12),
    },
    "div": {
        "long_name": "horizontal divergence",
        "standard_name": "divergence_of_wind",
        "units": "s-1",
        "ndim": 3,
        "grib2": (0, 2, 13),
    },
    "ps": {
        "long_name": "surface pressure",
        "standard_name": "surface_air_pressure",
        "units": "Pa",
        "ndim": 2,
        "grib2": (0, 3, 0),
    },
    "lnps": {
        "long_name": "logarithm of surface pressure",
        "units": "1",
        "ndim": 2,
        "grib2": (0, 3, 193),
    },
    "psi": {
        "long_name": "historical dry streamfunction perturbation",
        "units": "m2 s-1",
        "ndim": 3,
        "grib2": (0, 2, 4),
    },
    "chi": {
        "long_name": "historical dry velocity potential perturbation",
        "units": "m2 s-1",
        "ndim": 3,
        "grib2": (0, 2, 5),
    },
    "W": {
        "long_name": "historical dry full-level pressure velocity perturbation",
        "units": "Pa s-1",
        "ndim": 3,
        "grib2": (0, 2, 8),
    },
    "Z": {
        "long_name": "historical dry geopotential height perturbation",
        "units": "m",
        "ndim": 3,
        "grib2": (0, 3, 9),
    },
    "forcing_vor": {
        "long_name": "vorticity forcing",
        "units": "s-2",
        "ndim": 3,
        "grib2": (0, 2, 192),
    },
    "forcing_div": {
        "long_name": "divergence forcing",
        "units": "s-2",
        "ndim": 3,
        "grib2": (0, 2, 193),
    },
    "forcing_T": {
        "long_name": "diabatic heating / temperature forcing",
        "units": "K s-1",
        "ndim": 3,
        "grib2": (0, 0, 192),
    },
    "forcing_ps": {
        "long_name": "surface pressure tendency forcing",
        "units": "Pa s-1",
        "ndim": 2,
        "grib2": (0, 3, 192),
    },
}

_GRIB2_TRIPLET_TO_NAME: dict[tuple[int, int, int], str] = {
    meta["grib2"]: name for name, meta in FIELD_META.items()
}

# Parameter numbers from 192 on are defined by each centre. OpenLBM writes its own ones with the
# centre of the ecCodes sample (98); NCEP (7), for example, uses 0/3/192 for sea-level pressure.
_GRIB2_LOCAL_USE = 192
_GRIB2_CENTRE = 98

_GRIB_SHORTNAME_TO_NAME: dict[str, str] = {
    "u": "u",
    "v": "v",
    "t": "T",
    "vo": "vor",
    "d": "div",
    "sp": "ps",
    "pres": "ps",
}

# Centralized case-insensitive alias tables (canonical name first, followed by
# common CF-1.8 and reanalysis variable names).
BASIC_STATE_ALIASES: dict[str, tuple[str, ...]] = {
    "u": (
        "u",
        "ua",
        "uwind",
        "uwnd",
        "u_wind",
        "u_component_of_wind",
        "eastward_wind",
        "zonal_wind",
    ),
    "v": (
        "v",
        "va",
        "vwind",
        "vwnd",
        "v_wind",
        "v_component_of_wind",
        "northward_wind",
        "meridional_wind",
    ),
    "T": (
        "T",
        "ta",
        "temp",
        "temperature",
        "air_temperature",
    ),
    "ps": (
        "ps",
        "sp",
        "pres",
        "psfc",
        "surface_pressure",
        "surface_air_pressure",
    ),
}

STATE_ALIASES: dict[str, tuple[str, ...]] = {
    **BASIC_STATE_ALIASES,
    "vor": (
        "vor",
        "vo",
        "vort",
        "vorticity",
        "relative_vorticity",
        "atmosphere_relative_vorticity",
        "atmosphere_upward_relative_vorticity",
    ),
    "div": (
        "div",
        "d",
        "divergence",
        "horizontal_divergence",
        "divergence_of_wind",
    ),
}

FORCING_ALIASES: dict[str, tuple[str, ...]] = {
    "forcing_vor": (
        "forcing_vor",
        "f_vor",
        "vor_forcing",
        "vorticity_forcing",
        "vorticity_tendency",
        "tendency_of_atmosphere_relative_vorticity",
    ),
    "forcing_div": (
        "forcing_div",
        "f_div",
        "div_forcing",
        "divergence_forcing",
        "divergence_tendency",
        "tendency_of_divergence_of_wind",
    ),
    "forcing_T": (
        "forcing_T",
        "heating",
        "diabatic_heating",
        "heating_rate",
        "diabatic_heating_rate",
        "f_t",
        "t_forcing",
        "temp_forcing",
        "temperature_forcing",
        "temperature_tendency",
        "tendency_of_air_temperature",
        "tendency_of_air_temperature_due_to_diabatic_heating",
    ),
    "forcing_ps": (
        "forcing_ps",
        "f_ps",
        "ps_forcing",
        "surface_pressure_forcing",
        "surface_pressure_tendency",
        "tendency_of_surface_air_pressure",
    ),
}

# Short/ambiguous forcing aliases (such as ``q``/``Q``, which commonly denote
# specific humidity in reanalysis datasets whose attributes may be stripped)
# that require positive, unambiguous CF tendency ``standard_name`` and/or SI
# tendency ``units`` matching the target role before resolving.
METADATA_REQUIRED_FORCING_ALIASES: dict[str, tuple[str, ...]] = {
    "forcing_T": ("q", "q1"),
}

_LEGACY_BARE_FORCING_NAMES: dict[str, str] = {
    "t": "forcing_T",
    "vor": "forcing_vor",
    "div": "forcing_div",
    "ps": "forcing_ps",
}

_STANDARD_NAME_TO_FIELD: dict[str, str] = {
    meta["standard_name"].strip().lower(): name
    for name, meta in FIELD_META.items()
    if "standard_name" in meta
}
# Current CF name; ``atmosphere_relative_vorticity`` is its alias.
_STANDARD_NAME_TO_FIELD["atmosphere_upward_relative_vorticity"] = "vor"

# Compatible CF-1.8 standard_name and SI unit specifications per canonical role.
# When a variable carries CF ``standard_name`` and/or ``units`` attributes,
# ``resolve_fields`` rejects matches whose metadata contradicts the target role
# (e.g. specific humidity ``q`` in ``kg kg-1`` or state ``air_temperature`` in
# ``K`` must never be inferred as a ``K s-1`` temperature tendency).
_ROLE_CF_SPECS: dict[str, dict[str, Any]] = {
    "u": {
        "standard_names": frozenset({"eastward_wind"}),
        "standard_name_prefixes": (),
        "units": frozenset(
            {
                "m s-1",
                "m/s",
                "m s^-1",
                "m sec-1",
                "m/sec",
                "meter s-1",
                "meters s-1",
                "metre s-1",
                "metres s-1",
                "meter/s",
                "meters/s",
                "metre/s",
                "metres/s",
            }
        ),
        "expected_units": "m s-1",
    },
    "v": {
        "standard_names": frozenset({"northward_wind"}),
        "standard_name_prefixes": (),
        "units": frozenset(
            {
                "m s-1",
                "m/s",
                "m s^-1",
                "m sec-1",
                "m/sec",
                "meter s-1",
                "meters s-1",
                "metre s-1",
                "metres s-1",
                "meter/s",
                "meters/s",
                "metre/s",
                "metres/s",
            }
        ),
        "expected_units": "m s-1",
    },
    "T": {
        "standard_names": frozenset({"air_temperature"}),
        "standard_name_prefixes": (),
        "units": frozenset({"k", "kelvin", "kelvins", "degk"}),
        "expected_units": "K",
    },
    "ps": {
        "standard_names": frozenset({"surface_air_pressure"}),
        "standard_name_prefixes": (),
        "units": frozenset({"pa", "pascal", "pascals", "n m-2", "n/m2", "n m^-2"}),
        "expected_units": "Pa",
    },
    "vor": {
        "standard_names": frozenset(
            {
                "atmosphere_relative_vorticity",
                "atmosphere_upward_relative_vorticity",
            }
        ),
        "standard_name_prefixes": (),
        "units": frozenset(
            {
                "s-1",
                "s^-1",
                "1/s",
                "1 s-1",
                "1 s^-1",
                "sec-1",
                "sec^-1",
                "second-1",
                "second^-1",
            }
        ),
        "expected_units": "s-1",
    },
    "div": {
        "standard_names": frozenset({"divergence_of_wind"}),
        "standard_name_prefixes": (),
        "units": frozenset(
            {
                "s-1",
                "s^-1",
                "1/s",
                "1 s-1",
                "1 s^-1",
                "sec-1",
                "sec^-1",
                "second-1",
                "second^-1",
            }
        ),
        "expected_units": "s-1",
    },
    "forcing_vor": {
        "standard_names": frozenset(
            {
                "tendency_of_atmosphere_relative_vorticity",
                "tendency_of_relative_vorticity",
            }
        ),
        "standard_name_prefixes": (
            "tendency_of_atmosphere_relative_vorticity_",
            "tendency_of_relative_vorticity_",
        ),
        "units": frozenset(
            {
                "s-2",
                "s^-2",
                "1/s2",
                "1/s^2",
                "1 s-2",
                "1 s^-2",
                "sec-2",
                "sec^-2",
                "second-2",
                "second^-2",
            }
        ),
        "expected_units": "s-2",
    },
    "forcing_div": {
        "standard_names": frozenset(
            {
                "tendency_of_divergence_of_wind",
                "tendency_of_horizontal_divergence",
            }
        ),
        "standard_name_prefixes": (
            "tendency_of_divergence_of_wind_",
            "tendency_of_horizontal_divergence_",
        ),
        "units": frozenset(
            {
                "s-2",
                "s^-2",
                "1/s2",
                "1/s^2",
                "1 s-2",
                "1 s^-2",
                "sec-2",
                "sec^-2",
                "second-2",
                "second^-2",
            }
        ),
        "expected_units": "s-2",
    },
    "forcing_T": {
        "standard_names": frozenset(
            {
                "tendency_of_air_temperature",
                "tendency_of_air_temperature_due_to_diabatic_heating",
            }
        ),
        "standard_name_prefixes": ("tendency_of_air_temperature_",),
        "units": frozenset(
            {
                "k s-1",
                "k/s",
                "k s^-1",
                "k sec-1",
                "k/sec",
                "kelvin s-1",
                "kelvin/s",
                "kelvin s^-1",
                "kelvins s-1",
                "kelvins/s",
                "degk s-1",
                "degk/s",
                "degk s^-1",
            }
        ),
        "expected_units": "K s-1",
    },
    "forcing_ps": {
        "standard_names": frozenset({"tendency_of_surface_air_pressure"}),
        "standard_name_prefixes": ("tendency_of_surface_air_pressure_",),
        "units": frozenset(
            {
                "pa s-1",
                "pa/s",
                "pa s^-1",
                "pa sec-1",
                "pa/sec",
                "pascal s-1",
                "pascal/s",
                "pascals s-1",
                "pascals/s",
            }
        ),
        "expected_units": "Pa s-1",
    },
}


def _decode_str_attr(value: Any) -> str | None:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        s = value.strip()
        return s if s else None
    return None


def _normalize_unit(raw: str) -> str:
    """Normalize whitespace and common UDUNITS separator/exponent variants."""
    s = re.sub(r"\s+", " ", raw.strip())
    s = re.sub(r"\s*/\s*", "/", s)
    s = re.sub(r"\s*\*\*\s*", "^", s)
    s = re.sub(r"\s*\^\s*", "^", s)
    s = re.sub(r"\s*\*\s*", " ", s)
    s = s.replace(".", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s.lower()


# Units understood by ``_parse_unit``: name -> (SI base unit, exponent of seconds, factor).
_UNIT_BASES: dict[str, tuple[str, int, float]] = {
    **dict.fromkeys(
        (
            "k",
            "kelvin",
            "kelvins",
            "degk",
            "deg_k",
            "degreek",
            "degree_k",
            "degree_kelvin",
            "degreesk",
            "degrees_k",
            "degrees_kelvin",
            "\N{DEGREE SIGN}k",
        ),
        ("K", 0, 1.0),
    ),
    **dict.fromkeys(("pa", "pascal", "pascals"), ("Pa", 0, 1.0)),
    **dict.fromkeys(
        ("hpa", "hectopascal", "hectopascals", "mb", "mbar", "millibar", "millibars"),
        ("Pa", 0, 100.0),
    ),
    **dict.fromkeys(("kpa", "kilopascal", "kilopascals"), ("Pa", 0, 1000.0)),
    **dict.fromkeys(("m", "meter", "meters", "metre", "metres"), ("m", 0, 1.0)),
    **dict.fromkeys(("km", "kilometer", "kilometers", "kilometre", "kilometres"), ("m", 0, 1000.0)),
    **dict.fromkeys(("s", "sec", "secs", "second", "seconds"), ("", 1, 1.0)),
    **dict.fromkeys(("min", "mins", "minute", "minutes"), ("", 1, 60.0)),
    **dict.fromkeys(("h", "hr", "hrs", "hour", "hours"), ("", 1, 3600.0)),
    **dict.fromkeys(("d", "day", "days"), ("", 1, 86400.0)),
    **dict.fromkeys(("hz", "hertz"), ("", -1, 1.0)),
    **dict.fromkeys(("rad", "radian", "radians"), ("", 0, 1.0)),
    **dict.fromkeys(("kt", "kts", "knot", "knots"), ("m", -1, 1852.0 / 3600.0)),
}
_CELSIUS_UNITS = frozenset(
    {
        "c",
        "degc",
        "deg_c",
        "celsius",
        "degreec",
        "degreesc",
        "degree_c",
        "degrees_c",
        "degree_celsius",
        "degrees_celsius",
        "\N{DEGREE SIGN}c",
    }
)
_PASCAL_PRODUCTS = frozenset(
    {"n m-2", "n/m2", "newton m-2", "newtons m-2", "kg m-1 s-2", "kg/m/s2"}
)
_DIMENSIONLESS_UNITS = frozenset(
    {"-", "~", "none", "dimensionless", "unitless", "numeric", "ln(pa)", "log(pa)"}
)
_SUPERSCRIPTS = str.maketrans("\N{SUPERSCRIPT MINUS}\N{SUPERSCRIPT ONE}\N{SUPERSCRIPT TWO}", "-12")
_UNIT_NUMBER = r"[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?"
_UNIT_TOKEN = re.compile(
    rf"(?:(?P<number>{_UNIT_NUMBER})|(?P<name>[a-z_\N{{DEGREE SIGN}}]+))"
    r"(?:\^?(?P<exponent>[+-]?[0-9]+))?"
)


def _parse_unit(raw: str) -> tuple[str, float, float] | None:
    """Return ``(si_unit, factor, offset)`` with ``SI = factor * value + offset``.

    Covers temperature, pressure, wind speed, inverse time and their tendencies.
    Returns ``None`` for any other unit, and for scaled Celsius temperatures such as
    ``0.1 degC``, whose zero point is ambiguous.
    """
    text = raw.strip().lower().replace("**", "^").replace("\N{MIDDLE DOT}", ".")
    text = re.sub(r"\s*\^\s*", "^", text.translate(_SUPERSCRIPTS))
    text = re.sub(r"\^[{(]([+-]?\d+)[)}]", r"^\1", text)
    text = re.sub(r"^\(([^()]*)\)$", r"\1", text)
    text = re.sub(r"\s*\bper\b\s*", "/", text)
    text = re.sub(r"\bdeg(ree|rees)?\s+(c|celsius)\b", "degc", text)
    text = re.sub(r"\bdeg(ree|rees)?\s+(k|kelvin)\b", "k", text)
    if text in _CELSIUS_UNITS:
        return "K", 1.0, 273.15
    if text.replace("^", "") in _PASCAL_PRODUCTS:
        return "Pa", 1.0, 0.0
    if text in _DIMENSIONLESS_UNITS:
        return "1", 1.0, 0.0
    if text.startswith("/"):
        text = "1" + text

    factor = 1.0
    seconds = 0
    bases: list[str] = []
    has_celsius = False
    # Factors are separated by blanks, dots or "*"; "/" divides by the next factor only.
    sign = 1
    pos = 0
    while pos < len(text):
        match = _UNIT_TOKEN.match(text, pos)
        if match is None:
            return None
        exponent = sign * int(match["exponent"] or 1)
        if abs(exponent) > 9:
            return None
        if match["number"] is not None:
            number = float(match["number"])
            if number <= 0.0:
                return None
            factor *= number**exponent
        else:
            name = match["name"]
            # A temperature tendency per degree Celsius equals one per kelvin.
            is_celsius = name in _CELSIUS_UNITS
            has_celsius |= is_celsius
            base = ("K", 0, 1.0) if is_celsius else _UNIT_BASES.get(name)
            if base is None:
                return None
            if base[0]:
                if exponent != 1:
                    return None
                bases.append(base[0])
            seconds += exponent * base[1]
            factor *= base[2] ** exponent
        pos = match.end()
        if pos == len(text):
            break
        separator = re.compile(r"\s*[/*.]\s*|\s+").match(text, pos)
        if separator is None or separator.end() == len(text):
            return None
        sign = -1 if "/" in separator[0] else 1
        pos = separator.end()

    if has_celsius and seconds == 0:
        return None
    if len(bases) > 1 or not np.isfinite(factor) or factor <= 0.0:
        return None
    parts = [*bases, *([] if seconds == 0 else ["s" if seconds == 1 else f"s{seconds}"])]
    return " ".join(parts) or "1", factor, 0.0


def _is_si_unit(raw: str, si_unit: str) -> bool:
    """Return True if ``raw`` is another spelling of ``si_unit``."""
    return _parse_unit(raw) == (si_unit, 1.0, 0.0)


def _known_role(name: str, attrs: Mapping[str, Any]) -> str | None:
    """Return the dry-LBM quantity a variable holds, from its standard_name or its name."""
    raw_std = _decode_str_attr(attrs.get("standard_name"))
    if raw_std is not None:
        std_key = raw_std.lower()
        role = _STANDARD_NAME_TO_FIELD.get(std_key)
        if role is not None:
            return role
        return next((r for r in _ROLE_CF_SPECS if _matches_role_standard_name(r, std_key)), None)
    if name in FIELD_META:
        return name
    key = name.lower()
    for table in (BASIC_STATE_ALIASES, FORCING_ALIASES):
        for role, aliases in table.items():
            if key in (alias.lower() for alias in aliases):
                return role
    return None


def _is_difference(attrs: Mapping[str, Any]) -> bool:
    """Return True if CF metadata marks a temperature difference or spread."""
    units_metadata = (_decode_str_attr(attrs.get("units_metadata")) or "").lower()
    cell_methods = (_decode_str_attr(attrs.get("cell_methods")) or "").lower()
    # CF writes "dimension: method (comment)".
    cell_methods = re.sub(r"\([^)]*\)", "", cell_methods)
    return "difference" in units_metadata or bool(
        re.search(r":\s*(standard_deviation|range)\b", cell_methods)
    )


def _contradicts_field(name: str, attrs: Mapping[str, Any]) -> bool:
    """Return True if ``standard_name`` names another quantity than field ``name``."""
    raw_std = _decode_str_attr(attrs.get("standard_name"))
    if raw_std is None or name not in FIELD_META:
        return False
    std_key = raw_std.lower()
    if name in _ROLE_CF_SPECS:
        return not _matches_role_standard_name(name, std_key)
    return "standard_name" in FIELD_META[name] and _STANDARD_NAME_TO_FIELD.get(std_key) != name


def _convert_single_field_to_si(
    value: Any,
    attrs: Mapping[str, Any],
    role: str,
    *,
    scale_only: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Convert a single field array and its attribute dict to the SI units of ``role``."""
    out_attrs = dict(attrs)
    raw_units = _decode_str_attr(out_attrs.get("units"))
    if raw_units is None or role not in FIELD_META:
        return value, out_attrs
    si_unit = FIELD_META[role]["units"]
    if role in _ROLE_CF_SPECS and _units_match_role(role, raw_units):
        out_attrs["units"] = si_unit
        return value, out_attrs
    parsed = _parse_unit(raw_units)
    if parsed is None or parsed[0] != si_unit:
        return value, out_attrs
    _, factor, offset = parsed
    if scale_only or _is_difference(out_attrs):
        offset = 0.0
    out_val = value
    if (factor, offset) != (1.0, 0.0):
        if np.ma.isMaskedArray(value):
            out_val = np.ma.asarray(value, dtype=np.float64) * factor + offset
        else:
            out_val = np.asarray(value, dtype=np.float64) * factor + offset
    out_attrs["units"] = si_unit
    return out_val, out_attrs


def convert_fields_to_si(
    fields: Mapping[str, np.ndarray],
    var_attrs: Mapping[str, Mapping[str, Any]] | None,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Convert basic-state, response and forcing fields to the SI units of ``FIELD_META``.

    A field is converted when its name or ``standard_name`` identifies a known quantity
    and its ``units`` can be converted (e.g. ``degC``, ``hPa``, ``K day-1``). All other
    fields keep their values and their own ``units``. ``degC`` is taken as an absolute
    temperature unless ``units_metadata`` or ``cell_methods`` mark a difference or spread.
    Returns new ``(fields, var_attrs)``.
    """
    out_fields = dict(fields)
    out_attrs = {name: dict(attrs) for name, attrs in (var_attrs or {}).items()}
    for name, attrs in list(out_attrs.items()):
        if name not in out_fields:
            continue
        role = _known_role(name, attrs)
        if role is None:
            continue
        out_fields[name], out_attrs[name] = _convert_single_field_to_si(
            out_fields[name], attrs, role
        )
    return out_fields, out_attrs


def _convert_resolved_fields_to_si(
    fields: Mapping[str, np.ndarray],
    var_attrs: Mapping[str, Mapping[str, Any]] | None,
    resolved: Mapping[str, str | None],
    *,
    scale_only: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Convert selected fields to SI using their resolved canonical roles."""
    out_fields = dict(fields)
    out_attrs = {name: dict(attrs) for name, attrs in (var_attrs or {}).items()}
    for role, src_name in resolved.items():
        if src_name is None or src_name not in out_fields:
            continue
        attrs = out_attrs.get(src_name)
        if not attrs:
            continue
        out_fields[src_name], out_attrs[src_name] = _convert_single_field_to_si(
            out_fields[src_name], attrs, role, scale_only=scale_only
        )
    return out_fields, out_attrs


def _matches_role_standard_name(role: str, std_key: str) -> bool:
    spec = _ROLE_CF_SPECS.get(role)
    if spec is None:
        return False
    if std_key in spec["standard_names"]:
        return True
    return any(std_key.startswith(prefix) for prefix in spec["standard_name_prefixes"])


_GRID_RELATIVE_WIND_STANDARD_NAMES: dict[str, tuple[str, str]] = {
    "x_wind": ("u", "eastward_wind"),
    "y_wind": ("v", "northward_wind"),
}


def _grid_relative_wind_reason(std_key: str) -> str:
    """Return a rotate/regrid diagnostic for grid-relative CF wind standard_names."""
    role, geo_std = _GRID_RELATIVE_WIND_STANDARD_NAMES[std_key]
    return (
        f"grid-relative CF wind '{std_key}' is defined along the grid axis and can "
        f"differ from geographic '{geo_std}' ({role}) on rotated or projected grids; "
        f"rotate wind vectors to geographic 'eastward_wind'/'northward_wind' and "
        f"regrid onto a regular geographic lat/lon grid before loading into OpenLBM"
    )


def _units_match_role(role: str, raw_units: str) -> bool:
    spec = _ROLE_CF_SPECS[role]
    return _normalize_unit(raw_units) in spec["units"] or _is_si_unit(
        raw_units, spec["expected_units"]
    )


def _units_convertible_to_role(role: str, raw_units: str) -> bool:
    if _units_match_role(role, raw_units):
        return True
    spec = _ROLE_CF_SPECS[role]
    parsed = _parse_unit(raw_units)
    return parsed is not None and parsed[0] == spec["expected_units"]


def _has_only_wrong_units(role: str, attrs: Mapping[str, Any]) -> bool:
    """Return True if ``units`` contradict ``role`` while ``standard_name`` does not."""
    raw_std = _decode_str_attr(attrs.get("standard_name"))
    if raw_std is not None and not _matches_role_standard_name(role, raw_std.lower()):
        return False
    raw_units = _decode_str_attr(attrs.get("units"))
    return raw_units is not None and not _units_match_role(role, raw_units)


def _cf_metadata_incompatibility_reason(
    role: str,
    attrs: Mapping[str, Any] | None,
    *,
    convert_units: bool = False,
) -> str | None:
    """Return a diagnostic message if CF metadata contradicts ``role``, else ``None``."""
    if not attrs:
        return None
    spec = _ROLE_CF_SPECS.get(role)
    if spec is None:
        return None

    issues: list[str] = []
    raw_std = _decode_str_attr(attrs.get("standard_name"))
    if raw_std is not None and not _matches_role_standard_name(role, raw_std.lower()):
        std_key = raw_std.lower()
        if std_key in _GRID_RELATIVE_WIND_STANDARD_NAMES:
            issues.append(_grid_relative_wind_reason(std_key))
        else:
            issues.append(f"standard_name={raw_std!r}")

    raw_units = _decode_str_attr(attrs.get("units"))
    if raw_units is not None:
        units_ok = (
            _units_convertible_to_role(role, raw_units)
            if convert_units
            else _units_match_role(role, raw_units)
        )
        if not units_ok:
            issues.append(f"units={raw_units!r} (expected {spec['expected_units']!r})")

    if not issues:
        return None
    return f"incompatible CF metadata for role '{role}': {', '.join(issues)}"


def _has_positive_cf_metadata(
    role: str,
    attrs: Mapping[str, Any] | None,
    *,
    convert_units: bool = False,
) -> bool:
    """Return True if ``attrs`` provides positive CF ``standard_name`` or SI ``units`` for ``role``."""  # noqa: E501
    if not attrs:
        return False
    spec = _ROLE_CF_SPECS.get(role)
    if spec is None:
        return False

    raw_std = _decode_str_attr(attrs.get("standard_name"))
    if raw_std is not None and _matches_role_standard_name(role, raw_std.lower()):
        return True

    raw_units = _decode_str_attr(attrs.get("units"))
    if raw_units is not None:
        if convert_units:
            if _units_convertible_to_role(role, raw_units):
                return True
        elif _units_match_role(role, raw_units):
            return True

    return False


def _format_accepted_aliases(alias_table: Mapping[str, tuple[str, ...]]) -> str:
    lines = [f"  {role}: {', '.join(aliases)}" for role, aliases in alias_table.items()]
    return "\n".join(lines)


def resolve_fields(
    fields: Mapping[str, Any],
    alias_table: Mapping[str, tuple[str, ...]],
    *,
    var_attrs: Mapping[str, Mapping[str, Any]] | None = None,
    metadata_required_aliases: Mapping[str, tuple[str, ...]] | None = None,
    kind: str = "field",
    allow_empty: bool = False,
    convert_units: bool = False,
    stacklevel: int = 2,
    warn_unrecognized: bool = True,
    field_ndims: Mapping[str, int] | None = None,
) -> dict[str, str | None]:
    """Resolve input variable names to canonical roles using aliases and CF metadata.

    Precedence for matching a variable:
    1. Exact canonical role name.
    2. Case-insensitive canonical role name.
    3. Case-insensitive alias in ``alias_table``.
    4. Case-insensitive alias in ``metadata_required_aliases``, accepted ONLY
       when the variable carries positive, unambiguous CF ``standard_name``
       and/or SI ``units`` matching the target role (e.g. ``q``/``Q`` requires
       temperature-tendency metadata or ``K s-1`` units so metadata-free
       reanalysis specific humidity is never coerced into ``forcing_T``).
    5. CF ``standard_name`` attribute matched against ``FIELD_META`` (and mapped
       into ``alias_table``), directly against ``alias_table``, or against
       role-specific CF ``standard_name`` specifications.

    Whenever a variable carries CF ``standard_name`` and/or ``units`` attributes,
    they are validated against the matched role's physical quantity and SI units.
    Variables with incompatible CF metadata (such as specific humidity ``q`` in
    ``kg kg-1`` or state ``air_temperature`` in ``K`` passed to a forcing reader)
    are rejected rather than silently coerced into the wrong physical quantity.

    Raises ``ValueError`` if multiple variables match the same canonical role, or,
    while ``allow_empty`` is ``False``, if zero variables match or if a role stays
    empty because its variable has the wrong ``units``. Emits a ``UserWarning`` with
    the reasons if variables are ignored alongside at least one match.
    ``field_ndims`` gives the number of dimensions if ``fields`` holds no arrays.
    """

    def ndim_of(name: str) -> int:
        return field_ndims[name] if field_ndims is not None else np.ndim(fields[name])

    canonical_exact: dict[str, str] = {role: role for role in alias_table}
    canonical_lower: dict[str, str] = {role.lower(): role for role in alias_table}
    alias_lower: dict[str, str] = {}
    for alias_role, aliases in alias_table.items():
        for alias in aliases:
            alias_lower.setdefault(alias.lower(), alias_role)

    meta_req_lower: dict[str, str] = {}
    if metadata_required_aliases:
        for alias_role, aliases in metadata_required_aliases.items():
            if alias_role in alias_table:
                for alias in aliases:
                    meta_req_lower.setdefault(alias.lower(), alias_role)

    matches_by_role: dict[str, list[str]] = {role: [] for role in alias_table}
    unrecognized: list[str] = []
    rejected_metadata: dict[str, str] = {}
    grid_relative_rejected: dict[str, tuple[str, str]] = {}
    wrong_units: dict[str, str] = {}

    for var_name in fields:
        attrs = var_attrs.get(var_name) if var_attrs else None
        raw_std = _decode_str_attr(attrs.get("standard_name")) if attrs is not None else None
        std_key = raw_std.lower() if raw_std is not None else None
        role: str | None = None
        requires_positive_metadata = False

        if var_name in canonical_exact:
            role = canonical_exact[var_name]
        elif var_name.lower() in canonical_lower:
            role = canonical_lower[var_name.lower()]
        elif var_name.lower() in alias_lower:
            role = alias_lower[var_name.lower()]
        elif var_name.lower() in meta_req_lower:
            role = meta_req_lower[var_name.lower()]
            requires_positive_metadata = True
        elif std_key is not None:
            meta_field = _STANDARD_NAME_TO_FIELD.get(std_key)
            if meta_field is not None:
                role = (
                    canonical_exact.get(meta_field)
                    or canonical_lower.get(meta_field.lower())
                    or alias_lower.get(meta_field.lower())
                )
            if role is None:
                role = alias_lower.get(std_key)
            if role is None:
                for candidate_role in alias_table:
                    if _matches_role_standard_name(candidate_role, std_key):
                        role = candidate_role
                        break

        if role is not None:
            incompat = _cf_metadata_incompatibility_reason(role, attrs, convert_units=convert_units)
            if incompat is not None:
                rejected_metadata[var_name] = incompat
                if (
                    attrs is not None
                    and (not requires_positive_metadata or raw_std is not None)
                    and ndim_of(var_name) in (FIELD_META[role]["ndim"], 4)
                    and _has_only_wrong_units(role, attrs)
                ):
                    wrong_units[var_name] = role
                if std_key in _GRID_RELATIVE_WIND_STANDARD_NAMES:
                    target_role, _ = _GRID_RELATIVE_WIND_STANDARD_NAMES[std_key]
                    if target_role in alias_table:
                        grid_relative_rejected[var_name] = (target_role, incompat)
                unrecognized.append(var_name)
            elif requires_positive_metadata and not _has_positive_cf_metadata(
                role, attrs, convert_units=convert_units
            ):
                spec = _ROLE_CF_SPECS.get(role)
                expected_units = spec["expected_units"] if spec else "expected SI units"
                rejected_metadata[var_name] = (
                    f"ambiguous alias for role '{role}' requires explicit CF tendency "
                    f"standard_name or SI units ({expected_units!r})"
                )
                unrecognized.append(var_name)
            else:
                matches_by_role[role].append(var_name)
        else:
            grid_rel_key: str | None = None
            if std_key in _GRID_RELATIVE_WIND_STANDARD_NAMES:
                grid_rel_key = std_key
            elif var_name.lower() in _GRID_RELATIVE_WIND_STANDARD_NAMES:
                grid_rel_key = var_name.lower()
            if grid_rel_key is not None:
                target_role, _ = _GRID_RELATIVE_WIND_STANDARD_NAMES[grid_rel_key]
                if target_role in alias_table:
                    reason = _grid_relative_wind_reason(grid_rel_key)
                    rejected_metadata[var_name] = reason
                    grid_relative_rejected[var_name] = (target_role, reason)
            unrecognized.append(var_name)

    # Several matches: a 2D field (e.g. 2 m temperature) is not the 3D field.
    for role, names in matches_by_role.items():
        ndims = {v: ndim_of(v) for v in names} if len(names) > 1 else {}
        role_ndim = FIELD_META[role]["ndim"] if role in FIELD_META else 0
        if ndims and max(ndims.values()) == role_ndim:
            matches_by_role[role] = [v for v in names if ndims[v] == role_ndim]
            for v in names:
                if ndims[v] < role_ndim:
                    rejected_metadata[v] = f"{ndims[v]}D, but role '{role}' is {role_ndim}D"
                    unrecognized.append(v)

    found_vars = list(fields.keys())
    found_display = repr(found_vars) if found_vars else "<none>"
    accepted_text = _format_accepted_aliases(alias_table)

    ambiguous = {r: vs for r, vs in matches_by_role.items() if len(vs) > 1}
    if ambiguous:
        details = "; ".join(f"role '{r}' matched {vs}" for r, vs in ambiguous.items())
        raise ValueError(
            f"Ambiguous {kind} variables: {details} "
            f"(variables in input: {found_display}).\n"
            f"Accepted names (case-insensitive, or matching CF standard_name):\n"
            f"{accepted_text}"
        )

    resolved: dict[str, str | None] = {
        role: (vs[0] if vs else None) for role, vs in matches_by_role.items()
    }
    matched = {role: name for role, name in resolved.items() if name is not None}

    blocking_grid_relative = {
        v: reason
        for v, (target_role, reason) in grid_relative_rejected.items()
        if resolved.get(target_role) is None
    }
    if blocking_grid_relative and not allow_empty:
        rej_lines = "\n".join(f"  {v}: {reason}" for v, reason in blocking_grid_relative.items())
        raise ValueError(
            f"Grid-relative wind variable(s) cannot be mapped unconditionally to "
            f"geographic {kind} u/v (variables in input: {found_display}):\n"
            f"{rej_lines}\n"
            f"Accepted names (case-insensitive, or matching CF standard_name):\n"
            f"{accepted_text}"
        )

    hint = ""
    if var_attrs is not None and any(
        (_parse_unit(str(var_attrs[v]["units"])) or ("",))[0] == _ROLE_CF_SPECS[r]["expected_units"]
        for v, r in wrong_units.items()
    ):
        hint = (
            " (pass convert_units=True to the loader, call openlbm.convert_fields_to_si, "
            "or run 'openlbm convert' on sigma-level files)"
        )
    reasons = "".join(f" {v}: {reason}." for v, reason in rejected_metadata.items())

    if not matched:
        if not allow_empty:
            rejected_block = ""
            if rejected_metadata:
                rej_lines = "\n".join(f"  {v}: {reason}" for v, reason in rejected_metadata.items())
                rejected_block = (
                    f"\nRejected variables due to missing or incompatible CF metadata:\n{rej_lines}"
                )
                if hint:
                    rejected_block += f"\nConvert the values to the expected units{hint}."
            migration_block = ""
            if kind == "forcing":
                legacy_hits = [
                    f"{v!r} -> {_LEGACY_BARE_FORCING_NAMES[v.lower()]!r}"
                    for v in unrecognized
                    if v.lower() in _LEGACY_BARE_FORCING_NAMES
                ]
                if legacy_hits:
                    migration_block = (
                        f"\nMigration note: bare state names are no longer accepted "
                        f"implicitly as forcings ({', '.join(legacy_hits)}). "
                        f"Rename variables to 'forcing_*' or attach explicit CF "
                        f"tendency standard_name and SI tendency units."
                    )
            meta_req_block = ""
            if metadata_required_aliases:
                meta_lines = "\n".join(
                    f"  {role}: {', '.join(aliases)} "
                    f"(requires CF tendency standard_name or SI units "
                    f"{_ROLE_CF_SPECS[role]['expected_units']!r})"
                    for role, aliases in metadata_required_aliases.items()
                    if role in alias_table and role in _ROLE_CF_SPECS
                )
                if meta_lines:
                    meta_req_block = (
                        f"\nMetadata-gated aliases (only accepted with unambiguous CF metadata/units):\n"  # noqa: E501
                        f"{meta_lines}"
                    )
            raise ValueError(
                f"No recognized {kind} variables found "
                f"(variables in input: {found_display})."
                f"{rejected_block}"
                f"{migration_block}\n"
                f"Accepted names (case-insensitive, or matching CF standard_name):\n"
                f"{accepted_text}"
                f"{meta_req_block}\n"
                f"Pass allow_empty=True to allow empty {kind} inputs."
            )
        if rejected_metadata and warn_unrecognized:
            warnings.warn(
                f"No {kind} variable was used.{reasons}", UserWarning, stacklevel=stacklevel
            )
        return resolved

    # A field with the wrong units must not be replaced silently by a default.
    missing_by_units = {v: r for v, r in wrong_units.items() if resolved[r] is None}
    if missing_by_units and not allow_empty:
        details = "\n".join(f"  {v}: {rejected_metadata[v]}" for v in missing_by_units)
        raise ValueError(
            f"Unsupported units in {kind} variable(s):\n{details}\n"
            f"Convert the values to the expected units{hint}, "
            f"or remove the variable(s) to use the model default."
        )

    if unrecognized and warn_unrecognized:
        matched_summary = ", ".join(f"{r}='{n}'" for r, n in matched.items())
        warnings.warn(
            f"Ignoring unrecognized {kind} variable(s): {unrecognized}. "
            f"Matched {kind} role(s): {matched_summary}.{reasons}",
            UserWarning,
            stacklevel=stacklevel,
        )

    return resolved


GRIB_SUFFIXES = frozenset({".grib", ".grib2", ".grb", ".grb2"})

_GRIB2_MIN_SCALE_FACTOR = -300
_GRIB2_MAX_SCALE_FACTOR = 300

_COORD_META: dict[str, dict[str, str]] = {
    "sigma": {
        "long_name": "sigma level",
        "standard_name": "atmosphere_sigma_coordinate",
        "units": "1",
        "axis": "Z",
        "positive": "down",
    },
    "sigma_half": {
        "long_name": "sigma half-level interface",
        "units": "1",
        "positive": "down",
    },
    "lat": {
        "long_name": "latitude",
        "standard_name": "latitude",
        "units": "degrees_north",
        "axis": "Y",
    },
    "lon": {
        "long_name": "longitude",
        "standard_name": "longitude",
        "units": "degrees_east",
        "axis": "X",
    },
    "time": {
        "long_name": "elapsed model time",
        "units": "seconds",
    },
}

_CF_FIELD_ATTR_KEYS: tuple[str, ...] = ("long_name", "standard_name", "units")

_COORD_ALIASES: dict[str, tuple[str, ...]] = {
    "sigma": ("sigma", "lev", "level"),
    "lat": ("lat", "latitude"),
    "lon": ("lon", "longitude"),
}

_DEFAULT_TIME_DIMS: frozenset[str] = frozenset({"time", "valid_time"})

_ALL_COORD_NAMES = {alias for aliases in _COORD_ALIASES.values() for alias in aliases} | {
    "sigma_half",
    *_DEFAULT_TIME_DIMS,
}

DAMPING_PROFILE_NAMES: tuple[str, ...] = ("rayleigh_vor", "rayleigh_div", "newtonian_T")
_DAMPING_PROFILE_NAME_SET: frozenset[str] = frozenset(DAMPING_PROFILE_NAMES)
_DAMPING_PROFILE_META: dict[str, dict[str, str]] = {
    "rayleigh_vor": {
        "long_name": "Rayleigh friction damping rate for vorticity",
        "units": "s-1",
    },
    "rayleigh_div": {
        "long_name": "Rayleigh friction damping rate for divergence",
        "units": "s-1",
    },
    "newtonian_T": {
        "long_name": "Newtonian cooling damping rate for temperature",
        "units": "s-1",
    },
}


def _is_time_coord_attrs(attrs: Mapping[str, Any] | None) -> bool:
    """Return True if CF attributes identify a time coordinate variable."""
    if not attrs:
        return False
    axis = (_decode_str_attr(attrs.get("axis")) or "").strip().upper()
    std = (_decode_str_attr(attrs.get("standard_name")) or "").strip().lower()
    if axis == "T" or std == "time":
        return True
    units = (_decode_str_attr(attrs.get("units")) or "").strip().lower()
    return " since " in units


def _collect_time_dims(
    variables: Mapping[str, Any],
    get_attrs: Callable[[Any], Mapping[str, Any]],
) -> set[str]:
    """Collect dimension names representing a time axis from names and CF metadata."""
    time_dims: set[str] = set(_DEFAULT_TIME_DIMS)
    for name, var in variables.items():
        dims = tuple(getattr(var, "dimensions", getattr(var, "dims", ())))
        for dim in dims:
            if dim in _DEFAULT_TIME_DIMS:
                time_dims.add(dim)
        if len(dims) == 1:
            attrs = get_attrs(var)
            if name in _DEFAULT_TIME_DIMS or _is_time_coord_attrs(attrs):
                time_dims.add(dims[0])
    return time_dims


def _is_time_dim(dim: str, time_dims: Collection[str] | None = None) -> bool:
    """Return True if ``dim`` is a recognized time dimension name."""
    return dim in _DEFAULT_TIME_DIMS or (time_dims is not None and dim in time_dims)


_PRESSURE_UNITS = frozenset(
    {
        "pa",
        "hpa",
        "mb",
        "mbar",
        "pascal",
        "pascals",
        "hectopascal",
        "hectopascals",
        "millibar",
        "millibars",
    }
)


def _detect_cf_vertical_coord_type(coord_attrs: Mapping[str, Any] | None) -> str | None:
    """Return a non-sigma vertical coordinate type from CF attributes, or ``None``."""
    if not coord_attrs or _is_time_coord_attrs(coord_attrs):
        return None
    raw_std = _decode_str_attr(coord_attrs.get("standard_name"))
    raw_units = _decode_str_attr(coord_attrs.get("units"))
    is_pressure_unit = raw_units is not None and _normalize_unit(raw_units) in _PRESSURE_UNITS
    if raw_std is not None:
        std_key = raw_std.lower()
        if std_key != "atmosphere_sigma_coordinate":
            if "hybrid" in std_key:
                return "hybrid"
            if "pressure" in std_key or is_pressure_unit:
                return "isobaric"
            return std_key
    if is_pressure_unit:
        return "isobaric"
    return None


_ISOBARIC_DIM_NAMES: frozenset[str] = frozenset(
    {
        "plev",
        "pressure",
        "pressure_level",
        "isobaric",
        "isobaricinhpa",
        "isobaricinpa",
    }
)

_HYBRID_DIM_NAMES: frozenset[str] = frozenset(
    {
        "hybrid",
        "model_level",
        "eta",
        "nhym",
    }
)

_RECOGNIZED_VERTICAL_DIM_NAMES: frozenset[str] = frozenset(
    {
        *_COORD_ALIASES["sigma"],
        "levels",
        *_ISOBARIC_DIM_NAMES,
        *_HYBRID_DIM_NAMES,
        "mid_levels",
        "altitude",
        "height",
        "depth",
    }
)

_CF_VERTICAL_STANDARD_NAMES: frozenset[str] = frozenset(
    {
        "atmosphere_sigma_coordinate",
        "atmosphere_hybrid_sigma_pressure_coordinate",
        "atmosphere_hybrid_height_coordinate",
        "atmosphere_ln_pressure_coordinate",
        "atmosphere_sleve_coordinate",
        "air_pressure",
        "pressure",
        "altitude",
        "height",
        "geopotential_height",
        "height_above_mean_sea_level",
        "height_above_geopotential_datum",
        "depth",
        "air_potential_temperature",
        "model_level_number",
    }
)

_NON_VERTICAL_STANDARD_NAMES: frozenset[str] = frozenset(
    {
        "realization",
        "time",
        "forecast_reference_time",
        "forecast_period",
        "latitude",
        "grid_latitude",
        "longitude",
        "grid_longitude",
    }
)


def _classify_netcdf_vertical_dim(
    dim_name: str,
    coord_attrs: Mapping[str, Any] | None = None,
) -> tuple[bool, str | None]:
    """Return ``(is_vertical, vertical_coord_type)`` for an explicit vertical dim/coord."""
    attrs = coord_attrs or {}
    if _is_time_coord_attrs(attrs):
        return False, None
    axis = (_decode_str_attr(attrs.get("axis")) or "").strip().upper()
    if axis in ("X", "Y", "T"):
        return False, None
    std = (_decode_str_attr(attrs.get("standard_name")) or "").strip().lower()
    if std in _NON_VERTICAL_STANDARD_NAMES:
        return False, None

    positive = (_decode_str_attr(attrs.get("positive")) or "").strip().lower()
    raw_units = _decode_str_attr(attrs.get("units"))
    is_pressure_unit = raw_units is not None and _normalize_unit(raw_units) in _PRESSURE_UNITS
    has_formula_terms = bool(_decode_str_attr(attrs.get("formula_terms")))
    is_hybrid_std = "hybrid" in std and any(
        tok in std for tok in ("coordinate", "sigma", "pressure", "height")
    )
    is_cf_vertical = (
        axis == "Z"
        or positive in ("up", "down")
        or is_pressure_unit
        or has_formula_terms
        or std in _CF_VERTICAL_STANDARD_NAMES
        or is_hybrid_std
    )
    dim_key = dim_name.lower()
    if is_cf_vertical:
        if std == "atmosphere_sigma_coordinate":
            return True, "sigma"
        cf_vtype = _detect_cf_vertical_coord_type(attrs)
        if cf_vtype is not None:
            return True, cf_vtype
        if dim_key in _ISOBARIC_DIM_NAMES:
            return True, "isobaric"
        if dim_key in _HYBRID_DIM_NAMES:
            return True, "hybrid"
        if dim_name in _COORD_ALIASES["sigma"]:
            return True, "sigma"
        return True, None

    if dim_key in _RECOGNIZED_VERTICAL_DIM_NAMES:
        if dim_key in _ISOBARIC_DIM_NAMES:
            return True, "isobaric"
        if dim_key in _HYBRID_DIM_NAMES:
            return True, "hybrid"
        if dim_name in _COORD_ALIASES["sigma"] and coord_attrs is not None:
            return True, "sigma"
        return True, None

    return False, None


def is_grib_path(path: str | Path) -> bool:
    """Return True if ``path`` has a recognized GRIB file extension."""
    return Path(path).suffix.lower() in GRIB_SUFFIXES


def _is_gaussian_latitudes(lat_arr: np.ndarray, tol_deg: float = 1e-3) -> bool:
    """Return True if ``lat_arr`` matches even-N Gauss-Legendre latitudes."""
    nlat = len(lat_arr)
    if nlat < 2 or (nlat % 2) != 0:
        return False
    mu, _ = np.polynomial.legendre.leggauss(nlat)
    lat_gauss = np.rad2deg(np.arcsin(mu))
    if lat_arr[0] > lat_arr[-1]:
        lat_gauss = lat_gauss[::-1]
    return bool(np.max(np.abs(lat_arr - lat_gauss)) < tol_deg)


_NETCDF_SCALAR_TYPES = (
    np.int8,
    np.uint8,
    np.int16,
    np.uint16,
    np.int32,
    np.uint32,
    np.int64,
    np.uint64,
    np.float32,
    np.float64,
)


def _sanitize_nc_attr(value: Any) -> Any:
    """Convert Python values to netCDF4-compatible attribute types."""
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, _NETCDF_SCALAR_TYPES):
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _validate_1d_coord_shape(shape: tuple[int, ...], name: str) -> None:
    """Validate that a coordinate shape is 1D without materializing lazy arrays."""
    if len(shape) != 1:
        if len(shape) >= 2 and name.lower() in ("lat", "latitude", "lon", "longitude"):
            raise ValueError(
                f"Coordinate '{name}' must be 1D, got shape {shape}. "
                f"2D/curvilinear or rotated/projected grids are not directly supported; "
                f"regrid fields onto a regular 1D geographic lat/lon grid (and rotate "
                f"any grid-relative winds to geographic eastward_wind/northward_wind) first."
            )
        raise ValueError(f"Coordinate '{name}' must be 1D, got shape {shape}")


def _validate_1d_coord(arr: Any, name: str) -> np.ndarray:
    """Validate that a coordinate array is 1D and return it as float64."""
    a = _unmask_float64(arr)
    _validate_1d_coord_shape(a.shape, name)
    return a


def _validate_time_coord(time: Any, *, allow_negative: bool = False) -> np.ndarray:
    """Validate a 1D CF-1.8 time coordinate (finite, non-empty, optionally non-negative)."""
    t = _validate_1d_coord(time, "time")
    if t.shape[0] <= 0:
        raise ValueError(f"Coordinate 'time' must be non-empty, got length {t.shape[0]}")
    if not np.all(np.isfinite(t)):
        raise ValueError("Coordinate 'time' must contain only finite values")
    if not allow_negative and np.any(t < 0.0):
        raise ValueError("Coordinate 'time' must contain only non-negative values")
    return t


_CF_SINCE_RE = re.compile(r"^\s*(?P<unit>.+?)\s+since\s+(?P<origin>.+?)\s*$", re.IGNORECASE)
_CF_ORIGIN_RE = re.compile(
    r"^(?P<year>\d{1,4})-(?P<month>\d{1,2})-(?P<day>\d{1,2})"
    r"(?:[Tt ](?P<hour>\d{1,2}):(?P<minute>\d{1,2})"
    r"(?::(?P<second>\d{1,2})(?:\.(?P<frac>\d+))?)?)?"
    r"(?:\s*(?P<tz>Z|UTC|[+-]\d{2}(?::?\d{2})?))?$",
    re.IGNORECASE,
)
_GREGORIAN_SWITCH_UTC = datetime(1582, 10, 15, tzinfo=timezone.utc)


def _parse_cf_since_units(units: str) -> tuple[float, str] | None:
    """Parse CF ``'<unit> since <origin>'`` into ``(scale_seconds, origin)`` or ``None``."""
    m_since = _CF_SINCE_RE.match(units)
    if m_since is None:
        return None
    unit_part = m_since.group("unit").strip()
    scale_sec = _DURATION_UNIT_SECONDS.get(_normalize_unit(unit_part))
    if scale_sec is None:
        raise ValueError(
            f"Unsupported CF time units {units!r}: cannot convert {unit_part!r} to seconds"
        )
    return scale_sec, m_since.group("origin").strip()


def _cf_num2date_stdlib(values: Any, units: str, *, calendar: str) -> np.ndarray:
    """Parse CF-1.8 ``<unit> since <origin>`` timestamps using stdlib ``datetime``.

    Supports ``standard`` (``gregorian``) for dates on or after 1582-10-15 and
    ``proleptic_gregorian``. Raises ``ValueError`` for invalid origins, unknown
    units, or unsupported non-Gregorian calendars.
    """
    cal = _normalize_cf_calendar(calendar)
    if cal not in ("standard", "proleptic_gregorian"):
        raise ValueError(
            f"Unsupported CF calendar {calendar!r} without 'cftime' or 'netCDF4' installed"
        )

    parsed = _parse_cf_since_units(units)
    if parsed is None:
        raise ValueError(
            f"Invalid CF reference time units {units!r}: expected '<unit> since <origin>'"
        )
    scale_sec, origin_str = parsed
    m_origin = _CF_ORIGIN_RE.match(origin_str)
    if m_origin is None:
        raise ValueError(f"Invalid CF reference time origin {origin_str!r}")

    year = int(m_origin.group("year"))
    month = int(m_origin.group("month"))
    day = int(m_origin.group("day"))
    hour = int(m_origin.group("hour") or 0)
    minute = int(m_origin.group("minute") or 0)
    second = int(m_origin.group("second") or 0)
    frac_str = m_origin.group("frac")
    microsecond = round(float(f"0.{frac_str}") * 1_000_000) if frac_str else 0

    tz_str = m_origin.group("tz")
    if tz_str is None or tz_str.upper() in ("Z", "UTC"):
        tzinfo = timezone.utc
    else:
        sign = 1 if tz_str[0] == "+" else -1
        digits = tz_str[1:].replace(":", "")
        tz_hours = int(digits[:2])
        tz_mins = int(digits[2:4]) if len(digits) == 4 else 0
        if tz_hours > 23 or tz_mins > 59:
            raise ValueError(
                f"Invalid timezone offset {tz_str!r} in CF reference time {origin_str!r}"
            )
        tzinfo = timezone(timedelta(hours=sign * tz_hours, minutes=sign * tz_mins))

    origin_dt = (
        datetime(year, month, day, hour, minute, second, tzinfo=tzinfo)
        + timedelta(microseconds=microsecond)
    ).astimezone(timezone.utc)
    if cal == "standard" and origin_dt < _GREGORIAN_SWITCH_UTC:
        raise ValueError("Standard Gregorian dates before 1582-10-15 require 'cftime' or 'netCDF4'")

    arr = np.atleast_1d(np.asarray(values, dtype=np.float64))
    if not np.all(np.isfinite(arr)):
        raise ValueError("CF time values must be finite")
    dates: list[datetime] = []
    for val in arr.flat:
        dt = origin_dt + timedelta(seconds=float(val) * scale_sec)
        if cal == "standard" and dt < _GREGORIAN_SWITCH_UTC:
            raise ValueError(
                "Standard Gregorian dates before 1582-10-15 require 'cftime' or 'netCDF4'"
            )
        dates.append(dt)
    return np.array(dates, dtype=object)


def _cf_num2date(values: Any, units: str, *, calendar: str = "standard") -> np.ndarray:
    """Convert numeric CF reference times using ``cftime``, ``netCDF4``, or stdlib ``datetime``."""
    cftime_mod = _get_optional_module("cftime", "cftime")
    if cftime_mod is not None:
        return np.atleast_1d(cftime_mod.num2date(values, units, calendar=calendar))
    nc_mod = _get_optional_module("netCDF4", "netCDF4")
    if nc_mod is not None:
        return np.atleast_1d(nc_mod.num2date(values, units, calendar=calendar))
    return _cf_num2date_stdlib(values, units, calendar=calendar)


def _normalize_cf_time_for_write(
    time: np.ndarray | None,
    time_attrs: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray | None, str | None, str]:
    """Normalize a CF time coordinate to seconds plus optional ``(time_origin, calendar)``.

    Preserves CF-1.8 reference-date semantics (``"<unit> since <origin>"``) and
    calendar metadata (defaulting omitted CF calendars to ``"standard"`` per
    CF-1.8 §4.4.1) while scaling supported time units to seconds for
    :func:`write_netcdf`.
    """
    if time is None:
        return None, None, "proleptic_gregorian"
    t_arr = _unmask_float64(time)
    attrs = time_attrs or {}
    units = (_decode_str_attr(attrs.get("units")) or "").strip()
    if not units:
        return t_arr, None, "proleptic_gregorian"

    parsed = _parse_cf_since_units(units)
    if parsed is not None:
        scale_sec, origin_part = parsed
        cal_raw = _decode_str_attr(attrs.get("calendar"))
        calendar = _normalize_cf_calendar(cal_raw)
        _resolve_time_meta(origin_part, calendar)
        return t_arr * scale_sec, origin_part, calendar

    if re.search(r"\bsince\b", units, re.IGNORECASE):
        raise ValueError(f"Invalid CF time units {units!r}: expected '<unit> since <origin>'")

    scale = _DURATION_UNIT_SECONDS.get(_normalize_unit(units))
    if scale is None:
        raise ValueError(f"Unsupported CF time duration units {units!r}")
    return t_arr * scale, None, "proleptic_gregorian"


def _resolve_time_meta(
    time_origin: str | None = None,
    calendar: str = "proleptic_gregorian",
) -> dict[str, str]:
    """Return CF-1.8 metadata for the ``time`` coordinate.

    When ``time_origin`` is ``None`` (default for idealized runs without a calendar
    epoch), returns duration metadata (``long_name`` and ``units='seconds'``)
    without ``standard_name='time'`` or ``axis='T'``, complying with CF-1.8 §4.4.
    When ``time_origin`` is provided (e.g. ``'2000-01-01 00:00:00'``), validates
    ``seconds since <time_origin>`` via :func:`_cf_num2date` (``cftime``,
    ``netCDF4``, or stdlib Gregorian fallback) and returns full CF-1.8 §4.4
    time-coordinate metadata.
    """
    if time_origin is None:
        return dict(_COORD_META["time"])
    if not isinstance(time_origin, str) or not time_origin.strip():
        raise ValueError(f"time_origin must be a non-empty string or None, got {time_origin!r}")
    if not isinstance(calendar, str) or not calendar.strip():
        raise ValueError(f"calendar must be a non-empty string, got {calendar!r}")
    origin = time_origin.strip()
    cal = calendar.strip()
    units = f"seconds since {origin}"
    try:
        _cf_num2date(0.0, units, calendar=cal)
    except (ValueError, TypeError, OverflowError, RuntimeError) as exc:
        raise ValueError(
            f"Invalid CF-1.8 time_origin/calendar ({time_origin!r}, {calendar!r}): {exc}"
        ) from exc
    return {
        "long_name": "elapsed model time",
        "standard_name": "time",
        "units": units,
        "calendar": cal,
        "axis": "T",
    }


_VALID_OUTPUT_DIMS: dict[int, tuple[tuple[str, ...], ...]] = {
    2: (("lat", "lon"),),
    3: (("sigma", "lat", "lon"), ("time", "lat", "lon")),
    4: (("time", "sigma", "lat", "lon"),),
}


def _resolve_output_field_dims(
    name: str,
    ndim: int,
    *,
    has_time: bool,
    var_dims: Mapping[str, Sequence[str]] | None = None,
) -> tuple[str, ...]:
    """Return canonical CF-1.8 output dimensions for a field without guessing by axis length."""
    if var_dims is not None and name in var_dims:
        dims = tuple(str(d) for d in var_dims[name])
        if len(dims) != ndim:
            raise ValueError(f"var_dims['{name}']={dims} does not match array ndim={ndim}")
        allowed = _VALID_OUTPUT_DIMS.get(ndim, ())
        if dims not in allowed:
            raise ValueError(
                f"var_dims['{name}']={dims} is not a supported CF-1.8 dimension tuple "
                f"(expected one of {allowed})"
            )
        if "time" in dims and not has_time:
            raise ValueError(
                f"var_dims['{name}']={dims} requires a 'time' coordinate, but time=None"
            )
        return dims
    if has_time:
        if ndim == 4:
            return ("time", "sigma", "lat", "lon")
        if ndim == 3:
            return ("time", "lat", "lon")
        if ndim == 2:
            return ("lat", "lon")
        raise ValueError(
            f"Field '{name}' must be 2D, 3D (time, lat, lon), or 4D "
            f"(time, sigma, lat, lon) when time is provided, got {ndim}D"
        )
    if ndim == 3:
        return ("sigma", "lat", "lon")
    if ndim == 2:
        return ("lat", "lon")
    raise ValueError(f"Field '{name}' must be 2D or 3D, got {ndim}D")


def _validate_and_infer_dims(
    fields: Mapping[str, np.ndarray],
    sigma: np.ndarray | None,
    lat: np.ndarray | None,
    lon: np.ndarray | None,
    sigma_half: np.ndarray | None = None,
    time: np.ndarray | None = None,
    *,
    allow_negative_time: bool = False,
    var_dims: Mapping[str, Sequence[str]] | None = None,
) -> tuple[int | None, int, int]:
    """Infer and cross-check (nlev, nlat, nlon) across coords and field arrays."""
    ntime: int | None = None
    if time is not None:
        time_arr = _validate_time_coord(time, allow_negative=allow_negative_time)
        ntime = int(time_arr.shape[0])

    nlev: int | None = None
    if sigma is not None:
        sigma_arr = _validate_1d_coord(sigma, "sigma")
        nlev = int(sigma_arr.shape[0])

    sigma_half_len: int | None = None
    if sigma_half is not None:
        sh_arr = _unmask_float64(sigma_half)
        if sh_arr.ndim != 1:
            raise ValueError(f"Coordinate 'sigma_half' must be 1D, got shape {sh_arr.shape}")
        sigma_half_len = int(sh_arr.shape[0])
        if sigma_half_len < 2:
            raise ValueError(f"Coordinate 'sigma_half' must have length >= 2, got {sigma_half_len}")

    nlat: int | None = None
    if lat is not None:
        lat_arr = _validate_1d_coord(lat, "lat")
        nlat = int(lat_arr.shape[0])

    nlon: int | None = None
    if lon is not None:
        lon_arr = _validate_1d_coord(lon, "lon")
        nlon = int(lon_arr.shape[0])

    for name, arr in fields.items():
        a = _unmask_float64(arr)
        if var_dims is None or name not in var_dims:
            if ntime is not None and a.ndim not in (2, 3, 4):
                raise ValueError(
                    f"Field '{name}' must be 2D, 3D (time, lat, lon), or 4D "
                    f"(time, sigma, lat, lon) when time is provided, got shape {a.shape}"
                )
            if ntime is None and a.ndim not in (2, 3):
                raise ValueError(f"Field '{name}' must be 2D or 3D, got shape {a.shape}")
        dims = _resolve_output_field_dims(
            name, a.ndim, has_time=ntime is not None, var_dims=var_dims
        )
        if dims == ("time", "sigma", "lat", "lon"):
            t, k, j, i = a.shape
            if t != ntime:
                raise ValueError(f"Field '{name}' has ntime={t}, expected {ntime}")
            if nlev is None:
                nlev = k
            elif k != nlev:
                raise ValueError(f"Field '{name}' has nlev={k}, expected {nlev}")
        elif dims == ("time", "lat", "lon"):
            t, j, i = a.shape
            if t != ntime:
                raise ValueError(f"Field '{name}' has ntime={t}, expected {ntime}")
        elif dims == ("sigma", "lat", "lon"):
            k, j, i = a.shape
            if nlev is None:
                nlev = k
            elif k != nlev:
                raise ValueError(f"Field '{name}' has nlev={k}, expected {nlev}")
        else:
            j, i = a.shape

        if nlat is None:
            nlat = j
        elif j != nlat:
            raise ValueError(f"Field '{name}' has nlat={j}, expected {nlat}")
        if nlon is None:
            nlon = i
        elif i != nlon:
            raise ValueError(f"Field '{name}' has nlon={i}, expected {nlon}")
        del a

    if nlat is None or nlon is None:
        raise ValueError("Cannot infer horizontal grid dimensions (lat, lon)")
    if nlat <= 0 or nlon <= 0:
        raise ValueError(
            f"Horizontal grid dimensions must be positive, got nlat={nlat}, nlon={nlon}"
        )
    if nlev is not None and nlev <= 0:
        raise ValueError(f"Vertical grid dimension must be positive, got nlev={nlev}")
    if sigma_half_len is not None and nlev is not None and sigma_half_len != nlev + 1:
        raise ValueError(
            f"Coordinate 'sigma_half' has length {sigma_half_len}, expected nlev + 1 = {nlev + 1}"
        )
    return nlev, nlat, nlon


def _resolve_coords(
    nlev: int | None,
    nlat: int,
    nlon: int,
    sigma: np.ndarray | None,
    lat: np.ndarray | None,
    lon: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """Return float64 ``(sigma, lat, lon)`` arrays, filling missing lat/lon with defaults."""
    if sigma is None and nlev is not None:
        raise ValueError(
            "3D fields need their sigma levels: pass sigma=... in the vertical order of the "
            "arrays (DryLBM arrays start at the surface, sigma=model.sigma)"
        )
    sig_arr = _unmask_float64(sigma) if sigma is not None else None
    if lat is not None:
        lat_arr = _unmask_float64(lat)
    elif nlat >= 2 and (nlat % 2) == 0:
        mu, _ = np.polynomial.legendre.leggauss(nlat)
        lat_arr = np.ascontiguousarray(np.rad2deg(np.arcsin(mu)))
    else:
        lat_arr = np.linspace(-90.0 + 90.0 / nlat, 90.0 - 90.0 / nlat, nlat)
    lon_arr = (
        _unmask_float64(lon)
        if lon is not None
        else np.linspace(0.0, 360.0 * (1.0 - 1.0 / nlon), nlon)
    )
    return sig_arr, lat_arr, lon_arr


def _field_dims_and_attrs(
    name: str,
    ndim: int,
    *,
    has_time: bool = False,
    dims: tuple[str, ...] | None = None,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    """Return CF-1.8 dimension tuple and variable attributes for a 2D/3D/4D field."""
    resolved_dims = (
        dims if dims is not None else _resolve_output_field_dims(name, ndim, has_time=has_time)
    )
    meta = FIELD_META.get(name, {})
    vattrs = {k: meta[k] for k in _CF_FIELD_ATTR_KEYS if k in meta}
    return resolved_dims, vattrs


def _resolve_field_var_attrs(
    name: str,
    ndim: int,
    var_attrs: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    has_time: bool = False,
    dims: tuple[str, ...] | None = None,
    sanitize_nc: bool = False,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    """Return CF-1.8 dims and merged per-variable attributes for a 2D/3D/4D field."""
    resolved_dims, vattrs = _field_dims_and_attrs(name, ndim, has_time=has_time, dims=dims)
    if var_attrs is not None and name in var_attrs:
        given = var_attrs[name]
        units = _decode_str_attr(given.get("units"))
        if _contradicts_field(name, given) or (
            units is not None and not _is_si_unit(units, vattrs.get("units", ""))
        ):
            vattrs = {}
        for k in (*_CF_FIELD_ATTR_KEYS, "cell_methods", "units_metadata"):
            if given.get(k) not in (None, ""):
                vattrs[k] = _sanitize_nc_attr(given[k]) if sanitize_nc else given[k]
    return resolved_dims, vattrs


def _unmask_float64(raw: Any) -> np.ndarray:
    """Convert an array or masked array to float64, filling masked values with NaN."""
    if np.ma.isMaskedArray(raw):
        return np.asarray(np.ma.asarray(raw, dtype=np.float64).filled(np.nan))
    return np.asarray(raw, dtype=np.float64)


_OTHER_DIMENSION = "not the dimension of"


def _derived_vertical_type(var_types: Mapping[str, str], n_fields: int) -> str | None:
    """Return the vertical type of a whole dataset if every 3D field declares a non-sigma one."""
    declared = {name: t for name, t in var_types.items() if _OTHER_DIMENSION not in t}
    if not declared or len(declared) != n_fields:
        return None
    unique = set(declared.values())
    return next(iter(unique)) if len(unique) == 1 else "mixed"


def _vertical_type_of_field(
    vdim: str | None,
    variables: Mapping[str, Any],
    coords: Mapping[str, Any],
    get_attrs: Callable[[Any], Mapping[str, Any]],
    coord_values: Mapping[str, np.ndarray],
    get_dims: Callable[[Any], Sequence[str]],
) -> str | None:
    """Return the non-sigma vertical type of a 3D field from its first dimension ``vdim``.

    The variable of that dimension is looked up in ``variables``, the sigma levels in ``coords``.
    """
    own = variables[vdim] if vdim is not None and vdim in variables else None
    sigma_name = next((c for c in _COORD_ALIASES["sigma"] if c in coords), None)
    sigma = coords[sigma_name] if sigma_name is not None else None
    if own is not None:
        vtype = _detect_cf_vertical_coord_type(get_attrs(own))
        if vtype is not None:
            return vtype
    if sigma_name is None or sigma is None:
        return None
    sigma_dims = get_dims(sigma)
    if vdim is not None and sigma_dims and vdim not in sigma_dims:
        # The sigma levels of the file belong to another dimension than this field.
        levels = coord_values.get(vdim)
        common = coord_values.get(sigma_name)
        own_units = _decode_str_attr(get_attrs(own).get("units")) if own is not None else None
        if own_units is not None and _normalize_unit(own_units) not in {"1", "dimensionless"}:
            return f"{vdim} (incompatible sigma units {own_units!r})"
        tol = 1e-6  # retain single-precision coordinate compatibility
        if common is not None and common.size > 1:
            tol = min(tol, float(np.min(np.abs(np.diff(common)))) / 4)
        if (
            levels is None
            or common is None
            or levels.ndim != 1
            or levels.shape != common.shape
            or tuple(get_dims(own)) != (vdim,)
            or not np.allclose(levels, common, rtol=0.0, atol=tol)
        ):
            return f"{vdim} ({_OTHER_DIMENSION} '{sigma_name}')"
    return _detect_cf_vertical_coord_type(get_attrs(sigma)) if own is None else None


def _io_coordinate_info(
    coords: Mapping[str, Any],
    variables: Mapping[str, Any],
    get_attrs: Callable[[Any], Mapping[str, Any]],
) -> dict[str, Any]:
    axes: dict[str, str] = {}
    explicit_dims: set[str] = set()
    chosen: dict[str, str] = {}
    coord_attrs: dict[str, Mapping[str, Any]] = {}
    mappings: dict[str, str] = {}
    physical: dict[str, str] = {}
    all_dims: set[str] = set()
    aliases = {name: role for role, names in _COORD_ALIASES.items() for name in names}
    directional = {
        f"{p}{sep}{d}": role
        for role, direction in (("lat", "north"), ("lon", "east"))
        for p in ("degree", "degrees")
        for sep in ("_", "")
        for d in (direction, direction[0])
    }
    for name, var in variables.items():
        dims = tuple(getattr(var, "dimensions", getattr(var, "dims", ())))
        all_dims.update(dims)
        if dims == (name,):
            explicit_dims.add(name)
        attrs = get_attrs(var)
        mapping = _decode_str_attr(attrs.get("grid_mapping_name"))
        if mapping is not None:
            mappings[name] = mapping
        std = (_decode_str_attr(attrs.get("standard_name")) or "").lower()
        unit = _normalize_unit(_decode_str_attr(attrs.get("units")) or "")
        role = (
            aliases.get(name)
            or {
                "latitude": "lat",
                "grid_latitude": "lat",
                "longitude": "lon",
                "grid_longitude": "lon",
                "atmosphere_sigma_coordinate": "sigma",
            }.get(std)
            or directional.get(unit)
        )
        if role is not None:
            physical[name] = role
    for role, names in _COORD_ALIASES.items():
        for name in names:
            if name in coords:
                c = coords[name]
                chosen[role] = name
                coord_attrs[role] = get_attrs(c)
                dims = tuple(getattr(c, "dimensions", getattr(c, "dims", ())))
                if len(dims) == 1:
                    axes[role] = dims[0]
                    explicit_dims.add(dims[0])
                break
        else:
            for name in names:
                if name in all_dims:
                    axes[role] = name
                    break
    if "sigma_half" in variables:
        coord_attrs["sigma_half"] = get_attrs(variables["sigma_half"])
    time_dims = _collect_time_dims(variables, get_attrs)
    return {
        "coord_dims": axes,
        "explicit_coord_dims": explicit_dims,
        "chosen_coords": chosen,
        "coord_attrs": coord_attrs,
        "grid_mapping_types": mappings,
        "physical_coords": physical,
        "time_dims": time_dims,
    }


def _io_field_dims(
    arr: np.ndarray,
    dims: Sequence[str],
    *,
    time_dims: Collection[str] | None = None,
) -> tuple[str, ...]:
    dims = tuple(dims)
    return (
        dims[1:]
        if arr.ndim in (3, 4) and dims and _is_time_dim(dims[0], time_dims) and arr.shape[0] == 1
        else dims
    )


def _has_undecoded_cf_attrs(attrs: Mapping[str, Any]) -> bool:
    return any(
        k in attrs
        for k in ("scale_factor", "add_offset", "_FillValue", "missing_value", "_Unsigned")
    )


def _validate_physical_coord_metadata(role: str, attrs: Mapping[str, Any]) -> None:
    std = _decode_str_attr(attrs.get("standard_name"))
    units = _decode_str_attr(attrs.get("units"))
    if role in ("lat", "lon"):
        direction = "north" if role == "lat" else "east"
        expected = "latitude" if role == "lat" else "longitude"
        allowed = {"degree", "degrees"} | {
            f"{p}{sep}{d}"
            for p in ("degree", "degrees")
            for sep in ("_", "")
            for d in (direction, direction[0])
        }
        if (std is not None and std.lower() != expected) or (
            units is not None and _normalize_unit(units) not in allowed
        ):
            raise ValueError(
                f"Coordinate '{role}' has incompatible geographic metadata; regrid first"
            )
    elif role in ("sigma", "sigma_half"):
        if (std is not None and std.lower() != "atmosphere_sigma_coordinate") or (
            units is not None and _normalize_unit(units) not in {"1", "dimensionless"}
        ):
            raise ValueError(f"Coordinate '{role}' has incompatible sigma metadata/units")


_CF_CALENDAR_ALIASES: dict[str, str] = {
    "": "standard",
    "standard": "standard",
    "gregorian": "standard",
    "noleap": "noleap",
    "365_day": "noleap",
    "all_leap": "all_leap",
    "366_day": "all_leap",
}

_DURATION_UNIT_SECONDS: dict[str, float] = {
    "ns": 1e-9,
    "nsec": 1e-9,
    "nanosecond": 1e-9,
    "nanoseconds": 1e-9,
    "us": 1e-6,
    "usec": 1e-6,
    "microsecond": 1e-6,
    "microseconds": 1e-6,
    "ms": 1e-3,
    "msec": 1e-3,
    "millisecond": 1e-3,
    "milliseconds": 1e-3,
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "d": 86400.0,
    "day": 86400.0,
    "days": 86400.0,
}


def _normalize_cf_calendar(calendar: str | None) -> str:
    """Normalize CF calendar names, mapping omitted/gregorian to 'standard'."""
    key = (calendar or "").strip().lower()
    return _CF_CALENDAR_ALIASES.get(key, key)


def _is_time_coord_var(
    name: str,
    var: Any,
    attrs: Mapping[str, Any],
    *,
    time_dims: Collection[str] | None = None,
    physical_coords: Mapping[str, str] | None = None,
    encoding: Mapping[str, Any] | None = None,
) -> bool:
    """Return True if ``var`` is a CF time coordinate variable (any dimensionality)."""
    dims = tuple(getattr(var, "dimensions", getattr(var, "dims", ())))
    if physical_coords and name in physical_coords:
        return False
    if _is_time_coord_attrs(attrs) or name in _DEFAULT_TIME_DIMS:
        return True
    if len(dims) == 1 and _is_time_dim(dims[0], time_dims):
        return True
    raw_dtype = getattr(var, "dtype", None)
    if raw_dtype is not None:
        dt = np.dtype(raw_dtype)
        if np.issubdtype(dt, np.datetime64) or np.issubdtype(dt, np.timedelta64):
            return True
    for mapping in (attrs, encoding or {}):
        units = (_decode_str_attr(mapping.get("units")) or "").strip()
        if not units:
            continue
        if " since " in units.lower() or _normalize_unit(units) in _DURATION_UNIT_SECONDS:
            return True
    return False


def _var_time_coord_info(
    shape: Sequence[int],
    dims: Sequence[str],
    refs: str | None,
    *,
    lookup: Callable[[str], Any],
    get_attrs: Callable[[Any], Mapping[str, Any]],
    get_encoding: Callable[[Any], Mapping[str, Any]],
    time_dims: Collection[str] | None = None,
    physical_coords: Mapping[str, str] | None = None,
    extra_multidim_refs: Sequence[str] = (),
) -> (
    tuple[
        str | None,
        int | None,
        tuple[str, ...],
        dict[str, tuple[str, ...]],
        tuple[tuple[str, tuple[str, ...]], ...],
    ]
    | None
):
    """Return ``(tdim, tlen, coord_keys, expected_dims, unsupported_refs)`` for a field."""
    raw_dims = tuple(dims)
    ref_names = tuple(dict.fromkeys(refs.split())) if refs else ()
    has_leading_time = (
        len(shape) in (3, 4) and bool(raw_dims) and _is_time_dim(raw_dims[0], time_dims)
    )
    tdim = raw_dims[0] if has_leading_time else None

    aux_dim_refs: list[str] = []
    aux_scalar_refs: list[str] = []
    unsupported_refs: list[tuple[str, tuple[str, ...]]] = []
    expected_dims: dict[str, tuple[str, ...]] = {}
    for ref in ref_names:
        rvar = lookup(ref)
        if rvar is None:
            continue
        rdims = tuple(getattr(rvar, "dimensions", getattr(rvar, "dims", ())))
        rattrs = get_attrs(rvar)
        renc = get_encoding(rvar)
        if not _is_time_coord_var(
            ref,
            rvar,
            rattrs,
            time_dims=time_dims,
            physical_coords=physical_coords,
            encoding=renc,
        ):
            continue
        if tdim is not None and rdims == (tdim,):
            aux_dim_refs.append(ref)
            expected_dims[ref] = (tdim,)
        elif len(rdims) == 0:
            aux_scalar_refs.append(ref)
            expected_dims[ref] = ()
        else:
            unsupported_refs.append((ref, rdims))

    for ref in extra_multidim_refs:
        if ref in ref_names:
            continue
        rvar = lookup(ref)
        if rvar is None:
            continue
        rdims = tuple(getattr(rvar, "dimensions", getattr(rvar, "dims", ())))
        if len(rdims) <= 1:
            continue
        rattrs = get_attrs(rvar)
        renc = get_encoding(rvar)
        if _is_time_coord_var(
            ref,
            rvar,
            rattrs,
            time_dims=time_dims,
            physical_coords=physical_coords,
            encoding=renc,
        ):
            unsupported_refs.append((ref, rdims))

    unsupported = tuple(dict.fromkeys(unsupported_refs))
    if has_leading_time and tdim is not None:
        tlen = int(shape[0])
        if aux_dim_refs:
            keys = tuple(sorted(set(aux_dim_refs)))
        else:
            keys = (tdim,)
            expected_dims[tdim] = (tdim,)
        if aux_scalar_refs:
            keys = keys + tuple(sorted(set(aux_scalar_refs)))
        return tdim, tlen, keys, expected_dims, unsupported

    if aux_scalar_refs:
        keys = tuple(sorted(set(aux_scalar_refs)))
        return keys[0], 1, keys, expected_dims, unsupported

    if unsupported:
        return None, None, (), expected_dims, unsupported

    return None


def _time_coords_equivalent(
    coord_a: Mapping[str, Any] | None,
    coord_b: Mapping[str, Any] | None,
) -> bool:
    """Return True iff two differently named 0D/1D time coordinates are provably equivalent."""
    if coord_a is None or coord_b is None:
        return False
    kind_a = coord_a.get("kind")
    kind_b = coord_b.get("kind")
    vals_a = coord_a.get("values")
    vals_b = coord_b.get("values")
    if kind_a != kind_b or vals_a is None or vals_b is None:
        return False
    if getattr(vals_a, "ndim", None) not in (0, 1) or getattr(vals_b, "ndim", None) not in (0, 1):
        return False
    vals_a = np.atleast_1d(vals_a)
    vals_b = np.atleast_1d(vals_b)
    if vals_a.shape != vals_b.shape or vals_a.size == 0:
        return False

    if kind_a in ("datetime64", "timedelta64"):
        if np.any(np.isnat(vals_a)) or np.any(np.isnat(vals_b)):
            return False
        return bool(np.all(vals_a == vals_b))

    if kind_a == "cftime":
        cals_a = {_normalize_cf_calendar(getattr(v, "calendar", None)) for v in vals_a}
        cals_b = {_normalize_cf_calendar(getattr(v, "calendar", None)) for v in vals_b}
        if len(cals_a) != 1 or cals_a != cals_b:
            return False
        try:
            return all(
                abs((a - b).total_seconds()) <= 1e-6 for a, b in zip(vals_a, vals_b, strict=True)
            )
        except TypeError:
            return False

    if kind_a != "numeric":
        return False

    if not (np.all(np.isfinite(vals_a)) and np.all(np.isfinite(vals_b))):
        return False

    attrs_a = coord_a.get("attrs") or {}
    attrs_b = coord_b.get("attrs") or {}
    units_a = (_decode_str_attr(attrs_a.get("units")) or "").strip()
    units_b = (_decode_str_attr(attrs_b.get("units")) or "").strip()
    if not units_a or not units_b:
        return False

    is_ref_a = " since " in units_a.lower()
    is_ref_b = " since " in units_b.lower()
    if is_ref_a != is_ref_b:
        return False

    cal_a = _normalize_cf_calendar(_decode_str_attr(attrs_a.get("calendar")))
    cal_b = _normalize_cf_calendar(_decode_str_attr(attrs_b.get("calendar")))
    if cal_a != cal_b:
        return False

    if is_ref_a:
        try:
            dates_a = _cf_num2date(vals_a, units_a, calendar=cal_a)
            dates_b = _cf_num2date(vals_b, units_b, calendar=cal_b)
            return all(
                abs((da - db).total_seconds()) <= 1e-6
                for da, db in zip(dates_a, dates_b, strict=True)
            )
        except (ValueError, TypeError, OverflowError, RuntimeError):
            return False

    # Elapsed duration units (no reference epoch): require recognized time units.
    norm_a = _normalize_unit(units_a)
    norm_b = _normalize_unit(units_b)
    scale_a = _DURATION_UNIT_SECONDS.get(norm_a)
    scale_b = _DURATION_UNIT_SECONDS.get(norm_b)
    if scale_a is not None and scale_b is not None:
        return bool(np.allclose(vals_a * scale_a, vals_b * scale_b, rtol=0.0, atol=1e-6))
    return False


def _validate_selected_time_axes(
    data: Mapping[str, Any],
    selected: Collection[str],
) -> None:
    """Require selected fields on different time axes or auxiliary time refs to be coherent."""
    if not selected:
        return
    unsupported_time_refs = data.get("var_unsupported_time_refs") or {}
    for name in selected:
        bad_refs = unsupported_time_refs.get(name)
        if bad_refs:
            ref_desc = ", ".join(f"'{rname}' with dims {rdims}" for rname, rdims in bad_refs)
            raise ValueError(
                f"Field '{name}' explicitly references unsupported CF time coordinate(s) "
                f"{ref_desc}; only 0D scalar or 1D coordinates matching the field's leading "
                f"time dimension are supported"
            )
    var_time_dims = data.get("var_time_dims") or {}
    if not var_time_dims:
        return
    var_time_coord_keys = data.get("var_time_coord_keys") or {}
    time_coords = data.get("time_coords") or {}
    selected_time_axes: list[tuple[str, str, int, tuple[str, ...]]] = []
    for name in selected:
        info = var_time_dims.get(name)
        if info is not None:
            tdim, tlen = info
            keys = tuple(var_time_coord_keys.get(name) or (tdim,))
            selected_time_axes.append((name, tdim, int(tlen), keys))
            axis_keys = tuple(
                k for k in keys if (time_coords.get(k) or {}).get("dims", (tdim,)) != ()
            )
            if len(axis_keys) > 1:
                first_key = axis_keys[0]
                for other_key in axis_keys[1:]:
                    if not _time_coords_equivalent(
                        time_coords.get(first_key), time_coords.get(other_key)
                    ):
                        raise ValueError(
                            f"Field '{name}' references ambiguous or incompatible CF time "
                            f"coordinates '{first_key}' and '{other_key}' on time dimension "
                            f"'{tdim}'"
                        )
    if len(selected_time_axes) <= 1:
        return

    ref_name, ref_dim, ref_len, ref_keys = selected_time_axes[0]
    checked_keys: set[tuple[str, ...]] = {ref_keys}
    for name, tdim, tlen, keys in selected_time_axes[1:]:
        if tlen != ref_len:
            raise ValueError(
                f"Selected fields use incoherent time dimensions: '{ref_name}' uses "
                f"'{ref_dim}' (length {ref_len}) while '{name}' uses '{tdim}' "
                f"(length {tlen})"
            )
        if keys in checked_keys:
            continue
        if len(keys) != len(ref_keys) or not all(
            rk == k or _time_coords_equivalent(time_coords.get(rk), time_coords.get(k))
            for rk, k in zip(ref_keys, keys, strict=True)
        ):
            ref_label = ref_keys[0] if len(ref_keys) == 1 else ", ".join(ref_keys)
            cur_label = keys[0] if len(keys) == 1 else ", ".join(keys)
            kind_label = "time dimensions" if tdim != ref_dim else "time coordinates"
            raise ValueError(
                f"Selected fields use different {kind_label} '{ref_label}' ('{ref_name}') "
                f"and '{cur_label}' ('{name}') with incompatible or unproven equivalent time "
                f"coordinates; align fields onto a single coherent time axis first"
            )
        checked_keys.add(keys)


def _resolve_selected_time_coord(
    data: Mapping[str, Any],
    selected: Collection[str],
    *,
    allow_missing: bool = False,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Resolve the shared 1D numeric CF time coordinate for ``selected`` time-bearing fields.

    Selects time coordinates strictly from each field's CF ``coordinates``
    references and leading time dimension (``var_time_coord_keys`` /
    ``var_time_dims`` -> ``time_coords``), without falling back to an unrelated
    dataset ``time`` variable. Requires all referenced 1D time coordinates within
    and across selected fields to be numeric and mutually equivalent.
    """
    if not selected:
        return None, {}
    var_time_dims = data.get("var_time_dims") or {}
    var_time_coord_keys = data.get("var_time_coord_keys") or {}
    time_coords = data.get("time_coords") or {}

    selected_entries: list[tuple[str, str, int, tuple[str, ...]]] = []
    for name in sorted(selected):
        info = var_time_dims.get(name)
        if info is None:
            continue
        tdim, tlen = info
        all_keys = tuple(var_time_coord_keys.get(name) or (tdim,))
        axis_keys = tuple(
            k for k in all_keys if (time_coords.get(k) or {}).get("dims", (tdim,)) != ()
        )
        if not axis_keys:
            axis_keys = (tdim,)
        selected_entries.append((name, tdim, int(tlen), axis_keys))

    if not selected_entries:
        raw_time = data.get("time")
        return (
            (_unmask_float64(raw_time) if raw_time is not None else None),
            dict(data.get("time_attrs") or {}),
        )

    if not time_coords:
        unique_keys = {k for _, _, _, keys in selected_entries for k in keys}
        raw_time = data.get("time")
        if unique_keys == {"time"} and raw_time is not None:
            return _unmask_float64(raw_time), dict(data.get("time_attrs") or {})
        if allow_missing:
            return None, {}
        first_name, _, _, first_keys = selected_entries[0]
        raise ValueError(
            f"Time-varying field '{first_name}' references missing CF time coordinate "
            f"'{first_keys[0]}'"
        )

    resolved: list[tuple[str, str, int, Mapping[str, Any]]] = []
    missing_refs: list[tuple[str, str]] = []
    for name, _tdim, tlen, axis_keys in selected_entries:
        for key in axis_keys:
            entry = time_coords.get(key)
            if entry is None or entry.get("kind") == "missing":
                missing_refs.append((name, key))
                continue
            if entry.get("kind") != "numeric" or entry.get("values") is None:
                raise ValueError(
                    f"Time-varying field '{name}' references unsupported non-numeric CF time "
                    f"coordinate '{key}' (kind={entry.get('kind')!r})"
                )
            vals = np.asarray(entry["values"])
            if vals.ndim != 1 or int(vals.shape[0]) != tlen:
                raise ValueError(
                    f"Time-varying field '{name}' references CF time coordinate '{key}' with "
                    f"shape {vals.shape}, expected ({tlen},)"
                )
            resolved.append((name, key, tlen, entry))

    if missing_refs:
        if allow_missing and not resolved:
            return None, {}
        m_name, m_key = missing_refs[0]
        if resolved:
            r_name, r_key, _, _ = resolved[0]
            raise ValueError(
                f"Selected fields have inconsistent CF time coordinates: '{r_name}' uses "
                f"'{r_key}' while '{m_name}' references missing time coordinate '{m_key}'"
            )
        raise ValueError(
            f"Time-varying field '{m_name}' references missing CF time coordinate '{m_key}'"
        )

    ref_name, ref_key, ref_len, ref_entry = resolved[0]
    checked_keys: set[str] = {ref_key}
    for name, key, tlen, entry in resolved[1:]:
        if tlen != ref_len:
            raise ValueError(
                f"Selected fields use incoherent time lengths: '{ref_name}' ({ref_len}) "
                f"vs '{name}' ({tlen})"
            )
        if key in checked_keys:
            continue
        if not _time_coords_equivalent(ref_entry, entry):
            raise ValueError(
                f"Selected fields reference ambiguous or incompatible CF time coordinates "
                f"'{ref_key}' ('{ref_name}') and '{key}' ('{name}'); align fields onto a "
                f"single coherent time coordinate first"
            )
        checked_keys.add(key)

    return _unmask_float64(ref_entry["values"]), dict(ref_entry.get("attrs") or {})


def _validate_io_field_axes(
    data: Mapping[str, Any],
    selected: Collection[str],
    *,
    allow_time_axis: bool = False,
) -> None:
    """Validate selected field labels and grid identity; do not guess axis order."""
    _validate_selected_time_axes(data, selected)
    field_dims = data.get("var_dims") or {}
    time_dims = data.get("time_dims")
    var_time_dims = data.get("var_time_dims") or {}
    coord_dims = data.get("coord_dims") or {}
    explicit = data.get("explicit_coord_dims") or set()
    packed = data.get("packed_fields") or set()
    equivalent = data.get("equivalent_sigma_fields") or set()
    coord_attrs = data.get("coord_attrs") or {}
    var_attrs = data.get("var_attrs") or {}
    chosen = data.get("chosen_coords") or {}
    physical = data.get("physical_coords") or {}
    mappings = data.get("grid_mapping_types") or {}
    refs_by_name = data.get("var_coordinate_refs") or {}
    snapshots = data.get("var_snapshots") or {}
    duplicates = set(selected) & (data.get("var_diagnostic_duplicate_conflicts") or set())
    if duplicates:
        raise ValueError(
            f"Selected GRIB diagnostic fields {sorted(duplicates)} have competing records"
        )
    conflict = set(selected) & (data.get("var_snapshot_conflicts") or set())
    if conflict:
        raise ValueError(
            f"Selected GRIB fields {sorted(conflict)} have different snapshot times across levels"
        )
    selected_times = [(name, snapshots[name]) for name in selected if name in snapshots]
    if selected_times and any(t != selected_times[0][1] for _, t in selected_times[1:]):
        raise ValueError(
            "Selected GRIB fields have different snapshot times, forecast steps or ensemble members"
        )
    if selected and data.get("sigma_half") is not None:
        _validate_physical_coord_metadata("sigma_half", coord_attrs.get("sigma_half") or {})
    for name in selected:
        if name in packed:
            raise ValueError(
                f"Field '{name}' has undecoded CF packing/missing-value attributes; decode CF first"
            )
        dims = field_dims.get(name)
        if dims is None:
            continue
        if (
            allow_time_axis
            and len(dims) in (3, 4)
            and (
                _is_time_dim(dims[0], time_dims)
                or (name in var_time_dims and dims[0] == var_time_dims[name][0])
            )
        ):
            dims = dims[1:]
        if len(dims) not in (2, 3):
            continue
        roles = ("sigma", "lat", "lon") if len(dims) == 3 else ("lat", "lon")
        attrs = var_attrs.get(name) or {}
        mapping = _decode_str_attr(attrs.get("grid_mapping"))
        if mapping is not None and mappings.get(mapping) != "latitude_longitude":
            raise ValueError(
                f"Field '{name}' has unsupported grid mapping {mapping!r}; regrid to geographic axes"  # noqa: E501
            )
        refs = _decode_str_attr(refs_by_name.get(name) or attrs.get("coordinates"))
        for ref in refs.split() if refs else ():
            role = physical.get(ref)
            if (
                role in roles
                and ref != chosen.get(role)
                and not (role == "sigma" and ref == dims[0] and name in equivalent)
            ):
                raise ValueError(
                    f"Field '{name}' explicitly refers to alternate {role} coordinate '{ref}'"
                )
        for actual, role in zip(dims, roles, strict=False):
            _validate_physical_coord_metadata(role, coord_attrs.get(role) or {})
            expected = coord_dims.get(role)
            if expected is not None and actual != expected:
                if role == "sigma" and name in equivalent:
                    continue
                raise ValueError(
                    f"Field '{name}' dimension order/coordinate axis mismatch: expected {role} dimension '{expected}', got '{actual}'"  # noqa: E501
                )
            if expected is None and (
                actual in explicit
                or any(actual in names and other != role for other, names in _COORD_ALIASES.items())
            ):
                raise ValueError(
                    f"Field '{name}' has unrecognized {role} coordinate dimension '{actual}'"
                )


def _squeeze_singleton_time(
    arr: np.ndarray,
    dims: Sequence[str],
    *,
    time_dims: Collection[str] | None = None,
) -> np.ndarray:
    """Squeeze a leading singleton time dimension from 3D/4D arrays."""
    if arr.ndim in (3, 4) and dims and _is_time_dim(dims[0], time_dims) and arr.shape[0] == 1:
        arr = arr[0]
    return np.ascontiguousarray(arr)


# ---------------------------------------------------------------------------
# NetCDF4 I/O
# ---------------------------------------------------------------------------


def _validate_damping_profile_metadata(
    data: Mapping[str, Any], profile_names: Collection[str]
) -> None:
    """Validate rate units and vertical axis identity for persisted 1D damping profiles."""
    if not profile_names:
        return
    profile_attrs = data.get("damping_profile_attrs") or {}
    profile_dims = data.get("damping_profile_dims") or {}
    profile_refs = data.get("damping_profile_coordinate_refs") or {}
    coord_dims = data.get("coord_dims") or {}
    chosen = data.get("chosen_coords") or {}
    physical = data.get("physical_coords") or {}
    expected_sigma_dim = coord_dims.get("sigma")

    for pname in profile_names:
        pattrs = profile_attrs.get(pname) or {}
        if "units" in pattrs and pattrs["units"] is not None:
            raw_units = _decode_str_attr(pattrs["units"])
            if raw_units is None or not _is_si_unit(raw_units, "s-1"):
                raise ValueError(
                    f"Persisted damping profile '{pname}' has unsupported units "
                    f"{pattrs['units']!r}; expected 's-1'"
                )

        pdims = profile_dims.get(pname)
        if pdims is not None:
            if len(pdims) != 1:
                raise ValueError(
                    f"Persisted damping profile '{pname}' must be 1D along the selected "
                    f"sigma axis, got dimensions {pdims}"
                )
            actual_dim = pdims[0]
            if expected_sigma_dim is None:
                raise ValueError(
                    f"Persisted damping profile '{pname}' on dimension '{actual_dim}' "
                    f"cannot be matched without a selected sigma coordinate axis"
                )
            if actual_dim != expected_sigma_dim:
                raise ValueError(
                    f"Persisted damping profile '{pname}' dimension mismatch: expected "
                    f"selected sigma dimension '{expected_sigma_dim}', got '{actual_dim}'"
                )

        refs = _decode_str_attr(profile_refs.get(pname) or pattrs.get("coordinates"))
        for ref in refs.split() if refs else ():
            if physical.get(ref) == "sigma" and ref != chosen.get("sigma"):
                raise ValueError(
                    f"Persisted damping profile '{pname}' explicitly refers to alternate "
                    f"sigma coordinate '{ref}'"
                )


def _validate_damping_profiles(
    damping_profiles: Mapping[str, np.ndarray] | None,
    nlev: int | None,
    sigma: np.ndarray | None,
) -> dict[str, np.ndarray]:
    """Validate optional 1D per-level damping profile arrays for NetCDF4/xarray export."""
    if not damping_profiles:
        return {}
    validated: dict[str, np.ndarray] = {}
    for name, raw in damping_profiles.items():
        if name not in _DAMPING_PROFILE_NAME_SET:
            raise ValueError(
                f"Unknown damping profile {name!r}; expected one of: "
                f"{', '.join(DAMPING_PROFILE_NAMES)}"
            )
        if raw is None:
            continue
        if sigma is None or nlev is None:
            raise ValueError(
                f"1D damping profile '{name}' requires a sigma coordinate of matching length"
            )
        arr = _unmask_float64(raw)
        if arr.ndim != 1 or arr.shape != (nlev,):
            raise ValueError(
                f"Damping profile '{name}' must be 1D with length {nlev}, got shape {arr.shape}"
            )
        if not np.all(np.isfinite(arr) & (arr >= 0.0)):
            raise ValueError(f"Damping profile '{name}' must contain only finite values >= 0")
        validated[name] = np.ascontiguousarray(arr)
    return validated


def _prepare_dataset_write(
    fields: Mapping[str, np.ndarray],
    sigma: np.ndarray | None,
    sigma_half: np.ndarray | None,
    lat: np.ndarray | None,
    lon: np.ndarray | None,
    time: np.ndarray | None,
    time_origin: str | None,
    calendar: str,
    damping_profiles: Mapping[str, np.ndarray] | None,
    *,
    var_dims: Mapping[str, Sequence[str]] | None = None,
) -> tuple[list[tuple[str, np.ndarray, dict[str, Any]]], dict[str, np.ndarray], bool]:
    """Validate dataset write inputs and assemble ordered coordinates and damping arrays."""
    allow_negative_time = time_origin is not None
    nlev, nlat, nlon = _validate_and_infer_dims(
        fields,
        sigma,
        lat,
        lon,
        sigma_half=sigma_half,
        time=time,
        allow_negative_time=allow_negative_time,
        var_dims=var_dims,
    )
    sig_arr, lat_arr, lon_arr = _resolve_coords(nlev, nlat, nlon, sigma, lat, lon)
    sh_arr = _unmask_float64(sigma_half) if sigma_half is not None else None
    time_arr = (
        _validate_time_coord(time, allow_negative=allow_negative_time) if time is not None else None
    )
    time_meta = (
        _resolve_time_meta(time_origin, calendar)
        if (time_arr is not None or time_origin is not None)
        else None
    )
    dp_arrays = _validate_damping_profiles(damping_profiles, nlev, sig_arr)
    coord_entries = [
        (
            cname,
            cvals,
            dict(time_meta)
            if cname == "time" and time_meta is not None
            else dict(_COORD_META[cname]),
        )
        for cname, cvals in (
            ("time", time_arr),
            ("sigma", sig_arr),
            ("sigma_half", sh_arr),
            ("lat", lat_arr),
            ("lon", lon_arr),
        )
        if cvals is not None
    ]
    return coord_entries, dp_arrays, time_arr is not None


def _validate_netcdf_compression_options(
    *,
    zlib: bool,
    complevel: int,
    shuffle: bool,
) -> tuple[bool, int, bool]:
    """Validate NetCDF4 compression filter arguments."""
    if not isinstance(zlib, bool):
        raise TypeError(f"zlib must be a bool, got {type(zlib).__name__}")
    if not isinstance(shuffle, bool):
        raise TypeError(f"shuffle must be a bool, got {type(shuffle).__name__}")
    if isinstance(complevel, bool) or not isinstance(complevel, (int, np.integer)):
        raise TypeError(f"complevel must be an integer in [0, 9], got {type(complevel).__name__}")
    complevel_int = int(complevel)
    if complevel_int < 0 or complevel_int > 9:
        raise ValueError(f"complevel must be between 0 and 9, got {complevel_int}")
    return zlib, complevel_int, shuffle


# NetCDF4/HDF5 enforces a hard < 4 GiB (2**32 - 1 bytes) limit per chunk.
_NETCDF4_MAX_CHUNK_BYTES = (1 << 32) - 1
_NETCDF4_FLOAT64_ITEMSIZE = np.dtype(np.float64).itemsize


def _validate_var_chunksizes(
    name: str,
    raw_chunks: Sequence[int],
    shape: tuple[int, ...],
) -> tuple[int, ...]:
    """Validate an explicit chunk-shape sequence against a variable's array shape."""
    if isinstance(raw_chunks, (str, bytes)) or not isinstance(raw_chunks, Sequence):
        raise TypeError(
            f"chunksizes for '{name}' must be a sequence of positive integers, "
            f"got {type(raw_chunks).__name__}"
        )
    if len(raw_chunks) != len(shape):
        raise ValueError(
            f"chunksizes for '{name}' must have length {len(shape)} (matching shape {shape}), "
            f"got {len(raw_chunks)}"
        )
    validated: list[int] = []
    for axis, (chunk_dim, dim_len) in enumerate(zip(raw_chunks, shape, strict=True)):
        if isinstance(chunk_dim, bool) or not isinstance(chunk_dim, (int, np.integer)):
            raise TypeError(
                f"chunksizes for '{name}' axis {axis} must be an integer, "
                f"got {type(chunk_dim).__name__}"
            )
        chunk_int = int(chunk_dim)
        if chunk_int <= 0:
            raise ValueError(
                f"chunksizes for '{name}' axis {axis} must be positive, got {chunk_int}"
            )
        if chunk_int > dim_len:
            raise ValueError(
                f"chunksizes for '{name}' axis {axis} ({chunk_int}) exceeds "
                f"dimension length ({dim_len}) for shape {shape}"
            )
        validated.append(chunk_int)
    chunk_tuple = tuple(validated)
    chunk_bytes = math.prod(chunk_tuple) * _NETCDF4_FLOAT64_ITEMSIZE
    if chunk_bytes > _NETCDF4_MAX_CHUNK_BYTES:
        raise ValueError(
            f"chunksizes for '{name}' ({chunk_tuple}) requires {chunk_bytes} bytes per chunk, "
            f"exceeding NetCDF4's maximum chunk size of {_NETCDF4_MAX_CHUNK_BYTES} bytes"
        )
    return chunk_tuple


def _default_field_chunksizes(
    dims: tuple[str, ...],
    shape: tuple[int, ...],
    *,
    zlib: bool,
    itemsize: int = _NETCDF4_FLOAT64_ITEMSIZE,
) -> tuple[int, ...] | None:
    """Return time-1 default chunks for compressed 3D/4D trajectories, else None.

    When a full single-timestep spatial slice would exceed NetCDF4's 4 GiB chunk
    size limit, the largest spatial chunk dimension is repeatedly halved while
    preserving ``time=1`` chunking.
    """
    if (
        zlib
        and len(shape) in (3, 4)
        and dims
        and dims[0] == "time"
        and all(dim_len > 0 for dim_len in shape)
    ):
        max_elements = _NETCDF4_MAX_CHUNK_BYTES // itemsize
        chunks = [1, *shape[1:]]
        while math.prod(chunks) > max_elements:
            largest_axis = max(range(1, len(chunks)), key=lambda i: chunks[i])
            chunks[largest_axis] = max(1, chunks[largest_axis] // 2)
        return tuple(chunks)
    return None


def _resolve_netcdf_chunksizes(
    chunksizes: Mapping[str, Sequence[int] | None] | Sequence[int] | None,
    field_specs: Sequence[tuple[str, tuple[str, ...], tuple[int, ...]]],
    dp_shapes: Mapping[str, tuple[int, ...]],
    *,
    zlib: bool,
) -> tuple[dict[str, tuple[int, ...] | None], dict[str, tuple[int, ...] | None]]:
    """Validate and resolve per-variable NetCDF4 chunksizes for fields and damping profiles."""
    field_names = {name for name, _, _ in field_specs}
    known_names = field_names | set(dp_shapes)
    explicit_map: dict[str, Sequence[int] | None] = {}
    global_chunks: Sequence[int] | None = None

    if chunksizes is not None:
        if isinstance(chunksizes, Mapping):
            for key, val in chunksizes.items():
                if not isinstance(key, str):
                    raise TypeError(
                        f"chunksizes mapping keys must be strings, got {type(key).__name__}"
                    )
                if key not in known_names:
                    raise ValueError(
                        f"Unknown variable {key!r} in chunksizes; "
                        f"expected one of: {', '.join(sorted(known_names))}"
                    )
                explicit_map[key] = val
        elif isinstance(chunksizes, (str, bytes)) or not isinstance(chunksizes, Sequence):
            raise TypeError(
                "chunksizes must be None, a sequence of positive integers, or a mapping of "
                f"variable name to chunk sequence, got {type(chunksizes).__name__}"
            )
        else:
            global_chunks = chunksizes

    field_chunks: dict[str, tuple[int, ...] | None] = {}
    for name, dims, shape in field_specs:
        if name in explicit_map:
            raw = explicit_map[name]
            field_chunks[name] = (
                _default_field_chunksizes(dims, shape, zlib=zlib)
                if raw is None
                else _validate_var_chunksizes(name, raw, shape)
            )
        elif global_chunks is not None:
            field_chunks[name] = _validate_var_chunksizes(name, global_chunks, shape)
        else:
            field_chunks[name] = _default_field_chunksizes(dims, shape, zlib=zlib)

    dp_chunks: dict[str, tuple[int, ...] | None] = {}
    for pname, pshape in dp_shapes.items():
        raw = explicit_map.get(pname)
        dp_chunks[pname] = None if raw is None else _validate_var_chunksizes(pname, raw, pshape)

    return field_chunks, dp_chunks


def write_netcdf(
    path: str | Path,
    fields: Mapping[str, np.ndarray],
    *,
    sigma: np.ndarray | None = None,
    sigma_half: np.ndarray | None = None,
    lat: np.ndarray | None = None,
    lon: np.ndarray | None = None,
    time: np.ndarray | None = None,
    time_origin: str | None = None,
    calendar: str = "proleptic_gregorian",
    attrs: Mapping[str, Any] | None = None,
    var_attrs: Mapping[str, Mapping[str, Any]] | None = None,
    var_dims: Mapping[str, Sequence[str]] | None = None,
    damping_profiles: Mapping[str, np.ndarray] | None = None,
    zlib: bool = True,
    complevel: int = 4,
    shuffle: bool = True,
    chunksizes: Mapping[str, Sequence[int] | None] | Sequence[int] | None = None,
) -> Path:
    """Write dry-LBM fields and coordinates to a NetCDF4 file.

    Parameters
    ----------
    path : str or Path
        Output ``.nc`` file path.
    fields : Mapping[str, np.ndarray]
        Dictionary of 2D ``(nlat, nlon)`` or 3D ``(nlev, nlat, nlon)`` arrays,
        or (when ``time`` is provided) 3D ``(ntime, nlat, nlon)`` and 4D
        ``(ntime, nlev, nlat, nlon)`` trajectory arrays.
    sigma : np.ndarray, optional
        1D vertical sigma coordinates of shape ``(nlev,)``. Required for 3D
        spatial (or 4D time-dependent) fields.
    sigma_half : np.ndarray, optional
        1D vertical half-level sigma interfaces of shape ``(nlev + 1,)``.
    lat : np.ndarray, optional
        1D latitude coordinates in degrees of shape ``(nlat,)``. When omitted,
        defaults to ascending south-to-north Gaussian latitudes for even
        ``nlat >= 2`` and uniform cell-centered south-to-north latitudes for
        odd ``nlat``, matching ``DryLBM.lat``.
    lon : np.ndarray, optional
        1D longitude coordinates in degrees of shape ``(nlon,)``.
    time : np.ndarray, optional
        1D finite elapsed time coordinate in seconds of shape ``(ntime,)``.
    attrs : Mapping[str, Any], optional
        Global attributes to attach to the NetCDF dataset.
    var_attrs : Mapping[str, Mapping[str, Any]], optional
        ``long_name``, ``standard_name`` and ``units`` per variable, as returned by
        :func:`read_netcdf`. The defaults of :data:`FIELD_META` fill in what is missing,
        except for variables whose attributes given here describe another quantity or
        unit. Values are not converted.
    var_dims : Mapping[str, Sequence[str]], optional
        Explicit canonical CF-1.8 dimension tuples per variable (for example
        ``("sigma", "lat", "lon")`` for a static 3D field alongside time-varying
        fields in the same dataset).
    damping_profiles : Mapping[str, np.ndarray], optional
        Optional 1D per-level damping profile arrays on ``sigma``.
    zlib : bool, default True
        Enable HDF5 deflate (zlib) compression for data variables and 1D
        damping profiles. When ``False`` and ``chunksizes`` is ``None``, data
        variables are written as contiguous uncompressed float64 arrays.
        Coordinate variables are always written uncompressed.
    complevel : int, default 4
        HDF5 zlib compression level from ``0`` to ``9`` (used when
        ``zlib=True``).
    shuffle : bool, default True
        Enable the HDF5 byte-shuffle filter alongside zlib compression (used
        when ``zlib=True``).
    chunksizes : Sequence[int] or Mapping[str, Sequence[int] | None], optional
        Explicit HDF5 chunk dimensions, either as a sequence applied to all
        data fields or as a per-variable mapping. When ``None`` and
        ``zlib=True``, time-varying 3D ``(time, lat, lon)`` and 4D
        ``(time, sigma, lat, lon)`` variables default to time-1 chunking
        ``(1, *shape[1:])`` for fast single-step reads.
    """
    zlib_flag, complevel_int, shuffle_flag = _validate_netcdf_compression_options(
        zlib=zlib,
        complevel=complevel,
        shuffle=shuffle,
    )
    nc = _import_netcdf4()

    coord_entries, dp_arrays, has_time = _prepare_dataset_write(
        fields,
        sigma,
        sigma_half,
        lat,
        lon,
        time,
        time_origin,
        calendar,
        damping_profiles,
        var_dims=var_dims,
    )

    field_meta: list[tuple[str, tuple[str, ...], tuple[int, ...], dict[str, Any]]] = []
    for name, arr in fields.items():
        shape = tuple(
            int(dim_len)
            for dim_len in (arr.shape if isinstance(arr, np.ndarray) else np.shape(arr))
        )
        ndim = len(shape)
        field_dims = _resolve_output_field_dims(name, ndim, has_time=has_time, var_dims=var_dims)
        dims, vattrs = _resolve_field_var_attrs(
            name, ndim, var_attrs, has_time=has_time, dims=field_dims, sanitize_nc=True
        )
        field_meta.append((name, dims, shape, vattrs))

    field_chunks, dp_chunks = _resolve_netcdf_chunksizes(
        chunksizes,
        [(name, dims, shape) for name, dims, shape, _ in field_meta],
        {pname: parr.shape for pname, parr in dp_arrays.items()},
        zlib=zlib_flag,
    )

    compression_kwargs: dict[str, Any] = (
        {"zlib": True, "complevel": complevel_int, "shuffle": shuffle_flag} if zlib_flag else {}
    )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with _atomic_temp_file_in_private_dir(out_path) as tmp_nc_path:
        with nc.Dataset(str(tmp_nc_path), "w", format="NETCDF4") as ds:
            ds.setncattr("Conventions", "CF-1.8")
            ds.setncattr("source", "OpenLBM")
            if attrs:
                for k, v in attrs.items():
                    if v is not None:
                        ds.setncattr(k, _sanitize_nc_attr(v))

            for cname, cvals, cmeta in coord_entries:
                ds.createDimension(cname, len(cvals))
                cvar = ds.createVariable(cname, "f8", (cname,))
                for attr_k, attr_v in cmeta.items():
                    setattr(cvar, attr_k, attr_v)
                cvar[:] = cvals

            for name, dims, _shape, vattrs in field_meta:
                var_kwargs = dict(compression_kwargs)
                var_chunk = field_chunks[name]
                if var_chunk is not None:
                    var_kwargs["chunksizes"] = var_chunk
                var = ds.createVariable(name, "f8", dims, **var_kwargs)
                for attr_k, attr_v in vattrs.items():
                    setattr(var, attr_k, attr_v)
                var[:] = _unmask_float64(fields[name])

            for pname, parr in dp_arrays.items():
                dp_kwargs = dict(compression_kwargs)
                dp_chunk = dp_chunks[pname]
                if dp_chunk is not None:
                    dp_kwargs["chunksizes"] = dp_chunk
                pvar = ds.createVariable(pname, "f8", ("sigma",), **dp_kwargs)
                for attr_k, attr_v in _DAMPING_PROFILE_META[pname].items():
                    setattr(pvar, attr_k, attr_v)
                pvar[:] = parr

    return out_path


def _normalize_variable_allowlist(variables: Collection[str] | None) -> frozenset[str] | None:
    """Validate and normalize an optional variable-name allow-list."""
    if variables is None:
        return None
    if isinstance(variables, (str, bytes)):
        raise TypeError(
            "variables must be a collection of variable names (e.g. ('T', 'u')), not str or bytes"
        )
    return frozenset(str(name) for name in variables)


def _normalize_time_slices(time_slices: Mapping[str, int] | None) -> dict[str, int]:
    """Validate and normalize an optional per-variable leading time-index mapping."""
    if time_slices is None:
        return {}
    if not isinstance(time_slices, Mapping):
        raise TypeError("time_slices must be a mapping of variable name to integer time index")
    normalized: dict[str, int] = {}
    for name, idx in time_slices.items():
        if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
            raise TypeError(f"time_slices[{name!r}] must be an integer, got {type(idx).__name__}")
        normalized[str(name)] = int(idx)
    return normalized


class _DatasetByteBudget:
    """Track cumulative uncompressed byte usage across variables in a dataset reader."""

    __slots__ = ("_backend", "_max_bytes", "total_bytes")

    def __init__(self, backend: str, max_bytes: int | None) -> None:
        self._backend = backend
        self._max_bytes = max_bytes
        self.total_bytes = 0

    def charge(
        self,
        name: str,
        var: Any = None,
        *,
        shape: tuple[int, ...] | None = None,
        element_bytes: int | None = None,
    ) -> None:
        resolved_shape = (
            tuple(int(d) for d in getattr(var, "shape", ())) if shape is None else shape
        )
        nbytes = _checked_var_bytes(
            var,
            resolved_shape,
            name=name,
            max_bytes=self._max_bytes,
            element_bytes=element_bytes,
        )
        if self._max_bytes is not None and self.total_bytes + nbytes > self._max_bytes:
            raise ValueError(
                f"Cumulative {self._backend} dataset size ({self.total_bytes + nbytes} bytes, "
                f"{(self.total_bytes + nbytes) / (1024**2):.2f} MiB) including variable "
                f"'{name}' with shape {resolved_shape} exceeds max_bytes={self._max_bytes} "
                f"({self._max_bytes / (1024**2):.2f} MiB)"
            )
        self.total_bytes += nbytes


def _validate_selected_variables(
    available_names: Iterable[str],
    selected_vars: frozenset[str] | None,
    *,
    backend: str,
) -> None:
    """Validate that every allow-listed variable is present in ``available_names``."""
    if selected_vars is None:
        return
    available_set = set(available_names)
    missing = sorted(selected_vars - available_set)
    if missing:
        raise ValueError(
            f"Requested variable(s) not found in {backend} dataset: {missing} "
            f"(available data variables: {sorted(available_set)})"
        )


def _discover_alt_vertical_coords(
    coord_specs: Mapping[str, tuple[str, Any]],
    data_vars: Sequence[Any],
    *,
    time_dims: Collection[str],
    already_budgeted: Collection[str],
    budget: _DatasetByteBudget,
    lookup: Callable[[str], Any],
    get_dims: Callable[[Any], Sequence[str]],
    get_attrs: Callable[[Any], Mapping[str, Any]],
    attrs_predicate: Callable[[Mapping[str, Any]], bool] | None = None,
    include_4d_time: bool = False,
) -> dict[str, Any]:
    """Discover and budget 1D alternate vertical coordinates matching sigma's shape."""
    alt_coords: dict[str, Any] = {}
    if "sigma" not in coord_specs:
        return alt_coords
    _sig_name, sig_var = coord_specs["sigma"]
    sig_shape = tuple(int(d) for d in getattr(sig_var, "shape", ()))
    sig_dims = tuple(get_dims(sig_var))
    charged = set(already_budgeted)
    for var in data_vars:
        shape = tuple(int(d) for d in getattr(var, "shape", ()))
        dims = tuple(get_dims(var))
        if len(shape) in (3, 4) and dims and _is_time_dim(dims[0], time_dims) and shape[0] == 1:
            shape, dims = shape[1:], dims[1:]
        if len(shape) == 3 and len(dims) == 3:
            vdim = dims[0]
        elif (
            include_4d_time
            and len(shape) == 4
            and len(dims) == 4
            and _is_time_dim(dims[0], time_dims)
        ):
            vdim = dims[1]
        else:
            continue
        if _is_time_dim(vdim, time_dims) or vdim in sig_dims or vdim in charged:
            continue
        own = lookup(vdim)
        if own is None:
            continue
        own_attrs = get_attrs(own)
        own_shape = tuple(int(d) for d in getattr(own, "shape", ()))
        if (
            own_shape == sig_shape
            and _detect_cf_vertical_coord_type(own_attrs) is None
            and (attrs_predicate is None or attrs_predicate(own_attrs))
            and _has_numeric_dtype(own)
        ):
            budget.charge(vdim, own)
            charged.add(vdim)
            alt_coords[vdim] = own
    return alt_coords


def _inspect_field_vertical_coords(
    three_d_var_names: Sequence[str],
    *,
    time_3d_var_names: Sequence[str] = (),
    var_dims: Mapping[str, tuple[str, ...]],
    fields: Mapping[str, np.ndarray],
    variables: Mapping[str, Any],
    coords: Mapping[str, Any],
    get_attrs: Callable[[Any], Mapping[str, Any]],
    get_dims: Callable[[Any], Sequence[str]],
    cached: dict[str, np.ndarray],
    sigma: np.ndarray | None,
    sigma_dim: str | None,
    var_vertical_coord_types: dict[str, str],
    equivalent_sigma_fields: set[str],
    skip_cached_fields: Collection[str] = (),
) -> None:
    """Classify vertical coordinates for 3D (and optional 4D time-varying) fields."""

    def _inspect_one(name: str, vdim: str | None) -> None:
        if vdim is not None and vdim in fields and vdim not in skip_cached_fields:
            cached.setdefault(vdim, fields[vdim])
        vtype = _vertical_type_of_field(
            vdim,
            variables,
            coords,
            get_attrs,
            cached,
            get_dims,
        )
        if vtype is not None:
            var_vertical_coord_types[name] = vtype
        elif sigma is not None and vdim != sigma_dim:
            equivalent_sigma_fields.add(name)

    for name in three_d_var_names:
        dims = var_dims[name]
        _inspect_one(name, dims[0] if len(dims) == 3 else None)

    for name in time_3d_var_names:
        dims = var_dims[name]
        _inspect_one(name, dims[1] if len(dims) == 4 else None)


def _apply_derived_vertical_coord_type(
    attrs: dict[str, Any],
    *,
    var_vertical_coord_types: Mapping[str, str],
    n_three_d_vars: int,
    sigma_coord_vtype: str | None,
) -> bool:
    """Derive and record ``attrs['vertical_coord_type']`` when not explicitly set."""
    explicit_dataset_vtype = (
        "vertical_coord_type" in attrs
        and attrs["vertical_coord_type"] is not None
        and str(attrs["vertical_coord_type"]).strip() != ""
    )
    if explicit_dataset_vtype:
        return False
    if n_three_d_vars:
        derived = _derived_vertical_type(var_vertical_coord_types, n_three_d_vars)
        if derived is not None:
            attrs["vertical_coord_type"] = derived
            return True
    elif sigma_coord_vtype is not None:
        attrs["vertical_coord_type"] = sigma_coord_vtype
        return True
    return False


def _build_dataset_read_result(
    *,
    fields: dict[str, np.ndarray],
    sigma: np.ndarray | None,
    sigma_half: np.ndarray | None,
    damping_profiles: dict[str, np.ndarray],
    damping_profile_attrs: dict[str, dict[str, Any]],
    damping_profile_dims: dict[str, tuple[str, ...]],
    damping_profile_coordinate_refs: dict[str, str],
    lat: np.ndarray | None,
    lon: np.ndarray | None,
    attrs: dict[str, Any],
    var_attrs: dict[str, dict[str, Any]],
    var_dims: dict[str, tuple[str, ...]],
    var_time_dims: dict[str, tuple[str, int]],
    var_time_coord_keys: dict[str, tuple[str, ...]],
    var_unsupported_time_refs: dict[str, tuple[tuple[str, tuple[str, ...]], ...]],
    time_coords: dict[str, dict[str, Any]],
    equivalent_sigma_fields: set[str],
    coord_info: Mapping[str, Any],
    var_vertical_coord_types: dict[str, str],
    vertical_coord_type_derived: bool,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the standardized dataset-reader return dictionary."""
    result: dict[str, Any] = {
        "fields": fields,
        "sigma": sigma,
        "sigma_half": sigma_half,
        "damping_profiles": damping_profiles,
        "damping_profile_attrs": damping_profile_attrs,
        "damping_profile_dims": damping_profile_dims,
        "damping_profile_coordinate_refs": damping_profile_coordinate_refs,
        "lat": lat,
        "lon": lon,
        "attrs": attrs,
        "var_attrs": var_attrs,
        "var_dims": var_dims,
        "var_time_dims": var_time_dims,
        "var_time_coord_keys": var_time_coord_keys,
        "var_unsupported_time_refs": var_unsupported_time_refs,
        "time_coords": time_coords,
        "equivalent_sigma_fields": equivalent_sigma_fields,
        **coord_info,
        "var_vertical_coord_types": var_vertical_coord_types,
        "vertical_coord_type_derived": vertical_coord_type_derived,
    }
    if extra:
        result.update(extra)
    return result


def _budget_dataset_variables(
    budget: _DatasetByteBudget,
    coord_specs: Mapping[str, tuple[str, Any]],
    sigma_half_var: Any,
    damping_profile_vars: Mapping[str, Any],
    data_vars: Sequence[tuple[str, Any]],
    *,
    time_var: Any = None,
    time_var_is_numeric: bool = True,
    shape_overrides: Mapping[str, tuple[int, ...]] | None = None,
) -> set[str]:
    """Validate 1D coordinate shapes and charge ``budget`` in canonical pre-read order."""
    charged: set[str] = set()
    for key in _COORD_ALIASES:
        if key in coord_specs:
            cname, cvar = coord_specs[key]
            _validate_1d_coord_shape(tuple(int(d) for d in getattr(cvar, "shape", ())), cname)
            budget.charge(cname, cvar)
            charged.add(cname)
    if sigma_half_var is not None:
        budget.charge("sigma_half", sigma_half_var)
        charged.add("sigma_half")
    if time_var is not None:
        if time_var_is_numeric:
            budget.charge("time", time_var)
        else:
            time_element_bytes = _validate_time_coord_backend_dtype(time_var, name="time")
            budget.charge(
                "time",
                shape=tuple(int(d) for d in getattr(time_var, "shape", ())),
                element_bytes=time_element_bytes,
            )
        charged.add("time")
    for pname, pvar in damping_profile_vars.items():
        budget.charge(pname, pvar)
        charged.add(pname)
    for name, var in data_vars:
        override = shape_overrides.get(name) if shape_overrides else None
        budget.charge(name, var, shape=override)
        charged.add(name)
    return charged


def _collect_var_time_info(
    data_vars: Sequence[tuple[str, Any]],
    *,
    lookup: Callable[[str], Any],
    get_dims: Callable[[Any], Sequence[str]],
    get_attrs: Callable[[Any], Mapping[str, Any]],
    get_coord_refs: Callable[[str, Any], str | None],
    time_dims: Collection[str],
    physical_coords: Mapping[str, str],
    get_encoding: Callable[[Any], Mapping[str, Any]] | None = None,
    get_extra_multidim_refs: Callable[[str, Any, tuple[str, ...]], tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Collect per-variable time dimension and coordinate metadata without reading array data."""
    var_time_dims: dict[str, tuple[str, int]] = {}
    var_time_coord_keys: dict[str, tuple[str, ...]] = {}
    var_unsupported_time_refs: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {}
    time_coord_expected_dims: dict[str, tuple[str, ...]] = {}
    enc_fn = get_encoding if get_encoding is not None else (lambda _v: {})
    for name, var in data_vars:
        shape = tuple(int(d) for d in getattr(var, "shape", ()))
        dims = tuple(get_dims(var))
        extra_refs = get_extra_multidim_refs(name, var, dims) if get_extra_multidim_refs else ()
        tinfo = _var_time_coord_info(
            shape,
            dims,
            get_coord_refs(name, var),
            lookup=lookup,
            get_attrs=get_attrs,
            get_encoding=enc_fn,
            time_dims=time_dims,
            physical_coords=physical_coords,
            extra_multidim_refs=extra_refs,
        )
        if tinfo is not None:
            tdim, tlen, tkeys, exp_dims, unsupported = tinfo
            if tdim is not None and tlen is not None:
                var_time_dims[name] = (tdim, tlen)
                var_time_coord_keys[name] = tkeys
                time_coord_expected_dims.update(exp_dims)
            if unsupported:
                var_unsupported_time_refs[name] = unsupported
    return {
        "var_time_dims": var_time_dims,
        "var_time_coord_keys": var_time_coord_keys,
        "var_unsupported_time_refs": var_unsupported_time_refs,
        "time_coord_expected_dims": time_coord_expected_dims,
        "distinct_time_keys": {key for keys in var_time_coord_keys.values() for key in keys},
    }


def _materialize_dataset_coords(
    coord_specs: Mapping[str, tuple[str, Any]],
    sigma_half_var: Any,
    damping_profile_vars: Mapping[str, Any],
    alt_coords: Mapping[str, Any],
    *,
    read_values: Callable[[Any], Any],
    get_attrs: Callable[[Any], Mapping[str, Any]],
    get_dims: Callable[[Any], Sequence[str]],
    get_encoding: Callable[[Any], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Materialize validated 1D coordinates, damping profiles, and alternate-coord cache."""
    axes = {
        role: _validate_1d_coord(
            _unmask_float64(read_values(coord_specs[role][1])), coord_specs[role][0]
        )
        if role in coord_specs
        else None
        for role in ("sigma", "lat", "lon")
    }
    sigma_half = (
        _unmask_float64(read_values(sigma_half_var)) if sigma_half_var is not None else None
    )
    damping_profiles: dict[str, np.ndarray] = {}
    damping_profile_attrs: dict[str, dict[str, Any]] = {}
    damping_profile_dims: dict[str, tuple[str, ...]] = {}
    damping_profile_coordinate_refs: dict[str, str] = {}
    for pname, pvar in damping_profile_vars.items():
        damping_profiles[pname] = _unmask_float64(read_values(pvar))
        pattrs = dict(get_attrs(pvar))
        damping_profile_attrs[pname] = pattrs
        damping_profile_dims[pname] = tuple(get_dims(pvar))
        prefs = _decode_str_attr(pattrs.get("coordinates"))
        if prefs is None and get_encoding is not None:
            prefs = _decode_str_attr(get_encoding(pvar).get("coordinates"))
        if prefs is not None:
            damping_profile_coordinate_refs[pname] = prefs

    sigma_coord_vtype = (
        _detect_cf_vertical_coord_type(get_attrs(coord_specs["sigma"][1]))
        if "sigma" in coord_specs
        else None
    )
    cached: dict[str, np.ndarray] = {
        name: _unmask_float64(read_values(var)) for name, var in alt_coords.items()
    }
    for role, axis in axes.items():
        if axis is not None:
            cached[coord_specs[role][0]] = axis

    return {
        "sigma": axes["sigma"],
        "lat": axes["lat"],
        "lon": axes["lon"],
        "sigma_half": sigma_half,
        "damping_profiles": damping_profiles,
        "damping_profile_attrs": damping_profile_attrs,
        "damping_profile_dims": damping_profile_dims,
        "damping_profile_coordinate_refs": damping_profile_coordinate_refs,
        "sigma_coord_vtype": sigma_coord_vtype,
        "cached": cached,
    }


def _classify_3d_field(
    name: str,
    ndim: int,
    dims: tuple[str, ...],
    time_dims: Collection[str],
    sigma_name: str | None,
    var_vertical_coord_types: dict[str, str],
    three_d_var_names: list[str],
    time_3d_var_names: list[str] | None = None,
) -> None:
    """Classify a materialized 3D (or optional 4D time-varying) field for vertical-coord checks."""
    if ndim == 3:
        if dims and _is_time_dim(dims[0], time_dims):
            if sigma_name is not None:
                var_vertical_coord_types[name] = f"{dims[0]} ({_OTHER_DIMENSION} '{sigma_name}')"
        else:
            three_d_var_names.append(name)
    elif time_3d_var_names is not None and ndim == 4 and dims and _is_time_dim(dims[0], time_dims):
        time_3d_var_names.append(name)


def _finalize_dataset_read(
    three_d_var_names: Sequence[str],
    fields: dict[str, np.ndarray],
    coord_data: Mapping[str, Any],
    time_info: Mapping[str, Any],
    attrs: dict[str, Any],
    var_attrs: dict[str, dict[str, Any]],
    var_dims: dict[str, tuple[str, ...]],
    time_coords: dict[str, dict[str, Any]],
    coord_info: Mapping[str, Any],
    var_vertical_coord_types: dict[str, str],
    *,
    variables: Mapping[str, Any],
    coords: Mapping[str, Any],
    get_attrs: Callable[[Any], Mapping[str, Any]],
    get_dims: Callable[[Any], Sequence[str]],
    time_3d_var_names: Sequence[str] = (),
    skip_cached_fields: Collection[str] = (),
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run vertical-coordinate inspection, derive dataset vtype, and assemble reader output."""
    equivalent_sigma_fields: set[str] = set()
    _inspect_field_vertical_coords(
        three_d_var_names,
        time_3d_var_names=time_3d_var_names,
        var_dims=var_dims,
        fields=fields,
        variables=variables,
        coords=coords,
        get_attrs=get_attrs,
        get_dims=get_dims,
        cached=coord_data["cached"],
        sigma=coord_data["sigma"],
        sigma_dim=coord_info["coord_dims"].get("sigma"),
        var_vertical_coord_types=var_vertical_coord_types,
        equivalent_sigma_fields=equivalent_sigma_fields,
        skip_cached_fields=skip_cached_fields,
    )
    vertical_coord_type_derived = _apply_derived_vertical_coord_type(
        attrs,
        var_vertical_coord_types=var_vertical_coord_types,
        n_three_d_vars=len(three_d_var_names),
        sigma_coord_vtype=coord_data["sigma_coord_vtype"],
    )
    return _build_dataset_read_result(
        fields=fields,
        attrs=attrs,
        var_attrs=var_attrs,
        var_dims=var_dims,
        time_coords=time_coords,
        equivalent_sigma_fields=equivalent_sigma_fields,
        coord_info=coord_info,
        var_vertical_coord_types=var_vertical_coord_types,
        vertical_coord_type_derived=vertical_coord_type_derived,
        extra=extra,
        **{k: v for k, v in coord_data.items() if k not in ("sigma_coord_vtype", "cached")},
        **{
            k: v
            for k, v in time_info.items()
            if k not in ("time_coord_expected_dims", "distinct_time_keys")
        },
    )


def _nc_attrs(var: Any) -> dict[str, Any]:
    """Return a plain dictionary of NetCDF attributes for ``var``."""
    return {k: var.getncattr(k) for k in var.ncattrs()}


@contextmanager
def _open_netcdf_dataset(path: str | Path) -> Iterator[Any]:
    """Open a NetCDF4 file for reading using ``openlbm.io.netCDF4.Dataset``."""
    nc = _import_netcdf4()
    with nc.Dataset(str(Path(path)), "r") as ds:
        yield ds


def _inspect_netcdf_data_vars(
    ds: Any,
) -> tuple[
    dict[str, tuple[int, ...]],
    dict[str, tuple[str, ...]],
    dict[str, dict[str, Any]],
    Collection[str],
]:
    """Inspect NetCDF non-coordinate data variable shapes, dims, and attrs without reading data."""
    time_dims = _collect_time_dims(ds.variables, lambda v: {k: v.getncattr(k) for k in v.ncattrs()})
    meta_shapes: dict[str, tuple[int, ...]] = {}
    meta_dims: dict[str, tuple[str, ...]] = {}
    meta_attrs: dict[str, dict[str, Any]] = {}
    for name, var in ds.variables.items():
        if name in _ALL_COORD_NAMES or name in _DAMPING_PROFILE_NAME_SET:
            continue
        v_attrs = {attr_name: var.getncattr(attr_name) for attr_name in var.ncattrs()}
        raw_dims = tuple(getattr(var, "dimensions", ()))
        if len(raw_dims) == 1 and (
            (name == raw_dims[0] and _is_time_dim(name, time_dims)) or _is_time_coord_attrs(v_attrs)
        ):
            continue
        shape = tuple(int(d) for d in getattr(var, "shape", ()))
        dims = raw_dims
        if len(shape) in (3, 4) and dims and _is_time_dim(dims[0], time_dims) and shape[0] == 1:
            shape = shape[1:]
            dims = dims[1:]
        meta_shapes[name] = shape
        meta_dims[name] = dims
        meta_attrs[name] = v_attrs
    return meta_shapes, meta_dims, meta_attrs, time_dims


def _read_netcdf_dataset(
    ds: Any,
    *,
    max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
    variables: Collection[str] | None = None,
    time_slices: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Read dry-LBM fields and coordinates from an already-open ``netCDF4.Dataset``."""
    limit_bytes = _validate_max_bytes(max_bytes)
    selected_vars = _normalize_variable_allowlist(variables)
    raw_time_slices = _normalize_time_slices(time_slices)

    fields: dict[str, np.ndarray] = {}
    var_attrs: dict[str, dict[str, Any]] = {}
    attrs: dict[str, Any] = {k: ds.getncattr(k) for k in ds.ncattrs()}
    budget = _DatasetByteBudget("NetCDF", limit_bytes)

    coord_info = _io_coordinate_info(ds.variables, ds.variables, _nc_attrs)
    time_dims = coord_info["time_dims"]

    data_var_entries: list[tuple[str, Any, dict[str, Any]]] = []
    for name, var in ds.variables.items():
        if name in _ALL_COORD_NAMES or name in _DAMPING_PROFILE_NAME_SET:
            continue
        v_attrs = _nc_attrs(var)
        if len(var.dimensions) == 1 and (
            (name == var.dimensions[0] and _is_time_dim(name, time_dims))
            or _is_time_coord_attrs(v_attrs)
        ):
            continue
        data_var_entries.append((name, var, v_attrs))

    if selected_vars is not None:
        _validate_selected_variables(
            (name for name, _, _ in data_var_entries), selected_vars, backend="NetCDF"
        )
        data_var_entries = [
            (name, var, v_attrs) for name, var, v_attrs in data_var_entries if name in selected_vars
        ]

    resolved_time_slices: dict[str, int] = {}
    if raw_time_slices:
        entry_by_name = {name: var for name, var, _ in data_var_entries}
        missing_slice_vars = sorted(set(raw_time_slices) - set(entry_by_name))
        if missing_slice_vars:
            raise ValueError(
                f"time_slices references variable(s) not selected from NetCDF dataset: "
                f"{missing_slice_vars}"
            )
        for name, tidx in raw_time_slices.items():
            var = entry_by_name[name]
            shape = tuple(int(d) for d in getattr(var, "shape", ()))
            dims = tuple(getattr(var, "dimensions", ()))
            if (
                not shape
                or not dims
                or len(dims) != len(shape)
                or not _is_time_dim(dims[0], time_dims)
            ):
                raise ValueError(
                    f"Cannot time-slice NetCDF variable '{name}' with dims {dims} and "
                    f"shape {shape}: missing leading time dimension"
                )
            ntime = shape[0]
            if tidx < -ntime or tidx >= ntime:
                raise ValueError(
                    f"time_index={tidx} is out of bounds for variable '{name}' "
                    f"with time dimension '{dims[0]}' of length {ntime}"
                )
            resolved_time_slices[name] = tidx + ntime if tidx < 0 else tidx

    # Validate 1D coordinate shapes, numeric dtypes, and cumulative byte budgets
    # from metadata BEFORE reading any NetCDF variable slices.
    coord_specs = {
        k: m
        for k, aliases in _COORD_ALIASES.items()
        if (m := next(((c, ds.variables[c]) for c in aliases if c in ds.variables), None))
    }
    sigma_half_var = ds.variables.get("sigma_half")
    time_var = ds.variables.get("time")
    if not (
        time_var is not None
        and len(getattr(time_var, "shape", ())) == 1
        and _has_numeric_dtype(time_var)
    ):
        time_var = None
    damping_profile_vars = {p: ds.variables[p] for p in DAMPING_PROFILE_NAMES if p in ds.variables}
    data_vars = [(name, var) for name, var, _ in data_var_entries]
    data_var_attrs = {name: v_attrs for name, _, v_attrs in data_var_entries}
    time_info = _collect_var_time_info(
        data_vars,
        lookup=ds.variables.get,
        get_dims=lambda v: getattr(v, "dimensions", ()),
        get_attrs=_nc_attrs,
        get_coord_refs=lambda name, _v: _decode_str_attr(data_var_attrs[name].get("coordinates")),
        time_dims=time_dims,
        physical_coords=coord_info["physical_coords"],
    )
    distinct_time_keys = time_info["distinct_time_keys"]
    time_coord_expected_dims = time_info["time_coord_expected_dims"]
    use_default_time_var = (
        not time_info["var_time_dims"] or bool(resolved_time_slices) or "time" in distinct_time_keys
    )
    budget_time_var = time_var if use_default_time_var else None
    shape_overrides = {
        name: tuple(int(d) for d in getattr(var, "shape", ()))[1:]
        for name, var in data_vars
        if name in resolved_time_slices
    }
    charged = _budget_dataset_variables(
        budget,
        coord_specs,
        sigma_half_var,
        damping_profile_vars,
        data_vars,
        time_var=budget_time_var,
        shape_overrides=shape_overrides,
    )

    extra_time_coord_vars: dict[str, Any] = {}
    load_time_coords = len(distinct_time_keys) > 1 or (
        bool(distinct_time_keys) and not resolved_time_slices
    )
    if load_time_coords:
        for tkey in sorted(distinct_time_keys):
            tvar = ds.variables.get(tkey)
            exp = time_coord_expected_dims.get(tkey)
            if tvar is None or (exp is not None and tuple(getattr(tvar, "dimensions", ())) != exp):
                continue
            if tkey not in charged and _has_numeric_dtype(tvar):
                budget.charge(tkey, tvar)
                charged.add(tkey)
                extra_time_coord_vars[tkey] = tvar

    alt_coords = _discover_alt_vertical_coords(
        coord_specs,
        [var for _, var in data_vars],
        time_dims=time_dims,
        already_budgeted=charged,
        budget=budget,
        lookup=ds.variables.get,
        get_dims=lambda v: getattr(v, "dimensions", ()),
        get_attrs=_nc_attrs,
        include_4d_time=True,
    )

    coord_data = _materialize_dataset_coords(
        coord_specs,
        sigma_half_var,
        damping_profile_vars,
        alt_coords,
        read_values=lambda v: v[:],
        get_attrs=_nc_attrs,
        get_dims=lambda v: v.dimensions,
    )
    raw_default_time = _unmask_float64(budget_time_var[:]) if budget_time_var is not None else None
    raw_default_time_attrs = _nc_attrs(budget_time_var) if budget_time_var is not None else {}

    var_dims: dict[str, tuple[str, ...]] = {}
    var_vertical_coord_types: dict[str, str] = {}
    three_d_var_names: list[str] = []
    time_3d_var_names: list[str] = []
    sigma_name = coord_info["chosen_coords"].get("sigma")
    for name, var, v_attrs in data_var_entries:
        if name in resolved_time_slices:
            arr = _unmask_float64(var[resolved_time_slices[name]])
            squeezed = np.ascontiguousarray(arr)
            dims = tuple(var.dimensions)[1:]
        else:
            arr = _unmask_float64(var[:])
            squeezed = _squeeze_singleton_time(arr, var.dimensions, time_dims=time_dims)
            dims = _io_field_dims(arr, var.dimensions, time_dims=time_dims)
        fields[name] = squeezed
        var_attrs[name] = v_attrs
        var_dims[name] = dims
        _classify_3d_field(
            name,
            squeezed.ndim,
            dims,
            time_dims,
            sigma_name,
            var_vertical_coord_types,
            three_d_var_names,
            time_3d_var_names,
        )

    time_coords: dict[str, dict[str, Any]] = {}
    if load_time_coords:
        for tkey in sorted(distinct_time_keys):
            tvar = ds.variables.get(tkey)
            exp = time_coord_expected_dims.get(tkey)
            if tvar is None or (exp is not None and tuple(getattr(tvar, "dimensions", ())) != exp):
                time_coords[tkey] = {
                    "values": None,
                    "attrs": {},
                    "kind": "missing",
                    **({"dims": exp} if exp is not None else {}),
                }
                continue
            tattrs = _nc_attrs(tvar)
            tdims = tuple(getattr(tvar, "dimensions", ()))
            if tkey == "time" and raw_default_time is not None:
                time_coords[tkey] = {
                    "values": raw_default_time,
                    "attrs": tattrs,
                    "kind": "numeric",
                    "dims": tdims,
                }
            elif tkey in fields:
                time_coords[tkey] = {
                    "values": fields[tkey],
                    "attrs": tattrs,
                    "kind": "numeric",
                    "dims": tdims,
                }
            elif tkey in extra_time_coord_vars:
                time_coords[tkey] = {
                    "values": _unmask_float64(extra_time_coord_vars[tkey][:]),
                    "attrs": tattrs,
                    "kind": "numeric",
                    "dims": tdims,
                }
            else:
                time_coords[tkey] = {
                    "values": None,
                    "attrs": tattrs,
                    "kind": "non_numeric",
                    "dims": tdims,
                }

    if time_info["var_time_dims"] and not resolved_time_slices:
        try:
            time, time_attrs = _resolve_selected_time_coord(
                {
                    "var_time_dims": time_info["var_time_dims"],
                    "var_time_coord_keys": time_info["var_time_coord_keys"],
                    "time_coords": time_coords,
                },
                tuple(time_info["var_time_dims"]),
            )
        except ValueError:
            time, time_attrs = None, {}
    else:
        time = raw_default_time
        time_attrs = raw_default_time_attrs

    return _finalize_dataset_read(
        three_d_var_names,
        fields,
        coord_data,
        time_info,
        attrs,
        var_attrs,
        var_dims,
        time_coords,
        coord_info,
        var_vertical_coord_types,
        variables=ds.variables,
        coords=ds.variables,
        get_attrs=_nc_attrs,
        get_dims=lambda c: c.dimensions,
        time_3d_var_names=time_3d_var_names,
        extra={"time": time, "time_attrs": time_attrs},
    )


def _inspect_netcdf_metadata(path: str | Path) -> dict[str, Any]:
    """Inspect NetCDF4 file metadata without materializing data variable arrays."""
    with _open_netcdf_dataset(path) as ds:
        attrs: dict[str, Any] = {k: ds.getncattr(k) for k in ds.ncattrs()}
        coord_info = _io_coordinate_info(ds.variables, ds.variables, _nc_attrs)
        time_dims = coord_info["time_dims"]
        chosen_coords = coord_info["chosen_coords"]
        coord_dims = coord_info["coord_dims"]

        lat_dim_names: set[str] = set(_COORD_ALIASES["lat"])
        lon_dim_names: set[str] = set(_COORD_ALIASES["lon"])
        sigma_dim_names: set[str] = set(_COORD_ALIASES["sigma"])
        if coord_dims.get("lat"):
            lat_dim_names.add(coord_dims["lat"])
        if coord_dims.get("lon"):
            lon_dim_names.add(coord_dims["lon"])
        if coord_dims.get("sigma"):
            sigma_dim_names.add(coord_dims["sigma"])

        used_by_multidim: set[str] = set()
        for var in ds.variables.values():
            vdims = tuple(str(d) for d in getattr(var, "dimensions", ()))
            if len(vdims) >= 2:
                used_by_multidim.update(vdims)

        variables: dict[str, dict[str, Any]] = {}
        for name, var in ds.variables.items():
            if name in _ALL_COORD_NAMES or name in _DAMPING_PROFILE_NAME_SET:
                continue
            v_attrs = _nc_attrs(var)
            dims = tuple(str(d) for d in getattr(var, "dimensions", ()))
            if len(dims) == 1 and (
                (name == dims[0] and _is_time_dim(name, time_dims))
                or _is_time_coord_attrs(v_attrs)
                or (
                    name == dims[0]
                    and (
                        dims[0] in used_by_multidim
                        or _classify_netcdf_vertical_dim(name, v_attrs)[0]
                    )
                )
            ):
                continue
            shape = tuple(int(d) for d in getattr(var, "shape", ()))
            dtype_obj = getattr(var, "dtype", None)
            dtype_str = (
                str(dtype_obj)
                if dtype_obj is not None
                else str(getattr(var, "datatype", "unknown"))
            )
            variables[name] = {
                "dims": dims,
                "shape": shape,
                "dtype": dtype_str,
                "attrs": v_attrs,
            }

        def _dim_len(dim_name: str) -> int | None:
            dim = ds.dimensions.get(dim_name)
            return len(dim) if dim is not None else None

        nlat: int | None = None
        lat_name = chosen_coords.get("lat")
        if lat_name is not None and lat_name in ds.variables:
            lat_shape = tuple(int(d) for d in getattr(ds.variables[lat_name], "shape", ()))
            if len(lat_shape) == 1:
                nlat = lat_shape[0]
        if nlat is None:
            for d in _COORD_ALIASES["lat"]:
                nlat = _dim_len(d)
                if nlat is not None:
                    break
        if nlat is None:
            for vmeta in variables.values():
                for d, s in zip(vmeta["dims"], vmeta["shape"], strict=False):
                    if d in lat_dim_names:
                        nlat = int(s)
                        break
                if nlat is not None:
                    break

        nlon: int | None = None
        lon_name = chosen_coords.get("lon")
        if lon_name is not None and lon_name in ds.variables:
            lon_shape = tuple(int(d) for d in getattr(ds.variables[lon_name], "shape", ()))
            if len(lon_shape) == 1:
                nlon = lon_shape[0]
        if nlon is None:
            for d in _COORD_ALIASES["lon"]:
                nlon = _dim_len(d)
                if nlon is not None:
                    break
        if nlon is None:
            for vmeta in variables.values():
                for d, s in zip(vmeta["dims"], vmeta["shape"], strict=False):
                    if d in lon_dim_names:
                        nlon = int(s)
                        break
                if nlon is not None:
                    break

        ntime: int | None = None
        for vmeta in variables.values():
            for d, s in zip(vmeta["dims"], vmeta["shape"], strict=False):
                if _is_time_dim(d, time_dims):
                    ntime = int(s)
                    break
            if ntime is not None:
                break
        if ntime is None:
            for d in ("time", "valid_time", *sorted(time_dims)):
                ntime = _dim_len(d)
                if ntime is not None:
                    break
                tvar = ds.variables.get(d)
                if tvar is not None and len(getattr(tvar, "shape", ())) == 1:
                    ntime = int(tvar.shape[0])
                    break

        nlev: int | None = None
        vdim_name: str | None = None
        vvar: Any | None = None
        detected_vtype: str | None = None
        sigma_name = chosen_coords.get("sigma")
        sigma_var = ds.variables.get(sigma_name) if sigma_name is not None else None
        if (
            sigma_name is not None
            and sigma_var is not None
            and len(getattr(sigma_var, "shape", ())) == 1
        ):
            is_vert, vtype = _classify_netcdf_vertical_dim(sigma_name, _nc_attrs(sigma_var))
            if is_vert:
                nlev = int(sigma_var.shape[0])
                vdim_name = (
                    str(sigma_var.dimensions[0])
                    if getattr(sigma_var, "dimensions", ())
                    else sigma_name
                )
                vvar = sigma_var
                detected_vtype = vtype

        if nlev is None:
            non_horiz_time_coords: list[tuple[str, Any]] = []
            for cname, cvar in ds.variables.items():
                cdims = tuple(str(d) for d in getattr(cvar, "dimensions", ()))
                if len(cdims) != 1 or cdims[0] != cname:
                    continue
                if (
                    cname in lat_dim_names
                    or cname in lon_dim_names
                    or _is_time_dim(cname, time_dims)
                ):
                    continue
                non_horiz_time_coords.append((cname, cvar))
            non_horiz_time_coords.sort(key=lambda item: (item[0] not in used_by_multidim,))
            for cname, cvar in non_horiz_time_coords:
                is_vert, vtype = _classify_netcdf_vertical_dim(cname, _nc_attrs(cvar))
                if is_vert:
                    nlev = int(cvar.shape[0])
                    vdim_name = cname
                    vvar = cvar
                    detected_vtype = vtype
                    break

        if nlev is None:
            candidate_dims: list[str] = [d for d in _COORD_ALIASES["sigma"] if d in ds.dimensions]
            for d in ds.dimensions:
                d_str = str(d)
                if d_str not in candidate_dims:
                    candidate_dims.append(d_str)
            candidate_dims.sort(
                key=lambda d: (
                    d not in _COORD_ALIASES["sigma"],
                    d not in used_by_multidim,
                )
            )
            for d in candidate_dims:
                if d in lat_dim_names or d in lon_dim_names or _is_time_dim(d, time_dims):
                    continue
                d_var = ds.variables.get(d)
                d_attrs = _nc_attrs(d_var) if d_var is not None else None
                is_vert, vtype = _classify_netcdf_vertical_dim(d, d_attrs)
                if is_vert:
                    d_len = _dim_len(d)
                    if d_len is not None:
                        nlev = d_len
                        vdim_name = d
                        vvar = d_var
                        detected_vtype = vtype
                        break

        if nlat is None or nlon is None:
            for vmeta in variables.values():
                non_time_sizes = [
                    int(s)
                    for d, s in zip(vmeta["dims"], vmeta["shape"], strict=False)
                    if not _is_time_dim(d, time_dims)
                ]
                if len(non_time_sizes) >= 2:
                    if nlat is None:
                        nlat = non_time_sizes[-2]
                    if nlon is None:
                        nlon = non_time_sizes[-1]
                    break

        known_dims: set[str] = set(lat_dim_names) | set(lon_dim_names) | set(time_dims)
        if vdim_name is not None:
            known_dims.add(vdim_name)
        if vvar is not None:
            known_dims.update(str(d) for d in getattr(vvar, "dimensions", ()))
        extra_dims: dict[str, int] = {}
        for vmeta in variables.values():
            for d, s in zip(vmeta["dims"], vmeta["shape"], strict=False):
                if d not in known_dims and d not in extra_dims:
                    extra_dims[d] = int(s)

        raw_vtype = _decode_str_attr(attrs.get("vertical_coord_type"))
        vertical_coord_type: str | None
        if raw_vtype is not None:
            vertical_coord_type = raw_vtype
        elif nlev is not None:
            vertical_coord_type = detected_vtype
        else:
            vertical_coord_type = None

        sigma_range: list[float] | None = None
        if (
            vvar is not None
            and detected_vtype == "sigma"
            and (vertical_coord_type is None or vertical_coord_type == "sigma")
            and len(getattr(vvar, "shape", ())) == 1
            and int(vvar.shape[0]) > 0
            and int(vvar.shape[0]) * 8 <= DEFAULT_MAX_IO_BYTES
            and _has_numeric_dtype(vvar)
        ):
            sigma_vals = _unmask_float64(vvar[:])
            sigma_range = [float(np.min(sigma_vals)), float(np.max(sigma_vals))]

        active_damping = sorted(p for p in DAMPING_PROFILE_NAMES if p in ds.variables)
        return {
            "format": "NetCDF4",
            "attrs": attrs,
            "nlat": nlat,
            "nlon": nlon,
            "nlev": nlev,
            "ntime": ntime,
            "extra_dims": extra_dims,
            "sigma_range": sigma_range,
            "has_sigma_half": "sigma_half" in ds.variables,
            "vertical_coord_type": vertical_coord_type,
            "damping_profiles": active_damping,
            "variables": variables,
        }


def read_netcdf(
    path: str | Path,
    *,
    max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
    variables: Collection[str] | None = None,
    time_slices: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Read dry-LBM fields and coordinates from a NetCDF4 file.

    Returns a dictionary containing ``fields`` (mapping variable name to
    ``np.ndarray``), ``sigma``, ``lat``, ``lon``, and ``attrs``.

    Parameters
    ----------
    path : str or Path
        Input NetCDF4 file path.
    max_bytes : int or None, default 512 MiB
        Maximum cumulative uncompressed ``float64`` byte size allowed across
        all coordinate and selected field variables loaded from the file. Set to
        ``None`` to disable the cap.
    variables : Collection[str] or None, default None
        Optional allow-list of data variable names to load. When ``None``, all
        non-coordinate variables are validated, budgeted, and loaded. When
        provided, only coordinates, mandatory grid/damping metadata
        (``sigma_half`` and persisted damping profiles), and the requested data
        variables (plus any alternate 1D vertical coordinate referenced by a
        selected 3D variable) are validated, budgeted, and materialized.
    time_slices : Mapping[str, int] or None, default None
        Optional mapping from selected data-variable name to an integer index
        along its leading time dimension. When provided, each mapped variable
        is validated, budgeted at its post-slice shape, and read as a single
        contiguous time slice.
    """
    limit_bytes = _validate_max_bytes(max_bytes)
    selected_vars = _normalize_variable_allowlist(variables)
    raw_time_slices = _normalize_time_slices(time_slices)
    with _open_netcdf_dataset(path) as ds:
        return _read_netcdf_dataset(
            ds,
            max_bytes=limit_bytes,
            variables=selected_vars,
            time_slices=raw_time_slices,
        )


def to_xarray(
    fields: Mapping[str, np.ndarray],
    *,
    sigma: np.ndarray | None = None,
    sigma_half: np.ndarray | None = None,
    lat: np.ndarray | None = None,
    lon: np.ndarray | None = None,
    time: np.ndarray | None = None,
    time_origin: str | None = None,
    calendar: str = "proleptic_gregorian",
    attrs: Mapping[str, Any] | None = None,
    var_attrs: Mapping[str, Mapping[str, Any]] | None = None,
    var_dims: Mapping[str, Sequence[str]] | None = None,
    damping_profiles: Mapping[str, np.ndarray] | None = None,
):
    """Convert dry-LBM fields into a CF-1.8 ``xarray.Dataset``.

    Parameters
    ----------
    fields : Mapping[str, np.ndarray]
        Dictionary of 2D ``(nlat, nlon)`` or 3D ``(nlev, nlat, nlon)`` arrays.
    sigma : np.ndarray, optional
        1D vertical sigma coordinates of shape ``(nlev,)``. Required for 3D fields.
    sigma_half : np.ndarray, optional
        1D vertical half-level sigma interfaces of shape ``(nlev + 1,)``.
    lat : np.ndarray, optional
        1D latitude coordinates in degrees of shape ``(nlat,)``.
    lon : np.ndarray, optional
        1D longitude coordinates in degrees of shape ``(nlon,)``.
    time : np.ndarray, optional
        1D finite elapsed time coordinate in seconds of shape ``(ntime,)``.
    time_origin : str, optional
        Optional CF-1.8 reference epoch string (e.g. ``"2000-01-01 00:00:00"``).
        When provided, emits ``units="seconds since <time_origin>"``,
        ``standard_name="time"``, ``axis="T"``, and ``calendar``.
    calendar : str, default "proleptic_gregorian"
        CF-1.8 calendar name used when ``time_origin`` is provided.
    attrs : Mapping[str, Any], optional
        Global attributes to attach to the dataset.
    var_attrs : Mapping[str, Mapping[str, Any]], optional
        ``long_name``, ``standard_name`` and ``units`` per variable, as returned by
        :func:`read_netcdf` or :func:`from_xarray`. The defaults of :data:`FIELD_META`
        fill in what is missing, except for variables whose attributes given here
        describe another quantity or unit. Values are not converted.
    var_dims : Mapping[str, Sequence[str]], optional
        Explicit canonical CF-1.8 dimension tuples per variable.
    """
    xr_mod = _import_xarray("to_xarray()")

    coord_entries, dp_arrays, has_time = _prepare_dataset_write(
        fields,
        sigma,
        sigma_half,
        lat,
        lon,
        time,
        time_origin,
        calendar,
        damping_profiles,
        var_dims=var_dims,
    )

    coords: dict[str, Any] = {cname: (cname, cvals, cmeta) for cname, cvals, cmeta in coord_entries}

    data_vars: dict[str, Any] = {}
    for name, arr in fields.items():
        a = _unmask_float64(arr)
        field_dims = _resolve_output_field_dims(name, a.ndim, has_time=has_time, var_dims=var_dims)
        dims, vattrs = _resolve_field_var_attrs(
            name, a.ndim, var_attrs, has_time=has_time, dims=field_dims
        )
        data_vars[name] = (dims, a, vattrs)
    for pname, parr in dp_arrays.items():
        data_vars[pname] = (("sigma",), parr, dict(_DAMPING_PROFILE_META[pname]))

    ds_attrs = {"Conventions": "CF-1.8", "source": "OpenLBM"}
    if attrs:
        ds_attrs.update(attrs)
    return xr_mod.Dataset(data_vars=data_vars, coords=coords, attrs=ds_attrs)


def from_xarray(
    ds: Any,
    *,
    max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
    variables: Collection[str] | None = None,
    time_slices: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Extract an OpenLBM I/O dictionary from an ``xarray.Dataset``.

    Parameters
    ----------
    ds : xarray.Dataset
        Input dataset (may contain lazy/dask-backed DataArrays).
    max_bytes : int or None, default 512 MiB
        Maximum cumulative uncompressed ``float64`` byte size allowed across
        all selected coordinate arrays and data variables. Validated from
        ``.shape`` metadata before touching any ``DataArray.values``. Set to
        ``None`` to disable the cap.
    variables : Collection[str] or None, default None
        Optional allow-list of data variable names to load. When ``None``, all
        data variables (except ``sigma_half`` and persisted damping profiles)
        are validated, budgeted, and loaded. When provided, only coordinates,
        mandatory grid/damping metadata (``sigma_half`` and persisted damping
        profiles), and the requested data variables (plus any alternate 1D
        vertical coordinate referenced by a selected 3D/4D variable) are
        validated, budgeted, and materialized.
    time_slices : Mapping[str, int] or None, default None
        Optional mapping from selected data-variable name to an integer index
        along its leading time dimension. When provided, each mapped variable
        is validated, budgeted at its post-slice shape, and sliced lazily
        before calling ``.values``.
    """
    limit_bytes = _validate_max_bytes(max_bytes)
    selected_vars = _normalize_variable_allowlist(variables)
    raw_time_slices = _normalize_time_slices(time_slices)

    coord_specs = {
        k: m
        for k, aliases in _COORD_ALIASES.items()
        if (m := next(((c, ds.coords[c]) for c in aliases if c in ds.coords), None))
    }

    sigma_half_da = (
        ds.coords["sigma_half"] if "sigma_half" in ds.coords else ds.data_vars.get("sigma_half")
    )
    time_da: Any = None
    time_da_is_numeric = False
    if "time" in ds.coords:
        cand_time = ds.coords["time"]
        if len(getattr(cand_time, "shape", ())) == 1 and not _has_undecoded_cf_attrs(
            getattr(cand_time, "attrs", {})
        ):
            raw_time_dtype = getattr(cand_time, "dtype", None)
            if _has_numeric_dtype(cand_time):
                time_da = cand_time
                time_da_is_numeric = True
            elif raw_time_dtype is not None and (
                np.issubdtype(raw_time_dtype, np.datetime64)
                or np.issubdtype(raw_time_dtype, np.timedelta64)
                or np.dtype(raw_time_dtype).kind == "O"
            ):
                _validate_time_coord_backend_dtype(cand_time, name="time")
                time_da = cand_time

    damping_profile_das = {
        p: ds.data_vars[p] if p in ds.data_vars else ds.coords[p]
        for p in DAMPING_PROFILE_NAMES
        if p in ds.data_vars or p in ds.coords
    }

    data_var_items = [
        (str(name), da)
        for name, da in ds.data_vars.items()
        if str(name) != "sigma_half" and str(name) not in _DAMPING_PROFILE_NAME_SET
    ]
    if selected_vars is not None:
        _validate_selected_variables(
            (name for name, _ in data_var_items), selected_vars, backend="xarray"
        )
        data_var_items = [(name, da) for name, da in data_var_items if name in selected_vars]

    ds_variables = getattr(ds, "variables", {**ds.coords, **ds.data_vars})
    coord_info = _io_coordinate_info(ds.coords, ds_variables, lambda v: getattr(v, "attrs", {}))
    time_dims = coord_info["time_dims"]

    resolved_time_slices: dict[str, int] = {}
    if raw_time_slices:
        entry_by_name = dict(data_var_items)
        missing_slice_vars = sorted(set(raw_time_slices) - set(entry_by_name))
        if missing_slice_vars:
            raise ValueError(
                f"time_slices references variable(s) not selected from xarray dataset: "
                f"{missing_slice_vars}"
            )
        for name, tidx in raw_time_slices.items():
            da = entry_by_name[name]
            shape = tuple(int(d) for d in getattr(da, "shape", ()))
            dims = tuple(getattr(da, "dims", ()))
            if (
                not shape
                or not dims
                or len(dims) != len(shape)
                or not _is_time_dim(dims[0], time_dims)
            ):
                raise ValueError(
                    f"Cannot time-slice xarray variable '{name}' with dims {dims} and "
                    f"shape {shape}: missing leading time dimension"
                )
            ntime = shape[0]
            if tidx < -ntime or tidx >= ntime:
                raise ValueError(
                    f"time_index={tidx} is out of bounds for variable '{name}' "
                    f"with time dimension '{dims[0]}' of length {ntime}"
                )
            resolved_time_slices[name] = tidx + ntime if tidx < 0 else tidx

    # Validate individual and cumulative uncompressed float64 byte sizes from
    # shape metadata BEFORE materializing any lazy DataArray.values.
    budget = _DatasetByteBudget("xarray", limit_bytes)
    shape_overrides = {
        name: tuple(int(d) for d in getattr(da, "shape", ()))[1:]
        for name, da in data_var_items
        if name in resolved_time_slices
    }
    already_budgeted = _budget_dataset_variables(
        budget,
        coord_specs,
        sigma_half_da,
        damping_profile_das,
        data_var_items,
        time_var=time_da,
        time_var_is_numeric=time_da_is_numeric,
        shape_overrides=shape_overrides,
    )

    def _xr_var(key: str) -> Any:
        if key in ds.coords:
            return ds.coords[key]
        if key in ds.data_vars:
            return ds.data_vars[key]
        return ds_variables.get(key)

    def _xr_coord_refs(obj: Any) -> list[str]:
        a = _decode_str_attr(getattr(obj, "attrs", {}).get("coordinates")) or ""
        e = _decode_str_attr((getattr(obj, "encoding", {}) or {}).get("coordinates")) or ""
        return f"{a} {e}".split()

    da_coord_refs_map: dict[str, str | None] = {}
    explicitly_referenced_coords: set[str] = set()
    for name in ds.data_vars:
        explicitly_referenced_coords.update(
            _xr_coord_refs(ds_variables[name] if name in ds_variables else ds.data_vars[name])
        )
    for name, da in data_var_items:
        tokens = tuple(dict.fromkeys(_xr_coord_refs(da)))
        da_coord_refs_map[name] = " ".join(tokens) or None
        explicitly_referenced_coords.update(tokens)

    time_info = _collect_var_time_info(
        data_var_items,
        lookup=_xr_var,
        get_dims=lambda v: getattr(v, "dims", ()),
        get_attrs=lambda v: getattr(v, "attrs", {}),
        get_encoding=lambda v: getattr(v, "encoding", {}) or {},
        get_coord_refs=lambda name, _v: da_coord_refs_map[name],
        time_dims=time_dims,
        physical_coords=coord_info["physical_coords"],
        get_extra_multidim_refs=lambda _name, da, dims: tuple(
            str(cname)
            for cname in getattr(da, "coords", {})
            if str(cname) not in dims and str(cname) not in explicitly_referenced_coords
        ),
    )
    time_coord_das: dict[str, Any] = {}
    xr_time_expected_dims = time_info["time_coord_expected_dims"]
    distinct_xr_time_keys = time_info["distinct_time_keys"]
    load_xr_time_coords = len(distinct_xr_time_keys) > 1 or (
        bool(distinct_xr_time_keys) and not resolved_time_slices
    )
    if load_xr_time_coords:
        for tkey in sorted(distinct_xr_time_keys):
            tvar = _xr_var(tkey)
            exp = xr_time_expected_dims.get(tkey)
            if tvar is None or (exp is not None and tuple(getattr(tvar, "dims", ())) != exp):
                continue
            tattrs = dict(getattr(tvar, "attrs", {}))
            if _has_undecoded_cf_attrs(tattrs):
                continue
            raw_dtype = getattr(tvar, "dtype", None)
            if raw_dtype is not None and (
                np.issubdtype(raw_dtype, np.datetime64)
                or np.issubdtype(raw_dtype, np.timedelta64)
                or np.dtype(raw_dtype).kind == "O"
            ):
                t_element_bytes = _validate_time_coord_backend_dtype(tvar, name=tkey)
                if tkey not in already_budgeted:
                    tshape = tuple(int(d) for d in getattr(tvar, "shape", ()))
                    budget.charge(tkey, shape=tshape, element_bytes=t_element_bytes)
                    already_budgeted.add(tkey)
                time_coord_das[tkey] = tvar
            elif _has_numeric_dtype(tvar):
                if tkey not in already_budgeted:
                    budget.charge(tkey, tvar)
                    already_budgeted.add(tkey)
                time_coord_das[tkey] = tvar

    alt_coords = _discover_alt_vertical_coords(
        coord_specs,
        [da for _, da in data_var_items],
        time_dims=time_dims,
        already_budgeted=already_budgeted,
        budget=budget,
        lookup=lambda k: ds.coords[k] if k in ds.coords else ds.data_vars.get(k),
        get_dims=lambda v: getattr(v, "dims", ()),
        get_attrs=lambda v: getattr(v, "attrs", {}),
        attrs_predicate=lambda a: not _has_undecoded_cf_attrs(a),
        include_4d_time=True,
    )
    for label, var in (
        *((f"Coordinate '{c}'", v) for c, v in coord_specs.values()),
        ("Coordinate 'sigma_half'", sigma_half_da),
        *((f"Damping profile '{p}'", v) for p, v in damping_profile_das.items()),
    ):
        if var is not None and _has_undecoded_cf_attrs(getattr(var, "attrs", {})):
            raise ValueError(f"{label} has undecoded CF packing/missing-value attributes")

    coord_data = _materialize_dataset_coords(
        coord_specs,
        sigma_half_da,
        damping_profile_das,
        alt_coords,
        read_values=lambda v: v.values,
        get_attrs=lambda v: getattr(v, "attrs", {}),
        get_dims=lambda v: getattr(v, "dims", ()),
        get_encoding=lambda v: getattr(v, "encoding", {}) or {},
    )
    time: np.ndarray | None = None
    time_kind: str | None = None
    if time_da is not None:
        if time_da_is_numeric:
            time = _unmask_float64(time_da.values)
            time_kind = "numeric"
        else:
            raw_tvals = np.asarray(time_da.values)
            if np.issubdtype(raw_tvals.dtype, np.datetime64):
                time = raw_tvals
                time_kind = "datetime64"
            elif np.issubdtype(raw_tvals.dtype, np.timedelta64):
                time = raw_tvals
                time_kind = "timedelta64"
            elif (
                raw_tvals.dtype.kind == "O"
                and raw_tvals.size > 0
                and all(hasattr(v, "calendar") for v in np.atleast_1d(raw_tvals))
            ):
                time = raw_tvals
                time_kind = "cftime"

    var_dims: dict[str, tuple[str, ...]] = {}
    packed_fields: set[str] = set()
    var_coordinate_refs: dict[str, str] = {}
    fields: dict[str, np.ndarray] = {}
    var_attrs: dict[str, dict[str, Any]] = {}
    var_vertical_coord_types: dict[str, str] = {}
    three_d_var_names: list[str] = []
    time_3d_var_names: list[str] = []
    sigma_name = coord_info["chosen_coords"].get("sigma")
    for name, da in data_var_items:
        da_dims = tuple(getattr(da, "dims", ()))
        if name in resolved_time_slices:
            tidx = resolved_time_slices[name]
            sliced_da = da.isel({da_dims[0]: tidx}) if hasattr(da, "isel") else da[tidx]
            arr = _unmask_float64(getattr(sliced_da, "values", sliced_da))
            squeezed = np.ascontiguousarray(arr)
            dims = da_dims[1:]
        else:
            arr = _unmask_float64(da.values)
            squeezed = _squeeze_singleton_time(arr, da_dims, time_dims=time_dims)
            dims = _io_field_dims(arr, da_dims, time_dims=time_dims)
        fields[name] = squeezed
        var_attrs[name] = dict(getattr(da, "attrs", {}))
        var_dims[name] = dims
        if _has_undecoded_cf_attrs(var_attrs[name]):
            packed_fields.add(name)
        refs = _decode_str_attr(var_attrs[name].get("coordinates")) or _decode_str_attr(
            (getattr(da, "encoding", {}) or {}).get("coordinates")
        )
        if refs is not None:
            var_coordinate_refs[name] = refs
        _classify_3d_field(
            name,
            squeezed.ndim,
            var_dims[name],
            time_dims,
            sigma_name,
            var_vertical_coord_types,
            three_d_var_names,
            time_3d_var_names,
        )

    time_coords: dict[str, dict[str, Any]] = {}
    if load_xr_time_coords:
        for tkey in sorted(distinct_xr_time_keys):
            tvar = time_coord_das.get(tkey)
            exp = xr_time_expected_dims.get(tkey)
            if tvar is None:
                raw_var = _xr_var(tkey)
                if raw_var is None or (
                    exp is not None and tuple(getattr(raw_var, "dims", ())) != exp
                ):
                    time_coords[tkey] = {
                        "values": None,
                        "attrs": {},
                        "kind": "missing",
                        **({"dims": exp} if exp is not None else {}),
                    }
                elif _has_undecoded_cf_attrs(dict(getattr(raw_var, "attrs", {}))):
                    time_coords[tkey] = {
                        "values": None,
                        "attrs": dict(getattr(raw_var, "attrs", {})),
                        "kind": "packed",
                        "dims": tuple(getattr(raw_var, "dims", ())),
                    }
                else:
                    time_coords[tkey] = {
                        "values": None,
                        "attrs": dict(getattr(raw_var, "attrs", {})),
                        "kind": "non_numeric",
                        "dims": tuple(getattr(raw_var, "dims", ())),
                    }
                continue
            tattrs = dict(getattr(tvar, "attrs", {}))
            tdims = tuple(getattr(tvar, "dims", ()))
            if tkey == "time" and time is not None and time_kind is not None:
                time_coords[tkey] = {
                    "values": time,
                    "attrs": tattrs,
                    "kind": time_kind,
                    "dims": tdims,
                }
                continue
            raw_tvals = np.asarray(tvar.values)
            if np.issubdtype(raw_tvals.dtype, np.datetime64):
                time_coords[tkey] = {
                    "values": raw_tvals,
                    "attrs": tattrs,
                    "kind": "datetime64",
                    "dims": tdims,
                }
            elif np.issubdtype(raw_tvals.dtype, np.timedelta64):
                time_coords[tkey] = {
                    "values": raw_tvals,
                    "attrs": tattrs,
                    "kind": "timedelta64",
                    "dims": tdims,
                }
            elif (
                raw_tvals.dtype.kind == "O"
                and raw_tvals.size > 0
                and all(hasattr(v, "calendar") for v in np.atleast_1d(raw_tvals))
            ):
                time_coords[tkey] = {
                    "values": raw_tvals,
                    "attrs": tattrs,
                    "kind": "cftime",
                    "dims": tdims,
                }
            elif _has_numeric_dtype(tvar):
                time_coords[tkey] = {
                    "values": _unmask_float64(raw_tvals),
                    "attrs": tattrs,
                    "kind": "numeric",
                    "dims": tdims,
                }
            else:
                time_coords[tkey] = {
                    "values": None,
                    "attrs": tattrs,
                    "kind": "non_numeric",
                    "dims": tdims,
                }

    # A level variable stored as an ordinary data variable was already
    # budgeted and loaded above (preserve the author's #86 fix).
    return _finalize_dataset_read(
        three_d_var_names,
        fields,
        coord_data,
        time_info,
        dict(getattr(ds, "attrs", {})),
        var_attrs,
        var_dims,
        time_coords,
        coord_info,
        var_vertical_coord_types,
        variables=ds_variables,
        coords=ds.coords,
        get_attrs=lambda c: getattr(c, "attrs", {}),
        get_dims=lambda c: getattr(c, "dims", ()),
        time_3d_var_names=time_3d_var_names,
        skip_cached_fields=packed_fields,
        extra={
            "time": time,
            "packed_fields": packed_fields,
            "var_coordinate_refs": var_coordinate_refs,
        },
    )


# ---------------------------------------------------------------------------
# GRIB2 I/O via official eccodes Python package
# ---------------------------------------------------------------------------


def _import_eccodes() -> Any:
    """Import and return the official ``eccodes`` Python package."""
    try:
        return importlib.import_module("eccodes")
    except (ImportError, RuntimeError, OSError) as exc:
        raise ImportError(
            "GRIB2 I/O requires the 'eccodes' Python package and its native ecCodes "
            "library; install it with `python -m pip install 'openlbm[grib]'` "
            "or `python -m pip install eccodes`."
        ) from exc


_MAX_TEMP_ATTEMPTS = 1000
_TEMP_PREFIX = ".openlbm-grib-"
_TEMP_SUFFIX = ".tmp"
_GRIB_TEMP_FILENAME = "output.grib2"
_NC_TEMP_PREFIX = ".openlbm-nc-"
_NC_TEMP_FILENAME = "output.nc"


def _supports_dir_fd() -> bool:
    """Return True if the platform supports dir_fd for open, replace/rename, and unlink."""
    return (
        os.open in os.supports_dir_fd
        and os.rename in os.supports_dir_fd
        and os.unlink in os.supports_dir_fd
    )


def _supports_dir_fd_mkdir() -> bool:
    """Return True if the platform supports dir_fd for mkdir, rmdir, replace/rename, and unlink."""
    return _supports_dir_fd() and os.mkdir in os.supports_dir_fd and os.rmdir in os.supports_dir_fd


def _ensure_private_staging_dir_mode(
    dir_path: Path,
    *,
    dir_fd: int | None,
    dir_name: str | None,
) -> None:
    """Ensure a newly created private staging directory has 0o700 owner permissions on POSIX.

    Process umasks that mask owner execute/write bits (such as ``0o177``) strip
    traversal permission from ``os.mkdir(..., 0o700)``, which would otherwise
    cause non-root callers to fail with ``PermissionError`` when opening or
    replacing files inside the staging directory. Restoring ``0o700`` preserves
    owner-only access without modifying the process-wide umask.
    """
    if os.name == "nt":
        return
    if dir_fd is not None and dir_name is not None and os.chmod in os.supports_dir_fd:
        try:
            os.chmod(dir_name, 0o700, dir_fd=dir_fd)
            return
        except NotImplementedError:
            pass
    os.chmod(dir_path, 0o700)


def _preserve_existing_regular_file_mode(
    out_path: Path,
    tmp_file_path: Path,
    *,
    dir_fd: int | None,
    rel_file: str | None,
    tmp_fd: int | None = None,
) -> None:
    """Conservatively preserve an existing regular destination's POSIX permissions.

    Inspects ``out_path`` without following symlinks. If ``out_path`` is an
    existing regular file, restricts the staged temporary file's mode to the
    intersection of the existing file's mode and the staged file's mode
    (masked to ``0o666`` so special/execute bits are never introduced). This
    prevents atomic replacement from widening permissions on private files
    while honoring stricter process umasks and never following destination
    symlinks. Only ``FileNotFoundError`` on ``out_path`` is treated as a new
    file; any other error determining or applying permissions propagates so
    writes fail closed rather than replacing an existing regular file with an
    unverified mode.
    """
    if os.name == "nt":
        return

    try:
        if dir_fd is not None and os.stat in os.supports_dir_fd:
            existing_st = os.stat(out_path.name, dir_fd=dir_fd, follow_symlinks=False)
        else:
            existing_st = os.lstat(out_path)
    except FileNotFoundError:
        return

    if not stat.S_ISREG(existing_st.st_mode):
        return

    if tmp_fd is not None:
        tmp_st = os.fstat(tmp_fd)
    elif dir_fd is not None and rel_file is not None and os.stat in os.supports_dir_fd:
        tmp_st = os.stat(rel_file, dir_fd=dir_fd, follow_symlinks=False)
    else:
        tmp_st = os.lstat(tmp_file_path)

    tmp_mode = stat.S_IMODE(tmp_st.st_mode)
    target_mode = stat.S_IMODE(existing_st.st_mode) & tmp_mode & 0o666
    if target_mode == tmp_mode:
        return

    if tmp_fd is not None and hasattr(os, "fchmod"):
        os.fchmod(tmp_fd, target_mode)
        return

    if dir_fd is not None and rel_file is not None and os.chmod in os.supports_dir_fd:
        try:
            os.chmod(rel_file, target_mode, dir_fd=dir_fd)
            return
        except NotImplementedError:
            pass
    os.chmod(tmp_file_path, target_mode)


@contextmanager
def _private_staging_file(
    out_path: Path,
    *,
    dir_prefix: str,
    dir_suffix: str = "",
    filename: str,
    preserve_mode: bool = True,
) -> Iterator[tuple[int | None, str | None, Path]]:
    """Create a private 0o700 sibling staging dir, yield staging metadata, and atomically replace.

    Opens a parent directory descriptor (``dir_fd``) when supported so relative
    directory creation, mode preservation, atomic replacement, and cleanup
    avoid ``PATH_MAX`` failures on deep valid parent paths, with a portable
    path-based fallback on platforms without ``dir_fd`` support.
    """
    dir_fd: int | None = None
    if _supports_dir_fd_mkdir() and out_path.name:
        dir_open_flags = (
            getattr(os, "O_PATH", getattr(os, "O_SEARCH", os.O_RDONLY))
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        try:
            dir_fd = os.open(out_path.parent, dir_open_flags)
        except (NotImplementedError, OSError):
            dir_fd = None

    tmp_dir_name: str | None = None
    tmp_dir_path: Path | None = None
    rel_file: str | None = None
    tmp_file_path: Path | None = None
    replaced = False
    try:
        if dir_fd is not None:
            for _ in range(_MAX_TEMP_ATTEMPTS):
                candidate_name = f"{dir_prefix}{secrets.token_hex(8)}{dir_suffix}"
                try:
                    os.mkdir(candidate_name, 0o700, dir_fd=dir_fd)
                except FileExistsError:
                    continue
                tmp_dir_name = candidate_name
                _ensure_private_staging_dir_mode(
                    out_path.parent / candidate_name,
                    dir_fd=dir_fd,
                    dir_name=candidate_name,
                )
                rel_file = f"{candidate_name}/{filename}"
                tmp_file_path = out_path.parent / candidate_name / filename
                break
            if tmp_dir_name is None or tmp_file_path is None:
                raise FileExistsError(
                    f"Could not create an exclusive temporary directory in {out_path.parent}"
                )
        else:
            for _ in range(_MAX_TEMP_ATTEMPTS):
                candidate_dir = out_path.parent / f"{dir_prefix}{secrets.token_hex(8)}{dir_suffix}"
                try:
                    os.mkdir(candidate_dir, 0o700)
                except FileExistsError:
                    continue
                tmp_dir_path = candidate_dir
                _ensure_private_staging_dir_mode(
                    candidate_dir,
                    dir_fd=None,
                    dir_name=None,
                )
                tmp_file_path = candidate_dir / filename
                break
            if tmp_dir_path is None or tmp_file_path is None:
                raise FileExistsError(
                    f"Could not create an exclusive temporary directory in {out_path.parent}"
                )

        yield dir_fd, rel_file, tmp_file_path

        if preserve_mode:
            _preserve_existing_regular_file_mode(
                out_path,
                tmp_file_path,
                dir_fd=dir_fd,
                rel_file=rel_file,
            )

        if dir_fd is not None:
            assert rel_file is not None  # noqa: S101
            os.replace(
                rel_file,
                out_path.name,
                src_dir_fd=dir_fd,
                dst_dir_fd=dir_fd,
            )
        else:
            os.replace(tmp_file_path, out_path)
        replaced = True
    finally:
        try:
            if not replaced:
                if dir_fd is not None and rel_file is not None:
                    try:
                        os.unlink(rel_file, dir_fd=dir_fd)
                    except OSError:
                        pass
                elif tmp_file_path is not None:
                    try:
                        tmp_file_path.unlink()
                    except OSError:
                        pass
            if dir_fd is not None and tmp_dir_name is not None:
                try:
                    os.rmdir(tmp_dir_name, dir_fd=dir_fd)
                except OSError:
                    pass
            elif tmp_dir_path is not None:
                try:
                    tmp_dir_path.rmdir()
                except OSError:
                    pass
        finally:
            if dir_fd is not None:
                os.close(dir_fd)


@contextmanager
def _atomic_temp_file_in_private_dir(
    out_path: Path,
    *,
    dir_prefix: str = _NC_TEMP_PREFIX,
    filename: str = _NC_TEMP_FILENAME,
) -> Iterator[Path]:
    """Yield a file path inside a private 0o700 sibling temp dir and atomically replace ``out_path``.

    Creates an exclusively owned ``0o700`` sibling temporary directory in
    ``out_path.parent`` (using ``dir_fd`` when supported, with a portable
    path-based fallback), yields a path inside it for disk-backed writers such
    as ``netCDF4.Dataset``, and atomically moves the completed file onto
    ``out_path`` with ``os.replace``. Cleans up temporary artifacts on both
    success and failure.
    """  # noqa: E501
    with _private_staging_file(
        out_path,
        dir_prefix=dir_prefix,
        filename=filename,
        preserve_mode=True,
    ) as (_dir_fd, _rel_file, tmp_file_path):
        yield tmp_file_path


@contextmanager
def _open_exclusive_temp_file(out_path: Path) -> Iterator[BinaryIO]:
    """Yield an exclusively created temp file in a private 0o700 sibling dir and replace ``out_path``.

    Uses an opened parent directory descriptor (``dir_fd``) when supported so
    relative creation, mode preservation, atomic replace, and cleanup avoid
    ``PATH_MAX`` failures on deep valid parent paths, with a portable
    path-based fallback on platforms without ``dir_fd`` support.
    """  # noqa: E501
    with _private_staging_file(
        out_path,
        dir_prefix=_TEMP_PREFIX,
        dir_suffix=_TEMP_SUFFIX,
        filename=_GRIB_TEMP_FILENAME,
        preserve_mode=False,
    ) as (dir_fd, rel_file, tmp_file_path):
        if dir_fd is not None:
            assert rel_file is not None  # noqa: S101
            open_flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_BINARY", 0)
                | getattr(os, "O_CLOEXEC", 0)
            )
            fd = os.open(rel_file, open_flags, 0o666, dir_fd=dir_fd)
            try:
                fout: BinaryIO = os.fdopen(fd, "wb")
            except BaseException:
                os.close(fd)
                raise
        else:
            fout = open(tmp_file_path, "xb")

        with fout:
            yield fout
            _preserve_existing_regular_file_mode(
                out_path,
                tmp_file_path,
                dir_fd=dir_fd,
                rel_file=rel_file,
                tmp_fd=fout.fileno(),
            )


def _validate_grib_write_coords(sigma: np.ndarray | None, lat: np.ndarray, lon: np.ndarray) -> None:
    """Reject coordinates the supported regular GRIB encodings cannot represent."""
    if not (np.isfinite(lat).all() and np.isfinite(lon).all()) or np.any(np.abs(lat) > 90):
        raise ValueError("GRIB latitude/longitude coordinates must be finite and geographic")
    if lat.size > 1:
        dlat = np.diff(lat)
        if not (np.all(dlat > 0) or np.all(dlat < 0)):
            raise ValueError("GRIB latitude coordinates must be strictly monotone")
        if not _is_gaussian_latitudes(lat) and not np.allclose(dlat, dlat[0], rtol=0, atol=1e-3):
            raise ValueError("GRIB latitude grid is not regular or Gaussian; regrid first")
    if lon.size > 1:
        dlon = np.diff(lon)
        if (
            np.any(dlon <= 0)
            or lon[-1] - lon[0] >= 360
            or not np.allclose(dlon, dlon[0], rtol=0, atol=min(1e-3, abs(dlon[0]) / 4))
        ):
            raise ValueError(
                "GRIB longitude grid must be uniformly increasing without a repeated wrap"
            )
    if sigma is not None:
        if not np.isfinite(sigma).all() or np.any((sigma < 0) | (sigma > 1)):
            raise ValueError("GRIB sigma levels must be finite and in [0,1]")
        quantized = np.rint(sigma * 100_000_000)
        if len(np.unique(quantized)) != len(sigma) or np.any(
            ((sigma > 0) & (quantized == 0)) | ((sigma < 1) & (quantized == 100_000_000))
        ):
            raise ValueError("Distinct sigma levels collapse at GRIB encoded precision")


def write_grib(
    path: str | Path,
    fields: Mapping[str, np.ndarray],
    *,
    sigma: np.ndarray | None = None,
    lat: np.ndarray | None = None,
    lon: np.ndarray | None = None,
    bits_per_value: int = 24,
) -> Path:
    """Write dry-LBM fields to a standards-compliant GRIB2 file using ecCodes.

    Note that GRIB2 encodes full-level ``sigma`` coordinates only and does not
    store ``sigma_half`` interfaces or ``vertical_scheme`` metadata. Use
    :func:`write_netcdf` or :func:`to_xarray` for lossless vertical-grid
    round-trips, or pass ``vertical_scheme`` / ``sigma_half`` explicitly when
    loading via :meth:`DryLBM.from_grib`.

    Parameters
    ----------
    path : str or Path
        Output ``.grib`` / ``.grib2`` / ``.grb`` file path.
    fields : Mapping[str, np.ndarray]
        Mapping of field names (e.g. ``u``, ``v``, ``T``, ``vor``, ``div``, ``ps``)
        to 2D ``(nlat, nlon)`` or 3D ``(nlev, nlat, nlon)`` arrays.
    sigma : np.ndarray, optional
        1D sigma levels of shape ``(nlev,)``. Required for 3D fields.
    lat : np.ndarray, optional
        1D latitudes in degrees of shape ``(nlat,)``. When omitted, defaults to
        ascending south-to-north Gaussian latitudes for even ``nlat >= 2`` and
        uniform cell-centered south-to-north latitudes for odd ``nlat``,
        matching ``DryLBM.lat``.
    lon : np.ndarray, optional
        1D longitudes in degrees of shape ``(nlon,)``.
    bits_per_value : int, default 24
        GRIB2 packing precision (bits per value).
    """
    eccodes = _import_eccodes()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Validate field names, shapes, and finiteness before touching output file
    nlev, nlat, nlon = _validate_and_infer_dims(fields, sigma, lat, lon)
    validated: list[tuple[str, np.ndarray]] = []
    for name, arr in fields.items():
        if name not in FIELD_META:
            raise ValueError(f"Unknown GRIB2 field '{name}'. Supported: {sorted(FIELD_META)}")
        a = np.ascontiguousarray(_unmask_float64(arr))
        if not np.all(np.isfinite(a)):
            raise ValueError(f"GRIB2 field '{name}' contains NaN or Inf values")
        validated.append((name, a))

    sig_arr, lat_arr, lon_arr = _resolve_coords(nlev, nlat, nlon, sigma, lat, lon)
    _validate_grib_write_coords(sig_arr, lat_arr, lon_arr)

    # Reuse a single configured GRIB2 handle template and stream encoded bytes
    # in one file open (avoids reloading GRIB2 samples and reopening per message).
    h = eccodes.codes_grib_new_from_samples("GRIB2")
    if h is None:
        raise RuntimeError("Failed to create GRIB2 handle from samples")

    try:
        is_gauss = _is_gaussian_latitudes(lat_arr)
        eccodes.codes_set_string(h, "gridType", "regular_gg" if is_gauss else "regular_ll")
        eccodes.codes_set_long(h, "Ni", int(nlon))
        eccodes.codes_set_long(h, "Nj", int(nlat))
        if is_gauss:
            eccodes.codes_set_long(h, "N", int(nlat // 2))
        eccodes.codes_set_double(h, "latitudeOfFirstGridPointInDegrees", float(lat_arr[0]))
        eccodes.codes_set_double(h, "latitudeOfLastGridPointInDegrees", float(lat_arr[-1]))
        eccodes.codes_set_double(h, "longitudeOfFirstGridPointInDegrees", float(lon_arr[0]))
        eccodes.codes_set_double(h, "longitudeOfLastGridPointInDegrees", float(lon_arr[-1]))
        if not is_gauss:
            if nlon > 1:
                eccodes.codes_set_double(
                    h,
                    "iDirectionIncrementInDegrees",
                    float(abs(lon_arr[1] - lon_arr[0])),
                )
            if nlat > 1:
                eccodes.codes_set_double(
                    h,
                    "jDirectionIncrementInDegrees",
                    float(abs(lat_arr[1] - lat_arr[0])),
                )
        eccodes.codes_set_long(h, "jScansPositively", 1 if lat_arr[-1] > lat_arr[0] else 0)

        bpv = int(bits_per_value)
        with _open_exclusive_temp_file(out_path) as fout:
            for name, a in validated:
                discipline, category, number = FIELD_META[name]["grib2"]
                eccodes.codes_set_long(h, "centre", _GRIB2_CENTRE)
                eccodes.codes_set_long(h, "discipline", int(discipline))
                eccodes.codes_set_long(h, "parameterCategory", int(category))
                eccodes.codes_set_long(h, "parameterNumber", int(number))

                if a.ndim == 3:
                    if sig_arr is None or len(sig_arr) != a.shape[0]:
                        raise ValueError(f"sigma length must match 3D field '{name}' first axis")
                    eccodes.codes_set_long(h, "typeOfFirstFixedSurface", 104)  # Sigma level
                    eccodes.codes_set_long(h, "scaleFactorOfFirstFixedSurface", 8)
                    for k in range(a.shape[0]):
                        eccodes.codes_set_long(
                            h,
                            "scaledValueOfFirstFixedSurface",
                            round(float(sig_arr[k]) * 100_000_000),
                        )
                        eccodes.codes_set_long(h, "bitsPerValue", bpv)
                        eccodes.codes_set_values(h, a[k].reshape(-1))
                        fout.write(eccodes.codes_get_message(h))
                else:
                    eccodes.codes_set_long(h, "typeOfFirstFixedSurface", 1)  # Ground/water surface
                    eccodes.codes_set_long(h, "scaleFactorOfFirstFixedSurface", 0)
                    eccodes.codes_set_long(h, "scaledValueOfFirstFixedSurface", 0)
                    eccodes.codes_set_long(h, "bitsPerValue", bpv)
                    eccodes.codes_set_values(h, a.reshape(-1))
                    fout.write(eccodes.codes_get_message(h))
    finally:
        eccodes.codes_release(h)

    return out_path


def _eccodes_checked_array(
    eccodes: Any,
    h: Any,
    key: str,
    *,
    max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
) -> np.ndarray:
    """Read a GRIB float64 array via official ``eccodes`` after preflighting its size."""
    limit_bytes = _validate_max_bytes(max_bytes)
    if hasattr(eccodes, "codes_get_size"):
        nelem = int(eccodes.codes_get_size(h, key))
        if nelem < 0:
            raise ValueError(f"GRIB key '{key}' reported negative size {nelem}")
        nbytes = nelem * 8
        if limit_bytes is not None and nbytes > limit_bytes:
            raise ValueError(
                f"GRIB key '{key}' has {nelem} elements ({nbytes} bytes, "
                f"{nbytes / (1024**2):.2f} MiB), exceeding max_bytes={limit_bytes} "
                f"({limit_bytes / (1024**2):.2f} MiB)"
            )
    if key == "values":
        return np.asarray(eccodes.codes_get_values(h), dtype=np.float64)
    return np.asarray(eccodes.codes_get_double_array(h, key), dtype=np.float64)


def _grib_optional(
    eccodes: Any, h: Any, key: str, *, string: bool = False, default: Any = None
) -> Any:
    try:
        fn = eccodes.codes_get_string if string else eccodes.codes_get_long
        return fn(h, key)
    except (eccodes.CodesInternalError, RuntimeError, KeyError):
        return default


def _grib_snapshot(eccodes: Any, h: Any) -> tuple[Any, ...]:
    return tuple(
        _grib_optional(eccodes, h, key, string=True)
        for key in (
            "dataDate",
            "dataTime",
            "validityDate",
            "validityTime",
            "stepType",
            "stepRange",
            "stepUnits",
            "perturbationNumber",
            "typeOfEnsembleForecast",
        )
    )


def _grib_grid_axes(
    eccodes: Any, h: Any, ni: int, nj: int, grid_type: str
) -> tuple[np.ndarray, np.ndarray]:
    try:
        lat = _eccodes_checked_array(eccodes, h, "distinctLatitudes", max_bytes=nj * 8)
        lon = _eccodes_checked_array(eccodes, h, "distinctLongitudes", max_bytes=ni * 8)
    except (eccodes.CodesInternalError, RuntimeError):
        if grid_type != "regular_ll":
            raise ValueError("Cannot establish actual Gaussian GRIB grid coordinates") from None
        lat0 = float(eccodes.codes_get_double(h, "latitudeOfFirstGridPointInDegrees"))
        lat1 = float(eccodes.codes_get_double(h, "latitudeOfLastGridPointInDegrees"))
        lon0 = float(eccodes.codes_get_double(h, "longitudeOfFirstGridPointInDegrees"))
        lon1 = float(eccodes.codes_get_double(h, "longitudeOfLastGridPointInDegrees"))
        if lon1 < lon0:
            lon1 += 360
        lat = np.linspace(lat0, lat1, nj, dtype=np.float64)
        lon = np.linspace(lon0, lon1, ni, dtype=np.float64)
    if (
        lat.shape != (nj,)
        or lon.shape != (ni,)
        or not (np.isfinite(lat).all() and np.isfinite(lon).all())
    ):
        raise ValueError("GRIB message has invalid or nonrectangular grid coordinates")
    lat0 = float(eccodes.codes_get_double(h, "latitudeOfFirstGridPointInDegrees"))
    lon0 = float(eccodes.codes_get_double(h, "longitudeOfFirstGridPointInDegrees"))
    if abs(lat[0] - lat0) > 1e-3 or abs((lon[0] - lon0 + 180) % 360 - 180) > 1e-3:
        raise ValueError("GRIB message grid coordinates do not match scan origin")
    return lat, lon


def read_grib(
    path: str | Path,
    *,
    max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
    max_messages: int | None = DEFAULT_MAX_GRIB_MESSAGES,
) -> dict[str, Any]:
    """Read dry-LBM fields and coordinates from a GRIB2 file using ecCodes.

    Returns a dictionary with ``fields``, ``sigma``, ``lat``, ``lon``, and ``attrs``.
    The forcing fields and ``lnps`` use parameter numbers for local use (192 and above) and
    are recognized only in messages with the originating centre that :func:`write_grib` sets.

    Parameters
    ----------
    path : str or Path
        Input GRIB2 file path.
    max_bytes : int or None, default 512 MiB
        Maximum cumulative uncompressed ``float64`` byte size allowed across
        all GRIB message values and retained coordinate/level arrays (``lat``,
        ``lon``, per-variable ``var_sigma`` axes, and global ``sigma`` /
        ``levels`` arrays when present). Temporary per-message grid-validation
        arrays are individually bounded to Ni and Nj elements and are not
        retained. Set to ``None`` to disable the cumulative cap.
    max_messages : int or None, default 100000
        Maximum number of GRIB messages allowed in the file.
    """
    limit_bytes = _validate_max_bytes(max_bytes)
    limit_messages = _validate_max_messages(max_messages)

    eccodes = _import_eccodes()
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"GRIB file not found: {in_path}")

    raw_3d: dict[str, dict[tuple[str, float], np.ndarray]] = {}
    raw_2d: dict[str, dict[tuple[str, float], np.ndarray]] = {}
    var_vertical_types: dict[str, set[str]] = {}
    conflicts: list[tuple[str, tuple[str, float]]] = []
    level_snapshots: dict[tuple[int, str, tuple[str, float]], tuple[Any, ...]] = {}
    var_snapshots: dict[str, tuple[Any, ...]] = {}
    var_snapshot_conflicts: set[str] = set()
    var_diagnostic_duplicate_conflicts: set[str] = set()
    lat_out: np.ndarray | None = None
    lon_out: np.ndarray | None = None
    first_j_scans_pos: int | None = None
    total_bytes = 0
    message_count = 0

    def _store(
        target: dict[str, dict[tuple[str, float], np.ndarray]], key: tuple[str, float]
    ) -> None:
        """Keep #89's identical-copy/unused-aux semantics and record level identity."""
        previous = target.setdefault(name, {}).get(key)
        ndim = 3 if target is raw_3d else 2
        if previous is not None:
            if np.array_equal(previous, vals, equal_nan=True):
                return  # identical copy: preserve the first record's identity
            if name in _DRY_DIAGNOSTIC_FIELDS and ndim == 3:
                # Optional diagnostics must not block unrelated core fields
                # before sigma/time selection, but ambiguity is not usable.
                var_diagnostic_duplicate_conflicts.add(name)
            elif FIELD_META.get(name, {}).get("ndim") == ndim:
                conflicts.append((name, key))
        target[name][key] = vals
        level_snapshots[(id(target), name, key)] = snapshot

    with open(in_path, "rb") as fin:
        while True:
            h = eccodes.codes_grib_new_from_file(fin)
            if h is None:
                break
            try:
                message_count += 1
                if limit_messages is not None and message_count > limit_messages:
                    raise ValueError(f"GRIB file exceeds max_messages={limit_messages}")

                edition = int(eccodes.codes_get_long(h, "edition"))
                if edition == 2:
                    discipline = int(eccodes.codes_get_long(h, "discipline"))
                    category = int(eccodes.codes_get_long(h, "parameterCategory"))
                    number = int(eccodes.codes_get_long(h, "parameterNumber"))
                    candidate_name = _GRIB2_TRIPLET_TO_NAME.get((discipline, category, number))
                    if (
                        number >= _GRIB2_LOCAL_USE
                        and int(eccodes.codes_get_long(h, "centre")) != _GRIB2_CENTRE
                    ):
                        candidate_name = None
                    if candidate_name is None:
                        try:
                            sname = str(eccodes.codes_get_string(h, "shortName")).strip().lower()
                            name = _GRIB_SHORTNAME_TO_NAME.get(
                                sname, f"var_{discipline}_{category}_{number}"
                            )
                        except (eccodes.CodesInternalError, RuntimeError):
                            name = f"var_{discipline}_{category}_{number}"
                    else:
                        name = candidate_name
                else:
                    sname = str(eccodes.codes_get_string(h, "shortName")).strip().lower()
                    name = _GRIB_SHORTNAME_TO_NAME.get(sname, sname or "unknown")

                if eccodes.codes_is_missing(h, "Ni") or eccodes.codes_is_missing(h, "Nj"):
                    raise ValueError(
                        f"GRIB message '{name}' has invalid grid dimensions (missing Ni or Nj)"
                    )
                ni = int(eccodes.codes_get_long(h, "Ni"))
                nj = int(eccodes.codes_get_long(h, "Nj"))
                if ni <= 0 or nj <= 0:
                    raise ValueError(
                        f"GRIB message '{name}' has invalid grid dimensions Ni={ni}, Nj={nj}"
                    )
                grid_elems = ni * nj
                msg_bytes = grid_elems * 8
                need_coords = lat_out is None or lon_out is None
                coord_bytes = (nj + ni) * 8 if need_coords else 0
                if limit_bytes is not None and msg_bytes > limit_bytes:
                    raise ValueError(
                        f"GRIB message '{name}' grid ({nj}, {ni}) requires {msg_bytes} bytes "
                        f"({msg_bytes / (1024**2):.2f} MiB), exceeding max_bytes={limit_bytes} "
                        f"({limit_bytes / (1024**2):.2f} MiB)"
                    )
                needed_bytes = msg_bytes + coord_bytes
                if limit_bytes is not None and total_bytes + needed_bytes > limit_bytes:
                    coord_note = (
                        f" plus {coord_bytes} bytes of coordinates ({nj} lat, {ni} lon)"
                        if coord_bytes
                        else ""
                    )
                    raise ValueError(
                        f"Cumulative GRIB dataset size ({total_bytes + needed_bytes} bytes, "
                        f"{(total_bytes + needed_bytes) / (1024**2):.2f} MiB) including message "
                        f"'{name}' ({nj}, {ni}){coord_note} exceeds max_bytes={limit_bytes} "
                        f"({limit_bytes / (1024**2):.2f} MiB)"
                    )
                grid_type = str(_grib_optional(eccodes, h, "gridType", string=True))
                if grid_type not in ("regular_ll", "regular_gg"):
                    raise ValueError(f"Unsupported GRIB grid type {grid_type!r}; regrid first")
                if any(
                    _grib_optional(eccodes, h, key, default=0)
                    for key in (
                        "iScansNegatively",
                        "jPointsAreConsecutive",
                        "alternativeRowScanning",
                    )
                ):
                    raise ValueError("Unsupported GRIB scan order; use eastward row-wise scanning")
                if _grib_optional(eccodes, h, "bitmapPresent", default=0):
                    missing = _grib_optional(eccodes, h, "numberOfMissing")
                    if missing is None or missing > 0:
                        raise ValueError(
                            f"GRIB message '{name}' contains bitmap-marked missing values"
                        )
                remaining_bytes = limit_bytes - total_bytes if limit_bytes is not None else None
                raw_vals = _eccodes_checked_array(eccodes, h, "values", max_bytes=remaining_bytes)
                if raw_vals.size != grid_elems:
                    raise ValueError(
                        f"GRIB message '{name}' has {raw_vals.size} values, "
                        f"expected Ni*Nj={grid_elems} ({nj}x{ni})"
                    )
                if not np.isfinite(raw_vals).all():
                    raise ValueError(f"GRIB message '{name}' contains non-finite values")
                vals = raw_vals.reshape((nj, ni))
                total_bytes += msg_bytes
                j_scans_pos = int(_grib_optional(eccodes, h, "jScansPositively", default=0))
                dlat, dlon = _grib_grid_axes(eccodes, h, ni, nj, grid_type)
                if lat_out is None or lon_out is None:
                    first_j_scans_pos = j_scans_pos
                    lat_out, lon_out = dlat, dlon
                    total_bytes += coord_bytes
                else:
                    if vals.shape != (len(lat_out), len(lon_out)):
                        raise ValueError(
                            f"GRIB message '{name}' grid shape {vals.shape} does not match file grid"  # noqa: E501
                        )
                    if j_scans_pos != first_j_scans_pos:
                        vals = np.ascontiguousarray(vals[::-1, :])
                        dlat = dlat[::-1]
                    if not np.allclose(dlat, lat_out, rtol=0, atol=1e-3) or not np.allclose(
                        (dlon - lon_out + 180) % 360 - 180, 0, rtol=0, atol=1e-3
                    ):
                        raise ValueError(
                            f"GRIB message '{name}' horizontal grid coordinates differ from file grid"  # noqa: E501
                        )
                snapshot = _grib_snapshot(eccodes, h)

                if edition == 2:
                    surf_type = int(eccodes.codes_get_long(h, "typeOfFirstFixedSurface"))
                    second = _grib_optional(eccodes, h, "typeOfSecondFixedSurface", default=255)
                    if name == "ps" and (surf_type != 1 or second not in (255, None)):
                        name = f"pressure_at_surface_type_{surf_type}"
                    if surf_type == 104:  # sigma level
                        if eccodes.codes_is_missing(
                            h, "scaleFactorOfFirstFixedSurface"
                        ) or eccodes.codes_is_missing(h, "scaledValueOfFirstFixedSurface"):
                            raise ValueError(
                                f"GRIB2 message '{name}' has missing sigma level metadata "
                                f"(scaleFactorOfFirstFixedSurface or scaledValueOfFirstFixedSurface)"  # noqa: E501
                            )
                        sf = int(eccodes.codes_get_long(h, "scaleFactorOfFirstFixedSurface"))
                        sv = int(eccodes.codes_get_long(h, "scaledValueOfFirstFixedSurface"))
                        if not (_GRIB2_MIN_SCALE_FACTOR <= sf <= _GRIB2_MAX_SCALE_FACTOR):
                            raise ValueError(
                                f"GRIB2 message '{name}' has out-of-range "
                                f"scaleFactorOfFirstFixedSurface={sf} "
                                f"(expected [{_GRIB2_MIN_SCALE_FACTOR}, {_GRIB2_MAX_SCALE_FACTOR}])"
                            )
                        sig_val = float(sv) / (10.0**sf)
                        if not np.isfinite(sig_val):
                            raise ValueError(
                                f"GRIB2 message '{name}' produced non-finite sigma level "
                                f"(scaleFactorOfFirstFixedSurface={sf}, "
                                f"scaledValueOfFirstFixedSurface={sv})"
                            )
                        kind = "sigma" if second in (255, None) else "sigma_layer"
                        var_vertical_types.setdefault(name, set()).add(kind)
                        _store(raw_3d, (kind, sig_val))
                    elif surf_type == 100:  # isobaric pressure level (Pa)
                        lvl_val = float(eccodes.codes_get_double(h, "level"))
                        var_vertical_types.setdefault(name, set()).add("isobaric")
                        _store(raw_3d, ("isobaric", lvl_val))
                    elif surf_type == 105:  # hybrid level
                        lvl_val = float(eccodes.codes_get_double(h, "level"))
                        var_vertical_types.setdefault(name, set()).add("hybrid")
                        _store(raw_3d, ("hybrid", lvl_val))
                    else:
                        lvl_val = 0.0
                        if not (
                            eccodes.codes_is_missing(h, "scaleFactorOfFirstFixedSurface")
                            or eccodes.codes_is_missing(h, "scaledValueOfFirstFixedSurface")
                        ):
                            sf = int(eccodes.codes_get_long(h, "scaleFactorOfFirstFixedSurface"))
                            sv = int(eccodes.codes_get_long(h, "scaledValueOfFirstFixedSurface"))
                            if _GRIB2_MIN_SCALE_FACTOR <= sf <= _GRIB2_MAX_SCALE_FACTOR:
                                lvl_val = float(sv) / (10.0**sf)
                        kind = "surface" if surf_type == 1 else f"GRIB2 surface type {surf_type}"
                        _store(raw_2d, (kind, lvl_val))
                else:
                    lvl_type = str(eccodes.codes_get_string(h, "typeOfLevel")).strip()
                    if name == "ps" and lvl_type != "surface":
                        name = f"pressure_at_{lvl_type}"
                    if lvl_type in ("sigma", "sigmaLayer"):
                        kind = "sigma" if lvl_type == "sigma" else "sigma_layer"
                        lvl_val = float(eccodes.codes_get_double(h, "level"))
                        var_vertical_types.setdefault(name, set()).add(kind)
                        _store(raw_3d, (kind, lvl_val))
                    elif lvl_type in ("isobaricInhPa", "isobaricInPa"):
                        lvl_val = float(eccodes.codes_get_double(h, "level"))
                        var_vertical_types.setdefault(name, set()).add("isobaric")
                        _store(raw_3d, ("isobaric", lvl_val))
                    elif lvl_type == "hybrid":
                        lvl_val = float(eccodes.codes_get_double(h, "level"))
                        var_vertical_types.setdefault(name, set()).add("hybrid")
                        _store(raw_3d, ("hybrid", lvl_val))
                    else:
                        lvl_val = float(eccodes.codes_get_double(h, "level"))
                        _store(raw_2d, (lvl_type, lvl_val))
            finally:
                eccodes.codes_release(h)

    fields: dict[str, np.ndarray] = {}
    for name, lvl_map in raw_2d.items():
        ground = {key: vals for key, vals in lvl_map.items() if key[0] == "surface"}
        if ground and FIELD_META.get(name, {}).get("ndim") == 2:
            raw_2d[name] = ground
            if raw_3d.pop(name, None) is not None:
                del var_vertical_types[name]
    for name, key in conflicts:
        if key in raw_3d.get(name, raw_2d.get(name, {})):
            raise ValueError(
                f"GRIB file has several different messages for field '{name}' at {key[0]} level "
                f"{key[1]:g} (for example several dates, steps or ensemble members). "
                f"Select one of them before loading."
            )
    vertical_types: set[str] = set().union(*var_vertical_types.values())
    has_vertical_type = bool(raw_3d)
    other_level_names: set[str] = set()
    for name, lvl_map in raw_2d.items():
        if len(lvl_map) == 1:
            fields[name] = next(iter(lvl_map.values()))
        elif name not in raw_3d:
            # Several levels of a type other than sigma, isobaric or hybrid.
            raw_3d[name] = lvl_map
            for key in lvl_map:
                level_snapshots[(id(raw_3d), name, key)] = level_snapshots[(id(raw_2d), name, key)]
            var_vertical_types[name] = {kind for kind, _ in lvl_map}
            if has_vertical_type:
                other_level_names.add(name)
            else:
                vertical_types |= var_vertical_types[name]
    sigma_out: np.ndarray | None = None
    levels_out: np.ndarray | None = None
    var_sigma: dict[str, np.ndarray] = {}
    attrs: dict[str, Any] = {"format": "GRIB2"}
    vertical_coord_type_derived = False

    if raw_3d:

        def _charge_grib_bytes(nbytes: int, desc: str) -> None:
            nonlocal total_bytes
            if limit_bytes is not None and total_bytes + nbytes > limit_bytes:
                raise ValueError(
                    f"Cumulative GRIB dataset size ({total_bytes + nbytes} bytes, "
                    f"{(total_bytes + nbytes) / (1024**2):.2f} MiB) including "
                    f"{desc} exceeds max_bytes={limit_bytes} "
                    f"({limit_bytes / (1024**2):.2f} MiB)"
                )
            total_bytes += nbytes

        # Stack each 3D variable along its own level set while aligning variables
        # that share the same (vertical_type, level_set) to a consistent
        # encountered order, rather than unioning disjoint level sets across
        # unrelated variables (e.g. a sigma field alongside a pressure auxiliary).
        canonical_order_by_group: dict[tuple[str, frozenset[float]], list[tuple[str, float]]] = {}
        sigma_level_sets: list[frozenset[float]] = []
        non_sigma_level_sets: list[frozenset[tuple[str, float]]] = []
        first_sigma_levels: list[float] | None = None
        first_non_sigma_levels: list[float] | None = None

        for name, lvl_map in raw_3d.items():
            vtypes = var_vertical_types[name]
            if len(vtypes) == 1:
                vtype = next(iter(vtypes))
                lvl_set = frozenset(lvl for _, lvl in lvl_map)
                group_key = (vtype, lvl_set)
                ordered_keys = canonical_order_by_group.setdefault(group_key, list(lvl_map.keys()))
                fields[name] = np.stack([lvl_map[k] for k in ordered_keys], axis=0)
                if vtype == "sigma":
                    _charge_grib_bytes(
                        len(ordered_keys) * 8,
                        f"per-variable sigma axis for '{name}' ({len(ordered_keys)} levels)",
                    )
                    var_sigma[name] = np.asarray([lvl for _, lvl in ordered_keys], dtype=np.float64)
                    sigma_level_sets.append(lvl_set)
                    if first_sigma_levels is None:
                        first_sigma_levels = [lvl for _, lvl in ordered_keys]
                elif name not in other_level_names:
                    non_sigma_level_sets.append(frozenset(ordered_keys))
                    if first_non_sigma_levels is None:
                        first_non_sigma_levels = [lvl for _, lvl in ordered_keys]
            else:
                ordered_keys = list(lvl_map.keys())
                fields[name] = np.stack([lvl_map[k] for k in ordered_keys], axis=0)
                if name in other_level_names:
                    continue
                non_sigma_level_sets.append(frozenset(ordered_keys))
                if first_non_sigma_levels is None:
                    first_non_sigma_levels = [lvl for _, lvl in ordered_keys]

        if first_sigma_levels is not None and len(set(sigma_level_sets)) == 1:
            _charge_grib_bytes(
                len(first_sigma_levels) * 8,
                f"sigma coordinate ({len(first_sigma_levels)} levels)",
            )
            sigma_out = np.asarray(first_sigma_levels, dtype=np.float64)

        if vertical_types == {"sigma"}:
            attrs["vertical_coord_type"] = "sigma"
            vertical_coord_type_derived = True
        elif len(vertical_types) == 1:
            attrs["vertical_coord_type"] = next(iter(vertical_types))
            vertical_coord_type_derived = True
            if first_non_sigma_levels is not None and len(set(non_sigma_level_sets)) == 1:
                _charge_grib_bytes(
                    len(first_non_sigma_levels) * 8,
                    f"levels coordinate ({len(first_non_sigma_levels)} levels)",
                )
                levels_out = np.asarray(first_non_sigma_levels, dtype=np.float64)
        else:
            attrs["vertical_coord_type"] = "mixed"
            vertical_coord_type_derived = True
            if first_non_sigma_levels is not None and len(set(non_sigma_level_sets)) == 1:
                _charge_grib_bytes(
                    len(first_non_sigma_levels) * 8,
                    f"levels coordinate ({len(first_non_sigma_levels)} levels)",
                )
                levels_out = np.asarray(first_non_sigma_levels, dtype=np.float64)

    if raw_3d and not has_vertical_type:
        # Soil or similar levels describe only their own variables, not the file.
        del attrs["vertical_coord_type"]
        vertical_coord_type_derived = False

    var_vertical_coord_types: dict[str, str] = {}
    for name, vtypes in var_vertical_types.items():
        if vtypes == {"sigma"}:
            continue
        var_vertical_coord_types[name] = next(iter(vtypes)) if len(vtypes) == 1 else "mixed"

    for name, field in fields.items():
        group = raw_3d if name in raw_3d else raw_2d
        times = {level_snapshots[(id(group), name, key)] for key in group[name]}
        if len(times) > 1:
            if (
                name not in _DRY_DIAGNOSTIC_FIELDS
                and FIELD_META.get(name, {}).get("ndim") == field.ndim
            ):
                raise ValueError(
                    f"GRIB field '{name}' has different snapshot times, forecast steps or members across levels"  # noqa: E501
                )
            var_snapshot_conflicts.add(name)
        elif times:
            var_snapshots[name] = next(iter(times))

    ambiguous_diagnostics = var_diagnostic_duplicate_conflicts | (
        var_snapshot_conflicts & _DRY_DIAGNOSTIC_FIELDS
    )
    if ambiguous_diagnostics:
        warnings.warn(
            f"Optional GRIB diagnostic fields {sorted(ambiguous_diagnostics)} "
            "contain competing records or inconsistent snapshot times; do not use them "
            "without selecting a consistent subset",
            UserWarning,
            stacklevel=2,
        )
    result: dict[str, Any] = {
        "fields": fields,
        "sigma": sigma_out,
        "lat": lat_out,
        "lon": lon_out,
        "attrs": attrs,
        "var_attrs": {},
        "var_snapshots": var_snapshots,
        "var_snapshot_conflicts": var_snapshot_conflicts,
        "var_diagnostic_duplicate_conflicts": var_diagnostic_duplicate_conflicts,
        "var_vertical_coord_types": var_vertical_coord_types,
        "vertical_coord_type_derived": vertical_coord_type_derived,
        "var_sigma": var_sigma,
    }
    if levels_out is not None:
        result["levels"] = levels_out
    return result


def _inspect_grib_metadata(
    path: str | Path,
    *,
    max_messages: int | None = DEFAULT_MAX_GRIB_MESSAGES,
) -> dict[str, Any]:
    """Inspect GRIB2 file metadata from message headers without decoding grid values."""
    limit_messages = _validate_max_messages(max_messages)
    eccodes = _import_eccodes()
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"GRIB file not found: {in_path}")

    nlat: int | None = None
    nlon: int | None = None
    raw_3d_levels: dict[str, set[tuple[str, float]]] = {}
    raw_2d_levels: dict[str, set[tuple[str, float]]] = {}
    var_vertical_types: dict[str, set[str]] = {}
    message_count = 0

    with open(in_path, "rb") as fin:
        while True:
            h = eccodes.codes_grib_new_from_file(fin)
            if h is None:
                break
            try:
                message_count += 1
                if limit_messages is not None and message_count > limit_messages:
                    raise ValueError(f"GRIB file exceeds max_messages={limit_messages}")

                edition = int(eccodes.codes_get_long(h, "edition"))
                if edition == 2:
                    discipline = int(eccodes.codes_get_long(h, "discipline"))
                    category = int(eccodes.codes_get_long(h, "parameterCategory"))
                    number = int(eccodes.codes_get_long(h, "parameterNumber"))
                    candidate_name = _GRIB2_TRIPLET_TO_NAME.get((discipline, category, number))
                    if (
                        number >= _GRIB2_LOCAL_USE
                        and int(eccodes.codes_get_long(h, "centre")) != _GRIB2_CENTRE
                    ):
                        candidate_name = None
                    if candidate_name is None:
                        try:
                            sname = str(eccodes.codes_get_string(h, "shortName")).strip().lower()
                            name = _GRIB_SHORTNAME_TO_NAME.get(
                                sname, f"var_{discipline}_{category}_{number}"
                            )
                        except (eccodes.CodesInternalError, RuntimeError):
                            name = f"var_{discipline}_{category}_{number}"
                    else:
                        name = candidate_name
                else:
                    sname = str(eccodes.codes_get_string(h, "shortName")).strip().lower()
                    name = _GRIB_SHORTNAME_TO_NAME.get(sname, sname or "unknown")

                if not (eccodes.codes_is_missing(h, "Ni") or eccodes.codes_is_missing(h, "Nj")):
                    ni = int(eccodes.codes_get_long(h, "Ni"))
                    nj = int(eccodes.codes_get_long(h, "Nj"))
                    if nlat is None and nj > 0:
                        nlat = nj
                    if nlon is None and ni > 0:
                        nlon = ni

                if edition == 2:
                    surf_type = int(eccodes.codes_get_long(h, "typeOfFirstFixedSurface"))
                    second = _grib_optional(eccodes, h, "typeOfSecondFixedSurface", default=255)
                    if name == "ps" and (surf_type != 1 or second not in (255, None)):
                        name = f"pressure_at_surface_type_{surf_type}"
                    if surf_type == 104:
                        sf = int(eccodes.codes_get_long(h, "scaleFactorOfFirstFixedSurface"))
                        sv = int(eccodes.codes_get_long(h, "scaledValueOfFirstFixedSurface"))
                        sig_val = float(sv) / (10.0**sf)
                        kind = "sigma" if second in (255, None) else "sigma_layer"
                        var_vertical_types.setdefault(name, set()).add(kind)
                        raw_3d_levels.setdefault(name, set()).add((kind, sig_val))
                    elif surf_type == 100:
                        lvl_val = float(eccodes.codes_get_double(h, "level"))
                        var_vertical_types.setdefault(name, set()).add("isobaric")
                        raw_3d_levels.setdefault(name, set()).add(("isobaric", lvl_val))
                    elif surf_type == 105:
                        lvl_val = float(eccodes.codes_get_double(h, "level"))
                        var_vertical_types.setdefault(name, set()).add("hybrid")
                        raw_3d_levels.setdefault(name, set()).add(("hybrid", lvl_val))
                    else:
                        lvl_val = 0.0
                        if not (
                            eccodes.codes_is_missing(h, "scaleFactorOfFirstFixedSurface")
                            or eccodes.codes_is_missing(h, "scaledValueOfFirstFixedSurface")
                        ):
                            sf = int(eccodes.codes_get_long(h, "scaleFactorOfFirstFixedSurface"))
                            sv = int(eccodes.codes_get_long(h, "scaledValueOfFirstFixedSurface"))
                            if _GRIB2_MIN_SCALE_FACTOR <= sf <= _GRIB2_MAX_SCALE_FACTOR:
                                lvl_val = float(sv) / (10.0**sf)
                        kind = "surface" if surf_type == 1 else f"GRIB2 surface type {surf_type}"
                        raw_2d_levels.setdefault(name, set()).add((kind, lvl_val))
                else:
                    lvl_type = str(eccodes.codes_get_string(h, "typeOfLevel")).strip()
                    if name == "ps" and lvl_type != "surface":
                        name = f"pressure_at_{lvl_type}"
                    lvl_val = float(eccodes.codes_get_double(h, "level"))
                    if lvl_type in ("sigma", "sigmaLayer"):
                        kind = "sigma" if lvl_type == "sigma" else "sigma_layer"
                        var_vertical_types.setdefault(name, set()).add(kind)
                        raw_3d_levels.setdefault(name, set()).add((kind, lvl_val))
                    elif lvl_type in ("isobaricInhPa", "isobaricInPa"):
                        var_vertical_types.setdefault(name, set()).add("isobaric")
                        raw_3d_levels.setdefault(name, set()).add(("isobaric", lvl_val))
                    elif lvl_type == "hybrid":
                        var_vertical_types.setdefault(name, set()).add("hybrid")
                        raw_3d_levels.setdefault(name, set()).add(("hybrid", lvl_val))
                    else:
                        raw_2d_levels.setdefault(name, set()).add((lvl_type, lvl_val))
            finally:
                eccodes.codes_release(h)

    for name, lvls in list(raw_2d_levels.items()):
        ground = {item for item in lvls if item[0] == "surface"}
        if ground and FIELD_META.get(name, {}).get("ndim") == 2:
            raw_2d_levels[name] = ground
            if raw_3d_levels.pop(name, None) is not None:
                var_vertical_types.pop(name, None)

    variables: dict[str, dict[str, Any]] = {}
    spatial_shape = (nlat, nlon) if (nlat is not None and nlon is not None) else ()
    for name, lvls in raw_2d_levels.items():
        if len(lvls) == 1:
            variables[name] = {
                "dims": ("lat", "lon") if spatial_shape else (),
                "shape": spatial_shape,
                "dtype": "float64",
                "attrs": {},
            }
        elif name not in raw_3d_levels:
            raw_3d_levels[name] = lvls
            var_vertical_types[name] = {kind for kind, _ in lvls}

    sigma_vals: list[float] = []
    nlev: int | None = None
    # Prefer primary sigma-level fields over the optional diagnostics for
    # the file's representative axis, regardless of message ordering.
    ordered_3d = sorted(raw_3d_levels, key=lambda name: name in _DRY_DIAGNOSTIC_FIELDS)
    for name in ordered_3d:
        lvls = raw_3d_levels[name]
        vtypes = var_vertical_types.get(name, set())
        vdim = "sigma" if vtypes == {"sigma"} else "level"
        count = len(lvls)
        if nlev is None:
            nlev = count
        if vtypes == {"sigma"} and not sigma_vals:
            sigma_vals = sorted(val for _, val in lvls)
        variables[name] = {
            "dims": (vdim, "lat", "lon") if spatial_shape else (vdim,),
            "shape": (count, *spatial_shape) if spatial_shape else (count,),
            "dtype": "float64",
            "attrs": {},
        }

    all_vtypes: set[str] = (
        set().union(*var_vertical_types.values()) if var_vertical_types else set()
    )
    vertical_coord_type: str | None
    if not all_vtypes:
        vertical_coord_type = None
    elif len(all_vtypes) == 1:
        vertical_coord_type = next(iter(all_vtypes))
    else:
        vertical_coord_type = "mixed"

    sigma_range = [float(min(sigma_vals)), float(max(sigma_vals))] if sigma_vals else None
    attrs: dict[str, Any] = {"format": "GRIB2"}
    if vertical_coord_type is not None:
        attrs["vertical_coord_type"] = vertical_coord_type

    return {
        "format": "GRIB2",
        "attrs": attrs,
        "nlat": nlat,
        "nlon": nlon,
        "nlev": nlev,
        "ntime": None,
        "extra_dims": {},
        "sigma_range": sigma_range,
        "has_sigma_half": False,
        "vertical_coord_type": vertical_coord_type,
        "damping_profiles": [],
        "variables": variables,
    }


_LAZY_OPTIONAL_MODULES: dict[str, str] = {
    "netCDF4": "netCDF4",
    "xr": "xarray",
    "cftime": "cftime",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY_OPTIONAL_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return _get_optional_module(name, module_name)
