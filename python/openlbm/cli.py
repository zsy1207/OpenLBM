"""Command-line interface for OpenLBM."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import threading
import time
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, cast

from . import __version__

if TYPE_CHECKING:
    import numpy as np

    from .model import DryLBM

_INT32_MAX: int = (1 << 31) - 1
_HEARTBEAT_INTERVAL_SEC = 0.5


def _cli_formatwarning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    line: str | None = None,
) -> str:
    del category, filename, lineno, line
    return f"openlbm: warning: {message}\n"


def _stderr_is_tty() -> bool:
    return bool(getattr(sys.stderr, "isatty", lambda: False)())


def _resolve_progress_enabled(args: argparse.Namespace, *, is_tty: bool) -> bool:
    if getattr(args, "quiet", False):
        return False
    mode = getattr(args, "progress", "auto")
    if mode == "off":
        return False
    if mode == "on" or getattr(args, "verbose", False):
        return True
    return is_tty


class _SolveHeartbeat:
    """Lightweight daemon heartbeat timer on TTY stderr while a native steady solve runs."""

    def __init__(
        self,
        prefix: str,
        *,
        enabled: bool,
        is_tty: bool,
        interval: float = _HEARTBEAT_INTERVAL_SEC,
    ) -> None:
        self._prefix = prefix
        self._enabled = enabled
        self._is_tty = is_tty
        self._interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_time = 0.0
        self._wrote_heartbeat = False

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            elapsed = time.monotonic() - self._start_time
            self._wrote_heartbeat = True
            sys.stderr.write(f"\r{self._prefix} ... elapsed {elapsed:.1f}s\x1b[K")
            sys.stderr.flush()

    def __enter__(self) -> _SolveHeartbeat:  # noqa: PYI034
        if not self._enabled:
            return self
        self._start_time = time.monotonic()
        sys.stderr.write(f"{self._prefix}\n")
        sys.stderr.flush()
        if self._is_tty and self._interval > 0.0:
            self._thread = threading.Thread(
                target=self._run,
                name="openlbm-solve-heartbeat",
                daemon=True,
            )
            self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._wrote_heartbeat:
            sys.stderr.write("\r\x1b[K")
            sys.stderr.flush()


def _finite_float(value: str) -> float:
    try:
        val = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {value!r}") from exc
    if not math.isfinite(val):
        raise argparse.ArgumentTypeError(f"must be a finite number, got {value!r}")
    return val


def _positive_finite_float(value: str) -> float:
    try:
        val = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {value!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise argparse.ArgumentTypeError(f"must be a finite positive number, got {value!r}")
    return val


def _c_int_range(min_value: int, max_value: int = _INT32_MAX) -> Callable[[str], int]:
    def _parse(value: str) -> int:
        try:
            val = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid int value: {value!r}") from exc
        if val < min_value or val > max_value:
            raise argparse.ArgumentTypeError(
                f"must be an integer in [{min_value}, {max_value}], got {value!r}"
            )
        return val

    return _parse


def _read_any(path: Path):
    from .io import is_grib_path, read_grib, read_netcdf

    return read_grib(path) if is_grib_path(path) else read_netcdf(path)


def _read_netcdf_for_convert(
    path: Path,
    *,
    to_grib: bool,
    time_index: int | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Read NetCDF4 input for ``openlbm convert`` using metadata-first filtering and slicing."""
    import numpy as np

    from .io import (
        _COORD_ALIASES,
        _DRY_DIAGNOSTIC_FIELDS,
        DEFAULT_MAX_IO_BYTES,
        _apply_derived_vertical_coord_type,
        _classify_3d_field,
        _DatasetByteBudget,
        _detect_cf_vertical_coord_type,
        _discover_alt_vertical_coords,
        _has_numeric_dtype,
        _inspect_field_vertical_coords,
        _inspect_netcdf_data_vars,
        _io_coordinate_info,
        _is_time_dim,
        _known_role,
        _nc_attrs,
        _open_netcdf_dataset,
        _read_netcdf_dataset,
        _unmask_float64,
        _validate_1d_coord,
        _validate_1d_coord_shape,
    )
    from .model import (
        _validate_1d_coord_shapes_from_mapping,
        _validate_vertical_coord_types,
    )

    with _open_netcdf_dataset(path) as ds:
        _validate_1d_coord_shapes_from_mapping(ds.variables)
        meta_shapes, meta_dims, meta_attrs, time_dims = _inspect_netcdf_data_vars(ds)
        coord_info = _io_coordinate_info(ds.variables, ds.variables, _nc_attrs)
        attrs: dict[str, Any] = {k: ds.getncattr(k) for k in ds.ncattrs()}

        coord_specs = {
            k: m
            for k, aliases in _COORD_ALIASES.items()
            if (m := next(((c, ds.variables[c]) for c in aliases if c in ds.variables), None))
        }
        budget = _DatasetByteBudget("NetCDF", DEFAULT_MAX_IO_BYTES)
        charged: set[str] = set()
        cached_coords: dict[str, np.ndarray] = {}
        sigma: np.ndarray | None = None
        sigma_coord_vtype: str | None = None
        if "sigma" in coord_specs:
            sig_name, sig_var = coord_specs["sigma"]
            _validate_1d_coord_shape(tuple(int(d) for d in getattr(sig_var, "shape", ())), sig_name)
            budget.charge(sig_name, sig_var)
            charged.add(sig_name)
            sigma = _validate_1d_coord(_unmask_float64(sig_var[:]), sig_name)
            cached_coords[sig_name] = sigma
            sigma_coord_vtype = _detect_cf_vertical_coord_type(_nc_attrs(sig_var))

        data_var_objs = [ds.variables[name] for name in meta_shapes]
        alt_coords = _discover_alt_vertical_coords(
            coord_specs,
            data_var_objs,
            time_dims=time_dims,
            already_budgeted=charged,
            budget=budget,
            lookup=ds.variables.get,
            get_dims=lambda v: getattr(v, "dimensions", ()),
            get_attrs=_nc_attrs,
            include_4d_time=True,
        )
        for cname, cvar in alt_coords.items():
            cached_coords[cname] = _unmask_float64(cvar[:])

        var_vertical_coord_types: dict[str, str] = {}
        three_d_var_names: list[str] = []
        time_3d_var_names: list[str] = []
        sigma_name = coord_info["chosen_coords"].get("sigma")
        for name, shape in meta_shapes.items():
            _classify_3d_field(
                name,
                len(shape),
                meta_dims[name],
                time_dims,
                sigma_name,
                var_vertical_coord_types,
                three_d_var_names,
                time_3d_var_names,
            )
        equivalent_sigma_fields: set[str] = set()
        _inspect_field_vertical_coords(
            three_d_var_names,
            time_3d_var_names=time_3d_var_names,
            var_dims=meta_dims,
            fields={},
            variables=ds.variables,
            coords=ds.variables,
            get_attrs=_nc_attrs,
            get_dims=lambda c: c.dimensions,
            cached=cached_coords,
            sigma=sigma,
            sigma_dim=coord_info["coord_dims"].get("sigma"),
            var_vertical_coord_types=var_vertical_coord_types,
            equivalent_sigma_fields=equivalent_sigma_fields,
        )
        meta_attrs_global = dict(attrs)
        meta_vtype_derived = _apply_derived_vertical_coord_type(
            meta_attrs_global,
            var_vertical_coord_types=var_vertical_coord_types,
            n_three_d_vars=len(three_d_var_names),
            sigma_coord_vtype=sigma_coord_vtype,
        )

        def validate_level_types(names: list[str]) -> None:
            _validate_vertical_coord_types(
                meta_attrs_global,
                var_vertical_coord_types=var_vertical_coord_types,
                selected_keys=names,
                attrs_vertical_coord_type_derived=meta_vtype_derived,
            )

        has_time = {
            name: (
                len(shape) in (3, 4)
                and len(meta_dims[name]) == len(shape)
                and _is_time_dim(meta_dims[name][0], time_dims)
            )
            for name, shape in meta_shapes.items()
        }
        spatial_ndim = {
            name: len(shape) - (1 if has_time[name] else 0) for name, shape in meta_shapes.items()
        }
        names_3d = [name for name in meta_shapes if spatial_ndim[name] == 3]
        model_3d = [
            name
            for name in names_3d
            if (role := _known_role(name, meta_attrs.get(name, {})))
            and role not in _DRY_DIAGNOSTIC_FIELDS
        ]
        resolved_sigma = sigma
        if model_3d:
            if resolved_sigma is None:
                # Enforce byte-budget bomb protection before rejecting missing sigma metadata.
                bomb_budget = _DatasetByteBudget("NetCDF", DEFAULT_MAX_IO_BYTES)
                for name in model_3d:
                    raw_shape = meta_shapes[name]
                    check_shape = (
                        raw_shape[1:]
                        if has_time[name]
                        and raw_shape[0] > 0
                        and (time_index is not None or to_grib)
                        else raw_shape
                    )
                    bomb_budget.charge(name, ds.variables[name], shape=check_shape)
            validate_level_types(model_3d)
            if resolved_sigma is None:
                raise ValueError(f"Cannot convert 3D variable(s) {model_3d}: no sigma levels found")
        if resolved_sigma is not None:
            resolved_sigma = np.asarray(resolved_sigma, dtype=np.float64)
            if not np.all((resolved_sigma >= 0.0) & (resolved_sigma <= 1.0)):
                if model_3d:
                    raise ValueError(
                        f"Cannot convert 3D variable(s) {model_3d}: the levels "
                        f"{resolved_sigma.tolist()} are not sigma levels in [0, 1]"
                    )
                resolved_sigma = None

        def fits(name: str) -> bool:
            if spatial_ndim[name] != 3 or name in model_3d:
                return spatial_ndim[name] >= 2
            vshape = meta_shapes[name][1:2] if has_time[name] else meta_shapes[name][:1]
            return (
                resolved_sigma is not None
                and str(var_vertical_coord_types.get(name) or "sigma").strip().lower() == "sigma"
                and resolved_sigma.shape == vshape
            )

        kept_names = [name for name in meta_shapes if fits(name)]
        left_out = [name for name in meta_shapes if name not in kept_names]
        if meta_shapes and not kept_names:
            validate_level_types(names_3d)
            raise ValueError(f"No 2D variable or 3D variable on sigma levels found in {left_out}")

        time_bearing = {name for name in kept_names if has_time[name]}
        if time_index is not None and not time_bearing:
            raise ValueError(
                f"--time-index={time_index} cannot be applied to non-trajectory input "
                "without a time dimension"
            )

        ntime: int | None = None
        if time_bearing:
            ntimes = {int(meta_shapes[name][0]) for name in time_bearing}
            if len(ntimes) > 1:
                raise ValueError(
                    f"Time-varying fields have inconsistent time lengths: {sorted(ntimes)}"
                )
            ntime = next(iter(ntimes))
            if time_index is not None and (time_index < -ntime or time_index >= ntime):
                raise ValueError(
                    f"--time-index={time_index} is out of bounds for trajectory with "
                    f"{ntime} time step(s) (valid range: {-ntime} to {ntime - 1})"
                )

        time_slices: dict[str, int] | None = None
        pre_sliced: dict[str, Any] | None = None
        if time_bearing and ntime is not None and ntime > 0 and (time_index is not None or to_grib):
            idx = -1 if time_index is None else time_index
            resolved_idx = idx + ntime if idx < 0 else idx
            time_slices = {name: resolved_idx for name in time_bearing}
            pre_sliced = {
                "time_bearing": time_bearing,
                "ntime": ntime,
                "resolved_idx": resolved_idx,
            }

        data = _read_netcdf_dataset(
            ds,
            variables=kept_names,
            time_slices=time_slices,
        )
        if to_grib and pre_sliced is not None and not data.get("time_coords"):
            var_time_dims = data.get("var_time_dims") or {}
            var_time_coord_keys = data.get("var_time_coord_keys") or {}
            grib_time_coords: dict[str, dict[str, Any]] = {}
            for name in sorted(time_bearing):
                tinfo = var_time_dims.get(name)
                if tinfo is None:
                    continue
                tdim, _tlen = tinfo
                for tkey in var_time_coord_keys.get(name, (tdim,)):
                    if tkey in grib_time_coords:
                        continue
                    tvar = ds.variables.get(tkey)
                    if tvar is None or tuple(getattr(tvar, "dimensions", ())) != (tdim,):
                        continue
                    tattrs = _nc_attrs(tvar)
                    tdims = tuple(getattr(tvar, "dimensions", ()))
                    if _has_numeric_dtype(tvar):
                        budget.charge(tkey, tvar)
                        grib_time_coords[tkey] = {
                            "values": _unmask_float64(tvar[:]),
                            "attrs": tattrs,
                            "kind": "numeric",
                            "dims": tdims,
                        }
                    else:
                        grib_time_coords[tkey] = {
                            "values": None,
                            "attrs": tattrs,
                            "kind": "non_numeric",
                            "dims": tdims,
                        }
            if grib_time_coords:
                data["time_coords"] = grib_time_coords

    if (
        meta_vtype_derived
        and not data.get("vertical_coord_type_derived")
        and "vertical_coord_type" not in (data.get("attrs") or {})
        and "vertical_coord_type" in meta_attrs_global
    ):
        data["attrs"] = {
            **(data.get("attrs") or {}),
            "vertical_coord_type": meta_attrs_global["vertical_coord_type"],
        }
        data["vertical_coord_type_derived"] = True

    if left_out:
        warnings.warn(
            f"Not converted, because they are not on the sigma levels of the output: {left_out}",
            UserWarning,
            stacklevel=2,
        )
    return data, pre_sliced


def _has_leading_time_axis(name: str, arr: np.ndarray, data: Mapping[str, Any]) -> bool:
    """Return True if ``arr`` carries a leading time dimension in ``data``."""
    from .io import _is_time_dim

    if arr.ndim not in (3, 4):
        return False
    var_dims = data.get("var_dims") or {}
    time_dims = data.get("time_dims")
    var_time_dims = data.get("var_time_dims") or {}
    dims = var_dims.get(name)
    if dims is not None and len(dims) == arr.ndim:
        if _is_time_dim(dims[0], time_dims):
            return True
        tinfo = var_time_dims.get(name)
        return tinfo is not None and dims[0] == tinfo[0]
    tinfo = var_time_dims.get(name)
    return tinfo is not None and int(tinfo[1]) == arr.shape[0] and arr.shape[0] > 1


def _select_sigma_fields(
    data: Mapping[str, Any], fields: Mapping[str, np.ndarray], var_attrs: Mapping[str, Any]
) -> dict[str, Any]:
    """Return ``fields``, ``sigma``, ``sigma_half`` and ``attrs`` for the output file.

    Model fields on other than sigma levels are an error. Other variables that do not fit
    the sigma levels of the model fields are left out with a warning.
    """
    import numpy as np

    from .io import _DRY_DIAGNOSTIC_FIELDS, _known_role
    from .model import _resolve_selected_sigma, _validate_vertical_coord_types

    level_types = data.get("var_vertical_coord_types") or {}
    var_sigma = data.get("var_sigma") or {}

    def validate_level_types(names: list[str]) -> None:
        _validate_vertical_coord_types(
            data.get("attrs"),
            var_vertical_coord_types=level_types,
            selected_keys=names,
            attrs_vertical_coord_type_derived=bool(data.get("vertical_coord_type_derived")),
        )

    has_time = {name: _has_leading_time_axis(name, arr, data) for name, arr in fields.items()}
    spatial_ndim = {name: arr.ndim - (1 if has_time[name] else 0) for name, arr in fields.items()}
    names_3d = [name for name in fields if spatial_ndim[name] == 3]
    model_3d = [
        name
        for name in names_3d
        if (role := _known_role(name, var_attrs.get(name, {})))
        and role not in _DRY_DIAGNOSTIC_FIELDS
    ]
    sigma = data.get("sigma")
    if model_3d:
        validate_level_types(model_3d)
        selected_3d = {
            n: (
                fields[n][0]
                if fields[n].shape[0] > 0
                else np.empty(fields[n].shape[1:], dtype=fields[n].dtype)
            )
            if has_time[n]
            else fields[n]
            for n in model_3d
        }
        sigma = _resolve_selected_sigma(sigma, selected_3d, var_sigma)
        if sigma is None:
            raise ValueError(f"Cannot convert 3D variable(s) {model_3d}: no sigma levels found")
    if sigma is not None:
        sigma = np.asarray(sigma, dtype=np.float64)
        if not np.all((sigma >= 0.0) & (sigma <= 1.0)):
            if model_3d:
                raise ValueError(
                    f"Cannot convert 3D variable(s) {model_3d}: the levels {sigma.tolist()} "
                    f"are not sigma levels in [0, 1]"
                )
            sigma = None

    def fits(name: str) -> bool:
        if spatial_ndim[name] != 3 or name in model_3d:
            return spatial_ndim[name] >= 2
        own = np.asarray(var_sigma.get(name, sigma), dtype=np.float64)
        vshape = fields[name].shape[1:2] if has_time[name] else fields[name].shape[:1]
        return (
            sigma is not None
            and str(level_types.get(name) or "sigma").strip().lower() == "sigma"
            and own.shape == sigma.shape == vshape
            and np.allclose(own, sigma, rtol=0.0, atol=1e-12)
        )

    kept = {name: arr for name, arr in fields.items() if fits(name)}
    left_out = [name for name in fields if name not in kept]
    if fields and not kept:
        validate_level_types(names_3d)
        raise ValueError(f"No 2D variable or 3D variable on sigma levels found in {left_out}")
    if left_out:
        warnings.warn(
            f"Not converted, because they are not on the sigma levels of the output: {left_out}",
            UserWarning,
            stacklevel=3,
        )

    attrs = dict(data.get("attrs") or {})
    sigma_half = data.get("sigma_half")
    damping_profiles = data.get("damping_profiles")
    has_3d = any(spatial_ndim[name] == 3 for name in kept)
    if data.get("vertical_coord_type_derived"):
        # Derived from all variables of the input, including those left out.
        level_type = attrs.pop("vertical_coord_type", "sigma")
        if has_3d:
            attrs["vertical_coord_type"] = "sigma"
        elif level_type != "sigma":
            sigma = None
    if sigma is None:
        sigma_half = None
        damping_profiles = None
    return {
        "fields": kept,
        "sigma": sigma,
        "sigma_half": sigma_half,
        "damping_profiles": damping_profiles,
        "attrs": attrs,
    }


def _prepare_conversion(data: Mapping[str, Any], to_grib: bool) -> dict[str, Any]:
    """Convert known fields to SI units and reject data that does not fit the output."""
    from .io import (
        FIELD_META,
        _contradicts_field,
        _decode_str_attr,
        _is_si_unit,
        convert_fields_to_si,
    )

    raw_var_attrs = data.get("var_attrs") or {}
    output = _select_sigma_fields(data, data["fields"], raw_var_attrs)
    fields, var_attrs = convert_fields_to_si(output["fields"], raw_var_attrs)
    output = {**output, "fields": fields}
    if to_grib:
        # A GRIB2 parameter implies its quantity and units.
        for name in fields:
            if _contradicts_field(name, var_attrs.get(name, {})):
                raise ValueError(
                    f"Cannot write '{name}' to GRIB2: its standard_name "
                    f"{var_attrs[name]['standard_name']!r} is a different quantity"
                )
            units = _decode_str_attr(var_attrs.get(name, {}).get("units"))
            expected = FIELD_META[name]["units"] if name in FIELD_META else None
            if units is not None and expected is not None and not _is_si_unit(units, expected):
                raise ValueError(
                    f"Cannot write '{name}' with units {units!r} to GRIB2, "
                    f"which stores it in {expected!r}"
                )
    for name, arr in fields.items():
        if arr is not data["fields"][name]:
            print(
                f"Converted {name} from {data['var_attrs'][name]['units']} "
                f"to {var_attrs[name]['units']}"
            )
    return {**data, **output, "var_attrs": var_attrs}


def _validate_grib_netcdf_compression_flags(
    *,
    zlib: bool,
    complevel: int,
    shuffle: bool,
) -> None:
    non_default: list[str] = []
    if zlib is not True:
        non_default.append("--no-zlib")
    if complevel != 4:
        non_default.append(f"--complevel={complevel}")
    if shuffle is not True:
        non_default.append("--no-shuffle")
    if non_default:
        flags_str = ", ".join(non_default)
        raise ValueError(
            f"NetCDF4 compression option(s) ({flags_str}) are only supported for "
            "NetCDF4 output; GRIB2 output does not support NetCDF4 compression options"
        )


def _add_netcdf_compression_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--zlib",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable zlib compression for NetCDF4 output (default: True)",
    )
    subparser.add_argument(
        "--complevel",
        type=_c_int_range(0, 9),
        default=4,
        help="NetCDF4 zlib compression level 0-9 (default: 4)",
    )
    subparser.add_argument(
        "--shuffle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable HDF5 byte-shuffle filter for compressed NetCDF4 output (default: True)",
    )


def _write_any(
    path: Path,
    data,
    *,
    time_index: int | None = None,
    dropped_attrs: list[str] | None = None,
    pre_sliced: Mapping[str, Any] | None = None,
    zlib: bool = True,
    complevel: int = 4,
    shuffle: bool = True,
) -> bool:
    import numpy as np

    from .io import (
        _normalize_cf_time_for_write,
        _resolve_selected_time_coord,
        _validate_damping_profile_metadata,
        _validate_io_field_axes,
        is_grib_path,
        write_grib,
        write_netcdf,
    )
    from .model import _check_grib_nonroundtrippable_config

    _validate_io_field_axes(data, tuple(data["fields"]), allow_time_axis=True)
    damping_profiles = data.get("damping_profiles") or {}
    _validate_damping_profile_metadata(
        data,
        tuple(pname for pname, val in damping_profiles.items() if val is not None),
    )
    fields: Mapping[str, np.ndarray] = data["fields"]
    if pre_sliced is not None:
        time_bearing: set[str] = set()
        ntime: int | None = None
    else:
        time_bearing = {
            name for name, arr in fields.items() if _has_leading_time_axis(name, arr, data)
        }
        if time_index is not None and not time_bearing:
            raise ValueError(
                f"--time-index={time_index} cannot be applied to non-trajectory input "
                "without a time dimension"
            )

        ntime = None
        if time_bearing:
            ntimes = {int(fields[name].shape[0]) for name in time_bearing}
            if len(ntimes) > 1:
                raise ValueError(
                    f"Time-varying fields have inconsistent time lengths: {sorted(ntimes)}"
                )
            ntime = next(iter(ntimes))
            if time_index is not None and (time_index < -ntime or time_index >= ntime):
                raise ValueError(
                    f"--time-index={time_index} is out of bounds for trajectory with "
                    f"{ntime} time step(s) (valid range: {-ntime} to {ntime - 1})"
                )

    if is_grib_path(path):
        _validate_grib_netcdf_compression_flags(
            zlib=zlib,
            complevel=complevel,
            shuffle=shuffle,
        )
        attrs = data.get("attrs") or {}
        flags = _check_grib_nonroundtrippable_config(
            vertical_scheme=attrs.get("vertical_scheme"),
            hdiff_momentum_mode=attrs.get("hdiff_momentum_mode"),
            sigma=data.get("sigma"),
            sigma_half=data.get("sigma_half"),
            damping_preset=attrs.get("damping_preset"),
            hdiff_order=attrs.get("hdiff_order"),
            hdiff_efold_sec=attrs.get("hdiff_efold_sec"),
            pi_damping=attrs.get("pi_damping"),
            damping_profiles=damping_profiles,
        )
        warned = False
        if any(flags.values()):
            msg = (
                "GRIB2 output does not store vertical_scheme, sigma_half interfaces, "
                "hdiff_momentum_mode, or damping/hyper-diffusion settings; pass these "
                "options explicitly in Python (e.g. vertical_scheme / sigma_half / "
                "hdiff_momentum_mode) or in the CLI (--vertical-scheme / "
                "--hdiff-momentum-mode / --damping-preset / --hdiff-order / "
                "--hdiff-efold-sec / --pi-damping) when importing from GRIB2, "
                "or use NetCDF4 for lossless configuration round-trips."
            )
            if dropped_attrs:
                msg = (
                    f"{msg} GRIB2 format also drops custom global attributes: "
                    f"{', '.join(dropped_attrs)}."
                )
            warnings.warn(msg, UserWarning, stacklevel=2)
            warned = True
        out_fields: Mapping[str, np.ndarray] = fields
        if pre_sliced is not None:
            grib_time_bearing = pre_sliced["time_bearing"]
            grib_ntime = int(pre_sliced["ntime"])
            resolved_idx = int(pre_sliced["resolved_idx"])
        elif time_bearing and ntime is not None:
            grib_time_bearing = time_bearing
            grib_ntime = ntime
            idx = -1 if time_index is None else time_index
            resolved_idx = idx + grib_ntime if idx < 0 else idx
        else:
            grib_time_bearing = set()
            grib_ntime = 0
            resolved_idx = 0

        if grib_time_bearing and grib_ntime > 0:
            raw_time, raw_time_attrs = _resolve_selected_time_coord(
                data, grib_time_bearing, allow_missing=True
            )
            time_arr, _, _ = _normalize_cf_time_for_write(raw_time, raw_time_attrs)
            if time_index is None:
                snap_desc = (
                    f"final snapshot (t={float(time_arr[resolved_idx]):g}s)"
                    if time_arr is not None and len(time_arr) == grib_ntime
                    else f"final snapshot (index {resolved_idx})"
                )
            else:
                snap_desc = (
                    f"snapshot {time_index} (t={float(time_arr[resolved_idx]):g}s)"
                    if time_arr is not None and len(time_arr) == grib_ntime
                    else f"snapshot {time_index}"
                )
            warnings.warn(
                f"GRIB2 output does not support multi-step trajectories ({grib_ntime} time steps); "
                f"writing only the {snap_desc}. "
                "Use NetCDF4 output to preserve the full trajectory and time coordinate.",
                UserWarning,
                stacklevel=2,
            )
            if pre_sliced is None:
                out_fields = {
                    name: np.ascontiguousarray(arr[resolved_idx])
                    if name in grib_time_bearing
                    else arr
                    for name, arr in fields.items()
                }
        write_grib(path, out_fields, sigma=data["sigma"], lat=data["lat"], lon=data["lon"])
        return warned
    nc_time_origin: str | None = None
    nc_calendar = "proleptic_gregorian"
    nc_var_dims: dict[str, tuple[str, ...]] | None = None
    if time_bearing and ntime is not None and time_index is not None:
        resolved_idx = time_index + ntime if time_index < 0 else time_index
        nc_fields: Mapping[str, np.ndarray] = {
            name: np.ascontiguousarray(arr[resolved_idx]) if name in time_bearing else arr
            for name, arr in fields.items()
        }
        nc_time = None
    else:
        nc_fields = fields
        if time_bearing:
            raw_time, raw_time_attrs = _resolve_selected_time_coord(data, time_bearing)
            nc_time, nc_time_origin, nc_calendar = _normalize_cf_time_for_write(
                raw_time, raw_time_attrs
            )
            nc_var_dims = {
                name: (("time", "sigma", "lat", "lon") if arr.ndim == 4 else ("time", "lat", "lon"))
                if name in time_bearing
                else (("sigma", "lat", "lon") if arr.ndim == 3 else ("lat", "lon"))
                for name, arr in nc_fields.items()
            }
        else:
            nc_time = None
    write_netcdf(
        path,
        nc_fields,
        sigma=data["sigma"],
        sigma_half=data.get("sigma_half"),
        lat=data["lat"],
        lon=data["lon"],
        time=nc_time,
        time_origin=nc_time_origin,
        calendar=nc_calendar,
        attrs=data.get("attrs"),
        var_attrs=data.get("var_attrs"),
        var_dims=nc_var_dims,
        damping_profiles=data.get("damping_profiles"),
        zlib=zlib,
        complevel=complevel,
        shuffle=shuffle,
    )
    return False


def _write_model_output(
    model: DryLBM,
    path: Path,
    result: Mapping[str, Any],
    *,
    time_origin: str | None = None,
    zlib: bool = True,
    complevel: int = 4,
    shuffle: bool = True,
) -> None:
    from .io import is_grib_path

    if is_grib_path(path):
        if time_origin is not None:
            raise ValueError(
                "--time-origin is only supported for NetCDF4 output; "
                "GRIB2 output does not support time_origin"
            )
        _validate_grib_netcdf_compression_flags(
            zlib=zlib,
            complevel=complevel,
            shuffle=shuffle,
        )
        model.to_grib(path, result)
    else:
        model.to_netcdf(
            path,
            result,
            time_origin=time_origin,
            zlib=zlib,
            complevel=complevel,
            shuffle=shuffle,
        )


def _add_model_run_args(
    subparser: argparse.ArgumentParser,
    *,
    forcing_required: bool = True,
) -> None:
    subparser.add_argument(
        "-T",
        "--truncation",
        type=int,
        default=None,
        help="Spectral truncation T (auto-inferred from --basic-state, else 21)",
    )
    subparser.add_argument(
        "-L",
        "--nlev",
        type=int,
        default=None,
        help="Number of vertical sigma levels (taken from --basic-state, else 20)",
    )
    subparser.add_argument(
        "--basic-state", type=Path, default=None, help="NetCDF or GRIB2 basic state"
    )
    subparser.add_argument(
        "--forcing",
        type=Path,
        required=forcing_required,
        default=None,
        help="NetCDF or GRIB2 forcing file",
    )
    subparser.add_argument("--output", type=Path, required=True, help="Output NetCDF or GRIB2 path")
    subparser.add_argument(
        "--spectral-truncate",
        action="store_true",
        default=False,
        help="Spectrally project --basic-state onto truncation T (default: preserve raw grid values)",  # noqa: E501
    )
    subparser.add_argument("-j", "--threads", type=int, default=0, help="OpenMP threads (0=auto)")
    subparser.add_argument(
        "--damping-preset",
        choices=["default", "experimental_weak_ft"],
        default=None,
        help=(
            "Linear damping and hyper-diffusion preset (default or experimental_weak_ft; "
            "preserved/defaulted from --basic-state metadata when omitted)"
        ),
    )
    subparser.add_argument(
        "--vertical-scheme",
        choices=["simmons_burridge", "legacy_midpoint", "arakawa_suarez"],
        default=None,
        help=(
            "Vertical discretization scheme: 'simmons_burridge' (default for fresh runs), "
            "'legacy_midpoint' (v0.1 arithmetic midpoint), or 'arakawa_suarez' "
            "(opt-in Exner-coordinate scheme); preserved/defaulted from --basic-state "
            "metadata when omitted"
        ),
    )
    subparser.add_argument(
        "--hdiff-momentum-mode",
        choices=["shifted", "legacy", "historical_shifted"],
        default=None,
        help=(
            "Momentum (vor/div) horizontal hyper-diffusion mode: "
            "'shifted' (default for fresh runs; subtracts n=1 solid-body eigenvalue)"
            ", 'legacy' (v0.1 unshifted power law), or 'historical_shifted' "
            "(shifted numerator with scalar normalization); preserved/defaulted "
            "from --basic-state metadata when omitted"
        ),
    )
    subparser.add_argument(
        "--hdiff-order",
        type=_c_int_range(0),
        default=None,
        help=(
            "Hyper-diffusion order p (integer >= 0, default: 2 for nabla^4; "
            "preserved/defaulted from --basic-state metadata when omitted)"
        ),
    )
    subparser.add_argument(
        "--hdiff-efold-sec",
        type=_finite_float,
        default=None,
        help=(
            "Hyper-diffusion e-folding time [s] at wavenumber T (finite float; "
            "<= 0 disables; preserved/defaulted from --basic-state metadata when omitted)"
        ),
    )
    subparser.add_argument(
        "--pi-damping",
        type=float,
        default=None,
        help=(
            "Linear damping rate on surface log-pressure pi [s^-1] (>= 0; default: 0 "
            "for fresh runs; preserved/defaulted from --basic-state metadata when omitted)"
        ),
    )
    subparser.add_argument(
        "--convert-units",
        action="store_true",
        default=False,
        help=(
            "Convert recognized non-SI CF units (e.g. hPa, degC, K day-1) to SI on load "
            "for --basic-state, --forcing, and --initial-state (default: strict SI)"
        ),
    )
    subparser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Show progress and status updates on stderr",
    )
    subparser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        default=False,
        help="Suppress progress and status updates on stderr",
    )
    subparser.add_argument(
        "--progress",
        choices=["auto", "on", "off"],
        default="auto",
        help="Progress output on stderr: 'auto' (TTY only), 'on', or 'off' (default: auto)",
    )
    _add_netcdf_compression_args(subparser)


def _open_model(
    basic_state: Path | None,
    truncation: int | None,
    nlev: int | None,
    num_threads: int,
    damping_preset: str | None = None,
    hdiff_momentum_mode: str | None = None,
    *,
    vertical_scheme: str | None = None,
    hdiff_order: int | None = None,
    hdiff_efold_sec: float | None = None,
    precond_max_bytes: int | None = None,
    pi_damping: float | None = None,
    spectral_truncate: bool = False,
    transient_only: bool = False,
    convert_units: bool = False,
) -> DryLBM:
    from .io import is_grib_path
    from .model import DryLBM

    extra_kwargs: dict[str, Any] = {}
    if damping_preset is not None:
        extra_kwargs["damping_preset"] = damping_preset
    if vertical_scheme is not None:
        extra_kwargs["vertical_scheme"] = vertical_scheme
    if hdiff_momentum_mode is not None:
        extra_kwargs["hdiff_momentum_mode"] = hdiff_momentum_mode
    if hdiff_order is not None:
        extra_kwargs["hdiff_order"] = hdiff_order
    if hdiff_efold_sec is not None:
        extra_kwargs["hdiff_efold_sec"] = hdiff_efold_sec
    if precond_max_bytes is not None:
        extra_kwargs["precond_max_bytes"] = precond_max_bytes
    if pi_damping is not None:
        extra_kwargs["pi_damping"] = pi_damping
    if transient_only:
        extra_kwargs["transient_only"] = True

    if basic_state is not None:
        if nlev is not None:
            raise ValueError(
                "Cannot specify -L/--nlev together with --basic-state; "
                "vertical levels are taken from the basic state file"
            )
        if is_grib_path(basic_state):
            return DryLBM.from_grib(
                basic_state,
                truncation=truncation,
                num_threads=num_threads,
                spectral_truncate=spectral_truncate,
                warn_subtruncation=False,
                convert_units=convert_units,
                **extra_kwargs,
            )
        return DryLBM.from_netcdf(
            basic_state,
            truncation=truncation,
            num_threads=num_threads,
            spectral_truncate=spectral_truncate,
            warn_subtruncation=False,
            convert_units=convert_units,
            **extra_kwargs,
        )
    return DryLBM(
        truncation=21 if truncation is None else truncation,
        nlev=20 if nlev is None else nlev,
        num_threads=num_threads,
        **extra_kwargs,
    )


_PERSISTED_PHYSICS_ATTRS: tuple[str, ...] = (
    "truncation",
    "vertical_scheme",
    "hdiff_momentum_mode",
    "damping_preset",
    "hdiff_order",
    "hdiff_efold_sec",
    "pi_damping",
    "spectral_truncate",
    "vertical_coord_type",
)


def _json_safe(value: Any) -> Any:
    import numpy as np

    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        val = float(value)
        return val if math.isfinite(val) else str(val)
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _inspect_file_metadata(path: Path) -> dict[str, Any]:
    from .io import (
        FIELD_META,
        _decode_str_attr,
        _inspect_grib_metadata,
        _inspect_netcdf_metadata,
        _is_si_unit,
        _known_role,
        _parse_unit,
        is_grib_path,
    )
    from .model import _resolve_io_truncation

    grib = is_grib_path(path)
    meta = _inspect_grib_metadata(path) if grib else _inspect_netcdf_metadata(path)
    attrs: Mapping[str, Any] = meta["attrs"]
    nlat: int | None = meta["nlat"]
    nlon: int | None = meta["nlon"]
    nlev: int | None = meta["nlev"]
    ntime: int | None = meta["ntime"]
    vertical_coord_type: str | None = meta["vertical_coord_type"]
    sigma_range: list[float] | None = meta["sigma_range"]
    has_sigma_half: bool = bool(meta["has_sigma_half"])
    active_damping: list[str] = list(meta["damping_profiles"])
    raw_vars: Mapping[str, Mapping[str, Any]] = meta["variables"]
    extra_dims: dict[str, int] = {str(k): int(v) for k, v in (meta.get("extra_dims") or {}).items()}

    inferred_truncation: int | None = None
    saved_truncation: int | None = None
    if nlat is not None and nlon is not None and nlat >= 2 and nlon >= 4:
        inferred_truncation, saved_truncation = _resolve_io_truncation(None, attrs, nlat, nlon)

    persisted_metadata: dict[str, Any] = {}
    for key in _PERSISTED_PHYSICS_ATTRS:
        if key in attrs:
            persisted_metadata[key] = _json_safe(attrs[key])
    for key, val in sorted(attrs.items()):
        if str(key).startswith("physical_constants_"):
            persisted_metadata[str(key)] = _json_safe(val)
    if active_damping:
        persisted_metadata["damping_profiles"] = active_damping

    variables: dict[str, dict[str, Any]] = {}
    non_si_advisories: list[str] = []
    for name, vmeta in raw_vars.items():
        vattrs: Mapping[str, Any] = vmeta.get("attrs") or {}
        role = _known_role(name, vattrs)
        raw_units = _decode_str_attr(vattrs.get("units"))
        units = raw_units
        if grib and units is None and role is not None and role in FIELD_META:
            units = FIELD_META[role]["units"]
        standard_name = _decode_str_attr(vattrs.get("standard_name"))
        expected_si = FIELD_META[role]["units"] if role is not None and role in FIELD_META else None
        requires_convert = False
        if units is not None and expected_si is not None and not _is_si_unit(units, expected_si):
            parsed = _parse_unit(units)
            if parsed is not None and parsed[0] == expected_si:
                requires_convert = True
                non_si_advisories.append(
                    f"{name}: units {units!r} -> SI {expected_si!r} (pass --convert-units)"
                )
            else:
                non_si_advisories.append(
                    f"{name}: units {units!r} (expected SI {expected_si!r}; "
                    "not automatically convertible)"
                )
        var_entry: dict[str, Any] = {
            "dims": [str(dim) for dim in vmeta["dims"]],
            "shape": [int(dim) for dim in vmeta["shape"]],
            "dtype": str(vmeta["dtype"]),
            "units": units,
            "role": role,
            "expected_si_units": expected_si,
            "requires_convert_units": requires_convert,
        }
        if standard_name is not None:
            var_entry["standard_name"] = standard_name
        variables[name] = var_entry

    return {
        "file": str(path),
        "format": meta["format"],
        "grid": {
            "nlat": nlat,
            "nlon": nlon,
            "nlev": nlev,
            "ntime": ntime,
        },
        "extra_dims": extra_dims,
        "inferred_truncation": inferred_truncation,
        "saved_truncation": saved_truncation,
        "vertical_coord_type": vertical_coord_type,
        "sigma_range": sigma_range,
        "has_sigma_half": has_sigma_half,
        "persisted_metadata": persisted_metadata,
        "attrs": _json_safe(attrs),
        "variables": variables,
        "non_si_advisories": non_si_advisories,
    }


def _format_file_info(info: Mapping[str, Any]) -> str:
    grid = info["grid"]
    nlat, nlon, nlev, ntime = grid["nlat"], grid["nlon"], grid["nlev"], grid["ntime"]
    lines = [f"File: {info['file']} ({info['format']})"]

    grid_parts: list[str] = []
    if nlat is not None and nlon is not None:
        grid_parts.append(f"{nlat}x{nlon} (lat x lon)")
    if nlev is not None:
        grid_parts.append(f"{nlev} levels")
    if ntime is not None:
        grid_parts.append(f"{ntime} time steps")
    trunc = info["inferred_truncation"]
    if trunc is not None:
        trunc_src = "saved" if info["saved_truncation"] is not None else "inferred"
        grid_parts.append(f"T{trunc} ({trunc_src})")
    if grid_parts:
        lines.append(f"Grid: {', '.join(grid_parts)}")

    extra_dims: Mapping[str, int] = info.get("extra_dims") or {}
    if extra_dims:
        extra_str = ", ".join(f"{k}={v}" for k, v in extra_dims.items())
        lines.append(f"Extra dimensions: {extra_str} (unsupported by DryLBM)")

    vcoord = info["vertical_coord_type"]
    if vcoord is None:
        vcoord = "none (surface-only)" if nlev is None else "unknown"
    v_parts = [vcoord]
    if info["sigma_range"] is not None:
        smin, smax = info["sigma_range"]
        v_parts.append(f"sigma=[{smin:.6g}, {smax:.6g}]")
    if info["has_sigma_half"]:
        v_parts.append("sigma_half=present")
    lines.append(f"Vertical: {', '.join(v_parts)}")

    persisted: Mapping[str, Any] = info["persisted_metadata"]
    if persisted:
        meta_str = ", ".join(f"{k}={v}" for k, v in persisted.items())
        lines.append(f"Persisted metadata: {meta_str}")

    variables: Mapping[str, Mapping[str, Any]] = info["variables"]
    if variables:
        lines.append("Variables:")
        for name, vmeta in variables.items():
            dims_list = vmeta.get("dims")
            dims_str = f"dims=({', '.join(dims_list)}), " if dims_list else ""
            shape_str = "x".join(str(d) for d in vmeta["shape"])
            units_str = vmeta["units"] if vmeta["units"] is not None else "unspecified"
            suffix = ""
            if vmeta["requires_convert_units"]:
                suffix = f" [non-SI; expected {vmeta['expected_si_units']}, use --convert-units]"
            lines.append(
                f"  - {name}: {dims_str}shape=({shape_str}), dtype={vmeta['dtype']}, "
                f"units={units_str}{suffix}"
            )
    else:
        lines.append("Variables: (none)")

    advisories: list[str] = info["non_si_advisories"]
    if advisories:
        lines.append("Unit advisories:")
        for adv in advisories:
            lines.append(f"  - {adv}")

    return "\n".join(lines)


def _add_prepare_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--demo",
        action="store_true",
        help=(
            "Synthesize a regular-grid pressure-level dataset in memory, run the full "
            "preparation pipeline, and reload with DryLBM.from_netcdf."
        ),
    )
    parser.add_argument("--input", type=Path, help="Combined or pressure-level NetCDF file.")
    parser.add_argument("--u-file", type=Path, help="NetCDF file containing 3D u.")
    parser.add_argument("--v-file", type=Path, help="NetCDF file containing 3D v.")
    parser.add_argument("--t-file", type=Path, help="NetCDF file containing 3D T.")
    parser.add_argument(
        "--ps-file", type=Path, help="NetCDF file containing true surface pressure ps/sp."
    )
    parser.add_argument(
        "--surface-file",
        type=Path,
        help=(
            "NetCDF file containing 2 m T and 10 m u/v near-surface anchors "
            "(enables surface anchors automatically unless --no-surface-anchors is passed)."
        ),
    )
    parser.add_argument("--u-var", help="Variable name for 3D zonal wind.")
    parser.add_argument("--v-var", help="Variable name for 3D meridional wind.")
    parser.add_argument("--t-var", help="Variable name for 3D temperature.")
    parser.add_argument("--ps-var", help="Variable name for true surface pressure.")
    parser.add_argument("--t2m-var", help="Variable name for 2 m temperature anchor.")
    parser.add_argument("--u10-var", help="Variable name for 10 m zonal wind anchor.")
    parser.add_argument("--v10-var", help="Variable name for 10 m meridional wind anchor.")
    parser.add_argument(
        "--time-index",
        type=int,
        default=None,
        help="0-based time slice index when input files have multiple time steps.",
    )
    parser.add_argument(
        "-T",
        "--truncation",
        type=int,
        default=21,
        help="Target spectral truncation (default: 21; use 42 for T42L20).",
    )
    parser.add_argument(
        "-L",
        "--nlev",
        type=int,
        default=20,
        help="Target number of sigma levels (default: 20).",
    )
    parser.add_argument(
        "--vertical-scheme",
        choices=("simmons_burridge", "legacy_midpoint", "arakawa_suarez"),
        default="simmons_burridge",
        help="Target DryLBM vertical discretization scheme (default: simmons_burridge).",
    )
    parser.add_argument(
        "--hdiff-momentum-mode",
        choices=("shifted", "legacy", "historical_shifted"),
        default="shifted",
        help="Target DryLBM momentum hyper-diffusion mode (default: shifted).",
    )
    parser.add_argument(
        "--vertical-coord",
        choices=("auto", "pressure", "hybrid"),
        default="auto",
        help="Input vertical coordinate type: auto, pressure, or hybrid (default: auto).",
    )
    parser.add_argument("--ap-var", help="Variable name for hybrid coordinate ap [Pa].")
    parser.add_argument("--a-var", help="Variable name for dimensionless hybrid coordinate a.")
    parser.add_argument("--b-var", help="Variable name for dimensionless hybrid coordinate b.")
    parser.add_argument("--p0-var", help="Variable name for hybrid reference pressure p0.")
    parser.add_argument(
        "--p0",
        type=_positive_finite_float,
        default=None,
        help="Explicit hybrid reference pressure p0 [Pa].",
    )
    anchor_group = parser.add_mutually_exclusive_group()
    anchor_group.add_argument(
        "--use-surface-anchors",
        dest="use_surface_anchors",
        action="store_true",
        default=None,
        help="Use 2 m T and 10 m u/v to bracket near-surface sigma levels above ground.",
    )
    anchor_group.add_argument(
        "--no-surface-anchors",
        dest="use_surface_anchors",
        action="store_false",
        help="Disable near-surface anchors (strict pressure-level brackets only).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output NetCDF4 basic-state path (required unless --demo is set).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Reload the written NetCDF4 file with DryLBM.from_netcdf after writing.",
    )


def _verify_prepared_reload(path: Path) -> None:
    from .model import DryLBM

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with DryLBM.from_netcdf(path, spectral_truncate=True) as model:
            summary = (
                f"DryLBM.from_netcdf verified: T{model.truncation}L{model.nlev}, "
                f"nlat={model.nlat}, nlon={model.nlon}, "
                f"scheme={model.vertical_scheme.name.lower()}"
            )
    if caught:
        messages = "; ".join(str(w.message) for w in caught)
        raise RuntimeError(f"DryLBM.from_netcdf emitted unexpected warning(s): {messages}")
    print(summary)


def _prepare_and_report(
    *,
    source: Any = None,
    u_source: Any = None,
    v_source: Any = None,
    t_source: Any = None,
    ps_source: Any = None,
    surface_source: Any = None,
    truncation: int = 21,
    nlev: int = 20,
    vertical_scheme: str = "simmons_burridge",
    hdiff_momentum_mode: str = "shifted",
    use_surface_anchors: bool | None = None,
    vertical_coord: str = "auto",
    output_path: Path,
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
) -> dict[str, Any]:
    from .reanalysis import prepare_basic_state

    try:
        _, diagnostics = prepare_basic_state(
            source,
            u_source=u_source,
            v_source=v_source,
            t_source=t_source,
            ps_source=ps_source,
            surface_source=surface_source,
            truncation=truncation,
            nlev=nlev,
            vertical_scheme=vertical_scheme,
            hdiff_momentum_mode=hdiff_momentum_mode,
            use_surface_anchors=use_surface_anchors,
            vertical_coord=cast(Literal["auto", "pressure", "hybrid"], vertical_coord),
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
            return_diagnostics=True,
        )
    except ValueError as exc:
        if not use_surface_anchors and "use_surface_anchors=True" in str(exc):
            raise ValueError(f"{exc} (CLI: pass `openlbm prepare --use-surface-anchors`)") from exc
        raise
    src_shape = diagnostics["src_shape"]
    dst_shape = diagnostics["dst_shape"]
    target_sigma = diagnostics["target_sigma"]
    anchor_pct_by_level = diagnostics["anchor_pct_by_level"]
    anchors_enabled = bool(diagnostics["use_surface_anchors"])

    print(
        f"Prepared T{truncation}L{nlev} basic state "
        f"(src={src_shape}, dst={dst_shape}, "
        f"surface_anchors={'enabled' if anchors_enabled else 'disabled'})"
    )
    if anchors_enabled:
        nonzero_levels = [
            f"sigma={target_sigma[k]:.4f}: {pct:.2f}%"
            for k, pct in enumerate(anchor_pct_by_level)
            if pct > 0.0
        ]
        summary = ", ".join(nonzero_levels) if nonzero_levels else "0.00% on all levels"
        print(f"Near-surface anchor coverage: {summary}")

    print(f"Wrote native-sigma basic state: {output_path}")
    return {
        "output_path": output_path,
        "anchor_pct_by_level": anchor_pct_by_level,
        "total_anchored": diagnostics["total_anchored"],
        "use_surface_anchors": anchors_enabled,
    }


def _run_prepare_command(args: argparse.Namespace) -> int:
    from .reanalysis import make_synthetic_reanalysis_dataset

    if args.demo:
        use_anchors = True if args.use_surface_anchors is None else args.use_surface_anchors
        demo_ds = make_synthetic_reanalysis_dataset()
        if args.output is not None:
            _prepare_and_report(
                source=demo_ds,
                surface_source=demo_ds if use_anchors else None,
                truncation=args.truncation,
                nlev=args.nlev,
                vertical_scheme=args.vertical_scheme,
                hdiff_momentum_mode=args.hdiff_momentum_mode,
                use_surface_anchors=use_anchors,
                vertical_coord=args.vertical_coord,
                output_path=args.output,
            )
            _verify_prepared_reload(args.output)
        else:
            with tempfile.TemporaryDirectory() as tmpdir:
                out_path = Path(tmpdir) / "demo_basic_state.nc"
                _prepare_and_report(
                    source=demo_ds,
                    surface_source=demo_ds if use_anchors else None,
                    truncation=args.truncation,
                    nlev=args.nlev,
                    vertical_scheme=args.vertical_scheme,
                    hdiff_momentum_mode=args.hdiff_momentum_mode,
                    use_surface_anchors=use_anchors,
                    vertical_coord=args.vertical_coord,
                    output_path=out_path,
                )
                _verify_prepared_reload(out_path)
        return 0

    if args.output is None:
        raise ValueError("--output is required unless --demo is specified")

    u_path = args.u_file or args.input
    v_path = args.v_file or args.input
    t_path = args.t_file or args.input
    ps_path = args.ps_file or args.input
    if not all((u_path, v_path, t_path, ps_path)):
        raise ValueError(
            "Provide --input (or explicit --u-file, --v-file, --t-file, and --ps-file) "
            "or run with --demo."
        )

    _prepare_and_report(
        u_source=u_path,
        v_source=v_path,
        t_source=t_path,
        ps_source=ps_path,
        surface_source=args.surface_file,
        truncation=args.truncation,
        nlev=args.nlev,
        vertical_scheme=args.vertical_scheme,
        hdiff_momentum_mode=args.hdiff_momentum_mode,
        use_surface_anchors=args.use_surface_anchors,
        vertical_coord=args.vertical_coord,
        output_path=args.output,
        time_index=args.time_index,
        u_var=args.u_var,
        v_var=args.v_var,
        t_var=args.t_var,
        ps_var=args.ps_var,
        t2m_var=args.t2m_var,
        u10_var=args.u10_var,
        v10_var=args.v10_var,
        ap_var=args.ap_var,
        a_var=args.a_var,
        b_var=args.b_var,
        p0_var=args.p0_var,
        p0=args.p0,
    )

    if args.verify:
        _verify_prepared_reload(args.output)
    return 0


def _run_command(args: argparse.Namespace) -> int:
    if args.cmd == "info":
        if args.file is not None:
            if args.truncation is not None or args.nlev is not None:
                raise ValueError(
                    "Cannot specify -T/--truncation or -L/--nlev when inspecting a file"
                )
            file_info = _inspect_file_metadata(args.file)
            if args.json:
                print(json.dumps(file_info, indent=2))
            else:
                print(_format_file_info(file_info))
            return 0
        from .model import DryLBM

        truncation = 21 if args.truncation is None else args.truncation
        nlev = 20 if args.nlev is None else args.nlev
        with DryLBM(truncation=truncation, nlev=nlev, num_threads=args.threads) as model:
            if args.json:
                print(
                    json.dumps(
                        {
                            "version": model.version,
                            "truncation": model.truncation,
                            "nlev": model.nlev,
                            "nlat": model.nlat,
                            "nlon": model.nlon,
                            "nmodes": model.nmodes,
                            "state_size": model.state_size,
                            "memory_bytes": model.memory_bytes,
                        },
                        indent=2,
                    )
                )
            else:
                print(
                    f"OpenLBM v{model.version} | T{model.truncation}L{model.nlev} "
                    f"({model.nlat}x{model.nlon} Gaussian grid, {model.nmodes} modes, "
                    f"state_size={model.state_size}, mem={model.memory_bytes / (1024**2):.2f} MB)"
                )
        return 0

    if args.cmd == "prepare":
        return _run_prepare_command(args)

    if args.cmd == "convert":
        from .io import is_grib_path

        to_grib = is_grib_path(args.output)
        if to_grib:
            _validate_grib_netcdf_compression_flags(
                zlib=args.zlib,
                complevel=args.complevel,
                shuffle=args.shuffle,
            )
        pre_sliced: dict[str, Any] | None = None
        if is_grib_path(args.input):
            raw_data = _read_any(args.input)
        else:
            raw_data, pre_sliced = _read_netcdf_for_convert(
                args.input,
                to_grib=to_grib,
                time_index=args.time_index,
            )
        data = _prepare_conversion(raw_data, to_grib)
        dropped_attrs = (
            sorted(k for k in (data.get("attrs") or {}) if k not in {"Conventions", "source"})
            if not is_grib_path(args.input) and to_grib
            else None
        )
        warned = _write_any(
            args.output,
            data,
            time_index=args.time_index,
            dropped_attrs=dropped_attrs,
            pre_sliced=pre_sliced,
            zlib=args.zlib,
            complevel=args.complevel,
            shuffle=args.shuffle,
        )
        if not warned and dropped_attrs:
            print(
                f"openlbm: warning: GRIB2 format drops custom global attributes: "
                f"{', '.join(dropped_attrs)}",
                file=sys.stderr,
            )
        print(f"Converted {args.input} -> {args.output}")
        return 0

    if args.cmd in ("solve", "integrate"):
        import numpy as np

        from .io import DEFAULT_MAX_IO_BYTES, is_grib_path
        from .model import _format_sim_time, _supports_transient_only_native

        if args.cmd == "integrate" and args.forcing is None and args.initial_state is None:
            raise ValueError(
                "openlbm integrate requires at least one of --forcing or --initial-state"
            )
        if args.cmd == "integrate" and args.time_origin is not None and is_grib_path(args.output):
            raise ValueError(
                "--time-origin is only supported for NetCDF4 output; "
                "GRIB2 output does not support time_origin"
            )
        if is_grib_path(args.output):
            _validate_grib_netcdf_compression_flags(
                zlib=args.zlib,
                complevel=args.complevel,
                shuffle=args.shuffle,
            )
        with _open_model(
            args.basic_state,
            args.truncation,
            args.nlev,
            args.threads,
            damping_preset=args.damping_preset,
            hdiff_momentum_mode=args.hdiff_momentum_mode,
            vertical_scheme=args.vertical_scheme,
            hdiff_order=args.hdiff_order,
            hdiff_efold_sec=args.hdiff_efold_sec,
            precond_max_bytes=args.precond_max_bytes if args.cmd == "solve" else None,
            pi_damping=args.pi_damping,
            spectral_truncate=args.spectral_truncate,
            transient_only=args.cmd == "integrate" and _supports_transient_only_native(),
            convert_units=args.convert_units,
        ) as model:
            is_tty = _stderr_is_tty()
            show_progress = _resolve_progress_enabled(args, is_tty=is_tty)
            forcing = (
                model.read_forcing(args.forcing, convert_units=args.convert_units)
                if args.forcing is not None
                else {}
            )
            if args.cmd == "solve":
                start_msg = (
                    f"openlbm: solving T{model.truncation}L{model.nlev} "
                    f"({model.nlat}x{model.nlon}, solver={args.solver}, "
                    f"tol={args.tol:.1e}, max_iter={args.max_iter})"
                )
                with _SolveHeartbeat(
                    start_msg,
                    enabled=show_progress,
                    is_tty=is_tty,
                    interval=_HEARTBEAT_INTERVAL_SEC,
                ):
                    res = model.solve_steady(
                        forcing_vor=forcing.get("forcing_vor"),
                        forcing_div=forcing.get("forcing_div"),
                        forcing_T=forcing.get("forcing_T"),
                        forcing_ps=forcing.get("forcing_ps"),
                        tol=args.tol,
                        max_iter=args.max_iter,
                        restart=args.restart,
                        solver=args.solver,
                        residual_norm=args.residual_norm,
                    )
                info = res["info"]
                if show_progress:
                    state_txt = "converged" if info.converged else "not converged"
                    print(
                        f"openlbm: solve {state_txt} in {info.iterations} iters "
                        f"(rel_res={info.rel_residual:.2e}, elapsed={info.elapsed_sec:.2f}s)",
                        file=sys.stderr,
                    )
                summary = (
                    f"Solved T{model.truncation}L{model.nlev} ({args.solver}): "
                    f"vertical_scheme={model.vertical_scheme.name.lower()}, "
                    f"hdiff_momentum_mode={model.hdiff_momentum_mode.name.lower()}, "
                    f"converged={info.converged}, iters={info.iterations}, "
                    f"matvecs={info.matvecs}, rel_res={info.rel_residual:.2e}, "
                    f"elapsed={info.elapsed_sec:.3f}s -> {args.output}"
                )
            else:
                initial_state = (
                    model.read_state(
                        args.initial_state,
                        time_index=args.time_index,
                        convert_units=args.convert_units,
                    )
                    if args.initial_state is not None
                    else None
                )
                max_bytes = DEFAULT_MAX_IO_BYTES if args.max_bytes is None else args.max_bytes
                try:
                    if args.output_interval is None:
                        start_msg = (
                            f"openlbm: integrating ({args.scheme}, dt={args.dt:g}s, "
                            f"nsteps={args.nsteps}, "
                            f"total={_format_sim_time(float(args.nsteps * args.dt))})"
                        )
                        with _SolveHeartbeat(
                            start_msg,
                            enabled=show_progress,
                            is_tty=is_tty,
                            interval=_HEARTBEAT_INTERVAL_SEC,
                        ):
                            res = model.integrate(
                                forcing_vor=forcing.get("forcing_vor"),
                                forcing_div=forcing.get("forcing_div"),
                                forcing_T=forcing.get("forcing_T"),
                                forcing_ps=forcing.get("forcing_ps"),
                                initial_state=initial_state,
                                dt=args.dt,
                                nsteps=args.nsteps,
                                scheme=args.scheme,
                                output_interval=None,
                                include_initial=args.include_initial,
                                progress=False,
                                max_bytes=max_bytes,
                            )
                    else:
                        res = model.integrate(
                            forcing_vor=forcing.get("forcing_vor"),
                            forcing_div=forcing.get("forcing_div"),
                            forcing_T=forcing.get("forcing_T"),
                            forcing_ps=forcing.get("forcing_ps"),
                            initial_state=initial_state,
                            dt=args.dt,
                            nsteps=args.nsteps,
                            scheme=args.scheme,
                            output_interval=args.output_interval,
                            include_initial=args.include_initial,
                            progress=show_progress,
                            max_bytes=max_bytes,
                        )
                except RuntimeError as exc:
                    if "non-finite" in str(exc).lower():
                        print(
                            f"Integration failed ({args.scheme}, dt={args.dt}s, "
                            f"nsteps={args.nsteps}): {exc} Output not written.",
                            file=sys.stderr,
                        )
                        return 2
                    raise
                info = res["info"]
                if not info.converged or any(
                    not np.isfinite(field).all() for name, field in res.items() if name != "info"
                ):
                    print(
                        f"Integration failed ({args.scheme}, dt={args.dt}s, nsteps={args.nsteps}): "
                        "non-finite state or residual. Try a smaller time step. Output not written.",  # noqa: E501
                        file=sys.stderr,
                    )
                    return 2
                if show_progress and args.output_interval is None:
                    print(
                        f"openlbm: integrated {info.iterations}/{args.nsteps} steps "
                        f"(t={_format_sim_time(float(info.iterations * args.dt))}, "
                        f"elapsed={info.elapsed_sec:.2f}s)",
                        file=sys.stderr,
                    )
                summary = (
                    f"Integrated T{model.truncation}L{model.nlev} ({args.scheme}, "
                    f"dt={args.dt}s, nsteps={args.nsteps}): "
                    f"vertical_scheme={model.vertical_scheme.name.lower()}, "
                    f"hdiff_momentum_mode={model.hdiff_momentum_mode.name.lower()}, "
                    f"elapsed={info.elapsed_sec:.3f}s -> {args.output}"
                )
            _write_model_output(
                model,
                args.output,
                res,
                time_origin=args.time_origin if args.cmd == "integrate" else None,
                zlib=args.zlib,
                complevel=args.complevel,
                shuffle=args.shuffle,
            )
            print(summary)
            if args.cmd == "solve" and not info.converged:
                extra = (
                    f", pinned_rel_res={info.pinned_rel_residual:.2e} "
                    f"(gauge-pinned system converged; forcing may be physically incompatible)"
                    if info.pinned_converged and info.pinned_rel_residual is not None
                    else ""
                )
                print(
                    f"openlbm: warning: {args.solver} did not converge after {info.iterations} "
                    f"iterations (rel_res={info.rel_residual:.2e}{extra}).",
                    file=sys.stderr,
                )
                if not args.allow_nonconverged:
                    return 2
        return 0

    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="openlbm",
        description="OpenLBM Dry Linear Baroclinic Model CLI",
    )
    parser.add_argument("-V", "--version", action="version", version=f"openlbm {__version__}")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print full Python traceback on error",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser(
        "info", help="Display model configuration/memory footprint or inspect a NetCDF4/GRIB2 file"
    )
    p_info.add_argument(
        "file",
        nargs="?",
        type=Path,
        default=None,
        help="Optional NetCDF4 or GRIB2 file to inspect",
    )
    p_info.add_argument(
        "-T", "--truncation", type=int, default=None, help="Spectral truncation (default: 21)"
    )
    p_info.add_argument(
        "-L", "--nlev", type=int, default=None, help="Number of sigma levels (default: 20)"
    )
    p_info.add_argument("-j", "--threads", type=int, default=0, help="OpenMP threads (0=auto)")
    p_info.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit machine-readable JSON output",
    )

    p_prep = sub.add_parser(
        "prepare",
        help="Prepare a native-sigma OpenLBM basic state from pressure/hybrid NetCDF reanalysis",
    )
    _add_prepare_args(p_prep)

    p_solve = sub.add_parser("solve", help="Solve steady linear response L(x) + f = 0")
    _add_model_run_args(p_solve)
    p_solve.add_argument(
        "--solver", choices=["gmres", "bicgstab", "gmres_lowmem", "gcrodr"], default="gmres"
    )
    p_solve.add_argument(
        "--residual-norm",
        choices=["energy_scaled", "unscaled"],
        default="energy_scaled",
        help="Convergence residual norm for --tol (default: energy_scaled; use unscaled for legacy Euclidean 2-norm)",  # noqa: E501
    )
    p_solve.add_argument("--tol", type=_positive_finite_float, default=1e-8)
    p_solve.add_argument("--max-iter", type=_c_int_range(1), default=200)
    p_solve.add_argument(
        "--restart", type=_c_int_range(1), default=30, help="GMRES Krylov restart size"
    )
    p_solve.add_argument(
        "--precond-max-bytes",
        type=int,
        default=None,
        help="Maximum byte budget for steady-state preconditioner tables (default: 1 GiB)",
    )
    p_solve.add_argument(
        "--allow-nonconverged",
        action="store_true",
        default=False,
        help="Keep exit code 0 when the solver does not converge",
    )

    p_int = sub.add_parser("integrate", help="Integrate dx/dt = L(x) + f in time")
    _add_model_run_args(p_int, forcing_required=False)
    p_int.add_argument(
        "--initial-state",
        type=Path,
        default=None,
        help="NetCDF or GRIB2 initial perturbation state",
    )
    p_int.add_argument(
        "--time-index",
        type=int,
        default=-1,
        help="Time index to extract from multi-step --initial-state (default: -1)",
    )
    p_int.add_argument(
        "--output-interval",
        type=_c_int_range(1),
        default=None,
        help="Save trajectory every N steps (default: final snapshot only)",
    )
    p_int.add_argument(
        "--include-initial",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include t=0 initial snapshot in multi-step trajectory output (default: True)",
    )
    p_int.add_argument(
        "--time-origin",
        type=str,
        default=None,
        help=(
            "CF-1.8 reference time origin for NetCDF4 trajectory output "
            "(e.g. '2000-01-01 00:00:00')"
        ),
    )
    p_int.add_argument("--dt", type=_positive_finite_float, default=1800.0, help="Time step [s]")
    p_int.add_argument("--nsteps", type=_c_int_range(0), default=48, help="Number of time steps")
    p_int.add_argument("--scheme", choices=["semi_implicit", "rk4"], default="semi_implicit")
    p_int.add_argument(
        "--max-bytes",
        type=int,
        default=None,
        help="Maximum byte budget for multi-step trajectory arrays (default: 512 MiB)",
    )

    p_conv = sub.add_parser("convert", help="Convert between NetCDF4 and GRIB2")
    p_conv.add_argument("input", type=Path)
    p_conv.add_argument("output", type=Path)
    p_conv.add_argument(
        "--time-index",
        type=int,
        default=None,
        help=(
            "Time index to extract from a multi-step trajectory "
            "(default: preserve all steps for NetCDF4, final snapshot for GRIB2)"
        ),
    )
    _add_netcdf_compression_args(p_conv)

    args = parser.parse_args(argv)

    prev_formatwarning = warnings.formatwarning
    if not args.debug:
        warnings.formatwarning = _cli_formatwarning
    try:
        return _run_command(args)
    except KeyboardInterrupt:
        if args.debug:
            raise
        print("openlbm: interrupted", file=sys.stderr)
        return 130
    except (ValueError, OSError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        if args.debug:
            raise
        print(f"openlbm: error: {exc}", file=sys.stderr)
        return 1
    finally:
        warnings.formatwarning = prev_formatwarning


if __name__ == "__main__":
    sys.exit(main())
