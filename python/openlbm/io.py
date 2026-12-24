"""NetCDF4 and GRIB2 I/O for OpenLBM basic states, forcings, and dry-LBM outputs.

Supports:
- NetCDF4 (``.nc``) via ``netCDF4`` (and optional ``xarray`` conversion helpers).
- GRIB2 (``.grib``, ``.grb``, ``.grib2``) via the official ``eccodes`` Python package.
"""

from __future__ import annotations

import importlib
import operator
import os
import secrets
import stat
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

try:
    import netCDF4
except ImportError:  # pragma: no cover
    netCDF4 = None  # type: ignore[assignment]

try:
    import xarray as xr
except ImportError:  # pragma: no cover
    xr = None  # type: ignore[assignment]


# Default resource limits to prevent OOM DoS from untrusted NetCDF4/GRIB2 files
DEFAULT_MAX_IO_BYTES: int = 512 * 1024 * 1024  # 512 MiB
DEFAULT_MAX_GRIB_MESSAGES: int = 100_000


def _validate_positive_int_limit(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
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


def _checked_float64_bytes(
    shape: tuple[int, ...],
    *,
    name: str,
    max_bytes: int | None,
) -> int:
    """Compute float64 byte size of ``shape`` using overflow-safe Python int arithmetic."""
    nelem = 1
    for dim in shape:
        d = int(dim)
        if d < 0:
            raise ValueError(
                f"Variable '{name}' has negative dimension {d} in shape {shape}"
            )
        nelem *= d
    nbytes = nelem * 8
    if max_bytes is not None and nbytes > max_bytes:
        raise ValueError(
            f"Variable '{name}' with shape {shape} requires {nbytes} bytes "
            f"({nbytes / (1024 ** 2):.2f} MiB) as float64, exceeding max_bytes={max_bytes} "
            f"({max_bytes / (1024 ** 2):.2f} MiB)"
        )
    return nbytes


# Standard dry-LBM variable metadata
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

_GRIB_SHORTNAME_TO_NAME: dict[str, str] = {
    "u": "u",
    "v": "v",
    "t": "T",
    "vo": "vor",
    "d": "div",
    "sp": "ps",
    "pres": "ps",
}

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
}

_CF_FIELD_ATTR_KEYS: tuple[str, ...] = ("long_name", "standard_name", "units")

_COORD_ALIASES: dict[str, tuple[str, ...]] = {
    "sigma": ("sigma", "lev", "level"),
    "lat": ("lat", "latitude"),
    "lon": ("lon", "longitude"),
}

_ALL_COORD_NAMES = {
    alias for aliases in _COORD_ALIASES.values() for alias in aliases
} | {"time"}


def is_grib_path(path: str | Path) -> bool:
    """Return True if ``path`` has a recognized GRIB file extension."""
    return Path(path).suffix.lower() in GRIB_SUFFIXES


def _is_gaussian_latitudes(lat_arr: np.ndarray, tol_deg: float = 1e-3) -> bool:
    """Return True if ``lat_arr`` matches even-N Gauss-Legendre latitudes."""
    nlat = len(lat_arr)
    if nlat < 4 or (nlat % 2) != 0:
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


def _validate_1d_coord(arr: Any, name: str) -> np.ndarray:
    """Validate that a coordinate array is 1D and return it as float64."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"Coordinate '{name}' must be 1D, got shape {a.shape}")
    return a


def _validate_and_infer_dims(
    fields: Mapping[str, np.ndarray],
    sigma: np.ndarray | None,
    lat: np.ndarray | None,
    lon: np.ndarray | None,
) -> tuple[int | None, int, int]:
    """Infer and cross-check (nlev, nlat, nlon) across coords and field arrays."""
    nlev: int | None = None
    if sigma is not None:
        sigma_arr = _validate_1d_coord(sigma, "sigma")
        nlev = int(sigma_arr.shape[0])

    nlat: int | None = None
    if lat is not None:
        lat_arr = _validate_1d_coord(lat, "lat")
        nlat = int(lat_arr.shape[0])

    nlon: int | None = None
    if lon is not None:
        lon_arr = _validate_1d_coord(lon, "lon")
        nlon = int(lon_arr.shape[0])

    for name, arr in fields.items():
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 3:
            k, j, i = a.shape
            if nlev is None:
                nlev = k
            elif k != nlev:
                raise ValueError(f"Field '{name}' has nlev={k}, expected {nlev}")
        elif a.ndim == 2:
            j, i = a.shape
        else:
            raise ValueError(f"Field '{name}' must be 2D or 3D, got shape {a.shape}")

        if nlat is None:
            nlat = j
        elif j != nlat:
            raise ValueError(f"Field '{name}' has nlat={j}, expected {nlat}")
        if nlon is None:
            nlon = i
        elif i != nlon:
            raise ValueError(f"Field '{name}' has nlon={i}, expected {nlon}")

    if nlat is None or nlon is None:
        raise ValueError("Cannot infer horizontal grid dimensions (lat, lon)")
    if nlat <= 0 or nlon <= 0:
        raise ValueError(
            f"Horizontal grid dimensions must be positive, got nlat={nlat}, nlon={nlon}"
        )
    if nlev is not None and nlev <= 0:
        raise ValueError(f"Vertical grid dimension must be positive, got nlev={nlev}")
    return nlev, nlat, nlon


def _resolve_coords(
    nlev: int | None,
    nlat: int,
    nlon: int,
    sigma: np.ndarray | None,
    lat: np.ndarray | None,
    lon: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """Return float64 ``(sigma, lat, lon)`` arrays, filling missing coords with defaults."""
    sig_arr = (
        np.asarray(sigma, dtype=np.float64)
        if sigma is not None
        else (np.linspace(0.05, 0.95, nlev) if nlev is not None else None)
    )
    lat_arr = (
        np.asarray(lat, dtype=np.float64)
        if lat is not None
        else np.linspace(90.0 - 90.0 / nlat, -90.0 + 90.0 / nlat, nlat)
    )
    lon_arr = (
        np.asarray(lon, dtype=np.float64)
        if lon is not None
        else np.linspace(0.0, 360.0 * (1.0 - 1.0 / nlon), nlon)
    )
    return sig_arr, lat_arr, lon_arr


def _field_dims_and_attrs(name: str, ndim: int) -> tuple[tuple[str, ...], dict[str, Any]]:
    """Return CF-1.8 dimension tuple and variable attributes for a 2D/3D field."""
    dims = ("sigma", "lat", "lon") if ndim == 3 else ("lat", "lon")
    meta = FIELD_META.get(name, {})
    vattrs = {k: meta[k] for k in _CF_FIELD_ATTR_KEYS if k in meta}
    return dims, vattrs


def _unmask_float64(raw: Any) -> np.ndarray:
    """Convert an array or masked array to float64, filling masked values with NaN."""
    data = np.ma.filled(raw, np.nan) if np.ma.isMaskedArray(raw) else raw
    return np.asarray(data, dtype=np.float64)


def _extract_coord_aliases(
    container: Mapping[str, Any],
    extractor: Callable[[Any], Any],
    *,
    before_extract: Callable[[str, Any], None] | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Extract ``(sigma, lat, lon)`` from a container using standard coordinate aliases."""
    found: dict[str, np.ndarray | None] = {}
    for key, aliases in _COORD_ALIASES.items():
        found[key] = None
        for cname in aliases:
            if cname in container:
                item = container[cname]
                if before_extract is not None:
                    before_extract(cname, item)
                found[key] = _validate_1d_coord(
                    _unmask_float64(extractor(item)), cname
                )
                break
    return found["sigma"], found["lat"], found["lon"]


def _squeeze_singleton_time(arr: np.ndarray, dims: Sequence[str]) -> np.ndarray:
    """Squeeze a leading singleton ``time`` dimension from 3D/4D arrays."""
    if arr.ndim in (3, 4) and dims and dims[0] == "time" and arr.shape[0] == 1:
        arr = arr[0]
    return np.ascontiguousarray(arr)


# ---------------------------------------------------------------------------
# NetCDF4 I/O
# ---------------------------------------------------------------------------

def write_netcdf(
    path: str | Path,
    fields: Mapping[str, np.ndarray],
    *,
    sigma: np.ndarray | None = None,
    lat: np.ndarray | None = None,
    lon: np.ndarray | None = None,
    attrs: Mapping[str, Any] | None = None,
) -> Path:
    """Write dry-LBM fields and coordinates to a NetCDF4 file.

    Parameters
    ----------
    path : str or Path
        Output ``.nc`` file path.
    fields : Mapping[str, np.ndarray]
        Dictionary of 2D ``(nlat, nlon)`` or 3D ``(nlev, nlat, nlon)`` arrays.
    sigma : np.ndarray, optional
        1D vertical sigma coordinates of shape ``(nlev,)``.
    lat : np.ndarray, optional
        1D latitude coordinates in degrees of shape ``(nlat,)``.
    lon : np.ndarray, optional
        1D longitude coordinates in degrees of shape ``(nlon,)``.
    attrs : Mapping[str, Any], optional
        Global attributes to attach to the NetCDF dataset.
    """
    if netCDF4 is None:
        raise ImportError("netCDF4 is required for NetCDF I/O")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    nlev, nlat, nlon = _validate_and_infer_dims(fields, sigma, lat, lon)
    sig_arr, lat_arr, lon_arr = _resolve_coords(nlev, nlat, nlon, sigma, lat, lon)

    with _atomic_temp_file_in_private_dir(out_path) as tmp_nc_path:
        with netCDF4.Dataset(str(tmp_nc_path), "w", format="NETCDF4") as ds:
            ds.setncattr("Conventions", "CF-1.8")
            ds.setncattr("source", "OpenLBM")
            if attrs:
                for k, v in attrs.items():
                    if v is not None:
                        ds.setncattr(k, _sanitize_nc_attr(v))

            for cname, cvals in (("sigma", sig_arr), ("lat", lat_arr), ("lon", lon_arr)):
                if cvals is None:
                    continue
                ds.createDimension(cname, len(cvals))
                cvar = ds.createVariable(cname, "f8", (cname,))
                for attr_k, attr_v in _COORD_META[cname].items():
                    setattr(cvar, attr_k, attr_v)
                cvar[:] = cvals

            for name, arr in fields.items():
                a = np.asarray(arr, dtype=np.float64)
                dims, vattrs = _field_dims_and_attrs(name, a.ndim)
                var = ds.createVariable(name, "f8", dims, zlib=True, complevel=4)
                for attr_k, attr_v in vattrs.items():
                    setattr(var, attr_k, attr_v)
                var[:] = a

    return out_path


def read_netcdf(
    path: str | Path,
    *,
    max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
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
        all coordinate and field variables loaded from the file. Set to
        ``None`` to disable the cap.
    """
    if netCDF4 is None:
        raise ImportError("netCDF4 is required for NetCDF I/O")

    limit_bytes = _validate_max_bytes(max_bytes)
    in_path = Path(path)
    fields: dict[str, np.ndarray] = {}
    sigma: np.ndarray | None = None
    lat: np.ndarray | None = None
    lon: np.ndarray | None = None
    attrs: dict[str, Any] = {}
    total_bytes = 0

    def _check_var_budget(name: str, var: Any) -> None:
        nonlocal total_bytes
        shape = tuple(int(d) for d in getattr(var, "shape", ()))
        nbytes = _checked_float64_bytes(shape, name=name, max_bytes=limit_bytes)
        if limit_bytes is not None and total_bytes + nbytes > limit_bytes:
            raise ValueError(
                f"Cumulative NetCDF dataset size ({total_bytes + nbytes} bytes, "
                f"{(total_bytes + nbytes) / (1024 ** 2):.2f} MiB) including variable "
                f"'{name}' with shape {shape} exceeds max_bytes={limit_bytes} "
                f"({limit_bytes / (1024 ** 2):.2f} MiB)"
            )
        total_bytes += nbytes

    with netCDF4.Dataset(str(in_path), "r") as ds:
        for k in ds.ncattrs():
            attrs[k] = ds.getncattr(k)

        sigma, lat, lon = _extract_coord_aliases(
            ds.variables, lambda v: v[:], before_extract=_check_var_budget
        )

        for name, var in ds.variables.items():
            if name in _ALL_COORD_NAMES:
                continue
            _check_var_budget(name, var)
            arr = _unmask_float64(var[:])
            fields[name] = _squeeze_singleton_time(arr, var.dimensions)

    return {
        "fields": fields,
        "sigma": sigma,
        "lat": lat,
        "lon": lon,
        "attrs": attrs,
    }


def to_xarray(
    fields: Mapping[str, np.ndarray],
    *,
    sigma: np.ndarray | None = None,
    lat: np.ndarray | None = None,
    lon: np.ndarray | None = None,
    attrs: Mapping[str, Any] | None = None,
):
    """Convert dry-LBM fields into a CF-1.8 ``xarray.Dataset``."""
    if xr is None:
        raise ImportError("xarray is required for to_xarray()")

    _validate_and_infer_dims(fields, sigma, lat, lon)

    coords: dict[str, Any] = {}
    for cname, cvals in (("sigma", sigma), ("lat", lat), ("lon", lon)):
        if cvals is not None:
            coords[cname] = (
                cname,
                np.asarray(cvals, dtype=np.float64),
                dict(_COORD_META[cname]),
            )

    data_vars: dict[str, Any] = {}
    for name, arr in fields.items():
        a = np.asarray(arr, dtype=np.float64)
        dims, vattrs = _field_dims_and_attrs(name, a.ndim)
        data_vars[name] = (dims, a, vattrs)

    ds_attrs = {"Conventions": "CF-1.8", "source": "OpenLBM"}
    if attrs:
        ds_attrs.update(attrs)
    return xr.Dataset(data_vars=data_vars, coords=coords, attrs=ds_attrs)


def from_xarray(
    ds: Any,
    *,
    max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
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
    """
    limit_bytes = _validate_max_bytes(max_bytes)

    coord_specs: dict[str, tuple[str, Any]] = {}
    for key, aliases in _COORD_ALIASES.items():
        for cname in aliases:
            if cname in ds.coords:
                coord_specs[key] = (cname, ds.coords[cname])
                break

    data_var_items = [(str(name), da) for name, da in ds.data_vars.items()]

    # Validate individual and cumulative uncompressed float64 byte sizes from
    # shape metadata BEFORE materializing any lazy DataArray.values.
    total_bytes = 0

    def _check_da_budget(name: str, da: Any) -> None:
        nonlocal total_bytes
        shape = tuple(int(d) for d in getattr(da, "shape", ()))
        nbytes = _checked_float64_bytes(shape, name=name, max_bytes=limit_bytes)
        if limit_bytes is not None and total_bytes + nbytes > limit_bytes:
            raise ValueError(
                f"Cumulative xarray dataset size ({total_bytes + nbytes} bytes, "
                f"{(total_bytes + nbytes) / (1024 ** 2):.2f} MiB) including variable "
                f"'{name}' with shape {shape} exceeds max_bytes={limit_bytes} "
                f"({limit_bytes / (1024 ** 2):.2f} MiB)"
            )
        total_bytes += nbytes

    for key in _COORD_ALIASES:
        if key in coord_specs:
            cname, cda = coord_specs[key]
            cshape = tuple(int(d) for d in getattr(cda, "shape", ()))
            if len(cshape) != 1:
                raise ValueError(f"Coordinate '{cname}' must be 1D, got shape {cshape}")
            _check_da_budget(cname, cda)
    for name, da in data_var_items:
        _check_da_budget(name, da)

    sigma = (
        _validate_1d_coord(_unmask_float64(coord_specs["sigma"][1].values), coord_specs["sigma"][0])
        if "sigma" in coord_specs
        else None
    )
    lat = (
        _validate_1d_coord(_unmask_float64(coord_specs["lat"][1].values), coord_specs["lat"][0])
        if "lat" in coord_specs
        else None
    )
    lon = (
        _validate_1d_coord(_unmask_float64(coord_specs["lon"][1].values), coord_specs["lon"][0])
        if "lon" in coord_specs
        else None
    )

    fields: dict[str, np.ndarray] = {}
    for name, da in data_var_items:
        arr = _unmask_float64(da.values)
        fields[name] = _squeeze_singleton_time(arr, getattr(da, "dims", ()))

    return {
        "fields": fields,
        "sigma": sigma,
        "lat": lat,
        "lon": lon,
        "attrs": dict(ds.attrs),
    }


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
            "library. From the OpenLBM source checkout, run `python -m pip install -e '.[grib]'` "
            "or install ecCodes separately with `python -m pip install eccodes`."
        ) from exc


_MAX_TEMP_ATTEMPTS = 1000
_TEMP_PREFIX = ".openlbm-grib-"
_TEMP_SUFFIX = ".tmp"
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
    return (
        _supports_dir_fd()
        and os.mkdir in os.supports_dir_fd
        and os.rmdir in os.supports_dir_fd
    )


def _preserve_existing_regular_file_mode(
    out_path: Path,
    tmp_file_path: Path,
    *,
    dir_fd: int | None,
    rel_file: str | None,
) -> None:
    """Conservatively preserve an existing regular destination's POSIX permissions.

    Inspects ``out_path`` without following symlinks. If ``out_path`` is an
    existing regular file, restricts the staged temporary file's mode to the
    intersection of the existing file's mode and the staged file's mode
    (masked to ``0o666`` so special/execute bits are never introduced). This
    prevents atomic replacement from widening permissions on private files
    while honoring stricter process umasks and never following destination
    symlinks.
    """
    if os.name == "nt":
        return

    try:
        if dir_fd is not None and os.stat in os.supports_dir_fd:
            existing_st = os.stat(out_path.name, dir_fd=dir_fd, follow_symlinks=False)
        else:
            existing_st = os.lstat(out_path)
    except OSError:
        return

    if not stat.S_ISREG(existing_st.st_mode):
        return

    try:
        if dir_fd is not None and rel_file is not None and os.stat in os.supports_dir_fd:
            tmp_st = os.stat(rel_file, dir_fd=dir_fd, follow_symlinks=False)
        else:
            tmp_st = os.lstat(tmp_file_path)
    except OSError:
        return

    tmp_mode = stat.S_IMODE(tmp_st.st_mode)
    target_mode = stat.S_IMODE(existing_st.st_mode) & tmp_mode & 0o666
    if target_mode == tmp_mode:
        return

    if dir_fd is not None and rel_file is not None and os.chmod in os.supports_dir_fd:
        try:
            os.chmod(rel_file, target_mode, dir_fd=dir_fd)
            return
        except NotImplementedError:
            pass
    os.chmod(tmp_file_path, target_mode)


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
                candidate_name = f"{dir_prefix}{secrets.token_hex(8)}"
                try:
                    os.mkdir(candidate_name, 0o700, dir_fd=dir_fd)
                except FileExistsError:
                    continue
                tmp_dir_name = candidate_name
                rel_file = f"{candidate_name}/{filename}"
                tmp_file_path = out_path.parent / candidate_name / filename
                break
            if tmp_dir_name is None or tmp_file_path is None:
                raise FileExistsError(
                    f"Could not create an exclusive temporary directory in {out_path.parent}"
                )
        else:
            for _ in range(_MAX_TEMP_ATTEMPTS):
                candidate_dir = out_path.parent / f"{dir_prefix}{secrets.token_hex(8)}"
                try:
                    os.mkdir(candidate_dir, 0o700)
                except FileExistsError:
                    continue
                tmp_dir_path = candidate_dir
                tmp_file_path = candidate_dir / filename
                break
            if tmp_dir_path is None or tmp_file_path is None:
                raise FileExistsError(
                    f"Could not create an exclusive temporary directory in {out_path.parent}"
                )

        yield tmp_file_path

        _preserve_existing_regular_file_mode(
            out_path,
            tmp_file_path,
            dir_fd=dir_fd,
            rel_file=rel_file,
        )

        if dir_fd is not None:
            assert rel_file is not None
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
def _open_exclusive_temp_file(out_path: Path) -> Iterator[BinaryIO]:
    """Yield an exclusively created sibling temp file and atomically replace ``out_path``.

    Uses an opened parent directory descriptor (``dir_fd``) when supported so
    relative creation, atomic replace, and error cleanup avoid ``PATH_MAX``
    failures on deep valid parent paths, with a portable path-based fallback
    on platforms without ``dir_fd`` support.
    """
    dir_fd: int | None = None
    if _supports_dir_fd() and out_path.name:
        dir_open_flags = (
            getattr(os, "O_PATH", getattr(os, "O_SEARCH", os.O_RDONLY))
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        try:
            dir_fd = os.open(out_path.parent, dir_open_flags)
        except (NotImplementedError, OSError):
            dir_fd = None

    tmp_name: str | None = None
    tmp_path: Path | None = None
    try:
        try:
            if dir_fd is not None:
                open_flags = (
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_BINARY", 0)
                    | getattr(os, "O_CLOEXEC", 0)
                )
                fout: BinaryIO | None = None
                for _ in range(_MAX_TEMP_ATTEMPTS):
                    candidate_name = (
                        f"{_TEMP_PREFIX}{secrets.token_hex(8)}{_TEMP_SUFFIX}"
                    )
                    try:
                        fd = os.open(candidate_name, open_flags, 0o666, dir_fd=dir_fd)
                    except FileExistsError:
                        continue
                    tmp_name = candidate_name
                    try:
                        fout = os.fdopen(fd, "wb")
                    except BaseException:
                        os.close(fd)
                        raise
                    break
                if fout is None:
                    raise FileExistsError(
                        f"Could not create an exclusive temporary file in {out_path.parent}"
                    )
            else:
                fout = None
                for _ in range(_MAX_TEMP_ATTEMPTS):
                    candidate_path = out_path.with_name(
                        f"{_TEMP_PREFIX}{secrets.token_hex(8)}{_TEMP_SUFFIX}"
                    )
                    try:
                        fout = open(candidate_path, "xb")
                    except FileExistsError:
                        continue
                    tmp_path = candidate_path
                    break
                if fout is None:
                    raise FileExistsError(
                        f"Could not create an exclusive temporary file in {out_path.parent}"
                    )

            with fout:
                yield fout

            if dir_fd is not None:
                assert tmp_name is not None
                os.replace(
                    tmp_name,
                    out_path.name,
                    src_dir_fd=dir_fd,
                    dst_dir_fd=dir_fd,
                )
                tmp_name = None
            else:
                assert tmp_path is not None
                os.replace(tmp_path, out_path)
                tmp_path = None
        except BaseException:
            if dir_fd is not None and tmp_name is not None:
                try:
                    os.unlink(tmp_name, dir_fd=dir_fd)
                except FileNotFoundError:
                    pass
            elif tmp_path is not None:
                try:
                    tmp_path.unlink()
                except FileNotFoundError:
                    pass
            raise
    finally:
        if dir_fd is not None:
            os.close(dir_fd)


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

    Parameters
    ----------
    path : str or Path
        Output ``.grib`` / ``.grib2`` / ``.grb`` file path.
    fields : Mapping[str, np.ndarray]
        Mapping of field names (e.g. ``u``, ``v``, ``T``, ``vor``, ``div``, ``ps``)
        to 2D ``(nlat, nlon)`` or 3D ``(nlev, nlat, nlon)`` arrays.
    sigma : np.ndarray, optional
        1D sigma levels of shape ``(nlev,)``.
    lat : np.ndarray, optional
        1D latitudes in degrees of shape ``(nlat,)``.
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
            raise ValueError(
                f"Unknown GRIB2 field '{name}'. Supported: {sorted(FIELD_META)}"
            )
        a = np.ascontiguousarray(arr, dtype=np.float64)
        if not np.all(np.isfinite(a)):
            raise ValueError(f"GRIB2 field '{name}' contains NaN or Inf values")
        validated.append((name, a))

    sig_arr, lat_arr, lon_arr = _resolve_coords(nlev, nlat, nlon, sigma, lat, lon)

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
                eccodes.codes_set_long(h, "discipline", int(discipline))
                eccodes.codes_set_long(h, "parameterCategory", int(category))
                eccodes.codes_set_long(h, "parameterNumber", int(number))

                if a.ndim == 3:
                    if sig_arr is None or len(sig_arr) != a.shape[0]:
                        raise ValueError(
                            f"sigma length must match 3D field '{name}' first axis"
                        )
                    eccodes.codes_set_long(h, "typeOfFirstFixedSurface", 104)  # Sigma level
                    eccodes.codes_set_long(h, "scaleFactorOfFirstFixedSurface", 8)
                    for k in range(a.shape[0]):
                        eccodes.codes_set_long(
                            h,
                            "scaledValueOfFirstFixedSurface",
                            int(round(float(sig_arr[k]) * 100_000_000)),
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
                f"{nbytes / (1024 ** 2):.2f} MiB), exceeding max_bytes={limit_bytes} "
                f"({limit_bytes / (1024 ** 2):.2f} MiB)"
            )
    if key == "values":
        return np.asarray(eccodes.codes_get_values(h), dtype=np.float64)
    return np.asarray(eccodes.codes_get_double_array(h, key), dtype=np.float64)


def read_grib(
    path: str | Path,
    *,
    max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
    max_messages: int | None = DEFAULT_MAX_GRIB_MESSAGES,
) -> dict[str, Any]:
    """Read dry-LBM fields and coordinates from a GRIB2 file using ecCodes.

    Returns a dictionary with ``fields``, ``sigma``, ``lat``, ``lon``, and ``attrs``.

    Parameters
    ----------
    path : str or Path
        Input GRIB2 file path.
    max_bytes : int or None, default 512 MiB
        Maximum cumulative uncompressed ``float64`` byte size allowed across
        all GRIB message values and coordinate arrays (``lat``, ``lon``, and
        ``sigma`` when present) loaded from the file. Set to ``None`` to
        disable the cap.
    max_messages : int or None, default 100000
        Maximum number of GRIB messages allowed in the file.
    """
    limit_bytes = _validate_max_bytes(max_bytes)
    limit_messages = _validate_max_messages(max_messages)

    eccodes = _import_eccodes()
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"GRIB file not found: {in_path}")

    raw_3d: dict[str, dict[float, np.ndarray]] = {}
    raw_2d: dict[str, np.ndarray] = {}
    lat_out: np.ndarray | None = None
    lon_out: np.ndarray | None = None
    first_j_scans_pos: int | None = None
    total_bytes = 0
    message_count = 0

    with open(in_path, "rb") as fin:
        while True:
            h = eccodes.codes_grib_new_from_file(fin)
            if h is None:
                break
            try:
                message_count += 1
                if limit_messages is not None and message_count > limit_messages:
                    raise ValueError(
                        f"GRIB file exceeds max_messages={limit_messages}"
                    )

                edition = int(eccodes.codes_get_long(h, "edition"))
                if edition == 2:
                    discipline = int(eccodes.codes_get_long(h, "discipline"))
                    category = int(eccodes.codes_get_long(h, "parameterCategory"))
                    number = int(eccodes.codes_get_long(h, "parameterNumber"))
                    name = _GRIB2_TRIPLET_TO_NAME.get((discipline, category, number))
                    if name is None:
                        try:
                            sname = str(eccodes.codes_get_string(h, "shortName")).strip().lower()
                            name = _GRIB_SHORTNAME_TO_NAME.get(
                                sname, f"var_{discipline}_{category}_{number}"
                            )
                        except (eccodes.CodesInternalError, RuntimeError):
                            name = f"var_{discipline}_{category}_{number}"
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
                        f"({msg_bytes / (1024 ** 2):.2f} MiB), exceeding max_bytes={limit_bytes} "
                        f"({limit_bytes / (1024 ** 2):.2f} MiB)"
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
                        f"{(total_bytes + needed_bytes) / (1024 ** 2):.2f} MiB) including message "
                        f"'{name}' ({nj}, {ni}){coord_note} exceeds max_bytes={limit_bytes} "
                        f"({limit_bytes / (1024 ** 2):.2f} MiB)"
                    )
                remaining_bytes = (
                    limit_bytes - total_bytes if limit_bytes is not None else None
                )
                raw_vals = _eccodes_checked_array(
                    eccodes, h, "values", max_bytes=remaining_bytes
                )
                if raw_vals.size != grid_elems:
                    raise ValueError(
                        f"GRIB message '{name}' has {raw_vals.size} values, "
                        f"expected Ni*Nj={grid_elems} ({nj}x{ni})"
                    )
                vals = raw_vals.reshape((nj, ni))
                total_bytes += msg_bytes

                try:
                    j_scans_pos = int(eccodes.codes_get_long(h, "jScansPositively"))
                except (eccodes.CodesInternalError, RuntimeError):
                    j_scans_pos = 0

                if need_coords:
                    first_j_scans_pos = j_scans_pos
                    try:
                        lat_limit = (
                            limit_bytes - total_bytes
                            if limit_bytes is not None
                            else None
                        )
                        dlat = _eccodes_checked_array(
                            eccodes, h, "distinctLatitudes", max_bytes=lat_limit
                        )
                        if len(dlat) == nj:
                            lon_limit = (
                                limit_bytes - total_bytes - len(dlat) * 8
                                if limit_bytes is not None
                                else None
                            )
                            dlon = _eccodes_checked_array(
                                eccodes, h, "distinctLongitudes", max_bytes=lon_limit
                            )
                            if len(dlon) == ni:
                                lat_out = dlat
                                lon_out = dlon
                    except (eccodes.CodesInternalError, RuntimeError):
                        pass
                    if lat_out is None or lon_out is None:
                        lat0 = float(eccodes.codes_get_double(h, "latitudeOfFirstGridPointInDegrees"))
                        lat1 = float(eccodes.codes_get_double(h, "latitudeOfLastGridPointInDegrees"))
                        lon0 = float(eccodes.codes_get_double(h, "longitudeOfFirstGridPointInDegrees"))
                        lon1 = float(eccodes.codes_get_double(h, "longitudeOfLastGridPointInDegrees"))
                        lat_out = np.linspace(lat0, lat1, nj, dtype=np.float64)
                        lon_out = np.linspace(lon0, lon1, ni, dtype=np.float64)
                    total_bytes += coord_bytes
                else:
                    if vals.shape != (len(lat_out), len(lon_out)):
                        raise ValueError(
                            f"GRIB message '{name}' grid shape {vals.shape} does not match "
                            f"file grid shape {(len(lat_out), len(lon_out))}"
                        )
                    if first_j_scans_pos is not None and j_scans_pos != first_j_scans_pos:
                        vals = np.ascontiguousarray(vals[::-1, :])

                if edition == 2:
                    surf_type = int(eccodes.codes_get_long(h, "typeOfFirstFixedSurface"))
                    if surf_type == 104:  # sigma level
                        if (
                            eccodes.codes_is_missing(h, "scaleFactorOfFirstFixedSurface")
                            or eccodes.codes_is_missing(h, "scaledValueOfFirstFixedSurface")
                        ):
                            raise ValueError(
                                f"GRIB2 message '{name}' has missing sigma level metadata "
                                f"(scaleFactorOfFirstFixedSurface or scaledValueOfFirstFixedSurface)"
                            )
                        sf = int(eccodes.codes_get_long(h, "scaleFactorOfFirstFixedSurface"))
                        sv = int(eccodes.codes_get_long(h, "scaledValueOfFirstFixedSurface"))
                        if not (_GRIB2_MIN_SCALE_FACTOR <= sf <= _GRIB2_MAX_SCALE_FACTOR):
                            raise ValueError(
                                f"GRIB2 message '{name}' has out-of-range "
                                f"scaleFactorOfFirstFixedSurface={sf} "
                                f"(expected [{_GRIB2_MIN_SCALE_FACTOR}, {_GRIB2_MAX_SCALE_FACTOR}])"
                            )
                        sig_val = float(sv) / (10.0 ** sf)
                        if not np.isfinite(sig_val):
                            raise ValueError(
                                f"GRIB2 message '{name}' produced non-finite sigma level "
                                f"(scaleFactorOfFirstFixedSurface={sf}, "
                                f"scaledValueOfFirstFixedSurface={sv})"
                            )
                        raw_3d.setdefault(name, {})[sig_val] = vals
                    elif surf_type in (100, 105):  # pressure (Pa) or hybrid level
                        lvl_val = float(eccodes.codes_get_double(h, "level"))
                        raw_3d.setdefault(name, {})[lvl_val] = vals
                    else:
                        raw_2d[name] = vals
                else:
                    lvl_type = str(eccodes.codes_get_string(h, "typeOfLevel")).strip()
                    if lvl_type in ("sigma", "isobaricInhPa", "isobaricInPa", "hybrid"):
                        lvl_val = float(eccodes.codes_get_double(h, "level"))
                        raw_3d.setdefault(name, {})[lvl_val] = vals
                    else:
                        raw_2d[name] = vals
            finally:
                eccodes.codes_release(h)

    fields: dict[str, np.ndarray] = dict(raw_2d)
    sigma_out: np.ndarray | None = None

    if raw_3d:
        # Preserve the level order encountered in the file (e.g. surface-to-top
        # or top-to-surface) rather than forcing ascending sort.
        seen_sigmas: list[float] = []
        seen_set: set[float] = set()
        for lvl_map in raw_3d.values():
            for s in lvl_map:
                if s not in seen_set:
                    seen_set.add(s)
                    seen_sigmas.append(s)
        sigma_bytes = len(seen_sigmas) * 8
        if limit_bytes is not None and total_bytes + sigma_bytes > limit_bytes:
            raise ValueError(
                f"Cumulative GRIB dataset size ({total_bytes + sigma_bytes} bytes, "
                f"{(total_bytes + sigma_bytes) / (1024 ** 2):.2f} MiB) including "
                f"sigma coordinate ({len(seen_sigmas)} levels) exceeds "
                f"max_bytes={limit_bytes} ({limit_bytes / (1024 ** 2):.2f} MiB)"
            )
        total_bytes += sigma_bytes
        sigma_out = np.asarray(seen_sigmas, dtype=np.float64)
        for name, lvl_map in raw_3d.items():
            missing = [s for s in seen_sigmas if s not in lvl_map]
            if missing:
                raise ValueError(
                    f"GRIB 3D variable '{name}' is missing levels {missing} "
                    f"(expected {seen_sigmas})"
                )
            fields[name] = np.stack([lvl_map[s] for s in seen_sigmas], axis=0)

    return {
        "fields": fields,
        "sigma": sigma_out,
        "lat": lat_out,
        "lon": lon_out,
        "attrs": {"format": "GRIB2"},
    }
