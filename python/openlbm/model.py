"""High-level ``DryLBM`` Python API for OpenLBM."""

from __future__ import annotations

import ctypes
import html
import math
import operator
import sys
import time as _time
import warnings
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, fields, replace
from enum import IntEnum
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, TypeVar, overload

import numpy as np

from .core import (
    _SIZE_T_MAX,
    OPENLBM_CONFIG_V2_PRE_GRID_SIZING_SIZE,
    OPENLBM_CONFIG_V2_PRE_HDIFF_SIZE,
    GridSizingMode,
    HdiffMomentumMode,
    OpenLBMConfig,
    OpenLBMConfigV2,
    OpenLBMLib,
    OpenLBMResidualDiagnostics,
    OpenLBMSolveInfo,
    OpenLBMSolveInfoEx,
    ResidualNorm,
    SolverType,
    TimeScheme,
    VerticalScheme,
    get_lib,
)
from .io import (
    _DAMPING_PROFILE_NAME_SET,
    _OTHER_DIMENSION,
    BASIC_STATE_ALIASES,
    DAMPING_PROFILE_NAMES,
    DEFAULT_MAX_IO_BYTES,
    FORCING_ALIASES,
    METADATA_REQUIRED_FORCING_ALIASES,
    STATE_ALIASES,
    _collect_time_dims,
    _convert_resolved_fields_to_si,
    _decode_str_attr,
    _inspect_netcdf_data_vars,
    _is_time_dim,
    _is_xarray_object,
    _open_netcdf_dataset,
    _read_netcdf_dataset,
    _unmask_float64,
    _validate_damping_profile_metadata,
    _validate_io_field_axes,
    _validate_max_bytes,
    _validate_selected_time_axes,
    is_grib_path,
    read_grib,
    resolve_fields,
    write_grib,
    write_netcdf,
)
from .io import (
    _validate_1d_coord as _io_validate_1d_coord,
)
from .io import (
    _validate_1d_coord_shape as _io_validate_1d_coord_shape,
)
from .io import (
    from_xarray as _from_xarray,
)
from .io import (
    to_xarray as _to_xarray,
)

DEFAULT_MAX_TRUNCATION: int = 128
DEFAULT_MAX_NLEV: int = 128

_DOUBLE_P = ctypes.POINTER(ctypes.c_double)
if TYPE_CHECKING:
    _DoublePtr: TypeAlias = ctypes._Pointer[ctypes.c_double]

_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1

# Must stay in sync with openlbm::kMax* constants in cpp/include/openlbm/grid.hpp
MAX_TRUNCATION = 256
MAX_NLEV = 256
MAX_NLAT = 1024
MAX_NLON = 2048

# Maximum angular discrepancy (degrees) allowed when matching input longitudes
# to the model's [0, 360) grid. Large enough for GRIB2 microdegree quantization
# (< 1e-3 deg) while tight enough to reject half-grid offsets (0.5 * 360 / nlon).
_LON_MATCH_TOL_DEG = 1e-3

# Maximum angular discrepancy (degrees) allowed when matching input latitudes
# to the model's Gauss-Legendre grid (matches _is_gaussian_latitudes and GRIB2).
_LAT_MATCH_TOL_DEG = 1e-3

# Maximum discrepancy allowed when matching input sigma levels to model.sigma
# (capped by 0.25 * min_dsigma when nlev >= 2).
_SIGMA_MATCH_TOL = 1e-4

_DEFAULT_HDIFF_ORDER = 2
_DEFAULT_HDIFF_EFOLD_SEC = 86400.0
_DEFAULT_PI_DAMPING = 0.0
_VALID_DAMPING_PRESETS = ("default", "experimental_weak_ft")


def _default_damping_profiles(sigma: np.ndarray) -> dict[str, np.ndarray]:
    """Compute default OpenLBM 1D damping profiles [s^-1] matching C++ defaults."""
    day = 86400.0
    s = np.asarray(sigma, dtype=np.float64)
    pbl = np.where(s > 0.70, ((s - 0.70) / 0.30) ** 2, 0.0)
    top = np.where(s < 0.06, ((0.06 - s) / 0.06) ** 2, 0.0)
    rate_mom = (1.0 / (20.0 * day)) + pbl * (1.0 / day) + top * (1.0 / (2.0 * day))
    rate_T = (1.0 / (15.0 * day)) + pbl * (1.0 / day) + top * (1.0 / (2.0 * day))
    return {"rayleigh_vor": rate_mom, "rayleigh_div": rate_mom.copy(), "newtonian_T": rate_T}


def _parse_damping_preset(value: Any) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Unknown damping_preset {value!r}; expected 'default' or 'experimental_weak_ft'"
            ) from exc
    if not isinstance(value, str):
        raise ValueError(
            f"Unknown damping_preset {value!r}; expected 'default' or 'experimental_weak_ft'"
        )
    preset = value.strip().lower()
    if preset not in _VALID_DAMPING_PRESETS:
        raise ValueError(
            f"Unknown damping_preset {value!r}; expected 'default' or 'experimental_weak_ft'"
        )
    return preset


def _parse_persisted_float(value: Any, name: str, *, allow_negative: bool) -> float:
    if isinstance(value, np.ma.MaskedArray) and np.ma.is_masked(value):
        raise ValueError(f"{name} must be a finite real scalar, got {value!r}")
    if isinstance(value, (np.timedelta64, np.datetime64)):
        raise ValueError(f"{name} must be a finite real scalar, got {value!r}")
    if isinstance(value, np.ndarray):
        if value.dtype.kind in ("m", "M"):
            raise ValueError(f"{name} must be a finite real scalar, got {value!r}")
        if value.ndim == 0:
            value = value.item()
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number, not bool")
    if isinstance(value, (np.timedelta64, np.datetime64)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real scalar, got {value!r}")
    try:
        val = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if not allow_negative and val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return val


def _validate_vertical_coord_type(
    attrs: Mapping[str, Any] | None,
    *,
    field_name: str | None = None,
) -> None:
    if not attrs:
        return
    vtype = attrs.get("vertical_coord_type")
    if vtype is None:
        return
    vtype_str = str(vtype).strip()
    if vtype_str and vtype_str.lower() != "sigma":
        field_ctx = f" for field '{field_name}'" if field_name is not None else ""
        if _OTHER_DIMENSION in vtype_str:
            raise ValueError(
                f"The first dimension{field_ctx} is {vtype_str}. If it is a time or member "
                f"dimension, select one entry; otherwise interpolate the input onto sigma levels "
                f"before loading."
            )
        raise ValueError(
            f"Unsupported vertical coordinate type {vtype_str!r}{field_ctx}; "
            f"OpenLBM requires atmospheric sigma levels in (0, 1). "
            f"Interpolate the input onto sigma levels before loading."
        )


def _validate_vertical_coord_types(
    attrs: Mapping[str, Any] | None,
    *,
    var_vertical_coord_types: Mapping[str, str] | None = None,
    selected_keys: Collection[str] | None = None,
    attrs_vertical_coord_type_derived: bool = False,
) -> None:
    if (
        var_vertical_coord_types is not None
        and selected_keys is not None
        and len(selected_keys) > 0
    ):
        for key in selected_keys:
            vtype = var_vertical_coord_types.get(key)
            if vtype is not None:
                _validate_vertical_coord_type({"vertical_coord_type": vtype}, field_name=key)
            elif not attrs_vertical_coord_type_derived:
                _validate_vertical_coord_type(attrs, field_name=key)
        return
    if var_vertical_coord_types is not None and selected_keys is None:
        for key, vtype in var_vertical_coord_types.items():
            if vtype is not None:
                _validate_vertical_coord_type({"vertical_coord_type": vtype}, field_name=key)
    _validate_vertical_coord_type(attrs)


def _resolve_selected_sigma(
    sigma: np.ndarray | None,
    selected_fields: Mapping[str, np.ndarray],
    var_sigma: Mapping[str, np.ndarray] | None,
    source_key_by_target: Mapping[str, str] | None = None,
) -> np.ndarray | None:
    """Resolve the vertical sigma axis for selected 3D fields.

    When per-variable sigma axes are available (e.g. from ``read_grib``), uses
    the selected 3D fields' own sigma axis and raises ``ValueError`` if selected
    3D fields have inconsistent or missing sigma axes instead of silently
    falling back to ``None`` (model-default levels).
    """
    if not var_sigma:
        return sigma

    selected_3d_sigmas: list[tuple[str, np.ndarray]] = []
    for target_name, arr in selected_fields.items():
        if arr.ndim != 3:
            continue
        src_key = (
            source_key_by_target[target_name] if source_key_by_target is not None else target_name
        )
        if src_key in var_sigma:
            selected_3d_sigmas.append((src_key, _io_validate_1d_coord(var_sigma[src_key], "sigma")))
        elif sigma is None:
            raise ValueError(
                f"Selected 3D field '{src_key}' has no sigma coordinate axis; "
                f"cannot silently substitute model-default sigma levels"
            )

    if not selected_3d_sigmas:
        return sigma

    ref_name, ref_sigma = selected_3d_sigmas[0]
    for other_name, other_sigma in selected_3d_sigmas[1:]:
        if other_sigma.shape != ref_sigma.shape or not np.allclose(
            other_sigma, ref_sigma, rtol=0.0, atol=1e-12
        ):
            raise ValueError(
                f"Selected 3D fields have inconsistent sigma levels: "
                f"'{ref_name}' has {ref_sigma.tolist()} whereas "
                f"'{other_name}' has {other_sigma.tolist()}"
            )
    return ref_sigma


def _warn_if_sigma_missing(
    sigma: np.ndarray | None, selected: Mapping[str, np.ndarray], *, stacklevel: int
) -> None:
    names = [name for name, arr in selected.items() if arr.ndim == 3]
    if sigma is None and names:
        warnings.warn(
            f"No sigma coordinate found for 3D field(s) {names}; assuming model levels "
            f"ordered from the surface to the top. Data ordered from the top would be "
            f"read upside down.",
            UserWarning,
            stacklevel=stacklevel + 1,
        )


def _validate_selected_field_shape(
    field_name: str,
    shape: tuple[int, ...],
    *,
    dims: Sequence[str] | None = None,
    time_dims: Collection[str] | None = None,
) -> None:
    """Validate that a selected field is 2D or 3D, rejecting multi-timestep leading dims."""
    if len(shape) in (3, 4) and dims and _is_time_dim(dims[0], time_dims) and shape[0] > 1:
        raise ValueError(
            f"Field '{field_name}' has a multi-timestep leading time dimension "
            f"'{dims[0]}' of length {shape[0]} (shape {shape}); "
            f"select a single timestep (e.g. ds.isel({dims[0]}=0)) before loading."
        )
    if len(shape) in (2, 3):
        return
    raise ValueError(f"Field '{field_name}' must be 2D or 3D, got shape {shape}")


def _extract_and_validate_resolved_fields(
    data: Mapping[str, Any],
    resolved: Mapping[str, str | None],
    *,
    sigma: np.ndarray | None,
    use_source_key_for_shape_errors: bool,
    stacklevel: int = 3,
) -> tuple[dict[str, np.ndarray], dict[str, str] | None, np.ndarray | None]:
    """Extract, unmask, and validate resolved fields, axes, and vertical sigma."""
    fields = data["fields"]
    attrs = data.get("attrs") or {}
    var_vtypes = data.get("var_vertical_coord_types")
    attrs_vtype_derived = bool(data.get("vertical_coord_type_derived", False))
    selected_source_keys = tuple(key for key in resolved.values() if key is not None)
    _validate_vertical_coord_types(
        attrs,
        var_vertical_coord_types=var_vtypes,
        selected_keys=selected_source_keys,
        attrs_vertical_coord_type_derived=attrs_vtype_derived,
    )

    selected: dict[str, np.ndarray] = {}
    source_key_by_target: dict[str, str] = {}
    selected_var_vtypes: dict[str, str] | None = {} if var_vtypes is not None else None
    var_dims = data.get("var_dims") or {}
    time_dims = data.get("time_dims")
    for target_name, key in resolved.items():
        if key is not None:
            arr = _unmask_float64(fields[key])
            _validate_selected_field_shape(
                key if use_source_key_for_shape_errors else target_name,
                arr.shape,
                dims=var_dims.get(key),
                time_dims=time_dims,
            )
            selected[target_name] = arr
            source_key_by_target[target_name] = key
            if selected_var_vtypes is not None and var_vtypes is not None and key in var_vtypes:
                selected_var_vtypes[target_name] = var_vtypes[key]

    _validate_io_field_axes(data, selected_source_keys)

    resolved_sigma = _resolve_selected_sigma(
        sigma,
        selected,
        data.get("var_sigma"),
        source_key_by_target,
    )
    _warn_if_sigma_missing(resolved_sigma, selected, stacklevel=stacklevel + 1)
    return selected, selected_var_vtypes, resolved_sigma


def _validate_sigma_values(sigma_arr: np.ndarray) -> bool:
    """Validate sigma finiteness, strict (0, 1) bounds, and strict monotonicity.

    Returns ``True`` if ``sigma_arr`` has length >= 2 and is strictly ascending.
    """
    if sigma_arr.size == 0:
        raise ValueError("Sigma coordinate must be non-empty")
    if not np.all(np.isfinite(sigma_arr)):
        raise ValueError("Sigma coordinate contains non-finite (NaN or Inf) values")
    if np.any((sigma_arr <= 0.0) | (sigma_arr >= 1.0)):
        raise ValueError(
            f"Sigma coordinate values must lie strictly inside (0, 1), "
            f"got range [{float(np.min(sigma_arr)):.6g}, {float(np.max(sigma_arr)):.6g}]"
        )
    if sigma_arr.shape[0] >= 2:
        diffs = np.diff(sigma_arr)
        is_inc = bool(np.all(diffs > 0.0))
        is_dec = bool(np.all(diffs < 0.0))
        if not (is_inc or is_dec):
            raise ValueError("Sigma coordinate must be strictly monotonic")
        return is_inc
    return False


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, not bool")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}") from exc


def _validate_positive_limit(value: Any, name: str) -> int | None:
    if value is None:
        return None
    iv = _require_int(value, name)
    if iv < 1:
        raise ValueError(f"{name} must be a positive integer or None, got {iv}")
    return iv


def _validate_c_int(
    value: Any, name: str, *, min_value: int = _INT32_MIN, max_value: int = _INT32_MAX
) -> int:
    iv = _require_int(value, name)
    if iv < min_value or iv > max_value:
        raise ValueError(f"{name}={iv} is out of valid range [{min_value}, {max_value}]")
    return iv


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool")
    if not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        val = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite, got {value!r}") from exc
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _validate_positive_float(value: Any, name: str) -> float:
    val = _require_finite_float(value, name)
    if val <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return val


def _is_five_smooth(n: int) -> bool:
    """Return True when ``n >= 1`` factors exclusively into primes 2, 3, and 5."""
    if n < 1:
        return False
    for p in (2, 3, 5):
        while n % p == 0:
            n //= p
    return n == 1


def _next_even_five_smooth(n: int) -> int:
    """Return the smallest even 5-smooth integer ``>= max(2, n)``."""
    target = max(2, n)
    if target % 2 != 0:
        target += 1
    while not _is_five_smooth(target):
        target += 2
    return target


def _validate_dimensions(
    truncation: Any,
    nlev: Any,
    nlat: Any,
    nlon: Any,
    *,
    grid_sizing: GridSizingMode = GridSizingMode.SMOOTH,
) -> tuple[int, int, int, int]:
    t_val = _validate_c_int(
        truncation, "truncation", min_value=1, max_value=min(MAX_TRUNCATION, _INT32_MAX)
    )
    k_val = _validate_c_int(nlev, "nlev", min_value=1, max_value=min(MAX_NLEV, _INT32_MAX))
    lat_val = _validate_c_int(nlat, "nlat", min_value=0, max_value=min(MAX_NLAT, _INT32_MAX))
    lon_val = _validate_c_int(nlon, "nlon", min_value=0, max_value=min(MAX_NLON, _INT32_MAX))

    if lon_val == 0:
        min_nlon = 3 * t_val + 1
        if grid_sizing == GridSizingMode.LEGACY_POW2:
            eff_nlon = max(8, 1 << (min_nlon - 1).bit_length())
        else:
            eff_nlon = max(8, _next_even_five_smooth(min_nlon))
        if eff_nlon > MAX_NLON:
            raise ValueError(f"computed nlon={eff_nlon} exceeds maximum allowed nlon ({MAX_NLON})")
    else:
        if not _is_five_smooth(lon_val) or lon_val < 4 or lon_val < 2 * t_val + 2:
            raise ValueError(
                f"nlon={lon_val} must be 5-smooth (2^a * 3^b * 5^c), >= 4, "
                f"and >= 2*T + 2 ({2 * t_val + 2})"
            )
        eff_nlon = lon_val

    if lat_val == 0:
        if grid_sizing == GridSizingMode.LEGACY_POW2:
            eff_nlat = eff_nlon // 2
            if eff_nlat < t_val + 2:
                eff_nlat = ((t_val + 3) // 2) * 2
            if (eff_nlat % 2) != 0:
                eff_nlat += 1
        else:
            min_nlat = (3 * t_val + 2) // 2
            eff_nlat = min_nlat + (min_nlat & 1)
            if eff_nlat < t_val + 1:
                eff_nlat = t_val + 1 + ((t_val + 1) & 1)
        if eff_nlat > MAX_NLAT:
            raise ValueError(f"computed nlat={eff_nlat} exceeds maximum allowed nlat ({MAX_NLAT})")
    else:
        if lat_val < t_val + 1 or (lat_val % 2) != 0:
            raise ValueError(f"nlat={lat_val} must be even and >= T + 1 ({t_val + 1})")
        eff_nlat = lat_val

    nmodes = (t_val + 1) * (t_val + 1)
    if nmodes > _INT32_MAX:
        raise ValueError(f"nmodes={nmodes} for truncation={t_val} exceeds 32-bit signed int limit")
    state_size = (3 * k_val + 1) * nmodes
    if state_size > _INT32_MAX:
        raise ValueError(
            f"state_size={state_size} for T{t_val}L{k_val} exceeds 32-bit signed int limit"
        )
    if eff_nlat * eff_nlon > _INT32_MAX:
        raise ValueError(
            f"grid size {eff_nlat}x{eff_nlon}={eff_nlat * eff_nlon} exceeds 32-bit signed int limit"
        )
    return t_val, k_val, lat_val, lon_val


def _is_quadratic_grid(truncation: int, nlat: int, nlon: int) -> bool:
    """Return True when ``(nlat, nlon)`` satisfies the quadratic dealiasing bound for ``truncation``."""  # noqa: E501
    quad_min = 3 * truncation + 1
    return nlon >= quad_min and 2 * nlat >= quad_min


def _min_quadratic_grid(truncation: int) -> tuple[int, int]:
    """Return the minimum valid Gaussian grid ``(nlat, nlon)`` satisfying quadratic dealiasing."""
    min_quad = 3 * truncation + 1
    min_nlat = (min_quad + 1) // 2
    if min_nlat % 2 != 0:
        min_nlat += 1
    min_nlon = max(8, _next_even_five_smooth(min_quad))
    return min_nlat, min_nlon


def _infer_truncation_from_grid(nlat: int, nlon: int) -> int:
    """Infer the largest quadratic truncation supported by both ``nlat`` and ``nlon``."""
    return max(1, min((2 * nlat - 1) // 3, (nlon - 1) // 3))


def _saved_truncation(
    attrs: Mapping[str, Any] | None,
    *,
    nlat: int | None = None,
    nlon: int | None = None,
) -> int | None:
    """Extract a valid saved ``truncation`` integer from dataset ``attrs``, else ``None``."""
    if not attrs or "truncation" not in attrs:
        return None
    raw = attrs["truncation"]
    if isinstance(raw, (bool, np.bool_)):
        return None
    try:
        val = int(operator.index(raw))
    except TypeError:
        if isinstance(raw, str):
            try:
                val = int(raw.strip())
            except ValueError:
                return None
        else:
            return None
    if val < 1 or val > MAX_TRUNCATION:
        return None
    if nlat is not None and nlat < val + 1:
        return None
    if nlon is not None and nlon < 2 * val + 2:
        return None
    return val


def _resolve_io_truncation(
    truncation: int | None,
    attrs: Mapping[str, Any] | None,
    nlat: int,
    nlon: int,
) -> tuple[int, int | None]:
    """Resolve effective ``(truncation, saved_truncation)`` purely from metadata.

    Explicit ``truncation`` always wins. Otherwise, recovers a valid saved
    ``truncation`` attribute when present, falling back to quadratic inference
    capped by both ``nlat`` and ``nlon``.
    """
    saved_t = _saved_truncation(attrs, nlat=nlat, nlon=nlon)
    if truncation is not None:
        return _require_int(truncation, "truncation"), saved_t
    if saved_t is not None:
        return saved_t, saved_t
    return _infer_truncation_from_grid(nlat, nlon), None


def _infer_and_validate_io_grid(
    *,
    nlev: int | None,
    nlat: int | None,
    nlon: int | None,
    fallback_shapes: Sequence[tuple[int, ...]],
    attrs: Mapping[str, Any] | None,
    truncation: int | None,
    max_nlev: int | None,
    max_truncation: int | None,
) -> tuple[int, int, int, int, int | None]:
    """Infer fallback grid dimensions and validate limits and truncation for I/O loaders."""
    if nlev is None:
        nlev = next((int(s[0]) for s in fallback_shapes if len(s) == 3), 20)
    if nlat is None:
        nlat = next((int(s[-2]) for s in fallback_shapes if len(s) in (2, 3)), 32)
    if nlon is None:
        nlon = next((int(s[-1]) for s in fallback_shapes if len(s) in (2, 3)), 64)

    if nlev < 1 or nlat < 2 or nlon < 4:
        raise ValueError(
            f"Invalid grid dimensions inferred from dataset: nlev={nlev}, nlat={nlat}, nlon={nlon}"
        )
    limit_nlev = _validate_positive_limit(max_nlev, "max_nlev")
    limit_trunc = _validate_positive_limit(max_truncation, "max_truncation")
    if limit_nlev is not None and nlev > limit_nlev:
        raise ValueError(
            f"Dataset nlev={nlev} exceeds max_nlev={limit_nlev}. "
            "Pass a larger max_nlev (or max_nlev=None) to override."
        )
    eff_trunc, saved_truncation = _resolve_io_truncation(truncation, attrs, nlat, nlon)
    if eff_trunc < 1:
        raise ValueError(f"truncation must be >= 1, got {eff_trunc}")
    if limit_trunc is not None and eff_trunc > limit_trunc:
        raise ValueError(
            f"Inferred or requested truncation T={eff_trunc} (from nlat={nlat}) "
            f"exceeds max_truncation={limit_trunc}. "
            "Pass an explicit truncation or a larger max_truncation (or max_truncation=None) to override."  # noqa: E501
        )
    return nlev, nlat, nlon, eff_trunc, saved_truncation


def _saved_spectral_truncate(attrs: Mapping[str, Any] | None) -> bool | None:
    """Extract a saved ``spectral_truncate`` boolean provenance flag from dataset ``attrs``."""
    if not attrs or "spectral_truncate" not in attrs:
        return None
    raw = attrs["spectral_truncate"]
    if isinstance(raw, (bool, np.bool_)):
        return bool(raw)
    if isinstance(raw, (int, np.integer)):
        if int(raw) in (0, 1):
            return bool(int(raw))
        return None
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm in ("1", "true", "yes"):
            return True
        if norm in ("0", "false", "no"):
            return False
    return None


def _validate_1d_coord_shapes_from_mapping(
    container: Mapping[str, Any],
) -> tuple[int | None, int | None, int | None]:
    """Validate 1D coordinate shapes from metadata without reading array values."""

    def _coord_len(*names: str) -> int | None:
        for cname in names:
            if cname in container:
                shape = tuple(int(d) for d in getattr(container[cname], "shape", ()))
                _io_validate_1d_coord_shape(shape, cname)
                return shape[0]
        return None

    return (
        _coord_len("sigma", "lev", "level"),
        _coord_len("lat", "latitude"),
        _coord_len("lon", "longitude"),
    )


def _inspect_xarray_data_vars(
    dataset: Any,
) -> tuple[
    dict[str, tuple[int, ...]],
    dict[str, tuple[str, ...]],
    dict[str, dict[str, Any]],
    Collection[str],
]:
    """Inspect xarray data variable shapes, dims, and attrs without touching ``.values``."""
    coords = dataset.coords
    data_vars = dataset.data_vars
    variables_meta = getattr(dataset, "variables", None)
    if variables_meta is None:
        variables_meta = {**coords, **data_vars}
        var_lookup = data_vars
    else:
        var_lookup = variables_meta
    time_dims = _collect_time_dims(variables_meta, lambda v: getattr(v, "attrs", {}))
    meta_shapes: dict[str, tuple[int, ...]] = {}
    meta_dims: dict[str, tuple[str, ...]] = {}
    meta_attrs: dict[str, dict[str, Any]] = {}
    for name in data_vars:
        var_name = str(name)
        if var_name == "sigma_half" or var_name in _DAMPING_PROFILE_NAME_SET:
            continue
        da = var_lookup[name]
        shape = tuple(int(d) for d in getattr(da, "shape", ()))
        dims = tuple(getattr(da, "dims", ()))
        if len(shape) in (3, 4) and dims and _is_time_dim(dims[0], time_dims) and shape[0] == 1:
            shape = shape[1:]
            dims = dims[1:]
        meta_shapes[var_name] = shape
        meta_dims[var_name] = dims
        meta_attrs[var_name] = dict(getattr(da, "attrs", {}))
    return meta_shapes, meta_dims, meta_attrs, time_dims


def _load_metadata_first(
    source: Any,
    *,
    backend: Literal["netcdf", "xarray"],
    alias_table: Mapping[str, tuple[str, ...]],
    kind: str,
    allow_empty: bool,
    max_bytes: int | None,
    convert_units: bool = False,
    metadata_required_aliases: Mapping[str, tuple[str, ...]] | None = None,
    pre_read_validate: Callable[..., None] | None = None,
    stacklevel: int = 4,
) -> tuple[dict[str, Any], dict[str, str | None], tuple[tuple[int, ...], ...]]:
    """Run two-pass metadata-first resolution, selective reading, and warning emission."""
    limit_bytes = _validate_max_bytes(max_bytes)
    inspect_vars: Callable[
        [Any],
        tuple[
            dict[str, tuple[int, ...]],
            dict[str, tuple[str, ...]],
            dict[str, dict[str, Any]],
            Collection[str],
        ],
    ]
    read_selected: Callable[..., dict[str, Any]]
    if backend == "netcdf":
        ctx: AbstractContextManager[Any] = _open_netcdf_dataset(source)
        coord_attr = "variables"
        inspect_vars = _inspect_netcdf_data_vars
        read_selected = _read_netcdf_dataset
    elif backend == "xarray":
        ctx = nullcontext(source)
        coord_attr = "coords"
        inspect_vars = _inspect_xarray_data_vars
        read_selected = _from_xarray
    else:
        raise ValueError(f"Unsupported metadata-first loader backend: {backend!r}")

    with ctx as ds:
        coord_lens = _validate_1d_coord_shapes_from_mapping(getattr(ds, coord_attr))
        meta_shapes, meta_dims, meta_attrs, time_dims = inspect_vars(ds)
        resolve_kwargs: dict[str, Any] = {
            "var_attrs": meta_attrs,
            "metadata_required_aliases": metadata_required_aliases,
            "kind": kind,
            "allow_empty": allow_empty,
            "convert_units": convert_units,
            "field_ndims": {name: len(shape) for name, shape in meta_shapes.items()},
        }
        resolved_meta = resolve_fields(
            meta_shapes, alias_table, warn_unrecognized=False, **resolve_kwargs
        )
        if pre_read_validate is not None:
            pre_read_validate(coord_lens, resolved_meta, meta_shapes, meta_dims, time_dims)
        selected_vars = tuple(key for key in resolved_meta.values() if key is not None)
        data = read_selected(ds, max_bytes=limit_bytes, variables=selected_vars)
        if convert_units:
            conv_fields, conv_attrs = _convert_resolved_fields_to_si(
                data["fields"], data.get("var_attrs"), resolved_meta
            )
            data = {**data, "fields": conv_fields, "var_attrs": conv_attrs}

    resolve_fields(
        meta_shapes, alias_table, warn_unrecognized=True, stacklevel=stacklevel, **resolve_kwargs
    )
    return data, resolved_meta, tuple(meta_shapes.values())


def _validate_1d_coord(arr: Any, name: str) -> np.ndarray | None:
    if arr is None:
        return None
    return _io_validate_1d_coord(arr, name)


def _reject_xarray_field(val: Any, name: str) -> None:
    if not isinstance(val, np.ndarray) and _is_xarray_object(val):
        raise TypeError(
            f"'{name}' received an xarray.{type(val).__name__}, which raw grid methods "
            f"cannot validate for coordinate orientation, dimension order, or CF units; "
            f"use from_xarray(), read_forcing_xarray(), or read_state_xarray(), "
            f"or extract an oriented SI NumPy array explicitly with .to_numpy()"
        )


@overload
def _as_c_double(
    arr: None,
    expected_shape: tuple[int, ...] | None = None,
    name: str = "array",
) -> tuple[None, _DoublePtr]: ...


@overload
def _as_c_double(
    arr: np.ndarray,
    expected_shape: tuple[int, ...] | None = None,
    name: str = "array",
) -> tuple[np.ndarray, _DoublePtr]: ...


def _as_c_double(
    arr: np.ndarray | None,
    expected_shape: tuple[int, ...] | None = None,
    name: str = "array",
) -> tuple[np.ndarray | None, _DoublePtr]:
    if arr is None:
        return None, _DOUBLE_P()
    _reject_xarray_field(arr, name)
    a = np.ascontiguousarray(_unmask_float64(arr))
    if expected_shape is not None and a.shape != expected_shape:
        raise ValueError(f"Expected '{name}' to have shape {expected_shape}, got {a.shape}")
    finite = np.isfinite(a)
    if not np.all(finite):
        n_nonfinite = int(finite.size - np.count_nonzero(finite))
        entry_word = "entry" if n_nonfinite == 1 else "entries"
        raise ValueError(f"'{name}' contains {n_nonfinite} non-finite (NaN or Inf) {entry_word}")
    return a, a.ctypes.data_as(_DOUBLE_P)


_EnumT = TypeVar("_EnumT", bound=IntEnum)


def _parse_enum(value: Any, enum_cls: type[_EnumT], name: str) -> _EnumT:
    if isinstance(value, enum_cls):
        return value
    valid = ", ".join(m.name.lower() for m in enum_cls)
    if isinstance(value, str):
        key = value.strip().upper()
        try:
            return enum_cls[key]
        except KeyError as exc:
            raise ValueError(f"Unknown {name} {value!r}; expected one of: {valid}") from exc
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Invalid {name} {value!r}; expected one of: {valid}")
    if isinstance(value, (int, np.integer)):
        try:
            return enum_cls(int(value))
        except ValueError as exc:
            raise ValueError(f"Unknown {name} {value!r}; expected one of: {valid}") from exc
    raise ValueError(f"Invalid {name} {value!r}; expected one of: {valid}")


def _parse_residual_norm(residual_norm: ResidualNorm | int | str) -> ResidualNorm:
    return _parse_enum(residual_norm, ResidualNorm, "residual_norm")


def _parse_solver_type(solver: SolverType | int | str) -> SolverType:
    return _parse_enum(solver, SolverType, "solver")


def _parse_time_scheme(scheme: TimeScheme | int | str) -> TimeScheme:
    return _parse_enum(scheme, TimeScheme, "scheme")


def _parse_transient_only(value: Any) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError("transient_only must be a boolean")
    return bool(value)


def _supports_transient_only_native(core: OpenLBMLib | None = None) -> bool:
    resolved = get_lib() if core is None else core
    return bool(resolved.has_config_v2 and getattr(resolved, "has_create_v2_transient", False))


def _require_transient_only_native(core: OpenLBMLib) -> None:
    if not _supports_transient_only_native(core):
        raise NotImplementedError(
            "transient_only requires a native OpenLBM library with openlbm_create_v2_transient; "
            "rebuild or upgrade libopenlbm"
        )


def _preflight_transient_only_io(kwargs: Mapping[str, Any]) -> None:
    # The explicit runtime option must fail closed before reading fields or lazy arrays.
    # Leave the original metadata-first validation order of ordinary reloads unchanged.
    if _parse_transient_only(kwargs.get("transient_only", False)):
        _require_transient_only_native(get_lib(kwargs.get("lib_path")))


def _format_sim_time(seconds: float) -> str:
    """Format simulated seconds concisely for progress reporting."""
    abs_sec = abs(seconds)
    if abs_sec >= 86400.0:
        return f"{seconds / 86400.0:.2f}d"
    if abs_sec >= 3600.0:
        return f"{seconds / 3600.0:.2f}h"
    return f"{seconds:g}s"


def _default_progress_reporter(status: dict[str, Any]) -> None:
    """Write concise progress updates to ``sys.stderr``."""
    stream = sys.stderr
    is_tty = bool(getattr(stream, "isatty", lambda: False)())
    event = status.get("event")
    mode = status.get("mode")

    if mode == "steady":
        trunc = status.get("truncation")
        nlev = status.get("nlev")
        solver = status.get("solver", "gmres")
        if event == "start":
            tol = status.get("tol")
            max_iter = status.get("max_iter")
            stream.write(
                f"openlbm: solving T{trunc}L{nlev} ({solver}, tol={tol:.1e}, max_iter={max_iter})\n"
            )
        elif event == "done":
            converged = status.get("converged")
            iters = status.get("iterations")
            rel_res = status.get("rel_residual")
            elapsed = status.get("elapsed_sec", 0.0)
            state_txt = "converged" if converged else "not converged"
            stream.write(
                f"openlbm: solve {state_txt} in {iters} iters "
                f"(rel_res={rel_res:.2e}, elapsed={elapsed:.2f}s)\n"
            )
        stream.flush()
        return

    if mode == "transient":
        step = int(status.get("step", 0))
        nsteps = int(status.get("nsteps", 0))
        sim_time = float(status.get("sim_time_sec", 0.0))
        total_time = float(status.get("total_time_sec", 0.0))
        elapsed = float(status.get("elapsed_sec", 0.0))
        pct = 100.0 * float(status.get("fraction", 1.0 if nsteps == 0 else 0.0))
        if event == "start":
            scheme = status.get("scheme", "semi_implicit")
            dt = float(status.get("dt", 0.0))
            stream.write(
                f"openlbm: integrating ({scheme}, dt={dt:g}s, nsteps={nsteps}, "
                f"total={_format_sim_time(total_time)})\n"
            )
        elif event == "step":
            line = (
                f"openlbm: step {step}/{nsteps} ({pct:5.1f}%) | "
                f"t={_format_sim_time(sim_time)}/{_format_sim_time(total_time)} | "
                f"elapsed={elapsed:.2f}s"
            )
            if is_tty:
                stream.write(f"\r{line}\x1b[K")
            else:
                stream.write(f"{line}\n")
        elif event == "done":
            converged = status.get("converged", True)
            if converged:
                line = (
                    f"openlbm: integrated {step}/{nsteps} steps "
                    f"(t={_format_sim_time(sim_time)}, elapsed={elapsed:.2f}s)"
                )
            else:
                line = (
                    f"openlbm: integration did not converge after {step}/{nsteps} steps "
                    f"(t={_format_sim_time(sim_time)}, elapsed={elapsed:.2f}s)"
                )
            if is_tty:
                stream.write(f"\r{line}\x1b[K\n")
            else:
                stream.write(f"{line}\n")
        stream.flush()


def _resolve_progress_callback(
    progress: bool | Callable[[dict[str, Any]], None] | None,
) -> Callable[[dict[str, Any]], None] | None:
    """Validate and normalize a ``progress`` argument to a callback or ``None``."""
    if progress is None or progress is False:
        return None
    if progress is True:
        return _default_progress_reporter
    if callable(progress):
        return progress
    raise TypeError(f"progress must be a bool or callable, got {type(progress).__name__}")


def _html_kv_table(title: str, sections: Sequence[tuple[str, Sequence[tuple[str, str]]]]) -> str:
    """Render a compact, self-contained HTML summary table for notebooks."""
    rows: list[str] = []
    for section_title, items in sections:
        if not items:
            continue
        rows.append(
            "<tr><th colspan='2' style='text-align:left;padding:4px 8px;"
            "background:#f3f4f6;border-top:1px solid #d1d5db;'>"
            f"{html.escape(section_title)}</th></tr>"
        )
        for key, val in items:
            rows.append(
                "<tr>"
                f"<td style='padding:2px 8px;font-family:monospace;color:#374151;'>"
                f"{html.escape(key)}</td>"
                f"<td style='padding:2px 8px;font-family:monospace;'>"
                f"{html.escape(val)}</td>"
                "</tr>"
            )
    return (
        "<div style='display:inline-block;border:1px solid #d1d5db;border-radius:4px;'>"
        "<table style='border-collapse:collapse;font-size:12px;'>"
        f"<thead><tr><th colspan='2' style='text-align:left;padding:6px 8px;"
        f"background:#e5e7eb;'>{html.escape(title)}</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table></div>"
    )


@dataclass
class SolveInfo:
    """Diagnostics returned by steady-state and time-integration solvers.

    For steady solves, ``converged``, ``rel_residual``, and ``abs_residual`` report
    the true physical operator residual ``L(x) + f`` in the convergence-gating norm
    selected by ``residual_norm``, while ``pinned_converged``,
    ``pinned_rel_residual``, and ``pinned_abs_residual`` report the gauge-pinned
    steady operator residual ``L_pinned(x) + f`` in the same selected norm:

    - ``"energy_scaled"`` (default): dimensionless physical energy-scaled residual
      ``||D_L (L(x) + f)||_2 / ||D_L f||_2`` and ``||D_L (L(x) + f)||_2``. All
      ``EquationScale`` weights ``D_L`` are invariant under vertical storage-order
      reversal (surface-to-top vs top-to-bottom), with surface-pressure sound-speed
      scale ``c_ref = sqrt(R * T_ref(sigma_max))`` taken at the lowest (largest-sigma)
      model level.
    - ``"unscaled"`` (legacy opt-in): raw Euclidean 2-norm
      ``||L(x) + f||_2 / ||f||_2`` and ``||L(x) + f||_2``.

    In both steady modes, optional ``pinned_*``, ``scaled_*``, ``unscaled_*``, and
    per-equation energy-scaled physical residuals (``vor``, ``div``, ``T``, ``pi``)
    are populated when exported by the loaded native library (otherwise ``None``),
    and written alongside ``residual_norm`` as global attributes by
    :meth:`DryLBM.to_netcdf` and :meth:`DryLBM.to_xarray`.
    For time integration, ``rel_residual`` and ``abs_residual`` report the raw
    unscaled Euclidean 2-norm trailing tendency residual ``||L(x) + f||_2`` (or
    ``||L(x)||_2`` when ``f_spec`` is ``None`` or zero, in which case
    ``rel_residual == abs_residual``).
    """

    converged: bool
    iterations: int
    matvecs: int
    rel_residual: float
    abs_residual: float
    elapsed_sec: float
    pinned_converged: bool | None = None
    pinned_rel_residual: float | None = None
    pinned_abs_residual: float | None = None
    unscaled_rel_residual: float | None = None
    unscaled_abs_residual: float | None = None
    vor_rel_residual: float | None = None
    div_rel_residual: float | None = None
    T_rel_residual: float | None = None
    pi_rel_residual: float | None = None
    vor_abs_residual: float | None = None
    div_abs_residual: float | None = None
    T_abs_residual: float | None = None
    pi_abs_residual: float | None = None
    residual_norm: str | None = None
    scaled_rel_residual: float | None = None
    scaled_abs_residual: float | None = None
    mode: str | None = None
    dt: float | None = None
    nsteps: int | None = None
    scheme: str | None = None
    total_time_sec: float | None = None
    output_interval: int | None = None

    def __repr__(self) -> str:
        parts = [
            f"{f.name}={val!r}"
            for f in fields(self)
            if f.repr and (val := getattr(self, f.name)) is not None
        ]
        return f"{type(self).__name__}({', '.join(parts)})"

    def _summary_sections(self) -> tuple[str, list[tuple[str, list[tuple[str, str]]]]]:
        mode_label = self.mode if self.mode is not None else "steady"
        title = f"{type(self).__name__} ({mode_label})"

        conv_items: list[tuple[str, str]] = [
            ("converged", str(self.converged)),
            ("iterations", str(self.iterations)),
            ("matvecs", str(self.matvecs)),
        ]
        if self.scheme is not None:
            conv_items.append(("scheme", str(self.scheme)))
        if self.dt is not None:
            conv_items.append(("dt", f"{self.dt:g} s"))
        if self.nsteps is not None:
            conv_items.append(("nsteps", str(self.nsteps)))
        if self.total_time_sec is not None:
            sim_str = _format_sim_time(self.total_time_sec)
            conv_items.append(("total_time", f"{self.total_time_sec:g} s ({sim_str})"))
        if self.output_interval is not None:
            conv_items.append(("output_interval", str(self.output_interval)))
        if self.pinned_converged is not None:
            conv_items.append(("pinned_converged", str(self.pinned_converged)))

        res_items: list[tuple[str, str]] = []
        if self.residual_norm is not None:
            res_items.append(("residual_norm", str(self.residual_norm)))
        res_items.append(("rel_residual", f"{self.rel_residual:.3e}"))
        res_items.append(("abs_residual", f"{self.abs_residual:.3e}"))
        if self.pinned_rel_residual is not None:
            pinned_str = f"{self.pinned_rel_residual:.3e}"
            if self.pinned_abs_residual is not None:
                pinned_str += f" (abs={self.pinned_abs_residual:.3e})"
            res_items.append(("pinned_residual", pinned_str))
        if self.scaled_rel_residual is not None and self.unscaled_rel_residual is not None:
            res_items.append(
                (
                    "scaled / unscaled",
                    f"{self.scaled_rel_residual:.3e} / {self.unscaled_rel_residual:.3e}",
                )
            )
        per_var = self.per_variable_residuals
        if per_var is not None:
            res_items.append(
                (
                    "per_variable_rel",
                    ", ".join(f"{k}={v:.2e}" for k, v in per_var.items()),
                )
            )

        timing_items: list[tuple[str, str]] = [
            ("elapsed_sec", f"{self.elapsed_sec:.3f} s"),
        ]
        return title, [
            ("Convergence", conv_items),
            ("Residuals", res_items),
            ("Timing", timing_items),
        ]

    def summary(self) -> str:
        """Return a compact, grouped multi-line summary of solver diagnostics."""
        title, sections = self._summary_sections()
        lines = [title]
        for section_title, items in sections:
            if not items:
                continue
            lines.append(f"  {section_title}:")
            for key, val in items:
                lines.append(f"    {key}: {val}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def _repr_html_(self) -> str:
        title, sections = self._summary_sections()
        return _html_kv_table(title, sections)

    @property
    def per_variable_residuals(self) -> dict[str, float] | None:
        """Per-equation energy-scaled relative residuals for ``vor``, ``div``, ``T``, ``pi``."""
        if (
            self.vor_rel_residual is None
            or self.div_rel_residual is None
            or self.T_rel_residual is None
            or self.pi_rel_residual is None
        ):
            return None
        return {
            "vor": self.vor_rel_residual,
            "div": self.div_rel_residual,
            "T": self.T_rel_residual,
            "pi": self.pi_rel_residual,
        }

    @classmethod
    def _diag_kwargs(
        cls,
        diag: OpenLBMResidualDiagnostics | None,
        residual_norm: ResidualNorm | str | None,
        c_info: OpenLBMSolveInfo | OpenLBMSolveInfoEx | None = None,
    ) -> dict[str, Any]:
        norm_name = (
            residual_norm.name.lower() if isinstance(residual_norm, ResidualNorm) else residual_norm
        )
        if diag is None:
            out: dict[str, Any] = {"residual_norm": norm_name}
            if norm_name == "unscaled" and c_info is not None:
                out["unscaled_rel_residual"] = float(c_info.rel_residual)
                out["unscaled_abs_residual"] = float(c_info.abs_residual)
            return out
        return {
            "unscaled_rel_residual": float(diag.rel_unscaled),
            "unscaled_abs_residual": float(diag.abs_unscaled),
            "vor_rel_residual": float(diag.rel_scaled_vor),
            "div_rel_residual": float(diag.rel_scaled_div),
            "T_rel_residual": float(diag.rel_scaled_T),
            "pi_rel_residual": float(diag.rel_scaled_pi),
            "vor_abs_residual": float(diag.abs_scaled_vor),
            "div_abs_residual": float(diag.abs_scaled_div),
            "T_abs_residual": float(diag.abs_scaled_T),
            "pi_abs_residual": float(diag.abs_scaled_pi),
            "residual_norm": norm_name,
            "scaled_rel_residual": float(diag.rel_scaled),
            "scaled_abs_residual": float(diag.abs_scaled),
        }

    @classmethod
    def from_c(
        cls,
        c_info: OpenLBMSolveInfo,
        diag: OpenLBMResidualDiagnostics | None = None,
        residual_norm: ResidualNorm | str | None = None,
    ) -> SolveInfo:
        return cls(
            converged=bool(c_info.converged),
            iterations=int(c_info.iterations),
            matvecs=int(c_info.matvecs),
            rel_residual=float(c_info.rel_residual),
            abs_residual=float(c_info.abs_residual),
            elapsed_sec=float(c_info.elapsed_sec),
            pinned_converged=None,
            pinned_rel_residual=None,
            pinned_abs_residual=None,
            **cls._diag_kwargs(diag, residual_norm, c_info),
        )

    @classmethod
    def from_c_ex(
        cls,
        c_info: OpenLBMSolveInfoEx,
        diag: OpenLBMResidualDiagnostics | None = None,
        residual_norm: ResidualNorm | str | None = None,
    ) -> SolveInfo:
        return cls(
            converged=bool(c_info.converged),
            iterations=int(c_info.iterations),
            matvecs=int(c_info.matvecs),
            rel_residual=float(c_info.rel_residual),
            abs_residual=float(c_info.abs_residual),
            elapsed_sec=float(c_info.elapsed_sec),
            pinned_converged=bool(c_info.pinned_converged),
            pinned_rel_residual=float(c_info.pinned_rel_residual),
            pinned_abs_residual=float(c_info.pinned_abs_residual),
            **cls._diag_kwargs(diag, residual_norm, c_info),
        )


def _midpoint_sigma_half_tb(sigma: np.ndarray) -> np.ndarray:
    """Return top-to-bottom ascending arithmetic-midpoint half-levels for full sigma."""
    s = np.asarray(sigma, dtype=np.float64)
    s_tb = s[::-1] if (s.size >= 2 and s[0] > s[-1]) else s
    out = np.empty(s_tb.size + 1, dtype=np.float64)
    out[0] = 0.0
    out[-1] = 1.0
    if s_tb.size > 1:
        out[1:-1] = 0.5 * (s_tb[:-1] + s_tb[1:])
    return out


def _compute_legacy_midpoint_vertical_grid(
    sigma: np.ndarray, r_gas: float = 287.05
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute legacy v0.1 arithmetic-midpoint (sigma_half, dsigma, hydro_G, omega_W) in user order.

    Used as a fallback when loading an older v0.1 native library that does not export
    ``openlbm_get_vertical_grid``.
    """
    s = np.asarray(sigma, dtype=np.float64)
    k_lev = int(s.size)
    descending = k_lev >= 2 and s[0] > s[-1]
    s_tb = s[::-1] if descending else s
    sh_tb = _midpoint_sigma_half_tb(s)
    ds_tb = np.diff(sh_tb)

    alpha_tb = np.log(sh_tb[1:] / s_tb)
    beta_tb = np.zeros(k_lev, dtype=np.float64)
    if k_lev > 1:
        beta_tb[1:] = np.log(s_tb[1:] / sh_tb[1:-1])

    g_tb = np.zeros((k_lev, k_lev), dtype=np.float64)
    w_tb = np.zeros((k_lev, k_lev), dtype=np.float64)
    for p in range(k_lev):
        for q in range(p, k_lev):
            if q == p:
                coeff = alpha_tb[p]
            else:
                coeff = alpha_tb[q] + beta_tb[q]
            g_tb[p, q] = r_gas * coeff
            w_tb[q, p] = coeff * (ds_tb[p] / ds_tb[q])

    if descending:
        sigma_half = np.ascontiguousarray(sh_tb[::-1])
        dsigma = np.ascontiguousarray(ds_tb[::-1])
        hydro_g = np.ascontiguousarray(g_tb[::-1, ::-1])
        omega_w = np.ascontiguousarray(w_tb[::-1, ::-1])
    else:
        sigma_half = np.ascontiguousarray(sh_tb)
        dsigma = np.ascontiguousarray(ds_tb)
        hydro_g = np.ascontiguousarray(g_tb)
        omega_w = np.ascontiguousarray(w_tb)
    return sigma_half, dsigma, hydro_g, omega_w


def _parse_vertical_scheme(value: VerticalScheme | int | str) -> VerticalScheme:
    """Parse a VerticalScheme enum, integer code, or case-insensitive name."""
    return _parse_enum(value, VerticalScheme, "vertical_scheme")


def _parse_hdiff_momentum_mode(
    value: HdiffMomentumMode | int | str | bytes,
) -> HdiffMomentumMode:
    """Parse an HdiffMomentumMode enum, integer code, or case-insensitive name."""
    if isinstance(value, HdiffMomentumMode):
        return value
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        mode_key = value.strip().upper()
        if mode_key not in HdiffMomentumMode.__members__:
            valid = ", ".join(m.name.lower() for m in HdiffMomentumMode)
            raise ValueError(f"Unknown hdiff_momentum_mode={value!r}; expected one of: {valid}")
        return HdiffMomentumMode[mode_key]
    if isinstance(value, bool):
        raise ValueError("hdiff_momentum_mode must be a HdiffMomentumMode or str, not bool")
    if isinstance(value, (int, np.integer)):
        try:
            return HdiffMomentumMode(int(value))
        except ValueError as exc:
            raise ValueError(
                f"Invalid hdiff_momentum_mode={value!r}; "
                "expected HdiffMomentumMode.SHIFTED (0), HdiffMomentumMode.LEGACY (1), "
                "or HdiffMomentumMode.HISTORICAL_SHIFTED (2)"
            ) from exc
    raise ValueError(
        f"Invalid hdiff_momentum_mode={value!r}; "
        "expected HdiffMomentumMode.SHIFTED (0), HdiffMomentumMode.LEGACY (1), "
        "or HdiffMomentumMode.HISTORICAL_SHIFTED (2)"
    )


def _parse_grid_sizing_mode(
    value: GridSizingMode | int | str | bytes,
) -> GridSizingMode:
    """Parse a GridSizingMode enum, integer code, or case-insensitive name."""
    if isinstance(value, GridSizingMode):
        return value
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        mode_key = value.strip().upper()
        if mode_key not in GridSizingMode.__members__:
            valid = ", ".join(m.name.lower() for m in GridSizingMode)
            raise ValueError(f"Unknown grid_sizing={value!r}; expected one of: {valid}")
        return GridSizingMode[mode_key]
    if isinstance(value, bool):
        raise ValueError("grid_sizing must be a GridSizingMode or str, not bool")
    if isinstance(value, (int, np.integer)):
        try:
            return GridSizingMode(int(value))
        except ValueError as exc:
            raise ValueError(
                f"Invalid grid_sizing={value!r}; "
                "expected GridSizingMode.SMOOTH (0) or GridSizingMode.LEGACY_POW2 (1)"
            ) from exc
    raise ValueError(
        f"Invalid grid_sizing={value!r}; "
        "expected GridSizingMode.SMOOTH (0) or GridSizingMode.LEGACY_POW2 (1)"
    )


_PHYSICAL_CONSTANT_FIELDS = ("radius", "omega", "gravity", "r_gas", "cp", "p_ref")
_PHYSICAL_CONSTANT_ATTR_PREFIX = "physical_constants_"
_PHYSICAL_CONSTANT_ATTR_KEYS = {
    field: f"{_PHYSICAL_CONSTANT_ATTR_PREFIX}{field}" for field in _PHYSICAL_CONSTANT_FIELDS
}


def _normalize_physical_constants(
    value: Mapping[str, Real | float] | None,
) -> dict[str, float] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("physical_constants requires a complete mapping of six SI values")
    if set(value) != set(_PHYSICAL_CONSTANT_FIELDS):
        raise ValueError(
            "physical_constants must contain exactly radius, omega, gravity, r_gas, cp, and p_ref"
        )
    result = {}
    for key in _PHYSICAL_CONSTANT_FIELDS:
        raw = value[key]
        if isinstance(raw, (bool, np.bool_, np.timedelta64, np.datetime64)) or not isinstance(
            raw, Real
        ):
            raise TypeError(f"physical_constants[{key!r}] must be a real scalar")
        try:
            val = float(raw)
        except OverflowError as exc:
            raise ValueError(f"physical_constants[{key!r}] is not representable") from exc
        if not math.isfinite(val) or (key != "omega" and val <= 0.0):
            condition = "finite" if key == "omega" else "positive and finite"
            raise ValueError(f"physical_constants[{key!r}] must be {condition}")
        result[key] = val
    return result


class DryLBM:
    """Dry Linear Baroclinic Model backed by the C++20 ``libopenlbm.so`` core.

    Parameters
    ----------
    truncation : int, default 21
        Triangular spectral truncation ``T`` (e.g. 21 for T21, 42 for T42).
    nlev : int, default 20
        Number of vertical sigma levels.
    nlat : int, default 0
        Number of Gaussian latitudes, even and ``>= truncation + 1``
        (0 = automatic, chosen according to ``grid_sizing``).
    nlon : int, default 0
        Number of longitudes, 5-smooth (``2^a * 3^b * 5^c``), ``>= 4``, and
        ``>= 2 * truncation + 2`` (0 = automatic, chosen according to
        ``grid_sizing``). Older native libraries without mixed-radix FFT
        support require a power-of-two ``nlon``.
    grid_sizing : GridSizingMode or str, optional
        Automatic default Gaussian grid sizing policy used when ``nlat=0`` or
        ``nlon=0``:

        - ``GridSizingMode.SMOOTH`` (``"smooth"``, default on current native
          libraries): picks the smallest even 5-smooth ``nlon >= 3*T + 1``
          (minimum 8) and smallest even ``nlat >= ceil((3*T + 1) / 2)``
          (e.g. T31 ``48x96``, T63 ``96x192``, T106 ``160x320``,
          T127 ``192x384``; T21 ``32x64``, T42 ``64x128``, and T85
          ``128x256`` are unchanged).
        - ``GridSizingMode.LEGACY_POW2`` (``"legacy_pow2"``): preserves the
          v0.1/v0.2.0 power-of-two ``nlon`` and ``nlat = nlon // 2`` defaults
          (e.g. T31 ``64x128``, T63 ``128x256``) for reproducing earlier
          experiments or matching legacy checkpoints and forcing grids.

        When omitted (``None``), older native libraries lacking
        ``openlbm_get_grid_sizing_mode`` fall back to ``LEGACY_POW2``; an
        explicit ``grid_sizing="smooth"`` / ``GridSizingMode.SMOOTH`` raises
        ``RuntimeError`` on older native libraries rather than silently
        falling back.
    sigma : np.ndarray, optional
        Custom 1D sigma levels in ``(0, 1)`` of length ``nlev``.
    sigma_half : np.ndarray, optional
        Custom 1D half-level sigma interfaces of length ``nlev + 1`` with
        endpoints ``0.0`` and ``1.0`` strictly bracketing every full level.
    vertical_scheme : VerticalScheme or int, default VerticalScheme.SIMMONS_BURRIDGE
        Vertical sigma-coordinate discretization scheme. Fresh models default
        to ``VerticalScheme.SIMMONS_BURRIDGE`` (Simmons & Burridge 1981 Eq. 3.11,
        with exact CCSR/NIES L20 interfaces when ``nlev == 20``); pass
        ``VerticalScheme.LEGACY_MIDPOINT`` to reproduce v0.1 arithmetic-midpoint
        discretization, or ``VerticalScheme.ARAKAWA_SUAREZ`` for Exner-coordinate
        hydrostatic and thermodynamic differencing with the historical centered
        top internal temperature face. Pass exact full and half sigma grids
        for comparisons to historical models. This option changes the vertical
        physical discretization, not the time integrator or other model physics.
    damping_preset : {"default", "experimental_weak_ft"}, default "default"
        Named linear damping and biharmonic diffusion preset. ``"default"``
        preserves OpenLBM's standard 20-day momentum / 15-day thermal / 24-hour
        biharmonic defaults. ``"experimental_weak_ft"`` applies an experimental
        weak free-tropospheric profile via piecewise-linear interpolation in
        damping timescale ``tau(sigma)`` across explicit knots (0.5 d at
        ``sigma <= 0.010``, 1/5/15 d stratospheric ramp, 30 d for
        ``0.059 <= sigma <= 0.650``, 15 d at ``0.74468``, 5 d at ``0.82977``,
        1 d for ``sigma >= 0.899``) with 6-hour (21600 s) biharmonic diffusion;
        it does not claim equivalence with Watanabe & Kimoto (2000, Appendix B).
        Explicit damping arguments override the selected preset.
    hdiff_order : int, optional
        Hyper-diffusion order ``p`` (default 2, i.e. ``nabla^4``). Scalar
        temperature always uses the unshifted power-law form
        ``-nu_T * (n(n+1)/a^2)^p``. Momentum (vorticity and divergence)
        behavior is controlled by ``hdiff_momentum_mode``.
    hdiff_efold_sec : float, optional
        Hyper-diffusion e-folding time [s] at wavenumber ``T`` (``<= 0``
        disables). Scalar temperature damps at ``1 / hdiff_efold_sec`` at
        ``n = T`` for all ``T >= 1``; under the default ``SHIFTED`` momentum
        mode, momentum damps at ``1 / hdiff_efold_sec`` at ``n = T`` for
        ``T >= 2`` and is identically zero at ``T = 1``.
    hdiff_momentum_mode : HdiffMomentumMode or str, default HdiffMomentumMode.SHIFTED
        Momentum (vorticity/divergence) horizontal hyper-diffusion convention:

        - ``HdiffMomentumMode.SHIFTED`` (``"shifted"``, default): subtracts
          the ``n = 1`` solid-body rotation eigenvalue ``(2/a^2)^p``, giving
          ``-nu_m * ((n(n+1)/a^2)^p - (2/a^2)^p)`` for ``n >= 2`` and zero for
          ``n = 0, 1`` (identically zero at ``T = 1``) so the horizontal
          hyper-diffusion contribution conserves global angular momentum
          (other damping such as Rayleigh friction or external forcing can
          still alter angular momentum).
        - ``HdiffMomentumMode.LEGACY`` (``"legacy"``): restores the v0.1
          unshifted power-law form ``-nu * (n(n+1)/a^2)^p`` for vorticity and
          divergence (identical to scalar temperature for all ``n = 1..T``,
          including non-zero ``n = 1`` damping at ``T = 1``).

        - ``HdiffMomentumMode.HISTORICAL_SHIFTED`` (``"historical_shifted"``):
          uses the same shifted numerator as SHIFTED, but normalizes by the
          unshifted scalar truncation rate. In normalized wavenumbers this is
          ``((n(n+1)/N(N+1))**p - (2/N(N+1))**p) / hdiff_efold_sec``
          for n >= 2, and zero for n = 0, 1. The truncation-scale momentum
          damping is slightly weaker than SHIFTED. This selects only a dry
          linear diffusion convention, not historical time integration.

        *Migration policy*: existing configurations that depend on v0.1
        unshifted divergence/vorticity damping (e.g. ``T = 1`` testbeds or
        bit-exact regression baselines) should pass
        ``hdiff_momentum_mode=HdiffMomentumMode.LEGACY`` (or ``"legacy"``).
    rayleigh_vor, rayleigh_div, newtonian_T : np.ndarray, optional
        Custom 1D damping profiles [s^-1] of length ``nlev``.
    pi_damping : float, optional
        Extra ``ln(ps)`` damping [s^-1] for all ``n >= 0``.
    num_threads : int, default 0
        OpenMP thread count scoped to this handle (0 = use the calling thread's
        current OpenMP limit, clamped to ``[1, omp_thread_cap()]``).
    precond_max_bytes : int, optional
        Memory budget in bytes (integer in ``[1, SIZE_MAX]``; ``None`` uses
        the native 1 GiB default) for the persistent single-precision tables
        of the zonal-mean preconditioner that non-resting basic states use
        (level operators, dense ``(D, pi)`` Schur blocks and block-tridiagonal
        tail). When the tables do not fit, the dense blocks cover fewer total
        wavenumbers, and below the size of the remaining tables the solver
        uses the lightweight Thomas block-tridiagonal preconditioner. A smaller
        budget can require more GMRES iterations or prevent convergence within
        the iteration limit: always check the reported convergence and residual.

        This cap does **not** bound the baseline Thomas block-tridiagonal
        tables (``btd_lu_``, ``btd_piv_``, ``btd_sub_``, ``btd_sup_``),
        gravity-wave/IMEX matrices (``gw_mat_``, ``imex_lu_``, ``imex_piv_``),
        persistent or transient per-thread workspaces and peak
        build/apply/transform/preconditioner scratch (``ws_``,
        ``precond_ws_pool_``, ``TeamScratchLease``), transient candidate
        operators allocated during transactional rebuilds, grid or basic-state
        buffers, or the GMRES basis vectors (which have a separate 640 MiB
        cap).
    transient_only : bool, default False
        Explicitly disable steady solvers and preconditioner tables for models
        used only for time integration and operator evaluation. Ordinary models
        initialize these tables lazily; both modes have the same physical operator
        and RK4/IMEX trajectories. This is a runtime policy, not a total memory cap
        or persisted state option. Pass it explicitly when reopening saved state.
        Older native libraries without the additive constructor are not supported.
    physical_constants : mapping of str to real, optional
        Complete explicit SI constants: radius (m), omega (rad/s),
        gravity (m/s²), r_gas and cp (J/kg/K), p_ref (Pa).
        All values must be finite, and all except omega strictly
        positive. Omit to use native constructor defaults. The resolved
        values can be retrieved via get_physical_config(). Basic-state
        files do not persist all physical constants; supply the same
        constants when reloading.
    """

    def __init__(
        self,
        truncation: int = 21,
        nlev: int = 20,
        *,
        nlat: int = 0,
        nlon: int = 0,
        grid_sizing: GridSizingMode | str | None = None,
        sigma: np.ndarray | None = None,
        sigma_half: np.ndarray | None = None,
        vertical_scheme: VerticalScheme | int | str = VerticalScheme.SIMMONS_BURRIDGE,
        damping_preset: str = "default",
        hdiff_order: int | None = None,
        hdiff_efold_sec: float | None = None,
        hdiff_momentum_mode: HdiffMomentumMode | str = HdiffMomentumMode.SHIFTED,
        rayleigh_vor: np.ndarray | None = None,
        rayleigh_div: np.ndarray | None = None,
        newtonian_T: np.ndarray | None = None,
        pi_damping: float | None = None,
        num_threads: int = 0,
        precond_max_bytes: int | None = None,
        transient_only: bool = False,
        physical_constants: Mapping[str, Real] | None = None,
        lib_path: str | Path | None = None,
    ) -> None:
        grid_sizing_explicit = grid_sizing is not None
        grid_sizing_enum = (
            _parse_grid_sizing_mode(grid_sizing)
            if grid_sizing is not None
            else GridSizingMode.SMOOTH
        )
        truncation, nlev, nlat, nlon = _validate_dimensions(
            truncation, nlev, nlat, nlon, grid_sizing=grid_sizing_enum
        )
        num_threads = _validate_c_int(num_threads, "num_threads", min_value=0, max_value=_INT32_MAX)
        physical = _normalize_physical_constants(physical_constants)
        if hdiff_order is not None:
            hdiff_order = _validate_c_int(
                hdiff_order, "hdiff_order", min_value=0, max_value=_INT32_MAX
            )
        self._transient_only = _parse_transient_only(transient_only)
        pm_val: int | None = None
        if precond_max_bytes is not None:
            pm_val = _require_int(precond_max_bytes, "precond_max_bytes")
            if pm_val < 1 or pm_val > _SIZE_T_MAX:
                raise ValueError(
                    f"precond_max_bytes must be a positive integer in [1, {_SIZE_T_MAX}], got {pm_val}"  # noqa: E501
                )
        if not isinstance(damping_preset, str):
            raise ValueError(
                f"Unknown damping_preset {damping_preset!r}; "
                "expected 'default' or 'experimental_weak_ft'"
            )
        preset = damping_preset.lower()
        if preset not in ("default", "experimental_weak_ft"):
            raise ValueError(
                f"Unknown damping_preset {damping_preset!r}; "
                "expected 'default' or 'experimental_weak_ft'"
            )

        hdiff_mom_enum = _parse_hdiff_momentum_mode(hdiff_momentum_mode)

        self._core: OpenLBMLib = get_lib(lib_path)
        self._lib = self._core.lib
        self._handle: int | None = None
        self._native_keeps_global_mean_cache: tuple[tuple[object, object], bool] | None = None

        vscheme_enum = _parse_vertical_scheme(vertical_scheme)

        use_v2 = self._core.has_config_v2
        if self._transient_only:
            _require_transient_only_native(self._core)
        has_hdiff_mode = self._core.has_hdiff_momentum_mode
        has_grid_sizing_mode = self._core.has_grid_sizing_mode
        if not has_grid_sizing_mode:
            if grid_sizing_explicit and grid_sizing_enum == GridSizingMode.SMOOTH:
                raise RuntimeError(
                    "The loaded native OpenLBM library does not export "
                    "'openlbm_get_grid_sizing_mode' (required for "
                    "grid_sizing='smooth'); rebuild or upgrade libopenlbm, "
                    "or pass grid_sizing=GridSizingMode.LEGACY_POW2."
                )
            grid_sizing_enum = GridSizingMode.LEGACY_POW2
            if not grid_sizing_explicit and (nlat == 0 or nlon == 0):
                truncation, nlev, nlat, nlon = _validate_dimensions(
                    truncation, nlev, nlat, nlon, grid_sizing=grid_sizing_enum
                )
        cfg: OpenLBMConfig | OpenLBMConfigV2
        if not use_v2:
            if sigma_half is not None:
                raise RuntimeError(
                    "The loaded native OpenLBM library does not export openlbm_create_v2 "
                    "(required for custom sigma_half); rebuild or upgrade libopenlbm."
                )
            if vscheme_enum != VerticalScheme.LEGACY_MIDPOINT:
                raise RuntimeError(
                    "The loaded native OpenLBM library does not export openlbm_create_v2 "
                    f"(required for VerticalScheme.{vscheme_enum.name}); rebuild or upgrade "
                    "libopenlbm, or pass vertical_scheme=VerticalScheme.LEGACY_MIDPOINT."
                )
            if hdiff_mom_enum != HdiffMomentumMode.LEGACY:
                raise RuntimeError(
                    f"hdiff_momentum_mode={hdiff_mom_enum.name.lower()!r} requires a native "
                    "openlbm library exporting "
                    "'openlbm_default_config_v2', 'openlbm_create_v2', and "
                    "'openlbm_get_hdiff_momentum_mode'; rebuild or upgrade libopenlbm, "
                    "or pass hdiff_momentum_mode=HdiffMomentumMode.LEGACY."
                )
            cfg = OpenLBMConfig()
            self._lib.openlbm_default_config(ctypes.byref(cfg), int(truncation), int(nlev))
        else:
            if not has_hdiff_mode and hdiff_mom_enum != HdiffMomentumMode.LEGACY:
                raise RuntimeError(
                    "The loaded native OpenLBM library does not export "
                    "'openlbm_get_hdiff_momentum_mode' (required for "
                    f"hdiff_momentum_mode={hdiff_mom_enum.name.lower()!r}); "
                    "rebuild or upgrade libopenlbm, "
                    "or pass hdiff_momentum_mode=HdiffMomentumMode.LEGACY."
                )
            cfg = OpenLBMConfigV2()
            if not has_hdiff_mode:
                v2_struct_size = OPENLBM_CONFIG_V2_PRE_HDIFF_SIZE
            elif not has_grid_sizing_mode:
                v2_struct_size = OPENLBM_CONFIG_V2_PRE_GRID_SIZING_SIZE
            else:
                v2_struct_size = ctypes.sizeof(cfg)
            rc = self._lib.openlbm_default_config_v2(
                ctypes.byref(cfg), v2_struct_size, int(truncation), int(nlev)
            )
            if rc != 0:
                raw = self._lib.openlbm_last_error(None)
                detail = raw.decode("utf-8", errors="replace") if raw else ""
                raise RuntimeError(f"openlbm_default_config_v2 failed: {detail}")
        # Compare explicit values with the actual native defaults before
        # overwriting them so NetCDF4/xarray exports persist custom constants
        # only when non-default and GRIB2 warns only when custom constants
        # would be dropped.
        self._has_custom_physical_constants = physical is not None and any(
            value != float(getattr(cfg, key)) for key, value in physical.items()
        )
        if physical is not None:
            for key, value in physical.items():
                setattr(cfg, key, value)
        if nlat > 0:
            cfg.nlat = int(nlat)
        if nlon > 0:
            cfg.nlon = int(nlon)

        # Keep numpy buffers alive during openlbm_create
        _keep = []
        sigma_arr: np.ndarray | None = None
        sigma_ptr = _DOUBLE_P()
        if sigma is not None:
            sigma_arr, sigma_ptr = _as_c_double(sigma, (nlev,), "sigma")
            _keep.append(sigma_arr)
            cfg.sigma = sigma_ptr
        if use_v2:
            assert isinstance(cfg, OpenLBMConfigV2)  # noqa: S101
            if sigma_half is not None:
                sh_arr, p = _as_c_double(sigma_half, (nlev + 1,), "sigma_half")
                assert sh_arr is not None  # noqa: S101
                diffs = np.diff(sh_arr)
                if not (np.all(diffs > 0.0) or np.all(diffs < 0.0)):
                    raise ValueError("sigma_half must be strictly monotonic")
                sh_tb = sh_arr[::-1] if sh_arr[0] > sh_arr[-1] else sh_arr
                if abs(float(sh_tb[0]) - 0.0) > 1e-12 or abs(float(sh_tb[-1]) - 1.0) > 1e-12:
                    raise ValueError("sigma_half endpoints must be 0.0 and 1.0")
                if sigma_arr is not None:
                    s_tb = (
                        sigma_arr[::-1]
                        if (nlev >= 2 and sigma_arr[0] > sigma_arr[-1])
                        else sigma_arr
                    )
                    if not np.all((sh_tb[:-1] < s_tb) & (s_tb < sh_tb[1:])):
                        raise ValueError("sigma_half must strictly bracket every full sigma level")
                _keep.append(sh_arr)
                cfg.sigma_half = p
            cfg.vertical_scheme = int(vscheme_enum)

        preset_profiles: dict[str, np.ndarray] | None = None
        if preset == "experimental_weak_ft":
            preset_fn = self._core.get_experimental_weak_ft_damping_profiles_fn()
            if preset_fn is None:
                raise RuntimeError(
                    "damping_preset='experimental_weak_ft' requires a libopenlbm.so "
                    "exporting 'openlbm_experimental_weak_ft_damping_profiles'; "
                    "rebuild the native library (e.g. `make`) or use damping_preset='default'"
                )
            p_r_vor = np.empty(int(nlev), dtype=np.float64)
            p_r_div = np.empty(int(nlev), dtype=np.float64)
            p_n_T = np.empty(int(nlev), dtype=np.float64)
            p_hdiff = ctypes.c_double(0.0)
            rc = preset_fn(
                int(nlev),
                sigma_ptr,
                p_r_vor.ctypes.data_as(_DOUBLE_P),
                p_r_div.ctypes.data_as(_DOUBLE_P),
                p_n_T.ctypes.data_as(_DOUBLE_P),
                ctypes.byref(p_hdiff),
            )
            if rc != 0:
                raise ValueError(
                    f"Failed to build experimental_weak_ft damping profiles for nlev={nlev}"
                )
            _keep.extend([p_r_vor, p_r_div, p_n_T])
            cfg.rayleigh_vor = p_r_vor.ctypes.data_as(_DOUBLE_P)
            cfg.rayleigh_div = p_r_div.ctypes.data_as(_DOUBLE_P)
            cfg.newtonian_T = p_n_T.ctypes.data_as(_DOUBLE_P)
            cfg.hdiff_efold_sec = p_hdiff.value
            preset_profiles = {
                "rayleigh_vor": p_r_vor.copy(),
                "rayleigh_div": p_r_div.copy(),
                "newtonian_T": p_n_T.copy(),
            }
        if hdiff_order is not None:
            cfg.hdiff_order = int(hdiff_order)
        if hdiff_efold_sec is not None:
            val = float(hdiff_efold_sec)
            if not math.isfinite(val):
                raise ValueError(f"hdiff_efold_sec must be finite, got {hdiff_efold_sec!r}")
            cfg.hdiff_efold_sec = val
        if rayleigh_vor is not None:
            a, p = _as_c_double(rayleigh_vor, (nlev,), "rayleigh_vor")
            if a is not None and not np.all(np.isfinite(a) & (a >= 0.0)):
                raise ValueError("rayleigh_vor must contain only finite values >= 0")
            _keep.append(a)
            cfg.rayleigh_vor = p
        if rayleigh_div is not None:
            a, p = _as_c_double(rayleigh_div, (nlev,), "rayleigh_div")
            if a is not None and not np.all(np.isfinite(a) & (a >= 0.0)):
                raise ValueError("rayleigh_div must contain only finite values >= 0")
            _keep.append(a)
            cfg.rayleigh_div = p
        if newtonian_T is not None:
            a, p = _as_c_double(newtonian_T, (nlev,), "newtonian_T")
            if a is not None and not np.all(np.isfinite(a) & (a >= 0.0)):
                raise ValueError("newtonian_T must contain only finite values >= 0")
            _keep.append(a)
            cfg.newtonian_T = p
        if pi_damping is not None:
            val = float(pi_damping)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"pi_damping must be finite and >= 0, got {pi_damping!r}")
            cfg.pi_damping = val
        cfg.num_threads = int(num_threads)
        if use_v2:
            assert isinstance(cfg, OpenLBMConfigV2)  # noqa: S101
            if has_hdiff_mode:
                cfg.hdiff_momentum_mode = int(hdiff_mom_enum)
            if has_hdiff_mode and has_grid_sizing_mode:
                cfg.grid_sizing_mode = int(grid_sizing_enum)
            create_v2 = (
                self._lib.openlbm_create_v2_transient
                if self._transient_only
                else self._lib.openlbm_create_v2
            )
            handle = create_v2(ctypes.byref(cfg))
        else:
            assert isinstance(cfg, OpenLBMConfig)  # noqa: S101
            handle = self._lib.openlbm_create(ctypes.byref(cfg))
        if not handle:
            raw = self._lib.openlbm_last_error(None)
            detail = raw.decode("utf-8", errors="replace") if raw else ""
            if sigma_half is not None and "sigma_half" in detail:
                raise ValueError(f"Invalid sigma_half configuration: {detail}")
            msg = f"openlbm_create failed for T{truncation}L{nlev} (nlat={nlat}, nlon={nlon})"
            if detail:
                msg = f"{msg}: {detail}"
            if (
                hdiff_mom_enum == HdiffMomentumMode.HISTORICAL_SHIFTED
                and "hdiff_momentum_mode" in detail
            ):
                msg += "; rebuild or upgrade libopenlbm for historical_shifted support"
            raise RuntimeError(msg)
        self._handle = handle
        if pm_val is not None:
            try:
                self._check(self._core.set_precond_max_bytes(self._handle, pm_val))
            except Exception:
                self.close()
                raise

        self.truncation = int(self._lib.openlbm_get_truncation(self._handle))
        self.nlat = int(self._lib.openlbm_get_nlat(self._handle))
        self.nlon = int(self._lib.openlbm_get_nlon(self._handle))
        self.nlev = int(self._lib.openlbm_get_nlev(self._handle))
        self.nmodes = int(self._lib.openlbm_get_nmodes(self._handle))
        self.state_size = int(self._lib.openlbm_get_state_size(self._handle))
        if self._core.has_is_grid_quadratic:
            self.is_quadratic_grid = bool(self._lib.openlbm_is_grid_quadratic(self._handle))
        else:
            self.is_quadratic_grid = _is_quadratic_grid(self.truncation, self.nlat, self.nlon)
        self._requested_num_threads: int = int(num_threads)
        self.spectral_truncate: bool = False
        if self._core.has_hdiff_momentum_mode:
            native_mode = int(self._lib.openlbm_get_hdiff_momentum_mode(self._handle))
            if hdiff_mom_enum == HdiffMomentumMode.HISTORICAL_SHIFTED and native_mode != int(
                hdiff_mom_enum
            ):
                self.close()
                raise RuntimeError(
                    "native library did not select historical_shifted; "
                    "rebuild or upgrade libopenlbm"
                )
            self.hdiff_momentum_mode = HdiffMomentumMode(native_mode)
        else:
            self.hdiff_momentum_mode = hdiff_mom_enum
        if self._core.has_grid_sizing_mode:
            self.grid_sizing_mode = GridSizingMode(
                int(self._lib.openlbm_get_grid_sizing_mode(self._handle))
            )
        else:
            self.grid_sizing_mode = GridSizingMode.LEGACY_POW2
        self.vertical_scheme = vscheme_enum
        self.damping_preset = preset
        self.hdiff_order = int(cfg.hdiff_order)
        self.hdiff_efold_sec = float(cfg.hdiff_efold_sec)
        self.pi_damping = float(cfg.pi_damping)
        # Resolved scalar values passed to the successful native constructor.
        # Active damping arrays and geometry have their own native getters.
        resolved = {key: float(getattr(cfg, key)) for key in _PHYSICAL_CONSTANT_FIELDS}
        self._resolved_physical_config = MappingProxyType(
            {
                "schema_version": 1,
                **resolved,
                "hdiff_order": int(cfg.hdiff_order),
                "hdiff_efold_sec": float(cfg.hdiff_efold_sec),
                "hdiff_momentum_mode": int(self.hdiff_momentum_mode),
                "pi_damping": float(cfg.pi_damping),
                "vertical_scheme": int(self.vertical_scheme),
                "transient_only": self._transient_only,
            }
        )
        self._basic_state_revision = 0

        if not self.is_quadratic_grid:
            min_nlat, min_nlon = _min_quadratic_grid(self.truncation)
            warnings.warn(
                f"Configured grid ({self.nlat}, {self.nlon}) for truncation T{self.truncation} "
                f"is below the quadratic dealiasing bound (2*nlat >= 3*T+1, nlon >= 3*T+1); "
                f"minimum quadratic Gaussian grid is ({min_nlat}, {min_nlon}). "
                f"Non-quadratic grids may introduce aliasing errors.",
                UserWarning,
                stacklevel=2,
            )

        self.lat = np.empty(self.nlat, dtype=np.float64)
        self.lon = np.empty(self.nlon, dtype=np.float64)
        self.gauss_weights = np.empty(self.nlat, dtype=np.float64)
        self.sigma = np.empty(self.nlev, dtype=np.float64)
        self._check(
            self._lib.openlbm_get_grid(
                self._handle,
                self.lat.ctypes.data_as(_DOUBLE_P),
                self.lon.ctypes.data_as(_DOUBLE_P),
                self.gauss_weights.ctypes.data_as(_DOUBLE_P),
                self.sigma.ctypes.data_as(_DOUBLE_P),
            )
        )

        supplied_custom_profiles = any(
            arr is not None for arr in (rayleigh_vor, rayleigh_div, newtonian_T)
        )
        if supplied_custom_profiles:
            expected_profiles = (
                preset_profiles
                if preset_profiles is not None
                else _default_damping_profiles(self.sigma)
            )
            active_profiles = self.get_damping_profiles()
            self._has_custom_damping_profiles = any(
                not np.allclose(
                    active_profiles[name], expected_profiles[name], rtol=1e-12, atol=1e-15
                )
                for name in DAMPING_PROFILE_NAMES
            )
        else:
            self._has_custom_damping_profiles = False

        if self._core.has_vertical_grid:
            self.sigma_half = np.empty(self.nlev + 1, dtype=np.float64)
            self.dsigma = np.empty(self.nlev, dtype=np.float64)
            self.hydro_G = np.empty((self.nlev, self.nlev), dtype=np.float64)
            self.omega_W = np.empty((self.nlev, self.nlev), dtype=np.float64)
            self._check(
                self._lib.openlbm_get_vertical_grid(
                    self._handle,
                    self.sigma_half.ctypes.data_as(_DOUBLE_P),
                    self.dsigma.ctypes.data_as(_DOUBLE_P),
                    self.hydro_G.ctypes.data_as(_DOUBLE_P),
                    self.omega_W.ctypes.data_as(_DOUBLE_P),
                )
            )
        else:
            self.sigma_half, self.dsigma, self.hydro_G, self.omega_W = (
                _compute_legacy_midpoint_vertical_grid(self.sigma)
            )

    def _require_handle(self) -> int:
        if not self._handle:
            raise RuntimeError("DryLBM handle is closed")
        return self._handle

    def _ensure_progress_contract(
        self,
        expected_handle: int,
        expected_revision: int,
        *,
        operation: str,
    ) -> int:
        """Verify model lifecycle and basic-state revision after a progress callback.

        Raises :class:`RuntimeError` before continuing native work if a user
        ``progress`` callback closed the model, replaced its native handle, or
        mutated its basic state while ``operation`` was running.
        """
        current_handle = self._handle
        if not current_handle:
            raise RuntimeError(
                f"DryLBM handle was closed by progress callback during {operation}; "
                "aborting before further native work"
            )
        if current_handle != expected_handle:
            raise RuntimeError(
                f"DryLBM native handle changed during progress callback in {operation}; "
                "aborting before further native work"
            )
        if self._basic_state_revision != expected_revision:
            raise RuntimeError(
                f"DryLBM basic state was modified by progress callback during {operation} "
                f"(revision {expected_revision} -> {self._basic_state_revision}); "
                "aborting before further native work"
            )
        return current_handle

    def _check(self, rc: int) -> None:
        if rc != 0:
            msg = ""
            if self._handle:
                raw = self._lib.openlbm_last_error(self._handle)
                if raw:
                    msg = raw.decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenLBM C API error (code={rc}): {msg}")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.openlbm_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> DryLBM:  # noqa: PYI034
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def __repr__(self) -> str:
        truncation = getattr(self, "truncation", None)
        nlev = getattr(self, "nlev", None)
        vscheme = getattr(self, "vertical_scheme", None)
        vscheme_val = vscheme.name.lower() if isinstance(vscheme, VerticalScheme) else vscheme
        hdiff_mode = getattr(self, "hdiff_momentum_mode", None)
        hdiff_val = (
            hdiff_mode.name.lower() if isinstance(hdiff_mode, HdiffMomentumMode) else hdiff_mode
        )
        closed = getattr(self, "_handle", None) is None
        return (
            f"{type(self).__name__}("
            f"truncation={truncation!r}, "
            f"nlev={nlev!r}, "
            f"vertical_scheme={vscheme_val!r}, "
            f"hdiff_momentum_mode={hdiff_val!r}, "
            f"closed={closed!r})"
        )

    def _summary_sections(self) -> tuple[str, list[tuple[str, list[tuple[str, str]]]]]:
        truncation = getattr(self, "truncation", None)
        nlev = getattr(self, "nlev", None)
        nlat = getattr(self, "nlat", None)
        nlon = getattr(self, "nlon", None)
        nmodes = getattr(self, "nmodes", None)
        state_size = getattr(self, "state_size", None)
        vscheme = getattr(self, "vertical_scheme", None)
        vscheme_val = vscheme.name.lower() if isinstance(vscheme, VerticalScheme) else vscheme
        hdiff_mode = getattr(self, "hdiff_momentum_mode", None)
        hdiff_val = (
            hdiff_mode.name.lower() if isinstance(hdiff_mode, HdiffMomentumMode) else hdiff_mode
        )
        damping_preset = getattr(self, "damping_preset", None)
        transient_only = getattr(self, "_transient_only", False)
        closed = getattr(self, "_handle", None) is None
        mem_bytes: int | None = None
        if not closed:
            try:
                mem_bytes = self.memory_bytes
            except RuntimeError:
                mem_bytes = None

        spec_label = (
            f"T{truncation}L{nlev}"
            if truncation is not None and nlev is not None
            else "uninitialized"
        )
        status_label = "closed" if closed else "open"
        title = f"{type(self).__name__} ({spec_label}, {status_label})"

        grid_items: list[tuple[str, str]] = [
            ("truncation", str(truncation)),
            ("nlev", str(nlev)),
            ("nlat", str(nlat)),
            ("nlon", str(nlon)),
        ]
        if nmodes is not None:
            grid_items.append(("nmodes", str(nmodes)))
        if state_size is not None:
            grid_items.append(("state_size", str(state_size)))

        config_items: list[tuple[str, str]] = [
            ("vertical_scheme", str(vscheme_val)),
            ("hdiff_momentum_mode", str(hdiff_val)),
            ("damping_preset", str(damping_preset)),
            ("transient_only", str(bool(transient_only))),
        ]

        mem_str = (
            f"{mem_bytes / (1024**2):.2f} MB ({mem_bytes:,} bytes)"
            if mem_bytes is not None
            else "n/a (closed)"
        )
        resource_items: list[tuple[str, str]] = [
            ("status", status_label),
            ("memory_bytes", mem_str),
        ]
        return title, [
            ("Grid", grid_items),
            ("Configuration", config_items),
            ("Resources", resource_items),
        ]

    def summary(self) -> str:
        """Return a compact, grouped multi-line summary of model geometry and configuration."""
        title, sections = self._summary_sections()
        lines = [title]
        for section_title, items in sections:
            if not items:
                continue
            lines.append(f"  {section_title}:")
            for key, val in items:
                lines.append(f"    {key}: {val}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def _repr_html_(self) -> str:
        title, sections = self._summary_sections()
        return _html_kv_table(title, sections)

    @property
    def transient_only(self) -> bool:
        """Whether this model explicitly prohibits steady solves and preconditioning."""
        return getattr(self, "_transient_only", False)

    @property
    def memory_bytes(self) -> int:
        return int(self._lib.openlbm_memory_bytes(self._require_handle()))

    @property
    def num_threads(self) -> int:
        """Effective clamped OpenMP thread count for the current calling thread.

        When the native library exports ``openlbm_get_num_threads``, queries the
        handle dynamically so handles created with ``num_threads=0`` (automatic
        OpenMP budget) reflect the calling thread's current OpenMP thread limit
        (clamped to ``[1, omp_thread_cap()]``). On older native libraries lacking
        ``openlbm_get_num_threads``, falls back to the requested ``num_threads``
        value passed to ``DryLBM(...)``.
        """
        h = self._require_handle()
        if self._core.has_get_num_threads:
            return int(self._lib.openlbm_get_num_threads(h))
        return self._requested_num_threads

    @property
    def version(self) -> str:
        return self._lib.openlbm_version().decode("utf-8")

    def get_physical_config(self) -> dict[str, int | float | bool]:
        """Return a detached copy of resolved successful construction values.

        Physical constants and scalar damping settings come from the exact
        native constructor configuration after explicit overrides; the
        selected horizontal mode is queried directly where supported.
        This is not the complete active basic-state, damping or geometry
        manifest. Use the separate array getters for those values.
        """
        self._require_handle()
        return dict(self._resolved_physical_config)

    @property
    def basic_state_revision(self) -> int:
        """Generation of successful basic-state changes through this Python API.

        Construction starts at zero. Each successful rest/grid/projection
        update advances once, including setting the same values again; a
        failed update or read-only operation does not advance. Direct
        mutation of a private native handle is outside this contract.
        """
        self._require_handle()
        return self._basic_state_revision

    def _read_native_geometry(self) -> dict[str, np.ndarray]:
        """Independent exact geometry readback for fixed-history integration."""
        h = self._require_handle()
        if not self._core.has_vertical_grid or not self._core.has_hdiff_momentum_mode:
            raise NotImplementedError(
                "historical dry geometry requires current native grid getters"
            )
        names = ("truncation", "nlev", "nlat", "nlon", "nmodes", "state_size")
        native = tuple(int(getattr(self._lib, f"openlbm_get_{key}")(h)) for key in names)
        # Never size native output buffers from mutable public Python caches.
        if any(
            not isinstance(getattr(self, key), int)
            or isinstance(getattr(self, key), bool)
            or getattr(self, key) != value
            for key, value in zip(names, native, strict=True)
        ):
            raise ValueError("cached model dimensions differ from actual native geometry")
        _, k, y, x, _, _ = native
        actual = {
            "lat": np.empty(y, dtype=np.float64),
            "lon": np.empty(x, dtype=np.float64),
            "gauss_weights": np.empty(y, dtype=np.float64),
            "sigma": np.empty(k, dtype=np.float64),
            "sigma_half": np.empty(k + 1, dtype=np.float64),
            "dsigma": np.empty(k, dtype=np.float64),
            "hydro_G": np.empty((k, k), dtype=np.float64),
            "omega_W": np.empty((k, k), dtype=np.float64),
        }

        def ptr(key):
            return actual[key].ctypes.data_as(_DOUBLE_P)

        self._check(
            self._lib.openlbm_get_grid(
                h, *(ptr(key) for key in ("lat", "lon", "gauss_weights", "sigma"))
            )
        )
        self._check(
            self._lib.openlbm_get_vertical_grid(
                h, *(ptr(key) for key in ("sigma_half", "dsigma", "hydro_G", "omega_W"))
            )
        )
        if (
            int(self._lib.openlbm_get_hdiff_momentum_mode(h))
            != self._resolved_physical_config["hdiff_momentum_mode"]
        ):
            raise ValueError("resolved momentum mode differs from actual native mode")
        return actual

    def get_damping_profiles(self) -> dict[str, np.ndarray]:
        """Return active 1D damping profiles [s^-1] of length ``nlev``."""
        h = self._require_handle()
        r_vor = np.empty(self.nlev, dtype=np.float64)
        r_div = np.empty(self.nlev, dtype=np.float64)
        n_T = np.empty(self.nlev, dtype=np.float64)
        self._check(
            self._lib.openlbm_get_damping_profiles(
                h,
                r_vor.ctypes.data_as(_DOUBLE_P),
                r_div.ctypes.data_as(_DOUBLE_P),
                n_T.ctypes.data_as(_DOUBLE_P),
            )
        )
        return {"rayleigh_vor": r_vor, "rayleigh_div": r_div, "newtonian_T": n_T}

    # ------------------------------------------------------------------
    # Basic state
    # ------------------------------------------------------------------

    def set_basic_state_rest(
        self,
        T0_profile: np.ndarray | None = None,
        ps0: float = 0.0,
    ) -> None:
        h = self._require_handle()
        _t_arr, t_ptr = _as_c_double(T0_profile, (self.nlev,), "T0_profile")
        self._check(self._lib.openlbm_set_basic_state_rest(h, t_ptr, float(ps0)))
        self.spectral_truncate = False
        self._basic_state_revision += 1

    def set_basic_state(
        self,
        u: np.ndarray | None = None,
        v: np.ndarray | None = None,
        T: np.ndarray | None = None,
        ps: np.ndarray | None = None,
        *,
        spectral_truncate: bool = False,
        warn_subtruncation: bool = True,
    ) -> None:
        h = self._require_handle()
        shape3 = (self.nlev, self.nlat, self.nlon)
        shape2 = (self.nlat, self.nlon)
        u_a, u_p = _as_c_double(u, shape3, "u")
        v_a, v_p = _as_c_double(v, shape3, "v")
        t_a, t_p = _as_c_double(T, shape3, "T")
        ps_a, ps_p = _as_c_double(ps, shape2, "ps")
        if spectral_truncate:
            self._require_set_basic_state_grid_ex()
            self._check(self._lib.openlbm_set_basic_state_grid_ex(h, u_p, v_p, t_p, ps_p, 1))
            self.spectral_truncate = True
            self._basic_state_revision += 1
            return
        if warn_subtruncation and (
            u_a is not None or v_a is not None or t_a is not None or ps_a is not None
        ):
            if self._core.has_staged_basic_state_grid_checked:
                residuals_arr = (ctypes.c_double * 4)()
                exceeded = ctypes.c_int(0)
                staged = ctypes.c_void_p()
                try:
                    self._check(
                        self._lib.openlbm_prepare_basic_state_grid_checked(
                            h,
                            u_p,
                            v_p,
                            t_p,
                            ps_p,
                            1e-6,
                            residuals_arr,
                            ctypes.byref(exceeded),
                            ctypes.byref(staged),
                        )
                    )
                    if exceeded.value != 0:
                        residuals: list[str] = []
                        if u_a is not None:
                            residuals.append(f"u={float(residuals_arr[0]):.3e}")
                        if v_a is not None:
                            residuals.append(f"v={float(residuals_arr[1]):.3e}")
                        if t_a is not None:
                            residuals.append(f"T={float(residuals_arr[2]):.3e}")
                        if ps_a is not None:
                            residuals.append(f"ps={float(residuals_arr[3]):.3e}")
                        warnings.warn(
                            f"Basic state contains significant sub-truncation power beyond T{self.truncation} "  # noqa: E501
                            f"(relative L2 difference: {', '.join(residuals)}). "
                            f"Pass spectral_truncate=True to set_basic_state() or call truncate_basic_state() "  # noqa: E501
                            f"to project the basic state onto truncation T{self.truncation}.",
                            UserWarning,
                            stacklevel=2,
                        )
                        self._check(self._lib.openlbm_commit_prepared_basic_state(h, staged))
                finally:
                    if staged.value:
                        self._lib.openlbm_free_prepared_basic_state(staged)
                self.spectral_truncate = False
                self._basic_state_revision += 1
                return

            if self._core.has_set_basic_state_grid_checked:
                residuals_arr = (ctypes.c_double * 4)()
                exceeded = ctypes.c_int(0)
                self._check(
                    self._lib.openlbm_set_basic_state_grid_checked(
                        h,
                        u_p,
                        v_p,
                        t_p,
                        ps_p,
                        1e-6,
                        1,
                        residuals_arr,
                        ctypes.byref(exceeded),
                    )
                )
                if exceeded.value != 0:
                    residuals = []
                    if u_a is not None:
                        residuals.append(f"u={float(residuals_arr[0]):.3e}")
                    if v_a is not None:
                        residuals.append(f"v={float(residuals_arr[1]):.3e}")
                    if t_a is not None:
                        residuals.append(f"T={float(residuals_arr[2]):.3e}")
                    if ps_a is not None:
                        residuals.append(f"ps={float(residuals_arr[3]):.3e}")
                    warnings.warn(
                        f"Basic state contains significant sub-truncation power beyond T{self.truncation} "  # noqa: E501
                        f"(relative L2 difference: {', '.join(residuals)}). "
                        f"Pass spectral_truncate=True to set_basic_state() or call truncate_basic_state() "  # noqa: E501
                        f"to project the basic state onto truncation T{self.truncation}.",
                        UserWarning,
                        stacklevel=2,
                    )
                    if self._core.has_set_basic_state_grid_ex:
                        self._check(
                            self._lib.openlbm_set_basic_state_grid_ex(h, u_p, v_p, t_p, ps_p, 0)
                        )
                    else:
                        self._check(self._lib.openlbm_set_basic_state_grid(h, u_p, v_p, t_p, ps_p))
                self.spectral_truncate = False
                self._basic_state_revision += 1
                return

            inputs_valid = (
                (u_a is None or bool(np.all(np.isfinite(u_a))))
                and (v_a is None or bool(np.all(np.isfinite(v_a))))
                and (t_a is None or bool(np.all(np.isfinite(t_a))))
                and (ps_a is None or bool(np.all(np.isfinite(ps_a) & (ps_a > 0.0))))
            )
            if inputs_valid:
                rel_u = 0.0
                rel_v = 0.0
                rel_T = 0.0
                rel_ps = 0.0
                try:
                    if u_a is not None or v_a is not None:
                        u_raw = u_a if u_a is not None else np.zeros(shape3, dtype=np.float64)
                        v_raw = v_a if v_a is not None else np.zeros(shape3, dtype=np.float64)
                        vor_s, div_s = self.uv_to_vordiv(u_raw, v_raw)
                        u_trunc, v_trunc = self.vordiv_to_uv(vor_s, div_s)
                        u_norm = float(np.linalg.norm(u_raw))
                        v_norm = float(np.linalg.norm(v_raw))
                        u_trunc -= u_raw
                        v_trunc -= v_raw
                        rel_u = float(np.linalg.norm(u_trunc)) / u_norm if u_norm > 0.0 else 0.0
                        rel_v = float(np.linalg.norm(v_trunc)) / v_norm if v_norm > 0.0 else 0.0
                    if t_a is not None:
                        t_mean = np.mean(t_a, axis=(1, 2), keepdims=True)
                        t_anom = t_a - t_mean
                        t_norm = float(np.linalg.norm(t_a))
                        t_anom_norm = float(np.linalg.norm(t_anom))
                        if t_anom_norm > 1e-12 * max(t_norm, 1.0):
                            t_trunc = self.spec_to_grid_3d(self.grid_to_spec_3d(t_anom))
                            t_trunc -= t_anom
                            rel_T = float(np.linalg.norm(t_trunc)) / t_anom_norm
                    if ps_a is not None:
                        log_ps = np.log(ps_a)
                        pi_anom = log_ps - np.mean(log_ps)
                        log_ps_norm = float(np.linalg.norm(log_ps))
                        pi_anom_norm = float(np.linalg.norm(pi_anom))
                        if pi_anom_norm > 1e-12 * max(log_ps_norm, 1.0):
                            pi_trunc = self.spec_to_grid_2d(self.grid_to_spec_2d(pi_anom))
                            pi_trunc -= pi_anom
                            rel_ps = float(np.linalg.norm(pi_trunc)) / pi_anom_norm
                except MemoryError:
                    # Fall through to the native setter so real OOM conditions report
                    # the C API bad_alloc RuntimeError without mutating state.
                    rel_u = 0.0
                    rel_v = 0.0
                    rel_T = 0.0
                    rel_ps = 0.0
                if max(rel_u, rel_v, rel_T, rel_ps) > 1e-6:
                    residuals = []
                    if u_a is not None:
                        residuals.append(f"u={rel_u:.3e}")
                    if v_a is not None:
                        residuals.append(f"v={rel_v:.3e}")
                    if t_a is not None:
                        residuals.append(f"T={rel_T:.3e}")
                    if ps_a is not None:
                        residuals.append(f"ps={rel_ps:.3e}")
                    warnings.warn(
                        f"Basic state contains significant sub-truncation power beyond T{self.truncation} "  # noqa: E501
                        f"(relative L2 difference: {', '.join(residuals)}). "
                        f"Pass spectral_truncate=True to set_basic_state() or call truncate_basic_state() "  # noqa: E501
                        f"to project the basic state onto truncation T{self.truncation}.",
                        UserWarning,
                        stacklevel=2,
                    )
        if self._core.has_set_basic_state_grid_ex:
            self._check(self._lib.openlbm_set_basic_state_grid_ex(h, u_p, v_p, t_p, ps_p, 0))
        else:
            self._check(self._lib.openlbm_set_basic_state_grid(h, u_p, v_p, t_p, ps_p))
        self.spectral_truncate = False
        self._basic_state_revision += 1

    def _require_set_basic_state_grid_ex(self) -> None:
        if not self._core.has_set_basic_state_grid_ex:
            raise NotImplementedError(
                f"Transactional basic-state spectral truncation requires C symbol "
                f"'openlbm_set_basic_state_grid_ex', which is not exported by the loaded "
                f"native library ({self._core.path}). Rebuild or upgrade libopenlbm "
                f"(e.g. `cmake --build build --config Release` or `pip install -U openlbm`), "
                f"or omit spectral_truncate=True."
            )

    def _require_truncate_basic_state(self) -> None:
        if not self._core.has_truncate_basic_state:
            raise NotImplementedError(
                f"Basic-state spectral truncation requires C symbol 'openlbm_truncate_basic_state', "  # noqa: E501
                f"which is not exported by the loaded native library ({self._core.path}). "
                f"Rebuild or upgrade libopenlbm (e.g. `cmake --build build --config Release` "
                f"or `pip install -U openlbm`), or omit spectral_truncate=True / truncate_basic_state()."  # noqa: E501
            )

    def truncate_basic_state(self) -> None:
        """Project the current basic state ``(u, v, T, pi)`` to truncation ``T``."""
        h = self._require_handle()
        self._require_truncate_basic_state()
        self._check(self._lib.openlbm_truncate_basic_state(h))
        self.spectral_truncate = True
        self._basic_state_revision += 1

    def get_basic_state(self) -> dict[str, np.ndarray]:
        h = self._require_handle()
        u = np.empty((self.nlev, self.nlat, self.nlon), dtype=np.float64)
        v = np.empty((self.nlev, self.nlat, self.nlon), dtype=np.float64)
        T = np.empty((self.nlev, self.nlat, self.nlon), dtype=np.float64)
        ps = np.empty((self.nlat, self.nlon), dtype=np.float64)
        self._check(
            self._lib.openlbm_get_basic_state_grid(
                h,
                u.ctypes.data_as(_DOUBLE_P),
                v.ctypes.data_as(_DOUBLE_P),
                T.ctypes.data_as(_DOUBLE_P),
                ps.ctypes.data_as(_DOUBLE_P),
            )
        )
        return {"u": u, "v": v, "T": T, "ps": ps}

    # ------------------------------------------------------------------
    # Spectral transforms & state packing
    # ------------------------------------------------------------------

    def grid_to_spec_2d(self, grid: np.ndarray) -> np.ndarray:
        h = self._require_handle()
        _g, g_p = _as_c_double(grid, (self.nlat, self.nlon), "grid")
        out = np.empty(self.nmodes, dtype=np.float64)
        self._check(self._lib.openlbm_grid_to_spec_2d(h, g_p, out.ctypes.data_as(_DOUBLE_P)))
        return out

    def spec_to_grid_2d(self, spec: np.ndarray) -> np.ndarray:
        h = self._require_handle()
        _s, s_p = _as_c_double(spec, (self.nmodes,), "spec")
        out = np.empty((self.nlat, self.nlon), dtype=np.float64)
        self._check(self._lib.openlbm_spec_to_grid_2d(h, s_p, out.ctypes.data_as(_DOUBLE_P)))
        return out

    def grid_to_spec_3d(self, grid: np.ndarray) -> np.ndarray:
        h = self._require_handle()
        _g, g_p = _as_c_double(grid, (self.nlev, self.nlat, self.nlon), "grid")
        out = np.empty((self.nlev, self.nmodes), dtype=np.float64)
        self._check(self._lib.openlbm_grid_to_spec_3d(h, g_p, out.ctypes.data_as(_DOUBLE_P)))
        return out

    def spec_to_grid_3d(self, spec: np.ndarray) -> np.ndarray:
        h = self._require_handle()
        _s, s_p = _as_c_double(spec, (self.nlev, self.nmodes), "spec")
        out = np.empty((self.nlev, self.nlat, self.nlon), dtype=np.float64)
        self._check(self._lib.openlbm_spec_to_grid_3d(h, s_p, out.ctypes.data_as(_DOUBLE_P)))
        return out

    def uv_to_vordiv(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = self._require_handle()
        shape3 = (self.nlev, self.nlat, self.nlon)
        _ua, up = _as_c_double(u, shape3, "u")
        _va, vp = _as_c_double(v, shape3, "v")
        vor = np.empty((self.nlev, self.nmodes), dtype=np.float64)
        div = np.empty((self.nlev, self.nmodes), dtype=np.float64)
        self._check(
            self._lib.openlbm_uv_to_vordiv(
                h,
                up,
                vp,
                vor.ctypes.data_as(_DOUBLE_P),
                div.ctypes.data_as(_DOUBLE_P),
            )
        )
        return vor, div

    def vordiv_to_uv(
        self, vor_spec: np.ndarray, div_spec: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        h = self._require_handle()
        shape_s = (self.nlev, self.nmodes)
        _va, vp = _as_c_double(vor_spec, shape_s, "vor_spec")
        _da, dp = _as_c_double(div_spec, shape_s, "div_spec")
        u = np.empty((self.nlev, self.nlat, self.nlon), dtype=np.float64)
        v = np.empty((self.nlev, self.nlat, self.nlon), dtype=np.float64)
        self._check(
            self._lib.openlbm_vordiv_to_uv(
                h,
                vp,
                dp,
                u.ctypes.data_as(_DOUBLE_P),
                v.ctypes.data_as(_DOUBLE_P),
            )
        )
        return u, v

    def _remove_global_mean(
        self, name: str, field: np.ndarray | None, ptr: _DoublePtr, *, stacklevel: int
    ) -> tuple[np.ndarray | None, _DoublePtr]:
        """Return vorticity or divergence without its global mean, which no wind field has.

        The native library does this itself. The field is changed here only for older libraries
        that keep the mean, so that results otherwise equal those of the C API bit by bit.
        """
        if field is None:
            return field, ptr
        mean = field.mean(axis=2) @ self.gauss_weights / self.gauss_weights.sum()
        size = np.abs(mean)
        peak = np.abs(field).max(axis=(1, 2))
        significant = size > 1e-12 * peak.max()
        if not np.any(significant):
            return field, ptr
        if np.any(significant & (size > 1e-3 * peak)):
            warnings.warn(
                f"{name} has a non-zero global mean (up to {size.max():.2e}). No wind field has "
                f"one, so it is removed and only the deviation from it is used.",
                UserWarning,
                stacklevel=stacklevel,
            )
        if not self._native_keeps_global_mean():
            return field, ptr
        return _as_c_double(field - mean[:, None, None], field.shape, name)

    def _native_keeps_global_mean(self) -> bool:
        """Return whether the loaded library lets a uniform divergence into the state vector."""
        h = self._require_handle()
        cache_key = (self._lib, getattr(self._lib, "openlbm_state_grid_to_spec", None))
        cached = self._native_keeps_global_mean_cache
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        _ones, ones_ptr = _as_c_double(
            np.ones((self.nlev, self.nlat, self.nlon)), (self.nlev, self.nlat, self.nlon), "div"
        )
        spec = np.empty(self.state_size, dtype=np.float64)
        self._check(
            self._lib.openlbm_state_grid_to_spec(
                h,
                None,
                ones_ptr,
                None,
                None,
                0,
                spec.ctypes.data_as(_DOUBLE_P),
            )
        )
        result = bool(spec[self.nlev * self.nmodes] != 0.0)
        self._native_keeps_global_mean_cache = (cache_key, result)
        return result

    def state_grid_to_spec(
        self,
        *,
        vor: np.ndarray | None = None,
        div: np.ndarray | None = None,
        T: np.ndarray | None = None,
        ps: np.ndarray | None = None,
        ps_is_pa: bool = True,
    ) -> np.ndarray:
        """Pack grid fields into a spectral state vector.

        The global means of ``vor`` and ``div`` are set to zero, as for every wind field
        on the sphere; a noticeable mean triggers a ``UserWarning``.
        """
        h = self._require_handle()
        shape3 = (self.nlev, self.nlat, self.nlon)
        shape2 = (self.nlat, self.nlon)
        va, vp = _as_c_double(vor, shape3, "vor")
        da, dp = _as_c_double(div, shape3, "div")
        _ta, tp = _as_c_double(T, shape3, "T")
        _pa, pp = _as_c_double(ps, shape2, "ps")
        va, vp = self._remove_global_mean("vor", va, vp, stacklevel=3)
        da, dp = self._remove_global_mean("div", da, dp, stacklevel=3)
        out = np.empty(self.state_size, dtype=np.float64)
        self._check(
            self._lib.openlbm_state_grid_to_spec(
                h, vp, dp, tp, pp, int(bool(ps_is_pa)), out.ctypes.data_as(_DOUBLE_P)
            )
        )
        return out

    def _alloc_grid_outputs(
        self,
    ) -> tuple[
        dict[str, np.ndarray],
        tuple[_DoublePtr, _DoublePtr, _DoublePtr, _DoublePtr, _DoublePtr, _DoublePtr],
    ]:
        shape3 = (self.nlev, self.nlat, self.nlon)
        shape2 = (self.nlat, self.nlon)
        u = np.empty(shape3, dtype=np.float64)
        v = np.empty(shape3, dtype=np.float64)
        vor = np.empty(shape3, dtype=np.float64)
        div = np.empty(shape3, dtype=np.float64)
        T = np.empty(shape3, dtype=np.float64)
        ps = np.empty(shape2, dtype=np.float64)
        outputs = {"u": u, "v": v, "vor": vor, "div": div, "T": T, "ps": ps}
        ptrs = (
            u.ctypes.data_as(_DOUBLE_P),
            v.ctypes.data_as(_DOUBLE_P),
            vor.ctypes.data_as(_DOUBLE_P),
            div.ctypes.data_as(_DOUBLE_P),
            T.ctypes.data_as(_DOUBLE_P),
            ps.ctypes.data_as(_DOUBLE_P),
        )
        return outputs, ptrs

    def _marshal_forcing(
        self,
        forcing_vor: np.ndarray | None,
        forcing_div: np.ndarray | None,
        forcing_T: np.ndarray | None,
        forcing_ps: np.ndarray | None,
    ) -> tuple[
        tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None],
        tuple[_DoublePtr, _DoublePtr, _DoublePtr, _DoublePtr],
    ]:
        shape3 = (self.nlev, self.nlat, self.nlon)
        shape2 = (self.nlat, self.nlon)
        fva, fvp = _as_c_double(forcing_vor, shape3, "forcing_vor")
        fda, fdp = _as_c_double(forcing_div, shape3, "forcing_div")
        fta, ftp = _as_c_double(forcing_T, shape3, "forcing_T")
        fpa, fpp = _as_c_double(forcing_ps, shape2, "forcing_ps")
        fva, fvp = self._remove_global_mean("forcing_vor", fva, fvp, stacklevel=4)
        fda, fdp = self._remove_global_mean("forcing_div", fda, fdp, stacklevel=4)
        return (fva, fda, fta, fpa), (fvp, fdp, ftp, fpp)

    def state_spec_to_grid(self, state_spec: np.ndarray) -> dict[str, np.ndarray]:
        h = self._require_handle()
        _sa, sp = _as_c_double(state_spec, (self.state_size,), "state_spec")
        outputs, out_ptrs = self._alloc_grid_outputs()
        self._check(self._lib.openlbm_state_spec_to_grid(h, sp, *out_ptrs))
        return outputs

    # ------------------------------------------------------------------
    # Linear operator, steady solver, and time integration
    # ------------------------------------------------------------------

    def apply_operator(self, x_spec: np.ndarray) -> np.ndarray:
        h = self._require_handle()
        _xa, xp = _as_c_double(x_spec, (self.state_size,), "x_spec")
        y = np.empty(self.state_size, dtype=np.float64)
        self._check(self._lib.openlbm_apply_operator(h, xp, y.ctypes.data_as(_DOUBLE_P)))
        return y

    def _compute_residual_diagnostics_c(
        self,
        f_spec: np.ndarray,
        x_spec: np.ndarray,
    ) -> OpenLBMResidualDiagnostics:
        h = self._require_handle()
        if not self._core.has_compute_residual_diagnostics:
            raise NotImplementedError(
                f"Residual diagnostics require C symbol 'openlbm_compute_residual_diagnostics', "
                f"which is not exported by the loaded native library ({self._core.path}). "
                f"Rebuild or upgrade libopenlbm (e.g. `cmake --build build --config Release` "
                f"or `pip install -U openlbm`)."
            )
        _fa, fp = _as_c_double(f_spec, (self.state_size,), "f_spec")
        _xa, xp = _as_c_double(x_spec, (self.state_size,), "x_spec")
        c_diag = OpenLBMResidualDiagnostics()
        self._check(self._lib.openlbm_compute_residual_diagnostics(h, fp, xp, ctypes.byref(c_diag)))
        return c_diag

    def compute_residual_diagnostics(
        self,
        f_spec: np.ndarray,
        x_spec: np.ndarray,
    ) -> dict[str, float]:
        """Compute total and per-equation energy-scaled plus unscaled residual diagnostics."""
        d = self._compute_residual_diagnostics_c(f_spec, x_spec)
        return {
            "rel_scaled": float(d.rel_scaled),
            "abs_scaled": float(d.abs_scaled),
            "rel_unscaled": float(d.rel_unscaled),
            "abs_unscaled": float(d.abs_unscaled),
            "rel_scaled_vor": float(d.rel_scaled_vor),
            "rel_scaled_div": float(d.rel_scaled_div),
            "rel_scaled_T": float(d.rel_scaled_T),
            "rel_scaled_pi": float(d.rel_scaled_pi),
            "abs_scaled_vor": float(d.abs_scaled_vor),
            "abs_scaled_div": float(d.abs_scaled_div),
            "abs_scaled_T": float(d.abs_scaled_T),
            "abs_scaled_pi": float(d.abs_scaled_pi),
        }

    def _parse_steady_args(
        self,
        solver: SolverType | int | str,
        residual_norm: ResidualNorm | int | str,
        tol: float,
        max_iter: int,
        restart: int,
        *,
        with_norm_symbol: str,
        has_with_norm: bool,
    ) -> tuple[SolverType, ResidualNorm, float, int, int]:
        solver_enum = _parse_solver_type(solver)
        supports_solver = getattr(self._core, "supports_solver_type", None)
        if supports_solver is not None and not supports_solver(solver_enum):
            raise NotImplementedError(
                f"Solver {solver_enum.name.lower()!r} is not supported by the loaded native "
                f"OpenLBM library ({self._core.path}); requires C symbol "
                f"'openlbm_supports_solver_type' reporting support for "
                f"OPENLBM_SOLVER_{solver_enum.name}. Rebuild or upgrade libopenlbm "
                f"(e.g. `cmake --build build --config Release` or `pip install -U openlbm`), "
                f"or pass solver='gmres' or solver='bicgstab'."
            )
        norm_enum = _parse_residual_norm(residual_norm)
        if not has_with_norm and norm_enum != ResidualNorm.UNSCALED:
            raise NotImplementedError(
                f"Convergence norm residual_norm={norm_enum.name.lower()!r} requires C symbol "
                f"'{with_norm_symbol}', which is not exported by the loaded "
                f"native library ({self._core.path}). Rebuild or upgrade libopenlbm "
                f"(e.g. `cmake --build build --config Release` or `pip install -U openlbm`), "
                f"or pass residual_norm='unscaled'."
            )
        tol_val = _require_finite_float(tol, "tol")
        max_iter = _validate_c_int(max_iter, "max_iter", min_value=1, max_value=_INT32_MAX)
        restart = _validate_c_int(restart, "restart", min_value=1, max_value=_INT32_MAX)
        return solver_enum, norm_enum, tol_val, max_iter, restart

    @staticmethod
    def _parse_integrate_args(
        scheme: TimeScheme | int | str,
        dt: float,
        nsteps: int,
    ) -> tuple[TimeScheme, float, int]:
        scheme_enum = _parse_time_scheme(scheme)
        dt_val = _validate_positive_float(dt, "dt")
        nsteps = _validate_c_int(nsteps, "nsteps", min_value=0, max_value=_INT32_MAX)
        return scheme_enum, dt_val, nsteps

    def _dispatch_steady_solve(
        self,
        *,
        with_norm_symbol: str,
        has_with_norm: bool,
        ex_symbol: str,
        has_ex: bool,
        legacy_symbol: str,
        norm_enum: ResidualNorm,
        build_prefix_args: Callable[[], tuple[Any, ...]],
        suffix_args: tuple[Any, ...] = (),
        with_norm_takes_diag: bool = False,
        post_diag: Callable[[], OpenLBMResidualDiagnostics | None] | None = None,
    ) -> SolveInfo:
        if not has_with_norm and norm_enum != ResidualNorm.UNSCALED:
            raise NotImplementedError(
                f"Convergence norm residual_norm={norm_enum.name.lower()!r} requires C symbol "
                f"'{with_norm_symbol}', which is not exported by the loaded "
                f"native library ({self._core.path}). Rebuild or upgrade libopenlbm "
                f"(e.g. `cmake --build build --config Release` or `pip install -U openlbm`), "
                f"or pass residual_norm='unscaled'."
            )

        prefix_args = build_prefix_args()
        c_diag: OpenLBMResidualDiagnostics | None = None
        if has_with_norm:
            c_info_ex = OpenLBMSolveInfoEx(struct_size=ctypes.sizeof(OpenLBMSolveInfoEx))
            if with_norm_takes_diag:
                c_diag = OpenLBMResidualDiagnostics()
                extra_args: tuple[Any, ...] = (ctypes.byref(c_info_ex), ctypes.byref(c_diag))
            else:
                extra_args = (ctypes.byref(c_info_ex),)
            self._check(
                getattr(self._lib, with_norm_symbol)(
                    *prefix_args, int(norm_enum), *suffix_args, *extra_args
                )
            )
            effective_norm = norm_enum
            c_info: OpenLBMSolveInfoEx | OpenLBMSolveInfo = c_info_ex
        elif has_ex:
            c_info_ex = OpenLBMSolveInfoEx(struct_size=ctypes.sizeof(OpenLBMSolveInfoEx))
            self._check(
                getattr(self._lib, ex_symbol)(*prefix_args, *suffix_args, ctypes.byref(c_info_ex))
            )
            effective_norm = ResidualNorm.UNSCALED
            c_info = c_info_ex
        else:
            c_info_v1 = OpenLBMSolveInfo()
            self._check(
                getattr(self._lib, legacy_symbol)(
                    *prefix_args, *suffix_args, ctypes.byref(c_info_v1)
                )
            )
            effective_norm = ResidualNorm.UNSCALED
            c_info = c_info_v1

        if post_diag is not None:
            c_diag = post_diag()
        if isinstance(c_info, OpenLBMSolveInfoEx):
            return SolveInfo.from_c_ex(c_info, c_diag, residual_norm=effective_norm)
        return SolveInfo.from_c(c_info, c_diag, residual_norm=effective_norm)

    def _dispatch_integrate(
        self,
        *,
        ex_symbol: str,
        has_ex: bool,
        legacy_symbol: str,
        call_args: tuple[Any, ...],
        dt_val: float,
        nsteps: int,
        scheme_enum: TimeScheme,
    ) -> SolveInfo:
        if has_ex:
            c_info_ex = OpenLBMSolveInfoEx(struct_size=ctypes.sizeof(OpenLBMSolveInfoEx))
            self._check(getattr(self._lib, ex_symbol)(*call_args, ctypes.byref(c_info_ex)))
            info = SolveInfo.from_c_ex(c_info_ex)
        else:
            c_info = OpenLBMSolveInfo()
            self._check(getattr(self._lib, legacy_symbol)(*call_args, ctypes.byref(c_info)))
            info = SolveInfo.from_c(c_info)
        return replace(
            info,
            mode="transient",
            dt=dt_val,
            nsteps=nsteps,
            scheme=scheme_enum.name.lower(),
            total_time_sec=float(nsteps * dt_val),
        )

    def solve_steady_spec(
        self,
        f_spec: np.ndarray,
        *,
        tol: float = 1e-8,
        max_iter: int = 200,
        restart: int = 30,
        solver: SolverType | str = SolverType.GMRES,
        residual_norm: ResidualNorm | str = ResidualNorm.ENERGY_SCALED,
    ) -> tuple[np.ndarray, SolveInfo]:
        """Solve ``L(x) + f = 0`` in spectral space.

        Parameters
        ----------
        tol : float, default 1e-8
            Relative residual convergence tolerance. Must be a finite real number
            (booleans and non-numeric values raise :class:`TypeError`; non-finite
            values raise :class:`ValueError`). For v0.1 compatibility, finite
            values with ``tol <= 0`` (e.g., ``0.0`` or ``-1.0``) are accepted and
            select the default ``1e-8`` tolerance in the native C solver.
        residual_norm : ResidualNorm or {"energy_scaled", "unscaled"}, default "energy_scaled"
            Norm used to gate convergence against ``tol`` and scale both physical
            and gauge-pinned residuals consistently. Defaults to ``"energy_scaled"``
            (changed from v0.1's unscaled Euclidean 2-norm), which uses the
            orientation-independent physical energy norm ``||D_L(L(x)+f)||_2 / ||D_L f||_2``.
            Pass ``"unscaled"`` (or ``ResidualNorm.UNSCALED``) to opt into the legacy raw
            Euclidean 2-norm contract ``||L(x)+f||_2 / ||f||_2 <= tol``. Against an older
            native library lacking ``openlbm_solve_steady_spec_with_norm``, requesting
            ``"energy_scaled"`` raises :class:`NotImplementedError`.

        Notes
        -----
        When ``pi_damping <= 1e-12``, the Krylov solver internally pins the singular
        ``n = 0`` surface-pressure null mode (``L_pinned``), then evaluates both the
        physical residual ``L(x) + f`` and the pinned residual ``L_pinned(x) + f``
        in the selected norm. ``info.converged`` is ``True`` only when the physical
        relative residual satisfies ``tol``; incompatible forcing (e.g., a net
        global-mean mass source) yields ``info.converged is False`` while
        ``info.pinned_converged is True``.
        """
        h = self._require_handle()
        if self.transient_only:
            raise RuntimeError("steady solve unavailable on a transient-only model")
        solver_enum, norm_enum, tol_val, max_iter, restart = self._parse_steady_args(
            solver,
            residual_norm,
            tol,
            max_iter,
            restart,
            with_norm_symbol="openlbm_solve_steady_spec_with_norm",
            has_with_norm=self._core.has_solve_steady_spec_with_norm,
        )
        fa, fp = _as_c_double(f_spec, (self.state_size,), "f_spec")
        x = np.empty(self.state_size, dtype=np.float64)
        info = self._dispatch_steady_solve(
            with_norm_symbol="openlbm_solve_steady_spec_with_norm",
            has_with_norm=self._core.has_solve_steady_spec_with_norm,
            ex_symbol="openlbm_solve_steady_spec_ex",
            has_ex=self._core.has_solve_steady_spec_ex,
            legacy_symbol="openlbm_solve_steady_spec",
            norm_enum=norm_enum,
            build_prefix_args=lambda: (
                h,
                fp,
                x.ctypes.data_as(_DOUBLE_P),
                tol_val,
                max_iter,
                restart,
                int(solver_enum),
            ),
            post_diag=(
                (lambda: self._compute_residual_diagnostics_c(fa, x))
                if self._core.has_compute_residual_diagnostics
                else None
            ),
        )
        return x, info

    def solve_steady(
        self,
        *,
        forcing_vor: np.ndarray | None = None,
        forcing_div: np.ndarray | None = None,
        forcing_T: np.ndarray | None = None,
        forcing_ps: np.ndarray | None = None,
        forcing_ps_is_pa: bool = True,
        tol: float = 1e-8,
        max_iter: int = 200,
        restart: int = 30,
        solver: SolverType | str = SolverType.GMRES,
        residual_norm: ResidualNorm | str = ResidualNorm.ENERGY_SCALED,
        progress: bool | Callable[[dict[str, Any]], None] = False,
    ) -> dict[str, Any]:
        """Solve the steady linear response ``L(x) + f = 0`` on the Gaussian grid.

        The global means of ``forcing_vor`` and ``forcing_div`` are removed, because no
        wind tendency has one; a noticeable mean triggers a ``UserWarning``.

        By default (``residual_norm="energy_scaled"``, changed from v0.1's unscaled
        Euclidean 2-norm), convergence is gated on the dimensionless physical
        energy-scaled residual ``||D_L(L(x)+f)||_2 / ||D_L f||_2``. Pass
        ``residual_norm="unscaled"`` (or ``ResidualNorm.UNSCALED``) to retain the
        legacy v0.1 raw Euclidean 2-norm ``tol`` contract (and for compatibility with
        older native libraries lacking ``openlbm_solve_steady_grid_with_norm``, which
        otherwise raise :class:`NotImplementedError` for ``"energy_scaled"``).
        ``result["info"].converged`` and ``rel_residual`` reflect the physical operator
        ``L(x) + f = 0``, while ``pinned_converged`` and ``pinned_rel_residual`` report
        convergence of the gauge-pinned steady operator in the same selected norm. Both
        scaled and unscaled residuals plus per-variable energy-scaled residuals are
        stored on ``result["info"]`` and exported by :meth:`to_netcdf` and
        :meth:`to_xarray`.

        ``tol`` must be a finite real number (booleans and non-numeric values raise
        :class:`TypeError`; non-finite values raise :class:`ValueError`). For v0.1
        compatibility, finite values with ``tol <= 0`` (e.g., ``0.0`` or ``-1.0``)
        are accepted and select the default ``1e-8`` tolerance in the native C solver.

        Optional ``progress`` reporting accepts ``False`` (default), ``True`` (writes
        status lines to ``stderr``), or a callable receiving a status ``dict``.
        Progress callbacks must treat this :class:`DryLBM` instance as read-only for
        the duration of the solve and must not close the model or mutate its basic
        state; violating this contract raises :class:`RuntimeError` and stops cleanly
        before continuing native work.
        """
        h = self._require_handle()
        initial_revision = self._basic_state_revision
        if self.transient_only:
            raise RuntimeError("steady solve unavailable on a transient-only model")
        progress_cb = _resolve_progress_callback(progress)
        solver_enum, norm_enum, tol_val, max_iter, restart = self._parse_steady_args(
            solver,
            residual_norm,
            tol,
            max_iter,
            restart,
            with_norm_symbol="openlbm_solve_steady_grid_with_norm",
            has_with_norm=self._core.has_solve_steady_grid_with_norm,
        )
        _forcing_keep, (fvp, fdp, ftp, fpp) = self._marshal_forcing(
            forcing_vor, forcing_div, forcing_T, forcing_ps
        )
        outputs, out_ptrs = self._alloc_grid_outputs()
        if progress_cb is not None:
            progress_cb(
                {
                    "event": "start",
                    "mode": "steady",
                    "truncation": self.truncation,
                    "nlev": self.nlev,
                    "nlat": self.nlat,
                    "nlon": self.nlon,
                    "solver": solver_enum.name.lower(),
                    "residual_norm": norm_enum.name.lower(),
                    "tol": tol_val,
                    "max_iter": max_iter,
                    "restart": restart,
                    "elapsed_sec": 0.0,
                }
            )
            h = self._ensure_progress_contract(h, initial_revision, operation="solve_steady")
        info = self._dispatch_steady_solve(
            with_norm_symbol="openlbm_solve_steady_grid_with_norm",
            has_with_norm=self._core.has_solve_steady_grid_with_norm,
            ex_symbol="openlbm_solve_steady_grid_ex",
            has_ex=self._core.has_solve_steady_grid_ex,
            legacy_symbol="openlbm_solve_steady_grid",
            norm_enum=norm_enum,
            build_prefix_args=lambda: (
                h,
                fvp,
                fdp,
                ftp,
                fpp,
                int(bool(forcing_ps_is_pa)),
                tol_val,
                max_iter,
                restart,
                int(solver_enum),
            ),
            suffix_args=out_ptrs,
            with_norm_takes_diag=True,
        )
        if progress_cb is not None:
            progress_cb(
                {
                    "event": "done",
                    "mode": "steady",
                    "truncation": self.truncation,
                    "nlev": self.nlev,
                    "nlat": self.nlat,
                    "nlon": self.nlon,
                    "solver": solver_enum.name.lower(),
                    "residual_norm": norm_enum.name.lower(),
                    "tol": tol_val,
                    "max_iter": max_iter,
                    "restart": restart,
                    "converged": info.converged,
                    "iterations": info.iterations,
                    "matvecs": info.matvecs,
                    "rel_residual": info.rel_residual,
                    "elapsed_sec": info.elapsed_sec,
                }
            )
        return {**outputs, "info": info}

    def _initial_state_to_spec(
        self,
        initial_state: Mapping[str, Any] | np.ndarray | None,
        *,
        ps_is_pa: bool = True,
        time_index: int | None = None,
        convert_units: bool = False,
    ) -> np.ndarray | None:
        """Convert an optional grid-space dict, xarray Dataset, or 1D spectral vector."""
        if time_index is not None:
            time_index = _require_int(time_index, "initial_time_index")
        if not isinstance(convert_units, (bool, np.bool_)):
            raise TypeError("initial_convert_units must be a boolean")
        convert_units = bool(convert_units)
        if initial_state is None:
            return None
        if _is_xarray_object(initial_state) and isinstance(initial_state, Mapping):
            xr_ds: Any = initial_state
            _validate_1d_coord_shapes_from_mapping(xr_ds.coords)
            meta_shapes, meta_dims, meta_attrs, time_dims = _inspect_xarray_data_vars(xr_ds)
            meta_ndims = {name: len(shape) for name, shape in meta_shapes.items()}
            resolved = resolve_fields(
                meta_shapes,
                STATE_ALIASES,
                var_attrs=meta_attrs,
                kind="state",
                allow_empty=False,
                convert_units=convert_units,
                warn_unrecognized=False,
                field_ndims=meta_ndims,
            )
            if time_index is None:
                for target_name, key in resolved.items():
                    if key is None:
                        continue
                    shape = meta_shapes[key]
                    dims = meta_dims[key]
                    expected_ndim = 2 if target_name == "ps" else 3
                    if (
                        dims
                        and _is_time_dim(dims[0], time_dims)
                        and len(dims) in (expected_ndim, expected_ndim + 1)
                        and shape[0] > 1
                    ):
                        raise ValueError(
                            f"initial_state['{target_name}'] has shape {shape} with leading time "
                            f"dimension '{dims[0]}' of length {shape[0]}; pass a single snapshot, "
                            f"pass initial_time_index=..., or use "
                            f"model.read_state_xarray(dataset, time_index=...)"
                        )
            ps_key = resolved.get("ps")
            if ps_key is not None and not ps_is_pa:
                ps_units = (_decode_str_attr(meta_attrs.get(ps_key, {}).get("units")) or "").strip()
                if ps_units:
                    raise ValueError(
                        f"initial_ps_is_pa=False conflicts with xarray initial_state variable "
                        f"'{ps_key}' units={ps_units!r} (validated as Pa); pass "
                        f"initial_ps_is_pa=True or omit it"
                    )
            if time_index is not None:
                initial_state = self.read_state_xarray(
                    initial_state, time_index=time_index, convert_units=convert_units
                )
            else:
                initial_state = self.read_state_xarray(initial_state, convert_units=convert_units)
            time_index = None
        if isinstance(initial_state, Mapping):
            valid_keys = {"u", "v", "vor", "div", "T", "ps"}
            ignored_keys = {"info", "time"}
            present_valid = {k: initial_state[k] for k in valid_keys if k in initial_state}
            unknown_keys = sorted(set(initial_state.keys()) - valid_keys - ignored_keys)
            if not any(v is not None for v in present_valid.values()):
                if unknown_keys:
                    raise ValueError(
                        "initial_state mapping contains no recognized state fields "
                        f"(expected subset of {sorted(valid_keys)}, "
                        f"got unrecognized keys {unknown_keys})"
                    )
                return None

            shape3 = (self.nlev, self.nlat, self.nlon)
            shape2 = (self.nlat, self.nlon)
            field_specs: tuple[tuple[str, tuple[int, ...]], ...] = (
                ("vor", shape3),
                ("div", shape3),
                ("u", shape3),
                ("v", shape3),
                ("T", shape3),
                ("ps", shape2),
            )

            raw_fields: dict[str, np.ndarray] = {}
            time_lengths: dict[str, int] = {}
            static_fields: list[str] = []
            for name, expected_shape in field_specs:
                val = present_valid.get(name)
                if val is None:
                    continue
                _reject_xarray_field(val, f"initial_state['{name}']")
                arr = _unmask_float64(val)
                if arr.ndim == len(expected_shape) + 1:
                    if time_index is None:
                        raise ValueError(
                            f"initial_state['{name}'] has shape {arr.shape}, which appears to "
                            f"include a time axis; pass a single snapshot (expected shape "
                            f"{expected_shape}), pass initial_time_index=-1 (or another snapshot "
                            f"index), or slice the dict arrays along axis 0"
                        )
                    time_lengths[name] = int(arr.shape[0])
                elif arr.ndim == len(expected_shape):
                    static_fields.append(name)
                raw_fields[name] = arr

            time_val = initial_state.get("time")
            time_coord_len: int | None = None
            if time_val is not None:
                _reject_xarray_field(time_val, "initial_state['time']")
                time_arr = np.asarray(time_val)
                if time_arr.ndim == 1:
                    time_coord_len = int(time_arr.shape[0])
                elif time_arr.ndim == 0:
                    if time_lengths:
                        raise ValueError(
                            "initial_state['time'] must be 1D when time-varying state fields "
                            f"are provided, got scalar shape {time_arr.shape}"
                        )
                else:
                    raise ValueError(
                        f"initial_state['time'] must be 1D, got shape {time_arr.shape}"
                    )

            if time_lengths:
                ref_name, common_ntime = next(iter(time_lengths.items()))
                for name, ntime in time_lengths.items():
                    if ntime != common_ntime:
                        raise ValueError(
                            f"initial_state time-varying fields have inconsistent time lengths: "
                            f"initial_state['{ref_name}'] has length {common_ntime}, "
                            f"while initial_state['{name}'] has length {ntime}"
                        )
                if time_coord_len is not None and time_coord_len != common_ntime:
                    raise ValueError(
                        f"initial_state['time'] has length {time_coord_len}, which does not match "
                        f"time-varying field initial_state['{ref_name}'] of length {common_ntime}"
                    )
                assert time_index is not None  # noqa: S101
                if common_ntime == 0 or time_index < -common_ntime or time_index >= common_ntime:
                    raise ValueError(
                        f"initial_time_index={time_index} is out of bounds for "
                        f"initial_state time dimension of length {common_ntime}"
                    )
            elif time_coord_len is not None and time_coord_len != 1:
                raise ValueError(
                    f"initial_state['time'] has length {time_coord_len}, which is inconsistent "
                    f"with single-snapshot state fields without a time dimension"
                )

            if time_index is not None and time_index not in (0, -1):
                for name in static_fields:
                    raise ValueError(
                        f"initial_time_index={time_index} cannot be applied to "
                        f"single-snapshot field initial_state['{name}'] without a time "
                        f"dimension"
                    )

            def _check_grid_field(name: str, expected_shape: tuple[int, ...]) -> np.ndarray | None:
                arr = raw_fields.get(name)
                if arr is None:
                    return None
                if name in time_lengths:
                    assert time_index is not None  # noqa: S101
                    arr = arr[time_index]
                if arr.shape != expected_shape:
                    raise ValueError(
                        f"initial_state['{name}'] must have shape {expected_shape}, got {arr.shape}"
                    )
                if not np.all(np.isfinite(arr)):
                    raise ValueError(
                        f"initial_state['{name}'] contains non-finite or masked/missing values"
                    )
                return np.ascontiguousarray(arr)

            vor = _check_grid_field("vor", shape3)
            div = _check_grid_field("div", shape3)
            u = _check_grid_field("u", shape3)
            v = _check_grid_field("v", shape3)
            T = _check_grid_field("T", shape3)
            ps = _check_grid_field("ps", shape2)

            if vor is not None or div is not None:
                return self.state_grid_to_spec(vor=vor, div=div, T=T, ps=ps, ps_is_pa=ps_is_pa)
            if u is not None or v is not None:
                u_arr = u if u is not None else np.zeros(shape3, dtype=np.float64)
                v_arr = v if v is not None else np.zeros(shape3, dtype=np.float64)
                vor_spec, div_spec = self.uv_to_vordiv(u_arr, v_arr)
                x0 = self.state_grid_to_spec(T=T, ps=ps, ps_is_pa=ps_is_pa)
                block = self.nlev * self.nmodes
                x0[0:block] = vor_spec.reshape(-1)
                x0[block : 2 * block] = div_spec.reshape(-1)
                return x0
            return self.state_grid_to_spec(T=T, ps=ps, ps_is_pa=ps_is_pa)

        arr, _ = _as_c_double(initial_state, (self.state_size,), "initial_state")
        assert arr is not None  # noqa: S101
        if not np.all(np.isfinite(arr)):
            raise ValueError("initial_state contains non-finite values")
        return arr

    def integrate_spec(
        self,
        *,
        x0_spec: np.ndarray | None = None,
        f_spec: np.ndarray | None = None,
        dt: float = 1800.0,
        nsteps: int = 48,
        scheme: TimeScheme | str = TimeScheme.SEMI_IMPLICIT,
    ) -> tuple[np.ndarray, SolveInfo]:
        """Integrate ``dx/dt = L(x) + f`` in spectral space.

        The returned :class:`SolveInfo` reports the raw Euclidean 2-norm trailing
        tendency residual ``abs_residual = ||L(x) + f||_2`` (with ``f = 0`` when
        ``f_spec is None``) and ``rel_residual = abs_residual / ||f||_2`` when
        ``||f||_2 > 0`` (otherwise ``rel_residual = abs_residual``).
        """
        h = self._require_handle()
        scheme_enum, dt_val, nsteps = self._parse_integrate_args(scheme, dt, nsteps)
        _x0a, x0p = _as_c_double(x0_spec, (self.state_size,), "x0_spec")
        _fa, fp = _as_c_double(f_spec, (self.state_size,), "f_spec")
        x_out = np.empty(self.state_size, dtype=np.float64)
        info = self._dispatch_integrate(
            ex_symbol="openlbm_integrate_spec_ex",
            has_ex=self._core.has_integrate_spec_ex,
            legacy_symbol="openlbm_integrate_spec",
            call_args=(
                h,
                x0p,
                fp,
                dt_val,
                nsteps,
                int(scheme_enum),
                x_out.ctypes.data_as(_DOUBLE_P),
            ),
            dt_val=dt_val,
            nsteps=nsteps,
            scheme_enum=scheme_enum,
        )
        return x_out, info

    def integrate(
        self,
        *,
        forcing_vor: np.ndarray | None = None,
        forcing_div: np.ndarray | None = None,
        forcing_T: np.ndarray | None = None,
        forcing_ps: np.ndarray | None = None,
        forcing_ps_is_pa: bool = True,
        initial_state: Mapping[str, Any] | np.ndarray | None = None,
        initial_ps_is_pa: bool = True,
        initial_time_index: int | None = None,
        initial_convert_units: bool = False,
        dt: float = 1800.0,
        nsteps: int = 48,
        scheme: TimeScheme | str = TimeScheme.SEMI_IMPLICIT,
        output_interval: int | None = None,
        include_initial: bool = True,
        progress: bool | Callable[[dict[str, Any]], None] = False,
        max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
    ) -> dict[str, Any]:
        """Integrate ``dx/dt = L(x) + f`` in time on the model grid.

        Supports optional grid-space or spectral ``initial_state`` restarts,
        optional multi-step trajectory recording via ``output_interval``, and
        optional progress reporting via ``progress`` (``True`` to report to
        ``stderr`` or a callable receiving a status dictionary). Pass
        ``initial_time_index`` (e.g. ``-1``) to select a snapshot from a
        multi-step ``xarray.Dataset`` or in-memory trajectory dict, and pass
        ``initial_convert_units=True`` to convert recognized CF units on an
        ``xarray.Dataset`` ``initial_state`` to SI in memory.

        When ``output_interval`` is set, the total byte size of the allocated
        ``float64`` trajectory arrays is checked upfront against ``max_bytes``
        (default :data:`~openlbm.io.DEFAULT_MAX_IO_BYTES`, 512 MiB; pass
        ``None`` to disable the limit). Over-budget requests raise
        :class:`ValueError` before any spectral conversion or array allocation.

        The global means of ``forcing_vor`` and ``forcing_div`` (and any
        ``initial_state`` ``vor``/``div``) are removed as in :meth:`solve_steady`.

        Enabling ``progress`` never alters numerical execution, chunking, or
        failure semantics: single-snapshot runs (``output_interval=None``)
        execute the same single native call and emit ``"start"`` and ``"done"``
        events, while multi-step trajectory runs (``output_interval`` set) emit
        ``"start"``, per-``output_interval`` ``"step"``, and ``"done"`` events.

        Progress callbacks must treat this :class:`DryLBM` instance as read-only
        while integration is running and must not close the model or mutate its
        basic state; violating this contract raises :class:`RuntimeError` and
        stops cleanly before continuing native work.
        """
        h = self._require_handle()
        initial_revision = self._basic_state_revision
        progress_cb = _resolve_progress_callback(progress)
        scheme_enum, dt_val, nsteps = self._parse_integrate_args(scheme, dt, nsteps)

        if initial_time_index is not None:
            initial_time_index = _require_int(initial_time_index, "initial_time_index")
        if not isinstance(initial_convert_units, (bool, np.bool_)):
            raise TypeError("initial_convert_units must be a boolean")
        initial_convert_units = bool(initial_convert_units)
        limit_bytes = _validate_max_bytes(max_bytes)

        nchunks = 0
        ntime = 0
        if output_interval is not None:
            output_interval = _validate_c_int(
                output_interval, "output_interval", min_value=1, max_value=_INT32_MAX
            )
            if nsteps == 0 and not include_initial:
                raise ValueError(
                    "nsteps must be >= 1 when output_interval is set and include_initial=False"
                )
            nchunks = (nsteps + output_interval - 1) // output_interval
            ntime = (1 if include_initial else 0) + nchunks
            traj_bytes = ntime * (((5 * self.nlev + 1) * self.nlat * self.nlon) + 1) * 8
            if limit_bytes is not None and traj_bytes > limit_bytes:
                raise ValueError(
                    f"Requested trajectory with {ntime} snapshots requires {traj_bytes} bytes "
                    f"({traj_bytes / (1024**2):.2f} MiB), exceeding max_bytes={limit_bytes} "
                    f"({limit_bytes / (1024**2):.2f} MiB); increase output_interval or pass a "
                    f"larger max_bytes (or max_bytes=None to disable the limit)"
                )

        total_time_sec = float(nsteps * dt_val)
        scheme_name = scheme_enum.name.lower()

        # Always preserve the direct C fast path for single-snapshot zero-initial runs
        # regardless of whether progress reporting is enabled.
        if output_interval is None and initial_state is None:
            _forcing_keep, (fvp, fdp, ftp, fpp) = self._marshal_forcing(
                forcing_vor, forcing_div, forcing_T, forcing_ps
            )
            outputs, out_ptrs = self._alloc_grid_outputs()
            if progress_cb is not None:
                progress_cb(
                    {
                        "event": "start",
                        "mode": "transient",
                        "step": 0,
                        "nsteps": nsteps,
                        "dt": dt_val,
                        "sim_time_sec": 0.0,
                        "total_time_sec": total_time_sec,
                        "scheme": scheme_name,
                        "elapsed_sec": 0.0,
                        "fraction": 1.0 if nsteps == 0 else 0.0,
                    }
                )
                h = self._ensure_progress_contract(h, initial_revision, operation="integrate")
            info = self._dispatch_integrate(
                ex_symbol="openlbm_integrate_grid_ex",
                has_ex=self._core.has_integrate_grid_ex,
                legacy_symbol="openlbm_integrate_grid",
                call_args=(
                    h,
                    fvp,
                    fdp,
                    ftp,
                    fpp,
                    int(bool(forcing_ps_is_pa)),
                    dt_val,
                    nsteps,
                    int(scheme_enum),
                    *out_ptrs,
                ),
                dt_val=dt_val,
                nsteps=nsteps,
                scheme_enum=scheme_enum,
            )
            if progress_cb is not None:
                steps_done = info.iterations
                progress_cb(
                    {
                        "event": "done",
                        "mode": "transient",
                        "step": steps_done,
                        "nsteps": nsteps,
                        "dt": dt_val,
                        "sim_time_sec": float(steps_done * dt_val),
                        "total_time_sec": total_time_sec,
                        "scheme": scheme_name,
                        "elapsed_sec": info.elapsed_sec,
                        "fraction": float(steps_done) / float(nsteps) if nsteps > 0 else 1.0,
                        "converged": info.converged,
                    }
                )
            return {**outputs, "info": info}

        x0_spec = self._initial_state_to_spec(
            initial_state,
            ps_is_pa=initial_ps_is_pa,
            time_index=initial_time_index,
            convert_units=initial_convert_units,
        )
        has_forcing = any(f is not None for f in (forcing_vor, forcing_div, forcing_T, forcing_ps))
        f_spec = (
            self.state_grid_to_spec(
                vor=forcing_vor,
                div=forcing_div,
                T=forcing_T,
                ps=forcing_ps,
                ps_is_pa=forcing_ps_is_pa,
            )
            if has_forcing
            else None
        )

        # Single-snapshot mode with initial_state (identical execution with or without progress)
        if output_interval is None:
            if progress_cb is not None:
                progress_cb(
                    {
                        "event": "start",
                        "mode": "transient",
                        "step": 0,
                        "nsteps": nsteps,
                        "dt": dt_val,
                        "sim_time_sec": 0.0,
                        "total_time_sec": total_time_sec,
                        "scheme": scheme_name,
                        "elapsed_sec": 0.0,
                        "fraction": 1.0 if nsteps == 0 else 0.0,
                    }
                )
                h = self._ensure_progress_contract(h, initial_revision, operation="integrate")
            x_out, info = self.integrate_spec(
                x0_spec=x0_spec,
                f_spec=f_spec,
                dt=dt_val,
                nsteps=nsteps,
                scheme=scheme_enum,
            )
            outputs = self.state_spec_to_grid(x_out)
            if progress_cb is not None:
                steps_done = info.iterations
                progress_cb(
                    {
                        "event": "done",
                        "mode": "transient",
                        "step": steps_done,
                        "nsteps": nsteps,
                        "dt": dt_val,
                        "sim_time_sec": float(steps_done * dt_val),
                        "total_time_sec": total_time_sec,
                        "scheme": scheme_name,
                        "elapsed_sec": info.elapsed_sec,
                        "fraction": float(steps_done) / float(nsteps) if nsteps > 0 else 1.0,
                        "converged": info.converged,
                    }
                )
            return {**outputs, "info": info}

        # Multi-step trajectory mode
        shape4 = (ntime, self.nlev, self.nlat, self.nlon)
        shape3_ps = (ntime, self.nlat, self.nlon)
        out_u = np.empty(shape4, dtype=np.float64)
        out_v = np.empty(shape4, dtype=np.float64)
        out_vor = np.empty(shape4, dtype=np.float64)
        out_div = np.empty(shape4, dtype=np.float64)
        out_T = np.empty(shape4, dtype=np.float64)
        out_ps = np.empty(shape3_ps, dtype=np.float64)
        out_time = np.empty(ntime, dtype=np.float64)

        x_curr = (
            np.zeros(self.state_size, dtype=np.float64)
            if x0_spec is None
            else np.array(x0_spec, dtype=np.float64, order="C", copy=True)
        )
        x_curr_p = x_curr.ctypes.data_as(_DOUBLE_P)
        _fa, fp = _as_c_double(f_spec, (self.state_size,), "f_spec")

        def _store_snapshot(slot: int, state_ptr: _DoublePtr, t_sec: float) -> None:
            u_slot = out_u[slot]
            v_slot = out_v[slot]
            vor_slot = out_vor[slot]
            div_slot = out_div[slot]
            T_slot = out_T[slot]
            ps_slot = out_ps[slot]
            self._check(
                self._lib.openlbm_state_spec_to_grid(
                    h,
                    state_ptr,
                    u_slot.ctypes.data_as(_DOUBLE_P),
                    v_slot.ctypes.data_as(_DOUBLE_P),
                    vor_slot.ctypes.data_as(_DOUBLE_P),
                    div_slot.ctypes.data_as(_DOUBLE_P),
                    T_slot.ctypes.data_as(_DOUBLE_P),
                    ps_slot.ctypes.data_as(_DOUBLE_P),
                )
            )
            for fname, arr in (
                ("u", u_slot),
                ("v", v_slot),
                ("vor", vor_slot),
                ("div", div_slot),
                ("T", T_slot),
                ("ps", ps_slot),
            ):
                if not np.all(np.isfinite(arr)):
                    raise RuntimeError(
                        f"Non-finite grid field '{fname}' encountered during "
                        f"{scheme_enum.name.lower()} integration at t={t_sec:g}s (dt={dt_val:g}s); "
                        f"try a smaller dt."
                    )
            out_time[slot] = t_sec

        t_start = _time.perf_counter()
        total_time_sec = float(nsteps * dt_val)
        scheme_name = scheme_enum.name.lower()
        if progress_cb is not None:
            progress_cb(
                {
                    "event": "start",
                    "mode": "transient",
                    "step": 0,
                    "nsteps": nsteps,
                    "dt": dt_val,
                    "sim_time_sec": 0.0,
                    "total_time_sec": total_time_sec,
                    "scheme": scheme_name,
                    "elapsed_sec": 0.0,
                    "fraction": 1.0 if nsteps == 0 else 0.0,
                }
            )
            h = self._ensure_progress_contract(h, initial_revision, operation="integrate")
        slot = 0
        if include_initial:
            _store_snapshot(slot, x_curr_p, 0.0)
            slot += 1

        total_matvecs = 0
        steps_done = 0
        if nchunks == 0:
            last_info = self._dispatch_integrate(
                ex_symbol="openlbm_integrate_spec_ex",
                has_ex=self._core.has_integrate_spec_ex,
                legacy_symbol="openlbm_integrate_spec",
                call_args=(h, x_curr_p, fp, dt_val, 0, int(scheme_enum), x_curr_p),
                dt_val=dt_val,
                nsteps=0,
                scheme_enum=scheme_enum,
            )
            total_matvecs += last_info.matvecs
        else:
            skip_intermediate_info = self._core.integrate_skips_null_info()
            integrate_spec_fn = (
                self._lib.openlbm_integrate_spec_ex
                if self._core.has_integrate_spec_ex
                else self._lib.openlbm_integrate_spec
            )
            matvecs_per_step = 4 if scheme_enum == TimeScheme.RK4 else 2
            last_chunk_idx = nchunks - 1
            for idx in range(nchunks):
                chunk = min(output_interval, nsteps - idx * output_interval)
                if progress_cb is not None:
                    h = self._ensure_progress_contract(h, initial_revision, operation="integrate")
                if skip_intermediate_info and idx < last_chunk_idx:
                    self._check(
                        integrate_spec_fn(
                            h,
                            x_curr_p,
                            fp,
                            dt_val,
                            chunk,
                            int(scheme_enum),
                            x_curr_p,
                            None,
                        )
                    )
                    steps_done += chunk
                    total_matvecs += chunk * matvecs_per_step
                    if not np.all(np.isfinite(x_curr)):
                        raise RuntimeError(
                            f"Non-finite state encountered during {scheme_name} "
                            f"integration at step {steps_done}/{nsteps} "
                            f"(t={steps_done * dt_val:g}s, dt={dt_val:g}s); try a smaller dt."
                        )
                else:
                    last_info = self._dispatch_integrate(
                        ex_symbol="openlbm_integrate_spec_ex",
                        has_ex=self._core.has_integrate_spec_ex,
                        legacy_symbol="openlbm_integrate_spec",
                        call_args=(h, x_curr_p, fp, dt_val, chunk, int(scheme_enum), x_curr_p),
                        dt_val=dt_val,
                        nsteps=chunk,
                        scheme_enum=scheme_enum,
                    )
                    steps_done += chunk
                    total_matvecs += last_info.matvecs
                    if not last_info.converged or not np.all(np.isfinite(x_curr)):
                        raise RuntimeError(
                            f"Non-finite state encountered during {scheme_name} "
                            f"integration at step {steps_done}/{nsteps} "
                            f"(t={steps_done * dt_val:g}s, dt={dt_val:g}s); try a smaller dt."
                        )
                _store_snapshot(slot, x_curr_p, float(steps_done * dt_val))
                slot += 1
                if progress_cb is not None:
                    progress_cb(
                        {
                            "event": "step",
                            "mode": "transient",
                            "step": steps_done,
                            "nsteps": nsteps,
                            "dt": dt_val,
                            "sim_time_sec": float(steps_done * dt_val),
                            "total_time_sec": total_time_sec,
                            "scheme": scheme_name,
                            "elapsed_sec": _time.perf_counter() - t_start,
                            "fraction": float(steps_done) / float(nsteps),
                        }
                    )

        elapsed_sec = _time.perf_counter() - t_start
        info = replace(
            last_info,
            converged=True,
            iterations=nsteps,
            matvecs=total_matvecs,
            elapsed_sec=elapsed_sec,
            mode="transient",
            dt=dt_val,
            nsteps=nsteps,
            scheme=scheme_name,
            total_time_sec=total_time_sec,
            output_interval=output_interval,
        )
        if progress_cb is not None:
            progress_cb(
                {
                    "event": "done",
                    "mode": "transient",
                    "step": steps_done,
                    "nsteps": nsteps,
                    "dt": dt_val,
                    "sim_time_sec": float(steps_done * dt_val),
                    "total_time_sec": total_time_sec,
                    "scheme": scheme_name,
                    "elapsed_sec": info.elapsed_sec,
                    "fraction": 1.0,
                    "converged": info.converged,
                }
            )
        return {
            "u": out_u,
            "v": out_v,
            "vor": out_vor,
            "div": out_div,
            "T": out_T,
            "ps": out_ps,
            "time": out_time,
            "info": info,
        }

    # ------------------------------------------------------------------
    # NetCDF4 and GRIB2 I/O helpers
    # ------------------------------------------------------------------

    @classmethod
    def _from_io_dict(
        cls,
        data: Mapping[str, Any],
        *,
        truncation: int | None = None,
        max_truncation: int | None = DEFAULT_MAX_TRUNCATION,
        max_nlev: int | None = DEFAULT_MAX_NLEV,
        allow_empty: bool = False,
        convert_units: bool = False,
        spectral_truncate: bool = False,
        warn_subtruncation: bool = True,
        resolved: Mapping[str, str | None] | None = None,
        fallback_shapes: Sequence[tuple[int, ...]] | None = None,
        **kwargs: Any,
    ) -> DryLBM:
        fields = data["fields"]
        attrs = data.get("attrs") or {}
        attrs_vtype_derived = bool(data.get("vertical_coord_type_derived", False))
        sigma = _validate_1d_coord(data.get("sigma"), "sigma")
        lat = _validate_1d_coord(data.get("lat"), "lat")
        lon = _validate_1d_coord(data.get("lon"), "lon")

        if resolved is None:
            resolved = resolve_fields(
                fields,
                BASIC_STATE_ALIASES,
                var_attrs=data.get("var_attrs"),
                kind="basic-state",
                allow_empty=allow_empty,
                convert_units=convert_units,
                stacklevel=4,
            )
            if convert_units:
                conv_fields, conv_attrs = _convert_resolved_fields_to_si(
                    fields, data.get("var_attrs"), resolved
                )
                data = {**data, "fields": conv_fields, "var_attrs": conv_attrs}
                fields = conv_fields

        selected, selected_var_vtypes, sigma = _extract_and_validate_resolved_fields(
            data,
            resolved,
            sigma=sigma,
            use_source_key_for_shape_errors=True,
            stacklevel=3,
        )

        if selected:
            infer_shapes: tuple[tuple[int, ...], ...] = tuple(
                a.shape for a in selected.values() if getattr(a, "ndim", None) in (2, 3)
            )
        elif fallback_shapes is not None:
            infer_shapes = tuple(s for s in fallback_shapes if len(s) in (2, 3))
        else:
            infer_shapes = tuple(
                a.shape for a in fields.values() if getattr(a, "ndim", None) in (2, 3)
            )
        nlev, nlat, nlon, truncation, saved_truncation = _infer_and_validate_io_grid(
            nlev=int(sigma.shape[0]) if sigma is not None else None,
            nlat=int(lat.shape[0]) if lat is not None else None,
            nlon=int(lon.shape[0]) if lon is not None else None,
            fallback_shapes=infer_shapes,
            attrs=attrs,
            truncation=truncation,
            max_nlev=max_nlev,
            max_truncation=max_truncation,
        )

        # OpenLBM C++ core uses surface-to-top (descending) sigma order.
        flip_sigma_input = False
        if sigma is not None:
            flip_sigma_input = _validate_sigma_values(sigma)
        sigma_ordered = (
            np.ascontiguousarray(sigma[::-1]) if sigma is not None and flip_sigma_input else sigma
        )

        init_kwargs = dict(kwargs)
        if "sigma_half" not in init_kwargs:
            sigma_half_raw = data.get("sigma_half")
            if sigma_half_raw is not None:
                sh_arr = np.asarray(sigma_half_raw, dtype=np.float64)
                if len(sh_arr) >= 2 and float(sh_arr[0]) < float(sh_arr[-1]):
                    sh_arr = np.ascontiguousarray(sh_arr[::-1])
                init_kwargs["sigma_half"] = sh_arr

        legacy_fallbacks: list[str] = []
        missing_attrs: list[str] = []
        override_args: list[str] = []

        if "vertical_scheme" not in init_kwargs:
            if "vertical_scheme" in attrs:
                init_kwargs["vertical_scheme"] = _parse_vertical_scheme(attrs["vertical_scheme"])
            else:
                # Legacy v0.1 NetCDF files, external datasets without vertical_scheme
                # metadata, and GRIB2 files default to LEGACY_MIDPOINT so existing
                # artifacts are never silently reinterpreted under Simmons-Burridge.
                init_kwargs["vertical_scheme"] = VerticalScheme.LEGACY_MIDPOINT
                missing_attrs.append("vertical_scheme")
                legacy_fallbacks.append("vertical_scheme=VerticalScheme.LEGACY_MIDPOINT")
                override_args.append("vertical_scheme=VerticalScheme.SIMMONS_BURRIDGE")

        if "hdiff_momentum_mode" not in init_kwargs:
            if "hdiff_momentum_mode" in attrs:
                init_kwargs["hdiff_momentum_mode"] = _parse_hdiff_momentum_mode(
                    attrs["hdiff_momentum_mode"]
                )
            else:
                # Older NetCDF/xarray files lacking hdiff_momentum_mode metadata
                # and GRIB2 files default to LEGACY so existing artifacts are never
                # silently reinterpreted under shifted momentum hyper-diffusion.
                init_kwargs["hdiff_momentum_mode"] = HdiffMomentumMode.LEGACY
                missing_attrs.append("hdiff_momentum_mode")
                legacy_fallbacks.append("hdiff_momentum_mode=HdiffMomentumMode.LEGACY")
                override_args.append("hdiff_momentum_mode=HdiffMomentumMode.SHIFTED")

        if legacy_fallbacks:
            warnings.warn(
                f"Input metadata is missing {', '.join(missing_attrs)}; defaulting to legacy v0.1 "
                f"physics ({', '.join(legacy_fallbacks)}) for backward compatibility. "
                f"Pass {', '.join(override_args)} explicitly to use modern defaults, or save "
                f"files with model.to_netcdf()/model.to_xarray() to persist physics metadata.",
                UserWarning,
                stacklevel=3,
            )

        caller_overrode_preset = "damping_preset" in init_kwargs
        if not caller_overrode_preset and "damping_preset" in attrs:
            init_kwargs["damping_preset"] = _parse_damping_preset(attrs["damping_preset"])

        if "hdiff_order" not in init_kwargs and "hdiff_order" in attrs:
            init_kwargs["hdiff_order"] = _validate_c_int(
                attrs["hdiff_order"], "hdiff_order", min_value=0, max_value=_INT32_MAX
            )

        if "pi_damping" not in init_kwargs and "pi_damping" in attrs:
            init_kwargs["pi_damping"] = _parse_persisted_float(
                attrs["pi_damping"], "pi_damping", allow_negative=False
            )

        if not caller_overrode_preset:
            if "hdiff_efold_sec" not in init_kwargs and "hdiff_efold_sec" in attrs:
                init_kwargs["hdiff_efold_sec"] = _parse_persisted_float(
                    attrs["hdiff_efold_sec"], "hdiff_efold_sec", allow_negative=True
                )

            persisted_profiles = data.get("damping_profiles") or {}
            profiles_to_restore = [
                pname
                for pname in DAMPING_PROFILE_NAMES
                if pname not in init_kwargs
                and pname in persisted_profiles
                and persisted_profiles[pname] is not None
            ]
            _validate_damping_profile_metadata(data, profiles_to_restore)
            for pname in profiles_to_restore:
                raw_profile = persisted_profiles[pname]
                arr = _unmask_float64(raw_profile)
                if arr.ndim != 1 or arr.shape != (nlev,):
                    raise ValueError(
                        f"Persisted damping profile '{pname}' must be 1D with length {nlev}, "
                        f"got shape {arr.shape}"
                    )
                if not np.all(np.isfinite(arr) & (arr >= 0.0)):
                    raise ValueError(
                        f"Persisted damping profile '{pname}' must contain only finite values >= 0"
                    )
                if flip_sigma_input:
                    arr = np.ascontiguousarray(arr[::-1])
                init_kwargs[pname] = arr

        if "physical_constants" not in init_kwargs:
            present_const_fields = [
                field
                for field in _PHYSICAL_CONSTANT_FIELDS
                if _PHYSICAL_CONSTANT_ATTR_KEYS[field] in attrs
            ]
            if present_const_fields:
                if len(present_const_fields) != len(_PHYSICAL_CONSTANT_FIELDS):
                    missing = [
                        _PHYSICAL_CONSTANT_ATTR_KEYS[field]
                        for field in _PHYSICAL_CONSTANT_FIELDS
                        if field not in present_const_fields
                    ]
                    raise ValueError(
                        "Incomplete persisted physical_constants metadata; missing "
                        f"{', '.join(missing)}. Provide all six physical_constants_* "
                        "attributes or pass physical_constants=... explicitly."
                    )
                parsed_constants = {
                    field: _parse_persisted_float(
                        attrs[_PHYSICAL_CONSTANT_ATTR_KEYS[field]],
                        _PHYSICAL_CONSTANT_ATTR_KEYS[field],
                        allow_negative=True,
                    )
                    for field in _PHYSICAL_CONSTANT_FIELDS
                }
                init_kwargs["physical_constants"] = _normalize_physical_constants(parsed_constants)

        model = cls(
            truncation=truncation,
            nlev=nlev,
            nlat=nlat,
            nlon=nlon,
            sigma=sigma_ordered,
            **init_kwargs,
        )

        try:
            oriented = model._orient_field_mapping(
                selected,
                sigma=sigma,
                lat=lat,
                lon=lon,
                attrs=attrs,
                var_vertical_coord_types=selected_var_vtypes,
                selected_keys=tuple(selected.keys()),
                attrs_vertical_coord_type_derived=attrs_vtype_derived,
            )
            if oriented:
                model.set_basic_state(
                    u=oriented.get("u"),
                    v=oriented.get("v"),
                    T=oriented.get("T"),
                    ps=oriented.get("ps"),
                    spectral_truncate=bool(spectral_truncate),
                    warn_subtruncation=warn_subtruncation,
                )
                if (
                    not spectral_truncate
                    and _saved_spectral_truncate(attrs) is True
                    and saved_truncation is not None
                    and model.truncation == saved_truncation
                ):
                    # Preserve accurate projection provenance for already-projected
                    # datasets without implicitly re-projecting the loaded fields.
                    model.spectral_truncate = True
        except BaseException:
            model.close()
            raise
        return model

    @classmethod
    def from_netcdf(
        cls,
        path: str | Path,
        *,
        truncation: int | None = None,
        max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
        max_truncation: int | None = DEFAULT_MAX_TRUNCATION,
        max_nlev: int | None = DEFAULT_MAX_NLEV,
        allow_empty: bool = False,
        convert_units: bool = False,
        **kwargs: Any,
    ) -> DryLBM:
        """Construct a :class:`DryLBM` and load its basic state from a NetCDF4 file.

        If ``truncation`` is omitted, recovers the saved valid ``truncation``
        global attribute when present; otherwise infers the largest quadratic
        truncation supported by both ``nlat`` and ``nlon``. Basic-state arrays
        are loaded raw by default (``spectral_truncate=False``); pass
        ``spectral_truncate=True`` to project onto truncation ``T``.
        Pass ``convert_units=True`` to convert recognized CF units (e.g.
        ``hPa``, ``degC``, ``km h-1``) to SI in memory; defaults to ``False``.

        Restores persisted ``vertical_scheme``, ``sigma_half``,
        ``hdiff_momentum_mode``, ``damping_preset``, ``hdiff_order``,
        ``hdiff_efold_sec``, ``pi_damping``, 1D per-level damping profiles
        (``rayleigh_vor``, ``rayleigh_div``, ``newtonian_T``), and custom
        ``physical_constants`` (saved as ``physical_constants_*`` attributes)
        when present. Explicit keyword arguments always override persisted
        file attributes.
        Files without a ``vertical_scheme`` attribute default to
        :attr:`VerticalScheme.LEGACY_MIDPOINT`, files without an
        ``hdiff_momentum_mode`` attribute (e.g. legacy v0.1 NetCDF files)
        default to :attr:`HdiffMomentumMode.LEGACY` (with a :class:`UserWarning`
        when ``vertical_scheme`` or ``hdiff_momentum_mode`` is omitted), files
        without damping metadata default to standard ``DryLBM`` damping
        settings, and files without ``physical_constants_*`` attributes use
        default Earth constants; pass ``vertical_scheme=VerticalScheme.SIMMONS_BURRIDGE``
        and/or
        ``hdiff_momentum_mode=HdiffMomentumMode.SHIFTED`` explicitly to migrate.
        """
        _preflight_transient_only_io(kwargs)
        data, resolved_meta, fallback_shapes = _load_metadata_first(
            path,
            backend="netcdf",
            alias_table=BASIC_STATE_ALIASES,
            kind="basic-state",
            allow_empty=allow_empty,
            max_bytes=max_bytes,
            convert_units=convert_units,
        )
        return cls._from_io_dict(
            data,
            truncation=truncation,
            max_truncation=max_truncation,
            max_nlev=max_nlev,
            allow_empty=allow_empty,
            resolved=resolved_meta,
            fallback_shapes=fallback_shapes,
            **kwargs,
        )

    @classmethod
    def from_grib(
        cls,
        path: str | Path,
        *,
        truncation: int | None = None,
        max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
        max_truncation: int | None = DEFAULT_MAX_TRUNCATION,
        max_nlev: int | None = DEFAULT_MAX_NLEV,
        allow_empty: bool = False,
        convert_units: bool = False,
        **kwargs: Any,
    ) -> DryLBM:
        """Construct a :class:`DryLBM` and load its basic state from a GRIB2 file.

        If ``truncation`` is omitted, infers the largest quadratic truncation
        supported by both ``nlat`` and ``nlon``. Basic-state arrays are loaded
        raw by default (``spectral_truncate=False``); pass
        ``spectral_truncate=True`` to project onto truncation ``T``.
        Pass ``convert_units=True`` to convert recognized CF units to SI in
        memory; defaults to ``False``.

        GRIB2 stores only full-level ``sigma`` values (not ``vertical_scheme``,
        ``sigma_half``, ``hdiff_momentum_mode``, or damping/hyper-diffusion
        settings), so imports default to :attr:`VerticalScheme.LEGACY_MIDPOINT`
        with arithmetic-midpoint interfaces and :attr:`HdiffMomentumMode.LEGACY`
        (emitting a :class:`UserWarning`), and default damping/hyper-diffusion
        settings. Pass ``vertical_scheme=...``, ``sigma_half=...``,
        ``hdiff_momentum_mode=...``, and damping options explicitly when
        importing non-legacy or custom-configured models. Non-default
        ``physical_constants`` must also be provided explicitly.
        """
        _preflight_transient_only_io(kwargs)
        return cls._from_io_dict(
            read_grib(path, max_bytes=max_bytes),
            truncation=truncation,
            max_truncation=max_truncation,
            max_nlev=max_nlev,
            allow_empty=allow_empty,
            convert_units=convert_units,
            **kwargs,
        )

    @classmethod
    def from_xarray(
        cls,
        dataset: Any,
        *,
        truncation: int | None = None,
        max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
        max_truncation: int | None = DEFAULT_MAX_TRUNCATION,
        max_nlev: int | None = DEFAULT_MAX_NLEV,
        allow_empty: bool = False,
        convert_units: bool = False,
        **kwargs: Any,
    ) -> DryLBM:
        """Construct a :class:`DryLBM` and load its basic state from an ``xarray.Dataset``.

        If ``truncation`` is omitted, recovers the saved valid ``truncation``
        dataset attribute when present; otherwise infers the largest quadratic
        truncation supported by both ``nlat`` and ``nlon``. Basic-state arrays
        are loaded raw by default (``spectral_truncate=False``); pass
        ``spectral_truncate=True`` to project onto truncation ``T``.

        Grid sizes, dimension limits (``max_nlev``, ``max_truncation``), and
        cumulative uncompressed ``float64`` byte size (``max_bytes``) are
        validated from dataset metadata before materializing any lazy
        ``DataArray.values``. Restores persisted ``vertical_scheme``,
        ``sigma_half``, ``hdiff_momentum_mode``, ``damping_preset``,
        ``hdiff_order``, ``hdiff_efold_sec``, ``pi_damping``, 1D per-level
        damping profiles (``rayleigh_vor``, ``rayleigh_div``, ``newtonian_T``),
        and custom ``physical_constants`` (saved as ``physical_constants_*``
        attributes) when present. Explicit keyword arguments always override
        persisted dataset attributes. Datasets without a ``vertical_scheme``
        attribute default to :attr:`VerticalScheme.LEGACY_MIDPOINT`, datasets
        without an ``hdiff_momentum_mode`` attribute default to
        :attr:`HdiffMomentumMode.LEGACY` (with a :class:`UserWarning` when
        ``vertical_scheme`` or ``hdiff_momentum_mode`` is omitted), datasets
        without damping metadata default to standard ``DryLBM`` damping
        settings, and datasets without ``physical_constants_*`` attributes use
        default Earth constants; pass overrides explicitly when needed.
        """
        _preflight_transient_only_io(kwargs)

        def _validate_xarray_grid_before_read(
            coord_lens: tuple[int | None, int | None, int | None],
            resolved_meta: Mapping[str, str | None],
            meta_shapes: Mapping[str, tuple[int, ...]],
            meta_dims: Mapping[str, tuple[str, ...]],
            time_dims: Collection[str],
        ) -> None:
            selected_shapes: list[tuple[int, ...]] = []
            for key in resolved_meta.values():
                if key is not None:
                    shape = meta_shapes[key]
                    _validate_selected_field_shape(
                        key, shape, dims=meta_dims.get(key), time_dims=time_dims
                    )
                    selected_shapes.append(shape)

            infer_shapes = (
                tuple(selected_shapes)
                if selected_shapes
                else (tuple(meta_shapes.values()) if allow_empty else ())
            )
            nlev_meta, nlat_meta, nlon_meta = coord_lens
            nlev_meta, nlat_meta, nlon_meta, eff_trunc, _ = _infer_and_validate_io_grid(
                nlev=nlev_meta,
                nlat=nlat_meta,
                nlon=nlon_meta,
                fallback_shapes=infer_shapes,
                attrs=dict(getattr(dataset, "attrs", {}) or {}),
                truncation=truncation,
                max_nlev=max_nlev,
                max_truncation=max_truncation,
            )
            _validate_dimensions(eff_trunc, nlev_meta, nlat_meta, nlon_meta)

        data, resolved_meta, fallback_shapes = _load_metadata_first(
            dataset,
            backend="xarray",
            alias_table=BASIC_STATE_ALIASES,
            kind="basic-state",
            allow_empty=allow_empty,
            max_bytes=max_bytes,
            convert_units=convert_units,
            pre_read_validate=_validate_xarray_grid_before_read,
        )
        return cls._from_io_dict(
            data,
            truncation=truncation,
            max_truncation=max_truncation,
            max_nlev=max_nlev,
            allow_empty=allow_empty,
            resolved=resolved_meta,
            fallback_shapes=fallback_shapes,
            **kwargs,
        )

    def _resolve_longitude_permutation(self, lon: np.ndarray | None) -> np.ndarray | None:
        if lon is None:
            return None

        lon_arr = np.asarray(lon, dtype=np.float64)
        if lon_arr.ndim != 1:
            raise ValueError(f"Expected 1D longitude coordinate, got shape {lon_arr.shape}")
        if len(lon_arr) != self.nlon:
            raise ValueError(
                f"Longitude coordinate length {len(lon_arr)} does not match model nlon={self.nlon}"
            )
        if not np.all(np.isfinite(lon_arr)):
            raise ValueError("Longitude coordinate contains non-finite (NaN or Inf) values")

        dlon = 360.0 / self.nlon
        tol = min(_LON_MATCH_TOL_DEG, 0.25 * dlon)

        def _wrap_360(angles: np.ndarray) -> np.ndarray:
            wrapped = np.mod(angles, 360.0)
            wrapped = np.where((360.0 - wrapped) <= tol, 0.0, wrapped)
            return np.where(wrapped == 0.0, 0.0, wrapped)

        target_lon = _wrap_360(np.asarray(self.lon, dtype=np.float64))
        wrapped_in = _wrap_360(lon_arr)

        order_in = np.argsort(wrapped_in, kind="stable")
        sorted_in = wrapped_in[order_in]
        if self.nlon > 1:
            gaps = np.diff(sorted_in)
            wrap_gap = 360.0 - sorted_in[-1] + sorted_in[0]
            if np.any(gaps <= tol) or wrap_gap <= tol:
                raise ValueError(
                    "Longitude coordinate contains duplicate wrapped longitudes "
                    f"(within {tol:.3e} deg tolerance)"
                )

        order_target = np.argsort(target_lon, kind="stable")
        inv_target = np.empty_like(order_target)
        inv_target[order_target] = np.arange(self.nlon)
        perm = order_in[inv_target]

        diff = np.abs(((lon_arr[perm] - target_lon + 180.0) % 360.0) - 180.0)
        max_diff = float(np.max(diff))
        if max_diff > tol:
            raise ValueError(
                f"Input longitude grid does not match model [0, 360) grid within "
                f"{tol:.3e} deg tolerance (max deviation {max_diff:.6g} deg; "
                f"dlon={dlon:.6g} deg)"
            )

        if np.array_equal(perm, np.arange(self.nlon)):
            return None
        return perm

    def _resolve_latitude_flip(self, lat: np.ndarray | None) -> bool:
        if lat is None:
            return False

        lat_arr = _validate_1d_coord(lat, "lat")
        assert lat_arr is not None  # noqa: S101
        if len(lat_arr) != self.nlat:
            raise ValueError(
                f"Latitude coordinate length {len(lat_arr)} does not match model nlat={self.nlat}"
            )
        if not np.all(np.isfinite(lat_arr)):
            raise ValueError("Latitude coordinate contains non-finite (NaN or Inf) values")

        target_lat = np.asarray(self.lat, dtype=np.float64)
        if self.nlat >= 2:
            diffs = np.diff(lat_arr)
            is_inc = bool(np.all(diffs > 0.0))
            is_dec = bool(np.all(diffs < 0.0))
            if not (is_inc or is_dec):
                raise ValueError("Latitude coordinate must be strictly monotonic")
            target_inc = float(target_lat[0]) < float(target_lat[-1])
            flip_lat = is_inc != target_inc
            expected_lat = target_lat[::-1] if flip_lat else target_lat
        else:
            flip_lat = False
            expected_lat = target_lat

        max_diff = float(np.max(np.abs(lat_arr - expected_lat)))
        if max_diff > _LAT_MATCH_TOL_DEG:
            raise ValueError(
                f"Input latitude grid does not match model Gauss-Legendre latitudes "
                f"within {_LAT_MATCH_TOL_DEG:.3e} deg tolerance "
                f"(max deviation {max_diff:.6g} deg); "
                f"regrid the input onto the model's Gaussian latitudes before loading "
                f"(e.g. via openlbm.reanalysis.regrid_horizontal_to_gaussian or "
                f"openlbm.reanalysis.prepare_basic_state)"
            )
        return flip_lat

    def _resolve_sigma_flip(
        self,
        sigma: np.ndarray | None,
        *,
        attrs: Mapping[str, Any] | None = None,
        var_vertical_coord_types: Mapping[str, str] | None = None,
        selected_keys: Collection[str] | None = None,
        attrs_vertical_coord_type_derived: bool = False,
    ) -> bool:
        _validate_vertical_coord_types(
            attrs,
            var_vertical_coord_types=var_vertical_coord_types,
            selected_keys=selected_keys,
            attrs_vertical_coord_type_derived=attrs_vertical_coord_type_derived,
        )
        if sigma is None:
            return False

        sigma_arr = _validate_1d_coord(sigma, "sigma")
        assert sigma_arr is not None  # noqa: S101
        if len(sigma_arr) != self.nlev:
            raise ValueError(
                f"Sigma coordinate length {len(sigma_arr)} does not match model nlev={self.nlev}"
            )
        is_inc = _validate_sigma_values(sigma_arr)

        target_sigma = np.asarray(self.sigma, dtype=np.float64)
        if self.nlev >= 2:
            min_dsigma = float(np.min(np.abs(np.diff(target_sigma))))
            tol = min(_SIGMA_MATCH_TOL, 0.25 * min_dsigma)
            target_inc = float(target_sigma[0]) < float(target_sigma[-1])
            flip_sigma = is_inc != target_inc
            expected_sigma = target_sigma[::-1] if flip_sigma else target_sigma
        else:
            tol = _SIGMA_MATCH_TOL
            flip_sigma = False
            expected_sigma = target_sigma

        max_diff = float(np.max(np.abs(sigma_arr - expected_sigma)))
        if max_diff > tol:
            raise ValueError(
                f"Input sigma levels do not match model.sigma within "
                f"{tol:.3e} tolerance (max deviation {max_diff:.6g}); "
                f"interpolate the input onto model.sigma before loading "
                f"(e.g. via openlbm.reanalysis.interpolate_pressure_to_sigma, "
                f"openlbm.reanalysis.interpolate_hybrid_to_sigma, or "
                f"openlbm.reanalysis.prepare_basic_state)"
            )
        return flip_sigma

    def _orient_field_mapping(
        self,
        fields: Mapping[str, Any],
        *,
        sigma: np.ndarray | None,
        lat: np.ndarray | None,
        lon: np.ndarray | None = None,
        attrs: Mapping[str, Any] | None = None,
        var_vertical_coord_types: Mapping[str, str] | None = None,
        selected_keys: Collection[str] | None = None,
        attrs_vertical_coord_type_derived: bool = False,
    ) -> dict[str, np.ndarray]:
        flip_sigma = self._resolve_sigma_flip(
            sigma,
            attrs=attrs,
            var_vertical_coord_types=var_vertical_coord_types,
            selected_keys=selected_keys,
            attrs_vertical_coord_type_derived=attrs_vertical_coord_type_derived,
        )
        flip_lat = self._resolve_latitude_flip(lat)
        lon_perm = self._resolve_longitude_permutation(lon)
        oriented: dict[str, np.ndarray] = {}
        for name, val in fields.items():
            arr = _unmask_float64(val)
            if flip_sigma and arr.ndim == 3:
                arr = np.flip(arr, axis=0)
            if flip_lat and arr.ndim >= 2:
                arr = np.flip(arr, axis=-2)
            if lon_perm is not None and arr.ndim >= 2:
                if arr.shape[-1] != self.nlon:
                    raise ValueError(
                        f"Field '{name}' longitude axis size {arr.shape[-1]} "
                        f"does not match model nlon={self.nlon}"
                    )
                arr = np.take(arr, lon_perm, axis=-1)
            oriented[name] = np.ascontiguousarray(arr)
        return oriented

    def orient_fields(self, data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        """Orient fields from an I/O dict (NetCDF4/GRIB2/xarray) to match this model's axes."""
        fields = data["fields"]
        attrs = data.get("attrs")
        var_vtypes = data.get("var_vertical_coord_types")
        attrs_vtype_derived = bool(data.get("vertical_coord_type_derived", False))
        selected_keys = tuple(fields.keys())
        _validate_vertical_coord_types(
            attrs,
            var_vertical_coord_types=var_vtypes,
            selected_keys=selected_keys,
            attrs_vertical_coord_type_derived=attrs_vtype_derived,
        )
        _validate_io_field_axes(data, selected_keys)
        sigma = _resolve_selected_sigma(
            data.get("sigma"),
            {k: _unmask_float64(v) for k, v in fields.items()},
            data.get("var_sigma"),
        )
        return self._orient_field_mapping(
            fields,
            sigma=sigma,
            lat=data.get("lat"),
            lon=data.get("lon"),
            attrs=attrs,
            var_vertical_coord_types=var_vtypes,
            selected_keys=selected_keys,
            attrs_vertical_coord_type_derived=attrs_vtype_derived,
        )

    def _read_forcing_from_io_dict(
        self,
        data: Mapping[str, Any],
        *,
        allow_empty: bool = False,
        convert_units: bool = False,
        resolved: Mapping[str, str | None] | None = None,
    ) -> dict[str, np.ndarray | None]:
        if resolved is None:
            resolved = resolve_fields(
                data["fields"],
                FORCING_ALIASES,
                var_attrs=data.get("var_attrs"),
                metadata_required_aliases=METADATA_REQUIRED_FORCING_ALIASES,
                kind="forcing",
                allow_empty=allow_empty,
                convert_units=convert_units,
                stacklevel=4,
            )
            if convert_units:
                conv_fields, conv_attrs = _convert_resolved_fields_to_si(
                    data["fields"], data.get("var_attrs"), resolved
                )
                data = {**data, "fields": conv_fields, "var_attrs": conv_attrs}
        attrs = data.get("attrs") or {}
        attrs_vtype_derived = bool(data.get("vertical_coord_type_derived", False))
        selected, selected_var_vtypes, sigma = _extract_and_validate_resolved_fields(
            data,
            resolved,
            sigma=data.get("sigma"),
            use_source_key_for_shape_errors=False,
            stacklevel=3,
        )
        oriented = self._orient_field_mapping(
            selected,
            sigma=sigma,
            lat=data.get("lat"),
            lon=data.get("lon"),
            attrs=attrs,
            var_vertical_coord_types=selected_var_vtypes,
            selected_keys=tuple(selected.keys()),
            attrs_vertical_coord_type_derived=attrs_vtype_derived,
        )
        return {
            "forcing_vor": oriented.get("forcing_vor"),
            "forcing_div": oriented.get("forcing_div"),
            "forcing_T": oriented.get("forcing_T"),
            "forcing_ps": oriented.get("forcing_ps"),
        }

    def read_forcing(
        self,
        path: str | Path,
        allow_empty: bool = False,
        *,
        max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
        convert_units: bool = False,
    ) -> dict[str, np.ndarray | None]:
        """Read and orient forcing fields from a NetCDF4 or GRIB2 file.

        Resolves variables to ``forcing_vor``, ``forcing_div``, ``forcing_T``,
        and ``forcing_ps`` using :data:`~openlbm.io.FORCING_ALIASES` and CF-1.8
        tendency ``standard_name`` / SI ``units`` metadata. Short ambiguous
        names such as ``q``/``Q`` or ``q1`` require explicit temperature-tendency
        ``standard_name`` or SI ``units`` (``K s-1``) so metadata-free specific
        humidity is never coerced into heating. Pass ``convert_units=True`` to
        convert recognized CF tendency units (e.g. ``K day-1``) to SI in memory;
        defaults to ``False``.

        .. note::
            Legacy forcing files that used bare state names (``T``, ``vor``,
            ``div``, ``ps``) without tendency metadata are no longer accepted
            implicitly; rename them to ``forcing_T``, ``forcing_vor``,
            ``forcing_div``, and ``forcing_ps`` (or attach explicit CF-1.8
            tendency ``standard_name`` and SI tendency ``units``).
        """
        p = Path(path)
        if is_grib_path(p):
            data = read_grib(p, max_bytes=max_bytes)
            return self._read_forcing_from_io_dict(
                data, allow_empty=allow_empty, convert_units=convert_units
            )

        data, resolved_meta, _fallback_shapes = _load_metadata_first(
            p,
            backend="netcdf",
            alias_table=FORCING_ALIASES,
            metadata_required_aliases=METADATA_REQUIRED_FORCING_ALIASES,
            kind="forcing",
            allow_empty=allow_empty,
            max_bytes=max_bytes,
            convert_units=convert_units,
        )
        return self._read_forcing_from_io_dict(
            data, allow_empty=allow_empty, resolved=resolved_meta
        )

    def read_forcing_xarray(
        self,
        dataset: Any,
        allow_empty: bool = False,
        *,
        max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
        convert_units: bool = False,
    ) -> dict[str, np.ndarray | None]:
        """Read and orient forcing fields from an ``xarray.Dataset``.

        Resolves variables to ``forcing_vor``, ``forcing_div``, ``forcing_T``,
        and ``forcing_ps`` using :data:`~openlbm.io.FORCING_ALIASES` and CF-1.8
        tendency ``standard_name`` / SI ``units`` metadata, applying the same
        axis, unit, and orientation checks as :meth:`read_forcing`. Pass
        ``convert_units=True`` to convert recognized CF tendency units (e.g.
        ``K day-1``) to SI in memory; defaults to ``False``.
        """
        data, resolved_meta, _fallback_shapes = _load_metadata_first(
            dataset,
            backend="xarray",
            alias_table=FORCING_ALIASES,
            metadata_required_aliases=METADATA_REQUIRED_FORCING_ALIASES,
            kind="forcing",
            allow_empty=allow_empty,
            max_bytes=max_bytes,
            convert_units=convert_units,
        )
        return self._read_forcing_from_io_dict(
            data, allow_empty=allow_empty, resolved=resolved_meta
        )

    def _read_state_metadata_first(
        self,
        source: Any,
        *,
        backend: Literal["netcdf", "xarray"],
        idx: int,
        allow_empty: bool,
        max_bytes: int | None,
        convert_units: bool = False,
        stacklevel: int = 4,
    ) -> dict[str, np.ndarray | None]:
        """Resolve, time-slice lazily, validate, and orient a state from NetCDF4 or xarray."""
        limit_bytes = _validate_max_bytes(max_bytes)
        ctx: AbstractContextManager[Any]
        inspect_vars: Callable[
            [Any],
            tuple[
                dict[str, tuple[int, ...]],
                dict[str, tuple[str, ...]],
                dict[str, dict[str, Any]],
                Collection[str],
            ],
        ]
        read_selected: Callable[..., dict[str, Any]]
        if backend == "netcdf":
            ctx = _open_netcdf_dataset(source)
            coord_attr = "variables"
            inspect_vars = _inspect_netcdf_data_vars
            read_selected = _read_netcdf_dataset
        elif backend == "xarray":
            ctx = nullcontext(source)
            coord_attr = "coords"
            inspect_vars = _inspect_xarray_data_vars
            read_selected = _from_xarray
        else:
            raise ValueError(f"Unsupported state loader backend: {backend!r}")

        with ctx as ds:
            _validate_1d_coord_shapes_from_mapping(getattr(ds, coord_attr))
            meta_shapes, meta_dims, meta_attrs, time_dims = inspect_vars(ds)
            meta_ndims = {name: len(shape) for name, shape in meta_shapes.items()}
            resolved = resolve_fields(
                meta_shapes,
                STATE_ALIASES,
                var_attrs=meta_attrs,
                kind="state",
                allow_empty=allow_empty,
                convert_units=convert_units,
                warn_unrecognized=False,
                field_ndims=meta_ndims,
            )
            time_slices: dict[str, int] = {}
            for target_name, key in resolved.items():
                if key is None:
                    continue
                shape = meta_shapes[key]
                dims = meta_dims[key]
                expected_ndim = 2 if target_name == "ps" else 3
                if len(dims) == expected_ndim + 1 and dims and _is_time_dim(dims[0], time_dims):
                    ntime = int(shape[0])
                    if idx < -ntime or idx >= ntime:
                        raise ValueError(
                            f"time_index={idx} is out of bounds for field '{target_name}' "
                            f"with time dimension of length {ntime}"
                        )
                    time_slices[key] = idx
                    post_shape = shape[1:]
                elif (
                    len(dims) == expected_ndim
                    and dims
                    and _is_time_dim(dims[0], time_dims)
                    and shape[0] > 1
                ):
                    raise ValueError(
                        f"State field '{target_name}' has a multi-timestep leading time "
                        f"dimension '{dims[0]}' of length {shape[0]} (shape {shape}) instead "
                        f"of a vertical level dimension"
                    )
                else:
                    if idx not in (0, -1):
                        raise ValueError(
                            f"time_index={idx} cannot be applied to single-snapshot field "
                            f"'{target_name}' without a time dimension"
                        )
                    post_shape = shape
                if len(post_shape) != expected_ndim:
                    raise ValueError(
                        f"State field '{target_name}' must be {expected_ndim}D after time "
                        f"selection, got shape {post_shape}"
                    )
            selected_vars = tuple(key for key in resolved.values() if key is not None)
            data = read_selected(
                ds,
                max_bytes=limit_bytes,
                variables=selected_vars,
                time_slices=time_slices,
            )

        resolve_fields(
            meta_shapes,
            STATE_ALIASES,
            var_attrs=meta_attrs,
            kind="state",
            allow_empty=allow_empty,
            convert_units=convert_units,
            warn_unrecognized=True,
            field_ndims=meta_ndims,
            stacklevel=stacklevel,
        )
        attrs = data.get("attrs") or {}
        attrs_vtype_derived = bool(data.get("vertical_coord_type_derived", False))
        _validate_selected_time_axes(data, selected_vars)
        if convert_units:
            conv_fields, conv_attrs = _convert_resolved_fields_to_si(
                data["fields"],
                data.get("var_attrs"),
                resolved,
                scale_only=True,
            )
            data = {**data, "fields": conv_fields, "var_attrs": conv_attrs}
        selected, selected_var_vtypes, sigma = _extract_and_validate_resolved_fields(
            data,
            resolved,
            sigma=data.get("sigma"),
            use_source_key_for_shape_errors=False,
            stacklevel=2,
        )
        oriented = self._orient_field_mapping(
            selected,
            sigma=sigma,
            lat=data.get("lat"),
            lon=data.get("lon"),
            attrs=attrs,
            var_vertical_coord_types=selected_var_vtypes,
            selected_keys=tuple(k for k, a in selected.items() if a.ndim == 3),
            attrs_vertical_coord_type_derived=attrs_vtype_derived,
        )
        return {
            "u": oriented.get("u"),
            "v": oriented.get("v"),
            "vor": oriented.get("vor"),
            "div": oriented.get("div"),
            "T": oriented.get("T"),
            "ps": oriented.get("ps"),
        }

    def read_state_xarray(
        self,
        dataset: Any,
        *,
        time_index: int = -1,
        allow_empty: bool = False,
        max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
        convert_units: bool = False,
    ) -> dict[str, np.ndarray | None]:
        """Read and orient a grid-space perturbation state from an ``xarray.Dataset``.

        Resolves variables to ``u``, ``v``, ``vor``, ``div``, ``T``, and ``ps``
        using :data:`~openlbm.io.STATE_ALIASES`. When loading a multi-step
        trajectory Dataset with a leading time dimension, selects ``time_index``
        (default ``-1``, the final saved snapshot) lazily before materializing
        array values, and applies the same vertical-axis, unit, and orientation
        checks as :meth:`read_state`. Pass ``convert_units=True`` to convert
        recognized CF units to SI in memory using scale-only conversion for
        perturbations (e.g. ``degC`` temperature perturbations convert 1:1 to
        ``K`` without adding ``273.15 K``); defaults to ``False``.
        """
        idx = _require_int(time_index, "time_index")
        return self._read_state_metadata_first(
            dataset,
            backend="xarray",
            idx=idx,
            allow_empty=allow_empty,
            max_bytes=max_bytes,
            convert_units=convert_units,
            stacklevel=4,
        )

    def read_state(
        self,
        path: str | Path,
        *,
        time_index: int = -1,
        allow_empty: bool = False,
        max_bytes: int | None = DEFAULT_MAX_IO_BYTES,
        convert_units: bool = False,
    ) -> dict[str, np.ndarray | None]:
        """Read and orient a grid-space perturbation state from NetCDF4 or GRIB2.

        Resolves variables to ``u``, ``v``, ``vor``, ``div``, ``T``, and ``ps``
        using :data:`~openlbm.io.STATE_ALIASES`. When loading a multi-step
        NetCDF trajectory file with a leading ``time`` dimension, selects
        ``time_index`` (default ``-1``, the final saved snapshot). Pass
        ``convert_units=True`` to convert recognized CF units to SI in memory
        using scale-only conversion for perturbations (e.g. ``degC``
        temperature perturbations convert 1:1 to ``K`` without adding
        ``273.15 K``); defaults to ``False``.
        """
        idx = _require_int(time_index, "time_index")

        p = Path(path)
        if not is_grib_path(p):
            return self._read_state_metadata_first(
                p,
                backend="netcdf",
                idx=idx,
                allow_empty=allow_empty,
                max_bytes=max_bytes,
                convert_units=convert_units,
                stacklevel=4,
            )

        data = read_grib(p, max_bytes=max_bytes)
        resolved = resolve_fields(
            data["fields"],
            STATE_ALIASES,
            var_attrs=data.get("var_attrs"),
            kind="state",
            allow_empty=allow_empty,
            convert_units=convert_units,
            stacklevel=3,
        )
        attrs = data.get("attrs") or {}
        var_vtypes = data.get("var_vertical_coord_types")
        attrs_vtype_derived = bool(data.get("vertical_coord_type_derived", False))

        sliced_fields: dict[str, np.ndarray] = dict(data["fields"])
        sliced_2d_keys: set[str] = set()

        for target_name, key in resolved.items():
            if key is None:
                continue
            arr = _unmask_float64(data["fields"][key])
            expected_ndim = 2 if target_name == "ps" else 3
            if idx not in (0, -1):
                raise ValueError(
                    f"time_index={idx} cannot be applied to single-snapshot field "
                    f"'{target_name}' without a time dimension"
                )
            if arr.ndim != expected_ndim:
                raise ValueError(
                    f"State field '{target_name}' must be {expected_ndim}D after time "
                    f"selection, got shape {arr.shape}"
                )
            sliced_fields[key] = arr
            if arr.ndim == 2:
                sliced_2d_keys.add(key)

        sliced_var_vtypes = (
            {k: v for k, v in var_vtypes.items() if k not in sliced_2d_keys}
            if var_vtypes is not None
            else None
        )
        sliced_data = {
            **data,
            "fields": sliced_fields,
            "var_vertical_coord_types": sliced_var_vtypes,
        }
        if convert_units:
            conv_fields, conv_attrs = _convert_resolved_fields_to_si(
                sliced_data["fields"],
                sliced_data.get("var_attrs"),
                resolved,
                scale_only=True,
            )
            sliced_data = {**sliced_data, "fields": conv_fields, "var_attrs": conv_attrs}
        selected, selected_var_vtypes, sigma = _extract_and_validate_resolved_fields(
            sliced_data,
            resolved,
            sigma=data.get("sigma"),
            use_source_key_for_shape_errors=False,
            stacklevel=2,
        )
        oriented = self._orient_field_mapping(
            selected,
            sigma=sigma,
            lat=data.get("lat"),
            lon=data.get("lon"),
            attrs=attrs,
            var_vertical_coord_types=selected_var_vtypes,
            selected_keys=tuple(k for k, a in selected.items() if a.ndim == 3),
            attrs_vertical_coord_type_derived=attrs_vtype_derived,
        )
        return {
            "u": oriented.get("u"),
            "v": oriented.get("v"),
            "vor": oriented.get("vor"),
            "div": oriented.get("div"),
            "T": oriented.get("T"),
            "ps": oriented.get("ps"),
        }

    def _extract_array_fields(self, result: Mapping[str, Any] | None) -> dict[str, np.ndarray]:
        src = result if result is not None else self.get_basic_state()
        return {k: v for k, v in src.items() if k != "time" and isinstance(v, np.ndarray)}

    def _extract_time_coord(self, result: Mapping[str, Any] | None) -> np.ndarray | None:
        if result is None:
            return None
        t = result.get("time")
        return t if isinstance(t, np.ndarray) else None

    def _extract_result_attrs(self, result: Mapping[str, Any] | None) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "truncation": self.truncation,
            "nlev": self.nlev,
            "vertical_scheme": self.vertical_scheme.name.lower(),
            "hdiff_momentum_mode": self.hdiff_momentum_mode.name.lower(),
            "damping_preset": self.damping_preset,
            "hdiff_order": int(self.hdiff_order),
            "hdiff_efold_sec": float(self.hdiff_efold_sec),
            "pi_damping": float(self.pi_damping),
        }
        if self._has_custom_physical_constants:
            for field in _PHYSICAL_CONSTANT_FIELDS:
                meta[_PHYSICAL_CONSTANT_ATTR_KEYS[field]] = float(
                    self._resolved_physical_config[field]
                )
        if result is None:
            # Projection provenance applies only to the model's actual basic-state
            # snapshot, never to caller-supplied arbitrary result mappings.
            meta["spectral_truncate"] = bool(self.spectral_truncate)
        if result is not None and isinstance(result.get("info"), SolveInfo):
            info: SolveInfo = result["info"]
            if info.mode == "transient":
                meta["mode"] = "transient"
                if info.dt is not None:
                    meta["dt"] = float(info.dt)
                if info.nsteps is not None:
                    meta["nsteps"] = int(info.nsteps)
                if info.scheme is not None:
                    meta["scheme"] = str(info.scheme)
                if info.total_time_sec is not None:
                    meta["total_time_sec"] = float(info.total_time_sec)
                if info.output_interval is not None:
                    meta["output_interval"] = int(info.output_interval)
                meta["matvecs"] = int(info.matvecs)
                meta["rel_residual"] = float(info.rel_residual)
                meta["abs_residual"] = float(info.abs_residual)
                meta["elapsed_sec"] = float(info.elapsed_sec)
            else:
                meta.update(
                    {
                        "converged": int(info.converged),
                        "iterations": int(info.iterations),
                        "matvecs": int(info.matvecs),
                        "rel_residual": float(info.rel_residual),
                        "abs_residual": float(info.abs_residual),
                        "elapsed_sec": float(info.elapsed_sec),
                    }
                )
                if info.pinned_converged is not None:
                    meta["pinned_converged"] = int(info.pinned_converged)
                if info.pinned_rel_residual is not None:
                    meta["pinned_rel_residual"] = float(info.pinned_rel_residual)
                if info.pinned_abs_residual is not None:
                    meta["pinned_abs_residual"] = float(info.pinned_abs_residual)
                if info.residual_norm is not None:
                    meta["residual_norm"] = str(info.residual_norm)
                optional_residuals = {
                    "scaled_rel_residual": info.scaled_rel_residual,
                    "scaled_abs_residual": info.scaled_abs_residual,
                    "unscaled_rel_residual": info.unscaled_rel_residual,
                    "unscaled_abs_residual": info.unscaled_abs_residual,
                    "vor_rel_residual": info.vor_rel_residual,
                    "div_rel_residual": info.div_rel_residual,
                    "T_rel_residual": info.T_rel_residual,
                    "pi_rel_residual": info.pi_rel_residual,
                    "vor_abs_residual": info.vor_abs_residual,
                    "div_abs_residual": info.div_abs_residual,
                    "T_abs_residual": info.T_abs_residual,
                    "pi_abs_residual": info.pi_abs_residual,
                }
                for key, val in optional_residuals.items():
                    if val is not None:
                        meta[key] = float(val)
        return meta

    def to_netcdf(
        self,
        path: str | Path,
        result: Mapping[str, Any] | None = None,
        *,
        time_origin: str | None = None,
        calendar: str = "proleptic_gregorian",
        attrs: Mapping[str, Any] | None = None,
        zlib: bool = True,
        complevel: int = 4,
        shuffle: bool = True,
        chunksizes: Mapping[str, Sequence[int] | None] | Sequence[int] | None = None,
    ) -> Path:
        """Write model output (or current basic state) to a NetCDF4 file.

        Persists vertical-grid metadata (``sigma_half``, ``vertical_scheme``),
        damping/hyper-diffusion settings (``hdiff_momentum_mode``,
        ``damping_preset``, ``hdiff_order``, ``hdiff_efold_sec``,
        ``pi_damping``, and 1D damping profiles), and custom
        ``physical_constants`` (as ``physical_constants_*`` global attributes
        for ``radius``, ``omega``, ``gravity``, ``r_gas``, ``cp``, and
        ``p_ref``) so :meth:`from_netcdf` restores them automatically. Runtime
        options such as ``transient_only`` and ``num_threads`` are not
        persisted.

        NetCDF4 storage options ``zlib``, ``complevel``, ``shuffle``, and
        ``chunksizes`` are forwarded directly to :func:`write_netcdf`.
        """
        fields = self._extract_array_fields(result)
        time = self._extract_time_coord(result)
        meta = self._extract_result_attrs(result)
        if attrs:
            meta.update(attrs)
        return write_netcdf(
            path,
            fields,
            sigma=self.sigma,
            sigma_half=self.sigma_half,
            lat=self.lat,
            lon=self.lon,
            time=time,
            time_origin=time_origin,
            calendar=calendar,
            attrs=meta,
            damping_profiles=self.get_damping_profiles(),
            zlib=zlib,
            complevel=complevel,
            shuffle=shuffle,
            chunksizes=chunksizes,
        )

    def _warn_if_grib_nonroundtrippable(self) -> None:
        flags = _check_grib_nonroundtrippable_config(
            vertical_scheme=self.vertical_scheme,
            hdiff_momentum_mode=self.hdiff_momentum_mode,
            sigma=self.sigma,
            sigma_half=self.sigma_half,
            damping_preset=self.damping_preset,
            hdiff_order=self.hdiff_order,
            hdiff_efold_sec=self.hdiff_efold_sec,
            pi_damping=self.pi_damping,
            has_custom_damping_profiles=bool(self._has_custom_damping_profiles),
        )
        has_custom_physical_constants = self._has_custom_physical_constants

        if any(flags.values()) or has_custom_physical_constants:
            lost: list[str] = []
            reimport_args: list[str] = []
            if flags["is_non_legacy_scheme"]:
                lost.append(f"vertical_scheme={self.vertical_scheme.name.lower()!r}")
                reimport_args.append(f"vertical_scheme=VerticalScheme.{self.vertical_scheme.name}")
            if flags["has_non_midpoint_interfaces"]:
                lost.append("non-midpoint sigma_half interfaces")
                reimport_args.append("sigma_half=...")
            if flags["is_non_legacy_hdiff"]:
                lost.append(f"hdiff_momentum_mode={self.hdiff_momentum_mode.name.lower()!r}")
                reimport_args.append(
                    f"hdiff_momentum_mode=HdiffMomentumMode.{self.hdiff_momentum_mode.name}"
                )
            if flags["is_non_default_preset"]:
                lost.append(f"damping_preset={self.damping_preset!r}")
                reimport_args.append(f"damping_preset={self.damping_preset!r}")
            if flags["is_non_default_hdiff_order"]:
                lost.append(f"hdiff_order={self.hdiff_order}")
                reimport_args.append(f"hdiff_order={self.hdiff_order}")
            if flags["is_non_default_hdiff_efold"]:
                lost.append(f"hdiff_efold_sec={self.hdiff_efold_sec:g}")
                reimport_args.append(f"hdiff_efold_sec={self.hdiff_efold_sec:g}")
            if flags["is_non_default_pi_damping"]:
                lost.append(f"pi_damping={self.pi_damping:g}")
                reimport_args.append(f"pi_damping={self.pi_damping:g}")
            if flags["has_custom_damping_profiles"]:
                lost.append("custom 1D damping profiles")
                reimport_args.append("rayleigh_vor=.../rayleigh_div=.../newtonian_T=...")
            if has_custom_physical_constants:
                lost.append("custom physical_constants")
                reimport_args.append("physical_constants=...")
            warnings.warn(
                f"GRIB2 output does not store {', '.join(lost)}; reloading via "
                f"DryLBM.from_grib() defaults to VerticalScheme.LEGACY_MIDPOINT with "
                f"arithmetic-midpoint interfaces, HdiffMomentumMode.LEGACY, default "
                f"damping/hyper-diffusion settings, and default Earth physical_constants. Pass "
                f"{', '.join(reimport_args)} explicitly on import, or use "
                f"to_netcdf()/to_xarray() to retain supported vertical-grid, "
                f"damping/hyper-diffusion, and custom physical_constants metadata.",
                UserWarning,
                stacklevel=3,
            )

    def to_grib(
        self,
        path: str | Path,
        result: Mapping[str, Any] | None = None,
        *,
        bits_per_value: int = 24,
    ) -> Path:
        """Write model output (or current basic state) to a GRIB2 file.

        Emits a :class:`UserWarning` when the model uses a non-legacy
        ``vertical_scheme``, non-midpoint ``sigma_half`` interfaces, a
        non-legacy ``hdiff_momentum_mode``, non-default damping or
        hyper-diffusion settings, or custom ``physical_constants``, since GRIB2
        stores only full-level ``sigma`` values. Also warns when exporting
        transient results (which drop custom transient metadata and, for
        multi-step trajectories, write only the final snapshot). Pass those
        options explicitly to :meth:`from_grib`, or use :meth:`to_netcdf` /
        :meth:`to_xarray` to retain supported vertical-grid, damping,
        physical-constant, and transient metadata.
        """
        self._warn_if_grib_nonroundtrippable()
        fields = self._extract_array_fields(result)
        time = self._extract_time_coord(result)
        info = result.get("info") if result is not None else None
        is_transient = isinstance(info, SolveInfo) and info.mode == "transient"
        if time is not None:
            warnings.warn(
                f"GRIB2 output does not support multi-step trajectories ({len(time)} time steps) "
                "or custom transient run metadata; writing only the final snapshot "
                f"(t={float(time[-1]):g}s) and dropping transient metadata. "
                "Use to_netcdf()/to_xarray() to preserve the full CF-1.8 trajectory and metadata.",
                UserWarning,
                stacklevel=2,
            )
            fields = {
                k: np.ascontiguousarray(v[-1]) if v.ndim in (3, 4) else v for k, v in fields.items()
            }
        elif is_transient:
            warnings.warn(
                "GRIB2 output drops custom transient run metadata (mode, dt, nsteps, scheme, "
                "total_time_sec). Use to_netcdf()/to_xarray() for lossless transient metadata.",
                UserWarning,
                stacklevel=2,
            )
        return write_grib(
            path,
            fields,
            sigma=self.sigma,
            lat=self.lat,
            lon=self.lon,
            bits_per_value=bits_per_value,
        )

    def to_xarray(
        self,
        result: Mapping[str, Any] | None = None,
        *,
        time_origin: str | None = None,
        calendar: str = "proleptic_gregorian",
        attrs: Mapping[str, Any] | None = None,
    ):
        """Convert model output (or current basic state) to an ``xarray.Dataset``.

        Persists vertical-grid metadata (``sigma_half``, ``vertical_scheme``),
        damping/hyper-diffusion settings (``hdiff_momentum_mode``,
        ``damping_preset``, ``hdiff_order``, ``hdiff_efold_sec``,
        ``pi_damping``, and 1D damping profiles), and custom
        ``physical_constants`` (as ``physical_constants_*`` dataset attributes
        for ``radius``, ``omega``, ``gravity``, ``r_gas``, ``cp``, and
        ``p_ref``) so :meth:`from_xarray` restores them automatically. Runtime
        options such as ``transient_only`` and ``num_threads`` are not
        persisted.
        """
        fields = self._extract_array_fields(result)
        time = self._extract_time_coord(result)
        meta = self._extract_result_attrs(result)
        if attrs:
            meta.update(attrs)
        return _to_xarray(
            fields,
            sigma=self.sigma,
            sigma_half=self.sigma_half,
            lat=self.lat,
            lon=self.lon,
            time=time,
            time_origin=time_origin,
            calendar=calendar,
            attrs=meta,
            damping_profiles=self.get_damping_profiles(),
        )


def _check_grib_nonroundtrippable_config(
    *,
    vertical_scheme: Any = None,
    hdiff_momentum_mode: Any = None,
    sigma: np.ndarray | Sequence[float] | None = None,
    sigma_half: np.ndarray | Sequence[float] | None = None,
    damping_preset: Any = None,
    hdiff_order: Any = None,
    hdiff_efold_sec: Any = None,
    pi_damping: Any = None,
    damping_profiles: Mapping[str, Any] | None = None,
    has_custom_damping_profiles: bool | None = None,
) -> dict[str, bool]:
    """Evaluate which GRIB2-non-roundtrippable settings deviate from defaults.

    Accepts either typed :class:`DryLBM` attributes or raw metadata values read
    from NetCDF4/xarray files. Malformed or non-finite numeric values and
    mismatched array shapes are conservatively flagged as non-default.
    """
    if vertical_scheme is None:
        is_non_legacy_scheme = False
    elif isinstance(vertical_scheme, VerticalScheme):
        is_non_legacy_scheme = vertical_scheme != VerticalScheme.LEGACY_MIDPOINT
    else:
        is_non_legacy_scheme = str(vertical_scheme).strip().lower() != "legacy_midpoint"

    has_non_midpoint_interfaces = False
    if sigma_half is not None and sigma is not None:
        try:
            sh_arr = np.asarray(sigma_half, dtype=np.float64)
            sh_tb = sh_arr[::-1] if (sh_arr.size >= 2 and sh_arr[0] > sh_arr[-1]) else sh_arr
            midpoint_tb = _midpoint_sigma_half_tb(np.asarray(sigma, dtype=np.float64))
            has_non_midpoint_interfaces = sh_tb.shape != midpoint_tb.shape or not np.allclose(
                sh_tb, midpoint_tb, atol=1e-12, rtol=0.0
            )
        except (TypeError, ValueError):
            has_non_midpoint_interfaces = True

    if hdiff_momentum_mode is None:
        is_non_legacy_hdiff = False
    elif isinstance(hdiff_momentum_mode, HdiffMomentumMode):
        is_non_legacy_hdiff = hdiff_momentum_mode != HdiffMomentumMode.LEGACY
    else:
        is_non_legacy_hdiff = str(hdiff_momentum_mode).strip().lower() != "legacy"

    is_non_default_preset = (
        damping_preset is not None and str(damping_preset).strip().lower() != "default"
    )

    is_non_default_hdiff_order = False
    if hdiff_order is not None:
        if isinstance(hdiff_order, bool):
            is_non_default_hdiff_order = True
        elif isinstance(hdiff_order, (float, np.floating)):
            order_f = float(hdiff_order)
            is_non_default_hdiff_order = not math.isfinite(order_f) or order_f != float(
                _DEFAULT_HDIFF_ORDER
            )
        else:
            try:
                is_non_default_hdiff_order = int(hdiff_order) != _DEFAULT_HDIFF_ORDER
            except (TypeError, ValueError):
                is_non_default_hdiff_order = True

    is_non_default_hdiff_efold = False
    if hdiff_efold_sec is not None:
        try:
            efold = float(hdiff_efold_sec)
            is_non_default_hdiff_efold = not math.isfinite(efold) or not math.isclose(
                efold, _DEFAULT_HDIFF_EFOLD_SEC, rel_tol=1e-12, abs_tol=0.0
            )
        except (TypeError, ValueError):
            is_non_default_hdiff_efold = True

    is_non_default_pi_damping = False
    if pi_damping is not None:
        try:
            pi_val = float(pi_damping)
            is_non_default_pi_damping = not math.isfinite(pi_val) or not math.isclose(
                pi_val, _DEFAULT_PI_DAMPING, rel_tol=0.0, abs_tol=0.0
            )
        except (TypeError, ValueError):
            is_non_default_pi_damping = True

    if has_custom_damping_profiles is not None:
        custom_profiles = bool(has_custom_damping_profiles)
    else:
        custom_profiles = False
        if damping_profiles and sigma is not None:
            try:
                sig_arr = np.asarray(sigma, dtype=np.float64)
                default_profiles = _default_damping_profiles(sig_arr)
            except (TypeError, ValueError):
                custom_profiles = True
            else:
                for pname in DAMPING_PROFILE_NAMES:
                    if pname in damping_profiles and damping_profiles[pname] is not None:
                        try:
                            arr = np.asarray(damping_profiles[pname], dtype=np.float64)
                        except (TypeError, ValueError):
                            custom_profiles = True
                            break
                        if arr.shape != default_profiles[pname].shape or not np.allclose(
                            arr, default_profiles[pname], rtol=1e-12, atol=1e-15
                        ):
                            custom_profiles = True
                            break

    return {
        "is_non_legacy_scheme": is_non_legacy_scheme,
        "has_non_midpoint_interfaces": has_non_midpoint_interfaces,
        "is_non_legacy_hdiff": is_non_legacy_hdiff,
        "is_non_default_preset": is_non_default_preset,
        "is_non_default_hdiff_order": is_non_default_hdiff_order,
        "is_non_default_hdiff_efold": is_non_default_hdiff_efold,
        "is_non_default_pi_damping": is_non_default_pi_damping,
        "has_custom_damping_profiles": custom_profiles,
    }
