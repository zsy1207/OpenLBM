"""NetCDF4 and GRIB2 I/O for OpenLBM basic states, forcings, and dry-LBM outputs.

Supports:
- NetCDF4 (``.nc``) via ``netCDF4`` (and optional ``xarray`` conversion helpers).
- GRIB2 (``.grib``, ``.grb``, ``.grib2``) via ``eccodes`` Python bindings or
  direct ``ctypes`` bindings to ``libeccodes.so``.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import re
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

try:
    import netCDF4
except ImportError:  # pragma: no cover
    netCDF4 = None  # type: ignore[assignment]

try:
    import xarray as xr
except ImportError:  # pragma: no cover
    xr = None  # type: ignore[assignment]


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

# Compatible CF-1.8 standard_name and SI unit specifications per canonical role.
# When a variable carries CF ``standard_name`` and/or ``units`` attributes,
# ``resolve_fields`` rejects matches whose metadata contradicts the target role
# (e.g. specific humidity ``q`` in ``kg kg-1`` or state ``air_temperature`` in
# ``K`` must never be inferred as a ``K s-1`` temperature tendency).
_ROLE_CF_SPECS: dict[str, dict[str, Any]] = {
    "u": {
        "standard_names": frozenset({"eastward_wind", "x_wind"}),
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
        "standard_names": frozenset({"northward_wind", "y_wind"}),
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


def _matches_role_standard_name(role: str, std_key: str) -> bool:
    spec = _ROLE_CF_SPECS.get(role)
    if spec is None:
        return False
    if std_key in spec["standard_names"]:
        return True
    return any(std_key.startswith(prefix) for prefix in spec["standard_name_prefixes"])


def _cf_metadata_incompatibility_reason(
    role: str, attrs: Mapping[str, Any] | None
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
        issues.append(f"standard_name={raw_std!r}")

    raw_units = _decode_str_attr(attrs.get("units"))
    if raw_units is not None and _normalize_unit(raw_units) not in spec["units"]:
        issues.append(f"units={raw_units!r} (expected {spec['expected_units']!r})")

    if not issues:
        return None
    return f"incompatible CF metadata for role '{role}': {', '.join(issues)}"


def _has_positive_cf_metadata(role: str, attrs: Mapping[str, Any] | None) -> bool:
    """Return True if ``attrs`` provides positive CF ``standard_name`` or SI ``units`` for ``role``."""
    if not attrs:
        return False
    spec = _ROLE_CF_SPECS.get(role)
    if spec is None:
        return False

    raw_std = _decode_str_attr(attrs.get("standard_name"))
    if raw_std is not None and _matches_role_standard_name(role, raw_std.lower()):
        return True

    raw_units = _decode_str_attr(attrs.get("units"))
    if raw_units is not None and _normalize_unit(raw_units) in spec["units"]:
        return True

    return False


def _format_accepted_aliases(alias_table: Mapping[str, tuple[str, ...]]) -> str:
    lines = [
        f"  {role}: {', '.join(aliases)}"
        for role, aliases in alias_table.items()
    ]
    return "\n".join(lines)


def resolve_fields(
    fields: Mapping[str, Any],
    alias_table: Mapping[str, tuple[str, ...]],
    *,
    var_attrs: Mapping[str, Mapping[str, Any]] | None = None,
    metadata_required_aliases: Mapping[str, tuple[str, ...]] | None = None,
    kind: str = "field",
    allow_empty: bool = False,
    stacklevel: int = 2,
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

    Raises ``ValueError`` if multiple variables match the same canonical role or
    if zero variables match while ``allow_empty`` is ``False``. Emits a
    ``UserWarning`` if at least one variable matches alongside unrecognized
    extra data variables.
    """
    canonical_exact: dict[str, str] = {role: role for role in alias_table}
    canonical_lower: dict[str, str] = {role.lower(): role for role in alias_table}
    alias_lower: dict[str, str] = {}
    for role, aliases in alias_table.items():
        for alias in aliases:
            alias_lower.setdefault(alias.lower(), role)

    meta_req_lower: dict[str, str] = {}
    if metadata_required_aliases:
        for role, aliases in metadata_required_aliases.items():
            if role in alias_table:
                for alias in aliases:
                    meta_req_lower.setdefault(alias.lower(), role)

    matches_by_role: dict[str, list[str]] = {role: [] for role in alias_table}
    unrecognized: list[str] = []
    rejected_metadata: dict[str, str] = {}

    for var_name in fields:
        attrs = var_attrs.get(var_name) if var_attrs else None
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
        elif attrs is not None:
            raw_std = _decode_str_attr(attrs.get("standard_name"))
            if raw_std is not None:
                std_key = raw_std.lower()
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
            incompat = _cf_metadata_incompatibility_reason(role, attrs)
            if incompat is not None:
                rejected_metadata[var_name] = incompat
                unrecognized.append(var_name)
            elif requires_positive_metadata and not _has_positive_cf_metadata(role, attrs):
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
            unrecognized.append(var_name)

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

    if not matched:
        if not allow_empty:
            rejected_block = ""
            if rejected_metadata:
                rej_lines = "\n".join(
                    f"  {v}: {reason}" for v, reason in rejected_metadata.items()
                )
                rejected_block = (
                    f"\nRejected variables due to missing or incompatible CF metadata:\n"
                    f"{rej_lines}"
                )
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
                        f"\nMetadata-gated aliases (only accepted with unambiguous CF metadata/units):\n"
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
        return resolved

    if unrecognized:
        matched_summary = ", ".join(f"{r}='{n}'" for r, n in matched.items())
        warnings.warn(
            f"Ignoring unrecognized {kind} variable(s): {unrecognized}. "
            f"Matched {kind} role(s): {matched_summary}.",
            UserWarning,
            stacklevel=stacklevel,
        )

    return resolved


GRIB_SUFFIXES = frozenset({".grib", ".grib2", ".grb", ".grb2"})

_GRIB2_MIN_SCALE_FACTOR = -300
_GRIB2_MAX_SCALE_FACTOR = 300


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


def _sanitize_nc_attr(value: Any) -> Any:
    """Convert Python values to netCDF4-compatible attribute types."""
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _validate_and_infer_dims(
    fields: Mapping[str, np.ndarray],
    sigma: np.ndarray | None,
    lat: np.ndarray | None,
    lon: np.ndarray | None,
) -> tuple[int | None, int, int]:
    """Infer and cross-check (nlev, nlat, nlon) across coords and field arrays."""
    nlev: int | None = None
    if sigma is not None:
        sigma_arr = np.asarray(sigma, dtype=np.float64)
        if sigma_arr.ndim != 1:
            raise ValueError(f"Coordinate 'sigma' must be 1D, got shape {sigma_arr.shape}")
        nlev = int(sigma_arr.shape[0])

    nlat: int | None = None
    if lat is not None:
        lat_arr = np.asarray(lat, dtype=np.float64)
        if lat_arr.ndim != 1:
            raise ValueError(f"Coordinate 'lat' must be 1D, got shape {lat_arr.shape}")
        nlat = int(lat_arr.shape[0])

    nlon: int | None = None
    if lon is not None:
        lon_arr = np.asarray(lon, dtype=np.float64)
        if lon_arr.ndim != 1:
            raise ValueError(f"Coordinate 'lon' must be 1D, got shape {lon_arr.shape}")
        nlon = int(lon_arr.shape[0])

    for name, arr in fields.items():
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 3:
            k, j, i = a.shape
            if nlev is None:
                nlev = k
            elif k != nlev:
                raise ValueError(f"Field '{name}' has nlev={k}, expected {nlev}")
            if nlat is None:
                nlat = j
            elif j != nlat:
                raise ValueError(f"Field '{name}' has nlat={j}, expected {nlat}")
            if nlon is None:
                nlon = i
            elif i != nlon:
                raise ValueError(f"Field '{name}' has nlon={i}, expected {nlon}")
        elif a.ndim == 2:
            j, i = a.shape
            if nlat is None:
                nlat = j
            elif j != nlat:
                raise ValueError(f"Field '{name}' has nlat={j}, expected {nlat}")
            if nlon is None:
                nlon = i
            elif i != nlon:
                raise ValueError(f"Field '{name}' has nlon={i}, expected {nlon}")
        else:
            raise ValueError(f"Field '{name}' must be 2D or 3D, got shape {a.shape}")

    if nlat is None or nlon is None:
        raise ValueError("Cannot infer horizontal grid dimensions (lat, lon)")
    if nlat <= 0 or nlon <= 0:
        raise ValueError(
            f"Horizontal grid dimensions must be positive, got nlat={nlat}, nlon={nlon}"
        )
    if nlev is not None and nlev <= 0:
        raise ValueError(f"Vertical grid dimension must be positive, got nlev={nlev}")
    return nlev, nlat, nlon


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

    with netCDF4.Dataset(str(out_path), "w", format="NETCDF4") as ds:
        ds.Conventions = "CF-1.8"
        ds.source = "OpenLBM"
        if attrs:
            for k, v in attrs.items():
                if v is not None:
                    setattr(ds, k, _sanitize_nc_attr(v))

        if nlev is not None:
            ds.createDimension("sigma", nlev)
            v_sig = ds.createVariable("sigma", "f8", ("sigma",))
            v_sig.long_name = "sigma level"
            v_sig.standard_name = "atmosphere_sigma_coordinate"
            v_sig.units = "1"
            v_sig.axis = "Z"
            v_sig.positive = "down"
            v_sig[:] = (
                np.asarray(sigma, dtype=np.float64)
                if sigma is not None
                else np.linspace(0.05, 0.95, nlev)
            )

        ds.createDimension("lat", nlat)
        v_lat = ds.createVariable("lat", "f8", ("lat",))
        v_lat.long_name = "latitude"
        v_lat.standard_name = "latitude"
        v_lat.units = "degrees_north"
        v_lat.axis = "Y"
        v_lat[:] = (
            np.asarray(lat, dtype=np.float64)
            if lat is not None
            else np.linspace(90.0 - 90.0 / nlat, -90.0 + 90.0 / nlat, nlat)
        )

        ds.createDimension("lon", nlon)
        v_lon = ds.createVariable("lon", "f8", ("lon",))
        v_lon.long_name = "longitude"
        v_lon.standard_name = "longitude"
        v_lon.units = "degrees_east"
        v_lon.axis = "X"
        v_lon[:] = (
            np.asarray(lon, dtype=np.float64)
            if lon is not None
            else np.linspace(0.0, 360.0 * (1.0 - 1.0 / nlon), nlon)
        )

        for name, arr in fields.items():
            a = np.asarray(arr, dtype=np.float64)
            dims = ("sigma", "lat", "lon") if a.ndim == 3 else ("lat", "lon")
            var = ds.createVariable(name, "f8", dims, zlib=True, complevel=4)
            meta = FIELD_META.get(name, {})
            if "long_name" in meta:
                var.long_name = meta["long_name"]
            if "standard_name" in meta:
                var.standard_name = meta["standard_name"]
            if "units" in meta:
                var.units = meta["units"]
            var[:] = a

    return out_path


def read_netcdf(path: str | Path) -> dict[str, Any]:
    """Read dry-LBM fields and coordinates from a NetCDF4 file.

    Returns a dictionary containing ``fields`` (mapping variable name to
    ``np.ndarray``), ``sigma``, ``lat``, ``lon``, and ``attrs``.
    """
    if netCDF4 is None:
        raise ImportError("netCDF4 is required for NetCDF I/O")

    in_path = Path(path)
    fields: dict[str, np.ndarray] = {}
    var_attrs: dict[str, dict[str, Any]] = {}
    sigma: np.ndarray | None = None
    lat: np.ndarray | None = None
    lon: np.ndarray | None = None
    attrs: dict[str, Any] = {}

    with netCDF4.Dataset(str(in_path), "r") as ds:
        for k in ds.ncattrs():
            attrs[k] = ds.getncattr(k)

        coord_names = {"sigma", "lev", "level", "lat", "latitude", "lon", "longitude", "time"}
        for cname in ("sigma", "lev", "level"):
            if cname in ds.variables:
                raw_c = ds.variables[cname][:]
                sigma = np.asarray(
                    np.ma.filled(raw_c, np.nan) if np.ma.isMaskedArray(raw_c) else raw_c,
                    dtype=np.float64,
                )
                break
        for cname in ("lat", "latitude"):
            if cname in ds.variables:
                raw_c = ds.variables[cname][:]
                lat = np.asarray(
                    np.ma.filled(raw_c, np.nan) if np.ma.isMaskedArray(raw_c) else raw_c,
                    dtype=np.float64,
                )
                break
        for cname in ("lon", "longitude"):
            if cname in ds.variables:
                raw_c = ds.variables[cname][:]
                lon = np.asarray(
                    np.ma.filled(raw_c, np.nan) if np.ma.isMaskedArray(raw_c) else raw_c,
                    dtype=np.float64,
                )
                break

        for name, var in ds.variables.items():
            if name in coord_names:
                continue
            raw_v = var[:]
            arr = np.asarray(
                np.ma.filled(raw_v, np.nan) if np.ma.isMaskedArray(raw_v) else raw_v,
                dtype=np.float64,
            )
            # Squeeze leading singleton time dimension (e.g. (1, nlev, nlat, nlon))
            if arr.ndim in (3, 4) and var.dimensions and var.dimensions[0] == "time" and arr.shape[0] == 1:
                arr = arr[0]
            fields[name] = np.ascontiguousarray(arr)
            var_attrs[name] = {attr_name: var.getncattr(attr_name) for attr_name in var.ncattrs()}

    return {
        "fields": fields,
        "sigma": sigma,
        "lat": lat,
        "lon": lon,
        "attrs": attrs,
        "var_attrs": var_attrs,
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
    if sigma is not None:
        coords["sigma"] = (
            "sigma",
            np.asarray(sigma, dtype=np.float64),
            {
                "long_name": "sigma level",
                "standard_name": "atmosphere_sigma_coordinate",
                "units": "1",
                "axis": "Z",
                "positive": "down",
            },
        )
    if lat is not None:
        coords["lat"] = (
            "lat",
            np.asarray(lat, dtype=np.float64),
            {
                "long_name": "latitude",
                "standard_name": "latitude",
                "units": "degrees_north",
                "axis": "Y",
            },
        )
    if lon is not None:
        coords["lon"] = (
            "lon",
            np.asarray(lon, dtype=np.float64),
            {
                "long_name": "longitude",
                "standard_name": "longitude",
                "units": "degrees_east",
                "axis": "X",
            },
        )

    data_vars: dict[str, Any] = {}
    for name, arr in fields.items():
        a = np.asarray(arr, dtype=np.float64)
        dims = ("sigma", "lat", "lon") if a.ndim == 3 else ("lat", "lon")
        meta = FIELD_META.get(name, {})
        vattrs = {
            k: v for k, v in meta.items() if k in ("long_name", "standard_name", "units")
        }
        data_vars[name] = (dims, a, vattrs)

    ds_attrs = {"Conventions": "CF-1.8", "source": "OpenLBM"}
    if attrs:
        ds_attrs.update(attrs)
    return xr.Dataset(data_vars=data_vars, coords=coords, attrs=ds_attrs)


def from_xarray(ds: Any) -> dict[str, Any]:
    """Extract an OpenLBM I/O dictionary from an ``xarray.Dataset``."""
    sigma: np.ndarray | None = None
    lat: np.ndarray | None = None
    lon: np.ndarray | None = None

    for cname in ("sigma", "lev", "level"):
        if cname in ds.coords:
            sigma = np.asarray(ds.coords[cname].values, dtype=np.float64)
            break
    for cname in ("lat", "latitude"):
        if cname in ds.coords:
            lat = np.asarray(ds.coords[cname].values, dtype=np.float64)
            break
    for cname in ("lon", "longitude"):
        if cname in ds.coords:
            lon = np.asarray(ds.coords[cname].values, dtype=np.float64)
            break

    fields: dict[str, np.ndarray] = {}
    var_attrs: dict[str, dict[str, Any]] = {}
    for name, da in ds.data_vars.items():
        arr = np.asarray(da.values, dtype=np.float64)
        if arr.ndim in (3, 4) and da.dims and da.dims[0] == "time" and arr.shape[0] == 1:
            arr = arr[0]
        key = str(name)
        fields[key] = np.ascontiguousarray(arr)
        var_attrs[key] = dict(da.attrs)

    return {
        "fields": fields,
        "sigma": sigma,
        "lat": lat,
        "lon": lon,
        "attrs": dict(ds.attrs),
        "var_attrs": var_attrs,
    }


# ---------------------------------------------------------------------------
# GRIB2 I/O via libeccodes (ctypes)
# ---------------------------------------------------------------------------

class _EccodesLib:
    """Thin ctypes wrapper around ``libeccodes.so`` for GRIB2 read/write."""

    def __init__(self) -> None:
        lib = None
        candidates: list[str] = []
        found = ctypes.util.find_library("eccodes")
        if found:
            candidates.append(found)
        candidates.extend(
            [
                "libeccodes.so",
                "libeccodes.so.0",
                "/lib/aarch64-linux-gnu/libeccodes.so",
                "/lib/aarch64-linux-gnu/libeccodes.so.0",
                "/usr/lib/aarch64-linux-gnu/libeccodes.so",
                "/usr/lib/aarch64-linux-gnu/libeccodes.so.0",
                "/lib/x86_64-linux-gnu/libeccodes.so",
                "/lib/x86_64-linux-gnu/libeccodes.so.0",
                "/usr/lib/x86_64-linux-gnu/libeccodes.so",
                "/usr/lib/x86_64-linux-gnu/libeccodes.so.0",
            ]
        )
        for candidate in candidates:
            try:
                lib = ctypes.CDLL(candidate)
                break
            except OSError:
                continue
        if lib is None:
            raise ImportError(
                "libeccodes.so not found. Install libeccodes-dev / libeccodes0."
            )

        self.lib = lib
        self.libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")

        c_void_p = ctypes.c_void_p
        c_char_p = ctypes.c_char_p
        c_int = ctypes.c_int
        c_long = ctypes.c_long
        c_double = ctypes.c_double
        c_size_t = ctypes.c_size_t

        self.libc.fopen.argtypes = [c_char_p, c_char_p]
        self.libc.fopen.restype = c_void_p
        self.libc.fclose.argtypes = [c_void_p]
        self.libc.fclose.restype = c_int

        self.lib.codes_grib_handle_new_from_samples.argtypes = [c_void_p, c_char_p]
        self.lib.codes_grib_handle_new_from_samples.restype = c_void_p

        self.lib.codes_handle_new_from_file.argtypes = [
            c_void_p,
            c_void_p,
            c_int,
            ctypes.POINTER(c_int),
        ]
        self.lib.codes_handle_new_from_file.restype = c_void_p

        self.lib.codes_handle_delete.argtypes = [c_void_p]
        self.lib.codes_handle_delete.restype = c_int

        self.lib.codes_set_long.argtypes = [c_void_p, c_char_p, c_long]
        self.lib.codes_set_long.restype = c_int

        self.lib.codes_set_double.argtypes = [c_void_p, c_char_p, c_double]
        self.lib.codes_set_double.restype = c_int

        self.lib.codes_set_string.argtypes = [
            c_void_p,
            c_char_p,
            c_char_p,
            ctypes.POINTER(c_size_t),
        ]
        self.lib.codes_set_string.restype = c_int

        self.lib.codes_set_double_array.argtypes = [
            c_void_p,
            c_char_p,
            ctypes.POINTER(c_double),
            c_size_t,
        ]
        self.lib.codes_set_double_array.restype = c_int

        self.lib.codes_get_long.argtypes = [c_void_p, c_char_p, ctypes.POINTER(c_long)]
        self.lib.codes_get_long.restype = c_int

        self.lib.codes_is_missing.argtypes = [c_void_p, c_char_p, ctypes.POINTER(c_int)]
        self.lib.codes_is_missing.restype = c_int

        self.lib.codes_get_double.argtypes = [c_void_p, c_char_p, ctypes.POINTER(c_double)]
        self.lib.codes_get_double.restype = c_int

        self.lib.codes_get_string.argtypes = [
            c_void_p,
            c_char_p,
            c_char_p,
            ctypes.POINTER(c_size_t),
        ]
        self.lib.codes_get_string.restype = c_int

        self.lib.codes_get_size.argtypes = [c_void_p, c_char_p, ctypes.POINTER(c_size_t)]
        self.lib.codes_get_size.restype = c_int

        self.lib.codes_get_double_array.argtypes = [
            c_void_p,
            c_char_p,
            ctypes.POINTER(c_double),
            ctypes.POINTER(c_size_t),
        ]
        self.lib.codes_get_double_array.restype = c_int

        self.lib.codes_get_message.argtypes = [
            c_void_p,
            ctypes.POINTER(c_void_p),
            ctypes.POINTER(c_size_t),
        ]
        self.lib.codes_get_message.restype = c_int

        if hasattr(self.lib, "codes_get_error_message"):
            self.lib.codes_get_error_message.argtypes = [c_int]
            self.lib.codes_get_error_message.restype = c_char_p
            self._has_err_msg = True
        else:
            self._has_err_msg = False

    def _err_str(self, err: int) -> str:
        if self._has_err_msg:
            raw = self.lib.codes_get_error_message(int(err))
            if raw:
                return f"{err} ({raw.decode('ascii', errors='replace')})"
        return str(err)

    def set_long(self, h: int, key: str, val: int) -> None:
        err = self.lib.codes_set_long(h, key.encode("ascii"), int(val))
        if err != 0:
            raise RuntimeError(
                f"eccodes codes_set_long('{key}', {val}) failed: {self._err_str(err)}"
            )

    def set_double(self, h: int, key: str, val: float) -> None:
        err = self.lib.codes_set_double(h, key.encode("ascii"), float(val))
        if err != 0:
            raise RuntimeError(
                f"eccodes codes_set_double('{key}', {val}) failed: {self._err_str(err)}"
            )

    def set_string(self, h: int, key: str, val: str) -> None:
        b = val.encode("ascii")
        sz = ctypes.c_size_t(len(b))
        err = self.lib.codes_set_string(h, key.encode("ascii"), b, ctypes.byref(sz))
        if err != 0:
            raise RuntimeError(
                f"eccodes codes_set_string('{key}', '{val}') failed: {self._err_str(err)}"
            )

    def set_double_array(self, h: int, key: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float64)
        ptr = a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        err = self.lib.codes_set_double_array(h, key.encode("ascii"), ptr, a.size)
        if err != 0:
            raise RuntimeError(
                f"eccodes codes_set_double_array('{key}') failed: {self._err_str(err)}"
            )

    def get_long(self, h: int, key: str) -> int:
        val = ctypes.c_long()
        err = self.lib.codes_get_long(h, key.encode("ascii"), ctypes.byref(val))
        if err != 0:
            raise RuntimeError(
                f"eccodes codes_get_long('{key}') failed: {self._err_str(err)}"
            )
        return int(val.value)

    def is_missing(self, h: int, key: str) -> bool:
        err = ctypes.c_int(0)
        res = self.lib.codes_is_missing(h, key.encode("ascii"), ctypes.byref(err))
        if err.value != 0:
            raise RuntimeError(
                f"eccodes codes_is_missing('{key}') failed: {self._err_str(err.value)}"
            )
        return bool(res)

    def get_double(self, h: int, key: str) -> float:
        val = ctypes.c_double()
        err = self.lib.codes_get_double(h, key.encode("ascii"), ctypes.byref(val))
        if err != 0:
            raise RuntimeError(
                f"eccodes codes_get_double('{key}') failed: {self._err_str(err)}"
            )
        return float(val.value)

    def get_string(self, h: int, key: str, bufsize: int = 128) -> str:
        buf = ctypes.create_string_buffer(bufsize)
        sz = ctypes.c_size_t(bufsize)
        err = self.lib.codes_get_string(h, key.encode("ascii"), buf, ctypes.byref(sz))
        if err != 0:
            raise RuntimeError(
                f"eccodes codes_get_string('{key}') failed: {self._err_str(err)}"
            )
        return buf.value.decode("ascii", errors="replace")

    def get_double_array(self, h: int, key: str) -> np.ndarray:
        sz = ctypes.c_size_t()
        err = self.lib.codes_get_size(h, key.encode("ascii"), ctypes.byref(sz))
        if err != 0:
            raise RuntimeError(
                f"eccodes codes_get_size('{key}') failed: {self._err_str(err)}"
            )
        out = np.empty(sz.value, dtype=np.float64)
        ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        err = self.lib.codes_get_double_array(h, key.encode("ascii"), ptr, ctypes.byref(sz))
        if err != 0:
            raise RuntimeError(
                f"eccodes codes_get_double_array('{key}') failed: {self._err_str(err)}"
            )
        return out

    def get_message_bytes(self, h: int) -> bytes:
        buf_ptr = ctypes.c_void_p()
        buf_sz = ctypes.c_size_t()
        err = self.lib.codes_get_message(h, ctypes.byref(buf_ptr), ctypes.byref(buf_sz))
        if err != 0:
            raise RuntimeError(
                f"eccodes codes_get_message failed: {self._err_str(err)}"
            )
        return ctypes.string_at(buf_ptr.value, buf_sz.value)


_ECCODES_SINGLETON: _EccodesLib | None = None


def _get_eccodes() -> _EccodesLib:
    global _ECCODES_SINGLETON
    if _ECCODES_SINGLETON is None:
        _ECCODES_SINGLETON = _EccodesLib()
    return _ECCODES_SINGLETON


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
    ec = _get_eccodes()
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
    sig_arr = (
        np.asarray(sigma, dtype=np.float64)
        if sigma is not None
        else (np.linspace(0.05, 0.95, nlev) if nlev is not None else None)
    )

    # Reuse a single configured GRIB2 handle template and stream encoded bytes
    # in one file open (avoids reloading GRIB2 samples and reopening per message).
    h = ec.lib.codes_grib_handle_new_from_samples(None, b"GRIB2")
    if not h:
        raise RuntimeError("Failed to create GRIB2 handle from samples")

    tmp_path = out_path.with_name(f".{out_path.name}.tmp")
    try:
        is_gauss = _is_gaussian_latitudes(lat_arr)
        ec.set_string(h, "gridType", "regular_gg" if is_gauss else "regular_ll")
        ec.set_long(h, "Ni", nlon)
        ec.set_long(h, "Nj", nlat)
        if is_gauss:
            ec.set_long(h, "N", nlat // 2)
        ec.set_double(h, "latitudeOfFirstGridPointInDegrees", float(lat_arr[0]))
        ec.set_double(h, "latitudeOfLastGridPointInDegrees", float(lat_arr[-1]))
        ec.set_double(h, "longitudeOfFirstGridPointInDegrees", float(lon_arr[0]))
        ec.set_double(h, "longitudeOfLastGridPointInDegrees", float(lon_arr[-1]))
        if not is_gauss:
            if nlon > 1:
                ec.set_double(
                    h,
                    "iDirectionIncrementInDegrees",
                    float(abs(lon_arr[1] - lon_arr[0])),
                )
            if nlat > 1:
                ec.set_double(
                    h,
                    "jDirectionIncrementInDegrees",
                    float(abs(lat_arr[1] - lat_arr[0])),
                )
        ec.set_long(h, "jScansPositively", 1 if lat_arr[-1] > lat_arr[0] else 0)

        with open(tmp_path, "wb") as fout:
            for name, a in validated:
                discipline, category, number = FIELD_META[name]["grib2"]
                ec.set_long(h, "discipline", discipline)
                ec.set_long(h, "parameterCategory", category)
                ec.set_long(h, "parameterNumber", number)

                if a.ndim == 3:
                    if sig_arr is None or len(sig_arr) != a.shape[0]:
                        raise ValueError(
                            f"sigma length must match 3D field '{name}' first axis"
                        )
                    ec.set_long(h, "typeOfFirstFixedSurface", 104)  # Sigma level
                    ec.set_long(h, "scaleFactorOfFirstFixedSurface", 8)
                    for k in range(a.shape[0]):
                        ec.set_long(
                            h,
                            "scaledValueOfFirstFixedSurface",
                            int(round(float(sig_arr[k]) * 100_000_000)),
                        )
                        ec.set_long(h, "bitsPerValue", bits_per_value)
                        ec.set_double_array(h, "values", a[k].reshape(-1))
                        fout.write(ec.get_message_bytes(h))
                else:
                    ec.set_long(h, "typeOfFirstFixedSurface", 1)  # Ground/water surface
                    ec.set_long(h, "scaleFactorOfFirstFixedSurface", 0)
                    ec.set_long(h, "scaledValueOfFirstFixedSurface", 0)
                    ec.set_long(h, "bitsPerValue", bits_per_value)
                    ec.set_double_array(h, "values", a.reshape(-1))
                    fout.write(ec.get_message_bytes(h))

        tmp_path.replace(out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    finally:
        ec.lib.codes_handle_delete(h)

    return out_path


def read_grib(path: str | Path) -> dict[str, Any]:
    """Read dry-LBM fields and coordinates from a GRIB2 file using ecCodes.

    Returns a dictionary with ``fields``, ``sigma``, ``lat``, ``lon``, and ``attrs``.
    """
    ec = _get_eccodes()
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"GRIB file not found: {in_path}")

    fp = ec.libc.fopen(str(in_path).encode("utf-8"), b"rb")
    if not fp:
        raise OSError(f"Failed to open GRIB file: {in_path}")

    # PRODUCT_GRIB = 0
    PRODUCT_GRIB = 0
    err = ctypes.c_int(0)

    raw_3d: dict[str, dict[float, np.ndarray]] = {}
    raw_2d: dict[str, np.ndarray] = {}
    lat_out: np.ndarray | None = None
    lon_out: np.ndarray | None = None
    first_j_scans_pos: int | None = None

    try:
        while True:
            h = ec.lib.codes_handle_new_from_file(None, fp, PRODUCT_GRIB, ctypes.byref(err))
            if not h:
                if err.value != 0:
                    raise RuntimeError(
                        f"eccodes codes_handle_new_from_file failed: {ec._err_str(err.value)}"
                    )
                break
            try:
                edition = ec.get_long(h, "edition")
                if edition == 2:
                    discipline = ec.get_long(h, "discipline")
                    category = ec.get_long(h, "parameterCategory")
                    number = ec.get_long(h, "parameterNumber")
                    name = _GRIB2_TRIPLET_TO_NAME.get((discipline, category, number))
                    if name is None:
                        try:
                            sname = ec.get_string(h, "shortName").strip().lower()
                            name = _GRIB_SHORTNAME_TO_NAME.get(
                                sname, f"var_{discipline}_{category}_{number}"
                            )
                        except RuntimeError:
                            name = f"var_{discipline}_{category}_{number}"
                else:
                    sname = ec.get_string(h, "shortName").strip().lower()
                    name = _GRIB_SHORTNAME_TO_NAME.get(sname, sname or "unknown")

                if ec.is_missing(h, "Ni") or ec.is_missing(h, "Nj"):
                    raise ValueError(
                        f"GRIB message '{name}' has invalid grid dimensions (missing Ni or Nj)"
                    )
                ni = ec.get_long(h, "Ni")
                nj = ec.get_long(h, "Nj")
                if ni <= 0 or nj <= 0:
                    raise ValueError(
                        f"GRIB message '{name}' has invalid grid dimensions Ni={ni}, Nj={nj}"
                    )
                raw_vals = ec.get_double_array(h, "values")
                expected_size = ni * nj
                if len(raw_vals) != expected_size:
                    raise ValueError(
                        f"GRIB message '{name}' has {len(raw_vals)} values, "
                        f"expected Ni*Nj={expected_size} ({nj}x{ni})"
                    )
                vals = raw_vals.reshape((nj, ni))

                try:
                    j_scans_pos = ec.get_long(h, "jScansPositively")
                except RuntimeError:
                    j_scans_pos = 0

                if lat_out is None or lon_out is None:
                    first_j_scans_pos = j_scans_pos
                    try:
                        dlat = ec.get_double_array(h, "distinctLatitudes")
                        dlon = ec.get_double_array(h, "distinctLongitudes")
                        if len(dlat) == nj and len(dlon) == ni:
                            lat_out = dlat
                            lon_out = dlon
                    except RuntimeError:
                        pass
                else:
                    if vals.shape != (len(lat_out), len(lon_out)):
                        raise ValueError(
                            f"GRIB message '{name}' grid shape {vals.shape} does not match "
                            f"file grid shape {(len(lat_out), len(lon_out))}"
                        )
                    if first_j_scans_pos is not None and j_scans_pos != first_j_scans_pos:
                        vals = np.ascontiguousarray(vals[::-1, :])
                if lat_out is None or lon_out is None:
                    lat0 = ec.get_double(h, "latitudeOfFirstGridPointInDegrees")
                    lat1 = ec.get_double(h, "latitudeOfLastGridPointInDegrees")
                    lon0 = ec.get_double(h, "longitudeOfFirstGridPointInDegrees")
                    lon1 = ec.get_double(h, "longitudeOfLastGridPointInDegrees")
                    lat_out = np.linspace(lat0, lat1, nj, dtype=np.float64)
                    lon_out = np.linspace(lon0, lon1, ni, dtype=np.float64)

                if edition == 2:
                    surf_type = ec.get_long(h, "typeOfFirstFixedSurface")
                    if surf_type == 104:  # sigma level
                        if (
                            ec.is_missing(h, "scaleFactorOfFirstFixedSurface")
                            or ec.is_missing(h, "scaledValueOfFirstFixedSurface")
                        ):
                            raise ValueError(
                                f"GRIB2 message '{name}' has missing sigma level metadata "
                                f"(scaleFactorOfFirstFixedSurface or scaledValueOfFirstFixedSurface)"
                            )
                        sf = ec.get_long(h, "scaleFactorOfFirstFixedSurface")
                        sv = ec.get_long(h, "scaledValueOfFirstFixedSurface")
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
                        lvl_val = ec.get_double(h, "level")
                        raw_3d.setdefault(name, {})[lvl_val] = vals
                    else:
                        raw_2d[name] = vals
                else:
                    lvl_type = ec.get_string(h, "typeOfLevel").strip()
                    if lvl_type in ("sigma", "isobaricInhPa", "isobaricInPa", "hybrid"):
                        lvl_val = ec.get_double(h, "level")
                        raw_3d.setdefault(name, {})[lvl_val] = vals
                    else:
                        raw_2d[name] = vals
            finally:
                ec.lib.codes_handle_delete(h)
    finally:
        ec.libc.fclose(fp)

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
        "var_attrs": {},
    }
