"""Prepare pressure-level reanalysis NetCDF inputs for OpenLBM's native sigma grid.

Converts monthly or snapshot pressure-level u, v, T and true surface pressure
(ps / sp) files from ERA5, NCEP, or CF-compliant NetCDF datasets onto a target
``DryLBM`` native sigma and Gaussian latitude/longitude grid using only core
dependencies (``numpy``, ``xarray``, ``openlbm``).

Key physical guardrails (see ``docs/reanalysis_experiments.md``):
- Requires true surface pressure ``ps`` (rejects mean sea-level pressure).
- Interpolates vertically in ``ln(p)`` using strictly above-ground brackets.
- Never extrapolates above the top pressure level or silently bridges
  underground pressure levels.
- Supports optional near-surface 2 m temperature and 10 m wind anchors via
  ``--use-surface-anchors``, with anchor pressure
  ``p_anchor = ps * exp(-g * z / (Rd * T2m))``.
- Retains masks through horizontal Gaussian-grid remapping and fails clearly if
  any unsupported grid-level points remain in the output basic state.

Example usage:
    python examples/prepare_reanalysis_basic_state.py --demo
    python examples/prepare_reanalysis_basic_state.py \\
        --input era5_pl.nc --ps-file era5_sfc.nc --surface-file era5_sfc.nc \\
        --use-surface-anchors -T 42 -L 20 --output basic.nc
"""

from __future__ import annotations

import argparse
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import xarray as xr
from openlbm import DryLBM, write_netcdf

GRAVITY = 9.80665
RD_DRY = 287.05

_PLEV_COORD_ALIASES = ("level", "plev", "pressure_level", "isobaricInhPa", "lev", "p")
_LAT_COORD_ALIASES = ("latitude", "lat")
_LON_COORD_ALIASES = ("longitude", "lon")
_TIME_COORD_ALIASES = ("time", "valid_time")

_U_ALIASES = ("u", "uwnd", "ua", "u_component_of_wind", "eastward_wind")
_V_ALIASES = ("v", "vwnd", "va", "v_component_of_wind", "northward_wind")
_T_ALIASES = ("T", "t", "air", "ta", "temperature", "air_temperature")
_PS_ALIASES = ("ps", "sp", "pres", "surface_pressure", "surface_air_pressure")
_T2M_ALIASES = ("t2m", "2t", "tas", "T2m", "t_2m", "air_2m")
_U10_ALIASES = ("u10", "10u", "uas", "U10", "u_10m", "uwnd_10m")
_V10_ALIASES = ("v10", "10v", "vas", "V10", "v_10m", "vwnd_10m")

_MSLP_NAMES = frozenset({"msl", "mslp", "slp", "prmsl", "psl"})
_MSLP_STANDARD_NAMES = frozenset(
    {
        "air_pressure_at_mean_sea_level",
        "air_pressure_at_sea_level",
    }
)


def _normalize_unit_str(unit: str | None) -> str:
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


def _convert_pressure_to_pa(values: np.ndarray, units: str | None, label: str) -> np.ndarray:
    u = _normalize_unit_str(units)
    if u in ("pa", "pascal", "pascals", "n m-2", "n/m2", "kg m-1 s-2"):
        return values.astype(np.float64, copy=True)
    if u in ("hpa", "hectopascal", "hectopascals", "mb", "mbar", "millibar", "millibars"):
        return values.astype(np.float64) * 100.0
    if u in ("kpa", "kilopascal", "kilopascals"):
        return values.astype(np.float64) * 1000.0
    if u in ("bar", "bars"):
        return values.astype(np.float64) * 1.0e5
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
        return values.astype(np.float64, copy=True)
    raise ValueError(f"Unsupported pressure units {units!r} for {label}")


def _convert_temperature_to_k(values: np.ndarray, units: str | None, label: str) -> np.ndarray:
    u = _normalize_unit_str(units)
    if u in ("", "k", "kelvin", "kelvins", "degk"):
        return values.astype(np.float64, copy=True)
    if u in ("c", "degc", "deg_c", "degree_c", "degrees_c", "celsius", "degree_celsius"):
        return values.astype(np.float64) + 273.15
    raise ValueError(f"Unsupported temperature units {units!r} for {label}")


def _convert_wind_to_ms(values: np.ndarray, units: str | None, label: str) -> np.ndarray:
    u = _normalize_unit_str(units)
    if u in ("", "m s-1", "m s**-1", "m/s", "m s^-1", "meter per second", "meters per second"):
        return values.astype(np.float64, copy=True)
    raise ValueError(f"Unsupported wind units {units!r} for {label}")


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
    da: xr.DataArray, time_index: int | None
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
                        f"--time-index {time_index} is out of bounds for '{da.name}' "
                        f"dimension '{tdim}' of length {size}"
                    )
                idx = time_index
            else:
                raise ValueError(
                    f"Variable '{da.name}' has '{tdim}' dimension of length {size}; "
                    "pass --time-index to select a single snapshot."
                )
            if timestamp is None and tdim in da.coords:
                timestamp = da.coords[tdim].isel({tdim: idx}).values
            da = da.isel({tdim: idx}, drop=True)
        elif timestamp is None and tdim in da.coords and da.coords[tdim].ndim == 0:
            timestamp = da.coords[tdim].values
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
                "all input files must select the same valid time."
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


def _normalize_lat_lon_grid(
    arr: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orient trailing ``(..., lat, lon)`` to ascending lat and unique ``[0, 360)`` lon."""
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    if lat.ndim != 1 or lon.ndim != 1:
        raise ValueError("Latitude and longitude coordinates must be 1D")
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
    order = np.argsort(lon_wrapped, kind="mergesort")
    lon_sorted = lon_wrapped[order]
    arr = np.take(arr, order, axis=-1)

    if np.any(np.diff(lon_sorted) <= 1e-9) or (
        float(lon_sorted[0]) + 360.0 - float(lon_sorted[-1]) <= 1e-9
    ):
        raise ValueError(
            "Longitude coordinate contains duplicate values after wrapping to [0, 360)"
        )

    return np.ascontiguousarray(arr, dtype=np.float64), lat, lon_sorted


def _extract_3d_field(
    ds: xr.Dataset,
    var_name: str,
    *,
    time_index: int | None,
    unit_converter,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, object | None]:
    da, timestamp = _select_time_slice(ds[var_name], time_index)
    pdim = _find_dim_name(da, _PLEV_COORD_ALIASES, "pressure level")
    latdim = _find_dim_name(da, _LAT_COORD_ALIASES, "latitude")
    londim = _find_dim_name(da, _LON_COORD_ALIASES, "longitude")
    if da.ndim != 3:
        raise ValueError(
            f"Expected 3D pressure-level variable for '{var_name}' after time selection, "
            f"got dims={tuple(da.dims)}"
        )
    da = da.transpose(pdim, latdim, londim)

    plev_coord = ds.coords[pdim] if pdim in ds.coords else da.coords[pdim]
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


def _extract_2d_field(
    ds: xr.Dataset,
    var_name: str,
    *,
    time_index: int | None,
    unit_converter,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, object | None]:
    da, timestamp = _select_time_slice(ds[var_name], time_index)
    latdim = _find_dim_name(da, _LAT_COORD_ALIASES, "latitude")
    londim = _find_dim_name(da, _LON_COORD_ALIASES, "longitude")
    if da.ndim != 2:
        raise ValueError(
            f"Expected 2D surface variable for '{var_name}' after time selection, "
            f"got dims={tuple(da.dims)}"
        )
    da = da.transpose(latdim, londim)
    arr = unit_converter(
        np.asarray(da.values, dtype=np.float64), da.attrs.get("units"), f"'{var_name}'"
    )
    lat_vals = np.asarray(da.coords[latdim].values, dtype=np.float64)
    lon_vals = np.asarray(da.coords[londim].values, dtype=np.float64)
    arr, lat_vals, lon_vals = _normalize_lat_lon_grid(arr, lat_vals, lon_vals)
    return arr, lat_vals, lon_vals, timestamp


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
            f"Horizontal grid of {label} does not match pressure-level fields "
            f"(expected {(lat_ref.size, lon_ref.size)}, got {(lat_other.size, lon_other.size)})"
        )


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
        Shape ``(nplev, nlat, nlon)`` ordered from top (lowest pressure) to
        bottom (highest pressure).
    plev_pa : np.ndarray
        Strictly ascending pressure levels in Pa, shape ``(nplev,)``.
    ps_pa : np.ndarray
        True surface pressure in Pa, shape ``(nlat, nlon)``.
    target_sigma : np.ndarray
        Target model sigma levels in ``(0, 1)``, shape ``(nlev,)``.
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
    n_plev, n_lat, n_lon = field_p.shape
    n_sigma = target_sigma.shape[0]
    log_plev = np.log(plev_pa)

    # Mask underground pressure levels (p > ps) and any non-finite input values.
    geom_above_ground = plev_pa[:, None, None] <= ps_pa[None, :, :]
    above_ground_valid = geom_above_ground & np.isfinite(field_p)
    masked_field = np.where(above_ground_valid, field_p, np.nan)

    # Track the deepest geometrically above-ground source level at each column.
    # Anchoring requires that exact deepest above-ground level to be valid so
    # missing intermediate above-ground endpoints are never bridged.
    has_any_geom_above = np.any(geom_above_ground, axis=0)
    rev_idx = np.argmax(geom_above_ground[::-1, :, :], axis=0)
    deepest_geom_idx = (n_plev - 1) - rev_idx
    jj, ii = np.meshgrid(np.arange(n_lat), np.arange(n_lon), indexing="ij")
    p_deepest_geom = np.where(has_any_geom_above, plev_pa[deepest_geom_idx], np.nan)
    val_deepest_geom = np.where(has_any_geom_above, masked_field[deepest_geom_idx, jj, ii], np.nan)
    deepest_geom_valid = has_any_geom_above & np.isfinite(val_deepest_geom)

    out = np.full((n_sigma, n_lat, n_lon), np.nan, dtype=np.float64)
    anchored = np.zeros((n_sigma, n_lat, n_lon), dtype=bool)

    use_anchor = anchor_field is not None and anchor_pressure_pa is not None
    if use_anchor:
        valid_anchor = (
            deepest_geom_valid
            & np.isfinite(anchor_field)
            & np.isfinite(anchor_pressure_pa)
            & (anchor_pressure_pa > p_deepest_geom)
            & (anchor_pressure_pa <= ps_pa)
        )
        log_p_deepest = np.where(valid_anchor, np.log(p_deepest_geom), np.nan)
        log_p_anchor = np.where(valid_anchor, np.log(anchor_pressure_pa), np.nan)

    for k in range(n_sigma):
        p_t = target_sigma[k] * ps_pa
        valid_pt = np.isfinite(p_t) & (p_t > 0.0)
        log_pt = np.where(valid_pt, np.log(np.where(valid_pt, p_t, 1.0)), np.nan)

        # Find upper/lower bracket indices in ascending plev_pa:
        # plev_pa[idx_hi - 1] <= p_t <= plev_pa[idx_hi]
        idx_hi = np.searchsorted(plev_pa, p_t, side="left")
        in_p_range = valid_pt & (p_t >= plev_pa[0]) & (p_t <= p_deepest_geom)

        # Handle exact match on top level cleanly without out-of-bounds indexing.
        idx_hi_safe = np.clip(idx_hi, 1, n_plev - 1)
        idx_lo_safe = idx_hi_safe - 1

        val_lo = masked_field[idx_lo_safe, jj, ii]
        val_hi = masked_field[idx_hi_safe, jj, ii]
        both_valid = in_p_range & np.isfinite(val_lo) & np.isfinite(val_hi)

        # Also handle exact equality with a valid pressure level (e.g. p_t == p_deepest_geom).
        exact_hit = (
            valid_pt
            & (idx_hi < n_plev)
            & np.isclose(p_t, plev_pa[np.clip(idx_hi, 0, n_plev - 1)], rtol=0.0, atol=1e-9)
        )
        exact_val = masked_field[np.clip(idx_hi, 0, n_plev - 1), jj, ii]
        exact_valid = exact_hit & np.isfinite(exact_val)

        denom = log_plev[idx_hi_safe] - log_plev[idx_lo_safe]
        weight = (log_pt - log_plev[idx_lo_safe]) / denom
        interp_val = (1.0 - weight) * val_lo + weight * val_hi

        level_out = np.where(both_valid, interp_val, np.nan)
        level_out = np.where(exact_valid, exact_val, level_out)

        if use_anchor:
            need_anchor = (
                valid_pt
                & ~np.isfinite(level_out)
                & valid_anchor
                & (p_t > p_deepest_geom)
                & (p_t <= anchor_pressure_pa)
            )
            w_anchor = np.where(
                need_anchor,
                (log_pt - log_p_deepest) / np.where(need_anchor, log_p_anchor - log_p_deepest, 1.0),
                0.0,
            )
            anchor_interp = (1.0 - w_anchor) * val_deepest_geom + w_anchor * anchor_field
            level_out = np.where(need_anchor, anchor_interp, level_out)
            anchored[k] = need_anchor

        out[k] = level_out

    return out, anchored


def remap_horizontal_bilinear(
    field: np.ndarray,
    src_lat: np.ndarray,
    src_lon: np.ndarray,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
) -> np.ndarray:
    """Bilinearly remap ``(..., nlat, nlon)`` onto ``(dst_lat, dst_lon)`` in pure NumPy.

    Requires verified global latitude coverage (no poleward extrapolation) and
    global regular periodic longitude coverage on ``[0, 360)`` (no regional
    longitude extrapolation). Any ``NaN`` corner in the 2x2 source stencil
    propagates as ``NaN`` so masks are strictly retained.
    """
    src_lat = np.asarray(src_lat, dtype=np.float64)
    src_lon = np.asarray(src_lon, dtype=np.float64)
    dst_lat = np.asarray(dst_lat, dtype=np.float64)
    dst_lon = np.asarray(dst_lon, dtype=np.float64)

    if src_lat.ndim != 1 or src_lat.size < 2 or not np.all(np.isfinite(src_lat)):
        raise ValueError("Source latitude coordinate must be a finite 1D array with >= 2 points")
    if np.any(np.diff(src_lat) <= 0.0):
        raise ValueError("Source latitude coordinate must be strictly ascending")
    if float(np.min(dst_lat)) < float(src_lat[0]) - 1e-9 or float(np.max(dst_lat)) > (
        float(src_lat[-1]) + 1e-9
    ):
        raise ValueError(
            f"Target Gaussian latitudes [{dst_lat.min():.4f}, {dst_lat.max():.4f}] exceed "
            f"input latitude coverage [{src_lat[0]:.4f}, {src_lat[-1]:.4f}]; "
            "global latitude coverage is required without poleward extrapolation."
        )

    if src_lon.ndim != 1 or src_lon.size < 2 or not np.all(np.isfinite(src_lon)):
        raise ValueError("Source longitude coordinate must be a finite 1D array with >= 2 points")
    if np.any(np.diff(src_lon) <= 0.0):
        raise ValueError("Source longitude coordinate must be strictly ascending")
    wrap_gap = (float(src_lon[0]) + 360.0) - float(src_lon[-1])
    if wrap_gap <= 0.0:
        raise ValueError(
            "Source longitude coordinate must span less than 360 degrees without duplicates"
        )
    lon_gaps = np.concatenate([np.diff(src_lon), [wrap_gap]])
    expected_dlon = 360.0 / float(src_lon.size)
    if not np.allclose(lon_gaps, expected_dlon, rtol=1e-3, atol=1e-4):
        raise ValueError(
            "Source longitude grid must have global regular periodic coverage on [0, 360) "
            f"(expected uniform spacing {expected_dlon:.4f} deg, got gap range "
            f"[{float(np.min(lon_gaps)):.4f}, {float(np.max(lon_gaps)):.4f}] deg); "
            "regional longitude extrapolation is disallowed."
        )

    dst_lat_clipped = np.clip(dst_lat, src_lat[0], src_lat[-1])
    j1 = np.searchsorted(src_lat, dst_lat_clipped, side="right")
    j1 = np.clip(j1, 1, src_lat.size - 1)
    j0 = j1 - 1
    wy = (dst_lat_clipped - src_lat[j0]) / (src_lat[j1] - src_lat[j0])

    # Extend longitude periodically by one wrap point at src_lon[0] + 360.
    lon_ext = np.concatenate([src_lon, [src_lon[0] + 360.0]])
    dst_lon_mod = np.mod(dst_lon, 360.0)
    dst_lon_shifted = np.where(dst_lon_mod < src_lon[0], dst_lon_mod + 360.0, dst_lon_mod)
    i1_ext = np.searchsorted(lon_ext, dst_lon_shifted, side="right")
    i1_ext = np.clip(i1_ext, 1, lon_ext.size - 1)
    i0 = i1_ext - 1
    wx = (dst_lon_shifted - lon_ext[i0]) / (lon_ext[i1_ext] - lon_ext[i0])
    i1 = np.mod(i1_ext, src_lon.size)

    f_y0 = np.take(field, j0, axis=-2)
    f_y1 = np.take(field, j1, axis=-2)

    c00 = np.take(f_y0, i0, axis=-1)
    c01 = np.take(f_y0, i1, axis=-1)
    c10 = np.take(f_y1, i0, axis=-1)
    c11 = np.take(f_y1, i1, axis=-1)

    wy_b = wy.reshape((1,) * (field.ndim - 2) + (dst_lat.size, 1))
    wx_b = wx.reshape((1,) * (field.ndim - 2) + (1, dst_lon.size))

    out = (1.0 - wy_b) * ((1.0 - wx_b) * c00 + wx_b * c01) + wy_b * (
        (1.0 - wx_b) * c10 + wx_b * c11
    )
    return np.ascontiguousarray(out, dtype=np.float64)


def make_synthetic_reanalysis_dataset(
    n_lat: int = 91,
    n_lon: int = 180,
) -> xr.Dataset:
    """Synthesize a regular-grid pressure-level dataset in memory for ``--demo``."""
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
    # Streamfunction-derived winds (non-divergent degree-3 wave + smooth zonal jet)
    # so the remapped field is spectrally well-resolved on Gaussian grids.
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

    return xr.Dataset(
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


def prepare_basic_state(
    *,
    ds_u: xr.Dataset,
    ds_v: xr.Dataset,
    ds_t: xr.Dataset,
    ds_ps: xr.Dataset,
    ds_sfc: xr.Dataset | None,
    truncation: int,
    nlev: int,
    vertical_scheme: str,
    use_surface_anchors: bool,
    output_path: Path,
    time_index: int | None = None,
    u_var: str | None = None,
    v_var: str | None = None,
    t_var: str | None = None,
    ps_var: str | None = None,
    t2m_var: str | None = None,
    u10_var: str | None = None,
    v10_var: str | None = None,
) -> dict[str, object]:
    """Run the full pressure-to-sigma and Gaussian-grid preparation pipeline."""
    # Validate true surface pressure presence and reject mean sea-level pressure.
    if ps_var is not None:
        if ps_var not in ds_ps.data_vars:
            raise ValueError(
                f"Requested surface pressure variable {ps_var!r} not found; "
                f"available variables: {list(ds_ps.data_vars)}"
            )
        resolved_ps = ps_var
    else:
        resolved_ps = _find_var_name(
            ds_ps,
            None,
            _PS_ALIASES,
            ("surface_air_pressure",),
            "surface pressure",
            exclude_predicate=lambda name, da: _is_mslp_variable(name, dict(da.attrs)),
        )
        if resolved_ps is None:
            mslp_found = [
                str(name)
                for name, da in ds_ps.data_vars.items()
                if _is_mslp_variable(str(name), dict(da.attrs))
            ]
            if mslp_found:
                raise ValueError(
                    f"Only mean sea-level pressure ({', '.join(mslp_found)}) was found; "
                    "true surface pressure (sp / ps) is required and MSLP cannot be substituted."
                )
            raise ValueError(
                "True surface pressure (ps / sp) is required but was not found in the input "
                f"dataset (available variables: {list(ds_ps.data_vars)}). Pass --ps-file or "
                "--ps-var to supply true surface pressure."
            )

    if _is_mslp_variable(resolved_ps, dict(ds_ps[resolved_ps].attrs)):
        raise ValueError(
            f"Variable '{resolved_ps}' is mean sea-level pressure, not true surface pressure. "
            "OpenLBM requires true surface pressure (sp / ps in Pa) so terrain and sigma "
            "levels match the atmosphere."
        )

    resolved_u = _find_var_name(ds_u, u_var, _U_ALIASES, ("eastward_wind",), "zonal wind u")
    resolved_v = _find_var_name(ds_v, v_var, _V_ALIASES, ("northward_wind",), "meridional wind v")
    resolved_t = _find_var_name(ds_t, t_var, _T_ALIASES, ("air_temperature",), "temperature T")
    if resolved_u is None or resolved_v is None or resolved_t is None:
        missing = [
            role
            for role, val in (("u", resolved_u), ("v", resolved_v), ("T", resolved_t))
            if val is None
        ]
        raise ValueError(f"Missing required pressure-level variables: {', '.join(missing)}")

    u_p, plev_u, lat_u, lon_u, ts_u = _extract_3d_field(
        ds_u, resolved_u, time_index=time_index, unit_converter=_convert_wind_to_ms
    )
    v_p, plev_v, lat_v, lon_v, ts_v = _extract_3d_field(
        ds_v, resolved_v, time_index=time_index, unit_converter=_convert_wind_to_ms
    )
    t_p, plev_t, lat_t, lon_t, ts_t = _extract_3d_field(
        ds_t, resolved_t, time_index=time_index, unit_converter=_convert_temperature_to_k
    )
    ps_src, lat_ps, lon_ps, ts_ps = _extract_2d_field(
        ds_ps, resolved_ps, time_index=time_index, unit_converter=_convert_pressure_to_pa
    )

    timestamps: list[tuple[str, object | None]] = [
        (f"'{resolved_u}'", ts_u),
        (f"'{resolved_v}'", ts_v),
        (f"'{resolved_t}'", ts_t),
        (f"'{resolved_ps}'", ts_ps),
    ]

    _assert_same_grid(lat_u, lon_u, lat_v, lon_v, f"'{resolved_v}'")
    _assert_same_grid(lat_u, lon_u, lat_t, lon_t, f"'{resolved_t}'")
    _assert_same_grid(lat_u, lon_u, lat_ps, lon_ps, f"'{resolved_ps}'")
    if not (np.allclose(plev_u, plev_v) and np.allclose(plev_u, plev_t)):
        raise ValueError("Pressure levels of u, v, and T must match")
    if not np.all(np.isfinite(ps_src)) or float(np.min(ps_src)) <= 0.0:
        raise ValueError("True surface pressure ps must be finite and strictly positive everywhere")

    anchor_t: np.ndarray | None = None
    anchor_u: np.ndarray | None = None
    anchor_v: np.ndarray | None = None
    p_anchor_t: np.ndarray | None = None
    p_anchor_uv: np.ndarray | None = None

    if use_surface_anchors:
        sfc_ds = ds_sfc if ds_sfc is not None else ds_ps
        resolved_t2m = _find_var_name(
            sfc_ds, t2m_var, _T2M_ALIASES, ("air_temperature",), "2 m temperature"
        )
        resolved_u10 = _find_var_name(
            sfc_ds, u10_var, _U10_ALIASES, ("eastward_wind",), "10 m zonal wind"
        )
        resolved_v10 = _find_var_name(
            sfc_ds, v10_var, _V10_ALIASES, ("northward_wind",), "10 m meridional wind"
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
                f"--use-surface-anchors requires {', '.join(missing_sfc)}; "
                "supply --surface-file or explicit --t2m-var/--u10-var/--v10-var."
            )
        anchor_t, lat_a, lon_a, ts_t2m = _extract_2d_field(
            sfc_ds, resolved_t2m, time_index=time_index, unit_converter=_convert_temperature_to_k
        )
        anchor_u, lat_au, lon_au, ts_u10 = _extract_2d_field(
            sfc_ds, resolved_u10, time_index=time_index, unit_converter=_convert_wind_to_ms
        )
        anchor_v, lat_av, lon_av, ts_v10 = _extract_2d_field(
            sfc_ds, resolved_v10, time_index=time_index, unit_converter=_convert_wind_to_ms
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

    with DryLBM(
        truncation=truncation,
        nlev=nlev,
        vertical_scheme=vertical_scheme,
    ) as template:
        target_sigma = template.sigma.copy()
        target_sigma_half = template.sigma_half.copy()
        target_lat = template.lat.copy()
        target_lon = template.lon.copy()
        target_scheme = template.vertical_scheme.name.lower()
        target_hdiff_mode = template.hdiff_momentum_mode.name.lower()

    u_sig, anchored_u = interpolate_pressure_to_sigma(
        u_p, plev_u, ps_src, target_sigma, anchor_field=anchor_u, anchor_pressure_pa=p_anchor_uv
    )
    v_sig, anchored_v = interpolate_pressure_to_sigma(
        v_p, plev_u, ps_src, target_sigma, anchor_field=anchor_v, anchor_pressure_pa=p_anchor_uv
    )
    t_sig, anchored_t = interpolate_pressure_to_sigma(
        t_p, plev_u, ps_src, target_sigma, anchor_field=anchor_t, anchor_pressure_pa=p_anchor_t
    )

    # Remap horizontally onto the target DryLBM Gaussian latitudes and longitudes.
    u_native = remap_horizontal_bilinear(u_sig, lat_u, lon_u, target_lat, target_lon)
    v_native = remap_horizontal_bilinear(v_sig, lat_u, lon_u, target_lat, target_lon)
    t_native = remap_horizontal_bilinear(t_sig, lat_u, lon_u, target_lat, target_lon)
    ps_native = remap_horizontal_bilinear(ps_src, lat_u, lon_u, target_lat, target_lon)

    # Report near-surface anchor coverage on the source grid.
    anchored_any = anchored_u | anchored_v | anchored_t
    anchor_pct_by_level = [
        100.0 * float(np.mean(anchored_any[k])) for k in range(target_sigma.size)
    ]
    print(
        f"Prepared T{truncation}L{nlev} basic state "
        f"(src=({plev_u.size}, {lat_u.size}, {lon_u.size}), "
        f"dst=({target_sigma.size}, {target_lat.size}, {target_lon.size}), "
        f"surface_anchors={'enabled' if use_surface_anchors else 'disabled'})"
    )
    if use_surface_anchors:
        nonzero_levels = [
            f"sigma={target_sigma[k]:.4f}: {pct:.2f}%"
            for k, pct in enumerate(anchor_pct_by_level)
            if pct > 0.0
        ]
        summary = ", ".join(nonzero_levels) if nonzero_levels else "0.00% on all levels"
        print(f"Near-surface anchor coverage: {summary}")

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
        if p_top_needed < float(plev_u[0]):
            hints.append(
                f"top model pressure ({p_top_needed / 100.0:.2f} hPa) is above the highest "
                f"input pressure level ({plev_u[0] / 100.0:.2f} hPa); top extrapolation is "
                "disallowed"
            )
        if not use_surface_anchors:
            hints.append(
                "underground pressure levels are not bridged without explicit near-surface "
                "anchors; re-run with --use-surface-anchors and 2 m T / 10 m u,v inputs"
            )
        hint_text = f" ({'; '.join(hints)})" if hints else ""
        raise ValueError(
            "Output basic state contains unsupported masked points: "
            f"{'; '.join(missing_reports)}{hint_text}"
        )

    write_netcdf(
        output_path,
        {"u": u_native, "v": v_native, "T": t_native, "ps": ps_native},
        sigma=target_sigma,
        sigma_half=target_sigma_half,
        lat=target_lat,
        lon=target_lon,
        attrs={
            "truncation": truncation,
            "vertical_coord_type": "sigma",
            "vertical_scheme": target_scheme,
            "hdiff_momentum_mode": target_hdiff_mode,
        },
    )
    print(f"Wrote native-sigma basic state: {output_path}")
    return {
        "output_path": output_path,
        "anchor_pct_by_level": anchor_pct_by_level,
        "total_anchored": int(np.count_nonzero(anchored_any)),
    }


def _verify_reload(path: Path) -> None:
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert pressure-level reanalysis NetCDF files onto OpenLBM native sigma and "
            "Gaussian latitude/longitude grids."
        )
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Synthesize a regular-grid pressure-level dataset in memory, run the full "
        "preparation pipeline, and reload with DryLBM.from_netcdf.",
    )
    parser.add_argument("--input", type=Path, help="Combined or pressure-level NetCDF file.")
    parser.add_argument("--u-file", type=Path, help="NetCDF file containing pressure-level u.")
    parser.add_argument("--v-file", type=Path, help="NetCDF file containing pressure-level v.")
    parser.add_argument("--t-file", type=Path, help="NetCDF file containing pressure-level T.")
    parser.add_argument(
        "--ps-file", type=Path, help="NetCDF file containing true surface pressure ps/sp."
    )
    parser.add_argument(
        "--surface-file",
        type=Path,
        help="NetCDF file containing 2 m T and 10 m u/v near-surface anchors.",
    )
    parser.add_argument("--u-var", help="Variable name for pressure-level zonal wind.")
    parser.add_argument("--v-var", help="Variable name for pressure-level meridional wind.")
    parser.add_argument("--t-var", help="Variable name for pressure-level temperature.")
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
        "-L", "--nlev", type=int, default=20, help="Target number of sigma levels (default: 20)."
    )
    parser.add_argument(
        "--vertical-scheme",
        choices=("simmons_burridge", "legacy_midpoint", "arakawa_suarez"),
        default="simmons_burridge",
        help="Target DryLBM vertical discretization scheme (default: simmons_burridge).",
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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.demo:
        use_anchors = True if args.use_surface_anchors is None else args.use_surface_anchors
        demo_ds = make_synthetic_reanalysis_dataset()
        if args.output is not None:
            prepare_basic_state(
                ds_u=demo_ds,
                ds_v=demo_ds,
                ds_t=demo_ds,
                ds_ps=demo_ds,
                ds_sfc=demo_ds,
                truncation=args.truncation,
                nlev=args.nlev,
                vertical_scheme=args.vertical_scheme,
                use_surface_anchors=use_anchors,
                output_path=args.output,
            )
            _verify_reload(args.output)
        else:
            with tempfile.TemporaryDirectory() as tmpdir:
                out_path = Path(tmpdir) / "demo_basic_state.nc"
                prepare_basic_state(
                    ds_u=demo_ds,
                    ds_v=demo_ds,
                    ds_t=demo_ds,
                    ds_ps=demo_ds,
                    ds_sfc=demo_ds,
                    truncation=args.truncation,
                    nlev=args.nlev,
                    vertical_scheme=args.vertical_scheme,
                    use_surface_anchors=use_anchors,
                    output_path=out_path,
                )
                _verify_reload(out_path)
        return 0

    if args.output is None:
        parser.error("--output is required unless --demo is specified")

    u_path = args.u_file or args.input
    v_path = args.v_file or args.input
    t_path = args.t_file or args.input
    ps_path = args.ps_file or args.input
    if not all((u_path, v_path, t_path, ps_path)):
        parser.error(
            "Provide --input (or explicit --u-file, --v-file, --t-file, and --ps-file) "
            "or run with --demo."
        )

    use_anchors = bool(args.use_surface_anchors)
    sfc_path = args.surface_file or args.ps_file or args.input

    opened: dict[Path, xr.Dataset] = {}
    try:
        for path in (u_path, v_path, t_path, ps_path, sfc_path):
            if path is not None and path not in opened:
                opened[path] = xr.open_dataset(path)
        prepare_basic_state(
            ds_u=opened[u_path],
            ds_v=opened[v_path],
            ds_t=opened[t_path],
            ds_ps=opened[ps_path],
            ds_sfc=opened[sfc_path] if sfc_path is not None else None,
            truncation=args.truncation,
            nlev=args.nlev,
            vertical_scheme=args.vertical_scheme,
            use_surface_anchors=use_anchors,
            output_path=args.output,
            time_index=args.time_index,
            u_var=args.u_var,
            v_var=args.v_var,
            t_var=args.t_var,
            ps_var=args.ps_var,
            t2m_var=args.t2m_var,
            u10_var=args.u10_var,
            v10_var=args.v10_var,
        )
    finally:
        for ds in opened.values():
            ds.close()

    if args.verify:
        _verify_reload(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
