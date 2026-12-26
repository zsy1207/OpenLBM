"""Independent finite field metrics for the legacy/OpenLBM comparison.

No OpenLBM import. Every consumed sample and weight must be finite; invalid
weights are never silently dropped. Correlations of constant fields are
undefined (None), including identical constants. Fields stay in physical
SI units, with Gaussian area and actual sigma layer-thickness weighting.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np

FIELD_UNITS = {
    "u": "m s-1",
    "v": "m s-1",
    "T": "K",
    "ps": "Pa",
    "vor": "s-1",
    "div": "s-1",
    "lnps": "1",
}


def finite_array(a, label="array"):
    if np.ma.isMaskedArray(a) and np.ma.getmaskarray(a).any():
        raise ValueError(f"{label} contains masked samples")
    x = np.asarray(a, dtype=np.float64)
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError(f"{label} must contain finite samples")
    return x


def normalized_weights(weights, shape=None):
    w = finite_array(weights, "weights")
    if shape is not None:
        try:
            w = np.broadcast_to(w, shape)
        except ValueError as exc:
            raise ValueError("weights cannot broadcast to field shape") from exc
    if not np.all(w > 0):
        raise ValueError("all represented weights must be strictly positive")
    w = w / float(np.max(w))
    total = float(np.sum(w))
    if not math.isfinite(total) or total <= 0:
        raise ValueError("invalid total weight")
    return w / total


def sigma_thickness(sigma_half, nlev=None):
    h = finite_array(sigma_half, "sigma_half")
    if h.ndim != 1 or len(h) < 2 or (nlev is not None and len(h) != nlev + 1):
        raise ValueError("sigma_half must be a 1D interface coordinate of nlev+1 values")
    d = np.diff(h)
    if not (
        (np.all(d > 0) and h[0] == 0 and h[-1] == 1) or (np.all(d < 0) and h[0] == 1 and h[-1] == 0)
    ):
        raise ValueError("sigma_half must strictly span [0,1] in one orientation")
    return np.abs(d)


def gaussian_area_weights(latitude_degrees, nlon, *, atol_degrees=5e-6):
    """Confirm native Gaussian grid and return normalized latitude×longitude weights."""  # noqa: RUF002
    lat = finite_array(latitude_degrees, "latitude")
    if lat.ndim != 1 or len(lat) < 2 or isinstance(nlon, bool) or int(nlon) != nlon or nlon < 1:
        raise ValueError("latitude and integer longitude count required")
    mu, w = np.polynomial.legendre.leggauss(len(lat))
    expected = np.rad2deg(np.arcsin(mu))
    if np.allclose(lat, expected, rtol=0.0, atol=atol_degrees):
        pass
    elif np.allclose(lat, expected[::-1], rtol=0.0, atol=atol_degrees):
        w = w[::-1]
    else:
        raise ValueError("latitudes do not match Gaussian quadrature")
    return normalized_weights(np.broadcast_to(w[:, None], (len(lat), int(nlon))))


def field_weights(area, sigma_half=None):
    a = normalized_weights(area)
    if a.ndim != 2:
        raise ValueError("area weights must be 2D")
    if sigma_half is None:
        return a
    d = sigma_thickness(sigma_half)
    return normalized_weights(d[:, None, None] * a[None, :, :])


def weighted_rms(values, normalized):
    a = finite_array(values)
    w = normalized_weights(normalized, a.shape)
    scale = float(np.max(np.abs(a)))
    if scale == 0:
        return 0.0
    ans = scale * math.sqrt(float(np.sum(w * (a / scale) ** 2)))
    if not math.isfinite(ans):
        raise ValueError("RMS not representable")
    return ans


def weighted_mean(values, normalized):
    a = finite_array(values)
    w = normalized_weights(normalized, a.shape)
    scale = float(np.max(np.abs(a)))
    if scale == 0:
        return 0.0
    ans = scale * float(np.sum(w * (a / scale)))
    if not math.isfinite(ans):
        raise ValueError("mean not representable")
    return ans


def primary_metrics(reference, estimate, weights):
    r = finite_array(reference, "reference")
    e = finite_array(estimate, "estimate")
    if r.shape != e.shape:
        raise ValueError("reference/estimate shapes differ")
    w = normalized_weights(weights, r.shape)
    with np.errstate(over="raise", invalid="raise"):
        delta = e - r
    mr, me = weighted_mean(r, w), weighted_mean(e, w)
    rr, er, dr = weighted_rms(r, w), weighted_rms(e, w), weighted_rms(delta, w)
    ref_peak = float(np.max(np.abs(r)))
    err_peak = float(np.max(np.abs(delta)))
    # Centering a huge common offset can create artificial residuals; exact
    # constants are explicitly recognized before mean subtraction.
    rc = None if np.all(r == r.flat[0]) else (r - r.flat[0])
    ec = None if np.all(e == e.flat[0]) else (e - e.flat[0])
    if rc is not None:
        rc = rc - weighted_mean(rc, w)
    if ec is not None:
        ec = ec - weighted_mean(ec, w)
    # Expose the scales already used for correlation, including when the other
    # array is constant. Never infer variance by subtracting squared raw moments.
    sr = weighted_rms(rc, w) if rc is not None else 0.0
    se = weighted_rms(ec, w) if ec is not None else 0.0
    corr = None
    if sr > 0 and se > 0:
        corr = float(np.sum(w * (rc / sr) * (ec / se)))
        if not math.isfinite(corr) or abs(corr) > 1 + 1e-12:
            raise ValueError("invalid weighted correlation")
        corr = float(np.clip(corr, -1, 1))
    return dict(
        shape=list(r.shape),
        reference_mean=mr,
        estimate_mean=me,
        bias=weighted_mean(delta, w),
        reference_rms=rr,
        estimate_rms=er,
        rmse=dr,
        relative_l2=dr / rr if rr > 0 else None,
        reference_linf=ref_peak,
        absolute_linf=err_peak,
        normalized_linf=err_peak / ref_peak if ref_peak > 0 else None,
        anomaly_correlation=corr,
        correlation_defined=corr is not None,
        # Exact constants are zero. An underflowed nonconstant scale is
        # unavailable, never evidence that an observed field was constant.
        reference_anomaly_rms=sr if rc is None or sr > 0 else None,
        estimate_anomaly_rms=se if ec is None or se > 0 else None,
    )


def compare_fields(
    reference: Mapping[str, np.ndarray],
    estimate: Mapping[str, np.ndarray],
    area,
    sigma_half,
    *,
    fields=("u", "v", "T", "ps"),
):
    """Compare specified fields without mixing incompatible physical units."""
    area = normalized_weights(area)
    d = sigma_thickness(sigma_half)
    w3 = field_weights(area, sigma_half)
    ans = {}
    for key in fields:
        if key not in FIELD_UNITS:
            raise ValueError(f"unknown physical field {key!r}")
        if key not in reference or key not in estimate:
            raise ValueError(f"missing {key!r} in comparison")
        r, e = (
            finite_array(reference[key], key + " reference"),
            finite_array(estimate[key], key + " estimate"),
        )
        expected = area.shape if key in ("ps", "lnps") else (len(d),) + area.shape  # noqa: RUF005
        if r.shape != expected or e.shape != expected:
            raise ValueError(f"{key} shape not consistent with grid/levels")
        weight = area if r.ndim == 2 else w3
        row = primary_metrics(r, e, weight)
        row["units"] = FIELD_UNITS[key]
        if r.ndim == 3:
            row["by_level"] = [primary_metrics(r[k], e[k], area) for k in range(len(d))]
        ans[key] = row
    return ans


def pressure_mass(pressure_pa, area, radius=6.371e6, gravity=9.80665):
    """Area mean Pa and signed global column mass equivalent (kg)."""
    p = finite_array(pressure_pa, "pressure in Pa")
    if p.ndim != 2:
        raise ValueError("surface pressure must be 2D")
    if not (math.isfinite(radius) and radius > 0 and math.isfinite(gravity) and gravity > 0):
        raise ValueError("positive finite radius and gravity needed")
    w = normalized_weights(area, p.shape)
    mean = weighted_mean(p, w)
    return {
        "area_mean_Pa": mean,
        "area_abs_mean_Pa": weighted_mean(np.abs(p), w),
        "global_mass_equivalent_kg": 4 * math.pi * radius**2 * mean / gravity,
    }


def weighted_time_mean(samples, sample_weights):
    """Explicit positive time weights, no implicit interpolation or missing sample."""
    a = finite_array(samples, "time samples")
    w = finite_array(sample_weights, "time weights")
    if w.ndim != 1 or a.ndim < 1 or len(w) != a.shape[0]:
        raise ValueError("time weights must match sample axis")
    w = normalized_weights(w)
    return np.tensordot(w, a, axes=(0, 0))


def _self_test():
    r = np.array([1.0, 3.0])
    e = np.array([2.0, 2.0])
    w = np.array([1.0, 3.0])
    m = primary_metrics(r, e, w)
    assert math.isclose(m["reference_mean"], 2.5) and math.isclose(m["bias"], -0.5)  # noqa: S101
    assert math.isclose(m["rmse"], 1.0) and m["anomaly_correlation"] is None  # noqa: S101
    assert primary_metrics(np.ones(4), np.ones(4), np.ones(4))["anomaly_correlation"] is None  # noqa: S101
    assert primary_metrics(r, r, w)["rmse"] == 0  # noqa: S101
    assert math.isclose(primary_metrics(r, r, w)["anomaly_correlation"], 1.0)  # noqa: S101
    for bad in (
        np.array([1.0, -1.0]),
        np.array([1.0, 0.0]),
        np.array([1.0, np.nan]),
        np.array([1.0, np.inf]),
    ):
        try:
            primary_metrics(r, e, bad)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid weight silently omitted")
    mu, _ = np.polynomial.legendre.leggauss(4)
    lat = np.rad2deg(np.arcsin(mu))
    area = gaussian_area_weights(lat[::-1], 8)
    assert math.isclose(float(area.sum()), 1.0)  # noqa: S101
    h = np.array([1.0, 0.75, 0.1, 0.0])
    weights = field_weights(area, h)
    assert np.allclose(weights.sum(axis=(1, 2)), [0.25, 0.65, 0.1])  # noqa: S101
    assert math.isclose(pressure_mass(np.full((4, 8), 100000.0), area)["area_mean_Pa"], 100000.0)  # noqa: S101
    assert np.isclose(weighted_time_mean(np.array([1.0, 4.0, 7.0]), [0.5, 1.0, 0.5]), 4.0)  # noqa: S101
    print("primary_metrics synthetic checks passed (no native model)")


AXES = (
    "sigma",
    "sigma_half",
    "lat_north_to_south",
    "lon",
    "gaussian_weights",
    "time_midpoint_seconds",
    "day_duration_seconds",
    "day_sample_count",
)
PRIMARY = ("u", "v", "T", "ps_Pa")
CSV_FIELDS = (
    "region",
    "time",
    "level",
    "vertical_weighting",
    "field",
    "units",
    "reference_mean",
    "estimate_mean",
    "bias",
    "reference_rms",
    "estimate_rms",
    "rmse",
    "relative_l2",
    "reference_linf",
    "absolute_linf",
    "normalized_linf",
    "anomaly_correlation",
    "correlation_defined",
    "reference_global_mass_equivalent_kg",
    "estimate_global_mass_equivalent_kg",
    "mass_difference_kg",
    "reference_anomaly_rms",
    "estimate_anomaly_rms",
)


def load_primary(path):
    with np.load(path, allow_pickle=False) as f:
        required = set(AXES + PRIMARY)
        missing = required - set(f.files)
        if missing:
            raise ValueError(f"{path}: missing {sorted(missing)}")
        out = {k: finite_array(f[k], f"{path}:{k}") for k in required}
    return out


def metrics_rows(old, new):
    for key in AXES:
        if not np.array_equal(old[key], new[key]):
            raise ValueError(f"comparison axis {key} differs")
    lat, lon = old["lat_north_to_south"], old["lon"]
    if lat.ndim != 1 or lon.ndim != 1 or not np.all(np.diff(lat) < 0):
        raise ValueError("expected explicit north-to-south latitude and 1D longitude")
    if not np.all(np.diff(lon) > 0) or len(lon) < 4 or not np.isclose(lon[0], 0, atol=1e-6):
        raise ValueError("expected canonical increasing longitude")
    nlon = len(lon)
    nlat = len(lat)
    if not np.allclose(lon, np.arange(nlon) * (360.0 / nlon), rtol=0, atol=5e-6):
        raise ValueError("longitude sampling is inconsistent")
    area = gaussian_area_weights(lat, nlon, atol_degrees=5e-6)
    wlat = normalized_weights(old["gaussian_weights"])
    if wlat.shape != (nlat,) or not np.allclose(wlat, area.sum(axis=1), rtol=3e-6, atol=3e-8):
        raise ValueError("archived Gaussian weights inconsistent with axes")
    area = normalized_weights(np.broadcast_to(wlat[:, None], (nlat, nlon)))
    h = old["sigma_half"]
    sigma = old["sigma"]
    ds = sigma_thickness(h, len(sigma))
    if not (
        sigma.ndim == 1
        and np.all(np.diff(sigma) < 0)
        and h[0] == 1
        and np.all((sigma < h[:-1]) & (sigma > h[1:]))
    ):
        raise ValueError("expected surface-first full/half sigma")
    ndays = len(old["time_midpoint_seconds"])
    td = old["day_duration_seconds"]
    sc = old["day_sample_count"]
    if td.shape != (ndays,) or sc.shape != (ndays,) or np.any(td <= 0) or not np.all(sc > 0):
        raise ValueError("invalid daily sampling metadata")
    if not np.all(sc == np.floor(sc)) or not np.allclose(td / sc, (td / sc)[0], rtol=0, atol=0):
        raise ValueError("inconsistent per-day duration/sample weights")
    dt = float(td[0] / sc[0])
    if not math.isfinite(dt) or dt != math.floor(dt) or dt <= 0 or 86400 % int(dt) != 0:
        raise ValueError("daily duration must derive from integer dt dividing one day")
    per_day = 86400 // int(dt)
    expected_count = np.full(ndays, per_day, dtype=np.float64)
    expected_count[0] -= 1
    if not np.array_equal(sc, expected_count) or not np.array_equal(td, expected_count * dt):
        raise ValueError("legacy first-day / subsequent-day sample schedule differs")
    if not np.array_equal(old["time_midpoint_seconds"], (np.arange(ndays) + 0.5) * 86400):
        raise ValueError("daily labels must be noon midpoints")
    for key in PRIMARY:
        shape = (ndays, nlat, nlon) if key == "ps_Pa" else (ndays, len(ds), nlat, nlon)
        if old[key].shape != shape or new[key].shape != shape:
            raise ValueError(f"{key} unexpected shape")
    regions = {
        "global": (np.arange(nlat), np.arange(nlon)),
        "east_asia_20_45N_105_145E": (
            np.flatnonzero((lat >= 20) & (lat <= 45)),
            np.flatnonzero((lon >= 105) & (lon <= 145)),
        ),
    }
    rows = []

    def emit(r, e, w, region, time, level, weighting, field, units, global_ps=False):
        m = primary_metrics(r, e, w)
        m.pop("shape")
        row = dict(
            region=region,
            time=time,
            level=level,
            vertical_weighting=weighting,
            field=field,
            units=units,
            **m,
        )
        if global_ps:
            # Area-weighted mean of perturbation, convertible to signed global mass
            factor = 4 * math.pi * 6370000.0**2 / 9.800000190734863
            row.update(
                reference_global_mass_equivalent_kg=m["reference_mean"] * factor,
                estimate_global_mass_equivalent_kg=m["estimate_mean"] * factor,
                mass_difference_kg=m["bias"] * factor,
            )
        rows.append(row)

    for region, (jj, ii) in regions.items():
        if len(jj) == 0 or len(ii) == 0:
            raise ValueError(f"grid contains no points in {region}")
        wr = normalized_weights(area[np.ix_(jj, ii)])
        for key in PRIMARY:
            r = np.take(np.take(old[key], jj, axis=-2), ii, axis=-1)
            e = np.take(np.take(new[key], jj, axis=-2), ii, axis=-1)
            units = "Pa" if key == "ps_Pa" else FIELD_UNITS[key]
            if key == "ps_Pa":
                for day in range(ndays):
                    emit(
                        r[day],
                        e[day],
                        wr,
                        region,
                        day + 1,
                        "surface",
                        "area",
                        key,
                        units,
                        region == "global",
                    )
                emit(
                    r,
                    e,
                    td[:, None, None] * wr[None, :, :],
                    region,
                    "all_days",
                    "surface",
                    "area_time",
                    key,
                    units,
                    region == "global",
                )
            else:
                weights = {
                    "sigma_thickness": ds[:, None, None] * wr[None, :, :],
                    "equal_layer": np.ones((len(ds), 1, 1)) * wr[None, :, :],
                }
                for day in range(ndays):
                    for name, w in weights.items():
                        emit(r[day], e[day], w, region, day + 1, "all", name, key, units)
                    for lev in range(len(ds)):
                        emit(
                            r[day, lev],
                            e[day, lev],
                            wr,
                            region,
                            day + 1,
                            float(sigma[lev]),
                            "area",
                            key,
                            units,
                        )
                for name, w in weights.items():
                    emit(
                        r,
                        e,
                        td[:, None, None, None] * w[None, :, :, :],
                        region,
                        "all_days",
                        "all",
                        name + "_time",
                        key,
                        units,
                    )
                for lev in range(len(ds)):
                    emit(
                        r[:, lev],
                        e[:, lev],
                        td[:, None, None] * wr[None, :, :],
                        region,
                        "all_days",
                        float(sigma[lev]),
                        "area_time",
                        key,
                        units,
                    )
    return rows


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old", nargs="?")
    p.add_argument("new", nargs="?")
    p.add_argument("csv", nargs="?")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        _self_test()
        return
    if not all((a.old, a.new, a.csv)):
        p.error("old NPZ, new NPZ and new CSV required")
    rows = metrics_rows(load_primary(a.old), load_primary(a.new))
    with Path(a.csv).open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"{len(rows)} physical metric rows; undefined correlations/relative error are blank, never fabricated."  # noqa: E501
    )


if __name__ == "__main__":
    cli()
