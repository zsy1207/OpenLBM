#!/usr/bin/env python3
"""Small model-free regression of the reviewed legacy-comparison interface.

Uses only synthetic generated arrays and a fake integrator. No paths to actual
historical archives are embedded, and no native library, scheduler, network, or
research input is accessed. A reviewed local driver directory is required.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"missing driver module {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fail(fn, what):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"accepted invalid {what}")


class FakeIntegrator:
    """Deterministic advance independent of dynamics, with nonuniform Psbar."""

    N = 1
    h = None
    lib = SimpleNamespace(openlbm_memory_bytes=lambda _: 123)

    def __init__(self):
        self.bs = [np.array([[81_000.0, 97_000.0], [102_000.0, 88_000.0]])]
        self.factor = np.array([[0.003, -0.002], [0.0015, -0.004]])

    def step(self, state):
        return state + 1.0, SimpleNamespace(matvecs=1, abs_residual=0.0)

    def pressure(self, state):
        p = self.factor * state[0]
        return self.bs[-1] * np.expm1(p), self.bs[-1] * p

    def decode(self, state):
        field = np.full((1, 2, 2), state[0])
        return field, -field, 2 * field, (self.bs[-1] * self.factor * state[0])[::-1, :]


def verify_clock(driver):
    d = dict(
        sigma=np.array([0.5]),
        sigma_half=np.array([1.0, 0.0]),
        lat_north_to_south=np.array([35.0, -35.0]),
        lon=np.array([0.0, 180.0]),
        gaussian_weights=np.array([1.0, 1.0]),
    )
    for dt in (2400, 1200):
        m = 86400 // dt
        c = dict(dt_sec=dt, nsteps=2 * m)
        for mode, offset in (("clock_matched", 1), ("zero_clock", 0)):
            n = FakeIntegrator()
            out, stats = driver.integrate_daily(n, c, d, mode)
            # Hand-build exact old sample indices, not using driver.sampling().
            expected_indices = [np.arange(1, m), np.arange(m, 2 * m)]
            assert np.array_equal(out["day_sample_count"], [m - 1, m])  # noqa: S101
            assert np.array_equal(out["day_duration_seconds"], [(m - 1) * dt, m * dt])  # noqa: S101
            assert np.array_equal(out["time_midpoint_seconds"], [43200.0, 129600.0])  # noqa: S101
            assert stats["native_steps"] == 2 * m + offset  # noqa: S101
            for day, indices in enumerate(expected_indices):
                values = indices.astype(float) + offset
                # Independent per-sample transform, then physical mean.
                pi = values[:, None, None] * n.factor
                physical = np.mean(n.bs[-1] * np.expm1(pi), axis=0)[::-1, :]
                linear = np.mean(n.bs[-1] * pi, axis=0)[::-1, :]
                wrong = (n.bs[-1] * np.expm1(pi.mean(axis=0)))[::-1, :]
                assert np.allclose(out["ps_Pa"][day], physical, rtol=1e-14, atol=1e-10)  # noqa: S101
                assert np.allclose(out["ps_linear_Pa"][day], linear, rtol=1e-14, atol=1e-10)  # noqa: S101
                assert np.max(np.abs(wrong - physical)) > 1.0, (  # noqa: S101
                    "fixture must distinguish order of averaging"
                )
                assert np.all(out["u"][day] == values.mean())  # noqa: S101
                assert np.all(out["v"][day] == -values.mean())  # noqa: S101
                assert np.all(out["T"][day] == 2 * values.mean())  # noqa: S101
    print("Both clocks and two-day pressure-before-averaging verified for both time steps.")


def verify_metrics(metrics):
    nlat, nlon, nlev, ndays = 8, 16, 3, 2
    mu, w = np.polynomial.legendre.leggauss(nlat)
    lat = np.rad2deg(np.arcsin(mu))[::-1]
    lon = np.arange(nlon) * 360 / nlon
    half = np.array([1.0, 0.7, 0.2, 0.0])
    sigma = np.array([0.85, 0.45, 0.1])
    base = {
        "sigma": sigma,
        "sigma_half": half,
        "lat_north_to_south": lat,
        "lon": lon,
        "gaussian_weights": w[::-1],
        "time_midpoint_seconds": np.array([43200.0, 129600.0]),
        "day_duration_seconds": np.array([84000.0, 86400.0]),
        "day_sample_count": np.array([35, 36]),
    }
    shape = (ndays, nlev, nlat, nlon)
    t, k, j, i = np.indices(shape)
    u = 2 * t + 4 * k + 3 * j - 2 * i
    p = 7 * t[:, 0] + 4 * j[:, 0] - i[:, 0]
    old = dict(
        base, u=u.astype(float), v=-u.astype(float), T=np.full(shape, 0.1), ps_Pa=p.astype(float)
    )
    new = dict(base, u=u + 3.0, v=-u - 2.0, T=np.full(shape, 0.2), ps_Pa=p + 5.0)
    rows = metrics.metrics_rows(old, new)
    assert len(rows) == 2 * (ndays + 1) * (3 * (nlev + 2) + 1) == 96  # noqa: S101
    idx = {
        (r["region"], r["time"], r["level"], r["vertical_weighting"], r["field"]): r for r in rows
    }
    assert len(idx) == len(rows)  # noqa: S101
    area = np.broadcast_to(w[::-1, None] / (2 * nlon), (nlat, nlon))
    # Independent true area × sigma-thickness × time weights.  # noqa: RUF003
    td = np.array([84000.0, 86400.0])
    ds = np.array([0.3, 0.5, 0.2])
    weights = td[:, None, None, None] * ds[None, :, None, None] * area[None, None, :, :]
    weights /= weights.sum()
    r = idx[("global", "all_days", "all", "sigma_thickness_time", "u")]
    np.testing.assert_allclose(
        [r["reference_rms"], r["rmse"], r["bias"], r["anomaly_correlation"]],
        [np.sqrt(np.sum(weights * u * u)), 3.0, 3.0, 1.0],
        atol=1e-14,
    )
    temp = idx[("global", "all_days", "all", "sigma_thickness_time", "T")]
    assert temp["anomaly_correlation"] is None and not temp["correlation_defined"]  # noqa: S101
    assert np.isclose(temp["rmse"], 0.1)  # noqa: S101
    pressure = idx[("global", "all_days", "surface", "area_time", "ps_Pa")]
    assert np.isclose(  # noqa: S101
        pressure["mass_difference_kg"], 4 * np.pi * 6370000.0**2 * 5 / 9.800000190734863
    )
    for bad in ([1.0, -1.0], [1.0, 0.0], [1.0, np.nan], [1.0, np.inf]):
        fail(lambda: metrics.primary_metrics([1.0, 2.0], [1.0, 3.0], bad), "weight")  # noqa: B023
    fail(lambda: metrics.metrics_rows(old, dict(new, lon=new["lon"][::-1])), "axis mismatch")
    identical_bad_time = dict(base, day_sample_count=np.array([36, 36]))
    fail(
        lambda: metrics.metrics_rows(
            dict(old, **identical_bad_time), dict(new, **identical_bad_time)
        ),
        "historical clock",
    )
    fail(lambda: metrics.metrics_rows(old, dict(new, u=np.full(shape, np.nan))), "nonfinite field")
    sink = io.StringIO()
    writer = csv.DictWriter(sink, fieldnames=metrics.CSV_FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    sink.seek(0)
    parsed = list(csv.DictReader(sink))
    assert len(parsed) == len(rows)  # noqa: S101
    assert any(row["field"] == "T" and row["anomaly_correlation"] == "" for row in parsed)  # noqa: S101
    print(
        "96 actual metric rows, independent numerical value/weights, undefined correlation, invalid axis/clock/weight rejection verified."  # noqa: E501
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--driver-dir", type=Path, required=True)
    args = p.parse_args()
    driver = load_module(args.driver_dir / "legacy_compare.py", "synthetic_legacy_driver")
    metrics = load_module(args.driver_dir / "primary_metrics.py", "synthetic_legacy_metrics")
    driver._self_test()
    metrics._self_test()
    verify_clock(driver)
    verify_metrics(metrics)
    print(
        "Model-free legacy comparison interface validation passed. No research result was generated."  # noqa: E501
    )


if __name__ == "__main__":
    main()
