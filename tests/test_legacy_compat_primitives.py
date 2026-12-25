"""Synthetic independent checks for experimental historical state primitives."""

from __future__ import annotations

import numpy as np
import pytest
from openlbm import DryLBM
from openlbm._legacy_compat import (
    orient_scalar_to_native,
    passive_q_transport_tangent,
    pressure_history_physical_mean,
    pressure_log_from_physical,
    pressure_mix_in_physical_space,
    pressure_physical_from_log,
    scalar_projection_diagnostic,
    virtual_temperature,
    virtual_temperature_tangent,
)


def test_pressure_physical_conversion_and_history():
    basic = np.array([[90_000.0, 103_000.0], [82_000.0, 95_000.0]])
    physical = np.array([[1e-14, -1e-13], [120.0, -400.0]])
    encoded = pressure_log_from_physical(basic, physical)
    assert encoded[0, 0] != 0.0
    np.testing.assert_allclose(
        pressure_physical_from_log(basic, encoded), physical, rtol=2e-15, atol=0.0
    )
    previous, current = np.full_like(basic, 0.01), np.full_like(basic, -0.01)
    # Symmetric logs have mean zero, while physical pressure perturbations do not.
    np.testing.assert_allclose(
        pressure_history_physical_mean(basic, [previous, current]),
        basic * (np.cosh(previous) - 1.0),
        rtol=1e-11,
        atol=1e-11,
    )
    beta = 1.0 / 19.0
    expect = basic * (beta * np.expm1(previous) + (1.0 - beta) * np.expm1(current))
    mixed = pressure_mix_in_physical_space(basic, previous, current, beta)
    np.testing.assert_allclose(pressure_physical_from_log(basic, mixed), expect, rtol=2e-15)
    np.testing.assert_allclose(
        pressure_history_physical_mean(basic, [previous, current], [9.5e306, 1.71e308]),
        expect,
        rtol=2e-15,
    )
    assert np.all(mixed - (beta * previous + (1.0 - beta) * current) > 9e-6)


@pytest.mark.parametrize(
    "func,args",
    [
        (pressure_log_from_physical, ([100.0], [-100.0])),
        (pressure_log_from_physical, ([0.0], [0.0])),
        (pressure_log_from_physical, ([100.0], [np.nan])),
        (pressure_log_from_physical, ([100.0, 100.0], [1.0])),
        (pressure_physical_from_log, ([100.0], [-1000.0])),
        (pressure_physical_from_log, ([100.0], [20.0 + 1j])),
        (pressure_history_physical_mean, ([100.0], [[0.0], [np.nan]], [1.0, 0.0])),
        (pressure_history_physical_mean, ([100.0], [[0.0]], [0.0])),
        (pressure_history_physical_mean, ([100.0], [[0.0]], [-1.0])),
        (pressure_history_physical_mean, ([100.0], [])),
        (pressure_mix_in_physical_space, ([100.0], [0.0], [0.0], 1.01)),
    ],
)
def test_invalid_pressure_rejected(func, args):
    with pytest.raises(ValueError):
        func(*args)


def test_virtual_temperature_signed_and_independent_fd():
    temperature = np.array([[285.0, 295.0], [230.0, 255.0]])
    q = np.array([[0.017, -1e-4], [0.0, 7e-4]])
    t_prime = np.array([[1.0, -0.7], [2.0, -1.5]])
    q_prime = np.array([[3e-4, -4e-4], [1e-6, -8e-5]])
    const = {"r_dry": 287.0, "r_vapour": 461.0}
    actual = virtual_temperature_tangent(temperature, q, t_prime, q_prime, **const)
    e = 1e-3
    # Evaluate the nonlinear function directly, rather than reusing the tangent.
    fd = (
        virtual_temperature(temperature + e * t_prime, q + e * q_prime, **const)
        - virtual_temperature(temperature - e * t_prime, q - e * q_prime, **const)
    ) / (2 * e)
    np.testing.assert_allclose(actual, fd, rtol=2e-10, atol=5e-11)
    assert virtual_temperature(temperature, q, **const)[0, 1] < temperature[0, 1]
    np.testing.assert_array_equal(
        virtual_temperature_tangent(
            temperature, np.zeros_like(q), t_prime, np.zeros_like(q_prime), **const
        ),
        t_prime,
    )
    with pytest.raises(ValueError):
        virtual_temperature(temperature, np.full_like(q, -2.0), **const)
    with pytest.raises(ValueError):
        virtual_temperature(temperature, np.zeros_like(q), r_dry=0.0, r_vapour=461.0)


def test_explicit_axes_scalar_projection_and_mean():
    with DryLBM(truncation=7, nlev=3, nlat=16, nlon=32, num_threads=1) as model:
        lat = np.deg2rad(model.lat)[None, :, None]
        lon = np.deg2rad(model.lon)[None, None, :]
        means = np.array([0.001, -0.0002, 0.0004])
        retained = means[:, None, None] + 0.001 * np.cos(lat) * np.cos(lon)
        raw = retained + 0.002 * np.cos(lat) * np.cos(10.0 * lon)
        original = raw.copy()
        oriented = orient_scalar_to_native(
            model,
            raw[::-1, ::-1, :],
            sigma=model.sigma[::-1],
            latitude_degrees=model.lat[::-1],
            longitude_degrees=model.lon,
        )
        np.testing.assert_array_equal(oriented, raw)
        projected = scalar_projection_diagnostic(model, raw)
        np.testing.assert_array_equal(raw, original)
        np.testing.assert_allclose(projected["projected_grid"], retained, atol=2e-16, rtol=0)
        np.testing.assert_allclose(projected["raw_gaussian_mean"], means, atol=2e-17, rtol=0)
        np.testing.assert_allclose(projected["projected_gaussian_mean"], means, atol=2e-17, rtol=0)
        np.testing.assert_allclose(projected["spectrum"][:, 0], means, atol=2e-17, rtol=0)
        # Normalized m=1,n=1 cos harmonic: coefficient amp/(2*sqrt(3/2)).
        np.testing.assert_allclose(
            projected["spectrum"][:, model.truncation + 1], 0.001 / np.sqrt(6.0), rtol=1e-13
        )
        with pytest.raises(ValueError, match="longitude"):
            orient_scalar_to_native(
                model,
                raw,
                sigma=model.sigma,
                latitude_degrees=model.lat,
                longitude_degrees=np.roll(model.lon, 1),
            )
        with pytest.raises(ValueError, match="latitude"):
            orient_scalar_to_native(
                model,
                raw,
                sigma=model.sigma,
                latitude_degrees=model.lat + 0.1,
                longitude_degrees=model.lon,
            )
        with pytest.raises(ValueError, match="masked"):
            scalar_projection_diagnostic(model, np.ma.array(raw, mask=raw < 0.0))


def _manufactured(model):
    # Smooth, analytic spherical q and winds. Meridional speed is A*cos(latitude)
    # so it is globally regular but generally divergent. The input q is signed.
    radius = 6.371e6
    phi = np.deg2rad(model.lat)[None, :, None]
    lam = np.deg2rad(model.lon)[None, None, :]
    sigma = model.sigma[:, None, None]
    b0 = 0.001 + 0.003 * sigma
    a = 0.0003 + 0.0012 * sigma
    b = 0.0021 - 0.003 * sigma
    c = -0.0013 + 0.002 * sigma
    p0 = 0.0001 - 0.0004 * sigma
    ap = 0.0002 + 0.0004 * sigma
    bp = 0.0003 - 0.0001 * sigma
    cp = -0.0004 + 0.0003 * sigma

    def field(e0, e1, e2, e3):
        return e0 + e1 * np.sin(phi) + np.cos(phi) * (e2 * np.cos(lam) + e3 * np.sin(lam))

    def dlon(e2, e3):
        return np.cos(phi) * (-e2 * np.sin(lam) + e3 * np.cos(lam))

    def dlat(e1, e2, e3):
        return e1 * np.cos(phi) - np.sin(phi) * (e2 * np.cos(lam) + e3 * np.sin(lam))

    qbar = field(b0, a, b, c)
    qprime = field(p0, ap, bp, cp)
    omega0 = 2e-6 + 1e-6 * sigma
    omega1 = -0.7e-6 + 0.2e-6 * sigma
    merid0 = (-2.0 + 4.0 * sigma) / radius
    merid1 = (0.4 - 0.7 * sigma) / radius
    ubar = np.broadcast_to(radius * omega0 * np.cos(phi), qbar.shape)
    vbar = np.broadcast_to(radius * merid0 * np.cos(phi), qbar.shape)
    uprime = np.broadcast_to(radius * omega1 * np.cos(phi), qbar.shape)
    vprime = np.broadcast_to(radius * merid1 * np.cos(phi), qbar.shape)
    vor, div = model.uv_to_vordiv(uprime, vprime)
    np.testing.assert_array_equal(vor[:, 0], 0.0)
    np.testing.assert_array_equal(div[:, 0], 0.0)
    half = model.sigma_half
    theta = half[1:-1, None, None]
    wbar = np.zeros((model.nlev + 1, model.nlat, model.nlon))
    wprime = np.zeros_like(wbar)
    wbar[1:-1] = 2e-6 * np.sin(np.pi * theta) * (1.0 + 0.3 * np.cos(phi) * np.cos(lam))
    wprime[1:-1] = -1.2e-6 * np.sin(np.pi * theta) * (1.0 + 0.2 * np.cos(phi) * np.sin(lam))

    # Independent nonlinear primitive with prescribed sigma velocities:
    # analytic spherical differential advection plus finite-volume flux balance.
    def nonlinear(epsilon):
        q = qbar + epsilon * qprime
        w = wbar + epsilon * wprime
        horizontal = -(omega0 + epsilon * omega1) * dlon(b + epsilon * bp, c + epsilon * cp) - (
            merid0 + epsilon * merid1
        ) * np.cos(phi) * dlat(a + epsilon * ap, b + epsilon * bp, c + epsilon * cp)
        decreasing = half[0] > half[-1]
        q_asc, w_asc, s_asc = (q[::-1], w[::-1], half[::-1]) if decreasing else (q, w, half)
        faces = np.empty_like(w_asc)
        faces[0], faces[-1] = q_asc[0], q_asc[-1]
        faces[1:-1] = (q_asc[1:] + q_asc[:-1]) / 2.0
        vertical = (-np.diff(w_asc * faces, axis=0) + q_asc * np.diff(w_asc, axis=0)) / np.diff(
            s_asc
        )[:, None, None]
        return horizontal + (vertical[::-1] if decreasing else vertical)

    eps = 1e-3
    expected_grid = (nonlinear(eps) - nonlinear(-eps)) / (2.0 * eps)
    params = dict(
        raw_qbar_kgkg=qbar,
        q_prime_spec_kgkg=model.grid_to_spec_3d(qprime),
        raw_ubar_mps=ubar,
        raw_vbar_mps=vbar,
        vor_prime_spec_per_s=vor,
        div_prime_spec_per_s=div,
        sigma_velocity_bar_per_s=wbar,
        sigma_velocity_prime_per_s=wprime,
    )
    return params, expected_grid


@pytest.mark.parametrize("descending", [False, True])
def test_native_passive_q_divergent_wind_vertical_flux_and_mean(descending):
    half = np.array([0.0, 0.17, 0.58, 1.0])
    sigma = np.array([0.08, 0.38, 0.83])
    if descending:
        half, sigma = half[::-1], sigma[::-1]
    with DryLBM(
        truncation=7, nlev=3, nlat=16, nlon=32, sigma=sigma, sigma_half=half, num_threads=1
    ) as model:
        params, expected_grid = _manufactured(model)
        expected = model.grid_to_spec_3d(expected_grid)
        # The exact analytic flux tangent need only agree at roundoff with the
        # independent finite-difference reference; normalize the tolerance in SI units.
        before = model.get_basic_state()
        actual = passive_q_transport_tangent(model, **params)
        np.testing.assert_allclose(actual, expected, rtol=3e-9, atol=3e-20)
        assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 2e-10
        assert np.any(params["q_prime_spec_kgkg"][:, 0] != 0.0)
        forcing = np.zeros_like(actual)
        forcing[:, 0] = 1e-12
        np.testing.assert_array_equal(
            passive_q_transport_tangent(model, **params, forcing_spec_kgkg_per_s=forcing),
            actual + forcing,
        )
        # Constant scalar is materially stationary even under divergent wind
        # and interior sigma velocity, for both constant basic and perturbation.
        const_qbar = np.full_like(params["raw_qbar_kgkg"], 0.002)
        const_qprime = model.grid_to_spec_3d(np.full_like(const_qbar, -0.0001))
        constant = passive_q_transport_tangent(
            model, **dict(params, raw_qbar_kgkg=const_qbar, q_prime_spec_kgkg=const_qprime)
        )
        np.testing.assert_allclose(constant, 0.0, atol=1e-22, rtol=0.0)

        bad_vor = params["vor_prime_spec_per_s"].copy()
        bad_vor[:, 0] = 1e-6
        for field, bad in (
            ("raw_qbar_kgkg", np.full_like(const_qbar, np.nan)),
            ("q_prime_spec_kgkg", params["q_prime_spec_kgkg"][:-1]),
            ("sigma_velocity_bar_per_s", np.ones_like(params["sigma_velocity_bar_per_s"])),
            ("vor_prime_spec_per_s", bad_vor),
        ):
            with pytest.raises(ValueError):
                passive_q_transport_tangent(model, **dict(params, **{field: bad}))
        # These operations do not alter the existing model or its dry native state size.
        assert model.state_size == (3 * model.nlev + 1) * model.nmodes
        for key, value in before.items():
            np.testing.assert_array_equal(model.get_basic_state()[key], value)
