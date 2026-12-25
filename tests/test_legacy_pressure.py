"""Synthetic checks of the internal historical dry pressure convention."""

from __future__ import annotations

import numpy as np
import pytest
from openlbm import DryLBM
from openlbm._legacy_pressure import (
    pressure_history_physical_mean,
    pressure_log_from_physical,
    pressure_mix_in_physical_space,
    pressure_physical_from_log,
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


def test_finite_anomaly_must_not_overflow_absolute_pressure():
    largest = np.finfo(float).max
    basic = np.array([0.75 * largest])
    physical = np.array([0.5 * largest])
    logarithmic = np.array([0.5])
    assert np.isfinite(physical).all() and np.isfinite(basic * np.expm1(logarithmic)).all()
    with pytest.raises(ValueError, match="absolute pressure"):
        pressure_log_from_physical(basic, physical)
    with pytest.raises(ValueError, match="absolute pressure"):
        pressure_physical_from_log(basic, logarithmic)
    with pytest.raises(ValueError, match="absolute pressure"):
        pressure_history_physical_mean(basic, [logarithmic])


def test_actual_native_log_pack_and_physical_history_are_distinct_from_linear_pa():
    with DryLBM(truncation=7, nlev=2, num_threads=1) as model:
        latitude = np.deg2rad(model.lat)[:, None]
        longitude = np.deg2rad(model.lon)[None, :]
        base = 95_000.0 + 2_000.0 * np.cos(latitude) * np.cos(longitude)
        temperature = np.full((model.nlev, model.nlat, model.nlon), 275.0)
        model.set_basic_state(T=temperature, ps=base)
        pi_a = 0.009 * np.cos(latitude) * np.cos(longitude) + 0.003 * np.sin(latitude)
        pi_b = -0.006 * np.cos(latitude) * np.cos(longitude) - 0.004 * np.cos(latitude) * np.sin(
            longitude
        )
        spec_a, spec_b = model.grid_to_spec_2d(pi_a), model.grid_to_spec_2d(pi_b)
        physical = pressure_physical_from_log(base, pi_a)
        correct = model.state_grid_to_spec(
            ps=pressure_log_from_physical(base, physical), ps_is_pa=False
        )
        linear_input = model.state_grid_to_spec(ps=physical, ps_is_pa=True)
        np.testing.assert_allclose(correct[-model.nmodes :], spec_a, rtol=2e-13, atol=1e-16)
        mismatch = np.linalg.norm(correct - linear_input) / np.linalg.norm(correct)
        assert mismatch > 0.002
        # The native public pressure state output remains linear Pa, not the historical
        # physical Pa perturbation. We must not change the established API to map it.
        np.testing.assert_allclose(
            model.state_spec_to_grid(correct)["ps"], base * pi_a, rtol=2e-12, atol=1e-10
        )
        prior_weight = 1 / 19
        exact = model.grid_to_spec_2d(
            pressure_mix_in_physical_space(base, pi_a, pi_b, prior_weight)
        )
        spectral_mix = prior_weight * spec_a + (1 - prior_weight) * spec_b
        assert np.linalg.norm(exact - spectral_mix) / np.linalg.norm(exact) > 1e-4
        samples = np.stack([pi_a, pi_b])
        actual = pressure_history_physical_mean(base, samples)
        expected = (base * np.expm1(pi_a) + base * np.expm1(pi_b)) / 2
        np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=1e-12)
        assert np.max(abs(actual - pressure_physical_from_log(base, samples.mean(axis=0)))) > 0.1
