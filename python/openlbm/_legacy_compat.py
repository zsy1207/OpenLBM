"""Internal, experimental primitives for historical sigma-coordinate comparisons.

These are intentionally not a coupled atmospheric model or a stable public API.
The existing dry state, native ABI, solver and time integrator are unchanged.
Humidity denotes specific humidity (vapour mass fraction in kg/kg); finite
signed values from historical basic states are preserved. Raw basic fields
and their retained spectra have different meanings. Grid arguments must already
follow the model's declared native axes.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .model import DryLBM


def _finite_real(value, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    if np.ma.isMaskedArray(value) and np.any(np.ma.getmaskarray(value)):
        raise ValueError(f"{name} must not contain masked entries")
    source = np.asarray(value)
    if source.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    if shape is not None and source.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    result = np.asarray(source, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _same_shape(first: np.ndarray, second, name: str) -> np.ndarray:
    return _finite_real(second, name, first.shape)


def _positive_base_pressure(base_pa) -> np.ndarray:
    base = _finite_real(base_pa, "basic pressure [Pa]")
    if np.any(base <= 0.0):
        raise ValueError("basic pressure must be positive")
    return base


def pressure_log_from_physical(base_pa, anomaly_pa) -> np.ndarray:
    """Encode physical pressure anomaly in Pa as dimensionless log pressure anomaly."""
    base = _positive_base_pressure(base_pa)
    delta = _same_shape(base, anomaly_pa, "physical pressure anomaly [Pa]")
    if np.any(delta <= -base):
        raise ValueError("reconstructed absolute pressure must be positive")
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        log_pressure = np.log1p(delta / base)
    if not np.isfinite(log_pressure).all():
        raise ValueError("encoded log pressure is not finite")
    return log_pressure


def pressure_physical_from_log(base_pa, log_anomaly) -> np.ndarray:
    """Decode a logarithmic pressure anomaly into physical Pa, not linearized Pa."""
    base = _positive_base_pressure(base_pa)
    log_pressure = _same_shape(base, log_anomaly, "log pressure anomaly")
    with np.errstate(over="raise", invalid="raise"):
        physical = base * np.expm1(log_pressure)
    if not np.isfinite(physical).all() or np.any(physical <= -base):
        raise ValueError("reconstructed absolute pressure is not representably positive")
    return physical


def pressure_mix_in_physical_space(base_pa, previous_log, current_log, prior_weight):
    """Mix two physical pressure anomalies, then encode log pressure.

    The weight is supplied by the caller; this does not choose a time filter.
    """
    weight = float(prior_weight)
    if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
        raise ValueError("prior weight must be in [0, 1]")
    previous = pressure_physical_from_log(base_pa, previous_log)
    current = pressure_physical_from_log(base_pa, current_log)
    return pressure_log_from_physical(base_pa, weight * previous + (1.0 - weight) * current)


def pressure_history_physical_mean(base_pa, log_samples, sample_weights=None):
    """Weighted average in physical Pa, evaluating each log sample before averaging.

    The leading sample axis and optional finite nonnegative weights are explicit.
    This is only the conversion and averaging operation, not a history clock.
    A mean of logarithmic anomalies followed by decoding is not equivalent.
    """
    base = _positive_base_pressure(base_pa)
    if np.ma.isMaskedArray(log_samples) and np.any(np.ma.getmaskarray(log_samples)):
        raise ValueError("pressure samples must not contain masked entries")
    samples = np.asarray(log_samples)
    if samples.ndim != base.ndim + 1 or samples.shape[1:] != base.shape or not samples.shape[0]:
        raise ValueError("pressure samples require a nonempty leading sample axis")
    count = samples.shape[0]
    weights = (
        np.ones(count, dtype=np.float64)
        if sample_weights is None
        else _finite_real(sample_weights, "sample weights", (count,))
    )
    if np.any(weights < 0) or not np.any(weights > 0):
        raise ValueError("sample weights must be nonnegative and have positive sum")
    # Normalize safely even if the caller scales valid weights by a large constant.
    normalized = weights / weights.max()
    normalized /= normalized.sum()
    mean = np.zeros_like(base)
    with np.errstate(over="raise", invalid="raise"):
        for sample, weight in zip(samples, normalized, strict=True):
            # Validate every supplied sample, even a sample of zero weight.
            mean += weight * pressure_physical_from_log(base, sample)
    if not np.isfinite(mean).all() or np.any(mean <= -base):
        raise ValueError("averaged physical pressure is not representably positive")
    return mean


def _virtual_coeff(r_dry: float, r_vapour: float) -> float:
    dry, vapour = float(r_dry), float(r_vapour)
    if not (math.isfinite(dry) and math.isfinite(vapour) and 0 < dry <= vapour):
        raise ValueError("invalid dry-air/water-vapour gas constants")
    epsilon = vapour / dry - 1.0
    if not math.isfinite(epsilon):
        raise ValueError("virtual temperature coefficient is not finite")
    return epsilon


def virtual_temperature(base_T_K, base_q_kgkg, *, r_dry: float, r_vapour: float):
    """Return T*(1 + (Rv/Rd-1)*q), preserving finite signed q."""
    temperature = _finite_real(base_T_K, "basic temperature [K]")
    q = _same_shape(temperature, base_q_kgkg, "basic humidity [kg/kg]")
    epsilon = _virtual_coeff(r_dry, r_vapour)
    with np.errstate(over="raise", invalid="raise"):
        factor = 1.0 + epsilon * q
        result = temperature * factor
    if np.any(temperature <= 0.0) or np.any(result <= 0.0) or not np.isfinite(result).all():
        raise ValueError("basic and virtual temperatures must be finite and positive")
    return result


def virtual_temperature_tangent(
    base_T_K, base_q_kgkg, T_prime_K, q_prime_kgkg, *, r_dry: float, r_vapour: float
):
    """Independent exact product tangent; no changes to the dry model's temperature."""
    temperature = _finite_real(base_T_K, "basic temperature [K]")
    q = _same_shape(temperature, base_q_kgkg, "basic humidity [kg/kg]")
    t_prime = _same_shape(temperature, T_prime_K, "temperature perturbation [K]")
    q_prime = _same_shape(temperature, q_prime_kgkg, "humidity perturbation [kg/kg]")
    epsilon = _virtual_coeff(r_dry, r_vapour)
    with np.errstate(over="raise", invalid="raise"):
        factor = 1.0 + epsilon * q
        basic_virtual = temperature * factor
        result = factor * t_prime + epsilon * temperature * q_prime
    if (
        np.any(temperature <= 0.0)
        or np.any(basic_virtual <= 0.0)
        or not np.isfinite(basic_virtual).all()
        or not np.isfinite(result).all()
    ):
        raise ValueError("invalid virtual temperature or tangent")
    return result


def _grid_shape(model: DryLBM) -> tuple[int, int, int]:
    return model.nlev, model.nlat, model.nlon


def _axis_flip(actual, expected: np.ndarray, name: str, *, allow_reverse: bool) -> bool:
    source = _finite_real(actual, name, expected.shape)
    # These primitives do not resample coordinates. The tolerance only admits
    # double-precision roundoff, and is much smaller than any supported grid spacing.
    # Sigma must be exactly the already selected model coordinate.
    atol = 0.0 if name == "sigma" else 32.0 * np.finfo(float).eps * max(1.0, abs(expected).max())

    def matches(candidate):
        return np.allclose(candidate, expected, rtol=0.0, atol=atol)

    if matches(source):
        return False
    if allow_reverse and matches(source[::-1]):
        return True
    raise ValueError(f"{name} does not match the native model coordinate")


def orient_scalar_to_native(
    model: DryLBM, grid, *, sigma, latitude_degrees, longitude_degrees
) -> np.ndarray:
    """Verify explicit scalar coordinates and orient (sigma, lat, lon) to native storage.

    Only reversal of sigma or latitude is supported. No inferred array-axis
    order, longitude rolling, interpolation, regridding, clipping or unit conversion.
    """
    values = _finite_real(grid, "scalar grid", _grid_shape(model))
    flip_sigma = _axis_flip(sigma, np.asarray(model.sigma), "sigma", allow_reverse=True)
    flip_lat = _axis_flip(latitude_degrees, np.asarray(model.lat), "latitude", allow_reverse=True)
    _axis_flip(longitude_degrees, np.asarray(model.lon), "longitude", allow_reverse=False)
    return values[:: -1 if flip_sigma else 1, :: -1 if flip_lat else 1, :].copy(order="C")


def scalar_projection_diagnostic(model: DryLBM, raw_q_kgkg):
    """Return retained spectrum/grid and per-level Gaussian means, without altering raw q.

    The caller decides whether a subsequent calculation uses the raw fields;
    these diagnostic arrays are not a new basic state or projection provenance.
    """
    raw = _finite_real(raw_q_kgkg, "raw humidity [kg/kg]", _grid_shape(model))
    coefficients = model.grid_to_spec_3d(raw)
    projected = model.spec_to_grid_3d(coefficients)
    if not np.isfinite(coefficients).all() or not np.isfinite(projected).all():
        raise ValueError("nonfinite scalar projection")
    weights = model.gauss_weights / model.gauss_weights.sum()
    with np.errstate(over="raise", invalid="raise"):
        raw_mean = raw.mean(axis=-1) @ weights
        projected_mean = projected.mean(axis=-1) @ weights
    if not np.isfinite(raw_mean).all() or not np.isfinite(projected_mean).all():
        raise ValueError("nonfinite scalar mean")
    return {
        "spectrum": coefficients,
        "projected_grid": projected,
        "raw_gaussian_mean": raw_mean,
        "projected_gaussian_mean": projected_mean,
    }


def passive_q_transport_tangent(
    model: DryLBM,
    *,
    raw_qbar_kgkg,
    q_prime_spec_kgkg,
    raw_ubar_mps,
    raw_vbar_mps,
    vor_prime_spec_per_s,
    div_prime_spec_per_s,
    sigma_velocity_bar_per_s,
    sigma_velocity_prime_per_s,
    forcing_spec_kgkg_per_s=None,
) -> np.ndarray:
    """Spectral tangent of conservative passive-scalar advection on a sigma grid.

    Horizontal material advection is -div(v*q) + q*div(v); vertical material
    advection uses centered interface flux and its scalar times face divergence.
    The caller supplies both sigma face velocities, in model-native full/half
    level orientation with zero boundary velocity. This function does not
    solve mass continuity, virtual-temperature feedback, damping or time
    integration. This reference composition uses public transforms; it is not
    a fused or cached production kernel. Humidity is separate from the dry
    packed state; its scalar
    degree-zero coefficient is physical and must not be removed.
    """
    k, y, x = shape = _grid_shape(model)
    spec_shape = (k, model.nmodes)
    face_shape = (k + 1, y, x)
    qbar = _finite_real(raw_qbar_kgkg, "raw basic humidity [kg/kg]", shape)
    ubar = _finite_real(raw_ubar_mps, "raw basic zonal wind [m/s]", shape)
    vbar = _finite_real(raw_vbar_mps, "raw basic meridional wind [m/s]", shape)
    q_spec = _finite_real(q_prime_spec_kgkg, "humidity spectrum [kg/kg]", spec_shape)
    vor = _finite_real(vor_prime_spec_per_s, "vorticity spectrum [s^-1]", spec_shape)
    div = _finite_real(div_prime_spec_per_s, "divergence spectrum [s^-1]", spec_shape)
    if np.any(vor[:, 0] != 0.0) or np.any(div[:, 0] != 0.0):
        raise ValueError("wind spectra must have zero degree-zero coefficients")
    wbar = _finite_real(sigma_velocity_bar_per_s, "basic sigma velocity [s^-1]", face_shape)
    wprime = _finite_real(
        sigma_velocity_prime_per_s, "sigma velocity perturbation [s^-1]", face_shape
    )
    if np.any(wbar[[0, -1]] != 0.0) or np.any(wprime[[0, -1]] != 0.0):
        raise ValueError("sigma velocities must vanish at both boundaries")
    half = _finite_real(model.sigma_half, "sigma interfaces", (k + 1,))
    delta = np.diff(half)
    if not (np.all(delta > 0.0) or np.all(delta < 0.0)):
        raise ValueError("sigma interfaces must be strictly monotone")
    thickness = abs(delta)
    direction = 1.0 if delta[0] > 0.0 else -1.0
    forcing = (
        None
        if forcing_spec_kgkg_per_s is None
        else _finite_real(forcing_spec_kgkg_per_s, "humidity forcing spectrum", spec_shape)
    )
    qprime = model.spec_to_grid_3d(q_spec)
    uprime, vprime = model.vordiv_to_uv(vor, div)
    _, divbar_spec = model.uv_to_vordiv(ubar, vbar)
    divbar = model.spec_to_grid_3d(divbar_spec)
    divprime = model.spec_to_grid_3d(div)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        # Bilinear tangent of the material advection in centered interface form.
        face = (
            -0.5
            * direction
            * (wbar[1:-1] * np.diff(qprime, axis=0) + wprime[1:-1] * np.diff(qbar, axis=0))
        )
        local = qprime * divbar + qbar * divprime
        local[:-1] += face / thickness[:-1, None, None]
        local[1:] += face / thickness[1:, None, None]
        _, flux_divergence = model.uv_to_vordiv(
            ubar * qprime + uprime * qbar, vbar * qprime + vprime * qbar
        )
        tendency = model.grid_to_spec_3d(local) - flux_divergence
        if forcing is not None:
            tendency += forcing
    if not np.isfinite(tendency).all():
        raise ValueError("nonfinite humidity tendency")
    return tendency
