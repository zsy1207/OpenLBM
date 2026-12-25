"""Internal historical dry pressure conversion and history primitives.

The existing DryLBM linear-Pa convention and native ABI remain unchanged.
Historical physical pressure anomalies require a nonlinear conversion at
each sample, before mixing or accumulating them. These helpers do not choose
the integration scheme, history clock or model mode.
"""

from __future__ import annotations

import math

import numpy as np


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


def _validate_absolute_pressure(base: np.ndarray, anomaly: np.ndarray) -> None:
    # Finite operands do not guarantee a finite reconstructed absolute pressure.
    # Fail closed on overflow or loss of positive total pressure.
    with np.errstate(over="ignore", invalid="ignore"):
        total = base + anomaly
    if not np.isfinite(total).all() or np.any(total <= 0.0):
        raise ValueError("reconstructed absolute pressure must be finite and positive")


def pressure_log_from_physical(base_pa, anomaly_pa) -> np.ndarray:
    """Encode physical pressure anomaly in Pa as dimensionless log pressure anomaly."""
    base = _positive_base_pressure(base_pa)
    delta = _same_shape(base, anomaly_pa, "physical pressure anomaly [Pa]")
    _validate_absolute_pressure(base, delta)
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
    _validate_absolute_pressure(base, physical)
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
    _validate_absolute_pressure(base, mean)
    return mean
