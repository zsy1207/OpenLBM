"""Independent scalar and tangential-vector harmonic diagnostics.
Uses real-grid FFT, normalized associated Legendre recurrences, and Gaussian
quadrature, never the production model's transform. On the unit sphere, the
pol and tor vector harmonics describe divergent and rotational velocity
components in m/s rather than vorticity or divergence in inverse seconds.
For real fields, positive m contributes twice, m=0 once.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np


def _real(x, label):
    a = np.asarray(x)
    if (
        (np.ma.isMaskedArray(x) and np.ma.getmaskarray(x).any())
        or not np.isrealobj(a)
        or not np.issubdtype(a.dtype, np.number)
        or not np.isfinite(a).all()
    ):
        raise ValueError(f"{label} must be finite, numeric, real and unmasked")
    if (
        a.dtype.kind == "f"
        and a.dtype.itemsize > 8
        and np.any(np.abs(a) > np.finfo(np.float64).max)
    ):
        raise ValueError(f"{label} exceeds the finite float64 range")
    return np.asarray(a, dtype=np.float64)


@dataclass(frozen=True)
class GaussianSpectra:
    latitude: np.ndarray
    longitude: np.ndarray
    weights: np.ndarray
    truncation: int
    shape: tuple[int, int] = field(init=False)
    _mu: np.ndarray = field(init=False, repr=False)
    _coslat: np.ndarray = field(init=False, repr=False)
    _lambda0: float = field(init=False, repr=False)
    _factors: np.ndarray = field(init=False, repr=False)
    _tables: tuple = field(init=False, repr=False)

    def __post_init__(self):
        lat, lon, w = (
            _real(a, "axis").copy() for a in (self.latitude, self.longitude, self.weights)
        )
        t = self.truncation
        if lat.ndim != 1 or lon.ndim != 1 or w.shape != lat.shape:
            raise ValueError("one-dimensional native axes required")
        if (
            isinstance(t, (bool, np.bool_))
            or not isinstance(t, Integral)
            or not 1 <= t <= 256
            or len(lat) <= t
            or len(lon) <= 2 * t
            or len(lat) > 1024
            or len(lon) > 2048
        ):
            raise ValueError("grid cannot quadrature harmonics within diagnostic T/Y/X bounds")
        if np.any(np.abs(lat) >= 90.0):
            raise ValueError("Gaussian latitude nodes must be strictly between the poles")
        if np.all(np.diff(lat) < 0):
            reverse = True
        elif np.all(np.diff(lat) > 0):
            reverse = False
        else:
            raise ValueError("latitudes must be strictly monotonic")
        mu, w0 = np.polynomial.legendre.leggauss(len(lat))
        if reverse:
            mu, w0 = mu[::-1], w0[::-1]
        model_mu = np.sin(np.deg2rad(lat))
        if not np.allclose(model_mu, mu, rtol=0, atol=2e-12):
            raise ValueError("latitude values are not the exact native Gaussian nodes")
        if np.any(w <= 0):
            raise ValueError("Gaussian weights must be positive")
        normalized = w / np.max(w)
        normalized /= normalized.sum()
        if not np.allclose(normalized, w0 / w0.sum(), rtol=2e-10, atol=1e-13):
            raise ValueError("weights disagree with Gaussian nodes")
        unwrapped = np.unwrap(np.deg2rad(lon))
        if not np.allclose(np.diff(unwrapped), 2 * np.pi / len(lon), rtol=0, atol=2e-10):
            raise ValueError("longitudes must span a uniform full eastward circle")
        coslat = np.sqrt((1 - model_mu) * (1 + model_mu))
        factors = np.array([1.0] + [2.0] * t)
        for a in (lat, lon, normalized, model_mu, coslat, factors):
            a.setflags(write=False)
        object.__setattr__(self, "latitude", lat)
        object.__setattr__(self, "longitude", lon)
        object.__setattr__(self, "weights", normalized)
        object.__setattr__(self, "shape", (len(lat), len(lon)))
        object.__setattr__(self, "_mu", model_mu)
        object.__setattr__(self, "_coslat", coslat)
        object.__setattr__(self, "_lambda0", float(unwrapped[0]))
        object.__setattr__(self, "_factors", factors)

        # Associated Legendre functions normalized to unit globe-mean
        # squared complex spherical harmonics, Condon-Shortley phase.
        tables = []
        diagonal = np.ones(len(lat))
        for m in range(t + 1):
            if m:
                diagonal = -math.sqrt((2 * m + 1) / (2 * m)) * coslat * diagonal
            q = np.empty((t - m + 1, len(lat)))
            q[0] = diagonal
            if m < t:
                q[1] = math.sqrt(2 * m + 3) * model_mu * q[0]
            for n in range(m + 2, t + 1):
                a = math.sqrt((4 * n * n - 1) / (n * n - m * m))
                b = math.sqrt(
                    (2 * n + 1) * ((n - 1) ** 2 - m * m) / ((2 * n - 3) * (n * n - m * m))
                )
                q[n - m] = a * model_mu * q[n - m - 1] - b * q[n - m - 2]
            derivative = np.empty_like(q)
            for n in range(m, t + 1):
                term = (
                    math.sqrt((2 * n + 1) / (2 * n - 1) * (n * n - m * m)) * q[n - m - 1]
                    if n > m
                    else 0.0
                )
                derivative[n - m] = (term - n * model_mu * q[n - m]) / coslat
            q.setflags(write=False)
            derivative.setflags(write=False)
            tables.append((q, derivative))
        object.__setattr__(self, "_tables", tuple(tables))

    def _grid(self, x):
        a = _real(x, "field")
        if a.ndim < 2 or a.shape[-2:] != self.shape:
            raise ValueError("field must match the exact native Gaussian grid")
        return a

    def _fft(self, x):
        f = np.fft.rfft(self._grid(x), axis=-1) / self.shape[1]
        t = self.truncation
        return f[..., : t + 1] * np.exp(-1j * np.arange(t + 1) * self._lambda0)

    def scalar(self, x):
        """Return complex C[..., n, m] for a real scalar; m>n is zero."""
        a = self._grid(x)
        f = self._fft(a)
        t = self.truncation
        c = np.zeros((*a.shape[:-2], t + 1, t + 1), dtype=np.complex128)
        for m, (q, _) in enumerate(self._tables):
            c[..., m:, m] = f[..., m] @ (q * self.weights).T
        return c

    def wind(self, u, v):
        """Unit-sphere normalized gradient and perpendicular vector coefficients.

        u eastward, v northward. Poloidal (divergent) and toroidal
        (rotational) vector coefficients preserve the velocity-squared
        norm; this is not a dimensional vorticity or kinetic-energy spectrum.
        """
        u, v = self._grid(u), self._grid(v)
        if u.shape != v.shape:
            raise ValueError("wind component shapes differ")
        uf, vf = self._fft(u), self._fft(v)
        t = self.truncation
        pol = np.zeros((*u.shape[:-2], t + 1, t + 1), dtype=np.complex128)
        tor = np.zeros_like(pol)
        for m, (q, dq) in enumerate(self._tables):
            n = np.arange(m, t + 1)
            norm = np.sqrt(n * (n + 1))
            norm[n == 0] = 1.0
            w = self.weights / norm[:, None]
            z = (-1j * m * q / self._coslat) * w
            y = dq * w
            pol[..., m:, m] = uf[..., m] @ z.T + vf[..., m] @ y.T
            tor[..., m:, m] = -uf[..., m] @ y.T + vf[..., m] @ z.T
        return pol, tor

    def degree_power(self, c):
        """Globe mean squared norm by degree, real-field +/-m included."""
        a = np.asarray(c)
        if a.shape[-2:] != (self.truncation + 1, self.truncation + 1) or not np.isfinite(a).all():
            raise ValueError("invalid coefficient shape or nonfinite values")
        with np.errstate(over="raise", invalid="raise"):
            power = (abs(a) ** 2 * self._factors).sum(axis=-1)
        if not np.isfinite(power).all():
            raise FloatingPointError("harmonic power not representable")
        return power

    def area_mean_square(self, x):
        a = self._grid(x)
        with np.errstate(over="raise", invalid="raise"):
            return (np.mean(a * a, axis=-1) * self.weights).sum(axis=-1)


def paired_power(spectrum, reference, estimate):
    """Independent reference/estimate/error spectral squared norms per degree."""
    if np.shape(reference) != np.shape(estimate):
        raise ValueError("reference and estimate mode shapes differ")
    return {
        "reference_power": spectrum.degree_power(reference),
        "estimate_power": spectrum.degree_power(estimate),
        "error_power": spectrum.degree_power(estimate - reference),
    }


def spectral_summary(power, bands, vertical_weights=None, time_weights=None):
    """Aggregate degree powers only (never average per-degree relative errors).

    power has shape (time, degree) or (time, level, degree). Weights, if
    supplied, are explicit positive normalized time and layer factors.
    A structural-zero reference produces None, not an artificial denominator.
    """
    q = {k: _real(v, k) for k, v in power.items()}
    if set(q) != {"reference_power", "estimate_power", "error_power"}:
        raise ValueError("all three power arrays required")
    shape = q["reference_power"].shape
    if len(shape) not in (2, 3) or not all(v.shape == shape and np.all(v >= 0) for v in q.values()):
        raise ValueError("power arrays must be nonnegative and identically shaped")
    if any(n < 1 for n in shape):
        raise ValueError("empty power array")
    if len(shape) == 3:
        if vertical_weights is None:
            raise ValueError("layer weights required for multi-level comparison")
        v = _real(vertical_weights, "vertical weights")
        if v.shape != (shape[1],) or np.any(v <= 0):
            raise ValueError("positive vertical weights must match levels")
        v = v / v.max()
        v /= v.sum()
        q = {k: np.sum(a * v[None, :, None], axis=1) for k, a in q.items()}
    elif vertical_weights is not None:
        raise ValueError("surface spectra cannot use layer weights")
    if time_weights is None:
        time_weights = np.ones(shape[0])
    w = _real(time_weights, "time weights")
    if w.shape != (shape[0],) or np.any(w <= 0):
        raise ValueError("positive time weights must match samples")
    w = w / w.max()
    w /= w.sum()
    r, e, d = (q[k] for k in ("reference_power", "estimate_power", "error_power"))
    for lo, hi in bands:
        if not 0 <= lo <= hi < shape[-1]:
            raise ValueError("invalid degree band")

    def summarize(ref, est, err):
        rr, ee, dd = (float(a.sum()) for a in (ref, est, err))
        return dict(
            reference_power=rr,
            estimate_power=ee,
            error_power=dd,
            relative_l2=math.sqrt(dd) / math.sqrt(rr) if rr > 0 else None,
            absolute_rms=math.sqrt(dd),
            amplitude_ratio=math.sqrt(ee) / math.sqrt(rr) if rr > 0 else None,
            bands=[
                dict(
                    degrees=[lo, hi],
                    reference_power=float(ref[lo : hi + 1].sum()),
                    error_power=float(err[lo : hi + 1].sum()),
                    error_share=float(err[lo : hi + 1].sum() / dd) if dd > 0 else None,
                    relative_l2=math.sqrt(float(err[lo : hi + 1].sum()))
                    / math.sqrt(float(ref[lo : hi + 1].sum()))
                    if ref[lo : hi + 1].sum() > 0
                    else None,
                )
                for lo, hi in bands
            ],
        )

    return {
        "each_day": [summarize(r[j], e[j], d[j]) for j in range(shape[0])],
        "all_days": summarize(w @ r, w @ e, w @ d),
    }
