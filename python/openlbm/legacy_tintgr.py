"""Experimental composed historical dry time-integration compatibility.

Requires actual native historical shifted momentum normalization and the
resolved fixed dry model configuration. It does not change modern strict
dry defaults or convert historical files. No old-model equivalence is
asserted without independently verified dry historical runs.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike

from ._legacy_diagnostics import _LegacyDryDiagnostics
from ._legacy_pinning import (
    _config as _config,
)
from ._legacy_pinning import (
    _revision as _revision,
)
from ._legacy_pinning import (
    pin_legacy_dry_model,
    require_pinned_model,
    verify_arakawa_suarez_matrices,
)
from ._legacy_pressure import pressure_log_from_physical
from .legacy_history import (
    LegacyTimeHistory,
    LegacyTwoLevelTime,
    _copy_f64,
    _readonly,
)
from .legacy_time import (
    _UNSET,
    LegacyVerticalDiffusion,
    _grid_geometry,
    _resolve_alias,
    _UnsetType,
)
from .model import MAX_TRUNCATION, DryLBM

__all__ = [
    "LegacyDryCheckpoint",
    "LegacyDryDay",
    "LegacyTintgrDry",
    "historical_dry_gravity_split",
    "historical_dry_rates",
]

_DAY = 86400
_VERSION = "experimental-dry-tintgr-1"
_AVX2_ANALYSIS_PANELS_TAG = "numerical_path:avx2-fma-analysis-panels-1"
_AVX2_ANALYSIS_PACKED_TAG = "numerical_path:avx2-fma-analysis-packed-1"


def _avx2_analysis_panels_enabled(model):
    core_lib = getattr(model, "_core", None)
    if core_lib is not None:
        query = getattr(core_lib, "avx2_analysis_panels_enabled", None)
        if callable(query):
            return bool(query())
    lib = getattr(model, "_lib", None)
    if (
        core_lib is not None
        and lib is not None
        and getattr(core_lib, "has_avx2_analysis_panels_enabled", False)
    ):
        return bool(lib.openlbm_avx2_analysis_panels_enabled())
    return False


def _avx2_analysis_packed_enabled(model):
    core_lib = getattr(model, "_core", None)
    if core_lib is not None:
        query = getattr(core_lib, "avx2_analysis_packed_enabled", None)
        if callable(query):
            return bool(query())
    lib = getattr(model, "_lib", None)
    if (
        core_lib is not None
        and lib is not None
        and getattr(core_lib, "has_avx2_analysis_packed_enabled", False)
    ):
        return bool(lib.openlbm_avx2_analysis_packed_enabled())
    return False


def _degrees(truncation):
    return np.asarray(
        [
            n
            for m in range(truncation + 1)
            for n in range(m, truncation + 1)
            for _ in range(1 if m == 0 else 2)
        ],
        dtype=np.int64,
    )


def historical_dry_rates(
    truncation: int,
    order: int,
    efold_seconds: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return scalar and native historical shifted momentum rates in s^-1.

    This independently mirrors the historical normalization, never applies
    an additional correction to native strict dry momentum tendency.
    """
    if isinstance(truncation, (bool, np.bool_)) or not isinstance(truncation, Integral):
        raise ValueError(
            f"truncation must be an integer (not bool), got {truncation!r} "
            f"({type(truncation).__name__}); pass an integer in [1, {MAX_TRUNCATION}]"
        )
    if not 1 <= truncation <= MAX_TRUNCATION:
        raise ValueError(
            f"truncation must be in [1, {MAX_TRUNCATION}], got {truncation!r}; "
            f"pass an integer truncation between 1 and {MAX_TRUNCATION}"
        )
    max_order = (1 << 31) - 1
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, Integral):
        raise ValueError(
            f"order must be an integer (not bool), got {order!r} "
            f"({type(order).__name__}); pass an integer in [0, {max_order}]"
        )
    if not 0 <= order <= max_order:
        raise ValueError(
            f"order must be in [0, {max_order}], got {order!r}; "
            "pass a nonnegative 32-bit integer order"
        )
    if isinstance(efold_seconds, (bool, np.bool_)) or not isinstance(efold_seconds, Real):
        raise ValueError(
            f"efold_seconds must be a finite real number (not bool), got {efold_seconds!r} "
            f"({type(efold_seconds).__name__}); pass a finite real value in seconds"
        )
    # Native configuration uses C int/double. Normalize NumPy scalars before
    # multiplication: int8/int16 arithmetic can otherwise overflow silently.
    truncation, order = int(truncation), int(order)
    try:
        efold_seconds = float(efold_seconds)
    except OverflowError as exc:
        raise ValueError(
            f"efold_seconds must be representable as float64, got {efold_seconds!r}; "
            "pass a finite float64-representable value in seconds"
        ) from exc
    if not math.isfinite(efold_seconds):
        raise ValueError(
            f"efold_seconds must be finite, got {efold_seconds!r}; "
            "pass a finite real value in seconds"
        )
    scalar = np.zeros(truncation + 1)
    historical = np.zeros_like(scalar)
    if order and efold_seconds > 0:
        high = float(truncation * (truncation + 1))
        rate = 1.0 / efold_seconds
        if not math.isfinite(rate):
            raise ValueError("historical horizontal diffusion inverse rate is not finite")
        for degree in range(1, truncation + 1):
            n2 = float(degree * (degree + 1))
            ratio = n2 / high
            power = math.pow(ratio, order)
            scalar[degree] = (
                math.exp(math.log(rate) + order * math.log(ratio))
                if rate > 1.0 and power < np.finfo(np.float64).tiny
                else rate * power
            )
            if degree > 1:
                historical[degree] = scalar[degree] * (1.0 - math.pow(2.0 / n2, order))
    if not all(np.isfinite(a).all() for a in (scalar, historical)):
        raise ValueError("nonfinite historical horizontal diffusion rates")
    return scalar, historical


def _positive_log_ratio(left, right):
    # Well separated arguments use logs to avoid ratio under/overflow;
    # nearby arguments use the actual interval to preserve thin gaps.
    a, b = np.broadcast_arrays(np.asarray(left), np.asarray(right))
    near = np.abs(a - b) <= 0.5 * np.minimum(a, b)
    out = np.log(a) - np.log(b)
    if np.any(near):
        out = np.array(out, copy=True)
        out[near] = np.log1p((a[near] - b[near]) / b[near])
    return out


def historical_dry_gravity_split(
    sigma: ArrayLike,
    sigma_half: ArrayLike,
    basic_temperature: ArrayLike,
    *,
    r_gas: float,
    cp: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exner-coordinate dry H/M/g, layer thickness and seam-mean T profile.

    Compute independently in descending sigma, then restore the requested
    native orientation. Only the thermal reference mean includes the old
    repeated longitude-zero endpoint; no transform/grid is duplicated.
    """
    s, h, descending, _, _ = _grid_geometry(sigma, sigma_half)
    K = s.size
    T = _copy_f64(basic_temperature, "basic_temperature")
    if T.ndim != 3 or T.shape[0] != K or min(T.shape[1:]) < 1 or np.any(T <= 0.0):
        raise ValueError("basic_temperature must be positive (level, lat, lon) kelvin")
    if any(isinstance(c, (bool, np.bool_)) or not isinstance(c, Real) for c in (r_gas, cp)):
        raise ValueError("physical gas and heat capacity constants must be positive and finite")
    try:
        r_gas, cp = float(r_gas), float(cp)
    except OverflowError as exc:
        raise ValueError("physical constants are not representable") from exc
    if any(not math.isfinite(c) or c <= 0.0 for c in (r_gas, cp)):
        raise ValueError("physical gas and heat capacity constants must be positive and finite")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        tb = (T.sum(axis=(1, 2)) + T[:, :, 0].sum(axis=1)) / (T.shape[1] * (T.shape[2] + 1))
        if not descending:
            s, h, tb = s[::-1], h[::-1], tb[::-1]
        ds = h[:-1] - h[1:]
        kappa = r_gas / cp
        # Positive normalized layer Exner intervals. log1p preserves
        # nearby endpoints; top interface has exactly zero Exner power.
        a = np.expm1(kappa * _positive_log_ratio(h[:-1], s))
        b = np.ones(K)
        b[:-1] = -np.expm1(kappa * _positive_log_ratio(h[1:-1], s[:-1]))
        face = np.empty(K)
        face[0] = tb[0]
        for j in range(1, K):
            if j == K - 1:
                face[j] = 0.5 * (tb[j - 1] + tb[j])
            else:
                wa = a[j] / -np.expm1(kappa * _positive_log_ratio(s[j], s[j - 1]))
                wb = b[j - 1] / np.expm1(kappa * _positive_log_ratio(s[j - 1], s[j]))
                face[j] = wa * tb[j] + wb * tb[j - 1]
        i = np.arange(K)
        above = i[None, :] >= i[:, None]
        strictly_above = i[None, :] > i[:, None]
        Q = np.diag((face - tb) / ds)
        if K > 1:
            Q += np.diag((tb[:-1] - face[1:]) / ds[:-1], 1)
        flux = (h[:-1, None] - above) * ds[None, :]
        adiabatic = -(tb * a / ds)[:, None] * above * ds[None, :]
        adiabatic -= (tb * b / ds)[:, None] * strictly_above * ds[None, :]
        M = Q @ flux - adiabatic
        H = cp * ((i[None, :] <= i[:, None]) * a[None, :] + (i[None, :] < i[:, None]) * b[None, :])
        g = cp * ((h[:-1] * a + h[1:] * b) / ds) * tb
    if not descending:
        H, M, g, ds, tb = H[::-1, ::-1], M[::-1, ::-1], g[::-1], ds[::-1], tb[::-1]
    if not all(np.isfinite(x).all() for x in (H, M, g, ds, tb)):
        raise ValueError("nonfinite dry gravity split")
    return H, M, g, ds, tb


def _hash_array(digest, label, array):
    a = np.ascontiguousarray(array, dtype="<f8")
    digest.update(json.dumps([label, a.shape], separators=(",", ":")).encode())
    digest.update(memoryview(a).cast("B"))


@dataclass(frozen=True, slots=True)
class LegacyDryDay:
    """Actual historical left-endpoint daily averages, in model grid order."""

    day_index: int
    sample_count: int
    duration_seconds: int
    nominal_midpoint_seconds: int
    u: np.ndarray
    v: np.ndarray
    T: np.ndarray
    ps_Pa: np.ndarray
    terminal_history: LegacyTimeHistory
    psi: np.ndarray | None = None
    chi: np.ndarray | None = None
    W: np.ndarray | None = None
    Z: np.ndarray | None = None

    @property
    def ps(self) -> np.ndarray:
        """Canonical alias for :attr:`ps_Pa` (surface pressure anomaly in Pa)."""
        return self.ps_Pa

    @property
    def psi_chi_sample_count(self) -> int | None:
        """Number of field contributions (both GA and GB) for the old potentials."""
        return 2 * self.sample_count if self.psi is not None else None

    @property
    def psi_chi_duration_seconds(self) -> int | None:
        """Effective normalization weight for potentials, not elapsed model time."""
        return 2 * self.duration_seconds if self.psi is not None else None

    def to_grid_dict(self) -> dict[str, np.ndarray]:
        """Return canonical grid fields and opt-in dry diagnostics for OpenLBM I/O."""
        result = {"u": self.u, "v": self.v, "T": self.T, "ps": self.ps_Pa}
        for key in ("psi", "chi", "W", "Z"):
            value = getattr(self, key)
            if value is not None:
                result[key] = value
        return result


@dataclass(frozen=True, slots=True)
class LegacyDryCheckpoint:
    """Both time levels, pressure history and exact experiment fingerprint."""

    configuration_sha256: str
    current_spec: np.ndarray
    previous_spec: np.ndarray
    current_pressure_anomaly_pa: np.ndarray
    previous_pressure_anomaly_pa: np.ndarray
    bootstrap_stages: int
    nominal_step: int


class LegacyTintgrDry:
    """Explicit historical DRY trajectory primitive for a fixed AS model.

    Constant packed dry forcing, zero initial perturbation, historic clock,
    optional historical dry quadratic KE (explicit ablation flag), prior
    physical pressure filter, and optional staged vertical diffusion. Input
    spectra use the model's real packing; no steady solver is involved.
    This early reference-style prototype is not a default or performance
    promise. Model config/readback is required; native state must not be
    changed concurrently or outside the standard model API.
    """

    def __init__(
        self,
        model: DryLBM,
        *,
        dt: int | _UnsetType = _UNSET,
        delta: int | _UnsetType = _UNSET,
        f_spec: ArrayLike,
        historic_ke: bool,
        vor_tau_days: float | ArrayLike | None = None,
        div_tau_days: float | ArrayLike | None = None,
        temperature_tau_days: float | ArrayLike | None = None,
        max_factor_bytes: int = 64 * 1024**2,
    ) -> None:
        dt_val = _resolve_alias(dt, delta, canonical_name="dt", alias_name="delta")
        if not isinstance(historic_ke, bool):
            raise TypeError("historic_ke must be explicitly true or false")
        pinned = pin_legacy_dry_model(
            model,
            projection_error=TypeError,
            layout_error_message="unexpected dry packed state layout",
        )
        self._pinned = pinned
        self._model = pinned.model
        self._config = pinned.config
        self._revision = pinned.revision
        self._projection = pinned.projection
        self._version = pinned.version
        self._avx2_analysis_panels = _avx2_analysis_panels_enabled(model)
        self._avx2_analysis_packed = _avx2_analysis_packed_enabled(model)
        self._geometry = pinned.geometry
        self._dimensions = pinned.dimensions
        self._KE = historic_ke
        self._nlev, self._nmodes = model.nlev, model.nmodes
        self._degree = _readonly(_degrees(model.truncation))
        if self._degree.size != self._nmodes:
            raise ValueError("unexpected dry packed state layout")
        self._force = _readonly(_copy_f64(f_spec, "f_spec", (model.state_size,)))
        f = self._force.reshape(3 * self._nlev + 1, self._nmodes)
        if np.any(f[: 2 * self._nlev, 0] != 0.0):
            raise ValueError("invalid global-mean wind forcing")
        if np.any(f[-1] != 0.0):
            raise ValueError("explicit historical pressure forcing not yet verified; require zero")
        basic = model.get_basic_state()
        H, M, g, ds, tb = historical_dry_gravity_split(
            model.sigma,
            model.sigma_half,
            basic["T"],
            r_gas=self._config["r_gas"],
            cp=self._config["cp"],
        )
        verify_arakawa_suarez_matrices(
            H,
            ds,
            self._geometry,
            r_gas=self._config["r_gas"],
            hydro_message="historical Arakawa-Suarez H coefficients disagree with actual model",
            thickness_message="historical thickness disagrees with actual model",
            adjoint_message=(
                "historical Arakawa-Suarez adjoint coefficients disagree with actual model"
            ),
        )
        self._tbar = _readonly(tb.copy())
        scalar, historic = historical_dry_rates(
            model.truncation,
            int(self._config["hdiff_order"]),
            self._config["hdiff_efold_sec"],
        )
        self._lap = _readonly(
            -(self._degree * (self._degree + 1.0) / self._config["radius"]) / self._config["radius"]
        )
        drag = model.get_damping_profiles()
        rv, rd, rt = (
            _copy_f64(drag[key], key, (self._nlev,))
            for key in ("rayleigh_vor", "rayleigh_div", "newtonian_T")
        )
        self._time = LegacyTwoLevelTime.from_model(
            model,
            dt=dt_val,
            radius=self._config["radius"],
            hydro=H,
            temperature_divergence=M,
            pressure_geopotential=g,
            sigma_thickness=ds,
            rayleigh_vor=rv[:, None] + historic,
            rayleigh_div=rd[:, None] + historic,
            newtonian_T=rt[:, None] + scalar,
            max_factor_bytes=max_factor_bytes,
        )
        self._stages = (
            self._time.dt / 4,
            self._time.dt / 2,
            float(self._time.dt),
        )
        self._diff = tuple(
            LegacyVerticalDiffusion.from_model(
                model,
                dt=stage,
                vor_tau_days=vor_tau_days,
                div_tau_days=div_tau_days,
                temperature_tau_days=temperature_tau_days,
            )
            for stage in self._stages
        )
        digest = hashlib.sha256()
        digest.update(
            json.dumps(
                [
                    _VERSION,
                    self._config,
                    self._time.delta,
                    historic_ke,
                    model.truncation,
                    self._projection,
                    self._version,
                ],
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        )
        for key in ("sigma", "sigma_half", "lat", "lon", "gauss_weights"):
            _hash_array(digest, key, getattr(model, key))
        for key in ("u", "v", "T", "ps"):
            _hash_array(digest, key, basic[key])
        for key, array in zip(("rv", "rd", "rt"), (rv, rd, rt), strict=True):
            _hash_array(digest, key, array)
        _hash_array(digest, "force", self._force)
        for key, val in zip(
            ("vor_tau", "div_tau", "T_tau"),
            (
                vor_tau_days,
                div_tau_days,
                temperature_tau_days,
            ),
            strict=True,
        ):
            if val is None:
                digest.update(f"{key}:disabled".encode())
            else:
                _hash_array(digest, key, np.broadcast_to(val, (self._nlev,)))
        if self._avx2_analysis_panels:
            digest.update(_AVX2_ANALYSIS_PANELS_TAG.encode())
        if self._avx2_analysis_packed:
            digest.update(_AVX2_ANALYSIS_PACKED_TAG.encode())
        self._fingerprint = digest.hexdigest()
        self._require_fixed()

    @property
    def configuration_sha256(self) -> str:
        return self._fingerprint

    @property
    def reference_temperature(self) -> np.ndarray:
        return self._tbar.copy()

    @property
    def packed_forcing(self) -> np.ndarray:
        return self._force.copy()

    @property
    def dt(self) -> int:
        return self._time.dt

    @property
    def delta(self) -> int:
        return self._time.delta

    def _require_fixed(self):
        require_pinned_model(
            self._pinned,
            message="model configuration or basic state changed during historical integration",
            extra_checks=(
                lambda model: _avx2_analysis_panels_enabled(model) is self._avx2_analysis_panels,
                lambda model: _avx2_analysis_packed_enabled(model) is self._avx2_analysis_packed,
            ),
        )

    def start(self) -> LegacyTimeHistory:
        """Start only the verified zero-perturbation bootstrap."""
        self._require_fixed()
        return self._time.start()

    def advance(
        self,
        history: LegacyTimeHistory | _UnsetType = _UNSET,
        *,
        state: LegacyTimeHistory | _UnsetType = _UNSET,
    ) -> LegacyTimeHistory:
        hist = _resolve_alias(history, state, canonical_name="history", alias_name="state")
        self._require_fixed()
        self._time._check_history(hist)
        if any(
            a.flags.writeable
            for a in (
                hist.current_spec,
                hist.previous_spec,
                hist.current_pressure_anomaly_pa,
                hist.previous_pressure_anomaly_pa,
            )
        ):
            raise ValueError(
                "use only readonly historical states returned by start, advance, or restore"
            )
        K, nm = self._nlev, self._nmodes
        x = hist.current_spec.reshape(3 * K + 1, nm)
        if np.any(x[: 2 * K, 0] != 0.0):
            raise ValueError("nonzero global-mean wind coefficients")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            total = _copy_f64(
                self._model.apply_operator(hist.current_spec),
                "dry native tendency",
                (x.size,),
            )
            total += self._force
            tendency = total.reshape(x.shape)
            if self._KE:
                u, v = self._model.vordiv_to_uv(x[:K], x[K : 2 * K])
                # Rebind, never mutate, wind diagnostics: providers may return
                # read-only or overlapping views. Drop the work grids before
                # allocating the historical midpoint workspace.
                u = u * u
                v = v * v
                speed_squared = u + v
                del u, v
                tendency[K : 2 * K] -= self._lap * self._model.grid_to_spec_3d(0.5 * speed_squared)
                del speed_squared
            if not np.isfinite(total).all() or np.any(tendency[: 2 * K, 0] != 0.0):
                raise ValueError("invalid dry historical tendency")
            next_state = self._time.advance(hist, total)
            mixed = self._diff[hist.bootstrap_stages].apply(next_state.current_spec)
            if not np.array_equal(mixed[-nm:], next_state.current_spec[-nm:]):
                raise RuntimeError("vertical post-step unexpectedly modified log pressure")
            if np.any(mixed.reshape(x.shape)[: 2 * K, 0] != 0.0):
                raise RuntimeError("historical step created global-mean wind")
            # The prior filter depends only on incoming A/B, and VDIFF
            # changes no log pressure. Applying the split here is exactly
            # equivalent to doing it immediately before synthesis/filtering.
            self._require_fixed()
            return replace(next_state, current_spec=_readonly(mixed))

    def checkpoint(
        self,
        history: LegacyTimeHistory | _UnsetType = _UNSET,
        *,
        state: LegacyTimeHistory | _UnsetType = _UNSET,
    ) -> LegacyDryCheckpoint:
        hist = _resolve_alias(history, state, canonical_name="history", alias_name="state")
        self._require_fixed()
        self._time._check_history(hist)
        return LegacyDryCheckpoint(
            self._fingerprint,
            _readonly(hist.current_spec.copy()),
            _readonly(hist.previous_spec.copy()),
            _readonly(hist.current_pressure_anomaly_pa.copy()),
            _readonly(hist.previous_pressure_anomaly_pa.copy()),
            hist.bootstrap_stages,
            hist.nominal_step,
        )

    def restore(self, saved: LegacyDryCheckpoint) -> LegacyTimeHistory:
        """Validate and clone both levels for continuation on identical input."""
        self._require_fixed()
        if (
            not isinstance(saved, LegacyDryCheckpoint)
            or saved.configuration_sha256 != self._fingerprint
        ):
            raise ValueError("checkpoint belongs to a different dry experiment")
        raw = self._time.start()
        result = replace(
            raw,
            **{
                key: _readonly(_copy_f64(getattr(saved, key), key, getattr(raw, key).shape))
                for key in (
                    "current_spec",
                    "previous_spec",
                    "current_pressure_anomaly_pa",
                    "previous_pressure_anomaly_pa",
                )
            },
            bootstrap_stages=saved.bootstrap_stages,
            nominal_step=saved.nominal_step,
        )
        self._time._check_history(result)
        K, nm = self._nlev, self._nmodes
        for x in (result.current_spec, result.previous_spec):
            if np.any(x.reshape(3 * K + 1, nm)[: 2 * K, 0] != 0.0):
                raise ValueError("checkpoint contains nonzero global-mean wind")
        if not np.array_equal(
            self._time._pressure(result.current_spec),
            result.current_pressure_anomaly_pa,
        ):
            raise ValueError("checkpoint current pressure inconsistent with current spectrum")
        prior = self._model.grid_to_spec_2d(
            pressure_log_from_physical(self._time._base, result.previous_pressure_anomaly_pa)
        )
        if not np.array_equal(prior, result.previous_spec[-nm:]):
            raise ValueError(
                "checkpoint previous log spectrum inconsistent with stored physical pressure"
            )
        if result.bootstrap_stages < 2 and (
            np.any(result.previous_spec != 0.0)
            or np.any(result.previous_pressure_anomaly_pa != 0.0)
        ):
            raise ValueError("checkpoint changed the zero bootstrap previous level")
        if result.bootstrap_stages == 0 and (
            np.any(result.current_spec != 0.0) or np.any(result.current_pressure_anomaly_pa != 0.0)
        ):
            raise ValueError("checkpoint changed the initial zero state")
        return result

    def days(
        self,
        *,
        total_days: int,
        history: LegacyTimeHistory | None = None,
        diagnostics: bool = False,
    ) -> Iterator[LegacyDryDay]:
        """Yield daily means. Opt in to the four historical dry diagnostics.

        W is full-level pressure velocity in Pa/s, Z is geopotential height
        perturbation in m, and psi/chi are the old paired-slot potentials in
        m²/s. These are not prognostic fields or the modern omega/p operator.
        """
        if not isinstance(diagnostics, bool):
            raise TypeError("diagnostics must be a bool")
        self._require_fixed()
        state = self.start() if history is None else history
        self._time._check_history(state)
        steps = _DAY // self.delta
        if (
            isinstance(total_days, (bool, np.bool_))
            or not isinstance(total_days, Integral)
            or total_days < 1
            or state.nominal_step % steps
        ):
            raise ValueError(
                "daily accumulation must start at a day boundary and end on a positive day"
            )
        while state.bootstrap_stages < 2:
            state = self.advance(state)
        if state.nominal_step > total_days * steps:
            raise ValueError("history is past requested last day")
        diag = (
            _LegacyDryDiagnostics(self._model, self._geometry, self._lap, self._config["gravity"])
            if diagnostics and state.nominal_step < total_days * steps
            else None
        )
        while state.nominal_step < total_days * steps:
            day = state.nominal_step // steps
            count = duration = 0
            xsum = np.zeros(self._time.state_size)
            ps_sum = np.zeros_like(state.current_pressure_anomaly_pa)
            wind_size = 2 * self._nlev * self._nmodes
            if diag is not None:
                gb_sum = np.zeros(wind_size)
                log_sum = np.zeros_like(ps_sum)
            for _ in range(steps):
                sample = self._time.sample_clock(state, total_days=total_days)
                if sample is None or sample.day_index != day:
                    raise RuntimeError("historical sample clock mismatch")
                if sample.weight_seconds:
                    with np.errstate(over="raise", invalid="raise"):
                        xsum += state.current_spec
                        ps_sum += state.current_pressure_anomaly_pa
                        if diag is not None:
                            gb_sum += state.previous_spec[:wind_size]
                            # The old diagnostic uses log of physical total
                            # pressure at each accepted sample. Average its
                            # log separately, never take log of the mean Ps.
                            log_sum += pressure_log_from_physical(
                                diag.base_pressure, state.current_pressure_anomaly_pa
                            )
                    count += 1
                    duration += sample.weight_seconds
                state = self.advance(state)
            x = (xsum / count).reshape(3 * self._nlev + 1, self._nmodes)
            u, v = self._model.vordiv_to_uv(x[: self._nlev], x[self._nlev : 2 * self._nlev])
            # The temperature diagnostic may reuse writable storage behind the wind views.
            u = _readonly(_copy_f64(u, "daily u"))
            v = _readonly(_copy_f64(v, "daily v"))
            T = self._model.spec_to_grid_3d(x[2 * self._nlev : 3 * self._nlev])
            arrays = (
                u,
                v,
                _readonly(_copy_f64(T, "daily T")),
                _readonly(_copy_f64(ps_sum / count, "daily pressure")),
            )
            extras = (
                diag.daily(
                    x,
                    (gb_sum / count).reshape(2 * self._nlev, self._nmodes),
                    log_sum / count,
                    arrays[3],
                    *arrays[:3],
                )
                if diag is not None
                else ()
            )
            self._require_fixed()
            yield LegacyDryDay(
                day, count, duration, day * _DAY + _DAY // 2, *arrays, state, *extras
            )
            # Opt-in diagnostics may be large; do not retain the previously
            # yielded output grids through a following integration day.
            if diag is not None:
                del extras, gb_sum, log_sum, arrays, x, xsum, ps_sum, u, v, T
