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
from collections.abc import Mapping
from dataclasses import dataclass, replace
from numbers import Integral, Real

import numpy as np

from ._legacy_pressure import pressure_log_from_physical
from .core import HdiffMomentumMode, VerticalScheme
from .legacy_history import (
    LegacyTimeHistory,
    LegacyTwoLevelTime,
    _copy_f64,
    _readonly,
)
from .legacy_time import LegacyVerticalDiffusion, _grid_geometry
from .model import MAX_TRUNCATION, DryLBM

_DAY = 86400
_VERSION = "experimental-dry-tintgr-1"
_AVX2_ANALYSIS_PANELS_TAG = "numerical_path:avx2-fma-analysis-panels-1"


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


def historical_dry_rates(truncation, order, efold_seconds):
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


def historical_dry_gravity_split(sigma, sigma_half, basic_temperature, *, r_gas, cp):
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


def _config(model):
    """Require actual immutable construction readback, not caller guesses."""
    if not isinstance(model, DryLBM):
        raise TypeError("historical dry integration requires an actual DryLBM model")
    cfg = model.get_physical_config()
    if cfg.get("schema_version") != 1 or not isinstance(cfg.get("transient_only"), bool):
        raise ValueError("historical dry integration requires verified construction config v1")
    keys = (
        "radius",
        "omega",
        "gravity",
        "r_gas",
        "cp",
        "p_ref",
        "hdiff_order",
        "hdiff_efold_sec",
        "hdiff_momentum_mode",
        "pi_damping",
        "vertical_scheme",
    )
    if not isinstance(cfg, Mapping) or not all(key in cfg for key in keys):
        raise ValueError("incomplete verified model configuration")
    values = {"schema_version": 1, "transient_only": cfg["transient_only"]}
    for key in keys:
        val = cfg[key]
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, Real) or not math.isfinite(val):
            raise ValueError(f"invalid model configuration value {key}")
        if key in ("hdiff_order", "hdiff_momentum_mode", "vertical_scheme"):
            if not isinstance(val, Integral):
                raise ValueError(f"{key} requires an integer readback")
            values[key] = int(val)
        else:
            values[key] = float(val)
    if any(values[k] <= 0.0 for k in ("radius", "gravity", "r_gas", "cp", "p_ref")):
        raise ValueError("physical configuration must be positive")
    if values["hdiff_order"] < 0:
        raise ValueError(
            f"hdiff_order must be >= 0, got {values['hdiff_order']!r}; "
            "construct DryLBM with a nonnegative integer hdiff_order"
        )
    if values["vertical_scheme"] != VerticalScheme.ARAKAWA_SUAREZ:
        actual_scheme = values["vertical_scheme"]
        try:
            scheme_desc = f"VerticalScheme.{VerticalScheme(actual_scheme).name} ({actual_scheme})"
        except ValueError:
            scheme_desc = repr(actual_scheme)
        raise ValueError(
            f"vertical_scheme must be VerticalScheme.ARAKAWA_SUAREZ, got {scheme_desc}; "
            "construct DryLBM with vertical_scheme=VerticalScheme.ARAKAWA_SUAREZ"
        )
    if values["hdiff_momentum_mode"] != HdiffMomentumMode.HISTORICAL_SHIFTED:
        actual_mode = values["hdiff_momentum_mode"]
        try:
            mode_desc = f"HdiffMomentumMode.{HdiffMomentumMode(actual_mode).name} ({actual_mode})"
        except ValueError:
            mode_desc = repr(actual_mode)
        raise ValueError(
            f"hdiff_momentum_mode must be HdiffMomentumMode.HISTORICAL_SHIFTED "
            f"('historical_shifted'), got {mode_desc}; "
            "construct DryLBM with hdiff_momentum_mode='historical_shifted'"
        )
    if values["pi_damping"] != 0.0:
        raise ValueError(
            f"pi_damping must be 0.0, got {values['pi_damping']!r}; "
            "construct DryLBM with pi_damping=0.0"
        )
    if not getattr(model, "is_quadratic_grid", False):
        nlat = getattr(model, "nlat", None)
        nlon = getattr(model, "nlon", None)
        trunc = getattr(model, "truncation", None)
        raise ValueError(
            f"is_quadratic_grid must be True, got False "
            f"(truncation={trunc!r}, nlat={nlat!r}, nlon={nlon!r}); "
            "construct DryLBM with a quadratic Gaussian grid "
            "(2*nlat >= 3*truncation+1 and nlon >= 3*truncation+1, or omit nlat/nlon)"
        )
    return values


def _revision(model):
    rev = getattr(model, "basic_state_revision", None)
    if isinstance(rev, (bool, np.bool_)) or not isinstance(rev, Integral) or rev < 0:
        raise ValueError("historical dry integration requires model basic-state revision readback")
    return int(rev)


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
        model,
        *,
        delta,
        f_spec,
        historic_ke,
        vor_tau_days=None,
        div_tau_days=None,
        temperature_tau_days=None,
        max_factor_bytes=64 * 1024**2,
    ):
        if not isinstance(historic_ke, bool):
            raise TypeError("historic_ke must be explicitly true or false")
        self._model = model
        self._config = _config(model)
        self._revision = _revision(model)
        if not isinstance(getattr(model, "spectral_truncate", None), bool):
            raise TypeError("model must report effective basic-state projection")
        self._projection = model.spectral_truncate
        self._version = model.version
        self._avx2_analysis_panels = _avx2_analysis_panels_enabled(model)
        # The model's public coordinate arrays are cached Python values.
        # Require an actual native readback at construction and catch later
        # unsupported edits without making ordinary public arrays immutable.
        self._geometry = {
            key: _readonly(_copy_f64(value, key))
            for key, value in model._read_native_geometry().items()
        }
        self._dimensions = (
            model.truncation,
            model.nlev,
            model.nlat,
            model.nlon,
            model.nmodes,
            model.state_size,
        )
        if any(
            not np.array_equal(getattr(model, key), value) for key, value in self._geometry.items()
        ):
            raise ValueError("cached model geometry differs from actual native geometry")
        self._KE = historic_ke
        self._nlev, self._nmodes = model.nlev, model.nmodes
        self._degree = _readonly(_degrees(model.truncation))
        if (
            self._degree.size != self._nmodes
            or model.state_size != (3 * self._nlev + 1) * self._nmodes
        ):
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
        if not np.allclose(H, model.hydro_G, rtol=3e-13, atol=1e-13):
            raise ValueError("historical Arakawa-Suarez H coefficients disagree with actual model")
        if not np.allclose(ds, model.dsigma, rtol=2e-14, atol=0.0):
            raise ValueError("historical thickness disagrees with actual model")
        self._tbar = _readonly(tb.copy())
        expected_W = (H.T * ds[None, :]) / (self._config["r_gas"] * ds[:, None])
        if not np.allclose(expected_W, self._geometry["omega_W"], rtol=3e-13, atol=1e-13):
            raise ValueError(
                "historical Arakawa-Suarez adjoint coefficients disagree with actual model"
            )
        scalar, historic = historical_dry_rates(
            model.truncation,
            self._config["hdiff_order"],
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
            delta=delta,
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
            self._time.delta / 4,
            self._time.delta / 2,
            float(self._time.delta),
        )
        self._diff = tuple(
            LegacyVerticalDiffusion.from_model(
                model,
                delta=stage,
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
        self._fingerprint = digest.hexdigest()
        self._require_fixed()

    @property
    def configuration_sha256(self):
        return self._fingerprint

    @property
    def reference_temperature(self):
        return self._tbar.copy()

    @property
    def packed_forcing(self):
        return self._force.copy()

    @property
    def delta(self):
        return self._time.delta

    def _require_fixed(self):
        if (
            _revision(self._model) != self._revision
            or _config(self._model) != self._config
            or self._model.spectral_truncate is not self._projection
            or self._model.version != self._version
            or _avx2_analysis_panels_enabled(self._model) is not self._avx2_analysis_panels
            or self._dimensions
            != (
                self._model.truncation,
                self._model.nlev,
                self._model.nlat,
                self._model.nlon,
                self._model.nmodes,
                self._model.state_size,
            )
            or any(
                not np.array_equal(getattr(self._model, key), value)
                for key, value in self._geometry.items()
            )
        ):
            raise ValueError(
                "model configuration or basic state changed during historical integration"
            )

    def start(self):
        """Start only the verified zero-perturbation bootstrap."""
        self._require_fixed()
        return self._time.start()

    def advance(self, state):
        self._require_fixed()
        self._time._check_history(state)
        if any(
            a.flags.writeable
            for a in (
                state.current_spec,
                state.previous_spec,
                state.current_pressure_anomaly_pa,
                state.previous_pressure_anomaly_pa,
            )
        ):
            raise ValueError(
                "use only readonly historical states returned by start, advance, or restore"
            )
        K, nm = self._nlev, self._nmodes
        x = state.current_spec.reshape(3 * K + 1, nm)
        if np.any(x[: 2 * K, 0] != 0.0):
            raise ValueError("nonzero global-mean wind coefficients")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            total = _copy_f64(
                self._model.apply_operator(state.current_spec),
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
            next_state = self._time.advance(state, total)
            mixed = self._diff[state.bootstrap_stages].apply(next_state.current_spec)
            if not np.array_equal(mixed[-nm:], next_state.current_spec[-nm:]):
                raise RuntimeError("vertical post-step unexpectedly modified log pressure")
            if np.any(mixed.reshape(x.shape)[: 2 * K, 0] != 0.0):
                raise RuntimeError("historical step created global-mean wind")
            # The prior filter depends only on incoming A/B, and VDIFF
            # changes no log pressure. Applying the split here is exactly
            # equivalent to doing it immediately before synthesis/filtering.
            self._require_fixed()
            return replace(next_state, current_spec=_readonly(mixed))

    def checkpoint(self, state):
        self._require_fixed()
        self._time._check_history(state)
        return LegacyDryCheckpoint(
            self._fingerprint,
            *(
                _readonly(a.copy())
                for a in (
                    state.current_spec,
                    state.previous_spec,
                    state.current_pressure_anomaly_pa,
                    state.previous_pressure_anomaly_pa,
                )
            ),
            state.bootstrap_stages,
            state.nominal_step,
        )

    def restore(self, saved):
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

    def days(self, *, total_days, history=None):
        """Yield complete daily means, retaining full history at each boundary."""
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
        while state.nominal_step < total_days * steps:
            day = state.nominal_step // steps
            count = duration = 0
            xsum = np.zeros(self._time.state_size)
            ps_sum = np.zeros_like(state.current_pressure_anomaly_pa)
            for _ in range(steps):
                sample = self._time.sample_clock(state, total_days=total_days)
                if sample is None or sample.day_index != day:
                    raise RuntimeError("historical sample clock mismatch")
                if sample.weight_seconds:
                    with np.errstate(over="raise", invalid="raise"):
                        xsum += state.current_spec
                        ps_sum += state.current_pressure_anomaly_pa
                    count += 1
                    duration += sample.weight_seconds
                state = self.advance(state)
            x = (xsum / count).reshape(3 * self._nlev + 1, self._nmodes)
            u, v = self._model.vordiv_to_uv(x[: self._nlev], x[self._nlev : 2 * self._nlev])
            T = self._model.spec_to_grid_3d(x[2 * self._nlev : 3 * self._nlev])
            arrays = (
                _readonly(_copy_f64(u, "daily u")),
                _readonly(_copy_f64(v, "daily v")),
                _readonly(_copy_f64(T, "daily T")),
                _readonly(_copy_f64(ps_sum / count, "daily pressure")),
            )
            self._require_fixed()
            yield LegacyDryDay(day, count, duration, day * _DAY + _DAY // 2, *arrays, state)
