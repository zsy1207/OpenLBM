"""Experimental opt-in approximations to historical LBM time controls.

This vertical post-step is separate from the modern dry operator. It does
not reproduce the historical coupled equations, leapfrog, startup or time
filtering. It changes no DryLBM default, steady solver or native ABI.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import TYPE_CHECKING

import numpy as np

from .model import MAX_NLEV, MAX_TRUNCATION

if TYPE_CHECKING:
    from .model import DryLBM, SolveInfo

_SECONDS_PER_DAY = 86400.0


def _finite_real_array(value, label):
    a = np.asarray(value)
    if (
        not np.isrealobj(a)
        or (np.ma.isMaskedArray(value) and np.ma.getmaskarray(value).any())
        or not np.issubdtype(a.dtype, np.number)
        or not np.isfinite(a).all()
    ):
        raise ValueError(f"{label} must be real, finite and unmasked")
    if (
        a.dtype.kind == "f"
        and a.dtype.itemsize > 8
        and np.any(np.abs(a) > np.finfo(np.float64).max)
    ):
        raise ValueError(f"{label} is outside the finite float64 range")
    return a


def _grid_geometry(sigma, sigma_half):
    s = np.array(_finite_real_array(sigma, "sigma"), dtype=np.float64, copy=True)
    h = np.array(_finite_real_array(sigma_half, "sigma_half"), dtype=np.float64, copy=True)
    if s.ndim != 1 or not 1 <= s.size <= MAX_NLEV or h.shape != (s.size + 1,):
        raise ValueError("vertical diffusion requires K full levels and K+1 interfaces")
    descending = bool(h[0] > h[-1])
    full, half = (s, h) if descending else (s[::-1], h[::-1])
    if (
        half[0] != 1.0
        or half[-1] != 0.0
        or np.any(np.diff(half) >= 0.0)
        or np.any(full >= half[:-1])
        or np.any(full <= half[1:])
    ):
        raise ValueError("sigma full levels must be strictly bracketed by interfaces spanning 0..1")
    thickness = half[:-1] - half[1:]
    spacing = np.concatenate(([half[0] - full[0]], full[:-1] - full[1:], [full[-1] - half[-1]]))
    return s, h, descending, thickness, spacing


def _timescale(value, levels: int, field: str):
    if value is None:
        return None
    a = _finite_real_array(value, f"{field} timescale")
    if a.ndim != 0 and a.shape != (levels,):
        raise ValueError(f"{field} timescale must be positive scalar or one value per level")
    tau = np.broadcast_to(np.asarray(a, dtype=np.float64), (levels,)).copy()
    if not np.isfinite(tau).all() or np.any(tau <= 0.0):
        raise ValueError(f"{field} timescale must be positive and finite; use None to disable")
    return tau


class _VerticalFactor:
    """Cached tridiagonal factor in the model's storage order."""

    def __init__(self, thickness, spacing, tau, delta, descending):
        tau_surface_first = tau if descending else tau[::-1]
        # In a sigma stencil nominal inverse days must be divided by both
        # center distance and layer thickness. At endpoints both inverse
        # distances multiply the difference to the one available neighbor.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
            rate_dt = (delta / _SECONDS_PER_DAY) / tau_surface_first
            left = (rate_dt / thickness) / spacing[:-1]
            right = (rate_dt / thickness) / spacing[1:]
            lower = np.concatenate(([0.0], left[1:]))
            upper = np.concatenate((right[:-1], [0.0]))
            upper[0] = left[0] + right[0]
            lower[-1] = left[-1] + right[-1]
        if (
            not all(np.isfinite(a).all() for a in (lower, upper))
            or np.any(left <= 0.0)
            or np.any(right <= 0.0)
        ):
            raise ValueError("historical vertical diffusion coefficients are not representable")
        # Reverse both matrix axes for a top-to-surface model.
        if not descending:
            lower, upper = upper[::-1].copy(), lower[::-1].copy()
        # Express the positive Thomas pivot as gap + upper. Maintaining
        # gap separately avoids subtracting two large nearly equal factors
        # when diffusion is stiff on thin layers. Normalize the RHS update
        # once so the repeated solve is only rowwise multiply/add.
        self._rhs_scale = np.empty_like(lower)
        self._from_previous = np.empty_like(lower)
        self._from_next = np.empty_like(lower)
        gap, pivot = 1.0, 1.0
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            for row in range(lower.size):
                gap = 1.0 + lower[row] * (gap / pivot)
                pivot = gap + upper[row]
                if not math.isfinite(pivot) or pivot <= 0.0:
                    raise ValueError(
                        "historical vertical diffusion factor is singular or nonfinite"
                    )
                self._rhs_scale[row] = 1.0 / pivot
                self._from_previous[row] = lower[row] / pivot
                self._from_next[row] = upper[row] / pivot
        if not (np.isfinite(self._from_previous).all() and np.all(self._rhs_scale > 0.0)):
            raise ValueError("historical vertical diffusion factor is not representable")

    def solve_inplace(self, x):
        """One independent tridiagonal solve for each RHS column."""
        x[0] *= self._rhs_scale[0]
        for row in range(1, x.shape[0]):
            x[row] *= self._rhs_scale[row]
            x[row] += self._from_previous[row] * x[row - 1]
        for row in range(x.shape[0] - 2, -1, -1):
            x[row] += self._from_next[row] * x[row + 1]


@dataclass(frozen=True, slots=True)
class LegacyVerticalDiffusionStep:
    """Post-split state and explicitly pre-split native modern diagnostics.

    modern_step_info is for the state immediately after the modern
    semi-implicit stage, before this extra diffusion. Its residual is not
    the residual of the returned split state or a historical steady residual.
    """

    state_spec: np.ndarray
    modern_step_info: SolveInfo


class LegacyVerticalDiffusion:
    """Experimental backward-Euler sigma mixing after a modern time step.

    The historical stencil is intentionally not a standard conservative
    finite-volume boundary closure. It preserves constants but does not
    promise layer-mass conservation. The implicit matrix is I - delta*V
    using the stage clock interval delta in seconds, not twice that interval.

    Timestep and per-field nominal e-folding days are explicit. None
    disables a variable. To reproduce a historical namelist with any
    nonpositive timescale (which disabled that entire variable), pass
    None for that variable. Positive values may be scalar or arrays in
    the supplied model's level order. A one-level grid is identity because
    it has no interior mixing neighbor. This dry approximation mixes
    vorticity, divergence and temperature only. Momentum degrees n=0 and
    n=1 are excluded, temperature includes n=0, and log-pressure is unchanged.

    The constructor caches only small tridiagonal factors. apply allocates
    one independent output state and solves in place on contiguous mode
    groups, without mutating the caller's input.
    """

    def __init__(
        self,
        *,
        truncation: int,
        sigma,
        sigma_half,
        delta: float,
        vor_tau_days=None,
        div_tau_days=None,
        temperature_tau_days=None,
    ) -> None:
        if (
            isinstance(truncation, (bool, np.bool_))
            or not isinstance(truncation, Integral)
            or not 1 <= truncation <= MAX_TRUNCATION
        ):
            raise ValueError(f"truncation must be an integer in [1, {MAX_TRUNCATION}]")
        if isinstance(delta, (bool, np.bool_)) or not isinstance(delta, Real):
            raise ValueError("delta must be a positive finite number of seconds")
        try:
            stage_delta = float(delta)
        except (OverflowError, ValueError) as exc:
            raise ValueError("delta must be representable in float64 seconds") from exc
        if not math.isfinite(stage_delta) or stage_delta <= 0.0:
            raise ValueError("delta must be a positive finite number of seconds")
        s, h, descending, thickness, spacing = _grid_geometry(sigma, sigma_half)
        self._truncation: int = int(truncation)
        self._delta: float = stage_delta
        self._sigma: np.ndarray = s
        self._sigma_half: np.ndarray = h
        s.setflags(write=False)
        h.setflags(write=False)
        self._nlev: int = int(s.size)
        self._nmodes: int = (self._truncation + 1) ** 2
        self._state_size: int = (3 * self._nlev + 1) * self._nmodes
        taus = [
            _timescale(a, s.size, field)
            for a, field in zip(
                (vor_tau_days, div_tau_days, temperature_tau_days),
                ("vorticity", "divergence", "temperature"),
                strict=True,
            )
        ]
        # Reuse a factor when two explicitly configured profiles coincide.
        self._factors: list[_VerticalFactor | None] = []
        for i, tau in enumerate(taus):
            if tau is None or s.size == 1:
                self._factors.append(None)
            else:
                identical = next(
                    (j for j, previous in enumerate(taus[:i]) if np.array_equal(previous, tau)),
                    None,
                )
                factor = (
                    self._factors[identical]
                    if identical is not None
                    else _VerticalFactor(thickness, spacing, tau, self._delta, descending)
                )
                self._factors.append(factor)

    @classmethod
    def from_model(cls, model: DryLBM, *, delta: float, **timescales) -> LegacyVerticalDiffusion:
        """Create factors for the actual model grid and declared real packing."""
        result = cls(
            truncation=model.truncation,
            sigma=model.sigma,
            sigma_half=model.sigma_half,
            delta=delta,
            **timescales,
        )
        result._require_model_grid(model)
        return result

    @property
    def delta(self) -> float:
        """The single stage clock interval, in seconds."""
        return self._delta

    def _require_model_grid(self, model):
        if (
            model.truncation != self._truncation
            or model.nlev != self._nlev
            or model.nmodes != self._nmodes
            or model.state_size != self._state_size
            or not np.array_equal(model.sigma, self._sigma)
            or not np.array_equal(model.sigma_half, self._sigma_half)
        ):
            raise ValueError("legacy diffusion factor does not match the model's actual grid")

    def _check_state(self, state, label):
        raw = _finite_real_array(state, label)
        if raw.shape != (self._state_size,):
            raise ValueError(f"{label} must be a packed vector of shape ({self._state_size},)")
        return raw

    def apply(self, state_spec: np.ndarray) -> np.ndarray:
        """Return a new packed state after one experimental vertical post-step.

        The input is not changed. Pressure and velocity n<=1 remain exactly
        unchanged for float64 input, including both real components of m=1.
        """
        raw = self._check_state(state_spec, "state_spec")
        got = np.array(raw, dtype=np.float64, copy=True, order="C")
        fields = got.reshape(3 * self._nlev + 1, self._nmodes)
        # Real triangular storage: m=0 degrees 0..T, then m=1 degrees
        # 1..T in real/imag pairs. Four wind DOFs are excluded:
        # 0, 1, T+1 and T+2. The rest are two contiguous column groups.
        wind_groups = (slice(2, self._truncation + 1), slice(self._truncation + 3, None))
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for index, factor in enumerate(self._factors):
                if factor is None:
                    continue
                field = fields[index * self._nlev : (index + 1) * self._nlev]
                if index < 2:
                    for modes in wind_groups:
                        if field[:, modes].size:
                            factor.solve_inplace(field[:, modes])
                else:
                    factor.solve_inplace(field)
        if not np.isfinite(got).all():
            raise FloatingPointError("legacy vertical post-step produced a nonfinite state")
        return got

    def step(
        self,
        model: DryLBM,
        *,
        x0_spec: np.ndarray | None = None,
        f_spec: np.ndarray | None = None,
    ) -> LegacyVerticalDiffusionStep:
        """Execute one modern semi-implicit step then the opt-in mix.

        This does not claim historical leapfrog, startup or time-filter
        equivalence. The modern diagnostics precede the mix. No default
        solver or model state is changed.
        """
        self._require_model_grid(model)
        if x0_spec is not None:
            self._check_state(x0_spec, "x0_spec")
        if f_spec is not None:
            self._check_state(f_spec, "f_spec")
        state, info = model.integrate_spec(
            x0_spec=x0_spec, f_spec=f_spec, dt=self._delta, nsteps=1, scheme="semi_implicit"
        )
        if not info.converged:
            raise RuntimeError("modern semi-implicit stage did not complete successfully")
        return LegacyVerticalDiffusionStep(self.apply(state), info)
