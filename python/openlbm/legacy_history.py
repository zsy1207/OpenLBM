"""Experimental, explicit historical two-level time-mechanism study.

Callers provide the fast gravity split and damping in their chosen vertical
order and the continuous tendency of the chosen model. The explicit part is
the difference between that tendency and the fast split at the current
state. The discrete time recurrence, not the continuous dry equations, is
changed. This is neither a full historical LBM nor a modern integrator
default. No native solver or ABI is changed.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import TYPE_CHECKING, Literal

import numpy as np

from ._legacy_pressure import pressure_log_from_physical, pressure_physical_from_log
from .model import MAX_NLEV, MAX_TRUNCATION

try:
    from scipy.linalg.lapack import dgetrs as _scipy_dgetrs
except ImportError:
    _scipy_dgetrs = None

if TYPE_CHECKING:
    from .model import DryLBM

_DAY = 86400
_BETA = 0.05 / (1.0 - 0.05)
_MAX_INVERSE_COND = 1e3
_MAX_INVERSE_RESIDUAL = 1e-12

_InversePlan = tuple[Literal["inv"], np.ndarray]
_LUPlan = tuple[Literal["lu"], np.ndarray, np.ndarray]
_StagePlan = _InversePlan | _LUPlan


def _copy_f64(value, name, shape=None):
    a = np.asarray(value)
    if (
        (np.ma.isMaskedArray(value) and np.ma.getmaskarray(value).any())
        or not np.isrealobj(a)
        or not np.issubdtype(a.dtype, np.number)
        or not np.isfinite(a).all()
        or (shape is not None and a.shape != shape)
    ):
        raise ValueError(f"{name} must be a finite real unmasked array of the expected shape")
    if (
        a.dtype.kind == "f"
        and a.dtype.itemsize > 8
        and np.any(np.abs(a) > np.finfo(np.float64).max)
    ):
        raise ValueError(f"{name} exceeds float64 range")
    return np.array(a, dtype=np.float64, copy=True, order="C")


def _readonly(a):
    a.setflags(write=False)
    return a


def _factorize_lu(a):
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not np.isfinite(a).all():
        raise ValueError("historical midpoint matrix must be finite and square")
    lu = a.copy(order="C")
    p = np.arange(len(lu), dtype=np.int64)
    piv = np.empty(len(lu), dtype=np.int32)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for col in range(len(lu)):
            row = col + int(np.argmax(np.abs(lu[col:, col])))
            if lu[row, col] == 0.0:
                raise ValueError("historical midpoint block is singular")
            piv[col] = row
            if row != col:
                lu[[col, row]] = lu[[row, col]]
                p[[col, row]] = p[[row, col]]
            if col + 1 < len(lu):
                lu[col + 1 :, col] /= lu[col, col]
                lu[col + 1 :, col + 1 :] -= np.outer(lu[col + 1 :, col], lu[col, col + 1 :])
    if not np.isfinite(lu).all():
        raise ValueError("historical midpoint factor is not finite")
    return lu, p, piv


def _triangular_solve_inplace(lu, x):
    n = len(x)
    for row in range(1, n):
        x[row] -= lu[row, :row] @ x[:row]
    x[n - 1] /= lu[n - 1, n - 1]
    for row in range(n - 2, -1, -1):
        x[row] = (x[row] - lu[row, row + 1 :] @ x[row + 1 :]) / lu[row, row]


class _ModeLU:
    """Reusable small dense partial-pivoting factor, not an inverse."""

    @staticmethod
    def estimated_bytes(k: int) -> int:
        """Retained factor and pivot/permutation bytes for the active backend."""
        index_itemsize = 4 if _scipy_dgetrs is not None else 8
        return k * k * 8 + k * index_itemsize

    def __init__(self, a):
        lu, p, piv = _factorize_lu(a)
        if _scipy_dgetrs is not None:
            # Fortran order avoids per-call transposition copies in LAPACK dgetrs.
            self._lu = _readonly(np.asfortranarray(lu))
            self._piv: np.ndarray | None = _readonly(piv)
            self._permutation: np.ndarray | None = None
        else:
            self._lu = _readonly(lu)
            self._piv = None
            self._permutation = _readonly(p)

    @property
    def nbytes(self) -> int:
        index_bytes = (
            self._piv.nbytes
            if self._piv is not None
            else (self._permutation.nbytes if self._permutation is not None else 0)
        )
        return int(self._lu.nbytes + index_bytes)

    def solve(self, rhs, *, check_finite: bool = True):
        if _scipy_dgetrs is not None and self._piv is not None:
            x, info = _scipy_dgetrs(self._lu, self._piv, rhs, overwrite_b=0)
            if info != 0:
                raise FloatingPointError(f"historical midpoint solve failed (info={info})")
        else:
            perm = self._permutation
            if perm is None:
                if self._piv is None:
                    raise RuntimeError("missing pivot indices")
                perm = np.arange(len(self._lu), dtype=np.int64)
                for col, row in enumerate(self._piv):
                    if row != col:
                        perm[col], perm[row] = perm[row], perm[col]
            x = np.array(rhs[perm], dtype=np.float64, order="C", copy=True)
            if check_finite:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    _triangular_solve_inplace(self._lu, x)
            else:
                _triangular_solve_inplace(self._lu, x)
        if check_finite and not np.isfinite(x).all():
            raise FloatingPointError("nonfinite historical midpoint solution")
        return x


@dataclass(frozen=True, slots=True)
class LegacyTimeHistory:
    """Two distinct levels and the previous physical surface-pressure anomaly.

    Create histories via LegacyTwoLevelTime.start/advance. Array values are
    readonly. During the two bootstrap stages nominal_step remains zero.
    The previous pressure anomaly in Pa is retained on the Gaussian grid;
    previous_spec's log-pressure coefficients are its analysed projection,
    not the physical pressure used for filtering.
    """

    current_spec: np.ndarray
    previous_spec: np.ndarray
    current_pressure_anomaly_pa: np.ndarray
    previous_pressure_anomaly_pa: np.ndarray
    bootstrap_stages: int
    nominal_step: int
    _owner: object = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class LegacyDailySample:
    """One left-endpoint history sample before a regular model advance."""

    day_index: int  # zero-based
    nominal_time_seconds: int
    weight_seconds: int


class LegacyTwoLevelTime:
    """Explicit, experimental historical row-weighted two-level time control.

    H maps a temperature coefficient vector to geopotential (m²/s²);
    M maps a divergence coefficient vector to minus temperature tendency;
    g maps log surface pressure to the pressure geopotential contribution.
    Layer thicknesses s are positive and sum to one, in the same
    vertical order as H, M, g and the packed state. The three damping
    arrays are explicit (K,T+1), indexed by spherical degree, in s⁻¹.
    Both orientations are allowed; the caller supplies coefficients in the
    chosen orientation. No AS/SB or default damping is inferred.

    The fast part has
        zeta_t = -r_v zeta
        D_t = -lap*(H T + g pi) - r_d D
        T_t = -M D - r_t T
        pi_t = -s D.
    The continuous tendency passed on every advance is L(current)+forcing;
    this method subtracts its fast part to get the explicit RHS. Thus it can
    isolate the historical *time mechanism* on the same continuous model.
    The historical row-weighted midpoint is deliberate; with nonuniform
    thermal damping it is not the ordinary coupled physical midpoint solve.

    The supplied synthesis/analysis callbacks transform one scalar
    log-pressure field. Their input/output axes must exactly match the
    provided basic-state pressure grid. They must implement a fixed grid
    throughout a trajectory. The previous surface-pressure perturbation
    is filtered in Pa before analysis, and neither projected pressure nor
    a simple average of log-pressure coefficients substitutes for it.

    The clock supports integral-second steps dividing one day, including the
    two initial stage sizes delta/4 and delta/2 with no nominal time advance.
    Each later step advances the clock by delta; pre-step samples exclude
    t=0 and the terminal sample. The caller retains states and supplies the
    continuous tendency at each current state. No configured native basic
    state or model default is modified; native scalar transforms may reuse
    their own scratch. Three small degree-batched midpoint plans (precomputed
    inverses for well-conditioned stages, falling back to partial-pivoting LU
    otherwise) are cached with an explicit retained-factor byte gate.
    This Python reference-style implementation is not a claim of an optimized
    native historical integrator.
    """

    def __init__(
        self,
        *,
        truncation: int,
        delta: int,
        radius: float,
        hydro,
        temperature_divergence,
        pressure_geopotential,
        sigma_thickness,
        rayleigh_vor,
        rayleigh_div,
        newtonian_T,
        basic_pressure_pa,
        synthesize_log_pressure: Callable[[np.ndarray], np.ndarray],
        analyze_log_pressure: Callable[[np.ndarray], np.ndarray],
        max_factor_bytes: int = 64 * 1024**2,
    ) -> None:
        if (
            isinstance(truncation, (bool, np.bool_))
            or not isinstance(truncation, Integral)
            or not 1 <= truncation <= MAX_TRUNCATION
        ):
            raise ValueError("truncation is outside the public model's valid bounds")
        if (
            isinstance(delta, (bool, np.bool_))
            or not isinstance(delta, Integral)
            or not 0 < delta < _DAY
            or _DAY % delta
        ):
            raise ValueError("delta must be a positive integer number of seconds dividing a day")
        if isinstance(radius, (bool, np.bool_)) or not isinstance(radius, Real):
            raise ValueError("radius must be positive and finite")
        try:
            r = float(radius)
        except OverflowError as err:
            raise ValueError("radius must be representable") from err
        if not math.isfinite(r) or r <= 0.0:
            raise ValueError("radius must be positive and finite")
        self._truncation: int = int(truncation)
        self._delta: int = int(delta)
        self._steps_per_day: int = _DAY // self.delta
        self._h: np.ndarray = _readonly(_copy_f64(hydro, "hydro"))
        if (
            self._h.ndim != 2
            or self._h.shape[0] != self._h.shape[1]
            or not 1 <= self._h.shape[0] <= MAX_NLEV
        ):
            raise ValueError("hydro must be a square K-by-K matrix in valid model bounds")
        k = int(self._h.shape[0])
        self._nlev: int = k
        self._nmodes: int = (self.truncation + 1) ** 2
        self._state_size: int = (3 * k + 1) * self.nmodes
        self._m: np.ndarray = _readonly(
            _copy_f64(temperature_divergence, "temperature_divergence", (k, k))
        )
        self._g: np.ndarray = _readonly(
            _copy_f64(pressure_geopotential, "pressure_geopotential", (k,))
        )
        self._s: np.ndarray = _readonly(_copy_f64(sigma_thickness, "sigma_thickness", (k,)))
        if np.any(self._s <= 0.0) or not np.isclose(self._s.sum(), 1.0, atol=1e-12, rtol=0.0):
            raise ValueError("sigma_thickness must be positive and sum to one")
        shape = (k, self.truncation + 1)
        self._rv: np.ndarray = _readonly(_copy_f64(rayleigh_vor, "rayleigh_vor", shape))
        self._rd: np.ndarray = _readonly(_copy_f64(rayleigh_div, "rayleigh_div", shape))
        self._rt: np.ndarray = _readonly(_copy_f64(newtonian_T, "newtonian_T", shape))
        if any(np.any(a < 0.0) for a in (self._rv, self._rd, self._rt)):
            raise ValueError("damping rates must be nonnegative")
        self._base: np.ndarray = _readonly(_copy_f64(basic_pressure_pa, "basic_pressure_pa"))
        if self._base.ndim != 2 or self._base.size == 0 or np.any(self._base < 1.0):
            raise ValueError("basic_pressure_pa must be a nonempty 2D pressure grid >= 1 Pa")
        if not callable(synthesize_log_pressure) or not callable(analyze_log_pressure):
            raise ValueError("explicit scalar pressure transforms are required")
        self._synthesize: Callable[[np.ndarray], np.ndarray] = synthesize_log_pressure
        self._analyze: Callable[[np.ndarray], np.ndarray] = analyze_log_pressure
        self._owner: object = object()

        degrees = np.concatenate(
            [np.arange(self.truncation + 1)]
            + [
                np.repeat(np.arange(m, self.truncation + 1), 2)
                for m in range(1, self.truncation + 1)
            ]
        )
        self._degree = _readonly(degrees)
        n = np.arange(self.truncation + 1, dtype=np.float64)
        # Two divisions avoid unnecessary radius-squared overflow.
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            self._lap = _readonly(-(n * (n + 1.0) / r) / r)
        if not np.isfinite(self._lap).all() or not np.all(self._lap[1:] < 0.0):
            raise ValueError("Laplacian eigenvalues must be representable")
        self._stages: tuple[float, float, float] = (
            self.delta / 4.0,
            self.delta / 2.0,
            float(self.delta),
        )
        # Count actual retained bytes across the three stage plans:
        # (T + 1) * K * K * 8 for an inverse stage, or (T + 1) * (K * K + K) * 8
        # when a stage falls back to partial-pivoting LU + permutations.
        if (
            isinstance(max_factor_bytes, (bool, np.bool_))
            or not isinstance(max_factor_bytes, Integral)
            or max_factor_bytes < 0
        ):
            raise ValueError("max_factor_bytes must be a nonnegative integer")
        inv_stage_bytes = (self.truncation + 1) * k * k * 8
        min_bytes = len(self._stages) * inv_stage_bytes
        if min_bytes > max_factor_bytes:
            raise ValueError(
                f"historical midpoint factors require {min_bytes} bytes; cap is {max_factor_bytes}"
            )
        hm = self._h @ self._m
        eye = np.eye(k, dtype=np.float64)
        self._plans: dict[float, _StagePlan] = {}
        retained_bytes = 0
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for stage_idx, dt in enumerate(self._stages):
                # Factorize each degree block via partial-pivoting LU during
                # setup. Retain a contiguous inverse array only when every
                # degree in the stage is well-conditioned and accurately
                # inverted; otherwise retain the LU factors and permutations.
                factors = np.empty((self.truncation + 1, k, k), dtype=np.float64)
                permutations = np.empty((self.truncation + 1, k), dtype=np.int64)
                inverses = np.empty((self.truncation + 1, k, k), dtype=np.float64)
                use_inverse = True
                for j in range(self.truncation + 1):
                    b = 1 + 2 * dt * self._rd[:, j]
                    c = 1 + 2 * dt * self._rt[:, j]
                    a = np.diag(b * c) - (dt * self._lap[j]) * dt * (
                        hm + np.outer(c * self._g, self._s)
                    )
                    lu, perm, piv = _factorize_lu(a)
                    factors[j] = lu
                    permutations[j] = perm
                    if use_inverse:
                        try:
                            if _scipy_dgetrs is not None:
                                inv_j, info = _scipy_dgetrs(
                                    np.asfortranarray(lu), piv, eye, overwrite_b=0
                                )
                                if info != 0:
                                    raise FloatingPointError(
                                        f"historical midpoint solve failed (info={info})"
                                    )
                            else:
                                inv_j = np.array(eye[perm], dtype=np.float64, order="C", copy=True)
                                _triangular_solve_inplace(lu, inv_j)
                            if not np.isfinite(inv_j).all():
                                raise FloatingPointError("nonfinite historical midpoint solution")
                            cond_inf = float(np.linalg.norm(a, np.inf)) * float(
                                np.linalg.norm(inv_j, np.inf)
                            )
                            if (
                                not math.isfinite(cond_inf)
                                or cond_inf > _MAX_INVERSE_COND
                                or float(np.linalg.norm(a @ inv_j - eye, np.inf))
                                > _MAX_INVERSE_RESIDUAL
                                or float(np.linalg.norm(inv_j @ a - eye, np.inf))
                                > _MAX_INVERSE_RESIDUAL
                            ):
                                use_inverse = False
                            else:
                                inverses[j] = inv_j
                        except FloatingPointError:
                            use_inverse = False
                plan: _StagePlan
                if use_inverse:
                    plan = ("inv", _readonly(inverses))
                    stage_bytes = inverses.nbytes
                else:
                    plan = ("lu", _readonly(factors), _readonly(permutations))
                    stage_bytes = factors.nbytes + permutations.nbytes
                remaining_min = (len(self._stages) - 1 - stage_idx) * inv_stage_bytes
                needed = retained_bytes + stage_bytes + remaining_min
                if needed > max_factor_bytes:
                    raise ValueError(
                        f"historical midpoint factors require {needed} bytes; "
                        f"cap is {max_factor_bytes}"
                    )
                self._plans[dt] = plan
                retained_bytes += stage_bytes
        self._factor_bytes: int = retained_bytes

    @property
    def truncation(self) -> int:
        return self._truncation

    @property
    def delta(self) -> int:
        return self._delta

    @property
    def nlev(self) -> int:
        return self._nlev

    @property
    def nmodes(self) -> int:
        return self._nmodes

    @property
    def state_size(self) -> int:
        return self._state_size

    @property
    def factor_bytes(self) -> int:
        """Bytes in the retained dense per-degree midpoint plans."""
        return self._factor_bytes

    @classmethod
    def from_model(cls, model: DryLBM, *, delta: int, **split):
        """Bind to a fixed model's public scalar transforms and basic pressure.

        The caller supplies the split coefficients explicitly in the
        model's level order, and must not change the model's basic state or
        grid during a trajectory. The model's operator, physics and
        forcing are not modified or inferred.
        """
        basic = model.get_basic_state()
        result = cls(
            truncation=model.truncation,
            delta=delta,
            basic_pressure_pa=basic["ps"],
            synthesize_log_pressure=model.spec_to_grid_2d,
            analyze_log_pressure=model.grid_to_spec_2d,
            **split,
        )
        if (
            result.nlev != model.nlev
            or result.state_size != model.state_size
            or not np.allclose(result._s, np.abs(np.diff(model.sigma_half)), rtol=1e-13, atol=0.0)
            or result._base.shape != (model.nlat, model.nlon)
        ):
            raise ValueError("explicit historical split does not match the model grid")
        return result

    def _vector(self, x, name):
        return _copy_f64(x, name, (self.state_size,))

    def _pressure(self, x):
        coeff = x[-self.nmodes :].view()
        coeff.setflags(write=False)
        pi = _copy_f64(self._synthesize(coeff), "synthesized log pressure", self._base.shape)
        return pressure_physical_from_log(self._base, pi)

    def start(self, initial_spec=None):
        """Make independent previous/current states at nominal time zero."""
        if initial_spec is None:
            x = np.zeros(self.state_size)
        else:
            x = self._vector(initial_spec, "initial_spec")
        p = self._pressure(x)
        return LegacyTimeHistory(
            _readonly(x), _readonly(x.copy()), _readonly(p), _readonly(p.copy()), 0, 0, self._owner
        )

    def _check_history(self, state):
        if not isinstance(state, LegacyTimeHistory) or state._owner is not self._owner:
            raise ValueError("history must originate from this independent stepper")
        if (
            isinstance(state.bootstrap_stages, (bool, np.bool_))
            or not isinstance(state.bootstrap_stages, Integral)
            or state.bootstrap_stages not in (0, 1, 2)
            or isinstance(state.nominal_step, (bool, np.bool_))
            or not isinstance(state.nominal_step, Integral)
            or state.nominal_step < 0
            or (state.bootstrap_stages < 2 and state.nominal_step != 0)
        ):
            raise ValueError("invalid historical clock state")
        if (
            state.current_spec.shape != (self.state_size,)
            or state.previous_spec.shape != (self.state_size,)
            or state.current_pressure_anomaly_pa.shape != self._base.shape
            or state.previous_pressure_anomaly_pa.shape != self._base.shape
            or not all(
                np.isfinite(a).all()
                for a in (
                    state.current_spec,
                    state.previous_spec,
                    state.current_pressure_anomaly_pa,
                    state.previous_pressure_anomaly_pa,
                )
            )
        ):
            raise ValueError("history contains invalid fields")
        with np.errstate(over="ignore", invalid="ignore"):
            current_total = self._base + state.current_pressure_anomaly_pa
            previous_total = self._base + state.previous_pressure_anomaly_pa
        if any(
            not np.isfinite(a).all() or np.any(a <= 0.0) for a in (current_total, previous_total)
        ):
            raise ValueError("history contains invalid absolute pressure")

    def _advance_mode_groups(self, previous, current, tendency, dt):
        k = self.nlev
        old = previous.reshape(3 * k + 1, self.nmodes)
        now = current.reshape(old.shape)
        physical = tendency.reshape(old.shape)
        out = np.empty_like(old)
        plan = self._plans[dt]
        # Bound temporary chunk scratch to ~2 MiB. Gathering K x K degree
        # inverse blocks scales as width * K^2 (for K > 1), whereas scalar K=1
        # and LU row solves scale as width * K.
        if plan[0] == "inv" and k > 1:
            width = min(
                self.nmodes,
                max(1, min(512, 2 * 1024 * 1024 // (8 * (k * k + 24 * k)))),
            )
        else:
            width = min(
                self.nmodes,
                max(2 * self.truncation + 1, min(512, 2 * 1024 * 1024 // (8 * k * 24))),
            )
        for first in range(0, self.nmodes, width):
            m = slice(first, min(first + width, self.nmodes))
            degree = self._degree[m]
            z, D, T, pi = old[:k, m], old[k : 2 * k, m], old[2 * k : 3 * k, m], old[-1, m]
            az, ad, at, ap = now[:k, m], now[k : 2 * k, m], now[2 * k : 3 * k, m], now[-1, m]
            rv, rd, rt = self._rv[:, degree], self._rd[:, degree], self._rt[:, degree]
            lap = self._lap[degree]
            fz = physical[:k, m] + rv * az
            fd = physical[k : 2 * k, m] + rd * ad + lap * (self._h @ at + self._g[:, None] * ap)
            ft = physical[2 * k : 3 * k, m] + rt * at + self._m @ ad
            fp = physical[-1, m] + self._s @ ad
            c = 1.0 + 2 * dt * rt
            rhs = c * ((1 + dt * rd) * D + dt * fd) - dt * lap * (
                self._h @ ((1 + dt * rt) * T + dt * ft) + c * self._g[:, None] * (pi + dt * fp)
            )
            if plan[0] == "inv":
                invs = plan[1]
                # Each real packed mode uses the precomputed inverse for its
                # degree. Keep optimize=False (NumPy default) so small K x K
                # batches stay in NumPy's single-threaded C loop.
                if k == 1:
                    center = (invs[degree, 0, 0] * rhs[0])[None, :]
                else:
                    center = np.einsum("mij,jm->im", invs[degree], rhs)
            else:
                factors, permutations = plan[1], plan[2]
                # Stable partial-pivoting triangular solve fallback for
                # ill-conditioned stages; gathers one row per chunk at a time.
                center = rhs[permutations[degree].T, np.arange(degree.size)]
                for row in range(1, k):
                    center[row] -= np.einsum("mr,rm->m", factors[degree, row, :row], center[:row])
                center[k - 1] /= factors[degree, k - 1, k - 1]
                for row in range(k - 2, -1, -1):
                    center[row] = (
                        center[row]
                        - np.einsum("mr,rm->m", factors[degree, row, row + 1 :], center[row + 1 :])
                    ) / factors[degree, row, row]
            out[:k, m] = (z + 2 * dt * fz) / (1 + 2 * dt * rv)
            out[k : 2 * k, m] = 2 * center - D
            out[2 * k : 3 * k, m] = (T + 2 * dt * (ft - self._m @ center)) / c
            out[-1, m] = pi + 2 * dt * (fp - self._s @ center)
        if not np.isfinite(out).all():
            raise FloatingPointError("historical midpoint produced a nonfinite state")
        return out.ravel()

    def advance(self, state: LegacyTimeHistory, continuous_tendency: np.ndarray):
        """Advance one historical stage; leave every input history untouched.

        During bootstrap previous stays unchanged and nominal_step stays zero.
        During regular stages retain a separately filtered previous level.
        Filtering in Pa occurs before the next log-pressure analysis. All
        work is transactional: a failed step produces no replacement state.
        """
        self._check_history(state)
        total = self._vector(continuous_tendency, "continuous_tendency")
        dt = self._stages[state.bootstrap_stages]
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            current = self._advance_mode_groups(state.previous_spec, state.current_spec, total, dt)
            p_next = _readonly(self._pressure(current))
            if state.bootstrap_stages < 2:
                return LegacyTimeHistory(
                    _readonly(current),
                    state.previous_spec,
                    p_next,
                    state.previous_pressure_anomaly_pa,
                    state.bootstrap_stages + 1,
                    0,
                    self._owner,
                )
            prior = _BETA * state.previous_spec + (1 - _BETA) * state.current_spec
            p_prior = (
                _BETA * state.previous_pressure_anomaly_pa
                + (1 - _BETA) * state.current_pressure_anomaly_pa
            )
            log = pressure_log_from_physical(self._base, p_prior)
            prior[-self.nmodes :] = _copy_f64(
                self._analyze(log), "analyzed log pressure", (self.nmodes,)
            )
            if not np.isfinite(prior).all():
                raise FloatingPointError("historical filter produced a nonfinite retained state")
        return LegacyTimeHistory(
            _readonly(current),
            _readonly(prior),
            p_next,
            _readonly(p_prior),
            2,
            state.nominal_step + 1,
            self._owner,
        )

    def sample_clock(self, state: LegacyTimeHistory, *, total_days: int):
        """Describe the old daily pre-step sample, or None at the terminal time.

        Sampling is only defined once the two startup stages are complete.
        Nominal zero has zero weight; all later left endpoints before the
        terminal clock have one delta of weight. This produces one fewer
        sample on day zero than later full days. The caller must not sample
        the same state twice. No samples are accumulated by this method.
        """
        self._check_history(state)
        if state.bootstrap_stages != 2:
            raise ValueError("daily samples require completed initialization")
        if (
            isinstance(total_days, (bool, np.bool_))
            or not isinstance(total_days, Integral)
            or total_days < 1
        ):
            raise ValueError("total_days must be a positive integer")
        end = total_days * self._steps_per_day
        if state.nominal_step > end:
            raise ValueError("history is beyond the requested daily window")
        if state.nominal_step == end:
            return None
        return LegacyDailySample(
            state.nominal_step // self._steps_per_day,
            state.nominal_step * self.delta,
            self.delta if state.nominal_step > 0 else 0,
        )
