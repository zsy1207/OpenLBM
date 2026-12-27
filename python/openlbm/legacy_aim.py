"""Explicit experimental dry CLASSIC AIM discrete diagnostic.

This action is a historical finite-step compatibility hypothesis. It is not
the continuous DryLBM operator, the TINTGR recurrence or a steady solver.
Only dry projected states are accepted; no native ABI/default is changed.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Mapping
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from ._legacy_pinning import (
    pin_legacy_dry_model,
    require_pinned_model,
    verify_arakawa_suarez_matrices,
)
from ._legacy_pressure import pressure_physical_from_log
from .legacy_history import _copy_f64, _readonly
from .legacy_time import _UNSET, LegacyVerticalDiffusion, _resolve_alias, _UnsetType
from .legacy_tintgr import (
    _degrees,
    historical_dry_gravity_split,
    historical_dry_rates,
)
from .model import DryLBM

if TYPE_CHECKING:
    from typing_extensions import Self

__all__ = [
    "LegacyAIMDry",
]


class _LegacyGridResponse(dict[str, np.ndarray]):
    """Canonical ``{'u', 'v', 'T', 'ps'}`` dict with deprecated ``'ps_Pa'`` alias."""

    @staticmethod
    def _warn_ps_pa(stacklevel: int = 3) -> None:
        warnings.warn(
            "'ps_Pa' is deprecated; use canonical key 'ps' instead.",
            DeprecationWarning,
            stacklevel=stacklevel,
        )

    def _alias_active(self, key: object) -> bool:
        return key == "ps_Pa" and not super().__contains__("ps_Pa") and super().__contains__("ps")

    def __getitem__(self, key: str) -> np.ndarray:
        if self._alias_active(key):
            self._warn_ps_pa()
            return super().__getitem__("ps")
        return super().__getitem__(key)

    def __contains__(self, key: object) -> bool:
        if self._alias_active(key):
            self._warn_ps_pa()
            return True
        return super().__contains__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if self._alias_active(key):
            self._warn_ps_pa()
            return super().__getitem__("ps")
        return super().get(key, default)

    def __setitem__(self, key: str, value: np.ndarray) -> None:
        if key == "ps_Pa" and not super().__contains__("ps_Pa"):
            self._warn_ps_pa()
            super().__setitem__("ps", value)
            return
        super().__setitem__(key, value)

    def __delitem__(self, key: str) -> None:
        if self._alias_active(key):
            self._warn_ps_pa()
            super().__delitem__("ps")
            return
        super().__delitem__(key)

    def pop(self, key: str, *args: Any) -> Any:
        if self._alias_active(key):
            self._warn_ps_pa()
            return super().pop("ps", *args)
        return super().pop(key, *args)

    def setdefault(self, key: str, default: Any = None) -> Any:
        if key == "ps_Pa" and not super().__contains__("ps_Pa"):
            self._warn_ps_pa()
            return super().setdefault("ps", default)
        return super().setdefault(key, default)

    def _update_from(self, other: Any, *, stacklevel: int) -> None:
        items: Iterable[tuple[Any, Any]]
        if isinstance(other, Mapping):
            items = other.items()
        elif hasattr(other, "keys"):
            items = ((k, other[k]) for k in other.keys())
        else:
            items = other
        for k, v in items:
            if k == "ps_Pa" and not super().__contains__("ps_Pa"):
                self._warn_ps_pa(stacklevel=stacklevel)
                super().__setitem__("ps", v)
            else:
                super().__setitem__(k, v)

    def update(self, other: Any = (), /, **kwargs: Any) -> None:
        self._update_from(other, stacklevel=4)
        for k, v in kwargs.items():
            if k == "ps_Pa" and not super().__contains__("ps_Pa"):
                self._warn_ps_pa()
                super().__setitem__("ps", v)
            else:
                super().__setitem__(k, v)

    def __or__(self, other: Any, /) -> Any:
        if not isinstance(other, dict):
            return NotImplemented
        merged = self.copy()
        merged._update_from(other, stacklevel=4)
        return merged

    def __ror__(self, other: Any, /) -> Any:
        if not isinstance(other, dict):
            return NotImplemented
        merged = _LegacyGridResponse()
        merged._update_from(other, stacklevel=4)
        merged._update_from(self, stacklevel=4)
        return merged

    def __ior__(self, other: Any, /) -> Self:  # type: ignore[override]
        self._update_from(other, stacklevel=4)
        return self

    def copy(self) -> _LegacyGridResponse:
        return _LegacyGridResponse(super().copy())


try:
    from scipy.linalg.lapack import dgetrs as _scipy_dgetrs
except ImportError:
    _scipy_dgetrs = None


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


class _AIMModeLU:
    """Reusable AIM-specific small dense partial-pivoting factor."""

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


class LegacyAIMDry:
    """Pinned dry discrete action for a single AS model, including MODFRC.

    The two boolean switches name source-derived CLASSIC assumptions, not
    changes to modern physics. The projected state removes the global
    coefficient from *every* row. Pressure source is an experimental
    mathematical option until the actual legacy forcing reader is checked.
    No old-model numerical parity or convergence is claimed.
    """

    def __init__(
        self,
        model: DryLBM,
        *,
        dt: float | _UnsetType = _UNSET,
        delta: float | _UnsetType = _UNSET,
        classic_omit_cross_ke: bool,
        subtract_arithmetic_temperature_mean: bool,
        fast_reference_temperature: ArrayLike | None = None,
        vor_tau_days: float | ArrayLike | None = None,
        div_tau_days: float | ArrayLike | None = None,
        temperature_tau_days: float | ArrayLike | None = None,
        experimental_pressure_forcing: bool = False,
        max_factor_bytes: int = 64 * 1024**2,
    ) -> None:
        dt_val = _resolve_alias(dt, delta, canonical_name="dt", alias_name="delta")
        if isinstance(dt_val, (bool, np.bool_)) or not isinstance(dt_val, Real):
            raise ValueError("dt (delta) must be a finite positive stage interval [s]")
        try:
            stage_dt = float(dt_val)
        except OverflowError as exc:
            raise ValueError("dt (delta) must be representable") from exc
        if not math.isfinite(stage_dt) or stage_dt <= 0.0:
            raise ValueError("dt (delta) must be a finite positive stage interval [s]")
        for value in (
            classic_omit_cross_ke,
            subtract_arithmetic_temperature_mean,
            experimental_pressure_forcing,
        ):
            if not isinstance(value, bool):
                raise TypeError("historical choices must be explicit booleans")
        if (
            not isinstance(max_factor_bytes, Integral)
            or isinstance(max_factor_bytes, (bool, np.bool_))
            or max_factor_bytes < 0
        ):
            raise ValueError("max_factor_bytes must be a nonnegative integer")
        pinned = pin_legacy_dry_model(
            model,
            projection_error=ValueError,
            layout_error_message="unexpected dry state layout",
        )
        self._pinned = pinned
        self._model: DryLBM = pinned.model
        self._cfg: dict[str, Any] = pinned.config
        self._revision: int = pinned.revision
        self._version: str = pinned.version
        self._projection: bool = pinned.projection
        self._geometry: dict[str, np.ndarray] = pinned.geometry
        self._dims: tuple[int, int, int, int, int, int] = pinned.dimensions
        self._K: int = model.nlev
        self._nm: int = model.nmodes
        self._shape: tuple[int, int] = (3 * self._K + 1, self._nm)
        self._delta: float = stage_dt
        self._omit_ke: bool = classic_omit_cross_ke
        self._subtract_mean: bool = subtract_arithmetic_temperature_mean
        self._allow_pressure_forcing: bool = experimental_pressure_forcing
        self._degree: np.ndarray = _readonly(_degrees(model.truncation))
        self._groups: tuple[np.ndarray, ...] = tuple(
            np.flatnonzero(self._degree == n) for n in range(model.truncation + 1)
        )
        self._order = _readonly(
            np.concatenate(
                [np.full(model.truncation + 1, 0, dtype=np.int64)]
                + [
                    np.full(2 * (model.truncation - m + 1), m, dtype=np.int64)
                    for m in range(1, model.truncation + 1)
                ]
            )
        )
        if self._degree.size != self._nm or self._degree[0] != 0:
            raise ValueError("unknown dry spectral mode packing")
        basic = model.get_basic_state()
        temperature = _copy_f64(basic["T"], "basic temperature", (self._K, model.nlat, model.nlon))
        if np.any(temperature <= 0.0):
            raise ValueError("historical AIM requires positive basic temperature [K]")
        self._ps: np.ndarray = _readonly(_copy_f64(basic["ps"], "basic pressure"))
        if np.any(self._ps < 1.0):
            raise ValueError("historical AIM requires basic pressure >= 1 Pa")
        self._u = _readonly(_copy_f64(basic["u"], "basic u"))
        self._v = _readonly(_copy_f64(basic["v"], "basic v"))
        self._zonal: bool = all(
            np.array_equal(v, np.broadcast_to(v[..., :1], v.shape)) for v in basic.values()
        )
        # A historical full/zonal pair may share an original full-grid
        # seam-mean reference, rather than each model recomputing its own.
        # This changes only the explicit/implicit decomposition, not the
        # model's physical basic state.
        reference_field = temperature
        supplied_profile = None
        if fast_reference_temperature is not None:
            supplied_profile = _copy_f64(
                fast_reference_temperature, "fast_reference_temperature", (self._K,)
            )
            if np.any(supplied_profile <= 0.0):
                raise ValueError("fast_reference_temperature must be positive kelvin")
            reference_field = supplied_profile[:, None, None]
        H, M, g, ds, tb = historical_dry_gravity_split(
            model.sigma,
            model.sigma_half,
            reference_field,
            r_gas=self._cfg["r_gas"],
            cp=self._cfg["cp"],
        )
        if supplied_profile is not None and not np.array_equal(tb, supplied_profile):
            raise ValueError("explicit fast reference temperature did not round-trip exactly")
        self._reference_temperature: np.ndarray = _readonly(tb.copy())
        verify_arakawa_suarez_matrices(
            H,
            ds,
            self._geometry,
            r_gas=self._cfg["r_gas"],
            hydro_message="historical hydrostatic and actual native matrices disagree",
            thickness_message="historical and native layer thickness disagree",
            adjoint_message="historical and native AS adjoint coefficients disagree",
        )
        self._H: np.ndarray = _readonly(H)
        self._M: np.ndarray = _readonly(M)
        self._g: np.ndarray = _readonly(g)
        self._s: np.ndarray = _readonly(ds)
        surface = int(np.argmax(model.sigma))
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            self._pressure_r: np.ndarray = _readonly(g / tb)
            self._alpha_surface: np.ndarray = _readonly(
                self._cfg["r_gas"] * temperature[surface] / self._ps
            )
        if (
            not np.isfinite(self._pressure_r).all()
            or not np.isfinite(self._alpha_surface).all()
            or np.any(self._pressure_r <= 0.0)
            or np.any(self._alpha_surface <= 0.0)
        ):
            raise ValueError("invalid historical pressure coefficients")
        scalar, wind = historical_dry_rates(
            model.truncation, self._cfg["hdiff_order"], self._cfg["hdiff_efold_sec"]
        )
        drag = model.get_damping_profiles()
        rv, rd, rt = (
            _copy_f64(drag[name], name, (self._K,))
            for name in ("rayleigh_vor", "rayleigh_div", "newtonian_T")
        )
        self._rv: np.ndarray = _readonly(rv[:, None] + wind)
        self._rd: np.ndarray = _readonly(rd[:, None] + wind)
        self._rt: np.ndarray = _readonly(rt[:, None] + scalar)
        self._rv_spec: np.ndarray = _readonly(self._rv[:, self._degree])
        self._rd_spec: np.ndarray = _readonly(self._rd[:, self._degree])
        self._rt_spec: np.ndarray = _readonly(self._rt[:, self._degree])
        n = np.arange(model.truncation + 1, dtype=np.float64)
        radius = self._cfg["radius"]
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            self._lap: np.ndarray = _readonly(-(n * (n + 1) / radius) / radius)
            self._spectral_lap: np.ndarray = _readonly(self._lap[self._degree])
            self._lap_logps: np.ndarray = _readonly(
                self._spectral_lap * model.grid_to_spec_2d(np.log(self._ps))
            )
        if not np.all(self._lap[1:] < 0.0) or not np.isfinite(self._lap).all():
            raise ValueError("invalid spherical Laplacian")
        self._m0_mean_weights: np.ndarray | None
        if self._subtract_mean:
            m0 = self._dims[0] + 1
            denom = float(model.nlat * (model.nlon + 1))
            weights = np.empty(m0, dtype=np.float64)
            basis = np.zeros(self._nm, dtype=np.float64)
            for idx in range(m0):
                basis[idx] = 1.0
                grid = model.spec_to_grid_2d(basis)
                weights[idx] = (grid.sum() + grid[:, 0].sum()) / denom
                basis[idx] = 0.0
            if not np.isfinite(weights).all():
                raise ValueError("invalid m=0 arithmetic mean weights")
            self._m0_mean_weights = _readonly(weights)
        else:
            self._m0_mean_weights = None
        self._factor_bytes: int = len(self._groups) * _AIMModeLU.estimated_bytes(self._K)
        if self._factor_bytes > max_factor_bytes:
            raise ValueError("historical AIM factors exceed requested memory budget")
        HM = H @ M
        factors = []
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            for j, lap in enumerate(self._lap):
                B = 1 + 2 * self._delta * self._rd[:, j]
                C = 1 + 2 * self._delta * self._rt[:, j]
                Q = np.diag(B * C) - self._delta**2 * lap * (HM + np.outer(C * g, ds))
                factors.append(_AIMModeLU(Q))
        self._factors: tuple[_AIMModeLU, ...] = tuple(factors)
        self._diffusion = LegacyVerticalDiffusion.from_model(
            model,
            dt=self._delta,
            vor_tau_days=vor_tau_days,
            div_tau_days=div_tau_days,
            temperature_tau_days=temperature_tau_days,
        )
        self._require_fixed()

    @property
    def factor_bytes(self) -> int:
        """Bytes of retained degree-specific dense LU factors and permutations."""
        return self._factor_bytes

    @property
    def dt(self) -> float:
        return self._delta

    @property
    def delta(self) -> float:
        return self._delta

    @property
    def reference_temperature(self) -> np.ndarray:
        """Detached actual temperature profile used for the fast split."""
        self._require_fixed()
        return self._reference_temperature.copy()

    def shares_fast_split(self, other: LegacyAIMDry) -> bool:
        """Check exact degree/stage coefficients and geometry for an AIM pair.

        This does not certify old zonal basic-state mapping, matching
        rotation, or matching optional vertical diffusion.
        """
        if not isinstance(other, LegacyAIMDry):
            raise TypeError("require a LegacyAIMDry diagnostic")
        self._require_fixed()
        other._require_fixed()
        return (
            self.delta == other.delta
            and self._dims == other._dims
            and all(
                np.array_equal(self._geometry[key], other._geometry[key]) for key in self._geometry
            )
            and all(
                np.array_equal(getattr(self, key), getattr(other, key))
                for key in (
                    "_reference_temperature",
                    "_H",
                    "_M",
                    "_g",
                    "_s",
                    "_rv",
                    "_rd",
                    "_rt",
                    "_lap",
                )
            )
        )

    def _require_fixed(self):
        require_pinned_model(
            self._pinned,
            message="historical AIM model configuration or basic state changed",
        )

    def _vector(self, value, name, *, require_projected=True):
        x = _copy_f64(value, name, (self._dims[-1],)).reshape(self._shape)
        if require_projected and np.any(x[:, 0] != 0.0):
            raise ValueError("historical AIM excludes every degree-zero coefficient")
        return x

    def project(self, value: ArrayLike) -> np.ndarray:
        """Explicit P on full real dry packing; returns a detached vector.

        A nonzero retained coefficient must remain nonzero when converted to
        float64; projection explicitly discards only degree-zero coefficients.
        """
        self._require_fixed()
        raw = np.asarray(value)
        # A standard integer or <=64-bit real floating-point nonzero cannot
        # become zero in float64. Avoid extra full-state boolean allocations
        # for those ordinary inputs. Keep _vector's existing input checks,
        # including masked-array rejection, on the original value.
        if raw.dtype.kind == "f" and raw.dtype.itemsize > np.dtype(np.float64).itemsize:
            with np.errstate(under="ignore"):
                x = self._vector(value, "state or forcing", require_projected=False)
            retained = raw.reshape(self._shape)[:, 1:]
            if np.any((retained != 0) & (x[:, 1:] == 0.0)):
                raise ValueError("nonzero retained coefficient is not representable in float64")
        else:
            x = self._vector(value, "state or forcing", require_projected=False)
        x[:, 0] = 0.0
        return x.ravel()

    def _fast(self, x):
        K = self._K
        out = np.empty_like(x)
        out[:K] = -self._rv_spec * x[:K]
        out[K : 2 * K] = (
            -self._spectral_lap * (self._H @ x[2 * K : 3 * K] + self._g[:, None] * x[-1])
            - self._rd_spec * x[K : 2 * K]
        )
        out[2 * K : 3 * K] = -self._M @ x[K : 2 * K] - self._rt_spec * x[2 * K : 3 * K]
        out[-1] = -self._s @ x[K : 2 * K]
        return out

    def _continuous(self, x, *, same_order_only=False):
        K = self._K
        model = self._model
        y = model.apply_operator(x.ravel()).reshape(self._shape)
        if self._omit_ke and np.any(x[: 2 * K]):
            u, v = model.vordiv_to_uv(x[:K], x[K : 2 * K])
            # Undo native divergence's negative Laplacian of cross KE.
            y[K : 2 * K] += self._spectral_lap * model.grid_to_spec_3d(self._u * u + self._v * v)
        if self._subtract_mean:
            # The archived AIM arithmetic grid included a repeated seam.
            # Its thermal mean subtraction alters only the gradient term.
            temperature = x[2 * K : 3 * K]
            if same_order_only and self._m0_mean_weights is not None:
                # With strictly zonal basic fields, only the seam-inclusive
                # arithmetic mean can mix zonal orders (m > 0 into m = 0).
                # Keep the m = 0 input via precomputed exact spectral weights.
                m0 = self._dims[0] + 1
                temp_m0 = temperature[:, :m0]
                if np.any(temp_m0):
                    mean = temp_m0 @ self._m0_mean_weights
                    y[K : 2 * K, :m0] += (self._pressure_r * mean)[:, None] * self._lap_logps[:m0]
            else:
                temp = model.spec_to_grid_3d(temperature)
                mean = (temp.sum(axis=(1, 2)) + temp[..., 0].sum(axis=1)) / (
                    model.nlat * (model.nlon + 1)
                )
                y[K : 2 * K] += (self._pressure_r * mean)[:, None] * self._lap_logps
        return y

    def _stage(self, current, previous, *, same_order_only=False):
        K = self._K
        dt = self.delta
        E = self._continuous(current, same_order_only=same_order_only) - self._fast(current)
        z = previous[:K]
        D = previous[K : 2 * K]
        T = previous[2 * K : 3 * K]
        pi = previous[-1]
        fz = E[:K]
        fd = E[K : 2 * K]
        ft = E[2 * K : 3 * K]
        fp = E[-1]
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            C = 1.0 + 2.0 * dt * self._rt_spec
            rhs = C * ((1.0 + dt * self._rd_spec) * D + dt * fd) - dt * self._spectral_lap * (
                self._H @ ((1.0 + dt * self._rt_spec) * T + dt * ft)
                + C * self._g[:, None] * (pi + dt * fp)
            )
            center = np.empty_like(D)
            for n, ix in enumerate(self._groups):
                center[:, ix] = self._factors[n].solve(rhs[:, ix], check_finite=False)
            pre = np.empty_like(previous)
            pre[:K] = (z + 2.0 * dt * fz) / (1.0 + 2.0 * dt * self._rv_spec)
            pre[K : 2 * K] = 2.0 * center - D
            pre[2 * K : 3 * K] = (T + 2.0 * dt * (ft - self._M @ center)) / C
            pre[-1] = pi + 2.0 * dt * (fp - self._s @ center)
        post = self._diffusion.apply(pre.ravel()).reshape(self._shape)
        tendency = (pre - previous) / (2.0 * dt) + (post - pre) / dt
        if not np.isfinite(tendency).all():
            raise FloatingPointError("nonfinite historical AIM action")
        return tendency, post

    def apply_operator(
        self,
        x_spec: ArrayLike | _UnsetType = _UNSET,
        *,
        state_spec: ArrayLike | _UnsetType = _UNSET,
    ) -> np.ndarray:
        """Return P D_delta P x at identical prior/current, never continuous L."""
        spec = _resolve_alias(x_spec, state_spec, canonical_name="x_spec", alias_name="state_spec")
        self._require_fixed()
        x = self._vector(spec, "x_spec")
        tendency, _ = self._stage(x, x)
        self._require_fixed()
        tendency[:, 0] = 0.0
        return tendency.ravel()

    def sample_zonal_full_tendency(
        self,
        x_spec: ArrayLike | _UnsetType = _UNSET,
        *,
        nstp: int = 1,
        state_spec: ArrayLike | _UnsetType = _UNSET,
    ) -> np.ndarray:
        """Raw projected tendency on a zonal reference, including cross-order effects.

        NSTP=1 is the one-stage zonal action used in the iteration
        difference. NSTP=2 is a separate matrix-generator sensitivity.
        This method does not isolate the recorded order block.
        """
        spec = _resolve_alias(x_spec, state_spec, canonical_name="x_spec", alias_name="state_spec")
        self._require_fixed()
        if not self._zonal:
            raise ValueError("zonal matrix sampling requires zonal basic-state fields")
        if (
            isinstance(nstp, (bool, np.bool_))
            or not isinstance(nstp, Integral)
            or nstp not in (1, 2)
        ):
            raise ValueError("explicit matrix sampling supports nstp=1 or nstp=2")
        x = self._vector(spec, "x_spec")
        tendency, next_state = self._stage(x, x)
        if nstp == 2:
            # Both initial levels are x, so the first prior spectral filter
            # leaves x unchanged. Do NOT project the intermediate state.
            tendency, _ = self._stage(next_state, x)
        self._require_fixed()
        tendency[:, 0] = 0.0
        return tendency.ravel()

    def sample_zonal_matrix_tendency(
        self,
        x_spec: ArrayLike | _UnsetType = _UNSET,
        *,
        zonal_order: int,
        nstp: int = 1,
        state_spec: ArrayLike | _UnsetType = _UNSET,
    ) -> np.ndarray:
        """Action of a single recorded zonal-order block, in full dry packing.

        Require input in exactly one specified order. The returned tendency
        is zero outside that order, before old sign/unit scaling or added R.
        The full zonal tendency can couple orders when the seam-inclusive
        thermal reference correction acts on a varying basic pressure.
        Never erase these effects from the full action or intermediate stage.
        """
        spec = _resolve_alias(x_spec, state_spec, canonical_name="x_spec", alias_name="state_spec")
        self._require_fixed()
        if (
            isinstance(zonal_order, (bool, np.bool_))
            or not isinstance(zonal_order, Integral)
            or not 0 <= zonal_order <= self._dims[0]
        ):
            raise ValueError("zonal_order must be an integer from zero through truncation")
        x = self._vector(spec, "x_spec")
        outside = self._order != int(zonal_order)
        if np.any(x[:, outside] != 0.0):
            raise ValueError("matrix sample input must be within the selected zonal order")
        result = self.sample_zonal_full_tendency(x.ravel(), nstp=nstp).reshape(self._shape)
        result[:, outside] = 0.0
        return result.ravel()

    def _apply_zonal_matrix_tendency_unchecked(self, state_spec: ArrayLike) -> np.ndarray:
        """Internal NSTP=1 zonal probe without repeated model/config validation.

        Caller must verify ``_require_fixed()`` before and after probing,
        ``self._zonal``, and that ``state_spec`` is a finite projected float64
        vector of shape ``(state_size,)``.
        """
        x = np.asarray(state_spec, dtype=np.float64).reshape(self._shape)
        tendency, _ = self._stage(x, x, same_order_only=True)
        tendency[:, 0] = 0.0
        return tendency.ravel()

    def apply_zonal_matrix_tendency(
        self,
        x_spec: ArrayLike | _UnsetType = _UNSET,
        *,
        nstp: int = 1,
        state_spec: ArrayLike | _UnsetType = _UNSET,
    ) -> np.ndarray:
        """Apply the complete same-order zonal matrix without building it.

        For strictly zonal basic fields and NSTP=1, the projected action
        equals the sum of separately sampled order blocks (to FP64 transform
        roundoff) but requires just one stage and O(state) workspace. Ordinary
        linear zonal terms, the fast solve and vertical diffusion preserve
        order; the seam-inclusive temperature mean can mix m > 0 into m = 0.
        Restrict that correction to m = 0 input/output before the fast solve.

        This is a matrix action, not the raw full zonal action, a steady solve,
        a native default change, or verified old executable output. Caller
        must provide the actual zonal basic fields and any shared fast reference
        profile required by the intended full/zonal pair. NSTP=2 is not supported
        by this shortcut; use explicit per-order sampling for that choice.
        """
        spec = _resolve_alias(x_spec, state_spec, canonical_name="x_spec", alias_name="state_spec")
        self._require_fixed()
        if not self._zonal:
            raise ValueError("zonal matrix action requires strictly zonal basic-state fields")
        if isinstance(nstp, (bool, np.bool_)) or not isinstance(nstp, Integral) or nstp != 1:
            raise ValueError("complete zonal matrix action supports only nstp=1")
        x = self._vector(spec, "x_spec")
        tendency, _ = self._stage(x, x, same_order_only=True)
        self._require_fixed()
        tendency[:, 0] = 0.0
        return tendency.ravel()

    def modify_forcing(
        self,
        f_spec: ArrayLike | _UnsetType = _UNSET,
        *,
        forcing_spec: ArrayLike | _UnsetType = _UNSET,
    ) -> np.ndarray:
        """Historical MODFRC separate map. It is not a transient advance."""
        spec = _resolve_alias(
            f_spec, forcing_spec, canonical_name="f_spec", alias_name="forcing_spec"
        )
        self._require_fixed()
        f = self._vector(spec, "f_spec")
        if not self._allow_pressure_forcing and np.any(f[-1]):
            raise ValueError("historical pressure forcing is not verified; require zero")
        K = self._K
        dt = self.delta
        out = f.copy()
        for n, ix in enumerate(self._groups):
            fd, ft, fp = f[K : 2 * K, ix], f[2 * K : 3 * K, ix], f[-1, ix]
            C = 1 + 2 * dt * self._rt[:, n, None]
            rhs = dt * (
                C * fd - self._lap[n] * (self._H @ (dt * ft) + C * self._g[:, None] * (dt * fp))
            )
            center = self._factors[n].solve(rhs)
            out[K : 2 * K, ix] = center / dt
            out[2 * K : 3 * K, ix] = ft - self._M @ center
            out[-1, ix] = fp - self._s @ center
        if not np.isfinite(out).all():
            raise FloatingPointError("nonfinite historical AIM modified forcing")
        out[:, 0] = 0.0
        self._require_fixed()
        return out.ravel()

    def grid_response(
        self,
        x_spec: ArrayLike | _UnsetType = _UNSET,
        *,
        state_spec: ArrayLike | _UnsetType = _UNSET,
    ) -> dict[str, np.ndarray]:
        """Diagnostic old-style dry fields with physical Pa, not linear Pa."""
        spec = _resolve_alias(x_spec, state_spec, canonical_name="x_spec", alias_name="state_spec")
        self._require_fixed()
        x = self._vector(spec, "x_spec")
        K = self._K
        model = self._model
        u, v = model.vordiv_to_uv(x[:K], x[K : 2 * K])
        T = model.spec_to_grid_3d(x[2 * K : 3 * K])
        pi = model.spec_to_grid_2d(x[-1])
        ps = pressure_physical_from_log(self._ps, pi)
        self._require_fixed()
        return _LegacyGridResponse({"u": u, "v": v, "T": T, "ps": ps})

    def update_norm(self, previous_spec: ArrayLike, current_spec: ArrayLike) -> float:
        """Historical unweighted DNORM, not an equation residual or solver norm."""
        a = self.grid_response(previous_spec)
        b = self.grid_response(current_spec)
        du, dv, dT, dp = (b[key] - a[key] for key in ("u", "v", "T", "ps"))
        mixed = 0.5 * (du**2 + dv**2) + self._cfg["cp"] * np.abs(dT)
        p = self._alpha_surface * np.abs(dp)
        # Sum over unique longitudes plus the historical duplicate endpoint.
        val = mixed.sum() + mixed[..., 0].sum() + p.sum() + p[..., 0].sum()
        if not np.isfinite(val):
            raise FloatingPointError("nonfinite historical update diagnostic")
        return float(val)
