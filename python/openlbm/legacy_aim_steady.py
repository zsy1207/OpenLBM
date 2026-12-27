"""Experimental same-zonal-base NSTP1 dry AIM fixed-point solver.

This computes a NEW diagnostic equation, not verified old executable
results and not the default continuous dry steady solver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from threading import Lock
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .core import HdiffMomentumMode, VerticalScheme
from .legacy_aim import LegacyAIMDry
from .legacy_history import _copy_f64, _readonly
from .legacy_time import _UNSET, _resolve_alias, _UnsetType
from .legacy_tintgr import _revision
from .model import DryLBM

__all__ = [
    "LegacyAIMSteadyDry",
    "LegacyAIMSteadyResult",
    "scalar_zonal_basic_state",
]


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _nonnegative_real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite and nonnegative")
    try:
        val = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be representable") from exc
    if not math.isfinite(val) or val < 0.0 or (val == 0.0 and value != 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    return val


def _norm(value):
    """Stable FP64 norm; distinguish exact zero from squared underflow."""
    if not np.isfinite(value).all():
        raise FloatingPointError("nonfinite scaled vector")
    peak = float(np.max(np.abs(value), initial=0.0))
    if peak == 0.0:
        return 0.0
    result = peak * float(np.linalg.norm(value / peak))
    if not math.isfinite(result) or result == 0.0:
        raise FloatingPointError("scaled norm outside representable range")
    return result


def _lapack():
    try:
        from scipy.linalg.lapack import cgbtrf, cgbtrs, sgbtrf, sgbtrs
    except ImportError as exc:
        raise ImportError(
            "Experimental AIM steady solver requires SciPy; install openlbm[aim] "
            "or install scipy in your existing environment."
        ) from exc
    return sgbtrf, sgbtrs, cgbtrf, cgbtrs


def scalar_zonal_basic_state(model: DryLBM) -> dict[str, np.ndarray]:
    """Return the NEW scalar harmonic m=0 mapping of the actual raw dry base.

    Analyze each scalar field separately, retain m=0, synthesize, then
    canonicalize roundoff-only longitude variation. Absolute pressure
    [Pa] is projected before taking its logarithm. This is not a claim
    about a historical compiler, native old transform or executable.
    """
    if not isinstance(model, DryLBM):
        raise TypeError("require an actual DryLBM model")
    revision = _revision(model)
    raw = model.get_basic_state()
    if (
        any(not np.isfinite(raw[k]).all() for k in ("u", "v", "T", "ps"))
        or np.any(raw["T"] <= 0.0)
        or np.any(raw["ps"] < 1.0)
    ):
        raise ValueError(
            "raw base must have finite fields, positive temperature and pressure >= 1 Pa"
        )
    out = {}
    m0 = model.truncation + 1
    for key in ("u", "v", "T", "ps"):
        values = raw[key]
        if key == "ps":
            spec = model.grid_to_spec_2d(values)
            spec[m0:] = 0.0
            reconstructed = model.spec_to_grid_2d(spec)
        else:
            spec = model.grid_to_spec_3d(values)
            spec[:, m0:] = 0.0
            reconstructed = model.spec_to_grid_3d(spec)
        canonical = np.broadcast_to(reconstructed[..., :1], reconstructed.shape)
        error = _norm(reconstructed - canonical)
        if error > 1e-12 * max(1.0, _norm(reconstructed)):
            raise ValueError("scalar m=0 synthesis is not zonal to transform roundoff")
        out[key] = canonical.copy()
    if _revision(model) != revision:
        raise ValueError("basic state changed during scalar zonal mapping")
    if np.any(out["T"] <= 0.0) or np.any(out["ps"] < 1.0):
        raise ValueError("scalar zonal map has invalid absolute temperature or pressure")
    return out


def _same_vertical(a, b):
    for fa, fb in zip(a._diffusion._factors, b._diffusion._factors, strict=True):
        if (fa is None) != (fb is None):
            return False
        if fa is not None and any(
            not np.array_equal(getattr(fa, k), getattr(fb, k))
            for k in ("_rhs_scale", "_from_previous", "_from_next")
        ):
            return False
    return True


def _block_dims_for_m(T: int, fields: int, band: int, m: int) -> tuple[int, int]:
    n = fields * (T if m == 0 else T - m + 1)
    return n, min(n - 1, (band + 1) * fields - 1)


def _validate_block_budget(
    *,
    T: int,
    K: int,
    nlat: int,
    nlon: int,
    nm: int,
    nstp: int,
    degree_band: int,
    preconditioner_shift: float,
    max_block_bytes: int,
    max_workspace_bytes: int,
) -> tuple[int, float, int, int, int, int, int]:
    if isinstance(nstp, (bool, np.bool_)) or not isinstance(nstp, Integral) or nstp != 1:
        raise ValueError("experimental AIM steady solver supports only nstp=1")
    fields = 3 * K + 1
    N = fields * nm
    q = fields * (nm - 1)
    band = min(_positive_integer(degree_band, "degree_band"), T)
    shift = _nonnegative_real(preconditioner_shift, "preconditioner_shift")
    block_cap = _positive_integer(max_block_bytes, "max_block_bytes")
    work_cap = _positive_integer(max_workspace_bytes, "max_workspace_bytes")

    # Analytic estimates before building q-sized index metadata, mapping grids, or factors.
    sizes = []
    for m in range(T + 1):
        n, b = _block_dims_for_m(T, fields, band, m)
        # Conservative 64-bit pivot allowance, FP32/complex64 band storage.
        sizes.append((3 * b + 1) * n * (4 if m == 0 else 8) + 8 * n)
    metadata_estimate = 8 * q + 8 * fields
    build_estimate = sum(sizes) + 2 * max(sizes) + 12 * N * 8 + metadata_estimate
    grid_elements = fields * nlat * nlon
    mapping_estimate = (4 * grid_elements + 4 * N) * 8 + metadata_estimate
    if mapping_estimate > block_cap:
        raise ValueError(
            f"estimated AIM scalar mapping bytes ({mapping_estimate}) exceed "
            f"max_block_bytes cap ({block_cap}); increase max_block_bytes "
            f"(at least {mapping_estimate}) or use a smaller grid/truncation"
        )
    if build_estimate > block_cap:
        raise ValueError(
            f"estimated AIM banded factor-build bytes ({build_estimate}) exceed "
            f"max_block_bytes cap ({block_cap}) for degree_band={band}; "
            f"increase max_block_bytes (at least {build_estimate}) or reduce degree_band"
        )
    return band, shift, block_cap, work_cap, metadata_estimate, build_estimate, mapping_estimate


@dataclass(frozen=True, slots=True)
class LegacyAIMSteadyResult:
    """Independent final residuals; all packed states/residuals are detached and readonly.

    Norms use fixed field scales (vor/div 1e-6, T 1 K, lnPs 1e-3).
    Discrete and full-stage residual denominators use the modified forcing;
    unprojected modern L residual uses the supplied projected forcing.
    For exact zero forcing, denominator zero means report absolute scaled norm.
    """

    state_spec: np.ndarray
    supplied_forcing_spec: np.ndarray
    modified_forcing_spec: np.ndarray
    projected_discrete_residual_spec: np.ndarray
    projected_full_stage_residual_spec: np.ndarray
    unprojected_modern_residual_spec: np.ndarray
    modified_forcing_scaled_norm: float
    supplied_forcing_scaled_norm: float
    relative_projected_discrete_residual: float
    relative_projected_full_stage_residual: float
    relative_unprojected_modern_residual: float
    candidate_relative_discrete_residual: float
    converged: bool
    termination: str
    verification: str
    iterations: int
    target_matvecs: int
    final_streamed_order_calls: int
    factor_retained_bytes: int
    metadata_bytes: int
    estimated_factor_build_bytes: int
    estimated_mapping_bytes: int
    estimated_workspace_bytes: int
    batched_setup_calls: int
    setup_calls_this_solve: int
    requested_restart: int
    effective_restart: int
    effective_degree_band: int
    modified_forcing_field_scaled_norms: tuple[float, ...]
    discrete_residual_field_scaled_norms: tuple[float, ...]
    supplied_forcing_field_scaled_norms: tuple[float, ...]
    modern_residual_field_scaled_norms: tuple[float, ...]
    relative_discrete_field_residuals: tuple[float | None, ...]


class LegacyAIMSteadyDry:
    """Experimental exact-target FGMRES with an approximate FP32 banded preconditioner.

    Require full and genuinely same-Z scalar-mapped dry diagnostics, actual
    same fast coefficients/configuration/vertical factors, and explicit
    NSTP1. The checked map is the NEW scalar mapping, not old runtime
    attestation. Only the preconditioner truncates degree couplings and
    uses single precision. The outer target is D_full - D_zonal + W_zonal,
    and a final independent sum of separately sampled m blocks gates
    convergence. The modern unprojected L residual is distinct, not a gate.

    Factor-build and solve-workspace budgets conservatively estimate
    Python-owned numerical arrays, checked before corresponding allocations.
    They exclude Python object overhead, caller models/diagnostics and their
    own transform storage, external BLAS/LAPACK workspace, allocator/runtime
    overhead and total process RSS. Use an external process limit if
    an actual peak bound is required. No shared native default changes.
    """

    def __init__(
        self,
        full: LegacyAIMDry,
        zonal: LegacyAIMDry,
        *,
        nstp: int = 1,
        degree_band: int = 2,
        max_block_bytes: int = 384 * 1024**2,
        max_workspace_bytes: int = 320 * 1024**2,
        preconditioner_shift: float = 0.0,
    ) -> None:
        if not isinstance(full, LegacyAIMDry) or not isinstance(zonal, LegacyAIMDry):
            raise TypeError("require two LegacyAIMDry diagnostics")
        self._full, self._zonal = full, zonal
        full_diag: Any = full
        zonal_diag: Any = zonal
        self._K, self._nm = int(full_diag._K), int(full_diag._nm)
        self._T = int(full_diag._dims[0])
        self._fields = 3 * self._K + 1
        self._N = self._fields * self._nm
        self._q = self._fields * (self._nm - 1)
        band, shift, block_cap, work_cap, meta_est, build_est, map_est = _validate_block_budget(
            T=self._T,
            K=self._K,
            nlat=int(full_diag._dims[2]),
            nlon=int(full_diag._dims[3]),
            nm=self._nm,
            nstp=nstp,
            degree_band=degree_band,
            preconditioner_shift=preconditioner_shift,
            max_block_bytes=max_block_bytes,
            max_workspace_bytes=max_workspace_bytes,
        )
        self._band = band
        self._shift = shift
        self._block_cap = block_cap
        self._work_cap = work_cap
        self._metadata_estimate = meta_est
        self._build_estimate = build_est
        self._mapping_estimate = map_est

        if not full.shares_fast_split(zonal):
            raise ValueError("full/zonal fast coefficient split must match exactly")
        if not zonal_diag._zonal:
            raise ValueError("require strictly zonal reference basic-state fields")
        c1 = {k: v for k, v in full_diag._cfg.items() if k != "transient_only"}
        c2 = {k: v for k, v in zonal_diag._cfg.items() if k != "transient_only"}
        if c1 != c2 or not _same_vertical(full, zonal):
            raise ValueError("full/zonal physical configuration and vertical post-step must match")
        if (
            full_diag._omit_ke,
            full_diag._subtract_mean,
            full_diag._allow_pressure_forcing,
        ) != (
            zonal_diag._omit_ke,
            zonal_diag._subtract_mean,
            zonal_diag._allow_pressure_forcing,
        ):
            raise ValueError("full/zonal compatibility options must match")
        expected = scalar_zonal_basic_state(full_diag._model)
        actual = zonal_diag._model.get_basic_state()
        if any(not np.array_equal(expected[k], actual[k]) for k in expected):
            raise ValueError("actual zonal base differs from the verified NEW scalar m=0 mapping")
        self._require_fixed()
        self._scale = np.array([1e-6] * (2 * self._K) + [1.0] * self._K + [1e-3])
        self._scale.setflags(write=False)
        indexes = []
        for m in range(self._T + 1):
            modes = np.flatnonzero(zonal_diag._order == m)
            real = modes[1:] if m == 0 else modes[::2]
            imag = None if m == 0 else modes[1::2]
            rows = np.arange(self._fields, dtype=np.int64)[None, :] * (self._nm - 1)
            r = _readonly((real[:, None] - 1 + rows).ravel().astype(np.int64, copy=False))
            i = (
                None
                if imag is None
                else _readonly((imag[:, None] - 1 + rows).ravel().astype(np.int64, copy=False))
            )
            if len(r) != self._dims_for_m(m)[0]:
                raise ValueError("unexpected packed order layout")
            indexes.append((r, i))
        self._indexes = tuple(indexes)
        self._metadata_bytes = self._scale.nbytes + sum(
            r.nbytes + (0 if i is None else i.nbytes) for r, i in self._indexes
        )
        if self._metadata_bytes > self._metadata_estimate:
            raise RuntimeError("unexpected solver index storage")
        self._factors: tuple[tuple[np.ndarray, np.ndarray, int], ...] | None = None
        self._lapack_functions: tuple[Any, Any, Any, Any] | None = None
        self._factor_bytes: int = 0
        self._setup_calls: int = 0
        self._calls: int = 0
        self._literal_target: bool = False
        self._lock: Lock = Lock()
        self._owned_zonal_model: DryLBM | None = None
        self._closed: bool = False

    @classmethod
    def from_model(
        cls,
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
        max_factor_bytes: int = 64 * 1024**2,
        nstp: int = 1,
        degree_band: int = 2,
        max_block_bytes: int = 384 * 1024**2,
        max_workspace_bytes: int = 320 * 1024**2,
        preconditioner_shift: float = 0.0,
    ) -> LegacyAIMSteadyDry:
        """Create a solver from one configured DryLBM by cloning its zonal reference.

        Clones a matching zonal ``DryLBM`` from ``model.get_physical_config()``,
        ``model.get_damping_profiles()``, and native grid dimensions, applies
        ``scalar_zonal_basic_state(model)`` with ``spectral_truncate=False`` and
        ``warn_subtruncation=False``, wraps both models in ``LegacyAIMDry`` with a
        shared ``fast_reference_temperature``, and returns a ready solver.

        The returned solver owns only its internal zonal ``DryLBM`` handle and
        closes it when ``close()`` or a ``with`` block exits. The caller-owned
        ``model`` is never closed or modified.
        """
        if not isinstance(model, DryLBM):
            raise TypeError("require an actual DryLBM model")
        stage_dt = _resolve_alias(dt, delta, canonical_name="dt", alias_name="delta")
        # Metadata-first budget check before mapping full grids, allocating
        # LegacyAIMDry factors, or cloning a zonal DryLBM instance.
        _validate_block_budget(
            T=int(model.truncation),
            K=int(model.nlev),
            nlat=int(model.nlat),
            nlon=int(model.nlon),
            nm=int(model.nmodes),
            nstp=nstp,
            degree_band=degree_band,
            preconditioner_shift=preconditioner_shift,
            max_block_bytes=max_block_bytes,
            max_workspace_bytes=max_workspace_bytes,
        )
        aim_options: dict[str, Any] = dict(
            dt=stage_dt,
            classic_omit_cross_ke=classic_omit_cross_ke,
            subtract_arithmetic_temperature_mean=subtract_arithmetic_temperature_mean,
            vor_tau_days=vor_tau_days,
            div_tau_days=div_tau_days,
            temperature_tau_days=temperature_tau_days,
            max_factor_bytes=max_factor_bytes,
        )
        full = LegacyAIMDry(
            model,
            fast_reference_temperature=fast_reference_temperature,
            **aim_options,
        )
        zonal_basic = scalar_zonal_basic_state(model)
        cfg = model.get_physical_config()
        damping = model.get_damping_profiles()
        geometry = model._read_native_geometry()
        physical_constants: dict[str, Any] = {
            k: float(cfg[k]) for k in ("radius", "omega", "gravity", "r_gas", "cp", "p_ref")
        }
        core = getattr(model, "_core", None)
        lib_path = getattr(core, "path", None)
        num_threads = getattr(model, "_requested_num_threads", model.num_threads)
        zonal_model = DryLBM(
            truncation=model.truncation,
            nlev=model.nlev,
            nlat=model.nlat,
            nlon=model.nlon,
            sigma=geometry["sigma"],
            sigma_half=geometry["sigma_half"],
            vertical_scheme=VerticalScheme(int(cfg["vertical_scheme"])),
            hdiff_order=int(cfg["hdiff_order"]),
            hdiff_efold_sec=float(cfg["hdiff_efold_sec"]),
            hdiff_momentum_mode=HdiffMomentumMode(int(cfg["hdiff_momentum_mode"])),
            rayleigh_vor=damping["rayleigh_vor"],
            rayleigh_div=damping["rayleigh_div"],
            newtonian_T=damping["newtonian_T"],
            pi_damping=float(cfg["pi_damping"]),
            num_threads=int(num_threads),
            transient_only=bool(cfg["transient_only"]),
            physical_constants=physical_constants,
            lib_path=lib_path,
        )
        try:
            zonal_model.set_basic_state(
                **zonal_basic,
                spectral_truncate=False,
                warn_subtruncation=False,
            )
            zonal = LegacyAIMDry(
                zonal_model,
                fast_reference_temperature=full.reference_temperature,
                **aim_options,
            )
            solver = cls(
                full,
                zonal,
                nstp=nstp,
                degree_band=degree_band,
                max_block_bytes=max_block_bytes,
                max_workspace_bytes=max_workspace_bytes,
                preconditioner_shift=preconditioner_shift,
            )
            solver._owned_zonal_model = zonal_model
            return solver
        except BaseException:
            zonal_model.close()
            raise

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("LegacyAIMSteadyDry solver is closed")

    def project(self, value: ArrayLike) -> np.ndarray:
        """Explicitly project a packed state or forcing vector (removes degree-zero modes)."""
        self._require_open()
        return self._full.project(value)

    def grid_response(
        self,
        x_spec: ArrayLike | _UnsetType = _UNSET,
        *,
        state_spec: ArrayLike | _UnsetType = _UNSET,
    ) -> dict[str, np.ndarray]:
        """Decode a projected spectral state into grid fields (u, v, T, ps)."""
        spec = _resolve_alias(x_spec, state_spec, canonical_name="x_spec", alias_name="state_spec")
        self._require_open()
        return self._full.grid_response(x_spec=spec)

    def close(self) -> None:
        """Release cached factors and close any internally owned zonal DryLBM handle.

        Caller-owned ``DryLBM`` models passed to ``__init__`` or ``from_model``
        are never closed. Calling ``close()`` multiple times is safe.
        """
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("cannot close solver during an AIM solve")
        try:
            self._factors = None
            self._lapack_functions = None
            self._factor_bytes = 0
            self._setup_calls = 0
            zonal_model = self._owned_zonal_model
            self._owned_zonal_model = None
            self._closed = True
            if zonal_model is not None:
                zonal_model.close()
        finally:
            self._lock.release()

    def __enter__(self) -> LegacyAIMSteadyDry:  # noqa: PYI034
        self._require_open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _dims_for_m(self, m):
        return _block_dims_for_m(self._T, self._fields, self._band, m)

    def _require_fixed(self):
        self._full._require_fixed()
        self._zonal._require_fixed()

    def _pack(self, v):
        out = np.zeros((self._fields, self._nm))
        out[:, 1:] = v.reshape(self._fields, self._nm - 1) * self._scale[:, None]
        if not np.isfinite(out).all():
            raise FloatingPointError("nonfinite packed state")
        return out.ravel()

    def _compact(self, packed):
        out = packed.reshape(self._fields, self._nm)[:, 1:] / self._scale[:, None]
        if not np.isfinite(out).all():
            raise FloatingPointError("nonfinite scaled projected state")
        return out.ravel()

    def _scaled_full_norm(self, x):
        return _norm(x.reshape(self._fields, self._nm) / self._scale[:, None])

    def _target(self, v):
        self._calls += 1
        x = self._pack(v)
        z = self._zonal
        # Only the constructor-verified same-Z, NSTP1 reference has this
        # identity. Do not discard even a tiny nonzonal log-pressure term,
        # or assume a derived diagnostic/model implements the same stages.
        if (
            self._literal_target
            or type(self._full) is not LegacyAIMDry
            or type(self._full._model) is not DryLBM
            or type(z) is not LegacyAIMDry
            or type(z._model) is not DryLBM
            or np.any(z._lap_logps[self._T + 1 :])
            # Keep the explicit seam-grid temporary within the existing
            # auxiliary-vector budget, including unusually oversampled grids.
            or (z._subtract_mean and self._K * z._dims[2] * z._dims[3] > 2 * self._N)
        ):
            return -self._compact(
                self._full.apply_operator(x)
                - z.apply_operator(x)
                + z.apply_zonal_matrix_tendency(x)
            )
        z._require_fixed()
        stage = self._full.apply_operator(x).reshape(self._fields, self._nm)
        if z._subtract_mean and np.any(z._lap_logps[1 : self._T + 1]):
            # D_z - W_z is only the seam-inclusive mean of m>0 temperatures
            # acting on the m=0 basic pressure gradient. Propagate that one
            # divergence source through the *same* implicit and post stages;
            # substituting D_full alone drops a real off-order coupling.
            K, dt = self._K, z.delta
            high = x.reshape(stage.shape)[2 * K : 3 * K].copy()
            high[:, : self._T + 1] = 0
            temp = z._model.spec_to_grid_3d(high)
            mean = (temp.sum(axis=(1, 2)) + temp[..., 0].sum(axis=1)) / (
                z._model.nlat * (z._model.nlon + 1)
            )
            del temp, high
            pre = np.zeros_like(stage)
            for n in range(1, self._T + 1):
                c = 1 + 2 * dt * z._rt[:, n]
                fd = (z._pressure_r * mean) * z._lap_logps[n]
                center = z._factors[n].solve((dt * c * fd)[:, None])[:, 0]
                pre[K : 2 * K, n] = 2 * center
                pre[2 * K : 3 * K, n] = -2 * dt * (z._M @ center) / c
                pre[-1, n] = -2 * dt * (z._s @ center)
            post = z._diffusion.apply(pre.ravel()).reshape(stage.shape)
            m0 = slice(1, self._T + 1)
            pre[:, m0] = pre[:, m0] / (2 * dt) + (post[:, m0] - pre[:, m0]) / dt
            # Use our own buffer, never modify an array returned by a diagnostic.
            stage = np.subtract(stage, pre, out=pre)
        z._require_fixed()
        return -self._compact(stage)

    def _streamed_target(self, x):
        z = self._zonal
        view = x.reshape(self._fields, self._nm)
        W = np.zeros_like(view)
        for m in range(self._T + 1):
            mask = z._order == m
            part = np.zeros_like(view)
            part[:, mask] = view[:, mask]
            W += z.sample_zonal_matrix_tendency(part.ravel(), zonal_order=m).reshape(view.shape)
        return self._full.apply_operator(x) - z.apply_operator(x) + W.ravel()

    def _ensure_factors(self):
        if self._factors is not None:
            return
        functions = _lapack()
        sgbtrf, _, cgbtrf, _ = functions
        self._require_fixed()
        arrays = []
        for m in range(self._T + 1):
            n, b = self._dims_for_m(m)
            arrays.append(
                np.zeros((3 * b + 1, n), dtype=np.float32 if m == 0 else np.complex64, order="F")
            )
        base = np.zeros(self._q)
        calls = max(len(r) for r, _ in self._indexes)
        probe_fn = (
            self._zonal._apply_zonal_matrix_tendency_unchecked
            if (
                type(self._zonal) is LegacyAIMDry
                and type(self._zonal._model) is DryLBM
                and "apply_zonal_matrix_tendency" not in self._zonal.__dict__
            )
            else self._zonal.apply_zonal_matrix_tendency
        )
        for j in range(calls):
            active = [m for m, (r, _) in enumerate(self._indexes) if j < len(r)]
            for m in active:
                base[self._indexes[m][0][j]] = 1.0
            out = -self._compact(probe_fn(self._pack(base)))
            for m in active:
                r, i = self._indexes[m]
                n, b = self._dims_for_m(m)
                lo = max(0, (j // self._fields - self._band) * self._fields)
                hi = min(n, (j // self._fields + self._band + 1) * self._fields)
                values = out[r[lo:hi]].copy()
                if i is not None:
                    values = values + 1j * out[i[lo:hi]]
                values[j - lo] += self._shift
                arrays[m][2 * b + np.arange(lo, hi) - j, j] = values
                base[r[j]] = 0.0
        factors = []
        for m, a in enumerate(arrays):
            if not np.isfinite(a).all():
                raise FloatingPointError("nonfinite FP32 banded coefficients")
            _, b = self._dims_for_m(m)
            lu, piv, info = (sgbtrf if m == 0 else cgbtrf)(a, b, b, overwrite_ab=True)
            if info != 0 or not np.isfinite(lu).all():
                raise FloatingPointError(f"banded preconditioner LU failed for m={m}, info={info}")
            arrays[m] = None
            factors.append((_readonly(lu), _readonly(piv), b))
        self._require_fixed()
        self._factor_bytes = sum(lu.nbytes + piv.nbytes for lu, piv, _ in factors)
        self._setup_calls = calls
        self._factors = tuple(factors)
        self._lapack_functions = functions

    def _precondition(self, v, packed_column=None, order_peaks=None):
        # Every true FP64 output is precisely one LAPACK FP32 value times
        # the order's recorded FP64 scale. Save those two original operands
        # rather than rounding the physical preconditioned vector again.
        cursor = 0
        _, sgbtrs, _, cgbtrs = self._lapack_functions
        out = np.zeros_like(v)
        for m, ((r, i), (lu, piv, b)) in enumerate(zip(self._indexes, self._factors, strict=True)):
            vals = v[r] if i is None else v[r] + 1j * v[i]
            peak = float(np.max(np.abs(vals), initial=0.0))
            n = len(r)
            width = n if i is None else 2 * n
            if packed_column is not None:
                order_peaks[m] = peak
            if peak == 0.0:
                if packed_column is not None:
                    packed_column[cursor : cursor + width] = 0.0
                cursor += width
                continue
            rhs = np.asarray(vals / peak, dtype=lu.dtype, order="F")[:, None]
            y, info = (sgbtrs if m == 0 else cgbtrs)(lu, b, b, rhs, piv, overwrite_b=True)
            if info != 0 or not np.isfinite(y).all():
                raise FloatingPointError(
                    f"banded preconditioner solve failed for m={m}, info={info}"
                )
            if packed_column is not None:
                packed_column[cursor : cursor + n] = y[:, 0].real
                if i is not None:
                    packed_column[cursor + n : cursor + width] = y[:, 0].imag
            cursor += width
            out[r] = y[:, 0].real.astype(np.float64) * peak
            if i is not None:
                out[i] = y[:, 0].imag.astype(np.float64) * peak
        if not np.isfinite(out).all():
            raise FloatingPointError("nonfinite preconditioned state")
        return out

    def _add_cached_update(self, x, cache, order_peaks, coefficients, tile):
        # Restore exact preconditioned FP64 entries in row batches. The
        # outer Arnoldi action and final residual never use a rounded Z.
        cols = len(coefficients)
        cursor = 0
        for m, (r, i) in enumerate(self._indexes):
            for ids in (r,) if i is None else (r, i):
                for lo in range(0, len(ids), len(tile)):
                    count = min(len(tile), len(ids) - lo)
                    values = tile[:count, :cols]
                    start = cursor + lo
                    np.multiply(
                        cache[start : start + count, :cols],
                        order_peaks[m, :cols],
                        out=values,
                    )
                    x[ids[lo : lo + count]] += values @ coefficients
                cursor += len(ids)

    def _iterate(self, b, tol, restart, max_iter, compressed):
        # b has been normalized to unit scaled L2. These two Krylov bases
        # are allocated exactly once, reused for every restart, and released
        # on return before the independent final streamed verification.
        V = np.empty((self._q, restart + 1), order="F")
        if compressed:
            Z = np.empty((self._q, restart), dtype=np.float32, order="F")
            peaks = np.empty((self._T + 1, restart), dtype=np.float64, order="F")
            tile = np.empty(
                (min(128, self._T * self._fields), restart), dtype=np.float64, order="F"
            )
        else:
            Z = np.empty((self._q, restart), dtype=np.float64, order="F")
        H = np.empty((restart + 1, restart))
        rhs = np.empty(restart + 1)
        x = np.zeros(self._q)
        r = b.copy()
        nit = 0
        term = "iteration_limit"
        while nit < max_iter:
            beta = _norm(r)
            if beta <= tol:
                term = "candidate_converged"
                break
            kmax = min(restart, max_iter - nit)
            H.fill(0.0)
            rhs.fill(0.0)
            V[:, 0] = r / beta
            rhs[0] = beta
            for j in range(kmax):
                if compressed:
                    w = self._target(self._precondition(V[:, j], Z[:, j], peaks[:, j]))
                else:
                    Z[:, j] = self._precondition(V[:, j])
                    w = self._target(Z[:, j])
                wn = _norm(w)
                for _ in range(2):
                    h = V[:, : j + 1].T @ w
                    H[: j + 1, j] += h
                    w -= V[:, : j + 1] @ h
                hn = _norm(w)
                H[j + 1, j] = hn
                nit += 1
                breakdown = hn <= 32 * np.finfo(float).eps * wn
                if not breakdown:
                    V[:, j + 1] = w / hn
                sub = H[: j + 2, : j + 1]
                desired = rhs[: j + 2]
                y = np.linalg.lstsq(sub, desired, rcond=None)[0]
                estimate = _norm(sub @ y - desired)
                if estimate <= tol or breakdown or j + 1 == kmax:
                    if compressed:
                        self._add_cached_update(x, Z, peaks, y, tile)
                    else:
                        x = x + Z[:, : j + 1] @ y
                    r = b - self._target(x)
                    rn = _norm(r)
                    if rn <= tol:
                        term = "candidate_converged"
                    elif breakdown:
                        term = "arnoldi_breakdown"
                    break
            if term != "iteration_limit":
                break
        return x, nit, term

    def solve(
        self,
        f_spec: ArrayLike | _UnsetType = _UNSET,
        *,
        tol: float = 1e-10,
        restart: int = 128,
        max_iter: int = 512,
        forcing_spec: ArrayLike | _UnsetType = _UNSET,
    ) -> LegacyAIMSteadyResult:
        """Solve the projected equation, independently checking its final residual.

        Forcing is already packed and must explicitly exclude n=0 and
        pressure forcing. Do not silently discard any source component.
        A failed iteration limit returns a finite unconverged result.
        Concurrent solves on one instance or external mutation of either
        underlying model are unsupported.
        """
        spec = _resolve_alias(
            f_spec, forcing_spec, canonical_name="f_spec", alias_name="forcing_spec"
        )
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("concurrent solves on one AIM solver are unsupported")
        try:
            self._require_open()
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                return self._solve(spec, tol, restart, max_iter)
        finally:
            self._lock.release()

    def _solve(self, forcing_spec, tol, restart, max_iter):
        tol = _nonnegative_real(tol, "tol")
        if not 0.0 < tol < 1.0:
            raise ValueError("tol must be strictly between zero and one")
        # Exact-arithmetic factorization changes FP64 grouping. Keep the
        # literal target near rounding noise; this is not a tolerance floor.
        self._literal_target = tol <= 128 * np.finfo(np.float64).eps
        requested_restart = _positive_integer(restart, "restart")
        max_iter = _positive_integer(max_iter, "max_iter")
        restart = min(requested_restart, max_iter, self._q)
        # One V/Z pair + H/rhs and conservative auxiliary vector allowance;
        # library LAPACK/BLAS and the diagnostic/native workspaces are excluded.
        # The FP64 V basis, exact FP32 component cache plus FP64 peaks,
        # and a bounded FP64 update tile. Include a full reconstructed
        # column and margin for a BLAS copy of a final noncontiguous tile.
        dense_workspace = (self._q * (2 * restart + 22) + 3 * (restart + 1) ** 2 + 12 * self._N) * 8
        packed_workspace = (
            (self._q * (restart + 23) + 3 * (restart + 1) ** 2 + 12 * self._N) * 8
            + self._q * restart * 4
            + (self._T + 1 + 2 * min(128, self._T * self._fields)) * restart * 8
        )
        # Small problems/restarts may cost *more* to tile and store scales.
        # Keep their original FP64 path and valid pre-existing budget.
        compressed = packed_workspace < dense_workspace
        workspace = min(packed_workspace, dense_workspace)
        if workspace > self._work_cap:
            raise ValueError(
                f"estimated AIM workspace bytes ({workspace}) exceed "
                f"max_workspace_bytes cap ({self._work_cap}) for restart={restart}; "
                f"increase max_workspace_bytes (at least {workspace}) or reduce restart"
            )
        self._require_fixed()
        source = np.asarray(forcing_spec)
        f = _copy_f64(forcing_spec, "forcing_spec", (self._N,))
        if np.any((source != 0) & (f == 0)):
            raise ValueError("nonzero forcing component is not representable in float64")
        if not np.isfinite(f).all():
            raise ValueError("forcing conversion must remain finite in float64")
        if np.any(f.reshape(self._fields, self._nm)[:, 0]):
            raise ValueError("forcing must explicitly exclude degree-zero coefficients")
        if np.any(f[-self._nm :]):
            raise ValueError("historical pressure forcing is not verified; require zero")
        fm = self._full.modify_forcing(f)
        if not np.array_equal(fm, self._zonal.modify_forcing(f)):
            raise ValueError("modified forcing differs between full and zonal diagnostics")
        b = self._compact(fm)
        bnorm = _norm(b)
        fnorm = self._scaled_full_norm(f)
        self._calls = 0
        setup_this_solve = 0
        if not np.any(b):
            if np.any(f):
                raise FloatingPointError("nonzero source yielded exactly zero modified forcing")
            x = np.zeros(self._N)
            nit = 0
            term = "analytic_zero"
        else:
            new_setup = self._factors is None
            self._ensure_factors()
            setup_this_solve = self._setup_calls if new_setup else 0
            v, nit, term = self._iterate(b / bnorm, tol, restart, max_iter, compressed)
            x = self._pack(v * bnorm)
        # Krylov arrays owned by _iterate have been released at this point.
        fstage = self._full.apply_operator(x) + fm
        physical = self._full._model.apply_operator(x) + f
        if term == "analytic_zero":
            discrete = fstage.copy()
            if np.any(fstage) or np.any(physical):
                raise FloatingPointError("analytic zero target produced nonzero residual")
            candidate = 0.0
            verification = "analytic_zero"
            stream_calls = 0
        else:
            candidate = _norm(b - self._target(self._compact(x))) / bnorm
            discrete = self._streamed_target(x) + fm
            verification = "independent_streamed_same_order"
            stream_calls = self._T + 1
        dp = _norm(self._compact(discrete))
        ds = _norm(self._compact(fstage))
        pm = self._scaled_full_norm(physical)
        dr = dp / bnorm if bnorm else dp
        fs = ds / bnorm if bnorm else ds
        pr = pm / fnorm if fnorm else pm
        if not all(math.isfinite(v) for v in (dr, fs, pr, candidate)):
            raise FloatingPointError("nonfinite final AIM residual")
        converged = dr <= tol
        if converged and verification != "analytic_zero":
            term = "independent_streamed_converged"
        elif not converged and term == "candidate_converged":
            term = "independent_streamed_tolerance_not_met"
        # Per-field scaled norms in (vor, div, T, lnPs) order; zero-denominator
        # relative entries are None, with their absolute scaled residual retained.
        groups = (
            slice(0, self._K),
            slice(self._K, 2 * self._K),
            slice(2 * self._K, 3 * self._K),
            slice(3 * self._K, self._fields),
        )

        def field_norms(packed):
            scaled = packed.reshape(self._fields, self._nm) / self._scale[:, None]
            return tuple(_norm(scaled[sl]) for sl in groups)

        mf = field_norms(fm)
        df = field_norms(discrete)
        ff = field_norms(f)
        pf = field_norms(physical)
        ratios = tuple(a / b if b else None for a, b in zip(df, mf, strict=True))
        if any(r is not None and not math.isfinite(r) for r in ratios):
            raise FloatingPointError("nonfinite per-field residual")
        self._require_fixed()
        return LegacyAIMSteadyResult(
            *map(_readonly, (x, f, fm, discrete, fstage, physical)),
            bnorm,
            fnorm,
            dr,
            fs,
            pr,
            candidate,
            converged,
            term,
            verification,
            nit,
            self._calls,
            stream_calls,
            self._factor_bytes,
            self._metadata_bytes,
            self._build_estimate,
            self._mapping_estimate,
            workspace,
            self._setup_calls,
            setup_this_solve,
            requested_restart,
            restart,
            self._band,
            mf,
            df,
            ff,
            pf,
            ratios,
        )

    def clear_factors(self) -> None:
        """Release the cached solver band factors; keep only index metadata."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("cannot clear factors during an AIM solve")
        try:
            self._factors = None
            self._lapack_functions = None
            self._factor_bytes = 0
            self._setup_calls = 0
        finally:
            self._lock.release()
