# Mathematical Unicode operators intentionally preserve the reviewed docstrings.
# ruff: noqa: RUF002
"""Boundary-only OpenLBM adapter for the independent dry-sigma oracle.

Preparation, not an acceptance run. No OpenLBM import or native call on import.
The reference still owns all harmonics, gradients, mass/hydrostatic matrices and
nonlinear products. Only the public configuration, coordinates, effective basic
state getter, flat packing and a future physical apply cross the boundary.
"""

from __future__ import annotations  # noqa: I001

from dataclasses import dataclass
import math
from typing import Mapping  # noqa: UP035
import numpy as np

from nonlinear_reference import DenseSphere, SigmaColumn, DrySigmaReference, State, Damping


# Scope: low-degree synthetic verification with the Python API's default
# physical constants (read c_api.hpp / openlbm_default_config_v2). A nondefault
# C-ABI configuration needs a separate explicit constants adapter.
RADIUS = 6.371e6
OMEGA = 7.292115e-5
R_GAS = 287.05
CP = 1004.64
P_REF = 100000.0


@dataclass(frozen=True)
class CaseConfig:
    degree: int
    nlat: int
    nlon: int
    sigma: tuple[float, ...]
    half: tuple[float, ...]
    scheme: str
    rv: tuple[float, ...]
    rd: tuple[float, ...]
    rt: tuple[float, ...]
    pi_damping: float = 0.0
    hdiff_order: int = 2
    hdiff_efold_sec: float = 0.0
    momentum_mode: str = "shifted"

    @property
    def K(self):
        return len(self.sigma)

    def geometry(self):
        if not (
            1 <= self.degree <= 10 and 1 <= self.K <= 20 and self.nlat <= 64 and self.nlon <= 128
        ):
            raise ValueError("low-degree, bounded preparation adapter only")
        # Cubic product quadrature, not merely native quadratic grid.
        if (
            2 * self.nlat < 4 * self.degree + 1
            or self.nlon < 4 * self.degree + 1
            or self.nlon & (self.nlon - 1)
        ):
            raise ValueError("use a cubically oversampled Gaussian/FFT grid")
        if self.momentum_mode not in ("shifted", "legacy"):
            raise ValueError("unknown momentum diffusion convention")
        if (
            self.hdiff_order < 0
            or int(self.hdiff_order) != self.hdiff_order
            or not math.isfinite(self.hdiff_efold_sec)
            or not math.isfinite(self.pi_damping)
            or self.pi_damping < 0
        ):
            raise ValueError("invalid explicit damping")
        for field in (self.rv, self.rd, self.rt):
            rate = np.asarray(field, dtype=float)
            if rate.shape != (self.K,) or np.any(~np.isfinite(rate)) or np.any(rate < 0):
                raise ValueError("explicit per-layer rates must match user sigma order")
        return (
            DenseSphere(self.degree, self.nlat, self.nlon, radius=RADIUS),
            SigmaColumn(self.sigma, self.half, scheme=self.scheme, r_gas=R_GAS),
        )

    def damping(self):
        return Damping(
            self.rv,
            self.rd,
            self.rt,
            self.pi_damping,
            self.hdiff_efold_sec,
            self.hdiff_order,
            self.momentum_mode,
        )

    def native_kwargs(self):
        # All options explicit: Python does not expose every effective scalar
        # coefficient as a public attribute after construction.
        self.geometry()  # validate before creation
        return dict(
            truncation=self.degree,
            nlev=self.K,
            nlat=self.nlat,
            nlon=self.nlon,
            sigma=np.array(self.sigma),
            sigma_half=np.array(self.half),
            vertical_scheme=self.scheme,
            rayleigh_vor=np.array(self.rv),
            rayleigh_div=np.array(self.rd),
            newtonian_T=np.array(self.rt),
            pi_damping=self.pi_damping,
            hdiff_order=self.hdiff_order,
            hdiff_efold_sec=self.hdiff_efold_sec,
            hdiff_momentum_mode=self.momentum_mode,
            num_threads=1,
        )


def checked_state(state, K, nm):
    if any(np.shape(v) != (K, nm) for v in (state.vor, state.div, state.temp)) or np.shape(
        state.pi
    ) != (nm,):
        raise ValueError("invalid state shape for public flat packing")
    if np.any(state.vor[:, 0] != 0) or np.any(state.div[:, 0] != 0):
        raise ValueError("state is outside the physical spherical wind subspace")
    v = state.pack()
    if not np.all(np.isfinite(v)):
        raise ValueError("non-finite state vector")
    return np.ascontiguousarray(v, dtype=np.float64)


def input_grids(state, sph, K):
    """Independent synthesis of an *absolute* basic state in physical SI units."""
    checked_state(state, K, sph.nmodes)
    u, v = sph.velocity(state.vor, state.div)
    shape = (K, sph.nlat, sph.nlon)
    T = sph.synth(state.temp)
    ps = P_REF * np.exp(sph.synth(state.pi))
    if (
        np.any(T <= 0)
        or np.any(ps < 1.0)
        or not np.all(np.isfinite(T))
        or not np.all(np.isfinite(ps))
    ):
        raise ValueError("ordinary positive absolute atmospheric T and ps>=1Pa required")
    return {
        "u": u.reshape(shape),
        "v": v.reshape(shape),
        "T": T.reshape(shape),
        "ps": ps.reshape(shape[1:]),
    }


def rms_grid(x, weights):
    a = np.asarray(x, dtype=float)
    # Max scaled prior to squaring; broadcasting over levels.
    scale = np.max(np.abs(a), axis=-1)
    scaled = np.divide(a, scale[..., None], out=np.zeros_like(a), where=scale[..., None] != 0)
    return scale * np.sqrt(np.sum(scaled * scaled * weights, axis=-1))


def assert_geometry(model, cfg, sph, col):
    # Only public metadata, never model.hydro_G/model.omega_W.
    for k, v in dict(
        truncation=cfg.degree,
        nlat=cfg.nlat,
        nlon=cfg.nlon,
        nlev=cfg.K,
        nmodes=sph.nmodes,
        state_size=(3 * cfg.K + 1) * sph.nmodes,
    ).items():
        if getattr(model, k) != v:
            raise ValueError(f"native metadata mismatch at {k}")
    np.testing.assert_allclose(np.sin(np.deg2rad(model.lat)), sph.mu, rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.deg2rad(model.lon), sph.lon, rtol=0, atol=1e-13)
    np.testing.assert_allclose(model.gauss_weights, sph.lat_weights, rtol=1e-12, atol=2e-15)
    np.testing.assert_array_equal(model.sigma, np.asarray(cfg.sigma))
    np.testing.assert_array_equal(model.sigma_half, np.asarray(cfg.half))
    np.testing.assert_allclose(model.dsigma, col.from_tb(col.ds), rtol=1e-14, atol=0)
    if (
        int(model.vertical_scheme) != (0 if cfg.scheme == "simmons_burridge" else 1)
        or int(model.hdiff_momentum_mode) != (0 if cfg.momentum_mode == "shifted" else 1)
        or float(model.hdiff_efold_sec) != cfg.hdiff_efold_sec
    ):
        raise ValueError("native scheme / momentum diffusion / efold mismatch")
    profiles = model.get_damping_profiles()
    for key, expected in zip(  # noqa: B905
        ("rayleigh_vor", "rayleigh_div", "newtonian_T"), (cfg.rv, cfg.rd, cfg.rt)
    ):
        np.testing.assert_array_equal(profiles[key], np.asarray(expected))


def assert_basis_against_public_transforms(model, sph):
    """Future tiny entry check; outputs are assertions only, never oracle data.

    Test every low-T scalar column, including imaginary sign and normalization.
    Run after freezing a reviewed native library; not run by preparation tests.
    """
    expected_shape = (sph.nlat, sph.nlon)
    errors = []
    for idx in range(sph.nmodes):
        c = np.zeros(sph.nmodes)
        c[idx] = 1
        truth = sph.S[:, idx].reshape(expected_shape)
        got = np.asarray(model.spec_to_grid_2d(c))
        np.testing.assert_allclose(got, truth, rtol=3e-12, atol=3e-12)
        recovered = np.asarray(model.grid_to_spec_2d(truth))
        np.testing.assert_allclose(recovered, c, rtol=3e-12, atol=3e-12)
        errors.append(float(np.max(np.abs(got - truth))))
    # Vector boundary identities: pure vortical/irrotational m0, m1 real/imag.
    # Uses the independent vector inversion as expected, never vice versa.
    K = model.nlev
    for idx in (sph.idx(0, 1), sph.idx(1, 1), sph.idx(1, 1, True)):
        for kind in ("vor", "div"):
            z = np.zeros((K, sph.nmodes))
            d = z.copy()
            (z if kind == "vor" else d)[:, idx] = 1e-6
            u, v = sph.velocity(z, d)
            u = u.reshape((K, *expected_shape))
            v = v.reshape((K, *expected_shape))
            nu, nv = model.vordiv_to_uv(z, d)
            np.testing.assert_allclose(nu, u, rtol=3e-12, atol=3e-12)
            np.testing.assert_allclose(nv, v, rtol=3e-12, atol=3e-12)
            nz, nd = model.uv_to_vordiv(u, v)
            np.testing.assert_allclose(nz, z, rtol=3e-12, atol=3e-18)
            np.testing.assert_allclose(nd, d, rtol=3e-12, atol=3e-18)
    return max(errors)


def capture_effective_base(model, cfg, sph, col):
    """Read back actual effective base, recover it with independent analysis.

    Reject *material* out-of-truncation power; raw arbitrary-grid states are
    not the same nonlinear spectral B. Preserve a quantified projection
    mismatch (RMS and maximum absolute SI units), not a silent repair.
    """
    assert_geometry(model, cfg, sph, col)
    b = model.get_basic_state()
    kh = (cfg.K, sph.nlat, sph.nlon)
    ph = kh[1:]
    fields = {k: np.array(b[k], dtype=float, copy=True) for k in ("u", "v", "T", "ps")}
    for k, x in fields.items():
        if x.shape != (ph if k == "ps" else kh) or not np.all(np.isfinite(x)):
            raise ValueError(f"invalid effective {k}")
    # Intentional ordinary-atmosphere scope: native legacy raw projection
    # clamps ps below 1 Pa before log; never compare that to log(actual ps).
    if np.any(fields["ps"] < 1.0) or np.any(fields["T"] <= 0):
        raise ValueError("effective base outside ordinary positive atmosphere")
    u, v, T = (fields[k].reshape(cfg.K, sph.ngrid) for k in ("u", "v", "T"))
    pi = np.log(fields["ps"].reshape(sph.ngrid)) - math.log(P_REF)
    z, d = sph.curl(u, v), sph.divergence(u, v)
    # Mean of a smooth vector curl/div is identically zero. Unlike a user
    # supplied vor/div field this does not change an independent input.
    z[:, 0] = 0.0
    d[:, 0] = 0.0
    base = State(z, d, sph.project(T), sph.project(pi))
    bu, bv = sph.velocity(z, d)
    projections = {"u": bu, "v": bv, "T": sph.synth(base.temp), "pi": sph.synth(base.pi)}
    # These are small base-reconstruction bounds, not derivative acceptance
    # tolerances. Use absolute physical scale for zero features and relative
    # RMS AND Linf for nonzero features, at every layer.
    absolute = {"u": 1e-10, "v": 1e-10, "T": 1e-9, "pi": 1e-12}
    metrics = {}
    for k, field in dict(u=u, v=v, T=T, pi=pi).items():
        e = projections[k] - field
        a, r = rms_grid(e, sph.weight), rms_grid(field, sph.weight)
        mx = np.max(np.abs(e), axis=-1)
        mx0 = np.max(np.abs(field), axis=-1)
        metrics[k] = dict(
            rms_abs=np.asarray(a).tolist(),
            linf_abs=np.asarray(mx).tolist(),
            rms_base=np.asarray(r).tolist(),
        )
        if np.any(a > absolute[k] + 2e-11 * r) or np.any(mx > absolute[k] + 2e-11 * mx0):
            raise ValueError(f"effective {k} not representable at target truncation; {metrics[k]}")
    # T_star is the area mean of the EFFECTIVE absolute base, fixed once
    # for +epsilon and -epsilon. Never recompute from either perturbed state.
    T_star = T @ sph.weight
    reference = DrySigmaReference(
        sph, col, omega=OMEGA, cp=CP, T_star=T_star, T_target=T_star, damping=cfg.damping()
    )
    return base, reference, metrics


def configure_case(model, cfg, base, *, path):
    """Future entry: use a fresh explicitly configured model for each case.

    path: rest (fast spectral) / projected (general) / representable_raw.
    Only an independent synthetic B may be passed here. Does not evaluate L.
    """
    sph, col = cfg.geometry()
    assert_geometry(model, cfg, sph, col)
    g = input_grids(base, sph, cfg.K)
    if path == "rest":
        if (
            np.any(base.vor != 0)
            or np.any(base.div != 0)
            or np.any(base.temp[:, 1:] != 0)
            or np.any(base.pi[1:] != 0)
        ):
            raise ValueError("rest route requires horizontally uniform, windless B")
        model.set_basic_state_rest(base.temp[:, 0], float(g["ps"][0, 0]))
    elif path in ("projected", "representable_raw"):
        model.set_basic_state(**g, spectral_truncate=(path == "projected"))
    else:
        raise ValueError("unknown base construction path")
    return capture_effective_base(model, cfg, sph, col)


def synthetic_base(cfg, kind):
    sph, col = cfg.geometry()  # noqa: RUF059
    s = State.zeros(cfg.K, sph.nmodes)
    sigma = np.asarray(cfg.sigma)
    s.temp[:, 0] = 260.0 if kind == "rest_iso" else 220.0 + 65.0 * sigma
    s.pi[0] = math.log(101325.0 / P_REF)
    if kind in ("rest_iso", "rest_strat"):
        return s
    if kind not in ("zonal", "asymmetric"):
        raise ValueError("unknown synthetic B")
    s.vor[:, sph.idx(0, 1)] = (1.5 + 1.5 * sigma) * 1e-6
    if cfg.degree >= 2:
        s.vor[:, sph.idx(0, 2)] = 0.4e-6 * (1.0 - sigma)
        s.temp[:, sph.idx(0, 2)] = -4.0 * sigma
    s.temp[:, sph.idx(0, 1)] = 3.0 + 2.0 * sigma
    s.pi[sph.idx(0, 1)] = 0.025
    if kind == "asymmetric":
        # Divergent winds, horizontal pressure/temperature gradients and
        # vertical shear make base sigma velocity, omega/p and cubic terms nonzero.
        s.div[:, sph.idx(1, 1)] = (0.3 + 0.8 * sigma) * 1e-6
        s.vor[:, sph.idx(1, 1, True)] = (0.8 - 0.4 * sigma) * 1e-6
        if cfg.degree >= 2:
            s.temp[:, sph.idx(1, 2, True)] = 2.0 + 2.0 * sigma
        s.pi[sph.idx(1, 1, True)] = -0.013
    return s


def direction(cfg, field, seed=1031):
    """SI-scaled deterministic, low-T perturbation, not sampled from L."""
    sph, _ = cfg.geometry()
    rng = np.random.default_rng(seed)
    result = State.zeros(cfg.K, sph.nmodes)
    # Vorticity/divergence coefficients scale with sqrt(n(n+1))/a;
    # ensure total perturbation wind O(1 m/s), not O(number of modes).
    invdim = 1.0 / math.sqrt(sph.nmodes)
    kappa_n = np.sqrt(sph.mode_n * (sph.mode_n + 1.0)) / RADIUS
    for key in ("vor", "div", "temp", "pi"):
        if field not in (key, "mixed", "pi_mean"):
            continue
        a = getattr(result, key)
        if field == "pi_mean":
            if key == "pi":
                a[0] = 1e-3
        elif key in ("vor", "div"):
            a[:] = rng.uniform(-1, 1, a.shape) * invdim * kappa_n
        else:
            a[:] = rng.uniform(-1, 1, a.shape) * invdim * (1.0 if key == "temp" else 1e-3)
    if field not in ("vor", "div", "temp", "pi", "mixed", "pi_mean"):
        raise ValueError("unknown perturbation direction")
    checked_state(result, cfg.K, sph.nmodes)
    return result


def native_physical_action(model, cfg, h):
    """Ready for the post-freeze run only: no forcing, no Krylov, no pin."""
    nm = (cfg.degree + 1) ** 2
    p = checked_state(h, cfg.K, nm)
    y = np.asarray(model.apply_operator(p), dtype=float)
    if y.shape != p.shape or not np.all(np.isfinite(y)):
        raise FloatingPointError("invalid native physical linear action")
    return State.unpack(y, cfg.K, nm)


def central_tangent(ref, B, h, epsilon):
    """Independent F on both sides; native action never enters this function."""
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite")
    K, nm = ref.column.nlev, ref.sphere.nmodes
    b = checked_state(B, K, nm)
    d = checked_state(h, K, nm)
    plus = ref.tendency(State.unpack(b + epsilon * d, K, nm), diagnostics=False)
    minus = ref.tendency(State.unpack(b - epsilon * d, K, nm), diagnostics=False)
    total = State.unpack((plus.total.pack() - minus.total.pack()) / (2 * epsilon), K, nm)
    # This diagnostic differs in rounding from differencing total F; the
    # primary comparison is total. It isolates a bad physical contribution
    # without asking production for private term buffers.
    terms = {
        k: State.unpack((v.pack() - minus.terms[k].pack()) / (2 * epsilon), K, nm)
        for k, v in plus.terms.items()
    }
    return total, terms


def field_metrics(ref, truth, check, floors: Mapping[str, float]):
    """Per-variable area × layer RMS and grid Linf in physical SI units.

    No aggregate raw Euclidean norm across unlike units. Absolute near-zero
    levels must satisfy a justified per-equation floor; no silent denominator
    replacement. Report relative metrics only where the reference is active.
    """
    n, K = ref.sphere.nmodes, ref.column.nlev
    checked_state(truth, K, n)
    checked_state(check, K, n)
    sph, col = ref.sphere, ref.column
    w_layer = col.from_tb(col.ds)

    def norm(a, field):
        g = sph.synth(a)
        per = rms_grid(g, sph.weight)
        if field == "pi":
            return float(per), float(np.max(np.abs(g)))
        scale = float(np.max(per))
        rms = scale * np.sqrt(np.sum(w_layer * (per / scale) ** 2)) if scale else 0.0
        return float(rms), float(np.max(np.abs(g)))

    result = {}
    for k in ("vor", "div", "temp", "pi"):
        floor = float(floors[k])
        if not math.isfinite(floor) or floor <= 0:
            raise ValueError("positive explicit floors required")
        a, b = getattr(truth, k), getattr(check, k)
        r, rm = norm(a, k)
        t, tm = norm(b, k)
        e, em = norm(b - a, k)
        result[k] = dict(
            reference_rms=r,
            check_rms=t,
            error_rms=e,
            relative_rms=e / r if r > floor else None,
            reference_linf=rm,
            check_linf=tm,
            error_linf=em,
            relative_linf=em / rm if rm > floor else None,
            absolute_floor=floor,
            near_zero_rms_pass=(e <= floor if r <= floor else None),
            near_zero_linf_pass=(em <= floor if rm <= floor else None),
        )
    return result
