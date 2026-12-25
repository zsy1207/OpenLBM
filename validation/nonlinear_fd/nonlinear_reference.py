"""Standalone low-degree, dry hydrostatic sigma primitive-equation reference.

Preparation draft only. This module deliberately does not import OpenLBM or
read any production transform, grid, hydrostatic/omega matrix, or linear
operator. All input state is spectral with SI units; spherical harmonics and
vertical matrices are independently constructed from explicit parameters.
It is not an optimized solver or a model integration.
"""

from __future__ import annotations  # noqa: I001

from dataclasses import dataclass, field
import math
import numpy as np
from numpy.polynomial.legendre import Legendre, leggauss


class DenseSphere:
    """Real spectral storage m=0; then m>0 Re,Im pairs, n ascending.

    Basis has no Condon--Shortley phase and sphere-normalized complex
    harmonics. Real synthesis columns for m>0 are 2 Re(Y) and -2 Im(Y).
    Analysis uses their squared norms (1, 2 respectively). Vector analysis
    uses integration by parts, not numerical coordinate differencing.
    """

    def __init__(self, degree: int, nlat: int, nlon: int, radius: float = 6.371e6):
        if degree < 1 or nlat < 2 or nlat % 2 or nlon < 2 or radius <= 0:
            raise ValueError("positive degree/radius, even Gaussian nlat, positive nlon required")
        self.degree, self.nlat, self.nlon, self.radius = degree, nlat, nlon, radius
        mu, w = leggauss(nlat)
        lam = np.arange(nlon, dtype=float) * (2.0 * math.pi / nlon)
        self.mu, self.lat_weights, self.lon = mu, w, lam
        self.ngrid = nlat * nlon
        self.lat_mu = np.repeat(mu, nlon)
        self.weight = np.repeat(w / (2.0 * nlon), nlon)
        self.nmodes = (degree + 1) ** 2
        self.mode_n = np.empty(self.nmodes, dtype=int)
        self.mode_m = np.empty(self.nmodes, dtype=int)
        self.normsq = np.empty(self.nmodes)
        self._index: dict[tuple[int, int], int] = {}
        S, Dx, Dy = [], [], []
        cosphi = np.sqrt(1.0 - mu * mu)
        # Explicit polynomial derivatives, independent of recurrence used in
        # production transform. Valid for low degree (the intended T3--T10).
        for m in range(degree + 1):
            e = np.exp(1j * m * lam)[None, :]
            for n in range(m, degree + 1):
                d0 = Legendre.basis(n).deriv(m)(mu)
                d1 = Legendre.basis(n).deriv(m + 1)(mu)
                norm = math.sqrt((2 * n + 1) * math.factorial(n - m) / math.factorial(n + m))
                p = norm * cosphi**m * d0
                dp = norm * cosphi**m * d1
                if m:
                    dp -= norm * m * mu * cosphi ** (m - 2) * d0
                Y = p[:, None] * e
                X = (1j * m * p / (radius * cosphi))[:, None] * e
                Z = (cosphi * dp / radius)[:, None] * e
                j = len(S)
                self._index[(m, n)] = j
                if m == 0:
                    S.append(Y.real.ravel())
                    Dx.append(X.real.ravel())
                    Dy.append(Z.real.ravel())
                    self.mode_n[j], self.mode_m[j], self.normsq[j] = n, 0, 1.0
                else:
                    S.extend((2 * Y.real.ravel(), -2 * Y.imag.ravel()))
                    Dx.extend((2 * X.real.ravel(), -2 * X.imag.ravel()))
                    Dy.extend((2 * Z.real.ravel(), -2 * Z.imag.ravel()))
                    self.mode_n[j : j + 2] = n
                    self.mode_m[j : j + 2] = m
                    self.normsq[j : j + 2] = 2.0
        self.S = np.stack(S, axis=1)
        self.Dx, self.Dy = np.stack(Dx, axis=1), np.stack(Dy, axis=1)
        self.analysis = self.weight[:, None] * self.S / self.normsq
        self.wx = self.weight[:, None] * self.Dx / self.normsq
        self.wy = self.weight[:, None] * self.Dy / self.normsq
        self.lap = -self.mode_n * (self.mode_n + 1.0) / radius**2
        self.inv_lap = np.zeros_like(self.lap)
        self.inv_lap[1:] = 1.0 / self.lap[1:]

    def idx(self, m: int, n: int, imaginary: bool = False) -> int:
        if imaginary and m == 0:
            raise ValueError("m=0 has no imaginary coefficient")
        return self._index[(m, n)] + int(imaginary)

    def synth(self, field: np.ndarray) -> np.ndarray:
        return np.asarray(field) @ self.S.T

    def project(self, grid: np.ndarray) -> np.ndarray:
        return np.asarray(grid) @ self.analysis

    def grad(self, field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f = np.asarray(field)
        return f @ self.Dx.T, f @ self.Dy.T

    def divergence(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return -(np.asarray(u) @ self.wx + np.asarray(v) @ self.wy)

    def curl(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.asarray(u) @ self.wy - np.asarray(v) @ self.wx

    def velocity(self, vor: np.ndarray, div: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        psi_x, psi_y = self.grad(vor * self.inv_lap)
        chi_x, chi_y = self.grad(div * self.inv_lap)
        return chi_x - psi_y, chi_y + psi_x

    def scalar_rms(self, field: np.ndarray) -> np.ndarray:
        return np.sqrt(np.sum(self.normsq * np.asarray(field) ** 2, axis=-1))


def _log_ratio(hi: np.longdouble, lo: np.longdouble) -> np.longdouble:
    """log(hi/lo), without materializing an overflowing ratio."""
    delta = hi - lo
    with np.errstate(over="ignore"):
        x = delta / lo
    return np.log1p(x) if np.isfinite(x) else np.log(hi) - np.log(lo)


class SigmaColumn:
    """Explicit half/full sigma coordinates in either monotonic user order.

    Internally canonical top-to-bottom order. G and W are dense independent
    reference matrices; scaled interface coefficients formed ratio-first
    retain representable results even when ds*D is below the double range.
    """

    def __init__(self, sigma, sigma_half, *, scheme="simmons_burridge", r_gas=287.05):
        s = np.asarray(sigma, dtype=float)
        h = np.asarray(sigma_half, dtype=float)
        if s.ndim != 1 or h.shape != (s.size + 1,) or not s.size:
            raise ValueError("full and half levels must be explicit 1D arrays")
        if not np.all(np.isfinite(s)) or not np.all(np.isfinite(h)):
            raise ValueError("non-finite vertical coordinate")
        reverse = bool(h[0] > h[-1])
        self.reverse = reverse
        self.sigma_user = s.copy()
        self.half_user = h.copy()
        self.sigma = s[::-1].copy() if reverse else s.copy()
        self.h = h[::-1].copy() if reverse else h.copy()
        self.nlev = self.sigma.size
        if (
            self.h[0] != 0
            or self.h[-1] != 1
            or np.any(np.diff(self.h) <= 0)
            or np.any(self.sigma <= self.h[:-1])
            or np.any(self.sigma >= self.h[1:])
        ):
            raise ValueError("interfaces span [0,1], increase, and bracket every full level")
        if scheme not in ("simmons_burridge", "legacy_midpoint"):
            raise ValueError("unknown vertical scheme")
        self.scheme, self.r_gas = scheme, float(r_gas)
        if not math.isfinite(self.r_gas) or self.r_gas <= 0:
            raise ValueError("r_gas must be finite and positive")
        hh = self.h.astype(np.longdouble)
        ss = self.sigma.astype(np.longdouble)
        ds = np.diff(hh)
        alpha = np.empty(self.nlev, dtype=np.longdouble)
        ell = np.zeros_like(alpha)
        # Use the defining integral for the cancellation-prone thin SB
        # coefficient; for ordinary thick layers use its closed form.
        q, w = leggauss(24)
        tq, tw = (q.astype(np.longdouble) + 1) / 2, w.astype(np.longdouble) / 2
        for p in range(self.nlev):
            lo, hi, d = hh[p], hh[p + 1], ds[p]
            if p:
                ell[p] = _log_ratio(hi, lo)
            if scheme == "legacy_midpoint":
                alpha[p] = _log_ratio(hi, ss[p])
            elif p == 0:
                alpha[p] = np.log(np.longdouble(2))
            else:
                with np.errstate(over="ignore"):
                    x = d / lo
                if x <= 0.1:
                    alpha[p] = np.sum(tw * (x * tq) / (1 + x * tq))
                else:
                    alpha[p] = 1 - (lo / d) * ell[p]
        self.ds = ds.astype(float)
        self.alpha, self.ell = alpha.astype(float), ell.astype(float)
        K = self.nlev
        G = np.zeros((K, K), dtype=np.longdouble)
        W = np.zeros((K, K), dtype=np.longdouble)
        for p in range(K):
            for q2 in range(p, K):
                c = alpha[p] if p == q2 else ell[q2]
                G[p, q2] = self.r_gas * c
                W[q2, p] = c * (ds[p] / ds[q2])
        self.G, self.W = G.astype(float), W.astype(float)
        # Diagnostic half-level dot_sigma and direct coefficients for
        # dot_sigma_face / ds[p], avoiding a tiny mass flux intermediate.
        face = np.zeros((K + 1, K), dtype=np.longdouble)
        face_scaled = np.zeros((K, 2, K), dtype=np.longdouble)
        for i in range(1, K):
            face[i, :] = ds * (hh[i] - (np.arange(K) < i))
        for p in range(K):
            for side, i in enumerate((p, p + 1)):
                if not 0 < i < K:
                    continue
                for q2 in range(K):
                    if q2 < i:
                        face_scaled[p, side, q2] = (ds[q2] / ds[p]) * (hh[i] - 1)
                    else:
                        face_scaled[p, side, q2] = (hh[i] / ds[p]) * ds[q2]
        self.face = face.astype(float)
        self.face_scaled = face_scaled.astype(float)
        if not all(np.all(np.isfinite(a)) for a in (self.G, self.W, self.face, self.face_scaled)):
            raise FloatingPointError("unrepresentable vertical reference coefficient")

    def to_tb(self, a):
        x = np.asarray(a)
        return x[::-1] if self.reverse else x

    def from_tb(self, a):
        return self.to_tb(a)

    def mass_diagnostics(self, divergence, pressure_advection):
        """Canonical-grid M, column, actual half flux, scaled face flux, omega/p."""
        M = divergence + pressure_advection
        column = self.ds @ M
        sigma_dot = self.face @ M
        # contraction over source layers, resulting [K,2,horizontal grid]
        scaled = np.einsum("psq,qg->psg", self.face_scaled, M)
        omega_over_p = pressure_advection - self.W @ M
        return M, column, sigma_dot, scaled, omega_over_p

    def vertical_advection(self, x, scaled):
        """Canonical field, positive sigma velocity downward, return +dot_sigma*d_sigma x."""
        adv = np.zeros_like(x)
        adv[:-1] += 0.5 * scaled[:-1, 1] * (x[1:] - x[:-1])
        adv[1:] += 0.5 * scaled[1:, 0] * (x[1:] - x[:-1])
        return adv


@dataclass(frozen=True)
class State:
    """User level order: ζ,D,T [K,nmodes], π [nmodes]."""

    vor: np.ndarray
    div: np.ndarray
    temp: np.ndarray
    pi: np.ndarray

    @classmethod
    def zeros(cls, K, nm):
        return cls(np.zeros((K, nm)), np.zeros((K, nm)), np.zeros((K, nm)), np.zeros(nm))

    @classmethod
    def unpack(cls, packed, K, nm):
        a = np.asarray(packed, dtype=float)
        if a.shape != ((3 * K + 1) * nm,):
            raise ValueError("invalid packed shape")
        b = a.reshape(3 * K + 1, nm)
        return cls(b[:K].copy(), b[K : 2 * K].copy(), b[2 * K : 3 * K].copy(), b[-1].copy())

    def pack(self):
        return np.concatenate(
            (self.vor.ravel(), self.div.ravel(), self.temp.ravel(), self.pi.ravel())
        )


@dataclass(frozen=True)
class Damping:
    rayleigh_vor: float | np.ndarray = 0.0
    rayleigh_div: float | np.ndarray = 0.0
    newtonian_T: float | np.ndarray = 0.0
    pi_damping: float = 0.0
    hdiff_efold_sec: float = 0.0
    hdiff_order: int = 2
    momentum_mode: str = "shifted"


@dataclass
class Tendency:
    total: State
    terms: dict[str, State]
    diagnostics: dict[str, np.ndarray] = field(default_factory=dict)


class DrySigmaReference:
    """Full nonlinear equations on a fixed independent low-degree geometry.

    No production linear operator, transforms, matrices, solver, or forcing
    conversion. The fixed split/reference temperature is not recomputed as
    state is perturbed. Damping is optional; additive fixed forcing omitted
    because its derivative is zero.
    """

    def __init__(
        self,
        sphere: DenseSphere,
        column: SigmaColumn,
        *,
        omega=7.292115e-5,
        cp=1004.64,
        T_star=None,
        T_target=None,
        damping=None,
    ):
        self.sphere, self.column = sphere, column
        self.omega, self.cp = float(omega), float(cp)
        if not math.isfinite(self.omega) or not math.isfinite(self.cp) or self.cp <= 0:
            raise ValueError("non-finite or invalid physical constants")
        K = column.nlev
        self.T_star = column.to_tb(np.broadcast_to(0.0 if T_star is None else T_star, (K,))).copy()
        self.T_target = (
            self.T_star.copy()
            if T_target is None
            else column.to_tb(np.broadcast_to(T_target, (K,))).copy()
        )
        if not np.all(np.isfinite(self.T_star)) or not np.all(np.isfinite(self.T_target)):
            raise ValueError("invalid fixed temperature profiles")
        self.damping = Damping() if damping is None else damping

    def _rates(self):
        d, K = self.damping, self.column.nlev

        def layer_rate(v):
            a = self.column.to_tb(np.broadcast_to(v, (K,))).astype(float)
            if np.any(~np.isfinite(a)) or np.any(a < 0):
                raise ValueError("invalid damping")
            return a[:, None]

        p = int(d.hdiff_order)
        hd_T = np.zeros(self.sphere.nmodes)
        hd_M = hd_T.copy()
        if d.hdiff_efold_sec > 0 and p >= 1:
            n, T = self.sphere.mode_n, self.sphere.degree
            ratio = n * (n + 1.0) / (T * (T + 1.0))
            hd_T = ratio**p / d.hdiff_efold_sec
            if d.momentum_mode == "legacy":
                hd_M = hd_T.copy()
            elif d.momentum_mode == "shifted":
                if T >= 2:
                    a1 = (2.0 / (T * (T + 1.0))) ** p
                    hd_M[n >= 2] = ((ratio[n >= 2] ** p - a1) / (1 - a1)) / d.hdiff_efold_sec
            else:
                raise ValueError("unknown momentum hyperdiffusion mode")
        if not np.isfinite(d.pi_damping) or d.pi_damping < 0:
            raise ValueError("invalid pressure damping")
        return (
            layer_rate(d.rayleigh_vor) + hd_M,
            layer_rate(d.rayleigh_div) + hd_M,
            layer_rate(d.newtonian_T) + hd_T,
            d.pi_damping,
        )

    def tendency(self, state: State, *, diagnostics=True) -> Tendency:
        sph, col = self.sphere, self.column
        K, nm = col.nlev, sph.nmodes
        vor, div, T = (
            col.to_tb(np.asarray(v, dtype=float)) for v in (state.vor, state.div, state.temp)
        )
        pi = np.asarray(state.pi, dtype=float)
        if any(x.shape != (K, nm) for x in (vor, div, T)) or pi.shape != (nm,):
            raise ValueError("state dimensions do not match geometry")
        if not all(np.all(np.isfinite(x)) for x in (vor, div, T, pi)):
            raise ValueError("non-finite input state")
        if np.any(vor[:, 0] != 0.0) or np.any(div[:, 0] != 0.0):
            raise ValueError("global mean vorticity/divergence are not physical wind modes")
        R = col.r_gas
        kappa = R / self.cp
        u, v = sph.velocity(vor, div)
        zg, dg, Tg = sph.synth(vor), sph.synth(div), sph.synth(T)
        pig = sph.synth(pi)
        pix, piy = sph.grad(pi)
        A = u * pix + v * piy
        M, S, sigma_dot, face_scaled, wp = col.mass_diagnostics(dg, A)
        theta = Tg - self.T_star[:, None]
        eta = zg + 2 * self.omega * sph.lat_mu
        adv_u, adv_v, adv_T = (col.vertical_advection(g, face_scaled) for g in (u, v, Tg))
        phi = col.G @ Tg
        ke = 0.5 * (u * u + v * v)
        terms = {}

        def term(name, vor=None, div=None, temp=None, pi=None):
            z = np.zeros((K, nm))
            terms[name] = State(
                col.from_tb(z.copy() if vor is None else np.asarray(vor)),
                col.from_tb(z.copy() if div is None else np.asarray(div)),
                col.from_tb(z.copy() if temp is None else np.asarray(temp)),
                np.zeros(nm) if pi is None else np.asarray(pi),
            )

        def momentum(name, a, b):
            term(name, sph.curl(a, b), sph.divergence(a, b))

        def minus_laplacian(name, scalar):
            term(name, div=-sph.lap * sph.project(scalar))

        momentum("absolute_vorticity", eta * v, -eta * u)
        momentum("vertical_momentum_advection", -adv_u, -adv_v)
        momentum("pressure_departure", -R * theta * pix, -R * theta * piy)
        minus_laplacian("kinetic_energy", ke)
        minus_laplacian("hydrostatic_geopotential", phi)
        minus_laplacian("pressure_reference", R * self.T_star[:, None] * pig)
        term(
            "horizontal_temperature",
            temp=-sph.divergence(u * theta, v * theta) + sph.project(theta * dg),
        )
        term("vertical_temperature", temp=-sph.project(adv_T))
        term("adiabatic_temperature", temp=sph.project(kappa * Tg * wp))
        term("column_mass", pi=-sph.project(S))
        rv, rd, rt, rp = self._rates()
        target = np.zeros_like(T)
        target[:, 0] = self.T_target
        term("linear_damping", vor=-rv * vor, div=-rd * div, temp=-rt * (T - target), pi=-rp * pi)
        packed = np.sum(np.stack([v.pack() for v in terms.values()]), axis=0)
        if not np.all(np.isfinite(packed)):
            raise FloatingPointError("reference tendency not representable in float64")
        d = {}
        if diagnostics:
            d = {
                "column_mass": S,
                "half_sigma_dot_tb": sigma_dot,
                "scaled_face_sigma_dot_tb": face_scaled,
                "M_tb": M,
                "omega_over_p_tb": wp,
                "Phi_tb": phi,
                "u_tb": u,
                "v_tb": v,
            }
        return Tendency(State.unpack(packed, K, nm), terms, d)
