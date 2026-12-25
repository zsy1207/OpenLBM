"""Independent nonlinear dry Arakawa-Suarez column and spherical tendencies.

The Exner half-level and hydrostatic formulas are described by Arakawa and
Suarez (1983), DOI 10.1175/1520-0493(1983)111<0034:VDOTPE>2.0.CO;2, and the
public DCPAM equations (3.57-3.77):
https://www.gfd-dennou.org/library/dcpam/dcpam5/dcpam5-20090405/doc/basic_equations/htm/node3.htm

Only independent dense harmonic reference operations are reused here. No
production matrices, transforms, linear derivatives, or legacy code.
"""

from __future__ import annotations

import numpy as np
from nonlinear_reference import DrySigmaReference, State


class ASColumn:
    """Dense Exner-coordinate operators, canonical top-to-bottom internally.

    The uppermost internal temperature face is centered, as explicitly
    selected by the historical AS option under validation. This is not a claim
    that the complete discrete legacy model uses only dry linear equations.
    """

    def __init__(self, sigma, half, r_gas=287.05, cp=1004.64):
        s = np.asarray(sigma, dtype=np.longdouble)
        h = np.asarray(half, dtype=np.longdouble)
        self.nlev = K = len(s)
        if not K or h.shape != (K + 1,):
            raise ValueError("explicit full and half layers required")
        self.reverse = bool(h[0] > h[-1])
        if self.reverse:
            s, h = s[::-1], h[::-1]
        if h[0] != 0 or h[-1] != 1 or not np.all((h[:-1] < s) & (s < h[1:])):
            raise ValueError("sigma interfaces must bracket full levels")
        ds = np.diff(h)
        self.ds = ds.astype(float)
        self.r_gas = r_gas
        kappa = np.longdouble(r_gas) / np.longdouble(cp)
        # Defining Exner powers, not production log-interval algorithm.
        ep = s**kappa
        eh = h**kappa
        a = (eh[1:] - ep) / ep
        b = (ep - eh[:-1]) / ep
        k_eff = (h[1:] * a + h[:-1] * b) / ds
        self.k_eff = k_eff.astype(float)
        self.pressure = (cp * k_eff).astype(float)
        G = np.zeros((K, K), dtype=np.longdouble)
        for p in range(K):
            G[p, p] = cp * a[p]
            G[p, p + 1 :] = cp * (a[p + 1 :] + b[p + 1 :])
        self.G = G.astype(float)
        self.C = ((G.T * ds[None, :]) / (cp * ds[:, None])).astype(float)
        self.W = self.C / float(kappa)
        faces = np.zeros((K + 1, K), dtype=np.longdouble)
        weights = np.zeros_like(faces)
        for i in range(1, K):
            faces[i] = ds * (h[i] - (np.arange(K) < i))
            weights[i, i - 1] = a[i - 1] / (1 - ep[i - 1] / ep[i])
            weights[i, i] = b[i] / (ep[i] / ep[i - 1] - 1)
        if K > 1:
            weights[1, :2] = 0.5
        self.faces = faces.astype(float)
        self.weights = weights.astype(float)
        if not all(np.isfinite(x).all() for x in (self.G, self.C, self.k_eff, self.weights)):
            raise FloatingPointError("unrepresentable independent AS coefficients")

    def to_tb(self, x):
        a = np.asarray(x)
        return a[::-1] if self.reverse else a

    def from_tb(self, x):
        return self.to_tb(x)

    def mass(self, D, A):
        M = D + A
        return self.ds @ M, self.faces @ M, self.k_eff[:, None] * A - self.C @ M

    def advect(self, x, flux, *, temperature=False):
        if temperature:
            face_value = self.weights @ x
            jumps_down = face_value[1:-1] - x[:-1]
            jumps_up = x[1:] - face_value[1:-1]
        else:
            jumps_down = jumps_up = 0.5 * (x[1:] - x[:-1])
        out = np.zeros_like(x)
        out[:-1] += flux[1:-1] * jumps_down / self.ds[:-1, None]
        out[1:] += flux[1:-1] * jumps_up / self.ds[1:, None]
        return out


class ASReference(DrySigmaReference):
    """Nonlinear dry equations for central-difference testing only.

    The term split uses actual complete nonlinear horizontal products, not
    the production reference-temperature split. The exact derivative is the
    same when the fixed reference temperature is added and subtracted.
    """

    def __init__(self, *args, raw_residual=None, **kwargs):
        super().__init__(*args, **kwargs)
        # For a representable spectral perturbation around a non-bandlimited
        # raw base, retain the fixed grid-only velocity and T residuals. Curl,
        # divergence and pressure gradients still use the independent target
        # truncation, as in a discrete spectral/grid hybrid base.
        self.raw_residual = raw_residual

    def nonlinear(self, state, *, return_cubic_terms=False):
        s, c = self.sphere, self.column
        z, d, temp = (c.to_tb(x) for x in (state.vor, state.div, state.temp))
        u, v = s.velocity(z, d)
        zg, dg, T = s.synth(z), s.synth(d), s.synth(temp)
        if self.raw_residual is not None:
            du, dv, dT = self.raw_residual
            u = u + du
            v = v + dv
            T = T + dT
        pix, piy = s.grad(state.pi)
        A = u * pix + v * piy
        S, flux, compression = c.mass(dg, A)
        av_u, av_v = (c.advect(x, flux) for x in (u, v))
        vertical_T = -c.advect(T, flux, temperature=True)
        adiabatic_T = T * compression
        eta = zg + 2 * self.omega * s.lat_mu
        Fu = eta * v - c.pressure[:, None] * T * pix
        Fv = -eta * u - c.pressure[:, None] * T * piy
        phi_ke = c.G @ T + 0.5 * (u * u + v * v)
        horizontal_T = -s.divergence(u * T, v * T) + s.project(T * dg)
        rv, rd, rt, rp = self._rates()
        stationary_temp = temp.copy()
        stationary_temp[:, 0] -= self.T_target
        base_part = State(
            c.from_tb(s.curl(Fu, Fv) - rv * z),
            c.from_tb(s.divergence(Fu, Fv) - s.lap * s.project(phi_ke) - rd * d),
            c.from_tb(horizontal_T - rt * stationary_temp),
            -s.project(S) - rp * state.pi,
        )
        # Only these three terms have degree three along a straight state
        # direction. Keeping them separate makes order checks resolvable.
        cubic_part = State(
            c.from_tb(s.curl(-av_u, -av_v)),
            c.from_tb(s.divergence(-av_u, -av_v)),
            c.from_tb(s.project(vertical_T + adiabatic_T)),
            np.zeros_like(state.pi),
        )
        total, cubic = base_part.pack() + cubic_part.pack(), cubic_part.pack()
        if return_cubic_terms:
            zeros = np.zeros((c.nlev, s.nmodes))
            momentum = State(cubic_part.vor, cubic_part.div, zeros, np.zeros_like(state.pi))
            vertical = State(
                zeros, zeros, c.from_tb(s.project(vertical_T)), np.zeros_like(state.pi)
            )
            adiabatic = State(
                zeros, zeros, c.from_tb(s.project(adiabatic_T)), np.zeros_like(state.pi)
            )
            return total, cubic, (momentum.pack(), vertical.pack(), adiabatic.pack())
        return total, cubic

    def cubic_coefficient(self, h):
        s, c = self.sphere, self.column
        z, d, temp = (c.to_tb(x) for x in (h.vor, h.div, h.temp))
        u, v = s.velocity(z, d)
        pix, piy = s.grad(h.pi)
        T = s.synth(temp)
        ahh = u * pix + v * piy
        _, flux, compression = c.mass(np.zeros_like(ahh), ahh)
        U, V = (-c.advect(x, flux) for x in (u, v))
        return State(
            c.from_tb(s.curl(U, V)),
            c.from_tb(s.divergence(U, V)),
            c.from_tb(s.project(T * compression - c.advect(T, flux, temperature=True))),
            np.zeros_like(h.pi),
        ).pack()
