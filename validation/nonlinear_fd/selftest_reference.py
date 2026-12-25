"""Light self-tests of the standalone draft, no OpenLBM import or external I/O."""

import math  # noqa: I001
import numpy as np
from nonlinear_reference import DenseSphere, SigmaColumn, DrySigmaReference, Damping, State


def close(a, b, **kw):
    np.testing.assert_allclose(a, b, **kw)


def test_basis():
    s = DenseSphere(7, 16, 32)
    rng = np.random.default_rng(31)
    a = rng.normal(size=s.nmodes)
    close(s.project(s.synth(a)), a, atol=2e-14, rtol=2e-14)
    close(np.sum(s.weight * s.synth(a) ** 2), np.sum(s.normsq * a * a), rtol=2e-14)
    close(s.S[:, s.idx(0, 0)], 1.0, atol=0.0)
    close(s.S[:, s.idx(0, 1)], math.sqrt(3.0) * s.lat_mu, atol=1e-15)
    co = np.sqrt(1 - s.lat_mu**2)
    lam = np.tile(s.lon, s.nlat)
    close(s.S[:, s.idx(1, 1)], math.sqrt(6.0) * co * np.cos(lam), atol=3e-15)
    close(s.S[:, s.idx(1, 1, True)], -math.sqrt(6.0) * co * np.sin(lam), atol=3e-15)
    u = 20.0 * co
    v = np.zeros_like(u)
    z = s.curl(u, v)
    D = s.divergence(u, v)
    close(s.synth(z), (40.0 / s.radius) * s.lat_mu, atol=1e-18, rtol=2e-13)
    close(D, 0.0, atol=1e-18)
    uu, vv = s.velocity(z, D)
    close(uu, u, atol=2e-12, rtol=2e-13)
    close(vv, v, atol=2e-12)
    print("basis: analytic signs + Parseval + roundtrip PASS")


def column(scheme="simmons_burridge", reverse=False):
    sigma = [0.08, 0.30, 0.64, 0.91]
    half = [0.0, 0.17, 0.45, 0.78, 1.0]
    if reverse:
        sigma, half = sigma[::-1], half[::-1]
    return SigmaColumn(sigma, half, scheme=scheme)


def test_vertical():
    for scheme in ("simmons_burridge", "legacy_midpoint"):
        for reverse in (False, True):
            c = column(scheme, reverse)
            close(np.sum(c.ds), 1.0, atol=1e-15)
            # Energy adjoint tested with two unrelated columns, not just symmetry.
            T = np.array([210.0, 235.0, 260.0, 285.0])
            D = np.array([1e-5, -2e-5, 1.4e-5, 0.5e-5])
            a = np.sum(c.ds * D * (c.G @ T))
            b = c.r_gas * np.sum(c.ds * T * (c.W @ D))
            close(a, b, rtol=2e-15, atol=1e-16)
            M, S, sd, scaled, omega = c.mass_diagnostics(D[:, None], np.zeros((4, 1)))
            close(sd[[0, -1]], 0.0, atol=0.0)
            close(np.diff(sd, axis=0), c.ds[:, None] * (S - M), atol=5e-21, rtol=2e-14)
            close(scaled[:, 0], sd[:-1] / c.ds[:, None], atol=5e-21, rtol=2e-14)
            close(scaled[:, 1], sd[1:] / c.ds[:, None], atol=5e-21, rtol=2e-14)
            _, _, uniform, _, _ = c.mass_diagnostics(np.full((4, 1), 2e-5), np.zeros((4, 1)))
            close(uniform, 0.0, atol=5e-21)
            close(omega, -c.W @ M, atol=1e-20)
            close(
                np.sum(c.W[1:], axis=1),
                1.0
                if scheme == "simmons_burridge"
                else c.alpha[1:] + c.ell[1:] * c.h[1:-1] / c.ds[1:],
                atol=2e-15,
            )
    print("vertical: two schemes/orientations + adjoint + mass/face identities PASS")


def test_rest_and_tiny():
    s = DenseSphere(3, 8, 16)
    c = column()
    K, nm = c.nlev, s.nmodes
    ref = DrySigmaReference(s, c, omega=0.0, T_star=np.full(K, 250.0))
    B = State.zeros(K, nm)
    B.temp[:, 0] = 250.0
    # Rest, isothermal, no forcing/damping.
    close(ref.tendency(B).total.pack(), 0.0, atol=5e-13)
    it = s.idx(0, 1)
    x = State.unpack(B.pack(), K, nm)
    x.temp[:, it] = np.linspace(0.01, 0.04, K)
    d = ref.tendency(x).total
    close(d.div[:, it], -s.lap[it] * (c.G @ x.temp[:, it]), rtol=2e-13, atol=1e-20)
    # Divergence-only: independent W product and mass, with constant temp.
    x = State.unpack(B.pack(), K, nm)
    x.div[:, it] = [1e-5, 2e-5, 3e-5, 4e-5]
    d = ref.tendency(x).total
    close(d.temp[:, it], -(c.r_gas / ref.cp) * 250.0 * (c.W @ x.div[:, it]), rtol=2e-13, atol=1e-20)
    close(d.pi[it], -(c.ds @ x.div[:, it]), rtol=2e-13, atol=1e-20)
    # Exact tiny scale that would underflow if ds*M were formed before division.
    tiny = SigmaColumn([0.5e-150, 1.5e-150, 0.5], [0.0, 1e-150, 2e-150, 1.0])
    r = DrySigmaReference(s, tiny, omega=0.0, T_star=np.full(3, 250.0))
    a = State.zeros(3, nm)
    a.temp[:, 0] = 250.0
    a.div[0, it] = 1e-200
    got = r.tendency(a).total.temp[1, it]
    expected = -(tiny.r_gas / r.cp) * 250.0 * math.log(2) * 1e-200
    close(got, expected, rtol=2e-13, atol=0.0)
    # Also exercise subnormal interfaces with ordinary state magnitudes, both orders.
    for reverse in (False, True):
        sd = 1e-320
        levels = [0.5 * sd, 1.5 * sd, 0.5]
        interfaces = [0.0, sd, 2 * sd, 1.0]
        if reverse:
            levels, interfaces = levels[::-1], interfaces[::-1]
        col = SigmaColumn(levels, interfaces)
        r2 = DrySigmaReference(s, col, omega=0.0, T_star=np.full(3, 250.0))
        a2 = State.zeros(3, nm)
        a2.temp[:, 0] = 250.0
        a2.div[2 if reverse else 0, it] = 1e-5
        val = r2.tendency(a2).total.temp[1, it]
        close(val, -(col.r_gas / r2.cp) * 250.0 * math.log(2) * 1e-5, rtol=2e-13, atol=0.0)
    print("rest hydrostatic/adiabatic/pressure + tiny ratio-first checks PASS")


def test_gauge_and_damping():
    s = DenseSphere(3, 8, 16)
    c = column()
    K, nm = c.nlev, s.nmodes
    r = DrySigmaReference(s, c, T_star=np.full(K, 250.0))
    a = State.zeros(K, nm)
    a.temp[:, 0] = 250.0
    a.vor[:, s.idx(1, 1)] = 1e-6
    a.div[:, s.idx(1, 2, True)] = 1e-6
    a.pi[s.idx(1, 2)] = 0.01
    a.temp[:, s.idx(1, 2)] = 2.0
    x = r.tendency(a).total.pack()
    b = State.unpack(a.pack(), K, nm)
    b.pi[0] += 0.2
    y = r.tendency(b).total.pack()
    close(y, x, atol=2e-15, rtol=5e-12)
    # Hyper-diffusion shifted protects n1 momentum, but legacy does not.
    for mode in ("shifted", "legacy"):
        rr = DrySigmaReference(
            s,
            c,
            T_star=np.full(K, 250.0),
            damping=Damping(hdiff_efold_sec=1000.0, momentum_mode=mode),
        )
        d = rr.tendency(a).terms["linear_damping"]
        if mode == "shifted":
            close(d.vor[:, s.idx(1, 1)], 0.0, atol=0.0)
        else:
            close(d.vor[:, s.idx(1, 1)], -1e-6 / 1000 * (2 / 12) ** 2, rtol=1e-14)
    print("uniform pi gauge + independent shifted/legacy damping PASS")


if __name__ == "__main__":
    test_basis()
    test_vertical()
    test_rest_and_tiny()
    test_gauge_and_damping()
    print("All standalone synthetic identities passed; no production adapter used.")
