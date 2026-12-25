"""AS compatibility vertical physics without importing legacy routines/data."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from openlbm import DryLBM, VerticalScheme

# Reuse the independent previously certified low-degree harmonic basis only.
_VALIDATION = Path(__file__).resolve().parents[1] / "validation" / "nonlinear_fd"
sys.path.insert(0, str(_VALIDATION))
from adapter_preparation import input_grids  # noqa: E402
from as_reference import ASColumn, ASReference  # noqa: E402
from nonlinear_reference import Damping, DenseSphere, State  # noqa: E402

# Same physical residual gates as the accepted independent FD campaign.
FLOORS = (1e-18, 1e-18, 1e-12, 1e-14)
RTOL = 1e-7
EPS = (0.1, 0.05, 0.025)


def _basis(degree):
    return DenseSphere(degree, 16 if degree <= 3 else 32, 32 if degree <= 3 else 64)


def _base(c, s, sigma, kind):
    K = c.nlev
    b = State.zeros(K, s.nmodes)
    b.temp[:, 0] = 210.0 + 80.0 * sigma
    b.pi[0] = np.log(1.01325)
    if kind != "rest":
        b.vor[:, s.idx(0, 1)] = (1.0 + 2.0 * sigma) * 1e-6
        b.temp[:, s.idx(0, 2)] = -3.0 * sigma
        b.pi[s.idx(0, 1)] = 0.02
    if kind in ("raw", "projected"):
        b.div[:, s.idx(1, 1)] = (0.25 + 0.6 * sigma) * 1e-6
        b.vor[:, s.idx(1, 1, True)] = (0.8 - 0.4 * sigma) * 1e-6
        b.temp[:, s.idx(1, 2, True)] = 2.0 * sigma
        b.pi[s.idx(1, 1, True)] = -0.015
    return b


def _direction(c, s, key):
    rng = np.random.default_rng(1031)
    q = State.zeros(c.nlev, s.nmodes)
    for name, scale in (
        ("vor", np.sqrt(-s.lap)),
        ("div", np.sqrt(-s.lap)),
        ("temp", 1.0),
        ("pi", 1e-3),
    ):
        a = getattr(q, name)
        if key in (name, "mixed"):
            a[:] = rng.uniform(-1, 1, a.shape) * scale / np.sqrt(s.nmodes)
        elif key == "pi_mean" and name == "pi":
            a[0] = 1e-3
    return q


def _model(degree, sigma, h, s):
    K = len(sigma)
    return DryLBM(
        truncation=degree,
        nlev=K,
        nlat=s.nlat,
        nlon=s.nlon,
        sigma=sigma,
        sigma_half=h,
        vertical_scheme=VerticalScheme.ARAKAWA_SUAREZ,
        rayleigh_vor=np.full(K, 4e-6),
        rayleigh_div=np.full(K, 5e-6),
        newtonian_T=np.full(K, 6e-6),
        pi_damping=3e-6,
        hdiff_order=2,
        hdiff_efold_sec=86400.0,
        num_threads=1,
    )


def _initialize(m, c, s, sigma, kind):
    b = _base(c, s, sigma, kind)
    g = input_grids(b, s, c.nlev)
    if kind == "rest":
        m.set_basic_state_rest(b.temp[:, 0], float(g["ps"][0, 0]))
    else:
        m.set_basic_state(**g, spectral_truncate=(kind == "projected"))
    # Independent transform of actual effective base; no native matrices or
    # spectral coefficients used to construct the nonlinear oracle.
    actual = m.get_basic_state()
    u, v, T = (actual[k].reshape(c.nlev, s.ngrid) for k in ("u", "v", "T"))
    p = np.log(actual["ps"].reshape(s.ngrid) / 100000.0)
    vor, div = s.curl(u, v), s.divergence(u, v)
    vor[:, 0] = div[:, 0] = 0.0
    effective = State(vor, div, s.project(T), s.project(p))
    u2, v2 = s.velocity(vor, div)
    for original, recovered, atol in (
        (u, u2, 1e-10),
        (v, v2, 1e-10),
        (T, s.synth(effective.temp), 1e-9),
        (p, s.synth(effective.pi), 1e-12),
    ):
        np.testing.assert_allclose(recovered, original, rtol=2e-11, atol=atol)
    # Native physical T-ref split cancels algebraically; the nonlinear
    # reference uses the unsplit equations and fixed target only for damping.
    ref = ASReference(
        s, c, damping=Damping(4e-6, 5e-6, 6e-6, 3e-6, 86400.0, 2, "shifted"), T_target=T @ s.weight
    )
    return effective, ref


def _norms(x, c, s):
    a = State.unpack(x, c.nlev, s.nmodes)
    answer = []
    for name in ("vor", "div", "temp", "pi"):
        g = s.synth(getattr(a, name))
        r = np.sum(g * g * s.weight, axis=-1)
        rms = np.sqrt(r if name == "pi" else c.from_tb(c.ds) @ r)
        answer.append((float(rms), float(np.max(np.abs(g)))))
    return np.asarray(answer)


@pytest.mark.parametrize(
    "degree,sigma,half,kind",
    [
        (3, [0.35], [0.0, 1.0], "rest"),
        (3, [0.07, 0.35, 0.8], [0.0, 0.2, 0.55, 1.0], "rest"),
        (3, [0.04, 0.19, 0.46, 0.84], [0.0, 0.1, 0.31, 0.66, 1.0], "zonal"),
        (3, [0.04, 0.19, 0.46, 0.84], [0.0, 0.1, 0.31, 0.66, 1.0], "raw"),
        (7, [0.04, 0.19, 0.46, 0.84], [0.0, 0.1, 0.31, 0.66, 1.0], "projected"),
    ],
)
@pytest.mark.parametrize("orientation", [1, -1])
def test_as_independent_nonlinear_jacobian(degree, sigma, half, kind, orientation):
    check_as_independent_nonlinear_jacobian(degree, sigma, half, kind, orientation)


def check_as_independent_nonlinear_jacobian(degree, sigma, half, kind, orientation):
    """Return quantitative diagnostics for reproducible local validation."""
    sigma = np.array(sigma)[::orientation]
    half = np.array(half)[::orientation]
    sph = _basis(degree)
    with _model(degree, sigma, half, sph) as m:
        # Single-level storage uses the usual descending interface convention.
        c = ASColumn(m.sigma, m.sigma_half)
        np.testing.assert_array_equal(m.sigma, sigma)
        np.testing.assert_allclose(m.dsigma, c.from_tb(c.ds), rtol=0, atol=0)
        expected_G = c.G[::-1, ::-1] if c.reverse else c.G
        expected_W = c.W[::-1, ::-1] if c.reverse else c.W
        np.testing.assert_allclose(m.hydro_G, expected_G, rtol=5e-14, atol=1e-14)
        np.testing.assert_allclose(m.omega_W, expected_W, rtol=5e-14, atol=1e-14)
        base, ref = _initialize(m, c, sph, sigma, kind)
        records = []
        for key in ("vor", "div", "temp", "pi", "mixed", "pi_mean"):
            h = _direction(c, sph, key)
            native = m.apply_operator(h.pack())
            assert np.isfinite(native).all()
            std = _norms(native, c, sph)
            budget = np.asarray(FLOORS)[:, None] + RTOL * std
            centers = []
            roundoff = []
            errors = []
            for eps in EPS:
                plus = State.unpack(base.pack() + eps * h.pack(), c.nlev, sph.nmodes)
                minus = State.unpack(base.pack() - eps * h.pack(), c.nlev, sph.nmodes)
                a, ac, at = ref.nonlinear(plus, return_cubic_terms=True)
                b, bc, bt = ref.nonlinear(minus, return_cubic_terms=True)
                fd = (a - b) / (2 * eps)
                # Two adjacent epsilons required, no selected-best direction.
                if eps in EPS[:2]:
                    err = _norms(fd - native, c, sph)
                    assert np.all(err <= budget), (kind, key, eps, err, budget)
                    errors.append(err)
                centers.append((ac - bc) / (2 * eps))
                # Resolution guard based on the magnitude of each original
                # cubic-bearing term on both sides, not its potentially
                # cancelled sum. Same 64*machine epsilon and 10x resolution
                # criterion as the prior independent FD campaign.
                scale = sum(_norms(term, c, sph) for term in (*at, *bt))
                roundoff.append(64 * np.finfo(float).eps * scale / (2 * eps))
            c3 = ref.cubic_coefficient(h)
            predicted_norms = []
            drift_norms = []
            drift_errors = []
            resolved = []
            # Independently predicted centered-error drift of the three cubic
            # terms, with non-cubic directions expected to vanish.
            for j in range(2):
                predicted = (EPS[j] ** 2 - EPS[j + 1] ** 2) * c3
                observed = centers[j] - centers[j + 1]
                err = _norms(observed - predicted, c, sph)
                assert np.all(err <= 2 * budget), (kind, key, "cubic drift", err, budget)
                pn = _norms(predicted, c, sph)
                dn = _norms(observed, c, sph)
                rr = pn > 10 * (roundoff[j] + roundoff[j + 1])
                rr &= pn > 0.0
                assert np.all(err[rr] <= 0.1 * pn[rr]), (
                    kind,
                    key,
                    "resolved cubic magnitude",
                    err,
                    pn,
                )
                predicted_norms.append(pn)
                drift_norms.append(dn)
                drift_errors.append(err)
                resolved.append(rr)
            order = []
            if key == "mixed":
                active = resolved[0] & resolved[1]
                # K=1 has no vertical flux and the AS adiabatic pressure
                # advection cancels algebraically; no actual cubic order can
                # be demanded there. Other mixed cases must resolve it.
                if c.nlev > 1:
                    assert np.any(active), (kind, key, "unresolved cubic")
                if np.any(active):
                    order = np.log2(drift_norms[0][active] / drift_norms[1][active]).tolist()
                    assert np.all((np.asarray(order) > 1.5) & (np.asarray(order) < 2.5)), (
                        kind,
                        key,
                        order,
                    )
            records.append(
                dict(
                    direction=key,
                    max_error=np.max(errors, axis=0).tolist(),
                    max_budget_ratio=float(np.max(np.asarray(errors) / budget)),
                    resolved_cubic_checks=int(sum(np.count_nonzero(q) for q in resolved)),
                    resolved_orders=order,
                )
            )
        return records


@pytest.mark.parametrize("kind", ["rest", "zonal", "raw"])
def test_as_steady_solver_true_residual_and_finite_trajectory(kind):
    sigma, half = np.array([0.07, 0.35, 0.8]), np.array([0.0, 0.2, 0.55, 1.0])
    s = _basis(3)
    with _model(3, sigma, half, s) as m:
        c = ASColumn(m.sigma, m.sigma_half)
        _initialize(m, c, s, sigma, kind)
        h = _direction(c, s, "mixed").pack()
        forcing = -m.apply_operator(h)
        for method in ("gmres", "bicgstab"):
            x, info = m.solve_steady_spec(
                forcing, solver=method, tol=1e-9, max_iter=600, restart=50, residual_norm="unscaled"
            )
            assert info.converged, (kind, method, info)
            assert np.linalg.norm(m.apply_operator(x) + forcing) / np.linalg.norm(forcing) < 1e-9
        x, info = m.integrate_spec(f_spec=forcing, dt=60.0, nsteps=8)
        assert info.converged and np.all(np.isfinite(x)) and np.linalg.norm(x) > 0


def test_as_thin_layer_and_unrepresentable_auto_interfaces():
    s = np.array([0.1, 0.3, 0.7])
    h = np.array([0.0, 0.3 - 1e-13, 0.3 + 1e-13, 1.0])
    with DryLBM(3, 3, sigma=s, sigma_half=h, vertical_scheme="arakawa_suarez") as m:
        kappa = 287.05 / 1004.64
        expected = 1004.64 * np.expm1(kappa * np.log1p((h[2] - s[1]) / s[1]))
        assert m.hydro_G[1, 1] == pytest.approx(expected, rel=3e-14)
        assert np.isfinite(m.omega_W).all()
    with pytest.raises((ValueError, RuntimeError), match="bracket"):
        DryLBM(
            3, 2, sigma=np.array([0.5, np.nextafter(0.5, 1.0)]), vertical_scheme="arakawa_suarez"
        )


def test_as_xarray_roundtrip():
    pytest.importorskip("xarray")
    s = np.array([0.1, 0.35, 0.8])
    h = np.array([0.0, 0.2, 0.55, 1.0])
    sph = _basis(3)
    with _model(3, s, h, sph) as m:
        m.set_basic_state_rest(np.array([220.0, 250.0, 290.0]))
        assert int(m.vertical_scheme) == 2
        saved = m.to_xarray()
        assert saved.attrs["vertical_scheme"] == "arakawa_suarez"
        with DryLBM.from_xarray(saved) as back:
            assert back.vertical_scheme == VerticalScheme.ARAKAWA_SUAREZ
            # Existing xarray import canonicalizes sigma to surface-to-top.
            # Check exact geometry and matrices after the same level permutation.
            np.testing.assert_array_equal(back.sigma, m.sigma[::-1])
            np.testing.assert_array_equal(back.sigma_half, m.sigma_half[::-1])
            np.testing.assert_array_equal(back.hydro_G, m.hydro_G[::-1, ::-1])
            np.testing.assert_array_equal(back.omega_W, m.omega_W[::-1, ::-1])
            for field in ("u", "v", "T"):
                np.testing.assert_array_equal(
                    back.get_basic_state()[field], m.get_basic_state()[field][::-1]
                )
            np.testing.assert_array_equal(back.get_basic_state()["ps"], m.get_basic_state()["ps"])


def test_as_nonbandlimited_raw_base_independent_jacobian():
    sigma, half = np.array([0.07, 0.35, 0.8]), np.array([0.0, 0.2, 0.55, 1.0])
    s = _basis(3)
    with _model(3, sigma, half, s) as m:
        c = ASColumn(m.sigma, m.sigma_half)
        b = _base(c, s, sigma, "raw")
        g = input_grids(b, s, c.nlev)
        # An intentionally out-of-truncation basic-state component, retained
        # by raw grid packing but absent in the independently projected B.
        high = np.cos(5 * s.lon)[None, None, :] * np.cos(np.arcsin(s.mu))[None, :, None]
        g["T"] += (2.0 + sigma[:, None, None]) * high
        g["u"] += 3.0 * sigma[:, None, None] * high
        g["v"] += (1.0 - sigma[:, None, None]) * high
        m.set_basic_state(**g, spectral_truncate=False)
        actual = m.get_basic_state()
        u, v, T = (actual[k].reshape(c.nlev, s.ngrid) for k in ("u", "v", "T"))
        p = np.log(actual["ps"].reshape(s.ngrid) / 100000.0)
        z, d = s.curl(u, v), s.divergence(u, v)
        z[:, 0] = d[:, 0] = 0.0
        B = State(z, d, s.project(T), s.project(p))
        u2, v2 = s.velocity(z, d)
        raw = (c.to_tb(u - u2), c.to_tb(v - v2), c.to_tb(T - s.synth(B.temp)))
        assert max(np.max(np.abs(x)) for x in raw) > 1.0
        ref = ASReference(
            s,
            c,
            damping=Damping(4e-6, 5e-6, 6e-6, 3e-6, 86400.0, 2, "shifted"),
            T_target=T @ s.weight,
            raw_residual=raw,
        )
        for direction in ("pi", "mixed"):
            H = _direction(c, s, direction)
            native = m.apply_operator(H.pack())
            budget = np.asarray(FLOORS)[:, None] + RTOL * _norms(native, c, s)
            for eps in EPS[:2]:
                a, _ = ref.nonlinear(State.unpack(B.pack() + eps * H.pack(), c.nlev, s.nmodes))
                b, _ = ref.nonlinear(State.unpack(B.pack() - eps * H.pack(), c.nlev, s.nmodes))
                err = _norms((a - b) / (2 * eps) - native, c, s)
                assert np.all(err <= budget), (direction, eps, err, budget)


@pytest.mark.parametrize("orientation", [1, -1])
def test_as_pressure_coefficient_and_unphysical_mean_forcing(orientation):
    sigma = np.array([0.04, 0.19, 0.46, 0.84])[::orientation]
    half = np.array([0.0, 0.1, 0.31, 0.66, 1.0])[::orientation]
    s = _basis(3)
    T0 = 200.0 + 100.0 * sigma
    with DryLBM(
        3,
        4,
        nlat=s.nlat,
        nlon=s.nlon,
        sigma=sigma,
        sigma_half=half,
        vertical_scheme="arakawa_suarez",
        hdiff_efold_sec=0.0,
        rayleigh_vor=np.zeros(4),
        rayleigh_div=np.zeros(4),
        newtonian_T=np.zeros(4),
        pi_damping=0.0,
        num_threads=1,
    ) as m:
        m.set_basic_state_rest(T0)
        c = ASColumn(m.sigma, m.sigma_half)
        assert np.max(np.abs(c.k_eff / (287.05 / 1004.64) - 1.0)) > 0.01
        st = State.zeros(4, s.nmodes)
        st.pi[s.idx(0, 2)] = 0.003
        expected = State.zeros(4, s.nmodes)
        expected.div[:, s.idx(0, 2)] = -s.lap[s.idx(0, 2)] * c.from_tb(c.pressure) * T0 * 0.003
        np.testing.assert_allclose(
            m.apply_operator(st.pack()), expected.pack(), rtol=2e-14, atol=0.0
        )
        st.pi[:] = 0.0
        st.pi[0] = 0.01
        np.testing.assert_array_equal(m.apply_operator(st.pack()), np.zeros(m.state_size))
        f = State.zeros(4, s.nmodes)
        f.pi[0] = 1e-8
        for norm in ("energy_scaled", "unscaled"):
            _, info = m.solve_steady_spec(f.pack(), tol=1e-10, residual_norm=norm)
            assert not info.converged and info.pinned_converged
            assert info.rel_residual == pytest.approx(1.0, rel=1e-14)
            assert info.pinned_rel_residual < 1e-10


def test_as_netcdf_and_grib_scheme_contract(tmp_path):
    pytest.importorskip("netCDF4")
    pytest.importorskip("eccodes")
    s = np.array([0.8, 0.35, 0.1])
    h = np.array([1.0, 0.55, 0.2, 0.0])
    sph = _basis(3)
    # Default damping here intentionally matches the loader. This test is
    # about scheme/half-level and operator metadata, not a new I/O contract.
    with DryLBM(
        3, 3, nlat=sph.nlat, nlon=sph.nlon, sigma=s, sigma_half=h, vertical_scheme="arakawa_suarez"
    ) as m:
        m.set_basic_state_rest(np.array([290.0, 250.0, 220.0]))
        h0 = _direction(ASColumn(m.sigma, m.sigma_half), sph, "mixed").pack()
        expected = m.apply_operator(h0)
        nc = tmp_path / "as.nc"
        m.to_netcdf(nc)
        with DryLBM.from_netcdf(nc) as back:
            assert back.vertical_scheme == VerticalScheme.ARAKAWA_SUAREZ
            np.testing.assert_array_equal(back.sigma_half, m.sigma_half)
            np.testing.assert_array_equal(back.hydro_G, m.hydro_G)
            np.testing.assert_allclose(back.apply_operator(h0), expected, rtol=1e-12, atol=1e-15)
        grib = tmp_path / "as.grib2"
        with pytest.warns(UserWarning, match="vertical_scheme='arakawa_suarez'"):
            m.to_grib(grib)
        with DryLBM.from_grib(grib, truncation=3) as back:
            assert back.vertical_scheme == VerticalScheme.LEGACY_MIDPOINT
        with DryLBM.from_grib(
            grib,
            truncation=3,
            vertical_scheme="arakawa_suarez",
            sigma_half=h,
            hdiff_momentum_mode="shifted",
        ) as back:
            assert back.vertical_scheme == VerticalScheme.ARAKAWA_SUAREZ
            np.testing.assert_allclose(back.sigma_half, m.sigma_half, rtol=0.0, atol=1e-15)
            np.testing.assert_allclose(back.hydro_G, m.hydro_G, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(back.apply_operator(h0), expected, rtol=1e-5, atol=1e-10)
