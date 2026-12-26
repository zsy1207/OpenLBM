"""Independent dry checks for the opt-in historical shifted numerator/rate."""

from __future__ import annotations

import sys
from decimal import Decimal, localcontext
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from openlbm import DryLBM, HdiffMomentumMode, VerticalScheme

_VALIDATION = Path(__file__).resolve().parents[1] / "validation" / "nonlinear_fd"
sys.path.insert(0, str(_VALIDATION))
from as_reference import ASColumn, ASReference  # noqa: E402
from nonlinear_reference import Damping, DenseSphere, State  # noqa: E402


def _rates(degree, power, tau):
    """Integer-power quotient evaluated independently at high precision."""
    with localcontext() as c:
        c.prec = 60
        scale = Decimal(degree * (degree + 1)) ** power * Decimal(str(tau))
        m = np.array(
            [
                float(Decimal(max(0, (n * (n + 1)) ** power - 2**power)) / scale)
                for n in range(degree + 1)
            ]
        )
        t = np.array([float(Decimal((n * (n + 1)) ** power) / scale) for n in range(degree + 1)])
    return m, t


@pytest.mark.parametrize("degree,power", [(1, 1), (3, 1), (3, 2), (7, 4), (7, 256), (7, 4096)])
@pytest.mark.parametrize("general", [False, True])
def test_historical_shifted_modal_rate(degree, power, general):
    tau = 1024.0
    mom, temp = _rates(degree, power, tau)
    zeros = np.zeros(2)
    with DryLBM(
        degree,
        2,
        hdiff_order=power,
        hdiff_efold_sec=tau,
        hdiff_momentum_mode=HdiffMomentumMode.HISTORICAL_SHIFTED,
        rayleigh_vor=zeros,
        rayleigh_div=zeros,
        newtonian_T=zeros,
        pi_damping=0.0,
        num_threads=1,
    ) as model:
        assert int(model.hdiff_momentum_mode) == 2
        assert model._lib.openlbm_get_hdiff_momentum_mode(model._handle) == 2
        if general:
            shape = (2, model.nlat, model.nlon)
            model.set_basic_state(
                u=np.zeros(shape),
                v=np.zeros(shape),
                T=np.full(shape, 260.0),
                ps=np.full(shape[1:], 100000.0),
            )
        else:
            model.set_basic_state_rest(np.full(2, 260.0), 100000.0)
        nm = model.nmodes
        # m=0 n ascending; nonzonal real and imaginary n=1 are distinct modes.
        for field, rates in enumerate((mom, mom, temp)):
            for n in range(1, degree + 1):
                for idx in [n, degree + 1, degree + 2] if n == 1 else [n]:
                    pos = 2 * field * nm + idx
                    x = np.zeros(model.state_size)
                    x[pos] = 1.0
                    actual = -model.apply_operator(x)[pos]
                    if rates[n] == 0.0:
                        assert abs(actual) < 1e-300 if not general else abs(actual) < 1e-18
                    else:
                        # Direct resting modal diagonal is exact to roundoff.
                        # General zero-wind path adds spectral roundoff, so use
                        # a fixed small dimensional absolute floor there.
                        assert actual == pytest.approx(
                            rates[n], rel=1e-11, abs=1e-18 if general else 1e-300
                        )


class HistoricalReference(ASReference):
    def __init__(self, *args, tau, power, **kwargs):
        super().__init__(*args, **kwargs)
        m, t = _rates(self.sphere.degree, power, tau)
        self.hd_m = m[self.sphere.mode_n]
        self.hd_t = t[self.sphere.mode_n]

    def _rates(self):
        rv, rd, rt, rp = super()._rates()
        return rv + self.hd_m, rd + self.hd_m, rt + self.hd_t, rp


@pytest.mark.parametrize("reverse", [False, True])
def test_historical_shifted_as_independent_fd_and_solver(reverse):
    degree, k = 3, 3
    sph = DenseSphere(degree, 16, 32)
    s = np.array([0.07, 0.35, 0.8])
    half = np.array([0.0, 0.2, 0.55, 1.0])
    if reverse:
        s, half = s[::-1], half[::-1]
    col = ASColumn(s, half)
    tau = 20000.0
    power = 2
    damping = Damping(4e-6, 5e-6, 6e-6, 3e-6)
    ref = HistoricalReference(sph, col, tau=tau, power=power, damping=damping)
    base = State.zeros(k, sph.nmodes)
    base.temp[:, 0] = 210 + 80 * s
    base.temp[:, sph.idx(1, 2)] = 3 * s
    base.vor[:, sph.idx(0, 1)] = (2 + s) * 1e-6
    base.div[:, sph.idx(1, 1)] = (0.6 + s) * 1e-6
    base.pi[sph.idx(1, 2, True)] = 0.01
    u, v = sph.velocity(base.vor, base.div)
    gridshape = (k, sph.nlat, sph.nlon)
    rng = np.random.default_rng(11335)
    perturb = State.zeros(k, sph.nmodes)
    perturb.vor[:] = rng.normal(size=perturb.vor.shape) * np.sqrt(-sph.lap) / sph.nmodes**0.5
    perturb.div[:] = rng.normal(size=perturb.div.shape) * np.sqrt(-sph.lap) / sph.nmodes**0.5
    perturb.temp[:] = rng.normal(size=perturb.temp.shape) / sph.nmodes**0.5
    perturb.pi[:] = rng.normal(size=perturb.pi.shape) * 1e-3 / sph.nmodes**0.5
    hp = perturb.pack()
    with DryLBM(
        degree,
        k,
        nlat=sph.nlat,
        nlon=sph.nlon,
        sigma=s,
        sigma_half=half,
        vertical_scheme=VerticalScheme.ARAKAWA_SUAREZ,
        hdiff_order=power,
        hdiff_efold_sec=tau,
        hdiff_momentum_mode="historical_shifted",
        rayleigh_vor=np.full(k, damping.rayleigh_vor),
        rayleigh_div=np.full(k, damping.rayleigh_div),
        newtonian_T=np.full(k, damping.newtonian_T),
        pi_damping=damping.pi_damping,
        num_threads=1,
    ) as model:
        model.set_basic_state(
            u=u.reshape(gridshape),
            v=v.reshape(gridshape),
            T=sph.synth(base.temp).reshape(gridshape),
            ps=1e5 * np.exp(sph.synth(base.pi).reshape(gridshape[1:])),
            spectral_truncate=False,
        )
        actual = model.apply_operator(hp)
        # Independent nonlinear FD uses the full dry equations and independently
        # specified integer-power rates. No native matrices or transforms.
        # For a mixed direction the cubic term is nonzero; Richardson removes
        # its known O(eps^2) central error for this polynomial oracle.
        centers = []
        for epsilon in (0.01, 0.005, 0.0025):
            p = State.unpack(base.pack() + epsilon * hp, k, sph.nmodes)
            m = State.unpack(base.pack() - epsilon * hp, k, sph.nmodes)
            centers.append((ref.nonlinear(p)[0] - ref.nonlinear(m)[0]) / (2 * epsilon))
        for left, right in pairwise(centers):
            compare = (4 * right - left) / 3
            for block in (
                slice(0, k),
                slice(k, 2 * k),
                slice(2 * k, 3 * k),
                slice(3 * k, 3 * k + 1),
            ):
                a = actual.reshape(3 * k + 1, -1)[block]
                e = compare.reshape(3 * k + 1, -1)[block]
                assert np.linalg.norm(a - e) <= 1e-7 * np.linalg.norm(a)
        f = -actual
        for method in ("gmres", "bicgstab"):
            x, info = model.solve_steady_spec(
                f, solver=method, tol=1e-9, max_iter=600, restart=50, residual_norm="unscaled"
            )
            assert info.converged
            assert np.linalg.norm(model.apply_operator(x) + f) / np.linalg.norm(f) < 1e-9
        x, info = model.integrate_spec(x0_spec=hp, f_spec=f, dt=60.0, nsteps=3)
        assert info.converged
        for block in (slice(0, k), slice(k, 2 * k), slice(2 * k, 3 * k), slice(3 * k, 3 * k + 1)):
            a = hp.reshape(3 * k + 1, -1)[block]
            b = x.reshape(3 * k + 1, -1)[block]
            assert np.linalg.norm(a - b) <= 1e-10 * np.linalg.norm(a)


def test_historical_mode_metadata_roundtrip(tmp_path):
    with DryLBM(3, 2, hdiff_momentum_mode="historical_shifted") as model:
        dataset = model.to_xarray()
        assert dataset.attrs["hdiff_momentum_mode"] == "historical_shifted"
        fn = tmp_path / "basic.nc"
        model.to_netcdf(fn)
        for restored in (
            DryLBM.from_xarray(dataset, truncation=3),
            DryLBM.from_netcdf(fn, truncation=3),
        ):
            with restored:
                assert restored.hdiff_momentum_mode == HdiffMomentumMode.HISTORICAL_SHIFTED
        with DryLBM.from_xarray(dataset, truncation=3, hdiff_momentum_mode="shifted") as restored:
            assert restored.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED


def test_historical_mode_grib_requires_explicit_reimport(tmp_path):
    pytest.importorskip("eccodes")
    fn = tmp_path / "basic.grib2"
    with DryLBM(3, 2, hdiff_momentum_mode="historical_shifted") as model:
        with pytest.warns(UserWarning, match="hdiff_momentum_mode='historical_shifted'"):
            model.to_grib(fn)
    with DryLBM.from_grib(fn, truncation=3) as restored:
        assert restored.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
    with DryLBM.from_grib(fn, truncation=3, hdiff_momentum_mode="historical_shifted") as restored:
        assert restored.hdiff_momentum_mode == HdiffMomentumMode.HISTORICAL_SHIFTED


def test_cli_historical_shifted_selects_n2_momentum_rate(tmp_path):
    pytest.importorskip("netCDF4")
    from openlbm.cli import main
    from openlbm.io import read_netcdf, write_netcdf

    with DryLBM(3, 2, hdiff_momentum_mode="historical_shifted") as model:
        # n=2, m=0 is nonzero in all three modes, and distinguishes shifted
        # and historical shifted normalizations (unlike n=1 alone).
        mu = np.sin(np.deg2rad(model.lat))
        forcing = np.broadcast_to(
            1e-10 * (0.5 * (3 * mu**2 - 1))[None, :, None], (2, model.nlat, model.nlon)
        ).copy()
        fn = tmp_path / "forcing.nc"
        write_netcdf(
            fn,
            {"forcing_vor": forcing},
            sigma=model.sigma,
            sigma_half=model.sigma_half,
            lat=model.lat,
            lon=model.lon,
        )
        direct = model.integrate(forcing_vor=forcing, dt=600.0, nsteps=4, scheme="semi_implicit")
        target = tmp_path / "integrated.nc"
        assert (
            main(
                [
                    "integrate",
                    "-T",
                    "3",
                    "-L",
                    "2",
                    "--forcing",
                    str(fn),
                    "--output",
                    str(target),
                    "--dt",
                    "600",
                    "--nsteps",
                    "4",
                    "--hdiff-momentum-mode",
                    "historical_shifted",
                ]
            )
            == 0
        )
        output = read_netcdf(target)
        assert output["attrs"]["hdiff_momentum_mode"] == "historical_shifted"
        np.testing.assert_allclose(output["fields"]["u"], direct["u"], rtol=1e-10, atol=1e-12)


# Independent custom-constants holdout. These are manufactured SI configurations,
# not a claim about any historical executable, input archive or old trajectory.
_CUSTOM_CONSTANTS = (
    dict(radius=5820000.0, omega=4.75e-5, gravity=8.91, r_gas=304.5, cp=1116.0, p_ref=91200.0),
    dict(radius=7160000.0, omega=1.12e-4, gravity=11.23, r_gas=248.7, cp=923.4, p_ref=116500.0),
)
_CUSTOM_EPS = (0.25, 0.125, 0.0625, 0.03125, 0.015625)
_CUSTOM_FIELDS = ("vor", "div", "temp", "pi")
_CUSTOM_FLOORS = np.array([1e-18, 1e-18, 1e-12, 1e-14])[:, None]


def _custom_norms(x, sph, col):
    state = State.unpack(x, col.nlev, sph.nmodes)
    norms = []
    for field in _CUSTOM_FIELDS:
        a = getattr(state, field)
        g = sph.synth(a)
        r = np.sum(g**2 * sph.weight, axis=-1)
        rms = np.sqrt(r if field == "pi" else col.from_tb(col.ds) @ r)
        norms.append((rms, np.max(np.abs(g)), np.max(np.abs(a))))
    return np.asarray(norms)


def _custom_base(sph, s):
    b = State.zeros(len(s), sph.nmodes)
    b.temp[:, 0] = 215 + 95 * s
    b.vor[:, sph.idx(0, 1)] = (1.5 + 2.4 * s) * 1e-6
    b.vor[:, sph.idx(1, 2, True)] = (2.5 + 1.2 * s) * 1e-6
    b.div[:, sph.idx(1, 1)] = (1.9 + 2.2 * s) * 1e-6
    b.div[:, sph.idx(2, 3, True)] = (0.9 + 1.3 * s) * 1e-6
    b.temp[:, sph.idx(1, 2)] = 4.5 + 5 * s
    b.temp[:, sph.idx(2, 3, True)] = -(2.5 + 2 * s)
    b.pi[0] = np.log(1.06)
    b.pi[sph.idx(1, 1, True)] = 0.025
    b.pi[sph.idx(2, 3)] = -0.019
    if sph.degree >= 7:
        b.vor[:, sph.idx(3, 5)] = (0.7 + s) * 1e-6
        b.div[:, sph.idx(4, 6, True)] = (1.1 + s) * 1e-6
        b.temp[:, sph.idx(3, 7, True)] = 2 + 4 * s
        b.pi[sph.idx(4, 5, True)] = 0.012
    return b


def _custom_directions(sph, col, reverse):
    rng = np.random.default_rng(17219)
    mixed = State.zeros(col.nlev, sph.nmodes)
    for field, scale in (
        ("vor", 8 * np.sqrt(-sph.lap)),
        ("div", 7 * np.sqrt(-sph.lap)),
        ("temp", 6.0),
        ("pi", 0.03),
    ):
        a = getattr(mixed, field)
        a[:] = rng.uniform(-1, 1, a.shape) * scale / np.sqrt(sph.nmodes)
        if reverse and field != "pi":
            a[:] = a[::-1].copy()
    for field in (*_CUSTOM_FIELDS, "mixed", "pressure_mean"):
        h = State.zeros(col.nlev, sph.nmodes)
        if field == "mixed":
            h = mixed
        elif field == "pressure_mean":
            h.pi[0] = 0.03
        else:
            getattr(h, field)[:] = getattr(mixed, field)
        yield field, h


def _raw_custom_base(grid, b, sph, col, sigma, p_ref):
    # Longitude m=T+2 is absent from the target spectral space but resolved
    # on this oversampled Gaussian grid. Retain raw u/v/T, not their
    # target-truncated reconstructions. Pressure gradients use projected
    # log(Pa/p_ref), not log(projected Pa/p_ref).
    phase = (sph.degree + 2) * sph.lon[None, None, :]
    envelope = np.sqrt(1 - sph.mu**2)[None, :, None]
    high = np.cos(phase) * envelope
    grid["u"] += (1 + 4 * sigma[:, None, None]) * high
    grid["v"] += (3 - 2 * sigma[:, None, None]) * high
    grid["T"] += (2 + 3 * sigma[:, None, None]) * high
    original_ps = grid["ps"].copy()
    grid["ps"] *= np.exp(0.04 * np.sin(phase[0]) * envelope[0])
    assert np.max(np.abs(grid["ps"] - original_ps)) > 1000
    u, v, temp = (grid[key].reshape(col.nlev, sph.ngrid) for key in ("u", "v", "T"))
    pressure = grid["ps"].ravel()
    effective = State(
        sph.curl(u, v),
        sph.divergence(u, v),
        sph.project(temp),
        sph.project(np.log(pressure / p_ref)),
    )
    effective.vor[:, 0] = effective.div[:, 0] = 0.0
    u2, v2 = sph.velocity(effective.vor, effective.div)
    raw = (col.to_tb(u - u2), col.to_tb(v - v2), col.to_tb(temp - sph.synth(effective.temp)))
    assert all(np.max(np.abs(a)) > 1 for a in raw)
    np.testing.assert_allclose(effective.pi, b.pi, rtol=0, atol=1e-13)
    # Negative control: projecting Pa before taking log changes resolved
    # pressure gradients despite the high-only log-pressure perturbation.
    wrong_pressure = sph.synth(sph.project(pressure))
    assert np.min(wrong_pressure) > 1
    wrong = State(
        effective.vor.copy(),
        effective.div.copy(),
        effective.temp.copy(),
        sph.project(np.log(wrong_pressure / p_ref)),
    )
    assert max(np.max(np.abs(a)) for a in sph.grad(wrong.pi - effective.pi)) > 1e-14
    return effective, raw, original_ps, wrong, temp @ sph.weight


def _custom_center(ref, b, h, eps, k, nm):
    plus = ref.nonlinear(State.unpack(b.pack() + eps * h.pack(), k, nm))[0]
    minus = ref.nonlinear(State.unpack(b.pack() - eps * h.pack(), k, nm))[0]
    return (plus - minus) / (2 * eps), plus, minus


@pytest.mark.parametrize("degree,index,power,tau", [(3, 0, 2, 27111.0), (7, 1, 4, 44117.0)])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("nonbandlimited", [False, True], ids=["bandlimited", "raw-hybrid"])
def test_custom_constants_as_historical_shifted_independent_fd(
    degree, index, power, tau, reverse, nonbandlimited
):
    physical = _CUSTOM_CONSTANTS[index]
    orientation = -1 if reverse else 1
    s = np.array([0.035, 0.19, 0.49, 0.87])[::orientation]
    interfaces = np.array([0.0, 0.09, 0.32, 0.70, 1.0])[::orientation]
    sph = DenseSphere(
        degree, 24 if degree == 3 else 40, 64 if degree == 3 else 128, radius=physical["radius"]
    )
    col = ASColumn(s, interfaces, r_gas=physical["r_gas"], cp=physical["cp"])
    k, nm = col.nlev, sph.nmodes
    rv, rd, rt = (
        np.array(x)[::orientation] * 1e-6
        for x in ([9.0, 5.0, 3.0, 4.0], [15.0, 7.0, 4.0, 9.0], [8.0, 3.0, 5.0, 7.0])
    )
    rp = 2.75e-6
    b = _custom_base(sph, s)
    shape = (k, sph.nlat, sph.nlon)
    u, v = sph.velocity(b.vor, b.div)
    grid = dict(
        u=u.reshape(shape),
        v=v.reshape(shape),
        T=sph.synth(b.temp).reshape(shape),
        ps=physical["p_ref"] * np.exp(sph.synth(b.pi).reshape(shape[1:])),
    )
    raw = None
    target = b.temp[:, 0]
    if nonbandlimited:
        b, raw, original_ps, wrong_base, target = _raw_custom_base(
            grid, b, sph, col, s, physical["p_ref"]
        )
    reference_config = dict(
        tau=tau,
        power=power,
        omega=physical["omega"],
        cp=physical["cp"],
        damping=Damping(rv, rd, rt, rp),
        T_target=target,
    )
    ref = HistoricalReference(sph, col, **reference_config, raw_residual=raw)
    assert grid["T"].min() > 0 and grid["ps"].min() > 1
    cfg = dict(
        truncation=degree,
        nlev=k,
        nlat=sph.nlat,
        nlon=sph.nlon,
        sigma=s,
        sigma_half=interfaces,
        vertical_scheme="arakawa_suarez",
        hdiff_momentum_mode="historical_shifted",
        rayleigh_vor=rv,
        rayleigh_div=rd,
        newtonian_T=rt,
        pi_damping=rp,
        hdiff_order=power,
        hdiff_efold_sec=tau,
        num_threads=1,
        transient_only=True,
        physical_constants=physical,
    )
    directions = list(_custom_directions(sph, col, reverse))
    native = {}
    with DryLBM(**cfg) as model:
        assert {name: model.get_physical_config()[name] for name in physical} == physical
        np.testing.assert_array_equal(model.sigma, s)
        np.testing.assert_array_equal(model.sigma_half, interfaces)
        np.testing.assert_allclose(np.sin(np.deg2rad(model.lat)), sph.mu, rtol=0, atol=3e-15)
        np.testing.assert_allclose(np.deg2rad(model.lon), sph.lon, rtol=0, atol=2e-15)
        np.testing.assert_array_equal(
            model.get_basic_state()["ps"], np.full(shape[1:], physical["p_ref"])
        )
        model.set_basic_state(**grid, spectral_truncate=False, warn_subtruncation=False)
        actual = model.get_basic_state()
        for name, x in grid.items():
            np.testing.assert_array_equal(actual[name], x)
        for field, h in directions:
            y = model.apply_operator(h.pack())
            native[field] = y
            assert np.isfinite(y).all()
            centers = []
            bounds = []
            for eps in _CUSTOM_EPS:
                center, plus, minus = _custom_center(ref, b, h, eps, k, nm)
                centers.append(center)
                bounds.append(
                    64
                    * np.finfo(float).eps
                    * (_custom_norms(plus, sph, col) + _custom_norms(minus, sph, col))
                    / (2 * eps)
                )
            c3 = ref.cubic_coefficient(h)
            measured, resolved = [], []
            for j, (left, right) in enumerate(pairwise(centers)):
                target = (4 * right - left) / 3
                budget = _CUSTOM_FLOORS + 1e-7 * _custom_norms(target, sph, col)
                # All four adjacent pairs, every variable and independent
                # weighted grid RMS, grid maximum and coefficient maximum.
                err = _custom_norms(y - target, sph, col)
                assert np.all(err <= budget), (degree, reverse, field, j, err, budget)
                drift = left - right
                predicted = (_CUSTOM_EPS[j] ** 2 - _CUSTOM_EPS[j + 1] ** 2) * c3
                e = _custom_norms(drift - predicted, sph, col)
                pn = _custom_norms(predicted, sph, col)
                assert np.all(e <= 2 * budget)
                active = pn > 100 * (bounds[j] + bounds[j + 1])
                assert np.all(e[active] <= 0.01 * pn[active])
                measured.append(_custom_norms(drift, sph, col))
                resolved.append(active)
            if field == "mixed":
                both = [a & b for a, b in pairwise(resolved)]
                assert any(a.any() for a in both)
                for j, active in enumerate(both):
                    order = np.log2(measured[j][active] / measured[j + 1][active])
                    assert np.all((1.98 < order) & (order < 2.02))
                if nonbandlimited:
                    # Both negative controls must be detected with margin:
                    # (i) discard actual retained high-mode raw fields,
                    # (ii) project surface Pa before taking its logarithm.
                    correct = (4 * centers[1] - centers[0]) / 3
                    budget = _CUSTOM_FLOORS + 1e-7 * _custom_norms(correct, sph, col)
                    for oracle, base in (
                        (HistoricalReference(sph, col, **reference_config), b),
                        (ref, wrong_base),
                    ):
                        left, right = (
                            _custom_center(oracle, base, h, eps, k, nm)[0]
                            for eps in _CUSTOM_EPS[:2]
                        )
                        wrong = (4 * right - left) / 3
                        assert np.max(_custom_norms(wrong - y, sph, col) / budget) > 100
        if nonbandlimited:
            # Remove ONLY the high-m raw log-pressure component; leave all
            # raw u/v/T and represented log-pressure modes unchanged. This
            # verifies the actual tangent, not just basic-state readback.
            model.set_basic_state(
                **{**grid, "ps": original_ps}, spectral_truncate=False, warn_subtruncation=False
            )
            for field, h in directions:
                y = native[field]
                err = _custom_norms(model.apply_operator(h.pack()) - y, sph, col)
                assert np.all(err <= _CUSTOM_FLOORS + 2e-10 * _custom_norms(y, sph, col))
    # Gravity cancels for these flat hydrostatic sigma-pressure equations;
    # p_ref shifts only the uniform log-pressure datum at fixed physical Pa.
    # Changes of either constant alone do not change the physical linear
    # operator. The default initialized pressure *does* follow supplied p_ref.
    for name, default in (("gravity", 9.80665), ("p_ref", 100000.0)):
        changed = {**physical, name: default}
        with DryLBM(**{**cfg, "physical_constants": changed}) as model:
            np.testing.assert_array_equal(
                model.get_basic_state()["ps"], np.full(shape[1:], changed["p_ref"])
            )
            model.set_basic_state(**grid, spectral_truncate=False, warn_subtruncation=False)
            for field, h in directions:
                y = native[field]
                e = _custom_norms(model.apply_operator(h.pack()) - y, sph, col)
                assert np.all(e <= _CUSTOM_FLOORS + 2e-10 * _custom_norms(y, sph, col))
