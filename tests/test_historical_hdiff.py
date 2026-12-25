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
