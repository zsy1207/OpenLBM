"""Independent per-sample references for dry historical output diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from openlbm import DryLBM, HdiffMomentumMode, VerticalScheme, read_grib, read_netcdf
from openlbm._legacy_diagnostics import _LegacyDryDiagnostics
from openlbm.legacy_tintgr import LegacyTintgrDry

# Existing independent low-resolution explicit-polynomial spherical oracle.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation/nonlinear_fd"))
from nonlinear_reference import DenseSphere


@pytest.fixture(params=[False, True])
def model(request):
    sigma = np.array([0.12, 0.45, 0.82])
    half = np.array([0.0, 0.25, 0.65, 1.0])
    if request.param:
        sigma, half = sigma[::-1], half[::-1]
    with DryLBM(
        truncation=3,
        nlev=3,
        sigma=sigma,
        sigma_half=half,
        num_threads=1,
        vertical_scheme=VerticalScheme.ARAKAWA_SUAREZ,
        hdiff_momentum_mode=HdiffMomentumMode.HISTORICAL_SHIFTED,
        transient_only=True,
        hdiff_order=2,
        hdiff_efold_sec=7200,
    ) as m:
        lat, lon = np.meshgrid(np.deg2rad(m.lat), np.deg2rad(m.lon), indexing="ij")
        T = 225 + 60 * m.sigma[:, None, None] + 3 * np.cos(lat) * np.cos(lon)
        u = np.broadcast_to(
            (1 + 0.5 * m.sigma[:, None, None]) * 10 * np.cos(lat) * (1 + 0.1 * np.sin(lon)),
            T.shape,
        ).copy()
        v = np.broadcast_to(2 * np.cos(lat) * np.cos(lon), T.shape).copy()
        ps = 95000 + 3000 * np.cos(lat) * np.sin(lon)
        m.set_basic_state(u=u, v=v, T=T, ps=ps, spectral_truncate=False)
        yield m


def _stepper(model):
    lat, lon = np.meshgrid(np.deg2rad(model.lat), np.deg2rad(model.lon), indexing="ij")
    forcing = 2e-5 * model.sigma[:, None, None] * np.cos(lat) ** 2 * np.sin(2 * lon)
    return LegacyTintgrDry(
        model,
        dt=2400,
        f_spec=model.state_grid_to_spec(T=forcing),
        historic_ke=True,
        vor_tau_days=1000.0,
        div_tau_days=1000.0,
        temperature_tau_days=1000.0,
    )


def _per_sample(model, history, sphere):
    """Independent polynomial spherical transforms, scalar vertical loops, old slot history."""
    k, y, x = model.nlev, model.nlat, model.nlon
    a = history.current_spec.reshape(3 * k + 1, -1)
    b = history.previous_spec.reshape(3 * k + 1, -1)
    basic = model.get_basic_state()
    u0, v0, ps0 = basic["u"].reshape(k, -1), basic["v"].reshape(k, -1), basic["ps"].ravel()
    p = history.current_pressure_anomaly_pa.ravel()
    # Old physical pressure log convention; no use of the model's packed pi.
    gx, gy = sphere.grad(sphere.project(np.log(ps0 + p) - np.log(ps0)))
    gx0, gy0 = sphere.grad(sphere.project(np.log(ps0)))
    u, v = sphere.velocity(a[:k], a[k : 2 * k])
    d = sphere.synth(a[k : 2 * k])
    d0 = sphere.synth(sphere.divergence(u0, v0))
    adv = u * gx0 + u0 * gx + v * gy0 + v0 * gy
    adv0 = u0 * gx0 + v0 * gy0
    t = sphere.synth(a[2 * k : 3 * k])
    cfg = model.get_physical_config()
    kap = cfg["r_gas"] / cfg["cp"]
    bottom = np.argsort(-model.sigma)
    full = model.sigma[bottom]
    half = np.sort(model.sigma_half)[::-1]
    w = np.zeros_like(t)
    z = np.zeros_like(t)
    for i, j in enumerate(bottom):
        c = full[i] * adv[j] - (full[i] - half[i + 1]) * (d[j] + adv[j])
        c0 = full[i] * adv0[j] - (full[i] - half[i + 1]) * (d0[j] + adv0[j])
        for above in range(i + 1, k):
            n = bottom[above]
            ds = half[above] - half[above + 1]
            c -= ds * (d[n] + adv[n])
            c0 -= ds * (d0[n] + adv0[n])
        w[j] = ps0 * c + p * c0
        alpha = (half[i] / full[i]) ** kap - 1
        z[j] = cfg["cp"] / cfg["gravity"] * alpha * t[j]
        if i:
            prev = bottom[i - 1]
            beta_prev = 1 - (half[i] / full[i - 1]) ** kap
            z[j] += z[prev] + cfg["cp"] / cfg["gravity"] * beta_prev * t[prev]
    psi = (sphere.synth(a[:k] * sphere.inv_lap) + sphere.synth(b[:k] * sphere.inv_lap)) / 2
    chi = (
        sphere.synth(a[k : 2 * k] * sphere.inv_lap) + sphere.synth(b[k : 2 * k] * sphere.inv_lap)
    ) / 2
    return {q: v.reshape(k, y, x) for q, v in {"W": w, "Z": z, "psi": psi, "chi": chi}.items()}


def test_paired_potentials_and_physical_log_sample_mean(model):
    stepper = _stepper(model)
    cfg = model.get_physical_config()
    sphere = DenseSphere(model.truncation, model.nlat, model.nlon, cfg["radius"])
    state = stepper.start()
    for _ in range(2):
        state = stepper.advance(state)
    direct = []
    ga_chi = []
    pressure = []
    steps = 86400 // stepper.dt
    for i in range(2 * steps):
        if i:
            direct.append(_per_sample(model, state, sphere))
            x = state.current_spec.reshape(3 * model.nlev + 1, -1)
            ga_chi.append(sphere.synth(x[model.nlev : 2 * model.nlev] * sphere.inv_lap))
            pressure.append(state.current_pressure_anomaly_pa.copy())
        state = stepper.advance(state)
    actual = list(stepper.days(total_days=2, diagnostics=True))
    baseline = list(stepper.days(total_days=2))
    for day, base, slc in zip(
        actual, baseline, (slice(0, steps - 1), slice(steps - 1, None)), strict=True
    ):
        assert day.psi_chi_sample_count == 2 * day.sample_count
        assert day.psi_chi_duration_seconds == 2 * day.duration_seconds
        assert set(day.to_grid_dict()) == {"u", "v", "T", "ps", "W", "Z", "psi", "chi"}
        assert set(base.to_grid_dict()) == {"u", "v", "T", "ps"}
        assert base.psi_chi_sample_count is None
        for name in ("u", "v", "T", "ps_Pa"):
            np.testing.assert_array_equal(getattr(day, name), getattr(base, name))
        for n in (
            "current_spec",
            "previous_spec",
            "current_pressure_anomaly_pa",
            "previous_pressure_anomaly_pa",
        ):
            np.testing.assert_array_equal(
                getattr(day.terminal_history, n), getattr(base.terminal_history, n)
            )
        for name, atol in (("W", 1e-13), ("Z", 1e-11), ("psi", 1e-7), ("chi", 1e-7)):
            got = getattr(day, name)
            ref = np.mean([r[name] for r in direct[slc]], axis=0)
            assert not got.flags.writeable and got.shape == ref.shape
            np.testing.assert_allclose(got, ref, rtol=2e-11, atol=atol)
        ga_only = np.mean(ga_chi[slc], axis=0).reshape(day.chi.shape)
        assert np.linalg.norm(day.chi - ga_only) > 1e-3
    resumed = next(stepper.days(total_days=2, history=actual[0].terminal_history, diagnostics=True))
    for n, v in resumed.to_grid_dict().items():
        np.testing.assert_array_equal(actual[1].to_grid_dict()[n], v)


def test_opt_in_output_netcdf_xarray(model, tmp_path):
    day = next(_stepper(model).days(total_days=1, diagnostics=True))
    result = day.to_grid_dict()
    ds = model.to_xarray(result)
    expected = {"psi": "m2 s-1", "chi": "m2 s-1", "W": "Pa s-1", "Z": "m"}
    for name, unit in expected.items():
        assert ds[name].attrs["units"] == unit
        np.testing.assert_array_equal(ds[name].values, result[name])
    p = tmp_path / "diag.nc"
    model.to_netcdf(p, result)
    fields = read_netcdf(p)["fields"]
    for name in expected:
        np.testing.assert_array_equal(fields[name], result[name])


@pytest.mark.grib
def test_opt_in_output_grib(model, tmp_path):
    day = next(_stepper(model).days(total_days=1, diagnostics=True))
    result = {n: day.to_grid_dict()[n] for n in ("W", "Z", "psi", "chi")}
    p = tmp_path / "diag.grib2"
    model.to_grib(p, result)
    fields = read_grib(p)["fields"]
    for n, v in result.items():
        np.testing.assert_allclose(fields[n], v, rtol=1e-5, atol=max(1e-12, np.max(abs(v)) * 3e-6))


@pytest.mark.parametrize("descending", [False, True])
def test_single_layer_zero_diagnostics(descending):
    half = [1.0, 0.0] if descending else [0.0, 1.0]
    with DryLBM(
        truncation=3,
        nlev=1,
        sigma=[0.6],
        sigma_half=half,
        num_threads=1,
        vertical_scheme=VerticalScheme.ARAKAWA_SUAREZ,
        hdiff_momentum_mode=HdiffMomentumMode.HISTORICAL_SHIFTED,
        transient_only=True,
    ) as m:
        stepper = LegacyTintgrDry(m, dt=2400, f_spec=np.zeros(m.state_size), historic_ke=True)
        day = next(stepper.days(total_days=1, diagnostics=True))
        assert day.psi_chi_sample_count == 70
        for name, field in day.to_grid_dict().items():
            assert not np.any(field), name
        with pytest.raises(TypeError, match="diagnostics"):
            next(stepper.days(total_days=1, diagnostics="true"))


def test_log_of_mean_pressure_is_not_diagnostic_mean(model):
    stepper = _stepper(model)
    diagnostic = _LegacyDryDiagnostics(
        model, stepper._geometry, stepper._lap, model.get_physical_config()["gravity"]
    )
    k = model.nlev
    packed = np.zeros((3 * k + 1, model.nmodes))
    wind = np.zeros((2 * k, model.nmodes))
    zero_grid = np.zeros((k, model.nlat, model.nlon))
    base = diagnostic.base_pressure
    lat, lon = np.meshgrid(np.deg2rad(model.lat), np.deg2rad(model.lon), indexing="ij")
    delta = 0.2 * base * np.cos(lat) * np.sin(lon)
    mean_log = (np.log((base + delta) / base) + np.log((base - delta) / base)) * 0.5
    mean_physical = np.zeros_like(base)
    _, _, correct, _ = diagnostic.daily(
        packed, wind, mean_log, mean_physical, zero_grid, zero_grid, zero_grid
    )
    _, _, incorrect, _ = diagnostic.daily(
        packed,
        wind,
        np.log1p(mean_physical / base),
        mean_physical,
        zero_grid,
        zero_grid,
        zero_grid,
    )
    assert np.max(abs(correct)) > 1e-5
    assert not np.any(incorrect)
