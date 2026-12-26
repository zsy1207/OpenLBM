"""Small independent dry-mode holdouts; no private fixtures or legacy executable."""

from dataclasses import replace

import numpy as np
import pytest
from openlbm import DryLBM
from openlbm.core import HdiffMomentumMode, VerticalScheme
from openlbm.legacy_tintgr import (
    LegacyTintgrDry,
    historical_dry_gravity_split,
    historical_dry_rates,
)


@pytest.fixture(params=[False, True])
def native(request):
    s = np.array([0.12, 0.45, 0.82])
    h = np.array([0.0, 0.25, 0.65, 1.0])
    if request.param:
        s, h = s[::-1], h[::-1]
    with DryLBM(
        truncation=3,
        nlev=3,
        sigma=s,
        sigma_half=h,
        num_threads=1,
        vertical_scheme=VerticalScheme.ARAKAWA_SUAREZ,
        hdiff_momentum_mode=HdiffMomentumMode.HISTORICAL_SHIFTED,
        transient_only=True,
        hdiff_order=2,
        hdiff_efold_sec=7200,
        rayleigh_vor=np.full(3, 2e-6),
        rayleigh_div=np.full(3, 3e-6),
        newtonian_T=np.array([4e-6, 5e-6, 6e-6]),
    ) as m:
        # Independent legal non-zonal dry state. The duplicated longitude
        # seam changes only the reference thermal profile, not model input.
        lat, lon = np.meshgrid(np.deg2rad(m.lat), np.deg2rad(m.lon), indexing="ij")
        T = 220 + 70 * m.sigma[:, None, None] + 2 * np.cos(lat) * np.cos(lon)
        u = np.broadcast_to(6 * np.cos(lat), T.shape).copy()
        v = np.zeros_like(T)
        ps = 95000 + 1500 * np.cos(lat) * np.sin(lon)
        m.set_basic_state(u=u, v=v, T=T, ps=ps)
        yield m


def _force(native):
    lat, lon = np.meshgrid(np.deg2rad(native.lat), np.deg2rad(native.lon), indexing="ij")
    heating = 1e-5 * native.sigma[:, None, None] * np.cos(lat) ** 2 * np.cos(2 * lon)
    return native.state_grid_to_spec(T=heating)


def _stepper(native, *, ke=True, vd=True, f=None, delta=2400):
    tau = 1000.0 if vd else None
    return LegacyTintgrDry(
        native,
        delta=delta,
        f_spec=_force(native) if f is None else f,
        historic_ke=ke,
        vor_tau_days=tau,
        div_tau_days=tau,
        temperature_tau_days=tau,
    )


def test_rates_independent_closed_form():
    for t in (1, 2, 21, 42):
        for power in (0, 1, 2, 4):
            for tau in (0.0, 7197.12):
                s, h = historical_dry_rates(t, power, tau)
                for n in range(t + 1):
                    if power and tau:
                        ref = (t * (t + 1)) ** power
                        raw = (n * (n + 1)) ** power if n else 0
                        old = max(raw - 2**power, 0)
                        scalar = raw / ref / tau
                        hist = old / ref / tau
                    else:
                        scalar = hist = 0.0
                    np.testing.assert_allclose([s[n], h[n]], [scalar, hist], rtol=3e-14, atol=1e-25)
    assert not historical_dry_rates(1, 2, 7197.12)[1].any()


@pytest.mark.parametrize("value", [np.int8(100), np.int16(256), np.uint16(256)])
def test_rate_numpy_scalar_normalization(value):
    for a, b in zip(
        historical_dry_rates(value, np.int8(2), np.float32(7200)),
        historical_dry_rates(int(value), 2, 7200.0),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        historical_dry_rates(value, 1 << 32, 7200.0)
    with pytest.raises(ValueError):
        historical_dry_rates(value, 2, 10**400)


def test_gravity_numpy_constant_normalization():
    sigma = [0.2, 0.65]
    half = [0.0, 0.4, 1.0]
    temperatures = np.array([[[235.0]], [[280.0]]])
    r, cp = np.float32(287.5), np.float32(1003.25)
    for a, b in zip(
        historical_dry_gravity_split(sigma, half, temperatures, r_gas=r, cp=cp),
        historical_dry_gravity_split(sigma, half, temperatures, r_gas=float(r), cp=float(cp)),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        historical_dry_gravity_split(sigma, half, temperatures, r_gas=10**400, cp=cp)


def _independent_column(native):
    # Full-power long-double scalar-loop oracle in top-to-bottom order,
    # independent of production log-interval/flux matrix expression.
    s = native.sigma
    h = native.sigma_half
    T = native.get_basic_state()["T"]
    reverse = s[0] > s[-1]
    if reverse:
        s, h, T = s[::-1], h[::-1], T[::-1]
    s, h = s.astype(np.longdouble), h.astype(np.longdouble)
    K = len(s)
    cp = np.longdouble(native.get_physical_config()["cp"])
    r = np.longdouble(native.get_physical_config()["r_gas"])
    ep = s ** (r / cp)
    eh = h ** (r / cp)
    ds = np.diff(h)
    a = (eh[1:] - ep) / ep
    b = (ep - eh[:-1]) / ep
    tb = np.concatenate([T, T[..., :1]], axis=-1).mean(axis=(1, 2)).astype(np.longdouble)
    H = np.zeros((K, K), dtype=np.longdouble)
    for k in range(K):
        H[k, k] = cp * a[k]
        for j in range(k + 1, K):
            H[k, j] = cp * (a[j] + b[j])
    g = cp * ((h[1:] * a + h[:-1] * b) / ds) * tb
    M = np.zeros((K, K), dtype=np.longdouble)
    for j in range(K):
        D = np.eye(K, dtype=np.longdouble)[:, j]
        column = ds @ D
        flux = np.zeros(K + 1, dtype=np.longdouble)
        for i in range(1, K):
            flux[i] = h[i] * column - np.dot(ds[:i], D[:i])
        temp = np.zeros(K, dtype=np.longdouble)
        for i in range(1, K):
            f = (tb[i - 1] + tb[i]) / 2
            # Express the same independent face from two separate layer
            # Exner intervals; non-unit weights are intentional.
            if i != 1:
                f = (
                    a[i - 1] / (1 - ep[i - 1] / ep[i]) * tb[i - 1]
                    + b[i] / (ep[i] / ep[i - 1] - 1) * tb[i]
                )
            temp[i - 1] += flux[i] * (f - tb[i - 1]) / ds[i - 1]
            temp[i] += flux[i] * (tb[i] - f) / ds[i]
        C = (H.T * ds[None, :]) / (cp * ds[:, None])
        M[:, j] = temp + tb * (C @ D)
    if reverse:
        return H[::-1, ::-1], M[::-1, ::-1], g[::-1], ds[::-1], tb[::-1]
    return H, M, g, ds, tb


def test_dry_column_independent_native_geometry(native):
    actual = historical_dry_gravity_split(
        native.sigma,
        native.sigma_half,
        native.get_basic_state()["T"],
        r_gas=native.get_physical_config()["r_gas"],
        cp=native.get_physical_config()["cp"],
    )
    expected = _independent_column(native)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, rtol=5e-13, atol=5e-13)
    np.testing.assert_allclose(actual[0], native.hydro_G, rtol=3e-13, atol=1e-13)
    # Non-zonal seam mean differs deliberately from a uniform longitude mean.
    assert np.max(abs(actual[-1] - native.get_basic_state()["T"].mean(axis=(1, 2)))) > 1e-3


def test_zero_and_checkpoint_continuation(native):
    f = np.zeros(native.state_size)
    zero = _stepper(native, f=f)
    result = next(zero.days(total_days=1))
    for a in (result.u, result.v, result.T, result.ps_Pa):
        np.testing.assert_array_equal(a, 0.0)
    assert result.sample_count == 35 and result.duration_seconds == 84000
    assert result.terminal_history.nominal_step == 36
    stepper = _stepper(native)
    state = stepper.start()
    for _ in range(8):
        state = stepper.advance(state)
    saved = stepper.checkpoint(state)
    second = _stepper(native)
    restored = second.restore(saved)
    for _ in range(5):
        state = stepper.advance(state)
        restored = second.advance(restored)
        np.testing.assert_array_equal(state.current_spec, restored.current_spec)
        np.testing.assert_array_equal(
            state.previous_pressure_anomaly_pa, restored.previous_pressure_anomaly_pa
        )
    pert = saved.current_pressure_anomaly_pa.copy()
    pert.flat[0] += 1.0
    with pytest.raises(ValueError, match="current pressure"):
        second.restore(replace(saved, current_pressure_anomaly_pa=pert))
    with pytest.raises(ValueError, match="different dry experiment"):
        _stepper(native, ke=False).restore(saved)


def test_daily_weighting_and_pa(native):
    stepper = _stepper(native)
    state = stepper.start()
    for _ in range(2):
        state = stepper.advance(state)
    all_x = []
    all_p = []
    perday = 86400 // stepper.delta
    for j in range(2 * perday):
        if j > 0:
            all_x.append(state.current_spec.copy())
            all_p.append(state.current_pressure_anomaly_pa.copy())
        state = stepper.advance(state)
    first, second = list(stepper.days(total_days=2))
    for daily, slc in (
        (first, slice(0, perday - 1)),
        (second, slice(perday - 1, None)),
    ):
        np.testing.assert_allclose(
            daily.ps_Pa, np.stack(all_p[slc]).mean(axis=0), rtol=1e-14, atol=0
        )
        x = np.stack(all_x[slc]).mean(axis=0).reshape(3 * native.nlev + 1, native.nmodes)
        u, v = native.vordiv_to_uv(x[: native.nlev], x[native.nlev : 2 * native.nlev])
        T = native.spec_to_grid_3d(x[2 * native.nlev : 3 * native.nlev])
        for a, b in zip((daily.u, daily.v, daily.T), (u, v, T), strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-14, atol=0)
    assert (first.sample_count, second.sample_count) == (35, 36)
    assert first.nominal_midpoint_seconds == 43200
    assert second.nominal_midpoint_seconds == 129600
    assert second.terminal_history.nominal_step == 72
    continued = next(stepper.days(total_days=2, history=first.terminal_history))
    np.testing.assert_array_equal(second.T, continued.T)
    np.testing.assert_array_equal(second.ps_Pa, continued.ps_Pa)


@pytest.mark.parametrize("kind", ["readonly-strided", "mixed-broadcast", "integer"])
def test_historical_ke_keeps_wind_buffers_and_promotion(native, monkeypatch, kind):
    """An overridden wind diagnostic can return borrowed, read-only, or mixed arrays."""
    step = _stepper(native, ke=True)
    shape = (native.nlev, native.nlat, native.nlon)
    u = np.linspace(-3.25, 2.125, np.prod(shape)).reshape(shape)
    if kind == "readonly-strided":
        # Two overlapping, non-contiguous views of one caller-owned buffer.
        data = np.full((*shape[:-1], 2 * shape[-1]), -13.0)
        data[..., ::2] = u
        u = data[..., ::2]
        v = u[..., ::-1]
        u.setflags(write=False)
        v.setflags(write=False)
    elif kind == "mixed-broadcast":
        u = u.astype(np.float32)
        v = u[:, :1, :].astype(np.float64) + np.float64(0.123456789)
    else:
        u = (u * 7).astype(np.int16)
        v = u[..., ::-1]
    expected = 0.5 * (u * u + v * v)
    before_u, before_v = u.copy(), v.copy()
    analyze = native.grid_to_spec_3d
    kept = []

    def checked_ke(grid):
        assert grid.dtype == expected.dtype
        np.testing.assert_array_equal(grid, expected)
        kept.append(True)
        return analyze(grid)

    monkeypatch.setattr(native, "vordiv_to_uv", lambda *_: (u, v))
    monkeypatch.setattr(native, "grid_to_spec_3d", checked_ke)
    step.advance(step.start())
    assert kept == [True]
    np.testing.assert_array_equal(u, before_u)
    np.testing.assert_array_equal(v, before_v)


def test_separate_dry_mechanism_and_config_guard(native):
    ke = _stepper(native, ke=True, vd=False)
    lin = _stepper(native, ke=False, vd=False)
    a, b = ke.start(), lin.start()
    for _ in range(2):
        a = ke.advance(a)
        b = lin.advance(b)
    # Heating acquires wind through dry gravity and AS coupling; explicit
    # quadratic KE is a separate dry term, not a change to native strict L.
    x = a.current_spec.copy()
    L = native.apply_operator(x)
    np.testing.assert_allclose(native.apply_operator(2 * x), 2 * L, rtol=2e-12, atol=1e-22)
    for _ in range(3):
        a = ke.advance(a)
        b = lin.advance(b)
    assert np.linalg.norm(a.current_spec - b.current_spec) > 0.0
    current = native.get_basic_state()
    native.set_basic_state(**current)
    with pytest.raises(ValueError, match="changed"):
        ke.advance(a)


def test_native_mode2_required_and_actual_geometry_guard(native):
    with (
        DryLBM(
            truncation=3,
            nlev=3,
            num_threads=1,
            vertical_scheme=VerticalScheme.ARAKAWA_SUAREZ,
            hdiff_momentum_mode=HdiffMomentumMode.SHIFTED,
            transient_only=True,
        ) as modern,
        pytest.raises(ValueError, match="historical_shifted"),
    ):
        LegacyTintgrDry(modern, delta=1200, f_spec=np.zeros(modern.state_size), historic_ke=True)
    f = _force(native)
    f[-native.nmodes] = 1e-9
    with pytest.raises(ValueError, match="pressure forcing"):
        _stepper(native, f=f)
    stepper = _stepper(native)
    good = native.sigma.copy()
    native.sigma[0] += 1e-4
    with pytest.raises(ValueError, match="changed"):
        stepper.start()
    with pytest.raises(ValueError, match="geometry"):
        _stepper(native)
    native.sigma[:] = good
    assert stepper.start().nominal_step == 0


def test_copied_field_and_immutable_history_guard(native):
    f = _force(native)
    stepper = _stepper(native, f=f)
    copied = stepper.packed_forcing
    np.testing.assert_array_equal(copied, f)
    f[:] = 0.0
    assert np.any(stepper.packed_forcing)
    state = stepper.start()
    with pytest.raises(ValueError, match="readonly"):
        stepper.advance(replace(state, current_spec=state.current_spec.copy()))
    assert state.nominal_step == 0
