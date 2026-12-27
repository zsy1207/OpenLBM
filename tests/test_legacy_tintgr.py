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


@pytest.mark.parametrize("invalid_wind", [False, True])
def test_daily_wind_is_snapshotted_before_temperature(native, monkeypatch, invalid_wind):
    """The next diagnostic may overwrite scratch underlying both read-only winds."""
    stepper = _stepper(native, ke=False)
    shape = (native.nlev, native.nlat, native.nlon)
    source = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    scratch = np.empty_like(source)
    calls = []

    def wind(*_):
        calls.append("wind")
        scratch[:] = source
        if invalid_wind:
            scratch.flat[0] = np.nan
        u, v = scratch.view(), scratch[..., ::-1]
        u.flags.writeable = v.flags.writeable = False
        return u, v

    def temperature(*_):
        calls.append("temperature")
        scratch.fill(-17.0)
        return scratch

    monkeypatch.setattr(native, "vordiv_to_uv", wind)
    monkeypatch.setattr(native, "spec_to_grid_3d", temperature)
    days = stepper.days(total_days=1)
    if invalid_wind:
        with pytest.raises(ValueError, match="daily u"):
            next(days)
        assert calls == ["wind"]
        return
    day = next(days)
    assert calls == ["wind", "temperature"]
    np.testing.assert_array_equal(day.u, source)
    np.testing.assert_array_equal(day.v, source[..., ::-1])
    np.testing.assert_array_equal(day.T, np.full(shape, -17.0))
    for field in (day.u, day.v, day.T):
        assert not np.shares_memory(field, scratch)
        assert not field.flags.writeable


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


def test_avx2_analysis_panels_checkpoint_compatibility_contract():
    """Opt-in OPENLBM_SIMD=avx2-fma-panels must version its checkpoint fingerprint
    and reject cross-mode checkpoints while preserving same-mode bitwise continuation
    and curl_div optional-output bitwise equality."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent
    python_dir = str(repo_root / "python")
    worker = r"""
import json
import numpy as np
from openlbm import DryLBM, HdiffMomentumMode, VerticalScheme
from openlbm.legacy_tintgr import LegacyDryCheckpoint, LegacyTintgrDry

with DryLBM(
    truncation=5,
    nlev=4,
    nlat=12,
    nlon=16,
    num_threads=1,
    vertical_scheme=VerticalScheme.ARAKAWA_SUAREZ,
    hdiff_momentum_mode=HdiffMomentumMode.HISTORICAL_SHIFTED,
    hdiff_order=2,
    hdiff_efold_sec=7200.0,
    pi_damping=0.0,
    transient_only=True,
) as model:
    phi = np.deg2rad(model.lat)[None, :, None]
    lam = np.deg2rad(model.lon)[None, None, :]
    s = model.sigma[:, None, None]
    model.set_basic_state(
        u=np.broadcast_to(
            8.0 * np.sin(np.pi * s) * np.cos(phi) ** 2,
            (model.nlev, model.nlat, model.nlon),
        ),
        v=np.zeros((model.nlev, model.nlat, model.nlon)),
        T=250.0 + 35.0 * s - 12.0 * np.sin(phi) ** 2 + 2.0 * np.cos(phi) ** 2 * np.cos(lam),
        ps=100000.0 + 180.0 * np.cos(phi[0]) * np.sin(2.0 * lam[0]),
        spectral_truncate=False,
    )
    f = np.zeros(model.state_size, dtype=np.float64)
    f_view = f.reshape(3 * model.nlev + 1, model.nmodes)
    idx = np.arange(1, model.nmodes, dtype=np.float64)
    for k in range(model.nlev):
        f_view[2 * model.nlev + k, 1:] = 1e-6 * (k + 1) * np.sin(0.37 * idx + 0.5 * k)
    stepper = LegacyTintgrDry(
        model,
        delta=1200,
        f_spec=f,
        historic_ke=True,
        vor_tau_days=1000.0,
        div_tau_days=1000.0,
        temperature_tau_days=1000.0,
    )
    state = stepper.start()
    for _ in range(6):
        state = stepper.advance(state)
    saved = stepper.checkpoint(state)
    restored = stepper.restore(saved)
    for _ in range(6):
        state = stepper.advance(state)
        restored = stepper.advance(restored)
    same_mode_exact = bool(
        np.array_equal(state.current_spec, restored.current_spec)
        and np.array_equal(state.previous_spec, restored.previous_spec)
        and np.array_equal(
            state.current_pressure_anomaly_pa, restored.current_pressure_anomaly_pa
        )
        and np.array_equal(
            state.previous_pressure_anomaly_pa, restored.previous_pressure_anomaly_pa
        )
    )
    # Also verify curl_div dual-output vs single-output bitwise equality in this mode.
    import ctypes
    rng = np.random.default_rng(12345)
    u = np.ascontiguousarray(rng.standard_normal((model.nlev, model.nlat, model.nlon)))
    v = np.ascontiguousarray(rng.standard_normal((model.nlev, model.nlat, model.nlon)))
    vor_both, div_both = model.uv_to_vordiv(u, v)
    vor_only = np.empty_like(vor_both)
    div_only = np.empty_like(div_both)
    c_dp = ctypes.POINTER(ctypes.c_double)
    rc1 = model._lib.openlbm_uv_to_vordiv(
        model._handle,
        u.ctypes.data_as(c_dp),
        v.ctypes.data_as(c_dp),
        vor_only.ctypes.data_as(c_dp),
        None,
    )
    rc2 = model._lib.openlbm_uv_to_vordiv(
        model._handle,
        u.ctypes.data_as(c_dp),
        v.ctypes.data_as(c_dp),
        None,
        div_only.ctypes.data_as(c_dp),
    )
    curl_div_exact = bool(
        rc1 == 0
        and rc2 == 0
        and np.array_equal(vor_both, vor_only)
        and np.array_equal(div_both, div_only)
    )
    # Cross-mode rejection check when peer checkpoint is supplied via env.
    import os
    peer_rejected = None
    peer_json = os.environ.get("OPENLBM_TEST_PEER_CKPT")
    if peer_json:
        peer = json.loads(peer_json)
        ckpt = LegacyDryCheckpoint(
            configuration_sha256=peer["sha256"],
            current_spec=np.asarray(peer["current_spec"], dtype=np.float64),
            previous_spec=np.asarray(peer["previous_spec"], dtype=np.float64),
            current_pressure_anomaly_pa=np.asarray(peer["cur_p"], dtype=np.float64),
            previous_pressure_anomaly_pa=np.asarray(peer["prev_p"], dtype=np.float64),
            bootstrap_stages=peer["bootstrap_stages"],
            nominal_step=peer["nominal_step"],
        )
        try:
            stepper.restore(ckpt)
            peer_rejected = False
        except ValueError as exc:
            peer_rejected = "different dry experiment" in str(exc)

    print(
        json.dumps(
            {
                "enabled": bool(
                    model._core.has_avx2_analysis_panels_enabled
                    and model._lib.openlbm_avx2_analysis_panels_enabled()
                ),
                "packed_enabled": bool(
                    model._core.has_avx2_analysis_packed_enabled
                    and model._lib.openlbm_avx2_analysis_packed_enabled()
                ),
                "sha256": stepper.configuration_sha256,
                "same_mode_exact": same_mode_exact,
                "curl_div_exact": curl_div_exact,
                "peer_rejected": peer_rejected,
                "current_spec": saved.current_spec.tolist(),
                "previous_spec": saved.previous_spec.tolist(),
                "cur_p": saved.current_pressure_anomaly_pa.tolist(),
                "prev_p": saved.previous_pressure_anomaly_pa.tolist(),
                "bootstrap_stages": saved.bootstrap_stages,
                "nominal_step": saved.nominal_step,
            }
        )
    )
"""

    def run_mode(simd_value, peer=None):
        env = os.environ.copy()
        if simd_value is None:
            env.pop("OPENLBM_SIMD", None)
        else:
            env["OPENLBM_SIMD"] = simd_value
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{python_dir}{os.pathsep}{existing}" if existing else python_dir
        if peer is not None:
            env["OPENLBM_TEST_PEER_CKPT"] = json.dumps(peer)
        else:
            env.pop("OPENLBM_TEST_PEER_CKPT", None)
        proc = subprocess.run(
            [sys.executable, "-c", worker],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])

    res_default = run_mode(None)
    res_auto = run_mode("auto")
    res_sse2 = run_mode("sse2")
    res_legacy = run_mode("avx2-fma-legacy", peer=res_default)
    res_panels = run_mode("avx2-fma-panels", peer=res_legacy)
    res_packed = run_mode("avx2-fma-packed", peer=res_legacy)

    assert res_default["enabled"] == res_auto["enabled"] == res_panels["enabled"]
    assert not res_sse2["enabled"]
    assert not res_legacy["enabled"]
    assert not res_default["packed_enabled"]
    assert not res_auto["packed_enabled"]
    assert not res_sse2["packed_enabled"]
    assert not res_legacy["packed_enabled"]
    assert not res_panels["packed_enabled"]
    assert not res_packed["enabled"]
    assert res_default["same_mode_exact"]
    assert res_auto["same_mode_exact"]
    assert res_sse2["same_mode_exact"]
    assert res_legacy["same_mode_exact"]
    assert res_panels["same_mode_exact"]
    assert res_packed["same_mode_exact"]
    assert res_default["curl_div_exact"]
    assert res_auto["curl_div_exact"]
    assert res_sse2["curl_div_exact"]
    assert res_legacy["curl_div_exact"]
    assert res_panels["curl_div_exact"]
    assert res_packed["curl_div_exact"]
    assert res_default["sha256"] == res_auto["sha256"] == res_panels["sha256"]
    assert res_legacy["sha256"] == res_sse2["sha256"]
    for key in ("current_spec", "previous_spec", "cur_p", "prev_p"):
        assert np.array_equal(
            np.asarray(res_default[key], dtype=np.float64),
            np.asarray(res_auto[key], dtype=np.float64),
        )
        assert np.array_equal(
            np.asarray(res_default[key], dtype=np.float64),
            np.asarray(res_panels[key], dtype=np.float64),
        )

    if res_panels["enabled"]:
        assert res_panels["sha256"] != res_legacy["sha256"]
        assert res_panels["peer_rejected"] is True
        assert res_legacy["peer_rejected"] is True
        a = np.asarray(res_panels["current_spec"], dtype=np.float64)
        b = np.asarray(res_legacy["current_spec"], dtype=np.float64)
        rel_l2 = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))
        assert rel_l2 < 1e-13
    else:
        assert res_panels["sha256"] == res_legacy["sha256"]

    if res_packed["packed_enabled"]:
        assert res_packed["sha256"] != res_legacy["sha256"]
        assert res_packed["sha256"] != res_panels["sha256"]
        assert res_packed["peer_rejected"] is True
        res_default_vs_packed = run_mode(None, peer=res_packed)
        assert res_default_vs_packed["peer_rejected"] is True
        res_packed_vs_panels = run_mode("avx2-fma-packed", peer=res_panels)
        assert res_packed_vs_panels["peer_rejected"] is True
        a = np.asarray(res_packed["current_spec"], dtype=np.float64)
        b = np.asarray(res_legacy["current_spec"], dtype=np.float64)
        rel_l2 = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))
        assert rel_l2 < 1e-13
    else:
        assert res_packed["sha256"] == res_legacy["sha256"]

    # Older native libraries lacking openlbm_avx2_analysis_panels_enabled or
    # openlbm_avx2_analysis_packed_enabled must report disabled and retain the
    # exact default configuration_sha256.
    from openlbm.legacy_tintgr import _avx2_analysis_packed_enabled, _avx2_analysis_panels_enabled

    class _OldCore:
        has_avx2_analysis_panels_enabled = False
        has_avx2_analysis_packed_enabled = False

    class _OldModel:
        _core = _OldCore()
        _lib = object()

    assert _avx2_analysis_panels_enabled(_OldModel()) is False
    assert _avx2_analysis_packed_enabled(_OldModel()) is False


def test_config_actionable_errors_for_all_five_checks_and_no_as_acronym(native, monkeypatch):
    import ast
    from pathlib import Path

    from openlbm.legacy_tintgr import _config

    # 1. hdiff_order < 0
    bad_cfg = dict(native.get_physical_config())
    bad_cfg["hdiff_order"] = -2
    with monkeypatch.context() as ctx:
        ctx.setattr(native, "get_physical_config", lambda: bad_cfg)
        with pytest.raises(ValueError) as exc:
            _config(native)
    msg = str(exc.value)
    assert "hdiff_order" in msg and "-2" in msg and "nonnegative" in msg
    assert " AS " not in msg and "AS," not in msg

    # 2. vertical_scheme != VerticalScheme.ARAKAWA_SUAREZ
    with DryLBM(
        truncation=3,
        nlev=3,
        num_threads=1,
        vertical_scheme=VerticalScheme.SIMMONS_BURRIDGE,
        hdiff_momentum_mode=HdiffMomentumMode.HISTORICAL_SHIFTED,
        pi_damping=0.0,
        transient_only=True,
    ) as sb_model:
        with pytest.raises(ValueError) as exc:
            _config(sb_model)
    msg = str(exc.value)
    assert "vertical_scheme" in msg
    assert "VerticalScheme.ARAKAWA_SUAREZ" in msg
    assert "SIMMONS_BURRIDGE" in msg
    assert " AS " not in msg and "AS," not in msg

    # 3. hdiff_momentum_mode != HdiffMomentumMode.HISTORICAL_SHIFTED
    with DryLBM(
        truncation=3,
        nlev=3,
        num_threads=1,
        vertical_scheme=VerticalScheme.ARAKAWA_SUAREZ,
        hdiff_momentum_mode=HdiffMomentumMode.SHIFTED,
        pi_damping=0.0,
        transient_only=True,
    ) as shifted_model:
        with pytest.raises(ValueError) as exc:
            _config(shifted_model)
    msg = str(exc.value)
    assert "hdiff_momentum_mode" in msg
    assert "HISTORICAL_SHIFTED" in msg
    assert "historical_shifted" in msg
    assert "SHIFTED" in msg

    # 4. pi_damping != 0.0
    with DryLBM(
        truncation=3,
        nlev=3,
        num_threads=1,
        vertical_scheme=VerticalScheme.ARAKAWA_SUAREZ,
        hdiff_momentum_mode=HdiffMomentumMode.HISTORICAL_SHIFTED,
        pi_damping=1e-6,
        transient_only=True,
    ) as damped_model:
        with pytest.raises(ValueError) as exc:
            _config(damped_model)
    msg = str(exc.value)
    assert "pi_damping" in msg and "1e-06" in msg and "pi_damping=0.0" in msg

    # 5. non-quadratic grid
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with DryLBM(
            truncation=3,
            nlev=3,
            nlat=4,
            nlon=8,
            num_threads=1,
            vertical_scheme=VerticalScheme.ARAKAWA_SUAREZ,
            hdiff_momentum_mode=HdiffMomentumMode.HISTORICAL_SHIFTED,
            pi_damping=0.0,
            transient_only=True,
        ) as nonquad_model:
            with pytest.raises(ValueError) as exc:
                _config(nonquad_model)
    msg = str(exc.value)
    assert "is_quadratic_grid" in msg and "False" in msg
    assert "nlat=4" in msg and "nlon=8" in msg and "quadratic Gaussian grid" in msg

    # Static check: no ValueError raised in legacy_tintgr.py uses the unexplained "AS" acronym.
    src = Path(__file__).resolve().parent.parent / "python" / "openlbm" / "legacy_tintgr.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            if isinstance(node.exc.func, ast.Name) and node.exc.func.id == "ValueError":
                for sub in ast.walk(node.exc):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        assert " AS " not in sub.value and "AS," not in sub.value


@pytest.mark.parametrize(
    "args,param,expected_substr",
    [
        ((True, 2, 86400.0), "truncation", "True"),
        ((np.bool_(True), 2, 86400.0), "truncation", "bool"),
        ((3.5, 2, 86400.0), "truncation", "3.5"),
        ((0, 2, 86400.0), "truncation", "0"),
        ((999999, 2, 86400.0), "truncation", "999999"),
        ((3, False, 86400.0), "order", "False"),
        ((3, np.bool_(False), 86400.0), "order", "bool"),
        ((3, 2.5, 86400.0), "order", "2.5"),
        ((3, -1, 86400.0), "order", "-1"),
        ((3, 1 << 31, 86400.0), "order", str(1 << 31)),
        ((3, 2, True), "efold_seconds", "True"),
        ((3, 2, "86400"), "efold_seconds", "'86400'"),
        ((3, 2, 1 + 2j), "efold_seconds", "(1+2j)"),
        ((3, 2, np.nan), "efold_seconds", "nan"),
        ((3, 2, np.inf), "efold_seconds", "inf"),
        ((3, 2, 10**400), "efold_seconds", "float64"),
    ],
)
def test_historical_dry_rates_actionable_errors(args, param, expected_substr):
    with pytest.raises(ValueError) as exc:
        historical_dry_rates(*args)
    msg = str(exc.value)
    assert param in msg
    assert expected_substr in msg
    assert "pass " in msg
