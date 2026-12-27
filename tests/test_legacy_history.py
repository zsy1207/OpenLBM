"""Independent algebra, fixed-clock, pressure-history and native checks."""

from dataclasses import replace

import numpy as np
import pytest
from openlbm import DryLBM
from openlbm.legacy_history import LegacyTwoLevelTime

BETA = 1.0 / 19.0


def _mode_degree(t):
    return np.array(
        [n for m in range(t + 1) for n in range(m, t + 1) for _ in range(1 if m == 0 else 2)]
    )


def _make_split(t, k, *, zeros=False, reverse=False):
    rng = np.random.default_rng(75)
    h = np.tril(rng.uniform(0.1, 1.0, (k, k))) * 100.0
    m = rng.uniform(0.1, 1.0, (k, k)) * 150.0
    g = rng.uniform(10000.0, 30000.0, k)
    s = np.arange(1.0, k + 1.0)
    s /= s.sum()
    rv, rd, rt = (rng.uniform(1e-6, 8e-5, (k, t + 1)) for _ in range(3))
    if zeros:
        h.fill(0.0)
        m.fill(0.0)
        g.fill(0.0)
        rv.fill(0.0)
        rd.fill(0.0)
        rt.fill(0.0)
    if reverse:
        h, m, g, s, rv, rd, rt = (
            h[::-1, ::-1],
            m[::-1, ::-1],
            g[::-1],
            s[::-1],
            rv[::-1],
            rd[::-1],
            rt[::-1],
        )
    return dict(
        radius=6371000.0,
        hydro=h,
        temperature_divergence=m,
        pressure_geopotential=g,
        sigma_thickness=s,
        rayleigh_vor=rv,
        rayleigh_div=rd,
        newtonian_T=rt,
    )


def _toy(t=2, k=3, delta=1200, split=None, **kwargs):
    nm = (t + 1) ** 2
    if split is None:
        split = _make_split(t, k, zeros=True)
    base = np.linspace(85000.0, 100000.0, nm).reshape(1, nm)
    return LegacyTwoLevelTime(
        truncation=t,
        delta=delta,
        basic_pressure_pa=base,
        synthesize_log_pressure=lambda x: x.reshape(1, nm),
        analyze_log_pressure=lambda x: x.ravel(),
        **split,
        **kwargs,
    )


def _dense(old, now, total, dt, n, split, *, historical=True):
    """Independent full coupled solve, using the historical row-congruence.

    Unknowns are mid-divergence, mid-temperature, mid-log-pressure;
    unlike a Schur/LU implementation this does not eliminate temperature
    or pressure, and is independently scaled before solution.
    """
    k = (len(old) - 1) // 3
    H = split["hydro"]
    M = split["temperature_divergence"]
    g = split["pressure_geopotential"]
    s = split["sigma_thickness"]
    rv, rd, rt = (split[f][:, n] for f in ("rayleigh_vor", "rayleigh_div", "newtonian_T"))
    lap = -n * (n + 1) / split["radius"] ** 2
    z, D, T, pi = old[:k], old[k : 2 * k], old[2 * k : 3 * k], old[-1]
    az, ad, at, ap = now[:k], now[k : 2 * k], now[2 * k : 3 * k], now[-1]
    # Independent explicit remainder for the given total continuous tendency.
    fz = total[:k] + rv * az
    fd = total[k : 2 * k] + rd * ad + lap * (H @ at + g * ap)
    ft = total[2 * k : 3 * k] + rt * at + M @ ad
    fp = total[-1] + s @ ad
    C = 1 + 2 * dt * rt
    HC = H * C[None, :] / C[:, None] if historical else H
    a = np.zeros((2 * k + 1, 2 * k + 1))
    a[:k, :k] = np.diag(1 + 2 * dt * rd)
    a[:k, k : 2 * k] = dt * lap * HC
    a[:k, -1] = dt * lap * g
    a[k : 2 * k, :k] = dt * M
    a[k : 2 * k, k : 2 * k] = np.diag(C)
    a[-1, :k] = dt * s
    a[-1, -1] = 1.0
    rhs = np.r_[(1 + dt * rd) * D + dt * fd, (1 + dt * rt) * T + dt * ft, pi + dt * fp]
    scaling = np.r_[np.full(k, 1e-6), np.ones(k), 1e-3]
    center = np.linalg.solve(a * scaling[None, :] / scaling[:, None], rhs / scaling) * scaling
    return np.r_[
        (z + 2 * dt * fz) / (1 + 2 * dt * rv),
        2 * center[:k] - D,
        2 * center[k : 2 * k] - T,
        2 * center[-1] - pi,
    ]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("damping_uniform", [False, True])
def test_historical_row_midpoint_against_independent_full_dense(reverse, damping_uniform):
    t, k, delta = 3, 4, 2400
    split = _make_split(t, k, reverse=reverse)
    if damping_uniform:
        split["newtonian_T"][:] = 4e-5
    stepper = _toy(t, k, delta, split)
    degree = _mode_degree(t)
    nm = len(degree)
    rng = np.random.default_rng(176)
    scales = np.r_[np.full(2 * k, 1e-6), np.ones(k), 1e-3]
    x = (rng.normal(size=(3 * k + 1, nm)) * scales[:, None]).ravel()
    state = stepper.start(x)
    had_row_difference = False
    for dt in (delta / 4, delta / 2, delta, delta):
        total = (rng.normal(size=(3 * k + 1, nm)) * scales[:, None] * 1e-5).ravel()
        prior, cur = (
            state.previous_spec.reshape(3 * k + 1, nm),
            state.current_spec.reshape(3 * k + 1, nm),
        )
        got = stepper.advance(state, total)
        expected = np.empty_like(prior)
        for i, n in enumerate(degree):
            expected[:, i] = _dense(
                prior[:, i], cur[:, i], total.reshape(prior.shape)[:, i], dt, n, split
            )
            standard = _dense(
                prior[:, i],
                cur[:, i],
                total.reshape(prior.shape)[:, i],
                dt,
                n,
                split,
                historical=False,
            )
            if not np.allclose(standard / scales, expected[:, i] / scales, rtol=1e-8, atol=1e-10):
                had_row_difference = True
        np.testing.assert_allclose(
            got.current_spec.reshape(prior.shape) / scales[:, None],
            expected / scales[:, None],
            rtol=1e-12,
            atol=1e-13,
        )
        state = got
    assert had_row_difference is not damping_uniform


@pytest.mark.parametrize("delta", [1200, 2400])
def test_bootstrap_regular_two_history_filter_and_exact_clock(delta):
    t, k = 1, 1
    stepper = _toy(t, k, delta)
    force = np.zeros(stepper.state_size)
    force[2 * stepper.nmodes] = 3.0
    s0 = stepper.start()
    s1 = stepper.advance(s0, force)
    s2 = stepper.advance(s1, force)
    assert (
        s1.bootstrap_stages == 1
        and s2.bootstrap_stages == 2
        and s1.nominal_step == s2.nominal_step == 0
    )
    np.testing.assert_array_equal(s0.current_spec, 0.0)
    np.testing.assert_array_equal(s2.previous_spec, 0.0)
    np.testing.assert_array_equal(s1.current_spec, delta / 2 * force)
    np.testing.assert_array_equal(s2.current_spec, delta * force)
    with pytest.raises(ValueError, match="initialization"):
        stepper.sample_clock(s1, total_days=2)
    assert stepper.sample_clock(s2, total_days=2).weight_seconds == 0
    s3 = stepper.advance(s2, force)
    np.testing.assert_array_equal(s3.current_spec, 2 * delta * force)
    np.testing.assert_allclose(s3.previous_spec, (18 / 19) * delta * force, rtol=2e-15)
    weights = [0, 0]
    counts = [0, 0]
    cur = s2
    for j in range(2 * 86400 // delta):
        sample = stepper.sample_clock(cur, total_days=2)
        assert sample.nominal_time_seconds == j * delta
        if sample.weight_seconds:
            weights[sample.day_index] += sample.weight_seconds
            counts[sample.day_index] += 1
        cur = stepper.advance(cur, force)
    assert counts == [86400 // delta - 1, 86400 // delta]
    assert weights == [86400 - delta, 86400]
    assert stepper.sample_clock(cur, total_days=2) is None
    # Deliberately historical one-sided filter: constant-forcing trend
    # converges to 36/37, not the exact continuous dt*f.
    # The parasitic mode is -(1-beta) = -18/19, so 800 extra
    # steps remove the analytically known residual transient instead of
    # loosening the floating-point comparison.
    for _ in range(800):
        cur = stepper.advance(cur, force)
    nxt = stepper.advance(cur, force)
    i = 2 * stepper.nmodes
    np.testing.assert_allclose(
        (nxt.current_spec[i] - cur.current_spec[i]) / (delta * force[i]), 36 / 37, rtol=1e-12
    )


def test_pressure_filter_in_physical_pa_retains_independent_histories():
    stepper = _toy(2, 2, 1200)
    nm = stepper.nmodes
    n = stepper.state_size
    f = np.zeros(n)
    f[-nm:] = np.linspace(1e-5, 1e-4, nm)
    s = stepper.start()
    a = stepper.advance(s, f)
    b = stepper.advance(a, f)
    np.testing.assert_array_equal(b.previous_pressure_anomaly_pa, 0.0)
    g = stepper.advance(b, f)
    expected = (1 - BETA) * b.current_pressure_anomaly_pa + BETA * b.previous_pressure_anomaly_pa
    np.testing.assert_allclose(g.previous_pressure_anomaly_pa, expected, rtol=2e-15)
    base = np.linspace(85000.0, 100000.0, nm).reshape(1, nm)
    np.testing.assert_allclose(g.previous_spec[-nm:], np.log1p(expected / base).ravel(), rtol=2e-15)
    wrong = (1 - BETA) * b.current_spec[-nm:] + BETA * b.previous_spec[-nm:]
    assert np.max(abs(g.previous_spec[-nm:] - wrong)) > 1e-5
    assert not np.shares_memory(g.previous_spec, g.current_spec)
    assert not np.shares_memory(g.previous_pressure_anomaly_pa, g.current_pressure_anomaly_pa)
    assert not g.current_spec.flags.writeable
    assert not g.previous_spec.flags.writeable
    assert not g.current_pressure_anomaly_pa.flags.writeable
    assert not g.previous_pressure_anomaly_pa.flags.writeable
    np.testing.assert_array_equal(b.previous_pressure_anomaly_pa, 0.0)


def test_invalid_inputs_pressure_and_factor_budget_are_transactional():
    with pytest.raises(ValueError, match="factors require"):
        _toy(2, 3, max_factor_bytes=647)
    limited = _toy(2, 3, max_factor_bytes=648)
    assert limited.factor_bytes == 648
    with pytest.raises(ValueError, match="dividing a day"):
        _toy(delta=1001)
    with pytest.raises(ValueError, match="dividing a day"):
        _toy(delta=86400)
    state = limited.start()
    other = _toy(2, 3)
    with pytest.raises(ValueError, match="originate"):
        other.advance(state, np.zeros(limited.state_size))
    with pytest.raises(ValueError, match="clock"):
        limited.advance(replace(state, nominal_step=1), np.zeros(limited.state_size))
    bad = np.zeros(limited.state_size)
    bad[-1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        limited.advance(state, bad)
    # New finite log-pressure coefficient but unrepresentable physical P:
    # neither the previous nor current history should be committed.
    bad[-1] = 1000.0
    with pytest.raises((FloatingPointError, ValueError)):
        limited.advance(state, bad)
    np.testing.assert_array_equal(state.current_spec, 0.0)
    np.testing.assert_array_equal(state.previous_spec, 0.0)
    np.testing.assert_array_equal(state.current_pressure_anomaly_pa, 0.0)
    np.testing.assert_array_equal(state.previous_pressure_anomaly_pa, 0.0)
    assert state.bootstrap_stages == state.nominal_step == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_native_gaussian_pressure_history_and_modern_operator_unchanged(reverse):
    t, k = 7, 3
    delta = 600
    sigma = np.array([0.82, 0.49, 0.14])
    half = np.array([1.0, 0.65, 0.31, 0.0])
    if reverse:
        sigma, half = sigma[::-1], half[::-1]
    with DryLBM(truncation=t, nlev=k, sigma=sigma, sigma_half=half, num_threads=1) as model:
        shape = (k, model.nlat, model.nlon)
        lat = np.deg2rad(model.lat)[:, None]
        lon = np.deg2rad(model.lon)[None, :]
        base = 91000.0 + 4000 * np.sin(lat) * np.cos(lon)
        model.set_basic_state(
            u=np.zeros(shape), v=np.zeros(shape), T=np.full(shape, 280.0), ps=base
        )
        split = _make_split(t, k, zeros=True)
        split["sigma_thickness"] = abs(np.diff(half))
        stepper = LegacyTwoLevelTime.from_model(model, delta=delta, **split)
        x0 = np.zeros(model.state_size)
        # A smooth finite perturbation gives a genuine Gaussian transform:
        # include the highest-latitude bands and mean pressure coefficient.
        x0[-model.nmodes :] = model.grid_to_spec_2d(
            0.005 + 0.004 * np.sin(lat) + 0.002 * np.cos(lat) * np.cos(lon)
        )
        forcing = np.zeros_like(x0)
        forcing[-model.nmodes] = 2e-7
        state = stepper.start(x0)
        for dt in (delta / 4, delta / 2, delta, delta):
            xu = state.current_spec.copy()
            tendency = model.apply_operator(xu) + forcing
            got = stepper.advance(state, tendency)
            # With zero H, M, g and damping, only the column-continuity
            # pi_t = -s @ D remains in the chosen implicit fast split.
            # Derive its correction independently from the D midpoint.
            expected_state = (state.previous_spec + 2 * dt * tendency).reshape(
                3 * k + 1, model.nmodes
            )
            A = state.current_spec.reshape(expected_state.shape)
            B = state.previous_spec.reshape(expected_state.shape)
            total = tendency.reshape(expected_state.shape)
            midpoint = B[k : 2 * k] + dt * total[k : 2 * k]
            expected_state[-1] += 2 * dt * split["sigma_thickness"] @ (A[k : 2 * k] - midpoint)
            np.testing.assert_allclose(
                got.current_spec, expected_state.ravel(), rtol=2e-14, atol=1e-15
            )
            pactual = base * np.expm1(model.spec_to_grid_2d(got.current_spec[-model.nmodes :]))
            np.testing.assert_allclose(
                got.current_pressure_anomaly_pa, pactual, rtol=2e-14, atol=1e-10
            )
            if state.bootstrap_stages == 2:
                expected = (
                    BETA * state.previous_pressure_anomaly_pa
                    + (1 - BETA) * state.current_pressure_anomaly_pa
                )
                np.testing.assert_allclose(
                    got.previous_pressure_anomaly_pa, expected, rtol=2e-14, atol=1e-10
                )
                projected = model.grid_to_spec_2d(np.log1p(expected / base))
                np.testing.assert_allclose(
                    got.previous_spec[-model.nmodes :], projected, rtol=2e-14, atol=1e-15
                )
            np.testing.assert_array_equal(state.current_spec, xu)
            np.testing.assert_array_equal(model.apply_operator(xu) + forcing, tendency)
            state = got


def test_unrepresentable_absolute_pressure_and_fractional_clock_fail_closed():
    split = _make_split(1, 1, zeros=True)
    stepper = LegacyTwoLevelTime(
        truncation=1,
        delta=1200,
        basic_pressure_pa=np.full((1, 4), 0.75 * np.finfo(np.float64).max),
        synthesize_log_pressure=lambda x: x.reshape(1, 4),
        analyze_log_pressure=lambda x: x.ravel(),
        **split,
    )
    x = np.zeros(stepper.state_size)
    x[-4:] = 0.5
    # The anomaly alone is finite, but the absolute pressure is not.
    with pytest.raises((FloatingPointError, ValueError)):
        stepper.start(x)
    start = stepper.start()
    ready = stepper.advance(stepper.advance(start, np.zeros_like(x)), np.zeros_like(x))
    with pytest.raises(ValueError, match="clock"):
        stepper.sample_clock(replace(ready, nominal_step=0.5), total_days=1)
    np.testing.assert_array_equal(start.current_spec, 0.0)


@pytest.mark.parametrize("reverse", [False, True])
def test_packed_modal_chunks_independent_full_coupled_system(reverse):
    # T23 has 576 real packed modes and traverses the internal chunk boundary.
    # A degree appears throughout the m-major storage; do not infer a factor
    # from contiguous chunk index. Both orientations and every real coefficient
    # exercise distinct pivots/damping and the independent full coupled solve.
    t, k, delta = 23, 3, 1200
    split = _make_split(t, k, reverse=reverse)
    stepper = _toy(t, k, delta, split)
    nm = stepper.nmodes
    scales = np.r_[np.full(2 * k, 1e-6), np.ones(k), 1e-3]
    rng = np.random.default_rng(1729)
    state = stepper.start((rng.normal(size=(3 * k + 1, nm)) * scales[:, None]).ravel())
    assert stepper.factor_bytes == 3 * (t + 1) * k * k * 8
    for dt in (delta / 4, delta / 2, delta, delta):
        force = rng.normal(size=(3 * k + 1, nm)) * scales[:, None] * 1e-5
        previous = state.previous_spec.reshape(3 * k + 1, nm).copy()
        current = state.current_spec.reshape(previous.shape).copy()
        next_state = stepper.advance(state, force.ravel())
        expected = np.column_stack(
            [
                _dense(previous[:, i], current[:, i], force[:, i], dt, n, split)
                for i, n in enumerate(_mode_degree(t))
            ]
        )
        np.testing.assert_allclose(
            next_state.current_spec.reshape(previous.shape) / scales[:, None],
            expected / scales[:, None],
            rtol=2e-12,
            atol=2e-13,
        )
        np.testing.assert_array_equal(state.previous_spec.reshape(previous.shape), previous)
        np.testing.assert_array_equal(state.current_spec.reshape(previous.shape), current)
        state = next_state


def test_packed_modal_chunks_concurrent_local_scratch():
    from concurrent.futures import ThreadPoolExecutor

    t, k = 23, 3
    stepper = _toy(t, k, split=_make_split(t, k))
    rng = np.random.default_rng(481)
    scales = np.repeat(np.r_[np.full(2 * k, 1e-6), np.ones(k), 1e-3], stepper.nmodes)
    histories = [stepper.start(scales * rng.normal(size=stepper.state_size)) for _ in range(3)]
    forces = [scales * 1e-5 * rng.normal(size=stepper.state_size) for _ in histories]

    def run_one(pair):
        state, force = pair
        for _ in range(5):
            state = stepper.advance(state, force)
        return state

    pairs = list(zip(histories, forces, strict=True))
    expected = list(map(run_one, pairs))
    with ThreadPoolExecutor(max_workers=3) as pool:
        observed = list(pool.map(run_one, pairs))
    for a, b in zip(expected, observed, strict=True):
        for field in (
            "current_spec",
            "previous_spec",
            "current_pressure_anomaly_pa",
            "previous_pressure_anomaly_pa",
        ):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


@pytest.mark.parametrize("t,k", [(1, 1), (3, 4), (7, 3), (23, 3)])
def test_packed_midpoint_does_not_contract_empty_triangular_tail(t, k, monkeypatch):
    # Each mode chunk uses one nonempty batched einsum contraction for K>1
    # and a direct scalar multiplication (zero einsum calls) for K=1.
    original = np.einsum
    calls = []

    def nonempty_only(subscripts, a, b, *args, **kwargs):
        assert a.size and b.size, "midpoint attempted an empty contraction"
        assert a.ndim == 3 and a.shape[1:] == (k, k)
        assert b.shape == (k, a.shape[0])
        calls.append((a.shape, b.shape))
        return original(subscripts, a, b, *args, **kwargs)

    monkeypatch.setattr(np, "einsum", nonempty_only)
    split = _make_split(t, k)
    delta = 1200
    stepper = _toy(t, k, delta, split)
    nm = stepper.nmodes
    scales = np.r_[np.full(2 * k, 1e-6), np.ones(k), 1e-3]
    rng = np.random.default_rng(651)
    state = stepper.start((rng.normal(size=(3 * k + 1, nm)) * scales[:, None]).ravel())
    for dt in (delta / 4, delta / 2, delta, delta):
        force = rng.normal(size=(3 * k + 1, nm)) * scales[:, None] * 1e-5
        prior = state.previous_spec.reshape(3 * k + 1, nm)
        current = state.current_spec.reshape(prior.shape)
        expected = np.column_stack(
            [
                _dense(prior[:, i], current[:, i], force[:, i], dt, n, split)
                for i, n in enumerate(_mode_degree(t))
            ]
        )
        state = stepper.advance(state, force.ravel())
        np.testing.assert_allclose(
            state.current_spec.reshape(prior.shape) / scales[:, None],
            expected / scales[:, None],
            rtol=2e-12,
            atol=2e-13,
        )
    if k > 1:
        width = min(nm, max(1, min(512, 2 * 1024 * 1024 // (8 * (k * k + 24 * k)))))
    else:
        width = min(nm, max(2 * t + 1, min(512, 2 * 1024 * 1024 // (8 * k * 24))))
    chunks_per_step = (nm + width - 1) // width
    assert len(calls) == (4 * chunks_per_step if k > 1 else 0)


def test_legacy_two_level_time_inverse_plan_preserves_triangular_solver(monkeypatch):
    try:
        import scipy.linalg.lapack as lapack
    except ImportError:
        lapack = None

    def forbid_dgetrs(*args, **kwargs):
        raise AssertionError("LegacyTwoLevelTime must not invoke scipy.linalg.lapack.dgetrs")

    with monkeypatch.context() as ctx:
        if lapack is not None:
            ctx.setattr(lapack, "dgetrs", forbid_dgetrs)
        t, k, delta = 3, 4, 1200
        split = _make_split(t, k)
        stepper = _toy(t, k, delta, split)
        assert all(plan[0] == "inv" for plan in stepper._plans.values())
        from openlbm.legacy_history import _ModeLU

        hm = split["hydro"] @ split["temperature_divergence"]
        eye = np.eye(k, dtype=np.float64)
        for dt, plan in stepper._plans.items():
            invs = plan[1]
            for j in range(t + 1):
                b = 1 + 2 * dt * split["rayleigh_div"][:, j]
                c = 1 + 2 * dt * split["newtonian_T"][:, j]
                a = np.diag(b * c) - (dt * stepper._lap[j]) * dt * (
                    hm + np.outer(c * split["pressure_geopotential"], split["sigma_thickness"])
                )
                np.testing.assert_array_equal(invs[j], _ModeLU(a).solve(eye))


@pytest.mark.parametrize("kappa", [1e8, 1e10])
def test_ill_conditioned_spd_coupling_falls_back_to_lu_with_tight_residual(kappa):
    # A legal positive-definite nonsingular 4x4 coupling with high condition
    # number would lose 8-10 digits via cached inverse multiplication, so
    # LegacyTwoLevelTime must fall back to partial-pivoting LU and account for
    # the actual LU + permutation bytes.
    t, k, delta = 1, 4, 1200
    radius = 6371000.0
    q, _ = np.linalg.qr(
        np.array(
            [
                [1.0, 1.0, 1.0, 1.0],
                [1.0, -1.0, 1.0, -1.0],
                [1.0, 1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0, 1.0],
            ]
        )
    )
    scale = 1.0 / (2.0 * (delta / radius) ** 2)
    hm_target = q @ np.diag(np.array([kappa, 1e4, 1e2, 0.0]) * scale) @ q.T
    zeros_d = np.zeros((k, t + 1))
    split = dict(
        radius=radius,
        hydro=np.eye(k),
        temperature_divergence=hm_target,
        pressure_geopotential=np.zeros(k),
        sigma_thickness=np.full(k, 1.0 / k),
        rayleigh_vor=zeros_d,
        rayleigh_div=zeros_d,
        newtonian_T=zeros_d,
    )
    expected_lu_bytes = 3 * (t + 1) * (k * k + k) * 8
    with pytest.raises(ValueError, match="factors require"):
        _toy(t, k, delta, split, max_factor_bytes=expected_lu_bytes - 1)
    stepper = _toy(t, k, delta, split, max_factor_bytes=expected_lu_bytes)
    assert stepper.factor_bytes == expected_lu_bytes
    assert all(plan[0] == "lu" for plan in stepper._plans.values())

    # Verify the midpoint divergence solve achieves machine-precision relative
    # residual on the coupled 4x4 SPD block for degree 1 across all stages,
    # whereas an explicit inverse contraction loses 8-10 digits.
    from openlbm.legacy_history import _ModeLU

    nm = stepper.nmodes
    d_mid_true = np.array([1.0, -0.5, 0.25, -1.0])
    previous = np.zeros((3 * k + 1, nm))
    current = np.zeros((3 * k + 1, nm))
    max_inv_rel_residual = 0.0
    for stage_dt in (delta / 4, delta / 2, float(delta)):
        a = np.eye(k) - (stage_dt * stepper._lap[1]) * stage_dt * hm_target
        rhs_target = a @ d_mid_true
        tendency = np.zeros((3 * k + 1, nm))
        # With zero previous/current state and zero damping/g, rhs = dt * tendency_D.
        # Mode index 1 has degree 1.
        tendency[k : 2 * k, 1] = rhs_target / stage_dt
        out = stepper._advance_mode_groups(
            previous.ravel(), current.ravel(), tendency.ravel(), stage_dt
        ).reshape(3 * k + 1, nm)
        # Since D_previous = 0, out_D = 2 * D_mid.
        d_mid_got = 0.5 * out[k : 2 * k, 1]
        rel_residual = np.linalg.norm(a @ d_mid_got - rhs_target) / np.linalg.norm(rhs_target)
        assert rel_residual < 1e-14

        lu = _ModeLU(a)
        rhs_used = stage_dt * tendency[k : 2 * k, 1]
        np.testing.assert_allclose(d_mid_got, lu.solve(rhs_used), rtol=1e-13, atol=1e-13)
        inv_a = lu.solve(np.eye(k))
        inv_res = np.linalg.norm(a @ (inv_a @ rhs_used) - rhs_used) / np.linalg.norm(rhs_used)
        max_inv_rel_residual = max(max_inv_rel_residual, float(inv_res))
    assert max_inv_rel_residual > 1e-9


def test_high_level_t31l192_peak_scratch_stays_bounded():
    import tracemalloc

    t, k, delta = 31, 192, 1200
    split = _make_split(t, k, zeros=True)
    stepper = _toy(t, k, delta, split)
    assert all(plan[0] == "inv" for plan in stepper._plans.values())
    assert stepper.factor_bytes == 3 * (t + 1) * k * k * 8

    x = np.zeros(stepper.state_size)
    f = np.zeros(stepper.state_size)
    # Warm up once before measuring peak allocation of _advance_mode_groups.
    _ = stepper._advance_mode_groups(x, x, f, float(delta))
    tracemalloc.start()
    tracemalloc.reset_peak()
    out = stepper._advance_mode_groups(x, x, f, float(delta))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # The returned state array is (3*192 + 1) * 1024 * 8 ~= 4.51 MiB; bounding
    # the K^2 inverse block gather keeps total peak allocation well below the
    # 23 MiB unbounded regression (within ~2.5 MiB above the output buffer).
    out_bytes = out.nbytes
    assert peak - out_bytes < 2.5 * 1024 * 1024
    assert peak < 8.0 * 1024 * 1024


def test_copy_f64_actionable_errors_for_all_branches():
    from openlbm.legacy_history import _copy_f64

    # 1. Masked entries
    masked = np.ma.array([1.0, 2.0, 3.0], mask=[False, True, True])
    with pytest.raises(ValueError) as exc:
        _copy_f64(masked, "forcing_spec", (3,))
    msg = str(exc.value)
    assert "forcing_spec" in msg and "unmasked" in msg and "2 masked entries" in msg
    assert "(3,)" in msg and "float64" in msg and "fill or unmask" in msg

    # 2. Complex dtype
    complex_arr = np.array([1.0 + 2.0j, 3.0 + 0.0j], dtype=np.complex128)
    with pytest.raises(ValueError) as exc:
        _copy_f64(complex_arr, "forcing_spec", (2,))
    msg = str(exc.value)
    assert "forcing_spec" in msg and "complex dtype" in msg and "complex128" in msg
    assert "(2,)" in msg and "real" in msg

    # 3. Non-numeric dtype (bool and string)
    for arr, expected_dtype in (
        (np.array([True, False]), "bool"),
        (np.array(["a", "b"]), "<U1"),
    ):
        with pytest.raises(ValueError) as exc:
            _copy_f64(arr, "forcing_spec", (2,))
        msg = str(exc.value)
        assert "forcing_spec" in msg and "non-numeric dtype" in msg
        assert expected_dtype in msg and "(2,)" in msg and "convert" in msg

    # 4. Shape mismatch
    wrong_shape = np.zeros((2, 3), dtype=np.float32)
    with pytest.raises(ValueError) as exc:
        _copy_f64(wrong_shape, "forcing_spec", (2, 4))
    msg = str(exc.value)
    assert "forcing_spec" in msg and "wrong shape" in msg
    assert "expected (2, 4)" in msg and "got (2, 3)" in msg and "float32" in msg

    # 5. Non-finite values
    nonfinite = np.array([1.0, np.nan, np.inf], dtype=np.float64)
    with pytest.raises(ValueError) as exc:
        _copy_f64(nonfinite, "forcing_spec", (3,))
    msg = str(exc.value)
    assert "forcing_spec" in msg and "finite values" in msg and "2 non-finite values" in msg
    assert "(3,)" in msg and "float64" in msg and "NaN or Inf" in msg
