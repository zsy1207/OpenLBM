"""Independent mathematical and native regressions for the opt-in post-step."""

import numpy as np
import pytest
from openlbm import DryLBM
from openlbm.legacy_time import LegacyVerticalDiffusion

DT = 1800.0
SIGMA = np.array([0.91, 0.63, 0.22, 0.02])
HALF = np.array([1.0, 0.8, 0.45, 0.1, 0.0])


def _dense_reference(sigma, half, tau, dt):
    """Independent row-by-row second-difference matrix and dense solve."""
    if sigma[0] < sigma[-1]:
        return _dense_reference(
            sigma[::-1], half[::-1], np.broadcast_to(tau, sigma.shape)[::-1], dt
        )[::-1, ::-1]
    n = sigma.size
    a = np.eye(n)
    if n == 1:
        return a
    distances = np.r_[1.0 - sigma[0], sigma[:-1] - sigma[1:], sigma[-1]]
    tau = np.broadcast_to(tau, sigma.shape)
    for k in range(n):
        factor = dt / (86400.0 * tau[k] * (half[k] - half[k + 1]))
        for direction, distance in ((-1, distances[k]), (1, distances[k + 1])):
            j = k + direction
            if j < 0:
                j = 1
            elif j == n:
                j = n - 2
            coefficient = factor / distance
            a[k, k] += coefficient
            a[k, j] -= coefficient
    return np.linalg.solve(a, np.eye(n))


def _factor(t, *, sigma=SIGMA, half=HALF, dt=DT, vor=1000.0, div=1000.0, temp=1000.0):
    return LegacyVerticalDiffusion(
        truncation=t,
        sigma=sigma,
        sigma_half=half,
        delta=dt,
        vor_tau_days=vor,
        div_tau_days=div,
        temperature_tau_days=temp,
    )


def _degree(t):
    # Explicit (m,n,part) enumeration, independent of implementation slices.
    return np.array(
        [n for m in range(t + 1) for n in range(m, t + 1) for _ in range(1 if m == 0 else 2)]
    )


@pytest.mark.parametrize("t", [1, 2, 7])
@pytest.mark.parametrize("reverse", [False, True])
def test_dense_reference_and_degree_exceptions(t, reverse):
    sigma, half = (SIGMA[::-1], HALF[::-1]) if reverse else (SIGMA, HALF)
    tau = np.array([1000.0, 500.0, 1200.0, 800.0])
    if reverse:
        tau = tau[::-1]
    factor = _factor(t, sigma=sigma, half=half, vor=tau, div=None, temp=1.7)
    n = len(sigma)
    m = (t + 1) ** 2
    rng = np.random.default_rng(901)
    x = rng.standard_normal((3 * n + 1, m))
    before = x.copy()
    got = factor.apply(x.ravel()).reshape(x.shape)
    np.testing.assert_array_equal(x, before)
    ref = before.copy()
    wind = _degree(t) > 1
    ref[:n, wind] = _dense_reference(sigma, half, tau, DT) @ before[:n, wind]
    ref[2 * n : 3 * n] = _dense_reference(sigma, half, 1.7, DT) @ before[2 * n : 3 * n]
    np.testing.assert_allclose(got, ref, rtol=3e-14, atol=2e-15)
    np.testing.assert_array_equal(got[:n, ~wind], before[:n, ~wind])
    np.testing.assert_array_equal(got[n : 2 * n], before[n : 2 * n])
    np.testing.assert_array_equal(got[-1], before[-1])
    assert not np.shares_memory(x, got)


def test_two_level_single_delta_analytic_and_temperature_degree_zero():
    s = np.array([0.75, 0.25])
    h = np.array([1.0, 0.5, 0.0])
    delta = 720.0
    factor = _factor(2, sigma=s, half=h, dt=delta, vor=1.0, div=1.0, temp=1.0)
    x = np.tile(np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 9.0])[:, None], (1, 9))
    # With two equal layers the nonconstant mode has eigenvalue -24/day.
    expected = np.array([1.0, -1.0]) / (1 + 24 * delta / 86400)
    got = factor.apply(x.ravel()).reshape(x.shape)
    for offset in [0, 2]:
        degree = _degree(2)
        np.testing.assert_array_equal(
            got[offset : offset + 2, degree <= 1], x[offset : offset + 2, degree <= 1]
        )
        np.testing.assert_allclose(
            got[offset : offset + 2, degree >= 2],
            np.broadcast_to(expected[:, None], (2, 5)),
            rtol=2e-15,
        )
    np.testing.assert_allclose(got[4:6], np.broadcast_to(expected[:, None], (2, 9)), rtol=2e-15)
    np.testing.assert_array_equal(got[6], x[6])


def test_constant_invariant_and_historical_nonconservative_boundary():
    n, m = SIGMA.size, 9
    factor = _factor(2, temp=0.2)
    rng = np.random.default_rng(822)
    x = np.repeat(rng.normal(size=(4, m)), n, axis=0)[: 3 * n + 1]
    np.testing.assert_allclose(factor.apply(x.ravel()), x.ravel(), rtol=2e-15, atol=2e-15)
    state = np.zeros((3 * n + 1, m))
    state[2 * n : 3 * n, 0] = np.array([1.0, 0.0, 0.0, 0.0])
    got = factor.apply(state.ravel()).reshape(state.shape)
    analytic = _dense_reference(SIGMA, HALF, 0.2, DT) @ state[2 * n : 3 * n, 0]
    np.testing.assert_allclose(got[2 * n : 3 * n, 0], analytic, atol=1e-15, rtol=2e-15)
    ds = -np.diff(HALF)
    # This is not a modern conservative finite-volume flux closure.
    assert abs(ds @ analytic - ds @ state[2 * n : 3 * n, 0]) > 1e-3


@pytest.mark.parametrize("half", [np.array([1.0, 0.0]), np.array([0.0, 1.0])])
def test_one_layer_identity(half):
    factor = _factor(3, sigma=np.array([0.43]), half=half)
    x = np.arange(4 * 16, dtype=float)
    got = factor.apply(x)
    np.testing.assert_array_equal(got, x)
    assert not np.shares_memory(got, x)


def test_thin_but_representable_layer_preserves_constants_and_finite_values():
    # A stiff, nonuniform artificial grid. A naïve diagonal subtraction in
    # the Thomas scheme can lose the identity contribution in this regime.
    sigma = np.array([0.75, 0.25, 1e-150])
    half = np.array([1.0, 0.5, 2e-150, 0.0])
    factor = _factor(2, sigma=sigma, half=half, temp=1.0)
    x = np.ones((10, 9))
    np.testing.assert_allclose(factor.apply(x.ravel()), x.ravel(), rtol=3e-14, atol=1e-14)
    data = np.arange(90, dtype=float)
    y = factor.apply(data)
    assert np.isfinite(y).all()
    # Respect the maximum principle for each temperature column.
    a = data.reshape(10, 9)[6:9]
    b = y.reshape(10, 9)[6:9]
    assert np.all(b >= a.min(axis=0) - 1e-12) and np.all(b <= a.max(axis=0) + 1e-12)


@pytest.mark.parametrize("dt", [0.0, -1.0, np.inf, np.nan, True])
def test_invalid_delta(dt):
    with pytest.raises(ValueError, match="delta"):
        _factor(2, dt=dt)


@pytest.mark.parametrize(
    "tau", [0.0, -1.0, np.inf, np.nan, [1.0, 2.0], [1.0, 1.0, 0.0, 1.0], [1.0], 1 + 2j]
)
def test_tau_validation(tau):
    with pytest.raises(ValueError, match="timescale"):
        _factor(2, vor=tau)


def test_invalid_geometry_and_state_fail_before_mutation():
    with pytest.raises(ValueError, match="bracket"):
        _factor(2, sigma=[0.9, 0.63, 0.22, 0.02], half=HALF[::-1])
    with pytest.raises(ValueError, match="representable"):
        _factor(2, sigma=[0.75, 0.25, 1e-200], half=[1.0, 0.5, 2e-200, 0.0])
    factor = _factor(2)
    x = np.zeros(13 * 9)
    x[-1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        factor.apply(x)
    assert np.isnan(x[-1])
    with pytest.raises(ValueError, match="packed vector"):
        factor.apply(np.zeros(5))


@pytest.mark.parametrize("reverse", [False, True])
def test_actual_native_modern_step_and_poststep_keep_contract_separate(reverse):
    sigma, half = (SIGMA[::-1], HALF[::-1]) if reverse else (SIGMA, HALF)
    t = 3
    with DryLBM(
        truncation=t, nlev=len(sigma), sigma=sigma, sigma_half=half, num_threads=1
    ) as model:
        model.set_basic_state_rest()
        factor = LegacyVerticalDiffusion.from_model(
            model, delta=DT, vor_tau_days=1000.0, div_tau_days=1000.0, temperature_tau_days=1000.0
        )
        state = np.zeros(model.state_size)
        f = np.zeros_like(state).reshape(3 * model.nlev + 1, model.nmodes)
        f[2 * model.nlev : 3 * model.nlev, 2] = np.linspace(-1e-6, 1e-6, model.nlev)
        f = f.ravel()
        modern, info = model.integrate_spec(x0_spec=state, f_spec=f, dt=DT, nsteps=1)
        split = factor.step(model, x0_spec=state, f_spec=f)
        assert split.modern_step_info.converged and split.modern_step_info.iterations == 1
        assert split.modern_step_info.rel_residual == info.rel_residual
        assert split.modern_step_info.abs_residual == info.abs_residual
        n = model.nlev
        m = model.nmodes
        ref = modern.reshape(3 * n + 1, m).copy()
        P = _dense_reference(sigma, half, 1000.0, DT)
        idx = _degree(t) > 1
        ref[:n, idx] = P @ ref[:n, idx]
        ref[n : 2 * n, idx] = P @ ref[n : 2 * n, idx]
        ref[2 * n : 3 * n] = P @ ref[2 * n : 3 * n]
        np.testing.assert_allclose(split.state_spec, ref.ravel(), rtol=3e-14, atol=1e-16)
        np.testing.assert_array_equal(state, 0.0)
        again, _ = model.integrate_spec(x0_spec=state, f_spec=f, dt=DT, nsteps=1)
        np.testing.assert_array_equal(again, modern)
        disabled = LegacyVerticalDiffusion.from_model(model, delta=DT).step(
            model, x0_spec=state, f_spec=f
        )
        np.testing.assert_array_equal(disabled.state_spec, modern)
        foreign = _factor(t, dt=DT, sigma=sigma[::-1], half=half[::-1])
        with pytest.raises(ValueError, match="actual grid"):
            foreign.step(model, x0_spec=state, f_spec=f)


@pytest.mark.parametrize("truncation", [0, 257, True, np.bool_(True), 2.5])
def test_invalid_truncation(truncation):
    with pytest.raises(ValueError, match="truncation"):
        _factor(truncation)


def test_extended_precision_input_is_validated_before_narrowing():
    if np.finfo(np.longdouble).max <= np.finfo(np.float64).max:
        pytest.skip("platform has no wider floating-point type")
    factor = _factor(2)
    data = np.zeros(13 * 9, dtype=np.longdouble)
    data[0] = np.finfo(np.longdouble).max
    with pytest.raises(ValueError, match="float64 range"):
        factor.apply(data)
    assert np.isfinite(data[0])
