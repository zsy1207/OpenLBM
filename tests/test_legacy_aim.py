"""Public synthetic AIM diagnostic tests; no restricted old source or data."""

import numpy as np
import pytest
from openlbm import DryLBM
from openlbm.legacy_aim import LegacyAIMDry
from openlbm.legacy_history import LegacyTwoLevelTime
from openlbm.legacy_time import LegacyVerticalDiffusion
from openlbm.legacy_tintgr import historical_dry_gravity_split, historical_dry_rates


def _model(
    *, zonal=False, reverse=False, zonal_ps=False, nonzonal_T=False, physical_constants=None
):
    sigma = np.array([0.86, 0.51, 0.14])
    half = np.array([1.0, 0.70, 0.30, 0.0])
    if reverse:
        sigma, half = sigma[::-1], half[::-1]
    model = DryLBM(
        truncation=3,
        nlev=3,
        sigma=sigma,
        sigma_half=half,
        num_threads=1,
        vertical_scheme="ARAKAWA_SUAREZ",
        hdiff_order=2,
        hdiff_efold_sec=86400.0,
        hdiff_momentum_mode="historical_shifted",
        rayleigh_vor=np.full(3, 2e-6),
        rayleigh_div=np.full(3, 3e-6),
        newtonian_T=np.array([4e-6, 5e-6, 6e-6])[::-1] if reverse else np.array([4e-6, 5e-6, 6e-6]),
        pi_damping=0.0,
        transient_only=True,
        physical_constants=physical_constants,
    )
    lat, lon = np.meshgrid(np.deg2rad(model.lat), np.deg2rad(model.lon), indexing="ij")
    temp = (
        220
        + 50 * model.sigma[:, None, None]
        + np.broadcast_to(3 * np.sin(lat), (3, model.nlat, model.nlon))
    )
    u = np.broadcast_to((4 + model.sigma[:, None, None]) * np.cos(lat), temp.shape).copy()
    v = np.zeros_like(u)
    ps = np.full(lat.shape, 100000.0)
    if zonal_ps:
        ps += 500 * (3 * np.sin(lat) ** 2 - 1) / 2
    if not zonal:
        if nonzonal_T:
            temp += 8.0 * np.cos(lat) * np.cos(lon)
        u += 0.4 * np.cos(lat) * np.cos(lon)
        v += 0.3 * np.cos(lat) * np.sin(lon)
        ps += 500 * np.cos(lat) * np.cos(lon)
    model.set_basic_state(u=u, v=v, T=temp, ps=ps, warn_subtruncation=False)
    return model


def _aim(model, **kwargs):
    return LegacyAIMDry(
        model,
        delta=2400.0,
        classic_omit_cross_ke=True,
        subtract_arithmetic_temperature_mean=True,
        vor_tau_days=1000.0,
        div_tau_days=1000.0,
        temperature_tau_days=1000.0,
        **kwargs,
    )


def _state(model, rng):
    scale = np.repeat([1e-6] * 6 + [1.0] * 3 + [1e-3], model.nmodes)
    x = scale * rng.normal(size=model.state_size)
    x[:: model.nmodes] = 0
    return x, scale


@pytest.mark.parametrize("reverse", [False, True])
def test_projected_discrete_linearity_and_no_default_change(reverse):
    with _model(reverse=reverse) as model:
        x, scale = _state(model, np.random.default_rng(18))
        y, _ = _state(model, np.random.default_rng(19))
        ordinary = model.apply_operator(x)
        a = _aim(model)
        out = a.apply_operator(x)
        assert np.all(out[:: model.nmodes] == 0)
        np.testing.assert_allclose(
            a.apply_operator(0.7 * x - 0.4 * y) / scale,
            (0.7 * out - 0.4 * a.apply_operator(y)) / scale,
            rtol=2e-11,
            atol=1e-14,
        )
        assert np.linalg.norm((out - ordinary) / scale) > 1e-7
        np.testing.assert_array_equal(model.apply_operator(x), ordinary)
        x2 = x.copy()
        x2[:: model.nmodes] = 1
        with pytest.raises(ValueError, match="degree-zero"):
            a.apply_operator(x2)
        np.testing.assert_array_equal(a.project(x2), x)
        with pytest.raises(ValueError, match="zonal"):
            a.sample_zonal_full_tendency(x, nstp=2)


def test_zonal_stage_choice_forcing_and_direct_full_block_oracle():
    with _model(zonal=True) as model:
        a = _aim(model, experimental_pressure_forcing=True)
        x, scale = _state(model, np.random.default_rng(71))
        y1 = a.sample_zonal_full_tendency(x, nstp=1)
        np.testing.assert_array_equal(y1, a.apply_operator(x))
        y2 = a.sample_zonal_full_tendency(x, nstp=2)
        assert np.linalg.norm((y1 - y2) / scale) > 1e-7
        with pytest.raises(ValueError, match="nstp"):
            a.sample_zonal_full_tendency(x, nstp=3)
        # Independent MODFRC full coupled block, not candidate's degree Schur.
        cfg = model.get_physical_config()
        K = model.nlev
        nm = model.nmodes
        dt = a.delta
        H, M, g, s, _ = historical_dry_gravity_split(
            model.sigma,
            model.sigma_half,
            model.get_basic_state()["T"],
            r_gas=cfg["r_gas"],
            cp=cfg["cp"],
        )
        f = x.reshape(3 * K + 1, nm) * 1e-6
        ref = f.copy()
        degrees = [
            n
            for m in range(model.truncation + 1)
            for n in range(m, model.truncation + 1)
            for _ in range(1 if m == 0 else 2)
        ]
        drag = model.get_damping_profiles()
        for j, n in enumerate(degrees):
            if n == 0:
                continue
            ell = n * (n + 1)
            maxell = model.truncation * (model.truncation + 1)
            hT = (ell / maxell) ** 2 / 86400
            hw = max(ell**2 - 4, 0) / maxell**2 / 86400
            B = 1 + 2 * dt * (drag["rayleigh_div"] + hw)
            C = 1 + 2 * dt * (drag["newtonian_T"] + hT)
            lap = -ell / cfg["radius"] ** 2
            weighted_H = H * C[None, :] / C[:, None]
            block = np.block(
                [
                    [np.diag(B), dt * lap * weighted_H, dt * lap * g[:, None]],
                    [dt * M, np.diag(C), np.zeros((K, 1))],
                    [dt * s[None, :], np.zeros((1, K)), np.ones((1, 1))],
                ]
            )
            rhs = dt * np.r_[f[K : 2 * K, j], f[2 * K : 3 * K, j], f[-1, j]]
            vscale = np.r_[np.full(K, 1e-6), np.ones(K), 1e-3]
            center = (
                np.linalg.solve(block * vscale[None, :] / vscale[:, None], rhs / vscale) * vscale
            )[:K]
            ref[K : 2 * K, j] = center / dt
            ref[2 * K : 3 * K, j] = f[2 * K : 3 * K, j] - M @ center
            ref[-1, j] = f[-1, j] - s @ center
        out = a.modify_forcing(f.ravel())
        np.testing.assert_allclose(out / scale, ref.ravel() / scale, rtol=5e-13, atol=1e-18)
        assert np.linalg.norm((out - f.ravel()) / scale) > 1e-8
        np.testing.assert_array_equal(out[: K * nm], f.ravel()[: K * nm])
        no_pressure = _aim(model)
        with pytest.raises(ValueError, match="pressure forcing"):
            no_pressure.modify_forcing(f.ravel())
        f[-1] = 0
        np.testing.assert_array_equal(
            no_pressure.modify_forcing(f.ravel()), a.modify_forcing(f.ravel())
        )


def test_pressure_grid_update_norm_and_revision():
    with _model() as model:
        a = _aim(model)
        x, _ = _state(model, np.random.default_rng(5))
        zero = np.zeros_like(x)
        out = a.grid_response(x)
        pi = model.spec_to_grid_2d(x[-model.nmodes :])
        basic = model.get_basic_state()
        ps = basic["ps"]
        np.testing.assert_allclose(out["ps_Pa"], ps * np.expm1(pi), rtol=1e-14, atol=0)
        ground = int(np.argmax(model.sigma))
        cp = model.get_physical_config()["cp"]
        r = model.get_physical_config()["r_gas"]
        mixed = 0.5 * (out["u"] ** 2 + out["v"] ** 2) + cp * np.abs(out["T"])
        press = r * basic["T"][ground] * np.abs(out["ps_Pa"]) / ps
        ref = np.concatenate((mixed, mixed[..., :1]), axis=-1).sum()
        ref += np.concatenate((press, press[..., :1]), axis=-1).sum()
        assert a.update_norm(zero, x) == pytest.approx(ref, rel=1e-14)
        assert a.update_norm(x, x) == 0.0
        with pytest.raises(ValueError, match="memory budget"):
            _aim(model, max_factor_bytes=0)
        model.set_basic_state_rest()
        with pytest.raises(ValueError, match="changed"):
            a.apply_operator(x)


def test_classic_options_are_explicit_and_independently_visible():
    with _model() as model:
        strict = LegacyAIMDry(
            model,
            delta=2400.0,
            classic_omit_cross_ke=False,
            subtract_arithmetic_temperature_mean=False,
        )
        ke = LegacyAIMDry(
            model,
            delta=2400.0,
            classic_omit_cross_ke=True,
            subtract_arithmetic_temperature_mean=False,
        )
        mean = LegacyAIMDry(
            model,
            delta=2400.0,
            classic_omit_cross_ke=False,
            subtract_arithmetic_temperature_mean=True,
        )
        nm = model.nmodes
        K = model.nlev
        x, scale = _state(model, np.random.default_rng(9))
        # A pure T' n=2,m=0 has zero Gaussian-weighted mean but nonzero
        # arithmetic latitude mean. The historical gradient modification
        # must not silently be elided by n=0 projection.
        t = np.zeros_like(x).reshape(3 * K + 1, nm)
        t[2 * K : 3 * K, 2] = 1.0
        d = (mean.apply_operator(t.ravel()) - strict.apply_operator(t.ravel())) / scale
        assert np.linalg.norm(d) > 1e-8
        dke = (ke.apply_operator(x) - strict.apply_operator(x)) / scale
        assert np.linalg.norm(dke) > 1e-8


def test_small_fixed_point_r_cancellation_and_distinct_nstp2_target():
    """The old update matrix's R cancellation is specific to NSTP1."""
    with _model(zonal=True) as zonal, _model() as full:
        Z = _aim(zonal)
        A = _aim(full)
        sample, scale = _state(full, np.random.default_rng(83))
        nm = full.nmodes
        keep = np.arange(full.state_size) % nm != 0
        idx = np.flatnonzero(keep)

        # Dense assembly is ONLY a tiny independent regression mechanism.
        def columns(op):
            result = np.empty((len(idx), len(idx)))
            for j, i in enumerate(idx):
                x = np.zeros(full.state_size)
                x[i] = scale[i]
                result[:, j] = op(x)[keep] / scale[keep]
            return result

        Df = columns(A.apply_operator)
        Dz = columns(Z.apply_operator)
        Dz2 = columns(lambda x: Z.sample_zonal_full_tendency(x, nstp=2))
        degrees = np.array(
            [
                n
                for m in range(full.truncation + 1)
                for n in range(m, full.truncation + 1)
                for _ in range(1 if m == 0 else 2)
            ]
        )
        ell = degrees * (degrees + 1)
        hi = full.truncation * (full.truncation + 1)
        hT = (ell / hi) ** 2 / 86400
        hwind = np.maximum(ell**2 - 4, 0) / hi**2 / 86400
        # A synthetic extra positive momentum relaxation, separate from
        # ordinary Newtonian/Rayleigh drag and from the pressure component.
        rates = np.vstack(
            (
                np.broadcast_to(hwind + 1e-7, (6, nm)),
                np.broadcast_to(hT, (3, nm)),
                np.zeros((1, nm)),
            )
        )
        R = np.diag(1500.0 * rates.ravel()[keep])
        P = -Dz + R
        P2 = -Dz2 + R
        update = Df - Dz + R
        np.testing.assert_allclose(P - update, -Df, rtol=2e-12, atol=2e-16)
        f = np.zeros_like(sample)
        f[6 * nm : 9 * nm] = sample[6 * nm : 9 * nm] * 1e-6
        b = A.modify_forcing(f)[keep] / scale[keep]
        sol = np.linalg.solve(-Df, b)
        # Finite-step residual and fixed point satisfy one equation.
        assert np.linalg.norm(Df @ sol + b) / np.linalg.norm(b) < 1e-11
        assert np.linalg.norm(P @ sol - update @ sol - b) / np.linalg.norm(b) < 1e-10
        variant = np.linalg.solve(P2 - update, b)
        assert np.linalg.norm(variant - sol) / np.linalg.norm(sol) > 1e-3
        physical = np.zeros_like(f)
        physical[keep] = sol * scale[keep]
        residual = (full.apply_operator(physical) + f)[keep] / scale[keep]
        assert np.linalg.norm(residual) / np.linalg.norm(f[keep] / scale[keep]) > 1e-3


def test_raw_native_pressure_below_one_pa_fails_closed():
    with _model() as model:
        b = model.get_basic_state()
        model.set_basic_state(
            u=b["u"], v=b["v"], T=b["T"], ps=np.full_like(b["ps"], 0.095), warn_subtruncation=False
        )
        assert np.all(model.get_basic_state()["ps"] < 1.0)
        with pytest.raises(ValueError, match=">= 1 Pa"):
            _aim(model)


def _orders(model):
    return np.concatenate(
        [np.full(model.truncation + 1, 0, dtype=int)]
        + [
            np.full(2 * (model.truncation - m + 1), m, dtype=int)
            for m in range(1, model.truncation + 1)
        ]
    )


def test_zonal_varying_pressure_seam_creates_cross_order_not_recorded_in_matrix():
    with _model(zonal=True, zonal_ps=True) as model:
        a = _aim(model)
        nm = model.nmodes
        order = _orders(model)
        x = np.zeros(model.state_size).reshape(10, nm)
        x[6:9, np.flatnonzero(order == 1)[0]] = 1e-3
        scale = np.array([1e-6] * 6 + [1.0] * 3 + [1e-3])[:, None]
        raw = a.sample_zonal_full_tendency(x.ravel()).reshape(x.shape)
        block = a.sample_zonal_matrix_tendency(x.ravel(), zonal_order=1).reshape(x.shape)
        np.testing.assert_array_equal(block[:, order == 1], raw[:, order == 1])
        assert not np.any(block[:, order != 1])
        assert np.linalg.norm(raw[:, order != 1] / scale) > 1e-11
        np.testing.assert_array_equal(a.apply_operator(x.ravel()), raw.ravel())
        no_mean = LegacyAIMDry(
            model,
            delta=2400.0,
            classic_omit_cross_ke=True,
            subtract_arithmetic_temperature_mean=False,
            vor_tau_days=1000.0,
            div_tau_days=1000.0,
            temperature_tau_days=1000.0,
        )
        y = no_mean.sample_zonal_full_tendency(x.ravel()).reshape(x.shape)
        assert np.linalg.norm(y[:, order != 1] / scale) < 1e-11 * np.linalg.norm(y / scale)
        for nstp in (1, 2):
            raw_n = a.sample_zonal_full_tendency(x.ravel(), nstp=nstp).reshape(x.shape)
            block_n = a.sample_zonal_matrix_tendency(x.ravel(), zonal_order=1, nstp=nstp).reshape(
                x.shape
            )
            np.testing.assert_array_equal(block_n[:, order == 1], raw_n[:, order == 1])
            assert not np.any(block_n[:, order != 1])
        x[6, np.flatnonzero(order == 0)[1]] = 1e-3
        with pytest.raises(ValueError, match="within the selected zonal order"):
            a.sample_zonal_matrix_tendency(x.ravel(), zonal_order=1)


def test_general_aim_fixed_point_retains_block_defect():
    # Nonconstant zonal surface pressure intentionally creates one off-order
    # coupling; the old stored order matrices cannot silently include it.
    with _model(zonal=True, zonal_ps=True) as zonal, _model() as full:
        Z = _aim(zonal)
        A = _aim(full)
        sample, scale = _state(full, np.random.default_rng(91))
        nm = full.nmodes
        order = _orders(full)
        keep = np.arange(full.state_size) % nm != 0
        ix = np.flatnonzero(keep)

        def columns(op):
            mat = np.empty((len(ix), len(ix)))
            basis = np.zeros(full.state_size)
            for j, i in enumerate(ix):
                basis[i] = scale[i]
                mat[:, j] = op(basis, int(order[i % nm]))[ix] / scale[ix]
                basis[i] = 0.0
            return mat

        F = columns(lambda x, _: A.apply_operator(x))
        Zfull = columns(lambda x, _: Z.apply_operator(x))
        Zblk = columns(lambda x, m: Z.sample_zonal_matrix_tendency(x, zonal_order=m))
        Z2blk = columns(lambda x, m: Z.sample_zonal_matrix_tendency(x, zonal_order=m, nstp=2))
        diag_order = np.tile(order, 10)[keep]
        np.testing.assert_array_equal(
            Zblk, np.where(diag_order[:, None] == diag_order[None, :], Zfull, 0)
        )
        assert np.linalg.norm(Zfull - Zblk) > 1e-8 * np.linalg.norm(Zfull)
        R = np.eye(len(ix)) * 0.06
        correction = F - Zfull + R
        preconditioner = -Zblk + R
        f = np.zeros_like(sample)
        f[6 * nm : 9 * nm] = sample[6 * nm : 9 * nm] * 1e-6
        rhs = A.modify_forcing(f)[keep] / scale[keep]
        exact = F - Zfull + Zblk
        sol = np.linalg.solve(-exact, rhs)
        assert np.linalg.norm(exact @ sol + rhs) / np.linalg.norm(rhs) < 1e-11
        assert (
            np.linalg.norm(preconditioner @ sol - correction @ sol - rhs) / np.linalg.norm(rhs)
            < 1e-10
        )
        assert np.linalg.norm(F @ sol + rhs) / np.linalg.norm(rhs) > 1e-8
        two_stage = np.linalg.solve(-(F - Zfull + Z2blk), rhs)
        assert np.linalg.norm(two_stage - sol) / np.linalg.norm(sol) > 1e-3


def test_shared_original_seam_fast_reference_and_coriolis_cancellation():
    with _model(nonzonal_T=True) as full, _model(zonal=True) as zonal:
        f = _aim(full)
        z_own = _aim(zonal)
        ref = f.reference_temperature
        assert np.max(np.abs(ref - z_own.reference_temperature)) > 1e-2
        assert not f.shares_fast_split(z_own)
        # Explicit old full-grid arithmetic reference used by both actions.
        b = full.get_basic_state()["T"]
        expected = (b.sum(axis=(1, 2)) + b[..., 0].sum(axis=1)) / (full.nlat * (full.nlon + 1))
        np.testing.assert_array_equal(ref, expected)
        z = _aim(zonal, fast_reference_temperature=ref)
        np.testing.assert_array_equal(z.reference_temperature, ref)
        assert f.shares_fast_split(z)
        ref[:] = 0.0
        assert np.all(z.reference_temperature > 0.0)
        assert f.shares_fast_split(z)
        with pytest.raises(ValueError, match="positive kelvin"):
            _aim(zonal, fast_reference_temperature=np.zeros(3))
        x, scale = _state(full, np.random.default_rng(1325))
        forcing = x * 1e-6
        forcing[-full.nmodes :] = 0.0
        np.testing.assert_array_equal(f.modify_forcing(forcing), z.modify_forcing(forcing))
        cfg = full.get_physical_config()
        constants = {k: cfg[k] for k in ("radius", "omega", "gravity", "r_gas", "cp", "p_ref")}
        constants["omega"] = 0.0
        with (
            _model(nonzonal_T=True, physical_constants=constants) as full0,
            _model(zonal=True, physical_constants=constants) as zonal0,
        ):
            f0 = _aim(full0, fast_reference_temperature=f.reference_temperature)
            z0 = _aim(zonal0, fast_reference_temperature=f.reference_temperature)
            assert f0.shares_fast_split(z0) and f.shares_fast_split(f0)
            delta_omega = f.apply_operator(x) - z.apply_operator(x)
            delta_zero = f0.apply_operator(x) - z0.apply_operator(x)
            assert np.linalg.norm(delta_omega / scale) > 1e-8
            # Fixed common split is linear; rotation common to full/zonal
            # cancels from their difference, not from the stored W matrix.
            np.testing.assert_allclose(
                delta_omega / scale, delta_zero / scale, rtol=2e-10, atol=1e-13
            )
            assert np.linalg.norm((z.apply_operator(x) - z0.apply_operator(x)) / scale) > 1e-6


def test_explicit_fast_reference_does_not_bypass_positive_actual_temperature():
    with _model() as model:
        b = model.get_basic_state()
        top = int(np.argmin(model.sigma))
        b["T"][top, 0, 0] = -1.0
        model.set_basic_state(**b, warn_subtruncation=False)
        assert model.get_basic_state()["T"][top, 0, 0] == -1.0
        for profile in (None, np.full(model.nlev, 250.0)):
            with pytest.raises(ValueError, match="positive basic temperature"):
                _aim(model, fast_reference_temperature=profile)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("variable_ps", [False, True])
@pytest.mark.parametrize("classic", [False, True])
def test_complete_zonal_matrix_action_against_independently_streamed_orders(
    reverse, variable_ps, classic
):
    with _model(zonal=True, zonal_ps=variable_ps, reverse=reverse) as model:
        aim = LegacyAIMDry(
            model,
            delta=2400.0,
            classic_omit_cross_ke=classic,
            subtract_arithmetic_temperature_mean=classic,
            vor_tau_days=1000.0,
            div_tau_days=1000.0,
            temperature_tau_days=1000.0,
        )
        order = _orders(model)
        sample, scale = _state(model, np.random.default_rng(429))
        shape = (3 * model.nlev + 1, model.nmodes)
        old_default = model.apply_operator(sample)
        raw_before = aim.apply_operator(sample)
        raw_two = aim.sample_zonal_full_tendency(sample, nstp=2)
        for pattern in ("mixed", "m0", "high-thermal", "tiny"):
            x = sample.reshape(shape).copy()
            magnitude = 1.0
            if pattern == "m0":
                x[:, order != 0] = 0.0
            elif pattern == "high-thermal":
                x[:, order == 0] = 0.0
                x[: 2 * model.nlev] = 0.0
                x[-1] = 0.0
            elif pattern == "tiny":
                magnitude = 1e-200
                x *= magnitude
            expected = np.zeros(shape)
            for m in range(model.truncation + 1):
                part = np.zeros(shape)
                part[:, order == m] = x[:, order == m]
                expected += aim.sample_zonal_matrix_tendency(part.ravel(), zonal_order=m).reshape(
                    shape
                )
            before = x.copy()
            actual = aim.apply_zonal_matrix_tendency(x.ravel())
            np.testing.assert_array_equal(x, before)
            assert not np.any(actual[:: model.nmodes])
            # Normalize before a norm, including tiny nonzero test vectors.
            ref = expected.ravel() / magnitude / scale
            got = actual / magnitude / scale
            for k in (slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 10)):
                a = got.reshape(shape)[k]
                b = ref.reshape(shape)[k]
                assert np.linalg.norm(a - b) <= 1e-12 * max(
                    np.linalg.norm(b), np.linalg.norm(ref) * 1e-10
                )
            assert np.any(actual)
            if pattern == "high-thermal" and variable_ps and classic:
                raw = aim.sample_zonal_full_tendency(x.ravel()).reshape(shape)
                assert np.linalg.norm(raw[:, order == 0]) > 1e-12
                assert np.linalg.norm(actual.reshape(shape)[:, order == 0]) < (
                    np.linalg.norm(raw[:, order == 0]) * 1e-10
                )
        np.testing.assert_array_equal(model.apply_operator(sample), old_default)
        np.testing.assert_array_equal(aim.apply_operator(sample), raw_before)
        np.testing.assert_array_equal(aim.sample_zonal_full_tendency(sample, nstp=2), raw_two)
        np.testing.assert_array_equal(
            aim.apply_zonal_matrix_tendency(np.zeros_like(sample)), np.zeros_like(sample)
        )


def test_complete_zonal_matrix_action_rejects_invalid_stage_inputs_and_stale_models():
    with _model(zonal=True) as model, _model(zonal=False) as full:
        aim = _aim(model)
        sample, _ = _state(model, np.random.default_rng(3821))
        for stage in (False, True, 0, 2, 3, 1.0, "1"):
            with pytest.raises(ValueError, match="only nstp=1"):
                aim.apply_zonal_matrix_tendency(sample, nstp=stage)
        with pytest.raises(ValueError, match="strictly zonal"):
            _aim(full).apply_zonal_matrix_tendency(sample)
        bad = sample.copy()
        bad[0] = 1.0
        with pytest.raises(ValueError, match="degree-zero"):
            aim.apply_zonal_matrix_tendency(bad)
        bad = sample.copy()
        bad[1] = np.nan
        with pytest.raises(ValueError, match="finite"):
            aim.apply_zonal_matrix_tendency(bad)
        with pytest.raises(ValueError, match="shape"):
            aim.apply_zonal_matrix_tendency(sample[:-1])
        basic = model.get_basic_state()
        model.set_basic_state(**basic, warn_subtruncation=False)
        with pytest.raises(ValueError, match="changed"):
            aim.apply_zonal_matrix_tendency(sample)


def test_project_preserves_nonzero_representable_coefficients_and_rejects_cast_to_zero():
    with _model(zonal=True) as model:
        aim = _aim(model)
        values = np.zeros(model.state_size)
        subnormal = np.finfo(np.float64).smallest_subnormal
        values[1] = subnormal
        values[2] = -subnormal
        values[0] = 1.0
        expected = values.copy()
        expected[0] = 0.0
        np.testing.assert_array_equal(aim.project(values), expected)
        np.testing.assert_array_equal(aim.project(np.zeros_like(values)), np.zeros_like(values))
        # Only test wider-than-float64 floating range when the platform
        # actually offers it. Windows longdouble often equals double.
        if np.finfo(np.longdouble).tiny < np.finfo(np.float64).tiny:
            tiny = np.longdouble(subnormal) / np.longdouble(4)
            assert tiny > 0 and float(tiny) == 0
            raw = np.zeros(values.shape, dtype=np.longdouble)
            raw[1] = tiny
            for sign in (1, -1):
                raw[1] = sign * tiny
                with pytest.raises(ValueError, match="nonzero retained coefficient"):
                    aim.project(raw)
            raw[1] = 1.0
            raw[0] = tiny
            expected = np.zeros_like(values)
            expected[1] = 1.0
            np.testing.assert_array_equal(aim.project(raw), expected)


@pytest.mark.parametrize("reverse", [False, True])
def test_continuous_same_order_mean_weights_and_zero_wind_ke_skip(monkeypatch, reverse):
    with _model(zonal=True, zonal_ps=True, reverse=reverse) as model:
        aim = _aim(model)
        K, nm = model.nlev, model.nmodes
        shape = (3 * K + 1, nm)
        sample, scale = _state(model, np.random.default_rng(2026))
        x_mixed = sample.reshape(shape).copy()

        # Reference using explicit spec_to_grid_3d seam-inclusive mean on m=0 T.
        def explicit_continuous_same_order(x_in):
            y_ref = model.apply_operator(x_in.ravel()).reshape(shape)
            u, v = model.vordiv_to_uv(x_in[:K], x_in[K : 2 * K])
            y_ref[K : 2 * K] += aim._spectral_lap * model.grid_to_spec_3d(aim._u * u + aim._v * v)
            temp_m0 = x_in[2 * K : 3 * K].copy()
            temp_m0[:, aim._order != 0] = 0.0
            grid_t = model.spec_to_grid_3d(temp_m0)
            mean = (grid_t.sum(axis=(1, 2)) + grid_t[..., 0].sum(axis=1)) / (
                model.nlat * (model.nlon + 1)
            )
            m0 = model.truncation + 1
            y_ref[K : 2 * K, :m0] += (aim._pressure_r * mean)[:, None] * aim._lap_logps[:m0]
            return y_ref

        ref_mixed = explicit_continuous_same_order(x_mixed)

        # Zero-wind state (temperature + log-pressure only).
        x_nowind = x_mixed.copy()
        x_nowind[: 2 * K] = 0.0
        ref_nowind = explicit_continuous_same_order(x_nowind)

        def forbid_spec_to_grid_3d(*args, **kwargs):
            raise AssertionError("same_order_only=True should not call spec_to_grid_3d")

        def forbid_vordiv_to_uv(*args, **kwargs):
            raise AssertionError("zero-wind input should skip vordiv_to_uv")

        def forbid_grid_to_spec_3d(*args, **kwargs):
            raise AssertionError("zero-wind input should skip grid_to_spec_3d")

        with monkeypatch.context() as ctx:
            ctx.setattr(model, "spec_to_grid_3d", forbid_spec_to_grid_3d)
            got_mixed = aim._continuous(x_mixed, same_order_only=True)
            np.testing.assert_allclose(
                got_mixed.ravel() / scale,
                ref_mixed.ravel() / scale,
                rtol=1e-13,
                atol=1e-15,
            )

            ctx.setattr(model, "vordiv_to_uv", forbid_vordiv_to_uv)
            ctx.setattr(model, "grid_to_spec_3d", forbid_grid_to_spec_3d)
            got_nowind = aim._continuous(x_nowind, same_order_only=True)
            np.testing.assert_allclose(
                got_nowind.ravel() / scale,
                ref_nowind.ravel() / scale,
                rtol=1e-13,
                atol=1e-15,
            )


@pytest.mark.parametrize("k", [1, 5])
def test_aim_mode_lu_solve_scipy_and_numpy_fallback(k, monkeypatch):
    import openlbm.legacy_aim as la

    def retained_array_bytes(obj):
        return sum(v.nbytes for v in vars(obj).values() if isinstance(v, np.ndarray))

    rng = np.random.default_rng(100 + k)
    mat = rng.normal(size=(k, k)) + np.eye(k) * 4.0
    rhs_1d = rng.normal(size=(k,))
    rhs_2d = rng.normal(size=(k, 7))
    expected_1d = np.linalg.solve(mat, rhs_1d)
    expected_2d = np.linalg.solve(mat, rhs_2d)

    factor_default = la._AIMModeLU(mat)
    assert factor_default.nbytes == la._AIMModeLU.estimated_bytes(k)
    assert retained_array_bytes(factor_default) == factor_default.nbytes
    for rhs, expected in ((rhs_1d, expected_1d), (rhs_2d, expected_2d)):
        rhs_copy = rhs.copy()
        got = factor_default.solve(rhs)
        np.testing.assert_array_equal(rhs, rhs_copy)
        np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-13)

    with monkeypatch.context() as ctx:
        ctx.setattr(la, "_scipy_dgetrs", None)

        def forbid_linalg_solve(*args, **kwargs):
            raise AssertionError(
                "no-SciPy _AIMModeLU.solve must reuse LU factors without refactoring"
            )

        ctx.setattr(np.linalg, "solve", forbid_linalg_solve)
        factor_numpy = la._AIMModeLU(mat)
        assert factor_numpy.nbytes == la._AIMModeLU.estimated_bytes(k) == (k * k + k) * 8
        assert retained_array_bytes(factor_numpy) == factor_numpy.nbytes
        # Exercise both a factor created without SciPy and one created before disabling SciPy.
        for factor in (factor_numpy, factor_default):
            for rhs, expected in ((rhs_1d, expected_1d), (rhs_2d, expected_2d)):
                rhs_copy = rhs.copy()
                got = factor.solve(rhs)
                np.testing.assert_array_equal(rhs, rhs_copy)
                np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-13)
        with pytest.raises(FloatingPointError):
            factor_numpy.solve(np.full_like(rhs_2d, np.inf))
        with pytest.raises(FloatingPointError):
            factor_default.solve(np.full_like(rhs_2d, np.inf))


@pytest.mark.parametrize("disable_scipy", [False, True])
def test_aim_factor_budget_matches_retained_bytes_per_backend(monkeypatch, disable_scipy):
    import openlbm.legacy_aim as la

    def retained_factor_bytes(aim):
        return sum(
            v.nbytes
            for factor in aim._factors
            for v in vars(factor).values()
            if isinstance(v, np.ndarray)
        )

    with monkeypatch.context() as ctx:
        if disable_scipy:
            ctx.setattr(la, "_scipy_dgetrs", None)
        with _model() as model:
            expected = (model.truncation + 1) * la._AIMModeLU.estimated_bytes(model.nlev)
            if disable_scipy:
                assert expected == 384
            elif la._scipy_dgetrs is not None:
                assert expected == 336

            with pytest.raises(ValueError, match="memory budget"):
                _aim(model, max_factor_bytes=expected - 1)

            exact = _aim(model, max_factor_bytes=expected)
            assert exact.factor_bytes == expected
            assert sum(f.nbytes for f in exact._factors) == expected
            assert retained_factor_bytes(exact) == expected

            within_384 = _aim(model, max_factor_bytes=384)
            assert within_384.factor_bytes == expected <= 384
            assert retained_factor_bytes(within_384) == expected <= 384


def _coupled_midpoint_stage_oracle(model, current, previous, dt, *, diffusion=None):
    """Independent full coupled (D_mid, T_mid, pi_mid) midpoint oracle for _stage."""
    cfg = model.get_physical_config()
    K = model.nlev
    nm = model.nmodes
    shape = (3 * K + 1, nm)
    cur = current.reshape(shape)
    prev = previous.reshape(shape)
    total = model.apply_operator(current.ravel()).reshape(shape)
    H, M, g, s, _ = historical_dry_gravity_split(
        model.sigma,
        model.sigma_half,
        model.get_basic_state()["T"],
        r_gas=cfg["r_gas"],
        cp=cfg["cp"],
    )
    scalar, wind = historical_dry_rates(
        model.truncation, cfg["hdiff_order"], cfg["hdiff_efold_sec"]
    )
    drag = model.get_damping_profiles()
    rv_all = drag["rayleigh_vor"][:, None] + wind
    rd_all = drag["rayleigh_div"][:, None] + wind
    rt_all = drag["newtonian_T"][:, None] + scalar
    degrees = [
        n
        for m in range(model.truncation + 1)
        for n in range(m, model.truncation + 1)
        for _ in range(1 if m == 0 else 2)
    ]
    pre = np.zeros(shape)
    fp_all = np.zeros(nm)
    for j, n in enumerate(degrees):
        rv, rd, rt = rv_all[:, n], rd_all[:, n], rt_all[:, n]
        lap = -n * (n + 1) / cfg["radius"] ** 2
        z, D, T, pi = prev[:K, j], prev[K : 2 * K, j], prev[2 * K : 3 * K, j], prev[-1, j]
        az, ad, at, ap = cur[:K, j], cur[K : 2 * K, j], cur[2 * K : 3 * K, j], cur[-1, j]
        fz = total[:K, j] + rv * az
        fd = total[K : 2 * K, j] + rd * ad + lap * (H @ at + g * ap)
        ft = total[2 * K : 3 * K, j] + rt * at + M @ ad
        fp = total[-1, j] + s @ ad
        fp_all[j] = fp
        C = 1.0 + 2.0 * dt * rt
        weighted_H = H * C[None, :] / C[:, None]
        block = np.block(
            [
                [np.diag(1.0 + 2.0 * dt * rd), dt * lap * weighted_H, dt * lap * g[:, None]],
                [dt * M, np.diag(C), np.zeros((K, 1))],
                [dt * s[None, :], np.zeros((1, K)), np.ones((1, 1))],
            ]
        )
        rhs = np.r_[(1.0 + dt * rd) * D + dt * fd, (1.0 + dt * rt) * T + dt * ft, pi + dt * fp]
        vscale = np.r_[np.full(K, 1e-6), np.ones(K), 1e-3]
        mid = np.linalg.solve(block * vscale[None, :] / vscale[:, None], rhs / vscale) * vscale
        pre[:K, j] = (z + 2.0 * dt * fz) / (1.0 + 2.0 * dt * rv)
        pre[K : 2 * K, j] = 2.0 * mid[:K] - D
        pre[2 * K : 3 * K, j] = 2.0 * mid[K : 2 * K] - T
        pre[-1, j] = 2.0 * mid[-1] - pi
    post = diffusion.apply(pre.ravel()).reshape(shape) if diffusion is not None else pre.copy()
    tendency = (pre - prev) / (2.0 * dt) + (post - pre) / dt
    return tendency, post, fp_all


@pytest.mark.parametrize("reverse", [False, True])
def test_stage_and_apply_operator_match_coupled_midpoint_oracle(reverse):
    with _model(reverse=reverse) as model:
        x, scale = _state(model, np.random.default_rng(2026))
        shape = (3 * model.nlev + 1, model.nmodes)
        dt = 2400.0
        for use_vdiff in (False, True):
            vdiff_kwargs = (
                {"vor_tau_days": 1000.0, "div_tau_days": 1000.0, "temperature_tau_days": 1000.0}
                if use_vdiff
                else {}
            )
            aim = LegacyAIMDry(
                model,
                delta=dt,
                classic_omit_cross_ke=False,
                subtract_arithmetic_temperature_mean=False,
                **vdiff_kwargs,
            )
            diffusion = (
                LegacyVerticalDiffusion.from_model(model, delta=dt, **vdiff_kwargs)
                if use_vdiff
                else None
            )
            # nstp=1 path (current == previous)
            ref_tend1, ref_post1, fp1 = _coupled_midpoint_stage_oracle(
                model, x, x, dt, diffusion=diffusion
            )
            assert np.linalg.norm(fp1[1:]) > 1e-12
            got_tend1, got_post1 = aim._stage(x.reshape(shape), x.reshape(shape))
            np.testing.assert_allclose(
                got_tend1.ravel() / scale, ref_tend1.ravel() / scale, rtol=1e-12, atol=1e-15
            )
            np.testing.assert_allclose(
                got_post1.ravel() / scale, ref_post1.ravel() / scale, rtol=1e-12, atol=1e-15
            )
            ref_op = ref_tend1.copy()
            ref_op[:, 0] = 0.0
            np.testing.assert_allclose(
                aim.apply_operator(x) / scale, ref_op.ravel() / scale, rtol=1e-12, atol=1e-15
            )
            # nstp=2 path (current != previous)
            ref_tend2, ref_post2, fp2 = _coupled_midpoint_stage_oracle(
                model, got_post1, x, dt, diffusion=diffusion
            )
            assert np.linalg.norm(fp2[1:]) > 1e-12
            got_tend2, got_post2 = aim._stage(got_post1, x.reshape(shape))
            np.testing.assert_allclose(
                got_tend2.ravel() / scale, ref_tend2.ravel() / scale, rtol=1e-12, atol=1e-15
            )
            np.testing.assert_allclose(
                got_post2.ravel() / scale, ref_post2.ravel() / scale, rtol=1e-12, atol=1e-15
            )
        # Resting basic state has zero explicit pressure tendency (fp == 0)
        model.set_basic_state_rest()
        aim_rest = LegacyAIMDry(
            model,
            delta=dt,
            classic_omit_cross_ke=False,
            subtract_arithmetic_temperature_mean=False,
        )
        ref_rest, _, fp_rest = _coupled_midpoint_stage_oracle(model, x, x, dt)
        assert np.max(np.abs(fp_rest)) < 1e-15
        ref_rest[:, 0] = 0.0
        np.testing.assert_allclose(
            aim_rest.apply_operator(x) / scale, ref_rest.ravel() / scale, rtol=1e-12, atol=1e-15
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_apply_operator_matches_legacy_two_level_time_without_overrides(reverse):
    with _model(reverse=reverse) as model:
        dt = 2400
        x, scale = _state(model, np.random.default_rng(3141))
        aim = LegacyAIMDry(
            model,
            delta=dt,
            classic_omit_cross_ke=False,
            subtract_arithmetic_temperature_mean=False,
        )
        cfg = model.get_physical_config()
        basic = model.get_basic_state()
        H, M, g, s, _ = historical_dry_gravity_split(
            model.sigma,
            model.sigma_half,
            basic["T"],
            r_gas=cfg["r_gas"],
            cp=cfg["cp"],
        )
        scalar, wind = historical_dry_rates(
            model.truncation, cfg["hdiff_order"], cfg["hdiff_efold_sec"]
        )
        drag = model.get_damping_profiles()
        stepper = LegacyTwoLevelTime(
            truncation=model.truncation,
            delta=dt,
            radius=cfg["radius"],
            hydro=H,
            temperature_divergence=M,
            pressure_geopotential=g,
            sigma_thickness=s,
            rayleigh_vor=drag["rayleigh_vor"][:, None] + wind,
            rayleigh_div=drag["rayleigh_div"][:, None] + wind,
            newtonian_T=drag["newtonian_T"][:, None] + scalar,
            basic_pressure_pa=basic["ps"],
            synthesize_log_pressure=model.spec_to_grid_2d,
            analyze_log_pressure=model.grid_to_spec_2d,
        )
        continuous = model.apply_operator(x)
        next_state = stepper._advance_mode_groups(x, x, continuous, dt)
        expected = aim.project((next_state - x) / (2.0 * dt))
        actual = aim.apply_operator(x)
        np.testing.assert_allclose(actual / scale, expected / scale, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("reverse", [False, True])
def test_zero_damping_steady_state_satisfies_aim_fixed_point(reverse):
    sigma = np.array([0.86, 0.51, 0.14])
    half = np.array([1.0, 0.70, 0.30, 0.0])
    if reverse:
        sigma, half = sigma[::-1], half[::-1]
    with DryLBM(
        truncation=3,
        nlev=3,
        sigma=sigma,
        sigma_half=half,
        num_threads=1,
        vertical_scheme="ARAKAWA_SUAREZ",
        hdiff_order=0,
        hdiff_efold_sec=0.0,
        hdiff_momentum_mode="historical_shifted",
        rayleigh_vor=np.zeros(3),
        rayleigh_div=np.zeros(3),
        newtonian_T=np.zeros(3),
        pi_damping=0.0,
        transient_only=True,
    ) as model:
        lat, lon = np.meshgrid(np.deg2rad(model.lat), np.deg2rad(model.lon), indexing="ij")
        temp = (
            220.0
            + 50.0 * model.sigma[:, None, None]
            + np.broadcast_to(3.0 * np.sin(lat), (3, model.nlat, model.nlon))
            + 8.0 * np.cos(lat) * np.cos(lon)
        )
        u = np.broadcast_to(
            (4.0 + model.sigma[:, None, None]) * np.cos(lat), temp.shape
        ).copy() + 0.4 * np.cos(lat) * np.cos(lon)
        v = np.broadcast_to(0.3 * np.cos(lat) * np.sin(lon), temp.shape).copy()
        ps = 100000.0 + 500.0 * np.cos(lat) * np.cos(lon)
        model.set_basic_state(u=u, v=v, T=temp, ps=ps, warn_subtruncation=False)
        aim = LegacyAIMDry(
            model,
            delta=2400.0,
            classic_omit_cross_ke=False,
            subtract_arithmetic_temperature_mean=False,
            experimental_pressure_forcing=True,
        )
        x, scale = _state(model, np.random.default_rng(2718))
        # Exact continuous steady-state forcing for projected state x: P(L(x) + f) = 0
        f = -aim.project(model.apply_operator(x))
        shape = (3 * model.nlev + 1, model.nmodes)
        fp = (aim._continuous(x.reshape(shape)) - aim._fast(x.reshape(shape)))[-1, 1:]
        assert np.linalg.norm(fp) > 1e-12
        residual = aim.apply_operator(x) + aim.modify_forcing(f)
        np.testing.assert_allclose(residual / scale, np.zeros_like(residual), rtol=0.0, atol=1e-14)
