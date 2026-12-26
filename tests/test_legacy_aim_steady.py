"""Synthetic tests for the explicitly experimental, NEW same-Z AIM equation."""

import builtins
import weakref
from contextlib import contextmanager

import numpy as np
import pytest
from openlbm import DryLBM
from openlbm.legacy_aim import LegacyAIMDry
from openlbm.legacy_aim_steady import LegacyAIMSteadyDry, scalar_zonal_basic_state


@contextmanager
def _pair(*, reverse=False, classic=True, T=3, K=2, wrong_zone=False):
    half = np.linspace(1, 0, K + 1)
    sigma = (half[:-1] + half[1:]) / 2
    if reverse:
        sigma, half = sigma[::-1], half[::-1]
    cfg = dict(
        truncation=T,
        nlev=K,
        sigma=sigma,
        sigma_half=half,
        vertical_scheme="ARAKAWA_SUAREZ",
        hdiff_momentum_mode="historical_shifted",
        hdiff_order=2,
        hdiff_efold_sec=86400,
        pi_damping=0.0,
        num_threads=1,
        transient_only=True,
        rayleigh_vor=np.full(K, 3e-6),
        rayleigh_div=np.full(K, 2e-6),
        newtonian_T=np.full(K, 5e-6),
    )
    with DryLBM(**cfg) as full, DryLBM(**cfg) as zone:
        lat, lon = np.meshgrid(np.deg2rad(full.lat), np.deg2rad(full.lon), indexing="ij")
        bs = dict(
            u=np.broadcast_to(8 * np.cos(lat) + 1.5 * np.cos(lon), (K, *lat.shape)).copy(),
            v=np.broadcast_to(0.75 * np.sin(lon), (K, *lat.shape)).copy(),
            T=220 + 60 * sigma[:, None, None] + 3 * np.sin(lat) + 4 * np.cos(lon),
            ps=100000 + 700 * np.sin(lat) ** 2 + 500 * np.cos(lon),
        )
        full.set_basic_state(**bs, warn_subtruncation=False)
        mapped = scalar_zonal_basic_state(full)
        if wrong_zone:
            mapped["T"] += 1.0
        zone.set_basic_state(**mapped, warn_subtruncation=False, spectral_truncate=False)
        flags = dict(
            delta=2400,
            classic_omit_cross_ke=classic,
            subtract_arithmetic_temperature_mean=classic,
            vor_tau_days=1000,
            div_tau_days=1000,
            temperature_tau_days=1000,
        )
        F = LegacyAIMDry(full, **flags)
        Z = LegacyAIMDry(zone, fast_reference_temperature=F.reference_temperature, **flags)
        yield F, Z


def _sample(F):
    model = F._model
    rng = np.random.default_rng(4162)
    x = np.zeros((3 * model.nlev + 1, model.nmodes))
    x[: 2 * model.nlev, 1:] = rng.normal(size=(2 * model.nlev, model.nmodes - 1)) * 1e-12
    x[2 * model.nlev : 3 * model.nlev, 1:] = rng.normal(size=(model.nlev, model.nmodes - 1)) * 1e-6
    return x.ravel()


def _stream(Z, x):
    nm = Z._model.nmodes
    T = Z._model.truncation
    order = np.concatenate(
        [np.zeros(T + 1, dtype=int)] + [np.full(2 * (T - m + 1), m) for m in range(1, T + 1)]
    )
    view = x.reshape(-1, nm)
    out = np.zeros_like(view)
    for m in range(T + 1):
        part = np.zeros_like(view)
        part[:, order == m] = view[:, order == m]
        out += Z.sample_zonal_matrix_tendency(part.ravel(), zonal_order=m).reshape(view.shape)
    return out.ravel()


@pytest.mark.parametrize("reverse,classic", [(False, True), (True, False)])
def test_same_zonal_solver_independent_dense_and_projected_vs_modern(reverse, classic):
    pytest.importorskip("scipy")
    with _pair(reverse=reverse, classic=classic) as (F, Z):
        f = _sample(F)
        m = F._model
        nm, K = m.nmodes, m.nlev
        scales = np.repeat([1e-6] * (2 * K) + [1.0] * K + [1e-3], nm)
        keep = np.arange(m.state_size) % nm != 0
        ix = np.flatnonzero(keep)

        def target(x):
            return F.apply_operator(x) - Z.apply_operator(x) + _stream(Z, x)

        mat = np.empty((len(ix), len(ix)))
        x = np.zeros(m.state_size)
        for j, i in enumerate(ix):
            x[i] = scales[i]
            mat[:, j] = -target(x)[ix] / scales[ix]
            x[i] = 0.0
        rhs = F.modify_forcing(f)
        ref = np.linalg.solve(mat, rhs[ix] / scales[ix])
        solver = LegacyAIMSteadyDry(F, Z)
        result = solver.solve(f, tol=1e-10, restart=32, max_iter=180)
        assert result.converged and result.verification == "independent_streamed_same_order"
        assert result.final_streamed_order_calls == m.truncation + 1
        assert result.factor_retained_bytes > 0 and result.setup_calls_this_solve > 0
        np.testing.assert_allclose(
            result.state_spec[ix] / scales[ix], ref, atol=1e-8 * np.linalg.norm(ref), rtol=1e-8
        )
        exact = target(result.state_spec) + rhs
        np.testing.assert_array_equal(result.projected_discrete_residual_spec, exact)
        assert result.relative_projected_discrete_residual <= 1e-10
        ordinary = F._model.apply_operator(result.state_spec) + f
        np.testing.assert_array_equal(result.unprojected_modern_residual_spec, ordinary)
        np.testing.assert_array_equal(result.supplied_forcing_spec, f)
        assert result.relative_unprojected_modern_residual > 1e-3
        assert (
            not result.state_spec.flags.writeable
            and not result.supplied_forcing_spec.flags.writeable
        )
        assert result.factor_retained_bytes <= result.estimated_factor_build_bytes
        second = solver.solve(f, tol=1e-10, restart=32, max_iter=180)
        assert second.converged and second.setup_calls_this_solve == 0
        solver.clear_factors()
        zero = solver.solve(np.zeros_like(f))
        assert zero.converged and zero.verification == "analytic_zero"
        assert zero.factor_retained_bytes == zero.setup_calls_this_solve == 0
        assert zero.target_matvecs == zero.final_streamed_order_calls == 0


def test_bounded_restarted_bases_reused_and_released_before_final(monkeypatch):
    pytest.importorskip("scipy")
    with _pair() as (F, Z):
        solver = LegacyAIMSteadyDry(F, Z)
        f = _sample(F)
        original = np.empty
        refs = []
        counts = []
        q = solver._q

        def tracked(shape, *a, **kw):
            val = original(shape, *a, **kw)
            if isinstance(shape, tuple) and shape in ((q, 3), (q, 2)):
                refs.append(weakref.ref(val))
                counts.append(sum(r() is not None for r in refs))
            return val

        stream = solver._streamed_target

        def final(x):
            assert all(r() is None for r in refs)
            return stream(x)

        monkeypatch.setattr(np, "empty", tracked)
        monkeypatch.setattr(solver, "_streamed_target", final)
        result = solver.solve(f, tol=1e-14, restart=2, max_iter=5)
        assert result.iterations > 2 and not result.converged
        assert result.termination == "iteration_limit"
        assert len(refs) == 2 and max(counts) == 2


def test_solver_strict_source_and_budget_guards(monkeypatch):
    with _pair() as (F, Z):
        f = _sample(F)
        with pytest.raises(ValueError, match="only nstp=1"):
            LegacyAIMSteadyDry(F, Z, nstp=2)
        with pytest.raises(ValueError, match="cap"):
            LegacyAIMSteadyDry(F, Z, max_block_bytes=1)
        solver = LegacyAIMSteadyDry(F, Z, max_workspace_bytes=1)
        with pytest.raises(ValueError, match="workspace"):
            solver.solve(f)
        solver = LegacyAIMSteadyDry(F, Z)
        bad = f.copy()
        bad[0] = 1e-9
        with pytest.raises(ValueError, match="degree-zero"):
            solver.solve(bad)
        bad = f.copy()
        bad[-1] = 1e-9
        with pytest.raises(ValueError, match="pressure forcing"):
            solver.solve(bad)
        for bad in (f[:-1], f.astype(complex), np.full(f.shape, np.nan)):
            with pytest.raises(ValueError, match="finite real"):
                solver.solve(bad)
        if np.finfo(np.longdouble).tiny < np.finfo(np.float64).tiny:
            bad = np.zeros(f.shape, dtype=np.longdouble)
            bad[1] = np.longdouble(np.finfo(np.float64).smallest_subnormal) / np.longdouble(4)
            assert bad[1] != 0 and float(bad[1]) == 0
            with pytest.raises(ValueError, match="not representable"):
                solver.solve(bad)
        original = builtins.__import__

        def no_scipy(name, *args, **kwargs):
            if name.startswith("scipy"):
                raise ImportError("optional dependency absent")
            return original(name, *args, **kwargs)

        with monkeypatch.context() as ctx:
            ctx.setattr(builtins, "__import__", no_scipy)
            zero = solver.solve(np.zeros_like(f))
            assert zero.verification == "analytic_zero"
            with pytest.raises(ImportError, match=r"openlbm\[aim\]"):
                solver.solve(f)
        state = F._model.get_basic_state()
        F._model.set_basic_state(**state, warn_subtruncation=False)
        with pytest.raises(ValueError, match="changed"):
            solver.solve(f)


def test_wrong_zonal_mapping_and_raw_temperature_rejected():
    with _pair(wrong_zone=True) as (F, Z):
        with pytest.raises(ValueError, match="verified NEW scalar"):
            LegacyAIMSteadyDry(F, Z)
    with _pair() as (F, _):
        data = F._model.get_basic_state()
        data["T"][0, 0, 0] = -1.0
        F._model.set_basic_state(**data, warn_subtruncation=False)
        with pytest.raises(ValueError, match="raw base"):
            scalar_zonal_basic_state(F._model)


def test_tiny_nonzero_and_cache_clear():
    pytest.importorskip("scipy")
    with _pair() as (F, Z):
        solver = LegacyAIMSteadyDry(F, Z)
        f = _sample(F)
        ordinary = solver.solve(f, tol=1e-10, restart=32, max_iter=180)
        tiny = solver.solve(f * 1e-199, tol=1e-10, restart=32, max_iter=180)
        assert ordinary.converged and tiny.converged
        assert tiny.modified_forcing_scaled_norm > 0
        assert tiny.verification == "independent_streamed_same_order"
        assert tiny.relative_projected_discrete_residual <= 1e-10
        np.testing.assert_allclose(
            tiny.state_spec / 1e-199, ordinary.state_spec, rtol=2e-8, atol=1e-12
        )


def test_budget_before_metadata_and_concurrency(monkeypatch):
    with _pair() as (F, Z):
        original = np.arange

        def unexpected(*args, **kwargs):
            raise AssertionError("array metadata allocated before rejecting tiny cap")

        monkeypatch.setattr(np, "arange", unexpected)
        with pytest.raises(ValueError, match="cap"):
            LegacyAIMSteadyDry(F, Z, max_block_bytes=1)
        monkeypatch.setattr(np, "arange", original)
        solver = LegacyAIMSteadyDry(F, Z)
        f = _sample(F)
        assert solver._lock.acquire(blocking=False)
        try:
            with pytest.raises(RuntimeError, match="concurrent"):
                solver.solve(f)
            with pytest.raises(RuntimeError, match="during an AIM solve"):
                solver.clear_factors()
        finally:
            solver._lock.release()
        zero = solver.solve(np.zeros_like(f))
        assert zero.converged and zero.factor_retained_bytes == 0


def test_invalid_options_non_zonal_reference_and_shared_fast_split():
    with _pair() as (F, Z):
        for option, val in (
            ("nstp", True),
            ("nstp", 1.0),
            ("degree_band", False),
            ("degree_band", 0),
            ("preconditioner_shift", -1),
            ("preconditioner_shift", np.inf),
            ("max_workspace_bytes", True),
        ):
            with pytest.raises(ValueError):
                LegacyAIMSteadyDry(F, Z, **{option: val})
        with pytest.raises(ValueError, match="strictly zonal"):
            LegacyAIMSteadyDry(F, F)
        other = LegacyAIMDry(
            Z._model,
            delta=Z.delta,
            classic_omit_cross_ke=True,
            subtract_arithmetic_temperature_mean=True,
            fast_reference_temperature=F.reference_temperature + 1.0,
        )
        with pytest.raises(ValueError, match="fast coefficient"):
            LegacyAIMSteadyDry(F, other)
        solver = LegacyAIMSteadyDry(F, Z)
        f = _sample(F)
        for options in ({"tol": 0}, {"tol": True}, {"restart": 0}, {"max_iter": True}):
            with pytest.raises(ValueError):
                solver.solve(f, **options)
        masked = np.ma.array(f, mask=np.arange(f.size) == 1)
        with pytest.raises(ValueError, match="unmasked"):
            solver.solve(masked)
        Z._model.close()
        with pytest.raises((RuntimeError, ValueError)):
            solver.solve(f)


def test_nonzero_scaled_source_that_underflows_modified_rhs_fails_closed(monkeypatch):
    with _pair() as (F, Z):
        solver = LegacyAIMSteadyDry(F, Z)
        f = _sample(F)
        original = LegacyAIMDry.modify_forcing

        def zero(self, item):
            result = original(self, item)
            return np.zeros_like(result)

        monkeypatch.setattr(LegacyAIMDry, "modify_forcing", zero)
        with pytest.raises(FloatingPointError, match="nonzero source"):
            solver.solve(f)
        assert solver._factors is None


def test_allocation_failure_keeps_cache_consistent_and_reusable(monkeypatch):
    pytest.importorskip("scipy")
    with _pair() as (F, Z):
        solver = LegacyAIMSteadyDry(F, Z)
        f = _sample(F)
        original_empty = np.empty
        ref = []

        def fail_second_basis(shape, *args, **kwargs):
            if isinstance(shape, tuple) and shape == (solver._q, 3):
                out = original_empty(shape, *args, **kwargs)
                ref.append(weakref.ref(out))
                return out
            if isinstance(shape, tuple) and shape == (solver._q, 2):
                raise MemoryError("injected second Krylov allocation failure")
            return original_empty(shape, *args, **kwargs)

        with monkeypatch.context() as ctx:
            ctx.setattr(np, "empty", fail_second_basis)
            with pytest.raises(MemoryError, match="second Krylov"):
                solver.solve(f, restart=2, max_iter=8)
        assert ref and all(r() is None for r in ref)
        assert solver._factors is not None and solver._factor_bytes > 0
        actual = solver.solve(f, restart=32, max_iter=180)
        assert actual.converged and actual.setup_calls_this_solve == 0
        cached = [weakref.ref(v) for lu, piv, _ in solver._factors for v in (lu, piv)]
        solver.clear_factors()
        assert solver._factors is None and all(r() is None for r in cached)


def test_project_then_solve_does_not_erase_nonzero_retained_source():
    # Regression against a false analytic-zero result before the solver even
    # receives input. A wider float's tiny n=0 source may still be explicitly
    # projected away, as the caller chooses to discard that degree.
    if not np.finfo(np.longdouble).tiny < np.finfo(np.float64).tiny:
        pytest.skip("longdouble has no wider floating range on this platform")
    with _pair() as (F, Z):
        tiny = np.longdouble(np.finfo(np.float64).smallest_subnormal) / np.longdouble(4)
        f = np.zeros(F._dims[-1], dtype=np.longdouble)
        f[1] = tiny
        with pytest.raises(ValueError, match="nonzero retained coefficient"):
            F.project(f)
        f[1] = 0.0
        f[0] = tiny
        projected = F.project(f)
        r = LegacyAIMSteadyDry(F, Z).solve(projected)
        assert r.verification == "analytic_zero" and not np.any(r.state_spec)
