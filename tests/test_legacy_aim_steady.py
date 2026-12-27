"""Synthetic tests for the explicitly experimental, NEW same-Z AIM equation."""

import builtins
import warnings
import weakref
from contextlib import contextmanager

import numpy as np
import pytest
from openlbm import DryLBM
from openlbm.legacy_aim import LegacyAIMDry
from openlbm.legacy_aim_steady import LegacyAIMSteadyDry, scalar_zonal_basic_state


@contextmanager
def _pair(
    *, reverse=False, classic=True, T=3, K=2, wrong_zone=False, grid=None, full_type=LegacyAIMDry
):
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
    if grid is not None:
        cfg.update(nlat=grid[0], nlon=grid[1])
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
        F = full_type(full, **flags)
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
        with pytest.raises(ValueError, match="wrong shape"):
            solver.solve(f[:-1])
        with pytest.raises(ValueError, match="complex dtype"):
            solver.solve(f.astype(complex))
        with pytest.raises(ValueError, match="finite values"):
            solver.solve(np.full(f.shape, np.nan))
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


def test_cached_preconditioner_operand_encoding_is_lossless():
    # The storage is the original FP32/complex64 LU output, NOT a new
    # quantization of the rescaled FP64 preconditioned vector.
    pytest.importorskip("scipy")
    with _pair(T=4, K=3) as (F, Z):
        solver = LegacyAIMSteadyDry(F, Z)
        solver._ensure_factors()
        q, cols = solver._q, 9
        cache = np.full((q, cols), np.nan, dtype=np.float32, order="F")
        peaks = np.full((solver._T + 1, cols), np.nan)
        rng = np.random.default_rng(74925)
        original = np.empty((q, cols), order="F")
        for j in range(cols):
            v = rng.normal(size=q)
            for m, (r, i) in enumerate(solver._indexes):
                factor = (0.0, 1e-120, 0.23, 1e120, 84.0)[(j + m) % 5]
                v[r] *= factor
                if i is not None:
                    v[i] *= factor
            original[:, j] = solver._precondition(v)
            returned = solver._precondition(v, cache[:, j], peaks[:, j])
            np.testing.assert_array_equal(returned.view(np.uint64), original[:, j].view(np.uint64))
            decoded = np.empty(q)
            cursor = 0
            for m, (r, i) in enumerate(solver._indexes):
                vals = v[r] if i is None else v[r] + 1j * v[i]
                assert peaks[m, j] == np.max(np.abs(vals))
                for ids in (r,) if i is None else (r, i):
                    n = len(ids)
                    decoded[ids] = cache[cursor : cursor + n, j].astype(np.float64) * peaks[m, j]
                    cursor += n
            assert cursor == q
            np.testing.assert_array_equal(decoded.view(np.uint64), original[:, j].view(np.uint64))
        coeff = rng.normal(size=cols)
        true_update = original @ coeff
        for tile_rows in (1, 7, q):
            previous = rng.normal(size=q)
            actual = previous.copy()
            solver._add_cached_update(actual, cache, peaks, coeff, np.empty((tile_rows, cols)))
            expected = previous + true_update
            np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0.0)
        # Reuse a formerly nonzero column for zero source. No stale cache
        # values may survive a restart, even when the old column was nonzero.
        zero = solver._precondition(np.zeros(q), cache[:, 0], peaks[:, 0])
        assert not np.any(zero) and not np.any(cache[:, 0]) and not np.any(peaks[:, 0])


def test_exact_cache_internal_workspace_budget_and_lifetime(monkeypatch):
    pytest.importorskip("scipy")
    with _pair(T=6, K=3) as (F, Z):
        solver = LegacyAIMSteadyDry(F, Z)
        q, restart = solver._q, 5
        physical_tile_cap = min(128, solver._T * solver._fields)
        sizes = {
            (q, restart + 1): np.dtype(np.float64),
            (q, restart): np.dtype(np.float32),
            (solver._T + 1, restart): np.dtype(np.float64),
            (physical_tile_cap, restart): np.dtype(np.float64),
        }
        live = {}
        original = np.empty

        def track(shape, *args, **kwargs):
            a = original(shape, *args, **kwargs)
            if isinstance(shape, tuple) and shape in sizes and kwargs.get("order") == "F":
                assert a.dtype == sizes[shape]
                assert shape not in live
                live[shape] = weakref.ref(a)
            return a

        verify = solver._streamed_target

        def stream(x):
            assert set(live) == set(sizes)
            assert all(ref() is None for ref in live.values())
            return verify(x)

        monkeypatch.setattr(np, "empty", track)
        monkeypatch.setattr(solver, "_streamed_target", stream)
        result = solver.solve(_sample(F), tol=1e-14, restart=restart, max_iter=7)
        assert result.iterations > restart
        actual_basis_bytes = sum(r * c * dtype.itemsize for (r, c), dtype in sizes.items())
        assert result.estimated_workspace_bytes >= actual_basis_bytes


@pytest.mark.parametrize("restart,expected_budget", [(1, 31008), (2, 32808), (3, 34656)])
def test_small_restart_retains_original_dense_workspace_cap(restart, expected_budget, monkeypatch):
    pytest.importorskip("scipy")
    with _pair(T=3, K=2) as (F, Z):
        f = _sample(F)
        solver = LegacyAIMSteadyDry(F, Z, max_workspace_bytes=expected_budget)
        old = np.empty
        bases = []

        def watch(shape, *args, **kwargs):
            out = old(shape, *args, **kwargs)
            if isinstance(shape, tuple) and shape == (solver._q, restart):
                bases.append(out.dtype)
            return out

        with monkeypatch.context() as ctx:
            ctx.setattr(np, "empty", watch)
            result = solver.solve(f, restart=restart, max_iter=restart)
        assert result.estimated_workspace_bytes == expected_budget
        assert bases == [np.dtype(np.float64)]
        rejected = LegacyAIMSteadyDry(F, Z, max_workspace_bytes=expected_budget - 1)
        with pytest.raises(ValueError, match="workspace"):
            rejected.solve(f, restart=restart, max_iter=restart)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("classic", [False, True])
def test_seam_target_matches_literal_and_each_streamed_field(monkeypatch, reverse, classic):
    with _pair(reverse=reverse, classic=classic, grid=(6, 16)) as (F, Z):
        solver = LegacyAIMSteadyDry(F, Z)
        K, nm = solver._K, solver._nm
        x = np.zeros((solver._fields, nm))
        # One m=1 cosine coefficient excites the duplicate seam; taking
        # D_full alone would lose its zonal divergence/temperature/pressure.
        x[2 * K : 3 * K, solver._T + 1] = np.linspace(0.25, 1.0, K)
        state = x.ravel()
        literal = (
            F.apply_operator(state) - Z.apply_operator(state) + Z.apply_zonal_matrix_tendency(state)
        )
        stream = F.apply_operator(state) - Z.apply_operator(state) + _stream(Z, state)
        if classic:
            d = (literal - F.apply_operator(state)).reshape(x.shape)[:, : solver._T + 1]
            assert np.max(np.abs(d[K : 2 * K])) > 1e-20
            assert np.max(np.abs(d[2 * K : 3 * K])) > 1e-16
            assert np.max(np.abs(d[-1])) > 1e-20

        def no_zonal_stage(*args, **kwargs):
            raise AssertionError("the fast target should not evaluate a complete reference stage")

        monkeypatch.setattr(Z, "apply_operator", no_zonal_stage)
        monkeypatch.setattr(Z, "apply_zonal_matrix_tendency", no_zonal_stage)
        got = solver._target(solver._compact(state)).reshape(solver._fields, nm - 1)
        for reference in (literal, stream):
            expected = -solver._compact(reference).reshape(got.shape)
            for part in (slice(0, K), slice(K, 2 * K), slice(2 * K, 3 * K), slice(3 * K, None)):
                scale = np.linalg.norm(expected[part])
                assert np.linalg.norm(got[part] - expected[part]) <= 5e-13 * scale + 1e-28


@pytest.mark.parametrize("reason", ["derived_full", "nonzonal_pressure", "large_grid"])
def test_seam_target_falls_back_to_literal_without_mutating_source(monkeypatch, reason):
    class ReadOnlyFull(LegacyAIMDry):
        def apply_operator(self, state):
            out = super().apply_operator(state)
            out.flags.writeable = False
            return out

    with _pair(
        grid=(12, 32) if reason == "large_grid" else (6, 16),
        full_type=ReadOnlyFull if reason == "derived_full" else LegacyAIMDry,
    ) as (F, Z):
        solver = LegacyAIMSteadyDry(F, Z)
        x = _sample(F)
        # Even a numerical nonzero must not be truncated by the eligibility check.
        if reason == "nonzonal_pressure":
            lap = Z._lap_logps.copy()
            lap[solver._T + 1] = np.finfo(np.float64).tiny
            monkeypatch.setattr(Z, "_lap_logps", lap)
        v = solver._compact(x)
        x = solver._pack(v)
        expected = -solver._compact(
            F.apply_operator(x) - Z.apply_operator(x) + Z.apply_zonal_matrix_tendency(x)
        )
        matrix = Z.apply_zonal_matrix_tendency
        calls = []

        def tracked(state):
            calls.append(1)
            return matrix(state)

        monkeypatch.setattr(Z, "apply_zonal_matrix_tendency", tracked)
        np.testing.assert_array_equal(solver._target(v), expected)
        assert calls == [1]


def test_close_to_roundoff_uses_literal_target_without_lowering_accuracy(monkeypatch):
    pytest.importorskip("scipy")
    with _pair(grid=(6, 16)) as (F, Z):
        solver = LegacyAIMSteadyDry(F, Z)
        matrix = Z.apply_zonal_matrix_tendency
        calls = []

        def tracked(state):
            calls.append(1)
            return matrix(state)

        monkeypatch.setattr(Z, "apply_zonal_matrix_tendency", tracked)
        solver.solve(_sample(F), tol=1e-14, restart=8, max_iter=3)
        assert calls
        calls.clear()
        solver.solve(_sample(F), tol=1e-10, restart=8, max_iter=3)
        assert not calls


def test_ensure_factors_falls_back_for_zonal_subclass():
    pytest.importorskip("scipy")
    subclass_calls = []

    class TrackedZonal(LegacyAIMDry):
        def apply_zonal_matrix_tendency(self, state_spec, *, nstp=1):
            subclass_calls.append(1)
            return super().apply_zonal_matrix_tendency(state_spec, nstp=nstp)

    with _pair() as (F, Z):
        flags = dict(
            delta=Z.delta,
            classic_omit_cross_ke=Z._omit_ke,
            subtract_arithmetic_temperature_mean=Z._subtract_mean,
            fast_reference_temperature=F.reference_temperature,
            vor_tau_days=1000,
            div_tau_days=1000,
            temperature_tau_days=1000,
        )
        Z_sub = TrackedZonal(Z._model, **flags)
        solver = LegacyAIMSteadyDry(F, Z_sub)
        solver._ensure_factors()
        assert len(subclass_calls) == solver._setup_calls > 0


@pytest.mark.parametrize("reverse,classic", [(False, True), (True, False)])
def test_from_model_bit_identical_to_manual_setup(reverse, classic):
    pytest.importorskip("scipy")
    K, T = 2, 3
    half = np.linspace(1, 0, K + 1)
    sigma = (half[:-1] + half[1:]) / 2
    if reverse:
        sigma, half = sigma[::-1], half[::-1]
    custom_constants = dict(
        radius=6.37e6,
        omega=7.29e-5,
        gravity=9.8,
        r_gas=287.0,
        cp=1004.5,
        p_ref=100000.0,
    )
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
        physical_constants=custom_constants,
    )
    aim_flags = dict(
        delta=2400,
        classic_omit_cross_ke=classic,
        subtract_arithmetic_temperature_mean=classic,
        vor_tau_days=1000,
        div_tau_days=1000,
        temperature_tau_days=1000,
    )
    with DryLBM(**cfg) as full_model, DryLBM(**cfg) as zone_model:
        lat, lon = np.meshgrid(
            np.deg2rad(full_model.lat), np.deg2rad(full_model.lon), indexing="ij"
        )
        bs = dict(
            u=np.broadcast_to(8 * np.cos(lat) + 1.5 * np.cos(lon), (K, *lat.shape)).copy(),
            v=np.broadcast_to(0.75 * np.sin(lon), (K, *lat.shape)).copy(),
            T=220 + 60 * sigma[:, None, None] + 3 * np.sin(lat) + 4 * np.cos(lon),
            ps=100000 + 700 * np.sin(lat) ** 2 + 500 * np.cos(lon),
        )
        full_model.set_basic_state(**bs, warn_subtruncation=False)
        zone_model.set_basic_state(
            **scalar_zonal_basic_state(full_model),
            spectral_truncate=False,
            warn_subtruncation=False,
        )
        F = LegacyAIMDry(full_model, **aim_flags)
        Z = LegacyAIMDry(
            zone_model, fast_reference_temperature=F.reference_temperature, **aim_flags
        )
        raw_forcing = _sample(F)
        raw_forcing[0] = 1e-9  # verify explicit project removes n=0 identically
        with LegacyAIMSteadyDry(F, Z) as manual_solver:
            f_manual = F.project(raw_forcing)
            r_manual = manual_solver.solve(f_manual, tol=1e-10, restart=32, max_iter=180)
            g_manual = F.grid_response(r_manual.state_spec)

        with LegacyAIMSteadyDry.from_model(full_model, **aim_flags) as factory_solver:
            # Explicit projection guardrail: unprojected forcing is still rejected.
            with pytest.raises(ValueError, match="degree-zero"):
                factory_solver.solve(raw_forcing)
            f_factory = factory_solver.project(raw_forcing)
            np.testing.assert_array_equal(f_factory.view(np.uint64), f_manual.view(np.uint64))
            r_factory = factory_solver.solve(f_factory, tol=1e-10, restart=32, max_iter=180)
            g_factory = factory_solver.grid_response(r_factory.state_spec)

        assert r_factory.converged and r_manual.converged
        for field in (
            "state_spec",
            "supplied_forcing_spec",
            "modified_forcing_spec",
            "projected_discrete_residual_spec",
            "projected_full_stage_residual_spec",
            "unprojected_modern_residual_spec",
        ):
            np.testing.assert_array_equal(
                getattr(r_factory, field).view(np.uint64),
                getattr(r_manual, field).view(np.uint64),
            )
        for key in ("u", "v", "T", "ps_Pa"):
            np.testing.assert_array_equal(
                g_factory[key].view(np.uint64),
                g_manual[key].view(np.uint64),
            )
        # Caller-owned full_model remains open and unmodified after context exit.
        assert full_model._handle is not None
        assert full_model.basic_state_revision == 1


def test_from_model_and_manual_close_ownership_lifecycle():
    pytest.importorskip("scipy")
    with _pair() as (F, Z):
        full_model = F._model
        zone_model = Z._model
        f = _sample(F)

        # Manual constructor: close() releases factors and leaves both caller models open.
        with LegacyAIMSteadyDry(F, Z) as manual_solver:
            r = manual_solver.solve(f, tol=1e-10, restart=32, max_iter=180)
            assert r.converged and manual_solver._factors is not None
        assert manual_solver._factors is None
        assert manual_solver._factor_bytes == 0
        assert full_model._handle is not None
        assert zone_model._handle is not None
        # Idempotent close; closed solver rejects further operations.
        manual_solver.close()
        with pytest.raises(RuntimeError, match="closed"):
            manual_solver.solve(f)
        with pytest.raises(RuntimeError, match="closed"):
            manual_solver.project(f)
        with pytest.raises(RuntimeError, match="closed"):
            manual_solver.grid_response(r.state_spec)
        with pytest.raises(RuntimeError, match="closed"):
            manual_solver.__enter__()

        # from_model: close() closes owned zonal DryLBM and leaves full_model open.
        aim_flags = dict(
            delta=2400,
            classic_omit_cross_ke=True,
            subtract_arithmetic_temperature_mean=True,
            vor_tau_days=1000,
            div_tau_days=1000,
            temperature_tau_days=1000,
        )
        solver = LegacyAIMSteadyDry.from_model(full_model, **aim_flags)
        owned_zonal = solver._owned_zonal_model
        assert owned_zonal is not None and owned_zonal is not full_model
        assert owned_zonal._handle is not None
        # Concurrent close while solve lock is held raises RuntimeError.
        assert solver._lock.acquire(blocking=False)
        try:
            with pytest.raises(RuntimeError, match="during an AIM solve"):
                solver.close()
        finally:
            solver._lock.release()
        res = solver.solve(f, tol=1e-10, restart=32, max_iter=180)
        assert res.converged and solver._factors is not None
        solver.close()
        assert solver._factors is None
        assert solver._owned_zonal_model is None
        assert owned_zonal._handle is None
        assert full_model._handle is not None
        # Idempotent second close.
        solver.close()


def test_from_model_midway_failure_closes_internal_zonal_model(monkeypatch):
    with _pair() as (F, _):
        full_model = F._model
        created = []
        orig_init = DryLBM.__init__

        def tracked_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            created.append(self)

        def fail_set_basic_state(self, *args, **kwargs):
            raise RuntimeError("injected midway set_basic_state failure")

        monkeypatch.setattr(DryLBM, "__init__", tracked_init)
        monkeypatch.setattr(DryLBM, "set_basic_state", fail_set_basic_state)
        aim_flags = dict(
            delta=2400,
            classic_omit_cross_ke=True,
            subtract_arithmetic_temperature_mean=True,
        )
        # Failure after cloning zonal DryLBM closes the internal handle cleanly.
        with pytest.raises(RuntimeError, match="injected midway"):
            LegacyAIMSteadyDry.from_model(full_model, **aim_flags)
        assert len(created) == 1
        assert created[0]._handle is None
        assert full_model._handle is not None

        # Non-DryLBM argument rejected before creating any model.
        with pytest.raises(TypeError, match="DryLBM"):
            LegacyAIMSteadyDry.from_model("not_a_model", **aim_flags)  # type: ignore[arg-type]


def test_from_model_budget_guard_rejects_before_mapping_or_allocation(monkeypatch):
    import openlbm.legacy_aim_steady as aim_steady_mod

    aim_flags = dict(
        delta=2400,
        classic_omit_cross_ke=True,
        subtract_arithmetic_temperature_mean=True,
    )

    def forbidden(label):
        def _fail(*args, **kwargs):
            raise AssertionError(f"{label} must not run before max_block_bytes budget guard")

        return _fail

    # 1. Tiny 1-byte cap rejected before mapping, DryLBM clone, LegacyAIMDry, or array allocation.
    with _pair(T=3, K=2) as (F, Z):
        ref = LegacyAIMSteadyDry(F, Z)
        full_model = F._model
        with monkeypatch.context() as ctx:
            ctx.setattr(aim_steady_mod, "scalar_zonal_basic_state", forbidden("mapper"))
            ctx.setattr(DryLBM, "get_basic_state", forbidden("get_basic_state"))
            ctx.setattr(DryLBM, "__init__", forbidden("DryLBM.__init__"))
            ctx.setattr(LegacyAIMDry, "__init__", forbidden("LegacyAIMDry.__init__"))
            ctx.setattr(np, "empty", forbidden("np.empty"))
            ctx.setattr(np, "zeros", forbidden("np.zeros"))
            ctx.setattr(np, "arange", forbidden("np.arange"))
            with pytest.raises(ValueError) as exc_map:
                LegacyAIMSteadyDry.from_model(full_model, max_block_bytes=1, **aim_flags)
        msg_map = str(exc_map.value)
        assert "max_block_bytes" in msg_map
        assert str(ref._mapping_estimate) in msg_map
        assert full_model._handle is not None

    # 2. Factor-build cap (mapping passes, build fails) also rejected before mapping/allocation.
    with _pair(T=5, K=3) as (F, Z):
        ref = LegacyAIMSteadyDry(F, Z, degree_band=5)
        assert ref._build_estimate > ref._mapping_estimate
        cap = ref._mapping_estimate
        full_model = F._model
        with monkeypatch.context() as ctx:
            ctx.setattr(aim_steady_mod, "scalar_zonal_basic_state", forbidden("mapper"))
            ctx.setattr(DryLBM, "get_basic_state", forbidden("get_basic_state"))
            ctx.setattr(DryLBM, "__init__", forbidden("DryLBM.__init__"))
            ctx.setattr(LegacyAIMDry, "__init__", forbidden("LegacyAIMDry.__init__"))
            ctx.setattr(np, "empty", forbidden("np.empty"))
            ctx.setattr(np, "zeros", forbidden("np.zeros"))
            ctx.setattr(np, "arange", forbidden("np.arange"))
            with pytest.raises(ValueError) as exc_build:
                LegacyAIMSteadyDry.from_model(
                    full_model, degree_band=5, max_block_bytes=cap, **aim_flags
                )
        msg_build = str(exc_build.value)
        assert "max_block_bytes" in msg_build
        assert "degree_band=5" in msg_build
        assert str(ref._build_estimate) in msg_build
        assert full_model._handle is not None


def test_memory_cap_errors_name_parameters_values_and_recovery():
    with _pair(T=5, K=3) as (F, Z):
        ref = LegacyAIMSteadyDry(F, Z, degree_band=5)
        f = _sample(F)
        # 1. Mapping estimate exceeds max_block_bytes.
        with pytest.raises(ValueError) as exc_map:
            LegacyAIMSteadyDry(F, Z, max_block_bytes=1)
        msg_map = str(exc_map.value)
        assert "max_block_bytes" in msg_map
        assert str(ref._mapping_estimate) in msg_map
        assert "1" in msg_map
        assert "increase max_block_bytes" in msg_map

        # 2. Banded factor-build estimate exceeds max_block_bytes (mapping passes).
        assert ref._build_estimate > ref._mapping_estimate
        cap = ref._mapping_estimate
        with pytest.raises(ValueError) as exc_build:
            LegacyAIMSteadyDry(F, Z, degree_band=5, max_block_bytes=cap)
        msg_build = str(exc_build.value)
        assert "max_block_bytes" in msg_build
        assert "degree_band=5" in msg_build
        assert str(ref._build_estimate) in msg_build
        assert str(cap) in msg_build
        assert "reduce degree_band" in msg_build

        # 3. Workspace estimate exceeds max_workspace_bytes.
        tight = LegacyAIMSteadyDry(F, Z, max_workspace_bytes=1)
        with pytest.raises(ValueError) as exc_work:
            tight.solve(f, restart=16, max_iter=32)
        msg_work = str(exc_work.value)
        assert "max_workspace_bytes" in msg_work
        assert "restart=16" in msg_work
        assert "1" in msg_work
        assert "reduce restart" in msg_work


def test_from_model_and_helpers_canonical_and_legacy_aliases():
    with _pair(T=3, K=2) as (F, _):
        full_model = F._model
        f_spec = _sample(F)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with LegacyAIMSteadyDry.from_model(
                full_model,
                dt=1800.0,
                classic_omit_cross_ke=True,
                subtract_arithmetic_temperature_mean=True,
            ) as solver:
                res_can = solver.solve(f_spec=f_spec, tol=1e-6, restart=16, max_iter=32)
                gr_can = solver.grid_response(x_spec=res_can.state_spec)
                assert list(gr_can) == ["u", "v", "T", "ps"]
                assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]

                with pytest.warns(DeprecationWarning, match="f_spec"):
                    res_alias = solver.solve(forcing_spec=f_spec, tol=1e-6, restart=16, max_iter=32)
                np.testing.assert_array_equal(res_alias.state_spec, res_can.state_spec)

                with pytest.warns(DeprecationWarning, match="x_spec"):
                    gr_alias = solver.grid_response(state_spec=res_can.state_spec)
                np.testing.assert_array_equal(gr_alias["ps"], gr_can["ps"])
                with pytest.warns(DeprecationWarning, match="ps"):
                    np.testing.assert_array_equal(gr_can["ps_Pa"], gr_can["ps"])

                with pytest.raises(TypeError):
                    solver.grid_response(res_can.state_spec, state_spec=res_can.state_spec)
                with pytest.raises(TypeError):
                    solver.grid_response()
                with pytest.raises(TypeError):
                    solver.solve(f_spec, forcing_spec=f_spec)
                with pytest.raises(TypeError):
                    solver.solve()

        with pytest.warns(DeprecationWarning, match="dt"):
            with LegacyAIMSteadyDry.from_model(
                full_model,
                delta=1800.0,
                classic_omit_cross_ke=True,
                subtract_arithmetic_temperature_mean=True,
            ) as solver_alias:
                res_delta = solver_alias.solve(f_spec=f_spec, tol=1e-6, restart=16, max_iter=32)
        np.testing.assert_array_equal(res_delta.state_spec, res_can.state_spec)

        with pytest.raises(TypeError):
            LegacyAIMSteadyDry.from_model(
                full_model,
                dt=1800.0,
                delta=1800.0,
                classic_omit_cross_ke=True,
                subtract_arithmetic_temperature_mean=True,
            )
        with pytest.raises(TypeError):
            LegacyAIMSteadyDry.from_model(
                full_model,
                classic_omit_cross_ke=True,
                subtract_arithmetic_temperature_mean=True,
            )
