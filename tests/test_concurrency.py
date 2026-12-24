"""Multi-threaded concurrency regression tests on a shared DryLBM handle."""

from __future__ import annotations

import concurrent.futures
import ctypes

import numpy as np
import pytest

from openlbm import DryLBM, SolverType, TimeScheme


def _make_jet_u(model: DryLBM, amp: float = 25.0) -> np.ndarray:
    u_bs = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
    for k in range(model.nlev):
        u_bs[k, :, :] = (amp * np.sin(np.pi * model.sigma[k])) * (
            np.cos(np.deg2rad(model.lat))[:, None] ** 2
        )
    return u_bs


def test_concurrent_apply_operator_and_integrate_spec() -> None:
    """Concurrent apply_operator and SEMI_IMPLICIT integrate_spec with distinct dt values."""
    rng = np.random.default_rng(42)
    n_workers = 4
    n_iters = 8

    with DryLBM(truncation=21, nlev=5, num_threads=1) as model:
        model.set_basic_state(u=_make_jet_u(model))

        xs = [rng.standard_normal(model.state_size) for _ in range(n_workers)]
        fs = [rng.standard_normal(model.state_size) * 1e-6 for _ in range(n_workers)]
        dts = [600.0, 900.0, 1200.0, 1800.0]

        refs = [model.apply_operator(x) for x in xs]
        irefs = [
            model.integrate_spec(
                f_spec=fs[i], dt=dts[i], nsteps=3, scheme=TimeScheme.SEMI_IMPLICIT
            )[0]
            for i in range(n_workers)
        ]

        def worker(i: int) -> None:
            ref_norm = max(float(np.linalg.norm(refs[i])), 1e-30)
            iref_norm = max(float(np.linalg.norm(irefs[i])), 1e-30)
            for _ in range(n_iters):
                y = model.apply_operator(xs[i])
                assert np.all(np.isfinite(y))
                rel_op = float(np.linalg.norm(y - refs[i])) / ref_norm
                assert rel_op < 1e-12, f"worker {i} apply_operator rel_err={rel_op}"

                x_out, info = model.integrate_spec(
                    f_spec=fs[i], dt=dts[i], nsteps=3, scheme=TimeScheme.SEMI_IMPLICIT
                )
                assert info.converged
                assert np.all(np.isfinite(x_out))
                rel_int = float(np.linalg.norm(x_out - irefs[i])) / iref_norm
                assert rel_int < 1e-12, f"worker {i} integrate_spec rel_err={rel_int}"

                assert model.memory_bytes > 0

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = [executor.submit(worker, i) for i in range(n_workers)]
            for fut in futures:
                fut.result()


def test_concurrent_steady_solve_and_spectral_transforms() -> None:
    """Concurrent GMRES steady solves and 3D spectral transforms share one handle safely."""
    rng = np.random.default_rng(123)
    n_workers = 4

    with DryLBM(truncation=15, nlev=4, num_threads=1) as model:
        model.set_basic_state(u=_make_jet_u(model, amp=15.0))

        fs = [rng.standard_normal(model.state_size) * 1e-6 for _ in range(n_workers)]
        grids = [
            rng.standard_normal((model.nlev, model.nlat, model.nlon))
            for _ in range(n_workers)
        ]

        steady_refs = [
            model.solve_steady_spec(
                fs[i], tol=1e-8, max_iter=300, restart=30, solver=SolverType.GMRES
            )[0]
            for i in range(n_workers)
        ]
        spec_refs = [model.grid_to_spec_3d(grids[i]) for i in range(n_workers)]
        grid_refs = [model.spec_to_grid_3d(spec_refs[i]) for i in range(n_workers)]

        def worker(i: int) -> None:
            sref_norm = max(float(np.linalg.norm(steady_refs[i])), 1e-30)
            sp_norm = max(float(np.linalg.norm(spec_refs[i])), 1e-30)
            gr_norm = max(float(np.linalg.norm(grid_refs[i])), 1e-30)

            for _ in range(3):
                sp = model.grid_to_spec_3d(grids[i])
                assert float(np.linalg.norm(sp - spec_refs[i])) / sp_norm < 1e-12
                gr = model.spec_to_grid_3d(sp)
                assert float(np.linalg.norm(gr - grid_refs[i])) / gr_norm < 1e-12

            x_sol, info = model.solve_steady_spec(
                fs[i], tol=1e-8, max_iter=300, restart=30, solver=SolverType.GMRES
            )
            assert info.converged
            assert np.all(np.isfinite(x_sol))
            rel_err = float(np.linalg.norm(x_sol - steady_refs[i])) / sref_norm
            assert rel_err < 1e-12, f"worker {i} steady_solve rel_err={rel_err}"

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = [executor.submit(worker, i) for i in range(n_workers)]
            for fut in futures:
                fut.result()


def test_concurrent_error_state_isolation() -> None:
    """Thread-local error reporting isolates errors from concurrent successful calls."""
    rng = np.random.default_rng(7)

    with DryLBM(truncation=15, nlev=4, num_threads=1) as model:
        model.set_basic_state(u=_make_jet_u(model, amp=10.0))
        x = rng.standard_normal(model.state_size)
        ref = model.apply_operator(x)
        ref_norm = max(float(np.linalg.norm(ref)), 1e-30)

        def error_worker() -> None:
            for _ in range(30):
                with pytest.raises(RuntimeError, match=r"dt\b.*> 0"):
                    model.integrate_spec(
                        dt=-10.0, nsteps=1, scheme=TimeScheme.SEMI_IMPLICIT
                    )
                # Direct C API null-pointer error check on this thread
                null_dbl = ctypes.POINTER(ctypes.c_double)()
                rc = model._lib.openlbm_apply_operator(
                    model._handle, null_dbl, null_dbl
                )
                assert rc != 0
                err = model._lib.openlbm_last_error(model._handle).decode("utf-8")
                assert "null pointer" in err

        def ok_worker() -> None:
            for _ in range(30):
                y = model.apply_operator(x)
                assert float(np.linalg.norm(y - ref)) / ref_norm < 1e-12

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futs = [
                executor.submit(error_worker),
                executor.submit(ok_worker),
                executor.submit(ok_worker),
                executor.submit(error_worker),
            ]
            for fut in futs:
                fut.result()


def test_per_handle_error_isolation_single_thread() -> None:
    """Two live handles on one thread keep independent openlbm_last_error state."""
    rng = np.random.default_rng(17)

    with DryLBM(truncation=15, nlev=4, num_threads=1) as model_a, DryLBM(
        truncation=15, nlev=4, num_threads=1
    ) as model_b:
        x_a = rng.standard_normal(model_a.state_size)
        x_b = rng.standard_normal(model_b.state_size)

        def last_err(m: DryLBM) -> str:
            return m._lib.openlbm_last_error(m._handle).decode("utf-8")

        assert last_err(model_a) == ""
        assert last_err(model_b) == ""

        # Rejected integration on A must not leak to B
        with pytest.raises(RuntimeError, match=r"dt\b.*> 0"):
            model_a.integrate_spec(dt=-10.0, nsteps=1, scheme=TimeScheme.SEMI_IMPLICIT)

        err_a = last_err(model_a)
        assert "dt" in err_a
        assert last_err(model_b) == ""

        # Successful apply_operator on B must not clear A's error
        y_b = model_b.apply_operator(x_b)
        assert np.all(np.isfinite(y_b))
        assert last_err(model_a) == err_a
        assert last_err(model_b) == ""

        # Distinct error on B must leave A's error intact
        null_dbl = ctypes.POINTER(ctypes.c_double)()
        rc = model_b._lib.openlbm_apply_operator(model_b._handle, null_dbl, null_dbl)
        assert rc != 0
        err_b = last_err(model_b)
        assert "null pointer" in err_b
        assert last_err(model_a) == err_a

        # Successful apply_operator on A clears A's error without affecting B's error
        y_a = model_a.apply_operator(x_a)
        assert np.all(np.isfinite(y_a))
        assert last_err(model_a) == ""
        assert last_err(model_b) == err_b


def test_set_basic_state_invalidates_imex_cache() -> None:
    """Updating basic state clears cached IMEX LU factorizations cleanly."""
    rng = np.random.default_rng(99)

    with DryLBM(truncation=15, nlev=4, num_threads=1) as model, DryLBM(
        truncation=15, nlev=4, num_threads=1
    ) as fresh:
        f = rng.standard_normal(model.state_size) * 1e-6
        dts = [600.0, 1200.0, 1800.0, 2400.0]

        # Populate IMEX cache on initial basic state
        model.set_basic_state(u=_make_jet_u(model, amp=15.0))
        for dt in dts:
            model.integrate_spec(f_spec=f, dt=dt, nsteps=2, scheme=TimeScheme.SEMI_IMPLICIT)

        # Switch to a different temperature profile & jet basic state
        T_new = np.full((model.nlev, model.nlat, model.nlon), 260.0, dtype=np.float64)
        for k in range(model.nlev):
            T_new[k, :, :] = 220.0 + 70.0 * model.sigma[k]
        u_new = _make_jet_u(model, amp=30.0)
        model.set_basic_state(u=u_new, T=T_new)
        fresh.set_basic_state(u=u_new, T=T_new)

        refs = [
            fresh.integrate_spec(
                f_spec=f, dt=dt, nsteps=3, scheme=TimeScheme.SEMI_IMPLICIT
            )[0]
            for dt in dts
        ]

        def worker(i: int) -> None:
            out, _ = model.integrate_spec(
                f_spec=f, dt=dts[i], nsteps=3, scheme=TimeScheme.SEMI_IMPLICIT
            )
            rel = float(np.linalg.norm(out - refs[i])) / max(
                float(np.linalg.norm(refs[i])), 1e-30
            )
            assert rel < 1e-12

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            for fut in [executor.submit(worker, i) for i in range(4)]:
                fut.result()
