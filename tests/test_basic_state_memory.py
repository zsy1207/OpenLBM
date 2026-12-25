"""Regression tests for lean BasicState allocation, resting C API accessors, and ApplyWorkspace aliasing."""

from __future__ import annotations

import ctypes
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from conftest import make_3d_basic_state
from openlbm import DryLBM
from openlbm.core import get_lib

_MIB = 1024 * 1024
# Historical pre-optimization baseline (c01ac9b, T42L20, num_threads=1, including
# PR #50 compact BTD/Schur cutoff, PR #39 caller/team spectral lease, PR #35, PR #40 padded
# level-stride workspace, PR #61 field cleanup, PR #73 Stockham FFT tables, and PR #78
# batched Legendre GEMM):
#   resting handle: 21,709,684 bytes (20.7040 MiB) -> 8,274,708 bytes (7.8914 MiB), -12.8126 MiB
#   3D handle after apply(): 84,583,312 bytes (80.6649 MiB) -> 76,705,072 bytes (73.1517 MiB), -7.5133 MiB
#     (3 omitted BasicState 3D buffers + 2 aliased ApplyWorkspace buffers + 1 omitted bs_T_anom cache)
_BASELINE_T42L20_REST_BYTES = 21_709_684
_BASELINE_T42L20_3D_BYTES = 84_583_312
# The historical rest threshold is a rounded MiB target for a single
# sizeof-inclusive footprint baseline, not an exact cross-ABI payload count.
# Allow at most one cache line of fixed metadata/accounting granularity only
# for this comparison; the 3D savings and exact transition checks stay strict.
_REST_HISTORICAL_ACCOUNTING_GRANULARITY_BYTES = 64


def test_resting_state_basic_state_grid_and_state_transforms_match_uniform_3d() -> None:
    """Resting basic-state C API accessors must match an equivalent uniform 3D basic state."""
    rng = np.random.default_rng(2026)
    with (
        DryLBM(truncation=10, nlev=5, num_threads=1) as rest_model,
        DryLBM(truncation=10, nlev=5, num_threads=1) as full_model,
    ):
        T0 = np.linspace(215.0, 285.0, rest_model.nlev, dtype=np.float64)
        ps0 = 98765.0
        rest_model.set_basic_state_rest(T0_profile=T0, ps0=ps0)

        u_zero = np.zeros((full_model.nlev, full_model.nlat, full_model.nlon), dtype=np.float64)
        v_zero = np.zeros_like(u_zero)
        T_unif = np.broadcast_to(T0[:, None, None], u_zero.shape).copy()
        ps_unif = np.full((full_model.nlat, full_model.nlon), ps0, dtype=np.float64)
        full_model.set_basic_state(u=u_zero, v=v_zero, T=T_unif, ps=ps_unif)

        # 1. openlbm_get_basic_state_grid
        bs_rest = rest_model.get_basic_state()
        bs_full = full_model.get_basic_state()
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(bs_rest[key], bs_full[key])

        # Verify partial-pointer C API call on resting state
        lib = get_lib().lib
        ps_only = np.empty((rest_model.nlat, rest_model.nlon), dtype=np.float64)
        rc = lib.openlbm_get_basic_state_grid(
            rest_model._handle,
            None,
            None,
            None,
            ps_only.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        assert rc == 0
        np.testing.assert_array_equal(ps_only, ps_unif)

        # 2. openlbm_state_grid_to_spec with ps_is_pa=True and ps_is_pa=False
        vor_g = rng.standard_normal(u_zero.shape) * 1e-6
        div_g = rng.standard_normal(u_zero.shape) * 1e-6
        T_g = rng.standard_normal(u_zero.shape) * 0.5
        ps_pa_g = rng.standard_normal((rest_model.nlat, rest_model.nlon)) * 100.0
        pi_g = ps_pa_g / ps0

        spec_rest_pa = rest_model.state_grid_to_spec(
            vor=vor_g, div=div_g, T=T_g, ps=ps_pa_g, ps_is_pa=True
        )
        spec_full_pa = full_model.state_grid_to_spec(
            vor=vor_g, div=div_g, T=T_g, ps=ps_pa_g, ps_is_pa=True
        )
        np.testing.assert_array_equal(spec_rest_pa, spec_full_pa)

        spec_rest_pi = rest_model.state_grid_to_spec(
            vor=vor_g, div=div_g, T=T_g, ps=pi_g, ps_is_pa=False
        )
        spec_full_pi = full_model.state_grid_to_spec(
            vor=vor_g, div=div_g, T=T_g, ps=pi_g, ps_is_pa=False
        )
        np.testing.assert_array_equal(spec_rest_pi, spec_full_pi)
        np.testing.assert_allclose(spec_rest_pa, spec_rest_pi, rtol=1e-14, atol=1e-14)

        # 3. openlbm_state_spec_to_grid
        grid_rest = rest_model.state_spec_to_grid(spec_rest_pa)
        grid_full = full_model.state_spec_to_grid(spec_full_pa)
        for key in ("u", "v", "vor", "div", "T", "ps"):
            np.testing.assert_array_equal(grid_rest[key], grid_full[key])


def test_3d_apply_numerical_equivalence_and_workspace_aliasing() -> None:
    """Verify inline T - T0[k] and in-place vor_p/div_p aliasing in 3D LinearOperator::apply()."""
    rng = np.random.default_rng(77)

    # 1. Uniform 3D basic state through 3D apply() must match resting pure-spectral fast path
    with (
        DryLBM(truncation=10, nlev=5, num_threads=1) as m_rest,
        DryLBM(truncation=10, nlev=5, num_threads=1) as m_3d,
    ):
        T0 = np.linspace(220.0, 280.0, m_rest.nlev, dtype=np.float64)
        ps0 = 100500.0
        m_rest.set_basic_state_rest(T0_profile=T0, ps0=ps0)
        u0 = np.zeros((m_3d.nlev, m_3d.nlat, m_3d.nlon), dtype=np.float64)
        v0 = np.zeros_like(u0)
        T_unif = np.broadcast_to(T0[:, None, None], u0.shape).copy()
        ps_unif = np.full((m_3d.nlat, m_3d.nlon), ps0, dtype=np.float64)
        m_3d.set_basic_state(u=u0, v=v0, T=T_unif, ps=ps_unif)

        x = rng.standard_normal(m_rest.state_size) * 1e-6
        # Global-mean (n=0) vorticity and divergence are identically zero on the sphere
        for k in range(m_rest.nlev):
            x[k * m_rest.nmodes] = 0.0
            x[(m_rest.nlev + k) * m_rest.nmodes] = 0.0
        y_rest = m_rest.apply_operator(x)
        y_3d = m_3d.apply_operator(x)
        rel_err = float(np.linalg.norm(y_3d - y_rest) / np.linalg.norm(y_rest))
        assert rel_err < 1e-12, (
            f"Uniform 3D apply() diverged from resting fast path: rel_err={rel_err:.3e}"
        )

    # 2. Full 3D basic state: repeated apply(), multi-thread consistency, and strict linearity
    with (
        DryLBM(truncation=15, nlev=8, num_threads=1) as m1,
        DryLBM(truncation=15, nlev=8, num_threads=2) as m2,
    ):
        bs = make_3d_basic_state(m1.lat, m1.lon, m1.sigma)
        m1.set_basic_state(**bs)
        m2.set_basic_state(**bs)

        x = rng.standard_normal(m1.state_size) * 1e-6
        z = rng.standard_normal(m1.state_size) * 1e-6

        y1_first = m1.apply_operator(x)
        y1_second = m1.apply_operator(x)
        np.testing.assert_array_equal(y1_first, y1_second)

        y2 = m2.apply_operator(x)
        rel_mt = float(np.linalg.norm(y2 - y1_first) / np.linalg.norm(y1_first))
        assert rel_mt < 1e-14, f"Multi-threaded 3D apply() mismatch: rel_err={rel_mt:.3e}"

        a, b = 1.73, -0.89
        Lz = m1.apply_operator(z)
        Lab = m1.apply_operator(a * x + b * z)
        expected = a * y1_first + b * Lz
        rel_lin = float(np.linalg.norm(Lab - expected) / np.linalg.norm(expected))
        assert rel_lin < 1e-12, f"3D apply() linearity violated: rel_err={rel_lin:.3e}"


def test_t42l20_memory_reduction_and_state_transitions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify historical footprint savings and exact state transitions on T42L20.

    The 3D baseline was recorded with dense Schur tables up to n = 20, so compare at that cutoff.
    """
    monkeypatch.setenv("OPENLBM_SCHUR_CUTOFF", "20")
    with DryLBM(truncation=42, nlev=20, num_threads=1) as m:
        x = np.zeros(m.state_size, dtype=np.float64)
        x[1] = 1e-6
        rest_mem_cold = m.memory_bytes
        # Warm the resting preconditioner so the historical baseline comparison includes BTD tables
        _ = m.solve_steady_spec(x, max_iter=1)
        rest_mem_warm = m.memory_bytes
        assert rest_mem_warm > rest_mem_cold
        rest_drop = _BASELINE_T42L20_REST_BYTES - rest_mem_warm
        nominal_rest_drop = math.ceil(12.8 * _MIB)
        assert rest_drop + _REST_HISTORICAL_ACCOUNTING_GRANULARITY_BYTES >= nominal_rest_drop, (
            f"Expected a nominal 12.8 MiB T42L20 rest-handle drop "
            f"({nominal_rest_drop} bytes, historical accounting granularity "
            f"{_REST_HISTORICAL_ACCOUNTING_GRANULARITY_BYTES} bytes), got {rest_drop} bytes "
            f"(current={rest_mem_warm}, baseline={_BASELINE_T42L20_REST_BYTES})"
        )

        bs = make_3d_basic_state(m.lat, m.lon, m.sigma)
        m.set_basic_state(**bs)
        _ = m.apply_operator(x)
        mem_3d_cold = m.memory_bytes

        # Warm the 3D dense Schur tables (cutoff=20) before checking against the historical 3D baseline
        _ = m.solve_steady_spec(x, max_iter=1)
        mem_3d = m.memory_bytes
        assert mem_3d > mem_3d_cold
        drop_3d = _BASELINE_T42L20_3D_BYTES - mem_3d
        assert drop_3d >= 6.2 * _MIB, (
            f"Expected >= 6.2 MiB drop on T42L20 3D handle, got {drop_3d / _MIB:.4f} MiB "
            f"(current={mem_3d}, baseline={_BASELINE_T42L20_3D_BYTES})"
        )

        # Switching back to resting state must release all 3D BasicState, ApplyWorkspace,
        # and lazy preconditioner buffers (returning to the cold resting footprint)
        m.set_basic_state_rest()
        assert m.memory_bytes == rest_mem_cold

        # Transitioning back to 3D, applying, and warming must match the first 3D footprint and output
        y_first_ref = None
        m.set_basic_state(**bs)
        y_first_ref = m.apply_operator(x)
        assert m.memory_bytes == mem_3d_cold
        _ = m.solve_steady_spec(x, max_iter=1)
        assert m.memory_bytes == mem_3d

        m.set_basic_state_rest()
        assert m.memory_bytes == rest_mem_cold

        m.set_basic_state(**bs)
        y_second = m.apply_operator(x)
        np.testing.assert_array_equal(y_second, y_first_ref)


def test_basic_state_two_way_transitions_and_concurrent_apply() -> None:
    """Verify rest <-> 3D transitions and concurrent apply_operator calls across threads."""
    rng = np.random.default_rng(2027)
    with DryLBM(truncation=10, nlev=5, num_threads=1) as m:
        bs_3d = make_3d_basic_state(m.lat, m.lon, m.sigma)
        x = rng.standard_normal(m.state_size) * 1e-6

        y_rest_0 = m.apply_operator(x)
        m.set_basic_state(**bs_3d)
        y_3d_0 = m.apply_operator(x)
        assert not np.allclose(y_3d_0, y_rest_0)

        m.set_basic_state_rest()
        y_rest_1 = m.apply_operator(x)
        np.testing.assert_array_equal(y_rest_1, y_rest_0)

        m.set_basic_state(**bs_3d)
        y_3d_1 = m.apply_operator(x)
        np.testing.assert_array_equal(y_3d_1, y_3d_0)

    def _run_worker(is_3d: bool, seed: int) -> tuple[np.ndarray, np.ndarray]:
        local_rng = np.random.default_rng(seed)
        with DryLBM(truncation=10, nlev=5, num_threads=1) as model:
            if is_3d:
                model.set_basic_state(**make_3d_basic_state(model.lat, model.lon, model.sigma))
            else:
                model.set_basic_state_rest()
            vec = local_rng.standard_normal(model.state_size) * 1e-6
            out = model.apply_operator(vec)
            bs_grid = model.get_basic_state()
            return out, bs_grid["T"]

    seq_rest_out, seq_rest_T = _run_worker(False, 101)
    seq_3d_out, seq_3d_T = _run_worker(True, 202)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs_rest = [pool.submit(_run_worker, False, 101) for _ in range(4)]
        futs_3d = [pool.submit(_run_worker, True, 202) for _ in range(4)]
        for fut in futs_rest:
            out, t_arr = fut.result()
            np.testing.assert_array_equal(out, seq_rest_out)
            np.testing.assert_array_equal(t_arr, seq_rest_T)
        for fut in futs_3d:
            out, t_arr = fut.result()
            np.testing.assert_array_equal(out, seq_3d_out)
            np.testing.assert_array_equal(t_arr, seq_3d_T)


def test_lean_storage_preserved_across_truncate_and_projection_rollback() -> None:
    """Verify lean rest/3D storage and atomic rollback across rest, raw, and explicit truncate paths."""
    rng = np.random.default_rng(2028)
    with DryLBM(truncation=15, nlev=5, num_threads=1) as m:
        x = rng.standard_normal(m.state_size) * 1e-6
        bs = make_3d_basic_state(m.lat, m.lon, m.sigma)

        # Warm spectral scratch pool once via a 2D transform, then reset to rest so
        # memory_bytes comparisons isolate BasicState + LinearOperator storage.
        _ = m.grid_to_spec_2d(np.zeros((m.nlat, m.nlon), dtype=np.float64))
        m.set_basic_state_rest()
        rest_mem = m.memory_bytes
        bs_rest_before = {k: v.copy() for k, v in m.get_basic_state().items()}
        y_rest_before = m.apply_operator(x)

        # 1. Explicit truncate_basic_state() on resting state is a no-op and preserves lean rest storage.
        m.truncate_basic_state()
        assert m.memory_bytes == rest_mem
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(m.get_basic_state()[key], bs_rest_before[key])
        np.testing.assert_array_equal(m.apply_operator(x), y_rest_before)

        # 2. Failed opt-in projection from resting state rolls back atomically with lean rest storage.
        ps_overflow = np.full((m.nlat, m.nlon), 1.0, dtype=np.float64)
        ps_overflow[: m.nlat // 2, :] = 1e307
        with pytest.raises(
            RuntimeError, match=r"spectrally projected ps must be finite and strictly positive"
        ):
            m.set_basic_state(
                u=bs["u"], v=bs["v"], T=bs["T"], ps=ps_overflow, spectral_truncate=True
            )
        assert m.memory_bytes == rest_mem
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(m.get_basic_state()[key], bs_rest_before[key])
        np.testing.assert_array_equal(m.apply_operator(x), y_rest_before)

        # 3. Raw 3D, opt-in truncated 3D, and explicit truncate_basic_state() all keep identical lean 3D storage.
        m.set_basic_state(**bs, spectral_truncate=False, warn_subtruncation=False)
        _ = m.apply_operator(x)
        mem_raw_3d = m.memory_bytes

        m.truncate_basic_state()
        y_explicit_trunc = m.apply_operator(x)
        bs_explicit_trunc = {k: v.copy() for k, v in m.get_basic_state().items()}
        assert m.memory_bytes == mem_raw_3d

        m.set_basic_state(**bs, spectral_truncate=True)
        y_opt_trunc = m.apply_operator(x)
        bs_opt_trunc = {k: v.copy() for k, v in m.get_basic_state().items()}
        assert m.memory_bytes == mem_raw_3d
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(bs_opt_trunc[key], bs_explicit_trunc[key])
        np.testing.assert_array_equal(y_opt_trunc, y_explicit_trunc)

        # 4. Failed opt-in projection from 3D state rolls back atomically with lean 3D storage.
        with pytest.raises(
            RuntimeError, match=r"spectrally projected ps must be finite and strictly positive"
        ):
            m.set_basic_state(
                u=bs["u"], v=bs["v"], T=bs["T"], ps=ps_overflow, spectral_truncate=True
            )
        assert m.memory_bytes == mem_raw_3d
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(m.get_basic_state()[key], bs_opt_trunc[key])
        np.testing.assert_array_equal(m.apply_operator(x), y_opt_trunc)

        # 5. Failed explicit truncate_basic_state() on raw 3D rolls back atomically with lean 3D storage.
        m.set_basic_state(
            u=bs["u"],
            v=bs["v"],
            T=bs["T"],
            ps=ps_overflow,
            spectral_truncate=False,
            warn_subtruncation=False,
        )
        y_raw_overflow = m.apply_operator(x)
        bs_raw_overflow = {k: v.copy() for k, v in m.get_basic_state().items()}
        assert m.memory_bytes == mem_raw_3d

        with pytest.raises(
            RuntimeError, match=r"spectrally projected ps must be finite and strictly positive"
        ):
            m.truncate_basic_state()
        assert m.memory_bytes == mem_raw_3d
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(m.get_basic_state()[key], bs_raw_overflow[key])
        np.testing.assert_array_equal(m.apply_operator(x), y_raw_overflow)
