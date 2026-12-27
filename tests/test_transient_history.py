"""Tests for Python transient history orchestration, grid restarts, and CF-1.8 time metadata."""

from __future__ import annotations

import subprocess
import warnings
from pathlib import Path
from typing import Any

import netCDF4
import numpy as np
import pytest
import xarray as xr
from conftest import make_gill_heating, resolve_openlbm_cli
from openlbm import DryLBM, TimeScheme
from openlbm.io import read_grib, read_netcdf, to_xarray, write_netcdf


def _make_forcing(model: DryLBM) -> np.ndarray:
    return make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)


# ---------------------------------------------------------------------------
# 1. DryLBM.integrate() trajectory recording & validation
# ---------------------------------------------------------------------------


def test_integrate_trajectory_shapes_and_time_coords() -> None:
    """output_interval records (ntime, nlev, nlat, nlon) fields and 1D time in seconds."""
    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        Q = _make_forcing(model)
        dt = 1800.0
        nsteps = 10
        res = model.integrate(
            forcing_T=Q,
            dt=dt,
            nsteps=nsteps,
            scheme=TimeScheme.SEMI_IMPLICIT,
            output_interval=4,
            include_initial=True,
        )
        # Sampled steps: 0, 4, 8, 10 -> 4 snapshots
        expected_time = np.array([0.0, 4 * dt, 8 * dt, 10 * dt], dtype=np.float64)
        np.testing.assert_allclose(res["time"], expected_time, rtol=0.0, atol=0.0)
        for key in ("u", "v", "vor", "div", "T"):
            assert res[key].shape == (4, model.nlev, model.nlat, model.nlon)
            assert np.all(np.isfinite(res[key]))
        assert res["ps"].shape == (4, model.nlat, model.nlon)
        assert np.all(np.isfinite(res["ps"]))
        # Initial state is zero perturbation
        for key in ("u", "v", "vor", "div", "T", "ps"):
            np.testing.assert_array_equal(res[key][0], 0.0)

        info = res["info"]
        assert info.mode == "transient"
        assert info.dt == dt
        assert info.nsteps == nsteps
        assert info.scheme == "semi_implicit"
        assert info.total_time_sec == nsteps * dt
        assert info.output_interval == 4
        assert info.iterations == nsteps

        # include_initial=False omits t=0
        res_no_init = model.integrate(
            forcing_T=Q,
            dt=dt,
            nsteps=nsteps,
            scheme=TimeScheme.SEMI_IMPLICIT,
            output_interval=4,
            include_initial=False,
        )
        np.testing.assert_allclose(res_no_init["time"], expected_time[1:], rtol=0.0, atol=0.0)
        for key in ("u", "v", "vor", "div", "T", "ps"):
            np.testing.assert_allclose(res_no_init[key], res[key][1:], rtol=1e-14, atol=1e-14)


def test_integrate_zero_nsteps_with_output_interval() -> None:
    """nsteps=0 with output_interval returns t=0 when include_initial=True, else raises."""
    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        Q = _make_forcing(model)
        res = model.integrate(
            forcing_T=Q,
            dt=1800.0,
            nsteps=0,
            output_interval=4,
            include_initial=True,
        )
        np.testing.assert_array_equal(res["time"], [0.0])
        assert res["T"].shape == (1, model.nlev, model.nlat, model.nlon)
        assert res["ps"].shape == (1, model.nlat, model.nlon)
        assert res["info"].total_time_sec == 0.0

        with pytest.raises(ValueError, match="include_initial=False"):
            model.integrate(
                forcing_T=Q,
                dt=1800.0,
                nsteps=0,
                output_interval=4,
                include_initial=False,
            )


@pytest.mark.parametrize("bad_interval", [0, -1, -5, True, False, 1.5, "4"])
def test_integrate_rejects_invalid_output_interval(bad_interval: object) -> None:
    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        with pytest.raises((ValueError, TypeError)):
            model.integrate(dt=1800.0, nsteps=4, output_interval=bad_interval)  # type: ignore[arg-type]


def test_integrate_stops_immediately_on_nonfinite_chunk() -> None:
    """Chunked integration stops with a clear RuntimeError if any chunk overflows."""
    with DryLBM(truncation=10, nlev=5, num_threads=1) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=2.0)
        chunk_calls = 0
        orig_fn = model._lib.openlbm_integrate_spec_ex

        def spy_fn(*args: object) -> int:
            nonlocal chunk_calls
            chunk_calls += 1
            return int(orig_fn(*args))

        model._lib.openlbm_integrate_spec_ex = spy_fn
        try:
            with pytest.raises(
                RuntimeError,
                match=r"Non-finite state encountered during rk4 integration at step \d+/40 "
                r"\(t=.*s, dt=1e\+06s\); try a smaller dt\.",
            ):
                model.integrate(
                    forcing_T=Q,
                    dt=1.0e6,
                    nsteps=40,
                    scheme=TimeScheme.RK4,
                    output_interval=5,
                )
        finally:
            model._lib.openlbm_integrate_spec_ex = orig_fn
        assert 1 <= chunk_calls < 8


def test_integrate_nonfinite_grid_snapshot_raises_runtime_error() -> None:
    """Non-finite grid fields written directly into output slices raise RuntimeError."""
    import ctypes

    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        Q = _make_forcing(model)
        orig_fn = model._lib.openlbm_state_spec_to_grid

        def inject_nan_u(
            h: object,
            state_p: object,
            u_p: object,
            v_p: object,
            vor_p: object,
            div_p: object,
            T_p: object,
            ps_p: object,
        ) -> int:
            rc = int(orig_fn(h, state_p, u_p, v_p, vor_p, div_p, T_p, ps_p))
            ctypes.cast(u_p, ctypes.POINTER(ctypes.c_double))[0] = float("nan")
            return rc

        model._lib.openlbm_state_spec_to_grid = inject_nan_u
        try:
            with pytest.raises(
                RuntimeError,
                match=r"Non-finite grid field 'u' encountered during semi_implicit "
                r"integration at t=0s \(dt=1800s\); try a smaller dt\.",
            ):
                model.integrate(
                    forcing_T=Q,
                    dt=1800.0,
                    nsteps=2,
                    scheme=TimeScheme.SEMI_IMPLICIT,
                    output_interval=1,
                    include_initial=True,
                )
        finally:
            model._lib.openlbm_state_spec_to_grid = orig_fn


@pytest.mark.parametrize("scheme", [TimeScheme.SEMI_IMPLICIT, TimeScheme.RK4])
def test_integrate_trajectory_matvecs_and_null_info_chunks(scheme: TimeScheme) -> None:
    """Intermediate trajectory chunks pass NULL info, reuse x_curr in place, and report exact matvecs."""
    import ctypes

    matvecs_per_step = 4 if scheme == TimeScheme.RK4 else 2
    nsteps = 16
    dt = 600.0
    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        Q = _make_forcing(model)

        # Spy on openlbm_integrate_spec_ex to ensure intermediate chunks pass None for info
        # and alias x_out_spec == x0_spec in place.
        calls: list[tuple[int, bool, bool]] = []
        orig_ex = model._lib.openlbm_integrate_spec_ex

        def spy_ex(
            h: object,
            x0_p: object,
            f_p: object,
            dt_arg: float,
            n_arg: int,
            scheme_arg: int,
            x_out_p: object,
            info_p: object,
        ) -> int:
            x0_addr = ctypes.cast(x0_p, ctypes.c_void_p).value
            xout_addr = ctypes.cast(x_out_p, ctypes.c_void_p).value
            calls.append((int(n_arg), info_p is None, x0_addr == xout_addr))
            return int(orig_ex(h, x0_p, f_p, dt_arg, n_arg, scheme_arg, x_out_p, info_p))

        model._lib.openlbm_integrate_spec_ex = spy_ex
        try:
            res = model.integrate(
                forcing_T=Q,
                dt=dt,
                nsteps=nsteps,
                scheme=scheme,
                output_interval=1,
                include_initial=True,
            )
        finally:
            model._lib.openlbm_integrate_spec_ex = orig_ex

        assert res["info"].matvecs == matvecs_per_step * nsteps + 1
        assert len(calls) == nsteps
        assert all(n_arg == 1 and is_null and aliased for n_arg, is_null, aliased in calls[:-1])
        assert calls[-1] == (1, False, True)

        # Also verify uneven final chunk (nsteps=10, output_interval=4 -> chunks 4, 4, 2)
        res_uneven = model.integrate(
            forcing_T=Q,
            dt=dt,
            nsteps=10,
            scheme=scheme,
            output_interval=4,
            include_initial=True,
        )
        assert res_uneven["info"].matvecs == matvecs_per_step * 10 + 1

        # Verify legacy fallback when openlbm_integrate_spec_ex is unavailable
        legacy_calls: list[tuple[int, bool]] = []
        orig_legacy = model._lib.openlbm_integrate_spec
        orig_has_ex = model._core.has_integrate_spec_ex

        def spy_legacy(
            h: object,
            x0_p: object,
            f_p: object,
            dt_arg: float,
            n_arg: int,
            scheme_arg: int,
            x_out_p: object,
            info_p: object,
        ) -> int:
            legacy_calls.append((int(n_arg), info_p is None))
            return int(orig_legacy(h, x0_p, f_p, dt_arg, n_arg, scheme_arg, x_out_p, info_p))

        model._core.has_integrate_spec_ex = False
        model._lib.openlbm_integrate_spec = spy_legacy
        try:
            res_legacy = model.integrate(
                forcing_T=Q,
                dt=dt,
                nsteps=6,
                scheme=scheme,
                output_interval=2,
                include_initial=True,
            )
        finally:
            model._core.has_integrate_spec_ex = orig_has_ex
            model._lib.openlbm_integrate_spec = orig_legacy

        assert res_legacy["info"].matvecs == matvecs_per_step * 6 + 1
        assert legacy_calls == [(2, True), (2, True), (2, False)]


@pytest.mark.parametrize("scheme", [TimeScheme.SEMI_IMPLICIT, TimeScheme.RK4])
def test_integrate_trajectory_matches_single_chunk_outputs_and_info(scheme: TimeScheme) -> None:
    """Trajectory outputs and final SolveInfo match single-chunk integration for both schemes."""
    dt = 600.0
    nsteps = 10
    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        Q = _make_forcing(model)
        single = model.integrate(
            forcing_T=Q,
            dt=dt,
            nsteps=nsteps,
            scheme=scheme,
        )
        for interval in (1, 4):
            traj = model.integrate(
                forcing_T=Q,
                dt=dt,
                nsteps=nsteps,
                scheme=scheme,
                output_interval=interval,
                include_initial=True,
            )
            expected_steps = [*range(0, nsteps, interval), nsteps]
            np.testing.assert_allclose(
                traj["time"],
                np.array([s * dt for s in expected_steps], dtype=np.float64),
                rtol=0.0,
                atol=0.0,
            )
            for key in ("u", "v", "vor", "div", "T", "ps"):
                np.testing.assert_allclose(traj[key][-1], single[key], rtol=1e-12, atol=1e-13)

            info_t = traj["info"]
            info_s = single["info"]
            assert info_t.converged is True
            assert info_t.iterations == info_s.iterations == nsteps
            assert info_t.matvecs == info_s.matvecs
            np.testing.assert_allclose(
                info_t.abs_residual, info_s.abs_residual, rtol=1e-12, atol=1e-14
            )
            np.testing.assert_allclose(
                info_t.rel_residual, info_s.rel_residual, rtol=1e-12, atol=1e-14
            )
            np.testing.assert_allclose(
                info_t.pinned_abs_residual, info_s.pinned_abs_residual, rtol=1e-12, atol=1e-14
            )
            np.testing.assert_allclose(
                info_t.pinned_rel_residual, info_s.pinned_rel_residual, rtol=1e-12, atol=1e-14
            )


@pytest.mark.parametrize("scheme", [TimeScheme.SEMI_IMPLICIT, TimeScheme.RK4])
@pytest.mark.parametrize("mode", ["pre_pr210_with_ex", "v01_without_ex", "probe_returns_zero"])
def test_integrate_trajectory_previous_native_library_matvecs_truthful(
    monkeypatch: pytest.MonkeyPatch, scheme: TimeScheme, mode: str
) -> None:
    """Older native libraries retain the info-producing path so matvec counters stay truthful."""
    import ctypes

    import openlbm.core as core_mod
    import openlbm.model as model_mod

    real_core = core_mod.get_lib()
    assert real_core.has_integrate_skips_null_info is True
    assert real_core.integrate_skips_null_info() is True

    hidden: set[str] = set()
    if mode == "pre_pr210_with_ex":
        hidden.add("openlbm_integrate_skips_null_info")
    elif mode == "v01_without_ex":
        hidden.update(
            {
                "openlbm_integrate_skips_null_info",
                "openlbm_integrate_spec_ex",
                "openlbm_integrate_grid_ex",
            }
        )

    calls: list[tuple[str, int, bool]] = []
    actual_matvecs = 0

    class _PreviousNativeLibProxy:
        """Faithful proxy of pre-PR #210 native integrate_spec* that always runs trailing op.apply."""

        def __init__(self, wrapped: ctypes.CDLL) -> None:
            self._wrapped = wrapped
            if mode == "probe_returns_zero":
                self.openlbm_integrate_skips_null_info = lambda: 0

        def __getattr__(self, name: str) -> object:
            if name in hidden:
                raise AttributeError(f"function '{name}' not found")
            attr = getattr(self._wrapped, name)
            if name in ("openlbm_integrate_spec_ex", "openlbm_integrate_spec"):
                is_ex = name == "openlbm_integrate_spec_ex"

                def _legacy_integrate(
                    h: object,
                    x0_p: object,
                    f_p: object,
                    dt_arg: float,
                    n_arg: int,
                    scheme_arg: int,
                    x_out_p: object,
                    info_p: object,
                ) -> int:
                    nonlocal actual_matvecs
                    calls.append((name, int(n_arg), info_p is None))
                    if info_p is None:
                        # Previous native run_integrate_spec always passed &full_info to
                        # integrate_time_ex even when the caller passed NULL, executing
                        # the trailing residual matvec.
                        if is_ex:
                            local_info = core_mod.OpenLBMSolveInfoEx()
                            local_info.struct_size = ctypes.sizeof(core_mod.OpenLBMSolveInfoEx)
                        else:
                            local_info = core_mod.OpenLBMSolveInfo()
                        rc = int(
                            attr(
                                h,
                                x0_p,
                                f_p,
                                dt_arg,
                                n_arg,
                                scheme_arg,
                                x_out_p,
                                ctypes.byref(local_info),
                            )
                        )
                        actual_matvecs += int(local_info.matvecs)
                        return rc
                    rc = int(attr(h, x0_p, f_p, dt_arg, n_arg, scheme_arg, x_out_p, info_p))
                    struct_cls = core_mod.OpenLBMSolveInfoEx if is_ex else core_mod.OpenLBMSolveInfo
                    actual_matvecs += int(
                        ctypes.cast(info_p, ctypes.POINTER(struct_cls)).contents.matvecs
                    )
                    return rc

                return _legacy_integrate
            return attr

    prev_core = object.__new__(core_mod.OpenLBMLib)
    prev_core.path = real_core.path
    prev_core.lib = _PreviousNativeLibProxy(real_core.lib)
    prev_core._set_precond_max_bytes = None
    prev_core._get_precond_max_bytes = None
    prev_core._bind()

    assert prev_core.integrate_skips_null_info() is False
    if mode == "probe_returns_zero":
        assert prev_core.has_integrate_skips_null_info is True
    else:
        assert prev_core.has_integrate_skips_null_info is False
    if mode == "v01_without_ex":
        assert prev_core.has_integrate_spec_ex is False
    else:
        assert prev_core.has_integrate_spec_ex is True

    monkeypatch.setattr(model_mod, "get_lib", lambda _path=None: prev_core)

    matvecs_per_step = 4 if scheme == TimeScheme.RK4 else 2
    dt = 600.0
    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        Q = _make_forcing(model)

        # Reference single-chunk integration for numerical and diagnostic equivalence
        single = model.integrate(forcing_T=Q, dt=dt, nsteps=3, scheme=scheme)

        # 3 steps with sampling interval 1 -> 3 chunks of 1 step:
        # RK4: 3 * (4*1 + 1) = 15 performed; IMEX: 3 * (2*1 + 1) = 9 performed.
        calls.clear()
        actual_matvecs = 0
        traj = model.integrate(
            forcing_T=Q,
            dt=dt,
            nsteps=3,
            scheme=scheme,
            output_interval=1,
            include_initial=True,
        )
        expected_symbol = (
            "openlbm_integrate_spec" if mode == "v01_without_ex" else "openlbm_integrate_spec_ex"
        )
        expected_total_3 = 3 * (matvecs_per_step * 1 + 1)
        assert expected_total_3 == (15 if scheme == TimeScheme.RK4 else 9)
        assert actual_matvecs == expected_total_3
        assert traj["info"].matvecs == actual_matvecs == expected_total_3
        assert calls == [
            (expected_symbol, 1, False),
            (expected_symbol, 1, False),
            (expected_symbol, 1, False),
        ]
        for key in ("u", "v", "vor", "div", "T", "ps"):
            np.testing.assert_allclose(traj[key][-1], single[key], rtol=1e-12, atol=1e-13)
        assert traj["info"].converged is True
        assert traj["info"].iterations == 3
        np.testing.assert_allclose(
            traj["info"].abs_residual, single["info"].abs_residual, rtol=1e-12, atol=1e-14
        )
        np.testing.assert_allclose(
            traj["info"].rel_residual, single["info"].rel_residual, rtol=1e-12, atol=1e-14
        )
        if mode == "v01_without_ex":
            assert traj["info"].pinned_abs_residual is None
            assert traj["info"].pinned_rel_residual is None
        else:
            np.testing.assert_allclose(
                traj["info"].pinned_abs_residual,
                single["info"].pinned_abs_residual,
                rtol=1e-12,
                atol=1e-14,
            )
            np.testing.assert_allclose(
                traj["info"].pinned_rel_residual,
                single["info"].pinned_rel_residual,
                rtol=1e-12,
                atol=1e-14,
            )

        # Uneven chunks: 5 steps with sampling interval 2 -> chunks [2, 2, 1]
        calls.clear()
        actual_matvecs = 0
        traj_uneven = model.integrate(
            forcing_T=Q,
            dt=dt,
            nsteps=5,
            scheme=scheme,
            output_interval=2,
            include_initial=True,
        )
        expected_total_5 = (matvecs_per_step * 2 + 1) * 2 + (matvecs_per_step * 1 + 1)
        assert actual_matvecs == expected_total_5
        assert traj_uneven["info"].matvecs == actual_matvecs == expected_total_5
        assert calls == [
            (expected_symbol, 2, False),
            (expected_symbol, 2, False),
            (expected_symbol, 1, False),
        ]


# ---------------------------------------------------------------------------
# 2. Split two-stage restart equivalence (semi_implicit and rk4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", [TimeScheme.SEMI_IMPLICIT, TimeScheme.RK4])
def test_split_two_stage_restart_matches_continuous_run(scheme: TimeScheme) -> None:
    """N1 + restart(N2) matches continuous N1+N2 for grid dicts (vor/div and u/v) and x_spec."""
    n1, n2 = 6, 8
    dt = 600.0
    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        Q = _make_forcing(model)
        continuous = model.integrate(
            forcing_T=Q,
            dt=dt,
            nsteps=n1 + n2,
            scheme=scheme,
        )
        stage1 = model.integrate(
            forcing_T=Q,
            dt=dt,
            nsteps=n1,
            scheme=scheme,
        )

        # 1) Restart directly from stage1 result dict (contains vor, div, u, v, T, ps, info)
        stage2_full = model.integrate(
            forcing_T=Q,
            initial_state=stage1,
            dt=dt,
            nsteps=n2,
            scheme=scheme,
        )
        # 2) Restart from (vor, div, T, ps) grid dict
        stage2_vordiv = model.integrate(
            forcing_T=Q,
            initial_state={k: stage1[k] for k in ("vor", "div", "T", "ps")},
            dt=dt,
            nsteps=n2,
            scheme=scheme,
        )
        # 3) Restart from (u, v, T, ps) grid dict (uses uv_to_vordiv)
        stage2_uv = model.integrate(
            forcing_T=Q,
            initial_state={k: stage1[k] for k in ("u", "v", "T", "ps")},
            dt=dt,
            nsteps=n2,
            scheme=scheme,
        )
        # 4) Restart from 1D spectral vector
        x1_spec = model.state_grid_to_spec(
            vor=stage1["vor"],
            div=stage1["div"],
            T=stage1["T"],
            ps=stage1["ps"],
        )
        stage2_spec = model.integrate(
            forcing_T=Q,
            initial_state=x1_spec,
            dt=dt,
            nsteps=n2,
            scheme=scheme,
        )
        # 5) Restart with output_interval (trajectory mode)
        stage2_traj = model.integrate(
            forcing_T=Q,
            initial_state=stage1,
            dt=dt,
            nsteps=n2,
            scheme=scheme,
            output_interval=4,
            include_initial=True,
        )

        for variant in (stage2_full, stage2_vordiv, stage2_uv, stage2_spec):
            assert "time" not in variant
            for key in ("u", "v", "vor", "div", "T", "ps"):
                assert variant[key].shape == continuous[key].shape
                np.testing.assert_allclose(variant[key], continuous[key], rtol=1e-11, atol=1e-12)

        for key in ("u", "v", "vor", "div", "T", "ps"):
            np.testing.assert_allclose(stage2_traj[key][0], stage1[key], rtol=1e-12, atol=1e-13)
            np.testing.assert_allclose(
                stage2_traj[key][-1], continuous[key], rtol=1e-11, atol=1e-12
            )


def test_unforced_free_decay_from_initial_state() -> None:
    """Integration with initial_state and no forcing runs free decay cleanly."""
    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        Q = _make_forcing(model)
        seed = model.integrate(forcing_T=Q, dt=1800.0, nsteps=6, scheme=TimeScheme.SEMI_IMPLICIT)
        decay = model.integrate(
            initial_state=seed,
            dt=1800.0,
            nsteps=12,
            scheme=TimeScheme.SEMI_IMPLICIT,
            output_interval=4,
        )
        assert decay["T"].shape == (4, model.nlev, model.nlat, model.nlon)
        # Damping reduces perturbation norm over time
        norm_start = float(np.linalg.norm(decay["T"][0]))
        norm_end = float(np.linalg.norm(decay["T"][-1]))
        assert norm_start > 0.0
        assert norm_end < norm_start


def test_initial_state_validation_errors() -> None:
    """Invalid initial_state dicts (multi-time, bad keys, non-finite) raise ValueError."""
    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        with pytest.raises(ValueError, match="no recognized state fields"):
            model.integrate(initial_state={"foo": np.zeros((3, model.nlat, model.nlon))}, nsteps=1)

        with pytest.raises(ValueError, match="time axis"):
            model.integrate(
                initial_state={"T": np.zeros((2, model.nlev, model.nlat, model.nlon))},
                nsteps=1,
            )

        bad_T = np.zeros((model.nlev, model.nlat, model.nlon))
        bad_T[0, 0, 0] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            model.integrate(initial_state={"T": bad_T}, nsteps=1)


def test_initial_state_rejects_masked_arrays_before_native_calls() -> None:
    """Masked arrays (including fully masked storage=7.0 on zero-step) must be rejected."""
    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        shape3 = (model.nlev, model.nlat, model.nlon)
        shape2 = (model.nlat, model.nlon)

        # Exact regression: entirely masked array with arbitrary underlying storage 7.0
        # must NOT silently turn into a ~7 K perturbation on a zero-step round trip.
        fully_masked_T = np.ma.array(np.full(shape3, 7.0, dtype=np.float64), mask=True)
        with pytest.raises(ValueError, match=r"masked|non-finite"):
            model.integrate(initial_state={"T": fully_masked_T}, dt=1800.0, nsteps=0)

        # Partially masked grid fields across all accepted state keys
        partial_3d = np.ma.array(np.zeros(shape3, dtype=np.float64), mask=False)
        partial_3d.mask[0, 1, 2] = True
        for key in ("T", "vor", "div", "u", "v"):
            with pytest.raises(ValueError, match=r"masked|non-finite"):
                model.integrate(initial_state={key: partial_3d}, dt=1800.0, nsteps=0)

        partial_ps = np.ma.array(np.zeros(shape2, dtype=np.float64), mask=False)
        partial_ps.mask[0, 0] = True
        with pytest.raises(ValueError, match=r"masked|non-finite"):
            model.integrate(initial_state={"ps": partial_ps}, dt=1800.0, nsteps=0)

        # Masked 1D spectral vector
        masked_spec = np.ma.array(np.full(model.state_size, 7.0, dtype=np.float64), mask=True)
        with pytest.raises(ValueError, match="non-finite"):
            model.integrate(initial_state=masked_spec, dt=1800.0, nsteps=0)

        # Unmasked MaskedArray (all valid entries) still succeeds
        unmasked_T = np.ma.array(np.zeros(shape3, dtype=np.float64), mask=False)
        res = model.integrate(initial_state={"T": unmasked_T}, dt=1800.0, nsteps=0)
        np.testing.assert_allclose(res["T"], 0.0, atol=1e-14)


# ---------------------------------------------------------------------------
# 3. CF-1.8 NetCDF4 and xarray time coordinate & transient metadata
# ---------------------------------------------------------------------------


def test_transient_netcdf_and_xarray_cf_time_and_metadata(tmp_path: Path) -> None:
    """DryLBM.to_netcdf() and to_xarray() write CF-1.8 time and transient attrs without pinned_*."""
    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        Q = _make_forcing(model)
        res = model.integrate(
            forcing_T=Q,
            dt=1800.0,
            nsteps=8,
            scheme=TimeScheme.SEMI_IMPLICIT,
            output_interval=4,
        )
        nc_path = tmp_path / "traj.nc"
        model.to_netcdf(nc_path, res)

        with netCDF4.Dataset(str(nc_path), "r") as ds:
            assert ds.getncattr("Conventions") == "CF-1.8"
            assert ds.getncattr("mode") == "transient"
            assert float(ds.getncattr("dt")) == 1800.0
            assert int(ds.getncattr("nsteps")) == 8
            assert ds.getncattr("scheme") == "semi_implicit"
            assert float(ds.getncattr("total_time_sec")) == 8 * 1800.0
            assert int(ds.getncattr("output_interval")) == 4

            for forbidden in (
                "pinned_converged",
                "pinned_rel_residual",
                "pinned_abs_residual",
                "converged",
                "iterations",
            ):
                assert forbidden not in ds.ncattrs()

            assert "time" in ds.dimensions
            tvar = ds.variables["time"]
            assert tvar.dimensions == ("time",)
            assert tvar.getncattr("long_name") == "elapsed model time"
            assert tvar.getncattr("units") == "seconds"
            # Duration coordinate without a calendar epoch must not claim CF §4.4 absolute time
            assert "standard_name" not in tvar.ncattrs()
            assert "axis" not in tvar.ncattrs()
            np.testing.assert_allclose(tvar[:], [0.0, 7200.0, 14400.0])

            assert ds.variables["T"].dimensions == ("time", "sigma", "lat", "lon")
            assert ds.variables["ps"].dimensions == ("time", "lat", "lon")
            np.testing.assert_allclose(ds.variables["T"][:], res["T"])
            np.testing.assert_allclose(ds.variables["ps"][:], res["ps"])

        # xarray export matches
        ds_xr = model.to_xarray(res)
        assert ds_xr.attrs["Conventions"] == "CF-1.8"
        assert ds_xr.attrs["mode"] == "transient"
        assert ds_xr.attrs["dt"] == 1800.0
        assert ds_xr.attrs["nsteps"] == 8
        assert ds_xr.attrs["scheme"] == "semi_implicit"
        assert ds_xr.attrs["total_time_sec"] == 8 * 1800.0
        assert ds_xr.attrs["output_interval"] == 4
        assert "pinned_converged" not in ds_xr.attrs
        assert "time" in ds_xr.coords
        assert ds_xr.coords["time"].attrs["units"] == "seconds"
        assert "standard_name" not in ds_xr.coords["time"].attrs
        assert "axis" not in ds_xr.coords["time"].attrs
        assert ds_xr["T"].dims == ("time", "sigma", "lat", "lon")
        assert ds_xr["ps"].dims == ("time", "lat", "lon")
        np.testing.assert_allclose(ds_xr["time"].values, [0.0, 7200.0, 14400.0])


def test_cf18_time_independent_decoder_roundtrip(tmp_path: Path) -> None:
    """Verify CF-1.8 §4.4 compliance with independent netCDF4.num2date and xarray decoders."""
    nlev, nlat, nlon = 2, 4, 8
    sigma = np.array([0.8, 0.3])
    lat = np.linspace(60.0, -60.0, nlat)
    lon = np.linspace(0.0, 315.0, nlon)
    times = np.array([0.0, 10.0, 20.0], dtype=np.float64)
    fields = {"T": np.zeros((3, nlev, nlat, nlon)), "ps": np.zeros((3, nlat, nlon))}

    # 1) Default duration mode (no reference epoch): clean xarray decode_cf / decode_timedelta
    dur_nc = tmp_path / "duration.nc"
    write_netcdf(dur_nc, fields, sigma=sigma, lat=lat, lon=lon, time=times)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with xr.open_dataset(dur_nc, decode_cf=True, decode_timedelta=True) as ds_dur:
            secs = ds_dur["time"].values / np.timedelta64(1, "s")
            np.testing.assert_allclose(secs, times, rtol=0.0, atol=0.0)
        with xr.open_dataset(dur_nc, decode_cf=True, decode_timedelta=False) as ds_dur_num:
            np.testing.assert_allclose(ds_dur_num["time"].values, times, rtol=0.0, atol=0.0)
            assert ds_dur_num["time"].attrs["units"] == "seconds"
            assert "standard_name" not in ds_dur_num["time"].attrs
            assert "axis" not in ds_dur_num["time"].attrs
    assert not caught

    # 2) Explicit CF-1.8 reference time origin: netCDF4.num2date and xarray decode cleanly
    origin = "2000-01-01 00:00:00"
    ref_nc = tmp_path / "reftime.nc"
    write_netcdf(
        ref_nc,
        fields,
        sigma=sigma,
        lat=lat,
        lon=lon,
        time=times,
        time_origin=origin,
    )
    with netCDF4.Dataset(str(ref_nc), "r") as ds:
        assert ds.getncattr("Conventions") == "CF-1.8"
        tvar = ds.variables["time"]
        assert tvar.getncattr("standard_name") == "time"
        assert tvar.getncattr("axis") == "T"
        assert tvar.getncattr("units") == f"seconds since {origin}"
        assert tvar.getncattr("calendar") == "proleptic_gregorian"
        dates = netCDF4.num2date(tvar[:], tvar.units, calendar=tvar.calendar)
        roundtrip_sec = netCDF4.date2num(dates, tvar.units, calendar=tvar.calendar)
        np.testing.assert_allclose(roundtrip_sec, times, rtol=0.0, atol=0.0)

    with warnings.catch_warnings(record=True) as caught_ref:
        warnings.simplefilter("always")
        with xr.open_dataset(ref_nc, decode_cf=True) as ds_ref:
            elapsed = (
                ds_ref["time"].values - np.datetime64("2000-01-01T00:00:00")
            ) / np.timedelta64(1, "s")
            np.testing.assert_allclose(elapsed, times, rtol=0.0, atol=0.0)
    assert not caught_ref

    # 3) DryLBM.to_netcdf / to_xarray forward time_origin
    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        Q = _make_forcing(model)
        res = model.integrate(forcing_T=Q, dt=10.0, nsteps=2, output_interval=1)
        model_nc = tmp_path / "model_reftime.nc"
        model.to_netcdf(model_nc, res, time_origin=origin)
        with netCDF4.Dataset(str(model_nc), "r") as ds:
            tvar = ds.variables["time"]
            dates = netCDF4.num2date(tvar[:], tvar.units, calendar=tvar.calendar)
            np.testing.assert_allclose(
                netCDF4.date2num(dates, tvar.units, calendar=tvar.calendar),
                [0.0, 10.0, 20.0],
                rtol=0.0,
                atol=0.0,
            )
        ds_model_xr = model.to_xarray(res, time_origin=origin)
        assert ds_model_xr.coords["time"].attrs["standard_name"] == "time"
        assert ds_model_xr.coords["time"].attrs["axis"] == "T"
        assert ds_model_xr.coords["time"].attrs["units"] == f"seconds since {origin}"

    # 4) Invalid time_origin is rejected
    for bad_origin in ("", "   ", "not-a-valid-date"):
        with pytest.raises(ValueError, match="time_origin"):
            write_netcdf(
                tmp_path / "bad_origin.nc",
                fields,
                sigma=sigma,
                lat=lat,
                lon=lon,
                time=times,
                time_origin=bad_origin,
            )


def test_single_snapshot_transient_netcdf_metadata(tmp_path: Path) -> None:
    """Single-snapshot integrate() exports transient attrs without pinned_* or time dim."""
    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        Q = _make_forcing(model)
        res = model.integrate(forcing_T=Q, dt=900.0, nsteps=4, scheme=TimeScheme.RK4)
        nc_path = tmp_path / "snap.nc"
        model.to_netcdf(nc_path, res)
        with netCDF4.Dataset(str(nc_path), "r") as ds:
            assert "time" not in ds.dimensions
            assert ds.getncattr("mode") == "transient"
            assert float(ds.getncattr("dt")) == 900.0
            assert int(ds.getncattr("nsteps")) == 4
            assert ds.getncattr("scheme") == "rk4"
            assert float(ds.getncattr("total_time_sec")) == 3600.0
            assert "output_interval" not in ds.ncattrs()
            assert "pinned_converged" not in ds.ncattrs()


@pytest.mark.parametrize(
    "bad_time",
    [
        np.array([-1.0, 0.0]),
        np.array([0.0, np.nan]),
        np.array([0.0, np.inf]),
        np.array([]),
        np.zeros((2, 2)),
    ],
)
def test_write_netcdf_and_to_xarray_reject_invalid_time(
    tmp_path: Path, bad_time: np.ndarray
) -> None:
    """Negative, non-finite, empty, or non-1D time coordinates are rejected."""
    nlev, nlat, nlon = 2, 4, 8
    sigma = np.array([0.8, 0.3])
    lat = np.linspace(60.0, -60.0, nlat)
    lon = np.linspace(0.0, 315.0, nlon)
    fields = {"T": np.zeros((2, nlev, nlat, nlon)), "ps": np.zeros((2, nlat, nlon))}
    with pytest.raises(ValueError, match="time"):
        write_netcdf(tmp_path / "bad.nc", fields, sigma=sigma, lat=lat, lon=lon, time=bad_time)
    with pytest.raises(ValueError, match="time"):
        to_xarray(fields, sigma=sigma, lat=lat, lon=lon, time=bad_time)


# ---------------------------------------------------------------------------
# 4. DryLBM.read_state() and GRIB2 warnings
# ---------------------------------------------------------------------------


def test_read_state_netcdf_single_and_multistep_and_max_bytes(tmp_path: Path) -> None:
    """DryLBM.read_state() loads single and multi-step NetCDF restarts and enforces max_bytes."""
    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        Q = _make_forcing(model)
        traj = model.integrate(
            forcing_T=Q,
            dt=1800.0,
            nsteps=12,
            scheme=TimeScheme.SEMI_IMPLICIT,
            output_interval=4,
        )
        traj_nc = tmp_path / "traj.nc"
        model.to_netcdf(traj_nc, traj)

        # Default time_index=-1 loads final snapshot
        state_last = model.read_state(traj_nc)
        for key in ("u", "v", "vor", "div", "T", "ps"):
            np.testing.assert_allclose(state_last[key], traj[key][-1])

        # Explicit positive time_index=1 loads second snapshot
        state_idx1 = model.read_state(traj_nc, time_index=1)
        for key in ("u", "v", "vor", "div", "T", "ps"):
            np.testing.assert_allclose(state_idx1[key], traj[key][1])

        # Out-of-bounds time_index raises ValueError
        with pytest.raises(ValueError, match="out of bounds"):
            model.read_state(traj_nc, time_index=99)

        # Enforces max_bytes guard
        with pytest.raises(ValueError, match="max_bytes"):
            model.read_state(traj_nc, max_bytes=64)

        # Single-snapshot file rejects non-(0, -1) time_index
        snap = model.integrate(forcing_T=Q, dt=1800.0, nsteps=4)
        snap_nc = tmp_path / "snap.nc"
        model.to_netcdf(snap_nc, snap)
        state_snap = model.read_state(snap_nc)
        np.testing.assert_allclose(state_snap["T"], snap["T"])
        with pytest.raises(ValueError, match="without a time dimension"):
            model.read_state(snap_nc, time_index=1)

        # Restart from NetCDF matches in-memory restart
        cont_file = model.integrate(
            forcing_T=Q,
            initial_state=state_last,
            dt=1800.0,
            nsteps=4,
            scheme=TimeScheme.SEMI_IMPLICIT,
        )
        cont_mem = model.integrate(
            forcing_T=Q,
            initial_state={k: traj[k][-1] for k in ("vor", "div", "T", "ps")},
            dt=1800.0,
            nsteps=4,
            scheme=TimeScheme.SEMI_IMPLICIT,
        )
        for key in ("u", "v", "vor", "div", "T", "ps"):
            np.testing.assert_allclose(cont_file[key], cont_mem[key], rtol=1e-12, atol=1e-13)


@pytest.mark.grib
def test_grib2_transient_warnings_and_read_state(tmp_path: Path) -> None:
    """GRIB2 export warns when dropping transient/multi-step metadata, and read_state loads GRIB2."""
    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        Q = _make_forcing(model)
        snap = model.integrate(forcing_T=Q, dt=1800.0, nsteps=4)
        grib_snap = tmp_path / "snap.grib2"
        with pytest.warns(UserWarning, match="transient run metadata"):
            model.to_grib(grib_snap, snap)

        loaded = model.read_state(grib_snap)
        for key in ("u", "v", "vor", "div", "T", "ps"):
            assert loaded[key] is not None
            np.testing.assert_allclose(loaded[key], snap[key], rtol=1e-5, atol=1e-7)

        traj = model.integrate(forcing_T=Q, dt=1800.0, nsteps=8, output_interval=4)
        grib_traj = tmp_path / "traj.grib2"
        with pytest.warns(UserWarning, match="multi-step trajectories"):
            model.to_grib(grib_traj, traj)
        grib_data = read_grib(grib_traj)
        np.testing.assert_allclose(grib_data["fields"]["T"], traj["T"][-1], rtol=1e-5, atol=1e-7)


def test_read_state_grib2_time_index_rank_and_2d_ps_filtering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GRIB2 read_state validates time_index and field rank and strips 2D ps vertical_coord_types."""
    grib_path = tmp_path / "stub.grib2"
    grib_path.write_bytes(b"")

    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        t_field = np.ones((model.nlev, model.nlat, model.nlon), dtype=np.float64) * 1.5
        ps_field = np.ones((model.nlat, model.nlon), dtype=np.float64) * 2.5

        def _make_grib_payload(
            fields: dict[str, np.ndarray],
            var_vertical_coord_types: dict[str, str] | None = None,
        ) -> dict[str, object]:
            return {
                "fields": fields,
                "sigma": model.sigma.copy(),
                "lat": model.lat.copy(),
                "lon": model.lon.copy(),
                "attrs": {"vertical_coord_type": "sigma"},
                "var_attrs": {},
                "var_snapshots": {},
                "var_snapshot_conflicts": set(),
                "var_vertical_coord_types": var_vertical_coord_types
                if var_vertical_coord_types is not None
                else {"T": "sigma", "ps": "isobaric"},
                "vertical_coord_type_derived": False,
                "var_sigma": {},
            }

        # 1. Valid single-snapshot GRIB2 read accepts time_index in (0, -1),
        #    and strips 2D ps from var_vertical_coord_types so non-sigma ps does not fail.
        monkeypatch.setattr(
            "openlbm.model.read_grib",
            lambda _path, max_bytes=None: _make_grib_payload({"T": t_field, "ps": ps_field}),
        )
        for valid_idx in (0, -1):
            loaded = model.read_state(grib_path, time_index=valid_idx)
            assert loaded["T"] is not None
            assert loaded["ps"] is not None
            np.testing.assert_allclose(loaded["T"], t_field)
            np.testing.assert_allclose(loaded["ps"], ps_field)
            for absent in ("u", "v", "vor", "div"):
                assert loaded[absent] is None

        # 2. Non-(0, -1) time_index is rejected for single-snapshot GRIB2 fields.
        for bad_idx in (1, -2):
            with pytest.raises(
                ValueError,
                match=(
                    rf"time_index={bad_idx} cannot be applied to single-snapshot field "
                    r"'(T|ps)' without a time dimension"
                ),
            ):
                model.read_state(grib_path, time_index=bad_idx)

        # 3. allow_empty=True with zero matched fields still succeeds even with time_index=1.
        monkeypatch.setattr(
            "openlbm.model.read_grib",
            lambda _path, max_bytes=None: _make_grib_payload(
                {"unrelated": t_field},
                var_vertical_coord_types={},
            ),
        )
        empty = model.read_state(grib_path, time_index=1, allow_empty=True)
        assert all(v is None for v in empty.values())

        # 4. Confirm non-sigma 3D field is still rejected (so step 1 proves 2D ps filtering).
        monkeypatch.setattr(
            "openlbm.model.read_grib",
            lambda _path, max_bytes=None: _make_grib_payload(
                {"T": t_field},
                var_vertical_coord_types={"T": "isobaric"},
            ),
        )
        with pytest.raises(ValueError, match="isobaric"):
            model.read_state(grib_path)

        # 5. Rank validation rejects 2D or 4D arrays for 3D state fields (e.g. T).
        bad_t_2d = np.zeros((model.nlat, model.nlon), dtype=np.float64)
        monkeypatch.setattr(
            "openlbm.model.read_grib",
            lambda _path, max_bytes=None: _make_grib_payload(
                {"T": bad_t_2d},
                var_vertical_coord_types={"T": "sigma"},
            ),
        )
        with pytest.raises(
            ValueError,
            match=r"State field 'T' must be 3D after time selection, got shape",
        ):
            model.read_state(grib_path)

        bad_t_4d = np.zeros((2, model.nlev, model.nlat, model.nlon), dtype=np.float64)
        monkeypatch.setattr(
            "openlbm.model.read_grib",
            lambda _path, max_bytes=None: _make_grib_payload(
                {"T": bad_t_4d},
                var_vertical_coord_types={"T": "sigma"},
            ),
        )
        with pytest.raises(
            ValueError,
            match=r"State field 'T' must be 3D after time selection, got shape",
        ):
            model.read_state(grib_path)

        # 6. Rank validation rejects 3D arrays for 2D ps.
        bad_ps_3d = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        monkeypatch.setattr(
            "openlbm.model.read_grib",
            lambda _path, max_bytes=None: _make_grib_payload(
                {"ps": bad_ps_3d},
                var_vertical_coord_types={"ps": "sigma"},
            ),
        )
        with pytest.raises(
            ValueError,
            match=r"State field 'ps' must be 2D after time selection, got shape",
        ):
            model.read_state(grib_path)


# ---------------------------------------------------------------------------
# 5. CLI `openlbm integrate` with --initial-state, --time-index, --output-interval
# ---------------------------------------------------------------------------


def test_cli_integrate_restart_without_forcing_and_trajectory_output(tmp_path: Path) -> None:
    """`openlbm integrate --initial-state restart.nc --output-interval 4 --nsteps 16 --output traj.nc` succeeds."""
    cli = resolve_openlbm_cli()
    restart_nc = tmp_path / "restart.nc"
    traj_nc = tmp_path / "traj.nc"
    cont_nc = tmp_path / "cont.nc"

    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        Q = _make_forcing(model)
        seed = model.integrate(forcing_T=Q, dt=1800.0, nsteps=4, scheme=TimeScheme.SEMI_IMPLICIT)
        model.to_netcdf(restart_nc, seed)

    # Free-decay trajectory run without --forcing
    proc = subprocess.run(
        [
            *cli,
            "integrate",
            "-T",
            "5",
            "-L",
            "3",
            "--initial-state",
            str(restart_nc),
            "--output-interval",
            "4",
            "--nsteps",
            "16",
            "--dt",
            "1800",
            "--output",
            str(traj_nc),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"CLI integrate failed: {proc.stderr}\n{proc.stdout}"
    assert traj_nc.exists()

    data = read_netcdf(traj_nc)
    np.testing.assert_allclose(data["time"], np.arange(0, 17, 4, dtype=np.float64) * 1800.0)
    assert data["fields"]["T"].shape == (5, 3, 8, 16)
    assert data["fields"]["ps"].shape == (5, 8, 16)
    assert data["attrs"]["mode"] == "transient"
    assert int(data["attrs"]["nsteps"]) == 16
    assert int(data["attrs"]["output_interval"]) == 4
    assert "pinned_converged" not in data["attrs"]

    # Restart from an intermediate slice (--time-index 2) of the trajectory file
    proc2 = subprocess.run(
        [
            *cli,
            "integrate",
            "-T",
            "5",
            "-L",
            "3",
            "--initial-state",
            str(traj_nc),
            "--time-index",
            "2",
            "--nsteps",
            "4",
            "--dt",
            "1800",
            "--output",
            str(cont_nc),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc2.returncode == 0, (
        f"CLI integrate --time-index failed: {proc2.stderr}\n{proc2.stdout}"
    )
    cont_data = read_netcdf(cont_nc)
    # 4 steps from index 2 (step 8) should match index 3 (step 12) of traj_nc
    np.testing.assert_allclose(
        cont_data["fields"]["T"], data["fields"]["T"][3], rtol=1e-11, atol=1e-12
    )


def test_cli_integrate_requires_forcing_or_initial_state(tmp_path: Path) -> None:
    cli = resolve_openlbm_cli()
    proc = subprocess.run(
        [*cli, "integrate", "-T", "5", "-L", "3", "--output", str(tmp_path / "out.nc")],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "--forcing" in proc.stderr and "--initial-state" in proc.stderr


def test_transient_to_xarray_and_write_netcdf_preserve_var_attrs_and_default_coords(
    tmp_path: Path,
) -> None:
    pytest.importorskip("xarray")
    nc4 = pytest.importorskip("netCDF4")

    time_vals = np.array([0.0, 1800.0, 3600.0], dtype=np.float64)
    sigma = np.array([0.85, 0.5, 0.15], dtype=np.float64)
    fields = {
        "T": np.zeros((3, 3, 4, 8), dtype=np.float64),
        "ps": np.zeros((3, 4, 8), dtype=np.float64),
    }
    var_attrs = {
        "T": {"long_name": "custom temperature", "cell_methods": "time: point"},
        "ps": {"units": "hPa", "long_name": "non-SI surface pressure"},
    }

    # 4D fields require sigma in to_xarray just as in write_netcdf
    with pytest.raises(ValueError, match="sigma"):
        to_xarray(fields, time=time_vals)

    ds = to_xarray(
        fields,
        sigma=sigma,
        time=time_vals,
        time_origin="2000-01-01 00:00:00",
        var_attrs=var_attrs,
    )
    assert ds["T"].dims == ("time", "sigma", "lat", "lon")
    assert ds["ps"].dims == ("time", "lat", "lon")
    assert "lat" in ds.coords and "lon" in ds.coords
    assert ds["T"].attrs["long_name"] == "custom temperature"
    assert ds["T"].attrs["standard_name"] == "air_temperature"
    assert ds["T"].attrs["units"] == "K"
    assert ds["T"].attrs["cell_methods"] == "time: point"
    # Non-SI var_attrs strips default SI standard_name while preserving given attrs
    assert ds["ps"].attrs["units"] == "hPa"
    assert "standard_name" not in ds["ps"].attrs
    assert ds["time"].attrs["units"] == "seconds since 2000-01-01 00:00:00"
    assert ds["time"].attrs["standard_name"] == "time"
    assert ds["time"].attrs["axis"] == "T"

    nc_path = tmp_path / "traj_var_attrs.nc"
    write_netcdf(
        nc_path,
        fields,
        sigma=sigma,
        time=time_vals,
        time_origin="2000-01-01 00:00:00",
        var_attrs=var_attrs,
    )
    with nc4.Dataset(str(nc_path), "r") as ncds:
        assert ncds.variables["T"].dimensions == ("time", "sigma", "lat", "lon")
        assert ncds.variables["T"].getncattr("long_name") == "custom temperature"
        assert ncds.variables["T"].getncattr("standard_name") == "air_temperature"
        assert ncds.variables["T"].getncattr("cell_methods") == "time: point"
        assert ncds.variables["ps"].getncattr("units") == "hPa"
        assert "standard_name" not in ncds.variables["ps"].ncattrs()

    # DryLBM.to_xarray merges custom attrs with transient provenance and time_origin
    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        res = model.integrate(
            forcing_T=_make_forcing(model),
            dt=1800.0,
            nsteps=4,
            output_interval=2,
        )
        xr_ds = model.to_xarray(
            res,
            time_origin="2000-01-01 00:00:00",
            attrs={"experiment": "transient-merged"},
        )
        assert xr_ds.attrs["mode"] == "transient"
        assert xr_ds.attrs["experiment"] == "transient-merged"
        assert xr_ds["time"].attrs["units"] == "seconds since 2000-01-01 00:00:00"
        assert xr_ds["T"].dims == ("time", "sigma", "lat", "lon")


def test_read_state_handles_generalized_time_dim_and_rejects_multi_time_as_vertical(
    tmp_path: Path,
) -> None:
    nc4 = pytest.importorskip("netCDF4")

    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        pert = model.integrate(forcing_T=_make_forcing(model), dt=1800.0, nsteps=2)
        # 1. Generalized ERA5-style valid_time trajectory should slice cleanly
        valid_time_nc = tmp_path / "valid_time_traj.nc"
        with nc4.Dataset(str(valid_time_nc), "w", format="NETCDF4") as ds:
            ds.createDimension("valid_time", 2)
            ds.createDimension("sigma", model.nlev)
            ds.createDimension("lat", model.nlat)
            ds.createDimension("lon", model.nlon)
            vt = ds.createVariable("valid_time", "f8", ("valid_time",))
            vt.axis = "T"
            vt.standard_name = "time"
            vt[:] = [0.0, 1800.0]
            sv = ds.createVariable("sigma", "f8", ("sigma",))
            sv[:] = model.sigma
            latv = ds.createVariable("lat", "f8", ("lat",))
            latv[:] = model.lat
            lonv = ds.createVariable("lon", "f8", ("lon",))
            lonv[:] = model.lon
            tv = ds.createVariable("T", "f8", ("valid_time", "sigma", "lat", "lon"))
            tv[0] = pert["T"]
            tv[1] = 2.0 * pert["T"]
            psv = ds.createVariable("ps", "f8", ("valid_time", "lat", "lon"))
            psv[0] = pert["ps"]
            psv[1] = 2.0 * pert["ps"]

        loaded = model.read_state(valid_time_nc, time_index=1)
        np.testing.assert_allclose(loaded["T"], 2.0 * pert["T"])
        np.testing.assert_allclose(loaded["ps"], 2.0 * pert["ps"])

        # 2. Multi-timestep rank-3 (time, lat, lon) must NOT masquerade as 3D (sigma, lat, lon)
        bad_nc = tmp_path / "multi_time_as_vertical.nc"
        with nc4.Dataset(str(bad_nc), "w", format="NETCDF4") as ds:
            ds.createDimension("valid_time", model.nlev)
            ds.createDimension("lat", model.nlat)
            ds.createDimension("lon", model.nlon)
            vt = ds.createVariable("valid_time", "f8", ("valid_time",))
            vt.axis = "T"
            vt[:] = np.arange(model.nlev, dtype=np.float64) * 3600.0
            latv = ds.createVariable("lat", "f8", ("lat",))
            latv[:] = model.lat
            lonv = ds.createVariable("lon", "f8", ("lon",))
            lonv[:] = model.lon
            tv = ds.createVariable("T", "f8", ("valid_time", "lat", "lon"))
            tv[:] = pert["T"]

        with pytest.raises(ValueError, match="multi-timestep leading time dimension"):
            model.read_state(bad_nc)


def test_read_state_equivalent_separate_lev_alt_multi_time_and_singleton(
    tmp_path: Path,
) -> None:
    """Equivalent separate lev_alt coordinate works for both singleton and multi-time 4D fields."""
    nc4 = pytest.importorskip("netCDF4")

    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        pert = model.integrate(forcing_T=_make_forcing(model), dt=1800.0, nsteps=2)

        def _write_lev_alt_file(
            path: Path,
            ntime: int,
            lev_alt_vals: np.ndarray,
            lev_alt_units: str = "1",
        ) -> None:
            with nc4.Dataset(str(path), "w", format="NETCDF4") as ds:
                ds.createDimension("time", ntime)
                ds.createDimension("sigma", model.nlev)
                ds.createDimension("lev_alt", model.nlev)
                ds.createDimension("lat", model.nlat)
                ds.createDimension("lon", model.nlon)
                tv_coord = ds.createVariable("time", "f8", ("time",))
                tv_coord.units = "seconds since 2000-01-01 00:00:00"
                tv_coord.calendar = "proleptic_gregorian"
                tv_coord[:] = np.arange(ntime, dtype=np.float64) * 1800.0
                sv = ds.createVariable("sigma", "f8", ("sigma",))
                sv.units = "1"
                sv[:] = model.sigma
                lav = ds.createVariable("lev_alt", "f8", ("lev_alt",))
                lav.units = lev_alt_units
                lav[:] = lev_alt_vals
                latv = ds.createVariable("lat", "f8", ("lat",))
                latv[:] = model.lat
                lonv = ds.createVariable("lon", "f8", ("lon",))
                lonv[:] = model.lon
                tvar = ds.createVariable("T", "f8", ("time", "lev_alt", "lat", "lon"))
                psvar = ds.createVariable("ps", "f8", ("time", "lat", "lon"))
                for t in range(ntime):
                    tvar[t] = (t + 1) * pert["T"]
                    psvar[t] = (t + 1) * pert["ps"]

        # 1. Singleton time with equivalent lev_alt
        singleton_nc = tmp_path / "singleton_lev_alt.nc"
        _write_lev_alt_file(singleton_nc, ntime=1, lev_alt_vals=model.sigma)
        loaded_single = model.read_state(singleton_nc, time_index=-1)
        np.testing.assert_allclose(loaded_single["T"], pert["T"])
        np.testing.assert_allclose(loaded_single["ps"], pert["ps"])

        # 2. Multi-time trajectory with equivalent lev_alt must also be accepted
        multi_nc = tmp_path / "multi_lev_alt.nc"
        _write_lev_alt_file(multi_nc, ntime=2, lev_alt_vals=model.sigma)
        loaded_multi = model.read_state(multi_nc, time_index=-1)
        np.testing.assert_allclose(loaded_multi["T"], 2.0 * pert["T"])
        np.testing.assert_allclose(loaded_multi["ps"], 2.0 * pert["ps"])

        # 3. Multi-time trajectory with non-equivalent numeric levels must be rejected
        diff_levels_nc = tmp_path / "multi_lev_alt_diff_vals.nc"
        _write_lev_alt_file(
            diff_levels_nc,
            ntime=2,
            lev_alt_vals=model.sigma * 0.5,
        )
        with pytest.raises(ValueError, match="lev_alt"):
            model.read_state(diff_levels_nc, time_index=-1)

        # 4. Multi-time trajectory with non-sigma units on lev_alt must be rejected
        diff_units_nc = tmp_path / "multi_lev_alt_pressure_units.nc"
        _write_lev_alt_file(
            diff_units_nc,
            ntime=2,
            lev_alt_vals=model.sigma,
            lev_alt_units="hPa",
        )
        with pytest.raises(ValueError, match=r"isobaric|sigma"):
            model.read_state(diff_units_nc, time_index=-1)


def test_read_state_and_loaders_require_coherent_time_axes(tmp_path: Path) -> None:
    """Mixed time axes must have provably equivalent coordinates before selecting or discarding."""
    nc4 = pytest.importorskip("netCDF4")
    xr = pytest.importorskip("xarray")

    with DryLBM(truncation=5, nlev=3, num_threads=1) as model:
        pert = model.integrate(forcing_T=_make_forcing(model), dt=1800.0, nsteps=2)

        def _write_mixed_time_nc(
            path: Path,
            t1_vals: np.ndarray | None,
            t2_vals: np.ndarray | None,
            *,
            t1_len: int | None = None,
            t2_len: int | None = None,
            t1_attrs: dict[str, str] | None = None,
            t2_attrs: dict[str, str] | None = None,
            t2_name: str = "valid_time",
            include_unrelated_aux: bool = False,
        ) -> None:
            n1 = len(t1_vals) if t1_vals is not None else int(t1_len or 2)
            n2 = len(t2_vals) if t2_vals is not None else int(t2_len or 2)
            with nc4.Dataset(str(path), "w", format="NETCDF4") as ds:
                ds.createDimension("time", n1)
                ds.createDimension(t2_name, n2)
                ds.createDimension("sigma", model.nlev)
                ds.createDimension("lat", model.nlat)
                ds.createDimension("lon", model.nlon)
                if t1_vals is not None:
                    v1 = ds.createVariable("time", "f8", ("time",))
                    for k, v in (t1_attrs or {}).items():
                        setattr(v1, k, v)
                    v1[:] = t1_vals
                if t2_vals is not None:
                    v2 = ds.createVariable(t2_name, "f8", (t2_name,))
                    for k, v in (t2_attrs or {}).items():
                        setattr(v2, k, v)
                    v2[:] = t2_vals
                ds.createVariable("sigma", "f8", ("sigma",))[:] = model.sigma
                ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
                ds.createVariable("lon", "f8", ("lon",))[:] = model.lon
                tvar = ds.createVariable("T", "f8", ("time", "sigma", "lat", "lon"))
                for t in range(n1):
                    tvar[t] = (t + 1) * pert["T"]
                ps_tdim = "time" if include_unrelated_aux else t2_name
                ps_n = n1 if include_unrelated_aux else n2
                psvar = ds.createVariable("ps", "f8", (ps_tdim, "lat", "lon"))
                for t in range(ps_n):
                    psvar[t] = (t + 1) * pert["ps"]
                if include_unrelated_aux:
                    aux = ds.createVariable("unrelated_diag", "f8", (t2_name, "lat", "lon"))
                    for t in range(n2):
                        aux[t] = pert["ps"]

        cf_ref = {
            "units": "seconds since 2000-01-01 00:00:00",
            "calendar": "proleptic_gregorian",
            "standard_name": "time",
            "axis": "T",
        }

        # 1. Exact review case: T on time [0, 1800] vs ps on valid_time [86400, 88200]
        days_apart_nc = tmp_path / "days_apart.nc"
        _write_mixed_time_nc(
            days_apart_nc,
            np.array([0.0, 1800.0]),
            np.array([86400.0, 88200.0]),
            t1_attrs=cf_ref,
            t2_attrs=cf_ref,
        )
        with pytest.raises(ValueError, match=r"time dimensions.*incompatible or unproven"):
            model.read_state(days_apart_nc, time_index=-1)

        # 2. Singleton mixed time axes (days apart) must be rejected before discarding time axes
        singleton_apart_nc = tmp_path / "singleton_days_apart.nc"
        _write_mixed_time_nc(
            singleton_apart_nc,
            np.array([0.0]),
            np.array([86400.0]),
            t1_attrs=cf_ref,
            t2_attrs=cf_ref,
        )
        with pytest.raises(ValueError, match=r"time dimensions.*incompatible or unproven"):
            model.read_state(singleton_apart_nc, time_index=-1)
        with pytest.raises(ValueError, match=r"time dimensions.*incompatible or unproven"):
            DryLBM.from_netcdf(singleton_apart_nc, truncation=5)
        with xr.open_dataset(singleton_apart_nc, decode_cf=True) as xr_decoded:
            with pytest.raises(ValueError, match=r"time dimensions.*incompatible or unproven"):
                DryLBM.from_xarray(xr_decoded, truncation=5)
        with xr.open_dataset(singleton_apart_nc, decode_cf=False) as xr_raw:
            with pytest.raises(ValueError, match=r"time dimensions.*incompatible or unproven"):
                DryLBM.from_xarray(xr_raw, truncation=5)

        # 3. Unproven equivalence: missing units on both time coordinates
        unitless_nc = tmp_path / "unitless_mixed_time.nc"
        _write_mixed_time_nc(
            unitless_nc,
            np.array([0.0, 1800.0]),
            np.array([0.0, 1800.0]),
            t1_attrs={"axis": "T"},
            t2_attrs={"axis": "T"},
        )
        with pytest.raises(ValueError, match=r"time dimensions.*incompatible or unproven"):
            model.read_state(unitless_nc, time_index=-1)

        # 4. Unproven equivalence: missing coordinate variables on both time dimensions
        no_coords_nc = tmp_path / "no_coords_mixed_time.nc"
        _write_mixed_time_nc(no_coords_nc, None, None, t1_len=2, t2_len=2)
        with pytest.raises(ValueError, match=r"time dimensions.*incompatible or unproven"):
            model.read_state(no_coords_nc, time_index=-1)

        # 5. Incompatible calendars on distinct time dimensions
        bad_cal_nc = tmp_path / "bad_cal_mixed_time.nc"
        _write_mixed_time_nc(
            bad_cal_nc,
            np.array([0.0, 1800.0]),
            np.array([0.0, 1800.0]),
            t1_attrs={**cf_ref, "calendar": "360_day"},
            t2_attrs={**cf_ref, "calendar": "proleptic_gregorian"},
        )
        with pytest.raises(ValueError, match=r"time dimensions.*incompatible or unproven"):
            model.read_state(bad_cal_nc, time_index=-1)

        # 6. Different time lengths (multi-time T vs singleton valid_time ps)
        diff_len_nc = tmp_path / "diff_len_mixed_time.nc"
        _write_mixed_time_nc(
            diff_len_nc,
            np.array([0.0, 1800.0]),
            np.array([1800.0]),
            t1_attrs=cf_ref,
            t2_attrs=cf_ref,
        )
        with pytest.raises(ValueError, match="incoherent time dimensions"):
            model.read_state(diff_len_nc, time_index=-1)

        # 7. Provably equivalent CF time coordinates (seconds since vs hours since) are accepted
        equiv_nc = tmp_path / "equiv_mixed_time.nc"
        _write_mixed_time_nc(
            equiv_nc,
            np.array([0.0, 1800.0]),
            np.array([0.0, 0.5]),
            t1_attrs=cf_ref,
            t2_attrs={**cf_ref, "units": "hours since 2000-01-01 00:00:00"},
        )
        loaded_equiv = model.read_state(equiv_nc, time_index=-1)
        np.testing.assert_allclose(loaded_equiv["T"], 2.0 * pert["T"])
        np.testing.assert_allclose(loaded_equiv["ps"], 2.0 * pert["ps"])

        # 8. Unselected auxiliary variable on another time axis must not block valid selected fields
        aux_nc = tmp_path / "unrelated_aux_time.nc"
        _write_mixed_time_nc(
            aux_nc,
            np.array([0.0, 1800.0]),
            np.array([86400.0, 88200.0]),
            t1_attrs=cf_ref,
            t2_attrs=cf_ref,
            include_unrelated_aux=True,
        )
        with pytest.warns(UserWarning, match="Ignoring unrecognized state variable"):
            loaded_aux = model.read_state(aux_nc, time_index=-1)
        np.testing.assert_allclose(loaded_aux["T"], 2.0 * pert["T"])
        np.testing.assert_allclose(loaded_aux["ps"], 2.0 * pert["ps"])


@pytest.mark.parametrize("ntime", [2, 3, 4])
def test_exact_byte_budget_when_ntime_equals_nlev(tmp_path: Path, ntime: int) -> None:
    """3D surface histories with leading time must not be double-counted when ntime == nlev."""
    nc4 = pytest.importorskip("netCDF4")
    xr = pytest.importorskip("xarray")

    from openlbm.io import from_xarray, read_netcdf, write_netcdf

    with DryLBM(truncation=4, nlev=3) as model:
        assert (model.nlev, model.nlat, model.nlon) == (3, 8, 16)
        times = np.arange(ntime, dtype=np.float64) * 1800.0
        T_hist = np.zeros((ntime, model.nlev, model.nlat, model.nlon), dtype=np.float64)
        ps_hist = np.zeros((ntime, model.nlat, model.nlon), dtype=np.float64)
        for idx in range(ntime):
            T_hist[idx] = 0.1 * (idx + 1)
            ps_hist[idx] = 5.0 * (idx + 1)

        path = tmp_path / f"t4l3_nt{ntime}.nc"
        write_netcdf(
            path,
            {"T": T_hist, "ps": ps_hist},
            sigma=model.sigma,
            lat=model.lat,
            lon=model.lon,
            time=times,
            time_origin="2000-01-01 00:00:00",
        )

        # Exact float64 byte budget: sigma + lat + lon + time + T + ps
        exact_nc_bytes = (
            model.nlev + model.nlat + model.nlon + ntime + T_hist.size + ps_hist.size
        ) * 8
        if ntime == 3:
            assert exact_nc_bytes == 12_528

        data = read_netcdf(path, max_bytes=exact_nc_bytes)
        assert data["equivalent_sigma_fields"] == set()
        np.testing.assert_allclose(data["time"], times)
        np.testing.assert_allclose(data["fields"]["T"], T_hist)
        np.testing.assert_allclose(data["fields"]["ps"], ps_hist)

        with pytest.raises(ValueError, match="exceeds max_bytes"):
            read_netcdf(path, max_bytes=exact_nc_bytes - 1)

        # read_state pushes single-timestep slicing into _read_netcdf_dataset, so its
        # exact float64 byte budget charges only one snapshot of T and ps.
        exact_state_bytes = (
            model.nlev + model.nlat + model.nlon + ntime + T_hist[0].size + ps_hist[0].size
        ) * 8
        state = model.read_state(path, time_index=-1, max_bytes=exact_state_bytes)
        np.testing.assert_allclose(state["T"], T_hist[-1])
        np.testing.assert_allclose(state["ps"], ps_hist[-1])

        with pytest.raises(ValueError, match="exceeds max_bytes"):
            model.read_state(path, time_index=-1, max_bytes=exact_state_bytes - 1)

        # from_xarray() budgets and returns 1D numeric `time` just like read_netcdf()
        with xr.open_dataset(path, decode_cf=False) as ds_xr:
            xr_data = from_xarray(ds_xr, max_bytes=exact_nc_bytes)
            assert xr_data["equivalent_sigma_fields"] == set()
            np.testing.assert_allclose(xr_data["time"], times)
            np.testing.assert_allclose(xr_data["fields"]["T"], T_hist)
            np.testing.assert_allclose(xr_data["fields"]["ps"], ps_hist)
            with pytest.raises(ValueError, match="exceeds max_bytes"):
                from_xarray(ds_xr, max_bytes=exact_nc_bytes - 1)

            xr_state = model.read_state_xarray(ds_xr, time_index=-1, max_bytes=exact_state_bytes)
            np.testing.assert_allclose(xr_state["T"], T_hist[-1])
            np.testing.assert_allclose(xr_state["ps"], ps_hist[-1])
            with pytest.raises(ValueError, match="exceeds max_bytes"):
                model.read_state_xarray(ds_xr, time_index=-1, max_bytes=exact_state_bytes - 1)

        # Non-"time" CF time dimension (valid_time) with ntime == nlev must also not be
        # treated as a candidate vertical coordinate.
        if ntime == model.nlev:
            vt_path = tmp_path / "t4l3_valid_time_nt3.nc"
            with nc4.Dataset(str(vt_path), "w", format="NETCDF4") as ds:
                ds.createDimension("valid_time", ntime)
                ds.createDimension("sigma", model.nlev)
                ds.createDimension("lat", model.nlat)
                ds.createDimension("lon", model.nlon)
                vt = ds.createVariable("valid_time", "f8", ("valid_time",))
                vt.units = "seconds since 2000-01-01 00:00:00"
                vt.calendar = "proleptic_gregorian"
                vt.standard_name = "time"
                vt.axis = "T"
                vt[:] = times
                ds.createVariable("sigma", "f8", ("sigma",))[:] = model.sigma
                ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
                ds.createVariable("lon", "f8", ("lon",))[:] = model.lon
                ds.createVariable("T", "f8", ("valid_time", "sigma", "lat", "lon"))[:] = T_hist
                ds.createVariable("ps", "f8", ("valid_time", "lat", "lon"))[:] = ps_hist

            # valid_time is skipped from fields and not loaded for a single time axis;
            # read_state budgets only a single sliced snapshot.
            exact_vt_bytes = exact_state_bytes - ntime * 8
            vt_state = model.read_state(vt_path, time_index=-1, max_bytes=exact_vt_bytes)
            np.testing.assert_allclose(vt_state["T"], T_hist[-1])
            np.testing.assert_allclose(vt_state["ps"], ps_hist[-1])
            with pytest.raises(ValueError, match="exceeds max_bytes"):
                model.read_state(vt_path, time_index=-1, max_bytes=exact_vt_bytes - 1)


def test_same_dimension_per_variable_aux_cf_time_refs_netcdf_and_xarray(tmp_path: Path) -> None:
    """Same-dimension per-variable auxiliary CF time refs must be coherent in NetCDF and xarray."""
    nc4 = pytest.importorskip("netCDF4")
    xr = pytest.importorskip("xarray")

    with DryLBM(truncation=4, nlev=3) as model:
        nlev, nlat, nlon = model.nlev, model.nlat, model.nlon
        u_base = np.full((nlev, nlat, nlon), 5.0, dtype=np.float64)
        v_base = np.zeros((nlev, nlat, nlon), dtype=np.float64)
        T_base = np.full((nlev, nlat, nlon), 270.0, dtype=np.float64)
        ps_base = np.full((nlat, nlon), 1.0e5, dtype=np.float64)

        def _write_aux_nc(
            path: Path,
            *,
            ntime: int,
            t_a_vals: list[float],
            t_a_units: str,
            t_b_vals: list[float],
            t_b_units: str,
            T_coord_ref: str | None = "t_a",
            ps_coord_ref: str | None = "t_b",
            include_dim_time: bool = False,
            scalar_aux: bool = False,
        ) -> None:
            with nc4.Dataset(path, "w") as ds:
                if not scalar_aux:
                    ds.createDimension("time", ntime)
                ds.createDimension("sigma", nlev)
                ds.createDimension("lat", nlat)
                ds.createDimension("lon", nlon)
                if include_dim_time and not scalar_aux:
                    tv = ds.createVariable("time", "f8", ("time",))
                    tv.units = t_a_units
                    tv.calendar = "standard"
                    tv[:] = t_a_vals
                aux_dims = () if scalar_aux else ("time",)
                referenced = {r for r in (T_coord_ref, ps_coord_ref) if r is not None}
                if "t_a" in referenced:
                    ta = ds.createVariable("t_a", "f8", aux_dims)
                    ta.units = t_a_units
                    ta.calendar = "standard"
                    ta[...] = t_a_vals[0] if scalar_aux else t_a_vals
                if "t_b" in referenced:
                    tb = ds.createVariable("t_b", "f8", aux_dims)
                    tb.units = t_b_units
                    tb.calendar = "standard"
                    tb[...] = t_b_vals[0] if scalar_aux else t_b_vals

                ds.createVariable("sigma", "f8", ("sigma",))[:] = model.sigma
                ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
                ds.createVariable("lon", "f8", ("lon",))[:] = model.lon

                if scalar_aux:
                    t_var = ds.createVariable("T", "f8", ("sigma", "lat", "lon"))
                    t_var[:] = T_base
                    u_var = ds.createVariable("u", "f8", ("sigma", "lat", "lon"))
                    u_var[:] = u_base
                    v_var = ds.createVariable("v", "f8", ("sigma", "lat", "lon"))
                    v_var[:] = v_base
                    ps_var = ds.createVariable("ps", "f8", ("lat", "lon"))
                    ps_var[:] = ps_base
                    ft_var = ds.createVariable("forcing_T", "f8", ("sigma", "lat", "lon"))
                    ft_var[:] = 1.0e-5
                    fps_var = ds.createVariable("forcing_ps", "f8", ("lat", "lon"))
                    fps_var[:] = 1.0e-2
                else:
                    t_var = ds.createVariable("T", "f8", ("time", "sigma", "lat", "lon"))
                    t_var[:] = np.broadcast_to(T_base, (ntime, nlev, nlat, nlon))
                    u_var = ds.createVariable("u", "f8", ("time", "sigma", "lat", "lon"))
                    u_var[:] = np.broadcast_to(u_base, (ntime, nlev, nlat, nlon))
                    v_var = ds.createVariable("v", "f8", ("time", "sigma", "lat", "lon"))
                    v_var[:] = np.broadcast_to(v_base, (ntime, nlev, nlat, nlon))
                    ps_var = ds.createVariable("ps", "f8", ("time", "lat", "lon"))
                    ps_var[:] = np.broadcast_to(ps_base, (ntime, nlat, nlon))
                    ft_var = ds.createVariable("forcing_T", "f8", ("time", "sigma", "lat", "lon"))
                    ft_var[:] = 1.0e-5
                    fps_var = ds.createVariable("forcing_ps", "f8", ("time", "lat", "lon"))
                    fps_var[:] = 1.0e-2
                if T_coord_ref is not None:
                    t_var.coordinates = T_coord_ref
                    u_var.coordinates = T_coord_ref
                    v_var.coordinates = T_coord_ref
                    ft_var.coordinates = T_coord_ref
                if ps_coord_ref is not None:
                    ps_var.coordinates = ps_coord_ref
                    fps_var.coordinates = ps_coord_ref

        # 1. Multi-time (ntime=2) same dimension, auxiliary CF time refs one day apart -> REJECT
        nc_multi_bad = tmp_path / "aux_multi_bad.nc"
        _write_aux_nc(
            nc_multi_bad,
            ntime=2,
            t_a_vals=[0.0, 1800.0],
            t_a_units="seconds since 2000-01-01 00:00:00",
            t_b_vals=[86400.0, 88200.0],
            t_b_units="seconds since 2000-01-01 00:00:00",
        )
        with pytest.raises(ValueError, match="different time coordinates"):
            model.read_state(nc_multi_bad, time_index=-1)

        # 2. Singleton (ntime=1) same dimension, auxiliary CF time refs one day apart -> REJECT
        #    in NetCDF, raw xarray (decode_cf=False), and decoded xarray (decode_cf=True)
        nc_single_bad = tmp_path / "aux_single_bad.nc"
        _write_aux_nc(
            nc_single_bad,
            ntime=1,
            t_a_vals=[0.0],
            t_a_units="seconds since 2000-01-01 00:00:00",
            t_b_vals=[86400.0],
            t_b_units="seconds since 2000-01-01 00:00:00",
        )
        with pytest.raises(ValueError, match="different time coordinates"):
            model.read_state(nc_single_bad)
        with pytest.raises(ValueError, match="different time coordinates"):
            DryLBM.from_netcdf(nc_single_bad, truncation=4)
        with pytest.raises(ValueError, match="different time coordinates"):
            model.read_forcing(nc_single_bad)
        for decode_cf in (False, True):
            with xr.open_dataset(nc_single_bad, decode_cf=decode_cf) as xds:
                with pytest.raises(ValueError, match="different time coordinates"):
                    DryLBM.from_xarray(xds, truncation=4)
                with pytest.raises(ValueError, match="different time coordinates"):
                    model.read_forcing_xarray(xds)

        # 3. Same dimension where T uses dim coord `time` and ps uses aux `t_b` one day apart -> REJECT
        nc_dim_vs_aux = tmp_path / "aux_dim_vs_aux.nc"
        _write_aux_nc(
            nc_dim_vs_aux,
            ntime=1,
            t_a_vals=[0.0],
            t_a_units="seconds since 2000-01-01 00:00:00",
            t_b_vals=[86400.0],
            t_b_units="seconds since 2000-01-01 00:00:00",
            T_coord_ref=None,
            ps_coord_ref="t_b",
            include_dim_time=True,
        )
        with pytest.raises(ValueError, match="different time coordinates"):
            DryLBM.from_netcdf(nc_dim_vs_aux, truncation=4)
        for decode_cf in (False, True):
            with xr.open_dataset(nc_dim_vs_aux, decode_cf=decode_cf) as xds:
                with pytest.raises(ValueError, match="different time coordinates"):
                    DryLBM.from_xarray(xds, truncation=4)

        # 4. 0D scalar auxiliary CF time coordinates one day apart -> REJECT
        nc_scalar_bad = tmp_path / "aux_scalar_bad.nc"
        _write_aux_nc(
            nc_scalar_bad,
            ntime=1,
            t_a_vals=[0.0],
            t_a_units="seconds since 2000-01-01 00:00:00",
            t_b_vals=[86400.0],
            t_b_units="seconds since 2000-01-01 00:00:00",
            scalar_aux=True,
        )
        with pytest.raises(ValueError, match="incompatible or unproven"):
            DryLBM.from_netcdf(nc_scalar_bad, truncation=4)
        for decode_cf in (False, True):
            with xr.open_dataset(nc_scalar_bad, decode_cf=decode_cf) as xds:
                with pytest.raises(ValueError, match="incompatible or unproven"):
                    DryLBM.from_xarray(xds, truncation=4)

        # 5. Same dimension with provably equivalent auxiliary CF time refs -> ACCEPT
        nc_equiv = tmp_path / "aux_equiv.nc"
        _write_aux_nc(
            nc_equiv,
            ntime=1,
            t_a_vals=[1800.0],
            t_a_units="seconds since 2000-01-01 00:00:00",
            t_b_vals=[0.5],
            t_b_units="hours since 2000-01-01 00:00:00",
        )
        with DryLBM.from_netcdf(nc_equiv, truncation=4) as m_nc:
            assert m_nc.nlev == nlev
        for decode_cf in (False, True):
            with xr.open_dataset(nc_equiv, decode_cf=decode_cf) as xds:
                with DryLBM.from_xarray(xds, truncation=4) as m_xr:
                    assert m_xr.nlev == nlev

        # 6. Same dimension with identical auxiliary CF time ref on all vars -> ACCEPT
        nc_same = tmp_path / "aux_same.nc"
        _write_aux_nc(
            nc_same,
            ntime=1,
            t_a_vals=[1800.0],
            t_a_units="seconds since 2000-01-01 00:00:00",
            t_b_vals=[86400.0],
            t_b_units="seconds since 2000-01-01 00:00:00",
            T_coord_ref="t_a",
            ps_coord_ref="t_a",
        )
        with DryLBM.from_netcdf(nc_same, truncation=4) as m_nc:
            assert m_nc.nlev == nlev
        for decode_cf in (False, True):
            with xr.open_dataset(nc_same, decode_cf=decode_cf) as xds:
                with DryLBM.from_xarray(xds, truncation=4) as m_xr:
                    assert m_xr.nlev == nlev


def test_distinct_time_axes_reject_malformed_and_non_time_units(tmp_path: Path) -> None:
    """Distinct time axes with equal malformed or non-time units must be rejected."""
    nc4 = pytest.importorskip("netCDF4")
    xr = pytest.importorskip("xarray")

    with DryLBM(truncation=4, nlev=3) as model:
        nlev, nlat, nlon = model.nlev, model.nlat, model.nlon
        u_base = np.full((nlev, nlat, nlon), 5.0, dtype=np.float64)
        v_base = np.zeros((nlev, nlat, nlon), dtype=np.float64)
        T_base = np.full((nlev, nlat, nlon), 270.0, dtype=np.float64)
        ps_base = np.full((nlat, nlon), 1.0e5, dtype=np.float64)

        def _write_distinct_axes_nc(path: Path, *, ntime: int, units: str) -> None:
            vals = [float(i * 1800) for i in range(ntime)]
            with nc4.Dataset(path, "w") as ds:
                ds.createDimension("time", ntime)
                ds.createDimension("valid_time", ntime)
                ds.createDimension("sigma", nlev)
                ds.createDimension("lat", nlat)
                ds.createDimension("lon", nlon)

                t1 = ds.createVariable("time", "f8", ("time",))
                t1.units = units
                t1.standard_name = "time"
                t1.axis = "T"
                t1[:] = vals

                t2 = ds.createVariable("valid_time", "f8", ("valid_time",))
                t2.units = units
                t2.standard_name = "time"
                t2.axis = "T"
                t2[:] = vals

                ds.createVariable("sigma", "f8", ("sigma",))[:] = model.sigma
                ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
                ds.createVariable("lon", "f8", ("lon",))[:] = model.lon
                ds.createVariable("u", "f8", ("time", "sigma", "lat", "lon"))[:] = np.broadcast_to(
                    u_base, (ntime, nlev, nlat, nlon)
                )
                ds.createVariable("v", "f8", ("time", "sigma", "lat", "lon"))[:] = np.broadcast_to(
                    v_base, (ntime, nlev, nlat, nlon)
                )
                ds.createVariable("T", "f8", ("time", "sigma", "lat", "lon"))[:] = np.broadcast_to(
                    T_base, (ntime, nlev, nlat, nlon)
                )
                ds.createVariable("ps", "f8", ("valid_time", "lat", "lon"))[:] = np.broadcast_to(
                    ps_base, (ntime, nlat, nlon)
                )

        for label, bad_units in (
            ("malformed_ref", "kilograms since bad origin"),
            ("bad_origin", "seconds since bad origin"),
            ("non_time_duration", "kilograms"),
        ):
            # Multi-time (ntime=2)
            p_multi = tmp_path / f"distinct_multi_{label}.nc"
            _write_distinct_axes_nc(p_multi, ntime=2, units=bad_units)
            with pytest.raises(ValueError, match="different time dimensions"):
                model.read_state(p_multi, time_index=-1)

            # Singleton (ntime=1): NetCDF and raw xarray
            p_single = tmp_path / f"distinct_single_{label}.nc"
            _write_distinct_axes_nc(p_single, ntime=1, units=bad_units)
            with pytest.raises(ValueError, match="different time dimensions"):
                DryLBM.from_netcdf(p_single, truncation=4)
            with pytest.raises(ValueError, match="different time dimensions"):
                model.read_state(p_single)
            with xr.open_dataset(p_single, decode_cf=False) as xds:
                with pytest.raises(ValueError, match="different time dimensions"):
                    DryLBM.from_xarray(xds, truncation=4)

        # Control: equal valid CF reference units on distinct axes remain accepted
        p_good = tmp_path / "distinct_single_valid.nc"
        _write_distinct_axes_nc(p_good, ntime=1, units="seconds since 2000-01-01 00:00:00")
        with DryLBM.from_netcdf(p_good, truncation=4) as m_nc:
            assert m_nc.nlev == nlev
        for decode_cf in (False, True):
            with xr.open_dataset(p_good, decode_cf=decode_cf) as xds:
                with DryLBM.from_xarray(xds, truncation=4) as m_xr:
                    assert m_xr.nlev == nlev


def test_multidimensional_and_unsupported_cf_time_coords_rejected(tmp_path: Path) -> None:
    """Explicitly referenced multidimensional or off-axis CF time coords must be rejected."""
    nc4 = pytest.importorskip("netCDF4")
    xr = pytest.importorskip("xarray")

    with DryLBM(truncation=4, nlev=3) as model:
        nlev, nlat, nlon = model.nlev, model.nlat, model.nlon
        u_base = np.full((nlev, nlat, nlon), 5.0, dtype=np.float64)
        v_base = np.zeros((nlev, nlat, nlon), dtype=np.float64)
        T_base = np.full((nlev, nlat, nlon), 270.0, dtype=np.float64)
        ps_base = np.full((nlat, nlon), 1.0e5, dtype=np.float64)

        def _write_2d_time_nc(
            path: Path,
            *,
            ntime: int,
            attach_to_T: bool = True,
            attach_to_unselected: bool = False,
            forcing_only: bool = False,
            off_axis_1d: bool = False,
        ) -> None:
            with nc4.Dataset(path, "w") as ds:
                ds.createDimension("time", ntime)
                ds.createDimension("sigma", nlev)
                ds.createDimension("lat", nlat)
                ds.createDimension("lon", nlon)

                t_var = ds.createVariable("time", "f8", ("time",))
                t_var.standard_name = "time"
                t_var.axis = "T"
                t_var.units = "seconds since 2000-01-01 00:00:00"
                t_var[:] = [float(i * 1800) for i in range(ntime)]

                if off_axis_1d:
                    ds.createDimension("other_time", ntime)
                    tvt = ds.createVariable("temp_valid_time", "f8", ("other_time",))
                    tvt.standard_name = "time"
                    tvt.units = "seconds since 2000-01-01 00:00:00"
                    tvt[:] = [86400.0 + float(i * 1800) for i in range(ntime)]
                else:
                    tvt = ds.createVariable("temp_valid_time", "f8", ("time", "sigma"))
                    tvt.standard_name = "time"
                    tvt.units = "seconds since 2000-01-01 00:00:00"
                    # One day later than `time`
                    tvt[:] = np.broadcast_to(
                        np.asarray([86400.0 + float(i * 1800) for i in range(ntime)])[:, None],
                        (ntime, nlev),
                    )

                ds.createVariable("sigma", "f8", ("sigma",))[:] = model.sigma
                ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
                ds.createVariable("lon", "f8", ("lon",))[:] = model.lon

                var_name = "forcing_T" if forcing_only else "T"
                v_T = ds.createVariable(var_name, "f8", ("time", "sigma", "lat", "lon"))
                if attach_to_T:
                    v_T.coordinates = "temp_valid_time"
                v_T[:] = np.broadcast_to(
                    np.full((nlev, nlat, nlon), 1e-5) if forcing_only else T_base,
                    (ntime, nlev, nlat, nlon),
                )

                if not forcing_only:
                    ds.createVariable("u", "f8", ("time", "sigma", "lat", "lon"))[:] = (
                        np.broadcast_to(u_base, (ntime, nlev, nlat, nlon))
                    )
                    ds.createVariable("v", "f8", ("time", "sigma", "lat", "lon"))[:] = (
                        np.broadcast_to(v_base, (ntime, nlev, nlat, nlon))
                    )
                    ds.createVariable("ps", "f8", ("time", "lat", "lon"))[:] = np.broadcast_to(
                        ps_base, (ntime, nlat, nlon)
                    )

                if attach_to_unselected:
                    aux = ds.createVariable("aux_field", "f8", ("time", "sigma", "lat", "lon"))
                    aux.coordinates = "temp_valid_time"
                    aux[:] = 0.0

        # 1. Multi-time (ntime=2) T(time,sigma,lat,lon) referencing 2D temp_valid_time(time,sigma)
        nc_multi = tmp_path / "multidim_time_multi.nc"
        _write_2d_time_nc(nc_multi, ntime=2)
        with pytest.raises(ValueError, match="unsupported CF time coordinate"):
            model.read_state(nc_multi, time_index=-1)

        # 2. Singleton (ntime=1) in NetCDF and both raw/decoded xarray
        nc_single = tmp_path / "multidim_time_single.nc"
        _write_2d_time_nc(nc_single, ntime=1)
        with pytest.raises(ValueError, match="unsupported CF time coordinate"):
            DryLBM.from_netcdf(nc_single, truncation=4)
        with pytest.raises(ValueError, match="unsupported CF time coordinate"):
            model.read_state(nc_single)
        for decode_cf in (False, True):
            with xr.open_dataset(nc_single, decode_cf=decode_cf) as xds:
                with pytest.raises(ValueError, match="unsupported CF time coordinate"):
                    DryLBM.from_xarray(xds, truncation=4)

        # 3. Single selected forcing field referencing 2D temp_valid_time(time,sigma) -> REJECT
        nc_forcing = tmp_path / "multidim_time_forcing.nc"
        _write_2d_time_nc(nc_forcing, ntime=1, forcing_only=True)
        with pytest.raises(ValueError, match="unsupported CF time coordinate"):
            model.read_forcing(nc_forcing)
        for decode_cf in (False, True):
            with xr.open_dataset(nc_forcing, decode_cf=decode_cf) as xds:
                with pytest.raises(ValueError, match="unsupported CF time coordinate"):
                    model.read_forcing_xarray(xds)

        # 4. 1D off-axis CF time coord temp_valid_time(other_time) referenced by T -> REJECT
        nc_off_axis = tmp_path / "off_axis_1d_time.nc"
        _write_2d_time_nc(nc_off_axis, ntime=1, off_axis_1d=True)
        with pytest.raises(ValueError, match="unsupported CF time coordinate"):
            DryLBM.from_netcdf(nc_off_axis, truncation=4)
        for decode_cf in (False, True):
            with xr.open_dataset(nc_off_axis, decode_cf=decode_cf) as xds:
                with pytest.raises(ValueError, match="unsupported CF time coordinate"):
                    DryLBM.from_xarray(xds, truncation=4)

        # 5. In-memory xarray Dataset with 2D temp_valid_time(time,sigma) in coords -> REJECT
        ds_mem = xr.Dataset(
            data_vars={
                "u": (
                    ("time", "sigma", "lat", "lon"),
                    np.broadcast_to(u_base, (1, nlev, nlat, nlon)),
                ),
                "v": (
                    ("time", "sigma", "lat", "lon"),
                    np.broadcast_to(v_base, (1, nlev, nlat, nlon)),
                ),
                "T": (
                    ("time", "sigma", "lat", "lon"),
                    np.broadcast_to(T_base, (1, nlev, nlat, nlon)),
                ),
                "ps": (("time", "lat", "lon"), np.broadcast_to(ps_base, (1, nlat, nlon))),
            },
            coords={
                "time": (
                    "time",
                    [0.0],
                    {
                        "standard_name": "time",
                        "axis": "T",
                        "units": "seconds since 2000-01-01 00:00:00",
                    },
                ),
                "temp_valid_time": (
                    ("time", "sigma"),
                    np.full((1, nlev), 86400.0),
                    {"standard_name": "time", "units": "seconds since 2000-01-01 00:00:00"},
                ),
                "sigma": ("sigma", model.sigma),
                "lat": ("lat", model.lat),
                "lon": ("lon", model.lon),
            },
        )
        with pytest.raises(ValueError, match="unsupported CF time coordinate"):
            DryLBM.from_xarray(ds_mem, truncation=4)

        # 6. Unselected variable referencing 2D temp_valid_time does NOT cause false rejection
        nc_unselected = tmp_path / "multidim_time_unselected.nc"
        _write_2d_time_nc(nc_unselected, ntime=1, attach_to_T=False, attach_to_unselected=True)
        with DryLBM.from_netcdf(nc_unselected, truncation=4) as m_nc:
            assert m_nc.nlev == nlev
        for decode_cf in (False, True):
            with xr.open_dataset(nc_unselected, decode_cf=decode_cf) as xds:
                with DryLBM.from_xarray(xds, truncation=4) as m_xr:
                    assert m_xr.nlev == nlev


def test_transient_export_preserves_damping_hdiff_cf_time_and_exact_budget(
    tmp_path: Path,
) -> None:
    """Transient NetCDF/xarray exports preserve #130 damping/hdiff settings, CF time, and exact budgets."""
    from openlbm.io import from_xarray

    nlev = 3
    custom_vor = np.array([1.0 / (2.0 * 86400.0), 1.0 / (8.0 * 86400.0), 1.0 / (15.0 * 86400.0)])
    custom_T = np.array([1.0 / (3.0 * 86400.0), 1.0 / (10.0 * 86400.0), 1.0 / (20.0 * 86400.0)])
    with DryLBM(
        truncation=4,
        nlev=nlev,
        damping_preset="experimental_weak_ft",
        hdiff_order=6,
        hdiff_efold_sec=12.0 * 3600.0,
        pi_damping=1.0 / (14.0 * 86400.0),
        rayleigh_vor=custom_vor,
        newtonian_T=custom_T,
    ) as model:
        Q = _make_forcing(model)
        traj = model.integrate(forcing_T=Q, dt=1800.0, nsteps=4, output_interval=2)
        origin = "2000-01-01 00:00:00"

        nc_path = tmp_path / "transient_damping_hdiff.nc"
        model.to_netcdf(nc_path, traj, time_origin=origin)
        ds_xr = model.to_xarray(traj, time_origin=origin)

        # Verify persisted damping/hyper-diffusion attrs & profiles alongside CF-1.8 time
        for ds_attrs in (ds_xr.attrs, read_netcdf(nc_path)["attrs"]):
            assert ds_attrs["mode"] == "transient"
            assert ds_attrs["damping_preset"] == "experimental_weak_ft"
            assert int(ds_attrs["hdiff_order"]) == 6
            assert np.isclose(float(ds_attrs["hdiff_efold_sec"]), 12.0 * 3600.0)
            assert np.isclose(float(ds_attrs["pi_damping"]), 1.0 / (14.0 * 86400.0))
            assert "pinned_converged" not in ds_attrs

        assert ds_xr["time"].attrs["units"] == f"seconds since {origin}"
        assert ds_xr["time"].attrs["standard_name"] == "time"
        assert ds_xr["time"].attrs["axis"] == "T"
        np.testing.assert_allclose(ds_xr["rayleigh_vor"].values, custom_vor)
        np.testing.assert_allclose(ds_xr["newtonian_T"].values, custom_T)
        assert "rayleigh_div" in ds_xr.data_vars

        # Verify exact float64 byte budget accounting with persisted damping_profiles & ntime==nlev==3
        ntime = len(traj["time"])
        assert ntime == nlev == 3
        nlat, nlon = model.nlat, model.nlon
        exact_nc_bytes = (
            nlev  # sigma
            + (nlev + 1)  # sigma_half
            + nlat  # lat
            + nlon  # lon
            + ntime  # time
            + 3 * nlev  # rayleigh_vor, rayleigh_div, newtonian_T
            + 5 * ntime * nlev * nlat * nlon  # u, v, vor, div, T
            + ntime * nlat * nlon  # ps
        ) * 8
        data = read_netcdf(nc_path, max_bytes=exact_nc_bytes)
        np.testing.assert_allclose(data["damping_profiles"]["rayleigh_vor"], custom_vor)
        np.testing.assert_allclose(data["damping_profiles"]["newtonian_T"], custom_T)
        with pytest.raises(ValueError, match="exceeds max_bytes"):
            read_netcdf(nc_path, max_bytes=exact_nc_bytes - 1)

        # Restart via DryLBM.read_state() budgets only a single sliced timestep
        exact_state_bytes = (
            nlev  # sigma
            + (nlev + 1)  # sigma_half
            + nlat  # lat
            + nlon  # lon
            + ntime  # time
            + 3 * nlev  # rayleigh_vor, rayleigh_div, newtonian_T
            + 5 * nlev * nlat * nlon  # single-timestep u, v, vor, div, T
            + nlat * nlon  # single-timestep ps
        ) * 8
        restarted = model.read_state(nc_path, time_index=1, max_bytes=exact_state_bytes)
        np.testing.assert_allclose(restarted["T"], traj["T"][1])
        np.testing.assert_allclose(restarted["ps"], traj["ps"][1])
        with pytest.raises(ValueError, match="exceeds max_bytes"):
            model.read_state(nc_path, time_index=1, max_bytes=exact_state_bytes - 1)

        # xarray exact byte budget matches NetCDF (includes 1D numeric time coord)
        xr_data = from_xarray(ds_xr, max_bytes=exact_nc_bytes)
        np.testing.assert_allclose(xr_data["time"], traj["time"])
        np.testing.assert_allclose(xr_data["damping_profiles"]["rayleigh_vor"], custom_vor)
        with pytest.raises(ValueError, match="exceeds max_bytes"):
            from_xarray(ds_xr, max_bytes=exact_nc_bytes - 1)

        restarted_xr = model.read_state_xarray(ds_xr, time_index=1, max_bytes=exact_state_bytes)
        np.testing.assert_allclose(restarted_xr["T"], traj["T"][1])
        np.testing.assert_allclose(restarted_xr["ps"], traj["ps"][1])
        with pytest.raises(ValueError, match="exceeds max_bytes"):
            model.read_state_xarray(ds_xr, time_index=1, max_bytes=exact_state_bytes - 1)


def test_read_state_pushes_time_slicing_and_skips_unselected_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """read_state opens NetCDF once, slices only the target timestep, and skips unselected vars."""
    from contextlib import contextmanager

    nc4 = pytest.importorskip("netCDF4")
    import openlbm.model as model_mod
    from openlbm.io import _read_netcdf_dataset

    with DryLBM(truncation=4, nlev=3, num_threads=1) as model:
        ntime = 5
        traj_nc = tmp_path / "traj_with_extra.nc"
        expected_T = np.zeros((ntime, model.nlev, model.nlat, model.nlon), dtype=np.float64)
        expected_ps = np.zeros((ntime, model.nlat, model.nlon), dtype=np.float64)
        for t in range(ntime):
            expected_T[t] = (t + 1) * 0.25
            expected_ps[t] = (t + 1) * 10.0

        with nc4.Dataset(str(traj_nc), "w", format="NETCDF4") as ds:
            ds.createDimension("time", ntime)
            ds.createDimension("sigma", model.nlev)
            ds.createDimension("lat", model.nlat)
            ds.createDimension("lon", model.nlon)
            tv = ds.createVariable("time", "f8", ("time",))
            tv.units = "seconds since 2000-01-01 00:00:00"
            tv.calendar = "proleptic_gregorian"
            tv.standard_name = "time"
            tv.axis = "T"
            tv[:] = np.arange(ntime, dtype=np.float64) * 1800.0
            ds.createVariable("sigma", "f8", ("sigma",))[:] = model.sigma
            ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
            ds.createVariable("lon", "f8", ("lon",))[:] = model.lon
            ds.createVariable("T", "f8", ("time", "sigma", "lat", "lon"))[:] = expected_T
            ds.createVariable("ps", "f8", ("time", "lat", "lon"))[:] = expected_ps
            # Large unselected diagnostic variable that must never be budgeted or read
            diag = ds.createVariable("unselected_diag", "f8", ("time", "sigma", "lat", "lon"))
            diag[:] = 999.0

        open_count = 0
        reads: list[tuple[str, object]] = []

        class _SpyVar:
            def __init__(self, name: str, raw: object) -> None:
                self._name = name
                self._raw = raw
                self.shape = raw.shape
                self.dimensions = raw.dimensions
                self.dtype = raw.dtype

            def ncattrs(self):
                return self._raw.ncattrs()

            def getncattr(self, attr: str):
                return self._raw.getncattr(attr)

            def __getitem__(self, key):
                reads.append((self._name, key))
                return self._raw[key]

        class _SpyDataset:
            def __init__(self, raw) -> None:
                self._raw = raw
                self.variables = {k: _SpyVar(k, v) for k, v in raw.variables.items()}

            def ncattrs(self):
                return self._raw.ncattrs()

            def getncattr(self, attr: str):
                return self._raw.getncattr(attr)

        @contextmanager
        def _spy_open(path):
            nonlocal open_count
            open_count += 1
            with nc4.Dataset(str(Path(path)), "r") as raw_ds:
                yield _SpyDataset(raw_ds)

        monkeypatch.setattr(model_mod, "_open_netcdf_dataset", _spy_open)

        with pytest.warns(UserWarning, match="Ignoring unrecognized state variable"):
            state = model.read_state(traj_nc, time_index=-1)

        assert open_count == 1
        np.testing.assert_allclose(state["T"], expected_T[-1])
        np.testing.assert_allclose(state["ps"], expected_ps[-1])
        assert state["T"].flags["C_CONTIGUOUS"]
        assert state["T"].dtype == np.float64
        assert state["ps"].flags["C_CONTIGUOUS"]
        assert state["ps"].dtype == np.float64

        # Unselected diagnostic variable must never be indexed
        read_names = [name for name, _ in reads]
        assert "unselected_diag" not in read_names
        # Selected multi-step variables must only be indexed with the single integer timestep
        assert ("T", ntime - 1) in reads
        assert ("ps", ntime - 1) in reads
        assert ("T", slice(None)) not in reads
        assert ("ps", slice(None)) not in reads

        # Out-of-bounds time_index must fail from metadata BEFORE reading any array data
        reads.clear()
        with pytest.raises(ValueError, match="out of bounds"):
            model.read_state(traj_nc, time_index=ntime)
        assert reads == []

        # Direct _read_netcdf_dataset validation of malformed time_slices
        with nc4.Dataset(str(traj_nc), "r") as raw_ds:
            with pytest.raises(TypeError, match="time_slices"):
                _read_netcdf_dataset(raw_ds, variables=("T",), time_slices={"T": True})  # type: ignore[dict-item]
            with pytest.raises(ValueError, match="not selected"):
                _read_netcdf_dataset(raw_ds, variables=("T",), time_slices={"ps": 0})
            with pytest.raises(ValueError, match="out of bounds"):
                _read_netcdf_dataset(raw_ds, variables=("T",), time_slices={"T": 99})


@pytest.mark.parametrize("ntime", [50, 120])
def test_read_state_t63l20_multistep_under_default_512mib_cap(tmp_path: Path, ntime: int) -> None:
    """DryLBM.read_state(time_index=-1) succeeds on 50/120-step T63L20 trajectories at default max_bytes."""
    nc4 = pytest.importorskip("netCDF4")

    with DryLBM(truncation=63, nlev=20, num_threads=1) as model:
        traj_nc = tmp_path / f"t63l20_nt{ntime}.nc"
        expected_vals = {"u": 1.0e-3, "v": -2.0e-3, "vor": 3.0e-6, "div": -4.0e-6, "T": 0.5}
        expected_ps = 25.0

        with nc4.Dataset(str(traj_nc), "w", format="NETCDF4") as ds:
            ds.createDimension("time", ntime)
            ds.createDimension("sigma", model.nlev)
            ds.createDimension("lat", model.nlat)
            ds.createDimension("lon", model.nlon)
            ds.truncation = 63
            ds.nlev = 20
            ds.vertical_scheme = "simmons_burridge"
            ds.hdiff_momentum_mode = "shifted"
            tv = ds.createVariable("time", "f8", ("time",))
            tv.units = "seconds since 2000-01-01 00:00:00"
            tv.calendar = "proleptic_gregorian"
            tv.standard_name = "time"
            tv.axis = "T"
            tv[:] = np.arange(ntime, dtype=np.float64) * 1800.0
            ds.createVariable("sigma", "f8", ("sigma",))[:] = model.sigma
            ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
            ds.createVariable("lon", "f8", ("lon",))[:] = model.lon
            for name, val in expected_vals.items():
                v = ds.createVariable(
                    name,
                    "f8",
                    ("time", "sigma", "lat", "lon"),
                    chunksizes=(1, model.nlev, model.nlat, model.nlon),
                    fill_value=False,
                )
                v[-1] = np.full((model.nlev, model.nlat, model.nlon), val, dtype=np.float64)
            vps = ds.createVariable(
                "ps",
                "f8",
                ("time", "lat", "lon"),
                chunksizes=(1, model.nlat, model.nlon),
                fill_value=False,
            )
            vps[-1] = np.full((model.nlat, model.nlon), expected_ps, dtype=np.float64)

        # Must succeed under default 512 MiB cap even though full trajectory is 750-1800+ MiB
        state = model.read_state(traj_nc, time_index=-1)
        for name, val in expected_vals.items():
            assert state[name] is not None
            assert state[name].shape == (model.nlev, model.nlat, model.nlon)
            assert state[name].dtype == np.float64
            assert state[name].flags["C_CONTIGUOUS"]
            np.testing.assert_allclose(state[name], val)
        assert state["ps"] is not None
        assert state["ps"].shape == (model.nlat, model.nlon)
        assert state["ps"].dtype == np.float64
        assert state["ps"].flags["C_CONTIGUOUS"]
        np.testing.assert_allclose(state["ps"], expected_ps)


def test_cli_integrate_restart_t63l20_multistep_default_flags(tmp_path: Path) -> None:
    """openlbm integrate --initial-state restarts cleanly from a 50-step T63L20 trajectory."""
    nc4 = pytest.importorskip("netCDF4")
    from openlbm.cli import main as cli_main

    ntime = 50
    basic_nc = tmp_path / "t63l20_basic.nc"
    traj_nc = tmp_path / "t63l20_traj50.nc"
    out_nc = tmp_path / "t63l20_restart_out.nc"

    with DryLBM(truncation=63, nlev=20, num_threads=1) as model:
        model.to_netcdf(basic_nc)
        with nc4.Dataset(str(traj_nc), "w", format="NETCDF4") as ds:
            ds.createDimension("time", ntime)
            ds.createDimension("sigma", model.nlev)
            ds.createDimension("lat", model.nlat)
            ds.createDimension("lon", model.nlon)
            ds.truncation = 63
            ds.nlev = 20
            ds.vertical_scheme = "simmons_burridge"
            ds.hdiff_momentum_mode = "shifted"
            tv = ds.createVariable("time", "f8", ("time",))
            tv.units = "seconds since 2000-01-01 00:00:00"
            tv.calendar = "proleptic_gregorian"
            tv.standard_name = "time"
            tv.axis = "T"
            tv[:] = np.arange(ntime, dtype=np.float64) * 1800.0
            ds.createVariable("sigma", "f8", ("sigma",))[:] = model.sigma
            ds.createVariable("lat", "f8", ("lat",))[:] = model.lat
            ds.createVariable("lon", "f8", ("lon",))[:] = model.lon
            for name in ("u", "v", "vor", "div", "T"):
                v = ds.createVariable(
                    name,
                    "f8",
                    ("time", "sigma", "lat", "lon"),
                    chunksizes=(1, model.nlev, model.nlat, model.nlon),
                    fill_value=False,
                )
                v[-1] = np.full(
                    (model.nlev, model.nlat, model.nlon),
                    1.0e-5 if name == "T" else 0.0,
                    dtype=np.float64,
                )
            vps = ds.createVariable(
                "ps",
                "f8",
                ("time", "lat", "lon"),
                chunksizes=(1, model.nlat, model.nlon),
                fill_value=False,
            )
            vps[-1] = np.zeros((model.nlat, model.nlon), dtype=np.float64)

    rc = cli_main(
        [
            "integrate",
            "--basic-state",
            str(basic_nc),
            "--initial-state",
            str(traj_nc),
            "--nsteps",
            "1",
            "--dt",
            "1800",
            "--threads",
            "1",
            "--output",
            str(out_nc),
        ]
    )
    assert rc == 0
    assert out_nc.exists()
    out_data = read_netcdf(out_nc)
    assert np.isfinite(out_data["fields"]["T"]).all()
    assert np.isfinite(out_data["fields"]["ps"]).all()


def test_from_xarray_multistep_trajectory_time_and_4d_vertical_checks(tmp_path: Path) -> None:
    """from_xarray preserves time and validates 4D non-sigma vertical coordinates like read_netcdf."""
    from openlbm.io import from_xarray

    with DryLBM(truncation=5, nlev=4, num_threads=1) as model:
        fT = _make_forcing(model)
        traj = model.integrate(
            forcing_T=fT,
            dt=1800.0,
            nsteps=4,
            output_interval=2,
            include_initial=True,
        )
        ds = model.to_xarray(traj, time_origin="2000-01-01 00:00:00")
        nc_path = tmp_path / "traj.nc"
        model.to_netcdf(nc_path, traj, time_origin="2000-01-01 00:00:00")

        xr_data = from_xarray(ds)
        nc_data = read_netcdf(nc_path)
        assert xr_data["time"] is not None
        np.testing.assert_allclose(xr_data["time"], traj["time"])
        np.testing.assert_allclose(xr_data["time"], nc_data["time"])
        for key in ("u", "v", "vor", "div", "T", "ps"):
            np.testing.assert_allclose(xr_data["fields"][key], traj[key])

        # time_slices slices lazily to 3D/2D matching read_netcdf
        sliced = from_xarray(ds, variables=("T", "ps"), time_slices={"T": 1, "ps": 1})
        np.testing.assert_allclose(sliced["fields"]["T"], traj["T"][1])
        np.testing.assert_allclose(sliced["fields"]["ps"], traj["ps"][1])

        # 4D field on non-sigma pressure vertical coordinate must be detected and rejected
        ntime = len(traj["time"])
        plev = np.array([1000.0, 700.0, 500.0, 200.0], dtype=np.float64)
        ds_plev = xr.Dataset(
            data_vars={
                "T": (
                    ("time", "plev", "lat", "lon"),
                    np.zeros((ntime, model.nlev, model.nlat, model.nlon), dtype=np.float64),
                    {"units": "K"},
                ),
            },
            coords={
                "time": (("time",), traj["time"], {"units": "seconds"}),
                "plev": (("plev",), plev, {"units": "hPa", "standard_name": "air_pressure"}),
                "lat": (("lat",), model.lat, {"units": "degrees_north"}),
                "lon": (("lon",), model.lon, {"units": "degrees_east"}),
            },
        )
        plev_data = from_xarray(ds_plev)
        assert plev_data["var_vertical_coord_types"].get("T") == "isobaric"
        with pytest.raises(ValueError, match=r"isobaric|sigma"):
            model.orient_fields(plev_data)
        with pytest.raises(ValueError, match=r"isobaric|sigma"):
            model.read_state_xarray(ds_plev, time_index=0)

        # 4D field on mismatched alternate vertical coordinate must be rejected
        ds_alt_bad = xr.Dataset(
            data_vars={
                "T": (
                    ("time", "lev_alt", "lat", "lon"),
                    np.zeros((ntime, model.nlev, model.nlat, model.nlon), dtype=np.float64),
                    {"units": "K"},
                ),
            },
            coords={
                "time": (("time",), traj["time"], {"units": "seconds"}),
                "sigma": (("sigma",), model.sigma, {"units": "1"}),
                "lev_alt": (("lev_alt",), np.linspace(0.95, 0.05, model.nlev), {"units": "1"}),
                "lat": (("lat",), model.lat, {"units": "degrees_north"}),
                "lon": (("lon",), model.lon, {"units": "degrees_east"}),
            },
        )
        alt_data = from_xarray(ds_alt_bad)
        assert "T" in alt_data["var_vertical_coord_types"]
        with pytest.raises(ValueError, match=r"lev_alt|sigma"):
            model.read_state_xarray(ds_alt_bad, time_index=-1)


def test_read_state_xarray_parity_orientation_units_and_lazy_slicing(tmp_path: Path) -> None:
    """DryLBM.read_state_xarray matches read_state for orientation, units, and lazy slicing."""
    with DryLBM(truncation=5, nlev=4, num_threads=1) as model:
        fT = _make_forcing(model)
        traj = model.integrate(
            forcing_T=fT,
            dt=1800.0,
            nsteps=4,
            output_interval=2,
            include_initial=True,
        )
        ds_traj = model.to_xarray(traj)
        nc_traj = tmp_path / "traj.nc"
        model.to_netcdf(nc_traj, traj)

        for tidx in (0, 1, -1):
            st_xr = model.read_state_xarray(ds_traj, time_index=tidx)
            st_nc = model.read_state(nc_traj, time_index=tidx)
            for key in ("u", "v", "vor", "div", "T", "ps"):
                assert st_xr[key] is not None and st_nc[key] is not None
                np.testing.assert_allclose(st_xr[key], st_nc[key])

        # Flipped sigma (top->bottom) and flipped latitude (N->S)
        ds_flipped = ds_traj.isel(sigma=slice(None, None, -1), lat=slice(None, None, -1))
        nc_flipped = tmp_path / "traj_flipped.nc"
        ds_flipped.to_netcdf(nc_flipped)
        st_flip_xr = model.read_state_xarray(ds_flipped, time_index=1)
        st_flip_nc = model.read_state(nc_flipped, time_index=1)
        for key in ("u", "v", "vor", "div", "T", "ps"):
            assert st_flip_xr[key] is not None and st_flip_nc[key] is not None
            np.testing.assert_allclose(st_flip_xr[key], st_flip_nc[key])
            np.testing.assert_allclose(st_flip_xr[key], traj[key][1])

        # Single-snapshot Dataset (no time dim)
        snap = model.integrate(forcing_T=fT, dt=1800.0, nsteps=2)
        ds_snap = model.to_xarray(snap)
        nc_snap = tmp_path / "snap.nc"
        model.to_netcdf(nc_snap, snap)
        st_snap_xr = model.read_state_xarray(ds_snap)
        st_snap_nc = model.read_state(nc_snap)
        for key in ("u", "v", "vor", "div", "T", "ps"):
            assert st_snap_xr[key] is not None and st_snap_nc[key] is not None
            np.testing.assert_allclose(st_snap_xr[key], st_snap_nc[key])

        with pytest.raises(ValueError, match="time_index=1"):
            model.read_state_xarray(ds_snap, time_index=1)

        # Non-SI units (hPa for ps, degC for T) must be rejected identically to read_state
        ds_hpa = ds_snap.copy(deep=True)
        ds_hpa["ps"].attrs["units"] = "hPa"
        with pytest.raises(ValueError, match=r"units|hPa|Pa"):
            model.read_state_xarray(ds_hpa)

        ds_degc = ds_snap.copy(deep=True)
        ds_degc["T"].attrs["units"] = "degC"
        with pytest.raises(ValueError, match=r"units|degC|K"):
            model.read_state_xarray(ds_degc)

        # Lazy DataArray verification: unselected vars and full 4D array are never materialized
        access_log: list[str] = []

        class _LazyDataArray:
            def __init__(
                self,
                name: str,
                data: np.ndarray,
                dims: tuple[str, ...],
                attrs: dict[str, Any] | None = None,
            ) -> None:
                self._name = name
                self._data = data
                self.dims = dims
                self.shape = data.shape
                self.dtype = data.dtype
                self.attrs = dict(attrs or {})
                self.encoding: dict[str, Any] = {}
                self.coords: dict[str, Any] = {}

            def isel(self, indexers: dict[str, int]) -> _LazyDataArray:
                assert list(indexers.keys()) == [self.dims[0]]
                idx = indexers[self.dims[0]]
                access_log.append(f"isel:{self._name}:{idx}")
                return _LazyDataArray(
                    f"{self._name}[{idx}]",
                    self._data[idx],
                    self.dims[1:],
                    self.attrs,
                )

            @property
            def values(self) -> np.ndarray:
                access_log.append(f"values:{self._name}")
                return self._data

        class _LazyDataset:
            def __init__(self) -> None:
                self.coords = {
                    "time": _LazyDataArray("time", traj["time"], ("time",), {"units": "seconds"}),
                    "sigma": _LazyDataArray("sigma", model.sigma, ("sigma",), {"units": "1"}),
                    "lat": _LazyDataArray("lat", model.lat, ("lat",), {"units": "degrees_north"}),
                    "lon": _LazyDataArray("lon", model.lon, ("lon",), {"units": "degrees_east"}),
                }
                self.data_vars = {
                    "T": _LazyDataArray(
                        "T", traj["T"], ("time", "sigma", "lat", "lon"), {"units": "K"}
                    ),
                    "ps": _LazyDataArray("ps", traj["ps"], ("time", "lat", "lon"), {"units": "Pa"}),
                    "unused_huge": _LazyDataArray(
                        "unused_huge",
                        np.zeros((10, model.nlev, model.nlat, model.nlon), dtype=np.float64),
                        ("time", "sigma", "lat", "lon"),
                    ),
                }
                self.variables = {**self.coords, **self.data_vars}
                self.attrs: dict[str, Any] = {}

        lazy_ds = _LazyDataset()
        with pytest.raises(ValueError, match="out of bounds"):
            model.read_state_xarray(lazy_ds, time_index=99)
        assert access_log == []

        with pytest.warns(UserWarning, match="unused_huge"):
            st_lazy = model.read_state_xarray(lazy_ds, time_index=1)
        np.testing.assert_allclose(st_lazy["T"], traj["T"][1])
        np.testing.assert_allclose(st_lazy["ps"], traj["ps"][1])
        assert "values:T" not in access_log
        assert "values:ps" not in access_log
        assert "values:unused_huge" not in access_log
        assert "values:T[1]" in access_log
        assert "values:ps[1]" in access_log


def test_integrate_initial_state_xarray_single_and_multistep() -> None:
    """DryLBM.integrate safely routes xarray.Dataset initial_state through read_state_xarray."""
    with DryLBM(truncation=5, nlev=4, num_threads=1) as model:
        fT = _make_forcing(model)
        snap = model.integrate(forcing_T=fT, dt=1800.0, nsteps=2)
        ds_snap = model.to_xarray(snap)
        ds_flipped = ds_snap.isel(sigma=slice(None, None, -1), lat=slice(None, None, -1))

        oriented_state = model.read_state_xarray(ds_flipped)
        res_from_dict = model.integrate(
            initial_state=oriented_state,
            dt=1800.0,
            nsteps=4,
            output_interval=2,
            include_initial=True,
        )
        res_from_ds = model.integrate(
            initial_state=ds_flipped,
            dt=1800.0,
            nsteps=4,
            output_interval=2,
            include_initial=True,
        )
        np.testing.assert_allclose(res_from_ds["time"], res_from_dict["time"])
        for key in ("u", "v", "vor", "div", "T", "ps"):
            np.testing.assert_allclose(res_from_ds[key], res_from_dict[key])

        # Singleton time dimension in xarray.Dataset is also accepted cleanly
        ds_singleton = ds_flipped.expand_dims(time=[0.0])
        res_from_singleton = model.integrate(
            initial_state=ds_singleton,
            dt=1800.0,
            nsteps=4,
            output_interval=2,
            include_initial=True,
        )
        for key in ("u", "v", "vor", "div", "T", "ps"):
            np.testing.assert_allclose(res_from_singleton[key], res_from_dict[key])

        # Non-SI units in initial_state Dataset must raise instead of silently corrupting state
        ds_hpa = ds_snap.copy(deep=True)
        ds_hpa["ps"].attrs["units"] = "hPa"
        with pytest.raises(ValueError, match=r"units|hPa|Pa"):
            model.integrate(initial_state=ds_hpa, dt=1800.0, nsteps=1)

        ds_degc = ds_snap.copy(deep=True)
        ds_degc["T"].attrs["units"] = "degC"
        with pytest.raises(ValueError, match=r"units|degC|K"):
            model.integrate(initial_state=ds_degc, dt=1800.0, nsteps=1)

        # Multi-step xarray.Dataset must raise ValueError pointing to read_state_xarray
        ds_multi = model.to_xarray(res_from_dict)
        with pytest.raises(
            ValueError, match=r"model\.read_state_xarray\(dataset, time_index=\.\.\.\)"
        ):
            model.integrate(initial_state=ds_multi, dt=1800.0, nsteps=1)


@pytest.mark.parametrize("disable_cftime", [False, True])
def test_cf_reference_time_without_netcdf4(
    monkeypatch: pytest.MonkeyPatch, disable_cftime: bool
) -> None:
    """CF reference-time validation and equivalence work without netCDF4 (and without cftime)."""
    import openlbm.io as io_mod

    monkeypatch.setattr(io_mod, "netCDF4", None)
    if disable_cftime:
        monkeypatch.setattr(io_mod, "cftime", None)

    # Valid origins in proleptic_gregorian and standard calendars
    meta = io_mod._resolve_time_meta("2000-01-01 00:00:00", calendar="proleptic_gregorian")
    assert meta["units"] == "seconds since 2000-01-01 00:00:00"
    assert meta["calendar"] == "proleptic_gregorian"
    meta_std = io_mod._resolve_time_meta("2000-01-01", calendar="standard")
    assert meta_std["units"] == "seconds since 2000-01-01"

    # Malformed origins must still be rejected
    for bad_origin in ("not-a-date", "2000-02-30 00:00:00", "2000-13-01", "2001-02-29"):
        with pytest.raises(ValueError, match=r"Invalid CF-1\.8 time_origin/calendar"):
            io_mod._resolve_time_meta(bad_origin, calendar="proleptic_gregorian")

    # Unsupported non-Gregorian calendars must NOT be silently ignored when cftime is also absent
    if disable_cftime:
        with pytest.raises(ValueError, match=r"Invalid CF-1\.8 time_origin/calendar"):
            io_mod._resolve_time_meta("2000-01-01 00:00:00", calendar="noleap")
        with pytest.raises(ValueError, match=r"Invalid CF-1\.8 time_origin/calendar"):
            io_mod._resolve_time_meta("2000-01-01 00:00:00", calendar="360_day")

    # Equivalent Gregorian epochs in different units (hours vs seconds, shifted epoch, tz offset)
    coord_hours = {
        "kind": "numeric",
        "values": np.array([0.0, 1.0, 2.0]),
        "attrs": {"units": "hours since 2000-01-01", "calendar": "proleptic_gregorian"},
    }
    coord_seconds = {
        "kind": "numeric",
        "values": np.array([0.0, 3600.0, 7200.0]),
        "attrs": {"units": "seconds since 2000-01-01 00:00:00", "calendar": "proleptic_gregorian"},
    }
    coord_shifted = {
        "kind": "numeric",
        "values": np.array([12.0, 13.0, 14.0]),
        "attrs": {"units": "hours since 1999-12-31T12:00:00Z", "calendar": "proleptic_gregorian"},
    }
    coord_diff = {
        "kind": "numeric",
        "values": np.array([0.0, 3600.0, 7201.0]),
        "attrs": {"units": "seconds since 2000-01-01 00:00:00", "calendar": "proleptic_gregorian"},
    }
    assert io_mod._time_coords_equivalent(coord_hours, coord_seconds) is True
    assert io_mod._time_coords_equivalent(coord_hours, coord_shifted) is True
    assert io_mod._time_coords_equivalent(coord_hours, coord_diff) is False

    # Standard / gregorian calendar alias equivalence
    coord_std_a = {
        "kind": "numeric",
        "values": np.array([0.0, 24.0]),
        "attrs": {"units": "hours since 2000-01-01", "calendar": "standard"},
    }
    coord_std_b = {
        "kind": "numeric",
        "values": np.array([0.0, 1.0]),
        "attrs": {"units": "days since 2000-01-01 00:00:00", "calendar": "gregorian"},
    }
    assert io_mod._time_coords_equivalent(coord_std_a, coord_std_b) is True

    # Non-Gregorian calendar comparison without cftime/netCDF4 must fail closed (False)
    if disable_cftime:
        coord_noleap_a = {
            "kind": "numeric",
            "values": np.array([0.0, 24.0]),
            "attrs": {"units": "hours since 2000-01-01", "calendar": "noleap"},
        }
        coord_noleap_b = {
            "kind": "numeric",
            "values": np.array([0.0, 1.0]),
            "attrs": {"units": "days since 2000-01-01", "calendar": "365_day"},
        }
        assert io_mod._time_coords_equivalent(coord_noleap_a, coord_noleap_b) is False


def test_integrate_initial_state_xarray_rejects_contradictory_ps_is_pa() -> None:
    """Integrating a Pa-attributed xarray initial_state with initial_ps_is_pa=False must raise."""
    xr = pytest.importorskip("xarray")

    with DryLBM(truncation=5, nlev=4, num_threads=1) as model:
        fT = _make_forcing(model)
        snap = model.integrate(forcing_T=fT, dt=1800.0, nsteps=2)
        ds_snap = model.to_xarray(snap)
        assert ds_snap["ps"].attrs.get("units") == "Pa"

        # Contradictory explicit flag must fail closed instead of scaling Pa by 100,000
        with pytest.raises(ValueError, match=r"initial_ps_is_pa=False conflicts.*Pa"):
            model.integrate(initial_state=ds_snap, initial_ps_is_pa=False, dt=1800.0, nsteps=1)

        # Unitless ps in an xarray.Dataset still honors initial_ps_is_pa=False
        pi_arr = snap["ps"] / 1e5
        ds_unitless_pi = xr.Dataset(
            {"ps": (("lat", "lon"), pi_arr)},
            coords={"lat": model.lat, "lon": model.lon},
        )
        res_ds_pi = model.integrate(
            initial_state=ds_unitless_pi, initial_ps_is_pa=False, dt=1800.0, nsteps=2
        )
        res_dict_pi = model.integrate(
            initial_state={"ps": pi_arr}, initial_ps_is_pa=False, dt=1800.0, nsteps=2
        )
        for key in ("u", "v", "vor", "div", "T", "ps"):
            np.testing.assert_allclose(res_ds_pi[key], res_dict_pi[key])

        # A dataset without ps is unaffected by initial_ps_is_pa=False
        ds_no_ps = ds_snap.drop_vars("ps")
        res_no_ps = model.integrate(
            initial_state=ds_no_ps, initial_ps_is_pa=False, dt=1800.0, nsteps=1
        )
        assert np.all(np.isfinite(res_no_ps["ps"]))


def test_from_xarray_preserves_decoded_times_roundtrip(tmp_path: Path) -> None:
    """from_xarray preserves decoded datetime64, cftime, and timedelta64 times on round trip."""
    xr = pytest.importorskip("xarray")
    from openlbm.io import from_xarray

    with DryLBM(truncation=5, nlev=4, num_threads=1) as model:
        fT = _make_forcing(model)
        traj = model.integrate(
            forcing_T=fT,
            dt=1800.0,
            nsteps=4,
            output_interval=2,
            include_initial=True,
        )

        # 1. Epoch-referenced NetCDF opened with default decode_times=True (datetime64)
        nc_epoch = tmp_path / "traj_epoch.nc"
        model.to_netcdf(nc_epoch, traj, time_origin="2000-01-01 00:00:00")
        with xr.open_dataset(nc_epoch) as ds_decoded:
            assert np.issubdtype(ds_decoded["time"].dtype, np.datetime64)
            xr_decoded = from_xarray(ds_decoded)
            assert xr_decoded["time"] is not None
            assert np.issubdtype(xr_decoded["time"].dtype, np.datetime64)
            np.testing.assert_array_equal(xr_decoded["time"], ds_decoded["time"].values)
            elapsed_sec = (
                xr_decoded["time"] - np.datetime64("2000-01-01T00:00:00")
            ) / np.timedelta64(1, "s")
            np.testing.assert_allclose(elapsed_sec, traj["time"])

            # Verify exact max_bytes includes decoded datetime64 time coordinate
            ntime = len(traj["time"])
            exact_bytes = (
                model.nlev
                + (model.nlev + 1)
                + model.nlat
                + model.nlon
                + ntime
                + 3 * model.nlev
                + 5 * ntime * model.nlev * model.nlat * model.nlon
                + ntime * model.nlat * model.nlon
            ) * 8
            xr_exact = from_xarray(ds_decoded, max_bytes=exact_bytes)
            np.testing.assert_array_equal(xr_exact["time"], ds_decoded["time"].values)
            with pytest.raises(ValueError, match="exceeds max_bytes"):
                from_xarray(ds_decoded, max_bytes=exact_bytes - 1)

        # Same file opened with decode_times=False retains numeric float64 sequence
        with xr.open_dataset(nc_epoch, decode_times=False) as ds_raw:
            xr_raw = from_xarray(ds_raw)
            assert xr_raw["time"] is not None
            np.testing.assert_allclose(xr_raw["time"], traj["time"])

        # 2. Non-Gregorian calendar (360_day) opened with decode_times=True (cftime)
        nc_360 = tmp_path / "traj_360day.nc"
        model.to_netcdf(nc_360, traj, time_origin="2000-01-01 00:00:00", calendar="360_day")
        with xr.open_dataset(nc_360) as ds_360:
            xr_360 = from_xarray(ds_360)
            assert xr_360["time"] is not None
            assert len(xr_360["time"]) == len(traj["time"])
            np.testing.assert_array_equal(xr_360["time"], ds_360["time"].values)

        # 3. Duration-only NetCDF opened with decode_timedelta=True (timedelta64)
        nc_dur = tmp_path / "traj_dur.nc"
        model.to_netcdf(nc_dur, traj)
        with xr.open_dataset(nc_dur, decode_timedelta=True) as ds_td:
            assert np.issubdtype(ds_td["time"].dtype, np.timedelta64)
            xr_td = from_xarray(ds_td)
            assert xr_td["time"] is not None
            assert np.issubdtype(xr_td["time"].dtype, np.timedelta64)
            np.testing.assert_array_equal(xr_td["time"], ds_td["time"].values)
            np.testing.assert_allclose(xr_td["time"] / np.timedelta64(1, "s"), traj["time"])


def test_read_state_xarray_convert_units_scale_only() -> None:
    """read_state_xarray rejects non-SI units by default and converts scale-only when opted in."""
    xr = pytest.importorskip("xarray")

    with DryLBM(truncation=5, nlev=4, num_threads=1) as model:
        ntime = 3
        t_pert_c = np.zeros((ntime, model.nlev, model.nlat, model.nlon), dtype=np.float64)
        t_pert_c[1, 0, 0, 0] = 0.0
        t_pert_c[1, 1, 0, 0] = 2.5
        t_pert_c[1, 2, 0, 0] = -1.5
        ps_pert_pa = np.full((ntime, model.nlat, model.nlon), 150.0, dtype=np.float64)
        ps_pert_pa[1, 0, 0] = 0.0
        u_pert_ms = np.full((ntime, model.nlev, model.nlat, model.nlon), 1.0, dtype=np.float64)
        u_pert_ms[1, 0, 0, 0] = -3.0

        ds = xr.Dataset(
            data_vars={
                "T": (("time", "sigma", "lat", "lon"), t_pert_c, {"units": "degC"}),
                "ps": (("time", "lat", "lon"), ps_pert_pa / 100.0, {"units": "hPa"}),
                "u": (("time", "sigma", "lat", "lon"), u_pert_ms * 3.6, {"units": "km h-1"}),
            },
            coords={
                "time": np.arange(ntime, dtype=np.float64) * 3600.0,
                "sigma": model.sigma,
                "lat": model.lat,
                "lon": model.lon,
            },
        )

        with pytest.raises(ValueError, match="convert_units=True"):
            model.read_state_xarray(ds, time_index=1)

        st = model.read_state_xarray(ds, time_index=1, convert_units=True)
        assert st["T"] is not None and st["ps"] is not None and st["u"] is not None
        np.testing.assert_allclose(st["T"], t_pert_c[1], rtol=1e-14, atol=1e-14)
        assert st["T"][0, 0, 0] == 0.0
        np.testing.assert_allclose(st["ps"], ps_pert_pa[1], rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(st["u"], u_pert_ms[1], rtol=1e-14, atol=1e-14)


def test_raw_grid_methods_reject_xarray_dataarray_and_variable() -> None:
    """Raw DryLBM grid methods and dict initial_state reject DataArray and Variable inputs."""
    xr = pytest.importorskip("xarray")

    with DryLBM(truncation=4, nlev=3, num_threads=1) as model:
        shape3 = (model.nlev, model.nlat, model.nlon)
        shape2 = (model.nlat, model.nlon)
        zeros3 = np.zeros(shape3, dtype=np.float64)
        zeros2 = np.zeros(shape2, dtype=np.float64)
        zeros1 = np.full(model.nlev, 280.0, dtype=np.float64)

        da3 = xr.DataArray(
            zeros3,
            dims=("sigma", "lat", "lon"),
            coords={"sigma": model.sigma, "lat": model.lat[::-1], "lon": model.lon},
            attrs={"units": "degC"},
        )
        da2 = xr.DataArray(
            zeros2,
            dims=("lat", "lon"),
            coords={"lat": model.lat[::-1], "lon": model.lon},
            attrs={"units": "hPa"},
        )
        da1 = xr.DataArray(zeros1, dims=("sigma",), coords={"sigma": model.sigma})
        da_spec = xr.DataArray(np.zeros(model.state_size, dtype=np.float64), dims=("state",))
        var3 = xr.Variable(("sigma", "lat", "lon"), zeros3, attrs={"units": "degC"})
        var2 = xr.Variable(("lat", "lon"), zeros2, attrs={"units": "hPa"})

        guidance_re = (
            r"from_xarray\(\).*read_forcing_xarray\(\).*read_state_xarray\(\).*\.to_numpy\(\)"
        )

        # set_basic_state & set_basic_state_rest
        with pytest.raises(TypeError, match=rf"'T'.*{guidance_re}"):
            model.set_basic_state(T=da3)
        with pytest.raises(TypeError, match=rf"'ps'.*{guidance_re}"):
            model.set_basic_state(ps=var2)
        with pytest.raises(TypeError, match=rf"'T0_profile'.*{guidance_re}"):
            model.set_basic_state_rest(T0_profile=da1)

        # Spectral transforms
        with pytest.raises(TypeError, match=rf"'grid'.*{guidance_re}"):
            model.grid_to_spec_2d(da2)
        with pytest.raises(TypeError, match=rf"'grid'.*{guidance_re}"):
            model.grid_to_spec_3d(da3)
        with pytest.raises(TypeError, match=rf"'grid'.*{guidance_re}"):
            model.grid_to_spec_3d(var3)
        with pytest.raises(TypeError, match=rf"'u'.*{guidance_re}"):
            model.uv_to_vordiv(da3, zeros3)
        with pytest.raises(TypeError, match=rf"'v'.*{guidance_re}"):
            model.uv_to_vordiv(zeros3, var3)
        with pytest.raises(TypeError, match=rf"'T'.*{guidance_re}"):
            model.state_grid_to_spec(T=da3)
        with pytest.raises(TypeError, match=rf"'ps'.*{guidance_re}"):
            model.state_grid_to_spec(ps=da2)

        # solve_steady & integrate forcing arguments
        with pytest.raises(TypeError, match=rf"'forcing_T'.*{guidance_re}"):
            model.solve_steady(forcing_T=da3)
        with pytest.raises(TypeError, match=rf"'forcing_ps'.*{guidance_re}"):
            model.solve_steady(forcing_ps=var2)
        with pytest.raises(TypeError, match=rf"'forcing_T'.*{guidance_re}"):
            model.integrate(forcing_T=da3, dt=1800.0, nsteps=1)
        with pytest.raises(TypeError, match=rf"'(?:forcing_)?ps'.*{guidance_re}"):
            model.integrate(forcing_ps=da2, dt=1800.0, nsteps=1, output_interval=1)

        # integrate initial_state (dict values and standalone DataArray/Variable)
        with pytest.raises(TypeError, match=rf"initial_state\['T'\].*{guidance_re}"):
            model.integrate(initial_state={"T": da3}, dt=1800.0, nsteps=1)
        with pytest.raises(TypeError, match=rf"initial_state\['ps'\].*{guidance_re}"):
            model.integrate(initial_state={"ps": var2}, dt=1800.0, nsteps=1)
        with pytest.raises(TypeError, match=rf"'initial_state'.*{guidance_re}"):
            model.integrate(initial_state=da_spec, dt=1800.0, nsteps=1)


def test_integrate_restart_multistep_xarray_dataset_and_convert_units() -> None:
    """integrate() supports initial_time_index and initial_convert_units on xarray Datasets."""
    xr = pytest.importorskip("xarray")

    with DryLBM(truncation=5, nlev=4, num_threads=1) as model:
        forcing_T = _make_forcing(model)
        traj = model.integrate(
            forcing_T=forcing_T,
            dt=1800.0,
            nsteps=4,
            output_interval=2,
            include_initial=True,
        )
        ds_si = model.to_xarray(traj)

        # Build a flipped multi-step Dataset with non-SI units (hPa, degC, km h-1)
        ds_non_si = xr.Dataset(
            data_vars={
                "T": (
                    ("time", "sigma", "lat", "lon"),
                    traj["T"][:, ::-1, ::-1, :].copy(),
                    {"units": "degC"},
                ),
                "ps": (
                    ("time", "lat", "lon"),
                    (traj["ps"][:, ::-1, :] / 100.0).copy(),
                    {"units": "hPa"},
                ),
                "u": (
                    ("time", "sigma", "lat", "lon"),
                    (traj["u"][:, ::-1, ::-1, :] * 3.6).copy(),
                    {"units": "km h-1"},
                ),
                "v": (
                    ("time", "sigma", "lat", "lon"),
                    (traj["v"][:, ::-1, ::-1, :] * 3.6).copy(),
                    {"units": "km h-1"},
                ),
            },
            coords={
                "time": traj["time"],
                "sigma": model.sigma[::-1],
                "lat": model.lat[::-1],
                "lon": model.lon,
            },
        )

        # Default initial_time_index=None rejects multi-step Dataset with both hints
        with pytest.raises(
            ValueError,
            match=r"initial_time_index=.*model\.read_state_xarray\(dataset, time_index=\.\.\.\)",
        ):
            model.integrate(initial_state=ds_si, dt=1800.0, nsteps=1)

        # Default initial_convert_units=False rejects non-SI units even with initial_time_index=-1
        with pytest.raises(ValueError, match=r"units|hPa|degC|convert_units"):
            model.integrate(
                initial_state=ds_non_si,
                initial_time_index=-1,
                dt=1800.0,
                nsteps=2,
            )

        # Opting in to both initial_time_index and initial_convert_units matches read_state_xarray
        for idx in (-1, 1):
            ref_state = model.read_state_xarray(ds_non_si, time_index=idx, convert_units=True)
            res_ref = model.integrate(initial_state=ref_state, dt=1800.0, nsteps=2)
            res_direct = model.integrate(
                initial_state=ds_non_si,
                initial_time_index=idx,
                initial_convert_units=True,
                dt=1800.0,
                nsteps=2,
            )
            for key in ("u", "v", "vor", "div", "T", "ps"):
                np.testing.assert_allclose(res_direct[key], res_ref[key], rtol=1e-13, atol=1e-13)

        # Single-snapshot Dataset with non-SI units works with initial_convert_units=True
        ds_single_non_si = ds_non_si.isel(time=-1)
        res_single_ref = model.integrate(
            initial_state=model.read_state_xarray(ds_single_non_si, convert_units=True),
            dt=1800.0,
            nsteps=2,
        )
        res_single_direct = model.integrate(
            initial_state=ds_single_non_si,
            initial_convert_units=True,
            dt=1800.0,
            nsteps=2,
        )
        for key in ("u", "v", "vor", "div", "T", "ps"):
            np.testing.assert_allclose(
                res_single_direct[key], res_single_ref[key], rtol=1e-13, atol=1e-13
            )

        # Invalid option types and out-of-bounds index are rejected cleanly
        with pytest.raises(ValueError, match="initial_time_index"):
            model.integrate(initial_state=ds_si, initial_time_index=True, dt=1800.0, nsteps=1)
        with pytest.raises(TypeError, match="initial_convert_units"):
            model.integrate(
                initial_state=ds_si,
                initial_time_index=-1,
                initial_convert_units="yes",  # type: ignore[arg-type]
                dt=1800.0,
                nsteps=1,
            )
        with pytest.raises(ValueError, match="out of bounds"):
            model.integrate(initial_state=ds_si, initial_time_index=99, dt=1800.0, nsteps=1)


def test_integrate_restart_multistep_dict_and_error_hint() -> None:
    """integrate() restarts from multi-step dict via initial_time_index and gives in-memory hint."""
    with DryLBM(truncation=5, nlev=4, num_threads=1) as model:
        forcing_T = _make_forcing(model)
        traj = model.integrate(
            forcing_T=forcing_T,
            dt=1800.0,
            nsteps=4,
            output_interval=2,
            include_initial=True,
        )

        # Omitting initial_time_index raises ValueError without mentioning model.read_state(path
        with pytest.raises(ValueError, match=r"initial_time_index=-1.*slice") as exc_info:
            model.integrate(initial_state=traj, dt=1800.0, nsteps=2)
        assert "model.read_state(path" not in str(exc_info.value)

        # Restarting from final and initial snapshots matches explicit dict slicing
        for idx in (-1, 0, 1):
            sliced = {k: traj[k][idx] for k in ("u", "v", "vor", "div", "T", "ps")}
            res_ref = model.integrate(initial_state=sliced, dt=1800.0, nsteps=2)
            res_dict = model.integrate(
                initial_state=traj,
                initial_time_index=idx,
                dt=1800.0,
                nsteps=2,
            )
            for key in ("u", "v", "vor", "div", "T", "ps"):
                np.testing.assert_allclose(res_dict[key], res_ref[key], rtol=1e-14, atol=1e-14)

        # Out-of-bounds and empty leading time dimension raise ValueError
        with pytest.raises(ValueError, match="out of bounds"):
            model.integrate(initial_state=traj, initial_time_index=10, dt=1800.0, nsteps=1)
        with pytest.raises(ValueError, match="out of bounds"):
            model.integrate(initial_state=traj, initial_time_index=-10, dt=1800.0, nsteps=1)
        empty_traj = {"T": np.empty((0, model.nlev, model.nlat, model.nlon), dtype=np.float64)}
        with pytest.raises(ValueError, match="out of bounds"):
            model.integrate(initial_state=empty_traj, initial_time_index=0, dt=1800.0, nsteps=1)

        # Single-snapshot dict rejects non-(0, -1) initial_time_index, accepts 0 and -1
        single = {k: traj[k][-1] for k in ("u", "v", "vor", "div", "T", "ps")}
        with pytest.raises(ValueError, match="single-snapshot"):
            model.integrate(initial_state=single, initial_time_index=2, dt=1800.0, nsteps=1)
        res_single_neg = model.integrate(
            initial_state=single, initial_time_index=-1, dt=1800.0, nsteps=1
        )
        res_single_zero = model.integrate(
            initial_state=single, initial_time_index=0, dt=1800.0, nsteps=1
        )
        np.testing.assert_allclose(res_single_neg["T"], res_single_zero["T"])

        # Static-field dict with scalar or length-1 time succeeds, multi-step time is rejected
        res_single_t1 = model.integrate(
            initial_state={**single, "time": np.array([traj["time"][-1]])},
            initial_time_index=-1,
            dt=1800.0,
            nsteps=1,
        )
        np.testing.assert_array_equal(res_single_t1["T"], res_single_neg["T"])
        res_single_tscalar = model.integrate(
            initial_state={**single, "time": float(traj["time"][-1])},
            dt=1800.0,
            nsteps=1,
        )
        np.testing.assert_array_equal(res_single_tscalar["T"], res_single_neg["T"])
        with pytest.raises(ValueError, match=r"initial_state\['time'\].*inconsistent"):
            model.integrate(
                initial_state={**single, "time": traj["time"]},
                initial_time_index=-1,
                dt=1800.0,
                nsteps=1,
            )

        # Inconsistent time-varying field lengths (e.g. T shortened to 2 steps, others 3)
        # must be rejected for both negative and positive indices
        short_T_traj = {**traj, "T": traj["T"][:2]}
        for idx in (-1, -2, 0, 1):
            with pytest.raises(ValueError, match="inconsistent time lengths"):
                model.integrate(
                    initial_state=short_T_traj,
                    initial_time_index=idx,
                    dt=1800.0,
                    nsteps=2,
                )

        # Time-varying field mismatch without a time coordinate is also rejected
        short_T_no_time = {
            "u": traj["u"],
            "v": traj["v"],
            "T": traj["T"][:2],
            "ps": traj["ps"],
        }
        for idx in (-1, 0, 1):
            with pytest.raises(ValueError, match="inconsistent time lengths"):
                model.integrate(
                    initial_state=short_T_no_time,
                    initial_time_index=idx,
                    dt=1800.0,
                    nsteps=1,
                )

        # Provided time coordinate length mismatch is rejected for positive and negative indices
        bad_time_traj = {**traj, "time": traj["time"][:2]}
        for idx in (-1, 0, 1):
            with pytest.raises(ValueError, match=r"initial_state\['time'\].*does not match"):
                model.integrate(
                    initial_state=bad_time_traj,
                    initial_time_index=idx,
                    dt=1800.0,
                    nsteps=1,
                )

        # Scalar or 2D time coordinate with time-varying fields is rejected
        with pytest.raises(ValueError, match=r"initial_state\['time'\].*1D"):
            model.integrate(
                initial_state={**traj, "time": 0.0},
                initial_time_index=-1,
                dt=1800.0,
                nsteps=1,
            )
        with pytest.raises(ValueError, match=r"initial_state\['time'\].*1D"):
            model.integrate(
                initial_state={**traj, "time": np.zeros((3, 1))},
                initial_time_index=-1,
                dt=1800.0,
                nsteps=1,
            )

        # Valid mixed dict (coherent time-varying fields + static ps) retains static-field behavior
        mixed_traj = {**traj, "ps": traj["ps"][-1]}
        res_mixed_last = model.integrate(
            initial_state=mixed_traj, initial_time_index=-1, dt=1800.0, nsteps=2
        )
        res_full_last = model.integrate(
            initial_state=traj, initial_time_index=-1, dt=1800.0, nsteps=2
        )
        for key in ("u", "v", "vor", "div", "T", "ps"):
            np.testing.assert_array_equal(res_mixed_last[key], res_full_last[key])
        with pytest.raises(ValueError, match="single-snapshot"):
            model.integrate(initial_state=mixed_traj, initial_time_index=1, dt=1800.0, nsteps=1)


def test_transient_export_preserves_residuals(tmp_path: Path) -> None:
    """to_xarray() and to_netcdf() preserve transient rel_residual and abs_residual attrs."""
    netCDF4 = pytest.importorskip("netCDF4")
    pytest.importorskip("xarray")

    with DryLBM(truncation=5, nlev=4, num_threads=1) as model:
        forcing_T = _make_forcing(model)
        for output_interval in (None, 2):
            res = model.integrate(
                forcing_T=forcing_T,
                dt=1800.0,
                nsteps=4,
                output_interval=output_interval,
            )
            info = res["info"]
            assert np.isfinite(info.rel_residual) and info.rel_residual > 0.0
            assert np.isfinite(info.abs_residual) and info.abs_residual > 0.0

            ds_xr = model.to_xarray(res)
            assert ds_xr.attrs["mode"] == "transient"
            assert float(ds_xr.attrs["rel_residual"]) == pytest.approx(info.rel_residual)
            assert float(ds_xr.attrs["abs_residual"]) == pytest.approx(info.abs_residual)
            for forbidden in (
                "converged",
                "iterations",
                "pinned_converged",
                "pinned_rel_residual",
                "pinned_abs_residual",
            ):
                assert forbidden not in ds_xr.attrs

            nc_path = tmp_path / f"transient_{output_interval}.nc"
            model.to_netcdf(nc_path, res)
            with netCDF4.Dataset(str(nc_path), "r") as ds_nc:
                assert ds_nc.getncattr("mode") == "transient"
                assert float(ds_nc.getncattr("rel_residual")) == pytest.approx(info.rel_residual)
                assert float(ds_nc.getncattr("abs_residual")) == pytest.approx(info.abs_residual)
                for forbidden in (
                    "converged",
                    "iterations",
                    "pinned_converged",
                    "pinned_rel_residual",
                    "pinned_abs_residual",
                ):
                    assert forbidden not in ds_nc.ncattrs()
