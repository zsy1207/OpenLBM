"""Tests for finite and positive floating-point validation across C++, C ABI, Python API, and CLI."""

from __future__ import annotations

import ctypes
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import make_gill_heating, make_zonal_basic_state, resolve_openlbm_cli
from openlbm import DryLBM, HdiffMomentumMode, SolverType, TimeScheme
from openlbm.core import (
    OpenLBMConfig,
    OpenLBMConfigV2,
    OpenLBMResidualDiagnostics,
    OpenLBMSolveInfo,
    OpenLBMSolveInfoEx,
    get_lib,
)
from openlbm.io import write_netcdf

NON_FINITE_FLOATS = [float("nan"), float("inf"), float("-inf")]
NON_POSITIVE_OR_NON_FINITE = [float("nan"), float("inf"), float("-inf"), 0.0, -1.0]
NEGATIVE_OR_NON_FINITE = [float("nan"), float("inf"), float("-inf"), -1e-6]


# ---------------------------------------------------------------------------
# 1. Grid::create via C ABI openlbm_create
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["radius", "gravity", "r_gas", "cp", "p_ref"])
@pytest.mark.parametrize("bad_val", NON_POSITIVE_OR_NON_FINITE)
def test_c_api_create_rejects_invalid_physical_constants(field: str, bad_val: float) -> None:
    lib = get_lib().lib
    cfg = OpenLBMConfig()
    lib.openlbm_default_config(ctypes.byref(cfg), 4, 2)
    setattr(cfg, field, bad_val)
    handle = lib.openlbm_create(ctypes.byref(cfg))
    assert not handle, f"Expected NULL handle for {field}={bad_val!r}"


@pytest.mark.parametrize("bad_omega", NON_FINITE_FLOATS)
def test_c_api_create_rejects_non_finite_omega(bad_omega: float) -> None:
    lib = get_lib().lib
    cfg = OpenLBMConfig()
    lib.openlbm_default_config(ctypes.byref(cfg), 4, 2)
    cfg.omega = bad_omega
    handle = lib.openlbm_create(ctypes.byref(cfg))
    assert not handle, f"Expected NULL handle for omega={bad_omega!r}"


def test_c_api_create_allows_zero_omega() -> None:
    lib = get_lib().lib
    cfg = OpenLBMConfig()
    lib.openlbm_default_config(ctypes.byref(cfg), 4, 2)
    cfg.omega = 0.0
    handle = lib.openlbm_create(ctypes.byref(cfg))
    assert handle, "omega == 0.0 (non-rotating sphere) must be accepted"
    lib.openlbm_destroy(handle)


# ---------------------------------------------------------------------------
# 2. LinearOperator & DryLBM.__init__ damping validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_val", NON_FINITE_FLOATS)
def test_drylbm_and_c_api_reject_non_finite_hdiff_efold_sec(bad_val: float) -> None:
    with pytest.raises(ValueError):
        DryLBM(truncation=4, nlev=2, hdiff_efold_sec=bad_val)

    lib = get_lib().lib
    cfg = OpenLBMConfig()
    lib.openlbm_default_config(ctypes.byref(cfg), 4, 2)
    cfg.hdiff_efold_sec = bad_val
    handle = lib.openlbm_create(ctypes.byref(cfg))
    assert not handle, f"C ABI openlbm_create must reject hdiff_efold_sec={bad_val!r}"


@pytest.mark.parametrize("sentinel", [0.0, -1.0])
def test_v01_compat_hdiff_efold_sec_sentinel_disables_hdiff(sentinel: float) -> None:
    """v0.1 C header promises hdiff_efold_sec <= 0 disables hyper-diffusion."""
    lib = get_lib().lib
    cfg = OpenLBMConfig()
    lib.openlbm_default_config(ctypes.byref(cfg), 4, 2)
    cfg.hdiff_efold_sec = sentinel
    handle = lib.openlbm_create(ctypes.byref(cfg))
    assert handle, f"C ABI openlbm_create must accept hdiff_efold_sec={sentinel!r}"
    lib.openlbm_destroy(handle)

    with (
        DryLBM(truncation=4, nlev=2, hdiff_efold_sec=0.0) as ref,
        DryLBM(truncation=4, nlev=2, hdiff_efold_sec=sentinel) as model,
    ):
        x = np.linspace(-1e-5, 1e-5, ref.state_size, dtype=np.float64)
        np.testing.assert_array_equal(model.apply_operator(x), ref.apply_operator(x))


@pytest.mark.parametrize("bad_val", NEGATIVE_OR_NON_FINITE)
def test_drylbm_and_c_api_reject_invalid_pi_damping(bad_val: float) -> None:
    with pytest.raises(ValueError):
        DryLBM(truncation=4, nlev=2, pi_damping=bad_val)

    lib = get_lib().lib
    cfg = OpenLBMConfig()
    lib.openlbm_default_config(ctypes.byref(cfg), 4, 2)
    cfg.pi_damping = bad_val
    handle = lib.openlbm_create(ctypes.byref(cfg))
    assert not handle, f"C ABI openlbm_create must reject pi_damping={bad_val!r}"


@pytest.mark.parametrize("param", ["rayleigh_vor", "rayleigh_div", "newtonian_T"])
@pytest.mark.parametrize("bad_val", NEGATIVE_OR_NON_FINITE)
def test_drylbm_and_c_api_reject_invalid_profile_damping(param: str, bad_val: float) -> None:
    arr = np.array([1e-6, bad_val], dtype=np.float64)
    with pytest.raises(ValueError):
        DryLBM(truncation=4, nlev=2, **{param: arr})

    lib = get_lib().lib
    cfg = OpenLBMConfig()
    lib.openlbm_default_config(ctypes.byref(cfg), 4, 2)
    c_arr = np.ascontiguousarray(arr, dtype=np.float64)
    setattr(cfg, param, c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    handle = lib.openlbm_create(ctypes.byref(cfg))
    assert not handle, f"C ABI openlbm_create must reject {param} containing {bad_val!r}"


def test_drylbm_allows_zero_damping_values() -> None:
    zeros = np.zeros(2, dtype=np.float64)
    with DryLBM(
        truncation=4,
        nlev=2,
        hdiff_efold_sec=0.0,
        pi_damping=0.0,
        rayleigh_vor=zeros,
        rayleigh_div=zeros,
        newtonian_T=zeros,
    ) as model:
        assert model.truncation == 4
        assert model.nlev == 2


@pytest.mark.parametrize("bad_mode", [-1, 3, 99, "unknown", "", True, False])
def test_drylbm_rejects_invalid_hdiff_momentum_mode(bad_mode: object) -> None:
    with pytest.raises(ValueError, match="hdiff_momentum_mode"):
        DryLBM(truncation=4, nlev=2, hdiff_momentum_mode=bad_mode)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_mode", [-1, 3, 99])
def test_c_api_rejects_invalid_hdiff_momentum_mode(bad_mode: int) -> None:
    lib = get_lib().lib
    cfg = OpenLBMConfigV2()
    assert lib.openlbm_default_config_v2(ctypes.byref(cfg), ctypes.sizeof(cfg), 4, 2) == 0
    assert cfg.hdiff_momentum_mode == int(HdiffMomentumMode.SHIFTED)
    cfg.hdiff_momentum_mode = bad_mode
    handle = lib.openlbm_create_v2(ctypes.byref(cfg))
    assert not handle, f"C ABI openlbm_create_v2 must reject hdiff_momentum_mode={bad_mode!r}"
    err = lib.openlbm_last_error(None).decode("utf-8", errors="replace")
    assert "hdiff_momentum_mode" in err


# ---------------------------------------------------------------------------
# 3. solve_gmres, solve_bicgstab, and integrate_time
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver", [SolverType.GMRES, SolverType.BICGSTAB])
@pytest.mark.parametrize("bad_tol", NON_FINITE_FLOATS)
def test_solve_steady_rejects_non_finite_tol(solver: SolverType, bad_tol: float) -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        f_spec[0] = 1e-6
        with pytest.raises(ValueError, match="tol"):
            model.solve_steady_spec(f_spec, tol=bad_tol, max_iter=5, solver=solver)

        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        with pytest.raises(ValueError, match="tol"):
            model.solve_steady(forcing_T=Q, tol=bad_tol, max_iter=5, solver=solver)


@pytest.mark.parametrize("solver", [SolverType.GMRES, SolverType.BICGSTAB])
@pytest.mark.parametrize("sentinel_tol", [0.0, -1.0])
def test_v01_compat_solve_steady_tol_sentinel_defaults_to_1e8(
    solver: SolverType, sentinel_tol: float
) -> None:
    """v0.1 C header promises tol <= 0 defaults to 1e-8 for both GMRES and BiCGSTAB."""
    lib = get_lib().lib
    cfg = OpenLBMConfig()
    lib.openlbm_default_config(ctypes.byref(cfg), 4, 2)
    handle = lib.openlbm_create(ctypes.byref(cfg))
    assert handle
    try:
        state_size = lib.openlbm_get_state_size(handle)
        f_spec = np.zeros(state_size, dtype=np.float64)
        f_spec[0] = 1e-6
        x_spec = np.empty(state_size, dtype=np.float64)
        c_info = OpenLBMSolveInfo()
        rc = lib.openlbm_solve_steady_spec(
            handle,
            f_spec.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x_spec.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sentinel_tol,
            200,
            30,
            int(solver),
            ctypes.byref(c_info),
        )
        assert rc == 0, f"Expected rc == 0 for tol={sentinel_tol!r}, solver={solver}"
        assert c_info.converged == 1
        assert c_info.rel_residual <= 1e-8
    finally:
        lib.openlbm_destroy(handle)

    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        ref = model.solve_steady(forcing_T=Q, tol=1e-8, max_iter=200, solver=solver)
        res = model.solve_steady(forcing_T=Q, tol=sentinel_tol, max_iter=200, solver=solver)
        assert res["info"].converged
        assert res["info"].rel_residual <= 1e-8
        np.testing.assert_array_equal(res["T"], ref["T"])

        f_spec = model.state_grid_to_spec(T=Q)
        ref_spec, ref_info = model.solve_steady_spec(f_spec, tol=1e-8, max_iter=200, solver=solver)
        res_spec, res_info = model.solve_steady_spec(
            f_spec, tol=sentinel_tol, max_iter=200, solver=solver
        )
        assert ref_info.converged
        assert res_info.converged
        assert res_info.rel_residual <= 1e-8
        np.testing.assert_array_equal(res_spec, ref_spec)


@pytest.mark.parametrize("scheme", [TimeScheme.SEMI_IMPLICIT, TimeScheme.RK4])
@pytest.mark.parametrize("bad_dt", NON_POSITIVE_OR_NON_FINITE)
def test_integrate_rejects_invalid_dt(scheme: TimeScheme, bad_dt: float) -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        f_spec[0] = 1e-6
        with pytest.raises(ValueError, match="dt"):
            model.integrate_spec(f_spec=f_spec, dt=bad_dt, nsteps=2, scheme=scheme)

        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        with pytest.raises(ValueError, match="dt"):
            model.integrate(forcing_T=Q, dt=bad_dt, nsteps=2, scheme=scheme)


@pytest.mark.parametrize(
    "bad_val",
    [True, False, np.bool_(True), np.bool_(False), "1.0", b"1.0", None],
)
def test_solver_and_integrator_reject_bool_and_non_numeric_floats(bad_val: object) -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        f_spec[0] = 1e-6
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)

        with pytest.raises(TypeError, match="tol"):
            model.solve_steady_spec(f_spec, tol=bad_val, max_iter=5)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="tol"):
            model.solve_steady(forcing_T=Q, tol=bad_val, max_iter=5)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="dt"):
            model.integrate_spec(f_spec=f_spec, dt=bad_val, nsteps=2)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="dt"):
            model.integrate(forcing_T=Q, dt=bad_val, nsteps=2)  # type: ignore[arg-type]


def test_integrate_validates_dt_before_marshaling_inputs() -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        bad_shape = np.zeros((1,), dtype=np.float64)
        with pytest.raises(ValueError, match="dt"):
            model.integrate_spec(f_spec=bad_shape, dt=-1.0, nsteps=1)
        with pytest.raises(ValueError, match="dt"):
            model.integrate(forcing_T=bad_shape, dt=0.0, nsteps=1)


def test_integrate_allows_zero_nsteps() -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        x_out, info = model.integrate_spec(f_spec=f_spec, dt=1800.0, nsteps=0)
        assert info.iterations == 0
        assert np.all(x_out == 0.0)


# ---------------------------------------------------------------------------
# 4. Basic-state validation (grid, rest, and NetCDF ingestion)
# ---------------------------------------------------------------------------


def _nonfinite_array_error(field: str) -> str:
    return "^" + re.escape(f"'{field}' contains 1 non-finite (NaN or Inf) entry") + "$"


def _assert_basic_state_unchanged(model: DryLBM, before: dict[str, np.ndarray]) -> None:
    after = model.get_basic_state()
    for field in ("u", "v", "T", "ps"):
        np.testing.assert_array_equal(after[field], before[field])


@pytest.mark.parametrize("bad_ps", NON_POSITIVE_OR_NON_FINITE)
def test_set_basic_state_rejects_invalid_ps_and_preserves_state(bad_ps: float) -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        valid_bs = make_zonal_basic_state(model.lat, model.lon, model.sigma)
        model.set_basic_state(**valid_bs)

        bad_ps_arr = valid_bs["ps"].copy()
        bad_ps_arr[0, 0] = bad_ps
        if np.isfinite(bad_ps):
            # Finite, nonpositive surface pressure is rejected by the native guard.
            error = pytest.raises(RuntimeError, match="ps must be finite and strictly positive")
        else:
            error = pytest.raises(ValueError, match=_nonfinite_array_error("ps"))
        with error:
            model.set_basic_state(u=valid_bs["u"], v=valid_bs["v"], T=valid_bs["T"], ps=bad_ps_arr)

        _assert_basic_state_unchanged(model, valid_bs)


def test_set_basic_state_derived_ps0_underflow_rejected_without_mutation() -> None:
    """Subnormal surface pressure whose area-weighted mean ps0 underflows to 0 must be rejected."""
    import ctypes

    tiny_subnormal = np.nextafter(0.0, 1.0)
    assert tiny_subnormal > 0.0 and np.isfinite(tiny_subnormal)

    with DryLBM(truncation=1, nlev=2, nlat=4, nlon=4) as model:
        valid_bs = make_zonal_basic_state(model.lat, model.lon, model.sigma)
        model.set_basic_state(**valid_bs)
        before = model.get_basic_state()
        x_spec = np.linspace(-1e-5, 1e-5, model.state_size, dtype=np.float64)
        y_before = model.apply_operator(x_spec)

        # Raw grid path (uniform and nonuniform): ps is strictly positive, but w * ps underflows to 0 -> derived ps0 == 0.
        tiny_ps = np.full((model.nlat, model.nlon), tiny_subnormal, dtype=np.float64)
        with pytest.raises(RuntimeError, match="derived ps0 must be finite and strictly positive"):
            model.set_basic_state(ps=tiny_ps, spectral_truncate=False)
        _assert_basic_state_unchanged(model, before)
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_before)

        tiny_ps_nonuniform = tiny_ps.copy()
        tiny_ps_nonuniform[:, ::2] = 2.0 * tiny_subnormal
        with pytest.raises(RuntimeError, match="derived ps0 must be finite and strictly positive"):
            model.set_basic_state(ps=tiny_ps_nonuniform, spectral_truncate=False)
        _assert_basic_state_unchanged(model, before)
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_before)

        # Direct C ABI openlbm_set_basic_state_grid_ex must also reject without mutating state.
        lib, handle = model._lib, model._require_handle()
        double_ptr = ctypes.POINTER(ctypes.c_double)
        ps_c = np.ascontiguousarray(tiny_ps_nonuniform, dtype=np.float64)
        rc = lib.openlbm_set_basic_state_grid_ex(
            handle, None, None, None, ps_c.ctypes.data_as(double_ptr), 0
        )
        assert rc == -1
        assert "derived ps0 must be finite and strictly positive" in (
            lib.openlbm_last_error(handle).decode("utf-8")
        )
        _assert_basic_state_unchanged(model, before)
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_before)

        # Resting-state path assigns the exact finite positive uniform ps0 directly
        # without weighted-grid mean underflow; all resting getters and operators stay finite.
        model.set_basic_state_rest(ps0=float(tiny_subnormal))
        rest_bs = model.get_basic_state()
        assert np.all(rest_bs["u"] == 0.0)
        assert np.all(rest_bs["v"] == 0.0)
        assert np.all(np.isfinite(rest_bs["T"]))
        assert np.all(np.isfinite(rest_bs["ps"]))
        np.testing.assert_array_equal(rest_bs["ps"], tiny_ps)

        y_rest = model.apply_operator(x_spec)
        assert np.all(np.isfinite(y_rest))
        grid_pert = model.state_spec_to_grid(x_spec)
        for key in ("u", "v", "vor", "div", "T", "ps"):
            assert np.all(np.isfinite(grid_pert[key]))

        model.truncate_basic_state()
        np.testing.assert_array_equal(model.get_basic_state()["ps"], tiny_ps)

        # Pa inverse conversion on resting path (ps0 = denorm_min):
        # representable perturbation equal to ps0 succeeds and round-trips exactly;
        # finite 1 Pa perturbation overflows ps'/ps0 and must be rejected.
        spec_rep_rest = model.state_grid_to_spec(ps=tiny_ps, ps_is_pa=True)
        assert np.all(np.isfinite(spec_rep_rest))
        rt_rest = model.state_spec_to_grid(spec_rep_rest)
        np.testing.assert_array_equal(rt_rest["ps"], tiny_ps)

        one_pa = np.ones((model.nlat, model.nlon), dtype=np.float64)
        with pytest.raises(RuntimeError, match="pressure ratio"):
            model.state_grid_to_spec(ps=one_pa, ps_is_pa=True)

        # Finite ratio (~1e308) whose spectral transform overflows must also be rejected (rest path).
        tiny_normal = 1e-310
        model.set_basic_state_rest(ps0=tiny_normal)
        overflow_transform_ps = np.full((model.nlat, model.nlon), 1e-2, dtype=np.float64)
        with pytest.raises(RuntimeError, match="transformed pressure spectral coefficients"):
            model.state_grid_to_spec(ps=overflow_transform_ps, ps_is_pa=True)

        # Same boundary on 3D grid path (ps = 1e-310 Pa):
        # representable perturbation succeeds with finite round-trip;
        # unrepresentable 1 Pa (ratio overflow) and 1e-2 Pa (transform overflow) are rejected.
        tiny_normal_ps = np.full((model.nlat, model.nlon), tiny_normal, dtype=np.float64)
        model.set_basic_state(ps=tiny_normal_ps, spectral_truncate=False)
        spec_rep_3d = model.state_grid_to_spec(ps=tiny_normal_ps, ps_is_pa=True)
        assert np.all(np.isfinite(spec_rep_3d))
        rt_3d = model.state_spec_to_grid(spec_rep_3d)
        assert np.all(np.isfinite(rt_3d["ps"]))
        np.testing.assert_allclose(rt_3d["ps"], tiny_normal_ps, rtol=1e-12, atol=0.0)

        with pytest.raises(RuntimeError, match="pressure ratio"):
            model.state_grid_to_spec(ps=one_pa, ps_is_pa=True)
        with pytest.raises(RuntimeError, match="transformed pressure spectral coefficients"):
            model.state_grid_to_spec(ps=overflow_transform_ps, ps_is_pa=True)


@pytest.mark.parametrize("field", ["u", "v", "T"])
@pytest.mark.parametrize("bad_val", NON_FINITE_FLOATS)
def test_set_basic_state_rejects_non_finite_3d_fields(field: str, bad_val: float) -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma)
        model.set_basic_state(**bs)
        before = model.get_basic_state()
        bs[field] = bs[field].copy()
        bs[field][0, 0, 0] = bad_val
        with pytest.raises(ValueError, match=_nonfinite_array_error(field)):
            model.set_basic_state(**bs)
        _assert_basic_state_unchanged(model, before)


@pytest.mark.parametrize("bad_ps0", NON_FINITE_FLOATS)
def test_set_basic_state_rest_rejects_non_finite_ps0(bad_ps0: float) -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        with pytest.raises(RuntimeError, match="ps0"):
            model.set_basic_state_rest(ps0=bad_ps0)


@pytest.mark.parametrize("bad_t", NON_FINITE_FLOATS)
def test_set_basic_state_rest_rejects_non_finite_T0(bad_t: float) -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        before = model.get_basic_state()
        with pytest.raises(ValueError, match=_nonfinite_array_error("T0_profile")):
            model.set_basic_state_rest(T0_profile=np.array([280.0, bad_t], dtype=np.float64))
        _assert_basic_state_unchanged(model, before)


@pytest.mark.parametrize("field", ["u", "v", "T", "ps", "T0_profile"])
@pytest.mark.parametrize("bad_value", NON_FINITE_FLOATS)
def test_native_basic_state_rejects_nonfinite_without_mutation(
    field: str, bad_value: float
) -> None:
    """The public C ABI must enforce the same invariant without the Python wrapper."""
    with DryLBM(truncation=4, nlev=2) as model:
        model.set_basic_state(**make_zonal_basic_state(model.lat, model.lon, model.sigma))
        before = model.get_basic_state()
        lib, handle = model._lib, model._require_handle()
        double_ptr = ctypes.POINTER(ctypes.c_double)
        if field == "T0_profile":
            profile = np.array([280.0, bad_value], dtype=np.float64)
            rc = lib.openlbm_set_basic_state_rest(handle, profile.ctypes.data_as(double_ptr), 1e5)
            expected = "set_basic_state_rest: T0_profile entries must be finite"
        else:
            fields = {key: value.copy(order="C") for key, value in before.items()}
            fields[field].flat[0] = bad_value
            rc = lib.openlbm_set_basic_state_grid(
                handle, *(fields[k].ctypes.data_as(double_ptr) for k in ("u", "v", "T", "ps"))
            )
            expected = (
                "set_basic_state_grid: ps must be finite and strictly positive"
                if field == "ps"
                else f"set_basic_state_grid: {field} contains non-finite value"
            )
        assert rc == -1
        assert lib.openlbm_last_error(handle).decode("utf-8") == expected
        _assert_basic_state_unchanged(model, before)


@pytest.mark.parametrize("sentinel_ps0", [0.0, -1.0])
def test_v01_compat_set_basic_state_rest_ps0_sentinel_uses_p_ref(sentinel_ps0: float) -> None:
    """v0.1 C header promises ps0 <= 0 uses cfg.p_ref."""
    lib = get_lib().lib
    cfg = OpenLBMConfig()
    lib.openlbm_default_config(ctypes.byref(cfg), 4, 2)
    handle = lib.openlbm_create(ctypes.byref(cfg))
    assert handle
    try:
        rc = lib.openlbm_set_basic_state_rest(handle, None, sentinel_ps0)
        assert rc == 0, f"Expected rc == 0 for ps0={sentinel_ps0!r}"
    finally:
        lib.openlbm_destroy(handle)

    with DryLBM(truncation=4, nlev=2) as model:
        model.set_basic_state_rest(ps0=sentinel_ps0)
        bs = model.get_basic_state()
        np.testing.assert_allclose(bs["ps"], 100000.0)


def test_from_netcdf_rejects_zero_surface_pressure(tmp_path: Path) -> None:
    """Proof scenario 3: NetCDF basic state with ps=0.0 fails during set_basic_state."""
    with DryLBM(truncation=4, nlev=2) as ref:
        bs = make_zonal_basic_state(ref.lat, ref.lon, ref.sigma)
        bs["ps"] = np.zeros_like(bs["ps"])
        nc_path = tmp_path / "bad_ps_zero.nc"
        write_netcdf(nc_path, bs, sigma=ref.sigma, lat=ref.lat, lon=ref.lon)

    with pytest.raises(RuntimeError, match="ps"):
        DryLBM.from_netcdf(nc_path, truncation=4)


# ---------------------------------------------------------------------------
# 5. CLI validation for --tol and --dt (Proof scenarios 1 & 2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_tol", ["nan", "inf", "-inf", "0", "-1e-6"])
def test_cli_solve_rejects_invalid_tol(tmp_path: Path, bad_tol: str) -> None:
    cli = resolve_openlbm_cli()

    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        forcing_nc = tmp_path / "forcing.nc"
        out_nc = tmp_path / "out.nc"
        write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=model.sigma, lat=model.lat, lon=model.lon)

    tol_args = [f"--tol={bad_tol}"] if bad_tol.startswith("-") else ["--tol", bad_tol]
    proc = subprocess.run(
        [
            *cli,
            "solve",
            "-T",
            "4",
            "-L",
            "2",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_nc),
            *tol_args,
            "--max-iter",
            "5",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0, f"Expected non-zero exit for --tol {bad_tol}, got 0: {proc.stdout}"
    assert "finite positive" in proc.stderr.lower()
    assert not out_nc.exists(), "Output file must not be written when --tol is invalid"


@pytest.mark.parametrize("bad_dt", ["nan", "inf", "-inf", "0", "-60"])
def test_cli_integrate_rejects_invalid_dt(tmp_path: Path, bad_dt: str) -> None:
    cli = resolve_openlbm_cli()

    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        forcing_nc = tmp_path / "forcing.nc"
        out_nc = tmp_path / "out.nc"
        write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=model.sigma, lat=model.lat, lon=model.lon)

    dt_args = [f"--dt={bad_dt}"] if bad_dt.startswith("-") else ["--dt", bad_dt]
    proc = subprocess.run(
        [
            *cli,
            "integrate",
            "-T",
            "4",
            "-L",
            "2",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_nc),
            *dt_args,
            "--nsteps",
            "2",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0, f"Expected non-zero exit for --dt {bad_dt}, got 0: {proc.stdout}"
    assert "finite positive" in proc.stderr.lower()
    assert not out_nc.exists(), "Output file must not be written when --dt is invalid"


# ---------------------------------------------------------------------------
# 6. Signed 32-bit integer validation for solver and integrator parameters
# ---------------------------------------------------------------------------

INVALID_C_INT_PARAMS = [2**31, 2**32, 2**32 + 1, -1, True, False, 1.5]
INVALID_POSITIVE_C_INT_PARAMS = [*INVALID_C_INT_PARAMS, 0]
INVALID_CLI_POSITIVE_INTS = ["2147483648", "4294967296", "4294967297", "-1", "0"]
INVALID_CLI_NONNEG_INTS = ["2147483648", "4294967296", "4294967297", "-1"]


@pytest.mark.parametrize("param", ["max_iter", "restart"])
@pytest.mark.parametrize("bad_val", INVALID_POSITIVE_C_INT_PARAMS)
def test_solve_steady_rejects_invalid_int_params(param: str, bad_val: object) -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        f_spec[0] = 1e-6
        with pytest.raises(ValueError, match=param):
            model.solve_steady_spec(f_spec, **{param: bad_val})

        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        with pytest.raises(ValueError, match=param):
            model.solve_steady(forcing_T=Q, **{param: bad_val})


@pytest.mark.parametrize("bad_val", INVALID_C_INT_PARAMS)
def test_integrate_rejects_invalid_nsteps(bad_val: object) -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        f_spec[0] = 1e-6
        with pytest.raises(ValueError, match="nsteps"):
            model.integrate_spec(f_spec=f_spec, dt=600.0, nsteps=bad_val)

        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        with pytest.raises(ValueError, match="nsteps"):
            model.integrate(forcing_T=Q, dt=600.0, nsteps=bad_val)


def test_integrate_grid_allows_zero_nsteps() -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        res = model.integrate(forcing_T=Q, dt=600.0, nsteps=0)
        assert res["info"].iterations == 0
        assert np.all(res["T"] == 0.0)


@pytest.mark.parametrize("flag", ["--max-iter", "--restart"])
@pytest.mark.parametrize("bad_val", INVALID_CLI_POSITIVE_INTS)
def test_cli_solve_rejects_invalid_int_params(tmp_path: Path, flag: str, bad_val: str) -> None:
    cli_cmd = resolve_openlbm_cli()

    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        forcing_nc = tmp_path / "forcing.nc"
        out_nc = tmp_path / "out.nc"
        write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=model.sigma, lat=model.lat, lon=model.lon)

    flag_args = [f"{flag}={bad_val}"] if bad_val.startswith("-") else [flag, bad_val]
    proc = subprocess.run(
        [
            *cli_cmd,
            "solve",
            "-T",
            "4",
            "-L",
            "2",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_nc),
            *flag_args,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0, (
        f"Expected non-zero exit for {flag} {bad_val}, got 0: {proc.stdout}"
    )
    assert "integer in" in proc.stderr.lower()
    assert not out_nc.exists(), f"Output file must not be written when {flag} is invalid"


@pytest.mark.parametrize("bad_val", INVALID_CLI_NONNEG_INTS)
def test_cli_integrate_rejects_invalid_nsteps(tmp_path: Path, bad_val: str) -> None:
    cli_cmd = resolve_openlbm_cli()

    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        forcing_nc = tmp_path / "forcing.nc"
        out_nc = tmp_path / "out.nc"
        write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=model.sigma, lat=model.lat, lon=model.lon)

    flag_args = [f"--nsteps={bad_val}"] if bad_val.startswith("-") else ["--nsteps", bad_val]
    proc = subprocess.run(
        [
            *cli_cmd,
            "integrate",
            "-T",
            "4",
            "-L",
            "2",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_nc),
            "--dt",
            "600",
            *flag_args,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0, (
        f"Expected non-zero exit for --nsteps {bad_val}, got 0: {proc.stdout}"
    )
    assert "integer in" in proc.stderr.lower()
    assert not out_nc.exists(), "Output file must not be written when --nsteps is invalid"


# ---------------------------------------------------------------------------
# 7. NetCDF4 & xarray coordinate and field dimensionality validation
# ---------------------------------------------------------------------------


def _write_malformed_nc(path: Path, kind: str) -> Path:
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(str(path), "w", format="NETCDF4") as ds:
        if kind == "0d_sigma":
            v = ds.createVariable("sigma", "f8", ())
            v[:] = 0.5
        elif kind == "2d_sigma":
            ds.createDimension("a", 2)
            ds.createDimension("b", 2)
            v = ds.createVariable("sigma", "f8", ("a", "b"))
            v[:] = np.array([[0.9, 0.7], [0.5, 0.3]])
        elif kind == "0d_lat":
            v = ds.createVariable("lat", "f8", ())
            v[:] = 0.0
        elif kind == "2d_lon":
            ds.createDimension("a", 2)
            ds.createDimension("b", 2)
            v = ds.createVariable("lon", "f8", ("a", "b"))
            v[:] = np.zeros((2, 2))
        elif kind == "1d_u_no_coords":
            ds.createDimension("x", 4)
            v = ds.createVariable("u", "f8", ("x",))
            v[:] = np.ones(4)
        elif kind == "1d_forcing_T":
            ds.createDimension("x", 4)
            v = ds.createVariable("forcing_T", "f8", ("x",))
            v[:] = np.ones(4)
        else:
            raise AssertionError(f"Unknown malformed kind: {kind}")
    return path


@pytest.mark.parametrize("kind", ["0d_sigma", "2d_sigma", "0d_lat", "2d_lon"])
def test_read_netcdf_and_from_netcdf_reject_non_1d_coords(tmp_path: Path, kind: str) -> None:
    from openlbm.io import read_netcdf

    nc_path = _write_malformed_nc(tmp_path / f"bad_{kind}.nc", kind)
    with pytest.raises(ValueError, match="must be 1D"):
        read_netcdf(nc_path)
    with pytest.raises(ValueError, match="must be 1D"):
        DryLBM.from_netcdf(nc_path)


def test_from_netcdf_rejects_1d_field_without_lat_lon(tmp_path: Path) -> None:
    nc_path = _write_malformed_nc(tmp_path / "bad_1d_u.nc", "1d_u_no_coords")
    with pytest.raises(ValueError, match="must be 2D or 3D"):
        DryLBM.from_netcdf(nc_path)


@pytest.mark.parametrize("kind", ["0d_sigma", "2d_sigma", "1d_forcing_T"])
def test_read_forcing_rejects_malformed_netcdf(tmp_path: Path, kind: str) -> None:
    nc_path = _write_malformed_nc(tmp_path / f"bad_forcing_{kind}.nc", kind)
    with DryLBM(truncation=5, nlev=2) as model:
        with pytest.raises(ValueError):
            model.read_forcing(nc_path)


def test_model_direct_io_dict_and_orient_fields_validate_ranks() -> None:
    with pytest.raises(ValueError, match="Coordinate 'sigma' must be 1D"):
        DryLBM._from_io_dict({"fields": {}, "sigma": np.array(0.5)})

    with pytest.raises(ValueError, match="Coordinate 'sigma' must be 1D"):
        DryLBM._from_io_dict({"fields": {}, "sigma": np.zeros((2, 2))})

    with pytest.raises(ValueError, match="Coordinate 'lat' must be 1D"):
        DryLBM._from_io_dict({"fields": {}, "lat": np.zeros((2, 2))})

    with pytest.raises(ValueError, match="Coordinate 'lon' must be 1D"):
        DryLBM._from_io_dict({"fields": {}, "lon": np.array(0.0)})

    with pytest.raises(ValueError, match="Field 'u' must be 2D or 3D"):
        DryLBM._from_io_dict({"fields": {"u": np.ones(4)}})

    with DryLBM(truncation=4, nlev=2) as model:
        with pytest.raises(ValueError, match="Coordinate 'sigma' must be 1D"):
            model.orient_fields({"fields": {}, "sigma": np.array(0.5)})
        with pytest.raises(ValueError, match="Coordinate 'lat' must be 1D"):
            model.orient_fields({"fields": {}, "lat": np.zeros((2, 2))})


def test_from_xarray_rejects_non_1d_coords() -> None:
    xr = pytest.importorskip("xarray")
    from openlbm.io import from_xarray

    ds_0d_sigma = xr.Dataset(coords={"sigma": 0.5})
    with pytest.raises(ValueError, match="Coordinate 'sigma' must be 1D"):
        from_xarray(ds_0d_sigma)
    with pytest.raises(ValueError, match="Coordinate 'sigma' must be 1D"):
        DryLBM.from_xarray(ds_0d_sigma)

    ds_2d_sigma = xr.Dataset(coords={"sigma": (("a", "b"), np.array([[0.9, 0.7], [0.5, 0.3]]))})
    with pytest.raises(ValueError, match="Coordinate 'sigma' must be 1D"):
        from_xarray(ds_2d_sigma)
    with pytest.raises(ValueError, match="Coordinate 'sigma' must be 1D"):
        DryLBM.from_xarray(ds_2d_sigma)

    ds_2d_lat = xr.Dataset(coords={"lat": (("a", "b"), np.zeros((2, 2)))})
    with pytest.raises(ValueError, match="Coordinate 'lat' must be 1D"):
        from_xarray(ds_2d_lat)


def test_from_netcdf_allows_auxiliary_1d_variable_alongside_valid_fields(tmp_path: Path) -> None:
    netCDF4 = pytest.importorskip("netCDF4")
    nc_path = tmp_path / "with_aux_1d.nc"
    with DryLBM(truncation=4, nlev=2) as ref:
        bs = make_zonal_basic_state(ref.lat, ref.lon, ref.sigma)
        with netCDF4.Dataset(str(nc_path), "w", format="NETCDF4") as ds:
            ds.createDimension("sigma", ref.nlev)
            ds.createDimension("lat", ref.nlat)
            ds.createDimension("lon", ref.nlon)
            ds.createDimension("bnds", 2)
            aux = ds.createVariable("sigma_bnds_1d", "f8", ("bnds",))
            aux[:] = [0.0, 1.0]
            for name in ("u", "v", "T"):
                v = ds.createVariable(name, "f8", ("sigma", "lat", "lon"))
                v[:] = bs[name]
            v_ps = ds.createVariable("ps", "f8", ("lat", "lon"))
            v_ps[:] = bs["ps"]

    with DryLBM.from_netcdf(nc_path, truncation=4) as loaded:
        assert loaded.nlev == ref.nlev
        assert loaded.nlat == ref.nlat
        assert loaded.nlon == ref.nlon
        np.testing.assert_allclose(loaded.get_basic_state()["T"], bs["T"])


def test_from_netcdf_and_io_dict_prefer_model_fields_over_preceding_auxiliary_arrays(
    tmp_path: Path,
) -> None:
    netCDF4 = pytest.importorskip("netCDF4")
    nc_path = tmp_path / "with_preceding_aux_2d.nc"
    with DryLBM(truncation=4, nlev=2) as ref:
        bs = make_zonal_basic_state(ref.lat, ref.lon, ref.sigma)
        # Auxiliary arrays with different shapes appearing before model fields
        # and with sigma/lat/lon coordinate variables omitted.
        with netCDF4.Dataset(str(nc_path), "w", format="NETCDF4") as ds:
            ds.createDimension("aux_k", 7)
            ds.createDimension("aux_y", 3)
            ds.createDimension("aux_x", 5)
            ds.createDimension("sigma", ref.nlev)
            ds.createDimension("lat", ref.nlat)
            ds.createDimension("lon", ref.nlon)
            aux_2d = ds.createVariable("sigma_bnds", "f8", ("aux_y", "aux_x"))
            aux_2d[:] = np.zeros((3, 5))
            aux_3d = ds.createVariable("aux_3d", "f8", ("aux_k", "aux_y", "aux_x"))
            aux_3d[:] = np.zeros((7, 3, 5))
            for name in ("u", "v", "T"):
                v = ds.createVariable(name, "f8", ("sigma", "lat", "lon"))
                v[:] = bs[name]
            v_ps = ds.createVariable("ps", "f8", ("lat", "lon"))
            v_ps[:] = bs["ps"]

        with DryLBM.from_netcdf(nc_path, truncation=4) as loaded:
            assert loaded.nlev == ref.nlev
            assert loaded.nlat == ref.nlat
            assert loaded.nlon == ref.nlon
            np.testing.assert_allclose(loaded.get_basic_state()["T"], bs["T"])

        # Also verify DryLBM._from_io_dict directly with a preceding 2D auxiliary array
        data = {
            "fields": {
                "sigma_bnds": np.zeros((3, 5)),
                "u": bs["u"],
                "v": bs["v"],
                "T": bs["T"],
                "ps": bs["ps"],
            },
            "sigma": None,
            "lat": None,
            "lon": None,
        }
        with DryLBM._from_io_dict(data, truncation=4) as loaded_direct:
            assert loaded_direct.nlev == ref.nlev
            assert loaded_direct.nlat == ref.nlat
            assert loaded_direct.nlon == ref.nlon
            np.testing.assert_allclose(loaded_direct.get_basic_state()["T"], bs["T"])


@pytest.mark.parametrize(
    ("kind", "mode"),
    [
        ("0d_sigma", "basic_state"),
        ("2d_sigma", "basic_state"),
        ("1d_u_no_coords", "basic_state"),
        ("0d_sigma", "forcing"),
    ],
)
def test_cli_solve_handles_malformed_netcdf_cleanly(tmp_path: Path, kind: str, mode: str) -> None:
    cli = resolve_openlbm_cli()

    bad_nc = _write_malformed_nc(tmp_path / f"cli_bad_{mode}_{kind}.nc", kind)
    out_nc = tmp_path / "out.nc"

    if mode == "basic_state":
        cmd = [
            *cli,
            "solve",
            "--basic-state",
            str(bad_nc),
            "--forcing",
            str(bad_nc),
            "--output",
            str(out_nc),
        ]
    else:
        cmd = [
            *cli,
            "solve",
            "-T",
            "5",
            "-L",
            "2",
            "--forcing",
            str(bad_nc),
            "--output",
            str(out_nc),
        ]

    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert proc.returncode == 1, (
        f"Expected exit code 1 for {mode}/{kind}, got {proc.returncode}: "
        f"stdout={proc.stdout!r}, stderr={proc.stderr!r}"
    )
    assert "openlbm: error:" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not out_nc.exists()


# ---------------------------------------------------------------------------
# 8. Standardized enum parsing and DryLBM / SolveInfo __repr__
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_val", ["unknown", "", "   ", True, False, np.bool_(True), -1, 99, 1.5, None]
)
def test_solver_and_residual_norm_reject_invalid_and_bool_values(bad_val: object) -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        f_spec[0] = 1e-6
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)

        with pytest.raises(ValueError, match="gmres") as exc_spec:
            model.solve_steady_spec(f_spec, solver=bad_val)  # type: ignore[arg-type]
        assert "bicgstab" in str(exc_spec.value)

        with pytest.raises(ValueError, match="gmres") as exc_grid:
            model.solve_steady(forcing_T=Q, solver=bad_val)  # type: ignore[arg-type]
        assert "bicgstab" in str(exc_grid.value)

        with pytest.raises(ValueError, match="energy_scaled") as exc_norm_spec:
            model.solve_steady_spec(f_spec, residual_norm=bad_val)  # type: ignore[arg-type]
        assert "unscaled" in str(exc_norm_spec.value)

        with pytest.raises(ValueError, match="energy_scaled") as exc_norm_grid:
            model.solve_steady(forcing_T=Q, residual_norm=bad_val)  # type: ignore[arg-type]
        assert "unscaled" in str(exc_norm_grid.value)


@pytest.mark.parametrize(
    "bad_val", ["unknown", "", "   ", True, False, np.bool_(True), -1, 99, 1.5, None]
)
def test_scheme_rejects_invalid_and_bool_values(bad_val: object) -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)

        with pytest.raises(ValueError, match="semi_implicit") as exc_spec:
            model.integrate_spec(f_spec=f_spec, dt=600.0, nsteps=1, scheme=bad_val)  # type: ignore[arg-type]
        assert "rk4" in str(exc_spec.value)

        with pytest.raises(ValueError, match="semi_implicit") as exc_grid:
            model.integrate(forcing_T=Q, dt=600.0, nsteps=1, scheme=bad_val)  # type: ignore[arg-type]
        assert "rk4" in str(exc_grid.value)


@pytest.mark.parametrize(
    "bad_val", ["unknown", "", "   ", True, False, np.bool_(True), -1, 99, 1.5, None]
)
def test_vertical_scheme_rejects_invalid_and_lists_valid_choices(bad_val: object) -> None:
    with pytest.raises(ValueError, match="vertical_scheme") as exc_info:
        DryLBM(truncation=4, nlev=2, vertical_scheme=bad_val)  # type: ignore[arg-type]
    msg = str(exc_info.value)
    assert "simmons_burridge" in msg
    assert "legacy_midpoint" in msg
    assert "arakawa_suarez" in msg


def test_enum_parsers_accept_whitespace_padded_strings_and_np_integers() -> None:
    with DryLBM(truncation=4, nlev=2, vertical_scheme="  simmons_burridge  ") as model:
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        f_spec[0] = 1e-6
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)

        _, info_spec = model.solve_steady_spec(
            f_spec,
            max_iter=5,
            solver="  gmres  ",
            residual_norm="  unscaled  ",
        )
        assert info_spec.residual_norm == "unscaled"

        res_grid = model.solve_steady(
            forcing_T=Q,
            max_iter=5,
            solver=np.int64(int(SolverType.BICGSTAB)),  # type: ignore[arg-type]
            residual_norm=np.int64(1),  # type: ignore[arg-type]
        )
        assert res_grid["info"].residual_norm == "unscaled"

        _, info_int_spec = model.integrate_spec(f_spec=f_spec, dt=600.0, nsteps=1, scheme="  rk4  ")
        assert info_int_spec.iterations == 1

        res_int_grid = model.integrate(
            forcing_T=Q,
            dt=600.0,
            nsteps=1,
            scheme=np.int64(int(TimeScheme.SEMI_IMPLICIT)),  # type: ignore[arg-type]
        )
        assert res_int_grid["info"].iterations == 1


def test_drylbm_repr_open_closed_and_partial() -> None:
    model = DryLBM(
        truncation=4,
        nlev=2,
        vertical_scheme="arakawa_suarez",
        hdiff_momentum_mode="legacy",
    )
    try:
        open_repr = repr(model)
        assert open_repr == (
            "DryLBM(truncation=4, nlev=2, vertical_scheme='arakawa_suarez', "
            "hdiff_momentum_mode='legacy', closed=False)"
        )
    finally:
        model.close()

    closed_repr = repr(model)
    assert closed_repr == (
        "DryLBM(truncation=4, nlev=2, vertical_scheme='arakawa_suarez', "
        "hdiff_momentum_mode='legacy', closed=True)"
    )

    partial = DryLBM.__new__(DryLBM)
    partial_repr = repr(partial)
    assert partial_repr == (
        "DryLBM(truncation=None, nlev=None, vertical_scheme=None, "
        "hdiff_momentum_mode=None, closed=True)"
    )


def test_solve_info_repr_omits_none_fields() -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        f_spec[0] = 1e-6

        res_int = model.integrate(forcing_T=Q, dt=600.0, nsteps=1)
        int_repr = repr(res_int["info"])
        assert int_repr.startswith("SolveInfo(")
        assert "iterations=1" in int_repr
        assert "=None" not in int_repr
        assert "vor_rel_residual" not in int_repr
        assert "residual_norm" not in int_repr

        _, info_int_spec = model.integrate_spec(f_spec=f_spec, dt=600.0, nsteps=1)
        int_spec_repr = repr(info_int_spec)
        assert int_spec_repr.startswith("SolveInfo(")
        assert "=None" not in int_spec_repr

        res_steady = model.solve_steady(forcing_T=Q, max_iter=10)
        steady_repr = repr(res_steady["info"])
        assert steady_repr.startswith("SolveInfo(")
        assert "=None" not in steady_repr
        assert "residual_norm='energy_scaled'" in steady_repr


@pytest.mark.parametrize("bad_solver", [-1, 4])
def test_c_api_steady_solvers_reject_invalid_solver_type(bad_solver: int) -> None:
    lib = get_lib().lib
    with DryLBM(truncation=4, nlev=2) as model:
        h = model._handle
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        x_spec = np.zeros(model.state_size, dtype=np.float64)
        f_ptr = f_spec.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        x_ptr = x_spec.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        info = OpenLBMSolveInfo()
        diag = OpenLBMResidualDiagnostics()

        def _assert_err() -> None:
            raw = lib.openlbm_last_error(h)
            msg = raw.decode("utf-8", errors="replace") if raw else ""
            assert "OPENLBM_SOLVER_GMRES" in msg
            assert "OPENLBM_SOLVER_BICGSTAB" in msg
            assert "OPENLBM_SOLVER_GMRES_LOWMEM" in msg
            assert "OPENLBM_SOLVER_GCRODR" in msg

        assert (
            lib.openlbm_solve_steady_spec(
                h, f_ptr, x_ptr, 1e-6, 10, 5, bad_solver, ctypes.byref(info)
            )
            == -1
        )
        _assert_err()

        info_ex = OpenLBMSolveInfoEx(struct_size=ctypes.sizeof(OpenLBMSolveInfoEx))
        assert (
            lib.openlbm_solve_steady_spec_ex(
                h, f_ptr, x_ptr, 1e-6, 10, 5, bad_solver, ctypes.byref(info_ex)
            )
            == -1
        )
        _assert_err()

        info_ex = OpenLBMSolveInfoEx(struct_size=ctypes.sizeof(OpenLBMSolveInfoEx))
        assert (
            lib.openlbm_solve_steady_spec_with_norm(
                h, f_ptr, x_ptr, 1e-6, 10, 5, bad_solver, 0, ctypes.byref(info_ex)
            )
            == -1
        )
        _assert_err()

        assert (
            lib.openlbm_solve_steady_grid(
                h,
                None,
                None,
                None,
                None,
                1,
                1e-6,
                10,
                5,
                bad_solver,
                None,
                None,
                None,
                None,
                None,
                None,
                ctypes.byref(info),
            )
            == -1
        )
        _assert_err()

        info_ex = OpenLBMSolveInfoEx(struct_size=ctypes.sizeof(OpenLBMSolveInfoEx))
        assert (
            lib.openlbm_solve_steady_grid_ex(
                h,
                None,
                None,
                None,
                None,
                1,
                1e-6,
                10,
                5,
                bad_solver,
                None,
                None,
                None,
                None,
                None,
                None,
                ctypes.byref(info_ex),
            )
            == -1
        )
        _assert_err()

        info_ex = OpenLBMSolveInfoEx(struct_size=ctypes.sizeof(OpenLBMSolveInfoEx))
        assert (
            lib.openlbm_solve_steady_grid_with_norm(
                h,
                None,
                None,
                None,
                None,
                1,
                1e-6,
                10,
                5,
                bad_solver,
                0,
                None,
                None,
                None,
                None,
                None,
                None,
                ctypes.byref(info_ex),
                ctypes.byref(diag),
            )
            == -1
        )
        _assert_err()


@pytest.mark.parametrize("nsteps", [0, 1])
@pytest.mark.parametrize("bad_scheme", [-1, 2])
def test_c_api_integrators_reject_invalid_scheme(nsteps: int, bad_scheme: int) -> None:
    lib = get_lib().lib
    with DryLBM(truncation=4, nlev=2) as model:
        h = model._handle
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        x_out = np.zeros(model.state_size, dtype=np.float64)
        f_ptr = f_spec.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        x_ptr = x_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        info = OpenLBMSolveInfo()

        def _assert_err() -> None:
            raw = lib.openlbm_last_error(h)
            msg = raw.decode("utf-8", errors="replace") if raw else ""
            assert "OPENLBM_SCHEME_SEMI_IMPLICIT" in msg
            assert "OPENLBM_SCHEME_RK4" in msg

        assert (
            lib.openlbm_integrate_spec(
                h, None, f_ptr, 1800.0, nsteps, bad_scheme, x_ptr, ctypes.byref(info)
            )
            == -1
        )
        _assert_err()

        info_ex = OpenLBMSolveInfoEx(struct_size=ctypes.sizeof(OpenLBMSolveInfoEx))
        assert (
            lib.openlbm_integrate_spec_ex(
                h, None, f_ptr, 1800.0, nsteps, bad_scheme, x_ptr, ctypes.byref(info_ex)
            )
            == -1
        )
        _assert_err()

        assert (
            lib.openlbm_integrate_grid(
                h,
                None,
                None,
                None,
                None,
                1,
                1800.0,
                nsteps,
                bad_scheme,
                None,
                None,
                None,
                None,
                None,
                None,
                ctypes.byref(info),
            )
            == -1
        )
        _assert_err()

        info_ex = OpenLBMSolveInfoEx(struct_size=ctypes.sizeof(OpenLBMSolveInfoEx))
        assert (
            lib.openlbm_integrate_grid_ex(
                h,
                None,
                None,
                None,
                None,
                1,
                1800.0,
                nsteps,
                bad_scheme,
                None,
                None,
                None,
                None,
                None,
                None,
                ctypes.byref(info_ex),
            )
            == -1
        )
        _assert_err()
