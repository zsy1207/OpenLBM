"""Physics and numerical tests for OpenLBM dry linearized primitive equations.

Covers:
1. Strict linearity: L(a*x + b*y) = a*L(x) + b*L(y) for both resting and 3D/zonal basic states.
2. Steady-state solver convergence (GMRES and BiCGSTAB) and residual ||L(x) + f|| / ||f||.
3. Time-integration stability (semi-implicit & RK4) and asymptotic convergence toward steady state.
4. Classic Gill-type (1980) Matsuno-Gill tropical diabatic heating response:
   - Low-level convergence & upper-level divergence over the heating maximum (baroclinic overturning)
   - Surface pressure low near/west of the heating maximum
   - Equatorial easterlies east of heating (Kelvin wave) and westerlies west of heating (Rossby gyres)
   - Symmetric off-equatorial upper-level anticyclonic / lower-level cyclonic Rossby gyres
"""

from __future__ import annotations

import ctypes
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from conftest import (
    make_3d_basic_state,
    make_gill_heating,
    make_zonal_basic_state,
    run_rlimit_as_subprocess,
)
from openlbm import DryLBM, HdiffMomentumMode, SolverType, TimeScheme, VerticalScheme
from openlbm.core import OpenLBMConfig, OpenLBMConfigV2, OpenLBMSolveInfo, get_lib


@pytest.mark.parametrize("use_zonal_jet", [False, True])
def test_operator_strict_linearity(use_zonal_jet: bool) -> None:
    rng = np.random.default_rng(42 + int(use_zonal_jet))
    with DryLBM(truncation=21, nlev=10) as model:
        if use_zonal_jet:
            bs = make_zonal_basic_state(model.lat, model.lon, model.sigma)
            model.set_basic_state(**bs)
        else:
            model.set_basic_state_rest()

        # Construct two independent, reasonably scaled spectral states
        x = rng.standard_normal(model.state_size) * 1e-5
        y = rng.standard_normal(model.state_size) * 1e-5
        a, b = 2.37, -1.61

        Lx = model.apply_operator(x)
        Ly = model.apply_operator(y)
        Lab = model.apply_operator(a * x + b * y)

        expected = a * Lx + b * Ly
        rel_err = float(np.linalg.norm(Lab - expected) / np.linalg.norm(expected))
        assert rel_err < 1e-11, f"Operator linearity violated: rel_err={rel_err:.3e}"

        # L(0) == 0
        L0 = model.apply_operator(np.zeros(model.state_size, dtype=np.float64))
        assert float(np.linalg.norm(L0)) == 0.0


@pytest.mark.parametrize("solver", [SolverType.GMRES, SolverType.BICGSTAB])
def test_steady_solver_residual_rest_basic_state(solver: SolverType) -> None:
    with DryLBM(truncation=21, nlev=20) as model:
        model.set_basic_state_rest()
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=2.0)

        f_spec = model.state_grid_to_spec(T=Q)
        x_spec, info = model.solve_steady_spec(
            f_spec, tol=1e-7, max_iter=300, restart=40, solver=solver
        )

        assert info.converged, f"{solver.name} did not converge: {info}"
        assert info.rel_residual < 1e-6, f"Reported residual too high: {info.rel_residual:.3e}"

        # Independently verify residual using direct operator application ||L(x) + f|| / ||f||
        res = model.apply_operator(x_spec) + f_spec
        true_rel_res = float(np.linalg.norm(res) / np.linalg.norm(f_spec))
        assert true_rel_res < 1e-6, f"Independent residual check failed: {true_rel_res:.3e}"


def _steady_residual_norms(
    model: DryLBM, x: np.ndarray, forcing: np.ndarray, residual_norm: str
) -> tuple[float, float]:
    """Recompute physical residuals with hypot to avoid squaring extreme amplitudes."""
    residual = model.apply_operator(x) + forcing
    if residual_norm == "energy_scaled":
        weights = _build_equation_scale_weights(model)
        residual = weights * residual
        forcing = weights * forcing
    absolute = math.hypot(*residual)
    return absolute, absolute / math.hypot(*forcing)


@pytest.mark.parametrize("solver", [SolverType.GMRES, SolverType.BICGSTAB])
@pytest.mark.parametrize("residual_norm", ["energy_scaled", "unscaled"])
@pytest.mark.parametrize("amplitude", [1e-310, 1e-200, 1.6e-162, 1e180])
def test_extreme_finite_forcing_norm(
    solver: SolverType, residual_norm: str, amplitude: float
) -> None:
    """At 1e-310 even the reciprocal norm overflows, while the solution is representable."""
    with DryLBM(3, 2, newtonian_T=np.full(2, 1e-5)) as m:
        f = np.zeros(m.state_size)
        index = 2 * m.nlev * m.nmodes  # uniform temperature, pure Newtonian damping
        f[index] = amplitude
        x, info = m.solve_steady_spec(f, solver=solver, residual_norm=residual_norm)
        assert info.residual_norm == residual_norm
        assert info.converged and info.pinned_converged and info.iterations > 0
        assert x[index] == pytest.approx(amplitude / 1e-5, rel=1e-12, abs=0)
        absolute, relative = _steady_residual_norms(m, x, f, residual_norm)
        assert relative < 1e-12
        assert info.abs_residual == pytest.approx(absolute, rel=1e-12, abs=0)
        assert info.rel_residual == pytest.approx(relative, rel=1e-12, abs=0)


@pytest.mark.parametrize("residual_norm", ["energy_scaled", "unscaled"])
def test_gmres_reuses_final_residual(residual_norm: str) -> None:
    """A one-column solve needs one Arnoldi product and one true residual."""
    with DryLBM(7, 5) as model:
        forcing = model.state_grid_to_spec(T=make_gill_heating(model.lat, model.lon, model.sigma))
        x, info = model.solve_steady_spec(forcing, tol=1e-9, residual_norm=residual_norm)
        assert info.residual_norm == residual_norm
        assert info.converged and info.pinned_converged
        assert info.iterations == 1 and info.matvecs == 2
        absolute, relative = _steady_residual_norms(model, x, forcing, residual_norm)
        assert relative <= 1e-9
        assert info.abs_residual == pytest.approx(absolute, rel=1e-12, abs=0)
        assert info.rel_residual == pytest.approx(relative, rel=1e-12, abs=0)


@pytest.mark.parametrize(("u_jet_ms", "tol"), [(0.25, 1e-2), (5.0, 1e-1)])
def test_bicgstab_zonal_jet_vorticity_forcing_matches_gmres(u_jet_ms: float, tol: float) -> None:
    """Regression test for BiCGSTAB half-step residual check failure under zonal-jet vorticity forcing."""
    with DryLBM(truncation=10, nlev=5) as model:
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=u_jet_ms)
        model.set_basic_state(**bs)
        lat_rad = np.deg2rad(model.lat)
        lon_rad = np.deg2rad(model.lon)
        vor_forcing = np.ascontiguousarray(
            1e-10
            * np.sin(np.pi * model.sigma)[:, None, None]
            * np.sin(2.0 * lat_rad)[None, :, None]
            * np.cos(lon_rad)[None, None, :],
            dtype=np.float64,
        )

        ref = model.solve_steady(
            forcing_vor=vor_forcing, tol=1e-8, max_iter=200, solver=SolverType.GMRES
        )
        assert ref["info"].converged, f"GMRES reference did not converge: {ref['info']}"

        max_iter = 50
        # Use residual_norm="unscaled" so the scaled half-step check triggers before
        # the unscaled true residual passes, exercising the failed-half-step path.
        res = model.solve_steady(
            forcing_vor=vor_forcing,
            tol=tol,
            max_iter=max_iter,
            solver=SolverType.BICGSTAB,
            residual_norm="unscaled",
        )
        info = res["info"]
        assert info.converged, f"BiCGSTAB did not converge: {info}"
        assert info.iterations <= max_iter, (
            f"Reported iterations exceeded max_iter: {info.iterations} > {max_iter}"
        )
        assert info.rel_residual <= tol, (
            f"Reported residual exceeded tol: {info.rel_residual:.3e} > {tol:.3e}"
        )

        u_rel_err = float(np.linalg.norm(res["u"] - ref["u"]) / np.linalg.norm(ref["u"]))
        assert u_rel_err < 1e-3, (
            f"BiCGSTAB zonal wind diverged from GMRES reference: {u_rel_err:.3e}"
        )


def test_bicgstab_max_iter_caps_reported_iterations() -> None:
    """Exhausting max_iter in BiCGSTAB must report iterations <= max_iter."""
    with DryLBM(truncation=10, nlev=5) as model:
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=20.0)
        model.set_basic_state(**bs)
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=2.0)

        max_iter = 2
        res = model.solve_steady(
            forcing_T=Q, tol=1e-12, max_iter=max_iter, solver=SolverType.BICGSTAB
        )
        info = res["info"]
        assert not info.converged, f"Expected non-convergence with max_iter={max_iter}: {info}"
        assert info.iterations == max_iter, (
            f"Expected iterations == {max_iter}, got {info.iterations}"
        )


def test_steady_solver_with_zonal_jet_basic_state() -> None:
    with DryLBM(truncation=21, nlev=20) as model:
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=20.0)
        model.set_basic_state(**bs)
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.5)

        f_spec = model.state_grid_to_spec(T=Q)
        x_spec, info = model.solve_steady_spec(
            f_spec, tol=1e-6, max_iter=400, restart=50, solver=SolverType.GMRES
        )

        assert info.converged, f"GMRES with zonal jet did not converge: {info}"
        res = model.apply_operator(x_spec) + f_spec
        true_rel_res = float(np.linalg.norm(res) / np.linalg.norm(f_spec))
        assert true_rel_res < 1e-5, f"Zonal-jet residual too high: {true_rel_res:.3e}"


def test_steady_response_scales_linearly_with_forcing() -> None:
    """Since L is linear, doubling forcing Q must double steady response (u, v, T, ps)."""
    with DryLBM(truncation=21, nlev=10) as model:
        model.set_basic_state_rest()
        Q1 = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        Q2 = 2.5 * Q1

        r1 = model.solve_steady(forcing_T=Q1, tol=1e-8, max_iter=300, restart=40)
        r2 = model.solve_steady(forcing_T=Q2, tol=1e-8, max_iter=300, restart=40)
        assert r1["info"].converged and r2["info"].converged

        for field in ("u", "v", "T", "ps"):
            err = float(np.linalg.norm(r2[field] - 2.5 * r1[field]) / np.linalg.norm(r2[field]))
            assert err < 1e-5, f"Steady response scaling error on {field}: {err:.3e}"


def test_time_integration_stability_and_convergence_to_steady() -> None:
    """Verify semi-implicit and RK4 time integrators stay bounded and approach steady state."""
    with DryLBM(truncation=21, nlev=10) as model:
        model.set_basic_state_rest()
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        f_spec = model.state_grid_to_spec(T=Q)

        x_steady, steady_info = model.solve_steady_spec(f_spec, tol=1e-8, max_iter=300, restart=40)
        assert steady_info.converged

        # Semi-implicit integration with large dt=1800s (30 min) for 30 days = 1440 steps
        x_si_short, info_si1 = model.integrate_spec(
            f_spec=f_spec, dt=1800.0, nsteps=48, scheme=TimeScheme.SEMI_IMPLICIT
        )
        x_si_long, info_si2 = model.integrate_spec(
            x0_spec=x_si_short,
            f_spec=f_spec,
            dt=1800.0,
            nsteps=1440 - 48,
            scheme=TimeScheme.SEMI_IMPLICIT,
        )
        assert info_si1.converged and info_si2.converged
        assert np.all(np.isfinite(x_si_long))

        # Residual ||L x + f|| / ||f|| should decay substantially from t=1d to t=30d
        res_1d = float(
            np.linalg.norm(model.apply_operator(x_si_short) + f_spec) / np.linalg.norm(f_spec)
        )
        res_30d = float(
            np.linalg.norm(model.apply_operator(x_si_long) + f_spec) / np.linalg.norm(f_spec)
        )
        assert res_30d < res_1d, (
            f"Semi-implicit did not relax toward steady state ({res_1d:.3e} -> {res_30d:.3e})"
        )
        assert res_30d < 0.25, f"Semi-implicit residual after 30d still large: {res_30d:.3e}"

        # Compare grid fields after 30d with steady solution
        g_steady = model.state_spec_to_grid(x_steady)
        g_30d = model.state_spec_to_grid(x_si_long)
        corr_u = float(np.corrcoef(g_steady["u"].ravel(), g_30d["u"].ravel())[0, 1])
        assert corr_u > 0.9, (
            f"30-day semi-implicit u correlation with steady state too low: {corr_u:.3f}"
        )

        # RK4 stability check with smaller CFL-safe dt=120s for 30 steps
        x_rk4, info_rk4 = model.integrate_spec(
            f_spec=f_spec, dt=120.0, nsteps=30, scheme=TimeScheme.RK4
        )
        assert info_rk4.converged
        assert np.all(np.isfinite(x_rk4))
        assert float(np.linalg.norm(x_rk4)) > 0.0
        # Should match semi-implicit over the same 1-hour horizon closely
        x_si_1h, _ = model.integrate_spec(
            f_spec=f_spec, dt=120.0, nsteps=30, scheme=TimeScheme.SEMI_IMPLICIT
        )
        rel_diff = float(np.linalg.norm(x_rk4 - x_si_1h) / np.linalg.norm(x_rk4))
        assert rel_diff < 0.05, f"RK4 vs Semi-Implicit 1h mismatch: {rel_diff:.3e}"


def test_gill_tropical_heating_response() -> None:
    """Verify classic Matsuno-Gill baroclinic signatures for equatorial heating at 120E."""
    with DryLBM(truncation=21, nlev=20) as model:
        model.set_basic_state_rest()
        Q = make_gill_heating(
            model.lat,
            model.lon,
            model.sigma,
            lon0_deg=120.0,
            lat0_deg=0.0,
            dlon_deg=25.0,
            dlat_deg=10.0,
            amplitude_k_per_day=2.0,
        )
        res = model.solve_steady(forcing_T=Q, tol=1e-7, max_iter=300, restart=40)
        assert res["info"].converged

        u = res["u"]
        div = res["div"]
        T = res["T"]
        ps = res["ps"]

        # Equatorial band indices (|lat| < 10 deg) and heating longitude index (~120E)
        eq_mask = np.abs(model.lat) < 10.0
        i_heat = int(np.argmin(np.abs(model.lon - 120.0)))
        i_east = int(np.argmin(np.abs(model.lon - 165.0)))  # Kelvin wing east of heating
        i_west = int(np.argmin(np.abs(model.lon - 85.0)))  # Rossby wing west of heating

        # Identify upper troposphere (~sigma=0.2) and lower troposphere (~sigma=0.85)
        k_upper = int(np.argmin(np.abs(model.sigma - 0.20)))
        k_lower = int(np.argmin(np.abs(model.sigma - 0.85)))
        k_mid = int(np.argmin(np.abs(model.sigma - 0.50)))

        # 1. Baroclinic overturning over heating: lower-level convergence (<0), upper-level divergence (>0)
        div_lower = float(np.mean(div[k_lower, eq_mask, i_heat]))
        div_upper = float(np.mean(div[k_upper, eq_mask, i_heat]))
        assert div_lower < 0.0, (
            f"Expected lower-level convergence over heating, got {div_lower:.3e}"
        )
        assert div_upper > 0.0, f"Expected upper-level divergence over heating, got {div_upper:.3e}"

        # 2. First baroclinic zonal wind reversal between upper and lower troposphere
        u_lower_east = float(np.mean(u[k_lower, eq_mask, i_east]))
        u_upper_east = float(np.mean(u[k_upper, eq_mask, i_east]))
        u_lower_west = float(np.mean(u[k_lower, eq_mask, i_west]))
        u_upper_west = float(np.mean(u[k_upper, eq_mask, i_west]))
        # Kelvin wave east of heating: low-level easterlies (u < 0), upper-level westerlies (u > 0)
        assert u_lower_east < 0.0, (
            f"Expected low-level easterlies east of heating, got {u_lower_east:.3f} m/s"
        )
        assert u_upper_east > 0.0, (
            f"Expected upper-level westerlies east of heating, got {u_upper_east:.3f} m/s"
        )
        # West of heating: low-level westerlies (u > 0), upper-level easterlies (u < 0)
        assert u_lower_west > 0.0, (
            f"Expected low-level westerlies west of heating, got {u_lower_west:.3f} m/s"
        )
        assert u_upper_west < 0.0, (
            f"Expected upper-level easterlies west of heating, got {u_upper_west:.3f} m/s"
        )

        # 3. Equatorial symmetry: symmetric heating on resting state -> symmetric u, T, ps across equator
        np.testing.assert_allclose(u, u[:, ::-1, :], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(T, T[:, ::-1, :], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(ps, ps[::-1, :], rtol=1e-4, atol=1e-3)
        # Meridional wind v must be antisymmetric across the equator
        np.testing.assert_allclose(res["v"], -res["v"][:, ::-1, :], rtol=1e-4, atol=1e-5)

        # 4. Warm tropospheric temperature anomaly and negative surface pressure anomaly near heating
        T_mid_heat = float(np.mean(T[k_mid, eq_mask, i_heat]))
        ps_heat = float(np.mean(ps[eq_mask, i_heat]))
        assert T_mid_heat > 0.0, f"Expected warm mid-tropospheric response, got {T_mid_heat:.3f} K"
        assert ps_heat < 0.0, f"Expected surface low near equatorial heating, got {ps_heat:.3f} Pa"

        # 5. Twin off-equatorial Rossby gyres west of heating (peaking around |lat| ~ 8-20 deg):
        # Upper-level anticyclonic (NH vor < 0, SH vor > 0) and lower-level cyclonic (NH vor > 0, SH vor < 0)
        vor = res["vor"]
        nh_gyre = (model.lat >= 5.0) & (model.lat <= 20.0)
        sh_gyre = (model.lat <= -5.0) & (model.lat >= -20.0)
        lon_rossby = (model.lon >= 60.0) & (model.lon <= 120.0)
        vor_nh_up = float(np.mean(vor[k_upper][np.ix_(nh_gyre, lon_rossby)]))
        vor_sh_up = float(np.mean(vor[k_upper][np.ix_(sh_gyre, lon_rossby)]))
        vor_nh_lo = float(np.mean(vor[k_lower][np.ix_(nh_gyre, lon_rossby)]))
        vor_sh_lo = float(np.mean(vor[k_lower][np.ix_(sh_gyre, lon_rossby)]))
        assert vor_nh_up < 0.0, (
            f"Expected upper-level NH anticyclonic Rossby gyre (vor<0), got {vor_nh_up:.3e}"
        )
        assert vor_sh_up > 0.0, (
            f"Expected upper-level SH anticyclonic Rossby gyre (vor>0), got {vor_sh_up:.3e}"
        )
        assert vor_nh_lo > 0.0, (
            f"Expected lower-level NH cyclonic Rossby gyre (vor>0), got {vor_nh_lo:.3e}"
        )
        assert vor_sh_lo < 0.0, (
            f"Expected lower-level SH cyclonic Rossby gyre (vor<0), got {vor_sh_lo:.3e}"
        )
        # Antisymmetry of vorticity across equator
        np.testing.assert_allclose(vor, -vor[:, ::-1, :], rtol=1e-4, atol=1e-10)


def test_time_integration_converges_tightly_to_steady_state() -> None:
    """Integrate to full equilibrium and verify relative error vs solve_steady_spec is < 1e-2."""
    with DryLBM(truncation=10, nlev=5) as model:
        model.set_basic_state_rest()
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        f_spec = model.state_grid_to_spec(T=Q)

        x_steady, steady_info = model.solve_steady_spec(f_spec, tol=1e-10, max_iter=300, restart=40)
        assert steady_info.converged

        # Integrate 120 days at dt=3600s (2880 steps) so even slowest 20-day damping decays by exp(-6) < 2.5e-3
        x_eq, int_info = model.integrate_spec(
            f_spec=f_spec, dt=3600.0, nsteps=2880, scheme=TimeScheme.SEMI_IMPLICIT
        )
        assert int_info.converged
        rel_err = float(np.linalg.norm(x_eq - x_steady) / np.linalg.norm(x_steady))
        assert rel_err < 1e-2, (
            f"Time-integrated equilibrium vs steady solve rel_err={rel_err:.3e} >= 1e-2"
        )


@pytest.mark.parametrize("use_zonal_jet", [False, True])
def test_direct_dense_matrix_t5l5(use_zonal_jet: bool) -> None:
    """Assemble exact dense matrix L at T5L5 column-by-column and compare with solve_steady_spec."""
    with DryLBM(truncation=5, nlev=5) as model:
        if use_zonal_jet:
            bs = make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=15.0)
            model.set_basic_state(**bs)
        else:
            model.set_basic_state_rest()

        N = model.state_size
        L = np.empty((N, N), dtype=np.float64)
        e = np.zeros(N, dtype=np.float64)
        for col in range(N):
            e[col] = 1.0
            L[:, col] = model.apply_operator(e)
            e[col] = 0.0

        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=2.0)
        f_spec = model.state_grid_to_spec(T=Q)

        # Solve L x = -f on the active (non-zero-column) subspace if n=0 vor/div/pi are zero columns
        col_norms = np.linalg.norm(L, axis=0)
        active = col_norms > 0.0
        x_direct = np.zeros(N, dtype=np.float64)
        x_direct[active] = np.linalg.solve(L[np.ix_(active, active)], -f_spec[active])

        # Verify direct solution satisfies L x + f == 0
        direct_res = float(np.linalg.norm(L @ x_direct + f_spec) / np.linalg.norm(f_spec))
        assert direct_res < 1e-11, f"Direct dense solve residual too high: {direct_res:.3e}"

        x_krylov, info = model.solve_steady_spec(
            f_spec, tol=1e-10, max_iter=500, restart=80, solver=SolverType.GMRES
        )
        assert info.converged, f"T5L5 GMRES did not converge: {info}"
        rel_err = float(np.linalg.norm(x_krylov - x_direct) / np.linalg.norm(x_direct))
        assert rel_err < 1e-7, f"T5L5 Krylov vs exact dense solve mismatch: {rel_err:.3e}"


def test_steady_solver_3d_basic_state_t21l20() -> None:
    """Verify physical vs gauge-pinned steady-state residuals on T21L20 with a 3D basic state."""
    with DryLBM(truncation=21, nlev=20) as model:
        bs = make_3d_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=20.0)
        model.set_basic_state(**bs)
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.5)
        f_spec = model.state_grid_to_spec(T=Q)

        x_spec, info = model.solve_steady_spec(
            f_spec, tol=1e-9, max_iter=500, restart=60, solver=SolverType.GMRES
        )
        # With pi_damping=0 on a 3D basic state with grad(ps_bar) != 0, the gauge-pinned
        # steady system converges tightly (<= 1e-9) while the unregularized physical operator
        # has a non-zero n=0 surface-pressure residual.
        assert info.pinned_converged, f"T21L20 3D gauge-pinned solve did not converge: {info}"
        assert not info.converged, (
            f"T21L20 3D unregularized physical solve unexpectedly reported converged: {info}"
        )
        assert info.pinned_rel_residual <= 1e-9, (
            f"T21L20 3D pinned residual too high: {info.pinned_rel_residual:.3e}"
        )
        res = model.apply_operator(x_spec) + f_spec
        weights = _build_equation_scale_weights(model)
        f_norm = float(np.linalg.norm(f_spec))
        f_sc_norm = float(np.linalg.norm(weights * f_spec))
        phys_rel_res_unscaled = float(np.linalg.norm(res) / f_norm)
        phys_abs_res_scaled = float(np.linalg.norm(weights * res))
        phys_rel_res_scaled = phys_abs_res_scaled / f_sc_norm

        np.testing.assert_allclose(info.rel_residual, phys_rel_res_scaled, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(info.abs_residual, phys_abs_res_scaled, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(
            info.unscaled_rel_residual, phys_rel_res_unscaled, rtol=1e-12, atol=0.0
        )
        assert info.converged == (phys_rel_res_scaled <= 1e-9)

        pi0_idx = 3 * model.nlev * model.nmodes
        res_non_gauge = res.copy()
        res_non_gauge[pi0_idx] = 0.0
        non_gauge_rel_res = float(np.linalg.norm(res_non_gauge) / f_norm)
        assert non_gauge_rel_res < 1e-8, (
            f"T21L20 3D non-gauge residual too high: {non_gauge_rel_res:.3e}"
        )
        res_pinned = res.copy()
        pin_term = 1e-6 * x_spec[pi0_idx]
        res_pinned[pi0_idx] -= pin_term
        pinned_rel_res_scaled = float(np.linalg.norm(weights * res_pinned) / f_sc_norm)
        pinned_rel_res_unscaled = float(np.linalg.norm(res_pinned) / f_norm)
        # Justified binary64 roundoff bound for independent reductions (res.size state
        # elements + nlat * nlon spectral-transform grid points) and weighted pi0 pin
        # cancellation: u = eps / 2, gamma(n) = n * u / (1 - n * u).
        u = 0.5 * float(np.finfo(float).eps)

        def gamma(n: int) -> float:
            return (n * u) / (1.0 - n * u)

        pinned_rtol = 4.0 * (gamma(res.size + 3) + gamma(model.nlat * model.nlon + 3))
        pinned_atol = (
            gamma(8) * abs(weights[pi0_idx]) * (abs(res[pi0_idx]) + abs(pin_term)) / f_sc_norm
        )
        np.testing.assert_allclose(
            info.pinned_rel_residual,
            pinned_rel_res_scaled,
            rtol=pinned_rtol,
            atol=pinned_atol,
        )
        assert pinned_rel_res_scaled <= 1e-9, (
            f"T21L20 3D independent gauge-pinned scaled residual too high: {pinned_rel_res_scaled:.3e}"
        )
        assert pinned_rel_res_unscaled < 1e-8, (
            f"T21L20 3D gauge-pinned unscaled residual too high: {pinned_rel_res_unscaled:.3e}"
        )

    # With explicit physical pi_damping > 0, physical and pinned operators coincide and both converge.
    with DryLBM(truncation=21, nlev=20, pi_damping=1e-6) as model:
        model.set_basic_state(**bs)
        f_spec = model.state_grid_to_spec(T=Q)
        x_spec, info = model.solve_steady_spec(
            f_spec, tol=1e-9, max_iter=500, restart=60, solver=SolverType.GMRES
        )
        assert info.converged and info.pinned_converged, f"T21L20 3D damped solve failed: {info}"
        assert info.rel_residual < 1e-8
        np.testing.assert_allclose(
            info.rel_residual, info.pinned_rel_residual, rtol=1e-14, atol=0.0
        )
        true_res_vec = model.apply_operator(x_spec) + f_spec
        true_res_unscaled = float(np.linalg.norm(true_res_vec) / np.linalg.norm(f_spec))
        true_res_scaled = float(
            np.linalg.norm(weights * true_res_vec) / np.linalg.norm(weights * f_spec)
        )
        np.testing.assert_allclose(info.rel_residual, true_res_scaled, rtol=1e-11, atol=0.0)
        np.testing.assert_allclose(
            info.unscaled_rel_residual, true_res_unscaled, rtol=1e-11, atol=0.0
        )


@pytest.mark.parametrize("use_zonal_jet", [False, True])
def test_steady_solver_t42l20(use_zonal_jet: bool) -> None:
    """Verify steady-state convergence (< 1e-8) at production T42L20 resolution."""
    with DryLBM(truncation=42, nlev=20) as model:
        if use_zonal_jet:
            bs = make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=20.0)
            model.set_basic_state(**bs)
        else:
            model.set_basic_state_rest()
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.5)
        f_spec = model.state_grid_to_spec(T=Q)

        x_spec, info = model.solve_steady_spec(
            f_spec, tol=1e-9, max_iter=500, restart=60, solver=SolverType.GMRES
        )
        assert info.converged, f"T42L20 (jet={use_zonal_jet}) did not converge: {info}"
        assert info.rel_residual < 1e-8, f"T42L20 residual too high: {info.rel_residual:.3e}"
        true_res = float(
            np.linalg.norm(model.apply_operator(x_spec) + f_spec) / np.linalg.norm(f_spec)
        )
        assert true_res < 1e-8, f"T42L20 true residual too high: {true_res:.3e}"


def test_midlatitude_rossby_wave_train() -> None:
    """Verify midlatitude heating on a westerly jet excites a downstream Rossby wave train."""
    with DryLBM(truncation=21, nlev=20) as model:
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=25.0)
        model.set_basic_state(**bs)
        # Localized midlatitude heating at 40N, 120E
        Q = make_gill_heating(
            model.lat,
            model.lon,
            model.sigma,
            lon0_deg=120.0,
            lat0_deg=40.0,
            dlon_deg=15.0,
            dlat_deg=8.0,
            amplitude_k_per_day=2.0,
        )
        res = model.solve_steady(forcing_T=Q, tol=1e-8, max_iter=500, restart=60)
        assert res["info"].converged, f"Midlatitude jet solve did not converge: {res['info']}"

        # Inspect upper-tropospheric (~sigma=0.3) meridional wind v along 30N-55N downstream (140E-320E)
        k_up = int(np.argmin(np.abs(model.sigma - 0.30)))
        midlat_mask = (model.lat >= 30.0) & (model.lat <= 55.0)
        downstream_mask = (model.lon >= 140.0) & (model.lon <= 320.0)
        v_band = np.mean(res["v"][k_up, midlat_mask, :], axis=0)
        v_down = v_band[downstream_mask]

        # A Rossby wave train has substantial downstream amplitude and oscillates in sign (zeros >= 2)
        assert float(np.max(np.abs(v_down))) > 0.1, (
            f"Expected downstream Rossby wave amplitude > 0.1 m/s, got {np.max(np.abs(v_down)):.3e}"
        )
        sign_changes = int(np.sum(np.diff(np.sign(v_down)) != 0))
        assert sign_changes >= 2, (
            f"Expected oscillating Rossby wave train (>=2 sign changes), got {sign_changes}"
        )


def test_openmp_thread_determinism() -> None:
    """Verify 1 vs 4 OpenMP threads produce identical operator and steady-solve results (< 1e-11)."""
    rng = np.random.default_rng(2026)
    with (
        DryLBM(truncation=21, nlev=10, num_threads=1) as m1,
        DryLBM(truncation=21, nlev=10, num_threads=4) as m4,
    ):
        bs = make_zonal_basic_state(m1.lat, m1.lon, m1.sigma, u_jet_ms=20.0)
        m1.set_basic_state(**bs)
        m4.set_basic_state(**bs)

        x = rng.standard_normal(m1.state_size) * 1e-5
        Lx1 = m1.apply_operator(x)
        Lx4 = m4.apply_operator(x)
        op_diff = float(np.linalg.norm(Lx1 - Lx4) / np.linalg.norm(Lx1))
        assert op_diff < 1e-12, f"OpenMP 1 vs 4 thread apply_operator diff: {op_diff:.3e}"

        Q = make_gill_heating(m1.lat, m1.lon, m1.sigma, amplitude_k_per_day=1.5)
        f_spec = m1.state_grid_to_spec(T=Q)
        s1, info1 = m1.solve_steady_spec(f_spec, tol=1e-9, max_iter=400, restart=50)
        s4, info4 = m4.solve_steady_spec(f_spec, tol=1e-9, max_iter=400, restart=50)
        assert info1.converged and info4.converged, (
            f"Thread determinism solve failed: {info1} / {info4}"
        )
        solve_diff = float(np.linalg.norm(s1 - s4) / np.linalg.norm(s1))
        assert solve_diff < 1e-11, f"OpenMP 1 vs 4 thread solve_steady diff: {solve_diff:.3e}"


def _build_equation_scale_weights(model: DryLBM) -> np.ndarray:
    """Independently compute EquationScale D_L weights matching cpp/src/solver.cpp."""
    T_trunc = model.truncation
    K = model.nlev
    nm = model.nmodes
    radius = 6.371e6
    r_gas = 287.05
    cp = 1004.64

    # Use model's dsigma (matching Grid::create for both Simmons-Burridge and legacy schemes)
    sigma = model.sigma
    descending = K == 1 or sigma[0] > sigma[-1]
    top_to_bot = [K - 1 - p if descending else p for p in range(K)]
    dsigma = model.dsigma

    # Global area-weighted mean T0(k) from current basic state
    bs_T = model.get_basic_state()["T"]
    w_lat = model.gauss_weights / (2.0 * model.nlon)
    T0 = np.einsum("j,kji->k", w_lat, bs_T)
    T_ref = np.maximum(T0, 100.0)
    k_sfc = top_to_bot[-1]  # lowest (largest-sigma) model level, orientation-independent
    c_ref = np.sqrt(r_gas * T_ref[k_sfc])

    weights = np.ones(model.state_size, dtype=np.float64)
    r_off = 0
    for m in range(T_trunc + 1):
        ncomp = 1 if m == 0 else 2
        m_wt = 1.0 if m == 0 else np.sqrt(2.0)
        for i, n in enumerate(range(m, T_trunc + 1)):
            ridx0 = r_off + i * ncomp
            inv_kn = radius / np.sqrt(n * (n + 1.0)) if n >= 1 else radius
            for c in range(ncomp):
                idx = ridx0 + c
                for k in range(K):
                    ds_wt = np.sqrt(max(dsigma[k], 1e-6))
                    w_mom = m_wt * ds_wt * inv_kn
                    w_T = m_wt * ds_wt * np.sqrt(cp / T_ref[k])
                    weights[k * nm + idx] = w_mom
                    weights[(K + k) * nm + idx] = w_mom
                    weights[(2 * K + k) * nm + idx] = w_T
                weights[3 * K * nm + idx] = m_wt * c_ref
        r_off += (T_trunc - m + 1) * ncomp
    return weights


def _make_localized_vorticity_forcing(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    sigma: np.ndarray,
    amplitude_s2: float = 1e-11,
) -> np.ndarray:
    dlon = ((lon_deg - 120.0 + 180.0) % 360.0) - 180.0
    horiz = np.exp(
        -0.5 * ((lat_deg[:, None] - 35.0) / 10.0) ** 2 - 0.5 * (dlon[None, :] / 25.0) ** 2
    )
    vert = np.sin(np.pi * np.clip(sigma, 0.0, 1.0))
    return np.ascontiguousarray(
        amplitude_s2 * vert[:, None, None] * horiz[None, :, :], dtype=np.float64
    )


@pytest.mark.parametrize("solver", [SolverType.GMRES, SolverType.BICGSTAB])
def test_pure_vorticity_forcing_converges_on_35ms_zonal_jet(solver: SolverType) -> None:
    """Pure vorticity forcing (1e-11 s^-2) on T21L20 35 m/s jet converges in GMRES and BiCGSTAB."""
    with DryLBM(truncation=21, nlev=20) as model:
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=35.0)
        model.set_basic_state(**bs)
        f_vor = _make_localized_vorticity_forcing(
            model.lat, model.lon, model.sigma, amplitude_s2=1e-11
        )
        f_spec = model.state_grid_to_spec(vor=f_vor)

        x_ref, info_ref = model.solve_steady_spec(
            f_spec, tol=1e-12, max_iter=500, restart=60, solver=SolverType.GMRES
        )
        assert info_ref.converged

        x_spec, info = model.solve_steady_spec(
            f_spec, tol=1e-6, max_iter=300, restart=60, solver=solver
        )
        assert info.converged, f"{solver.name} failed to converge on pure vorticity forcing: {info}"
        assert info.rel_residual <= 1e-6, (
            f"{solver.name} rel_residual={info.rel_residual:.3e} > 1e-6"
        )
        sol_err = float(np.linalg.norm(x_spec - x_ref) / np.linalg.norm(x_ref))
        assert sol_err < 1e-5, f"{solver.name} solution error={sol_err:.3e} >= 1e-5"

        assert info.per_variable_residuals is not None
        assert set(info.per_variable_residuals.keys()) == {"vor", "div", "T", "pi"}
        for var_name, val in info.per_variable_residuals.items():
            assert val <= info.rel_residual + 1e-15, (
                f"{var_name} residual {val:.3e} > total {info.rel_residual:.3e}"
            )


@pytest.mark.parametrize("solver", [SolverType.GMRES, SolverType.BICGSTAB])
def test_mixed_thermal_and_vorticity_forcing_bounds_divergence_residual(solver: SolverType) -> None:
    """Mixed 2 K/day heating + 1e-11 s^-2 vorticity forcing at tol=1e-4 bounds scaled div residual."""
    with DryLBM(truncation=21, nlev=20) as model:
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=35.0)
        model.set_basic_state(**bs)
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=2.0)
        f_vor = _make_localized_vorticity_forcing(
            model.lat, model.lon, model.sigma, amplitude_s2=1e-11
        )

        res = model.solve_steady(
            forcing_vor=f_vor,
            forcing_T=Q,
            tol=1e-4,
            max_iter=300,
            restart=60,
            solver=solver,
        )
        info = res["info"]
        assert info.converged, f"{solver.name} did not converge on mixed forcing: {info}"
        assert info.rel_residual <= 1e-4
        assert info.div_rel_residual is not None and info.div_rel_residual < 1e-4
        assert info.vor_rel_residual is not None and info.vor_rel_residual < 1e-4
        assert info.T_rel_residual is not None and info.T_rel_residual < 1e-4
        assert info.pi_rel_residual is not None and info.pi_rel_residual < 1e-4
        assert info.unscaled_rel_residual is not None and info.unscaled_abs_residual is not None


def test_per_variable_residual_diagnostics_match_direct_equation_scale() -> None:
    """Verify SolveInfo and compute_residual_diagnostics match direct EquationScale evaluation on b - L(x)."""
    with DryLBM(truncation=21, nlev=10) as model:
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=25.0)
        model.set_basic_state(**bs)
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=2.0)
        f_vor = _make_localized_vorticity_forcing(
            model.lat, model.lon, model.sigma, amplitude_s2=1e-11
        )
        f_spec = model.state_grid_to_spec(vor=f_vor, T=Q)

        x_spec, info = model.solve_steady_spec(f_spec, tol=1e-5, max_iter=300, restart=40)
        assert info.converged

        diag = model.compute_residual_diagnostics(f_spec, x_spec)
        weights = _build_equation_scale_weights(model)
        b = -f_spec
        r = b - model.apply_operator(x_spec)
        r_sc = weights * r
        b_sc = weights * b

        K = model.nlev
        nm = model.nmodes
        b3 = K * nm
        b_norm = float(np.linalg.norm(b))
        b_sc_norm = float(np.linalg.norm(b_sc))

        expected = {
            "abs_scaled": float(np.linalg.norm(r_sc)),
            "rel_scaled": float(np.linalg.norm(r_sc) / b_sc_norm),
            "abs_unscaled": float(np.linalg.norm(r)),
            "rel_unscaled": float(np.linalg.norm(r) / b_norm),
            "abs_scaled_vor": float(np.linalg.norm(r_sc[:b3])),
            "abs_scaled_div": float(np.linalg.norm(r_sc[b3 : 2 * b3])),
            "abs_scaled_T": float(np.linalg.norm(r_sc[2 * b3 : 3 * b3])),
            "abs_scaled_pi": float(np.linalg.norm(r_sc[3 * b3 :])),
            "rel_scaled_vor": float(np.linalg.norm(r_sc[:b3]) / b_sc_norm),
            "rel_scaled_div": float(np.linalg.norm(r_sc[b3 : 2 * b3]) / b_sc_norm),
            "rel_scaled_T": float(np.linalg.norm(r_sc[2 * b3 : 3 * b3]) / b_sc_norm),
            "rel_scaled_pi": float(np.linalg.norm(r_sc[3 * b3 :]) / b_sc_norm),
        }

        for k, exp_val in expected.items():
            np.testing.assert_allclose(diag[k], exp_val, rtol=1e-11, atol=1e-25)

        np.testing.assert_allclose(
            info.rel_residual, expected["rel_scaled"], rtol=1e-11, atol=1e-25
        )
        np.testing.assert_allclose(
            info.abs_residual, expected["abs_scaled"], rtol=1e-11, atol=1e-25
        )
        np.testing.assert_allclose(
            info.unscaled_rel_residual, expected["rel_unscaled"], rtol=1e-11, atol=1e-25
        )
        np.testing.assert_allclose(
            info.unscaled_abs_residual, expected["abs_unscaled"], rtol=1e-11, atol=1e-25
        )
        np.testing.assert_allclose(
            info.vor_rel_residual, expected["rel_scaled_vor"], rtol=1e-11, atol=1e-25
        )
        np.testing.assert_allclose(
            info.div_rel_residual, expected["rel_scaled_div"], rtol=1e-11, atol=1e-25
        )
        np.testing.assert_allclose(
            info.T_rel_residual, expected["rel_scaled_T"], rtol=1e-11, atol=1e-25
        )
        np.testing.assert_allclose(
            info.pi_rel_residual, expected["rel_scaled_pi"], rtol=1e-11, atol=1e-25
        )


@pytest.mark.parametrize("solver", [SolverType.GMRES, SolverType.BICGSTAB])
def test_zero_forcing_returns_converged_zero_residuals(solver: SolverType) -> None:
    """Zero forcing returns converged=True, zero iterations/matvecs, and zero residuals."""
    with DryLBM(truncation=10, nlev=5) as model:
        f_zero = np.zeros(model.state_size, dtype=np.float64)
        x_spec, info = model.solve_steady_spec(f_zero, tol=1e-8, max_iter=100, solver=solver)
        assert info.converged is True
        assert info.iterations == 0
        assert info.matvecs == 0
        assert info.rel_residual == 0.0
        assert info.abs_residual == 0.0
        assert info.unscaled_rel_residual == 0.0
        assert info.unscaled_abs_residual == 0.0
        assert info.per_variable_residuals == {"vor": 0.0, "div": 0.0, "T": 0.0, "pi": 0.0}
        assert float(np.linalg.norm(x_spec)) == 0.0


def test_energy_scaled_norm_vertical_storage_order_invariance() -> None:
    """Energy-scaled diagnostics and steady solves are invariant to vertical storage order."""
    # Exact T3L2 resting column check: sigma=[0.8, 0.2] vs [0.2, 0.8], T0=[300, 180] K,
    # single surface-level temperature forcing coeff 1e-6 and x_pi0=0.01.
    sigma_desc = np.array([0.8, 0.2], dtype=np.float64)
    T0_desc = np.array([300.0, 180.0], dtype=np.float64)
    sigma_asc = sigma_desc[::-1].copy()
    T0_asc = T0_desc[::-1].copy()

    with (
        DryLBM(truncation=3, nlev=2, sigma=sigma_desc, pi_damping=1e-6) as m_desc,
        DryLBM(truncation=3, nlev=2, sigma=sigma_asc, pi_damping=1e-6) as m_asc,
    ):
        m_desc.set_basic_state_rest(T0_profile=T0_desc)
        m_asc.set_basic_state_rest(T0_profile=T0_asc)

        nm = m_desc.nmodes
        K = m_desc.nlev

        f_desc = np.zeros(m_desc.state_size, dtype=np.float64)
        x_desc = np.zeros(m_desc.state_size, dtype=np.float64)
        f_desc[(2 * K + 0) * nm + 0] = 1e-6  # surface level (sigma=0.8) is k=0
        x_desc[3 * K * nm + 0] = 0.01

        f_asc = np.zeros(m_asc.state_size, dtype=np.float64)
        x_asc = np.zeros(m_asc.state_size, dtype=np.float64)
        f_asc[(2 * K + 1) * nm + 0] = 1e-6  # surface level (sigma=0.8) is k=1
        x_asc[3 * K * nm + 0] = 0.01

        d_desc = m_desc.compute_residual_diagnostics(f_desc, x_desc)
        d_asc = m_asc.compute_residual_diagnostics(f_asc, x_asc)

        np.testing.assert_allclose(d_desc["rel_scaled"], 2.47851494075, rtol=1e-9)
        np.testing.assert_allclose(d_desc["rel_unscaled"], 1.00004999875, rtol=1e-9)
        np.testing.assert_allclose(
            d_desc["rel_scaled"], d_asc["rel_scaled"], rtol=1e-13, atol=1e-25
        )
        np.testing.assert_allclose(
            d_desc["rel_unscaled"], d_asc["rel_unscaled"], rtol=1e-13, atol=1e-25
        )
        for key in d_desc:
            np.testing.assert_allclose(
                d_desc[key],
                d_asc[key],
                rtol=1e-13,
                atol=1e-25,
                err_msg=f"Diagnostic {key} differed across vertical storage orders",
            )

        # Verify against independent orientation-independent EquationScale calculation
        w_desc = _build_equation_scale_weights(m_desc)
        w_asc = _build_equation_scale_weights(m_asc)
        np.testing.assert_allclose(w_desc[3 * K * nm :], w_asc[3 * K * nm :], rtol=1e-15)

    # Multi-level diagnostic and steady-solve invariance for both GMRES and BiCGSTAB
    sigma_ml_desc = np.array([0.95, 0.80, 0.60, 0.40, 0.20, 0.05], dtype=np.float64)
    sigma_ml_asc = sigma_ml_desc[::-1].copy()
    with DryLBM(truncation=10, nlev=6, sigma=sigma_ml_desc) as m_d:
        damp_d = m_d.get_damping_profiles()
        bs_d = make_zonal_basic_state(m_d.lat, m_d.lon, m_d.sigma, u_jet_ms=25.0)
        m_d.set_basic_state(**bs_d)
        Q_d = make_gill_heating(m_d.lat, m_d.lon, m_d.sigma, amplitude_k_per_day=2.0)
        f_vor_d = _make_localized_vorticity_forcing(m_d.lat, m_d.lon, m_d.sigma, amplitude_s2=1e-11)

        with DryLBM(
            truncation=10,
            nlev=6,
            sigma=sigma_ml_asc,
            rayleigh_vor=damp_d["rayleigh_vor"][::-1].copy(),
            rayleigh_div=damp_d["rayleigh_div"][::-1].copy(),
            newtonian_T=damp_d["newtonian_T"][::-1].copy(),
        ) as m_a:
            bs_a = {
                "u": np.ascontiguousarray(bs_d["u"][::-1]),
                "v": np.ascontiguousarray(bs_d["v"][::-1]),
                "T": np.ascontiguousarray(bs_d["T"][::-1]),
                "ps": bs_d["ps"].copy(),
            }
            m_a.set_basic_state(**bs_a)
            Q_a = np.ascontiguousarray(Q_d[::-1])
            f_vor_a = np.ascontiguousarray(f_vor_d[::-1])

            # Exact diagnostic invariance for the same physical (f, x) state
            K_ml, nm_ml = m_d.nlev, m_d.nmodes
            f_spec_d = m_d.state_grid_to_spec(vor=f_vor_d, T=Q_d)
            f_spec_a = m_a.state_grid_to_spec(vor=f_vor_a, T=Q_a)
            rng = np.random.default_rng(42)
            x_probe_d = rng.standard_normal(m_d.state_size) * 1e-4
            x_probe_a = x_probe_d.copy()
            for blk in range(3):
                sl = slice(blk * K_ml * nm_ml, (blk + 1) * K_ml * nm_ml)
                x_probe_a[sl] = x_probe_d[sl].reshape(K_ml, nm_ml)[::-1].ravel()
            diag_ml_d = m_d.compute_residual_diagnostics(f_spec_d, x_probe_d)
            diag_ml_a = m_a.compute_residual_diagnostics(f_spec_a, x_probe_a)
            for key in diag_ml_d:
                np.testing.assert_allclose(
                    diag_ml_d[key],
                    diag_ml_a[key],
                    rtol=1e-13,
                    atol=1e-25,
                    err_msg=f"Multi-level diagnostic {key} differed across vertical storage orders",
                )

            # Converged steady-state solutions match across vertical storage orders
            for solver in (SolverType.GMRES, SolverType.BICGSTAB):
                res_d = m_d.solve_steady(
                    forcing_vor=f_vor_d,
                    forcing_T=Q_d,
                    tol=1e-9,
                    max_iter=300,
                    restart=40,
                    solver=solver,
                )
                res_a = m_a.solve_steady(
                    forcing_vor=f_vor_a,
                    forcing_T=Q_a,
                    tol=1e-9,
                    max_iter=300,
                    restart=40,
                    solver=solver,
                )
                assert res_d["info"].converged and res_a["info"].converged
                assert res_d["info"].rel_residual <= 1e-9 and res_a["info"].rel_residual <= 1e-9
                for field in ("u", "v", "T"):
                    diff = float(np.linalg.norm(res_d[field] - res_a[field][::-1]))
                    ref_n = float(np.linalg.norm(res_d[field]))
                    assert diff / ref_n < 1e-8, (
                        f"{solver.name} {field} rel diff {diff / ref_n:.3e} >= 1e-8"
                    )
                ps_diff = float(np.linalg.norm(res_d["ps"] - res_a["ps"]))
                ps_ref = float(np.linalg.norm(res_d["ps"]))
                assert ps_diff / ps_ref < 1e-8, (
                    f"{solver.name} ps rel diff {ps_diff / ps_ref:.3e} >= 1e-8"
                )


@pytest.mark.parametrize("solver", [SolverType.GMRES, SolverType.BICGSTAB])
def test_unscaled_residual_norm_opt_in_contract(solver: SolverType) -> None:
    """Opting into residual_norm='unscaled' preserves the legacy unscaled Euclidean tol contract."""
    import ctypes

    from openlbm import OpenLBMSolveInfoEx, ResidualNorm

    with DryLBM(truncation=10, nlev=5) as model:
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=20.0)
        model.set_basic_state(**bs)
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=2.0)
        f_spec = model.state_grid_to_spec(T=Q)

        # Default (energy_scaled)
        _x_sc, info_sc = model.solve_steady_spec(
            f_spec, tol=1e-6, max_iter=200, restart=30, solver=solver
        )
        assert info_sc.converged
        assert info_sc.residual_norm == "energy_scaled"
        assert info_sc.rel_residual <= 1e-6
        np.testing.assert_allclose(info_sc.rel_residual, info_sc.scaled_rel_residual, rtol=1e-12)
        np.testing.assert_allclose(info_sc.abs_residual, info_sc.scaled_abs_residual, rtol=1e-12)

        # Opt-in legacy unscaled contract via string and enum
        x_un, info_un = model.solve_steady_spec(
            f_spec, tol=1e-6, max_iter=200, restart=30, solver=solver, residual_norm="unscaled"
        )
        assert info_un.converged
        assert info_un.residual_norm == "unscaled"
        assert info_un.rel_residual <= 1e-6
        np.testing.assert_allclose(info_un.rel_residual, info_un.unscaled_rel_residual, rtol=1e-12)
        np.testing.assert_allclose(info_un.abs_residual, info_un.unscaled_abs_residual, rtol=1e-12)
        # Diagnostics still expose energy-scaled and per-variable residuals for migration visibility
        diag_un = model.compute_residual_diagnostics(f_spec, x_un)
        np.testing.assert_allclose(info_un.scaled_rel_residual, diag_un["rel_scaled"], rtol=1e-12)
        assert info_un.per_variable_residuals is not None

        res_grid = model.solve_steady(
            forcing_T=Q,
            tol=1e-6,
            max_iter=200,
            restart=30,
            solver=solver,
            residual_norm=ResidualNorm.UNSCALED,
        )
        assert res_grid["info"].converged
        assert res_grid["info"].residual_norm == "unscaled"
        assert res_grid["info"].rel_residual <= 1e-6

        # Zero forcing under unscaled norm
        f_zero = np.zeros(model.state_size, dtype=np.float64)
        _, info_zero = model.solve_steady_spec(
            f_zero, tol=1e-8, solver=solver, residual_norm="unscaled"
        )
        assert info_zero.converged and info_zero.iterations == 0 and info_zero.rel_residual == 0.0
        assert info_zero.residual_norm == "unscaled"

        # Invalid residual_norm rejected in Python and C ABI
        with pytest.raises(ValueError, match="residual_norm"):
            model.solve_steady_spec(f_spec, tol=1e-6, solver=solver, residual_norm="bogus")

        c_info = OpenLBMSolveInfoEx(struct_size=ctypes.sizeof(OpenLBMSolveInfoEx))
        x_buf = np.zeros(model.state_size, dtype=np.float64)
        rc = model._lib.openlbm_solve_steady_spec_with_norm(
            model._handle,
            f_spec.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            1e-6,
            10,
            10,
            int(solver),
            99,
            ctypes.byref(c_info),
        )
        assert rc != 0


def test_openlbm_solve_info_abi_layout_preserved() -> None:
    """Preserve exact field names, types, and order of OpenLBMSolveInfo C ABI struct."""
    import ctypes

    from openlbm import OpenLBMSolveInfo

    assert OpenLBMSolveInfo._fields_ == [
        ("converged", ctypes.c_int),
        ("iterations", ctypes.c_int),
        ("matvecs", ctypes.c_int),
        ("rel_residual", ctypes.c_double),
        ("abs_residual", ctypes.c_double),
        ("elapsed_sec", ctypes.c_double),
    ]


@pytest.mark.parametrize("solver", [SolverType.GMRES, SolverType.BICGSTAB])
def test_legacy_c_api_preserves_unscaled_tol_contract(solver: SolverType) -> None:
    """Legacy v0.1 C entry points preserve the unscaled Euclidean tol contract; _with_norm exposes balanced norm."""
    import ctypes

    from conftest import make_3d_basic_state
    from openlbm import OpenLBMSolveInfo, OpenLBMSolveInfoEx, ResidualNorm

    with DryLBM(truncation=5, nlev=3, pi_damping=1e-6) as model:
        bs = make_3d_basic_state(model.lat, model.lon, model.sigma)
        model.set_basic_state(**bs)
        f_vor = _make_localized_vorticity_forcing(
            model.lat, model.lon, model.sigma, amplitude_s2=1e-11
        )
        f_spec = model.state_grid_to_spec(vor=f_vor)
        tol = 1e-8

        dp = ctypes.POINTER(ctypes.c_double)
        x_legacy = np.empty(model.state_size, dtype=np.float64)
        info_legacy = OpenLBMSolveInfo()
        rc = model._lib.openlbm_solve_steady_spec(
            model._handle,
            f_spec.ctypes.data_as(dp),
            x_legacy.ctypes.data_as(dp),
            tol,
            300,
            30,
            int(solver),
            ctypes.byref(info_legacy),
        )
        assert rc == 0
        assert info_legacy.converged == 1
        diag_legacy = model.compute_residual_diagnostics(f_spec, x_legacy)
        assert diag_legacy["rel_unscaled"] <= tol
        np.testing.assert_allclose(
            info_legacy.rel_residual, diag_legacy["rel_unscaled"], rtol=1e-11
        )
        np.testing.assert_allclose(
            info_legacy.abs_residual, diag_legacy["abs_unscaled"], rtol=1e-11
        )

        # Explicit _with_norm(OPENLBM_NORM_UNSCALED) matches legacy C entry point identically
        x_un = np.empty(model.state_size, dtype=np.float64)
        info_un = OpenLBMSolveInfoEx(struct_size=ctypes.sizeof(OpenLBMSolveInfoEx))
        rc = model._lib.openlbm_solve_steady_spec_with_norm(
            model._handle,
            f_spec.ctypes.data_as(dp),
            x_un.ctypes.data_as(dp),
            tol,
            300,
            30,
            int(solver),
            int(ResidualNorm.UNSCALED),
            ctypes.byref(info_un),
        )
        assert rc == 0
        assert info_un.converged == 1
        assert info_un.pinned_converged == 1
        assert info_un.iterations == info_legacy.iterations
        np.testing.assert_array_equal(x_un, x_legacy)
        np.testing.assert_allclose(info_un.rel_residual, info_legacy.rel_residual, rtol=1e-14)

        # Explicit _with_norm(OPENLBM_NORM_ENERGY_SCALED) gates on the balanced energy-scaled norm
        x_sc = np.empty(model.state_size, dtype=np.float64)
        info_sc = OpenLBMSolveInfoEx(struct_size=ctypes.sizeof(OpenLBMSolveInfoEx))
        rc = model._lib.openlbm_solve_steady_spec_with_norm(
            model._handle,
            f_spec.ctypes.data_as(dp),
            x_sc.ctypes.data_as(dp),
            tol,
            300,
            30,
            int(solver),
            int(ResidualNorm.ENERGY_SCALED),
            ctypes.byref(info_sc),
        )
        assert rc == 0
        assert info_sc.converged == 1
        assert info_sc.pinned_converged == 1
        diag_sc = model.compute_residual_diagnostics(f_spec, x_sc)
        assert diag_sc["rel_scaled"] <= tol
        np.testing.assert_allclose(info_sc.rel_residual, diag_sc["rel_scaled"], rtol=1e-11)
        np.testing.assert_allclose(info_sc.abs_residual, diag_sc["abs_scaled"], rtol=1e-11)

        # Legacy grid entry point openlbm_solve_steady_grid also preserves unscaled tol contract
        shape3 = (model.nlev, model.nlat, model.nlon)
        shape2 = (model.nlat, model.nlon)
        out_vor = np.empty(shape3, dtype=np.float64)
        out_div = np.empty(shape3, dtype=np.float64)
        out_T = np.empty(shape3, dtype=np.float64)
        out_ps = np.empty(shape2, dtype=np.float64)
        info_grid = OpenLBMSolveInfo()
        null_dp = dp()
        rc = model._lib.openlbm_solve_steady_grid(
            model._handle,
            f_vor.ctypes.data_as(dp),
            null_dp,
            null_dp,
            null_dp,
            1,
            tol,
            300,
            30,
            int(solver),
            null_dp,
            null_dp,
            out_vor.ctypes.data_as(dp),
            out_div.ctypes.data_as(dp),
            out_T.ctypes.data_as(dp),
            out_ps.ctypes.data_as(dp),
            ctypes.byref(info_grid),
        )
        assert rc == 0
        assert info_grid.converged == 1
        assert info_grid.rel_residual <= tol
        np.testing.assert_allclose(info_grid.rel_residual, info_legacy.rel_residual, rtol=1e-12)


@pytest.mark.parametrize("scheme", [TimeScheme.SEMI_IMPLICIT, TimeScheme.RK4])
def test_unforced_integrate_none_matches_zero_forcing_and_operator(scheme: TimeScheme) -> None:
    """Unforced integrate_spec(f_spec=None) matches explicit zero forcing and direct ||L(x)||_2."""
    with DryLBM(truncation=3, nlev=2) as model:
        model.set_basic_state_rest()
        x0 = np.zeros(model.state_size, dtype=np.float64)
        x0[0] = 1e-5
        x0[2 * model.nlev * model.nmodes] = 1.0

        f_zero = np.zeros(model.state_size, dtype=np.float64)
        x_none, info_none = model.integrate_spec(
            x0_spec=x0, f_spec=None, dt=1800.0, nsteps=1, scheme=scheme
        )
        x_zero, info_zero = model.integrate_spec(
            x0_spec=x0, f_spec=f_zero, dt=1800.0, nsteps=1, scheme=scheme
        )

        np.testing.assert_array_equal(x_none, x_zero)
        direct_norm = float(np.linalg.norm(model.apply_operator(x_none)))
        assert direct_norm > 0.0
        assert info_none.converged is True and info_zero.converged is True
        assert info_none.matvecs == info_zero.matvecs
        np.testing.assert_allclose(info_none.abs_residual, direct_norm, rtol=1e-14, atol=1e-25)
        np.testing.assert_allclose(
            info_none.abs_residual, info_zero.abs_residual, rtol=1e-14, atol=1e-25
        )
        np.testing.assert_allclose(info_none.rel_residual, direct_norm, rtol=1e-14, atol=1e-25)
        np.testing.assert_allclose(
            info_none.rel_residual, info_zero.rel_residual, rtol=1e-14, atol=1e-25
        )


def test_schur_preconditioner_equilibrated_blocks() -> None:
    """Focused Schur-block test: m=1 equilibrated solve, m>=2 zero-RHS short-circuit, and extreme RHS scaling."""
    # 1. Zonal-mean basic state decouples zonal wavenumbers m:
    #    forcing only (m=1, n=1) real mode at offset T + 1 (not +1, which is (m=0, n=1))
    #    ensures GMRES invokes apply_preconditioner with non-zero RHS on m=1 and exact zero RHS on m=2..T.
    with DryLBM(truncation=15, nlev=10) as model:
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=20.0)
        model.set_basic_state(**bs)

        t_m1_n1_re = (
            2 * model.nlev * model.nmodes
            + (model.nlev // 2) * model.nmodes
            + (model.truncation + 1)
        )
        f_unit = np.zeros(model.state_size, dtype=np.float64)
        f_unit[t_m1_n1_re] = 1e-5

        x_ref, info_ref = model.solve_steady_spec(
            f_unit, tol=1e-11, max_iter=200, restart=40, solver=SolverType.GMRES
        )
        assert info_ref.converged, f"Zonal m=1 Schur solve did not converge: {info_ref}"
        assert info_ref.iterations >= 1, "Non-zero forcing must invoke GMRES and preconditioner"
        ref_res = float(
            np.linalg.norm(model.apply_operator(x_ref) + f_unit) / np.linalg.norm(f_unit)
        )
        assert ref_res < 1e-10, f"Zonal m=1 Schur true residual too high: {ref_res:.3e}"

        # Verify m=1 block is active while m=0 (0..T) and m>=2 (3*T+1..nmodes-1) stay zero
        m1_start = model.truncation + 1
        m1_end = m1_start + 2 * model.truncation
        x_fields = x_ref.reshape(3 * model.nlev + 1, model.nmodes)
        m1_norm = float(np.linalg.norm(x_fields[:, m1_start:m1_end]))
        m0_max = float(np.max(np.abs(x_fields[:, :m1_start])))
        m2plus_max = float(np.max(np.abs(x_fields[:, m1_end:])))
        assert m1_norm > 0.0, "Expected non-zero response on forced m=1 Schur block"
        assert m0_max <= 1e-13 * m1_norm, f"Unexpected leakage into m=0 modes: {m0_max:.3e}"
        assert m2plus_max <= 1e-13 * m1_norm, (
            f"Unexpected leakage into zero-RHS m>=2 Schur blocks: {m2plus_max:.3e}"
        )

        # Extreme RHS scaling (1e-30 would underflow below float32 subnormals without rhs_scale normalization)
        for alpha in (1e-30, 1e20):
            f_scaled = alpha * f_unit
            x_scaled, info_scaled = model.solve_steady_spec(
                f_scaled, tol=1e-11, max_iter=200, restart=40, solver=SolverType.GMRES
            )
            assert info_scaled.converged, (
                f"Scaled (alpha={alpha:.1e}) m=1 Schur solve failed: {info_scaled}"
            )
            assert np.all(np.isfinite(x_scaled))
            scaled_res = float(
                np.linalg.norm(model.apply_operator(x_scaled) + f_scaled) / np.linalg.norm(f_scaled)
            )
            assert scaled_res < 1e-10, (
                f"Scaled (alpha={alpha:.1e}) true residual too high: {scaled_res:.3e}"
            )
            scale_diff = float(np.linalg.norm(x_scaled / alpha - x_ref) / np.linalg.norm(x_ref))
            assert scale_diff < 1e-9, (
                f"RHS equilibration linearity mismatch for alpha={alpha:.1e}: {scale_diff:.3e}"
            )

    # 2. Sparse (m=1, n=1) forcing on a 3D basic state (T21L10) couples across m and converges tightly
    with DryLBM(truncation=21, nlev=10) as model:
        bs_3d = make_3d_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=20.0)
        model.set_basic_state(**bs_3d)
        f_sparse = np.zeros(model.state_size, dtype=np.float64)
        f_sparse[
            2 * model.nlev * model.nmodes
            + (model.nlev // 2) * model.nmodes
            + (model.truncation + 1)
        ] = 1e-5
        x_sparse, info_sparse = model.solve_steady_spec(
            f_sparse, tol=1e-9, max_iter=400, restart=60, solver=SolverType.GMRES
        )
        assert info_sparse.converged, f"3D sparse (m=1,n=1) forcing did not converge: {info_sparse}"
        assert np.all(np.isfinite(x_sparse))
        sparse_res = float(
            np.linalg.norm(model.apply_operator(x_sparse) + f_sparse) / np.linalg.norm(f_sparse)
        )
        assert sparse_res < 1e-8, f"3D sparse (m=1,n=1) true residual too high: {sparse_res:.3e}"


def test_schur_preconditioner_omp_thread_limit_below_requested(tmp_path: Path) -> None:
    """Subprocess regression: OMP_THREAD_LIMIT < OMP_NUM_THREADS must assemble all m blocks with strict parity.

    Covers both:
      1. T7L4 non-resting zonal jet (35 m/s) with m=n=2 temperature forcing (skipped if cyclic stride
         uses requested nthreads_asm=4 instead of actual omp_get_num_threads()=1 or 2).
      2. T23L4 non-resting zonal jet (35 m/s) at the seam of the dense Schur block (cutoff 20),
         forcing m=2 across n=19..22 (seam) and m=22 (block-tridiagonal tail only, m > cutoff).
    """
    tests_dir = str(Path(__file__).resolve().parent)
    worker_script = r"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, sys.argv[1])
out_dir = Path(sys.argv[2])

from conftest import make_zonal_basic_state
from openlbm import DryLBM, SolverType


def real_idx_table(T: int) -> list[int]:
    m_real_off = [0] * (T + 2)
    off = T + 1
    for m in range(1, T + 1):
        m_real_off[m] = off
        off += 2 * (T - m + 1)
    return m_real_off


# Case 1: T7L4 non-resting zonal jet (35 m/s), m=n=2 temperature forcing
with DryLBM(truncation=7, nlev=4) as model:
    bs = make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=35.0)
    model.set_basic_state(**bs)
    T = model.truncation
    m2_n2_re = 3 * T + 1
    f_m2 = np.zeros(model.state_size, dtype=np.float64)
    f_m2[2 * model.nlev * model.nmodes + (model.nlev // 2) * model.nmodes + m2_n2_re] = 1e-5

    x_m2, info_m2 = model.solve_steady_spec(
        f_m2, tol=1e-11, max_iter=200, restart=40, solver=SolverType.GMRES
    )
    assert info_m2.converged, f"T7L4 m=2 solve failed: {info_m2}"
    assert info_m2.iterations >= 1
    assert np.all(np.isfinite(x_m2)), f"Non-finite entries in T7L4 m=2 solution: {int(np.sum(~np.isfinite(x_m2)))}"
    Lz_m2 = model.apply_operator(x_m2)
    assert np.all(np.isfinite(Lz_m2)), f"Non-finite entries in L(x) for T7L4 m=2"
    res_m2 = float(np.linalg.norm(Lz_m2 + f_m2) / np.linalg.norm(f_m2))
    assert res_m2 < 1e-10, f"T7L4 m=2 true residual too high: {res_m2:.3e}"

    # Verify m=2 block is active and no leakage into other m blocks
    m2_start = 3 * T + 1
    m2_end = m2_start + 2 * (T - 1)
    x_fields = x_m2.reshape(3 * model.nlev + 1, model.nmodes)
    m2_norm = float(np.linalg.norm(x_fields[:, m2_start:m2_end]))
    assert m2_norm > 0.0
    other_max = float(
        max(
            np.max(np.abs(x_fields[:, :m2_start])),
            np.max(np.abs(x_fields[:, m2_end:])),
        )
    )
    assert other_max <= 1e-13 * m2_norm, f"Unexpected cross-m leakage in T7L4 m=2: {other_max:.3e}"
    np.save(out_dir / "x_m2.npy", x_m2)

# Case 2: T23L4 non-resting zonal jet (35 m/s) with OPENLBM_SCHUR_CUTOFF=20
with DryLBM(truncation=23, nlev=4) as model:
    bs = make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=35.0)
    model.set_basic_state(**bs)
    T = model.truncation
    K = model.nlev
    nmodes = model.nmodes
    m_off = real_idx_table(T)
    f_seam = np.zeros(model.state_size, dtype=np.float64)

    # Force m=2 across the seam (n=19, 20 in the dense Schur block; n=21, 22 in the tail)
    for idx_n, n in enumerate((19, 20, 21, 22)):
        ri = m_off[2] + 2 * (n - 2)
        f_seam[(2 * K + (K // 2)) * nmodes + ri] = 1e-5 * (1.0 + 0.1 * idx_n)
        f_seam[(2 * K + (K // 2)) * nmodes + ri + 1] = -0.5e-5 * (1.0 + 0.05 * idx_n)

    # Force m=22 (pure paired BTD tail, m > n_schur=20, also m % 4 == 2)
    for idx_n, n in enumerate((22, 23)):
        ri = m_off[22] + 2 * (n - 22)
        f_seam[(2 * K + (K // 2)) * nmodes + ri] = 0.8e-5 * (1.0 + 0.1 * idx_n)
        f_seam[(2 * K + (K // 2)) * nmodes + ri + 1] = 0.4e-5 * (1.0 - 0.1 * idx_n)

    x_seam, info_seam = model.solve_steady_spec(
        f_seam, tol=1e-11, max_iter=200, restart=40, solver=SolverType.GMRES
    )
    assert info_seam.converged, f"T23L4 paired-Schur seam solve failed: {info_seam}"
    assert info_seam.iterations >= 1
    assert np.all(np.isfinite(x_seam)), f"Non-finite entries in T23L4 seam solution: {int(np.sum(~np.isfinite(x_seam)))}"
    Lz_seam = model.apply_operator(x_seam)
    assert np.all(np.isfinite(Lz_seam)), "Non-finite entries in L(x) for T23L4 seam"
    res_seam = float(np.linalg.norm(Lz_seam + f_seam) / np.linalg.norm(f_seam))
    assert res_seam < 1e-10, f"T23L4 paired-Schur seam true residual too high: {res_seam:.3e}"
    np.save(out_dir / "x_seam.npy", x_seam)
"""

    def run_case(
        tag: str, omp_num_threads: int, omp_thread_limit: int
    ) -> tuple[np.ndarray, np.ndarray]:
        case_dir = tmp_path / tag
        case_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["OPENLBM_SCHUR_CUTOFF"] = "20"
        env["OMP_NUM_THREADS"] = str(omp_num_threads)
        env["OMP_THREAD_LIMIT"] = str(omp_thread_limit)
        proc = subprocess.run(
            [sys.executable, "-c", worker_script, tests_dir, str(case_dir)],
            check=False,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, (
            f"Subprocess {tag} (OMP_NUM_THREADS={omp_num_threads}, OMP_THREAD_LIMIT={omp_thread_limit}) failed:\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
        return np.load(case_dir / "x_m2.npy"), np.load(case_dir / "x_seam.npy")

    def assert_field_parity(
        tag: str,
        label: str,
        x: np.ndarray,
        x_ref: np.ndarray,
        nlev: int,
        nmodes: int,
    ) -> None:
        assert np.all(np.isfinite(x)), f"{tag} {label} contains non-finite values"
        global_rel = float(np.linalg.norm(x - x_ref) / np.linalg.norm(x_ref))
        assert global_rel < 1e-11, f"{tag} {label} global relative L2 diff: {global_rel:.3e}"
        # Compare each physical variable on its own scale: [vor, div, T, pi] span ~6 orders of
        # magnitude (e.g. ||div||_inf ~ 1e-6 vs ||T||_inf ~ 1 K), so a flat scalar atol is both
        # orders of magnitude too loose for vor/div and tighter than GMRES tol * ||T||_inf on T
        # under O(eps) OpenMP batch-width SIMD variation in apply_operator.
        field_slices = (
            ("vor", 0, nlev * nmodes),
            ("div", nlev * nmodes, 2 * nlev * nmodes),
            ("T", 2 * nlev * nmodes, 3 * nlev * nmodes),
            ("pi", 3 * nlev * nmodes, (3 * nlev + 1) * nmodes),
        )
        for fname, start, stop in field_slices:
            xf = x[start:stop]
            xf_ref = x_ref[start:stop]
            df = xf - xf_ref
            ref_l2 = float(np.linalg.norm(xf_ref))
            ref_inf = float(np.max(np.abs(xf_ref)))
            assert ref_l2 > 0.0 and ref_inf > 0.0, (
                f"{label} reference field {fname} unexpectedly zero"
            )
            field_l2_rel = float(np.linalg.norm(df) / ref_l2)
            field_inf_rel = float(np.max(np.abs(df)) / ref_inf)
            assert field_l2_rel < 1e-11, (
                f"{tag} {label} field {fname} relative L2 diff: {field_l2_rel:.3e}"
            )
            assert field_inf_rel < 1e-11, (
                f"{tag} {label} field {fname} normalized Linf diff: {field_inf_rel:.3e}"
            )
            np.testing.assert_allclose(
                xf,
                xf_ref,
                rtol=1e-11,
                atol=1e-11 * ref_inf,
                err_msg=f"{tag} {label} field {fname} componentwise parity mismatch",
            )

    x_m2_ref, x_seam_ref = run_case("ref_1_1", omp_num_threads=1, omp_thread_limit=1)
    assert np.all(np.isfinite(x_m2_ref)) and np.linalg.norm(x_m2_ref) > 0.0
    assert np.all(np.isfinite(x_seam_ref)) and np.linalg.norm(x_seam_ref) > 0.0

    for tag, req, lim in (("cap_4_1", 4, 1), ("cap_4_2", 4, 2), ("full_4_4", 4, 4)):
        x_m2, x_seam = run_case(tag, omp_num_threads=req, omp_thread_limit=lim)
        assert_field_parity(tag, "T7L4 m=2", x_m2, x_m2_ref, nlev=4, nmodes=8 * 8)
        assert_field_parity(
            tag, "T23L4 paired-Schur seam", x_seam, x_seam_ref, nlev=4, nmodes=24 * 24
        )


@pytest.mark.skipif(
    os.environ.get("OPENLBM_RUN_BENCHMARKS") != "1",
    reason="opt-in T42L20 3D timing benchmark; set OPENLBM_RUN_BENCHMARKS=1 to run",
)
def test_benchmark_steady_solver_3d_basic_state_t42l20_equilibrated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opt-in benchmark verifying T42L20 3D equilibrated full-Schur timing (<5s init, <30s sparse solve) and accuracy."""
    monkeypatch.setenv("OPENLBM_SCHUR_CUTOFF", "42")
    with DryLBM(truncation=42, nlev=20) as model:
        bs = make_3d_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=20.0)

        t0 = time.perf_counter()
        model.set_basic_state(**bs)
        init_sec = time.perf_counter() - t0
        # Equilibrated float32 Schur factorization avoids x86_64 subnormal traps (~0.45s vs >5s unscaled)
        assert init_sec < 5.0, (
            f"T42L20 3D set_basic_state too slow (possible subnormal traps): {init_sec:.3f}s"
        )

        # Sparse single-mode forcing at (m=1, n=1) real component (offset T + 1)
        f_sparse = np.zeros(model.state_size, dtype=np.float64)
        f_sparse[
            2 * model.nlev * model.nmodes
            + (model.nlev // 2) * model.nmodes
            + (model.truncation + 1)
        ] = 1e-5
        t_sp0 = time.perf_counter()
        x_sparse, info_sparse = model.solve_steady_spec(
            f_sparse, tol=1e-9, max_iter=500, restart=60, solver=SolverType.GMRES
        )
        sparse_sec = time.perf_counter() - t_sp0
        assert info_sparse.converged, f"T42L20 3D sparse forcing did not converge: {info_sparse}"
        assert np.all(np.isfinite(x_sparse))
        sparse_res = float(
            np.linalg.norm(model.apply_operator(x_sparse) + f_sparse) / np.linalg.norm(f_sparse)
        )
        assert sparse_res < 1e-8, f"T42L20 3D sparse true residual too high: {sparse_res:.3e}"
        assert sparse_sec < 30.0, f"T42L20 3D sparse solve too slow: {sparse_sec:.3f}s"

        # Full tropical Gill heating response on T42L20 3D basic state
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.5)
        f_spec = model.state_grid_to_spec(T=Q)
        x_spec, info = model.solve_steady_spec(
            f_spec, tol=1e-9, max_iter=500, restart=60, solver=SolverType.GMRES
        )
        assert info.pinned_converged, f"T42L20 3D gauge-pinned solve did not converge: {info}"
        assert info.pinned_rel_residual < 1e-8, (
            f"T42L20 3D pinned residual too high: {info.pinned_rel_residual:.3e}"
        )
        res = model.apply_operator(x_spec) + f_spec
        pi0_idx = 3 * model.nlev * model.nmodes
        res_pinned = res.copy()
        res_pinned[pi0_idx] -= 1e-6 * x_spec[pi0_idx]
        pinned_res = float(np.linalg.norm(res_pinned) / np.linalg.norm(f_spec))
        assert pinned_res < 1e-8, f"T42L20 3D true gauge-pinned residual too high: {pinned_res:.3e}"


@pytest.mark.parametrize("hdiff_order", [1, 2, 4])
def test_momentum_hdiff_conserves_solid_body_rotation(hdiff_order: int) -> None:
    """Verify n=1 solid-body rotation is undamped by momentum hdiff while n=T and scalar T are preserved."""
    T_trunc = 21
    nlev = 5
    efold_sec = 86400.0
    rate_T = 1.0 / efold_sec
    zeros = np.zeros(nlev, dtype=np.float64)

    with DryLBM(
        truncation=T_trunc,
        nlev=nlev,
        hdiff_order=hdiff_order,
        hdiff_efold_sec=efold_sec,
        rayleigh_vor=zeros,
        rayleigh_div=zeros,
        newtonian_T=zeros,
        pi_damping=0.0,
    ) as model:
        nm = model.nmodes
        vor_off = 0
        div_off = nlev * nm
        T_off = 2 * nlev * nm

        # Real-storage indices: m=0 has idx = n; m=1 has idx = (T+1) + 2*(n-1) for Re part
        idx_m0_n1 = 1
        idx_m0_n2 = 2
        idx_m0_nT = T_trunc
        idx_m1_n1_re = T_trunc + 1

        ref_n2 = float(T_trunc * (T_trunc + 1))
        ratio_1 = 2.0 / ref_n2
        ratio_2 = 6.0 / ref_n2
        expected_mom_n2 = (
            rate_T * (ratio_2**hdiff_order - ratio_1**hdiff_order) / (1.0 - ratio_1**hdiff_order)
        )
        expected_T_n1 = rate_T * (ratio_1**hdiff_order)

        def diag_rate(field_offset: int, mode_idx: int) -> float:
            x = np.zeros(model.state_size, dtype=np.float64)
            pos = field_offset + mode_idx  # level k = 0
            x[pos] = 1.0
            Lx = model.apply_operator(x)
            return float(-Lx[pos])

        # Check both resting fast-path (is_rest=True) and general 3D/zonal path (is_rest=False with zero wind)
        for use_general_path in (False, True):
            if use_general_path:
                shape3 = (nlev, model.nlat, model.nlon)
                shape2 = (model.nlat, model.nlon)
                model.set_basic_state(
                    u=np.zeros(shape3, dtype=np.float64),
                    v=np.zeros(shape3, dtype=np.float64),
                    T=np.full(shape3, 280.0, dtype=np.float64),
                    ps=np.full(shape2, 101325.0, dtype=np.float64),
                )
            else:
                model.set_basic_state_rest()

            # Solid-body rotation (n=1, both m=0 and m=1) must have zero momentum hyper-diffusion
            assert abs(diag_rate(vor_off, idx_m0_n1)) < 1e-18
            assert abs(diag_rate(div_off, idx_m0_n1)) < 1e-18
            assert abs(diag_rate(vor_off, idx_m1_n1_re)) < 1e-18
            assert abs(diag_rate(div_off, idx_m1_n1_re)) < 1e-18

            # n=2 momentum rate must match (ratio_2^p - ratio_1^p) / (1 - ratio_1^p) * rate_T
            assert diag_rate(vor_off, idx_m0_n2) == pytest.approx(
                expected_mom_n2, rel=1e-11, abs=1e-18
            )
            assert diag_rate(div_off, idx_m0_n2) == pytest.approx(
                expected_mom_n2, rel=1e-11, abs=1e-18
            )

            # Truncation wavenumber n=T momentum rate must still equal rate_T = 1 / hdiff_efold_sec
            assert diag_rate(vor_off, idx_m0_nT) == pytest.approx(rate_T, rel=1e-11, abs=1e-18)
            assert diag_rate(div_off, idx_m0_nT) == pytest.approx(rate_T, rel=1e-11, abs=1e-18)

            # Scalar temperature hyper-diffusion at n=1 and n=T must remain unchanged
            assert diag_rate(T_off, idx_m0_n1) == pytest.approx(expected_T_n1, rel=1e-11, abs=1e-18)
            assert diag_rate(T_off, idx_m0_nT) == pytest.approx(rate_T, rel=1e-11, abs=1e-18)


@pytest.mark.parametrize("use_zonal_jet", [False, True])
def test_preconditioner_stability_with_zero_rayleigh_vor(use_zonal_jet: bool) -> None:
    """Verify preconditioner and steady solver stay finite and converge when rayleigh_vor is zero."""
    nlev = 5
    with DryLBM(
        truncation=10,
        nlev=nlev,
        rayleigh_vor=np.zeros(nlev, dtype=np.float64),
    ) as model:
        if use_zonal_jet:
            bs = make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=15.0)
            model.set_basic_state(**bs)
        else:
            model.set_basic_state_rest()

        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.5)
        f_spec = model.state_grid_to_spec(T=Q)
        x_spec, info = model.solve_steady_spec(
            f_spec, tol=1e-6, max_iter=400, restart=50, solver=SolverType.GMRES
        )

        assert np.all(np.isfinite(x_spec)), (
            "Steady solution contains non-finite values with rayleigh_vor=0"
        )
        assert info.converged, (
            f"GMRES with rayleigh_vor=0 (jet={use_zonal_jet}) did not converge: {info}"
        )
        true_res = float(
            np.linalg.norm(model.apply_operator(x_spec) + f_spec) / np.linalg.norm(f_spec)
        )
        assert true_res < 1e-5, f"Steady residual too high with rayleigh_vor=0: {true_res:.3e}"


@pytest.mark.parametrize("T_trunc", [1, 2, 5])
@pytest.mark.parametrize("solver", [SolverType.GMRES, SolverType.BICGSTAB])
def test_degenerate_omega_zero_compatible_rhs(T_trunc: int, solver: SolverType) -> None:
    """Handle degenerate m=1,n=1 vorticity block at omega=0 without altering L, with compatible RHS."""
    lib = get_lib().lib
    nlev = 2
    zeros = np.zeros(nlev, dtype=np.float64)
    dbl_p = ctypes.POINTER(ctypes.c_double)

    cfg = OpenLBMConfigV2()
    assert lib.openlbm_default_config_v2(ctypes.byref(cfg), ctypes.sizeof(cfg), T_trunc, nlev) == 0
    cfg.omega = 0.0
    cfg.rayleigh_vor = zeros.ctypes.data_as(dbl_p)
    cfg.rayleigh_div = zeros.ctypes.data_as(dbl_p)

    handle = lib.openlbm_create_v2(ctypes.byref(cfg))
    assert handle, f"openlbm_create_v2 failed for T={T_trunc}, omega=0"
    try:
        nmodes = int(lib.openlbm_get_nmodes(handle))
        state_size = int(lib.openlbm_get_state_size(handle))

        def apply_L(x_in: np.ndarray) -> np.ndarray:
            y_out = np.zeros(state_size, dtype=np.float64)
            rc = lib.openlbm_apply_operator(
                handle, x_in.ctypes.data_as(dbl_p), y_out.ctypes.data_as(dbl_p)
            )
            assert rc == 0
            return y_out

        # 1. Physical operator must remain exact: n=1 vorticity (m=0 and m=1) has zero damping
        for vor_idx in (1, T_trunc + 1):
            x_v = np.zeros(state_size, dtype=np.float64)
            x_v[vor_idx] = 1.0
            assert float(np.linalg.norm(apply_L(x_v))) == 0.0

        # At T=1, scalar T at n=1 still has unshifted hdiff rate 1/hdiff_efold_sec + newtonian_T
        if T_trunc == 1:
            T_off = 2 * nlev * nmodes
            x_t0 = np.zeros(state_size, dtype=np.float64)
            x_t0[T_off + 0] = 1.0
            x_t1 = np.zeros(state_size, dtype=np.float64)
            x_t1[T_off + 1] = 1.0
            rate_t0 = float(-apply_L(x_t0)[T_off + 0])
            rate_t1 = float(-apply_L(x_t1)[T_off + 1])
            assert (rate_t1 - rate_t0) == pytest.approx(1.0 / cfg.hdiff_efold_sec, rel=1e-11)

        # 2. Compatible RHS from first-layer (m, n) = (0, 0) temperature mode, plus general random compatible RHS
        x_t00 = np.zeros(state_size, dtype=np.float64)
        x_t00[2 * nlev * nmodes + 0] = 1.0
        rng = np.random.default_rng(100 + T_trunc)
        x_rand = rng.standard_normal(state_size)

        for label, x_true in (("T_m0_n0", x_t00), ("random", x_rand)):
            f = -apply_L(x_true)
            f_norm = float(np.linalg.norm(f))
            assert f_norm > 0.0

            x_sol = np.zeros(state_size, dtype=np.float64)
            info = OpenLBMSolveInfo()
            rc = lib.openlbm_solve_steady_spec(
                handle,
                f.ctypes.data_as(dbl_p),
                x_sol.ctypes.data_as(dbl_p),
                1e-10,
                200,
                50,
                int(solver),
                ctypes.byref(info),
            )
            assert rc == 0
            assert np.all(np.isfinite(x_sol)), (
                f"Non-finite solution for T={T_trunc} {solver.name} ({label})"
            )
            assert bool(info.converged), (
                f"Solver did not converge for T={T_trunc} {solver.name} ({label}): {info}"
            )
            assert np.isfinite(info.rel_residual)
            true_res = float(np.linalg.norm(apply_L(x_sol) + f) / f_norm)
            assert true_res < 1e-12, (
                f"True residual too high for T={T_trunc} {solver.name} ({label}): {true_res:.3e}"
            )
    finally:
        lib.openlbm_destroy(handle)


@pytest.mark.parametrize("T_trunc", [1, 10])
@pytest.mark.parametrize("hdiff_order", [1, 2, 4])
def test_legacy_momentum_hdiff_reference_regression(T_trunc: int, hdiff_order: int) -> None:
    """Verify HdiffMomentumMode.LEGACY matches the exact v0.1 unshifted momentum hyper-diffusion reference."""
    nlev = 4
    efold_sec = 86400.0
    rate_T = 1.0 / efold_sec
    zeros = np.zeros(nlev, dtype=np.float64)

    with (
        DryLBM(
            truncation=T_trunc,
            nlev=nlev,
            hdiff_order=hdiff_order,
            hdiff_efold_sec=0.0,
            rayleigh_vor=zeros,
            rayleigh_div=zeros,
            newtonian_T=zeros,
            pi_damping=0.0,
        ) as model_nodiff,
        DryLBM(
            truncation=T_trunc,
            nlev=nlev,
            hdiff_order=hdiff_order,
            hdiff_efold_sec=efold_sec,
            hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
            rayleigh_vor=zeros,
            rayleigh_div=zeros,
            newtonian_T=zeros,
            pi_damping=0.0,
        ) as model_legacy,
        DryLBM(
            truncation=T_trunc,
            nlev=nlev,
            hdiff_order=hdiff_order,
            hdiff_efold_sec=efold_sec,
            hdiff_momentum_mode="legacy",
            rayleigh_vor=zeros,
            rayleigh_div=zeros,
            newtonian_T=zeros,
            pi_damping=0.0,
        ) as model_legacy_str,
        DryLBM(
            truncation=T_trunc,
            nlev=nlev,
            hdiff_order=hdiff_order,
            hdiff_efold_sec=efold_sec,
            hdiff_momentum_mode=HdiffMomentumMode.SHIFTED,
            rayleigh_vor=zeros,
            rayleigh_div=zeros,
            newtonian_T=zeros,
            pi_damping=0.0,
        ) as model_shifted,
    ):
        assert model_legacy.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
        assert model_legacy_str.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
        assert model_shifted.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED

        # Build the analytical v0.1 unshifted diagonal damping vector over [vor, div, T, pi]
        nm = model_legacy.nmodes
        ref_n2 = float(T_trunc * (T_trunc + 1))
        mode_rates = np.zeros(nm, dtype=np.float64)
        idx = 0
        for m in range(T_trunc + 1):
            ncomp = 1 if m == 0 else 2
            for n in range(m, T_trunc + 1):
                r = rate_T * ((n * (n + 1)) / ref_n2) ** hdiff_order if n >= 1 else 0.0
                for c in range(ncomp):
                    mode_rates[idx + c] = r
                idx += ncomp
        assert idx == nm

        # v0.1 applied identical unshifted hyper-diffusion to vor, div, and T (0 on pi)
        diag_legacy = np.zeros(model_legacy.state_size, dtype=np.float64)
        for field_idx in range(3):
            for k in range(nlev):
                off = (field_idx * nlev + k) * nm
                diag_legacy[off : off + nm] = mode_rates

        rng = np.random.default_rng(2026 + 17 * T_trunc + hdiff_order)
        x = rng.standard_normal(model_legacy.state_size)

        # Verify exact operator identity on both resting and zonal-jet basic states
        for use_jet in (False, True):
            if use_jet:
                bs = make_zonal_basic_state(
                    model_legacy.lat, model_legacy.lon, model_legacy.sigma, u_jet_ms=15.0
                )
                for m_obj in (model_nodiff, model_legacy, model_legacy_str, model_shifted):
                    m_obj.set_basic_state(**bs)
            else:
                for m_obj in (model_nodiff, model_legacy, model_legacy_str, model_shifted):
                    m_obj.set_basic_state_rest()

            y_nodiff = model_nodiff.apply_operator(x)
            y_legacy = model_legacy.apply_operator(x)
            y_legacy_str = model_legacy_str.apply_operator(x)

            # String alias and enum must be bit-identical
            np.testing.assert_array_equal(y_legacy, y_legacy_str)

            # L_legacy(x) must match L_nodiff(x) - diag_legacy * x to machine precision
            y_expected = y_nodiff - diag_legacy * x
            np.testing.assert_allclose(y_legacy, y_expected, rtol=1e-12, atol=1e-15)

        # Verify T=1 divergence/vorticity damping contrast and IMEX time-integration parity
        model_legacy.set_basic_state_rest()
        model_legacy_str.set_basic_state_rest()
        model_shifted.set_basic_state_rest()
        div_n1_pos = nlev * nm + 1  # level 0, (m=0, n=1) divergence
        vor_n1_pos = 1  # level 0, (m=0, n=1) vorticity
        expected_n1_rate = rate_T * (2.0 / ref_n2) ** hdiff_order

        x_div1 = np.zeros(model_legacy.state_size, dtype=np.float64)
        x_div1[div_n1_pos] = 1.0
        assert float(-model_legacy.apply_operator(x_div1)[div_n1_pos]) == pytest.approx(
            expected_n1_rate, rel=1e-12, abs=1e-18
        )
        assert abs(float(-model_shifted.apply_operator(x_div1)[div_n1_pos])) < 1e-18

        # Semi-implicit IMEX integration of pure n=1 vorticity (m=0)
        x_vor1 = np.zeros(model_legacy.state_size, dtype=np.float64)
        x_vor1[vor_n1_pos] = 1.0
        dt = 3600.0
        nsteps = 6
        x_leg_end, info_leg = model_legacy.integrate_spec(
            x0_spec=x_vor1, dt=dt, nsteps=nsteps, scheme=TimeScheme.SEMI_IMPLICIT
        )
        x_leg_str_end, info_leg_str = model_legacy_str.integrate_spec(
            x0_spec=x_vor1, dt=dt, nsteps=nsteps, scheme=TimeScheme.SEMI_IMPLICIT
        )
        x_shf_end, info_shf = model_shifted.integrate_spec(
            x0_spec=x_vor1, dt=dt, nsteps=nsteps, scheme=TimeScheme.SEMI_IMPLICIT
        )
        assert info_leg.converged and info_leg_str.converged and info_shf.converged
        np.testing.assert_array_equal(x_leg_end, x_leg_str_end)
        if T_trunc == 1:
            # At T=1 no n=2 mode exists, so (m=0, n=1) vorticity is uncoupled from Coriolis:
            # LEGACY damps by exact Crank-Nicolson factor; SHIFTED preserves amplitude 1.0
            cn_factor = (
                (1.0 - 0.5 * dt * expected_n1_rate) / (1.0 + 0.5 * dt * expected_n1_rate)
            ) ** nsteps
            assert float(x_leg_end[vor_n1_pos]) == pytest.approx(cn_factor, rel=1e-12)
            assert float(x_shf_end[vor_n1_pos]) == pytest.approx(1.0, rel=1e-12)

        # At T=1, verify frozen v0.1 openlbm_create (with nonzero tail padding) preserves LEGACY
        # behavior and openlbm_create_v2 supports both SHIFTED (default) and LEGACY modes
        if T_trunc == 1 and hdiff_order == 2:
            lib = get_lib().lib
            dbl_p = ctypes.POINTER(ctypes.c_double)

            # 1. Frozen v0.1 OpenLBMConfig with explicitly poisoned nonzero tail padding
            if ctypes.sizeof(ctypes.c_void_p) == 8:
                assert ctypes.sizeof(OpenLBMConfig) == 128
            cfg_v1_buf = (ctypes.c_ubyte * ctypes.sizeof(OpenLBMConfig))(
                *([0xAA] * ctypes.sizeof(OpenLBMConfig))
            )
            cfg_v1 = OpenLBMConfig.from_buffer(cfg_v1_buf)
            lib.openlbm_default_config(ctypes.byref(cfg_v1), T_trunc, nlev)
            cfg_v1.hdiff_order = hdiff_order
            cfg_v1.hdiff_efold_sec = efold_sec
            cfg_v1.rayleigh_vor = zeros.ctypes.data_as(dbl_p)
            cfg_v1.rayleigh_div = zeros.ctypes.data_as(dbl_p)
            cfg_v1.newtonian_T = zeros.ctypes.data_as(dbl_p)
            cfg_v1.pi_damping = 0.0
            # Re-poison tail padding bytes after num_threads to simulate an old-header caller
            pad_start = OpenLBMConfig.num_threads.offset + OpenLBMConfig.num_threads.size
            for idx in range(pad_start, ctypes.sizeof(OpenLBMConfig)):
                cfg_v1_buf[idx] = 0xAA
            handle_v1 = lib.openlbm_create(ctypes.byref(cfg_v1))
            assert handle_v1, "v0.1 openlbm_create must ignore nonzero tail padding"
            try:
                y_v1 = np.zeros(model_legacy.state_size, dtype=np.float64)
                rc = lib.openlbm_apply_operator(
                    handle_v1, x.ctypes.data_as(dbl_p), y_v1.ctypes.data_as(dbl_p)
                )
                assert rc == 0
                with DryLBM(
                    truncation=T_trunc,
                    nlev=nlev,
                    vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
                    hdiff_order=hdiff_order,
                    hdiff_efold_sec=efold_sec,
                    hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
                    rayleigh_vor=zeros,
                    rayleigh_div=zeros,
                    newtonian_T=zeros,
                    pi_damping=0.0,
                ) as model_v01_full:
                    model_v01_full.set_basic_state_rest()
                    np.testing.assert_array_equal(y_v1, model_v01_full.apply_operator(x))
            finally:
                lib.openlbm_destroy(handle_v1)

            # 2. Coordinated OpenLBMConfigV2 (default SHIFTED and explicit LEGACY)
            cfg_v2 = OpenLBMConfigV2()
            assert (
                lib.openlbm_default_config_v2(
                    ctypes.byref(cfg_v2), ctypes.sizeof(cfg_v2), T_trunc, nlev
                )
                == 0
            )
            assert cfg_v2.hdiff_momentum_mode == int(HdiffMomentumMode.SHIFTED)
            cfg_v2.hdiff_order = hdiff_order
            cfg_v2.hdiff_efold_sec = efold_sec
            cfg_v2.rayleigh_vor = zeros.ctypes.data_as(dbl_p)
            cfg_v2.rayleigh_div = zeros.ctypes.data_as(dbl_p)
            cfg_v2.newtonian_T = zeros.ctypes.data_as(dbl_p)
            cfg_v2.pi_damping = 0.0

            handle_v2_shf = lib.openlbm_create_v2(ctypes.byref(cfg_v2))
            assert handle_v2_shf
            try:
                y_v2_shf = np.zeros(model_shifted.state_size, dtype=np.float64)
                assert (
                    lib.openlbm_apply_operator(
                        handle_v2_shf, x.ctypes.data_as(dbl_p), y_v2_shf.ctypes.data_as(dbl_p)
                    )
                    == 0
                )
                np.testing.assert_array_equal(y_v2_shf, model_shifted.apply_operator(x))
            finally:
                lib.openlbm_destroy(handle_v2_shf)

            cfg_v2.hdiff_momentum_mode = int(HdiffMomentumMode.LEGACY)
            handle_v2_leg = lib.openlbm_create_v2(ctypes.byref(cfg_v2))
            assert handle_v2_leg
            try:
                y_v2_leg = np.zeros(model_legacy.state_size, dtype=np.float64)
                assert (
                    lib.openlbm_apply_operator(
                        handle_v2_leg, x.ctypes.data_as(dbl_p), y_v2_leg.ctypes.data_as(dbl_p)
                    )
                    == 0
                )
                np.testing.assert_array_equal(y_v2_leg, model_legacy.apply_operator(x))
            finally:
                lib.openlbm_destroy(handle_v2_leg)

            # Steady solve at T=1 in LEGACY mode with a compatible n=1 divergence forcing
            f_leg = -model_legacy.apply_operator(x_div1)
            x_sol, s_info = model_legacy.solve_steady_spec(
                f_leg, tol=1e-10, max_iter=100, restart=20, solver=SolverType.GMRES
            )
            assert s_info.converged
            true_res = float(
                np.linalg.norm(model_legacy.apply_operator(x_sol) + f_leg) / np.linalg.norm(f_leg)
            )
            assert true_res < 1e-10


def test_inviscid_mass_conservation_and_3d_pi0_tendency() -> None:
    """Verify 10-day inviscid dry-air mass conservation and 3D physical y_pi[0] preservation."""
    # 1. 10-day inviscid dry-air mass conservation from a uniform +100 Pa perturbation
    zero_prof = np.zeros(5, dtype=np.float64)
    with DryLBM(
        truncation=10,
        nlev=5,
        rayleigh_vor=zero_prof,
        rayleigh_div=zero_prof,
        newtonian_T=zero_prof,
        hdiff_efold_sec=0.0,
        pi_damping=0.0,
    ) as model:
        model.set_basic_state_rest()
        ps0 = np.full((model.nlat, model.nlon), 100.0, dtype=np.float64)
        x0 = model.state_grid_to_spec(ps=ps0)

        for scheme, dt, nsteps in (
            (TimeScheme.SEMI_IMPLICIT, 1800.0, 480),
            (TimeScheme.RK4, 180.0, 4800),
        ):
            x_end, info = model.integrate_spec(x0_spec=x0, dt=dt, nsteps=nsteps, scheme=scheme)
            assert info.converged
            mean_ps = float(np.mean(model.state_spec_to_grid(x_end)["ps"]))
            err_pa = abs(mean_ps - 100.0)
            assert err_pa < 1e-10, (
                f"{scheme.name} 10-day inviscid mass drift too large: "
                f"mean(ps')={mean_ps:.15f} Pa (err={err_pa:.3e} Pa)"
            )

    # 2. Physical global-mean y_pi[0] preservation on a 3D basic state with grad(ps_bar) != 0
    with DryLBM(truncation=10, nlev=5, pi_damping=0.0) as model:
        bs = make_3d_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=20.0)
        lat_rad = np.deg2rad(model.lat)
        lon_rad = np.deg2rad(model.lon)
        # Smooth exact degree-2 spherical harmonic in ln(ps_bar) for analytical grad(ln ps_bar)
        alpha = 0.03
        ln_ps_anom = alpha * (np.cos(lat_rad)[:, None] ** 2) * np.cos(2.0 * lon_rad)[None, :]
        bs["ps"] = np.ascontiguousarray(101325.0 * np.exp(ln_ps_anom), dtype=np.float64)
        model.set_basic_state(**bs)

        # Barotropic zonal wind perturbation with pi' = 0 (so x_pi[0] == 0)
        u_2d = 5.0 * np.cos(lat_rad)[:, None] * np.sin(2.0 * lon_rad)[None, :]
        u_p = np.broadcast_to(u_2d[None, :, :], (model.nlev, model.nlat, model.nlon)).copy()
        v_p = np.zeros_like(u_p)
        vor_spec, div_spec = model.uv_to_vordiv(u_p, v_p)
        knm = model.nlev * model.nmodes
        x_spec = np.zeros(model.state_size, dtype=np.float64)
        x_spec[:knm] = vor_spec.ravel()
        x_spec[knm : 2 * knm] = div_spec.ravel()
        pi0_idx = 3 * knm
        assert x_spec[pi0_idx] == 0.0

        y_spec = model.apply_operator(x_spec)
        y_pi0 = float(y_spec[pi0_idx])

        # Analytical grad(ln ps_bar) for ln(ps_bar) = ln(p0) + alpha * cos^2(lat) * cos(2 * lon),
        # and dpi_dt_grid = -sum_k dsigma_k * (div'_k + u'_k * d(ln ps_bar)/dx + v'_k * d(ln ps_bar)/dy).
        a_earth = 6.371e6
        dlnps_dx = (
            (-2.0 * alpha / a_earth) * np.cos(lat_rad)[:, None] * np.sin(2.0 * lon_rad)[None, :]
        )
        dlnps_dy = (
            (-2.0 * alpha / a_earth)
            * (np.cos(lat_rad) * np.sin(lat_rad))[:, None]
            * np.cos(2.0 * lon_rad)[None, :]
        )
        g_p = model.state_spec_to_grid(x_spec)
        # Reconstruct exact dpi_dt_grid using model's own spectral-filtered u', v', and div'
        # (for barotropic wind independent of k, sum_k dsigma_k = 1).
        dpi_dt_grid = -(g_p["div"][0] + g_p["u"][0] * dlnps_dx + g_p["v"][0] * dlnps_dy)
        expected_y_pi0 = float(model.grid_to_spec_2d(dpi_dt_grid)[0])

        assert abs(expected_y_pi0) > 1e-10, (
            f"Expected non-zero 3D y_pi[0], got {expected_y_pi0:.3e}"
        )
        rel_err = abs(y_pi0 - expected_y_pi0) / abs(expected_y_pi0)
        assert rel_err < 1e-12, (
            f"3D physical y_pi[0] mismatch: got {y_pi0:.15e}, expected {expected_y_pi0:.15e} "
            f"(rel_err={rel_err:.3e})"
        )

    # 3. Verify explicit pi_damping > 0 is applied additively on 3D path and exactly on resting path
    pi_damp = 2.5e-6
    with DryLBM(truncation=10, nlev=5, pi_damping=pi_damp) as model:
        model.set_basic_state_rest()
        x_pi0_only = np.zeros(model.state_size, dtype=np.float64)
        pi0_idx = 3 * model.nlev * model.nmodes
        x_pi0_only[pi0_idx] = 1e-3
        y_rest = model.apply_operator(x_pi0_only)
        np.testing.assert_allclose(
            y_rest[pi0_idx], -pi_damp * x_pi0_only[pi0_idx], rtol=1e-14, atol=0.0
        )

        model.set_basic_state(**bs)
        x_with_pi0 = x_spec.copy()
        x_with_pi0[pi0_idx] = 1e-3
        y_3d_damped = model.apply_operator(x_with_pi0)
        expected_damped = expected_y_pi0 - pi_damp * x_with_pi0[pi0_idx]
        np.testing.assert_allclose(y_3d_damped[pi0_idx], expected_damped, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("residual_norm", ["unscaled", "energy_scaled"])
@pytest.mark.parametrize("solver", [SolverType.GMRES, SolverType.BICGSTAB])
def test_incompatible_mass_source_forcing_not_reported_converged(
    solver: SolverType, residual_norm: str
) -> None:
    """Physical and pinned residuals scale consistently across raw/energy norms for compatible & incompatible pi0.

    Covers both GMRES and BiCGSTAB under both ``residual_norm='unscaled'`` and
    ``residual_norm='energy_scaled'`` for:
      1. Pure incompatible global-mean mass source at ``pi_damping=0``.
      2. Mixed thermal + incompatible global-mean mass source at ``pi_damping=0``
         (where scaled and unscaled relative residuals differ substantially).
      3. Compatible non-zero-mode thermal forcing at ``pi_damping=0``.
      4. Compatible global-mean mass source with explicit physical ``pi_damping=1e-6``.
    """
    with DryLBM(truncation=3, nlev=2, pi_damping=0.0) as model:
        model.set_basic_state_rest()
        weights = _build_equation_scale_weights(model)
        pi0_idx = 3 * model.nlev * model.nmodes

        def _norm_vec(v: np.ndarray) -> float:
            if residual_norm == "energy_scaled":
                return float(np.linalg.norm(weights * v))
            return float(np.linalg.norm(v))

        # 1. Pure incompatible global-mean mass source at pi_damping=0
        f_pi0 = np.zeros(model.state_size, dtype=np.float64)
        f_pi0[pi0_idx] = 1e-8
        x_pi0, info_pi0 = model.solve_steady_spec(
            f_pi0, tol=1e-8, max_iter=100, solver=solver, residual_norm=residual_norm
        )

        # Gauge-pinned solve sets x_pi0 = f_pi0 / 1e-6 = 0.01 with zero pinned residual,
        # while the physical operator L(x) + f has relative residual exactly 1.0 in either norm.
        np.testing.assert_allclose(x_pi0[pi0_idx], 0.01, rtol=1e-12, atol=0.0)
        phys_res_vec = model.apply_operator(x_pi0) + f_pi0
        expected_phys_abs = _norm_vec(phys_res_vec)
        expected_phys_rel = expected_phys_abs / _norm_vec(f_pi0)
        np.testing.assert_allclose(expected_phys_rel, 1.0, rtol=1e-14, atol=0.0)

        assert info_pi0.residual_norm == residual_norm
        assert info_pi0.converged is False, (
            f"{solver.name}/{residual_norm} falsely reported physical convergence: {info_pi0}"
        )
        np.testing.assert_allclose(info_pi0.rel_residual, 1.0, rtol=1e-13, atol=0.0)
        np.testing.assert_allclose(info_pi0.abs_residual, expected_phys_abs, rtol=1e-13, atol=0.0)
        assert info_pi0.pinned_converged is True, (
            f"{solver.name}/{residual_norm} pinned solve should converge: {info_pi0}"
        )
        assert info_pi0.pinned_rel_residual < 1e-12
        assert info_pi0.pinned_abs_residual < 1e-18

        # 2. Mixed thermal + incompatible pi0 forcing at pi_damping=0:
        #    scaled vs unscaled physical relative residuals differ because w_pi0 (~290) >> w_T (~1.5).
        f_mixed = np.zeros(model.state_size, dtype=np.float64)
        f_mixed[2 * model.nlev * model.nmodes + 2] = 1e-5
        f_mixed[pi0_idx] = 1e-8
        x_mix, info_mix = model.solve_steady_spec(
            f_mixed, tol=1e-8, max_iter=200, solver=solver, residual_norm=residual_norm
        )
        r_phys_mix = model.apply_operator(x_mix) + f_mixed
        r_pin_mix = r_phys_mix.copy()
        r_pin_mix[pi0_idx] -= 1e-6 * x_mix[pi0_idx]
        exp_mix_phys_abs = _norm_vec(r_phys_mix)
        exp_mix_phys_rel = exp_mix_phys_abs / _norm_vec(f_mixed)
        exp_mix_pin_abs = _norm_vec(r_pin_mix)
        exp_mix_pin_rel = exp_mix_pin_abs / _norm_vec(f_mixed)

        assert info_mix.converged is False
        assert info_mix.pinned_converged is True
        np.testing.assert_allclose(info_mix.abs_residual, exp_mix_phys_abs, rtol=1e-11, atol=1e-22)
        np.testing.assert_allclose(info_mix.rel_residual, exp_mix_phys_rel, rtol=1e-11, atol=1e-15)
        np.testing.assert_allclose(
            info_mix.pinned_abs_residual, exp_mix_pin_abs, rtol=1e-10, atol=1e-18
        )
        np.testing.assert_allclose(
            info_mix.pinned_rel_residual, exp_mix_pin_rel, rtol=1e-10, atol=1e-12
        )
        assert info_mix.pinned_rel_residual <= 1e-8
        assert (
            info_mix.scaled_rel_residual is not None and info_mix.unscaled_rel_residual is not None
        )
        assert info_mix.scaled_rel_residual > 10.0 * info_mix.unscaled_rel_residual

        # 3. Compatible non-zero-mode thermal forcing at pi_damping=0: both physical & pinned converge
        f_compat = np.zeros(model.state_size, dtype=np.float64)
        f_compat[2 * model.nlev * model.nmodes + 2] = 1e-5
        x_compat, info_compat = model.solve_steady_spec(
            f_compat, tol=1e-8, max_iter=200, solver=solver, residual_norm=residual_norm
        )
        r_compat = model.apply_operator(x_compat) + f_compat
        exp_compat_abs = _norm_vec(r_compat)
        exp_compat_rel = exp_compat_abs / _norm_vec(f_compat)
        assert info_compat.converged is True
        assert info_compat.pinned_converged is True
        assert info_compat.rel_residual <= 1e-8
        assert info_compat.pinned_rel_residual <= 1e-8
        np.testing.assert_allclose(info_compat.abs_residual, exp_compat_abs, rtol=1e-10, atol=1e-22)
        np.testing.assert_allclose(info_compat.rel_residual, exp_compat_rel, rtol=1e-10, atol=1e-15)

    # 4. Compatible global-mean mass source with explicit physical pi_damping > 0
    with DryLBM(truncation=3, nlev=2, pi_damping=1e-6) as model:
        model.set_basic_state_rest()
        weights = _build_equation_scale_weights(model)
        pi0_idx = 3 * model.nlev * model.nmodes
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        f_spec[pi0_idx] = 1e-8

        x_spec, info = model.solve_steady_spec(
            f_spec, tol=1e-8, max_iter=100, solver=solver, residual_norm=residual_norm
        )
        np.testing.assert_allclose(x_spec[pi0_idx], 0.01, rtol=1e-12, atol=0.0)
        assert info.residual_norm == residual_norm
        assert info.converged is True, (
            f"{solver.name}/{residual_norm} damped physical solve should converge: {info}"
        )
        assert info.pinned_converged is True
        assert info.rel_residual < 1e-12
        np.testing.assert_allclose(
            info.rel_residual, info.pinned_rel_residual, rtol=1e-14, atol=0.0
        )
        r_vec = model.apply_operator(x_spec) + f_spec
        if residual_norm == "energy_scaled":
            phys_rel_res = float(np.linalg.norm(weights * r_vec) / np.linalg.norm(weights * f_spec))
        else:
            phys_rel_res = float(np.linalg.norm(r_vec) / np.linalg.norm(f_spec))
        assert phys_rel_res < 1e-12


def test_schur_cutoff_observes_live_process_environment() -> None:
    """An inherited cutoff, changed after DLL load, must control subsequent 3D setup."""
    script = r"""
import os
import sys
import numpy as np
from openlbm import DryLBM

key = "OPENLBM_SCHUR_CUTOFF"
with DryLBM(truncation=12, nlev=5, num_threads=1) as model:
    shape = (model.nlev, model.nlat, model.nlon)
    u = np.broadcast_to(15.0 * np.cos(np.radians(model.lat))[None, :, None], shape).copy()
    v = np.zeros_like(u)
    temp = np.broadcast_to((250.0 + 10.0 * model.sigma)[:, None, None], shape).copy()
    ps = np.full(shape[1:], 100000.0)

    def footprint():
        model.set_basic_state(u=u, v=v, T=temp, ps=ps)
        f_warm = np.zeros(model.state_size, dtype=np.float64)
        f_warm[0] = 1e-5
        model.solve_steady_spec(f_warm, max_iter=1)
        return model.memory_bytes

    small = footprint()  # inherited zero before Python imported the native DLL
    os.environ[key] = str(model.truncation)
    full = footprint()
    assert small < full, (small, full)
    for invalid in ("-1", "0junk", "", "9" * 63, "\uff10", "9999"):
        os.environ[key] = invalid
        assert footprint() == full, invalid
    os.environ.pop(key, None)
    assert footprint() == full, "deleted key must restore full cutoff"
    os.environ[key] = "  +0"
    assert footprint() == small, "runtime ASCII whitespace/+ parsing changed"
    os.environ[key] = "0" * 64
    expected = full if sys.platform == "win32" else small
    assert footprint() == expected, "existing bounded Windows input rule changed"
    os.environ[key] = "0"
    assert footprint() == small, "runtime zero cutoff was not restored"
    print("Verified live cutoff mutations", small, full)
"""
    env = {**os.environ, "OPENLBM_SCHUR_CUTOFF": "0"}
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Verified live cutoff mutations" in result.stdout


def test_schur_cutoff_snapshotted_at_binding_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """OPENLBM_SCHUR_CUTOFF must be snapshotted during set_basic_state(), not at first solve."""
    with (
        DryLBM(truncation=12, nlev=5, num_threads=1) as m0,
        DryLBM(truncation=12, nlev=5, num_threads=1) as m12,
    ):
        shape = (m0.nlev, m0.nlat, m0.nlon)
        lat_rad = np.radians(m0.lat)
        u_jet = 35.0 * (1.0 - 0.5 * m0.sigma)[:, None] * (np.sin(2.0 * lat_rad) ** 2)[None, :]
        u = np.broadcast_to(u_jet[:, :, None], shape).copy()
        v = np.zeros_like(u)
        temp = np.broadcast_to((250.0 + 10.0 * m0.sigma)[:, None, None], shape).copy()
        ps = np.full(shape[1:], 100000.0)

        # Bind model 0 under cutoff=0 and model 12 under cutoff=12 (before any solve)
        monkeypatch.setenv("OPENLBM_SCHUR_CUTOFF", "0")
        m0.set_basic_state(u=u, v=v, T=temp, ps=ps)

        monkeypatch.setenv("OPENLBM_SCHUR_CUTOFF", "12")
        m12.set_basic_state(u=u, v=v, T=temp, ps=ps)

        # Now solve BOTH models while OPENLBM_SCHUR_CUTOFF=12 is active in the environment
        forcing_T = np.zeros(shape, dtype=np.float64)
        forcing_T[2, m0.nlat // 2, m0.nlon // 2] = 1e-4

        res0 = m0.solve_steady(forcing_T=forcing_T, tol=1e-10, max_iter=200)
        res12 = m12.solve_steady(forcing_T=forcing_T, tol=1e-10, max_iter=200)

        assert res0["info"].converged
        assert res12["info"].converged
        np.testing.assert_allclose(res0["T"], res12["T"], rtol=1e-6, atol=1e-8)

        # Each model must retain the cutoff snapshotted at binding time
        mem0_warm = m0.memory_bytes
        mem12_warm = m12.memory_bytes
        assert mem0_warm < mem12_warm, (
            f"Expected cutoff=0 warm memory ({mem0_warm}) < cutoff=12 warm memory ({mem12_warm})"
        )
        assert res0["info"].iterations > res12["info"].iterations, (
            f"Expected cutoff=0 iterations ({res0['info'].iterations}) > "
            f"cutoff=12 iterations ({res12['info'].iterations})"
        )

        # Updating precond_max_bytes while OPENLBM_SCHUR_CUTOFF=12 is set must preserve m0's cutoff=0
        assert m0._core.set_precond_max_bytes(m0._handle, 512 * 1024 * 1024) == 0
        res0_after = m0.solve_steady(forcing_T=forcing_T, tol=1e-10, max_iter=200)
        assert res0_after["info"].converged
        assert res0_after["info"].iterations == res0["info"].iterations
        assert m0.memory_bytes == mem0_warm
        assert m0._core.set_precond_max_bytes(m0._handle, 0) == 0
        res0_reset = m0.solve_steady(forcing_T=forcing_T, tol=1e-10, max_iter=200)
        assert res0_reset["info"].converged
        assert res0_reset["info"].iterations == res0["info"].iterations
        assert m0.memory_bytes == mem0_warm


def test_preconditioner_compact_memory_and_schur_cutoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify memory of the dense Schur tables at T42L20, their release, and the cutoff override."""
    mib = 1024.0 * 1024.0
    monkeypatch.delenv("OPENLBM_SCHUR_CUTOFF", raising=False)
    with DryLBM(truncation=42, nlev=20) as m42:
        f42 = np.zeros(m42.state_size, dtype=np.float64)
        f42[1] = 1e-6
        rest_mem0 = m42.memory_bytes / mib
        bs3d = make_3d_basic_state(m42.lat, m42.lon, m42.sigma)
        m42.set_basic_state(**bs3d)
        # Warm the lazy preconditioner so mem_full includes the dense Schur tables
        _ = m42.solve_steady_spec(f42, max_iter=1)
        mem_full = m42.memory_bytes / mib
        # The Schur blocks of all total wavenumbers fit the 1 GiB budget (86 MiB in float32)
        assert mem_full < 150.0, f"T42L20 3D memory too high: {mem_full:.2f} MiB"

        # Switching back to resting state must release the zonal-mean preconditioner tables.
        m42.set_basic_state_rest()
        rest_mem1 = m42.memory_bytes / mib
        assert rest_mem1 < mem_full - 25.0, (
            f"Expected >25 MiB released when switching 3D -> rest, got {mem_full:.2f} -> {rest_mem1:.2f} MiB"
        )
        assert rest_mem0 < 30.0

        # A small cutoff trades iterations for memory.
        monkeypatch.setenv("OPENLBM_SCHUR_CUTOFF", "20")
        m42.set_basic_state(**bs3d)
        _ = m42.solve_steady_spec(f42, max_iter=1)
        mem_cut = m42.memory_bytes / mib
        assert mem_cut < 95.0, f"T42L20 3D memory with cutoff 20 too high: {mem_cut:.2f} MiB"

    with DryLBM(truncation=63, nlev=20) as m63:
        f63 = np.zeros(m63.state_size, dtype=np.float64)
        f63[1] = 1e-6
        bs63 = make_3d_basic_state(m63.lat, m63.lon, m63.sigma)
        m63.set_basic_state(**bs63)
        _ = m63.solve_steady_spec(f63, max_iter=1)
        mem_63 = m63.memory_bytes / mib
        assert mem_63 < 300.0, f"T63L20 3D memory with cutoff 20 too high: {mem_63:.2f} MiB"


def test_steady_gmres_iteration_counts_t21l20(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guard GMRES efficiency: reference counts are 20 (zonal) and about 120 (3D) iterations."""
    monkeypatch.delenv("OPENLBM_SCHUR_CUTOFF", raising=False)
    with DryLBM(truncation=21, nlev=20) as model:
        f_spec = model.state_grid_to_spec(T=make_gill_heating(model.lat, model.lon, model.sigma))
        for make_state, limit in ((make_zonal_basic_state, 30), (make_3d_basic_state, 160)):
            model.set_basic_state(**make_state(model.lat, model.lon, model.sigma))
            _, info = model.solve_steady_spec(f_spec, tol=1e-8, max_iter=400, restart=60)
            assert info.pinned_converged, info
            assert info.iterations <= limit, info


def test_steady_solvers_are_independent_of_forcing_amplitude() -> None:
    """Scaling the forcing must scale the solution: the float32 preconditioner may not under- or overflow."""
    with DryLBM(truncation=10, nlev=6) as model:
        model.set_basic_state(**make_zonal_basic_state(model.lat, model.lon, model.sigma))
        f_spec = model.state_grid_to_spec(T=make_gill_heating(model.lat, model.lon, model.sigma))
        for solver in (SolverType.GMRES, SolverType.BICGSTAB):
            x_ref, ref = model.solve_steady_spec(
                f_spec, tol=1e-10, max_iter=100, restart=40, solver=solver
            )
            assert ref.converged, ref
            for alpha in (1e-40, 1e-20, 1e20, 1e40):
                x, info = model.solve_steady_spec(
                    alpha * f_spec, tol=1e-10, max_iter=100, restart=40, solver=solver
                )
                assert info.converged and abs(info.iterations - ref.iterations) <= 1, (
                    solver,
                    alpha,
                    info,
                )
                assert np.linalg.norm(x / alpha - x_ref) < 1e-8 * np.linalg.norm(x_ref)


def test_resting_state_solves_in_one_iteration() -> None:
    """The preconditioner of a resting state is an exact double-precision inverse."""
    with DryLBM(truncation=21, nlev=10) as model:
        f_spec = model.state_grid_to_spec(T=make_gill_heating(model.lat, model.lon, model.sigma))
        _, info = model.solve_steady_spec(f_spec, tol=1e-10, max_iter=1)
        assert info.converged and info.iterations == 1, info


@pytest.mark.parametrize("cutoff", [None, "20"])
def test_openmp_thread_determinism_t42_schur_and_btd(
    monkeypatch: pytest.MonkeyPatch, cutoff: str | None
) -> None:
    """Verify 1 vs 4 OpenMP threads match at T42L10 with full dense Schur blocks and with a tail n>20."""
    if cutoff is None:
        monkeypatch.delenv("OPENLBM_SCHUR_CUTOFF", raising=False)
    else:
        monkeypatch.setenv("OPENLBM_SCHUR_CUTOFF", cutoff)
    with (
        DryLBM(truncation=42, nlev=10, num_threads=1) as m1,
        DryLBM(truncation=42, nlev=10, num_threads=4) as m4,
    ):
        bs = make_zonal_basic_state(m1.lat, m1.lon, m1.sigma, u_jet_ms=20.0)
        m1.set_basic_state(**bs)
        m4.set_basic_state(**bs)

        Q = make_gill_heating(m1.lat, m1.lon, m1.sigma, amplitude_k_per_day=1.5)
        f_spec = m1.state_grid_to_spec(T=Q)
        s1, info1 = m1.solve_steady_spec(f_spec, tol=1e-9, max_iter=500, restart=60)
        s4, info4 = m4.solve_steady_spec(f_spec, tol=1e-9, max_iter=500, restart=60)
        assert info1.converged and info4.converged, (
            f"T42L10 thread determinism failed: {info1} / {info4}"
        )
        solve_diff = float(np.linalg.norm(s1 - s4) / np.linalg.norm(s1))
        assert solve_diff < 1e-11, f"T42L10 OpenMP 1 vs 4 thread diff: {solve_diff:.3e}"


def test_mixed_schur_btd_seam_and_high_m_matches_full_schur(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate mixed n_schur=20 elimination against a full-Schur reference across the n=20 seam and m>20.

    Uses a strong zonally and hemispherically asymmetric 3D basic state with spectral forcing
    concentrated just below/above n=20 (1<=m<=20, 18<=n<=23) and at m>20 (21<=m<=27), checking:
      1. Independently recomputed physical residual ||L(x) + f|| / ||f|| on the unmodified operator.
      2. Spectral and physical-grid solution agreement against the full-Schur (n_schur=T) reference,
         including specifically in the seam (18<=n<=23) and m>20 mode subsets.
      3. GMRES convergence and iteration ratio relative to the full-Schur reference.
    """
    T = 31
    K = 8

    # Build real spectral index table matching Grid::real_idx(m, n)
    m_real_off = [0] * (T + 2)
    off = T + 1
    for m in range(1, T + 1):
        m_real_off[m] = off
        off += 2 * (T - m + 1)
    assert off == (T + 1) * (T + 1)

    def real_idx(m: int, n: int) -> int:
        return n if m == 0 else m_real_off[m] + 2 * (n - m)

    def build_strong_nonzonal_state(
        lat_deg: np.ndarray, lon_deg: np.ndarray, sigma: np.ndarray
    ) -> dict[str, np.ndarray]:
        bs = make_3d_basic_state(lat_deg, lon_deg, sigma, u_jet_ms=25.0)
        lat_rad = np.deg2rad(lat_deg)
        lon_rad = np.deg2rad(lon_deg)
        jet_asym = (
            3.0
            * np.exp(-0.5 * ((sigma - 0.28) / 0.20) ** 2)[:, None, None]
            * (np.sin(lat_rad)[None, :, None] * (np.cos(lat_rad)[None, :, None] ** 2))
        )
        wave1_u = (
            3.0
            * np.exp(-0.5 * ((sigma - 0.30) / 0.20) ** 2)[:, None, None]
            * (np.sin(2.0 * lat_rad)[None, :, None] ** 2)
            * np.cos(lon_rad - 0.5)[None, None, :]
        )
        wave1_v = (
            1.5
            * np.exp(-0.5 * ((sigma - 0.30) / 0.20) ** 2)[:, None, None]
            * (np.cos(lat_rad)[None, :, None] ** 2)
            * np.sin(lon_rad + 0.3)[None, None, :]
        )
        wave1_T = (
            2.0
            * np.sin(np.pi * np.clip(sigma, 0.0, 1.0))[:, None, None]
            * (np.cos(lat_rad)[None, :, None] ** 2)
            * np.cos(lon_rad + 0.2)[None, None, :]
        )
        wave1_ps = 250.0 * (np.cos(lat_rad)[:, None] ** 2) * np.cos(lon_rad + 0.4)[None, :]
        bs["u"] = np.ascontiguousarray(bs["u"] + jet_asym + wave1_u, dtype=np.float64)
        bs["v"] = np.ascontiguousarray(bs["v"] + wave1_v, dtype=np.float64)
        bs["T"] = np.ascontiguousarray(bs["T"] + wave1_T, dtype=np.float64)
        bs["ps"] = np.ascontiguousarray(bs["ps"] + wave1_ps, dtype=np.float64)
        return bs

    def build_spectral_forcing(
        model: DryLBM, modes: list[tuple[int, int]], seed: int
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        nmodes = model.nmodes
        f = np.zeros(model.state_size, dtype=np.float64)
        vert_prof = np.sin(np.pi * model.sigma)
        for m, n in modes:
            ri = real_idx(m, n)
            for k in range(K):
                amp_T = 2e-5 * vert_prof[k]
                amp_vor = 1e-10 * vert_prof[k]
                f[(2 * K + k) * nmodes + ri] = amp_T * rng.standard_normal()
                f[(2 * K + k) * nmodes + ri + 1] = amp_T * rng.standard_normal()
                f[k * nmodes + ri] = amp_vor * rng.standard_normal()
                f[k * nmodes + ri + 1] = amp_vor * rng.standard_normal()
        return f

    def mode_subset_indices(nmodes: int, modes: list[tuple[int, int]]) -> np.ndarray:
        idx_list: list[int] = []
        for field_idx in range(3 * K + 1):
            base = field_idx * nmodes
            for m, n in modes:
                ri = real_idx(m, n)
                idx_list.append(base + ri)
                if m > 0:
                    idx_list.append(base + ri + 1)
        return np.asarray(idx_list, dtype=np.int64)

    seam_modes = [(m, n) for m in range(1, 21) for n in range(max(m, 18), 24)]
    high_m_modes = [(m, n) for m in range(21, 28) for n in range(m, min(T, m + 4) + 1)]
    combined_modes = seam_modes + high_m_modes

    monkeypatch.setenv("OPENLBM_SCHUR_CUTOFF", "20")
    with DryLBM(truncation=T, nlev=K) as m_mixed:
        bs = build_strong_nonzonal_state(m_mixed.lat, m_mixed.lon, m_mixed.sigma)
        m_mixed.set_basic_state(**bs)
        f_warm = np.zeros(m_mixed.state_size, dtype=np.float64)
        f_warm[0] = 1e-5
        m_mixed.solve_steady_spec(f_warm, max_iter=1)
        mem_mixed = m_mixed.memory_bytes

        monkeypatch.setenv("OPENLBM_SCHUR_CUTOFF", str(T))
        with DryLBM(truncation=T, nlev=K) as m_full:
            m_full.set_basic_state(**bs)
            m_full.solve_steady_spec(f_warm, max_iter=1)
            mem_full = m_full.memory_bytes
            assert mem_mixed < mem_full, (
                f"Expected mixed n_schur=20 memory ({mem_mixed}) < full-Schur memory ({mem_full})"
            )

            seam_idx = mode_subset_indices(m_mixed.nmodes, seam_modes)
            high_m_idx = mode_subset_indices(m_mixed.nmodes, high_m_modes)

            for case_idx, (case_name, modes) in enumerate(
                [
                    ("seam_n20", seam_modes),
                    ("m_gt_20", high_m_modes),
                    ("combined_seam_and_high_m", combined_modes),
                ]
            ):
                f_spec = build_spectral_forcing(m_mixed, modes, seed=200 + case_idx)
                f_norm = float(np.linalg.norm(f_spec))
                assert f_norm > 0.0

                x_mixed, info_mixed = m_mixed.solve_steady_spec(
                    f_spec, tol=1e-8, max_iter=1000, restart=80, residual_norm="unscaled"
                )
                x_full, info_full = m_full.solve_steady_spec(
                    f_spec, tol=1e-8, max_iter=1000, restart=80, residual_norm="unscaled"
                )

                assert info_mixed.pinned_converged, (
                    f"Mixed n_schur=20 gauge-pinned solve did not converge for {case_name}: {info_mixed}"
                )
                assert info_full.pinned_converged, (
                    f"Full-Schur reference gauge-pinned solve did not converge for {case_name}: {info_full}"
                )

                # Independently recomputed non-gauge physical and gauge-pinned residuals on unmodified operator
                pi0_idx = 3 * K * m_mixed.nmodes
                for label, model_ref, x_sol, info_sol in (
                    ("Mixed", m_mixed, x_mixed, info_mixed),
                    ("Full-Schur", m_full, x_full, info_full),
                ):
                    res_vec = model_ref.apply_operator(x_sol) + f_spec
                    phys_res = float(np.linalg.norm(res_vec) / f_norm)
                    np.testing.assert_allclose(
                        info_sol.rel_residual, phys_res, rtol=1e-12, atol=0.0
                    )
                    res_non_gauge = res_vec.copy()
                    res_non_gauge[pi0_idx] = 0.0
                    non_gauge_res = float(np.linalg.norm(res_non_gauge) / f_norm)
                    assert non_gauge_res < 1e-7, (
                        f"{label} non-gauge physical residual too high for {case_name}: {non_gauge_res:.3e}"
                    )
                    res_pinned = res_vec.copy()
                    res_pinned[pi0_idx] -= 1e-6 * x_sol[pi0_idx]
                    pinned_res = float(np.linalg.norm(res_pinned) / f_norm)
                    np.testing.assert_allclose(
                        info_sol.pinned_rel_residual, pinned_res, rtol=1e-12, atol=0.0
                    )
                    assert pinned_res < 1e-7, (
                        f"{label} gauge-pinned residual too high for {case_name}: {pinned_res:.3e}"
                    )

                # Convergence comparison against full-Schur reference
                assert info_mixed.iterations <= int(2.0 * info_full.iterations), (
                    f"Mixed convergence degraded vs full-Schur for {case_name}: "
                    f"{info_mixed.iterations} vs {info_full.iterations} iters"
                )

                # Full spectral state agreement against full-Schur reference
                rel_diff_spec = float(np.linalg.norm(x_mixed - x_full) / np.linalg.norm(x_full))
                assert rel_diff_spec < 1e-6, (
                    f"Mixed vs full-Schur spectral diff too large for {case_name}: {rel_diff_spec:.3e}"
                )

                # Seam (18<=n<=23) and m>20 sub-vector agreement
                for band_name, band_idx in (("seam_band", seam_idx), ("high_m_band", high_m_idx)):
                    ref_band = x_full[band_idx]
                    band_norm = float(np.linalg.norm(ref_band))
                    if band_norm > 0.0:
                        band_err = float(np.linalg.norm(x_mixed[band_idx] - ref_band) / band_norm)
                        assert band_err < 1e-6, (
                            f"Mixed vs full-Schur {band_name} diff too large for {case_name}: {band_err:.3e}"
                        )

                # Physical-grid field agreement
                g_mixed = m_mixed.state_spec_to_grid(x_mixed)
                g_full = m_full.state_spec_to_grid(x_full)
                for field in ("u", "v", "T", "ps"):
                    field_err = float(
                        np.linalg.norm(g_mixed[field] - g_full[field])
                        / np.linalg.norm(g_full[field])
                    )
                    assert field_err < 1e-6, (
                        f"Mixed vs full-Schur grid '{field}' diff too large for {case_name}: {field_err:.3e}"
                    )


def _compile_fp_control_reader(tmp_path: Path) -> Callable[[], int | None] | None:
    """Compile a typed C++ helper that reads the calling thread's MXCSR or FPCR.

    Avoids any libc-specific ``fenv_t`` struct layout or buffer-size assumptions by
    compiling directly against ``<xmmintrin.h>`` (x86/x86_64) or ``mrs fpcr``
    (AArch64). Returns ``None`` if no POSIX C++ compiler is available on PATH.
    """
    if platform.system() == "Windows":
        return None
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        return None

    src_path = tmp_path / "fp_ctrl_helper.cpp"
    suffix = ".dylib" if platform.system() == "Darwin" else ".so"
    lib_path = tmp_path / f"libfp_ctrl_helper{suffix}"
    src_path.write_text(
        r"""
#include <cstdint>
#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 1)
#include <xmmintrin.h>
extern "C" int openlbm_read_fp_ctrl(std::uint64_t* out) {
    // Mask out sticky exception status flags [5:0] to compare control bits (incl. FTZ/DAZ).
    *out = static_cast<std::uint64_t>(_mm_getcsr() & ~0x3FU);
    return 1;
}
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
extern "C" int openlbm_read_fp_ctrl(std::uint64_t* out) {
    std::uint64_t fpcr = 0;
    asm volatile("mrs %0, fpcr" : "=r"(fpcr));
    *out = fpcr;
    return 1;
}
#else
extern "C" int openlbm_read_fp_ctrl(std::uint64_t* out) {
    (void)out;
    return 0;
}
#endif
""",
        encoding="utf-8",
    )

    compile_cmd = [
        cxx,
        "-std=c++20",
        "-shared",
        "-fPIC",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        str(src_path),
        "-o",
        str(lib_path),
    ]
    comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile FP control register test helper:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    lib = ctypes.CDLL(str(lib_path))
    lib.openlbm_read_fp_ctrl.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
    lib.openlbm_read_fp_ctrl.restype = ctypes.c_int

    def _read() -> int | None:
        val = ctypes.c_uint64(0)
        if lib.openlbm_read_fp_ctrl(ctypes.byref(val)) != 1:
            return None
        return int(val.value)

    return _read


def test_3d_basic_state_preserves_caller_fp_state_and_parity(tmp_path: Path) -> None:
    """Verify 3D Schur LU FTZ/DAZ guard preserves caller MXCSR/FPCR and GMRES parity."""
    read_fp_ctrl = _compile_fp_control_reader(tmp_path)
    fp_before = read_fp_ctrl() if read_fp_ctrl is not None else None

    # Record entry-state subnormal arithmetic results so the test preserves
    # whatever FP mode (gradual underflow or FTZ/DAZ) the host started with.
    sub_f32 = np.float32(1e-40)
    sub_f64 = np.float64(1e-315)
    sub_f32_before = float(sub_f32 * np.float32(1.0))
    sub_f64_before = float(sub_f64 * np.float64(1.0))

    with DryLBM(truncation=21, nlev=20, num_threads=4) as model:
        bs = make_3d_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=20.0)
        model.set_basic_state(**bs)

        fp_after_setup = read_fp_ctrl() if read_fp_ctrl is not None else None
        if fp_before is not None:
            assert fp_after_setup == fp_before, (
                f"Caller FP control register mutated by set_basic_state: "
                f"{hex(fp_before)} -> {hex(fp_after_setup)}"
            )
        assert float(sub_f32 * np.float32(1.0)) == sub_f32_before
        assert float(sub_f64 * np.float64(1.0)) == sub_f64_before

        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.5)
        f_spec = model.state_grid_to_spec(T=Q)
        x_spec, info = model.solve_steady_spec(
            f_spec, tol=1e-9, max_iter=500, restart=60, solver=SolverType.GMRES
        )

        fp_after_solve = read_fp_ctrl() if read_fp_ctrl is not None else None
        if fp_before is not None:
            assert fp_after_solve == fp_before, (
                f"Caller FP control register mutated by solve_steady_spec: "
                f"{hex(fp_before)} -> {hex(fp_after_solve)}"
            )
        assert float(sub_f32 * np.float32(1.0)) == sub_f32_before
        assert float(sub_f64 * np.float64(1.0)) == sub_f64_before

        assert info.pinned_converged, f"T21L20 3D GMRES gauge-pinned solve did not converge: {info}"
        assert info.pinned_rel_residual is not None and info.pinned_rel_residual < 1e-8, (
            f"T21L20 3D pinned residual too high: {info.pinned_rel_residual}"
        )
        res = model.apply_operator(x_spec) + f_spec
        f_norm = float(np.linalg.norm(f_spec))
        pi0_idx = 3 * model.nlev * model.nmodes
        res_non_gauge = res.copy()
        res_non_gauge[pi0_idx] = 0.0
        non_gauge_res = float(np.linalg.norm(res_non_gauge) / f_norm)
        assert non_gauge_res < 1e-8, f"T21L20 3D non-gauge residual too high: {non_gauge_res:.3e}"
        res_pinned = res.copy()
        res_pinned[pi0_idx] -= 1e-6 * x_spec[pi0_idx]
        pinned_res = float(np.linalg.norm(res_pinned) / f_norm)
        assert pinned_res < 1e-8, f"T21L20 3D gauge-pinned residual too high: {pinned_res:.3e}"


def test_simmons_burridge_default_l20_vertical_discretization() -> None:
    """Default L20 uses exact CCSR/NIES half-levels and Simmons-Burridge (1981) Eq. (3.11)."""
    expected_sh_tb = np.array(
        [
            0.00,
            0.02,
            0.03,
            0.04,
            0.05,
            0.07,
            0.10,
            0.15,
            0.20,
            0.26,
            0.33,
            0.41,
            0.50,
            0.60,
            0.70,
            0.79,
            0.87,
            0.93,
            0.97,
            0.99,
            1.00,
        ],
        dtype=np.float64,
    )
    with DryLBM(truncation=21, nlev=20) as model:
        assert model.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
        # Default L20 sigma is descending (surface to top), so sigma_half is reversed vs top-to-bottom
        np.testing.assert_allclose(model.sigma_half, expected_sh_tb[::-1], atol=1e-15, rtol=0.0)
        # Top-layer thickness dsigma_tb[0] is model.dsigma[-1] on descending L20
        assert abs(float(model.dsigma[-1]) - 0.02) < 1e-15
        np.testing.assert_allclose(np.sum(model.dsigma), 1.0, atol=1e-15)

        # For uniform divergence D = 1, -(omega_W @ 1) must match -1.0 on all 19 interior levels
        omega_over_p = -(model.omega_W @ np.ones(20, dtype=np.float64))
        interior_err = float(np.max(np.abs(omega_over_p[:-1] - (-1.0))))
        assert interior_err < 1e-12, f"Interior omega/p error too large: {interior_err:.3e}"
        # Top level uses alpha_0 = ln(2)
        assert abs(float(omega_over_p[-1]) - (-np.log(2.0))) < 1e-14


@pytest.mark.parametrize(
    "vertical_scheme",
    [VerticalScheme.SIMMONS_BURRIDGE, VerticalScheme.LEGACY_MIDPOINT],
)
def test_isothermal_dry_energy_conservation(vertical_scheme: VerticalScheme) -> None:
    """Isothermal dry-energy conservation holds to < 1e-13 in both default and legacy schemes."""
    rng = np.random.default_rng(202601)
    T0_val = 250.0
    R = 287.05
    cp = 1004.64
    radius = 6.371e6
    zeros = np.zeros(20, dtype=np.float64)

    with DryLBM(
        truncation=10,
        nlev=20,
        vertical_scheme=vertical_scheme,
        hdiff_efold_sec=0.0,
        rayleigh_vor=zeros,
        rayleigh_div=zeros,
        newtonian_T=zeros,
        pi_damping=0.0,
    ) as model:
        # 1. Exact discrete adjoint identity between hydro_G and omega_W
        D = rng.standard_normal(20)
        T = rng.standard_normal(20)
        lhs = float(np.sum(model.dsigma * D * (model.hydro_G @ T)))
        rhs = float(np.sum(model.dsigma * R * T * (model.omega_W @ D)))
        adj_rel_err = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
        assert adj_rel_err < 1e-13, (
            f"Adjoint identity error ({vertical_scheme.name}): {adj_rel_err:.3e}"
        )

        # 2. Full inviscid operator dE/dt = <x, L(x)>_E == 0 on isothermal resting basic state
        model.set_basic_state_rest(T0_profile=np.full(20, T0_val, dtype=np.float64))

        # Build spectral energy weights per real DOF (n >= 1 modes only; n=0 modes are damped/fixed)
        T_trunc = model.truncation
        nmodes = model.nmodes
        nlev = model.nlev
        n_of_dof = np.zeros(nmodes, dtype=np.int64)
        idx = 0
        for n in range(T_trunc + 1):
            n_of_dof[idx] = n
            idx += 1
        for m in range(1, T_trunc + 1):
            for n in range(m, T_trunc + 1):
                n_of_dof[idx] = n
                n_of_dof[idx + 1] = n
                idx += 2

        # Real-storage factor: m==0 has weight 1, m>=1 Re/Im pairs have weight 2 in complex norm
        # (equivalently each real DOF of m>=1 carries factor 2 relative to m=0 in Parseval's identity)
        m_weight = np.ones(nmodes, dtype=np.float64)
        m_weight[T_trunc + 1 :] = 2.0

        inv_lap_pos = np.zeros(nmodes, dtype=np.float64)
        nz = n_of_dof >= 1
        inv_lap_pos[nz] = (radius * radius) / (n_of_dof[nz] * (n_of_dof[nz] + 1.0))

        # Random state with n=0 zeroed out
        x = rng.standard_normal(model.state_size)
        for block in range(3 * nlev + 1):
            x[block * nmodes] = 0.0  # zero (m=0, n=0)
        Lx = model.apply_operator(x)

        # Assemble quadratic energy weights W_E
        W_E = np.zeros(model.state_size, dtype=np.float64)
        for k in range(nlev):
            ds = model.dsigma[k]
            W_E[k * nmodes : (k + 1) * nmodes] = ds * m_weight * inv_lap_pos
            W_E[(nlev + k) * nmodes : (nlev + k + 1) * nmodes] = ds * m_weight * inv_lap_pos
            W_E[(2 * nlev + k) * nmodes : (2 * nlev + k + 1) * nmodes] = (
                ds * m_weight * (cp / T0_val)
            )
        W_E[3 * nlev * nmodes :] = m_weight * (R * T0_val)

        dE_dt = float(np.sum(W_E * x * Lx))
        scale = float(np.sum(np.abs(W_E * x * Lx)))
        rel_energy_err = abs(dE_dt) / scale
        assert rel_energy_err < 1e-13, (
            f"Isothermal dry-energy conservation error ({vertical_scheme.name}): {rel_energy_err:.3e}"
        )


def test_legacy_midpoint_reproduces_prefix_discretization() -> None:
    """LEGACY_MIDPOINT reproduces pre-fix arithmetic-midpoint hydro_G, omega_W, and dsigma to < 1e-14."""
    R = 287.05
    with DryLBM(truncation=21, nlev=20, vertical_scheme=VerticalScheme.LEGACY_MIDPOINT) as m_leg:
        sigma_desc = m_leg.sigma
        sigma_tb = sigma_desc[::-1]
        K = len(sigma_tb)

        # Reference pre-fix arithmetic-midpoint discretization
        sh_tb = np.empty(K + 1, dtype=np.float64)
        sh_tb[0] = 0.0
        sh_tb[1:-1] = 0.5 * (sigma_tb[:-1] + sigma_tb[1:])
        sh_tb[-1] = 1.0
        ds_tb = np.diff(sh_tb)
        alpha_tb = np.log(sh_tb[1:] / sigma_tb)
        beta_tb = np.zeros(K, dtype=np.float64)
        beta_tb[1:] = np.log(sigma_tb[1:] / sh_tb[1:-1])

        G_ref = np.zeros((K, K), dtype=np.float64)
        W_ref = np.zeros((K, K), dtype=np.float64)
        for p in range(K):
            kp = K - 1 - p
            for q in range(p, K):
                kq = K - 1 - q
                coeff = alpha_tb[p] if q == p else (alpha_tb[q] + beta_tb[q])
                G_ref[kp, kq] = R * coeff
                W_ref[kq, kp] = coeff * (ds_tb[p] / ds_tb[q])

        np.testing.assert_allclose(m_leg.sigma_half, sh_tb[::-1], atol=1e-15, rtol=0.0)
        np.testing.assert_allclose(m_leg.dsigma, ds_tb[::-1], atol=1e-15, rtol=0.0)
        np.testing.assert_allclose(m_leg.hydro_G, G_ref, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(m_leg.omega_W, W_ref, rtol=1e-14, atol=1e-14)

        # Confirm legacy top-layer thickness is the old ~0.01659 value, distinct from Simmons-Burridge 0.02
        assert abs(float(m_leg.dsigma[-1]) - 0.016589505) < 1e-8

        # Confirm steady-state solve in legacy mode converges cleanly
        m_leg.set_basic_state_rest()
        Q = make_gill_heating(m_leg.lat, m_leg.lon, m_leg.sigma, amplitude_k_per_day=2.0)
        f_spec = m_leg.state_grid_to_spec(T=Q)
        _x_leg, info_leg = m_leg.solve_steady_spec(f_spec, tol=1e-8, max_iter=300, restart=40)
        assert info_leg.converged

    # Confirm default Simmons-Burridge produces distinct matrices from legacy mode
    with DryLBM(truncation=21, nlev=20) as m_sb:
        assert float(np.max(np.abs(m_sb.omega_W - W_ref))) > 1e-2


@pytest.mark.parametrize("scheme", list(VerticalScheme))
@pytest.mark.parametrize("direction", [1, -1])
def test_vertical_sweeps_match_dense_matrices(scheme: VerticalScheme, direction: int) -> None:
    """Exercise real/imaginary pairs across the tile boundary and both operator paths."""
    levels = np.array([0.04, 0.21, 0.5, 0.71, 0.95])[::direction]
    K = len(levels)
    T = 34
    rng = np.random.default_rng(23)
    profile = 210.0 + 70.0 * levels
    with DryLBM(
        T,
        K,
        sigma=levels,
        vertical_scheme=scheme,
        hdiff_efold_sec=0.0,
        newtonian_T=np.zeros(K),
    ) as m:
        # The degree n occurs once for m=0 and twice for every positive m.
        degree = np.concatenate(
            [np.arange(T + 1)]
            + [np.repeat(np.arange(order, T + 1), 2) for order in range(1, T + 1)]
        )
        temp, div = rng.normal(size=(2, K, m.nmodes))
        div[:, 0] = 0.0
        expected_div = (m.hydro_G @ temp) * (degree * (degree + 1) / 6.371e6**2)
        expected_temp = -(287.05 / 1004.64) * profile[:, None] * (m.omega_W @ div)

        # Reference interface velocities in top-to-bottom order, zero at both boundaries.
        ds = m.dsigma[::direction]
        flux = ds[:, None] * div[::direction]
        sigma_dot = m.sigma_half[::direction, None] * flux.sum(axis=0)
        sigma_dot[1:] -= np.cumsum(flux, axis=0)
        if scheme == VerticalScheme.ARAKAWA_SUAREZ:
            # Independent Exner temperature interpolation, including the
            # intentionally centered historical top internal face.
            cp, R = 1004.64, 287.05
            p = levels[::direction] ** (R / cp)
            pf = m.sigma_half[::direction][1:-1] ** (R / cp)
            weights_up = (pf / p[:-1] - 1) / (1 - p[:-1] / p[1:])
            weights_down = (1 - pf / p[1:]) / (p[1:] / p[:-1] - 1)
            weights_up[0] = weights_down[0] = 0.5
            t = profile[::direction]
            tf = weights_up * t[:-1] + weights_down * t[1:]
            expected_temp[::direction][:-1] -= (
                sigma_dot[1:-1] * (tf - t[:-1])[:, None] / ds[:-1, None]
            )
            expected_temp[::direction][1:] -= sigma_dot[1:-1] * (t[1:] - tf)[:, None] / ds[1:, None]
        else:
            adv = sigma_dot[1:-1] * np.diff(profile[::direction])[:, None]
            expected_temp[::direction][:-1] -= adv / (2 * ds[:-1, None])
            expected_temp[::direction][1:] -= adv / (2 * ds[1:, None])

        for use_grid in (False, True):
            if use_grid:
                m.set_basic_state(T=np.broadcast_to(profile[:, None, None], (K, m.nlat, m.nlon)))
            else:
                m.set_basic_state_rest(profile)
            state = np.zeros((3 * K + 1, m.nmodes))
            state[2 * K : 3 * K] = temp
            y = m.apply_operator(state.ravel()).reshape(state.shape)
            np.testing.assert_allclose(y[K : 2 * K], expected_div, rtol=1e-12, atol=1e-20)
            state.fill(0)
            state[K : 2 * K] = div
            y = m.apply_operator(state.ravel()).reshape(state.shape)
            error = np.linalg.norm(y[2 * K : 3 * K] - expected_temp)
            assert error < 1e-11 * np.linalg.norm(expected_temp)
            np.testing.assert_allclose(y[-1], -m.dsigma @ div, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("width", [1e-12, 1e-8, 1e-4, 6.9e-3, 7.1e-3])
@pytest.mark.parametrize("direction", [1, -1])
def test_thin_simmons_burridge_layer(width: float, direction: int) -> None:
    """Check the interior diagonal against the full formula at high precision."""
    from decimal import Decimal, localcontext

    interfaces = np.array([0.0, 0.7, 0.7 + width, 1.0])
    levels = np.array([0.2, 0.7 + width / 2, 0.95])
    with localcontext() as ctx:
        ctx.prec = 60
        top, bottom = map(Decimal.from_float, interfaces[1:3])
        alpha = float(1 - top * (bottom / top).ln() / (bottom - top))
    with DryLBM(3, 3, sigma=levels[::direction], sigma_half=interfaces[::direction]) as m:
        assert m.omega_W[1, 1] == pytest.approx(alpha, rel=1e-13, abs=0)
        assert m.hydro_G[1, 1] == pytest.approx(287.05 * alpha, rel=1e-13, abs=0)
        np.testing.assert_allclose(m.omega_W[1].sum(), 1.0, rtol=1e-15, atol=0)


def test_custom_sigma_half_ascending_and_descending() -> None:
    """Custom sigma_half works in both ascending and descending order and gives identical physics."""
    sigma_asc = np.array([0.05, 0.20, 0.45, 0.72, 0.92], dtype=np.float64)
    sh_asc = np.array([0.0, 0.12, 0.32, 0.58, 0.84, 1.0], dtype=np.float64)
    sigma_desc = sigma_asc[::-1].copy()
    sh_desc = sh_asc[::-1].copy()

    damp_asc = np.array(
        [
            1.0 / (5.0 * 86400.0),
            1.0 / (20.0 * 86400.0),
            1.0 / (20.0 * 86400.0),
            1.0 / (15.0 * 86400.0),
            1.0 / (2.0 * 86400.0),
        ],
        dtype=np.float64,
    )
    damp_desc = damp_asc[::-1].copy()

    with (
        DryLBM(
            truncation=10,
            nlev=5,
            sigma=sigma_asc,
            sigma_half=sh_asc,
            rayleigh_vor=damp_asc,
            rayleigh_div=damp_asc,
            newtonian_T=damp_asc,
        ) as m_asc,
        DryLBM(
            truncation=10,
            nlev=5,
            sigma=sigma_desc,
            sigma_half=sh_desc,
            rayleigh_vor=damp_desc,
            rayleigh_div=damp_desc,
            newtonian_T=damp_desc,
        ) as m_desc,
    ):
        np.testing.assert_allclose(m_asc.sigma_half, sh_asc, atol=1e-15)
        np.testing.assert_allclose(m_desc.sigma_half, sh_desc, atol=1e-15)
        np.testing.assert_allclose(m_asc.dsigma, np.diff(sh_asc), atol=1e-15)
        np.testing.assert_allclose(m_desc.dsigma, m_asc.dsigma[::-1], atol=1e-15)

        # Interior -omega_W @ 1 == -1.0 for both orientations
        w_asc = -(m_asc.omega_W @ np.ones(5))
        w_desc = -(m_desc.omega_W @ np.ones(5))
        np.testing.assert_allclose(w_asc[1:], -1.0, atol=1e-12)
        np.testing.assert_allclose(w_desc[:-1], -1.0, atol=1e-12)

        # Same physical steady-state response up to vertical axis reversal
        Q_asc = make_gill_heating(m_asc.lat, m_asc.lon, m_asc.sigma, amplitude_k_per_day=1.5)
        Q_desc = Q_asc[::-1].copy()
        r_asc = m_asc.solve_steady(forcing_T=Q_asc, tol=1e-10, max_iter=300, restart=40)
        r_desc = m_desc.solve_steady(forcing_T=Q_desc, tol=1e-10, max_iter=300, restart=40)
        assert r_asc["info"].converged and r_desc["info"].converged

        for field in ("u", "v", "T"):
            np.testing.assert_allclose(r_desc[field], r_asc[field][::-1], rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(r_desc["ps"], r_asc["ps"], rtol=1e-8, atol=1e-8)


def test_experimental_weak_ft_biharmonic_diffusion_and_damping_sensitivity() -> None:
    """Verify 6h biharmonic diffusion in operator and reduced free-tropospheric attenuation."""
    day = 86400.0
    T = 21
    nlev = 20

    # 1. Probe wavenumber n=T (m=0, n=T -> index T in vor block) on a resting basic state.
    # For m=0, n=T vorticity on a resting state, L(vor)_{k,0,T} = -(rayleigh_vor[k] + 1/hdiff_efold_sec) * vor.
    with (
        DryLBM(truncation=T, nlev=nlev, damping_preset="default") as m_def,
        DryLBM(truncation=T, nlev=nlev, damping_preset="experimental_weak_ft") as m_exp,
    ):
        m_def.set_basic_state_rest()
        m_exp.set_basic_state_rest()

        k_free = int(np.argmin(np.abs(m_exp.sigma - 0.30)))
        mode_idx = k_free * m_exp.nmodes + T  # m=0, n=T vorticity mode at free-tropospheric level

        x = np.zeros(m_exp.state_size, dtype=np.float64)
        x[mode_idx] = 1.0

        diag_def = -float(m_def.apply_operator(x)[mode_idx])
        diag_exp = -float(m_exp.apply_operator(x)[mode_idx])

        expected_def = 1.0 / (20.0 * day) + 1.0 / 86400.0
        expected_exp = 1.0 / (30.0 * day) + 1.0 / 21600.0
        assert diag_def == pytest.approx(expected_def, rel=1e-10)
        assert diag_exp == pytest.approx(expected_exp, rel=1e-10)

        # 2. Internal damping-sensitivity check (not a paper benchmark):
        # Weaker free-tropospheric damping (30 d vs 20 d / 15 d) reduces attenuation
        # of the upper-tropospheric response on a zonal jet forced by tropical heating.
        bs = make_zonal_basic_state(m_def.lat, m_def.lon, m_def.sigma, u_jet_ms=35.0)
        m_def.set_basic_state(**bs)
        m_exp.set_basic_state(**bs)
        Q = make_gill_heating(
            m_def.lat, m_def.lon, m_def.sigma, lon0_deg=120.0, lat0_deg=0.0, amplitude_k_per_day=2.0
        )

        res_def = m_def.solve_steady(forcing_T=Q, tol=1e-7, max_iter=500, restart=60)
        res_exp = m_exp.solve_steady(forcing_T=Q, tol=1e-7, max_iter=500, restart=60)
        assert res_def["info"].converged, f"Default jet solve did not converge: {res_def['info']}"
        assert res_exp["info"].converged, (
            f"experimental_weak_ft jet solve did not converge: {res_exp['info']}"
        )

        k_295 = int(np.argmin(np.abs(m_def.sigma - 0.295)))
        lat_mask = (m_def.lat >= 30.0) & (m_def.lat <= 70.0)
        rms_def = float(np.sqrt(np.mean(res_def["vor"][k_295, lat_mask, :] ** 2)))
        rms_exp = float(np.sqrt(np.mean(res_exp["vor"][k_295, lat_mask, :] ** 2)))
        assert rms_exp > 1.2 * rms_def, (
            f"Expected weaker free-tropospheric damping to yield >20% larger upper-tropospheric "
            f"RMS vorticity, got experimental_weak_ft={rms_exp:.3e} vs default={rms_def:.3e}"
        )


@pytest.mark.parametrize(
    "sigma",
    [
        np.linspace(0.05, 0.95, 10),
        np.linspace(0.95, 0.05, 10),
    ],
)
def test_custom_sigma_global_mean_temperature_decay_matches_newtonian_T(sigma: np.ndarray) -> None:
    """Verify global-mean (m=0, n=0) temperature decay rate matches newtonian_T at each custom sigma level."""
    with DryLBM(truncation=5, nlev=len(sigma), sigma=sigma) as model:
        model.set_basic_state_rest()
        newtonian_T = model.get_damping_profiles()["newtonian_T"]

        # Horizontally uniform temperature perturbation T'=1 K at every level (pure m=0, n=0 mode)
        T0 = np.ones((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        x0_spec = model.state_grid_to_spec(T=T0)

        # Direct operator check: dT/dt = -newtonian_T[k] * T[k]
        Lx = model.apply_operator(x0_spec)
        dT_dt = model.state_spec_to_grid(Lx)["T"]
        level_tendency = np.mean(dT_dt, axis=(1, 2))
        np.testing.assert_allclose(level_tendency, -newtonian_T, rtol=1e-12, atol=1e-18)

        # Time-integration decay rate check over 1 day
        dt = 3600.0
        nsteps = 24
        total_time = dt * nsteps
        x_1d, info = model.integrate_spec(
            x0_spec=x0_spec, f_spec=None, dt=dt, nsteps=nsteps, scheme=TimeScheme.RK4
        )
        assert info.converged
        T_1d = model.state_spec_to_grid(x_1d)["T"]
        mean_T_1d = np.mean(T_1d, axis=(1, 2))
        inferred_rate = -np.log(mean_T_1d) / total_time
        np.testing.assert_allclose(inferred_rate, newtonian_T, rtol=1e-6, atol=1e-15)

        # Confirm strong PBL damping is located at sigma=0.95, not sigma=0.05
        k_sfc = int(np.argmax(sigma))
        k_mid = int(np.argmin(np.abs(sigma - 0.55)))
        assert inferred_rate[k_sfc] > 10.0 * inferred_rate[k_mid]


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_nonfinite_inputs_rejected_with_field_name_and_count(bad_val: float) -> None:
    """Reject NaN/Inf inputs early in solve_steady, integrate, set_basic_state, and init."""
    with DryLBM(truncation=10, nlev=5) as model:
        model.set_basic_state_rest()

        # 1 non-finite entry in solve_steady forcing_T
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        Q[0, 0, 0] = bad_val
        with pytest.raises(ValueError, match=r"forcing_T.*1 non-finite"):
            model.solve_steady(forcing_T=Q, max_iter=5)

        # 3 non-finite entries in integrate forcing_T
        Q_multi = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        Q_multi[0, 0, 0] = bad_val
        Q_multi[1, 2, 3] = np.nan
        Q_multi[2, 1, 0] = np.inf
        with pytest.raises(ValueError, match=r"forcing_T.*3 non-finite"):
            model.integrate(forcing_T=Q_multi, dt=1800.0, nsteps=3)

        # Non-finite entry in set_basic_state
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma)
        bs["u"][0, 1, 2] = bad_val
        with pytest.raises(ValueError, match=r"'u'.*1 non-finite"):
            model.set_basic_state(**bs)

        # Non-finite entry in integrate_spec x0_spec
        x0 = np.zeros(model.state_size, dtype=np.float64)
        x0[0] = bad_val
        x0[5] = bad_val
        with pytest.raises(ValueError, match=r"x0_spec.*2 non-finite"):
            model.integrate_spec(x0_spec=x0, dt=1800.0, nsteps=2)

    # Non-finite entry in DryLBM.__init__ sigma
    bad_sigma = np.linspace(0.9, 0.1, 5)
    bad_sigma[2] = bad_val
    with pytest.raises(ValueError, match=r"sigma.*1 non-finite"):
        DryLBM(truncation=10, nlev=5, sigma=bad_sigma)


def test_shape_mismatch_names_offending_field() -> None:
    """Shape validation errors identify the offending argument name."""
    with DryLBM(truncation=10, nlev=5) as model:
        model.set_basic_state_rest()
        with pytest.raises(ValueError, match=r"forcing_T"):
            model.solve_steady(forcing_T=np.zeros((2, 2), dtype=np.float64))


@pytest.mark.parametrize("bad_dt", [np.nan, np.inf, -np.inf])
def test_integrate_rejects_nonfinite_dt(bad_dt: float) -> None:
    """DryLBM.integrate rejects NaN and Inf time steps with ValueError."""
    with DryLBM(truncation=10, nlev=5) as model:
        model.set_basic_state_rest()
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        with pytest.raises(ValueError, match=r"dt must be finite"):
            model.integrate(forcing_T=Q, dt=bad_dt, nsteps=2)


def test_unstable_time_integration_reports_not_converged() -> None:
    """Unstable RK4 integration that blows up to NaN/Inf must report info.converged is False."""
    with DryLBM(truncation=10, nlev=5) as model:
        model.set_basic_state_rest()
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=2.0)
        f_spec = model.state_grid_to_spec(T=Q)

        # Violate explicit RK4 CFL severely so state overflows to Inf/NaN from finite inputs
        x_spec, info_spec = model.integrate_spec(
            f_spec=f_spec, dt=1e6, nsteps=40, scheme=TimeScheme.RK4
        )
        assert not np.all(np.isfinite(x_spec)) or not np.isfinite(info_spec.rel_residual)
        assert info_spec.converged is False

        res_grid = model.integrate(forcing_T=Q, dt=1e6, nsteps=40, scheme=TimeScheme.RK4)
        assert not np.all(np.isfinite(res_grid["T"])) or not np.isfinite(
            res_grid["info"].rel_residual
        )
        assert res_grid["info"].converged is False


def test_gmres_bounded_slab_low_memory_and_fallback() -> None:
    """Verify large/INT_MAX restart remains bounded under tight RLIMIT_AS."""
    script = r"""
import numpy as np
from openlbm import DryLBM, SolverType

# 1. T3L2 resting solve with one mean-temperature coefficient and huge/INT_MAX restart
with DryLBM(truncation=3, nlev=2, num_threads=1) as model:
    model.set_basic_state_rest()
    f = np.zeros(model.state_size, dtype=np.float64)
    nmodes = model.state_size // (3 * model.nlev + 1)
    f[2 * model.nlev * nmodes] = 1e-6

    # Cap virtual memory well below the ~854 MiB that an unbounded restart=1,000,000 slab would request
    _apply_rlimit_as(32 * 1024 * 1024, min_limit_bytes=128 * 1024 * 1024)

    for restart in (30, 1_000_000, 2_147_483_647):
        x, info = model.solve_steady_spec(
            f, tol=1e-10, max_iter=restart, restart=restart, solver=SolverType.GMRES
        )
        assert info.converged, f"T3L2 restart={restart} did not converge: {info}"
        assert info.iterations == 1, f"Expected 1 iteration for restart={restart}, got {info.iterations}"
        rel_res = float(np.linalg.norm(model.apply_operator(x) + f) / np.linalg.norm(f))
        assert rel_res < 1e-12, f"T3L2 restart={restart} rel_res too high: {rel_res:.3e}"
"""
    run_rlimit_as_subprocess(script, failure_context="T3L2 low-memory regression failed")

    # 2. T42L20 resting solve under RLIMIT_AS tighter than a 64-column (~55 MiB) slab.
    # The smaller resting-state slab fits without requiring an initial large allocation;
    # explicit SlabBasis allocation-failure fallback is tested in cpp_slab_basis_test.
    fallback_script = r"""
import numpy as np
from openlbm import DryLBM, SolverType

with DryLBM(truncation=42, nlev=20, num_threads=1) as model:
    model.set_basic_state_rest()
    f = np.zeros(model.state_size, dtype=np.float64)
    nmodes = model.state_size // (3 * model.nlev + 1)
    f[2 * model.nlev * nmodes] = 1e-6

    # 32 MiB headroom is strictly less than a 64-col (~55 MiB) T42L20 slab.
    _apply_rlimit_as(32 * 1024 * 1024)

    x, info = model.solve_steady_spec(
        f, tol=1e-10, max_iter=1_000_000, restart=1_000_000, solver=SolverType.GMRES
    )
    assert info.converged, f"T42L20 fallback solve did not converge: {info}"
    assert info.iterations == 1, f"Expected 1 iteration, got {info.iterations}"
    rel_res = float(np.linalg.norm(model.apply_operator(x) + f) / np.linalg.norm(f))
    assert rel_res < 1e-12, f"T42L20 fallback rel_res too high: {rel_res:.3e}"
"""
    run_rlimit_as_subprocess(
        fallback_script, failure_context="T42L20 OOM chunk-fallback regression failed"
    )


def test_gmres_restart_contract_convergence_3d_t16l8() -> None:
    """Verify GMRES preserves convergence across low and high restart values on a nonzonal T16L8 3D basic state."""
    with DryLBM(truncation=16, nlev=8, num_threads=1) as model:
        bs = make_3d_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=45.0)
        lat_rad = np.deg2rad(model.lat)
        lon_rad = np.deg2rad(model.lon)
        vert = np.exp(-0.5 * ((model.sigma - 0.30) / 0.20) ** 2)[:, None, None]
        bs["u"] = np.ascontiguousarray(
            bs["u"]
            + 12.0
            * vert
            * (np.sin(2.0 * lat_rad)[None, :, None] ** 2)
            * np.cos(2.0 * lon_rad)[None, None, :],
            dtype=np.float64,
        )
        bs["v"] = np.ascontiguousarray(
            bs["v"]
            + 6.0
            * vert
            * (np.cos(lat_rad)[None, :, None] ** 2)
            * np.sin(2.0 * lon_rad)[None, None, :],
            dtype=np.float64,
        )
        model.set_basic_state(**bs)

        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=2.0)
        f_spec = model.state_grid_to_spec(T=Q)
        weights = _build_equation_scale_weights(model)
        f_norm = float(np.linalg.norm(f_spec))
        f_sc_norm = float(np.linalg.norm(weights * f_spec))

        pi0_idx = 3 * model.nlev * model.nmodes
        solutions: dict[int, np.ndarray] = {}
        for restart in (5, 30, 60):
            x_spec, info = model.solve_steady_spec(
                f_spec, tol=1e-8, max_iter=300, restart=restart, solver=SolverType.GMRES
            )
            res = model.apply_operator(x_spec) + f_spec
            phys_rel_res_scaled = float(np.linalg.norm(weights * res) / f_sc_norm)
            phys_rel_res_unscaled = float(np.linalg.norm(res) / f_norm)
            res_pinned = res.copy()
            res_pinned[pi0_idx] -= 1e-6 * x_spec[pi0_idx]
            pinned_rel_res_scaled = float(np.linalg.norm(weights * res_pinned) / f_sc_norm)
            pinned_rel_res_unscaled = float(np.linalg.norm(res_pinned) / f_norm)
            assert info.pinned_converged, (
                f"T16L8 3D GMRES with restart={restart} failed to converge (pinned): "
                f"iters={info.iterations}, pinned_rel_res_scaled={pinned_rel_res_scaled:.3e}"
            )
            assert info.iterations <= 300
            assert pinned_rel_res_scaled <= 1e-8, (
                f"T16L8 3D GMRES direct pinned scaled residual too high for restart={restart}: {pinned_rel_res_scaled:.3e}"
            )
            assert pinned_rel_res_unscaled <= 1e-7, (
                f"T16L8 3D GMRES direct pinned unscaled residual too high for restart={restart}: {pinned_rel_res_unscaled:.3e}"
            )
            np.testing.assert_allclose(
                info.pinned_rel_residual, pinned_rel_res_scaled, rtol=1e-11, atol=0.0
            )
            np.testing.assert_allclose(info.rel_residual, phys_rel_res_scaled, rtol=1e-11, atol=0.0)
            np.testing.assert_allclose(
                info.unscaled_rel_residual, phys_rel_res_unscaled, rtol=1e-11, atol=0.0
            )
            solutions[restart] = x_spec

        ref = solutions[60]
        ref_norm = float(np.linalg.norm(ref))
        for restart in (5, 30):
            rel_diff = float(np.linalg.norm(solutions[restart] - ref) / ref_norm)
            assert rel_diff < 1e-6, (
                f"T16L8 3D GMRES solution mismatch between restart={restart} and restart=60: "
                f"rel_diff={rel_diff:.3e}"
            )


@pytest.mark.parametrize("basic_state", ["rest", "3d"])
@pytest.mark.parametrize("zero_field", ["newtonian_T", "rayleigh_vor", "rayleigh_div"])
def test_solve_steady_zero_damping_no_hyperdiffusion(basic_state: str, zero_field: str) -> None:
    """solve_steady must converge without NaNs when hdiff=0 and a level has zero damping."""
    with DryLBM(truncation=10, nlev=5) as default_model:
        profiles = default_model.get_damping_profiles()

    damping_kwargs = {
        "rayleigh_vor": profiles["rayleigh_vor"].copy(),
        "rayleigh_div": profiles["rayleigh_div"].copy(),
        "newtonian_T": profiles["newtonian_T"].copy(),
        "hdiff_efold_sec": 0.0,
    }
    damping_kwargs[zero_field][2] = 0.0

    with DryLBM(truncation=10, nlev=5, **damping_kwargs) as model:
        if basic_state == "rest":
            model.set_basic_state_rest()
        else:
            bs = make_3d_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=20.0)
            model.set_basic_state(**bs)

        # Pure m = 1 thermal forcing localized in the mid-troposphere
        lat_rad = np.deg2rad(model.lat)
        lon_rad = np.deg2rad(model.lon)
        Q = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        Q[2] = (1.0 / 86400.0) * (np.cos(lat_rad)[:, None] ** 2) * np.cos(lon_rad)[None, :]

        res = model.solve_steady(forcing_T=Q, tol=1e-7, max_iter=300, restart=40)
        assert res["info"].converged, (
            f"solve_steady did not converge for {basic_state}/{zero_field}: {res['info']}"
        )
        assert np.isfinite(res["info"].rel_residual)
        assert res["info"].rel_residual < 1e-7

        for field in ("u", "v", "T", "ps"):
            assert np.all(np.isfinite(res[field])), (
                f"Non-finite values in {field} for {basic_state}/{zero_field}"
            )

        # Verify the true physical residual ||L(x) + f|| / ||f|| on the unmodified operator
        f_spec = model.state_grid_to_spec(T=Q)
        x_spec, spec_info = model.solve_steady_spec(f_spec, tol=1e-7, max_iter=300, restart=40)
        assert spec_info.converged
        assert np.all(np.isfinite(x_spec))
        true_res = float(
            np.linalg.norm(model.apply_operator(x_spec) + f_spec) / np.linalg.norm(f_spec)
        )
        assert true_res < 1e-6, (
            f"True physical residual too high for {basic_state}/{zero_field}: {true_res:.3e}"
        )


def test_basic_state_update_repacks_workspace() -> None:
    """Updating basic state on an existing operator must re-pack cached padded buffers."""
    rng = np.random.default_rng(77)
    with DryLBM(truncation=21, nlev=10) as m_reused, DryLBM(truncation=21, nlev=10) as m_fresh:
        assert (len(m_reused.lat) * len(m_reused.lon) * 8) % 4096 == 0

        bs1 = make_zonal_basic_state(m_reused.lat, m_reused.lon, m_reused.sigma, u_jet_ms=15.0)
        bs2 = make_zonal_basic_state(m_reused.lat, m_reused.lon, m_reused.sigma, u_jet_ms=28.0)
        # Add 3D wave perturbation to bs2 so all 3D basic-state fields differ
        lon_rad = np.deg2rad(m_reused.lon)
        lat_rad = np.deg2rad(m_reused.lat)
        bs2["u"] = np.ascontiguousarray(bs2["u"] + 3.0 * np.cos(2.0 * lon_rad)[None, None, :])
        bs2["v"] = np.ascontiguousarray(bs2["v"] + 2.0 * np.sin(2.0 * lon_rad)[None, None, :])
        bs2["ps"] = np.ascontiguousarray(
            bs2["ps"] + 300.0 * np.cos(lat_rad)[:, None] * np.cos(lon_rad)[None, :]
        )

        x = rng.standard_normal(m_reused.state_size) * 1e-5

        # Transition: rest -> bs1 -> rest -> bs2 on the same operator instance
        m_reused.set_basic_state_rest()
        mem_rest = m_reused.memory_bytes
        _ = m_reused.apply_operator(x)
        m_reused.set_basic_state(**bs1)
        mem_non_rest_cold = m_reused.memory_bytes
        ngrid2d = len(m_reused.lat) * len(m_reused.lon)
        level_stride = ngrid2d + 8 if (ngrid2d * 8) % 4096 == 0 else ngrid2d
        # 6 scratch + 7 cached 3D basic-state buffers (one with K+1 half-levels)
        min_ws_3d_bytes = (13 * m_reused.nlev + 1) * level_stride * 8
        assert mem_non_rest_cold - mem_rest >= min_ws_3d_bytes
        # Separately verify lazy non-resting preconditioner warm growth on first steady solve.
        _ = m_reused.solve_steady_spec(x, max_iter=1)
        mem_non_rest = m_reused.memory_bytes
        assert mem_non_rest > mem_non_rest_cold
        out_bs1 = m_reused.apply_operator(x)
        m_reused.set_basic_state_rest()
        _ = m_reused.apply_operator(x)
        m_reused.set_basic_state(**bs2)
        out_reused = m_reused.apply_operator(x)

        m_fresh.set_basic_state(**bs2)
        out_fresh = m_fresh.apply_operator(x)

        assert not np.array_equal(out_bs1, out_reused)
        assert np.array_equal(out_reused, out_fresh)


def test_non_power_of_two_grid_apply_solve_and_imex() -> None:
    """Verify apply(), GMRES steady solve, and IMEX steps on a non-4KiB-multiple grid."""
    rng = np.random.default_rng(99)
    with DryLBM(truncation=12, nlev=10, nlat=20, nlon=64) as model:
        ngrid2d = len(model.lat) * len(model.lon)
        assert (ngrid2d * 8) % 4096 != 0, f"Expected non-4KiB-multiple grid, got ngrid2d={ngrid2d}"

        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=18.0)
        model.set_basic_state(**bs)

        x = rng.standard_normal(model.state_size) * 1e-5
        y = rng.standard_normal(model.state_size) * 1e-5
        lhs = model.apply_operator(1.7 * x - 0.6 * y)
        rhs = 1.7 * model.apply_operator(x) - 0.6 * model.apply_operator(y)
        rel_lin = float(np.linalg.norm(lhs - rhs) / np.linalg.norm(rhs))
        assert rel_lin < 1e-13, f"Linearity error on non-power-of-2 grid: {rel_lin:.3e}"

        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.5)
        f_spec = model.state_grid_to_spec(T=Q)
        _x_spec, info = model.solve_steady_spec(f_spec, tol=1e-9, max_iter=400, restart=50)
        assert info.converged and info.rel_residual < 1e-8

        integ = model.integrate(
            forcing_T=Q,
            dt=1800.0,
            nsteps=10,
            scheme=TimeScheme.SEMI_IMPLICIT,
        )
        assert np.all(np.isfinite(integ["T"]))
        assert float(np.max(np.abs(integ["T"]))) > 0.0


@pytest.mark.parametrize("solver", [SolverType.GMRES, SolverType.BICGSTAB])
@pytest.mark.parametrize("residual_norm", ["energy_scaled", "unscaled"])
def test_tiny_subnormal_squared_forcing_does_not_falsely_converge_to_zero(
    solver: SolverType,
    residual_norm: str,
) -> None:
    """Nonzero forcing with subnormal squared magnitude under w_T < 1 must solve accurately.

    Regression for init_krylov_rhs / norm2 underflow: a single tiny temperature
    spectral coefficient with ``f^2 > 0`` (subnormal) and ``(w_T * f)^2 == 0.0``
    previously underflowed ``b_sc_norm`` to 0 and falsely returned ``converged=True``
    with ``x = 0``.
    """
    sigma = np.array([0.02, 0.5], dtype=np.float64)
    sigma_half = np.array([0.0, 0.04, 1.0], dtype=np.float64)
    with DryLBM(truncation=3, nlev=2, sigma=sigma, sigma_half=sigma_half) as model:
        T_bs = np.full((model.nlev, model.nlat, model.nlon), 300.0, dtype=np.float64)
        model.set_basic_state(
            u=np.zeros_like(T_bs),
            v=np.zeros_like(T_bs),
            T=T_bs,
            ps=np.full((model.nlat, model.nlon), 101325.0, dtype=np.float64),
        )
        # Level 0 has dsigma = 0.04, T_ref = 300 K -> w_T = sqrt(0.04 * cp / 300) ~ 0.366 < 1
        w_T = math.sqrt(0.04 * 1004.5 / 300.0)
        assert w_T < 1.0
        amp = 3.0e-162
        assert amp * amp > 0.0
        assert (w_T * amp) * (w_T * amp) == 0.0

        t_idx = 2 * model.nlev * model.nmodes + 1  # level 0, m=0, n=1
        f_unit = np.zeros(model.state_size, dtype=np.float64)
        f_unit[t_idx] = 1.0
        x_unit, info_unit = model.solve_steady_spec(
            f_unit, tol=1e-10, max_iter=100, restart=20, solver=solver, residual_norm=residual_norm
        )
        assert info_unit.converged

        f_tiny = np.zeros(model.state_size, dtype=np.float64)
        f_tiny[t_idx] = amp
        x_tiny, info_tiny = model.solve_steady_spec(
            f_tiny, tol=1e-8, max_iter=100, restart=20, solver=solver, residual_norm=residual_norm
        )
        assert info_tiny.converged is True
        assert info_tiny.pinned_converged is True
        assert info_tiny.iterations > 0
        assert info_tiny.matvecs > 0
        assert math.isfinite(info_tiny.rel_residual) and info_tiny.rel_residual <= 1e-8
        assert math.isfinite(info_tiny.abs_residual) and info_tiny.abs_residual >= 0.0
        assert float(np.max(np.abs(x_tiny))) > 0.0

        expected = amp * x_unit
        rel_err = float(np.max(np.abs(x_tiny - expected)) / np.max(np.abs(expected)))
        assert rel_err < 1e-6, f"Tiny-forcing solution mismatch: rel_err={rel_err:.3e}"

        diag = model.compute_residual_diagnostics(f_tiny, x_tiny)
        assert math.isfinite(diag["rel_scaled"]) and diag["rel_scaled"] <= 1e-8
        assert math.isfinite(diag["rel_unscaled"]) and diag["rel_unscaled"] <= 1e-8


@pytest.mark.parametrize("solver", [SolverType.GMRES, SolverType.BICGSTAB])
@pytest.mark.parametrize("residual_norm", ["energy_scaled", "unscaled"])
def test_underflowed_weighted_forcing_reports_nonconvergence_not_false_success(
    solver: SolverType,
    residual_norm: str,
) -> None:
    """Only identically zero forcing may take the zero-solution success path.

    When nonzero forcing underflows after energy weighting (``w_T * f == 0.0``)
    or contains NaN, solvers must report ``converged=False`` with ``NaN``
    relative residual instead of false convergence.
    """
    sigma = np.array([0.02, 0.5], dtype=np.float64)
    sigma_half = np.array([0.0, 0.04, 1.0], dtype=np.float64)
    with DryLBM(truncation=3, nlev=2, sigma=sigma, sigma_half=sigma_half) as model:
        T_bs = np.full((model.nlev, model.nlat, model.nlon), 300.0, dtype=np.float64)
        model.set_basic_state(
            u=np.zeros_like(T_bs),
            v=np.zeros_like(T_bs),
            T=T_bs,
            ps=np.full((model.nlat, model.nlon), 101325.0, dtype=np.float64),
        )
        w_T = math.sqrt(0.04 * 1004.5 / 300.0)
        tiny_subnormal = float(np.nextafter(0.0, 1.0))
        assert tiny_subnormal > 0.0
        assert w_T * tiny_subnormal == 0.0

        t_idx = 2 * model.nlev * model.nmodes + 1
        f_underflow = np.zeros(model.state_size, dtype=np.float64)
        f_underflow[t_idx] = tiny_subnormal
        x_uf, info_uf = model.solve_steady_spec(
            f_underflow,
            tol=1e-8,
            max_iter=50,
            restart=10,
            solver=solver,
            residual_norm=residual_norm,
        )
        assert info_uf.converged is False
        assert info_uf.pinned_converged is False
        assert info_uf.iterations == 0
        assert info_uf.matvecs == 0
        assert math.isnan(info_uf.rel_residual)
        assert math.isnan(info_uf.pinned_rel_residual)
        assert np.all(x_uf == 0.0)

        diag_uf = model.compute_residual_diagnostics(f_underflow, x_uf)
        assert math.isnan(diag_uf["rel_scaled"])
        assert math.isnan(diag_uf["rel_scaled_T"])

        # Exact zero forcing still takes the zero-solution success path
        f_zero = np.zeros(model.state_size, dtype=np.float64)
        x_zero, info_zero = model.solve_steady_spec(
            f_zero, tol=1e-8, max_iter=50, restart=10, solver=solver, residual_norm=residual_norm
        )
        assert info_zero.converged is True
        assert info_zero.pinned_converged is True
        assert info_zero.iterations == 0
        assert info_zero.matvecs == 0
        assert info_zero.rel_residual == 0.0
        assert info_zero.abs_residual == 0.0
        assert np.all(x_zero == 0.0)


@pytest.mark.parametrize("level_idx", [0, 19])
@pytest.mark.parametrize("solver", [SolverType.GMRES, SolverType.BICGSTAB])
@pytest.mark.parametrize("residual_norm", ["energy_scaled", "unscaled"])
def test_t21l20_simmons_burridge_tiny_temp_forcing_and_pinned_semantics(
    level_idx: int,
    solver: SolverType,
    residual_norm: str,
) -> None:
    """Exact T21L20 Simmons-Burridge 1.6e-162 regression for solver & diagnostics.

    Verifies both k=0 (dsigma=0.01) and top-level k=19 (dsigma=0.02) with a
    single T forcing coefficient (m=0, n=1) = 1.6e-162 where f^2 > 0 in IEEE
    double while (w_T * f)^2 rounds to 0. Checks:
    - compute_residual_diagnostics(f, x=0) reports rel_scaled == 1 and rel_unscaled == 1
    - GMRES & BiCGSTAB in both energy_scaled and unscaled norms solve accurately
    - Incompatible pi0 forcing at the same tiny scale preserves #33 physical vs
      pinned convergence semantics (pinned_converged=True, converged=False).
    """
    with DryLBM(truncation=21, nlev=20) as model:
        T0 = 287.8753219874616
        T_bs = np.full((model.nlev, model.nlat, model.nlon), T0, dtype=np.float64)
        model.set_basic_state(
            u=np.zeros_like(T_bs),
            v=np.zeros_like(T_bs),
            T=T_bs,
            ps=np.full((model.nlat, model.nlon), 101325.0, dtype=np.float64),
        )
        dsigma = abs(float(model.sigma_half[level_idx + 1] - model.sigma_half[level_idx]))
        w_T = math.sqrt(dsigma * 1004.64 / T0)
        amp = 1.6e-162
        assert amp * amp > 0.0
        assert (w_T * amp) * (w_T * amp) == 0.0

        t_idx = (2 * model.nlev + level_idx) * model.nmodes + 1  # m=0, n=1
        f_tiny = np.zeros(model.state_size, dtype=np.float64)
        f_tiny[t_idx] = amp

        # Diagnostics at x=0 must report rel_scaled == 1.0 and rel_unscaled == 1.0
        diag0 = model.compute_residual_diagnostics(
            f_tiny, np.zeros(model.state_size, dtype=np.float64)
        )
        assert diag0["rel_scaled"] == pytest.approx(1.0, rel=1e-12)
        assert diag0["rel_unscaled"] == pytest.approx(1.0, rel=1e-12)
        assert diag0["rel_scaled_T"] == pytest.approx(1.0, rel=1e-12)

        f_unit = np.zeros(model.state_size, dtype=np.float64)
        f_unit[t_idx] = 1.0
        x_unit, info_unit = model.solve_steady_spec(
            f_unit, tol=1e-10, max_iter=200, restart=30, solver=solver, residual_norm=residual_norm
        )
        assert info_unit.converged is True

        x_tiny, info_tiny = model.solve_steady_spec(
            f_tiny, tol=1e-8, max_iter=200, restart=30, solver=solver, residual_norm=residual_norm
        )
        assert info_tiny.converged is True
        assert info_tiny.pinned_converged is True
        assert info_tiny.iterations > 0
        assert info_tiny.matvecs > 0
        assert math.isfinite(info_tiny.rel_residual) and info_tiny.rel_residual <= 1e-8
        assert (
            math.isfinite(info_tiny.pinned_rel_residual) and info_tiny.pinned_rel_residual <= 1e-8
        )
        assert float(np.max(np.abs(x_tiny))) > 0.0

        expected = amp * x_unit
        rel_err = float(np.max(np.abs(x_tiny - expected)) / np.max(np.abs(expected)))
        assert rel_err < 1e-8, f"T21L20 tiny-forcing mismatch: rel_err={rel_err:.3e}"

        diag = model.compute_residual_diagnostics(f_tiny, x_tiny)
        assert math.isfinite(diag["rel_scaled"]) and diag["rel_scaled"] <= 1e-8
        assert math.isfinite(diag["rel_unscaled"]) and diag["rel_unscaled"] <= 1e-8

        # Incompatible pi0 forcing at 1.6e-162 must preserve #33 physical vs pinned semantics
        f_incompat = f_tiny.copy()
        f_incompat[3 * model.nlev * model.nmodes] = amp  # pi0 (m=0, n=0)
        x_inc, info_inc = model.solve_steady_spec(
            f_incompat,
            tol=1e-8,
            max_iter=200,
            restart=30,
            solver=solver,
            residual_norm=residual_norm,
        )
        assert info_inc.pinned_converged is True
        assert math.isfinite(info_inc.pinned_rel_residual) and info_inc.pinned_rel_residual <= 1e-8
        assert info_inc.converged is False
        assert math.isfinite(info_inc.rel_residual) and info_inc.rel_residual > 0.5
        assert info_inc.iterations > 0
        assert float(np.max(np.abs(x_inc))) > 0.0


@pytest.mark.parametrize("seed", [1, 3])
def test_unscaled_norm_converges_at_tolerance_near_rounding_level(seed: int) -> None:
    """GMRES restarts from the true residual when its estimate stagnates just below tol."""
    with DryLBM(truncation=21, nlev=8, num_threads=1) as model:
        model.set_basic_state(
            **make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=25.0)
        )
        nk = 2 * model.nlev * (model.state_size // (3 * model.nlev + 1))
        f_spec = np.random.default_rng(seed).standard_normal(model.state_size)
        f_spec[:nk] *= 1e-10
        f_spec[nk : nk + nk // 2] *= 1e-5
        f_spec[nk + nk // 2 :] *= 1e-7
        f_spec[nk + nk // 2] = 0.0  # no net mass source
        for tol in (1e-13, 5e-14):
            _, info = model.solve_steady_spec(
                f_spec, tol=tol, max_iter=200, restart=30, residual_norm="unscaled"
            )
            assert info.pinned_converged and info.pinned_rel_residual <= tol
            assert info.iterations < 100


@pytest.mark.parametrize("solver", ["gmres_lowmem", "gcrodr"])
def test_unscaled_norm_near_rounding_level_other_krylov_solvers(solver: str) -> None:
    """Low-memory GMRES and GCRO-DR also avoid 2-step restart oscillation near rounding floor."""
    with DryLBM(truncation=21, nlev=8, num_threads=1) as model:
        model.set_basic_state(
            **make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=25.0)
        )
        nk = 2 * model.nlev * (model.state_size // (3 * model.nlev + 1))
        f_spec = np.random.default_rng(3).standard_normal(model.state_size)
        f_spec[:nk] *= 1e-10
        f_spec[nk : nk + nk // 2] *= 1e-5
        f_spec[nk + nk // 2 :] *= 1e-7
        f_spec[nk + nk // 2] = 0.0
        for tol in (1e-13, 5e-14):
            _, info = model.solve_steady_spec(
                f_spec,
                solver=solver,
                tol=tol,
                max_iter=200,
                restart=30,
                residual_norm="unscaled",
            )
            assert info.pinned_converged and info.pinned_rel_residual <= tol
            assert info.iterations < 100


@pytest.mark.parametrize("basic_state", ["rest", "zonal", "3d"])
def test_global_mean_of_vorticity_and_divergence_forcing_is_removed(basic_state: str) -> None:
    """A uniform part of the vor/div forcing has no wind and must not change the response."""
    with DryLBM(truncation=10, nlev=5, num_threads=1) as model:
        if basic_state == "zonal":
            model.set_basic_state(**make_zonal_basic_state(model.lat, model.lon, model.sigma))
        elif basic_state == "3d":
            model.set_basic_state(**make_3d_basic_state(model.lat, model.lon, model.sigma))
        f_spec = np.zeros(model.state_size // (3 * model.nlev + 1))
        f_spec[[2, 5, 25, 40]] = 1e-10
        pattern = np.broadcast_to(
            model.spec_to_grid_2d(f_spec), (model.nlev, model.nlat, model.nlon)
        ).copy()
        for name in ("forcing_vor", "forcing_div"):
            for run in (
                lambda **f: model.solve_steady(tol=1e-11, **f),
                lambda **f: model.integrate(dt=1200.0, nsteps=6, **f),
            ):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    expected = run(**{name: pattern})
                with pytest.warns(UserWarning, match=f"{name} has a non-zero global mean"):
                    actual = run(**{name: pattern + 3e-10})
                for var in ("u", "v", "T", "ps"):
                    scale = np.abs(expected[var]).max()
                    np.testing.assert_allclose(
                        actual[var], expected[var], rtol=0, atol=1e-8 * scale
                    )
        noise = pattern.copy()
        noise[2] = 1e-25  # one level at rounding level is no reason for a warning
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model.state_grid_to_spec(vor=noise)
        with pytest.warns(UserWarning, match="div has a non-zero global mean"):
            np.testing.assert_allclose(
                model.state_grid_to_spec(div=pattern + 3e-10),
                model.state_grid_to_spec(div=pattern),
                rtol=0,
                atol=1e-22,
            )


@pytest.mark.parametrize(
    "vertical_scheme",
    [
        VerticalScheme.SIMMONS_BURRIDGE,
        VerticalScheme.LEGACY_MIDPOINT,
        VerticalScheme.ARAKAWA_SUAREZ,
    ],
)
@pytest.mark.parametrize("nlev", [1, 2, 5])
def test_3d_vertical_flux_carry_level_counts_and_orientation(
    vertical_scheme: VerticalScheme, nlev: int
) -> None:
    """Verify 3D vertical advection across K=1, K=2, and multi-level grids and level orderings."""
    if nlev == 1:
        sigma_desc = np.array([0.5])
        half_desc = np.array([1.0, 0.0])
    elif nlev == 2:
        sigma_desc = np.array([0.75, 0.25])
        half_desc = np.array([1.0, 0.5, 0.0])
    else:
        sigma_desc = np.array([0.92, 0.72, 0.50, 0.28, 0.08])
        half_desc = np.array([1.0, 0.82, 0.61, 0.39, 0.18, 0.0])

    rng = np.random.default_rng(701 + nlev * 13 + int(vertical_scheme))
    with (
        DryLBM(
            truncation=7,
            nlev=nlev,
            sigma=sigma_desc,
            sigma_half=half_desc,
            vertical_scheme=vertical_scheme,
            num_threads=1,
        ) as m_desc,
        DryLBM(
            truncation=7,
            nlev=nlev,
            sigma=sigma_desc[::-1],
            sigma_half=half_desc[::-1],
            vertical_scheme=vertical_scheme,
            num_threads=1,
        ) as m_asc,
    ):
        bs_desc = make_3d_basic_state(m_desc.lat, m_desc.lon, m_desc.sigma)
        bs_asc = {
            "u": np.ascontiguousarray(bs_desc["u"][::-1]),
            "v": np.ascontiguousarray(bs_desc["v"][::-1]),
            "T": np.ascontiguousarray(bs_desc["T"][::-1]),
            "ps": bs_desc["ps"].copy(),
        }
        m_desc.set_basic_state(**bs_desc, spectral_truncate=True)
        m_asc.set_basic_state(**bs_asc, spectral_truncate=True)

        x = rng.standard_normal(m_desc.state_size) * 1e-5
        y = rng.standard_normal(m_desc.state_size) * 1e-5
        Lx = m_desc.apply_operator(x)
        Ly = m_desc.apply_operator(y)
        Lab = m_desc.apply_operator(1.75 * x - 0.85 * y)
        assert np.isfinite(Lx).all()
        rel_lin = float(np.linalg.norm(Lab - (1.75 * Lx - 0.85 * Ly)) / np.linalg.norm(Lab))
        assert rel_lin < 1e-12

        # Reversing vertical level order in both basic state and perturbation must match
        # the reversed tendency to machine precision.
        nmodes = m_desc.nmodes
        block = nlev * nmodes

        def _flip_levels(vec: np.ndarray) -> np.ndarray:
            out = vec.copy()
            for offset in (0, block, 2 * block):
                out[offset : offset + block] = (
                    vec[offset : offset + block].reshape(nlev, nmodes)[::-1].ravel()
                )
            return out

        Lx_asc = m_asc.apply_operator(_flip_levels(x))
        Lx_asc_as_desc = _flip_levels(Lx_asc)
        rel_orient = float(np.linalg.norm(Lx_asc_as_desc - Lx) / np.linalg.norm(Lx))
        assert rel_orient < 1e-13


def test_native_keeps_global_mean_is_memoized_across_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Subsequent calls reuse the cached 3D global-mean probe per bound DryLBM instance."""
    with DryLBM(truncation=10, nlev=5, num_threads=1) as model:
        orig_grid_to_spec = model._lib.openlbm_state_grid_to_spec
        calls = 0

        def spy_grid_to_spec(*args: object) -> int:
            nonlocal calls
            calls += 1
            return orig_grid_to_spec(*args)

        monkeypatch.setattr(model._lib, "openlbm_state_grid_to_spec", spy_grid_to_spec)

        field = np.full((model.nlev, model.nlat, model.nlon), 3e-10, dtype=np.float64)
        field[:, 0, 0] += 1e-10

        with pytest.warns(UserWarning, match="has a non-zero global mean"):
            model.state_grid_to_spec(vor=field, div=field)
        # 1 probe call (shared by vor and div) + 1 actual state_grid_to_spec call.
        assert calls == 2

        with pytest.warns(UserWarning, match="has a non-zero global mean"):
            model.state_grid_to_spec(vor=field, div=field)
        # Cached probe: only the actual state_grid_to_spec call runs.
        assert calls == 3

        with pytest.warns(UserWarning, match="has a non-zero global mean"):
            model.solve_steady(tol=1e-11, forcing_vor=field, forcing_div=field)
        assert calls == 3

        with pytest.warns(UserWarning, match="has a non-zero global mean"):
            model.integrate(dt=1200.0, nsteps=2, forcing_vor=field, forcing_div=field)
        assert calls == 3

    # Also verify a fresh model starting with solve_steady/integrate probes only once.
    with DryLBM(truncation=10, nlev=5, num_threads=1) as model2:
        calls2 = 0

        def spy_grid_to_spec2(*args: object) -> int:
            nonlocal calls2
            calls2 += 1
            return orig_grid_to_spec(*args)

        monkeypatch.setattr(model2._lib, "openlbm_state_grid_to_spec", spy_grid_to_spec2)
        field2 = np.full((model2.nlev, model2.nlat, model2.nlon), 3e-10, dtype=np.float64)
        field2[:, 0, 0] += 1e-10

        with pytest.warns(UserWarning, match="has a non-zero global mean"):
            model2.solve_steady(tol=1e-11, forcing_vor=field2, forcing_div=field2)
        assert calls2 == 1

        with pytest.warns(UserWarning, match="has a non-zero global mean"):
            model2.solve_steady(tol=1e-11, forcing_vor=field2, forcing_div=field2)
        assert calls2 == 1

        with pytest.warns(UserWarning, match="has a non-zero global mean"):
            model2.integrate(dt=1200.0, nsteps=2, forcing_vor=field2, forcing_div=field2)
        assert calls2 == 1


def test_native_keeps_global_mean_cache_invalidates_on_monkeypatch_and_lib_swap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Swapping model._lib or monkeypatching openlbm_state_grid_to_spec invalidates the cache."""
    with DryLBM(truncation=10, nlev=5, num_threads=1) as model:
        orig_lib = model._lib
        orig_grid_to_spec = orig_lib.openlbm_state_grid_to_spec

        # Populate initial cache with the real native library (strips global mean).
        assert model._native_keeps_global_mean() is False

        # 1. Monkeypatching openlbm_state_grid_to_spec invalidates the cache and re-probes.
        fake_calls = 0

        def fake_keeps_mean(
            handle: int,
            vp: object,
            dp: object,
            tp: object,
            pp: object,
            ps_is_pa: int,
            out_ptr: ctypes.POINTER(ctypes.c_double),
        ) -> int:
            nonlocal fake_calls
            fake_calls += 1
            rc = orig_grid_to_spec(handle, vp, dp, tp, pp, ps_is_pa, out_ptr)
            out_ptr[model.nlev * model.nmodes] = 1.0
            return rc

        monkeypatch.setattr(model._lib, "openlbm_state_grid_to_spec", fake_keeps_mean)
        assert model._native_keeps_global_mean() is True
        assert fake_calls == 1
        # Repeated call with the same monkeypatched function hits the cache.
        assert model._native_keeps_global_mean() is True
        assert fake_calls == 1

        # 2. Failed probe raises via _check and must not populate the cache.
        fail_calls = 0

        def failing_probe(*_args: object) -> int:
            nonlocal fail_calls
            fail_calls += 1
            return -1

        monkeypatch.setattr(model._lib, "openlbm_state_grid_to_spec", failing_probe)
        with pytest.raises(RuntimeError):
            model._native_keeps_global_mean()
        assert fail_calls == 1
        with pytest.raises(RuntimeError):
            model._native_keeps_global_mean()
        assert fail_calls == 2

        # 3. Replacing model._lib invalidates the cache even with the original function.
        proxy_calls = 0

        class _LibProxy:
            def openlbm_state_grid_to_spec(self, *args: object) -> int:
                nonlocal proxy_calls
                proxy_calls += 1
                return orig_grid_to_spec(*args)

            def __getattr__(self, name: str) -> object:
                return getattr(orig_lib, name)

        monkeypatch.setattr(model, "_lib", _LibProxy())
        assert model._native_keeps_global_mean() is False
        assert proxy_calls == 1
        assert model._native_keeps_global_mean() is False
        assert proxy_calls == 1


def test_native_keeps_global_mean_raises_when_model_closed() -> None:
    """Calling _native_keeps_global_mean on a closed model raises RuntimeError even if cached."""
    model = DryLBM(truncation=10, nlev=5, num_threads=1)
    assert model._native_keeps_global_mean() is False
    model.close()
    with pytest.raises(RuntimeError, match="closed"):
        model._native_keeps_global_mean()


@pytest.mark.parametrize(
    "vertical_scheme",
    [
        VerticalScheme.SIMMONS_BURRIDGE,
        VerticalScheme.LEGACY_MIDPOINT,
        VerticalScheme.ARAKAWA_SUAREZ,
    ],
)
def test_nonresting_vertical_advection_schemes_nlev1_and_sigma_order(
    vertical_scheme: VerticalScheme,
) -> None:
    """Verify non-resting apply per field across vertical schemes, nlev==1, partial tiles, and sigma order."""
    # Explicit T4 grid with 10x16 = 160 points (160 % 64 = 32), genuinely exercising a partial
    # 64-point tile tail (whereas default T7 is 16x32 = 512 points with no tail).
    truncation = 4
    nlat = 10
    nlon = 16
    rng = np.random.default_rng(2026)

    def _assert_state_close_per_field(
        got: np.ndarray, expected: np.ndarray, nlev: int, nmodes: int
    ) -> None:
        block_size = nlev * nmodes
        slices = (
            slice(0, block_size),
            slice(block_size, 2 * block_size),
            slice(2 * block_size, 3 * block_size),
            slice(3 * block_size, 3 * block_size + nmodes),
        )
        for sl in slices:
            exp_block = expected[sl]
            scale = max(float(np.max(np.abs(exp_block))), 1e-30)
            np.testing.assert_allclose(got[sl], exp_block, rtol=1e-12, atol=1e-12 * scale)

    # 1. Single-level (nlev == 1): no interior vertical faces; carry buffers stay zero.
    sigma_1 = np.array([0.5], dtype=np.float64)
    half_1 = np.array([0.0, 1.0], dtype=np.float64)
    with DryLBM(
        truncation=truncation,
        nlev=1,
        nlat=nlat,
        nlon=nlon,
        sigma=sigma_1,
        sigma_half=half_1,
        vertical_scheme=vertical_scheme,
        num_threads=1,
    ) as model_1:
        assert model_1.nlat == nlat and model_1.nlon == nlon
        assert (model_1.nlat * model_1.nlon) % 64 == 32
        bs_1 = make_3d_basic_state(model_1.lat, model_1.lon, model_1.sigma)
        model_1.set_basic_state(**bs_1, spectral_truncate=True)
        x1 = rng.standard_normal(model_1.state_size) * 1e-5
        y1 = rng.standard_normal(model_1.state_size) * 1e-5
        Lx1 = model_1.apply_operator(x1)
        Ly1 = model_1.apply_operator(y1)
        assert np.isfinite(Lx1).all() and np.isfinite(Ly1).all()
        Lab1 = model_1.apply_operator(1.7 * x1 - 0.9 * y1)
        _assert_state_close_per_field(Lab1, 1.7 * Lx1 - 0.9 * Ly1, model_1.nlev, model_1.nmodes)

    # 2. Multi-level ascending vs descending sigma order must yield identical physical tendencies.
    sigma_asc = np.array([0.08, 0.28, 0.58, 0.88], dtype=np.float64)
    half_asc = np.array([0.0, 0.17, 0.43, 0.74, 1.0], dtype=np.float64)
    sigma_desc = sigma_asc[::-1].copy()
    half_desc = half_asc[::-1].copy()

    def _reverse_state_levels(state: np.ndarray, nlev: int, nmodes: int) -> np.ndarray:
        out = state.copy()
        for block in range(3):
            sl = slice(block * nlev * nmodes, (block + 1) * nlev * nmodes)
            out[sl] = state[sl].reshape(nlev, nmodes)[::-1].ravel()
        return out

    with (
        DryLBM(
            truncation=truncation,
            nlev=4,
            nlat=nlat,
            nlon=nlon,
            sigma=sigma_asc,
            sigma_half=half_asc,
            vertical_scheme=vertical_scheme,
            num_threads=1,
        ) as model_asc,
        DryLBM(
            truncation=truncation,
            nlev=4,
            nlat=nlat,
            nlon=nlon,
            sigma=sigma_desc,
            sigma_half=half_desc,
            vertical_scheme=vertical_scheme,
            num_threads=1,
        ) as model_desc,
    ):
        assert model_asc.nlat == nlat and model_asc.nlon == nlon
        assert (model_asc.nlat * model_asc.nlon) % 64 == 32
        bs_asc = make_3d_basic_state(model_asc.lat, model_asc.lon, model_asc.sigma)
        bs_desc = {
            "u": np.ascontiguousarray(bs_asc["u"][::-1]),
            "v": np.ascontiguousarray(bs_asc["v"][::-1]),
            "T": np.ascontiguousarray(bs_asc["T"][::-1]),
            "ps": bs_asc["ps"].copy(),
        }
        model_asc.set_basic_state(**bs_asc, spectral_truncate=True)
        model_desc.set_basic_state(**bs_desc, spectral_truncate=True)

        x_asc = rng.standard_normal(model_asc.state_size) * 1e-5
        x_desc = _reverse_state_levels(x_asc, model_asc.nlev, model_asc.nmodes)

        y_asc = model_asc.apply_operator(x_asc)
        y_desc = model_desc.apply_operator(x_desc)
        y_desc_as_asc = _reverse_state_levels(y_desc, model_asc.nlev, model_asc.nmodes)

        assert np.isfinite(y_asc).all() and np.isfinite(y_desc).all()
        _assert_state_close_per_field(y_desc_as_asc, y_asc, model_asc.nlev, model_asc.nmodes)
