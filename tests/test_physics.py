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
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from conftest import make_3d_basic_state, make_gill_heating, make_zonal_basic_state
from openlbm import DryLBM, SolverType, TimeScheme, VerticalScheme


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
        res = model.solve_steady(
            forcing_vor=vor_forcing, tol=tol, max_iter=max_iter, solver=SolverType.BICGSTAB
        )
        info = res["info"]
        assert info.converged, f"BiCGSTAB did not converge: {info}"
        assert info.iterations <= max_iter, f"Reported iterations exceeded max_iter: {info.iterations} > {max_iter}"
        assert info.rel_residual <= tol, f"Reported residual exceeded tol: {info.rel_residual:.3e} > {tol:.3e}"

        u_rel_err = float(np.linalg.norm(res["u"] - ref["u"]) / np.linalg.norm(ref["u"]))
        assert u_rel_err < 1e-3, f"BiCGSTAB zonal wind diverged from GMRES reference: {u_rel_err:.3e}"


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
        assert info.iterations == max_iter, f"Expected iterations == {max_iter}, got {info.iterations}"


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
            err = float(
                np.linalg.norm(r2[field] - 2.5 * r1[field]) / np.linalg.norm(r2[field])
            )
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
            x0_spec=x_si_short, f_spec=f_spec, dt=1800.0, nsteps=1440 - 48, scheme=TimeScheme.SEMI_IMPLICIT
        )
        assert info_si1.converged and info_si2.converged
        assert np.all(np.isfinite(x_si_long))

        # Residual ||L x + f|| / ||f|| should decay substantially from t=1d to t=30d
        res_1d = float(np.linalg.norm(model.apply_operator(x_si_short) + f_spec) / np.linalg.norm(f_spec))
        res_30d = float(np.linalg.norm(model.apply_operator(x_si_long) + f_spec) / np.linalg.norm(f_spec))
        assert res_30d < res_1d, f"Semi-implicit did not relax toward steady state ({res_1d:.3e} -> {res_30d:.3e})"
        assert res_30d < 0.25, f"Semi-implicit residual after 30d still large: {res_30d:.3e}"

        # Compare grid fields after 30d with steady solution
        g_steady = model.state_spec_to_grid(x_steady)
        g_30d = model.state_spec_to_grid(x_si_long)
        corr_u = float(np.corrcoef(g_steady["u"].ravel(), g_30d["u"].ravel())[0, 1])
        assert corr_u > 0.9, f"30-day semi-implicit u correlation with steady state too low: {corr_u:.3f}"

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
        i_west = int(np.argmin(np.abs(model.lon - 85.0)))   # Rossby wing west of heating

        # Identify upper troposphere (~sigma=0.2) and lower troposphere (~sigma=0.85)
        k_upper = int(np.argmin(np.abs(model.sigma - 0.20)))
        k_lower = int(np.argmin(np.abs(model.sigma - 0.85)))
        k_mid = int(np.argmin(np.abs(model.sigma - 0.50)))

        # 1. Baroclinic overturning over heating: lower-level convergence (<0), upper-level divergence (>0)
        div_lower = float(np.mean(div[k_lower, eq_mask, i_heat]))
        div_upper = float(np.mean(div[k_upper, eq_mask, i_heat]))
        assert div_lower < 0.0, f"Expected lower-level convergence over heating, got {div_lower:.3e}"
        assert div_upper > 0.0, f"Expected upper-level divergence over heating, got {div_upper:.3e}"

        # 2. First baroclinic zonal wind reversal between upper and lower troposphere
        u_lower_east = float(np.mean(u[k_lower, eq_mask, i_east]))
        u_upper_east = float(np.mean(u[k_upper, eq_mask, i_east]))
        u_lower_west = float(np.mean(u[k_lower, eq_mask, i_west]))
        u_upper_west = float(np.mean(u[k_upper, eq_mask, i_west]))
        # Kelvin wave east of heating: low-level easterlies (u < 0), upper-level westerlies (u > 0)
        assert u_lower_east < 0.0, f"Expected low-level easterlies east of heating, got {u_lower_east:.3f} m/s"
        assert u_upper_east > 0.0, f"Expected upper-level westerlies east of heating, got {u_upper_east:.3f} m/s"
        # West of heating: low-level westerlies (u > 0), upper-level easterlies (u < 0)
        assert u_lower_west > 0.0, f"Expected low-level westerlies west of heating, got {u_lower_west:.3f} m/s"
        assert u_upper_west < 0.0, f"Expected upper-level easterlies west of heating, got {u_upper_west:.3f} m/s"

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
        assert vor_nh_up < 0.0, f"Expected upper-level NH anticyclonic Rossby gyre (vor<0), got {vor_nh_up:.3e}"
        assert vor_sh_up > 0.0, f"Expected upper-level SH anticyclonic Rossby gyre (vor>0), got {vor_sh_up:.3e}"
        assert vor_nh_lo > 0.0, f"Expected lower-level NH cyclonic Rossby gyre (vor>0), got {vor_nh_lo:.3e}"
        assert vor_sh_lo < 0.0, f"Expected lower-level SH cyclonic Rossby gyre (vor<0), got {vor_sh_lo:.3e}"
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
        assert rel_err < 1e-2, f"Time-integrated equilibrium vs steady solve rel_err={rel_err:.3e} >= 1e-2"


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
        # steady system converges tightly (< 1e-8) while the unregularized physical operator
        # has a non-zero n=0 surface-pressure residual.
        assert info.pinned_converged, f"T21L20 3D gauge-pinned solve did not converge: {info}"
        assert info.pinned_rel_residual < 1e-8, (
            f"T21L20 3D pinned residual too high: {info.pinned_rel_residual:.3e}"
        )
        res = model.apply_operator(x_spec) + f_spec
        f_norm = float(np.linalg.norm(f_spec))
        phys_rel_res = float(np.linalg.norm(res) / f_norm)
        np.testing.assert_allclose(info.rel_residual, phys_rel_res, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(info.abs_residual, float(np.linalg.norm(res)), rtol=1e-12, atol=0.0)
        assert info.converged == (phys_rel_res <= 1e-9)

        pi0_idx = 3 * model.nlev * model.nmodes
        res_non_gauge = res.copy()
        res_non_gauge[pi0_idx] = 0.0
        non_gauge_rel_res = float(np.linalg.norm(res_non_gauge) / f_norm)
        assert non_gauge_rel_res < 1e-8, f"T21L20 3D non-gauge residual too high: {non_gauge_rel_res:.3e}"
        res_pinned = res.copy()
        res_pinned[pi0_idx] -= 1e-6 * x_spec[pi0_idx]
        pinned_rel_res = float(np.linalg.norm(res_pinned) / f_norm)
        np.testing.assert_allclose(info.pinned_rel_residual, pinned_rel_res, rtol=1e-12, atol=0.0)
        assert pinned_rel_res < 1e-8, f"T21L20 3D gauge-pinned residual too high: {pinned_rel_res:.3e}"

    # With explicit physical pi_damping > 0, physical and pinned operators coincide and both converge.
    with DryLBM(truncation=21, nlev=20, pi_damping=1e-6) as model:
        model.set_basic_state(**bs)
        f_spec = model.state_grid_to_spec(T=Q)
        x_spec, info = model.solve_steady_spec(
            f_spec, tol=1e-9, max_iter=500, restart=60, solver=SolverType.GMRES
        )
        assert info.converged and info.pinned_converged, f"T21L20 3D damped solve failed: {info}"
        assert info.rel_residual < 1e-8
        np.testing.assert_allclose(info.rel_residual, info.pinned_rel_residual, rtol=1e-14, atol=0.0)
        true_res = float(np.linalg.norm(model.apply_operator(x_spec) + f_spec) / np.linalg.norm(f_spec))
        np.testing.assert_allclose(info.rel_residual, true_res, rtol=1e-12, atol=0.0)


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
        true_res = float(np.linalg.norm(model.apply_operator(x_spec) + f_spec) / np.linalg.norm(f_spec))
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
        assert sign_changes >= 2, f"Expected oscillating Rossby wave train (>=2 sign changes), got {sign_changes}"


def test_openmp_thread_determinism() -> None:
    """Verify 1 vs 4 OpenMP threads produce identical operator and steady-solve results (< 1e-11)."""
    rng = np.random.default_rng(2026)
    with DryLBM(truncation=21, nlev=10, num_threads=1) as m1, DryLBM(
        truncation=21, nlev=10, num_threads=4
    ) as m4:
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
        assert info1.converged and info4.converged, f"Thread determinism solve failed: {info1} / {info4}"
        solve_diff = float(np.linalg.norm(s1 - s4) / np.linalg.norm(s1))
        assert solve_diff < 1e-11, f"OpenMP 1 vs 4 thread solve_steady diff: {solve_diff:.3e}"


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
            x_end, info = model.integrate_spec(
                x0_spec=x0, dt=dt, nsteps=nsteps, scheme=scheme
            )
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
        dlnps_dx = (-2.0 * alpha / a_earth) * np.cos(lat_rad)[:, None] * np.sin(2.0 * lon_rad)[None, :]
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

        assert abs(expected_y_pi0) > 1e-10, f"Expected non-zero 3D y_pi[0], got {expected_y_pi0:.3e}"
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
        np.testing.assert_allclose(y_rest[pi0_idx], -pi_damp * x_pi0_only[pi0_idx], rtol=1e-14, atol=0.0)

        model.set_basic_state(**bs)
        x_with_pi0 = x_spec.copy()
        x_with_pi0[pi0_idx] = 1e-3
        y_3d_damped = model.apply_operator(x_with_pi0)
        expected_damped = expected_y_pi0 - pi_damp * x_with_pi0[pi0_idx]
        np.testing.assert_allclose(y_3d_damped[pi0_idx], expected_damped, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("solver", [SolverType.GMRES, SolverType.BICGSTAB])
def test_incompatible_mass_source_forcing_not_reported_converged(solver: SolverType) -> None:
    """A net global-mean mass source at pi_damping=0 has no physical steady state.

    Both GMRES and BiCGSTAB must report converged=False and rel_residual == 1.0 (matching
    ||apply_operator(x) + f|| / ||f||), while exposing pinned_converged=True and
    pinned_rel_residual == 0.0 for the gauge-pinned steady operator.
    """
    with DryLBM(truncation=3, nlev=2, pi_damping=0.0) as model:
        model.set_basic_state_rest()
        pi0_idx = 3 * model.nlev * model.nmodes
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        f_spec[pi0_idx] = 1e-8

        x_spec, info = model.solve_steady_spec(f_spec, tol=1e-8, max_iter=100, solver=solver)

        # Gauge-pinned solve sets x_pi0 = f_pi0 / 1e-6 = 0.01 with zero pinned residual,
        # but the physical operator L(x) + f has relative residual exactly 1.0.
        np.testing.assert_allclose(x_spec[pi0_idx], 0.01, rtol=1e-12, atol=0.0)
        phys_res_vec = model.apply_operator(x_spec) + f_spec
        phys_rel_res = float(np.linalg.norm(phys_res_vec) / np.linalg.norm(f_spec))
        np.testing.assert_allclose(phys_rel_res, 1.0, rtol=1e-14, atol=0.0)

        assert info.converged is False, f"{solver.name} falsely reported physical convergence: {info}"
        np.testing.assert_allclose(info.rel_residual, 1.0, rtol=1e-14, atol=0.0)
        np.testing.assert_allclose(info.abs_residual, 1e-8, rtol=1e-14, atol=0.0)
        assert info.pinned_converged is True, f"{solver.name} pinned solve should converge: {info}"
        assert info.pinned_rel_residual < 1e-12, f"{solver.name} pinned_rel_residual too high: {info}"
        assert info.pinned_abs_residual < 1e-20, f"{solver.name} pinned_abs_residual too high: {info}"

    # When physical pi_damping > 0 is explicitly configured, the mass source has a true
    # physical steady solution and both physical and pinned convergence hold.
    with DryLBM(truncation=3, nlev=2, pi_damping=1e-6) as model:
        model.set_basic_state_rest()
        pi0_idx = 3 * model.nlev * model.nmodes
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        f_spec[pi0_idx] = 1e-8

        x_spec, info = model.solve_steady_spec(f_spec, tol=1e-8, max_iter=100, solver=solver)
        np.testing.assert_allclose(x_spec[pi0_idx], 0.01, rtol=1e-12, atol=0.0)
        assert info.converged is True, f"{solver.name} damped physical solve should converge: {info}"
        assert info.pinned_converged is True
        assert info.rel_residual < 1e-12
        np.testing.assert_allclose(info.rel_residual, info.pinned_rel_residual, rtol=1e-14, atol=0.0)
        phys_rel_res = float(np.linalg.norm(model.apply_operator(x_spec) + f_spec) / np.linalg.norm(f_spec))
        assert phys_rel_res < 1e-12


def test_preconditioner_compact_memory_and_schur_cutoff() -> None:
    """Verify compact BTD buffers and bounded Schur cutoff reduce RAM at T42L20 and T63L20."""
    mib = 1024.0 * 1024.0
    with DryLBM(truncation=42, nlev=20) as m42:
        rest_mem0 = m42.memory_bytes / mib
        bs3d = make_3d_basic_state(m42.lat, m42.lon, m42.sigma)
        m42.set_basic_state(**bs3d)
        mem_3d = m42.memory_bytes / mib
        # Baseline unbounded Schur (m_schur=T=42) consumed ~152 MiB (with padded basic-state cache);
        # with n_schur=20 it stays ~81 MiB.
        assert mem_3d < 95.0, f"T42L20 3D memory too high: {mem_3d:.2f} MiB"

        # Switching back to resting state must release Schur and paired-BTD buffers.
        m42.set_basic_state_rest()
        rest_mem1 = m42.memory_bytes / mib
        assert rest_mem1 < mem_3d - 25.0, (
            f"Expected >25 MiB released when switching 3D -> rest, got {mem_3d:.2f} -> {rest_mem1:.2f} MiB"
        )
        assert rest_mem0 < 30.0

    with DryLBM(truncation=63, nlev=20) as m63:
        bs63 = make_3d_basic_state(m63.lat, m63.lon, m63.sigma)
        m63.set_basic_state(**bs63)
        mem_63 = m63.memory_bytes / mib
        # Baseline unbounded Schur at T63L20 consumed ~521 MiB (with padded basic-state cache);
        # bounded n_schur=20 stays ~262 MiB.
        assert mem_63 < 300.0, f"T63L20 3D memory too high: {mem_63:.2f} MiB"


def test_openmp_thread_determinism_t42_schur_and_btd() -> None:
    """Verify 1 vs 4 OpenMP threads match at T42L10 (exercising both n<=20 Schur and n>20 BTD)."""
    with DryLBM(truncation=42, nlev=10, num_threads=1) as m1, DryLBM(
        truncation=42, nlev=10, num_threads=4
    ) as m4:
        bs = make_zonal_basic_state(m1.lat, m1.lon, m1.sigma, u_jet_ms=20.0)
        m1.set_basic_state(**bs)
        m4.set_basic_state(**bs)

        Q = make_gill_heating(m1.lat, m1.lon, m1.sigma, amplitude_k_per_day=1.5)
        f_spec = m1.state_grid_to_spec(T=Q)
        s1, info1 = m1.solve_steady_spec(f_spec, tol=1e-9, max_iter=500, restart=60)
        s4, info4 = m4.solve_steady_spec(f_spec, tol=1e-9, max_iter=500, restart=60)
        assert info1.converged and info4.converged, f"T42L10 thread determinism failed: {info1} / {info4}"
        solve_diff = float(np.linalg.norm(s1 - s4) / np.linalg.norm(s1))
        assert solve_diff < 1e-11, f"T42L10 OpenMP 1 vs 4 thread diff: {solve_diff:.3e}"


def test_mixed_schur_btd_seam_and_high_m_matches_full_schur(monkeypatch: pytest.MonkeyPatch) -> None:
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
        jet_asym = 3.0 * np.exp(-0.5 * ((sigma - 0.28) / 0.20) ** 2)[:, None, None] * (
            np.sin(lat_rad)[None, :, None] * (np.cos(lat_rad)[None, :, None] ** 2)
        )
        wave1_u = 3.0 * np.exp(-0.5 * ((sigma - 0.30) / 0.20) ** 2)[:, None, None] * (
            np.sin(2.0 * lat_rad)[None, :, None] ** 2
        ) * np.cos(lon_rad - 0.5)[None, None, :]
        wave1_v = 1.5 * np.exp(-0.5 * ((sigma - 0.30) / 0.20) ** 2)[:, None, None] * (
            np.cos(lat_rad)[None, :, None] ** 2
        ) * np.sin(lon_rad + 0.3)[None, None, :]
        wave1_T = 2.0 * np.sin(np.pi * np.clip(sigma, 0.0, 1.0))[:, None, None] * (
            np.cos(lat_rad)[None, :, None] ** 2
        ) * np.cos(lon_rad + 0.2)[None, None, :]
        wave1_ps = 250.0 * (np.cos(lat_rad)[:, None] ** 2) * np.cos(lon_rad + 0.4)[None, :]
        bs["u"] = np.ascontiguousarray(bs["u"] + jet_asym + wave1_u, dtype=np.float64)
        bs["v"] = np.ascontiguousarray(bs["v"] + wave1_v, dtype=np.float64)
        bs["T"] = np.ascontiguousarray(bs["T"] + wave1_T, dtype=np.float64)
        bs["ps"] = np.ascontiguousarray(bs["ps"] + wave1_ps, dtype=np.float64)
        return bs

    def build_spectral_forcing(model: DryLBM, modes: list[tuple[int, int]], seed: int) -> np.ndarray:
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

    monkeypatch.delenv("OPENLBM_SCHUR_CUTOFF", raising=False)
    with DryLBM(truncation=T, nlev=K) as m_mixed:
        bs = build_strong_nonzonal_state(m_mixed.lat, m_mixed.lon, m_mixed.sigma)
        m_mixed.set_basic_state(**bs)
        mem_mixed = m_mixed.memory_bytes

        monkeypatch.setenv("OPENLBM_SCHUR_CUTOFF", str(T))
        with DryLBM(truncation=T, nlev=K) as m_full:
            m_full.set_basic_state(**bs)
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
                    f_spec, tol=1e-8, max_iter=1000, restart=80
                )
                x_full, info_full = m_full.solve_steady_spec(
                    f_spec, tol=1e-8, max_iter=1000, restart=80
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
                    np.testing.assert_allclose(info_sol.rel_residual, phys_res, rtol=1e-12, atol=0.0)
                    res_non_gauge = res_vec.copy()
                    res_non_gauge[pi0_idx] = 0.0
                    non_gauge_res = float(np.linalg.norm(res_non_gauge) / f_norm)
                    assert non_gauge_res < 1e-7, (
                        f"{label} non-gauge physical residual too high for {case_name}: {non_gauge_res:.3e}"
                    )
                    res_pinned = res_vec.copy()
                    res_pinned[pi0_idx] -= 1e-6 * x_sol[pi0_idx]
                    pinned_res = float(np.linalg.norm(res_pinned) / f_norm)
                    np.testing.assert_allclose(info_sol.pinned_rel_residual, pinned_res, rtol=1e-12, atol=0.0)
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
                        np.linalg.norm(g_mixed[field] - g_full[field]) / np.linalg.norm(g_full[field])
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
    comp = subprocess.run(compile_cmd, capture_output=True, text=True)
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
            0.00, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10, 0.15, 0.20, 0.26, 0.33,
            0.41, 0.50, 0.60, 0.70, 0.79, 0.87, 0.93, 0.97, 0.99, 1.00,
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
        assert adj_rel_err < 1e-13, f"Adjoint identity error ({vertical_scheme.name}): {adj_rel_err:.3e}"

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
            W_E[(2 * nlev + k) * nmodes : (2 * nlev + k + 1) * nmodes] = ds * m_weight * (cp / T0_val)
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
        x_leg, info_leg = m_leg.solve_steady_spec(f_spec, tol=1e-8, max_iter=300, restart=40)
        assert info_leg.converged

    # Confirm default Simmons-Burridge produces distinct matrices from legacy mode
    with DryLBM(truncation=21, nlev=20) as m_sb:
        assert float(np.max(np.abs(m_sb.omega_W - W_ref))) > 1e-2


def test_custom_sigma_half_ascending_and_descending() -> None:
    """Custom sigma_half works in both ascending and descending order and gives identical physics."""
    sigma_asc = np.array([0.05, 0.20, 0.45, 0.72, 0.92], dtype=np.float64)
    sh_asc = np.array([0.0, 0.12, 0.32, 0.58, 0.84, 1.0], dtype=np.float64)
    sigma_desc = sigma_asc[::-1].copy()
    sh_desc = sh_asc[::-1].copy()

    damp_asc = np.array([1.0 / (5.0 * 86400.0), 1.0 / (20.0 * 86400.0), 1.0 / (20.0 * 86400.0), 1.0 / (15.0 * 86400.0), 1.0 / (2.0 * 86400.0)], dtype=np.float64)
    damp_desc = damp_asc[::-1].copy()

    with DryLBM(
        truncation=10,
        nlev=5,
        sigma=sigma_asc,
        sigma_half=sh_asc,
        rayleigh_vor=damp_asc,
        rayleigh_div=damp_asc,
        newtonian_T=damp_asc,
    ) as m_asc, DryLBM(
        truncation=10,
        nlev=5,
        sigma=sigma_desc,
        sigma_half=sh_desc,
        rayleigh_vor=damp_desc,
        rayleigh_div=damp_desc,
        newtonian_T=damp_desc,
    ) as m_desc:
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
    with DryLBM(truncation=T, nlev=nlev, damping_preset="default") as m_def, DryLBM(
        truncation=T, nlev=nlev, damping_preset="experimental_weak_ft"
    ) as m_exp:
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
    """C++ integrate_time rejects NaN and Inf time steps."""
    with DryLBM(truncation=10, nlev=5) as model:
        model.set_basic_state_rest()
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        with pytest.raises(RuntimeError, match=r"dt must be finite"):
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

        res_grid = model.integrate(
            forcing_T=Q, dt=1e6, nsteps=40, scheme=TimeScheme.RK4
        )
        assert not np.all(np.isfinite(res_grid["T"])) or not np.isfinite(res_grid["info"].rel_residual)
        assert res_grid["info"].converged is False


def test_preconditioner_memory_and_convergence_t42l20() -> None:
    """Verify adaptive Schur cutoff + compact BTD memory footprint and GMRES convergence at T42L20."""
    mib = 1024 * 1024
    with DryLBM(truncation=42, nlev=20) as model:
        model.set_basic_state_rest()
        mem_rest = model.memory_bytes

        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=20.0)
        model.set_basic_state(**bs)
        mem_nonrest = model.memory_bytes

        # Uncapped m_schur=T at T42L20 exceeds ~140 MiB total handle memory;
        # adaptive cutoff (m_schur=10) with compact BTD stays well under 115 MiB.
        assert mem_nonrest > mem_rest
        assert mem_nonrest < 115 * mib, (
            f"T42L20 non-resting memory_bytes too large: {mem_nonrest / mib:.2f} MiB (expected < 115 MiB)"
        )

        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.5)
        f_spec = model.state_grid_to_spec(T=Q)
        x_spec, info = model.solve_steady_spec(
            f_spec, tol=1e-9, max_iter=500, restart=60, solver=SolverType.GMRES
        )
        assert info.converged, f"T42L20 non-resting GMRES did not converge: {info}"
        assert info.rel_residual < 1e-8, f"T42L20 reported residual too high: {info.rel_residual:.3e}"
        true_res = float(np.linalg.norm(model.apply_operator(x_spec) + f_spec) / np.linalg.norm(f_spec))
        assert true_res < 1e-8, f"T42L20 true residual too high: {true_res:.3e}"

        # Switching back to resting state should release Schur and zonal preconditioner buffers
        model.set_basic_state_rest()
        mem_rest_after = model.memory_bytes
        assert mem_rest_after < mem_nonrest - 50 * mib, (
            f"T42L20 resting memory_bytes did not shrink as expected: "
            f"{mem_nonrest / mib:.2f} MiB -> {mem_rest_after / mib:.2f} MiB"
        )


@pytest.mark.parametrize("wavenumber_m", [11, 15])
def test_high_m_strong_jet_convergence_t21l5(wavenumber_m: int) -> None:
    """Adaptive cutoff keeps full Schur at T21L5 so high-m strong-jet forcings converge quickly."""
    with DryLBM(truncation=21, nlev=5) as model:
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=60.0)
        model.set_basic_state(**bs)

        lat_rad = np.deg2rad(model.lat)[:, None]
        lon_rad = np.deg2rad(model.lon)[None, :]
        vert = np.sin(np.pi * model.sigma)[:, None, None]
        merid = np.exp(-((model.lat[:, None] - 30.0) / 18.0) ** 2) * (np.cos(lat_rad) ** 2)
        Q = (1.5 / 86400.0) * vert * merid * np.cos(wavenumber_m * lon_rad)

        f_spec = model.state_grid_to_spec(T=Q)
        x_spec, info = model.solve_steady_spec(
            f_spec, tol=1e-8, max_iter=200, restart=50, solver=SolverType.GMRES
        )
        assert info.converged, f"T21L5 m={wavenumber_m} 60 m/s jet did not converge: {info}"
        assert info.iterations <= 40, (
            f"T21L5 m={wavenumber_m} 60 m/s jet took {info.iterations} iterations "
            f"(expected <= 40 with adaptive full Schur)"
        )
        true_res = float(np.linalg.norm(model.apply_operator(x_spec) + f_spec) / np.linalg.norm(f_spec))
        assert true_res < 1e-7, f"T21L5 m={wavenumber_m} true residual too high: {true_res:.3e}"


def test_preconditioner_concurrent_host_threads_cpp(tmp_path: Path) -> None:
    """Verify concurrent host std::threads on the same const LinearOperator do not alias scratch."""
    cxx = shutil.which("g++")
    if cxx is None:
        pytest.skip("g++ not available")

    repo_root = Path(__file__).resolve().parents[1]
    lib_path = repo_root / "build" / "libopenlbm.so"
    if not lib_path.exists():
        pytest.skip(f"shared library not found at {lib_path}")

    src_path = tmp_path / "test_precond_concurrency.cpp"
    bin_path = tmp_path / "test_precond_concurrency"
    src_path.write_text(
        r"""
#include <atomic>
#include <barrier>
#include <cmath>
#include <iostream>
#include <random>
#include <thread>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "openlbm/grid.hpp"
#include "openlbm/operator.hpp"
#include "openlbm/spectral.hpp"
#include "openlbm/state.hpp"

using namespace openlbm;

static int run_case(int schur_max_m, int expected_cutoff) {
    Config cfg = Config::make_default(21, 5);
    cfg.precond_schur_max_m = schur_max_m;
    Grid g = Grid::create(
        cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev,
        cfg.sigma.empty() ? nullptr : cfg.sigma.data(),
        cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref
    );
    SpectralTransform spec(g);

    BasicState bs;
    bs.allocate(g);
    bs.is_rest = false;
    const int K = g.nlev, nlat = g.nlat, nlon = g.nlon, n2d = nlat * nlon;
    for (int k = 0; k < K; ++k) {
        bs.T0[k] = 250.0 + 30.0 * g.sigma[k];
        const double vert = std::sin(M_PI * g.sigma[k]);
        for (int j = 0; j < nlat; ++j) {
            const double lat = g.lat_rad[j];
            const double lat_deg = lat * 180.0 / M_PI;
            const double uval = 40.0 * vert * std::exp(-std::pow((lat_deg - 35.0) / 15.0, 2)) * std::cos(lat);
            for (int i = 0; i < nlon; ++i) {
                const std::size_t idx = static_cast<std::size_t>(k) * n2d + j * nlon + i;
                bs.u[idx] = uval;
                bs.v[idx] = 0.0;
                bs.T[idx] = bs.T0[k];
                bs.T_anom[idx] = 0.0;
            }
        }
    }
    std::fill(bs.ps.begin(), bs.ps.end(), 100000.0);
    std::fill(bs.pi.begin(), bs.pi.end(), 0.0);
    bs.ps0 = 100000.0;
    std::vector<double> vor_s(g.nmodes), div_s(g.nmodes);
    for (int k = 0; k < K; ++k) {
        double om_sum = 0.0;
        for (int j = 0; j < nlat; ++j) {
            om_sum += 0.5 * g.weights[j] * bs.u[static_cast<std::size_t>(k) * n2d + j * nlon]
                      / (g.radius * std::cos(g.lat_rad[j]));
        }
        bs.omega_bar[k] = om_sum;
        spec.uv_to_vordiv_2d(
            bs.u.data() + static_cast<std::size_t>(k) * n2d,
            bs.v.data() + static_cast<std::size_t>(k) * n2d,
            vor_s.data(), div_s.data()
        );
        spec.s2g_2d(vor_s.data(), bs.vor.data() + static_cast<std::size_t>(k) * n2d);
        spec.s2g_2d(div_s.data(), bs.div.data() + static_cast<std::size_t>(k) * n2d);
        for (int j = 0; j < nlat; ++j) {
            const double f = 2.0 * g.omega * std::sin(g.lat_rad[j]);
            for (int i = 0; i < nlon; ++i) {
                const std::size_t idx = static_cast<std::size_t>(k) * n2d + j * nlon + i;
                bs.abs_vor[idx] = f + bs.vor[idx];
            }
        }
    }

    LinearOperator op(g, spec, cfg);
    op.set_basic_state(bs);
    if (op.schur_cutoff() != expected_cutoff) {
        std::cerr << "Unexpected schur_cutoff: " << op.schur_cutoff()
                  << " != " << expected_cutoff << "\n";
        return 1;
    }

    constexpr int n_threads = 2;
    constexpr int n_iters = 60;
    std::vector<State> rhs_list(n_threads, State(g));
    std::vector<State> ref_list(n_threads, State(g));
    for (int t = 0; t < n_threads; ++t) {
        std::mt19937_64 rng(12345 + t * 997);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        for (double& v : rhs_list[t].data) v = dist(rng);
#ifdef _OPENMP
        omp_set_num_threads(1);
#endif
        op.apply_preconditioner(rhs_list[t], ref_list[t]);
    }

    std::barrier sync_point(n_threads);
    std::atomic<int> mismatches{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < n_threads; ++t) {
        workers.emplace_back([&, t]() {
#ifdef _OPENMP
            omp_set_num_threads(1);
#endif
            State out(g);
            double ref_norm = 0.0;
            for (double v : ref_list[t].data) ref_norm += v * v;
            ref_norm = std::sqrt(ref_norm);

            for (int iter = 0; iter < n_iters; ++iter) {
                sync_point.arrive_and_wait();
                op.apply_preconditioner(rhs_list[t], out);
                double diff2 = 0.0;
                for (std::size_t i = 0; i < out.size(); ++i) {
                    const double d = out.data[i] - ref_list[t].data[i];
                    diff2 += d * d;
                }
                const double rel = std::sqrt(diff2) / (ref_norm + 1e-30);
                if (rel > 1e-13 || !std::isfinite(rel)) {
                    mismatches.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    if (mismatches.load() != 0) {
        std::cerr << "Concurrency mismatches for schur_max_m=" << schur_max_m
                  << ": " << mismatches.load() << "/120\n";
        return 1;
    }
    return 0;
}

int main() {
    if (run_case(-1, 20) != 0) return 1;
    if (run_case(21, 21) != 0) return 1;
    if (run_case(10, 10) != 0) return 1;
    if (run_case(0, 0) != 0) return 1;
    return 0;
}
""",
        encoding="utf-8",
    )

    compile_cmd = [
        cxx,
        "-std=c++20",
        "-O2",
        "-fopenmp",
        "-pthread",
        f"-I{repo_root / 'cpp' / 'include'}",
        str(src_path),
        str(lib_path),
        f"-Wl,-rpath,{lib_path.parent}",
        "-o",
        str(bin_path),
    ]
    comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, f"Failed to compile C++ concurrency test:\n{comp.stderr}"

    run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False, timeout=60)
    assert run.returncode == 0, f"C++ concurrency test failed:\n{run.stdout}\n{run.stderr}"


def test_above_budget_high_m_t37l20_fallback_and_explicit_schur() -> None:
    """Above-budget T37L20 high-m strong-jet forcing:
    - Default adaptive mode (precond_schur_auto_fallback=False) strictly stays within memory
      budget and never allocates a full-Schur clone during the solve.
    - Explicit opt-in (precond_schur_auto_fallback=True) respects small budgets (max_iter=2)
      and switches within a single max_iter=120 budget to converge.
    - Explicit full Schur up front (precond_schur_max_m=37) converges with strictly lower peak
      RSS than the opt-in mid-solve clone switch.
    """
    mib = 1024 * 1024

    def _build_problem(model: DryLBM) -> tuple[np.ndarray, np.ndarray]:
        lat = model.lat[:, None]
        lon = np.deg2rad(model.lon[None, :])
        sig = model.sigma[:, None, None]
        u = 60.0 * np.sin(np.pi * sig) * np.exp(-0.5 * ((lat - 35.0) / 14.0) ** 2) * np.ones((1, 1, model.nlon))
        Q = (2.0 / 86400.0) * np.sin(np.pi * sig) * np.exp(-0.5 * ((lat - 35.0) / 14.0) ** 2) * np.cos(15.0 * lon)
        return u, Q

    # 1. Default adaptive mode: precond_schur_auto_fallback is False -> strictly bounded (no clone)
    with DryLBM(truncation=37, nlev=20, num_threads=2) as model:
        assert model.precond_schur_auto_fallback is False
        u, Q = _build_problem(model)
        model.set_basic_state(u=u)
        assert model.precond_schur_cutoff == 20
        mem_before = model.memory_bytes
        assert mem_before < 95 * mib, f"Expected capped T37L20 memory < 95 MiB, got {mem_before / mib:.2f} MiB"

        f_spec = model.state_grid_to_spec(T=Q)

        # Default adaptive mode does NOT allocate a full-Schur clone even for max_iter=30
        _, info_default_bounded = model.solve_steady_spec(
            f_spec, tol=1e-4, max_iter=30, restart=30, solver=SolverType.GMRES
        )
        assert not info_default_bounded.converged, (
            f"Default bounded adaptive mode unexpectedly triggered full-Schur fallback: {info_default_bounded}"
        )
        assert info_default_bounded.iterations == 30
        assert model.precond_schur_cutoff == 20
        assert model.memory_bytes < 95 * mib

        # Enable explicit opt-in fallback at runtime
        model.set_precond_schur_auto_fallback(True)
        assert model.precond_schur_auto_fallback is True

        # Small-budget contract: max_iter=2 must NOT trigger a hidden retry or exceed budget
        _, info_short_optin = model.solve_steady_spec(
            f_spec, tol=1e-4, max_iter=2, restart=30, solver=SolverType.GMRES
        )
        assert info_short_optin.iterations == 2, (
            f"Opt-in max_iter=2 violated iteration budget: {info_short_optin}"
        )
        assert info_short_optin.matvecs == 3, (
            f"Opt-in max_iter=2 should match cap=10 (3 matvecs), got {info_short_optin}"
        )
        assert model.memory_bytes < 95 * mib

        # Full solve within single max_iter=120 budget with explicit opt-in: switches early
        x_optin, info_optin = model.solve_steady_spec(
            f_spec, tol=1e-4, max_iter=120, restart=30, solver=SolverType.GMRES
        )
        assert info_optin.converged, f"T37L20 m=15 opt-in switch did not converge: {info_optin}"
        assert info_optin.iterations <= 120, (
            f"Opt-in solve exceeded max_iter=120: {info_optin}"
        )
        assert info_optin.matvecs >= info_optin.iterations, (
            f"Opt-in matvecs ({info_optin.matvecs}) < iterations ({info_optin.iterations})"
        )
        assert info_optin.rel_residual <= 1e-4, f"Reported residual too high: {info_optin.rel_residual:.3e}"
        true_res_optin = float(
            np.linalg.norm(model.apply_operator(x_optin) + f_spec) / np.linalg.norm(f_spec)
        )
        assert true_res_optin <= 1e-4, f"Independent residual too high: {true_res_optin:.3e}"

        # Temporary full-Schur operator is released; handle memory stays capped
        assert model.precond_schur_cutoff == 20
        assert model.memory_bytes < 95 * mib

        # Runtime reconfiguration via set_precond_schur_max_m(37) -> full Schur
        model.set_precond_schur_max_m(37)
        assert model.precond_schur_cutoff == 37
        assert model.memory_bytes > mem_before
        x_reconfig, info_reconfig = model.solve_steady_spec(
            f_spec, tol=1e-4, max_iter=120, restart=30, solver=SolverType.GMRES
        )
        assert info_reconfig.converged, f"T37L20 m=15 reconfigured full Schur did not converge: {info_reconfig}"
        true_res_reconfig = float(
            np.linalg.norm(model.apply_operator(x_reconfig) + f_spec) / np.linalg.norm(f_spec)
        )
        assert true_res_reconfig <= 1e-4, f"Reconfigured independent residual too high: {true_res_reconfig:.3e}"

    # 2. Explicit full Schur via DryLBM(..., precond_schur_max_m=37)
    with DryLBM(truncation=37, nlev=20, num_threads=2, precond_schur_max_m=37) as model:
        u, Q = _build_problem(model)
        model.set_basic_state(u=u)
        assert model.precond_schur_cutoff == 37

        out = model.solve_steady(forcing_T=Q, tol=1e-4, max_iter=120, restart=30, solver=SolverType.GMRES)
        info_full = out["info"]
        assert info_full.converged, f"T37L20 m=15 explicit full Schur did not converge: {info_full}"
        assert info_full.rel_residual <= 1e-4

        f_spec = model.state_grid_to_spec(T=Q)
        x_full, info_full_spec = model.solve_steady_spec(
            f_spec, tol=1e-4, max_iter=120, restart=30, solver=SolverType.GMRES
        )
        assert info_full_spec.converged
        rel_diff = float(np.linalg.norm(x_full - x_optin) / np.linalg.norm(x_full))
        assert rel_diff < 5e-3, f"Opt-in switch and explicit full Schur diverged: rel_diff={rel_diff:.3e}"

    # 3. Measure actual peak RSS (VmHWM) in isolated subprocesses on Linux
    if Path("/proc/self/status").exists():
        import json
        import sys

        worker = """
import json, sys
import numpy as np
from openlbm import DryLBM, SolverType

def vm_hwm_mib():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split(":", 1)[1].strip().split()[0]) / 1024.0
    return 0.0

max_m = int(sys.argv[1])
fallback = bool(int(sys.argv[2]))
with DryLBM(truncation=37, nlev=20, num_threads=2, precond_schur_max_m=max_m, precond_schur_auto_fallback=fallback) as m:
    lat = m.lat[:, None]
    lon = np.deg2rad(m.lon[None, :])
    sig = m.sigma[:, None, None]
    u = 60.0 * np.sin(np.pi * sig) * np.exp(-0.5 * ((lat - 35.0) / 14.0) ** 2) * np.ones((1, 1, m.nlon))
    Q = (2.0 / 86400.0) * np.sin(np.pi * sig) * np.exp(-0.5 * ((lat - 35.0) / 14.0) ** 2) * np.cos(15.0 * lon)
    m.set_basic_state(u=u)
    f_spec = m.state_grid_to_spec(T=Q)
    _, info = m.solve_steady_spec(f_spec, tol=1e-4, max_iter=120, restart=30, solver=SolverType.GMRES)
    print(json.dumps({"peak_rss_mib": vm_hwm_mib(), "conv": info.converged}))
"""
        res_default = json.loads(
            subprocess.run([sys.executable, "-c", worker, "-1", "0"], capture_output=True, text=True, check=True).stdout
        )
        res_optin = json.loads(
            subprocess.run([sys.executable, "-c", worker, "-1", "1"], capture_output=True, text=True, check=True).stdout
        )
        res_full = json.loads(
            subprocess.run([sys.executable, "-c", worker, "37", "0"], capture_output=True, text=True, check=True).stdout
        )
        assert res_default["conv"] is False
        assert res_optin["conv"] is True
        assert res_full["conv"] is True
        # Default bounded adaptive mode must NOT incur the opt-in clone peak RSS spike
        assert res_default["peak_rss_mib"] + 50.0 < res_optin["peak_rss_mib"], (
            f"Default adaptive peak RSS ({res_default['peak_rss_mib']:.1f} MiB) should stay well below "
            f"opt-in clone switch peak RSS ({res_optin['peak_rss_mib']:.1f} MiB)"
        )
        # Explicit full Schur up front avoids dual-operator coexistence and has lower peak RSS than opt-in switch
        assert res_full["peak_rss_mib"] + 30.0 < res_optin["peak_rss_mib"], (
            f"Explicit full Schur peak RSS ({res_full['peak_rss_mib']:.1f} MiB) should be lower than "
            f"opt-in mid-solve clone switch peak RSS ({res_optin['peak_rss_mib']:.1f} MiB)"
        )


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="RLIMIT_AS regression requires Linux")
def test_gmres_bounded_slab_low_memory_and_fallback() -> None:
    """Verify GMRES bounds slab allocation independently of large/INT_MAX restart and falls back under tight RLIMIT_AS."""
    script = r"""
import resource
import numpy as np
from openlbm import DryLBM, SolverType


def get_vmsize_bytes() -> int:
    with open("/proc/self/status", encoding="utf-8") as fp:
        for line in fp:
            if line.startswith("VmSize:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmSize not found in /proc/self/status")


# 1. T3L2 resting solve with one mean-temperature coefficient and huge/INT_MAX restart
with DryLBM(truncation=3, nlev=2, num_threads=1) as model:
    model.set_basic_state_rest()
    f = np.zeros(model.state_size, dtype=np.float64)
    nmodes = model.state_size // (3 * model.nlev + 1)
    f[2 * model.nlev * nmodes] = 1e-6

    # Cap virtual memory well below the ~854 MiB that an unbounded restart=1,000,000 slab would request
    limit = max(128 * 1024 * 1024, get_vmsize_bytes() + 32 * 1024 * 1024)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    for restart in (30, 1_000_000, 2_147_483_647):
        x, info = model.solve_steady_spec(
            f, tol=1e-10, max_iter=restart, restart=restart, solver=SolverType.GMRES
        )
        assert info.converged, f"T3L2 restart={restart} did not converge: {info}"
        assert info.iterations == 1, f"Expected 1 iteration for restart={restart}, got {info.iterations}"
        rel_res = float(np.linalg.norm(model.apply_operator(x) + f) / np.linalg.norm(f))
        assert rel_res < 1e-12, f"T3L2 restart={restart} rel_res too high: {rel_res:.3e}"
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, f"T3L2 low-memory regression failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    # 2. T42L20 resting solve under RLIMIT_AS tighter than a single 64-column (~55 MiB) slab,
    # verifying SlabBasis falls back to smaller chunks on std::bad_alloc.
    fallback_script = r"""
import resource
import numpy as np
from openlbm import DryLBM, SolverType


def get_vmsize_bytes() -> int:
    with open("/proc/self/status", encoding="utf-8") as fp:
        for line in fp:
            if line.startswith("VmSize:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmSize not found in /proc/self/status")


with DryLBM(truncation=42, nlev=20, num_threads=1) as model:
    model.set_basic_state_rest()
    f = np.zeros(model.state_size, dtype=np.float64)
    nmodes = model.state_size // (3 * model.nlev + 1)
    f[2 * model.nlev * nmodes] = 1e-6

    # 32 MiB headroom is strictly less than a 64-col (~55 MiB) T42L20 slab, forcing fallback
    limit = get_vmsize_bytes() + 32 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    x, info = model.solve_steady_spec(
        f, tol=1e-10, max_iter=1_000_000, restart=1_000_000, solver=SolverType.GMRES
    )
    assert info.converged, f"T42L20 fallback solve did not converge: {info}"
    assert info.iterations == 1, f"Expected 1 iteration, got {info.iterations}"
    rel_res = float(np.linalg.norm(model.apply_operator(x) + f) / np.linalg.norm(f))
    assert rel_res < 1e-12, f"T42L20 fallback rel_res too high: {rel_res:.3e}"
"""
    proc_fb = subprocess.run([sys.executable, "-c", fallback_script], capture_output=True, text=True)
    assert proc_fb.returncode == 0, (
        f"T42L20 OOM chunk-fallback regression failed:\nstdout:\n{proc_fb.stdout}\nstderr:\n{proc_fb.stderr}"
    )


def test_gmres_restart_contract_convergence_3d_t16l8() -> None:
    """Verify GMRES preserves convergence across low and high restart values on a nonzonal T16L8 3D basic state."""
    with DryLBM(truncation=16, nlev=8, num_threads=1) as model:
        bs = make_3d_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=45.0)
        lat_rad = np.deg2rad(model.lat)
        lon_rad = np.deg2rad(model.lon)
        vert = np.exp(-0.5 * ((model.sigma - 0.30) / 0.20) ** 2)[:, None, None]
        bs["u"] = np.ascontiguousarray(
            bs["u"] + 12.0 * vert * (np.sin(2.0 * lat_rad)[None, :, None] ** 2) * np.cos(2.0 * lon_rad)[None, None, :],
            dtype=np.float64,
        )
        bs["v"] = np.ascontiguousarray(
            bs["v"] + 6.0 * vert * (np.cos(lat_rad)[None, :, None] ** 2) * np.sin(2.0 * lon_rad)[None, None, :],
            dtype=np.float64,
        )
        model.set_basic_state(**bs)

        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=2.0)
        f_spec = model.state_grid_to_spec(T=Q)
        f_norm = float(np.linalg.norm(f_spec))

        pi0_idx = 3 * model.nlev * model.nmodes
        solutions: dict[int, np.ndarray] = {}
        for restart in (5, 30, 60):
            x_spec, info = model.solve_steady_spec(
                f_spec, tol=1e-8, max_iter=300, restart=restart, solver=SolverType.GMRES
            )
            res = model.apply_operator(x_spec) + f_spec
            phys_rel_res = float(np.linalg.norm(res) / f_norm)
            res_pinned = res.copy()
            res_pinned[pi0_idx] -= 1e-6 * x_spec[pi0_idx]
            pinned_rel_res = float(np.linalg.norm(res_pinned) / f_norm)
            assert info.pinned_converged, (
                f"T16L8 3D GMRES with restart={restart} failed to converge (pinned): "
                f"iters={info.iterations}, pinned_rel_res={pinned_rel_res:.3e}"
            )
            assert info.iterations <= 300
            assert pinned_rel_res <= 1e-8, (
                f"T16L8 3D GMRES direct pinned residual too high for restart={restart}: {pinned_rel_res:.3e}"
            )
            np.testing.assert_allclose(info.pinned_rel_residual, pinned_rel_res, rtol=1e-12, atol=0.0)
            np.testing.assert_allclose(info.rel_residual, phys_rel_res, rtol=1e-12, atol=0.0)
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
        true_res = float(np.linalg.norm(model.apply_operator(x_spec) + f_spec) / np.linalg.norm(f_spec))
        assert true_res < 1e-6, (
            f"True physical residual too high for {basic_state}/{zero_field}: {true_res:.3e}"
        )


def test_basic_state_update_repacks_workspace() -> None:
    """Updating basic state on an existing operator must re-pack cached padded buffers."""
    rng = np.random.default_rng(77)
    with DryLBM(truncation=21, nlev=10) as m_reused, DryLBM(
        truncation=21, nlev=10
    ) as m_fresh:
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
        mem_non_rest = m_reused.memory_bytes
        ngrid2d = len(m_reused.lat) * len(m_reused.lon)
        level_stride = ngrid2d + 8 if (ngrid2d * 8) % 4096 == 0 else ngrid2d
        # 11 scratch + 8 cached 3D basic-state buffers (one with K+1 half-levels)
        min_ws_3d_bytes = (19 * m_reused.nlev + 1) * level_stride * 8
        assert mem_non_rest - mem_rest >= min_ws_3d_bytes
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
        x_spec, info = model.solve_steady_spec(f_spec, tol=1e-9, max_iter=400, restart=50)
        assert info.converged and info.rel_residual < 1e-8

        integ = model.integrate(
            forcing_T=Q,
            dt=1800.0,
            nsteps=10,
            scheme=TimeScheme.SEMI_IMPLICIT,
        )
        assert np.all(np.isfinite(integ["T"]))
        assert float(np.max(np.abs(integ["T"]))) > 0.0
