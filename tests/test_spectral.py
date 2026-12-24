"""Tests for OpenLBM spherical-harmonic spectral transforms (scalar & vector)."""

from __future__ import annotations

import numpy as np
import pytest

from openlbm import DryLBM


@pytest.mark.parametrize("truncation", [21, 42])
def test_scalar_2d_spectral_roundtrip(truncation: int) -> None:
    rng = np.random.default_rng(100 + truncation)
    with DryLBM(truncation=truncation, nlev=5) as model:
        spec_in = rng.standard_normal(model.nmodes)
        grid = model.spec_to_grid_2d(spec_in)
        spec_out = model.grid_to_spec_2d(grid)

        max_err = float(np.max(np.abs(spec_out - spec_in)))
        rel_err = float(np.linalg.norm(spec_out - spec_in) / np.linalg.norm(spec_in))
        assert max_err < 1e-11, f"T{truncation} 2D max round-trip error {max_err:.3e}"
        assert rel_err < 1e-12, f"T{truncation} 2D rel round-trip error {rel_err:.3e}"


def test_scalar_3d_spectral_roundtrip_and_parseval() -> None:
    rng = np.random.default_rng(2025)
    with DryLBM(truncation=21, nlev=20) as model:
        spec_in = rng.standard_normal((model.nlev, model.nmodes))
        grid = model.spec_to_grid_3d(spec_in)
        spec_out = model.grid_to_spec_3d(grid)

        rel_err = float(np.linalg.norm(spec_out - spec_in) / np.linalg.norm(spec_in))
        assert rel_err < 1e-12, f"3D scalar spectral round-trip error {rel_err:.3e}"

        # Constant field on the sphere should project onto a single (n=0, m=0) mode
        const_grid = np.full((model.nlat, model.nlon), 3.25, dtype=np.float64)
        const_spec = model.grid_to_spec_2d(const_grid)
        recon = model.spec_to_grid_2d(const_spec)
        np.testing.assert_allclose(recon, const_grid, rtol=1e-12, atol=1e-12)
        assert np.max(np.abs(const_spec[1:])) < 1e-12


def test_vector_vordiv_uv_roundtrip() -> None:
    """Verify spectral (vor, div) -> (u, v) -> (vor, div) round-trip accuracy."""
    rng = np.random.default_rng(777)
    with DryLBM(truncation=21, nlev=6) as model:
        vor_in = rng.standard_normal((model.nlev, model.nmodes)) * 1e-5
        div_in = rng.standard_normal((model.nlev, model.nmodes)) * 1e-6
        # n=0 (m=0) mode of vorticity & divergence is globally zero on a sphere
        vor_in[:, 0] = 0.0
        div_in[:, 0] = 0.0

        u, v = model.vordiv_to_uv(vor_in, div_in)
        assert u.shape == (model.nlev, model.nlat, model.nlon)
        assert v.shape == (model.nlev, model.nlat, model.nlon)
        assert np.all(np.isfinite(u)) and np.all(np.isfinite(v))

        vor_out, div_out = model.uv_to_vordiv(u, v)

        vor_err = float(np.linalg.norm(vor_out - vor_in) / np.linalg.norm(vor_in))
        div_err = float(np.linalg.norm(div_out - div_in) / np.linalg.norm(div_in))
        assert vor_err < 1e-10, f"Vorticity vector round-trip error {vor_err:.3e}"
        assert div_err < 1e-10, f"Divergence vector round-trip error {div_err:.3e}"


def test_solid_body_rotation_vorticity_divergence() -> None:
    """Analytic check: u = U0 * cos(phi), v = 0 => vor = (2 U0 / a) * sin(phi), div = 0."""
    u0 = 15.0
    a = 6.371e6
    with DryLBM(truncation=21, nlev=2) as model:
        phi = np.deg2rad(model.lat)
        u_2d = np.broadcast_to((u0 * np.cos(phi))[:, None], (model.nlat, model.nlon))
        u = np.broadcast_to(u_2d[None, :, :], (model.nlev, model.nlat, model.nlon)).copy()
        v = np.zeros_like(u)

        vor_spec, div_spec = model.uv_to_vordiv(u, v)
        vor_grid = model.spec_to_grid_3d(vor_spec)
        div_grid = model.spec_to_grid_3d(div_spec)

        vor_exact = np.broadcast_to(
            ((2.0 * u0 / a) * np.sin(phi))[None, :, None],
            (model.nlev, model.nlat, model.nlon),
        )
        np.testing.assert_allclose(vor_grid, vor_exact, rtol=1e-10, atol=1e-14)
        assert float(np.max(np.abs(div_grid))) < 1e-15


def test_state_pack_unpack_roundtrip() -> None:
    rng = np.random.default_rng(999)
    with DryLBM(truncation=21, nlev=5) as model:
        # Build band-limited fields by starting in spectral space
        vor_s = rng.standard_normal((model.nlev, model.nmodes)) * 1e-5
        div_s = rng.standard_normal((model.nlev, model.nmodes)) * 1e-6
        T_s = rng.standard_normal((model.nlev, model.nmodes)) * 1.0
        pi_s = rng.standard_normal(model.nmodes) * 1e-3
        vor_s[:, 0] = 0.0
        div_s[:, 0] = 0.0

        state_in = np.concatenate([vor_s.ravel(), div_s.ravel(), T_s.ravel(), pi_s.ravel()])
        grid_fields = model.state_spec_to_grid(state_in)
        state_out = model.state_grid_to_spec(
            vor=grid_fields["vor"],
            div=grid_fields["div"],
            T=grid_fields["T"],
            ps=grid_fields["ps"],
            ps_is_pa=True,
        )
        rel_err = float(np.linalg.norm(state_out - state_in) / np.linalg.norm(state_in))
        assert rel_err < 1e-11


def test_parseval_energy_identity() -> None:
    """Verify Parseval's identity: global Gauss-weighted L2 norm equals weighted spectral L2 norm.

    In real spherical harmonics (m=0 has 1 real coeff, m>0 has Re/Im pair for 2*Re(c e^{im lon})),
    the first (T+1) modes (m=0) have weight 1 and the remaining modes (m>0) have weight 2.
    """
    rng = np.random.default_rng(31415)
    with DryLBM(truncation=21, nlev=2) as model:
        weights = np.full(model.nmodes, 2.0, dtype=np.float64)
        weights[: model.truncation + 1] = 1.0

        spec = rng.standard_normal(model.nmodes)
        grid = model.spec_to_grid_2d(spec)

        # Global spherical mean of grid^2 using Gauss weights (sum(w)=2) and uniform lon
        # (1 / (4 pi)) \int f^2 dOmega = (1 / (2 * nlon)) * sum_j w_j sum_i grid[j, i]^2
        grid_energy = 0.5 * float(np.sum(model.gauss_weights[:, None] * (grid ** 2))) / model.nlon
        spec_energy = float(np.sum(weights * (spec ** 2)))
        np.testing.assert_allclose(grid_energy, spec_energy, rtol=1e-12, atol=1e-14)

        # Also check inner product <f, g>_grid == <f_spec, g_spec>_w
        spec2 = rng.standard_normal(model.nmodes)
        grid2 = model.spec_to_grid_2d(spec2)
        inner_grid = 0.5 * float(np.sum(model.gauss_weights[:, None] * grid * grid2)) / model.nlon
        inner_spec = float(np.sum(weights * spec * spec2))
        np.testing.assert_allclose(inner_grid, inner_spec, rtol=1e-12, atol=1e-14)


def test_spherical_symmetry_and_div_vorticity_identities() -> None:
    """Verify purely divergent and purely rotational flow identities + equatorial symmetry."""
    a = 6.371e6
    with DryLBM(truncation=21, nlev=2) as model:
        phi = np.deg2rad(model.lat)
        lam = np.deg2rad(model.lon)

        # Purely divergent zonal-mean meridional wind: u = 0, v = V0 * cos(phi)
        # => div = (1 / (a cos phi)) d(v cos phi)/dphi = -(2 V0 / a) sin(phi), vor = 0
        v0 = 10.0
        u_div = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        v_div = np.broadcast_to((v0 * np.cos(phi))[None, :, None], (model.nlev, model.nlat, model.nlon)).copy()

        vor_s, div_s = model.uv_to_vordiv(u_div, v_div)
        vor_g = model.spec_to_grid_3d(vor_s)
        div_g = model.spec_to_grid_3d(div_s)

        div_exact = np.broadcast_to(
            (-(2.0 * v0 / a) * np.sin(phi))[None, :, None],
            (model.nlev, model.nlat, model.nlon),
        )
        np.testing.assert_allclose(div_g, div_exact, rtol=1e-10, atol=1e-14)
        assert float(np.max(np.abs(vor_g))) < 1e-15

        # Equatorial symmetry: even/odd latitude fields preserve parity under transform
        even_grid = np.cos(phi)[:, None] * np.cos(2.0 * lam)[None, :]
        odd_grid = np.sin(phi)[:, None] * np.sin(3.0 * lam)[None, :]
        even_rec = model.spec_to_grid_2d(model.grid_to_spec_2d(even_grid))
        odd_rec = model.spec_to_grid_2d(model.grid_to_spec_2d(odd_grid))
        np.testing.assert_allclose(even_rec, even_rec[::-1, :], atol=1e-13)
        np.testing.assert_allclose(odd_rec, -odd_rec[::-1, :], atol=1e-13)


def test_laplacian_and_gradient_identities() -> None:
    """Verify spectral Laplacian eigenvalue -n(n+1)/a^2 and div(grad(phi)) == Lap(phi), curl(grad(phi)) == 0."""
    a = 6.371e6
    with DryLBM(truncation=21, nlev=2) as model:
        phi = np.deg2rad(model.lat)
        lam = np.deg2rad(model.lon)

        # Spherical harmonic Y_2^1 proportional to sin(phi) cos(phi) cos(lam) (total wavenumber n=2, m=1)
        # Analytical surface gradient on sphere of radius a:
        #   u = (1 / (a cos phi)) dY/dlam = -(1 / a) sin(phi) sin(lam)
        #   v = (1 / a) dY/dphi           =  (1 / a) cos(2 phi) cos(lam)
        # Analytical Laplacian: Lap(Y) = -n(n+1)/a^2 * Y = -6/a^2 * Y
        Y = (np.sin(phi) * np.cos(phi))[:, None] * np.cos(lam)[None, :]
        grad_u = (-(1.0 / a) * np.sin(phi))[:, None] * np.sin(lam)[None, :]
        grad_v = ((1.0 / a) * np.cos(2.0 * phi))[:, None] * np.cos(lam)[None, :]

        u3 = np.broadcast_to(grad_u[None, :, :], (model.nlev, model.nlat, model.nlon)).copy()
        v3 = np.broadcast_to(grad_v[None, :, :], (model.nlev, model.nlat, model.nlon)).copy()
        vor_s, div_s = model.uv_to_vordiv(u3, v3)
        vor_g = model.spec_to_grid_3d(vor_s)
        div_g = model.spec_to_grid_3d(div_s)

        # curl(grad(Y)) == 0
        assert float(np.max(np.abs(vor_g))) < 1e-20, f"curl(grad(Y)) non-zero: {np.max(np.abs(vor_g)):.3e}"
        # div(grad(Y)) == -6/a^2 * Y
        lap_exact = np.broadcast_to((-6.0 / (a * a) * Y)[None, :, :], (model.nlev, model.nlat, model.nlon))
        np.testing.assert_allclose(div_g, lap_exact, rtol=1e-11, atol=1e-22)

        # Conversely, a pure streamfunction psi = Y gives u = -(1/a) dY/dphi, v = (1/(a cos phi)) dY/dlam
        # => div == 0 and vor == Lap(Y) = -6/a^2 * Y
        rot_u = np.broadcast_to((-grad_v)[None, :, :], (model.nlev, model.nlat, model.nlon)).copy()
        rot_v = np.broadcast_to(grad_u[None, :, :], (model.nlev, model.nlat, model.nlon)).copy()
        vor_r, div_r = model.uv_to_vordiv(rot_u, rot_v)
        np.testing.assert_allclose(model.spec_to_grid_3d(vor_r), lap_exact, rtol=1e-11, atol=1e-22)
        assert float(np.max(np.abs(model.spec_to_grid_3d(div_r)))) < 1e-20


@pytest.mark.parametrize(
    ("truncation", "nlon"),
    [
        (3, 8),     # 2^3 (odd power)
        (5, 16),    # 2^4 (even power)
        (10, 32),   # 2^5 (odd power)
        (21, 64),   # 2^6 (even power)
        (42, 128),  # 2^7 (odd power)
        (63, 256),  # 2^8 (even power)
    ],
)
def test_stockham_fft_power_of_two_nlon_roundtrip(truncation: int, nlon: int) -> None:
    """Verify Stockham mixed-radix FFT accuracy across even and odd powers of two nlon."""
    rng = np.random.default_rng(500 + nlon)
    with DryLBM(truncation=truncation, nlon=nlon, nlev=3) as model:
        assert model.nlon == nlon

        # 2D & 3D scalar round-trip
        spec_2d = rng.standard_normal(model.nmodes)
        out_2d = model.grid_to_spec_2d(model.spec_to_grid_2d(spec_2d))
        rel_2d = float(np.linalg.norm(out_2d - spec_2d) / np.linalg.norm(spec_2d))
        assert rel_2d < 1e-12, f"nlon={nlon} 2D scalar round-trip error {rel_2d:.3e}"

        spec_3d = rng.standard_normal((model.nlev, model.nmodes))
        out_3d = model.grid_to_spec_3d(model.spec_to_grid_3d(spec_3d))
        rel_3d = float(np.linalg.norm(out_3d - spec_3d) / np.linalg.norm(spec_3d))
        assert rel_3d < 1e-12, f"nlon={nlon} 3D scalar round-trip error {rel_3d:.3e}"

        # Vector (vor, div) <-> (u, v) round-trip
        vor_in = rng.standard_normal((model.nlev, model.nmodes)) * 1e-5
        div_in = rng.standard_normal((model.nlev, model.nmodes)) * 1e-6
        vor_in[:, 0] = 0.0
        div_in[:, 0] = 0.0
        u, v = model.vordiv_to_uv(vor_in, div_in)
        vor_out, div_out = model.uv_to_vordiv(u, v)
        vor_err = float(np.linalg.norm(vor_out - vor_in) / np.linalg.norm(vor_in))
        div_err = float(np.linalg.norm(div_out - div_in) / np.linalg.norm(div_in))
        assert vor_err < 1e-10, f"nlon={nlon} vorticity round-trip error {vor_err:.3e}"
        assert div_err < 1e-10, f"nlon={nlon} divergence round-trip error {div_err:.3e}"


def test_curl_div_optional_output_pointers() -> None:
    """Verify curl_div_2d produces identical results for all optional output pointer combinations."""
    import ctypes

    double_p = ctypes.POINTER(ctypes.c_double)
    rng = np.random.default_rng(2026)

    with DryLBM(truncation=21, nlev=4) as model:
        vor_in = rng.standard_normal((model.nlev, model.nmodes)) * 1e-5
        div_in = rng.standard_normal((model.nlev, model.nmodes)) * 1e-6
        vor_in[:, 0] = 0.0
        div_in[:, 0] = 0.0
        u, v = model.vordiv_to_uv(vor_in, div_in)
        u_c = np.ascontiguousarray(u, dtype=np.float64)
        v_c = np.ascontiguousarray(v, dtype=np.float64)

        h = model._require_handle()
        fn = model._lib.openlbm_uv_to_vordiv

        # 1. Both curl_spec and div_spec non-null
        vor_both = np.empty((model.nlev, model.nmodes), dtype=np.float64)
        div_both = np.empty((model.nlev, model.nmodes), dtype=np.float64)
        rc = fn(
            h,
            u_c.ctypes.data_as(double_p),
            v_c.ctypes.data_as(double_p),
            vor_both.ctypes.data_as(double_p),
            div_both.ctypes.data_as(double_p),
        )
        assert rc == 0

        # 2. curl_spec == nullptr (div only)
        div_only = np.full((model.nlev, model.nmodes), np.nan, dtype=np.float64)
        rc = fn(
            h,
            u_c.ctypes.data_as(double_p),
            v_c.ctypes.data_as(double_p),
            None,
            div_only.ctypes.data_as(double_p),
        )
        assert rc == 0
        np.testing.assert_allclose(div_only, div_both, rtol=0.0, atol=0.0)

        # 3. div_spec == nullptr (curl only)
        vor_only = np.full((model.nlev, model.nmodes), np.nan, dtype=np.float64)
        rc = fn(
            h,
            u_c.ctypes.data_as(double_p),
            v_c.ctypes.data_as(double_p),
            vor_only.ctypes.data_as(double_p),
            None,
        )
        assert rc == 0
        np.testing.assert_allclose(vor_only, vor_both, rtol=0.0, atol=0.0)

        # 4. Both curl_spec and div_spec nullptr (early return)
        rc = fn(
            h,
            u_c.ctypes.data_as(double_p),
            v_c.ctypes.data_as(double_p),
            None,
            None,
        )
        assert rc == 0


def test_single_worker_scratch_independent_of_visible_cpus() -> None:
    """Regression: num_threads=1 must not eagerly allocate scratch for idle visible CPUs."""
    import json
    import os
    import subprocess
    import sys

    T, nlat, nlon = 85, 128, 256
    expected_batched_one_worker = 12 * (T + 1) * (nlat // 2) * 8

    # 1. In-process check: batched C/D/E scratch grows by exactly 1 worker on apply_operator
    rng = np.random.default_rng(1234)
    with DryLBM(truncation=T, nlat=nlat, nlon=nlon, nlev=1, num_threads=1) as model:
        u = rng.standard_normal((1, nlat, nlon)) * 5.0
        v = rng.standard_normal((1, nlat, nlon)) * 2.0
        temp = 270.0 + rng.standard_normal((1, nlat, nlon))
        ps = np.full((nlat, nlon), 100000.0)
        model.set_basic_state(u=u, v=v, T=temp, ps=ps)
        mem_before_apply = model.memory_bytes

        x = rng.standard_normal(model.state_size) * 1e-5
        _ = model.apply_operator(x)
        mem_after_apply = model.memory_bytes

    assert mem_after_apply - mem_before_apply == expected_batched_one_worker

    # 2. Subprocess check (Linux with >1 visible CPUs): memory_bytes with num_threads=1
    #    must be identical whether 1 CPU or all visible CPUs are in the affinity mask.
    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) > 1:
            probe = (
                "import json, numpy as np\n"
                "from openlbm import DryLBM\n"
                f"T, nlat, nlon = {T}, {nlat}, {nlon}\n"
                "rng = np.random.default_rng(42)\n"
                "with DryLBM(truncation=T, nlat=nlat, nlon=nlon, nlev=1, num_threads=1) as m:\n"
                "    m_init = m.memory_bytes\n"
                "    u = rng.standard_normal((1, nlat, nlon)) * 5.0\n"
                "    v = rng.standard_normal((1, nlat, nlon)) * 2.0\n"
                "    temp = 270.0 + rng.standard_normal((1, nlat, nlon))\n"
                "    ps = np.full((nlat, nlon), 100000.0)\n"
                "    m.set_basic_state(u=u, v=v, T=temp, ps=ps)\n"
                "    m_bs = m.memory_bytes\n"
                "    x = rng.standard_normal(m.state_size) * 1e-5\n"
                "    _ = m.apply_operator(x)\n"
                "    m_apply = m.memory_bytes\n"
                "print(json.dumps({'init': m_init, 'bs': m_bs, 'apply': m_apply}))\n"
            )
            r_all = json.loads(subprocess.check_output([sys.executable, "-c", probe], text=True))
            r_one = json.loads(
                subprocess.check_output(
                    [sys.executable, "-c", f"import os; os.sched_setaffinity(0, {{{cpus[0]}}})\n" + probe],
                    text=True,
                )
            )
            assert r_all["init"] == r_one["init"]
            assert r_all["bs"] == r_one["bs"]
            assert r_all["apply"] == r_one["apply"]
            assert r_all["apply"] - r_all["bs"] == expected_batched_one_worker


def test_lazy_scratch_thread_safe_growth() -> None:
    """Verify SpectralTransform lazily grows per-thread scratch safely when thread count increases."""
    rng = np.random.default_rng(2027)
    with DryLBM(truncation=21, nlev=8, num_threads=1) as model:
        u = rng.standard_normal((model.nlev, model.nlat, model.nlon)) * 5.0
        v = rng.standard_normal((model.nlev, model.nlat, model.nlon)) * 2.0
        temp = 270.0 + rng.standard_normal((model.nlev, model.nlat, model.nlon))
        ps = np.full((model.nlat, model.nlon), 100000.0)
        model.set_basic_state(u=u, v=v, T=temp, ps=ps)

        x = rng.standard_normal(model.state_size) * 1e-5
        s_in = rng.standard_normal((model.nlev, model.nmodes))
        y1 = model.apply_operator(x)
        s1 = model.grid_to_spec_3d(model.spec_to_grid_3d(s_in))
        mem_1 = model.memory_bytes

        # Raise OpenMP thread count via a second handle and exercise the original handle concurrently
        with DryLBM(truncation=21, nlev=8, num_threads=4):
            y4 = model.apply_operator(x)
            s4 = model.grid_to_spec_3d(model.spec_to_grid_3d(s_in))
            mem_4 = model.memory_bytes

        np.testing.assert_allclose(y4, y1, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(s4, s1, rtol=1e-12, atol=1e-14)
        assert mem_4 >= mem_1


