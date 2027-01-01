"""Tests for OpenLBM spherical-harmonic spectral transforms (scalar & vector)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from _native_helpers import run_inline_cpp_harness
from openlbm import DryLBM

REPO_ROOT = Path(__file__).resolve().parent.parent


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
        grid_energy = 0.5 * float(np.sum(model.gauss_weights[:, None] * (grid**2))) / model.nlon
        spec_energy = float(np.sum(weights * (spec**2)))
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
        v_div = np.broadcast_to(
            (v0 * np.cos(phi))[None, :, None], (model.nlev, model.nlat, model.nlon)
        ).copy()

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
        assert float(np.max(np.abs(vor_g))) < 1e-20, (
            f"curl(grad(Y)) non-zero: {np.max(np.abs(vor_g)):.3e}"
        )
        # div(grad(Y)) == -6/a^2 * Y
        lap_exact = np.broadcast_to(
            (-6.0 / (a * a) * Y)[None, :, :], (model.nlev, model.nlat, model.nlon)
        )
        np.testing.assert_allclose(div_g, lap_exact, rtol=1e-11, atol=1e-22)

        # Conversely, a pure streamfunction psi = Y gives u = -(1/a) dY/dphi, v = (1/(a cos phi)) dY/dlam
        # => div == 0 and vor == Lap(Y) = -6/a^2 * Y
        rot_u = np.broadcast_to((-grad_v)[None, :, :], (model.nlev, model.nlat, model.nlon)).copy()
        rot_v = np.broadcast_to(grad_u[None, :, :], (model.nlev, model.nlat, model.nlon)).copy()
        vor_r, div_r = model.uv_to_vordiv(rot_u, rot_v)
        np.testing.assert_allclose(model.spec_to_grid_3d(vor_r), lap_exact, rtol=1e-11, atol=1e-22)
        assert float(np.max(np.abs(model.spec_to_grid_3d(div_r)))) < 1e-20


@pytest.mark.parametrize(("truncation", "nlev"), [(21, 4), (21, 8), (42, 9)])
def test_curl_div_optional_output_pointers(truncation: int, nlev: int) -> None:
    """Verify exact batched curl/div results for every optional output pointer combination."""
    import ctypes

    double_p = ctypes.POINTER(ctypes.c_double)
    rng = np.random.default_rng(2026)

    # Force complete four-level panels regardless of the host's default thread team.
    # Cover an isolated panel, successive full panels, and a full panel plus partial tail.
    with DryLBM(truncation=truncation, nlev=nlev, num_threads=1) as model:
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

    # 1. In-process check: with num_threads=1, DryLBM allocates only 1 active worker slot during
    #    setup and reuses it across grid_to_spec_2d and apply_operator with zero extra scratch.
    rng = np.random.default_rng(1234)
    with DryLBM(truncation=T, nlat=nlat, nlon=nlon, nlev=1, num_threads=1) as model:
        mem_init = model.memory_bytes
        g_in = rng.standard_normal((nlat, nlon))
        _ = model.grid_to_spec_2d(g_in)
        mem_after_g2s = model.memory_bytes

        u = rng.standard_normal((1, nlat, nlon)) * 5.0
        v = rng.standard_normal((1, nlat, nlon)) * 2.0
        temp = 270.0 + rng.standard_normal((1, nlat, nlon))
        ps = np.full((nlat, nlon), 100000.0)
        model.set_basic_state(u=u, v=v, T=temp, ps=ps)
        mem_before_apply = model.memory_bytes

        x = rng.standard_normal(model.state_size) * 1e-5
        _ = model.apply_operator(x)
        mem_after_apply = model.memory_bytes

    assert mem_after_g2s == mem_init
    assert mem_after_apply == mem_before_apply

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
                "    _ = m.grid_to_spec_2d(rng.standard_normal((nlat, nlon)))\n"
                "    m_g2s = m.memory_bytes\n"
                "    u = rng.standard_normal((1, nlat, nlon)) * 5.0\n"
                "    v = rng.standard_normal((1, nlat, nlon)) * 2.0\n"
                "    temp = 270.0 + rng.standard_normal((1, nlat, nlon))\n"
                "    ps = np.full((nlat, nlon), 100000.0)\n"
                "    m.set_basic_state(u=u, v=v, T=temp, ps=ps)\n"
                "    m_bs = m.memory_bytes\n"
                "    x = rng.standard_normal(m.state_size) * 1e-5\n"
                "    _ = m.apply_operator(x)\n"
                "    m_apply = m.memory_bytes\n"
                "print(json.dumps({'init': m_init, 'g2s': m_g2s, 'bs': m_bs, 'apply': m_apply}))\n"
            )
            r_all = json.loads(subprocess.check_output([sys.executable, "-c", probe], text=True))
            r_one = json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        "-c",
                        f"import os; os.sched_setaffinity(0, {{{cpus[0]}}})\n" + probe,
                    ],
                    text=True,
                )
            )
            assert r_all["init"] == r_one["init"]
            assert r_all["g2s"] == r_one["g2s"]
            assert r_all["bs"] == r_one["bs"]
            assert r_all["apply"] == r_one["apply"]
            assert r_all["g2s"] == r_all["init"]
            assert r_all["apply"] == r_all["bs"]


def test_lazy_scratch_thread_safe_growth() -> None:
    """Verify SpectralTransform lazily grows per-thread scratch safely under concurrent callers."""
    import concurrent.futures
    import threading

    rng = np.random.default_rng(2027)
    with (
        DryLBM(truncation=21, nlev=8, num_threads=1) as ref,
        DryLBM(truncation=21, nlev=8, num_threads=4) as model,
    ):
        u = rng.standard_normal((ref.nlev, ref.nlat, ref.nlon)) * 5.0
        v = rng.standard_normal((ref.nlev, ref.nlat, ref.nlon)) * 2.0
        temp = 270.0 + rng.standard_normal((ref.nlev, ref.nlat, ref.nlon))
        ps = np.full((ref.nlat, ref.nlon), 100000.0)
        ref.set_basic_state(u=u, v=v, T=temp, ps=ps)
        model.set_basic_state(u=u, v=v, T=temp, ps=ps)

        x = rng.standard_normal(ref.state_size) * 1e-5
        s_in = rng.standard_normal((ref.nlev, ref.nmodes))
        y_ref = ref.apply_operator(x)
        s_ref = ref.grid_to_spec_3d(ref.spec_to_grid_3d(s_in))

        # Single-caller baseline on the multi-threaded handle
        y_single = model.apply_operator(x)
        s_single = model.grid_to_spec_3d(model.spec_to_grid_3d(s_in))
        mem_before = model.memory_bytes

        # Concurrent callers on the same handle force lazy scratch pool growth beyond 1 team
        barrier = threading.Barrier(2, timeout=5.0)

        def worker() -> tuple[np.ndarray, np.ndarray]:
            barrier.wait()
            y_out = model.apply_operator(x)
            s_out = model.grid_to_spec_3d(model.spec_to_grid_3d(s_in))
            return y_out, s_out

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(worker) for _ in range(2)]
            results = [f.result(timeout=10.0) for f in futs]

        mem_after = model.memory_bytes

        np.testing.assert_allclose(y_single, y_ref, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(s_single, s_ref, rtol=1e-12, atol=1e-14)
        for y_out, s_out in results:
            np.testing.assert_allclose(y_out, y_ref, rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(s_out, s_ref, rtol=1e-12, atol=1e-14)
        assert mem_after >= mem_before


def test_spectral_bad_alloc_fault_recovery_and_cross_team_isolation(tmp_path) -> None:
    """Subprocess regression: bad_alloc in scratch allocation never calls std::terminate,
    recovers cleanly on retry, and concurrent teams sharing a const SpectralTransform
    never alias scratch buffers."""
    cpp_code = r"""
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <new>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "openlbm/grid.hpp"
#include "openlbm/operator.hpp"
#include "openlbm/spectral.hpp"

namespace {
std::atomic<std::size_t> g_min_fail_size{0};
std::atomic<bool> g_worker_only{false};
std::atomic<int> g_fail_countdown{0};  // >0: throw when countdown hits 1; <0: always throw
std::atomic<int> g_injected_count{0};

bool should_fail_alloc(std::size_t n) noexcept {
    const std::size_t target = g_min_fail_size.load(std::memory_order_relaxed);
    if (target == 0 || n < target) {
        return false;
    }
    if (g_worker_only.load(std::memory_order_relaxed)) {
#ifdef _OPENMP
        if (!omp_in_parallel()) {
            return false;
        }
#else
        return false;
#endif
    }
    int cur = g_fail_countdown.load(std::memory_order_relaxed);
    if (cur < 0) {
        g_injected_count.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    while (cur > 0) {
        if (g_fail_countdown.compare_exchange_weak(cur, cur - 1, std::memory_order_relaxed)) {
            if (cur == 1) {
                g_injected_count.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            return false;
        }
    }
    return false;
}

void arm_fault(std::size_t bytes, bool worker_only, int countdown) noexcept {
    g_injected_count.store(0, std::memory_order_relaxed);
    g_worker_only.store(worker_only, std::memory_order_relaxed);
    g_fail_countdown.store(countdown, std::memory_order_relaxed);
    g_min_fail_size.store(bytes, std::memory_order_release);
}

void disarm_fault() noexcept {
    g_min_fail_size.store(0, std::memory_order_release);
    g_fail_countdown.store(0, std::memory_order_relaxed);
    g_worker_only.store(false, std::memory_order_relaxed);
}

void custom_terminate() noexcept {
    std::_Exit(77);
}
}  // namespace

void* operator new(std::size_t n) {
    if (should_fail_alloc(n)) {
        throw std::bad_alloc();
    }
    void* p = std::malloc(n == 0 ? 1 : n);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

int main() {
    std::set_terminate(custom_terminate);

#ifdef _OPENMP
    omp_set_num_threads(2);
#endif

    using namespace openlbm;
    Config cfg = Config::make_default(21, 4);
    Grid grid = Grid::create(
        cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev,
        cfg.sigma.data(), cfg.radius, cfg.omega,
        cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref
    );

    // A worker slot now makes one large allocation for all panels and FFT
    // buffers. A single panel is a lower bound, independent of padding.
    const std::size_t panel_bytes =
        static_cast<std::size_t>(SpectralTransform::kVectorBatch) *
        (static_cast<std::size_t>(grid.T + 1) * static_cast<std::size_t>(grid.nlat / 2) + 8) *
        sizeof(double);
    assert(panel_bytes == 11520);

    const std::size_t n2d = static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
    const std::size_t n3d = static_cast<std::size_t>(grid.nlev) * n2d;
    const std::size_t nm3d = static_cast<std::size_t>(grid.nlev) * static_cast<std::size_t>(grid.nmodes);

    std::vector<double> spec_in(nm3d, 0.0);
    for (std::size_t i = 0; i < nm3d; ++i) {
        spec_in[i] = 1e-5 * std::sin(0.13 * static_cast<double>(i + 1));
    }
    std::vector<double> grid_ref(n3d, 0.0);
    std::vector<double> spec_ref(nm3d, 0.0);
    {
        SpectralTransform ref_spec(grid);
        ref_spec.s2g_3d(spec_in.data(), grid_ref.data());
        ref_spec.g2s_3d(grid_ref.data(), spec_ref.data());
    }

    // 1. Exact worker-only bad_alloc probe with OMP=2 on T21L4:
    //    workspace is reserved on the calling thread before the parallel loop, so workers
    //    never allocate and g2s_3d / s2g_3d / batched LinearOperator::apply complete cleanly.
    {
        SpectralTransform spec(grid);
        assert(spec.memory_bytes() < 100000);

        std::vector<double> spec_out(nm3d, 0.0);
        std::vector<double> grid_out(n3d, 0.0);

        arm_fault(panel_bytes, /*worker_only=*/true, /*countdown=*/-1);
        spec.g2s_3d(grid_ref.data(), spec_out.data());
        spec.s2g_3d(spec_out.data(), grid_out.data());

        // Also exercise batched Phase 1 & Phase 3 in LinearOperator::apply under worker fault injection
        BasicState bs;
        bs.allocate(grid);
        bs.is_rest = false;
        bs.T0 = default_temperature_profile(grid.sigma);
        bs.ps0 = grid.p_ref;
        for (std::size_t i = 0; i < n3d; ++i) {
            bs.u[i] = 5.0 * std::cos(0.01 * static_cast<double>(i));
            bs.v[i] = 1.5 * std::sin(0.02 * static_cast<double>(i));
            bs.T[i] = 270.0 + std::sin(0.03 * static_cast<double>(i));
            bs.T_anom[i] = std::sin(0.03 * static_cast<double>(i));
        }
        LinearOperator op(grid, spec, cfg);
        op.set_basic_state(bs);
        std::vector<double> x(static_cast<std::size_t>(grid.state_size), 1e-6);
        std::vector<double> y(static_cast<std::size_t>(grid.state_size), 0.0);
        op.apply(x.data(), y.data());
        disarm_fault();

        assert(g_injected_count.load() == 0);
        for (std::size_t i = 0; i < nm3d; ++i) {
            assert(std::abs(spec_out[i] - spec_ref[i]) < 1e-12);
        }
        bool any_nonzero = false;
        for (double val : y) {
            assert(std::isfinite(val));
            if (val != 0.0) any_nonzero = true;
        }
        assert(any_nonzero);
    }

    // 2. Calling-thread bad_alloc fault-recovery on initial slot allocation and pool growth:
    //    bad_alloc propagates cleanly to caller without std::terminate, leaves SpectralTransform
    //    uncorrupted without leaking slots, and subsequent calls succeed with exact output.
    {
        SpectralTransform spec(grid);
        const std::size_t mem_init = spec.memory_bytes();
        std::vector<double> spec_out(nm3d, 0.0);

        // 2a. Fail the first slot after constructing its metadata, before committing it.
        arm_fault(panel_bytes, /*worker_only=*/false, /*countdown=*/1);
        bool caught_base = false;
        try {
            spec.g2s_3d(grid_ref.data(), spec_out.data());
        } catch (const std::bad_alloc&) {
            caught_base = true;
        }
        disarm_fault();
        assert(caught_base);
        assert(g_injected_count.load() == 1);
        assert(spec.memory_bytes() == mem_init);

        // Allocate 1 slot via g2s_2d
        spec.g2s_2d(grid_ref.data(), spec_out.data());
        for (std::size_t i = 0; i < static_cast<std::size_t>(grid.nmodes); ++i) {
            assert(std::abs(spec_out[i] - spec_ref[i]) < 1e-12);
        }

        // 2b. Fail partway through pool growth (1 -> 2 slots): verifies TeamScratchLease::release()
        //     returns the checked-out 1st slot to the pool on unwind without leaking the failed 2nd slot.
        const std::size_t mem_after_one = spec.memory_bytes();
        assert(mem_after_one > mem_init);
        arm_fault(panel_bytes, /*worker_only=*/false, /*countdown=*/1);
        bool caught_grow = false;
        try {
            SpectralTransform::TeamScratchLease lease(spec, 2);
            (void)lease;
        } catch (const std::bad_alloc&) {
            caught_grow = true;
        }
        disarm_fault();
        assert(caught_grow);
        assert(g_injected_count.load() == 1);
        assert(spec.memory_bytes() == mem_after_one);

        // 2c. Fail the second staged slot in ensure_scratch_capacity(4).
        //     Roll back the first staged slot and retry successfully.
        arm_fault(panel_bytes, /*worker_only=*/false, /*countdown=*/2);
        bool caught_ensure = false;
        try {
            spec.ensure_scratch_capacity(4);
        } catch (const std::bad_alloc&) {
            caught_ensure = true;
        }
        disarm_fault();
        assert(caught_ensure);
        assert(g_injected_count.load() == 1);
        assert(spec.memory_bytes() == mem_after_one);

        spec.ensure_scratch_capacity(4);
        assert(spec.memory_bytes() > mem_after_one);

        // Retry multi-threaded 3D transform succeeds cleanly with exact output
        spec.g2s_3d(grid_ref.data(), spec_out.data());
        for (std::size_t i = 0; i < nm3d; ++i) {
            assert(std::abs(spec_out[i] - spec_ref[i]) < 1e-12);
        }
    }

    // 3. Cross-team scratch isolation & concurrent memory_bytes() during cold lazy growth:
    //    4 concurrent std::threads sharing one cold const SpectralTransform (0 initial slots),
    //    each running OpenMP-parallel 3D transforms and level-batched transforms on distinct inputs
    //    while a concurrent observer polls memory_bytes() during first-time slot allocation.
    {
        const SpectralTransform shared_spec(grid);
        const std::size_t shared_mem_init = shared_spec.memory_bytes();
        constexpr int kCallers = 4;
        std::vector<std::vector<double>> inputs(kCallers, std::vector<double>(n3d, 0.0));
        std::vector<std::vector<double>> refs(kCallers, std::vector<double>(nm3d, 0.0));
        for (int c = 0; c < kCallers; ++c) {
            const double scale = static_cast<double>(c + 1);
            for (std::size_t i = 0; i < n3d; ++i) {
                inputs[c][i] = scale * grid_ref[i];
            }
            for (std::size_t i = 0; i < nm3d; ++i) {
                refs[c][i] = scale * spec_ref[i];
            }
        }

        std::atomic<bool> ok{true};
        std::atomic<bool> workers_done{false};
        std::atomic<std::size_t> mem_samples{0};
        std::thread mem_reader([&]() {
            std::size_t prev_mem = shared_mem_init;
            while (!workers_done.load(std::memory_order_acquire)) {
                const std::size_t cur_mem = shared_spec.memory_bytes();
                if (cur_mem < prev_mem) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
                prev_mem = cur_mem;
                mem_samples.fetch_add(1, std::memory_order_relaxed);
            }
        });

        std::vector<std::thread> threads;
        for (int c = 0; c < kCallers; ++c) {
            threads.emplace_back([&, c]() {
                std::vector<double> out(nm3d, 0.0);
                std::vector<double> grid_rt(n3d, 0.0);
                std::vector<double> u(n3d, 0.0), v(n3d, 0.0);
                std::vector<double> vor_rt(nm3d, 0.0), div_rt(nm3d, 0.0);
                for (int iter = 0; iter < 15; ++iter) {
                    shared_spec.g2s_3d(inputs[c].data(), out.data());
                    for (std::size_t i = 0; i < nm3d; ++i) {
                        if (std::abs(out[i] - refs[c][i]) > 1e-12) {
                            ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                    }
                    shared_spec.g2s_batch(inputs[c].data(), out.data(), grid.nlev);
                    for (std::size_t i = 0; i < nm3d; ++i) {
                        if (std::abs(out[i] - refs[c][i]) > 1e-12) {
                            ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                    }
                    shared_spec.s2g_batch(refs[c].data(), grid_rt.data(), grid.nlev);
                    for (std::size_t i = 0; i < n3d; ++i) {
                        if (std::abs(grid_rt[i] - inputs[c][i]) > 1e-11) {
                            ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                    }
                    shared_spec.vordiv_to_uv_batch(
                        refs[c].data(), refs[c].data(), u.data(), v.data(), grid.nlev
                    );
                    shared_spec.curl_div_batch(
                        u.data(), v.data(), vor_rt.data(), div_rt.data(), grid.nlev
                    );
                    if (!std::isfinite(vor_rt[0]) || !std::isfinite(div_rt[0])) {
                        ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        workers_done.store(true, std::memory_order_release);
        mem_reader.join();
        assert(ok.load());
        assert(mem_samples.load() > 0);
        assert(shared_spec.memory_bytes() > shared_mem_init);
    }

    return 0;
}
"""

    run_inline_cpp_harness(
        "spectral_fault_recovery",
        cpp_code,
        tmp_path,
        platform="posix",
        platform_skip_reason="C++ operator new fault-injection harness runs on POSIX CI",
        extra_sources=(
            REPO_ROOT / "cpp" / "src" / "cpu_dispatch.cpp",
            REPO_ROOT / "cpp" / "src" / "grid.cpp",
            REPO_ROOT / "cpp" / "src" / "spectral.cpp",
            REPO_ROOT / "cpp" / "src" / "spectral_kernels.cpp",
            REPO_ROOT / "cpp" / "src" / "operator.cpp",
            REPO_ROOT / "cpp" / "src" / "operator_kernels.cpp",
            REPO_ROOT / "cpp" / "src" / "ordered_kernels.cpp",
            REPO_ROOT / "cpp" / "src" / "zonal_preconditioner.cpp",
            REPO_ROOT / "cpp" / "src" / "zonal_preconditioner_kernels.cpp",
        ),
        extra_compile_flags=("-O2", "-fopenmp", "-pthread", "-DOPENLBM_STATIC"),
        warnings_as_errors=False,
        link_openlbm=False,
        env_overrides={"OMP_NUM_THREADS": "2"},
        timeout=60,
        failure_context=(
            "Subprocess failed (77 indicates std::terminate from uncaught OpenMP exception)"
        ),
    )


@pytest.mark.parametrize(
    "truncation,nlat,nlon",
    [
        # Odd and even powers of 2 for nlon: 8, 16, 32, 64, 128, 256
        (3, 4, 8),
        (5, 6, 16),
        (7, 12, 32),  # T7 with non-power-of-2 nh = 6 (tail rem = 2)
        (10, 14, 32),  # nh = 7 (tail rem = 3)
        (15, 18, 64),  # nh = 9 (tail rem = 1)
        (21, 32, 64),
        (42, 64, 128),
        (63, 96, 256),
    ],
)
def test_batched_fft_nlon_and_nh_tail_cases(truncation: int, nlat: int, nlon: int) -> None:
    """Verify scalar, vector, Parseval, and gradient accuracy across even/odd power-of-2 nlon and nh tails."""
    rng = np.random.default_rng(1000 + truncation * 17 + nlat * 3 + nlon)
    with DryLBM(truncation=truncation, nlev=2, nlat=nlat, nlon=nlon) as model:
        assert model.nlat == nlat
        assert model.nlon == nlon

        # 1. Scalar 2D round-trip
        spec_in = rng.standard_normal(model.nmodes)
        grid = model.spec_to_grid_2d(spec_in)
        spec_out = model.grid_to_spec_2d(grid)
        rel_err = float(np.linalg.norm(spec_out - spec_in) / np.linalg.norm(spec_in))
        assert rel_err < 1e-12, (
            f"(T{truncation}, nlat={nlat}, nlon={nlon}) scalar rel err {rel_err:.3e}"
        )

        # 2. Parseval energy identity
        weights = np.full(model.nmodes, 2.0, dtype=np.float64)
        weights[: model.truncation + 1] = 1.0
        grid_energy = 0.5 * float(np.sum(model.gauss_weights[:, None] * (grid**2))) / model.nlon
        spec_energy = float(np.sum(weights * (spec_in**2)))
        np.testing.assert_allclose(grid_energy, spec_energy, rtol=1e-12, atol=1e-14)

        # 3. Vector (vor, div) -> (u, v) -> (vor, div) round-trip
        vor_in = rng.standard_normal((model.nlev, model.nmodes)) * 1e-5
        div_in = rng.standard_normal((model.nlev, model.nmodes)) * 1e-6
        vor_in[:, 0] = 0.0
        div_in[:, 0] = 0.0
        u, v = model.vordiv_to_uv(vor_in, div_in)
        vor_out, div_out = model.uv_to_vordiv(u, v)
        vor_err = float(np.linalg.norm(vor_out - vor_in) / np.linalg.norm(vor_in))
        div_err = float(np.linalg.norm(div_out - div_in) / np.linalg.norm(div_in))
        assert vor_err < 1e-10, f"(T{truncation}, nlat={nlat}, nlon={nlon}) vor err {vor_err:.3e}"
        assert div_err < 1e-10, f"(T{truncation}, nlat={nlat}, nlon={nlon}) div err {div_err:.3e}"

        # 4. Operator apply (exercises grad_2d, s2g_2d, g2s_2d, vordiv_to_uv_2d, curl_div_2d)
        phi = np.deg2rad(model.lat)
        u_bs = np.broadcast_to((10.0 * np.cos(phi))[None, :, None], (model.nlev, nlat, nlon)).copy()
        v_bs = np.zeros_like(u_bs)
        T_bs = np.full_like(u_bs, 260.0)
        ps_bs = np.full((nlat, nlon), 101325.0)
        model.set_basic_state(u=u_bs, v=v_bs, T=T_bs, ps=ps_bs)
        state = rng.standard_normal(model.state_size) * 1e-4
        out = model.apply_operator(state)
        assert np.all(np.isfinite(out))


def test_spectral_header_downstream_compile(tmp_path: Path) -> None:
    """Verify openlbm/spectral.hpp compiles in a downstream C++20 TU without PRIVATE defs.

    Guards against non-portable compiler extensions (such as bare ``__restrict__``)
    leaking into the installed public header, including on Windows/MSVC where
    ``__restrict__`` is not a built-in keyword.
    """
    spectral_hpp = REPO_ROOT / "cpp" / "include" / "openlbm" / "spectral.hpp"
    assert "__restrict__" not in spectral_hpp.read_text(encoding="utf-8"), (
        "Public header cpp/include/openlbm/spectral.hpp must not expose bare __restrict__"
    )

    cmake = shutil.which("cmake")
    assert cmake is not None, "cmake is required to run the downstream header compile test"

    src_dir = tmp_path / "downstream_src"
    build_dir = tmp_path / "downstream_build"
    src_dir.mkdir()

    (src_dir / "CMakeLists.txt").write_text(
        "\n".join(
            [
                "cmake_minimum_required(VERSION 3.18)",
                "project(openlbm_spectral_header_downstream LANGUAGES CXX)",
                "add_library(spectral_header_downstream OBJECT",
                "    downstream_spectral.cpp",
                "    downstream_spectral_no_restrict_macro.cpp",
                ")",
                "target_compile_features(spectral_header_downstream PRIVATE cxx_std_20)",
                "set_target_properties(spectral_header_downstream PROPERTIES",
                "    CXX_STANDARD 20",
                "    CXX_STANDARD_REQUIRED ON",
                "    CXX_EXTENSIONS OFF",
                ")",
                'target_include_directories(spectral_header_downstream PRIVATE "${OPENLBM_INCLUDE_DIR}")',
                "if(MSVC)",
                "    target_compile_options(spectral_header_downstream PRIVATE /W4)",
                'elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")',
                "    target_compile_options(spectral_header_downstream PRIVATE -Wall -Wextra -Werror)",
                "endif()",
                "",
            ]
        ),
        encoding="utf-8",
    )

    # 1. Standalone downstream inclusion of openlbm/spectral.hpp without any PRIVATE defs.
    (src_dir / "downstream_spectral.cpp").write_text(
        r"""
#include <type_traits>

#include "openlbm/spectral.hpp"

static_assert(sizeof(openlbm::SpectralTransform) > 0);
static_assert(std::is_copy_constructible_v<openlbm::SpectralTransform>);
static_assert(std::is_move_constructible_v<openlbm::SpectralTransform>);
static_assert(std::is_nothrow_move_constructible_v<openlbm::SpectralTransform>);
static_assert(!std::is_copy_assignable_v<openlbm::SpectralTransform>);
static_assert(!std::is_move_assignable_v<openlbm::SpectralTransform>);

void openlbm_downstream_spectral_signatures(
    const openlbm::SpectralTransform& spec,
    const double* in,
    double* out
) {
    spec.g2s_2d(in, out);
    spec.s2g_2d(in, out);
    spec.g2s_batch(in, out, 4);
    spec.s2g_batch(in, out, 4);
    spec.grad_2d(in, out, out);
    spec.vordiv_to_uv_2d(in, in, out, out);
    spec.vordiv_to_uv_batch(in, in, out, out, 4);
    spec.curl_div_2d(in, in, out, out);
    spec.curl_div_batch(in, in, out, out, 4);
    spec.uv_to_vordiv_2d(in, in, out, out);
}
""".lstrip(),
        encoding="utf-8",
    )

    # 2. Explicitly clear any __restrict__ macro before including spectral.hpp so
    # MSVC catches bare __restrict__ even if another header defines a fallback macro.
    (src_dir / "downstream_spectral_no_restrict_macro.cpp").write_text(
        r"""
#include "openlbm/grid.hpp"
#ifdef __restrict__
#undef __restrict__
#endif
#include "openlbm/spectral.hpp"

static_assert(sizeof(openlbm::SpectralTransform) > 0);
""".lstrip(),
        encoding="utf-8",
    )

    include_dir = (REPO_ROOT / "cpp" / "include").as_posix()
    cfg = subprocess.run(
        [
            cmake,
            "-S",
            str(src_dir),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DOPENLBM_INCLUDE_DIR={include_dir}",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert cfg.returncode == 0, (
        f"Downstream CMake configure failed:\nstdout:\n{cfg.stdout}\nstderr:\n{cfg.stderr}"
    )

    bld = subprocess.run(
        [cmake, "--build", str(build_dir), "--config", "Release", "--parallel"],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert bld.returncode == 0, (
        f"Downstream compile of openlbm/spectral.hpp failed without PRIVATE defs:\n"
        f"stdout:\n{bld.stdout}\nstderr:\n{bld.stderr}"
    )


def _assert_batched_3d_matches_2d(
    truncation: int,
    nlev: int,
    *,
    nlat: int = 0,
    nlon: int = 0,
    seed: int = 4200,
    num_threads: int = 0,
) -> None:
    import ctypes

    double_p = ctypes.POINTER(ctypes.c_double)
    rng = np.random.default_rng(seed + truncation * 31 + nlev * 7 + nlon)

    with (
        DryLBM(
            truncation=truncation, nlev=nlev, nlat=nlat, nlon=nlon, num_threads=num_threads
        ) as model,
        DryLBM(
            truncation=truncation, nlev=1, nlat=nlat, nlon=nlon, num_threads=num_threads
        ) as model_1l,
    ):
        # Scalar s2g_3d vs s2g_2d
        spec_in = rng.standard_normal((nlev, model.nmodes))
        grid_3d = model.spec_to_grid_3d(spec_in)
        grid_2d = np.stack([model.spec_to_grid_2d(spec_in[k]) for k in range(nlev)], axis=0)
        rel_s2g = float(np.linalg.norm(grid_3d - grid_2d) / np.linalg.norm(grid_2d))
        assert rel_s2g < 1e-13, (
            f"T={truncation} nlon={model.nlon} K={nlev} s2g_3d rel err {rel_s2g:.3e}"
        )

        # Scalar g2s_3d vs g2s_2d
        spec_3d = model.grid_to_spec_3d(grid_2d)
        spec_2d = np.stack([model.grid_to_spec_2d(grid_2d[k]) for k in range(nlev)], axis=0)
        rel_g2s = float(np.linalg.norm(spec_3d - spec_2d) / np.linalg.norm(spec_2d))
        assert rel_g2s < 1e-13, (
            f"T={truncation} nlon={model.nlon} K={nlev} g2s_3d rel err {rel_g2s:.3e}"
        )

        # Vector vordiv_to_uv_3d vs single-level (nlev=1) reference
        vor_in = rng.standard_normal((nlev, model.nmodes)) * 1e-5
        div_in = rng.standard_normal((nlev, model.nmodes)) * 1e-6
        vor_in[:, 0] = 0.0
        div_in[:, 0] = 0.0

        u_3d, v_3d = model.vordiv_to_uv(vor_in, div_in)
        u_ref = np.empty_like(u_3d)
        v_ref = np.empty_like(v_3d)
        for k in range(nlev):
            uk, vk = model_1l.vordiv_to_uv(vor_in[k : k + 1], div_in[k : k + 1])
            u_ref[k] = uk[0]
            v_ref[k] = vk[0]
        rel_u = float(np.linalg.norm(u_3d - u_ref) / np.linalg.norm(u_ref))
        rel_v = float(np.linalg.norm(v_3d - v_ref) / np.linalg.norm(v_ref))
        assert rel_u < 1e-13, (
            f"T={truncation} nlon={model.nlon} K={nlev} vordiv_to_uv u rel err {rel_u:.3e}"
        )
        assert rel_v < 1e-13, (
            f"T={truncation} nlon={model.nlon} K={nlev} vordiv_to_uv v rel err {rel_v:.3e}"
        )

        # Vector uv_to_vordiv_3d vs single-level (nlev=1) reference
        vor_3d, div_3d = model.uv_to_vordiv(u_ref, v_ref)
        # Same-backend repeated output is deterministic, including signed zeros.
        vor_repeat, div_repeat = model.uv_to_vordiv(u_ref, v_ref)
        np.testing.assert_array_equal(vor_3d.view(np.uint64), vor_repeat.view(np.uint64))
        np.testing.assert_array_equal(div_3d.view(np.uint64), div_repeat.view(np.uint64))
        vor_ref = np.empty_like(vor_3d)
        div_ref = np.empty_like(div_3d)
        for k in range(nlev):
            vk_s, dk_s = model_1l.uv_to_vordiv(u_ref[k : k + 1], v_ref[k : k + 1])
            vor_ref[k] = vk_s[0]
            div_ref[k] = dk_s[0]
        rel_vor = float(np.linalg.norm(vor_3d - vor_ref) / np.linalg.norm(vor_ref))
        rel_div = float(np.linalg.norm(div_3d - div_ref) / np.linalg.norm(div_ref))
        assert rel_vor < 1e-13, (
            f"T={truncation} nlon={model.nlon} K={nlev} uv_to_vordiv vor rel err {rel_vor:.3e}"
        )
        assert rel_div < 1e-13, (
            f"T={truncation} nlon={model.nlon} K={nlev} uv_to_vordiv div rel err {rel_div:.3e}"
        )

        # Optional nullptr outputs on batched uv_to_vordiv
        u_c = np.ascontiguousarray(u_ref, dtype=np.float64)
        v_c = np.ascontiguousarray(v_ref, dtype=np.float64)
        h = model._require_handle()
        fn = model._lib.openlbm_uv_to_vordiv

        div_only = np.full((nlev, model.nmodes), np.nan, dtype=np.float64)
        assert (
            fn(
                h,
                u_c.ctypes.data_as(double_p),
                v_c.ctypes.data_as(double_p),
                None,
                div_only.ctypes.data_as(double_p),
            )
            == 0
        )
        rel_div_only = float(np.linalg.norm(div_only - div_ref) / np.linalg.norm(div_ref))
        assert rel_div_only < 1e-13, f"K={nlev} div_only rel err {rel_div_only:.3e}"

        vor_only = np.full((nlev, model.nmodes), np.nan, dtype=np.float64)
        assert (
            fn(
                h,
                u_c.ctypes.data_as(double_p),
                v_c.ctypes.data_as(double_p),
                vor_only.ctypes.data_as(double_p),
                None,
            )
            == 0
        )
        rel_vor_only = float(np.linalg.norm(vor_only - vor_ref) / np.linalg.norm(vor_ref))
        assert rel_vor_only < 1e-13, f"K={nlev} vor_only rel err {rel_vor_only:.3e}"

        assert fn(h, u_c.ctypes.data_as(double_p), v_c.ctypes.data_as(double_p), None, None) == 0


@pytest.mark.parametrize("nlev", [1, 2, 3, 4, 5, 7, 8, 9, 20])
def test_batched_3d_matches_2d_single_level(nlev: int) -> None:
    """Verify batched 3D scalar, vector, and nullptr-output transforms match 2D across panel boundaries."""
    _assert_batched_3d_matches_2d(truncation=21, nlev=nlev)


@pytest.mark.parametrize(
    ("truncation", "nlat", "nlon"),
    [
        (7, 12, 32),  # odd T, odd log2(nlon) -> mixed radix-4 + radix-2
        (10, 16, 32),  # even T, odd log2(nlon) -> mixed radix-4 + radix-2
        (10, 16, 64),  # even T, even log2(nlon) -> pure radix-4
        (21, 32, 64),  # odd T, even log2(nlon) -> pure radix-4
    ],
)
def test_batched_3d_odd_even_truncation_and_fft_radices(
    truncation: int,
    nlat: int,
    nlon: int,
) -> None:
    """Verify batched 3D transforms across odd/even T and both Stockham FFT radix paths."""
    _assert_batched_3d_matches_2d(truncation=truncation, nlev=9, nlat=nlat, nlon=nlon)


@pytest.mark.parametrize(
    ("truncation", "nlev", "nlat", "nlon"),
    [
        (10, 4, 14, 32),  # complete four-level panel, odd nh, 3-latitude tail
        (15, 8, 18, 64),  # two full panels, 1-latitude tail, odd mode-row counts
        (42, 9, 64, 128),  # full panel then 3 + 2 remainder
        (10, 4, 66, 32),  # nh > nlon: FFT workspace cannot hold packed panel
    ],
)
def test_batched_dual_vector_panel_and_capacity_fallback(
    truncation: int, nlev: int, nlat: int, nlon: int
) -> None:
    """Compare dual-output batches, single-level/optional outputs and repeated transforms."""
    # A four-level panel must not be split into four single-level worker chunks.
    _assert_batched_3d_matches_2d(truncation, nlev, nlat=nlat, nlon=nlon, num_threads=1)


def test_batched_3d_one_and_four_threads(tmp_path: Path) -> None:
    """Verify 1-thread and 4-thread batched 3D transforms and LinearOperator::apply agree within 1e-13."""
    import os
    import sys

    script = tmp_path / "check_threads.py"
    script.write_text(
        r"""
import sys
import numpy as np
from openlbm import DryLBM

out_path = sys.argv[1]
rng = np.random.default_rng(12345)

results = {}
for tag, T, nlat, nlon, K in [
    ("evenT_radix42", 10, 16, 32, 9),
    ("oddT_radix4", 21, 32, 64, 20),
]:
    with DryLBM(truncation=T, nlev=K, nlat=nlat, nlon=nlon) as m:
        s = rng.standard_normal((K, m.nmodes))
        g = m.spec_to_grid_3d(s)
        s_rt = m.grid_to_spec_3d(g)
        vor = rng.standard_normal((K, m.nmodes)) * 1e-5
        div = rng.standard_normal((K, m.nmodes)) * 1e-6
        vor[:, 0] = 0.0
        div[:, 0] = 0.0
        u, v = m.vordiv_to_uv(vor, div)
        vor_rt, div_rt = m.uv_to_vordiv(u, v)

        # Also exercise LinearOperator::apply on a non-resting 3D basic state
        u_bg = np.zeros((K, m.nlat, m.nlon))
        v_bg = np.zeros((K, m.nlat, m.nlon))
        T_bg = np.zeros((K, m.nlat, m.nlon))
        coslat = np.cos(np.deg2rad(m.lat))[:, None]
        lon = np.deg2rad(m.lon)[None, :]
        for k in range(K):
            u_bg[k] = 20.0 * coslat * (1.0 + 0.1 * np.cos(lon))
            v_bg[k] = 2.0 * coslat * np.sin(lon)
            T_bg[k] = 260.0 + 5.0 * coslat
        ps_bg = np.full((m.nlat, m.nlon), 1e5)
        m.set_basic_state(u_bg, v_bg, T_bg, ps_bg)
        x = rng.standard_normal(m.state_size) * 1e-6
        y = m.apply_operator(x)

        results[f"{tag}_g"] = g
        results[f"{tag}_s"] = s_rt
        results[f"{tag}_u"] = u
        results[f"{tag}_v"] = v
        results[f"{tag}_vor"] = vor_rt
        results[f"{tag}_div"] = div_rt
        results[f"{tag}_y"] = y

np.savez(out_path, **results)
""".lstrip(),
        encoding="utf-8",
    )

    out1 = tmp_path / "out_1t.npz"
    out4 = tmp_path / "out_4t.npz"
    for nthreads, out_file in (("1", out1), ("4", out4)):
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = nthreads
        proc = subprocess.run(
            [sys.executable, str(script), str(out_file)],
            check=False,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, (
            f"Thread check failed for OMP_NUM_THREADS={nthreads}:\n{proc.stderr}\n{proc.stdout}"
        )

    d1 = np.load(out1)
    d4 = np.load(out4)
    for key in d1.files:
        a = d1[key]
        b = d4[key]
        rel = float(np.linalg.norm(a - b) / max(1e-30, float(np.linalg.norm(a))))
        assert rel < 1e-13, f"1t vs 4t mismatch on {key}: rel err {rel:.3e}"


def _build_reference_legendre(
    truncation: int, lat_deg: np.ndarray
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build orthonormal P_n^m(mu) and H_n^m(mu) = (1-mu^2) dP_n^m/dmu on all Gaussian latitudes."""
    mu = np.sin(np.deg2rad(lat_deg))
    cos_phi = np.cos(np.deg2rad(lat_deg))
    nlat = mu.shape[0]

    def eps(m: int, n: int) -> float:
        return float(np.sqrt((n * n - m * m) / (4 * n * n - 1)))

    P_list: list[np.ndarray] = []
    H_list: list[np.ndarray] = []
    pmm = np.ones(nlat, dtype=np.float64)
    for m in range(truncation + 1):
        if m > 0:
            pmm = pmm * np.sqrt((2.0 * m + 1.0) / (2.0 * m)) * cos_phi
        p_col = np.zeros((truncation + 2, nlat), dtype=np.float64)
        p_col[m] = pmm
        if m + 1 <= truncation + 1:
            p_col[m + 1] = (mu * pmm) / eps(m, m + 1)
        for n in range(m + 2, truncation + 2):
            p_col[n] = (mu * p_col[n - 1] - eps(m, n - 1) * p_col[n - 2]) / eps(m, n)

        count = truncation - m + 1
        h_mat = np.zeros((count, nlat), dtype=np.float64)
        for n in range(m, truncation + 1):
            p_prev = p_col[n - 1] if n > m else 0.0
            p_next = p_col[n + 1]
            h_mat[n - m] = (n + 1) * eps(m, n) * p_prev - n * eps(m, n + 1) * p_next
        P_list.append(p_col[m : truncation + 1].copy())
        H_list.append(h_mat)
    return P_list, H_list


def _unpack_complex_modes(spec: np.ndarray, truncation: int) -> list[np.ndarray]:
    """Unpack OpenLBM real spectral storage [..., nmodes] into per-m complex arrays [..., T-m+1]."""
    out: list[np.ndarray] = [spec[..., : truncation + 1].astype(np.complex128)]
    offset = truncation + 1
    for m in range(1, truncation + 1):
        cnt = truncation - m + 1
        chunk = spec[..., offset : offset + 2 * cnt]
        out.append(chunk[..., 0::2] + 1j * chunk[..., 1::2])
        offset += 2 * cnt
    assert offset == spec.shape[-1]
    return out


def _pack_complex_modes(modes: list[np.ndarray], truncation: int) -> np.ndarray:
    """Pack per-m complex arrays [..., T-m+1] back into OpenLBM real spectral storage."""
    prefix = modes[0].shape[:-1]
    nmodes = (truncation + 1) ** 2
    out = np.empty((*prefix, nmodes), dtype=np.float64)
    out[..., : truncation + 1] = modes[0].real
    offset = truncation + 1
    for m in range(1, truncation + 1):
        cnt = truncation - m + 1
        out[..., offset : offset + 2 * cnt : 2] = modes[m].real
        out[..., offset + 1 : offset + 2 * cnt : 2] = modes[m].imag
        offset += 2 * cnt
    return out


def _ref_s2g(
    spec: np.ndarray,
    truncation: int,
    nlat: int,
    nlon: int,
    P_list: list[np.ndarray],
) -> np.ndarray:
    """Reference spherical-harmonic synthesis using NumPy irfft."""
    modes = _unpack_complex_modes(spec, truncation)
    prefix = spec.shape[:-1]
    fourier = np.zeros((*prefix, nlat, nlon // 2 + 1), dtype=np.complex128)
    for m in range(truncation + 1):
        fourier[..., :, m] = np.einsum("...k,kj->...j", modes[m], P_list[m])
    return np.fft.irfft(fourier, n=nlon, axis=-1) * nlon


def _ref_g2s(
    grid: np.ndarray,
    truncation: int,
    gauss_weights: np.ndarray,
    P_list: list[np.ndarray],
) -> np.ndarray:
    """Reference spherical-harmonic analysis using NumPy rfft."""
    nlon = grid.shape[-1]
    fourier = np.fft.rfft(grid, axis=-1) / nlon
    w_half = 0.5 * gauss_weights
    modes: list[np.ndarray] = []
    for m in range(truncation + 1):
        weighted = fourier[..., :, m] * w_half
        modes.append(np.einsum("...j,kj->...k", weighted, P_list[m]))
    return _pack_complex_modes(modes, truncation)


def _ref_vordiv_to_uv(
    vor_spec: np.ndarray,
    div_spec: np.ndarray,
    truncation: int,
    lat_deg: np.ndarray,
    nlon: int,
    P_list: list[np.ndarray],
    H_list: list[np.ndarray],
    radius: float = 6.371e6,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference vector synthesis (vor, div) -> (u, v) using NumPy irfft."""
    vor_m = _unpack_complex_modes(vor_spec, truncation)
    div_m = _unpack_complex_modes(div_spec, truncation)
    nlat = lat_deg.shape[0]
    inv_a_cos = 1.0 / (radius * np.cos(np.deg2rad(lat_deg)))
    prefix = vor_spec.shape[:-1]
    u_f = np.zeros((*prefix, nlat, nlon // 2 + 1), dtype=np.complex128)
    v_f = np.zeros((*prefix, nlat, nlon // 2 + 1), dtype=np.complex128)
    for m in range(truncation + 1):
        n_vals = np.arange(m, truncation + 1, dtype=np.float64)
        inv_lap = np.zeros_like(n_vals)
        nz = n_vals > 0
        inv_lap[nz] = -(radius * radius) / (n_vals[nz] * (n_vals[nz] + 1.0))
        psi = vor_m[m] * inv_lap
        chi = div_m[m] * inv_lap
        u_f[..., :, m] = (
            1j * m * np.einsum("...k,kj->...j", chi, P_list[m])
            - np.einsum("...k,kj->...j", psi, H_list[m])
        ) * inv_a_cos
        v_f[..., :, m] = (
            1j * m * np.einsum("...k,kj->...j", psi, P_list[m])
            + np.einsum("...k,kj->...j", chi, H_list[m])
        ) * inv_a_cos
    return (
        np.fft.irfft(u_f, n=nlon, axis=-1) * nlon,
        np.fft.irfft(v_f, n=nlon, axis=-1) * nlon,
    )


def _ref_uv_to_vordiv(
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    truncation: int,
    lat_deg: np.ndarray,
    gauss_weights: np.ndarray,
    P_list: list[np.ndarray],
    H_list: list[np.ndarray],
    radius: float = 6.371e6,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference vector analysis (u, v) -> (vor, div) using NumPy rfft."""
    nlon = u_grid.shape[-1]
    u_f = np.fft.rfft(u_grid, axis=-1) / nlon
    v_f = np.fft.rfft(v_grid, axis=-1) / nlon
    w_vec = 0.5 * gauss_weights / (radius * np.cos(np.deg2rad(lat_deg)))
    vor_modes: list[np.ndarray] = []
    div_modes: list[np.ndarray] = []
    for m in range(truncation + 1):
        uw = u_f[..., :, m] * w_vec
        vw = v_f[..., :, m] * w_vec
        vor_modes.append(
            1j * m * np.einsum("...j,kj->...k", vw, P_list[m])
            + np.einsum("...j,kj->...k", uw, H_list[m])
        )
        div_modes.append(
            1j * m * np.einsum("...j,kj->...k", uw, P_list[m])
            - np.einsum("...j,kj->...k", vw, H_list[m])
        )
    return _pack_complex_modes(vor_modes, truncation), _pack_complex_modes(div_modes, truncation)


@pytest.mark.parametrize(
    ("truncation", "nlat", "nlon"),
    [
        # N = 4: q0 == 1, nh == 1 (B == 1), zero stages in fft_stockham_from_s4
        (1, 2, 4),
        # N = 8 (odd log2, q0 == 2 scalar tail): minimal (nlon = 2*T+2) & oversampled (T < nlon/4)
        (3, 4, 8),
        (3, 6, 8),
        (1, 6, 8),
        # N = 16 (even log2, q0 == 4): minimal + tight (2*T >= 3*q0) & oversampled (T < nlon/4)
        (7, 10, 16),
        (3, 6, 16),
        # N = 64 (even log2, q0 == 16): minimal/tight, oversampled (2*T+1 < q0 & >= q0), nh tails
        (31, 34, 64),
        (5, 10, 64),
        (10, 14, 64),
        # N = 128 (odd log2, q0 == 32): standard T42, nh tail, minimal/tight, oversampled
        (42, 62, 128),
        (42, 64, 128),
        (63, 66, 128),
        (12, 18, 128),
        # N = 256 (even log2, q0 == 64): T85 with nh tail & oversampled (2*T+1 < q0)
        (85, 126, 256),
        (21, 30, 256),
    ],
)
def test_stockham_fft_matches_reference_dft(truncation: int, nlat: int, nlon: int) -> None:
    """Verify g2s/s2g (2D & 3D) and vordiv_to_uv/uv_to_vordiv (3D) match NumPy rfft/irfft <= 1e-14."""
    rng = np.random.default_rng(9000 + truncation * 37 + nlat * 11 + nlon)
    nlev = 5
    with DryLBM(truncation=truncation, nlev=nlev, nlat=nlat, nlon=nlon) as model:
        P_list, H_list = _build_reference_legendre(truncation, model.lat)

        # 1. s2g_2d & g2s_2d
        spec_2d = rng.standard_normal(model.nmodes)
        grid_2d = model.spec_to_grid_2d(spec_2d)
        grid_2d_ref = _ref_s2g(spec_2d, truncation, nlat, nlon, P_list)
        rel_s2g_2d = float(np.linalg.norm(grid_2d - grid_2d_ref) / np.linalg.norm(grid_2d_ref))
        assert rel_s2g_2d <= 1e-14, (
            f"T={truncation} ({nlat}x{nlon}) s2g_2d rel err {rel_s2g_2d:.3e}"
        )

        raw_grid_2d = rng.standard_normal((nlat, nlon))
        spec_2d_out = model.grid_to_spec_2d(raw_grid_2d)
        spec_2d_ref = _ref_g2s(raw_grid_2d, truncation, model.gauss_weights, P_list)
        rel_g2s_2d = float(np.linalg.norm(spec_2d_out - spec_2d_ref) / np.linalg.norm(spec_2d_ref))
        assert rel_g2s_2d <= 1e-14, (
            f"T={truncation} ({nlat}x{nlon}) g2s_2d rel err {rel_g2s_2d:.3e}"
        )

        # 2. s2g_3d & g2s_3d
        spec_3d = rng.standard_normal((nlev, model.nmodes))
        grid_3d = model.spec_to_grid_3d(spec_3d)
        grid_3d_ref = _ref_s2g(spec_3d, truncation, nlat, nlon, P_list)
        rel_s2g_3d = float(np.linalg.norm(grid_3d - grid_3d_ref) / np.linalg.norm(grid_3d_ref))
        assert rel_s2g_3d <= 1e-14, (
            f"T={truncation} ({nlat}x{nlon}) s2g_3d rel err {rel_s2g_3d:.3e}"
        )

        raw_grid_3d = rng.standard_normal((nlev, nlat, nlon))
        spec_3d_out = model.grid_to_spec_3d(raw_grid_3d)
        spec_3d_ref = _ref_g2s(raw_grid_3d, truncation, model.gauss_weights, P_list)
        rel_g2s_3d = float(np.linalg.norm(spec_3d_out - spec_3d_ref) / np.linalg.norm(spec_3d_ref))
        assert rel_g2s_3d <= 1e-14, (
            f"T={truncation} ({nlat}x{nlon}) g2s_3d rel err {rel_g2s_3d:.3e}"
        )

        # 3. vordiv_to_uv_3d & uv_to_vordiv_3d
        vor_in = rng.standard_normal((nlev, model.nmodes)) * 1e-5
        div_in = rng.standard_normal((nlev, model.nmodes)) * 1e-6
        vor_in[:, 0] = 0.0
        div_in[:, 0] = 0.0
        u_out, v_out = model.vordiv_to_uv(vor_in, div_in)
        u_ref, v_ref = _ref_vordiv_to_uv(
            vor_in, div_in, truncation, model.lat, nlon, P_list, H_list
        )
        rel_u = float(np.linalg.norm(u_out - u_ref) / np.linalg.norm(u_ref))
        rel_v = float(np.linalg.norm(v_out - v_ref) / np.linalg.norm(v_ref))
        assert rel_u <= 1e-14, f"T={truncation} ({nlat}x{nlon}) vordiv_to_uv u rel err {rel_u:.3e}"
        assert rel_v <= 1e-14, f"T={truncation} ({nlat}x{nlon}) vordiv_to_uv v rel err {rel_v:.3e}"

        u_raw = rng.standard_normal((nlev, nlat, nlon)) * 10.0
        v_raw = rng.standard_normal((nlev, nlat, nlon)) * 5.0
        vor_out, div_out = model.uv_to_vordiv(u_raw, v_raw)
        vor_ref, div_ref = _ref_uv_to_vordiv(
            u_raw, v_raw, truncation, model.lat, model.gauss_weights, P_list, H_list
        )
        rel_vor = float(np.linalg.norm(vor_out - vor_ref) / np.linalg.norm(vor_ref))
        rel_div = float(np.linalg.norm(div_out - div_ref) / np.linalg.norm(div_ref))
        assert rel_vor <= 1e-14, (
            f"T={truncation} ({nlat}x{nlon}) uv_to_vordiv vor rel err {rel_vor:.3e}"
        )
        assert rel_div <= 1e-14, (
            f"T={truncation} ({nlat}x{nlon}) uv_to_vordiv div rel err {rel_div:.3e}"
        )


@pytest.mark.parametrize(
    ("truncation", "nlat", "nlon"),
    [
        # Regime A1 (2*T + 1 <= q0): disjoint a0/a3 with all-zero middle p in Stage 0
        (3, 6, 32),  # q0=8, T=3 < s/2=8, odd log2(nlon), nh=3 (tail B=2+1)
        (5, 10, 64),  # q0=16, T=5, even log2(nlon), nh=5 (tail B=4+1)
        # Regime A2 (T < q0, 2*T >= q0) with non-empty a3-only tail
        (10, 14, 64),  # q0=16, p_a3_beg=6, p_a0_end=11, nh=7 (tail B=4+2+1)
        (20, 26, 128),  # q0=32, s=64, T=20 < s/2=32, odd log2(nlon), nh=13 (tail B=4*3+1)
        # Regime B2 (q0 <= T < 2*q0, 2*T >= 3*q0) with non-empty a0+a2+a3 tail
        (13, 18, 32),  # q0=8, p_a2_beg=3, p_a1_end=6, s=16, T >= s/2, odd log2(nlon)
        (27, 34, 64),  # q0=16, p_a2_beg=5, p_a1_end=12, even log2(nlon)
    ],
)
def test_fft_band_pruning_regimes(truncation: int, nlat: int, nlon: int) -> None:
    """Verify Stockham FFT band pruning across all Stage 0 and final radix-2 sub-range regimes."""
    rng = np.random.default_rng(7000 + truncation * 29 + nlat * 5 + nlon)
    with DryLBM(truncation=truncation, nlev=3, nlat=nlat, nlon=nlon) as model:
        # Scalar 2D & 3D round-trip
        spec_2d = rng.standard_normal(model.nmodes)
        grid_2d = model.spec_to_grid_2d(spec_2d)
        spec_2d_rt = model.grid_to_spec_2d(grid_2d)
        rel_2d = float(np.linalg.norm(spec_2d_rt - spec_2d) / np.linalg.norm(spec_2d))
        assert rel_2d < 1e-12, f"(T{truncation}, nlon={nlon}) 2D rel err {rel_2d:.3e}"

        spec_3d = rng.standard_normal((model.nlev, model.nmodes))
        grid_3d = model.spec_to_grid_3d(spec_3d)
        spec_3d_rt = model.grid_to_spec_3d(grid_3d)
        rel_3d = float(np.linalg.norm(spec_3d_rt - spec_3d) / np.linalg.norm(spec_3d))
        assert rel_3d < 1e-12, f"(T{truncation}, nlon={nlon}) 3D rel err {rel_3d:.3e}"

        # Vector round-trip (exercises scaled inverse FFT and forward curl/div FFT)
        vor_in = rng.standard_normal((model.nlev, model.nmodes)) * 1e-5
        div_in = rng.standard_normal((model.nlev, model.nmodes)) * 1e-6
        vor_in[:, 0] = 0.0
        div_in[:, 0] = 0.0
        u, v = model.vordiv_to_uv(vor_in, div_in)
        vor_out, div_out = model.uv_to_vordiv(u, v)
        vor_err = float(np.linalg.norm(vor_out - vor_in) / np.linalg.norm(vor_in))
        div_err = float(np.linalg.norm(div_out - div_in) / np.linalg.norm(div_in))
        assert vor_err < 1e-10, f"(T{truncation}, nlon={nlon}) vor err {vor_err:.3e}"
        assert div_err < 1e-10, f"(T{truncation}, nlon={nlon}) div err {div_err:.3e}"


@pytest.mark.parametrize(
    ("truncation", "nlat", "nlon"),
    [
        # Mixed-radix 5-smooth lengths (radix-2/3/4/5, including odd 5-smooth and standard grids)
        # The last one, two or three longitudes of a four-latitude transpose.
        (1, 8, 5),
        (1, 10, 6),
        (4, 14, 15),
        (3, 6, 9),  # repeated radix-3 and a two-latitude batch plus a single lane
        (4, 8, 10),  # final radix-2 with an odd number of butterflies
        (9, 14, 25),  # repeated radix-5 and all three batch widths
        (12, 18, 50),  # nonoverlapping retained bands
        (17, 40, 48),  # two eight-latitude synthesis tiles and a four-latitude tail
        (19, 24, 40),  # both outputs used at every nonzero final butterfly
        (5, 8, 15),
        (5, 8, 18),
        (7, 12, 24),
        (10, 16, 30),
        (14, 22, 45),
        (21, 32, 60),
        (31, 48, 96),
        (63, 96, 192),
        (106, 160, 320),
        (127, 192, 384),
    ],
)
def test_mixed_radix_stockham_fft_matches_reference_dft(
    truncation: int, nlat: int, nlon: int
) -> None:
    """Verify mixed-radix 2/3/5 Stockham FFT matches NumPy rfft/irfft across 2D/3D scalar & vector."""
    rng = np.random.default_rng(12000 + truncation * 37 + nlat * 11 + nlon)
    nlev = 5
    tol = 2e-14 if truncation >= 100 else 1e-14
    with DryLBM(truncation=truncation, nlev=nlev, nlat=nlat, nlon=nlon) as model:
        P_list, H_list = _build_reference_legendre(truncation, model.lat)

        spec_2d = rng.standard_normal(model.nmodes)
        grid_2d = model.spec_to_grid_2d(spec_2d)
        grid_2d_ref = _ref_s2g(spec_2d, truncation, nlat, nlon, P_list)
        rel_s2g_2d = float(np.linalg.norm(grid_2d - grid_2d_ref) / np.linalg.norm(grid_2d_ref))
        assert rel_s2g_2d <= tol, f"T={truncation} ({nlat}x{nlon}) s2g_2d rel err {rel_s2g_2d:.3e}"

        raw_grid_2d = rng.standard_normal((nlat, nlon))
        spec_2d_out = model.grid_to_spec_2d(raw_grid_2d)
        spec_2d_ref = _ref_g2s(raw_grid_2d, truncation, model.gauss_weights, P_list)
        rel_g2s_2d = float(np.linalg.norm(spec_2d_out - spec_2d_ref) / np.linalg.norm(spec_2d_ref))
        assert rel_g2s_2d <= tol, f"T={truncation} ({nlat}x{nlon}) g2s_2d rel err {rel_g2s_2d:.3e}"

        spec_3d = rng.standard_normal((nlev, model.nmodes))
        grid_3d = model.spec_to_grid_3d(spec_3d)
        grid_3d_ref = _ref_s2g(spec_3d, truncation, nlat, nlon, P_list)
        rel_s2g_3d = float(np.linalg.norm(grid_3d - grid_3d_ref) / np.linalg.norm(grid_3d_ref))
        assert rel_s2g_3d <= tol, f"T={truncation} ({nlat}x{nlon}) s2g_3d rel err {rel_s2g_3d:.3e}"

        raw_grid_3d = rng.standard_normal((nlev, nlat, nlon))
        spec_3d_out = model.grid_to_spec_3d(raw_grid_3d)
        spec_3d_ref = _ref_g2s(raw_grid_3d, truncation, model.gauss_weights, P_list)
        rel_g2s_3d = float(np.linalg.norm(spec_3d_out - spec_3d_ref) / np.linalg.norm(spec_3d_ref))
        assert rel_g2s_3d <= tol, f"T={truncation} ({nlat}x{nlon}) g2s_3d rel err {rel_g2s_3d:.3e}"

        vor_in = rng.standard_normal((nlev, model.nmodes)) * 1e-5
        div_in = rng.standard_normal((nlev, model.nmodes)) * 1e-6
        vor_in[:, 0] = 0.0
        div_in[:, 0] = 0.0
        u_out, v_out = model.vordiv_to_uv(vor_in, div_in)
        u_ref, v_ref = _ref_vordiv_to_uv(
            vor_in, div_in, truncation, model.lat, nlon, P_list, H_list
        )
        rel_u = float(np.linalg.norm(u_out - u_ref) / np.linalg.norm(u_ref))
        rel_v = float(np.linalg.norm(v_out - v_ref) / np.linalg.norm(v_ref))
        assert rel_u <= tol, f"T={truncation} ({nlat}x{nlon}) vordiv_to_uv u rel err {rel_u:.3e}"
        assert rel_v <= tol, f"T={truncation} ({nlat}x{nlon}) vordiv_to_uv v rel err {rel_v:.3e}"

        u_raw = rng.standard_normal((nlev, nlat, nlon)) * 10.0
        v_raw = rng.standard_normal((nlev, nlat, nlon)) * 5.0
        vor_out, div_out = model.uv_to_vordiv(u_raw, v_raw)
        vor_ref, div_ref = _ref_uv_to_vordiv(
            u_raw, v_raw, truncation, model.lat, model.gauss_weights, P_list, H_list
        )
        rel_vor = float(np.linalg.norm(vor_out - vor_ref) / np.linalg.norm(vor_ref))
        rel_div = float(np.linalg.norm(div_out - div_ref) / np.linalg.norm(div_ref))
        assert rel_vor <= tol, f"T={truncation} ({nlat}x{nlon}) uv_to_vordiv vor {rel_vor:.3e}"
        assert rel_div <= tol, f"T={truncation} ({nlat}x{nlon}) uv_to_vordiv div {rel_div:.3e}"


@pytest.mark.parametrize("truncation", [31, 63])
def test_smooth_grid_operator_matches_legacy_pow2_reference(truncation: int) -> None:
    """Verify LinearOperator.apply on smooth quadratic grid matches power-of-two grid to machine precision."""
    rng = np.random.default_rng(4242 + truncation)
    with (
        DryLBM(truncation=truncation, nlev=5, num_threads=1) as m_smooth,
        DryLBM(truncation=truncation, nlev=5, grid_sizing="legacy_pow2", num_threads=1) as m_pow2,
    ):
        assert m_smooth.nlon < m_pow2.nlon
        assert m_smooth.nlat < m_pow2.nlat
        # Band-limited basic state so quadratic products are exact on both grids
        vor_bs = np.zeros((5, m_smooth.nmodes), dtype=np.float64)
        div_bs = np.zeros((5, m_smooth.nmodes), dtype=np.float64)
        bs_spec_T = np.zeros((5, m_smooth.nmodes), dtype=np.float64)
        vor_bs[:, 1] = 2.0e-6
        bs_spec_T[:, 0] = 270.0
        bs_spec_T[:, 2] = -15.0
        for m in (m_smooth, m_pow2):
            u_bs, v_bs = m.vordiv_to_uv(vor_bs, div_bs)
            T_bs = m.spec_to_grid_3d(bs_spec_T)
            ps_bs = np.full((m.nlat, m.nlon), 100000.0, dtype=np.float64)
            m.set_basic_state(u=u_bs, v=v_bs, T=T_bs, ps=ps_bs)

        x = rng.standard_normal(m_smooth.state_size) * 1e-6
        y_smooth = m_smooth.apply_operator(x)
        y_pow2 = m_pow2.apply_operator(x)
        rel_diff = float(np.linalg.norm(y_smooth - y_pow2) / np.linalg.norm(y_pow2))
        assert rel_diff < 1e-12, (
            f"T{truncation} smooth vs legacy_pow2 apply rel_diff={rel_diff:.3e}"
        )


@pytest.mark.parametrize(
    ("truncation", "nlon", "grid_sizing", "expected_nlat"),
    [
        # Regression: explicit nlon with odd nlon//2 under legacy_pow2 must round nlat up to even
        (5, 18, "legacy_pow2", 10),
        (5, 15, "legacy_pow2", 8),
        (7, 30, "legacy_pow2", 16),
        (1, 6, "legacy_pow2", 4),
        # Smooth sizing with explicit nlon and auto nlat
        (5, 18, "smooth", 8),
        (5, 15, "smooth", 8),
        # Explicit old-checkpoint power-of-two compatibility path
        (21, 64, "legacy_pow2", 32),
        (31, 128, "legacy_pow2", 64),
    ],
)
def test_constant_field_round_trip_with_explicit_nlon_and_auto_nlat(
    truncation: int,
    nlon: int,
    grid_sizing: str,
    expected_nlat: int,
) -> None:
    """Constant-field grid/spectral round trip must be exact when nlon is explicit and nlat is auto."""
    nlev = 3
    with DryLBM(
        truncation=truncation,
        nlev=nlev,
        nlat=0,
        nlon=nlon,
        grid_sizing=grid_sizing,
        num_threads=1,
    ) as model:
        assert model.nlat == expected_nlat
        assert model.nlat % 2 == 0
        assert model.nlon == nlon

        const_2d = np.full((model.nlat, model.nlon), 1.0, dtype=np.float64)
        rt_2d = model.spec_to_grid_2d(model.grid_to_spec_2d(const_2d))
        err_2d = float(np.max(np.abs(rt_2d - const_2d)))
        assert err_2d < 1e-13, (
            f"T{truncation} nlon={nlon} {grid_sizing} ({model.nlat}x{model.nlon}) "
            f"2D constant round-trip max err={err_2d:.3e}"
        )

        const_3d = np.broadcast_to(
            np.array([1.0, -2.5, 273.15], dtype=np.float64)[:, None, None],
            (nlev, model.nlat, model.nlon),
        ).copy()
        rt_3d = model.spec_to_grid_3d(model.grid_to_spec_3d(const_3d))
        rel_err_3d = float(np.max(np.abs(rt_3d - const_3d)) / np.max(np.abs(const_3d)))
        assert rel_err_3d < 1e-12, (
            f"T{truncation} nlon={nlon} {grid_sizing} ({model.nlat}x{model.nlon}) "
            f"3D constant round-trip rel err={rel_err_3d:.3e}"
        )
