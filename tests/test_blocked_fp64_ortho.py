"""Regression tests for blocked s-step FP64 GMRES orthogonalization (N >= 16384)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PYTHON_DIR = str(_REPO_ROOT / "python")


def _run_py_worker(code: str, extra_env: dict[str, str] | None = None) -> dict:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_PYTHON_DIR}{os.pathsep}{existing}" if existing else _PYTHON_DIR
    env["OPENBLAS_NUM_THREADS"] = "1"
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Worker failed (rc={proc.returncode})\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    for line in reversed(proc.stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            return json.loads(stripped)
    raise AssertionError(f"No JSON output from worker:\n{proc.stdout}")


_T21L20_3D_SETUP = r"""
import json
import numpy as np
import openlbm

model = openlbm.DryLBM(truncation=21, nlev=20, pi_damping=1e-6)
lat = np.deg2rad(model.lat)
lon = np.deg2rad(model.lon)
sigma = model.sigma
nlev, nlat, nlon = len(sigma), len(lat), len(lon)

u = np.zeros((nlev, nlat, nlon), dtype=np.float64)
v = np.zeros((nlev, nlat, nlon), dtype=np.float64)
T = np.zeros((nlev, nlat, nlon), dtype=np.float64)
ps = np.full((nlat, nlon), 100000.0, dtype=np.float64)
for k, s in enumerate(sigma):
    vert = np.sin(np.pi * s)
    for j, phi in enumerate(lat):
        s2 = np.sin(2.0 * phi)
        for i, lam in enumerate(lon):
            u[k, j, i] = 25.0 * vert * (s2 ** 2) * (1.0 + 0.15 * np.cos(2.0 * lam))
            v[k, j, i] = 2.5 * vert * np.sin(phi) * np.sin(2.0 * lam)
            T[k, j, i] = 260.0 - 15.0 * (np.sin(phi) ** 2)

model.set_basic_state(u=u, v=v, T=T, ps=ps, spectral_truncate=True)

forcing = np.zeros((nlev, nlat, nlon), dtype=np.float64)
for k, s in enumerate(sigma):
    vert = np.sin(np.pi * s)
    for j, phi in enumerate(lat):
        lat_part = np.exp(-((phi / np.deg2rad(15.0)) ** 2))
        for i, lam in enumerate(lon):
            lon_part = np.exp(-(((lam - np.pi) / np.deg2rad(30.0)) ** 2))
            forcing[k, j, i] = 1e-5 * vert * lat_part * lon_part
"""


def test_blocked_fp64_omp_determinism_and_simd_parity():
    """1-thread vs 4-thread and AVX2 vs baseline produce deterministic matching solves."""
    code = (
        _T21L20_3D_SETUP
        + r"""
res = model.solve_steady(forcing_T=forcing, solver="gmres", tol=1e-9, max_iter=400, restart=40)
info = res["info"]
print(json.dumps({
    "converged": bool(info.converged),
    "iterations": int(info.iterations),
    "matvecs": int(info.matvecs),
    "rel_residual": float(info.rel_residual),
    "T_norm": float(np.linalg.norm(res["T"])),
    "u_norm": float(np.linalg.norm(res["u"])),
}))
"""
    )
    r_1t = _run_py_worker(code, {"OMP_NUM_THREADS": "1"})
    r_4t = _run_py_worker(code, {"OMP_NUM_THREADS": "4"})
    r_base = _run_py_worker(code, {"OMP_NUM_THREADS": "4", "OPENLBM_SIMD": "baseline"})

    for r in (r_1t, r_4t, r_base):
        assert r["converged"]
        assert r["rel_residual"] <= 1e-9
        assert r["iterations"] > 8  # exercised blocked s=4 path

    # Thread-count determinism: exact iteration count match and tight residual/solution parity
    assert r_1t["iterations"] == r_4t["iterations"]
    assert r_1t["matvecs"] == r_4t["matvecs"]
    assert abs(r_1t["T_norm"] - r_4t["T_norm"]) / max(r_1t["T_norm"], 1e-30) < 1e-10
    assert abs(r_1t["u_norm"] - r_4t["u_norm"]) / max(r_1t["u_norm"], 1e-30) < 1e-10

    # AVX2 vs SSE2 baseline parity
    assert abs(r_4t["T_norm"] - r_base["T_norm"]) / max(r_base["T_norm"], 1e-30) < 1e-9


def test_blocked_fp64_mid_block_and_lgmres_augmentation():
    """Mid-block termination, partial trailing blocks (s=1..3), and LGMRES augmentation converge."""
    code = (
        _T21L20_3D_SETUP
        + r"""
# Exercise partial trailing block sizes s = 1, 2, 3 via max_iter = 17, 18, 19 (k=8..16 uses s=4)
partial_res = []
for mi in (17, 18, 19):
    r = model.solve_steady(forcing_T=forcing, solver="gmres", tol=1e-12, max_iter=mi, restart=40)
    assert int(r["info"].iterations) == mi
    assert np.all(np.isfinite(r["T"]))
    partial_res.append(float(r["info"].rel_residual))

# Mid-block convergence across tolerances
for tol in (1e-4, 1e-6, 1e-8):
    r = model.solve_steady(forcing_T=forcing, solver="gmres", tol=tol, max_iter=400, restart=40)
    assert r["info"].converged
    assert r["info"].rel_residual <= tol

# Tight tolerance with small restart exercises LGMRES augmentation path
r_aug = model.solve_steady(forcing_T=forcing, solver="gmres", tol=1e-11, max_iter=600, restart=12)
print(json.dumps({
    "partial_res": partial_res,
    "aug_converged": bool(r_aug["info"].converged),
    "aug_iterations": int(r_aug["info"].iterations),
    "aug_matvecs": int(r_aug["info"].matvecs),
    "aug_rel_residual": float(r_aug["info"].rel_residual),
}))
"""
    )
    out = _run_py_worker(code, {"OMP_NUM_THREADS": "4"})
    # Monotonic residual decrease across s = 1, 2, 3 trailing blocks
    assert out["partial_res"][0] >= out["partial_res"][1] >= out["partial_res"][2]
    assert out["aug_converged"]
    assert out["aug_rel_residual"] <= 1e-11


def test_blocked_fp64_stiff_cancellation_stability():
    """Weak-damping stiff 3D system with strong cancellation converges without NaN/stagnation."""
    code = r"""
import json
import numpy as np
import openlbm

model = openlbm.DryLBM(truncation=21, nlev=20, pi_damping=1e-6)
lat = np.deg2rad(model.lat)
lon = np.deg2rad(model.lon)
sigma = model.sigma
nlev, nlat, nlon = len(sigma), len(lat), len(lon)

u = np.zeros((nlev, nlat, nlon), dtype=np.float64)
v = np.zeros((nlev, nlat, nlon), dtype=np.float64)
T = np.zeros((nlev, nlat, nlon), dtype=np.float64)
ps = np.full((nlat, nlon), 100000.0, dtype=np.float64)
for k, s in enumerate(sigma):
    vert = np.sin(np.pi * s)
    for j, phi in enumerate(lat):
        u[k, j, :] = 40.0 * vert * (np.sin(2.0 * phi) ** 2)
        v[k, j, :] = 6.0 * vert * np.cos(phi) * np.sin(3.0 * lon)
        T[k, j, :] = 260.0 - 20.0 * (np.sin(phi) ** 2)

model.set_basic_state(u=u, v=v, T=T, ps=ps, spectral_truncate=True)

forcing = np.zeros((nlev, nlat, nlon), dtype=np.float64)
for k, s in enumerate(sigma):
    vert = np.sin(np.pi * s)
    for j, phi in enumerate(lat):
        lat_part = np.exp(-((phi / np.deg2rad(15.0)) ** 2))
        for i, lam in enumerate(lon):
            lon_part = np.exp(-(((lam - np.pi) / np.deg2rad(30.0)) ** 2))
            forcing[k, j, i] = 1e-5 * vert * lat_part * lon_part

r = model.solve_steady(forcing_T=forcing, solver="gmres", tol=1e-9, max_iter=600, restart=40)
r_lm = model.solve_steady(
    forcing_T=forcing, solver="gmres_lowmem", tol=1e-9, max_iter=600, restart=40
)
diff = float(np.linalg.norm(r["T"] - r_lm["T"]) / max(np.linalg.norm(r_lm["T"]), 1e-30))
print(json.dumps({
    "converged": bool(r["info"].converged),
    "rel_residual": float(r["info"].rel_residual),
    "finite": bool(np.all(np.isfinite(r["T"]))),
    "lowmem_diff": diff,
}))
"""
    out = _run_py_worker(code, {"OMP_NUM_THREADS": "4"})
    assert out["converged"]
    assert out["finite"]
    assert out["rel_residual"] <= 1e-9
    assert out["lowmem_diff"] < 1e-7


def test_partial_arnoldi_block_reproducible_across_threads():
    """Each storage mode must reproduce its own partial blocks and physical residual."""
    # Give each worker full 4-level panels. This isolates the Arnoldi
    # reductions from batch-size differences in the wind transforms.
    code = r"""
import hashlib
import json
import numpy as np
import openlbm

model = openlbm.DryLBM(truncation=21, nlev=16, pi_damping=1e-6)
lat = np.deg2rad(model.lat)[None, :, None]
lon = np.deg2rad(model.lon)[None, None, :]
vert = np.sin(np.pi * model.sigma[:, None, None])
u = 25.0 * vert * np.sin(2 * lat) ** 2 * (1.0 + 0.15 * np.cos(2 * lon))
v = 2.5 * vert * np.sin(lat) * np.sin(2 * lon)
T = np.broadcast_to(260.0 - 15.0 * np.sin(lat) ** 2, u.shape).copy()
ps = np.full(u.shape[1:], 100000.0)
model.set_basic_state(u=u, v=v, T=T, ps=ps, spectral_truncate=True)
forcing = 1e-5 * vert * np.exp(
    -(lat / np.deg2rad(15.0)) ** 2 - ((lon - np.pi) / np.deg2rad(30.0)) ** 2
)

rhs = model.state_grid_to_spec(T=forcing)
output = {}
for solver in ("gmres", "gmres_lowmem"):
    for restart, steps in ((30, 19), (12, 23)):
        x, info = model.solve_steady_spec(
            rhs, solver=solver, restart=restart, max_iter=steps, tol=1e-15,
            residual_norm="unscaled",
        )
        residual = np.linalg.norm(model.apply_operator(x) + rhs) / np.linalg.norm(rhs)
        assert info.iterations == steps and np.isfinite(x).all(), (solver, steps, info)
        np.testing.assert_allclose(info.rel_residual, residual, rtol=1e-11, atol=0.0)
        output[f"{solver}_{steps}"] = [
            hashlib.sha256(x.tobytes()).hexdigest(),
            info.iterations, info.matvecs, info.rel_residual, info.abs_residual,
        ]
print(json.dumps(output))
"""
    serial = _run_py_worker(code, {"OMP_NUM_THREADS": "1"})
    parallel = _run_py_worker(code, {"OMP_NUM_THREADS": "2"})
    assert serial == parallel
