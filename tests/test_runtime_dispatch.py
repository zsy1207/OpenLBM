"""Tests for x86-64 runtime AVX2+FMA dispatch and OPENLBM_DISABLE_AVX2 override."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


_WORKER_SCRIPT = r"""
import sys
import numpy as np
from openlbm import DryLBM

out_npz = sys.argv[1]
run_solve = sys.argv[2] == "1"

def make_3d_bs(lat, lon, sigma):
    lat_r = np.deg2rad(lat)[:, None]
    lon_r = np.deg2rad(lon)[None, :]
    nlev, nlat, nlon = len(sigma), len(lat), len(lon)
    u = np.zeros((nlev, nlat, nlon), dtype=np.float64)
    v = np.zeros((nlev, nlat, nlon), dtype=np.float64)
    T = np.zeros((nlev, nlat, nlon), dtype=np.float64)
    for k, s in enumerate(sigma):
        jet = 30.0 * np.exp(-((s - 0.25) / 0.2) ** 2)
        u[k] = jet * (np.sin(2.0 * lat_r) ** 2) * (1.0 + 0.15 * np.cos(2.0 * lon_r))
        v[k] = 2.5 * np.sin(lat_r) * np.cos(lat_r) * np.sin(2.0 * lon_r) * np.sin(np.pi * s)
        T[k] = 288.0 * (s ** 0.19) - 18.0 * (np.sin(lat_r) ** 2) + 2.0 * np.cos(lon_r) * np.cos(lat_r)
    ps = 101325.0 + 400.0 * np.cos(2.0 * lat_r) * np.cos(lon_r)
    return dict(u=u, v=v, T=T, ps=ps)

def make_heating(lat, lon, sigma):
    lat_2d = lat[:, None]
    lon_2d = lon[None, :]
    dlon = ((lon_2d - 120.0 + 180.0) % 360.0) - 180.0
    horiz = np.exp(-((lat_2d / 15.0) ** 2 + (dlon / 30.0) ** 2))
    vert = np.sin(np.pi * sigma)[:, None, None]
    return (5.0 / 86400.0) * vert * horiz[None, :, :]

with DryLBM(truncation=21, nlev=10) as model:
    bs = make_3d_bs(model.lat, model.lon, model.sigma)
    model.set_basic_state(**bs, spectral_truncate=True)
    Q = make_heating(model.lat, model.lon, model.sigma)

    rng = np.random.default_rng(12345)
    x = rng.standard_normal(model.state_size)
    y_apply = model.apply_operator(x)

    imex = model.integrate(forcing_T=Q, dt=1800.0, nsteps=40)
    payload = {
        "y_apply": y_apply,
        "imex_u": imex["u"],
        "imex_v": imex["v"],
        "imex_T": imex["T"],
        "imex_ps": imex["ps"],
    }
    if run_solve:
        steady = model.solve_steady(forcing_T=Q, tol=1e-10, max_iter=200, restart=40)
        assert steady["info"].pinned_converged, f"solve_steady did not converge: {steady['info']}"
        payload["steady_u"] = steady["u"]
        payload["steady_v"] = steady["v"]
        payload["steady_T"] = steady["T"]
        payload["steady_ps"] = steady["ps"]

    np.savez(out_npz, **payload)
"""


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(b))
    if denom == 0.0:
        return float(np.linalg.norm(a - b))
    return float(np.linalg.norm(a - b) / denom)


def _run_worker(
    tmp_path: Path,
    tag: str,
    *,
    disable_avx2: str | None = None,
    omp_threads: int = 2,
    run_solve: bool = True,
) -> dict[str, np.ndarray]:
    out_npz = tmp_path / f"{tag}.npz"
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp_threads)
    if disable_avx2 is None:
        env.pop("OPENLBM_DISABLE_AVX2", None)
    else:
        env["OPENLBM_DISABLE_AVX2"] = disable_avx2
    proc = subprocess.run(
        [sys.executable, "-c", _WORKER_SCRIPT, str(out_npz), "1" if run_solve else "0"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Worker {tag} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    with np.load(out_npz) as data:
        return {k: data[k].copy() for k in data.files}


def test_runtime_dispatch_avx2_vs_baseline_equivalence(tmp_path: Path) -> None:
    """Default AVX2+FMA path and OPENLBM_DISABLE_AVX2=1 baseline path agree to near machine precision."""
    default_res = _run_worker(tmp_path, "default", disable_avx2=None, omp_threads=2, run_solve=True)
    baseline_res = _run_worker(tmp_path, "baseline", disable_avx2="1", omp_threads=2, run_solve=True)

    assert _rel_l2(default_res["y_apply"], baseline_res["y_apply"]) < 1e-13
    for field in ("imex_u", "imex_v", "imex_T", "imex_ps"):
        assert _rel_l2(default_res[field], baseline_res[field]) < 1e-10, field
    for field in ("steady_u", "steady_v", "steady_T", "steady_ps"):
        assert _rel_l2(default_res[field], baseline_res[field]) < 1e-8, field


@pytest.mark.parametrize("disable_avx2", [None, "1"])
def test_runtime_dispatch_thread_determinism(tmp_path: Path, disable_avx2: str | None) -> None:
    """1-thread and 4-thread runs agree on both default and OPENLBM_DISABLE_AVX2=1 paths."""
    tag = "baseline" if disable_avx2 == "1" else "default"
    r1 = _run_worker(tmp_path, f"{tag}_t1", disable_avx2=disable_avx2, omp_threads=1, run_solve=False)
    r4 = _run_worker(tmp_path, f"{tag}_t4", disable_avx2=disable_avx2, omp_threads=4, run_solve=False)

    assert _rel_l2(r1["y_apply"], r4["y_apply"]) < 1e-13
    for field in ("imex_u", "imex_v", "imex_T", "imex_ps"):
        assert _rel_l2(r1[field], r4[field]) < 1e-11, field


@pytest.mark.parametrize("env_val", ["0", "true", "YES"])
def test_runtime_dispatch_env_override_values(tmp_path: Path, env_val: str) -> None:
    """OPENLBM_DISABLE_AVX2 accepts 0/1/true/yes without error and produces consistent results."""
    ref = _run_worker(tmp_path, "ref", disable_avx2="1", omp_threads=1, run_solve=False)
    got = _run_worker(tmp_path, f"env_{env_val}", disable_avx2=env_val, omp_threads=1, run_solve=False)
    assert _rel_l2(got["y_apply"], ref["y_apply"]) < 1e-13
