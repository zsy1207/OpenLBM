#!/usr/bin/env python3
"""OpenLBM Performance & Memory Benchmark Suite vs. Legacy LBM (ln_solver2.2).

Measures in clean isolated subprocesses (with OPENBLAS_NUM_THREADS=1 for OpenLBM
workers so Python/NumPy OpenBLAS scratch buffers do not inflate OpenLBM RSS):
  1. Direct head-to-head dense matrix assembly + LAPACK DGESV vs OpenLBM at T7L5.
  2. Live dense LAPACK DGESV probe on this exact host CPU (N=512..3072, full
     multi-threaded BLAS) to calibrate host GFLOP/s for legacy `ln_solver2.2`.
  3. OpenLBM steady-state matrix-free Krylov solve (T21L20 & T42L20 across
     rest, zonal_jet, and 3d basic states). Hard-fails if any case does not
     converge to an unscaled physical relative residual < 1e-8.
  4. OpenLBM semi-implicit time integration throughput.
  5. OpenMP thread scaling (1 vs 2 vs 4 threads).
  6. NetCDF4 and GRIB2 I/O throughput at T42L20.

Usage:
    python3 benchmarks/benchmark_openlbm.py [--json-out benchmarks/results.json]
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

BENCHMARKS_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARKS_DIR.parent
PYTHON_DIR = REPO_ROOT / "python"
if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from legacy_baseline import (
    LEGACY_SPECS,
    get_peak_rss_mb,
    project_legacy_dgesv,
    run_dense_lu_probe,
)
from synthetic_atmosphere import make_gill_heating, make_zonal_basic_state

# Match the Euclidean residual used by NumPy's dense reference and the
# historical benchmarks for both physical and gauge-pinned equations.
BENCHMARK_RESIDUAL_NORM = "unscaled"
REQUIRED_REL_RESIDUAL = 1e-8


def _make_3d_basic_state(
    lat: np.ndarray, lon: np.ndarray, sigma: np.ndarray
) -> dict[str, np.ndarray]:
    """Zonal jet + stationary planetary wave (wavenumbers 1 & 2) 3D basic state."""
    bs = make_zonal_basic_state(lat, lon, sigma, u_jet_ms=20.0)
    lat_rad = np.deg2rad(lat)
    lon_rad = np.deg2rad(lon)
    vert = np.exp(-0.5 * ((sigma - 0.3) / 0.22) ** 2)
    merid = np.exp(-0.5 * ((lat - 45.0) / 18.0) ** 2)
    wave_u = 6.0 * np.cos(2.0 * lon_rad - 0.4) + 3.0 * np.sin(lon_rad)
    wave_v = 3.0 * np.sin(2.0 * lon_rad - 0.4)
    wave_t = 4.0 * np.cos(2.0 * lon_rad + 0.3)
    bs["u"] = np.ascontiguousarray(
        bs["u"] + vert[:, None, None] * merid[None, :, None] * wave_u[None, None, :]
    )
    bs["v"] = np.ascontiguousarray(
        bs["v"] + vert[:, None, None] * merid[None, :, None] * wave_v[None, None, :]
    )
    bs["T"] = np.ascontiguousarray(
        bs["T"] + vert[:, None, None] * merid[None, :, None] * wave_t[None, None, :]
    )
    bs["ps"] = np.ascontiguousarray(
        bs["ps"] + 400.0 * np.cos(lat_rad)[:, None] * np.cos(2.0 * lon_rad)[None, :]
    )
    return bs


def _apply_basic_state(model: Any, mode: str) -> None:
    if mode == "zonal_jet":
        model.set_basic_state(
            **make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=20.0)
        )
    elif mode == "3d":
        model.set_basic_state(**_make_3d_basic_state(model.lat, model.lon, model.sigma))
    else:
        model.set_basic_state_rest()


def _worker_measure_case(
    case_name: str,
    truncation: int,
    nlev: int,
    basic_state_mode: str,
    tol: float,
    max_iter: int,
    restart: int,
    integrate_steps: int,
    integrate_dt: float,
    pi_damping: float = 0.0,
) -> dict[str, Any]:
    """Run one resolution/mode benchmark in an isolated process."""
    from openlbm import DryLBM, SolverType, TimeScheme

    rss_before_mb = get_peak_rss_mb()

    t_init0 = time.perf_counter()
    model = DryLBM(truncation=truncation, nlev=nlev, pi_damping=pi_damping)
    _apply_basic_state(model, basic_state_mode)
    t_init = time.perf_counter() - t_init0

    Q = make_gill_heating(model.lat, model.lon, model.sigma)
    f_spec = model.state_grid_to_spec(T=Q)

    # Measure single operator matvec timing (average of 10 calls after warmup)
    _ = model.apply_operator(f_spec)
    t_mv0 = time.perf_counter()
    n_mv = 10
    for _ in range(n_mv):
        _ = model.apply_operator(f_spec)
    matvec_ms = ((time.perf_counter() - t_mv0) / n_mv) * 1000.0

    # Steady-state solve (matrix-free GMRES)
    t_s0 = time.perf_counter()
    res_steady = model.solve_steady(
        forcing_T=Q,
        tol=tol,
        max_iter=max_iter,
        restart=restart,
        solver=SolverType.GMRES,
        residual_norm=BENCHMARK_RESIDUAL_NORM,
    )
    steady_wall_sec = time.perf_counter() - t_s0
    s_info = res_steady["info"]

    # Semi-implicit time integration
    int_info_dict: dict[str, Any] = {}
    if integrate_steps > 0:
        t_i0 = time.perf_counter()
        res_int = model.integrate(
            forcing_T=Q,
            dt=integrate_dt,
            nsteps=integrate_steps,
            scheme=TimeScheme.SEMI_IMPLICIT,
        )
        int_wall_sec = time.perf_counter() - t_i0
        i_info = res_int["info"]
        if (
            not i_info.converged
            or not np.isfinite([i_info.abs_residual, i_info.rel_residual]).all()
            or not all(
                np.isfinite(res_int[name]).all() for name in ("u", "v", "vor", "div", "T", "ps")
            )
        ):
            model.close()
            raise RuntimeError(
                f"Integration benchmark {case_name} did not produce a finite state and residual; "
                "refusing to report throughput"
            )
        int_info_dict = {
            "dt_sec": integrate_dt,
            "nsteps": integrate_steps,
            "sim_days": (integrate_dt * integrate_steps) / 86400.0,
            "converged": bool(i_info.converged),
            "c_elapsed_sec": float(i_info.elapsed_sec),
            "wall_sec": int_wall_sec,
            "ms_per_step": (int_wall_sec / max(integrate_steps, 1)) * 1000.0,
            "sim_days_per_sec": ((integrate_dt * integrate_steps) / 86400.0)
            / max(int_wall_sec, 1e-9),
        }

    handle_mem_mb = model.memory_bytes / (1024.0 * 1024.0)
    peak_rss_mb = get_peak_rss_mb()

    out = {
        "case": case_name,
        "truncation": truncation,
        "nlev": nlev,
        "nlat": model.nlat,
        "nlon": model.nlon,
        "nmodes": model.nmodes,
        "state_size": model.state_size,
        "basic_state": basic_state_mode,
        "pi_damping": pi_damping,
        "omp_num_threads": int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1)),
        "init_sec": t_init,
        "matvec_ms": matvec_ms,
        "steady": {
            "converged": bool(s_info.converged),
            "iterations": int(s_info.iterations),
            "matvecs": int(s_info.matvecs),
            "residual_norm": s_info.residual_norm,
            "rel_residual": float(s_info.rel_residual),
            "pinned_converged": s_info.pinned_converged,
            "pinned_rel_residual": s_info.pinned_rel_residual,
            "c_elapsed_sec": float(s_info.elapsed_sec),
            "wall_sec": steady_wall_sec,
        },
        "integrate": int_info_dict,
        "handle_mem_mib": handle_mem_mb,
        "rss_before_mib": rss_before_mb,
        "peak_rss_mib": peak_rss_mb,
    }
    model.close()
    return out


def _worker_head_to_head(truncation: int, nlev: int, basic_state_mode: str) -> dict[str, Any]:
    """Direct head-to-head: explicit dense matrix assembly + LAPACK DGESV vs OpenLBM."""
    from openlbm import DryLBM, SolverType

    model = DryLBM(truncation=truncation, nlev=nlev)
    _apply_basic_state(model, basic_state_mode)
    N = model.state_size
    Q = make_gill_heating(model.lat, model.lon, model.sigma)
    f_spec = model.state_grid_to_spec(T=Q)

    # 1. OpenLBM matrix-free steady solve (L(x) + f = 0)
    t0 = time.perf_counter()
    x_openlbm, s_info = model.solve_steady_spec(
        f_spec,
        tol=1e-10,
        max_iter=500,
        restart=60,
        solver=SolverType.GMRES,
        residual_norm=BENCHMARK_RESIDUAL_NORM,
    )
    openlbm_sec = time.perf_counter() - t0
    openlbm_handle_mib = model.memory_bytes / (1024.0 * 1024.0)

    # 2. Legacy-style explicit column-by-column dense matrix assembly
    t_asm0 = time.perf_counter()
    L = np.empty((N, N), dtype=np.float64)
    e = np.zeros(N, dtype=np.float64)
    for j in range(N):
        e[j] = 1.0
        L[:, j] = model.apply_operator(e)
        e[j] = 0.0
    assembly_sec = time.perf_counter() - t_asm0

    # Uniform log-pressure is a null vector of the undamped operator.
    # Match LinearOperator::apply_steady during the solve only. Evaluate
    # the result against the original, unregularized physical equations.
    pi0 = 3 * nlev * model.nmodes
    physical_diag = L[pi0, pi0]
    L[pi0, pi0] -= 1e-6
    t_lu0 = time.perf_counter()
    x_dgesv = np.linalg.solve(L, -f_spec)
    dgesv_sec = time.perf_counter() - t_lu0
    L[pi0, pi0] = physical_diag

    dense_matrix_mib = (N * N * 8) / (1024.0 * 1024.0)
    sol_rel_diff = float(np.linalg.norm(x_openlbm - x_dgesv) / max(np.linalg.norm(x_dgesv), 1e-30))
    dgesv_rel_res = float(np.linalg.norm(L @ x_dgesv + f_spec) / max(np.linalg.norm(f_spec), 1e-30))

    model.close()
    return {
        "resolution": f"T{truncation}L{nlev}",
        "basic_state": basic_state_mode,
        "state_size": N,
        "dense_matrix_mib": dense_matrix_mib,
        "openlbm_handle_mib": openlbm_handle_mib,
        "openlbm_steady_sec": openlbm_sec,
        "residual_norm": s_info.residual_norm,
        "openlbm_converged": bool(s_info.converged),
        "openlbm_rel_residual": float(s_info.rel_residual),
        "openlbm_pinned_converged": s_info.pinned_converged,
        "openlbm_pinned_rel_residual": s_info.pinned_rel_residual,
        "openlbm_iterations": int(s_info.iterations),
        "dense_assembly_sec": assembly_sec,
        "dense_dgesv_sec": dgesv_sec,
        "dense_total_sec": assembly_sec + dgesv_sec,
        "dgesv_rel_residual": dgesv_rel_res,
        "solution_rel_diff": sol_rel_diff,
        "speedup_vs_dense_total": (assembly_sec + dgesv_sec) / max(openlbm_sec, 1e-9),
        "speedup_vs_dgesv_only": dgesv_sec / max(openlbm_sec, 1e-9),
    }


def _worker_io_benchmark(truncation: int, nlev: int) -> dict[str, Any]:
    """Benchmark NetCDF4 and GRIB2 write/read throughput."""
    from openlbm import DryLBM
    from openlbm.io import read_grib, read_netcdf, write_grib, write_netcdf

    model = DryLBM(truncation=truncation, nlev=nlev)
    bs = make_zonal_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=20.0)
    fields = {
        "u": bs["u"],
        "v": bs["v"],
        "T": bs["T"],
        "ps": bs["ps"],
    }
    n_bytes_raw = sum(arr.nbytes for arr in fields.values())
    raw_mib = n_bytes_raw / (1024.0 * 1024.0)

    out: dict[str, Any] = {
        "resolution": f"T{truncation}L{nlev}",
        "raw_payload_mib": raw_mib,
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        nc_path = Path(tmpdir) / "bench.nc"
        t0 = time.perf_counter()
        write_netcdf(nc_path, fields, sigma=model.sigma, lat=model.lat, lon=model.lon)
        nc_write_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        _ = read_netcdf(nc_path)
        nc_read_s = time.perf_counter() - t0
        nc_size_mib = nc_path.stat().st_size / (1024.0 * 1024.0)
        out["netcdf4"] = {
            "file_size_mib": nc_size_mib,
            "write_ms": nc_write_s * 1000.0,
            "read_ms": nc_read_s * 1000.0,
            "write_mib_per_sec": raw_mib / max(nc_write_s, 1e-9),
            "read_mib_per_sec": raw_mib / max(nc_read_s, 1e-9),
        }

        grib_path = Path(tmpdir) / "bench.grib2"
        t0 = time.perf_counter()
        write_grib(grib_path, fields, sigma=model.sigma, lat=model.lat, lon=model.lon)
        grib_write_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        _ = read_grib(grib_path)
        grib_read_s = time.perf_counter() - t0
        grib_size_mib = grib_path.stat().st_size / (1024.0 * 1024.0)
        out["grib2"] = {
            "file_size_mib": grib_size_mib,
            "write_ms": grib_write_s * 1000.0,
            "read_ms": grib_read_s * 1000.0,
            "write_mib_per_sec": raw_mib / max(grib_write_s, 1e-9),
            "read_mib_per_sec": raw_mib / max(grib_read_s, 1e-9),
        }

    model.close()
    return out


def _run_subprocess_json(
    cmd: list[str], env_overrides: dict[str, str] | None = None
) -> dict[str, Any]:
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Subprocess failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"Could not parse JSON output from worker:\n{proc.stdout}")


def run_case_in_subprocess(
    case_name: str,
    truncation: int,
    nlev: int,
    basic_state_mode: str = "rest",
    tol: float = 1e-9,
    max_iter: int = 500,
    restart: int = 60,
    integrate_steps: int = 480,
    integrate_dt: float = 1800.0,
    omp_threads: int | None = None,
    pi_damping: float = 0.0,
) -> dict[str, Any]:
    """Run benchmark case in a fresh subprocess with OPENBLAS_NUM_THREADS=1."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--case-name",
        case_name,
        "--truncation",
        str(truncation),
        "--nlev",
        str(nlev),
        "--basic-state",
        basic_state_mode,
        "--tol",
        str(tol),
        "--max-iter",
        str(max_iter),
        "--restart",
        str(restart),
        "--integrate-steps",
        str(integrate_steps),
        "--integrate-dt",
        str(integrate_dt),
        "--pi-damping",
        str(pi_damping),
    ]
    env_overrides = {"OPENBLAS_NUM_THREADS": "1"}
    if omp_threads is not None:
        env_overrides["OMP_NUM_THREADS"] = str(omp_threads)
    return _run_subprocess_json(cmd, env_overrides=env_overrides)


def _get_windows_total_memory_gib() -> float:
    """Query total physical memory in GiB via Windows GlobalMemoryStatusEx."""

    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_uint32),
            ("dwMemoryLoad", ctypes.c_uint32),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    win_dll = getattr(ctypes, "WinDLL", None)
    if win_dll is None:
        return 0.0
    try:
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(status)
        kernel32 = win_dll("kernel32", use_last_error=True)
        global_memory_status_ex = kernel32.GlobalMemoryStatusEx
        global_memory_status_ex.argtypes = [ctypes.POINTER(_MemoryStatusEx)]
        global_memory_status_ex.restype = ctypes.wintypes.BOOL
        if global_memory_status_ex(ctypes.byref(status)):
            return float(status.ullTotalPhys) / (1024.0**3)
    except Exception:
        pass
    return 0.0


def collect_host_info() -> dict[str, Any]:
    cpu_model = platform.processor() or platform.machine()
    lscpu_cmd = shutil.which("lscpu")
    if lscpu_cmd:
        try:
            out = subprocess.check_output([lscpu_cmd], text=True, stderr=subprocess.DEVNULL)
            for line in out.splitlines():
                if "Model name:" in line:
                    cpu_model = line.split(":", 1)[1].strip()
                    break
        except Exception:
            pass

    mem_total_gib = 0.0
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = float(line.split()[1])
                        mem_total_gib = kb / (1024.0 * 1024.0)
                        break
        except Exception:
            pass
    elif sys.platform == "win32":
        mem_total_gib = _get_windows_total_memory_gib()

    if mem_total_gib == 0.0 and hasattr(os, "sysconf"):
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            if page_size > 0 and phys_pages > 0:
                mem_total_gib = (float(page_size) * float(phys_pages)) / (1024.0**3)
        except Exception:
            pass

    return {
        "architecture": platform.machine(),
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count() or 1,
        "mem_total_gib": round(mem_total_gib, 2),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
    }


def _require_valid_full_case(result: dict[str, Any]) -> None:
    """Require valid steady and transient benchmarks before reporting speed ratios."""
    steady = result["steady"]
    if not steady["converged"] or not 0.0 <= steady["rel_residual"] < REQUIRED_REL_RESIDUAL:
        raise RuntimeError(
            f"Benchmark {result['case']} failed physical steady convergence: "
            f"converged={steady['converged']}, rel_residual={steady['rel_residual']:.3e}"
        )
    integration = result["integrate"]
    if not integration.get("converged", False) or not all(
        np.isfinite(integration[key]) and integration[key] > 0.0
        for key in ("ms_per_step", "sim_days_per_sec")
    ):
        raise RuntimeError(
            f"Integration benchmark {result['case']} failed; refusing to report throughput"
        )


def run_full_benchmark(json_out: Path | None = None) -> dict[str, Any]:
    host = collect_host_info()

    # 1. Live dense LAPACK DGESV probe (full multi-threaded BLAS for fair legacy baseline)
    dgesv_probes = run_dense_lu_probe(sizes=[512, 1024, 2048, 3072])
    peak_gflops = max(p.gflops for p in dgesv_probes)

    # 2. Direct head-to-head measured dense assembly + DGESV vs OpenLBM at T7L5
    head_to_head = _run_subprocess_json(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-h2h",
            "--truncation",
            "7",
            "--nlev",
            "5",
            "--basic-state",
            "zonal_jet",
        ]
    )

    if not (
        head_to_head["openlbm_converged"]
        and head_to_head["openlbm_rel_residual"] < REQUIRED_REL_RESIDUAL
        and head_to_head["dgesv_rel_residual"] < REQUIRED_REL_RESIDUAL
        and head_to_head["solution_rel_diff"] < 1e-7
    ):
        raise RuntimeError(f"Dense reference check failed: {head_to_head}")

    # 3. Isolated OpenLBM production benchmarks (T21L20 & T42L20: rest, zonal_jet, 3d)
    cases_spec = [
        ("T21L20_rest", 21, 20, "rest", 1e-9, 500, 60, 480, 1800.0),
        ("T21L20_zonal_jet", 21, 20, "zonal_jet", 1e-9, 500, 60, 480, 1800.0),
        ("T21L20_3d", 21, 20, "3d", 1e-9, 500, 60, 480, 1800.0),
        ("T42L20_rest", 42, 20, "rest", 1e-9, 500, 60, 240, 1800.0),
        ("T42L20_zonal_jet", 42, 20, "zonal_jet", 1e-9, 800, 60, 240, 1800.0),
        ("T42L20_3d", 42, 20, "3d", 1e-9, 1200, 60, 240, 1800.0),
    ]
    openlbm_results: list[dict[str, Any]] = []
    for args in cases_spec:
        # This synthetic 3D basic state has a nonzero mean mass residual
        # without physical pressure damping. Keep the physical convergence
        # gate for every case and record the chosen damping in the output.
        pi_damping = 1e-6 if args[3] == "3d" else 0.0
        result = run_case_in_subprocess(*args, pi_damping=pi_damping)
        _require_valid_full_case(result)
        openlbm_results.append(result)

    # 4. OpenMP thread scaling (1 vs 2 vs 4 threads) on T42L20_zonal_jet
    thread_counts = sorted({t for t in (1, 2, 4) if t <= host["cpu_count"]})
    omp_scaling: list[dict[str, Any]] = []
    for nt in thread_counts:
        r = run_case_in_subprocess(
            case_name=f"T42L20_zonal_jet_omp{nt}",
            truncation=42,
            nlev=20,
            basic_state_mode="zonal_jet",
            tol=1e-9,
            max_iter=800,
            restart=60,
            integrate_steps=120,
            integrate_dt=1800.0,
            omp_threads=nt,
        )
        _require_valid_full_case(r)
        omp_scaling.append(
            {
                "threads": nt,
                "matvec_ms": r["matvec_ms"],
                "steady_wall_sec": r["steady"]["wall_sec"],
                "steady_converged": r["steady"]["converged"],
                "residual_norm": r["steady"]["residual_norm"],
                "steady_rel_residual": r["steady"]["rel_residual"],
                "integrate_ms_per_step": r["integrate"]["ms_per_step"],
            }
        )
    if omp_scaling:
        base_mv = omp_scaling[0]["matvec_ms"]
        base_st = omp_scaling[0]["steady_wall_sec"]
        for row in omp_scaling:
            row["matvec_speedup"] = base_mv / max(row["matvec_ms"], 1e-9)
            row["steady_speedup"] = base_st / max(row["steady_wall_sec"], 1e-9)

    # 5. NetCDF4 & GRIB2 I/O throughput at T42L20
    io_bench = _run_subprocess_json(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-io",
            "--truncation",
            "42",
            "--nlev",
            "20",
        ],
        env_overrides={"OPENBLAS_NUM_THREADS": "1"},
    )

    # 6. Compute comparison ratios against legacy ln_solver2.2 baseline
    comparisons: dict[str, dict[str, Any]] = {}
    convergence_failures: list[str] = []
    for res in openlbm_results:
        res_key = f"T{res['truncation']}L{res['nlev']}"
        spec = LEGACY_SPECS[res_key]
        col_sec = res["matvec_ms"] / 1000.0
        proj = project_legacy_dgesv(spec, peak_gflops, column_apply_sec=col_sec)

        openlbm_wall = res["steady"]["wall_sec"]
        openlbm_rss_mib = res["peak_rss_mib"]
        openlbm_handle_mib = res["handle_mem_mib"]
        conv_ok = (
            bool(res["steady"]["converged"])
            and float(res["steady"]["rel_residual"]) < REQUIRED_REL_RESIDUAL
        )
        if not conv_ok:
            convergence_failures.append(
                f"{res['case']}: converged={res['steady']['converged']}, "
                f"rel_residual={res['steady']['rel_residual']:.3e}"
            )

        mem_red_rss = proj["dense_matrix_mib"] / max(openlbm_rss_mib, 1e-6)
        mem_red_handle = proj["dense_matrix_mib"] / max(openlbm_handle_mib, 1e-6)
        spd_dgesv = proj["projected_dgesv_sec"] / max(openlbm_wall, 1e-9)
        spd_full = proj["projected_total_sec"] / max(openlbm_wall, 1e-9)

        comparisons[res["case"]] = {
            "resolution": res_key,
            "basic_state": res["basic_state"],
            "converged_strict": conv_ok,
            "residual_norm": res["steady"]["residual_norm"],
            "rel_residual": res["steady"]["rel_residual"],
            "legacy_matrix_mib": proj["dense_matrix_mib"],
            "legacy_matrix_gb": proj["dense_matrix_gb"],
            "legacy_dgesv_only_sec": proj["projected_dgesv_sec"],
            "legacy_with_assembly_sec": proj["projected_total_sec"],
            "openlbm_steady_wall_sec": openlbm_wall,
            "openlbm_peak_rss_mib": openlbm_rss_mib,
            "openlbm_handle_mib": openlbm_handle_mib,
            "memory_reduction_vs_rss": mem_red_rss,
            "memory_reduction_vs_handle": mem_red_handle,
            "speedup_vs_dgesv_only": spd_dgesv,
            "speedup_vs_full_legacy": spd_full,
            "meets_10x_mem": conv_ok and (mem_red_rss >= 10.0),
            "meets_100x_speed": conv_ok and (spd_dgesv >= 100.0),
        }

    payload = {
        "host": host,
        "dgesv_probe": [
            {
                "n": p.n,
                "elapsed_sec": p.elapsed_sec,
                "gflops": p.gflops,
                "matrix_mib": p.matrix_mb,
                "residual_rel": p.residual_rel,
            }
            for p in dgesv_probes
        ],
        "peak_dgesv_gflops": peak_gflops,
        "head_to_head_dense": head_to_head,
        "openlbm": openlbm_results,
        "omp_scaling": omp_scaling,
        "io_throughput": io_bench,
        "comparisons": comparisons,
    }

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Pretty console summary
    print("=" * 98)
    print(
        f"OpenLBM Benchmark | Host: {host['cpu_model']} ({host['cpu_count']} cores, "
        f"{host['mem_total_gib']} GiB RAM)"
    )
    print(f"Live LAPACK DGESV peak throughput on host: {peak_gflops:.2f} GFLOP/s")
    print(f"Steady convergence uses the {BENCHMARK_RESIDUAL_NORM} physical residual.")
    print("=" * 98)
    print(
        f"{'Case':<18} {'Conv':>5} {'Steady(s)':>10} {'Iters':>6} {'RelRes':>10} "
        f"{'RSS(MiB)':>9} {'MemRed':>9} {'Speedup':>11} {'Target':>7}"
    )
    print("-" * 98)
    for res in openlbm_results:
        c = comparisons[res["case"]]
        ok = "PASS" if (c["meets_10x_mem"] and c["meets_100x_speed"]) else "FAIL"
        print(
            f"{res['case']:<18} "
            f"{c['converged_strict']!s:>5} "
            f"{res['steady']['wall_sec']:10.4f} "
            f"{res['steady']['iterations']:6d} "
            f"{res['steady']['rel_residual']:10.2e} "
            f"{res['peak_rss_mib']:9.1f} "
            f"{c['memory_reduction_vs_rss']:8.1f}x "
            f"{c['speedup_vs_dgesv_only']:10.0f}x "
            f"{ok:>7}"
        )
    print("-" * 98)
    print(
        f"Head-to-Head Dense vs OpenLBM ({head_to_head['resolution']}, N={head_to_head['state_size']}): "
        f"OpenLBM={head_to_head['openlbm_steady_sec'] * 1e3:.2f} ms vs "
        f"Dense(asm+DGESV)={head_to_head['dense_total_sec'] * 1e3:.2f} ms "
        f"({head_to_head['speedup_vs_dense_total']:.1f}x speedup, "
        f"sol_rel_diff={head_to_head['solution_rel_diff']:.2e})"
    )
    print("OpenMP Thread Scaling (T42L20_zonal_jet):")
    for row in omp_scaling:
        print(
            f"  {row['threads']} threads: matvec={row['matvec_ms']:.2f} ms "
            f"({row['matvec_speedup']:.2f}x), steady={row['steady_wall_sec']:.3f} s "
            f"({row['steady_speedup']:.2f}x)"
        )
    print(
        f"I/O ({io_bench['resolution']}, {io_bench['raw_payload_mib']:.2f} MiB raw): "
        f"NetCDF4 write={io_bench['netcdf4']['write_ms']:.1f} ms / "
        f"read={io_bench['netcdf4']['read_ms']:.1f} ms | "
        f"GRIB2 write={io_bench['grib2']['write_ms']:.1f} ms / "
        f"read={io_bench['grib2']['read_ms']:.1f} ms"
    )
    print("=" * 98)

    if convergence_failures:
        raise RuntimeError(
            "Benchmark FAILED strict convergence requirement (converged=True & rel_residual < 1e-8):\n"
            + "\n".join(f"  - {msg}" for msg in convergence_failures)
        )

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenLBM benchmark suite")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-h2h", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-io", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case-name", default="T21L20_rest")
    parser.add_argument("--truncation", type=int, default=21)
    parser.add_argument("--nlev", type=int, default=20)
    parser.add_argument("--basic-state", default="rest")
    parser.add_argument("--tol", type=float, default=1e-9)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--restart", type=int, default=60)
    parser.add_argument("--integrate-steps", type=int, default=480)
    parser.add_argument("--pi-damping", type=float, default=0.0, help=argparse.SUPPRESS)
    parser.add_argument("--integrate-dt", type=float, default=1800.0)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if args.worker:
        res = _worker_measure_case(
            case_name=args.case_name,
            truncation=args.truncation,
            nlev=args.nlev,
            basic_state_mode=args.basic_state,
            tol=args.tol,
            max_iter=args.max_iter,
            restart=args.restart,
            integrate_steps=args.integrate_steps,
            integrate_dt=args.integrate_dt,
            pi_damping=args.pi_damping,
        )
        print(json.dumps(res))
        return

    if args.worker_h2h:
        res = _worker_head_to_head(
            truncation=args.truncation,
            nlev=args.nlev,
            basic_state_mode=args.basic_state,
        )
        print(json.dumps(res))
        return

    if args.worker_io:
        res = _worker_io_benchmark(truncation=args.truncation, nlev=args.nlev)
        print(json.dumps(res))
        return

    run_full_benchmark(json_out=args.json_out)


if __name__ == "__main__":
    main()
