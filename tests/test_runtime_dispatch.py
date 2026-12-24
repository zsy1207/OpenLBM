"""Tests for x86-64 runtime AVX2+FMA dispatch, observable backend selection, and no-AVX safety."""

from __future__ import annotations

import os
import platform
import shutil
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


def _is_truthy_env(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return None


def _host_has_avx2_fma() -> bool | None:
    """Return True/False when host AVX2+FMA capability is independently known, else None."""
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            if line.lower().startswith("flags"):
                flags = set(line.split(":", 1)[1].split())
                return "avx2" in flags and "fma" in flags and "avx" in flags
    return None


def _runtime_dispatch_expected() -> bool:
    """Return True when the loaded OpenLBM build is configured with runtime AVX2 dispatch."""
    explicit = _is_truthy_env("OPENLBM_REQUIRE_RUNTIME_DISPATCH")
    if explicit is not None:
        return explicit

    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False

    try:
        import openlbm

        lib_path = Path(openlbm.find_library()).resolve()
        for candidate in (lib_path.parent / "CMakeCache.txt", lib_path.parent.parent / "CMakeCache.txt"):
            if candidate.is_file():
                cache: dict[str, str] = {}
                for line in candidate.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith(("#", "//")) or "=" not in line:
                        continue
                    key_type, val = line.split("=", 1)
                    key = key_type.split(":", 1)[0]
                    cache[key] = val.strip()
                if "OPENLBM_RUNTIME_DISPATCH" in cache:
                    return (
                        cache.get("OPENLBM_RUNTIME_DISPATCH", "").upper() == "ON"
                        and cache.get("OPENLBM_NATIVE_ARCH", "").upper() != "ON"
                        and cache.get("OPENLBM_TARGET_IS_X86_64") == "1"
                        and cache.get("OPENLBM_COMPILER_SUPPORTS_AVX2_FMA") == "1"
                    )
    except Exception:
        pass

    return True


def _extract_dispatch_trace(stderr: str) -> str | None:
    for line in stderr.splitlines():
        line = line.strip()
        if line.startswith("[openlbm] dispatch="):
            return line.split("=", 1)[1]
    return None


def _run_worker(
    tmp_path: Path,
    tag: str,
    *,
    disable_avx2: str | None = None,
    omp_threads: int = 2,
    run_solve: bool = True,
    trace: bool = False,
    qemu_cpu: str | None = None,
) -> tuple[dict[str, np.ndarray], str | None]:
    out_npz = tmp_path / f"{tag}.npz"
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp_threads)
    if disable_avx2 is None:
        env.pop("OPENLBM_DISABLE_AVX2", None)
    else:
        env["OPENLBM_DISABLE_AVX2"] = disable_avx2
    if trace:
        env["OPENLBM_DISPATCH_TRACE"] = "1"
    else:
        env.pop("OPENLBM_DISPATCH_TRACE", None)

    cmd = [sys.executable, "-c", _WORKER_SCRIPT, str(out_npz), "1" if run_solve else "0"]
    if qemu_cpu is not None:
        qemu_bin = shutil.which("qemu-x86_64")
        assert qemu_bin is not None, "qemu-x86_64 not found"
        cmd = [qemu_bin, "-cpu", qemu_cpu, *cmd]

    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Worker {tag} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    backend = _extract_dispatch_trace(proc.stderr)
    with np.load(out_npz) as data:
        return {k: data[k].copy() for k in data.files}, backend


def test_runtime_dispatch_avx2_vs_baseline_equivalence(tmp_path: Path) -> None:
    """Default AVX2+FMA path and OPENLBM_DISABLE_AVX2=1 baseline path agree and report distinct backends."""
    default_res, default_backend = _run_worker(
        tmp_path, "default", disable_avx2=None, omp_threads=2, run_solve=True, trace=True
    )
    baseline_res, baseline_backend = _run_worker(
        tmp_path, "baseline", disable_avx2="1", omp_threads=2, run_solve=True, trace=True
    )

    # Require the dispatch trace whenever runtime dispatch is configured enabled so
    # silent fallback or accidentally disabled dispatch cannot pass undetected.
    if _runtime_dispatch_expected():
        assert default_backend in ("avx2", "baseline"), (
            f"Expected dispatch trace when runtime dispatch is enabled, got {default_backend!r}"
        )
        assert baseline_backend == "baseline"

    if default_backend is not None:
        host_avx2 = _host_has_avx2_fma()
        if host_avx2 is True:
            assert default_backend == "avx2"
        elif host_avx2 is False:
            assert default_backend == "baseline"
        assert baseline_backend == "baseline"

    assert _rel_l2(default_res["y_apply"], baseline_res["y_apply"]) < 1e-13
    for field in ("imex_u", "imex_v", "imex_T", "imex_ps"):
        assert _rel_l2(default_res[field], baseline_res[field]) < 1e-10, field
    for field in ("steady_u", "steady_v", "steady_T", "steady_ps"):
        assert _rel_l2(default_res[field], baseline_res[field]) < 1e-8, field


@pytest.mark.parametrize("disable_avx2", [None, "1"])
def test_runtime_dispatch_thread_determinism(tmp_path: Path, disable_avx2: str | None) -> None:
    """1-thread and 4-thread runs agree on both default and OPENLBM_DISABLE_AVX2=1 paths."""
    tag = "baseline" if disable_avx2 == "1" else "default"
    r1, _ = _run_worker(tmp_path, f"{tag}_t1", disable_avx2=disable_avx2, omp_threads=1, run_solve=False)
    r4, _ = _run_worker(tmp_path, f"{tag}_t4", disable_avx2=disable_avx2, omp_threads=4, run_solve=False)

    assert _rel_l2(r1["y_apply"], r4["y_apply"]) < 1e-13
    for field in ("imex_u", "imex_v", "imex_T", "imex_ps"):
        assert _rel_l2(r1[field], r4[field]) < 1e-11, field


@pytest.mark.parametrize(
    ("env_val", "expect_disable"),
    [
        ("0", False),
        ("1", True),
        ("true", True),
        ("YES", True),
    ],
)
def test_runtime_dispatch_env_override_values(
    tmp_path: Path, env_val: str, expect_disable: bool
) -> None:
    """OPENLBM_DISABLE_AVX2 accepts 0/1/true/yes; 0 matches default and truthy values force baseline."""
    default_res, default_backend = _run_worker(
        tmp_path, "default", disable_avx2=None, omp_threads=1, run_solve=False, trace=True
    )
    got, backend = _run_worker(
        tmp_path, f"env_{env_val}", disable_avx2=env_val, omp_threads=1, run_solve=False, trace=True
    )

    if _runtime_dispatch_expected():
        assert default_backend in ("avx2", "baseline"), (
            f"Expected default dispatch trace when runtime dispatch is enabled, got {default_backend!r}"
        )
        assert backend in ("avx2", "baseline"), (
            f"Expected dispatch trace for OPENLBM_DISABLE_AVX2={env_val!r}, got {backend!r}"
        )

    if default_backend is not None or backend is not None:
        if expect_disable:
            assert backend == "baseline"
        else:
            assert backend == default_backend

    assert _rel_l2(got["y_apply"], default_res["y_apply"]) < 1e-13


def _check_qemu_baseline_control(qemu_bin: str, qemu_cpu: str) -> tuple[bool, str]:
    """Run baseline userspace controls (/bin/true and bare python) under qemu-x86_64."""
    for label, cmd in (
        ("/bin/true", [qemu_bin, "-cpu", qemu_cpu, "/bin/true"]),
        ("python -c 'import sys'", [qemu_bin, "-cpu", qemu_cpu, sys.executable, "-c", "import sys"]),
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            detail = (
                f"Baseline userspace control {label!r} failed under qemu-x86_64 -cpu {qemu_cpu} "
                f"(rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
            return False, detail
    return True, ""


@pytest.mark.parametrize(
    ("qemu_cpu", "expected_backend", "run_solve"),
    [
        ("Nehalem", "baseline", True),
        ("SandyBridge", "baseline", True),
        ("Haswell-noTSX,-popcnt", "baseline", False),
        ("Haswell-noTSX,-fma", "baseline", False),
        ("Haswell-noTSX", "avx2", True),
    ],
)
def test_runtime_dispatch_masked_cpu_execution(
    tmp_path: Path, qemu_cpu: str, expected_backend: str, run_solve: bool
) -> None:
    """Execute the default library (no disable env) on masked no-AVX, AVX1-only,
    independently masked feature-bit, and AVX2+FMA CPUs via qemu-x86_64."""
    if sys.platform != "linux" or platform.machine().lower() != "x86_64":
        pytest.skip("qemu-x86_64 masked CPU test requires Linux x86-64")
    require_qemu = _is_truthy_env("OPENLBM_REQUIRE_QEMU_DISPATCH") is True
    qemu_bin = shutil.which("qemu-x86_64")
    if qemu_bin is None:
        if require_qemu:
            pytest.fail("qemu-x86_64 not found (required because OPENLBM_REQUIRE_QEMU_DISPATCH=1)")
        pytest.skip("qemu-x86_64 not installed")

    ctrl_ok, ctrl_detail = _check_qemu_baseline_control(qemu_bin, qemu_cpu)
    if not ctrl_ok:
        if require_qemu:
            pytest.fail(f"{ctrl_detail}\n(required because OPENLBM_REQUIRE_QEMU_DISPATCH=1)")
        pytest.skip(ctrl_detail)

    dispatch_expected = _runtime_dispatch_expected()
    if expected_backend == "avx2" and not dispatch_expected:
        pytest.skip("Runtime AVX2 dispatch is not configured enabled in this build")

    safe_tag = qemu_cpu.replace(",", "_").replace("-", "_")
    ref, _ = _run_worker(tmp_path, f"ref_{safe_tag}", disable_avx2="1", omp_threads=1, run_solve=False)
    masked, backend = _run_worker(
        tmp_path,
        f"qemu_{safe_tag}",
        disable_avx2=None,
        omp_threads=1,
        run_solve=run_solve,
        trace=True,
        qemu_cpu=qemu_cpu,
    )
    if dispatch_expected:
        assert backend == expected_backend
    elif backend is not None:
        assert backend == expected_backend
    assert _rel_l2(masked["y_apply"], ref["y_apply"]) < 1e-13
    for field in ("imex_u", "imex_v", "imex_T", "imex_ps"):
        assert _rel_l2(masked[field], ref[field]) < 1e-10, field
