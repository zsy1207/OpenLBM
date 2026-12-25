"""Verification tests for benchmarks/results.json and README.md code examples."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path, PureWindowsPath

import pytest
from conftest import make_gill_heating, resolve_openlbm_cli
from openlbm import DryLBM, write_netcdf

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
RESULTS_JSON = BENCHMARKS_DIR / "results.json"
README_MD = REPO_ROOT / "README.md"


def _openlbm_cli_cmd() -> list[str]:
    cli = shutil.which("openlbm")
    return [cli] if cli else [sys.executable, "-m", "openlbm.cli"]


def test_benchmark_results_converged_and_meet_targets() -> None:
    """Verify benchmarks/results.json exists, converges strictly (<1e-8), and hits >=10x mem & >=100x speedup."""
    assert RESULTS_JSON.exists(), f"Missing benchmark results file: {RESULTS_JSON}"
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))

    # Every OpenLBM case must strictly converge (< 1e-8)
    cases = data.get("openlbm", [])
    case_names = {c["case"] for c in cases}
    required_cases = {
        "T21L20_rest",
        "T21L20_zonal_jet",
        "T21L20_3d",
        "T42L20_rest",
        "T42L20_zonal_jet",
        "T42L20_3d",
    }
    assert required_cases.issubset(case_names), f"Missing cases: {required_cases - case_names}"

    for c in cases:
        steady = c["steady"]
        assert steady["converged"] is True, f"Case {c['case']} did not converge"
        assert steady["rel_residual"] < 1e-8, (
            f"Case {c['case']} rel_residual={steady['rel_residual']} >= 1e-8"
        )
        assert c["integrate"]["converged"] is True, f"Case {c['case']} time integration failed"
        assert c["peak_rss_mib"] > c["handle_mem_mib"] > 0.0

    # Comparisons vs legacy ln_solver2.2 must meet >=10x memory reduction and >=100x speedup
    comps = data.get("comparisons", {})
    for name in required_cases:
        assert name in comps, f"Missing comparison entry for {name}"
        cmp_entry = comps[name]
        assert cmp_entry["converged_strict"] is True
        assert cmp_entry["rel_residual"] < 1e-8
        assert cmp_entry["meets_10x_mem"] is True
        assert cmp_entry["meets_100x_speed"] is True
        assert cmp_entry["memory_reduction_vs_rss"] >= 10.0, (
            f"{name} memory reduction vs RSS {cmp_entry['memory_reduction_vs_rss']:.2f}x < 10x"
        )
        assert cmp_entry["memory_reduction_vs_handle"] >= 10.0
        assert cmp_entry["speedup_vs_dgesv_only"] >= 100.0, (
            f"{name} speedup vs DGESV {cmp_entry['speedup_vs_dgesv_only']:.2f}x < 100x"
        )

    # Head-to-head dense check must converge and match DGESV tightly
    h2h = data.get("head_to_head_dense", {})
    assert h2h.get("openlbm_converged") is True
    assert h2h.get("openlbm_rel_residual", 1.0) < 1e-8
    assert h2h.get("solution_rel_diff", 1.0) < 1e-7
    assert h2h.get("speedup_vs_dense_total", 0.0) > 10.0

    # OpenMP thread scaling must show speedup > 1 and deterministic residual
    scaling = data.get("omp_scaling", [])
    assert len(scaling) >= 2
    residuals = [entry["steady_rel_residual"] for entry in scaling]
    assert all(entry["steady_converged"] is True for entry in scaling)
    assert max(residuals) - min(residuals) < 1e-12
    assert scaling[-1]["matvec_speedup"] > 2.0


def test_live_dense_reference() -> None:
    """The physical operator has a zero column for constant log-pressure."""
    _, driver = _import_benchmark_modules()
    result = driver._worker_head_to_head(5, 3, "zonal_jet")
    assert result["residual_norm"] == "unscaled"
    assert result["openlbm_converged"]
    assert result["openlbm_pinned_converged"]
    assert result["openlbm_pinned_rel_residual"] < 1e-10
    assert result["dgesv_rel_residual"] < 1e-10
    assert result["openlbm_rel_residual"] < 1e-10
    assert result["solution_rel_diff"] < 1e-7


@pytest.mark.parametrize("pi_damping", [0.0, 1e-6])
def test_live_3d_physical_and_pinned_residuals(pi_damping: float) -> None:
    _, driver = _import_benchmark_modules()
    result = driver.run_case_in_subprocess(
        "T7L5_3d",
        7,
        5,
        "3d",
        integrate_steps=2,
        omp_threads=1,
        pi_damping=pi_damping,
    )
    assert result["pi_damping"] == pi_damping
    steady = result["steady"]
    assert steady["residual_norm"] == "unscaled"
    assert steady["pinned_converged"] and steady["pinned_rel_residual"] < 1e-9
    assert result["integrate"]["converged"]
    if pi_damping == 0.0:
        assert not steady["converged"] and steady["rel_residual"] > 1e-8
    else:
        assert steady["converged"] and steady["rel_residual"] < 1e-9


def test_live_benchmark_rejects_unstable_integration() -> None:
    """Do not emit performance throughput for a divergent transient integration."""
    _, driver = _import_benchmark_modules()
    with pytest.raises(RuntimeError, match="refusing to report throughput"):
        driver.run_case_in_subprocess(
            "T7L5_unstable",
            7,
            5,
            "zonal_jet",
            integrate_steps=100,
            integrate_dt=864000.0,
            omp_threads=1,
        )


@pytest.mark.parametrize("phase", ["production", "scaling"])
@pytest.mark.parametrize("failure", ["steady", "residual", "integration", "throughput"])
def test_full_benchmark_rejects_invalid_cases_before_writing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, phase: str, failure: str
) -> None:
    """A failed worker must not replace a previous report or enter speed comparisons."""
    _, driver = _import_benchmark_modules()
    monkeypatch.setattr(driver, "collect_host_info", lambda: {"cpu_count": 1})
    monkeypatch.setattr(
        driver, "run_dense_lu_probe", lambda **_: [types.SimpleNamespace(gflops=1.0)]
    )

    def fake_head_to_head(cmd, **_):
        assert "--worker-h2h" in cmd, "Invalid case must fail before I/O benchmarking"
        return {
            "openlbm_converged": True,
            "openlbm_rel_residual": 1e-11,
            "dgesv_rel_residual": 1e-12,
            "solution_rel_diff": 1e-10,
        }

    def fake_case(*args, **kwargs):
        result = {
            "case": args[0] if args else kwargs["case_name"],
            "steady": {
                "converged": True,
                "rel_residual": 1e-11,
                "wall_sec": 1.0,
                "residual_norm": "unscaled",
            },
            "integrate": {"converged": True, "ms_per_step": 1.0, "sim_days_per_sec": 1.0},
            "matvec_ms": 1.0,
        }
        if phase == ("scaling" if "omp_threads" in kwargs else "production"):
            if failure == "steady":
                result["steady"]["converged"] = False
            elif failure == "residual":
                result["steady"]["rel_residual"] = float("nan")
            elif failure == "integration":
                result["integrate"]["converged"] = False
            else:
                result["integrate"]["sim_days_per_sec"] = float("inf")
        return result

    monkeypatch.setattr(driver, "_run_subprocess_json", fake_head_to_head)
    monkeypatch.setattr(driver, "run_case_in_subprocess", fake_case)
    output = tmp_path / "benchmark.json"
    output.write_text("previous measured report", encoding="utf-8")
    expected_error = (
        "physical steady convergence"
        if failure in ("steady", "residual")
        else "refusing to report throughput"
    )
    with pytest.raises(RuntimeError, match=expected_error):
        driver.run_full_benchmark(output)
    assert output.read_text(encoding="utf-8") == "previous measured report"


def _strip_grib_blocks(code: str) -> str:
    """Remove GRIB2-specific calls/blocks from a README Python snippet."""
    lines = code.splitlines()
    out: list[str] = []
    skip_indent: int | None = None
    for line in lines:
        stripped = line.lstrip()
        indent = len(line) - len(stripped)
        if skip_indent is not None:
            if stripped == "" or indent > skip_indent:
                continue
            skip_indent = None
        if stripped.startswith("with ") and "from_grib(" in stripped:
            skip_indent = indent
            continue
        if any(tok in stripped for tok in (".to_grib(", "write_grib(", "read_grib(")):
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def test_readme_python_and_cli_snippets_run() -> None:
    """Extract Python code blocks from README.md and run non-GRIB checks cleanly outside the repo without PYTHONPATH."""
    assert README_MD.exists(), f"Missing README.md: {README_MD}"
    text = README_MD.read_text(encoding="utf-8")

    py_blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    assert len(py_blocks) >= 2, f"Expected >=2 Python snippets in README.md, found {len(py_blocks)}"

    cli = resolve_openlbm_cli()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_posix = Path(tmpdir).as_posix()
        for idx, code in enumerate(py_blocks):
            # Redirect /tmp output paths inside the snippet into tmpdir for cleanliness
            patched = _strip_grib_blocks(code).replace("/tmp/", f"{tmpdir_posix}/")
            proc = subprocess.run(
                [sys.executable, "-c", patched],
                check=False,
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, (
                f"README Python snippet #{idx + 1} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

        # Also test the README CLI commands end-to-end
        proc_info = subprocess.run(
            [*cli, "info", "-T", "42", "-L", "20"],
            check=False,
            cwd=tmpdir,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc_info.returncode == 0, f"README `openlbm info` failed: {proc_info.stderr}"
        assert "T42L20" in proc_info.stdout

        # Test `openlbm solve` and `openlbm integrate` as documented in README
        forcing_nc = Path(tmpdir) / "forcing.nc"
        resp_nc = Path(tmpdir) / "response.nc"
        trans_nc = Path(tmpdir) / "transient.nc"
        with DryLBM(21, 20) as m:
            Q = make_gill_heating(m.lat, m.lon, m.sigma)
            write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=m.sigma, lat=m.lat, lon=m.lon)

        for cmd in (
            [
                *cli,
                "solve",
                "-T",
                "21",
                "-L",
                "20",
                "--forcing",
                str(forcing_nc),
                "--output",
                str(resp_nc),
                "--tol",
                "1e-9",
                "--restart",
                "60",
            ],
            [
                *cli,
                "integrate",
                "-T",
                "21",
                "-L",
                "20",
                "--forcing",
                str(forcing_nc),
                "--output",
                str(trans_nc),
                "--dt",
                "1800",
                "--nsteps",
                "20",
            ],
        ):
            p = subprocess.run(
                cmd, check=False, cwd=tmpdir, env=env, capture_output=True, text=True
            )
            assert p.returncode == 0, f"README CLI command {cmd} failed:\n{p.stdout}\n{p.stderr}"
        assert resp_nc.exists() and trans_nc.exists()


@pytest.mark.grib
def test_readme_grib2_snippets_and_cli_convert_run() -> None:
    """Verify full README Python snippets (including GRIB2 I/O) and `openlbm convert` to GRIB2."""
    assert README_MD.exists(), f"Missing README.md: {README_MD}"
    text = README_MD.read_text(encoding="utf-8")

    py_blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    assert len(py_blocks) >= 2, f"Expected >=2 Python snippets in README.md, found {len(py_blocks)}"

    cli = resolve_openlbm_cli()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_posix = Path(tmpdir).as_posix()
        for idx, code in enumerate(py_blocks):
            patched = code.replace("/tmp/", f"{tmpdir_posix}/")
            proc = subprocess.run(
                [sys.executable, "-c", patched],
                check=False,
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, (
                f"README Python snippet #{idx + 1} (with GRIB2) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

        resp_nc = Path(tmpdir) / "openlbm_response.nc"
        resp_grb = Path(tmpdir) / "converted_response.grib2"
        assert resp_nc.exists(), "Expected README snippet #1 to produce openlbm_response.nc"
        cmd = [*cli, "convert", str(resp_nc), str(resp_grb)]
        p = subprocess.run(cmd, check=False, cwd=tmpdir, env=env, capture_output=True, text=True)
        assert p.returncode == 0, f"README CLI command {cmd} failed:\n{p.stdout}\n{p.stderr}"
        assert resp_grb.exists() and resp_grb.stat().st_size > 0


def _import_benchmark_modules():
    if str(BENCHMARKS_DIR) not in sys.path:
        sys.path.insert(0, str(BENCHMARKS_DIR))
    import benchmark_openlbm
    import legacy_baseline

    return legacy_baseline, benchmark_openlbm


def test_openlbm_cli_cmd_fallback_and_windows_path_escaping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/local/bin/openlbm")
    assert _openlbm_cli_cmd() == ["/usr/local/bin/openlbm"]

    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert _openlbm_cli_cmd() == [sys.executable, "-m", "openlbm.cli"]

    win_dir = PureWindowsPath(r"C:\Users\Test User\temp")
    patched = "out = '/tmp/result.nc'".replace("/tmp/", f"{win_dir.as_posix()}/")
    ns: dict[str, str] = {}
    exec(patched, ns)
    assert ns["out"] == "C:/Users/Test User/temp/result.nc"

    win_forcing = PureWindowsPath(r"C:\Users\Test User\temp\forcing.nc")
    expr = f"p = {str(win_forcing)!r}"
    exec(expr, ns)
    assert ns["p"] == r"C:\Users\Test User\temp\forcing.nc"


def test_get_peak_rss_mb_cross_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    legacy_baseline, _ = _import_benchmark_modules()

    # 1. Linux /proc/self/status VmHWM
    monkeypatch.setattr(legacy_baseline.sys, "platform", "linux")
    monkeypatch.setattr(
        "builtins.open",
        lambda *args, **kwargs: io.StringIO("Name:\tpython\nVmHWM:\t20480 kB\n"),
    )
    assert legacy_baseline.get_peak_rss_mb() == pytest.approx(20.0)

    # 2. Linux /proc/self/status OSError fallback to resource.getrusage (KiB -> MiB)
    def _raise_oserror(*args, **kwargs):
        raise OSError("no proc")

    fake_resource = types.SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda who: types.SimpleNamespace(ru_maxrss=30720),
    )
    monkeypatch.setattr("builtins.open", _raise_oserror)
    monkeypatch.setattr(legacy_baseline, "resource", fake_resource)
    assert legacy_baseline.get_peak_rss_mb() == pytest.approx(30.0)

    # 3. macOS resource.getrusage (bytes -> MiB)
    monkeypatch.setattr(legacy_baseline.sys, "platform", "darwin")
    fake_resource_mac = types.SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda who: types.SimpleNamespace(ru_maxrss=16 * 1024 * 1024),
    )
    monkeypatch.setattr(legacy_baseline, "resource", fake_resource_mac)
    assert legacy_baseline.get_peak_rss_mb() == pytest.approx(16.0)

    # 4. POSIX without resource module -> 0.0
    monkeypatch.setattr(legacy_baseline, "resource", None)
    assert legacy_baseline.get_peak_rss_mb() == 0.0

    # 5. Windows GetProcessMemoryInfo success
    monkeypatch.setattr(legacy_baseline.sys, "platform", "win32")

    seen_counters_types: list[type] = []
    windll_calls: list[tuple[str, bool]] = []

    def _fake_get_current_process():
        return 1234

    def _fake_get_process_memory_info(handle, counters_ptr, cb):
        counters = counters_ptr._obj
        seen_counters_types.append(type(counters))
        assert handle == 1234
        assert cb == ctypes.sizeof(counters)
        counters.PeakWorkingSetSize = 64 * 1024 * 1024
        return 1

    def _fake_windll(name: str, *, use_last_error: bool = False):
        windll_calls.append((name, use_last_error))
        if name == "kernel32":
            return types.SimpleNamespace(GetCurrentProcess=_fake_get_current_process)
        if name == "psapi":
            return types.SimpleNamespace(GetProcessMemoryInfo=_fake_get_process_memory_info)
        raise AssertionError(f"Unexpected WinDLL request: {name}")

    monkeypatch.setattr(legacy_baseline.ctypes, "WinDLL", _fake_windll, raising=False)
    assert legacy_baseline.get_peak_rss_mb() == pytest.approx(64.0)
    assert windll_calls == [("kernel32", True), ("psapi", True)]
    assert _fake_get_current_process.argtypes == []
    assert _fake_get_current_process.restype is ctypes.wintypes.HANDLE
    assert len(seen_counters_types) == 1
    assert _fake_get_process_memory_info.argtypes == [
        ctypes.wintypes.HANDLE,
        ctypes.POINTER(seen_counters_types[0]),
        ctypes.wintypes.DWORD,
    ]
    assert _fake_get_process_memory_info.restype is ctypes.wintypes.BOOL

    # 6. Windows GetProcessMemoryInfo returning 0 -> 0.0
    fail_windll_calls: list[tuple[str, bool]] = []
    fail_counters_types: list[type] = []

    def _fake_get_current_process_fail():
        return 1234

    def _fake_get_process_memory_info_fail(handle, counters_ptr, cb):
        fail_counters_types.append(type(counters_ptr._obj))
        return 0

    def _fake_windll_fail(name: str, *, use_last_error: bool = False):
        fail_windll_calls.append((name, use_last_error))
        if name == "kernel32":
            return types.SimpleNamespace(GetCurrentProcess=_fake_get_current_process_fail)
        if name == "psapi":
            return types.SimpleNamespace(GetProcessMemoryInfo=_fake_get_process_memory_info_fail)
        raise AssertionError(f"Unexpected WinDLL request: {name}")

    monkeypatch.setattr(legacy_baseline.ctypes, "WinDLL", _fake_windll_fail, raising=False)
    assert legacy_baseline.get_peak_rss_mb() == 0.0
    assert fail_windll_calls == [("kernel32", True), ("psapi", True)]
    assert _fake_get_current_process_fail.argtypes == []
    assert _fake_get_current_process_fail.restype is ctypes.wintypes.HANDLE
    assert len(fail_counters_types) == 1
    assert _fake_get_process_memory_info_fail.argtypes == [
        ctypes.wintypes.HANDLE,
        ctypes.POINTER(fail_counters_types[0]),
        ctypes.wintypes.DWORD,
    ]
    assert _fake_get_process_memory_info_fail.restype is ctypes.wintypes.BOOL

    # 7. Absent ctypes.WinDLL -> 0.0 without AttributeError
    monkeypatch.delattr(legacy_baseline.ctypes, "WinDLL", raising=False)
    assert legacy_baseline.get_peak_rss_mb() == 0.0


def test_collect_host_info_cross_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    _, benchmark_openlbm = _import_benchmark_modules()

    # 1. Linux with lscpu and /proc/meminfo
    monkeypatch.setattr(benchmark_openlbm.sys, "platform", "linux")
    monkeypatch.setattr(benchmark_openlbm.shutil, "which", lambda name: "/usr/bin/lscpu")
    monkeypatch.setattr(
        benchmark_openlbm.subprocess,
        "check_output",
        lambda cmd, **kwargs: "Architecture: x86_64\nModel name: Test Xeon CPU\n",
    )
    monkeypatch.setattr(
        "builtins.open",
        lambda *args, **kwargs: io.StringIO("MemTotal:       16777216 kB\n"),
    )
    info = benchmark_openlbm.collect_host_info()
    assert info["cpu_model"] == "Test Xeon CPU"
    assert info["mem_total_gib"] == pytest.approx(16.0)

    # 2. Missing lscpu -> falls back to platform.processor() / platform.machine() without spawning subprocess
    def _unexpected_subprocess(*args, **kwargs):
        raise AssertionError("lscpu should not be invoked when unavailable")

    monkeypatch.setattr(benchmark_openlbm.shutil, "which", lambda name: None)
    monkeypatch.setattr(benchmark_openlbm.subprocess, "check_output", _unexpected_subprocess)
    monkeypatch.setattr(benchmark_openlbm.platform, "processor", lambda: "")
    monkeypatch.setattr(benchmark_openlbm.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(benchmark_openlbm.sys, "platform", "win32")

    # 3. Windows GlobalMemoryStatusEx success
    seen_status_types: list[type] = []
    windll_calls: list[tuple[str, bool]] = []

    def _fake_global_mem_status(status_ptr):
        status = status_ptr._obj
        seen_status_types.append(type(status))
        assert status.dwLength == ctypes.sizeof(status)
        status.ullTotalPhys = 32 * (1024**3)
        return 1

    def _fake_windll(name: str, *, use_last_error: bool = False):
        windll_calls.append((name, use_last_error))
        assert name == "kernel32"
        return types.SimpleNamespace(GlobalMemoryStatusEx=_fake_global_mem_status)

    monkeypatch.setattr(benchmark_openlbm.ctypes, "WinDLL", _fake_windll, raising=False)
    monkeypatch.delattr(benchmark_openlbm.os, "sysconf", raising=False)
    info_win = benchmark_openlbm.collect_host_info()
    assert info_win["cpu_model"] == "AMD64"
    assert info_win["mem_total_gib"] == pytest.approx(32.0)
    assert windll_calls == [("kernel32", True)]
    assert len(seen_status_types) == 1
    assert _fake_global_mem_status.argtypes == [ctypes.POINTER(seen_status_types[0])]
    assert _fake_global_mem_status.restype is ctypes.wintypes.BOOL

    # 4. Windows GlobalMemoryStatusEx returning 0 -> 0.0
    fail_windll_calls: list[tuple[str, bool]] = []
    fail_status_types: list[type] = []

    def _fake_global_mem_status_fail(status_ptr):
        fail_status_types.append(type(status_ptr._obj))
        return 0

    def _fake_windll_fail(name: str, *, use_last_error: bool = False):
        fail_windll_calls.append((name, use_last_error))
        assert name == "kernel32"
        return types.SimpleNamespace(GlobalMemoryStatusEx=_fake_global_mem_status_fail)

    monkeypatch.setattr(benchmark_openlbm.ctypes, "WinDLL", _fake_windll_fail, raising=False)
    info_win_fail = benchmark_openlbm.collect_host_info()
    assert info_win_fail["mem_total_gib"] == 0.0
    assert fail_windll_calls == [("kernel32", True)]
    assert len(fail_status_types) == 1
    assert _fake_global_mem_status_fail.argtypes == [ctypes.POINTER(fail_status_types[0])]
    assert _fake_global_mem_status_fail.restype is ctypes.wintypes.BOOL

    # 5. Absent ctypes.WinDLL -> 0.0 without AttributeError
    monkeypatch.delattr(benchmark_openlbm.ctypes, "WinDLL", raising=False)
    info_win_no_windll = benchmark_openlbm.collect_host_info()
    assert info_win_no_windll["mem_total_gib"] == 0.0

    # 6. All queries failing on Linux -> 0.0
    monkeypatch.setattr(benchmark_openlbm.sys, "platform", "linux")
    monkeypatch.setattr(
        "builtins.open", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("no meminfo"))
    )
    info_fail = benchmark_openlbm.collect_host_info()
    assert info_fail["mem_total_gib"] == 0.0


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only live Win32 memory helper check")
def test_windows_memory_helpers_live() -> None:
    legacy_baseline, benchmark_openlbm = _import_benchmark_modules()
    assert legacy_baseline.get_peak_rss_mb() > 0.0
    assert benchmark_openlbm._get_windows_total_memory_gib() > 0.0
