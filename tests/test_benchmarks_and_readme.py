"""Verification tests for benchmarks/results.json and README.md code examples."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import types
import warnings
from pathlib import Path, PureWindowsPath

import conftest
import numpy as np
import openlbm
import pytest
import xarray as xr
from conftest import resolve_openlbm_cli
from openlbm import DryLBM

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
DOCS_DIR = REPO_ROOT / "docs"
EXAMPLES_DIR = REPO_ROOT / "examples"
RESULTS_JSON = BENCHMARKS_DIR / "results.json"
README_MD = REPO_ROOT / "README.md"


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


_ADDITIONAL_CLI_FLAGS = frozenset({"--vertical-scheme", "--precond-max-bytes", "--pi-damping"})


def _extract_readme_bash_commands(readme_text: str, heading: str) -> list[list[str]]:
    """Extract and tokenize commands verbatim from a fenced bash block under ``heading``."""
    match = re.search(
        rf"^{re.escape(heading)}\s*\n.*?```bash\n(.*?)```",
        readme_text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert match is not None, f"Missing fenced bash block under {heading!r} in README.md"
    bash_block = match.group(1)
    assert "/tmp/" not in bash_block, (
        f"README {heading!r} snippet must not hardcode POSIX-only '/tmp/' paths"
    )

    logical_lines: list[str] = []
    current = ""
    for raw_line in bash_block.replace("\r\n", "\n").splitlines():
        line = raw_line.strip()
        if not current:
            if not line or line.startswith("#"):
                continue
        if line.endswith("\\"):
            current += line[:-1].rstrip() + " "
        else:
            current += line
            logical_lines.append(current.strip())
            current = ""
    assert not current, f"Unterminated line continuation in README {heading!r} block: {current!r}"

    commands = [shlex.split(line) for line in logical_lines if line]
    assert commands, f"No CLI commands found in README {heading!r} bash block"
    return commands


def _extract_readme_cli_commands(readme_text: str) -> list[list[str]]:
    """Extract commands from ``## Command-Line Interface`` and keep advanced flags in the separate example."""
    commands = _extract_readme_bash_commands(readme_text, "## Command-Line Interface")
    for tokens in commands:
        disallowed = _ADDITIONAL_CLI_FLAGS.intersection(tokens)
        assert not disallowed, (
            f"Primary README CLI block must remain introductory; "
            f"found advanced-example flags {sorted(disallowed)} in {tokens!r}"
        )
    return commands


def _extract_readme_additional_cli_commands(readme_text: str) -> list[list[str]]:
    """Extract commands from ``### Additional CLI Options``."""
    commands = _extract_readme_bash_commands(readme_text, "### Additional CLI Options")
    flags = {token for tokens in commands for token in tokens}
    assert _ADDITIONAL_CLI_FLAGS <= flags, "Additional CLI example lost advanced flag coverage"
    return commands


def _is_grib_cli_command(tokens: list[str]) -> bool:
    """Return True if a parsed README CLI command writes or reads a GRIB2 file."""
    return (
        len(tokens) >= 2
        and tokens[0] == "openlbm"
        and tokens[1] == "convert"
        and any(arg.lower().endswith((".grib", ".grib2", ".grb")) for arg in tokens[2:])
    )


def _run_readme_cli_commands(
    commands: list[list[str]],
    *,
    cli: list[str],
    cwd: str | Path,
    env: dict[str, str],
    include_grib: bool,
    additional_commands: list[list[str]] | None = None,
) -> None:
    """Execute parsed README CLI commands verbatim in an isolated working directory."""
    ran_basic_state_solve = False
    ran_grib_convert = False
    for tokens in commands:
        if _is_grib_cli_command(tokens):
            if not include_grib:
                continue
            ran_grib_convert = True

        if tokens[0] == "openlbm":
            cmd = [*cli, *tokens[1:]]
        elif tokens[0] in ("python", "python3"):
            cmd = [sys.executable, *tokens[1:]]
        else:
            raise AssertionError(f"Unexpected executable in README CLI block: {tokens!r}")

        if "--basic-state" in tokens and "basic_state.nc" in tokens:
            ran_basic_state_solve = True

        proc = subprocess.run(
            cmd,
            check=False,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, (
            f"README CLI command {tokens!r} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        if tokens[:2] == ["openlbm", "info"]:
            assert "T42L20" in proc.stdout

    assert ran_basic_state_solve, (
        "README Command-Line Interface bash block must include a '--basic-state basic_state.nc' command"
    )
    cwd_path = Path(cwd)
    assert (cwd_path / "forcing.nc").exists()
    assert (cwd_path / "basic_state.nc").exists()
    assert (cwd_path / "response.nc").exists()
    assert (cwd_path / "transient.nc").exists()
    if include_grib:
        assert ran_grib_convert, (
            "README Command-Line Interface bash block must include a GRIB2 'openlbm convert' command"
        )
        resp_grb = cwd_path / "response.grib2"
        assert resp_grb.exists() and resp_grb.stat().st_size > 0

    for tokens in additional_commands or ():
        if tokens[0] == "openlbm":
            cmd = [*cli, *tokens[1:]]
        elif tokens[0] in ("python", "python3"):
            cmd = [sys.executable, *tokens[1:]]
        else:
            raise AssertionError(
                f"Unexpected executable in README additional CLI block: {tokens!r}"
            )
        proc = subprocess.run(
            cmd,
            check=False,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, (
            f"README additional CLI command {tokens!r} failed:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def test_readme_python_and_cli_snippets_run() -> None:
    """Extract Python blocks and CLI bash blocks from README.md and run cleanly outside the repo without PYTHONPATH."""
    assert README_MD.exists(), f"Missing README.md: {README_MD}"
    text = README_MD.read_text(encoding="utf-8")

    py_blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    assert len(py_blocks) >= 2, f"Expected >=2 Python snippets in README.md, found {len(py_blocks)}"
    cli_commands = _extract_readme_cli_commands(text)
    additional_cli_commands = _extract_readme_additional_cli_commands(text)

    cli = resolve_openlbm_cli()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    with tempfile.TemporaryDirectory() as py_tmpdir:
        for idx, code in enumerate(py_blocks):
            assert "/tmp/" not in code, (
                f"README Python snippet #{idx + 1} must not hardcode POSIX-only '/tmp/' paths"
            )
            proc = subprocess.run(
                [sys.executable, "-c", _strip_grib_blocks(code)],
                check=False,
                cwd=py_tmpdir,
                env=env,
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, (
                f"README Python snippet #{idx + 1} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
            assert "Input metadata is missing" not in proc.stderr, (
                f"README Python snippet #{idx + 1} emitted unexpected legacy fallback warning:\n{proc.stderr}"
            )

    # Run the README Command-Line Interface and additional CLI blocks verbatim in a separate empty directory
    with tempfile.TemporaryDirectory() as cli_tmpdir:
        _run_readme_cli_commands(
            cli_commands,
            cli=cli,
            cwd=cli_tmpdir,
            env=env,
            include_grib=conftest.has_eccodes(),
            additional_commands=additional_cli_commands,
        )


# Explicit allowlist for low-level ctypes/C ABI wrappers and package metadata
# exported in openlbm.__all__ that do not require dedicated narrative docs.
_UNDOCUMENTED_PUBLIC_EXPORTS_ALLOWLIST = frozenset(
    {
        "__version__",
        "find_library",
        "OpenLBMSolveInfo",
        "OpenLBMSolveInfoEx",
        "OpenLBMResidualDiagnostics",
    }
)

# Explicit allowlist for low-level spectral transform / internal helper methods
# on DryLBM that are not required to appear in top-level user guides.
_UNDOCUMENTED_DRYLBM_METHODS_ALLOWLIST = frozenset(
    {
        "basic_state_revision",
        "compute_residual_diagnostics",
        "get_damping_profiles",
        "grid_to_spec_2d",
        "grid_to_spec_3d",
        "orient_fields",
        "spec_to_grid_2d",
        "spec_to_grid_3d",
        "state_spec_to_grid",
        "truncate_basic_state",
        "uv_to_vordiv",
        "vordiv_to_uv",
    }
)


def test_public_api_documentation_coverage() -> None:
    """Fail if any non-exempt openlbm.__all__ export or DryLBM public method is undocumented."""
    assert README_MD.exists(), f"Missing README.md: {README_MD}"
    assert DOCS_DIR.is_dir(), f"Missing docs directory: {DOCS_DIR}"

    doc_files = [README_MD, *sorted(DOCS_DIR.glob("*.md"))]
    docs_corpus = "\n".join(path.read_text(encoding="utf-8") for path in doc_files)

    exported = set(openlbm.__all__)
    stale_exports = _UNDOCUMENTED_PUBLIC_EXPORTS_ALLOWLIST - exported
    assert not stale_exports, (
        f"Stale entries in _UNDOCUMENTED_PUBLIC_EXPORTS_ALLOWLIST not in openlbm.__all__: "
        f"{sorted(stale_exports)}"
    )

    missing_exports = [
        sym
        for sym in openlbm.__all__
        if sym not in _UNDOCUMENTED_PUBLIC_EXPORTS_ALLOWLIST
        and not re.search(rf"\b{re.escape(sym)}\b", docs_corpus)
    ]
    assert not missing_exports, (
        "Public symbols exported in openlbm.__all__ have zero mentions in README.md or docs/: "
        f"{missing_exports}. Document them in README.md or docs/ (or allowlist low-level C ABI symbols)."
    )

    drylbm_public = {
        name
        for name, obj in vars(DryLBM).items()
        if not name.startswith("_")
        and (callable(obj) or isinstance(obj, (property, classmethod, staticmethod)))
    }
    stale_methods = _UNDOCUMENTED_DRYLBM_METHODS_ALLOWLIST - drylbm_public
    assert not stale_methods, (
        f"Stale entries in _UNDOCUMENTED_DRYLBM_METHODS_ALLOWLIST not on DryLBM: "
        f"{sorted(stale_methods)}"
    )

    missing_methods = [
        name
        for name in sorted(drylbm_public - _UNDOCUMENTED_DRYLBM_METHODS_ALLOWLIST)
        if not re.search(rf"\b{re.escape(name)}\b", docs_corpus)
    ]
    assert not missing_methods, (
        "Public DryLBM methods/properties have zero mentions in README.md or docs/: "
        f"{missing_methods}. Document them in README.md or docs/ (or allowlist low-level helpers)."
    )


def test_matsuno_gill_quickstart_script(tmp_path: Path) -> None:
    """Run examples/matsuno_gill_quickstart.py and verify outputs reload cleanly."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    forcing_nc = tmp_path / "forcing.nc"
    basic_nc = tmp_path / "basic_state.nc"
    response_nc = tmp_path / "response.nc"

    proc = subprocess.run(
        [
            sys.executable,
            str(EXAMPLES_DIR / "matsuno_gill_quickstart.py"),
            "--write-forcing",
            str(forcing_nc),
            "--write-basic-state",
            str(basic_nc),
            "--write-response",
            str(response_nc),
        ],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"Quickstart failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "Steady solve: converged=True" in proc.stdout
    assert "Transient integration: converged=True" in proc.stdout
    assert forcing_nc.exists() and basic_nc.exists() and response_nc.exists()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with DryLBM.from_netcdf(basic_nc) as model:
            assert (model.truncation, model.nlev) == (21, 20)
            forcing = model.read_forcing(forcing_nc)
            assert forcing["forcing_T"].shape == (20, 32, 64)
    assert not caught, (
        f"Unexpected warnings reloading quickstart basic state: {[str(w.message) for w in caught]}"
    )


def test_prepare_reanalysis_basic_state_demo_and_anchor_guard(tmp_path: Path) -> None:
    """Verify --demo prepares a valid DryLBM basic state and --no-surface-anchors rejects underground bridging."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    script = EXAMPLES_DIR / "prepare_reanalysis_basic_state.py"
    out_nc = tmp_path / "demo_basic.nc"

    proc_ok = subprocess.run(
        [sys.executable, str(script), "--demo", "--output", str(out_nc)],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_ok.returncode == 0, (
        f"prepare_reanalysis_basic_state.py --demo failed:\nSTDOUT:\n{proc_ok.stdout}\nSTDERR:\n{proc_ok.stderr}"
    )
    assert "Near-surface anchor coverage:" in proc_ok.stdout
    assert "DryLBM.from_netcdf verified: T21L20" in proc_ok.stdout
    assert out_nc.exists()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with DryLBM.from_netcdf(out_nc, spectral_truncate=True) as model:
            assert (model.truncation, model.nlev, model.nlat, model.nlon) == (21, 20, 32, 64)
            bs = model.get_basic_state()
            assert all(np.isfinite(arr).all() for arr in bs.values())
    assert not caught, (
        f"Unexpected warnings reloading prepared basic state: {[str(w.message) for w in caught]}"
    )

    proc_no_anchor = subprocess.run(
        [sys.executable, str(script), "--demo", "--no-surface-anchors"],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_no_anchor.returncode != 0
    combined = proc_no_anchor.stdout + proc_no_anchor.stderr
    assert "unsupported masked points" in combined
    assert "--use-surface-anchors" in combined


def test_prepare_reanalysis_basic_state_netcdf_inputs_and_errors(tmp_path: Path) -> None:
    """Verify unit/axis handling on NetCDF inputs and explicit errors for missing ps, MSLP, and top extrapolation."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    script = EXAMPLES_DIR / "prepare_reanalysis_basic_state.py"

    plev_hpa = np.array(
        [
            1000.0,
            975.0,
            950.0,
            925.0,
            900.0,
            850.0,
            700.0,
            500.0,
            300.0,
            200.0,
            100.0,
            50.0,
            20.0,
            10.0,
            5.0,
            1.0,
        ],
        dtype=np.float64,
    )
    lat = np.linspace(90.0, -90.0, 37, dtype=np.float64)
    lon = np.linspace(-180.0, 180.0, 72, endpoint=False, dtype=np.float64)
    shape_3d = (1, plev_hpa.size, lat.size, lon.size)
    shape_2d = (1, lat.size, lon.size)

    u = np.full(shape_3d, 5.0, dtype=np.float64)
    v = np.zeros(shape_3d, dtype=np.float64)
    t_c = np.full(shape_3d, 10.0, dtype=np.float64)
    ps_hpa = np.full(shape_2d, 1013.25, dtype=np.float64)
    t2m_c = np.full(shape_2d, 15.0, dtype=np.float64)
    u10 = np.full(shape_2d, 2.0, dtype=np.float64)
    v10 = np.zeros(shape_2d, dtype=np.float64)

    pl_nc = tmp_path / "pl.nc"
    sfc_nc = tmp_path / "sfc.nc"
    mslp_nc = tmp_path / "mslp.nc"
    low_top_nc = tmp_path / "low_top.nc"
    out_nc = tmp_path / "prepared.nc"

    ds_pl = xr.Dataset(
        data_vars={
            "uwnd": (("time", "level", "lat", "lon"), u, {"units": "m/s"}),
            "vwnd": (("time", "level", "lat", "lon"), v, {"units": "m/s"}),
            "air": (("time", "level", "lat", "lon"), t_c, {"units": "degC"}),
        },
        coords={
            "time": ("time", [0]),
            "level": ("level", plev_hpa, {"units": "hPa"}),
            "lat": ("lat", lat, {"units": "degrees_north"}),
            "lon": ("lon", lon, {"units": "degrees_east"}),
        },
    )
    ds_pl.to_netcdf(pl_nc)

    ds_sfc = xr.Dataset(
        data_vars={
            "sp": (("time", "lat", "lon"), ps_hpa, {"units": "hPa"}),
            "t2m": (("time", "lat", "lon"), t2m_c, {"units": "degC"}),
            "u10": (("time", "lat", "lon"), u10, {"units": "m s-1"}),
            "v10": (("time", "lat", "lon"), v10, {"units": "m s-1"}),
        },
        coords={"time": ("time", [0]), "lat": ("lat", lat), "lon": ("lon", lon)},
    )
    ds_sfc.to_netcdf(sfc_nc)

    # 1. Valid separate pressure-level + surface files (hPa, degC, singleton time, [-180, 180) lon)
    p_valid = subprocess.run(
        [
            sys.executable,
            str(script),
            "--input",
            str(pl_nc),
            "--ps-file",
            str(sfc_nc),
            "--surface-file",
            str(sfc_nc),
            "--use-surface-anchors",
            "-T",
            "7",
            "-L",
            "5",
            "--verify",
            "--output",
            str(out_nc),
        ],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert p_valid.returncode == 0, f"Valid NetCDF prep failed:\n{p_valid.stdout}\n{p_valid.stderr}"
    with DryLBM.from_netcdf(out_nc, spectral_truncate=True) as model:
        bs = model.get_basic_state()
        assert np.allclose(bs["ps"], 101325.0, rtol=1e-6)
        assert np.allclose(bs["T"], 283.15, atol=5.5)

    # 2. Missing true surface pressure -> clear error
    p_no_ps = subprocess.run(
        [
            sys.executable,
            str(script),
            "--input",
            str(pl_nc),
            "-T",
            "7",
            "-L",
            "5",
            "--output",
            str(out_nc),
        ],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert p_no_ps.returncode != 0
    assert "True surface pressure" in (p_no_ps.stdout + p_no_ps.stderr)

    # 3. Mean sea-level pressure only -> rejected
    ds_mslp = xr.Dataset(
        data_vars={
            "msl": (
                ("lat", "lon"),
                ps_hpa[0] * 100.0,
                {"units": "Pa", "standard_name": "air_pressure_at_mean_sea_level"},
            ),
        },
        coords={"lat": ("lat", lat), "lon": ("lon", lon)},
    )
    ds_mslp.to_netcdf(mslp_nc)
    p_mslp = subprocess.run(
        [
            sys.executable,
            str(script),
            "--input",
            str(pl_nc),
            "--ps-file",
            str(mslp_nc),
            "-T",
            "7",
            "-L",
            "5",
            "--output",
            str(out_nc),
        ],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert p_mslp.returncode != 0
    assert "mean sea-level pressure" in (p_mslp.stdout + p_mslp.stderr).lower()

    # 4. Top extrapolation disallowed (highest input level 200 hPa < model top pressure ~8 hPa at L20)
    ds_low_top = ds_pl.sel(level=ds_pl.level >= 200.0)
    ds_low_top.to_netcdf(low_top_nc)
    p_top = subprocess.run(
        [
            sys.executable,
            str(script),
            "--input",
            str(low_top_nc),
            "--ps-file",
            str(sfc_nc),
            "--surface-file",
            str(sfc_nc),
            "--use-surface-anchors",
            "-T",
            "7",
            "-L",
            "20",
            "--output",
            str(out_nc),
        ],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert p_top.returncode != 0
    assert "top extrapolation is disallowed" in (p_top.stdout + p_top.stderr).lower()


def _import_prepare_reanalysis_module():
    if str(EXAMPLES_DIR) not in sys.path:
        sys.path.insert(0, str(EXAMPLES_DIR))
    import prepare_reanalysis_basic_state

    return prepare_reanalysis_basic_state


def test_prepare_reanalysis_adversarial_regressions(tmp_path: Path) -> None:
    """Adversarial regressions for regional lon, cyclic endpoints, auto MSLP, anchor gaps, and timestamps."""
    prep = _import_prepare_reanalysis_module()

    # 1a. Regional longitude must be rejected rather than extrapolated across 360 deg.
    src_lat = np.linspace(-90.0, 90.0, 19, dtype=np.float64)
    dst_lat = np.array([-45.0, 0.0, 45.0], dtype=np.float64)
    dst_lon = np.array([0.0, 180.0], dtype=np.float64)

    regional_lon = np.array([0.0, 10.0, 20.0], dtype=np.float64)
    regional_field = np.broadcast_to(regional_lon[None, :], (src_lat.size, regional_lon.size))
    with pytest.raises(ValueError, match="regional longitude extrapolation is disallowed"):
        prep.remap_horizontal_bilinear(regional_field, src_lat, regional_lon, dst_lat, dst_lon)

    # 1b. Regional longitude straddling the prime meridian ([0, 10, 350]) must also be rejected.
    prime_meridian_regional = np.array([0.0, 10.0, 350.0], dtype=np.float64)
    with pytest.raises(ValueError, match="regional longitude extrapolation is disallowed"):
        prep.remap_horizontal_bilinear(
            regional_field, src_lat, prime_meridian_regional, dst_lat, dst_lon
        )

    # 1c. Cyclic 0..360 and -180..180 endpoints must deduplicate cleanly before wrap/sort.
    lon_0_360 = np.linspace(0.0, 360.0, 37, dtype=np.float64)
    field_0_360 = np.broadcast_to(
        np.cos(np.deg2rad(lon_0_360))[None, :], (src_lat.size, lon_0_360.size)
    ).copy()
    arr_0, lat_0, norm_lon_0 = prep._normalize_lat_lon_grid(field_0_360, src_lat, lon_0_360)
    assert norm_lon_0.size == 36
    assert np.allclose(norm_lon_0, np.arange(0.0, 360.0, 10.0))
    remapped_0 = prep.remap_horizontal_bilinear(arr_0, lat_0, norm_lon_0, dst_lat, dst_lon)
    assert np.allclose(remapped_0[:, 0], 1.0)
    assert np.allclose(remapped_0[:, 1], -1.0)

    lon_m180_180 = np.linspace(-180.0, 180.0, 37, dtype=np.float64)
    field_m180 = np.broadcast_to(
        np.cos(np.deg2rad(lon_m180_180))[None, :], (src_lat.size, lon_m180_180.size)
    ).copy()
    arr_m, lat_m, norm_lon_m = prep._normalize_lat_lon_grid(field_m180, src_lat, lon_m180_180)
    assert norm_lon_m.size == 36
    assert np.allclose(norm_lon_m, np.arange(0.0, 360.0, 10.0))
    remapped_m = prep.remap_horizontal_bilinear(arr_m, lat_m, norm_lon_m, dst_lat, dst_lon)
    assert np.allclose(remapped_m[:, 0], 1.0)
    assert np.allclose(remapped_m[:, 1], -1.0)

    # Interior duplicate longitude must still fail even when cyclic endpoints are present.
    dup_lon = np.array([0.0, 10.0, 10.0, 20.0, 360.0], dtype=np.float64)
    dup_field = np.zeros((src_lat.size, dup_lon.size), dtype=np.float64)
    with pytest.raises(ValueError, match="duplicate values"):
        prep._normalize_lat_lon_grid(dup_field, src_lat, dup_lon)

    # 2. Auto-resolved alias `pres` with MSLP standard_name must be rejected identically to --ps-var.
    demo_ds = prep.make_synthetic_reanalysis_dataset(n_lat=19, n_lon=36)
    ds_mslp_alias = xr.Dataset(
        data_vars={
            "pres": (
                ("latitude", "longitude"),
                demo_ds["sp"].values.copy(),
                {"units": "Pa", "standard_name": "air_pressure_at_mean_sea_level"},
            ),
        },
        coords={"latitude": demo_ds["latitude"], "longitude": demo_ds["longitude"]},
    )
    with pytest.raises(ValueError, match="mean sea-level pressure"):
        prep.prepare_basic_state(
            ds_u=demo_ds,
            ds_v=demo_ds,
            ds_t=demo_ds,
            ds_ps=ds_mslp_alias,
            ds_sfc=demo_ds,
            truncation=7,
            nlev=5,
            vertical_scheme="simmons_burridge",
            use_surface_anchors=True,
            output_path=tmp_path / "should_not_exist.nc",
        )

    # When both MSLP `pres` and true `surface_pressure` exist, auto-resolution skips MSLP `pres`.
    ds_both_ps = ds_mslp_alias.assign(
        surface_pressure=(
            ("latitude", "longitude"),
            demo_ds["sp"].values.copy(),
            {"units": "Pa", "standard_name": "surface_air_pressure"},
        )
    )
    ok_out = tmp_path / "skip_mslp_alias.nc"
    prep.prepare_basic_state(
        ds_u=demo_ds,
        ds_v=demo_ds,
        ds_t=demo_ds,
        ds_ps=ds_both_ps,
        ds_sfc=demo_ds,
        truncation=7,
        nlev=5,
        vertical_scheme="simmons_burridge",
        use_surface_anchors=True,
        output_path=ok_out,
    )
    assert ok_out.exists()

    # 3. Anchor interpolator must NOT jump missing above-ground pressure levels (900/950 hPa).
    plev_pa = np.array([75000.0, 90000.0, 95000.0, 105000.0], dtype=np.float64)
    ps_pa = np.array([[100000.0]], dtype=np.float64)
    field_missing_deepest = np.array([[[270.0]], [[np.nan]], [[np.nan]], [[305.0]]])
    anchor_t = np.array([[295.0]], dtype=np.float64)
    anchor_p = np.array([[99997.0]], dtype=np.float64)
    out_missing, anchored_missing = prep.interpolate_pressure_to_sigma(
        field_missing_deepest,
        plev_pa,
        ps_pa,
        np.array([0.925, 0.98], dtype=np.float64),
        anchor_field=anchor_t,
        anchor_pressure_pa=anchor_p,
    )
    assert np.all(np.isnan(out_missing))
    assert not np.any(anchored_missing)

    # Positive control: when deepest above-ground level (950 hPa) IS valid, 980 hPa anchors
    # cleanly while 925 hPa (bracketed by missing 900 hPa) remains NaN and unanchored.
    field_valid_deepest = np.array([[[270.0]], [[np.nan]], [[290.0]], [[305.0]]])
    out_partial, anchored_partial = prep.interpolate_pressure_to_sigma(
        field_valid_deepest,
        plev_pa,
        ps_pa,
        np.array([0.925, 0.98], dtype=np.float64),
        anchor_field=anchor_t,
        anchor_pressure_pa=anchor_p,
    )
    assert np.isnan(out_partial[0, 0, 0])
    assert not anchored_partial[0, 0, 0]
    assert np.isfinite(out_partial[1, 0, 0])
    assert anchored_partial[1, 0, 0]

    # 4. Separate files with mismatched or reversed timestamps at --time-index must be rejected.
    times_jan_feb = np.array(["2020-01-01", "2020-02-01"], dtype="datetime64[ns]")
    times_feb_jan = np.array(["2020-02-01", "2020-01-01"], dtype="datetime64[ns]")
    times_jul_aug = np.array(["2020-07-01", "2020-08-01"], dtype="datetime64[ns]")

    def _with_time(ds: xr.Dataset, times: np.ndarray) -> xr.Dataset:
        return xr.concat([ds, ds], dim=xr.DataArray(times, dims="time", name="time"))

    ds_pl_jf = _with_time(demo_ds[["u", "v", "t"]], times_jan_feb)
    ds_sfc_fj = _with_time(demo_ds[["sp", "t2m", "u10", "v10"]], times_feb_jan)
    ds_sfc_ja = _with_time(demo_ds[["sp", "t2m", "u10", "v10"]], times_jul_aug)
    ds_sfc_jf = _with_time(demo_ds[["sp", "t2m", "u10", "v10"]], times_jan_feb)

    with pytest.raises(ValueError, match="Timestamp mismatch"):
        prep.prepare_basic_state(
            ds_u=ds_pl_jf,
            ds_v=ds_pl_jf,
            ds_t=ds_pl_jf,
            ds_ps=ds_sfc_fj,
            ds_sfc=ds_sfc_fj,
            truncation=7,
            nlev=5,
            vertical_scheme="simmons_burridge",
            use_surface_anchors=True,
            output_path=tmp_path / "reversed_time.nc",
            time_index=0,
        )

    with pytest.raises(ValueError, match="Timestamp mismatch"):
        prep.prepare_basic_state(
            ds_u=ds_pl_jf,
            ds_v=ds_pl_jf,
            ds_t=ds_pl_jf,
            ds_ps=ds_sfc_ja,
            ds_sfc=ds_sfc_ja,
            truncation=7,
            nlev=5,
            vertical_scheme="simmons_burridge",
            use_surface_anchors=True,
            output_path=tmp_path / "different_month.nc",
            time_index=0,
        )

    matched_out = tmp_path / "matched_time.nc"
    prep.prepare_basic_state(
        ds_u=ds_pl_jf,
        ds_v=ds_pl_jf,
        ds_t=ds_pl_jf,
        ds_ps=ds_sfc_jf,
        ds_sfc=ds_sfc_jf,
        truncation=7,
        nlev=5,
        vertical_scheme="simmons_burridge",
        use_surface_anchors=True,
        output_path=matched_out,
        time_index=1,
    )
    assert matched_out.exists()


@pytest.mark.grib
def test_readme_grib2_snippets_and_cli_convert_run() -> None:
    """Verify full README Python snippets and CLI bash block (including GRIB2 I/O and `openlbm convert`)."""
    assert README_MD.exists(), f"Missing README.md: {README_MD}"
    text = README_MD.read_text(encoding="utf-8")

    py_blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    assert len(py_blocks) >= 2, f"Expected >=2 Python snippets in README.md, found {len(py_blocks)}"
    cli_commands = _extract_readme_cli_commands(text)
    additional_cli_commands = _extract_readme_additional_cli_commands(text)

    cli = resolve_openlbm_cli()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    with tempfile.TemporaryDirectory() as py_tmpdir:
        for idx, code in enumerate(py_blocks):
            assert "/tmp/" not in code, (
                f"README Python snippet #{idx + 1} must not hardcode POSIX-only '/tmp/' paths"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                check=False,
                cwd=py_tmpdir,
                env=env,
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, (
                f"README Python snippet #{idx + 1} (with GRIB2) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
            assert "Input metadata is missing" not in proc.stderr, (
                f"README Python snippet #{idx + 1} (with GRIB2) emitted unexpected legacy fallback warning:\n{proc.stderr}"
            )

    with tempfile.TemporaryDirectory() as cli_tmpdir:
        _run_readme_cli_commands(
            cli_commands,
            cli=cli,
            cwd=cli_tmpdir,
            env=env,
            include_grib=True,
            additional_commands=additional_cli_commands,
        )


def _import_benchmark_modules():
    if str(BENCHMARKS_DIR) not in sys.path:
        sys.path.insert(0, str(BENCHMARKS_DIR))
    import benchmark_openlbm
    import legacy_baseline

    return legacy_baseline, benchmark_openlbm


def test_openlbm_cli_cmd_fallback_and_windows_path_escaping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installed_cli = Path("/usr/local/bin/openlbm")
    monkeypatch.setattr(conftest, "find_installed_openlbm_cli", lambda: installed_cli)
    assert resolve_openlbm_cli() == [str(installed_cli)]

    monkeypatch.setattr(conftest, "find_installed_openlbm_cli", lambda: None)
    assert resolve_openlbm_cli() == [sys.executable, "-m", "openlbm.cli"]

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
