"""Verification tests for benchmarks/results.json and README.md code examples."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from conftest import resolve_openlbm_cli

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = REPO_ROOT / "benchmarks" / "results.json"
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
    """Extract Python code blocks from README.md and run non-GRIB checks cleanly from /tmp without PYTHONPATH."""
    assert README_MD.exists(), f"Missing README.md: {README_MD}"
    text = README_MD.read_text(encoding="utf-8")

    py_blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    assert len(py_blocks) >= 2, f"Expected >=2 Python snippets in README.md, found {len(py_blocks)}"

    cli = resolve_openlbm_cli()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, code in enumerate(py_blocks):
            # Redirect /tmp output paths inside the snippet into tmpdir for cleanliness
            patched = _strip_grib_blocks(code).replace("/tmp/", f"{tmpdir}/")
            proc = subprocess.run(
                [sys.executable, "-c", patched],
                cwd="/tmp",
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
            cwd="/tmp",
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
        gen_forcing = (
            "import numpy as np; from openlbm import DryLBM, write_netcdf; "
            "m = DryLBM(21, 20); "
            "dlon = ((m.lon - 120.0 + 180.0) % 360.0) - 180.0; "
            "h = np.exp(-0.5*(m.lat[:,None]/10.0)**2 - 0.5*(dlon[None,:]/25.0)**2); "
            "v = np.sin(np.pi * np.clip(m.sigma, 0.0, 1.0)); "
            "Q = (2.0/86400.0)*v[:,None,None]*h[None,:,:]; "
            f"write_netcdf('{forcing_nc}', {{'forcing_T': Q}}, sigma=m.sigma, lat=m.lat, lon=m.lon); m.close()"
        )
        p_gen = subprocess.run(
            [sys.executable, "-c", gen_forcing],
            cwd="/tmp",
            env=env,
            capture_output=True,
            text=True,
        )
        assert p_gen.returncode == 0, f"Forcing prep failed: {p_gen.stderr}"

        for cmd in (
            [*cli, "solve", "-T", "21", "-L", "20", "--forcing", str(forcing_nc), "--output", str(resp_nc), "--tol", "1e-9", "--restart", "60"],
            [*cli, "integrate", "-T", "21", "-L", "20", "--forcing", str(forcing_nc), "--output", str(trans_nc), "--dt", "1800", "--nsteps", "20"],
        ):
            p = subprocess.run(cmd, cwd="/tmp", env=env, capture_output=True, text=True)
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
        for idx, code in enumerate(py_blocks):
            patched = code.replace("/tmp/", f"{tmpdir}/")
            proc = subprocess.run(
                [sys.executable, "-c", patched],
                cwd="/tmp",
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
        p = subprocess.run(cmd, cwd="/tmp", env=env, capture_output=True, text=True)
        assert p.returncode == 0, f"README CLI command {cmd} failed:\n{p.stdout}\n{p.stderr}"
        assert resp_grb.exists() and resp_grb.stat().st_size > 0
