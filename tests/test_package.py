"""Tests for package installation, metadata, and DryLBM lifecycle."""

from __future__ import annotations

import numpy as np
import pytest

import openlbm
from openlbm import DryLBM, SolverType, TimeScheme


def test_package_exports() -> None:
    assert hasattr(openlbm, "__version__")
    assert openlbm.__version__ == "0.1.0"
    for sym in (
        "DryLBM",
        "SolveInfo",
        "SolverType",
        "TimeScheme",
        "read_netcdf",
        "write_netcdf",
        "read_grib",
        "write_grib",
    ):
        assert hasattr(openlbm, sym), f"Missing public symbol {sym}"


@pytest.mark.parametrize(
    ("truncation", "nlev", "expected_nlat", "expected_nlon"),
    [
        (21, 20, 32, 64),
        (42, 20, 64, 128),
    ],
)
def test_drylbm_dimensions_and_grid(
    truncation: int,
    nlev: int,
    expected_nlat: int,
    expected_nlon: int,
) -> None:
    with DryLBM(truncation=truncation, nlev=nlev) as model:
        assert model.truncation == truncation
        assert model.nlev == nlev
        assert model.nlat == expected_nlat
        assert model.nlon == expected_nlon
        assert model.nmodes == (truncation + 1) ** 2
        assert model.state_size == (3 * nlev + 1) * model.nmodes

        # Gaussian latitudes strictly monotonic, symmetric around equator
        assert model.lat.shape == (expected_nlat,)
        assert np.all(np.diff(model.lat) > 0.0)
        np.testing.assert_allclose(model.lat, -model.lat[::-1], atol=1e-12)

        # Gaussian quadrature weights sum to 2.0 and are positive & symmetric
        assert np.all(model.gauss_weights > 0.0)
        np.testing.assert_allclose(np.sum(model.gauss_weights), 2.0, rtol=1e-12)
        np.testing.assert_allclose(model.gauss_weights, model.gauss_weights[::-1], atol=1e-12)

        # Uniform longitudes in [0, 360)
        expected_lon = np.linspace(0.0, 360.0 * (1.0 - 1.0 / expected_nlon), expected_nlon)
        np.testing.assert_allclose(model.lon, expected_lon, atol=1e-12)

        # Sigma levels strictly in (0, 1)
        assert np.all((model.sigma > 0.0) & (model.sigma < 1.0))

        # Memory footprint must stay well below 50 MiB even at T42L20 (vs 101.7 GB legacy!)
        mem_mb = model.memory_bytes / (1024.0 * 1024.0)
        assert 0.0 < mem_mb < 50.0, f"Unexpectedly large handle memory: {mem_mb:.2f} MiB"
        assert model.version


def test_drylbm_basic_state_netcdf_and_grib_roundtrip(tmp_io_dir) -> None:
    from conftest import make_zonal_basic_state

    with DryLBM(truncation=21, nlev=10) as model:
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma)
        model.set_basic_state(**bs)

        nc_path = tmp_io_dir / "basic_state.nc"
        grib_path = tmp_io_dir / "basic_state.grib2"
        model.to_netcdf(nc_path)
        model.to_grib(grib_path)

        with DryLBM.from_netcdf(nc_path, truncation=21) as m_nc:
            bs_nc = m_nc.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                np.testing.assert_allclose(bs_nc[key], bs[key], rtol=1e-10, atol=1e-10)

        with DryLBM.from_grib(grib_path, truncation=21) as m_grb:
            bs_grb = m_grb.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                span = max(float(np.ptp(bs[key])), 1.0)
                max_err = float(np.max(np.abs(bs_grb[key] - bs[key])))
                assert max_err / span < 1e-4


def test_drylbm_damping_profiles_and_closed_handle_guard() -> None:
    model = DryLBM(truncation=21, nlev=10)
    damp = model.get_damping_profiles()
    for key in ("rayleigh_vor", "rayleigh_div", "newtonian_T"):
        assert damp[key].shape == (10,)
        assert np.all(damp[key] >= 0.0)
    model.close()
    with pytest.raises(RuntimeError, match="closed"):
        _ = model.memory_bytes


def test_package_installed_metadata_and_cli() -> None:
    import importlib.metadata
    import os
    import shutil
    import subprocess

    assert importlib.metadata.version("openlbm") == "0.1.0"
    cli = shutil.which("openlbm")
    assert cli is not None, "openlbm CLI script not found on PATH"
    proc = subprocess.run([cli, "info", "-T", "21", "-L", "10"], capture_output=True, text=True)
    assert proc.returncode == 0, f"openlbm info failed: {proc.stderr}"
    assert "T21L10" in proc.stdout

    # Verify direct `import openlbm` works from /tmp without PYTHONPATH
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    imp = subprocess.run(
        ["python3", "-c", "import openlbm; print(openlbm.__version__)"],
        cwd="/tmp",
        env=env,
        capture_output=True,
        text=True,
    )
    assert imp.returncode == 0, f"import openlbm from /tmp failed: {imp.stderr}"
    assert "0.1.0" in imp.stdout

    # Verify CLI --help
    help_proc = subprocess.run([cli, "--help"], capture_output=True, text=True)
    assert help_proc.returncode == 0
    assert "solve" in help_proc.stdout and "integrate" in help_proc.stdout


def test_cli_solve_real_run(tmp_io_dir) -> None:
    """Verify `openlbm solve` runs end-to-end on a real forcing file and writes NetCDF4 output."""
    import shutil
    import subprocess
    from conftest import make_gill_heating
    from openlbm.io import read_netcdf, write_netcdf

    cli = shutil.which("openlbm")
    assert cli is not None

    with DryLBM(truncation=10, nlev=5) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        forcing_nc = tmp_io_dir / "forcing_t10l5.nc"
        out_nc = tmp_io_dir / "response_t10l5.nc"
        write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=model.sigma, lat=model.lat, lon=model.lon)

    proc = subprocess.run(
        [
            cli,
            "solve",
            "-T",
            "10",
            "-L",
            "5",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_nc),
            "--tol",
            "1e-8",
            "--max-iter",
            "300",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"openlbm solve failed: {proc.stderr}\n{proc.stdout}"
    assert "converged=True" in proc.stdout, f"CLI solve did not converge: {proc.stdout}"
    assert out_nc.exists() and out_nc.stat().st_size > 0
    out_data = read_netcdf(out_nc)
    for var in ("u", "v", "T", "ps"):
        assert var in out_data["fields"]
        assert np.all(np.isfinite(out_data["fields"][var]))


def test_solve_steady_bad_alloc_raises_runtime_error_not_sigabrt() -> None:
    """Trigger std::bad_alloc inside openlbm_solve_steady_grid under RLIMIT_AS.

    Must return -1 across the C ABI and raise a catchable Python RuntimeError
    rather than terminating the process with SIGABRT.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path

    if not Path("/proc/self/status").exists():
        pytest.skip("RLIMIT_AS /proc/self/status test is Linux-specific")

    repo_python = str(Path(__file__).resolve().parent.parent / "python")
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{repo_python}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else repo_python
    )

    script = """
import resource
import sys
import numpy as np
from openlbm import DryLBM

with DryLBM(truncation=63, nlev=25, num_threads=1) as model:
    f_T = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
    py_out_bytes = 5 * model.nlev * model.nlat * model.nlon * 8 + model.nlat * model.nlon * 8
    cpp_vec_bytes = 2 * model.state_size * 8

    vm_now = 0
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmSize:"):
                vm_now = int(line.split()[1]) * 1024
                break
    assert vm_now > 0

    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = vm_now + py_out_bytes + cpp_vec_bytes // 2
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))

    try:
        model.solve_steady(forcing_T=f_T, max_iter=1)
    except RuntimeError as exc:
        print(f"CAUGHT_RUNTIME_ERROR: {exc}")
        sys.exit(0)
    print("UNEXPECTED_SUCCESS")
    sys.exit(2)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"Expected RuntimeError caught cleanly (exit 0), got exit {proc.returncode}\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "CAUGHT_RUNTIME_ERROR:" in proc.stdout
    assert "OpenLBM C API error (code=-1)" in proc.stdout


@pytest.mark.parametrize("case", ["set_basic_state", "solve_steady_inner"])
def test_non_rest_multithreaded_bad_alloc_raises_runtime_error_not_sigabrt(case: str) -> None:
    """Trigger std::bad_alloc on multi-threaded non-rest paths under RLIMIT_AS.

    Exercises hoisted OpenMP scratch allocations in:
      - set_basic_state (build_coriolis_preconditioner / ensure_apply_workspace)
      - solve_steady_inner (past outer f_spec/x_spec, into GMRES/apply/preconditioner)
    Must return -1 across the C ABI and raise a catchable Python RuntimeError
    rather than terminating with SIGABRT.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path

    if not Path("/proc/self/status").exists():
        pytest.skip("RLIMIT_AS /proc/self/status test is Linux-specific")

    repo_python = str(Path(__file__).resolve().parent.parent / "python")
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{repo_python}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else repo_python
    )

    if case == "set_basic_state":
        script = """
import resource
import sys
import numpy as np
from openlbm import DryLBM

with DryLBM(truncation=42, nlev=20, num_threads=2) as model:
    # Warm up OpenMP thread pool before applying RLIMIT_AS
    _ = model.apply_operator(np.zeros(model.state_size, dtype=np.float64))

    u = np.full((model.nlev, model.nlat, model.nlon), 10.0, dtype=np.float64)
    v = np.zeros_like(u)
    T = np.full_like(u, 250.0)
    ps = np.full((model.nlat, model.nlon), 1e5, dtype=np.float64)

    vm_now = 0
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmSize:"):
                vm_now = int(line.split()[1]) * 1024
                break
    assert vm_now > 0

    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = vm_now + 4 * 1024 * 1024
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))

    try:
        model.set_basic_state(u=u, v=v, T=T, ps=ps)
    except RuntimeError as exc:
        print(f"CAUGHT_RUNTIME_ERROR: {exc}")
        sys.exit(0)
    print("UNEXPECTED_SUCCESS")
    sys.exit(2)
"""
    else:
        script = """
import resource
import sys
import numpy as np
from openlbm import DryLBM

with DryLBM(truncation=42, nlev=20, num_threads=2) as model:
    u = np.full((model.nlev, model.nlat, model.nlon), 10.0, dtype=np.float64)
    v = np.zeros_like(u)
    T = np.full_like(u, 250.0)
    ps = np.full((model.nlat, model.nlon), 1e5, dtype=np.float64)
    model.set_basic_state(u=u, v=v, T=T, ps=ps)

    # Warm up OpenMP thread pool on the non-rest apply path
    _ = model.apply_operator(np.zeros(model.state_size, dtype=np.float64))

    f_T = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
    f_T[0, 0, 0] = 1e-5
    py_out_bytes = 5 * model.nlev * model.nlat * model.nlon * 8 + model.nlat * model.nlon * 8
    cpp_vec_bytes = 2 * model.state_size * 8

    vm_now = 0
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmSize:"):
                vm_now = int(line.split()[1]) * 1024
                break
    assert vm_now > 0

    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    # Headroom allows outer grid-solver vectors (f_spec, x_spec) and fails inside solver/operator
    limit = vm_now + py_out_bytes + cpp_vec_bytes + 4 * 1024 * 1024
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))

    try:
        model.solve_steady(forcing_T=f_T, max_iter=50, restart=50)
    except RuntimeError as exc:
        print(f"CAUGHT_RUNTIME_ERROR: {exc}")
        sys.exit(0)
    print("UNEXPECTED_SUCCESS")
    sys.exit(2)
"""

    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"Expected RuntimeError caught cleanly (exit 0), got exit {proc.returncode}\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "CAUGHT_RUNTIME_ERROR:" in proc.stdout
    assert "OpenLBM C API error (code=-1)" in proc.stdout


def test_cli_solve_convergence_exit_codes(tmp_io_dir) -> None:
    """Verify `openlbm solve` exit codes and stderr warnings on non-convergence and convergence."""
    import shutil
    import subprocess
    from conftest import make_gill_heating, make_zonal_basic_state
    from openlbm.io import read_netcdf, write_netcdf

    cli = shutil.which("openlbm")
    assert cli is not None

    with DryLBM(truncation=10, nlev=5) as model:
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma)
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        bs_nc = tmp_io_dir / "basic_state_t10l5.nc"
        forcing_nc = tmp_io_dir / "forcing_conv_t10l5.nc"
        write_netcdf(bs_nc, bs, sigma=model.sigma, lat=model.lat, lon=model.lon)
        write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=model.sigma, lat=model.lat, lon=model.lon)

    # 1. Non-converged run without --allow-nonconverged -> exit code 2, stderr warning, output kept
    nonconv_nc = tmp_io_dir / "nonconv_t10l5.nc"
    proc_nonconv = subprocess.run(
        [
            cli,
            "solve",
            "-T",
            "10",
            "-L",
            "5",
            "--basic-state",
            str(bs_nc),
            "--forcing",
            str(forcing_nc),
            "--output",
            str(nonconv_nc),
            "--tol",
            "1e-12",
            "--max-iter",
            "1",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_nonconv.returncode == 2, (
        f"Expected exit code 2 on non-convergence, got {proc_nonconv.returncode}\n"
        f"stdout: {proc_nonconv.stdout}\nstderr: {proc_nonconv.stderr}"
    )
    assert "converged=False" in proc_nonconv.stdout
    assert "gmres" in proc_nonconv.stderr
    assert "did not converge" in proc_nonconv.stderr
    assert "rel_res=" in proc_nonconv.stderr
    assert nonconv_nc.exists() and nonconv_nc.stat().st_size > 0
    nonconv_data = read_netcdf(nonconv_nc)
    for var in ("u", "v", "T", "ps"):
        assert var in nonconv_data["fields"]
        assert np.all(np.isfinite(nonconv_data["fields"][var]))

    # 2. Non-converged run with --allow-nonconverged -> exit code 0, stderr warning, output kept
    allowed_nc = tmp_io_dir / "nonconv_allowed_t10l5.nc"
    proc_allowed = subprocess.run(
        [
            cli,
            "solve",
            "-T",
            "10",
            "-L",
            "5",
            "--basic-state",
            str(bs_nc),
            "--forcing",
            str(forcing_nc),
            "--output",
            str(allowed_nc),
            "--tol",
            "1e-12",
            "--max-iter",
            "1",
            "--allow-nonconverged",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_allowed.returncode == 0, (
        f"Expected exit code 0 with --allow-nonconverged, got {proc_allowed.returncode}\n"
        f"stdout: {proc_allowed.stdout}\nstderr: {proc_allowed.stderr}"
    )
    assert "converged=False" in proc_allowed.stdout
    assert "did not converge" in proc_allowed.stderr
    assert allowed_nc.exists() and allowed_nc.stat().st_size > 0

    # 3. Converged run -> exit code 0, no non-convergence warning on stderr
    conv_nc = tmp_io_dir / "conv_t10l5.nc"
    proc_conv = subprocess.run(
        [
            cli,
            "solve",
            "-T",
            "10",
            "-L",
            "5",
            "--basic-state",
            str(bs_nc),
            "--forcing",
            str(forcing_nc),
            "--output",
            str(conv_nc),
            "--tol",
            "1e-8",
            "--max-iter",
            "300",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_conv.returncode == 0, (
        f"Expected exit code 0 on converged run, got {proc_conv.returncode}\n"
        f"stdout: {proc_conv.stdout}\nstderr: {proc_conv.stderr}"
    )
    assert "converged=True" in proc_conv.stdout
    assert proc_conv.stderr == ""
    assert conv_nc.exists() and conv_nc.stat().st_size > 0

