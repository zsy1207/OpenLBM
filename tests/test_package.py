"""Tests for package installation, metadata, and DryLBM lifecycle."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pytest

import openlbm
from openlbm import DryLBM


def _pyproject_version() -> str:
    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    text = pyproject_path.read_text(encoding="utf-8")
    try:
        import tomllib

        version = tomllib.loads(text).get("project", {}).get("version")
    except ModuleNotFoundError:
        match = re.search(
            r'(?ms)^\[project\]\s.*?^version\s*=\s*"([^"]+)"',
            text,
        )
        version = match.group(1) if match else None
    assert isinstance(version, str) and version, "Missing [project].version in pyproject.toml"
    return version


def test_package_exports() -> None:
    expected_version = _pyproject_version()
    assert hasattr(openlbm, "__version__")
    assert openlbm.__version__ == expected_version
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
        assert model.version == openlbm.__version__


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


def _expected_default_damping(sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    day = 86400.0
    s = np.asarray(sigma, dtype=np.float64)
    pbl = np.where(s > 0.70, ((s - 0.70) / 0.30) ** 2, 0.0)
    top = np.where(s < 0.06, ((0.06 - s) / 0.06) ** 2, 0.0)
    rate_mom = (1.0 / (20.0 * day)) + pbl * (1.0 / (1.0 * day)) + top * (1.0 / (2.0 * day))
    rate_T = (1.0 / (15.0 * day)) + pbl * (1.0 / (1.0 * day)) + top * (1.0 / (2.0 * day))
    return rate_mom, rate_mom.copy(), rate_T


def test_custom_sigma_default_damping_ascending_descending_and_stretched() -> None:
    sigma_asc = np.linspace(0.05, 0.95, 10)
    sigma_desc = sigma_asc[::-1].copy()

    with DryLBM(truncation=5, nlev=10, sigma=sigma_asc) as m_asc, DryLBM(
        truncation=5, nlev=10, sigma=sigma_desc
    ) as m_desc:
        d_asc = m_asc.get_damping_profiles()
        d_desc = m_desc.get_damping_profiles()
        exp_vor, exp_div, exp_T = _expected_default_damping(sigma_asc)

        for key, exp in (
            ("rayleigh_vor", exp_vor),
            ("rayleigh_div", exp_div),
            ("newtonian_T", exp_T),
        ):
            np.testing.assert_allclose(d_asc[key], exp, rtol=1e-13, atol=1e-18)
            np.testing.assert_allclose(d_desc[key], exp[::-1], rtol=1e-13, atol=1e-18)
            np.testing.assert_allclose(d_asc[key], d_desc[key][::-1], rtol=1e-13, atol=1e-18)

        # Boundary layer (sigma=0.95) must have stronger damping than free troposphere (sigma=0.55)
        assert d_asc["newtonian_T"][-1] > 10.0 * d_asc["newtonian_T"][5]
        assert d_desc["newtonian_T"][0] > 10.0 * d_desc["newtonian_T"][4]

    sigma_stretched = np.array([0.01, 0.03, 0.055, 0.15, 0.40, 0.65, 0.75, 0.88, 0.96, 0.99])
    with DryLBM(truncation=5, nlev=10, sigma=sigma_stretched) as m_str:
        d_str = m_str.get_damping_profiles()
        exp_vor, exp_div, exp_T = _expected_default_damping(sigma_stretched)
        np.testing.assert_allclose(d_str["rayleigh_vor"], exp_vor, rtol=1e-13, atol=1e-18)
        np.testing.assert_allclose(d_str["rayleigh_div"], exp_div, rtol=1e-13, atol=1e-18)
        np.testing.assert_allclose(d_str["newtonian_T"], exp_T, rtol=1e-13, atol=1e-18)


def test_custom_sigma_partial_damping_overrides() -> None:
    sigma = np.linspace(0.05, 0.95, 10)
    exp_vor, exp_div, exp_T = _expected_default_damping(sigma)
    custom_vor = np.full(10, 1.0 / (5.0 * 86400.0))
    custom_div = np.full(10, 1.0 / (7.0 * 86400.0))
    custom_T = np.full(10, 1.0 / (9.0 * 86400.0))

    with DryLBM(truncation=5, nlev=10, sigma=sigma, rayleigh_vor=custom_vor) as m1:
        d1 = m1.get_damping_profiles()
        np.testing.assert_allclose(d1["rayleigh_vor"], custom_vor, rtol=1e-13, atol=1e-18)
        np.testing.assert_allclose(d1["rayleigh_div"], exp_div, rtol=1e-13, atol=1e-18)
        np.testing.assert_allclose(d1["newtonian_T"], exp_T, rtol=1e-13, atol=1e-18)

    with DryLBM(
        truncation=5, nlev=10, sigma=sigma, rayleigh_div=custom_div, newtonian_T=custom_T
    ) as m2:
        d2 = m2.get_damping_profiles()
        np.testing.assert_allclose(d2["rayleigh_vor"], exp_vor, rtol=1e-13, atol=1e-18)
        np.testing.assert_allclose(d2["rayleigh_div"], custom_div, rtol=1e-13, atol=1e-18)
        np.testing.assert_allclose(d2["newtonian_T"], custom_T, rtol=1e-13, atol=1e-18)


@pytest.mark.parametrize("sigma_val", [0.02, 0.50, 0.95])
def test_custom_sigma_single_level_default_damping(sigma_val: float) -> None:
    sigma = np.array([sigma_val], dtype=np.float64)
    exp_vor, exp_div, exp_T = _expected_default_damping(sigma)
    with DryLBM(truncation=5, nlev=1, sigma=sigma) as model:
        damp = model.get_damping_profiles()
        np.testing.assert_allclose(damp["rayleigh_vor"], exp_vor, rtol=1e-13, atol=1e-18)
        np.testing.assert_allclose(damp["rayleigh_div"], exp_div, rtol=1e-13, atol=1e-18)
        np.testing.assert_allclose(damp["newtonian_T"], exp_T, rtol=1e-13, atol=1e-18)


@pytest.mark.parametrize(
    ("bad_sigma", "exc_type", "match"),
    [
        (np.array([0.0, 0.5, 0.9]), RuntimeError, "openlbm_create failed"),
        (np.array([0.1, 0.5, 1.0]), RuntimeError, "openlbm_create failed"),
        (np.array([0.2, 0.8, 0.5]), RuntimeError, "openlbm_create failed"),
        (np.array([0.1, np.nan, 0.9]), ValueError, r"sigma.*non-finite"),
    ],
)
def test_invalid_custom_sigma_fails_fast(
    bad_sigma: np.ndarray, exc_type: type[Exception], match: str
) -> None:
    with pytest.raises(exc_type, match=match):
        DryLBM(truncation=5, nlev=len(bad_sigma), sigma=bad_sigma)


def test_package_installed_metadata_and_cli(tmp_path) -> None:
    import importlib.metadata
    import os
    import shutil
    import subprocess
    import sys

    expected_version = _pyproject_version()
    installed_version = importlib.metadata.version("openlbm")
    assert installed_version == expected_version == openlbm.__version__
    with DryLBM(truncation=7, nlev=5) as model:
        assert model.version == installed_version
    cli = shutil.which("openlbm")
    assert cli is not None, "openlbm CLI script not found on PATH"
    proc = subprocess.run([cli, "info", "-T", "21", "-L", "10"], capture_output=True, text=True)
    assert proc.returncode == 0, f"openlbm info failed: {proc.stderr}"
    assert "T21L10" in proc.stdout

    # Verify direct `import openlbm` works outside the repository without PYTHONPATH
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    imp = subprocess.run(
        [sys.executable, "-c", "import openlbm; print(openlbm.__version__)"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert imp.returncode == 0, f"import openlbm from {tmp_path} failed: {imp.stderr}"
    assert imp.stdout.strip() == installed_version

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


def test_cli_integrate_real_run(tmp_io_dir) -> None:
    """Verify `openlbm integrate` runs end-to-end and dispatches NetCDF4 and GRIB2 output."""
    import shutil
    import subprocess
    from conftest import make_gill_heating
    from openlbm.io import read_grib, read_netcdf, write_netcdf

    cli = shutil.which("openlbm")
    assert cli is not None

    with DryLBM(truncation=10, nlev=5) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        forcing_nc = tmp_io_dir / "forcing_int_t10l5.nc"
        out_nc = tmp_io_dir / "integrated_t10l5.nc"
        out_grib = tmp_io_dir / "integrated_t10l5.grib2"
        write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=model.sigma, lat=model.lat, lon=model.lon)

    for out_path, reader in ((out_nc, read_netcdf), (out_grib, read_grib)):
        proc = subprocess.run(
            [
                cli,
                "integrate",
                "-T",
                "10",
                "-L",
                "5",
                "--forcing",
                str(forcing_nc),
                "--output",
                str(out_path),
                "--dt",
                "1800",
                "--nsteps",
                "4",
                "--scheme",
                "semi_implicit",
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"openlbm integrate failed: {proc.stderr}\n{proc.stdout}"
        assert "Integrated T10L5 (semi_implicit" in proc.stdout
        assert out_path.exists() and out_path.stat().st_size > 0
        out_data = reader(out_path)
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


def test_cli_basic_state_nlev_conflict_and_valid_run(tmp_io_dir) -> None:
    """Verify -L/--nlev conflicts with --basic-state on solve and integrate, while omitting -L succeeds."""
    import shutil
    import subprocess
    from conftest import make_gill_heating, make_zonal_basic_state
    from openlbm.io import read_netcdf, write_netcdf

    cli = shutil.which("openlbm")
    assert cli is not None

    with DryLBM(truncation=10, nlev=5) as model:
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma)
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        bs_nc = tmp_io_dir / "bs_L5.nc"
        forcing_nc = tmp_io_dir / "forcing_L5.nc"
        write_netcdf(bs_nc, bs, sigma=model.sigma, lat=model.lat, lon=model.lon)
        write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=model.sigma, lat=model.lat, lon=model.lon)

    out_conflict = tmp_io_dir / "out_conflict.nc"
    for subcmd in ("solve", "integrate"):
        proc = subprocess.run(
            [
                cli,
                subcmd,
                "--basic-state",
                str(bs_nc),
                "-T",
                "10",
                "-L",
                "20",
                "--forcing",
                str(forcing_nc),
                "--output",
                str(out_conflict),
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0, f"{subcmd} with -L and --basic-state should fail"
        assert "openlbm: error:" in proc.stderr
        assert "-L/--nlev" in proc.stderr and "--basic-state" in proc.stderr
        assert "Traceback" not in proc.stderr

    # Without -L, solve succeeds and uses the 5 levels from --basic-state
    out_ok = tmp_io_dir / "out_ok.nc"
    proc_ok = subprocess.run(
        [
            cli,
            "solve",
            "--basic-state",
            str(bs_nc),
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_ok),
            "--tol",
            "1e-8",
            "--max-iter",
            "300",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_ok.returncode == 0, f"openlbm solve with --basic-state failed: {proc_ok.stderr}"
    assert out_ok.exists()
    out_data = read_netcdf(out_ok)
    assert len(out_data["sigma"]) == 5


def test_cli_convert_preserves_netcdf_attrs_and_warns_on_grib2(tmp_io_dir) -> None:
    """Verify `openlbm convert` preserves custom NetCDF attrs and warns when GRIB2 drops them."""
    import shutil
    import subprocess
    import netCDF4
    from openlbm.io import read_netcdf, write_netcdf

    cli = shutil.which("openlbm")
    assert cli is not None

    with DryLBM(truncation=10, nlev=5) as model:
        bs = model.get_basic_state()
        in_nc = tmp_io_dir / "with_attrs.nc"
        plain_nc = tmp_io_dir / "plain.nc"
        write_netcdf(
            in_nc,
            bs,
            sigma=model.sigma,
            lat=model.lat,
            lon=model.lon,
            attrs={"experiment": "gill_2026", "author": "alice"},
        )
        # Attach valid NetCDF global attrs that collide with Python Dataset properties
        # and explicit NumPy scalar dtypes to verify setncattr + dtype preservation.
        with netCDF4.Dataset(str(in_nc), "a") as ds:
            ds.setncattr("name", "experiment")
            ds.setncattr("dimensions", "sigma_lat_lon")
            ds.setncattr("small_int", np.int16(12))
            ds.setncattr("single_float", np.float32(1.5))
        write_netcdf(plain_nc, bs, sigma=model.sigma, lat=model.lat, lon=model.lon)

    # NetCDF -> NetCDF preserves custom global attributes (including reserved names & dtypes)
    out_nc = tmp_io_dir / "out.nc"
    proc_nc = subprocess.run([cli, "convert", str(in_nc), str(out_nc)], capture_output=True, text=True)
    assert proc_nc.returncode == 0, f"convert nc->nc failed: {proc_nc.stderr}"
    assert proc_nc.stderr == ""
    out_data = read_netcdf(out_nc)
    for var in ("u", "v", "T", "ps"):
        assert var in out_data["fields"]
    out_attrs = out_data["attrs"]
    assert out_attrs["experiment"] == "gill_2026"
    assert out_attrs["author"] == "alice"
    assert out_attrs["name"] == "experiment"
    assert out_attrs["dimensions"] == "sigma_lat_lon"
    assert isinstance(out_attrs["small_int"], np.int16)
    assert out_attrs["small_int"] == np.int16(12)
    assert isinstance(out_attrs["single_float"], np.float32)
    assert out_attrs["single_float"] == np.float32(1.5)

    # NetCDF (with custom attrs) -> GRIB2 succeeds and warns on stderr
    out_grib = tmp_io_dir / "out.grib2"
    proc_grib = subprocess.run([cli, "convert", str(in_nc), str(out_grib)], capture_output=True, text=True)
    assert proc_grib.returncode == 0, f"convert nc->grib2 failed: {proc_grib.stderr}"
    assert "warning:" in proc_grib.stderr.lower()
    assert "author" in proc_grib.stderr and "experiment" in proc_grib.stderr

    # NetCDF (without custom attrs beyond Conventions/source) -> GRIB2 emits no warning
    plain_grib = tmp_io_dir / "plain.grib2"
    proc_plain = subprocess.run(
        [cli, "convert", str(plain_nc), str(plain_grib)], capture_output=True, text=True
    )
    assert proc_plain.returncode == 0, f"convert plain nc->grib2 failed: {proc_plain.stderr}"
    assert proc_plain.stderr == ""


def test_cli_error_boundary_and_debug_flag(tmp_io_dir, monkeypatch) -> None:
    """Verify CLI prints concise error by default, full traceback with --debug, and does not mask TypeError."""
    import shutil
    import subprocess
    from conftest import make_gill_heating
    from openlbm import cli as cli_mod
    from openlbm.io import write_netcdf

    cli = shutil.which("openlbm")
    assert cli is not None

    # Create a forcing file with T10L5 dimensions, then solve against default T21L20
    with DryLBM(truncation=10, nlev=5) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        mismatched_nc = tmp_io_dir / "mismatched.nc"
        write_netcdf(
            mismatched_nc, {"forcing_T": Q}, sigma=model.sigma, lat=model.lat, lon=model.lon
        )

    out_nc = tmp_io_dir / "out.nc"
    proc = subprocess.run(
        [cli, "solve", "--forcing", str(mismatched_nc), "--output", str(out_nc)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "openlbm: error:" in proc.stderr
    assert "Traceback" not in proc.stderr

    # With --debug, full Python traceback is printed
    proc_dbg = subprocess.run(
        [cli, "--debug", "solve", "--forcing", str(mismatched_nc), "--output", str(out_nc)],
        capture_output=True,
        text=True,
    )
    assert proc_dbg.returncode != 0
    assert "Traceback" in proc_dbg.stderr

    # Missing file (OSError) is formatted concisely without traceback
    proc_missing = subprocess.run(
        [cli, "solve", "--forcing", str(tmp_io_dir / "does_not_exist.nc"), "--output", str(out_nc)],
        capture_output=True,
        text=True,
    )
    assert proc_missing.returncode == 1
    assert "openlbm: error:" in proc_missing.stderr
    assert "Traceback" not in proc_missing.stderr

    # Unexpected internal bugs (e.g. TypeError) are NOT swallowed by the error boundary
    def _boom(_args):
        raise TypeError("internal bug")

    monkeypatch.setattr(cli_mod, "_run_command", _boom)
    with pytest.raises(TypeError, match="internal bug"):
        cli_mod.main(["info"])


@pytest.mark.parametrize(
    ("kwargs", "exc_type", "expected_error"),
    [
        ({"truncation": 0, "nlev": 5}, ValueError, "truncation=0 is out of valid range [1, 4096]"),
        ({"truncation": 4, "nlev": 5, "nlat": 15}, ValueError, "nlat=15 must be even and >= T + 1 (5)"),
        ({"truncation": 4, "nlev": 5, "nlon": 30}, ValueError, "nlon=30 must be a power of 2 and >= 2*T + 2 (10)"),
        (
            {"truncation": 4, "nlev": 2, "sigma": np.array([0.0, 1.0])},
            RuntimeError,
            "all sigma levels must be strictly in (0, 1)",
        ),
        (
            {"truncation": 4, "nlev": 3, "sigma": np.array([0.9, 0.5, 0.7])},
            RuntimeError,
            "sigma levels must be strictly monotonic",
        ),
    ],
)
def test_drylbm_creation_error_propagation(kwargs: dict, exc_type: type[Exception], expected_error: str) -> None:
    import re

    with pytest.raises(exc_type, match=re.escape(expected_error)):
        DryLBM(**kwargs)


def _assert_native_dimension_failure(lib, kwargs: dict[str, int]) -> None:
    """Exercise the real native validation independently of Python's earlier ValueError."""
    import ctypes
    from openlbm.core import OpenLBMConfig

    cfg = OpenLBMConfig()
    lib.openlbm_default_config(ctypes.byref(cfg), 4, 5)
    for field, value in kwargs.items():
        setattr(cfg, field, value)
    assert not lib.openlbm_create(ctypes.byref(cfg))


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"truncation": 0}, b"truncation must be in [1, 4096]"),
        ({"nlat": 15}, b"nlat must be even and >= T + 1"),
        ({"nlon": 30}, b"nlon must be a power of 2 and >= 2*T + 2"),
    ],
)
def test_native_dimension_creation_error_propagation(kwargs: dict[str, int], expected: bytes) -> None:
    from openlbm.core import get_lib

    lib = get_lib().lib
    _assert_native_dimension_failure(lib, kwargs)
    assert lib.openlbm_last_error(None) == expected


def test_creation_error_cleared_on_valid_create_and_null_config() -> None:
    from openlbm.core import get_lib

    lib = get_lib().lib

    # Trigger a creation error and verify thread-local buffer holds the message
    _assert_native_dimension_failure(lib, {"truncation": 0})
    assert lib.openlbm_last_error(None) == b"truncation must be in [1, 4096]"

    # A subsequent valid DryLBM creation must clear the thread-local error buffer
    with DryLBM(truncation=4, nlev=5):
        pass
    assert lib.openlbm_last_error(None) == b"null handle"

    # Passing NULL config to openlbm_create must record "null config"
    assert not lib.openlbm_create(None)
    assert lib.openlbm_last_error(None) == b"null config"

    # Clean up thread-local error state with a valid creation
    with DryLBM(truncation=4, nlev=5):
        pass
    assert lib.openlbm_last_error(None) == b"null handle"


def test_creation_error_thread_local_isolation() -> None:
    import threading
    from openlbm.core import get_lib

    lib = get_lib().lib
    barrier = threading.Barrier(2, timeout=5.0)
    results: dict[str, bytes] = {}
    errors: dict[str, BaseException] = {}

    def worker(name: str, kwargs: dict) -> None:
        try:
            _assert_native_dimension_failure(lib, kwargs)
            barrier.wait()
            results[name] = lib.openlbm_last_error(None)
            with DryLBM(truncation=4, nlev=5):
                pass
        except BaseException as exc:
            errors[name] = exc
            barrier.abort()

    t1 = threading.Thread(target=worker, args=("t1", {"truncation": 0, "nlev": 5}))
    t2 = threading.Thread(target=worker, args=("t2", {"truncation": 4, "nlev": 5, "nlat": 15}))
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)

    assert not t1.is_alive() and not t2.is_alive(), "worker thread timed out"
    assert not errors, f"worker thread failed: {errors}"
    assert results["t1"] == b"truncation must be in [1, 4096]"
    assert results["t2"] == b"nlat must be even and >= T + 1"


def test_create_rest_state_init_failure_exposes_last_error() -> None:
    """When initial rest-state setup fails inside openlbm_create, openlbm_last_error(nullptr)
    must expose the handle-level error copied into the thread-local creation-error buffer.
    """
    import os
    import subprocess
    import sys

    try:
        import resource
    except ImportError:
        pytest.skip("resource module not available on this platform")

    if not hasattr(resource, "RLIMIT_AS") or not os.path.exists("/proc/self/status"):
        pytest.skip("RLIMIT_AS /proc/self/status check requires Linux")

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)

    script = """
import ctypes, resource, sys
from openlbm.core import OpenLBMConfig, get_lib

lib = get_lib().lib
cfg = OpenLBMConfig()
# For T=10, nlev=200 (nlat=16, nlon=32):
# Grid + SpectralTransform + BasicState + LinearOperator ctor use ~9 MB,
# while openlbm_set_basic_state_rest (gw_mat_ + Coriolis preconditioner) needs >50 MB.
# A 30 MB headroom passes construction up to openlbm_set_basic_state_rest and triggers
# std::bad_alloc inside initial rest-state setup.
lib.openlbm_default_config(ctypes.byref(cfg), 10, 200)
cfg.num_threads = 1

vm_now = 0
with open("/proc/self/status", encoding="utf-8") as fh:
    for line in fh:
        if line.startswith("VmSize:"):
            vm_now = int(line.split()[1]) * 1024
            break
assert vm_now > 0

_, hard = resource.getrlimit(resource.RLIMIT_AS)
limit = vm_now + 30 * 1024 * 1024
if hard != resource.RLIM_INFINITY:
    limit = min(limit, hard)
resource.setrlimit(resource.RLIMIT_AS, (limit, hard))

handle = lib.openlbm_create(ctypes.byref(cfg))
if handle:
    lib.openlbm_destroy(handle)
    print("UNEXPECTED_SUCCESS")
    sys.exit(2)

err = lib.openlbm_last_error(None).decode("utf-8", errors="replace")
print(f"CREATE_ERROR: {err}")
assert err != "null handle", "creation error was lost instead of copied from handle"
assert "bad_alloc" in err, f"expected bad_alloc diagnostic, got {err!r}"
sys.exit(0)
"""

    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"Expected openlbm_create to return nullptr with bad_alloc error (exit 0), "
        f"got exit {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "CREATE_ERROR:" in proc.stdout
    assert "bad_alloc" in proc.stdout


@pytest.mark.parametrize("headroom_mib", [1, 4, 8])
def test_handle_reuse_after_setup_bad_alloc(headroom_mib: int) -> None:
    """After a caught setup OOM, the handle must remain valid and safe to reuse.

    Reproduces T42L20 with num_threads=2, warm model, non-rest set_basic_state
    under RLIMIT_AS (+1/+4/+8 MiB), catching RuntimeError, restoring RLIMIT_AS,
    then verifying prior state preservation, apply_operator, solve_steady_spec,
    and subsequent successful reinitialization on the same handle.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path

    try:
        import resource
    except ImportError:
        pytest.skip("resource module not available on this platform")

    if not hasattr(resource, "RLIMIT_AS") or not Path("/proc/self/status").exists():
        pytest.skip("RLIMIT_AS /proc/self/status test is Linux-specific")

    repo_python = str(Path(__file__).resolve().parent.parent / "python")
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{repo_python}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else repo_python
    )

    script = f"""
import resource
import sys
import numpy as np
from openlbm import DryLBM

with DryLBM(truncation=42, nlev=20, num_threads=2) as model:
    zeros = np.zeros(model.state_size, dtype=np.float64)
    _ = model.apply_operator(zeros)

    probe = np.zeros(model.state_size, dtype=np.float64)
    probe[0] = 1e-4
    probe[model.nlev * model.nmodes + 1] = 1e-6
    y_before = model.apply_operator(probe).copy()
    bs_before = {{k: v.copy() for k, v in model.get_basic_state().items()}}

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

    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = vm_now + {headroom_mib} * 1024 * 1024
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))

    caught = False
    try:
        model.set_basic_state(u=u, v=v, T=T, ps=ps)
    except RuntimeError as exc:
        caught = True
        print(f"CAUGHT_RUNTIME_ERROR: {{exc}}", flush=True)
    assert caught, "Expected RuntimeError under tight RLIMIT_AS"

    # Restore RLIMIT_AS and reuse the same handle
    resource.setrlimit(resource.RLIMIT_AS, (soft, hard))

    bs_after = model.get_basic_state()
    for key in ("u", "v", "T", "ps"):
        assert np.array_equal(bs_after[key], bs_before[key]), f"basic state {{key}} was mutated on OOM"

    y_zero = model.apply_operator(zeros)
    assert np.all(np.isfinite(y_zero)) and np.all(y_zero == 0.0)

    y_after = model.apply_operator(probe)
    assert np.array_equal(y_after, y_before), "operator output changed after failed setup"

    f_spec = np.zeros(model.state_size, dtype=np.float64)
    f_spec[0] = 1e-5
    x_spec, info = model.solve_steady_spec(f_spec, max_iter=1)
    assert np.all(np.isfinite(x_spec)), "solve_steady_spec returned non-finite values"

    # Subsequent setup with restored memory must also succeed cleanly
    model.set_basic_state(u=u, v=v, T=T, ps=ps)
    assert np.allclose(model.get_basic_state()["u"], u)
    x_spec2, info2 = model.solve_steady_spec(f_spec, max_iter=1)
    assert np.all(np.isfinite(x_spec2)), "solve_steady_spec after re-setup returned non-finite values"
    print("REUSE_OK", flush=True)
"""

    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"headroom=+{headroom_mib} MiB: expected exit 0 after post-OOM handle reuse, "
        f"got exit {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "CAUGHT_RUNTIME_ERROR:" in proc.stdout
    assert "REUSE_OK" in proc.stdout


def _has_module(name: str) -> bool:
    """Return True if *name* can be found without failing on missing parent packages."""
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def _can_build_wheel_without_isolation() -> bool:
    """Return True if setuptools + bdist_wheel support is available in this environment."""
    return _has_module("setuptools") and (
        _has_module("setuptools.command.bdist_wheel") or _has_module("wheel")
    )


def test_non_editable_install_bundles_library(tmp_path) -> None:
    """Verify `pip install --no-deps --target` bundles libopenlbm.so and works without OPENLBM_LIB."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent
    target_dir = tmp_path / "isolated_install"
    target_dir.mkdir(parents=True, exist_ok=True)

    pip_cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-deps",
        "--target",
        str(target_dir),
        str(repo_root),
    ]
    if _can_build_wheel_without_isolation():
        pip_cmd.insert(4, "--no-build-isolation")

    install_proc = subprocess.run(
        pip_cmd,
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert install_proc.returncode == 0, (
        f"Non-editable pip install failed:\nSTDOUT:\n{install_proc.stdout}\nSTDERR:\n{install_proc.stderr}"
    )

    bundled_lib = target_dir / "openlbm" / "libopenlbm.so"
    assert bundled_lib.is_file(), f"Expected bundled library at {bundled_lib}"

    env = {k: v for k, v in os.environ.items() if k not in ("OPENLBM_LIB", "PYTHONPATH")}
    env["PYTHONPATH"] = str(target_dir)

    verify_code = "\n".join(
        [
            "from pathlib import Path",
            "import openlbm",
            "from openlbm import DryLBM, find_library",
            f"target = Path({str(target_dir)!r}).resolve()",
            "pkg_file = Path(openlbm.__file__).resolve()",
            "assert pkg_file.is_relative_to(target), f'Imported wrong package: {pkg_file}'",
            "lib_path = find_library().resolve()",
            "expected_lib = (target / 'openlbm' / 'libopenlbm.so').resolve()",
            "assert lib_path == expected_lib, f'Expected {expected_lib}, got {lib_path}'",
            "with DryLBM(truncation=7, nlev=5) as model:",
            "    assert model.truncation == 7 and model.nlev == 5",
            "    assert model.nmodes == 64",
            "    assert model.version",
            "print(lib_path)",
        ]
    )
    verify_proc = subprocess.run(
        [sys.executable, "-c", verify_code],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
    )
    assert verify_proc.returncode == 0, (
        f"Isolated import/DryLBM check failed:\nSTDOUT:\n{verify_proc.stdout}\nSTDERR:\n{verify_proc.stderr}"
    )


def test_wheel_build_isolates_native_dir_and_honors_arch_flags(tmp_path) -> None:
    """Verify wheel builds ignore local `make` output, default to portable CPU baseline, and recompile on ARCH_FLAGS change."""
    import hashlib
    import os
    import platform
    import shutil
    import subprocess
    import sys
    import zipfile
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent
    checkout = tmp_path / "checkout"
    checkout.mkdir()

    for filename in ("Makefile", "setup.py", "pyproject.toml", "MANIFEST.in", "README.md", "LICENSE"):
        shutil.copy2(repo_root / filename, checkout / filename)
    for dirname in ("cpp", "python"):
        shutil.copytree(
            repo_root / dirname,
            checkout / dirname,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.o", "*.so"),
        )

    # 1. Perform a local `make` build (defaults to native CPU flags in checkout/build/libopenlbm.so).
    base_env = {k: v for k, v in os.environ.items() if k != "ARCH_FLAGS"}
    make_proc = subprocess.run(
        ["make"],
        cwd=str(checkout),
        env=base_env,
        capture_output=True,
        text=True,
    )
    assert make_proc.returncode == 0, f"Local make failed:\n{make_proc.stdout}\n{make_proc.stderr}"
    local_lib = checkout / "build" / "libopenlbm.so"
    assert local_lib.is_file()
    local_mtime_ns = local_lib.stat().st_mtime_ns
    local_sha256 = hashlib.sha256(local_lib.read_bytes()).hexdigest()

    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        expected_baseline = "-march=x86-64"
        native_flag = "-march=native"
    elif machine in ("aarch64", "arm64"):
        expected_baseline = "-march=armv8-a"
        native_flag = "-mcpu=native"
    else:
        expected_baseline = "-mtune=generic"
        native_flag = "-march=native"

    assert native_flag in make_proc.stdout, (
        f"Expected local make to use {native_flag}, got:\n{make_proc.stdout}"
    )

    def _build_wheel(outdir: Path, env: dict[str, str]) -> tuple[subprocess.CompletedProcess[str], Path]:
        outdir.mkdir(parents=True, exist_ok=True)
        if _has_module("build.__main__"):
            cmd = [
                sys.executable,
                "-m",
                "build",
                "--wheel",
                "--outdir",
                str(outdir),
                str(checkout),
            ]
            if _can_build_wheel_without_isolation():
                cmd.insert(4, "--no-isolation")
        else:
            cmd = [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "-v",
                "-w",
                str(outdir),
                str(checkout),
            ]
            if _can_build_wheel_without_isolation():
                cmd.insert(4, "--no-build-isolation")
        proc = subprocess.run(cmd, cwd=str(checkout), env=env, capture_output=True, text=True)
        assert proc.returncode == 0, (
            f"Wheel build failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        wheels = list(outdir.glob("openlbm-*.whl"))
        assert len(wheels) == 1, f"Expected 1 wheel in {outdir}, found {wheels}"
        return proc, wheels[0]

    # 2. Build a wheel without ARCH_FLAGS: must recompile with the documented portable CPU baseline
    #    rather than reusing the local `make` native binary.
    baseline_proc, baseline_whl = _build_wheel(tmp_path / "dist_baseline", base_env)
    baseline_log = baseline_proc.stdout + "\n" + baseline_proc.stderr
    assert "Nothing to be done for 'all'" not in baseline_log, (
        f"Wheel build reused stale local make output:\n{baseline_log}"
    )
    assert expected_baseline in baseline_log, (
        f"Expected baseline flag {expected_baseline!r} in wheel build log:\n{baseline_log}"
    )
    assert native_flag not in baseline_log, (
        f"Default wheel build unexpectedly used {native_flag!r}:\n{baseline_log}"
    )
    assert local_lib.stat().st_mtime_ns == local_mtime_ns
    assert hashlib.sha256(local_lib.read_bytes()).hexdigest() == local_sha256

    with zipfile.ZipFile(baseline_whl) as zf:
        assert "openlbm/libopenlbm.so" in zf.namelist()
        baseline_lib_bytes = zf.read("openlbm/libopenlbm.so")

    # 3. Build another wheel with an explicit ARCH_FLAGS override: must recompile fresh into a
    #    distinct isolated output directory and bundle the newly compiled binary.
    override_flags = f"{expected_baseline} -O2"
    override_env = dict(base_env)
    override_env["ARCH_FLAGS"] = override_flags
    override_proc, override_whl = _build_wheel(tmp_path / "dist_override", override_env)
    override_log = override_proc.stdout + "\n" + override_proc.stderr
    assert "Nothing to be done for 'all'" not in override_log, (
        f"Wheel build with changed ARCH_FLAGS reused previous build:\n{override_log}"
    )
    assert override_flags in override_log, (
        f"Expected override flags {override_flags!r} in wheel build log:\n{override_log}"
    )

    with zipfile.ZipFile(override_whl) as zf:
        assert "openlbm/libopenlbm.so" in zf.namelist()
        override_lib_bytes = zf.read("openlbm/libopenlbm.so")

    assert override_lib_bytes != baseline_lib_bytes, (
        "Expected wheel built with overridden ARCH_FLAGS to contain a freshly recompiled binary"
    )
    assert local_lib.stat().st_mtime_ns == local_mtime_ns


def test_space_containing_build_paths_and_sdist_wheel(tmp_path) -> None:
    """Verify Makefile BUILD_DIR with spaces, space-containing checkout paths, and sdist-to-wheel builds."""
    import shutil
    import subprocess
    import sys
    import tarfile
    import zipfile
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent
    spaced_checkout = tmp_path / "openlbm space checkout"
    spaced_checkout.mkdir()

    for filename in ("Makefile", "setup.py", "pyproject.toml", "MANIFEST.in", "README.md", "LICENSE"):
        shutil.copy2(repo_root / filename, spaced_checkout / filename)
    for dirname in ("cpp", "python"):
        shutil.copytree(
            repo_root / dirname,
            spaced_checkout / dirname,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.o", "*.so"),
        )

    # 1. Verify `make -n`, `make`, and `make clean` with an external space-containing BUILD_DIR.
    spaced_build_dir = tmp_path / "openlbm build probe"
    dry_run = subprocess.run(
        ["make", "-n", f"BUILD_DIR={spaced_build_dir}"],
        cwd=str(spaced_checkout),
        capture_output=True,
        text=True,
    )
    assert dry_run.returncode == 0, (
        f"make -n with space BUILD_DIR failed:\nSTDOUT:\n{dry_run.stdout}\nSTDERR:\n{dry_run.stderr}"
    )

    make_run = subprocess.run(
        ["make", f"BUILD_DIR={spaced_build_dir}"],
        cwd=str(spaced_checkout),
        capture_output=True,
        text=True,
    )
    assert make_run.returncode == 0, (
        f"make with space BUILD_DIR failed:\nSTDOUT:\n{make_run.stdout}\nSTDERR:\n{make_run.stderr}"
    )
    assert (spaced_build_dir / "libopenlbm.so").is_file()

    clean_run = subprocess.run(
        ["make", "clean", f"BUILD_DIR={spaced_build_dir}"],
        cwd=str(spaced_checkout),
        capture_output=True,
        text=True,
    )
    assert clean_run.returncode == 0, (
        f"make clean with space BUILD_DIR failed:\nSTDOUT:\n{clean_run.stdout}\nSTDERR:\n{clean_run.stderr}"
    )
    assert not spaced_build_dir.exists()

    # 2. Verify wheel build directly from a checkout path containing spaces (and with space-containing --build-temp).
    wheel_outdir = tmp_path / "wheel out dir"
    wheel_outdir.mkdir()
    wheel_cmd = [
        sys.executable,
        "-m",
        "pip",
        "wheel",
        "--no-deps",
        "-w",
        str(wheel_outdir),
        str(spaced_checkout),
    ]
    if _can_build_wheel_without_isolation():
        wheel_cmd.insert(4, "--no-build-isolation")
    wheel_proc = subprocess.run(
        wheel_cmd,
        cwd=str(spaced_checkout),
        capture_output=True,
        text=True,
    )
    assert wheel_proc.returncode == 0, (
        f"Wheel build from space-containing checkout failed:\nSTDOUT:\n{wheel_proc.stdout}\nSTDERR:\n{wheel_proc.stderr}"
    )
    spaced_wheels = list(wheel_outdir.glob("openlbm-*.whl"))
    assert len(spaced_wheels) == 1
    with zipfile.ZipFile(spaced_wheels[0]) as zf:
        assert "openlbm/libopenlbm.so" in zf.namelist()

    # 3. Verify building an sdist and then building a wheel from that sdist.
    sdist_outdir = tmp_path / "sdist out dir"
    sdist_outdir.mkdir()
    if _has_module("build.__main__"):
        sdist_cmd = [
            sys.executable,
            "-m",
            "build",
            "--sdist",
            "--outdir",
            str(sdist_outdir),
            str(spaced_checkout),
        ]
        if _has_module("setuptools"):
            sdist_cmd.insert(4, "--no-isolation")
    elif _has_module("setuptools"):
        sdist_cmd = [
            sys.executable,
            "-c",
            "import sys; from setuptools import build_meta; build_meta.build_sdist(sys.argv[1])",
            str(sdist_outdir),
        ]
    else:
        pytest.fail(
            "Building an sdist requires either 'build' or 'setuptools' "
            "(install test extras with `python -m pip install -e '.[dev,xarray,grib]'`)."
        )
    sdist_proc = subprocess.run(
        sdist_cmd,
        cwd=str(spaced_checkout),
        capture_output=True,
        text=True,
    )
    assert sdist_proc.returncode == 0, (
        f"sdist build failed:\nSTDOUT:\n{sdist_proc.stdout}\nSTDERR:\n{sdist_proc.stderr}"
    )
    sdists = list(sdist_outdir.glob("openlbm-*.tar.gz"))
    assert len(sdists) == 1
    with tarfile.open(sdists[0], "r:gz") as tf:
        names = tf.getnames()
        assert any(n.endswith("/Makefile") for n in names)
        assert any(n.endswith("/cpp/src/c_api.cpp") for n in names)
        assert not any(n.endswith((".so", ".o")) for n in names)

    sdist_wheel_outdir = tmp_path / "sdist wheel out"
    sdist_wheel_outdir.mkdir()
    sdist_wheel_cmd = [
        sys.executable,
        "-m",
        "pip",
        "wheel",
        "--no-deps",
        "-w",
        str(sdist_wheel_outdir),
        str(sdists[0]),
    ]
    if _can_build_wheel_without_isolation():
        sdist_wheel_cmd.insert(4, "--no-build-isolation")
    sdist_wheel_proc = subprocess.run(
        sdist_wheel_cmd,
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert sdist_wheel_proc.returncode == 0, (
        f"Wheel build from sdist failed:\nSTDOUT:\n{sdist_wheel_proc.stdout}\nSTDERR:\n{sdist_wheel_proc.stderr}"
    )
    sdist_wheels = list(sdist_wheel_outdir.glob("openlbm-*.whl"))
    assert len(sdist_wheels) == 1
    with zipfile.ZipFile(sdist_wheels[0]) as zf:
        assert "openlbm/libopenlbm.so" in zf.namelist()
