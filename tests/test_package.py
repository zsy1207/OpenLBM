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


def test_non_editable_install_bundles_library(tmp_path) -> None:
    """Verify `pip install --no-deps --target` bundles libopenlbm.so and works without OPENLBM_LIB."""
    import importlib.util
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
    if importlib.util.find_spec("setuptools") is not None:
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
        cwd="/tmp",
        env=env,
        capture_output=True,
        text=True,
    )
    assert verify_proc.returncode == 0, (
        f"Isolated import/DryLBM check failed:\nSTDOUT:\n{verify_proc.stdout}\nSTDERR:\n{verify_proc.stderr}"
    )

