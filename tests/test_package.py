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
    ("kwargs", "expected_error"),
    [
        ({"truncation": 0, "nlev": 5}, "truncation must be >= 1"),
        ({"truncation": 4, "nlev": 5, "nlat": 15}, "nlat must be even and >= T + 1"),
        ({"truncation": 4, "nlev": 5, "nlon": 30}, "nlon must be a power of 2 and >= 2*T + 2"),
        (
            {"truncation": 4, "nlev": 2, "sigma": np.array([0.0, 1.0])},
            "all sigma levels must be strictly in (0, 1)",
        ),
        (
            {"truncation": 4, "nlev": 3, "sigma": np.array([0.9, 0.5, 0.7])},
            "sigma levels must be strictly monotonic",
        ),
    ],
)
def test_drylbm_creation_error_propagation(kwargs: dict, expected_error: str) -> None:
    import re

    with pytest.raises(RuntimeError, match=re.escape(expected_error)):
        DryLBM(**kwargs)


def test_creation_error_cleared_on_valid_create_and_null_config() -> None:
    from openlbm.core import get_lib

    lib = get_lib().lib

    # Trigger a creation error and verify thread-local buffer holds the message
    with pytest.raises(RuntimeError, match="truncation must be >= 1"):
        DryLBM(truncation=0, nlev=5)
    assert lib.openlbm_last_error(None) == b"truncation must be >= 1"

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
            with pytest.raises(RuntimeError):
                DryLBM(**kwargs)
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
    assert results["t1"] == b"truncation must be >= 1"
    assert results["t2"] == b"nlat must be even and >= T + 1"
