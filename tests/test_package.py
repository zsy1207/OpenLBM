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
        cwd="/tmp",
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
            "(install test extras with `python -m pip install -e '.[dev,xarray]'`)."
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

