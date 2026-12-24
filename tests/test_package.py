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
        bs_trunc = model.get_basic_state()

        nc_path = tmp_io_dir / "basic_state.nc"
        grib_path = tmp_io_dir / "basic_state.grib2"
        model.to_netcdf(nc_path)
        model.to_grib(grib_path)

        with DryLBM.from_netcdf(nc_path, truncation=21) as m_nc:
            bs_nc = m_nc.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                np.testing.assert_allclose(bs_nc[key], bs_trunc[key], rtol=1e-10, atol=1e-10)

        with DryLBM.from_grib(grib_path, truncation=21) as m_grb:
            bs_grb = m_grb.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                span = max(float(np.ptp(bs_trunc[key])), 1.0)
                max_err = float(np.max(np.abs(bs_grb[key] - bs_trunc[key])))
                assert max_err / span < 1e-4

        # Raw mode (spectral_truncate=False) preserves exact grid inputs
        model.set_basic_state(**bs, spectral_truncate=False)
        bs_raw = model.get_basic_state()
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_allclose(bs_raw[key], bs[key], rtol=1e-12, atol=1e-12)

        raw_nc_path = tmp_io_dir / "basic_state_raw.nc"
        model.to_netcdf(raw_nc_path)
        with DryLBM.from_netcdf(raw_nc_path, truncation=21, spectral_truncate=False) as m_raw:
            bs_nc_raw = m_raw.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                np.testing.assert_allclose(bs_nc_raw[key], bs[key], rtol=1e-10, atol=1e-10)


def test_quadratic_grid_enforcement_and_aliased_opt_in(tmp_io_dir) -> None:
    import warnings
    from conftest import make_zonal_basic_state
    from openlbm.io import write_netcdf

    # T14 requires nlat >= 22 (2*nlat >= 43, even) and nlon >= 64 (power of 2 >= 43)
    with pytest.raises(RuntimeError, match=r"nlat >= 22.*nlon >= 64"):
        DryLBM(truncation=14, nlev=5, nlat=16, nlon=32)

    # Explicit opt-in succeeds and emits a UserWarning about quadratic aliasing
    with pytest.warns(UserWarning, match=r"(?i)aliasing.*22.*64"):
        with DryLBM(
            truncation=14, nlev=5, nlat=16, nlon=32, allow_aliased_grid=True
        ) as aliased:
            assert aliased.truncation == 14
            assert aliased.nlat == 16
            assert aliased.nlon == 32

            # Also verify _from_io_dict (via from_netcdf) rejects by default and warns on opt-in
            bs = make_zonal_basic_state(aliased.lat, aliased.lon, aliased.sigma)
            nc_path = tmp_io_dir / "aliased_t14.nc"
            write_netcdf(
                nc_path, bs, sigma=aliased.sigma, lat=aliased.lat, lon=aliased.lon
            )

    with pytest.raises(RuntimeError, match=r"nlat >= 22.*nlon >= 64"):
        DryLBM.from_netcdf(nc_path, truncation=14)

    with pytest.warns(UserWarning, match=r"(?i)aliasing.*22.*64"):
        with DryLBM.from_netcdf(
            nc_path, truncation=14, allow_aliased_grid=True
        ) as m_aliased:
            assert m_aliased.nlat == 16
            assert m_aliased.nlon == 32

    # A quadratic grid with allow_aliased_grid=True should NOT emit an aliasing warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with DryLBM(
            truncation=14, nlev=5, nlat=22, nlon=64, allow_aliased_grid=True
        ) as quad:
            assert quad.nlat == 22
            assert quad.nlon == 64
    assert not any(issubclass(w.category, UserWarning) for w in caught)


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


def test_package_installed_metadata_and_cli() -> None:
    import importlib.metadata
    import os
    import shutil
    import subprocess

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


def test_cli_allow_aliased_grid_and_no_spectral_truncate(tmp_io_dir) -> None:
    """Verify CLI --allow-aliased-grid and --no-spectral-truncate on solve and integrate."""
    import shutil
    import subprocess
    from conftest import make_gill_heating, make_zonal_basic_state
    from openlbm.io import read_netcdf, write_netcdf

    cli = shutil.which("openlbm")
    assert cli is not None

    # Help text must document both options on solve and integrate
    for subcmd in ("solve", "integrate"):
        help_proc = subprocess.run([cli, subcmd, "--help"], capture_output=True, text=True)
        assert help_proc.returncode == 0
        assert "--allow-aliased-grid" in help_proc.stdout
        assert "--no-spectral-truncate" in help_proc.stdout

    # 1. Sub-quadratic grid (T14 on 16x32): rejected by default, accepted with --allow-aliased-grid
    with pytest.warns(UserWarning, match=r"(?i)aliasing"):
        with DryLBM(truncation=14, nlev=4, nlat=16, nlon=32, allow_aliased_grid=True) as aliased:
            bs = make_zonal_basic_state(aliased.lat, aliased.lon, aliased.sigma)
            Q = make_gill_heating(aliased.lat, aliased.lon, aliased.sigma, amplitude_k_per_day=1.0)
            bs_nc = tmp_io_dir / "cli_aliased_bs.nc"
            forcing_nc = tmp_io_dir / "cli_aliased_forcing.nc"
            write_netcdf(bs_nc, bs, sigma=aliased.sigma, lat=aliased.lat, lon=aliased.lon)
            write_netcdf(
                forcing_nc, {"forcing_T": Q}, sigma=aliased.sigma, lat=aliased.lat, lon=aliased.lon
            )

    out_solve = tmp_io_dir / "cli_aliased_solve.nc"
    proc_reject = subprocess.run(
        [
            cli,
            "solve",
            "-T",
            "14",
            "--basic-state",
            str(bs_nc),
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_solve),
        ],
        capture_output=True,
        text=True,
    )
    assert proc_reject.returncode != 0
    assert "nlat >= 22" in proc_reject.stderr and "nlon >= 64" in proc_reject.stderr

    proc_solve_aliased = subprocess.run(
        [
            cli,
            "solve",
            "-T",
            "14",
            "--basic-state",
            str(bs_nc),
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_solve),
            "--allow-aliased-grid",
            "--tol",
            "1e-6",
            "--max-iter",
            "200",
            "--allow-nonconverged",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_solve_aliased.returncode == 0, (
        f"openlbm solve --allow-aliased-grid failed: {proc_solve_aliased.stderr}"
    )
    assert "aliasing" in proc_solve_aliased.stderr.lower()
    assert out_solve.exists()

    out_int = tmp_io_dir / "cli_aliased_int.nc"
    proc_int_aliased = subprocess.run(
        [
            cli,
            "integrate",
            "-T",
            "14",
            "--basic-state",
            str(bs_nc),
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_int),
            "--allow-aliased-grid",
            "--dt",
            "1800",
            "--nsteps",
            "2",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_int_aliased.returncode == 0, (
        f"openlbm integrate --allow-aliased-grid failed: {proc_int_aliased.stderr}"
    )
    assert "aliasing" in proc_int_aliased.stderr.lower()
    assert out_int.exists()

    # 2. --no-spectral-truncate preserves raw super-truncation basic-state wind in CLI integrate
    with DryLBM(truncation=21, nlev=4) as ref:
        phi = np.deg2rad(ref.lat)
        lam = np.deg2rad(ref.lon)
        u_hi = 10.0 * np.cos(phi)[None, :, None] * np.cos(25.0 * lam)[None, None, :]
        u_hi = np.broadcast_to(u_hi, (4, ref.nlat, ref.nlon)).copy()
        bs_hi = {
            "u": u_hi,
            "v": np.zeros_like(u_hi),
            "T": np.full_like(u_hi, 250.0),
            "ps": np.full((ref.nlat, ref.nlon), 100000.0, dtype=np.float64),
        }
        T_forc = (1.0 / 86400.0) * (np.cos(phi) ** 5)[None, :, None] * np.cos(5.0 * lam)[None, None, :]
        T_forc = np.broadcast_to(T_forc, (4, ref.nlat, ref.nlon)).copy()
        bs_hi_nc = tmp_io_dir / "cli_hi_bs.nc"
        forc_hi_nc = tmp_io_dir / "cli_hi_forc.nc"
        write_netcdf(bs_hi_nc, bs_hi, sigma=ref.sigma, lat=ref.lat, lon=ref.lon)
        write_netcdf(forc_hi_nc, {"forcing_T": T_forc}, sigma=ref.sigma, lat=ref.lat, lon=ref.lon)

    out_trunc = tmp_io_dir / "cli_int_trunc.nc"
    out_raw = tmp_io_dir / "cli_int_raw.nc"
    for extra, out_path in (([], out_trunc), (["--no-spectral-truncate"], out_raw)):
        p = subprocess.run(
            [
                cli,
                "integrate",
                "-T",
                "21",
                "--basic-state",
                str(bs_hi_nc),
                "--forcing",
                str(forc_hi_nc),
                "--output",
                str(out_path),
                "--dt",
                "1800",
                "--nsteps",
                "4",
                *extra,
            ],
            capture_output=True,
            text=True,
        )
        assert p.returncode == 0, f"openlbm integrate {extra} failed: {p.stderr}"

    d_trunc = read_netcdf(out_trunc)["fields"]["T"]
    d_raw = read_netcdf(out_raw)["fields"]["T"]
    # Truncated m=25 wind projects to zero, whereas raw m=25 wind beats with m=5 forcing
    assert float(np.max(np.abs(d_raw - d_trunc))) > 1e-4

    # Also verify solve accepts --no-spectral-truncate cleanly
    out_solve_raw = tmp_io_dir / "cli_solve_raw.nc"
    p_solve_raw = subprocess.run(
        [
            cli,
            "solve",
            "-T",
            "21",
            "--basic-state",
            str(bs_hi_nc),
            "--forcing",
            str(forc_hi_nc),
            "--output",
            str(out_solve_raw),
            "--no-spectral-truncate",
            "--tol",
            "1e-6",
            "--max-iter",
            "100",
            "--allow-nonconverged",
        ],
        capture_output=True,
        text=True,
    )
    assert p_solve_raw.returncode == 0, f"openlbm solve --no-spectral-truncate failed: {p_solve_raw.stderr}"
    assert out_solve_raw.exists()


