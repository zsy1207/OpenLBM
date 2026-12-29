"""Tests for package installation, metadata, and DryLBM lifecycle."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import openlbm
import pytest
from conftest import run_rlimit_as_subprocess
from openlbm import (
    OPENLBM_CONFIG_V2_ABI_VERSION,
    DryLBM,
    OpenLBMConfig,
    OpenLBMConfigV2,
    VerticalScheme,
)
from openlbm.core import get_lib
from openlbm.model import MAX_TRUNCATION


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


def test_wheel_dependency_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    import openlbm_build_metadata as provider

    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib

    path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    settings = config["tool"]["dynamic-metadata"][0]
    monkeypatch.delenv("OPENLBM_MANYLINUX2014", raising=False)
    modern = provider.dynamic_metadata(settings, config["project"])
    monkeypatch.setenv("OPENLBM_MANYLINUX2014", "1")
    legacy = provider.dynamic_metadata(settings, config["project"])
    assert modern["requires-python"] == ">=3.10"
    assert set(modern["dependencies"]) == {
        "numpy>=1.24",
        "netCDF4>=1.6",
        "xarray>=2023.1",
        "eccodes>=2.43.0",
    }
    assert legacy["requires-python"] == ">=3.10,<3.13"
    assert set(legacy["dependencies"]) == {
        "numpy>=1.24,<2.3",
        "netCDF4>=1.6,<=1.7.2",
        "cftime>=1.6.2,<=1.6.5",
        "xarray>=2023.1",
        "pandas>=2.1,<=2.3.2",
        "eccodes==2.38.3",
    }
    for profile, scipy in ((modern, "scipy>=1.10"), (legacy, "scipy>=1.10,<1.17")):
        extras = profile["optional-dependencies"]
        assert set(extras) == {"aim", "dev", "grib", "xarray"}
        assert extras["aim"] == [scipy] and scipy in extras["dev"]
        for name in ("grib", "xarray"):
            assert len(extras[name]) == 1 and extras[name][0] in profile["dependencies"]
    assert provider.dynamic_wheel(settings) == {"requires-python": True, "dependencies": True}


def test_package_exports() -> None:
    expected_version = _pyproject_version()
    assert hasattr(openlbm, "__version__")
    assert openlbm.__version__ == expected_version
    for sym in (
        "DryLBM",
        "SolveInfo",
        "SolverType",
        "TimeScheme",
        "VerticalScheme",
        "GridSizingMode",
        "OPENLBM_CONFIG_V2_ABI_VERSION",
        "OpenLBMConfig",
        "OpenLBMConfigV2",
        "read_netcdf",
        "write_netcdf",
        "read_grib",
        "write_grib",
    ):
        assert hasattr(openlbm, sym), f"Missing public symbol {sym}"
    assert int(VerticalScheme.SIMMONS_BURRIDGE) == 0
    assert int(VerticalScheme.LEGACY_MIDPOINT) == 1


def test_precommit_ruff_check_hook() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    precommit_text = (repo_root / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    try:
        import yaml
    except ModuleNotFoundError:
        assert re.search(r"(?m)^\s*-\s+id:\s+ruff-check\s*$", precommit_text)
        assert not re.search(r"(?m)^\s*-\s+id:\s+ruff\s*$", precommit_text)
    else:
        precommit = yaml.safe_load(precommit_text)
        ruff_repos = [
            repo
            for repo in precommit.get("repos", [])
            if "astral-sh/ruff-pre-commit" in str(repo.get("repo", ""))
        ]
        assert len(ruff_repos) == 1
        hooks = ruff_repos[0].get("hooks", [])
        hook_ids = [hook.get("id") for hook in hooks]
        assert "ruff-check" in hook_ids
        assert "ruff-format" in hook_ids
        assert "ruff" not in hook_ids
        ruff_check_hook = next(hook for hook in hooks if hook.get("id") == "ruff-check")
        assert ruff_check_hook.get("args") == ["--fix"]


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


def test_drylbm_basic_state_netcdf_roundtrip(tmp_io_dir) -> None:
    from conftest import make_zonal_basic_state

    with DryLBM(truncation=21, nlev=10) as model:
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma)
        model.set_basic_state(**bs)

        nc_path = tmp_io_dir / "basic_state.nc"
        model.to_netcdf(nc_path)

        with DryLBM.from_netcdf(nc_path, truncation=21) as m_nc:
            bs_nc = m_nc.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                np.testing.assert_allclose(bs_nc[key], bs[key], rtol=1e-10, atol=1e-10)


@pytest.mark.grib
def test_drylbm_basic_state_grib_roundtrip(tmp_io_dir) -> None:
    from conftest import make_zonal_basic_state

    with DryLBM(truncation=21, nlev=10) as model:
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma)
        model.set_basic_state(**bs)

        grib_path = tmp_io_dir / "basic_state.grib2"
        model.to_grib(grib_path)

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

    with (
        DryLBM(truncation=5, nlev=10, sigma=sigma_asc) as m_asc,
        DryLBM(truncation=5, nlev=10, sigma=sigma_desc) as m_desc,
    ):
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
    import subprocess
    import sys

    from conftest import find_installed_openlbm_cli

    expected_version = _pyproject_version()
    installed_version = importlib.metadata.version("openlbm")
    assert installed_version == expected_version == openlbm.__version__
    with DryLBM(truncation=7, nlev=5) as model:
        assert model.version == installed_version

    console_scripts = importlib.metadata.entry_points(group="console_scripts")
    assert any(ep.name == "openlbm" for ep in console_scripts), (
        "openlbm console_scripts entry point not registered in package metadata"
    )

    cli = find_installed_openlbm_cli()
    assert cli is not None, f"Installed 'openlbm' console script not found for {sys.executable}"

    # Verify installed console script and direct `import openlbm` work outside the repo without PYTHONPATH
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [str(cli), "info", "-T", "21", "-L", "10"],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"openlbm info failed: {proc.stderr}"
    assert "T21L10" in proc.stdout

    imp = subprocess.run(
        [sys.executable, "-c", "import openlbm; print(openlbm.__version__)"],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert imp.returncode == 0, f"import openlbm from {tmp_path} failed: {imp.stderr}"
    assert imp.stdout.strip() == installed_version

    # Verify installed console script --help
    help_proc = subprocess.run(
        [str(cli), "--help"],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert help_proc.returncode == 0
    assert "solve" in help_proc.stdout and "integrate" in help_proc.stdout


def test_cli_solve_real_run(tmp_io_dir) -> None:
    """Verify `openlbm solve` runs end-to-end on a real forcing file and writes NetCDF4 output."""
    import subprocess

    from conftest import make_gill_heating, resolve_openlbm_cli
    from openlbm.io import read_netcdf, write_netcdf

    cli = resolve_openlbm_cli()

    with DryLBM(truncation=10, nlev=5) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        forcing_nc = tmp_io_dir / "forcing_t10l5.nc"
        out_nc = tmp_io_dir / "response_t10l5.nc"
        write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=model.sigma, lat=model.lat, lon=model.lon)

    proc = subprocess.run(
        [
            *cli,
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
        check=False,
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


def test_vertical_config_defaults_and_validation() -> None:
    """Verify v0.1 ABI preservation, v2 versioned/sized config defaults, and validation."""
    import ctypes

    lib = get_lib().lib

    # 1. v0.1 OpenLBMConfig ABI must remain unchanged (128 bytes on LP64) alongside
    #    preserved 160-byte (pre-hdiff), 168-byte (pre-grid_sizing), and 176-byte (current) V2 layouts
    if ctypes.sizeof(ctypes.c_void_p) == 8 and ctypes.sizeof(ctypes.c_int) == 4:
        from openlbm.core import (
            OPENLBM_CONFIG_V2_PRE_GRID_SIZING_SIZE,
            OPENLBM_CONFIG_V2_PRE_HDIFF_SIZE,
        )

        assert ctypes.sizeof(OpenLBMConfig) == 128
        assert OPENLBM_CONFIG_V2_PRE_HDIFF_SIZE == 160
        assert OPENLBM_CONFIG_V2_PRE_GRID_SIZING_SIZE == 168
        assert ctypes.sizeof(OpenLBMConfigV2) == 176

    cfg_v1 = OpenLBMConfig()
    lib.openlbm_default_config(ctypes.byref(cfg_v1), 3, 20)
    h_v1 = lib.openlbm_create(ctypes.byref(cfg_v1))
    assert h_v1, "v0.1 openlbm_create must succeed"
    try:
        dsigma_v1 = np.empty(20, dtype=np.float64)
        assert (
            lib.openlbm_get_vertical_grid(
                h_v1, None, dsigma_v1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), None, None
            )
            == 0
        )
        # v0.1 entry point preserves legacy midpoint top-layer thickness (~0.016589505)
        assert abs(float(dsigma_v1[-1]) - 0.016589505) < 1e-8
    finally:
        lib.openlbm_destroy(h_v1)

    # 2. v2 versioned/sized config defaults to Simmons-Burridge and validates struct_size/abi_version
    cfg_zero = OpenLBMConfigV2()
    assert cfg_zero.vertical_scheme == int(VerticalScheme.SIMMONS_BURRIDGE) == 0
    assert cfg_zero.allow_aliased_grid == 0
    assert not bool(cfg_zero.sigma_half)

    # Reject struct_size smaller than OPENLBM_CONFIG_V2_MIN_SIZE or NULL cfg
    assert lib.openlbm_default_config_v2(ctypes.byref(cfg_zero), 128, 21, 20) == -1
    assert lib.openlbm_default_config_v2(None, ctypes.sizeof(OpenLBMConfigV2), 21, 20) == -1

    cfg_def = OpenLBMConfigV2()
    assert lib.openlbm_default_config_v2(ctypes.byref(cfg_def), ctypes.sizeof(cfg_def), 3, 20) == 0
    assert cfg_def.struct_size == ctypes.sizeof(OpenLBMConfigV2)
    assert cfg_def.abi_version == OPENLBM_CONFIG_V2_ABI_VERSION
    assert cfg_def.vertical_scheme == int(VerticalScheme.SIMMONS_BURRIDGE) == 0
    assert cfg_def.allow_aliased_grid == 0
    assert not bool(cfg_def.sigma_half)

    h_v2 = lib.openlbm_create_v2(ctypes.byref(cfg_def))
    assert h_v2, "v2 openlbm_create_v2 must succeed"
    try:
        dsigma_v2 = np.empty(20, dtype=np.float64)
        assert (
            lib.openlbm_get_vertical_grid(
                h_v2, None, dsigma_v2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), None, None
            )
            == 0
        )
        # v2 entry point defaults to Simmons-Burridge with exact CCSR/NIES L20 top-layer thickness 0.02
        assert abs(float(dsigma_v2[-1]) - 0.02) < 1e-15
    finally:
        lib.openlbm_destroy(h_v2)

    cfg_bad_size = OpenLBMConfigV2()
    assert (
        lib.openlbm_default_config_v2(
            ctypes.byref(cfg_bad_size), ctypes.sizeof(cfg_bad_size), 3, 20
        )
        == 0
    )
    cfg_bad_size.struct_size = 128
    assert not lib.openlbm_create_v2(ctypes.byref(cfg_bad_size))
    assert b"struct_size" in (lib.openlbm_last_error(None) or b"")

    cfg_bad_ver = OpenLBMConfigV2()
    assert (
        lib.openlbm_default_config_v2(ctypes.byref(cfg_bad_ver), ctypes.sizeof(cfg_bad_ver), 3, 20)
        == 0
    )
    cfg_bad_ver.abi_version = 999
    assert not lib.openlbm_create_v2(ctypes.byref(cfg_bad_ver))
    assert b"abi_version" in (lib.openlbm_last_error(None) or b"")

    sigma_5 = np.array([0.9, 0.7, 0.5, 0.3, 0.1], dtype=np.float64)

    # Wrong length -> ValueError
    with pytest.raises(ValueError, match="shape"):
        DryLBM(truncation=10, nlev=5, sigma=sigma_5, sigma_half=np.array([1.0, 0.8, 0.6, 0.4, 0.0]))

    # Non-monotonic -> ValueError in Python, NULL from C API
    sh_nonmono = np.array([1.0, 0.8, 0.85, 0.4, 0.2, 0.0], dtype=np.float64)
    with pytest.raises(ValueError, match="monotonic"):
        DryLBM(truncation=10, nlev=5, sigma=sigma_5, sigma_half=sh_nonmono)

    # Duplicate value -> ValueError
    sh_dup = np.array([1.0, 0.8, 0.6, 0.6, 0.2, 0.0], dtype=np.float64)
    with pytest.raises(ValueError, match="monotonic"):
        DryLBM(truncation=10, nlev=5, sigma=sigma_5, sigma_half=sh_dup)

    # Bad endpoints -> ValueError
    sh_bad_end = np.array([0.98, 0.8, 0.6, 0.4, 0.2, 0.0], dtype=np.float64)
    with pytest.raises(ValueError, match="endpoints"):
        DryLBM(truncation=10, nlev=5, sigma=sigma_5, sigma_half=sh_bad_end)

    # Unbracketed full level -> ValueError
    sh_unbracketed = np.array([1.0, 0.95, 0.6, 0.4, 0.2, 0.0], dtype=np.float64)
    with pytest.raises(ValueError, match="bracket"):
        DryLBM(truncation=10, nlev=5, sigma=sigma_5, sigma_half=sh_unbracketed)

    # Non-finite value -> ValueError
    sh_nan = np.array([1.0, 0.8, np.nan, 0.4, 0.2, 0.0], dtype=np.float64)
    with pytest.raises(ValueError, match="finite"):
        DryLBM(truncation=10, nlev=5, sigma=sigma_5, sigma_half=sh_nan)

    # Invalid vertical_scheme -> ValueError
    with pytest.raises(ValueError, match="vertical_scheme"):
        DryLBM(truncation=10, nlev=5, vertical_scheme=99)

    # Direct C API openlbm_create_v2 must return NULL for invalid sigma_half and vertical_scheme
    c_dp = ctypes.POINTER(ctypes.c_double)
    for bad_sh in (sh_nonmono, sh_bad_end, sh_unbracketed, sh_nan):
        cfg = OpenLBMConfigV2()
        assert lib.openlbm_default_config_v2(ctypes.byref(cfg), ctypes.sizeof(cfg), 10, 5) == 0
        cfg.sigma = sigma_5.ctypes.data_as(c_dp)
        cfg.sigma_half = bad_sh.ctypes.data_as(c_dp)
        assert not lib.openlbm_create_v2(ctypes.byref(cfg))

    cfg_bad_scheme = OpenLBMConfigV2()
    assert (
        lib.openlbm_default_config_v2(
            ctypes.byref(cfg_bad_scheme), ctypes.sizeof(cfg_bad_scheme), 10, 5
        )
        == 0
    )
    cfg_bad_scheme.vertical_scheme = 99
    assert not lib.openlbm_create_v2(ctypes.byref(cfg_bad_scheme))


def test_experimental_weak_ft_damping_preset_and_default_compatibility() -> None:
    """Verify 'experimental_weak_ft' preset profiles and that 'default' remains unchanged."""
    day = 86400.0
    with (
        DryLBM(truncation=21, nlev=20) as m_default,
        DryLBM(truncation=21, nlev=20, damping_preset="default") as m_default_explicit,
        DryLBM(truncation=21, nlev=20, damping_preset="experimental_weak_ft") as m_exp,
    ):
        assert m_default.damping_preset == "default"
        assert m_default.hdiff_efold_sec == pytest.approx(86400.0)
        assert m_exp.damping_preset == "experimental_weak_ft"
        assert m_exp.hdiff_efold_sec == pytest.approx(21600.0)

        d_def = m_default.get_damping_profiles()
        d_def_exp = m_default_explicit.get_damping_profiles()
        d_exp = m_exp.get_damping_profiles()
        sigma = m_exp.sigma

        # Explicit "default" matches omitted preset identically
        for key in ("rayleigh_vor", "rayleigh_div", "newtonian_T"):
            np.testing.assert_allclose(d_def[key], d_def_exp[key], rtol=0.0, atol=0.0)

        # Default free-tropospheric baselines remain 20-day momentum / 15-day thermal
        k_free = int(np.argmin(np.abs(sigma - 0.30)))
        assert d_def["rayleigh_vor"][k_free] == pytest.approx(1.0 / (20.0 * day), rel=1e-12)
        assert d_def["rayleigh_div"][k_free] == pytest.approx(1.0 / (20.0 * day), rel=1e-12)
        assert d_def["newtonian_T"][k_free] == pytest.approx(1.0 / (15.0 * day), rel=1e-12)

        # experimental_weak_ft applies identical profile to vor, div, and T
        np.testing.assert_allclose(d_exp["rayleigh_vor"], d_exp["rayleigh_div"], rtol=0.0, atol=0.0)
        np.testing.assert_allclose(d_exp["rayleigh_vor"], d_exp["newtonian_T"], rtol=0.0, atol=0.0)
        r = d_exp["rayleigh_vor"]

        # Lowest 4 levels (sigma >= 0.899, covering L20's 0.89988..0.995): 1-day PBL damping
        for k in range(4):
            assert r[k] == pytest.approx(1.0 / (1.0 * day), rel=1e-12)

        # Transition levels near sigma = 0.83 (5 days) and sigma = 0.74 (15 days)
        k_83 = int(np.argmin(np.abs(sigma - 0.83)))
        k_74 = int(np.argmin(np.abs(sigma - 0.74)))
        assert r[k_83] == pytest.approx(1.0 / (5.0 * day), rel=1e-12)
        assert r[k_74] == pytest.approx(1.0 / (15.0 * day), rel=1e-12)

        # Free troposphere (0.059 <= sigma <= 0.65): 30-day damping
        free_mask = (sigma >= 0.059) & (sigma <= 0.65)
        assert np.sum(free_mask) >= 8
        np.testing.assert_allclose(r[free_mask], 1.0 / (30.0 * day), rtol=1e-12)

        # Stratospheric sponge at top levels: much stronger than free troposphere
        assert r[-1] >= 1.0 / (1.0 * day)
        assert r[-2] >= 1.0 / (2.0 * day)
        assert r[-1] > r[-2] > r[k_free]


def test_experimental_weak_ft_damping_preset_overrides_custom_sigma_and_validation() -> None:
    """Verify overrides take precedence, custom/non-20 sigma grids interpolate, and invalid presets fail."""
    day = 86400.0

    # Unknown preset (including old misleading name) raises ValueError
    for bad_name in ("invalid_preset", "wk2000"):
        with pytest.raises(ValueError, match="damping_preset"):
            DryLBM(truncation=10, nlev=5, damping_preset=bad_name)

    # Non-20-level and custom sigma grid (ascending order), including midpoint interpolation
    mid_74_83 = 0.5 * (0.74468 + 0.82977)
    custom_sigma = np.array(
        [0.008, 0.025, 0.30, 0.74468, mid_74_83, 0.82977, 0.90, 0.98],
        dtype=np.float64,
    )
    with DryLBM(
        truncation=10,
        nlev=len(custom_sigma),
        sigma=custom_sigma,
        damping_preset="experimental_weak_ft",
    ) as m:
        r = m.get_damping_profiles()["rayleigh_vor"]
        assert m.hdiff_efold_sec == pytest.approx(21600.0)
        assert r[0] == pytest.approx(1.0 / (0.5 * day), rel=1e-12)
        assert r[1] == pytest.approx(1.0 / (1.0 * day), rel=1e-12)
        assert r[2] == pytest.approx(1.0 / (30.0 * day), rel=1e-12)
        assert r[3] == pytest.approx(1.0 / (15.0 * day), rel=1e-12)
        assert r[4] == pytest.approx(1.0 / (10.0 * day), rel=1e-12)
        assert r[5] == pytest.approx(1.0 / (5.0 * day), rel=1e-12)
        assert r[6] == pytest.approx(1.0 / (1.0 * day), rel=1e-12)
        assert r[7] == pytest.approx(1.0 / (1.0 * day), rel=1e-12)

    # Explicit overrides take precedence over experimental_weak_ft preset
    custom_vor = np.full(10, 1.0 / (7.0 * day), dtype=np.float64)
    custom_div = np.full(10, 1.0 / (9.0 * day), dtype=np.float64)
    custom_T = np.full(10, 1.0 / (11.0 * day), dtype=np.float64)
    with (
        DryLBM(
            truncation=10,
            nlev=10,
            damping_preset="experimental_weak_ft",
            rayleigh_vor=custom_vor,
            hdiff_efold_sec=43200.0,
        ) as m_partial,
        DryLBM(
            truncation=10,
            nlev=10,
            damping_preset="experimental_weak_ft",
        ) as m_ref,
    ):
        assert m_partial.hdiff_efold_sec == pytest.approx(43200.0)
        d_part = m_partial.get_damping_profiles()
        d_ref = m_ref.get_damping_profiles()
        np.testing.assert_allclose(d_part["rayleigh_vor"], custom_vor, rtol=1e-12)
        np.testing.assert_allclose(d_part["rayleigh_div"], d_ref["rayleigh_div"], rtol=1e-12)
        np.testing.assert_allclose(d_part["newtonian_T"], d_ref["newtonian_T"], rtol=1e-12)

    with DryLBM(
        truncation=10,
        nlev=10,
        damping_preset="experimental_weak_ft",
        rayleigh_vor=custom_vor,
        rayleigh_div=custom_div,
        newtonian_T=custom_T,
    ) as m_all:
        assert m_all.hdiff_efold_sec == pytest.approx(21600.0)
        d_all = m_all.get_damping_profiles()
        np.testing.assert_allclose(d_all["rayleigh_vor"], custom_vor, rtol=1e-12)
        np.testing.assert_allclose(d_all["rayleigh_div"], custom_div, rtol=1e-12)
        np.testing.assert_allclose(d_all["newtonian_T"], custom_T, rtol=1e-12)


def test_experimental_weak_ft_damping_preset_from_netcdf_xarray_and_cli(tmp_io_dir) -> None:
    """Verify damping_preset forwards through from_netcdf, from_xarray, and CLI solve/integrate."""
    import subprocess

    from conftest import make_gill_heating, make_zonal_basic_state, resolve_openlbm_cli
    from openlbm.io import read_netcdf, write_netcdf

    with DryLBM(truncation=10, nlev=5) as model:
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma)
        model.set_basic_state(**bs)
        nc_bs = tmp_io_dir / "bs_t10l5.nc"
        model.to_netcdf(nc_bs)
        ds = model.to_xarray()

        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        forcing_nc = tmp_io_dir / "forcing_exp_t10l5.nc"
        write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=model.sigma, lat=model.lat, lon=model.lon)

    with (
        DryLBM.from_netcdf(nc_bs, truncation=10, damping_preset="experimental_weak_ft") as m_nc,
        DryLBM.from_xarray(ds, truncation=10, damping_preset="experimental_weak_ft") as m_xr,
        DryLBM(truncation=10, nlev=5, damping_preset="experimental_weak_ft") as m_direct,
    ):
        assert m_nc.damping_preset == "experimental_weak_ft"
        assert m_nc.hdiff_efold_sec == pytest.approx(21600.0)
        assert m_xr.damping_preset == "experimental_weak_ft"
        assert m_xr.hdiff_efold_sec == pytest.approx(21600.0)
        np.testing.assert_allclose(
            m_nc.get_damping_profiles()["rayleigh_vor"],
            m_direct.get_damping_profiles()["rayleigh_vor"],
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            m_xr.get_damping_profiles()["rayleigh_vor"],
            m_direct.get_damping_profiles()["rayleigh_vor"],
            rtol=1e-12,
        )

    cli = resolve_openlbm_cli()

    out_solve_def = tmp_io_dir / "solve_def.nc"
    out_solve_exp = tmp_io_dir / "solve_exp.nc"
    out_int_exp = tmp_io_dir / "int_exp.nc"

    for preset, out_path in (("default", out_solve_def), ("experimental_weak_ft", out_solve_exp)):
        proc = subprocess.run(
            [
                *cli,
                "solve",
                "-T",
                "10",
                "-L",
                "5",
                "--forcing",
                str(forcing_nc),
                "--output",
                str(out_path),
                "--damping-preset",
                preset,
                "--tol",
                "1e-8",
                "--max-iter",
                "300",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, (
            f"openlbm solve ({preset}) failed: {proc.stderr}\n{proc.stdout}"
        )
        assert "converged=True" in proc.stdout

    # experimental_weak_ft steady solution must differ from default due to different damping timescales
    u_def = read_netcdf(out_solve_def)["fields"]["u"]
    u_exp = read_netcdf(out_solve_exp)["fields"]["u"]
    assert not np.allclose(u_def, u_exp, rtol=1e-2)

    proc_int = subprocess.run(
        [
            *cli,
            "integrate",
            "-T",
            "10",
            "-L",
            "5",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_int_exp),
            "--damping-preset",
            "experimental_weak_ft",
            "--dt",
            "1800",
            "--nsteps",
            "8",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_int.returncode == 0, (
        f"openlbm integrate (experimental_weak_ft) failed: {proc_int.stderr}\n{proc_int.stdout}"
    )
    assert out_int_exp.exists() and out_int_exp.stat().st_size > 0


def test_v010_library_compatibility_without_new_damping_symbol(monkeypatch) -> None:
    """Default mode must work against an older v0.1.0 libopenlbm.so lacking the new preset symbol."""
    import ctypes

    from openlbm.core import OpenLBMLib, find_library

    real_cdll = ctypes.CDLL
    real_path = find_library()

    class _V010LibProxy:
        """Proxy over the real libopenlbm.so that hides post-v0.1.0 symbols."""

        def __init__(self, path: str) -> None:
            self._real = real_cdll(path)

        def __getattr__(self, name: str):
            if name == "openlbm_experimental_weak_ft_damping_profiles":
                raise AttributeError(f"undefined symbol: {name}")
            return getattr(self._real, name)

    monkeypatch.setattr("openlbm.core.ctypes.CDLL", _V010LibProxy)

    core = OpenLBMLib(real_path)
    assert core.has_experimental_weak_ft_damping is False

    # Default mode (implicit and explicit) must succeed end-to-end on the v0.1.0-like library
    with (
        DryLBM(truncation=4, nlev=5, lib_path=real_path) as m_default,
        DryLBM(truncation=4, nlev=5, damping_preset="default", lib_path=real_path) as m_explicit,
    ):
        m_default.set_basic_state_rest()
        x = np.zeros(m_default.state_size, dtype=np.float64)
        x[4] = 1.0
        y = m_default.apply_operator(x)
        assert np.all(np.isfinite(y))
        assert y[4] < 0.0
        np.testing.assert_allclose(
            m_default.get_damping_profiles()["rayleigh_vor"],
            m_explicit.get_damping_profiles()["rayleigh_vor"],
            rtol=0.0,
            atol=0.0,
        )

    # Requesting the new preset on the old library must raise a clear RuntimeError
    with pytest.raises(RuntimeError, match="openlbm_experimental_weak_ft_damping_profiles"):
        DryLBM(truncation=4, nlev=5, damping_preset="experimental_weak_ft", lib_path=real_path)


def test_experimental_weak_ft_damping_profiles_nlev_bounds_and_sentinels() -> None:
    """Verify openlbm_experimental_weak_ft_damping_profiles enforces 1 <= nlev <= MAX_NLEV
    before allocation/read for both explicit sigma and NULL sigma, preserving output sentinels."""
    import ctypes

    from openlbm.core import get_lib
    from openlbm.model import MAX_NLEV

    double_p = ctypes.POINTER(ctypes.c_double)
    fn = get_lib().get_experimental_weak_ft_damping_profiles_fn()
    assert fn is not None

    too_many = MAX_NLEV + 1
    sigma_over = np.linspace(0.999, 0.001, too_many, dtype=np.float64)
    sentinel_efold = -12345.0

    # Explicit 4097-element sigma with only hdiff_efold_sec output
    efold = ctypes.c_double(sentinel_efold)
    rc = fn(
        too_many,
        sigma_over.ctypes.data_as(double_p),
        double_p(),
        double_p(),
        double_p(),
        ctypes.byref(efold),
    )
    assert rc == -1
    assert efold.value == sentinel_efold

    # Explicit 4097-element sigma and NULL sigma with all output buffers populated with sentinels
    r_vor = np.full(too_many, -1.5, dtype=np.float64)
    r_div = np.full(too_many, -2.5, dtype=np.float64)
    n_T = np.full(too_many, -3.5, dtype=np.float64)
    for bad_nlev, sig_ptr in (
        (too_many, sigma_over.ctypes.data_as(double_p)),
        (too_many, double_p()),
        (0, double_p()),
        (-4, double_p()),
    ):
        efold = ctypes.c_double(sentinel_efold)
        rc = fn(
            bad_nlev,
            sig_ptr,
            r_vor.ctypes.data_as(double_p),
            r_div.ctypes.data_as(double_p),
            n_T.ctypes.data_as(double_p),
            ctypes.byref(efold),
        )
        assert rc == -1
        assert efold.value == sentinel_efold
        assert np.all(r_vor == -1.5)
        assert np.all(r_div == -2.5)
        assert np.all(n_T == -3.5)

    # Boundary nlev == MAX_NLEV succeeds for both explicit sigma and NULL sigma
    sigma_max = np.linspace(0.999, 0.001, MAX_NLEV, dtype=np.float64)
    for sig_ptr in (sigma_max.ctypes.data_as(double_p), double_p()):
        efold = ctypes.c_double(sentinel_efold)
        rc = fn(MAX_NLEV, sig_ptr, double_p(), double_p(), double_p(), ctypes.byref(efold))
        assert rc == 0
        assert efold.value == pytest.approx(21600.0)

    # Python DryLBM validates dimensions, num_threads, and hdiff_order before library initialization
    with pytest.raises(ValueError, match="nlev"):
        DryLBM(
            truncation=4,
            nlev=too_many,
            damping_preset="experimental_weak_ft",
            lib_path="/nonexistent/libopenlbm.so",
        )
    with pytest.raises(ValueError, match="num_threads"):
        DryLBM(
            truncation=4,
            nlev=5,
            num_threads=-1,
            damping_preset="experimental_weak_ft",
            lib_path="/nonexistent/libopenlbm.so",
        )
    with pytest.raises(ValueError, match="hdiff_order"):
        DryLBM(
            truncation=4,
            nlev=5,
            hdiff_order=-1,
            damping_preset="experimental_weak_ft",
            lib_path="/nonexistent/libopenlbm.so",
        )


def test_experimental_weak_ft_lazy_binding_thread_safety(monkeypatch) -> None:
    """Simultaneous first-use must never observe a false missing symbol while another thread binds."""
    import ctypes
    import threading

    from openlbm.core import OpenLBMLib, find_library

    real_cdll = ctypes.CDLL
    real_path = find_library()

    entered_getattr = threading.Event()
    release_getattr = threading.Event()
    lookup_count = 0
    lookup_lock = threading.Lock()

    class _SlowBindLibProxy:
        """Proxy over the real libopenlbm.so that pauses first lookup of the preset symbol."""

        def __init__(self, path: str) -> None:
            self._real = real_cdll(path)

        def __getattr__(self, name: str):
            nonlocal lookup_count
            if name == "openlbm_experimental_weak_ft_damping_profiles":
                with lookup_lock:
                    lookup_count += 1
                entered_getattr.set()
                assert release_getattr.wait(timeout=5.0), "timed out waiting to release getattr"
            return getattr(self._real, name)

    monkeypatch.setattr("openlbm.core.ctypes.CDLL", _SlowBindLibProxy)

    core = OpenLBMLib(real_path)

    results: dict[str, tuple[bool, object]] = {}
    errors: list[BaseException] = []

    def worker(label: str) -> None:
        try:
            fn = core.get_experimental_weak_ft_damping_profiles_fn()
            has_sym = core.has_experimental_weak_ft_damping
            results[label] = (has_sym, fn)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=("t1",))
    t2 = threading.Thread(target=worker, args=("t2",))
    t3 = threading.Thread(target=worker, args=("t3",))

    t1.start()
    assert entered_getattr.wait(timeout=5.0), "t1 did not reach getattr"

    # Start concurrent callers while t1 is paused inside getattr
    t2.start()
    t3.start()

    # Neither t2 nor t3 may prematurely finish with False / None while t1 is still binding
    t2.join(timeout=0.1)
    t3.join(timeout=0.1)
    assert t2.is_alive() and t3.is_alive()
    assert "t2" not in results and "t3" not in results

    release_getattr.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    t3.join(timeout=5.0)

    assert not errors
    assert lookup_count == 1
    assert set(results.keys()) == {"t1", "t2", "t3"}
    fn_ref = results["t1"][1]
    assert fn_ref is not None
    assert fn_ref.restype == ctypes.c_int
    assert fn_ref.argtypes is not None and len(fn_ref.argtypes) == 6
    for label in ("t1", "t2", "t3"):
        has_sym, fn = results[label]
        assert has_sym is True
        assert fn is fn_ref


def test_cli_rejects_unstable_integration_before_writing(tmp_io_dir: Path) -> None:
    from conftest import resolve_openlbm_cli
    from openlbm.io import write_netcdf

    forcing = tmp_io_dir / "forcing.nc"
    out = tmp_io_dir / "previous.nc"
    out.write_bytes(b"previous run")
    with DryLBM(5, 3) as model:
        q = np.random.default_rng(0).normal(size=(3, model.nlat, model.nlon)) * 1e-5
        write_netcdf(forcing, {"forcing_T": q}, sigma=model.sigma, lat=model.lat, lon=model.lon)

    # One-day explicit steps are deliberately outside the RK4 stability region.
    proc = subprocess.run(
        [
            *resolve_openlbm_cli(),
            "integrate",
            "-T",
            "5",
            "-L",
            "3",
            "--scheme",
            "rk4",
            "--dt",
            "86400",
            "--nsteps",
            "100",
            "--forcing",
            str(forcing),
            "--output",
            str(out),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "non-finite" in proc.stderr and "Integrated" not in proc.stdout
    assert out.read_bytes() == b"previous run"


def test_cli_integrate_real_run(tmp_io_dir) -> None:
    """Verify `openlbm integrate` runs end-to-end and writes NetCDF4 output."""
    import subprocess

    from conftest import make_gill_heating, resolve_openlbm_cli
    from openlbm.io import read_netcdf, write_netcdf

    cli = resolve_openlbm_cli()

    with DryLBM(truncation=10, nlev=5) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        forcing_nc = tmp_io_dir / "forcing_int_t10l5.nc"
        out_nc = tmp_io_dir / "integrated_t10l5.nc"
        write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=model.sigma, lat=model.lat, lon=model.lon)

    proc = subprocess.run(
        [
            *cli,
            "integrate",
            "-T",
            "10",
            "-L",
            "5",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_nc),
            "--dt",
            "1800",
            "--nsteps",
            "4",
            "--scheme",
            "semi_implicit",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"openlbm integrate failed: {proc.stderr}\n{proc.stdout}"
    assert "Integrated T10L5 (semi_implicit" in proc.stdout
    assert out_nc.exists() and out_nc.stat().st_size > 0
    out_data = read_netcdf(out_nc)
    for var in ("u", "v", "T", "ps"):
        assert var in out_data["fields"]
        assert np.all(np.isfinite(out_data["fields"][var]))


@pytest.mark.grib
def test_cli_integrate_grib_real_run(tmp_io_dir) -> None:
    """Verify `openlbm integrate` runs end-to-end and writes GRIB2 output."""
    import subprocess

    from conftest import make_gill_heating, resolve_openlbm_cli
    from openlbm.io import read_grib, write_netcdf

    cli = resolve_openlbm_cli()

    with DryLBM(truncation=10, nlev=5) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        forcing_nc = tmp_io_dir / "forcing_int_grib_t10l5.nc"
        out_grib = tmp_io_dir / "integrated_t10l5.grib2"
        write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=model.sigma, lat=model.lat, lon=model.lon)

    proc = subprocess.run(
        [
            *cli,
            "integrate",
            "-T",
            "10",
            "-L",
            "5",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_grib),
            "--dt",
            "1800",
            "--nsteps",
            "4",
            "--scheme",
            "semi_implicit",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"openlbm integrate (GRIB2) failed: {proc.stderr}\n{proc.stdout}"
    assert "Integrated T10L5 (semi_implicit" in proc.stdout
    assert out_grib.exists() and out_grib.stat().st_size > 0
    out_data = read_grib(out_grib)
    for var in ("u", "v", "T", "ps"):
        assert var in out_data["fields"]
        assert np.all(np.isfinite(out_data["fields"][var]))


def test_solve_steady_bad_alloc_raises_runtime_error_not_sigabrt() -> None:
    """Trigger std::bad_alloc inside openlbm_solve_steady_grid under RLIMIT_AS.

    Must return -1 across the C ABI and raise a catchable Python RuntimeError
    rather than terminating the process with SIGABRT.
    """
    script = """
        import sys
        import numpy as np
        from openlbm import DryLBM

        with DryLBM(truncation=63, nlev=25, num_threads=1) as model:
            f_T = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
            py_out_bytes = 5 * model.nlev * model.nlat * model.nlon * 8 + model.nlat * model.nlon * 8
            cpp_vec_bytes = 2 * model.state_size * 8

            _apply_rlimit_as(py_out_bytes + cpp_vec_bytes // 2)

            try:
                model.solve_steady(forcing_T=f_T, max_iter=1)
            except RuntimeError as exc:
                print(f"CAUGHT_RUNTIME_ERROR: {exc}")
                sys.exit(0)
            print("UNEXPECTED_SUCCESS")
            sys.exit(2)
    """
    run_rlimit_as_subprocess(
        script,
        expected_stdout=("CAUGHT_RUNTIME_ERROR:", "OpenLBM C API error (code=-1)"),
        failure_context="Expected RuntimeError caught cleanly (exit 0)",
    )


@pytest.mark.parametrize("case", ["set_basic_state", "solve_steady_inner"])
def test_non_rest_multithreaded_bad_alloc_raises_runtime_error_not_sigabrt(case: str) -> None:
    """Trigger std::bad_alloc on multi-threaded non-rest paths under RLIMIT_AS.

    Exercises hoisted OpenMP scratch allocations in:
      - set_basic_state (build_coriolis_preconditioner / ensure_apply_workspace)
      - solve_steady_inner (past outer f_spec/x_spec, into GMRES/apply/preconditioner)
    Must return -1 across the C ABI and raise a catchable Python RuntimeError
    rather than terminating with SIGABRT.
    """
    if case == "set_basic_state":
        script = """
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

                _apply_rlimit_as(4 * 1024 * 1024)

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

                # Headroom allows outer grid-solver vectors (f_spec, x_spec) and fails inside solver/operator
                _apply_rlimit_as(py_out_bytes + cpp_vec_bytes + 4 * 1024 * 1024)

                try:
                    model.solve_steady(forcing_T=f_T, max_iter=50, restart=50)
                except RuntimeError as exc:
                    print(f"CAUGHT_RUNTIME_ERROR: {exc}")
                    sys.exit(0)
                print("UNEXPECTED_SUCCESS")
                sys.exit(2)
        """

    run_rlimit_as_subprocess(
        script,
        expected_stdout=("CAUGHT_RUNTIME_ERROR:", "OpenLBM C API error (code=-1)"),
        failure_context="Expected RuntimeError caught cleanly (exit 0)",
    )


def test_cli_solve_convergence_exit_codes(tmp_io_dir) -> None:
    """Verify `openlbm solve` exit codes and stderr warnings on non-convergence and convergence."""
    import subprocess

    from conftest import make_gill_heating, make_zonal_basic_state, resolve_openlbm_cli
    from openlbm.io import read_netcdf, write_netcdf

    cli = resolve_openlbm_cli()

    with DryLBM(truncation=10, nlev=5) as model:
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma)
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        bs_nc = tmp_io_dir / "basic_state_t10l5.nc"
        forcing_nc = tmp_io_dir / "forcing_conv_t10l5.nc"
        write_netcdf(
            bs_nc,
            bs,
            sigma=model.sigma,
            lat=model.lat,
            lon=model.lon,
            attrs={"vertical_scheme": "simmons_burridge", "hdiff_momentum_mode": "shifted"},
        )
        write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=model.sigma, lat=model.lat, lon=model.lon)

    # 1. Non-converged run without --allow-nonconverged -> exit code 2, stderr warning, output kept
    nonconv_nc = tmp_io_dir / "nonconv_t10l5.nc"
    proc_nonconv = subprocess.run(
        [
            *cli,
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
        check=False,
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
            *cli,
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
        check=False,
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
            *cli,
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
        check=False,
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
    import subprocess

    from conftest import make_gill_heating, make_zonal_basic_state, resolve_openlbm_cli
    from openlbm.io import read_netcdf, write_netcdf

    cli = resolve_openlbm_cli()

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
                *cli,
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
            check=False,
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
            *cli,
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
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_ok.returncode == 0, f"openlbm solve with --basic-state failed: {proc_ok.stderr}"
    assert out_ok.exists()
    out_data = read_netcdf(out_ok)
    assert len(out_data["sigma"]) == 5


def test_cli_convert_preserves_netcdf_attrs(tmp_io_dir) -> None:
    """Verify `openlbm convert` preserves custom NetCDF attrs (including reserved names & scalar dtypes)."""
    import subprocess

    import netCDF4
    from conftest import resolve_openlbm_cli
    from openlbm.io import read_netcdf, write_netcdf

    cli = resolve_openlbm_cli()

    with DryLBM(truncation=10, nlev=5) as model:
        bs = model.get_basic_state()
        in_nc = tmp_io_dir / "with_attrs.nc"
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

    # NetCDF -> NetCDF preserves custom global attributes (including reserved names & dtypes)
    out_nc = tmp_io_dir / "out.nc"
    proc_nc = subprocess.run(
        [*cli, "convert", str(in_nc), str(out_nc)], check=False, capture_output=True, text=True
    )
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


@pytest.mark.grib
def test_cli_convert_warns_on_grib2_dropped_attrs(tmp_io_dir) -> None:
    """Verify `openlbm convert` warns on stderr when GRIB2 drops custom NetCDF attrs and stays silent otherwise."""
    import subprocess

    from conftest import resolve_openlbm_cli
    from openlbm.io import write_netcdf

    cli = resolve_openlbm_cli()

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
        write_netcdf(plain_nc, bs, sigma=model.sigma, lat=model.lat, lon=model.lon)

    # NetCDF (with custom attrs) -> GRIB2 succeeds and warns on stderr
    out_grib = tmp_io_dir / "out.grib2"
    proc_grib = subprocess.run(
        [*cli, "convert", str(in_nc), str(out_grib)], check=False, capture_output=True, text=True
    )
    assert proc_grib.returncode == 0, f"convert nc->grib2 failed: {proc_grib.stderr}"
    assert "warning:" in proc_grib.stderr.lower()
    assert "author" in proc_grib.stderr and "experiment" in proc_grib.stderr

    # NetCDF (without custom attrs beyond Conventions/source) -> GRIB2 emits no warning
    plain_grib = tmp_io_dir / "plain.grib2"
    proc_plain = subprocess.run(
        [*cli, "convert", str(plain_nc), str(plain_grib)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_plain.returncode == 0, f"convert plain nc->grib2 failed: {proc_plain.stderr}"
    assert proc_plain.stderr == ""


def test_cli_error_boundary_and_debug_flag(tmp_io_dir, monkeypatch, capsys) -> None:
    """Verify CLI prints concise errors by default, full tracebacks with --debug, and handles Ctrl+C."""
    import subprocess

    from conftest import make_gill_heating, resolve_openlbm_cli
    from openlbm import cli as cli_mod
    from openlbm.io import write_netcdf

    cli = resolve_openlbm_cli()

    # Create a forcing file with T10L5 dimensions, then solve against default T21L20
    with DryLBM(truncation=10, nlev=5) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        mismatched_nc = tmp_io_dir / "mismatched.nc"
        write_netcdf(
            mismatched_nc, {"forcing_T": Q}, sigma=model.sigma, lat=model.lat, lon=model.lon
        )

    out_nc = tmp_io_dir / "out.nc"
    proc = subprocess.run(
        [*cli, "solve", "--forcing", str(mismatched_nc), "--output", str(out_nc)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "openlbm: error:" in proc.stderr
    assert "Traceback" not in proc.stderr

    # With --debug, full Python traceback is printed
    proc_dbg = subprocess.run(
        [*cli, "--debug", "solve", "--forcing", str(mismatched_nc), "--output", str(out_nc)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_dbg.returncode != 0
    assert "Traceback" in proc_dbg.stderr

    # Missing file (OSError) is formatted concisely without traceback
    proc_missing = subprocess.run(
        [
            *cli,
            "solve",
            "--forcing",
            str(tmp_io_dir / "does_not_exist.nc"),
            "--output",
            str(out_nc),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_missing.returncode == 1
    assert "openlbm: error:" in proc_missing.stderr
    assert "Traceback" not in proc_missing.stderr

    # TypeError is caught cleanly by default (exit code 1) and re-raised under --debug
    def _boom(_args):
        raise TypeError("internal bug")

    monkeypatch.setattr(cli_mod, "_run_command", _boom)
    assert cli_mod.main(["info"]) == 1
    captured = capsys.readouterr()
    assert "openlbm: error: internal bug" in captured.err
    assert "Traceback" not in captured.err
    with pytest.raises(TypeError, match="internal bug"):
        cli_mod.main(["--debug", "info"])

    # KeyboardInterrupt prints a concise message and exits 130 by default, re-raises under --debug
    def _interrupt(_args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_mod, "_run_command", _interrupt)
    assert cli_mod.main(["info"]) == 130
    captured = capsys.readouterr()
    assert "openlbm: interrupted" in captured.err
    assert "Traceback" not in captured.err
    with pytest.raises(KeyboardInterrupt):
        cli_mod.main(["--debug", "info"])


@pytest.mark.parametrize(
    ("kwargs", "exc_type", "expected_error"),
    [
        (
            {"truncation": 0, "nlev": 5},
            ValueError,
            f"truncation=0 is out of valid range [1, {MAX_TRUNCATION}]",
        ),
        (
            {"truncation": 4, "nlev": 5, "nlat": 15},
            ValueError,
            "nlat=15 must be even and >= T + 1 (5)",
        ),
        (
            {"truncation": 4, "nlev": 5, "nlon": 14},
            ValueError,
            "nlon=14 must be 5-smooth (2^a * 3^b * 5^c), >= 4, and >= 2*T + 2 (10)",
        ),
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
def test_drylbm_creation_error_propagation(
    kwargs: dict, exc_type: type[Exception], expected_error: str
) -> None:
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
        ({"truncation": 0}, f"truncation must be in [1, {MAX_TRUNCATION}]".encode()),
        ({"nlat": 15}, b"nlat must be even and >= T + 1"),
        ({"nlon": 14}, b"nlon must be 5-smooth (2^a * 3^b * 5^c), >= 4, and >= 2*T + 2"),
    ],
)
def test_native_dimension_creation_error_propagation(
    kwargs: dict[str, int], expected: bytes
) -> None:
    from openlbm.core import get_lib

    lib = get_lib().lib
    _assert_native_dimension_failure(lib, kwargs)
    assert lib.openlbm_last_error(None) == expected


def test_creation_error_cleared_on_valid_create_and_null_config() -> None:
    from openlbm.core import get_lib

    lib = get_lib().lib

    # Trigger a creation error and verify thread-local buffer holds the message
    _assert_native_dimension_failure(lib, {"truncation": 0})
    assert lib.openlbm_last_error(None) == f"truncation must be in [1, {MAX_TRUNCATION}]".encode()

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
    assert results["t1"] == f"truncation must be in [1, {MAX_TRUNCATION}]".encode()
    assert results["t2"] == b"nlat must be even and >= T + 1"


def test_create_rest_state_init_failure_exposes_last_error() -> None:
    """When initial rest-state setup fails inside openlbm_create, openlbm_last_error(nullptr)
    must expose the handle-level error copied into the thread-local creation-error buffer.
    """
    # 1. Deterministic failure inside openlbm_set_basic_state_rest -> LinearOperator ctor:
    #    pi_damping is validated when LinearOperator is constructed inside
    #    openlbm_set_basic_state_rest, exercising the handle->thread-local error copy path
    #    on all platforms without relying on eager resting-state BTD allocation.
    import ctypes

    lib = get_lib().lib
    cfg = OpenLBMConfig()
    lib.openlbm_default_config(ctypes.byref(cfg), 10, 5)
    cfg.num_threads = 1
    cfg.pi_damping = -1.0

    handle = lib.openlbm_create(ctypes.byref(cfg))
    if handle:
        lib.openlbm_destroy(handle)
        pytest.fail("Expected openlbm_create to fail when pi_damping < 0")

    err = lib.openlbm_last_error(None).decode("utf-8", errors="replace")
    assert err != "null handle", "creation error was lost instead of copied from handle"
    assert "pi_damping" in err, f"expected pi_damping diagnostic, got {err!r}"

    # 2. Linux RLIMIT_AS OOM check during openlbm_create:
    #    With resting-state BTD factorization deferred until first preconditioner apply,
    #    T=10, nlev=200 uses ~1 MB at creation time; T=256, nlev=1 requires >100 MB during
    #    openlbm_create and deterministically triggers std::bad_alloc under a 30 MB headroom.
    script = """
        import ctypes, sys
        from openlbm.core import OpenLBMConfig, get_lib

        lib = get_lib().lib
        cfg = OpenLBMConfig()
        lib.openlbm_default_config(ctypes.byref(cfg), 256, 1)
        cfg.num_threads = 1

        _apply_rlimit_as(30 * 1024 * 1024)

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
    run_rlimit_as_subprocess(
        script,
        expected_stdout=("CREATE_ERROR:", "bad_alloc"),
        failure_context="Expected openlbm_create to return nullptr with bad_alloc error (exit 0)",
    )


@pytest.mark.parametrize("headroom_mib", [1, 4, 8])
def test_handle_reuse_after_setup_bad_alloc(headroom_mib: int) -> None:
    """After a caught setup OOM, the handle must remain valid and safe to reuse.

    Reproduces T42L20 with num_threads=2, warm model, non-rest set_basic_state
    under RLIMIT_AS (+1/+4/+8 MiB), catching RuntimeError, restoring RLIMIT_AS,
    then verifying prior state preservation, apply_operator, solve_steady_spec,
    and subsequent successful reinitialization on the same handle.
    """
    script = f"""
        import resource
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

            soft, hard = _apply_rlimit_as({headroom_mib} * 1024 * 1024)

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
    run_rlimit_as_subprocess(
        script,
        expected_stdout=("CAUGHT_RUNTIME_ERROR:", "REUSE_OK"),
        failure_context=f"headroom=+{headroom_mib} MiB: expected exit 0 after post-OOM handle reuse",
    )


def test_cli_hdiff_momentum_mode_solve_integrate_and_basic_state_override(tmp_io_dir: Path) -> None:
    """Verify CLI --hdiff-momentum-mode {shifted,legacy} across solve, integrate, and basic-state files."""
    from conftest import resolve_openlbm_cli
    from openlbm import HdiffMomentumMode
    from openlbm.io import read_netcdf, write_netcdf

    cli = resolve_openlbm_cli()

    # Build a pure m=0, n=1 vorticity forcing (sin(lat)) on T3/L2 where shifted vs legacy differ cleanly
    with (
        DryLBM(truncation=3, nlev=2, hdiff_momentum_mode=HdiffMomentumMode.SHIFTED) as m_sh,
        DryLBM(truncation=3, nlev=2, hdiff_momentum_mode=HdiffMomentumMode.LEGACY) as m_leg,
    ):
        lat_rad = np.deg2rad(m_sh.lat)
        f_vor = np.broadcast_to(
            1e-10 * np.sin(lat_rad)[None, :, None], (m_sh.nlev, m_sh.nlat, m_sh.nlon)
        ).copy()
        forcing_nc = tmp_io_dir / "forcing_n1_vor.nc"
        write_netcdf(
            forcing_nc,
            {"forcing_vor": f_vor},
            sigma=m_sh.sigma,
            sigma_half=m_sh.sigma_half,
            lat=m_sh.lat,
            lon=m_sh.lon,
        )

        # Direct Python reference solves & integrations
        ref_solve_sh = m_sh.solve_steady(forcing_vor=f_vor, tol=1e-10, max_iter=200)
        ref_solve_leg = m_leg.solve_steady(forcing_vor=f_vor, tol=1e-10, max_iter=200)
        ref_int_sh = m_sh.integrate(forcing_vor=f_vor, dt=3600.0, nsteps=4, scheme="semi_implicit")
        ref_int_leg = m_leg.integrate(
            forcing_vor=f_vor, dt=3600.0, nsteps=4, scheme="semi_implicit"
        )

        # Save a LEGACY basic-state NetCDF file for persistence/override testing
        bs_leg_nc = tmp_io_dir / "bs_legacy.nc"
        m_leg.to_netcdf(bs_leg_nc)

    # 1. `openlbm solve` with explicit --hdiff-momentum-mode shifted vs legacy
    out_solve_sh = tmp_io_dir / "solve_shifted.nc"
    out_solve_leg = tmp_io_dir / "solve_legacy.nc"
    for mode, out_path, ref in (
        ("shifted", out_solve_sh, ref_solve_sh),
        ("legacy", out_solve_leg, ref_solve_leg),
    ):
        proc = subprocess.run(
            [
                *cli,
                "solve",
                "-T",
                "3",
                "-L",
                "2",
                "--forcing",
                str(forcing_nc),
                "--output",
                str(out_path),
                "--tol",
                "1e-10",
                "--max-iter",
                "200",
                "--hdiff-momentum-mode",
                mode,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, (
            f"solve --hdiff-momentum-mode {mode} failed: {proc.stderr}\n{proc.stdout}"
        )
        data = read_netcdf(out_path)
        assert data["attrs"].get("hdiff_momentum_mode") == mode
        np.testing.assert_allclose(data["fields"]["u"], ref["u"], rtol=1e-8, atol=1e-12)

    u_sh = read_netcdf(out_solve_sh)["fields"]["u"]
    u_leg = read_netcdf(out_solve_leg)["fields"]["u"]
    assert float(np.max(np.abs(u_sh - u_leg))) > 1e-3 * float(np.max(np.abs(u_sh)))

    # 2. `openlbm integrate` with explicit --hdiff-momentum-mode shifted vs legacy
    out_int_sh = tmp_io_dir / "int_shifted.nc"
    out_int_leg = tmp_io_dir / "int_legacy.nc"
    for mode, out_path, ref in (
        ("shifted", out_int_sh, ref_int_sh),
        ("legacy", out_int_leg, ref_int_leg),
    ):
        proc = subprocess.run(
            [
                *cli,
                "integrate",
                "-T",
                "3",
                "-L",
                "2",
                "--forcing",
                str(forcing_nc),
                "--output",
                str(out_path),
                "--dt",
                "3600",
                "--nsteps",
                "4",
                "--scheme",
                "semi_implicit",
                "--hdiff-momentum-mode",
                mode,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, (
            f"integrate --hdiff-momentum-mode {mode} failed: {proc.stderr}\n{proc.stdout}"
        )
        data = read_netcdf(out_path)
        assert data["attrs"].get("hdiff_momentum_mode") == mode
        np.testing.assert_allclose(data["fields"]["u"], ref["u"], rtol=1e-10, atol=1e-12)

    u_int_sh = read_netcdf(out_int_sh)["fields"]["u"]
    u_int_leg = read_netcdf(out_int_leg)["fields"]["u"]
    assert float(np.max(np.abs(u_int_sh - u_int_leg))) > 1e-4 * float(np.max(np.abs(u_int_sh)))

    # 3. `--basic-state` with persisted LEGACY preserves legacy when CLI flag is omitted,
    #    and respects explicit `--hdiff-momentum-mode shifted` override.
    out_bs_keep = tmp_io_dir / "solve_bs_keep_legacy.nc"
    proc_keep = subprocess.run(
        [
            *cli,
            "solve",
            "-T",
            "3",
            "--basic-state",
            str(bs_leg_nc),
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_bs_keep),
            "--tol",
            "1e-10",
            "--max-iter",
            "200",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_keep.returncode == 0, (
        f"solve --basic-state failed: {proc_keep.stderr}\n{proc_keep.stdout}"
    )
    data_keep = read_netcdf(out_bs_keep)
    assert data_keep["attrs"].get("hdiff_momentum_mode") == "legacy"
    np.testing.assert_allclose(data_keep["fields"]["u"], ref_solve_leg["u"], rtol=1e-8, atol=1e-12)

    out_bs_override = tmp_io_dir / "solve_bs_override_shifted.nc"
    proc_ov = subprocess.run(
        [
            *cli,
            "solve",
            "-T",
            "3",
            "--basic-state",
            str(bs_leg_nc),
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_bs_override),
            "--tol",
            "1e-10",
            "--max-iter",
            "200",
            "--hdiff-momentum-mode",
            "shifted",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_ov.returncode == 0, (
        f"solve --basic-state override failed: {proc_ov.stderr}\n{proc_ov.stdout}"
    )
    data_ov = read_netcdf(out_bs_override)
    assert data_ov["attrs"].get("hdiff_momentum_mode") == "shifted"
    np.testing.assert_allclose(data_ov["fields"]["u"], ref_solve_sh["u"], rtol=1e-8, atol=1e-12)

    # 4. Invalid --hdiff-momentum-mode rejected by argparse
    proc_bad = subprocess.run(
        [
            *cli,
            "solve",
            "-T",
            "3",
            "-L",
            "2",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(tmp_io_dir / "bad.nc"),
            "--hdiff-momentum-mode",
            "invalid",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_bad.returncode != 0
    assert "hdiff-momentum-mode" in proc_bad.stderr


def test_cli_vertical_scheme_precond_pi_damping_and_summary(tmp_io_dir: Path) -> None:
    """Verify --vertical-scheme, --precond-max-bytes, --pi-damping, and run-summary physics across CLI commands."""
    from conftest import make_gill_heating, resolve_openlbm_cli
    from openlbm import VerticalScheme
    from openlbm.io import read_netcdf, write_netcdf

    cli = resolve_openlbm_cli()

    # Use L=5 with heating forcing so simmons_burridge, legacy_midpoint, and arakawa_suarez differ cleanly
    with (
        DryLBM(truncation=3, nlev=5, vertical_scheme=VerticalScheme.SIMMONS_BURRIDGE) as m_sb,
        DryLBM(truncation=3, nlev=5, vertical_scheme=VerticalScheme.LEGACY_MIDPOINT) as m_leg,
        DryLBM(truncation=3, nlev=5, vertical_scheme=VerticalScheme.ARAKAWA_SUAREZ) as m_as,
        DryLBM(truncation=3, nlev=5, pi_damping=1e-4) as m_pidamp,
    ):
        Q = make_gill_heating(m_sb.lat, m_sb.lon, m_sb.sigma, amplitude_k_per_day=2.0)
        forcing_nc = tmp_io_dir / "forcing_vscheme_t3l5.nc"
        write_netcdf(
            forcing_nc,
            {"forcing_T": Q},
            sigma=m_sb.sigma,
            sigma_half=m_sb.sigma_half,
            lat=m_sb.lat,
            lon=m_sb.lon,
        )

        ref_solve = {
            "simmons_burridge": m_sb.solve_steady(forcing_T=Q, tol=1e-10, max_iter=200),
            "legacy_midpoint": m_leg.solve_steady(forcing_T=Q, tol=1e-10, max_iter=200),
            "arakawa_suarez": m_as.solve_steady(forcing_T=Q, tol=1e-10, max_iter=200),
        }
        ref_int = {
            "simmons_burridge": m_sb.integrate(
                forcing_T=Q, dt=1800.0, nsteps=4, scheme="semi_implicit"
            ),
            "legacy_midpoint": m_leg.integrate(
                forcing_T=Q, dt=1800.0, nsteps=4, scheme="semi_implicit"
            ),
            "arakawa_suarez": m_as.integrate(
                forcing_T=Q, dt=1800.0, nsteps=4, scheme="semi_implicit"
            ),
        }
        ref_solve_pidamp = m_pidamp.solve_steady(forcing_T=Q, tol=1e-10, max_iter=200)
        ref_int_pidamp = m_pidamp.integrate(
            forcing_T=Q, dt=1800.0, nsteps=4, scheme="semi_implicit"
        )

        bs_leg_nc = tmp_io_dir / "bs_vscheme_legacy.nc"
        m_leg.to_netcdf(bs_leg_nc)
        bs_pidamp_nc = tmp_io_dir / "bs_pidamp.nc"
        m_pidamp.to_netcdf(bs_pidamp_nc)

    # 1. `openlbm solve` with --vertical-scheme for all 3 schemes + summary physics check
    for scheme in ("simmons_burridge", "legacy_midpoint", "arakawa_suarez"):
        out_path = tmp_io_dir / f"solve_{scheme}.nc"
        proc = subprocess.run(
            [
                *cli,
                "solve",
                "-T",
                "3",
                "-L",
                "5",
                "--forcing",
                str(forcing_nc),
                "--output",
                str(out_path),
                "--tol",
                "1e-10",
                "--max-iter",
                "200",
                "--vertical-scheme",
                scheme,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, (
            f"solve --vertical-scheme {scheme} failed: {proc.stderr}\n{proc.stdout}"
        )
        assert f"vertical_scheme={scheme}" in proc.stdout
        assert "hdiff_momentum_mode=shifted" in proc.stdout
        data = read_netcdf(out_path)
        assert data["attrs"].get("vertical_scheme") == scheme
        assert data["attrs"].get("hdiff_momentum_mode") == "shifted"
        np.testing.assert_allclose(
            data["fields"]["T"], ref_solve[scheme]["T"], rtol=1e-8, atol=1e-12
        )

    # 2. `openlbm integrate` with --vertical-scheme + summary physics check
    for scheme in ("simmons_burridge", "legacy_midpoint", "arakawa_suarez"):
        out_path = tmp_io_dir / f"int_{scheme}.nc"
        proc = subprocess.run(
            [
                *cli,
                "integrate",
                "-T",
                "3",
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
                "--vertical-scheme",
                scheme,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, (
            f"integrate --vertical-scheme {scheme} failed: {proc.stderr}\n{proc.stdout}"
        )
        assert f"vertical_scheme={scheme}" in proc.stdout
        assert "hdiff_momentum_mode=shifted" in proc.stdout
        data = read_netcdf(out_path)
        assert data["attrs"].get("vertical_scheme") == scheme
        np.testing.assert_allclose(
            data["fields"]["T"], ref_int[scheme]["T"], rtol=1e-10, atol=1e-12
        )

    # 3. `--basic-state` preserves persisted scheme when omitted and overrides when --vertical-scheme is given
    out_bs_keep = tmp_io_dir / "solve_bs_vscheme_keep.nc"
    proc_keep = subprocess.run(
        [
            *cli,
            "solve",
            "-T",
            "3",
            "--basic-state",
            str(bs_leg_nc),
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_bs_keep),
            "--tol",
            "1e-10",
            "--max-iter",
            "200",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_keep.returncode == 0, (
        f"solve --basic-state failed: {proc_keep.stderr}\n{proc_keep.stdout}"
    )
    assert "vertical_scheme=legacy_midpoint" in proc_keep.stdout
    assert read_netcdf(out_bs_keep)["attrs"].get("vertical_scheme") == "legacy_midpoint"

    out_bs_ov = tmp_io_dir / "solve_bs_vscheme_override.nc"
    proc_ov = subprocess.run(
        [
            *cli,
            "solve",
            "-T",
            "3",
            "--basic-state",
            str(bs_leg_nc),
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_bs_ov),
            "--tol",
            "1e-10",
            "--max-iter",
            "200",
            "--vertical-scheme",
            "arakawa_suarez",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_ov.returncode == 0, (
        f"solve --basic-state --vertical-scheme failed: {proc_ov.stderr}\n{proc_ov.stdout}"
    )
    assert "vertical_scheme=arakawa_suarez" in proc_ov.stdout
    assert read_netcdf(out_bs_ov)["attrs"].get("vertical_scheme") == "arakawa_suarez"

    # 3b. `--basic-state` preserves persisted pi_damping when omitted and overrides when --pi-damping is given
    out_bs_pi_keep = tmp_io_dir / "solve_bs_pidamp_keep.nc"
    proc_pi_keep = subprocess.run(
        [
            *cli,
            "solve",
            "-T",
            "3",
            "--basic-state",
            str(bs_pidamp_nc),
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_bs_pi_keep),
            "--tol",
            "1e-10",
            "--max-iter",
            "200",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_pi_keep.returncode == 0, (
        f"solve --basic-state (pi_damping keep) failed: {proc_pi_keep.stderr}\n{proc_pi_keep.stdout}"
    )
    data_pi_keep = read_netcdf(out_bs_pi_keep)
    assert float(data_pi_keep["attrs"]["pi_damping"]) == pytest.approx(1e-4)
    np.testing.assert_allclose(
        data_pi_keep["fields"]["ps"], ref_solve_pidamp["ps"], rtol=1e-8, atol=1e-12
    )

    out_bs_pi_ov = tmp_io_dir / "solve_bs_pidamp_override.nc"
    proc_pi_ov = subprocess.run(
        [
            *cli,
            "solve",
            "-T",
            "3",
            "--basic-state",
            str(bs_pidamp_nc),
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_bs_pi_ov),
            "--tol",
            "1e-10",
            "--max-iter",
            "200",
            "--pi-damping",
            "0.0",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_pi_ov.returncode == 0, (
        f"solve --basic-state --pi-damping failed: {proc_pi_ov.stderr}\n{proc_pi_ov.stdout}"
    )
    data_pi_ov = read_netcdf(out_bs_pi_ov)
    assert float(data_pi_ov["attrs"]["pi_damping"]) == pytest.approx(0.0)
    np.testing.assert_allclose(
        data_pi_ov["fields"]["ps"], ref_solve["simmons_burridge"]["ps"], rtol=1e-8, atol=1e-12
    )

    # 4. `--precond-max-bytes` is scoped to `solve`; `--pi-damping` works on both `solve` and `integrate`
    out_solve_ctrl = tmp_io_dir / "solve_controls.nc"
    proc_sc = subprocess.run(
        [
            *cli,
            "solve",
            "-T",
            "3",
            "-L",
            "5",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_solve_ctrl),
            "--tol",
            "1e-10",
            "--max-iter",
            "200",
            "--precond-max-bytes",
            "1048576",
            "--pi-damping",
            "1e-4",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_sc.returncode == 0, f"solve controls failed: {proc_sc.stderr}\n{proc_sc.stdout}"
    data_sc = read_netcdf(out_solve_ctrl)
    np.testing.assert_allclose(
        data_sc["fields"]["ps"], ref_solve_pidamp["ps"], rtol=1e-8, atol=1e-12
    )
    assert (
        float(np.max(np.abs(data_sc["fields"]["ps"] - ref_solve["simmons_burridge"]["ps"]))) > 1e-6
    )

    # `openlbm integrate` rejects `--precond-max-bytes` with argparse exit code 2
    proc_int_precond = subprocess.run(
        [
            *cli,
            "integrate",
            "-T",
            "3",
            "-L",
            "5",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(tmp_io_dir / "int_precond_rejected.nc"),
            "--precond-max-bytes",
            "1048576",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_int_precond.returncode == 2, (
        f"Expected argparse exit code 2 for integrate --precond-max-bytes, got "
        f"{proc_int_precond.returncode}: {proc_int_precond.stderr}"
    )

    proc_int_help = subprocess.run(
        [*cli, "integrate", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_int_help.returncode == 0
    assert "--precond-max-bytes" not in proc_int_help.stdout
    for expected_flag in (
        "--hdiff-order",
        "--hdiff-efold-sec",
        "--include-initial",
        "--no-include-initial",
        "--time-origin",
    ):
        assert expected_flag in proc_int_help.stdout

    out_int_ctrl = tmp_io_dir / "int_controls.nc"
    proc_ic = subprocess.run(
        [
            *cli,
            "integrate",
            "-T",
            "3",
            "-L",
            "5",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_int_ctrl),
            "--dt",
            "1800",
            "--nsteps",
            "4",
            "--scheme",
            "semi_implicit",
            "--pi-damping",
            "1e-4",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_ic.returncode == 0, f"integrate controls failed: {proc_ic.stderr}\n{proc_ic.stdout}"
    data_ic = read_netcdf(out_int_ctrl)
    np.testing.assert_allclose(
        data_ic["fields"]["ps"], ref_int_pidamp["ps"], rtol=1e-10, atol=1e-12
    )

    # 5. Invalid --precond-max-bytes and --pi-damping exit cleanly via CLI error handler (exit code 1)
    for bad_flag, bad_val in (
        ("--precond-max-bytes", "0"),
        ("--precond-max-bytes", "-1"),
        ("--pi-damping", "-1e-6"),
        ("--pi-damping", "nan"),
    ):
        proc_bad_ctrl = subprocess.run(
            [
                *cli,
                "solve",
                "-T",
                "3",
                "-L",
                "5",
                "--forcing",
                str(forcing_nc),
                "--output",
                str(tmp_io_dir / "bad_ctrl.nc"),
                f"{bad_flag}={bad_val}",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc_bad_ctrl.returncode == 1, (
            f"Expected exit code 1 for {bad_flag} {bad_val}, got {proc_bad_ctrl.returncode}: "
            f"{proc_bad_ctrl.stderr}"
        )
        assert "openlbm: error:" in proc_bad_ctrl.stderr


@pytest.mark.grib
def test_cli_convert_grib_warning_mentions_cli_flags(tmp_io_dir: Path) -> None:
    """Converting modern-physics NetCDF to GRIB2 warns with both Python kwargs and CLI flags."""
    from conftest import resolve_openlbm_cli

    cli = resolve_openlbm_cli()
    nc_in = tmp_io_dir / "modern_bs.nc"
    grib_out = tmp_io_dir / "modern_bs.grib2"
    with DryLBM(truncation=3, nlev=5) as model:
        model.to_netcdf(nc_in)

    proc = subprocess.run(
        [*cli, "convert", str(nc_in), str(grib_out)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"convert failed: {proc.stderr}\n{proc.stdout}"
    assert "--vertical-scheme" in proc.stderr
    assert "--hdiff-momentum-mode" in proc.stderr
    assert "--hdiff-order" in proc.stderr
    assert "--hdiff-efold-sec" in proc.stderr


def test_cli_spectral_truncate_opt_in(tmp_io_dir) -> None:
    """CLI preserves raw basic-state by default and projects when --spectral-truncate is passed."""
    import subprocess

    from conftest import make_gill_heating, resolve_openlbm_cli
    from openlbm.io import read_netcdf, write_netcdf

    cli = resolve_openlbm_cli()

    with DryLBM(truncation=3, nlev=2) as m:
        lam = np.deg2rad(m.lon)
        T_wave = np.broadcast_to(
            (280.0 + 5.0 * np.cos(5.0 * lam))[None, None, :],
            (m.nlev, m.nlat, m.nlon),
        ).copy()
        m.set_basic_state(T=T_wave, spectral_truncate=False)
        bs_nc = tmp_io_dir / "bs_t3l2_raw.nc"
        m.to_netcdf(bs_nc)

        Q = make_gill_heating(m.lat, m.lon, m.sigma, amplitude_k_per_day=1.0)
        forcing_nc = tmp_io_dir / "forcing_t3l2.nc"
        write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=m.sigma, lat=m.lat, lon=m.lon)

    for cmd_name, extra_args in (
        ("solve", ["--max-iter", "50"]),
        ("integrate", ["--dt", "1800", "--nsteps", "2"]),
    ):
        out_raw = tmp_io_dir / f"{cmd_name}_raw.nc"
        proc_raw = subprocess.run(
            [
                *cli,
                cmd_name,
                "--basic-state",
                str(bs_nc),
                "--forcing",
                str(forcing_nc),
                "--output",
                str(out_raw),
                *extra_args,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc_raw.returncode == 0, f"{cmd_name} raw failed:\n{proc_raw.stderr}"
        raw_out = read_netcdf(out_raw)
        raw_attrs = raw_out["attrs"]
        assert int(raw_attrs["truncation"]) == 3
        assert "spectral_truncate" not in raw_attrs

        out_proj = tmp_io_dir / f"{cmd_name}_proj.nc"
        proc_proj = subprocess.run(
            [
                *cli,
                cmd_name,
                "--basic-state",
                str(bs_nc),
                "--forcing",
                str(forcing_nc),
                "--output",
                str(out_proj),
                "--spectral-truncate",
                *extra_args,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc_proj.returncode == 0, (
            f"{cmd_name} --spectral-truncate failed:\n{proc_proj.stderr}"
        )
        proj_out = read_netcdf(out_proj)
        proj_attrs = proj_out["attrs"]
        assert int(proj_attrs["truncation"]) == 3
        assert "spectral_truncate" not in proj_attrs

        # Verify CLI raw vs --spectral-truncate actually match Python raw vs projected runs
        # and produce distinct responses (the m=5 wave changes the linear operator).
        for flag, cli_fields in ((False, raw_out["fields"]), (True, proj_out["fields"])):
            with DryLBM.from_netcdf(
                bs_nc, spectral_truncate=flag, warn_subtruncation=False
            ) as ref_m:
                ref_forcing = ref_m.read_forcing(forcing_nc)
                if cmd_name == "solve":
                    ref_res = ref_m.solve_steady(**ref_forcing, max_iter=50)
                else:
                    ref_res = ref_m.integrate(**ref_forcing, dt=1800, nsteps=2)
                np.testing.assert_allclose(cli_fields["T"], ref_res["T"], rtol=1e-12, atol=1e-12)
        assert float(np.max(np.abs(raw_out["fields"]["T"] - proj_out["fields"]["T"]))) > 1e-6

    # Verify --spectral-truncate and --hdiff-momentum-mode compose independently in CLI
    out_combo = tmp_io_dir / "solve_proj_legacy.nc"
    proc_combo = subprocess.run(
        [
            *cli,
            "solve",
            "--basic-state",
            str(bs_nc),
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_combo),
            "--spectral-truncate",
            "--hdiff-momentum-mode",
            "legacy",
            "--max-iter",
            "50",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_combo.returncode == 0, (
        f"solve --spectral-truncate --hdiff-momentum-mode legacy failed:\n{proc_combo.stderr}"
    )
    combo_out = read_netcdf(out_combo)
    assert int(combo_out["attrs"]["truncation"]) == 3
    assert combo_out["attrs"].get("hdiff_momentum_mode") == "legacy"
    assert "spectral_truncate" not in combo_out["attrs"]
    with DryLBM.from_netcdf(
        bs_nc, spectral_truncate=True, hdiff_momentum_mode="legacy", warn_subtruncation=False
    ) as ref_combo:
        ref_res = ref_combo.solve_steady(**ref_combo.read_forcing(forcing_nc), max_iter=50)
        np.testing.assert_allclose(combo_out["fields"]["T"], ref_res["T"], rtol=1e-12, atol=1e-12)


def test_cli_solve_preserves_and_overrides_basic_state_damping_preset(tmp_io_dir) -> None:
    """openlbm solve --basic-state preserves persisted damping_preset when omitted and overrides when supplied."""
    import subprocess
    import warnings

    from conftest import make_gill_heating, make_zonal_basic_state, resolve_openlbm_cli
    from openlbm.cli import _write_any
    from openlbm.io import read_netcdf, write_netcdf

    cli = resolve_openlbm_cli()

    with DryLBM(
        truncation=7,
        nlev=5,
        damping_preset="experimental_weak_ft",
        hdiff_efold_sec=43200.0,
        pi_damping=1e-7,
    ) as m_exp:
        bs = make_zonal_basic_state(m_exp.lat, m_exp.lon, m_exp.sigma)
        m_exp.set_basic_state(**bs, spectral_truncate=True)
        bs_nc = tmp_io_dir / "bs_exp.nc"
        m_exp.to_netcdf(bs_nc)

        Q = make_gill_heating(m_exp.lat, m_exp.lon, m_exp.sigma, amplitude_k_per_day=1.0)
        forcing_nc = tmp_io_dir / "forcing_t7l5.nc"
        write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=m_exp.sigma, lat=m_exp.lat, lon=m_exp.lon)

        ref_preserved = m_exp.solve_steady(forcing_T=Q, tol=1e-10, max_iter=300)
        assert ref_preserved["info"].converged

    # 1. Omitting --damping-preset preserves the persisted preset, hdiff_efold_sec, and pi_damping
    out_preserved = tmp_io_dir / "solve_preserved.nc"
    proc_preserved = subprocess.run(
        [
            *cli,
            "solve",
            "--basic-state",
            str(bs_nc),
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_preserved),
            "--tol",
            "1e-10",
            "--max-iter",
            "300",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_preserved.returncode == 0, f"CLI solve failed:\n{proc_preserved.stderr}"
    res_preserved = read_netcdf(out_preserved)
    assert res_preserved["attrs"]["damping_preset"] == "experimental_weak_ft"
    assert float(res_preserved["attrs"]["hdiff_efold_sec"]) == pytest.approx(43200.0)
    assert float(res_preserved["attrs"]["pi_damping"]) == pytest.approx(1e-7)
    for key in ("u", "v", "T", "ps"):
        np.testing.assert_allclose(
            res_preserved["fields"][key], ref_preserved[key], rtol=1e-9, atol=1e-9
        )

    # 2. Explicitly passing --damping-preset default overrides the persisted preset
    out_override = tmp_io_dir / "solve_override_default.nc"
    proc_override = subprocess.run(
        [
            *cli,
            "solve",
            "--basic-state",
            str(bs_nc),
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_override),
            "--damping-preset",
            "default",
            "--tol",
            "1e-10",
            "--max-iter",
            "300",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_override.returncode == 0, f"CLI solve override failed:\n{proc_override.stderr}"
    res_override = read_netcdf(out_override)
    assert res_override["attrs"]["damping_preset"] == "default"
    assert float(res_override["attrs"]["hdiff_efold_sec"]) == pytest.approx(86400.0)
    assert not np.allclose(res_override["fields"]["T"], res_preserved["fields"]["T"], rtol=1e-2)

    # 3. CLI _write_any warns when exporting NetCDF data with non-default damping metadata to GRIB2
    nc_data = read_netcdf(bs_nc)
    nc_data["attrs"]["vertical_scheme"] = "legacy_midpoint"
    nc_data["attrs"]["hdiff_momentum_mode"] = "legacy"
    nc_data["sigma_half"] = None
    with pytest.warns(UserWarning, match="damping/hyper-diffusion"):
        _write_any(tmp_io_dir / "converted_exp.grib2", nc_data)

    # And _write_any stays silent for default legacy NetCDF data
    with DryLBM(
        truncation=3,
        nlev=2,
        sigma=np.array([0.8, 0.2], dtype=np.float64),
        vertical_scheme="legacy_midpoint",
        hdiff_momentum_mode="legacy",
    ) as std_leg:
        nc_leg = tmp_io_dir / "std_leg_cli.nc"
        std_leg.to_netcdf(nc_leg)
    leg_data = read_netcdf(nc_leg)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _write_any(tmp_io_dir / "std_leg_cli.grib2", leg_data)
    assert not caught, f"Unexpected warnings for default legacy _write_any GRIB2 export: {caught}"


def test_no_shutil_which_openlbm_in_tests() -> None:
    """Guard against CLI tests calling shutil.which('openlbm') instead of resolve_openlbm_cli()."""
    import ast

    tests_dir = Path(__file__).resolve().parent
    offenders: list[str] = []

    for path in sorted(tests_dir.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_shutil_which = (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "shutil"
                and func.attr == "which"
            ) or (isinstance(func, ast.Name) and func.id == "which")
            if not is_shutil_which:
                continue

            target_arg = node.args[0] if node.args else None
            if target_arg is None:
                for kw in node.keywords:
                    if kw.arg == "cmd":
                        target_arg = kw.value
                        break

            if (
                isinstance(target_arg, ast.Constant)
                and isinstance(target_arg.value, str)
                and target_arg.value in {"openlbm", "openlbm.exe"}
            ):
                rel = path.relative_to(tests_dir.parent)
                offenders.append(f"{rel}:{node.lineno}")

    assert not offenders, (
        "Use resolve_openlbm_cli() from conftest instead of shutil.which('openlbm'): "
        + ", ".join(offenders)
    )


def test_cli_integrate_instantiates_transient_only_model(tmp_io_dir: Path, monkeypatch) -> None:
    """`openlbm integrate` constructs DryLBM with transient_only=True while `solve` does not."""
    from conftest import make_gill_heating
    from openlbm import cli as cli_mod
    from openlbm.io import write_netcdf

    with DryLBM(truncation=3, nlev=5) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        forcing_nc = tmp_io_dir / "forcing_transient_only.nc"
        write_netcdf(
            forcing_nc,
            {"forcing_T": Q},
            sigma=model.sigma,
            sigma_half=model.sigma_half,
            lat=model.lat,
            lon=model.lon,
        )
        bs_nc = tmp_io_dir / "bs_transient_only.nc"
        model.to_netcdf(bs_nc)

    observed: list[bool] = []
    real_open_model = cli_mod._open_model

    def _spy_open_model(*args, **kwargs):
        model_obj = real_open_model(*args, **kwargs)
        observed.append(bool(model_obj._transient_only))
        return model_obj

    monkeypatch.setattr(cli_mod, "_open_model", _spy_open_model)

    rc_int = cli_mod.main(
        [
            "integrate",
            "-T",
            "3",
            "-L",
            "5",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(tmp_io_dir / "int_out.nc"),
            "--dt",
            "1800",
            "--nsteps",
            "2",
        ]
    )
    assert rc_int == 0
    assert observed[-1] is True

    rc_int_bs = cli_mod.main(
        [
            "integrate",
            "--basic-state",
            str(bs_nc),
            "--forcing",
            str(forcing_nc),
            "--output",
            str(tmp_io_dir / "int_bs_out.nc"),
            "--dt",
            "1800",
            "--nsteps",
            "2",
        ]
    )
    assert rc_int_bs == 0
    assert observed[-1] is True

    rc_solve = cli_mod.main(
        [
            "solve",
            "-T",
            "3",
            "-L",
            "5",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(tmp_io_dir / "solve_out.nc"),
            "--max-iter",
            "50",
        ]
    )
    assert rc_solve == 0
    assert observed[-1] is False


def test_cli_integrate_falls_back_on_older_native_libraries(tmp_io_dir: Path, monkeypatch) -> None:
    """CLI `integrate` falls back cleanly on v2-without-transient and v1-only native libs,
    while explicit Python `transient_only=True` requests remain fail-closed."""
    from conftest import make_gill_heating
    from openlbm import cli as cli_mod
    from openlbm import core as core_mod
    from openlbm import model as model_mod
    from openlbm.io import read_netcdf, write_netcdf

    real_core = core_mod.get_lib()
    assert real_core.has_config_v2 is True
    assert real_core.has_create_v2_transient is True

    with DryLBM(truncation=3, nlev=5) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        forcing_nc = tmp_io_dir / "forcing_older_native.nc"
        write_netcdf(
            forcing_nc,
            {"forcing_T": Q},
            sigma=model.sigma,
            sigma_half=model.sigma_half,
            lat=model.lat,
            lon=model.lon,
        )
        bs_v2_nc = tmp_io_dir / "bs_v2_older_native.nc"
        model.to_netcdf(bs_v2_nc)
        ref_v2_res = model.integrate(forcing_T=Q, dt=1800.0, nsteps=2)

    with DryLBM(
        truncation=3,
        nlev=5,
        grid_sizing="legacy_pow2",
        vertical_scheme="legacy_midpoint",
        hdiff_momentum_mode="legacy",
    ) as legacy_model:
        Q_v1 = make_gill_heating(
            legacy_model.lat, legacy_model.lon, legacy_model.sigma, amplitude_k_per_day=1.0
        )
        forcing_v1_nc = tmp_io_dir / "forcing_v1_older_native.nc"
        write_netcdf(
            forcing_v1_nc,
            {"forcing_T": Q_v1},
            sigma=legacy_model.sigma,
            lat=legacy_model.lat,
            lon=legacy_model.lon,
        )
        bs_v1_nc = tmp_io_dir / "bs_v1_older_native.nc"
        legacy_model.to_netcdf(bs_v1_nc)
        # Strip sigma_half so the v1-only library can reload it without V2 config.
        legacy_bs = read_netcdf(bs_v1_nc)
        write_netcdf(
            bs_v1_nc,
            legacy_bs["fields"],
            sigma=legacy_bs["sigma"],
            lat=legacy_bs["lat"],
            lon=legacy_bs["lon"],
            attrs={
                "truncation": 3,
                "vertical_scheme": "legacy_midpoint",
                "hdiff_momentum_mode": "legacy",
            },
        )
        ref_v1_res = legacy_model.integrate(forcing_T=Q_v1, dt=1800.0, nsteps=2)

    def _make_proxy_core(hidden_symbols: set[str]) -> core_mod.OpenLBMLib:
        class _OlderLibProxy:
            def __init__(self, wrapped) -> None:
                self._wrapped = wrapped

            def __getattr__(self, name: str) -> object:
                if name in hidden_symbols:
                    raise AttributeError(f"function '{name}' not found")
                return getattr(self._wrapped, name)

        proxy_core = object.__new__(core_mod.OpenLBMLib)
        proxy_core.path = real_core.path
        proxy_core.lib = _OlderLibProxy(real_core.lib)
        proxy_core._bind()
        return proxy_core

    observed: list[bool] = []
    real_open_model = cli_mod._open_model

    def _spy_open_model(*args, **kwargs):
        model_obj = real_open_model(*args, **kwargs)
        observed.append(bool(model_obj.transient_only))
        return model_obj

    monkeypatch.setattr(cli_mod, "_open_model", _spy_open_model)

    # 1. Older v2 native library lacking openlbm_create_v2_transient (e.g. 0.2.0)
    v2_no_transient_core = _make_proxy_core({"openlbm_create_v2_transient"})
    assert v2_no_transient_core.has_config_v2 is True
    assert v2_no_transient_core.has_create_v2_transient is False
    monkeypatch.setattr(model_mod, "get_lib", lambda _path=None: v2_no_transient_core)

    v2_out = tmp_io_dir / "int_v2_fallback.nc"
    rc_v2 = cli_mod.main(
        [
            "integrate",
            "-T",
            "3",
            "-L",
            "5",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(v2_out),
            "--dt",
            "1800",
            "--nsteps",
            "2",
        ]
    )
    assert rc_v2 == 0
    assert observed[-1] is False
    assert v2_out.exists()
    np.testing.assert_allclose(
        read_netcdf(v2_out)["fields"]["T"], ref_v2_res["T"], rtol=0, atol=1e-13
    )

    v2_bs_out = tmp_io_dir / "int_v2_bs_fallback.nc"
    rc_v2_bs = cli_mod.main(
        [
            "integrate",
            "--basic-state",
            str(bs_v2_nc),
            "--forcing",
            str(forcing_nc),
            "--output",
            str(v2_bs_out),
            "--dt",
            "1800",
            "--nsteps",
            "2",
        ]
    )
    assert rc_v2_bs == 0
    assert observed[-1] is False
    assert v2_bs_out.exists()
    np.testing.assert_allclose(
        read_netcdf(v2_bs_out)["fields"]["T"], ref_v2_res["T"], rtol=0, atol=1e-13
    )

    # Explicit Python transient_only=True must still fail closed on v2-without-transient.
    with pytest.raises(NotImplementedError, match="openlbm_create_v2_transient"):
        DryLBM(truncation=3, nlev=5, transient_only=True)
    with pytest.raises(NotImplementedError, match="openlbm_create_v2_transient"):
        DryLBM.from_netcdf(bs_v2_nc, transient_only=True)

    # 2. Older v1-only native library (no V2 config or transient creation)
    v1_only_core = _make_proxy_core(
        {
            "openlbm_default_config_v2",
            "openlbm_create_v2",
            "openlbm_create_v2_transient",
            "openlbm_get_vertical_grid",
            "openlbm_get_hdiff_momentum_mode",
            "openlbm_get_grid_sizing_mode",
            "openlbm_set_basic_state_grid_checked",
            "openlbm_integrate_spec_ex",
            "openlbm_integrate_grid_ex",
            "openlbm_integrate_skips_null_info",
        }
    )
    assert v1_only_core.has_config_v2 is False
    assert v1_only_core.has_create_v2_transient is False
    monkeypatch.setattr(model_mod, "get_lib", lambda _path=None: v1_only_core)

    v1_out = tmp_io_dir / "int_v1_fallback.nc"
    rc_v1 = cli_mod.main(
        [
            "integrate",
            "-T",
            "3",
            "-L",
            "5",
            "--vertical-scheme",
            "legacy_midpoint",
            "--hdiff-momentum-mode",
            "legacy",
            "--forcing",
            str(forcing_v1_nc),
            "--output",
            str(v1_out),
            "--dt",
            "1800",
            "--nsteps",
            "2",
        ]
    )
    assert rc_v1 == 0
    assert observed[-1] is False
    assert v1_out.exists()
    np.testing.assert_allclose(
        read_netcdf(v1_out)["fields"]["T"], ref_v1_res["T"], rtol=0, atol=1e-13
    )

    v1_bs_out = tmp_io_dir / "int_v1_bs_fallback.nc"
    rc_v1_bs = cli_mod.main(
        [
            "integrate",
            "--basic-state",
            str(bs_v1_nc),
            "--forcing",
            str(forcing_v1_nc),
            "--output",
            str(v1_bs_out),
            "--dt",
            "1800",
            "--nsteps",
            "2",
        ]
    )
    assert rc_v1_bs == 0
    assert observed[-1] is False
    assert v1_bs_out.exists()
    np.testing.assert_allclose(
        read_netcdf(v1_bs_out)["fields"]["T"], ref_v1_res["T"], rtol=0, atol=1e-13
    )

    # Explicit Python transient_only=True must still fail closed on v1-only libraries.
    with pytest.raises(NotImplementedError, match="openlbm_create_v2_transient"):
        DryLBM(
            truncation=3,
            nlev=5,
            vertical_scheme="legacy_midpoint",
            hdiff_momentum_mode="legacy",
            transient_only=True,
        )
    with pytest.raises(NotImplementedError, match="openlbm_create_v2_transient"):
        DryLBM.from_netcdf(bs_v1_nc, transient_only=True)


def test_cli_hdiff_order_and_efold_sec_solve_and_integrate(tmp_io_dir: Path) -> None:
    """`--hdiff-order` and `--hdiff-efold-sec` match Python DryLBM runs and validate inputs."""
    from conftest import make_gill_heating, resolve_openlbm_cli
    from openlbm.io import read_netcdf, write_netcdf

    cli = resolve_openlbm_cli()

    with DryLBM(truncation=3, nlev=5, hdiff_order=4, hdiff_efold_sec=43200.0) as ref_m:
        Q = make_gill_heating(ref_m.lat, ref_m.lon, ref_m.sigma, amplitude_k_per_day=1.0)
        forcing_nc = tmp_io_dir / "forcing_hdiff.nc"
        write_netcdf(
            forcing_nc,
            {"forcing_T": Q},
            sigma=ref_m.sigma,
            sigma_half=ref_m.sigma_half,
            lat=ref_m.lat,
            lon=ref_m.lon,
        )
        ref_solve = ref_m.solve_steady(forcing_T=Q, tol=1e-10, max_iter=200)
        ref_int = ref_m.integrate(forcing_T=Q, dt=1800.0, nsteps=4, scheme="semi_implicit")

    with DryLBM(truncation=3, nlev=5, hdiff_efold_sec=0.0) as ref_disabled:
        ref_int_disabled = ref_disabled.integrate(
            forcing_T=Q, dt=1800.0, nsteps=4, scheme="semi_implicit"
        )

    out_solve = tmp_io_dir / "solve_hdiff.nc"
    proc_solve = subprocess.run(
        [
            *cli,
            "solve",
            "-T",
            "3",
            "-L",
            "5",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_solve),
            "--tol",
            "1e-10",
            "--max-iter",
            "200",
            "--hdiff-order",
            "4",
            "--hdiff-efold-sec",
            "43200",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_solve.returncode == 0, (
        f"solve hdiff failed: {proc_solve.stderr}\n{proc_solve.stdout}"
    )
    data_solve = read_netcdf(out_solve)
    assert int(data_solve["attrs"]["hdiff_order"]) == 4
    assert float(data_solve["attrs"]["hdiff_efold_sec"]) == pytest.approx(43200.0)
    np.testing.assert_allclose(data_solve["fields"]["T"], ref_solve["T"], rtol=1e-8, atol=1e-12)

    out_int = tmp_io_dir / "int_hdiff.nc"
    proc_int = subprocess.run(
        [
            *cli,
            "integrate",
            "-T",
            "3",
            "-L",
            "5",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_int),
            "--dt",
            "1800",
            "--nsteps",
            "4",
            "--hdiff-order",
            "4",
            "--hdiff-efold-sec",
            "43200",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_int.returncode == 0, f"integrate hdiff failed: {proc_int.stderr}\n{proc_int.stdout}"
    data_int = read_netcdf(out_int)
    assert int(data_int["attrs"]["hdiff_order"]) == 4
    assert float(data_int["attrs"]["hdiff_efold_sec"]) == pytest.approx(43200.0)
    np.testing.assert_allclose(data_int["fields"]["T"], ref_int["T"], rtol=1e-10, atol=1e-12)

    # <= 0 disables hyper-diffusion
    out_int_off = tmp_io_dir / "int_hdiff_off.nc"
    proc_off = subprocess.run(
        [
            *cli,
            "integrate",
            "-T",
            "3",
            "-L",
            "5",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_int_off),
            "--dt",
            "1800",
            "--nsteps",
            "4",
            "--hdiff-efold-sec",
            "0",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_off.returncode == 0, (
        f"integrate hdiff=0 failed: {proc_off.stderr}\n{proc_off.stdout}"
    )
    data_off = read_netcdf(out_int_off)
    assert float(data_off["attrs"]["hdiff_efold_sec"]) == pytest.approx(0.0)
    np.testing.assert_allclose(
        data_off["fields"]["T"], ref_int_disabled["T"], rtol=1e-10, atol=1e-12
    )

    # Invalid values rejected by argparse (exit code 2)
    for bad_flag, bad_val in (
        ("--hdiff-order", "-1"),
        ("--hdiff-efold-sec", "nan"),
        ("--hdiff-efold-sec", "inf"),
        ("--hdiff-efold-sec", "-inf"),
    ):
        proc_bad = subprocess.run(
            [
                *cli,
                "integrate",
                "-T",
                "3",
                "-L",
                "5",
                "--forcing",
                str(forcing_nc),
                "--output",
                str(tmp_io_dir / "bad_hdiff.nc"),
                f"{bad_flag}={bad_val}",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc_bad.returncode == 2, (
            f"Expected exit code 2 for {bad_flag}={bad_val}, got {proc_bad.returncode}: "
            f"{proc_bad.stderr}"
        )


def test_cli_integrate_no_include_initial_and_time_origin(tmp_io_dir: Path) -> None:
    """`--no-include-initial` and `--time-origin` match DryLBM and reject GRIB2 --time-origin."""
    import netCDF4
    from conftest import make_gill_heating, resolve_openlbm_cli
    from openlbm.io import read_netcdf, write_netcdf

    cli = resolve_openlbm_cli()
    origin = "2000-01-01 00:00:00"

    with DryLBM(truncation=3, nlev=5, transient_only=True) as ref_m:
        Q = make_gill_heating(ref_m.lat, ref_m.lon, ref_m.sigma, amplitude_k_per_day=1.0)
        forcing_nc = tmp_io_dir / "forcing_traj.nc"
        write_netcdf(
            forcing_nc,
            {"forcing_T": Q},
            sigma=ref_m.sigma,
            sigma_half=ref_m.sigma_half,
            lat=ref_m.lat,
            lon=ref_m.lon,
        )
        ref_traj = ref_m.integrate(
            forcing_T=Q,
            dt=1800.0,
            nsteps=6,
            scheme="semi_implicit",
            output_interval=2,
            include_initial=False,
        )
        ref_nc = tmp_io_dir / "ref_traj.nc"
        ref_m.to_netcdf(ref_nc, ref_traj, time_origin=origin)

    cli_nc = tmp_io_dir / "cli_traj.nc"
    proc = subprocess.run(
        [
            *cli,
            "integrate",
            "-T",
            "3",
            "-L",
            "5",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(cli_nc),
            "--dt",
            "1800",
            "--nsteps",
            "6",
            "--output-interval",
            "2",
            "--no-include-initial",
            "--time-origin",
            origin,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"integrate trajectory failed: {proc.stderr}\n{proc.stdout}"

    cli_data = read_netcdf(cli_nc)
    ref_data = read_netcdf(ref_nc)
    np.testing.assert_allclose(cli_data["time"], [3600.0, 7200.0, 10800.0])
    np.testing.assert_allclose(cli_data["time"], ref_data["time"])
    np.testing.assert_allclose(
        cli_data["fields"]["T"], ref_data["fields"]["T"], rtol=1e-12, atol=1e-13
    )
    np.testing.assert_allclose(
        cli_data["fields"]["ps"], ref_data["fields"]["ps"], rtol=1e-12, atol=1e-13
    )

    with netCDF4.Dataset(str(cli_nc), "r") as ds:
        tvar = ds.variables["time"]
        assert tvar.getncattr("units") == f"seconds since {origin}"
        assert tvar.getncattr("standard_name") == "time"
        assert tvar.getncattr("axis") == "T"

    # --time-origin with GRIB2 output is rejected cleanly with exit code 1
    grib_out = tmp_io_dir / "rejected.grib2"
    proc_grib = subprocess.run(
        [
            *cli,
            "integrate",
            "-T",
            "3",
            "-L",
            "5",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(grib_out),
            "--dt",
            "1800",
            "--nsteps",
            "2",
            "--output-interval",
            "2",
            "--time-origin",
            origin,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_grib.returncode == 1, (
        f"Expected exit code 1 for GRIB2 --time-origin, got {proc_grib.returncode}: "
        f"{proc_grib.stderr}"
    )
    assert "openlbm: error:" in proc_grib.stderr
    assert "--time-origin" in proc_grib.stderr
    assert not grib_out.exists()


@pytest.mark.parametrize("import_stmt", ["import openlbm", "import openlbm.cli"])
def test_import_defers_optional_io_and_reanalysis(import_stmt: str) -> None:
    """Importing openlbm or openlbm.cli must not eagerly load numpy, model, io, reanalysis, or optional deps."""
    script = (
        "import json, sys\n"
        f"{import_stmt}\n"
        "forbidden = (\n"
        "    'numpy',\n"
        "    'openlbm.model',\n"
        "    'openlbm.io',\n"
        "    'openlbm.reanalysis',\n"
        "    'xarray',\n"
        "    'pandas',\n"
        "    'netCDF4',\n"
        "    'cftime',\n"
        "    'eccodes',\n"
        ")\n"
        "loaded = [name for name in forbidden if name in sys.modules]\n"
        "print(json.dumps(loaded))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip() == "[]", (
        f"{import_stmt!r} eagerly loaded deferred modules: {proc.stdout.strip()}"
    )


@pytest.mark.parametrize(
    "argv",
    [
        ["--help"],
        ["--version"],
        ["info", "--help"],
        ["prepare", "--help"],
        ["integrate", "--help"],
    ],
)
def test_cli_help_and_version_defer_heavy_imports(argv: list[str]) -> None:
    """CLI --help (top-level and subcommands) and --version defer heavy imports."""
    script = (
        "import io, json, sys\n"
        "from contextlib import redirect_stdout\n"
        "for mod in ('numpy', 'xarray', 'pandas', 'netCDF4', 'cftime', 'eccodes'):\n"
        "    sys.modules[mod] = None\n"
        "from openlbm.cli import main\n"
        "buf = io.StringIO()\n"
        "try:\n"
        "    with redirect_stdout(buf):\n"
        f"        main({argv!r})\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0, f'unexpected exit code: {exc.code}'\n"
        "else:\n"
        "    raise AssertionError('Expected SystemExit(0)')\n"
        "assert 'openlbm' in buf.getvalue().lower()\n"
        "loaded = [\n"
        "    name for name in ('openlbm.model', 'openlbm.io', 'openlbm.reanalysis')\n"
        "    if name in sys.modules\n"
        "]\n"
        "print(json.dumps(loaded))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip() == "[]", (
        f"openlbm {' '.join(argv)} eagerly loaded deferred modules: {proc.stdout.strip()}"
    )


def test_cli_info_defers_optional_io_and_reanalysis() -> None:
    """CLI info must run without loading xarray, pandas, netCDF4, cftime, eccodes, or reanalysis."""
    script = (
        "import io, json, sys\n"
        "from contextlib import redirect_stdout\n"
        "for mod in ('xarray', 'pandas', 'netCDF4', 'cftime', 'eccodes'):\n"
        "    sys.modules[mod] = None\n"
        "from openlbm.cli import main\n"
        "buf = io.StringIO()\n"
        "with redirect_stdout(buf):\n"
        "    rc = main(['info', '-T', '7', '-L', '5'])\n"
        "assert rc == 0, f'unexpected return code: {rc}'\n"
        "assert 'T7L5' in buf.getvalue()\n"
        "loaded = [name for name in ('openlbm.reanalysis',) if name in sys.modules]\n"
        "print(json.dumps(loaded))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip() == "[]"


@pytest.mark.parametrize("access_first", [True, False])
def test_lazy_reanalysis_module_identity(access_first: bool) -> None:
    """openlbm.reanalysis must preserve module identity regardless of access/import order."""
    if access_first:
        order_code = (
            "import openlbm\n"
            "via_attr = openlbm.reanalysis\n"
            "import openlbm.reanalysis as via_import\n"
        )
    else:
        order_code = (
            "import openlbm\n"
            "import openlbm.reanalysis as via_import\n"
            "via_attr = openlbm.reanalysis\n"
        )
    script = (
        "import sys\n"
        "for mod in ('xarray', 'pandas', 'netCDF4', 'cftime'):\n"
        "    sys.modules[mod] = None\n"
        f"{order_code}"
        "assert via_attr is via_import\n"
        "assert openlbm.reanalysis is via_import\n"
        "assert openlbm.prepare_basic_state is via_import.prepare_basic_state\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip() == "OK"


def test_drylbm_and_pure_numpy_reanalysis_work_without_xarray_or_netcdf4() -> None:
    """DryLBM and pure-NumPy helpers work when xarray/netCDF4 are blocked; I/O raises clear ImportError."""
    script = """
import sys
for mod in ("xarray", "pandas", "netCDF4", "cftime"):
    sys.modules[mod] = None

import numpy as np
import openlbm
from openlbm import (
    DryLBM,
    interpolate_hybrid_to_sigma,
    interpolate_pressure_to_sigma,
    regrid_horizontal_to_gaussian,
)
import openlbm.io as io_mod

# Pure-NumPy DryLBM and io type checks must work without importing xarray/netCDF4
with DryLBM(truncation=5, nlev=5) as model:
    assert model.nlev == 5
    arr = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
    assert not io_mod._is_xarray_object(arr)
    assert io_mod._extract_backend_datatype(arr, name="T") is None
    assert io_mod._resolve_numeric_np_dtype(arr.dtype, name="T") == np.dtype(np.float64)

# Pure-NumPy reanalysis helpers remain importable without xarray
assert callable(regrid_horizontal_to_gaussian)
assert callable(interpolate_pressure_to_sigma)
assert callable(interpolate_hybrid_to_sigma)

# Optional xarray features raise clear ImportError with install guidance
for fn in (
    lambda: openlbm.to_xarray(
        {"ps": np.zeros((2, 4))},
        sigma=np.array([0.5]),
        lat=np.array([-45.0, 45.0]),
        lon=np.array([0.0, 90.0, 180.0, 270.0]),
    ),
    lambda: openlbm.prepare_basic_state("dummy.nc"),
):
    try:
        fn()
    except ImportError as exc:
        assert "xarray" in str(exc)
        assert "pip install" in str(exc)
    else:
        raise AssertionError("Expected ImportError when xarray is blocked")

# Optional netCDF4 features raise clear ImportError with install guidance
for fn in (
    lambda: openlbm.read_netcdf("dummy.nc"),
    lambda: openlbm.write_netcdf(
        "dummy.nc",
        {"ps": np.zeros((2, 4))},
        sigma=np.array([0.5]),
        lat=np.array([-45.0, 45.0]),
        lon=np.array([0.0, 90.0, 180.0, 270.0]),
    ),
):
    try:
        fn()
    except ImportError as exc:
        assert "netCDF4" in str(exc)
        assert "pip install" in str(exc)
    else:
        raise AssertionError("Expected ImportError when netCDF4 is blocked")

print("OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert proc.stdout.strip() == "OK"


def test_package_pep562_dir_and_all_exports() -> None:
    """Every symbol in openlbm.__all__ is present in dir(openlbm) and resolvable via __getattr__."""
    import openlbm.io as io_mod

    pkg_dir = set(dir(openlbm))
    for name in openlbm.__all__:
        assert name in pkg_dir, f"{name!r} missing from dir(openlbm)"
        assert getattr(openlbm, name) is not None

    with pytest.raises(AttributeError, match="no attribute"):
        _ = openlbm._nonexistent_openlbm_attr
    with pytest.raises(AttributeError, match="no attribute"):
        _ = io_mod._nonexistent_io_attr
