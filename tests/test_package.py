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


def test_experimental_weak_ft_damping_preset_and_default_compatibility() -> None:
    """Verify 'experimental_weak_ft' preset profiles and that 'default' remains unchanged."""
    day = 86400.0
    with DryLBM(truncation=21, nlev=20) as m_default, DryLBM(
        truncation=21, nlev=20, damping_preset="default"
    ) as m_default_explicit, DryLBM(
        truncation=21, nlev=20, damping_preset="experimental_weak_ft"
    ) as m_exp:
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
    with DryLBM(
        truncation=10,
        nlev=10,
        damping_preset="experimental_weak_ft",
        rayleigh_vor=custom_vor,
        hdiff_efold_sec=43200.0,
    ) as m_partial, DryLBM(
        truncation=10,
        nlev=10,
        damping_preset="experimental_weak_ft",
    ) as m_ref:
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
    import shutil
    import subprocess
    from conftest import make_gill_heating, make_zonal_basic_state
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

    with DryLBM.from_netcdf(
        nc_bs, truncation=10, damping_preset="experimental_weak_ft"
    ) as m_nc, DryLBM.from_xarray(
        ds, truncation=10, damping_preset="experimental_weak_ft"
    ) as m_xr, DryLBM(
        truncation=10, nlev=5, damping_preset="experimental_weak_ft"
    ) as m_direct:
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

    cli = shutil.which("openlbm")
    assert cli is not None

    out_solve_def = tmp_io_dir / "solve_def.nc"
    out_solve_exp = tmp_io_dir / "solve_exp.nc"
    out_int_exp = tmp_io_dir / "int_exp.nc"

    for preset, out_path in (("default", out_solve_def), ("experimental_weak_ft", out_solve_exp)):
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
                str(out_path),
                "--damping-preset",
                preset,
                "--tol",
                "1e-8",
                "--max-iter",
                "300",
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"openlbm solve ({preset}) failed: {proc.stderr}\n{proc.stdout}"
        assert "converged=True" in proc.stdout

    # experimental_weak_ft steady solution must differ from default due to different damping timescales
    u_def = read_netcdf(out_solve_def)["fields"]["u"]
    u_exp = read_netcdf(out_solve_exp)["fields"]["u"]
    assert not np.allclose(u_def, u_exp, rtol=1e-2)

    proc_int = subprocess.run(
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
            str(out_int_exp),
            "--damping-preset",
            "experimental_weak_ft",
            "--dt",
            "1800",
            "--nsteps",
            "8",
        ],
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
    with DryLBM(truncation=4, nlev=5, lib_path=real_path) as m_default, DryLBM(
        truncation=4, nlev=5, damping_preset="default", lib_path=real_path
    ) as m_explicit:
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
