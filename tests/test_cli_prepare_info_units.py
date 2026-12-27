"""Tests for openlbm CLI prepare, file-aware info, --convert-units, and surface_source defaults."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import make_gill_heating, make_zonal_basic_state, resolve_openlbm_cli
from openlbm import DryLBM, prepare_basic_state, reanalysis
from openlbm.io import read_netcdf, write_grib, write_netcdf


def _run_cli(args: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    cli = resolve_openlbm_cli()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.run(
        [*cli, *args],
        check=False,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
    )


def test_surface_source_auto_enables_anchors_unless_explicitly_disabled(tmp_path: Path) -> None:
    """Explicit surface_source enables anchors by default, while use_surface_anchors=False disables them without opening surface_source."""
    ds_pl = reanalysis.make_synthetic_reanalysis_dataset(n_lat=37, n_lon=72)
    ds_upper = ds_pl[["u", "v", "t", "sp"]]
    ds_sfc = ds_pl[["t2m", "u10", "v10"]]

    # 1. Passing surface_source without use_surface_anchors auto-enables anchors.
    ds_auto, diag_auto = prepare_basic_state(
        ds_upper,
        surface_source=ds_sfc,
        truncation=7,
        nlev=20,
        return_diagnostics=True,
    )
    assert diag_auto["use_surface_anchors"] is True
    assert diag_auto["total_anchored"] > 0
    assert int(ds_auto.attrs["reanalysis_use_surface_anchors"]) == 1

    # 2. Explicit use_surface_anchors=False disables anchors and does not open surface_source.
    missing_sfc_path = tmp_path / "does_not_exist_sfc.nc"
    ds_hyb = reanalysis.make_synthetic_hybrid_dataset(n_lat=37, n_lon=72, use_a_p0=False)
    ds_disabled, diag_disabled = prepare_basic_state(
        ds_hyb,
        surface_source=missing_sfc_path,
        use_surface_anchors=False,
        truncation=7,
        nlev=5,
        return_diagnostics=True,
    )
    assert diag_disabled["use_surface_anchors"] is False
    assert diag_disabled["total_anchored"] == 0
    assert int(ds_disabled.attrs["reanalysis_use_surface_anchors"]) == 0


def test_cli_prepare_demo_and_lazy_xarray_import(tmp_path: Path) -> None:
    """openlbm prepare --demo writes and verifies cleanly; openlbm info does not import xarray."""
    out_nc = tmp_path / "demo_basic.nc"
    proc = _run_cli(["prepare", "--demo", "-T", "7", "-L", "5", "--output", str(out_nc)])
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "Prepared T7L5 basic state" in proc.stdout
    assert "surface_anchors=enabled" in proc.stdout
    assert "DryLBM.from_netcdf verified: T7L5" in proc.stdout
    assert out_nc.exists() and out_nc.stat().st_size > 0

    # --demo without --output uses a temporary directory and succeeds.
    proc_tmp = _run_cli(["prepare", "--demo", "-T", "7", "-L", "5"])
    assert proc_tmp.returncode == 0, f"STDOUT:\n{proc_tmp.stdout}\nSTDERR:\n{proc_tmp.stderr}"
    assert "DryLBM.from_netcdf verified: T7L5" in proc_tmp.stdout

    # Verify xarray is NOT imported when running `openlbm info -T 7 -L 5`.
    check_code = (
        "import sys; from openlbm.cli import main; "
        "rc = main(['info', '-T', '7', '-L', '5']); "
        "assert rc == 0; "
        "assert 'xarray' not in sys.modules, 'xarray should be lazy-imported only for prepare'"
    )
    lazy_proc = subprocess.run(
        [sys.executable, "-c", check_code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert lazy_proc.returncode == 0, f"STDERR:\n{lazy_proc.stderr}"


def test_cli_prepare_split_files_surface_file_and_no_surface_anchors(tmp_path: Path) -> None:
    """openlbm prepare supports split files, auto-enables anchors on --surface-file, and respects --no-surface-anchors."""
    ds_pl = reanalysis.make_synthetic_reanalysis_dataset(n_lat=37, n_lon=72)
    pl_path = tmp_path / "era5_pl.nc"
    sfc_path = tmp_path / "era5_sfc.nc"
    ds_pl[["u", "v", "t"]].to_netcdf(pl_path)
    ds_pl[["sp", "t2m", "u10", "v10"]].to_netcdf(sfc_path)

    # Passing --surface-file auto-enables surface anchors without needing --use-surface-anchors.
    out_auto = tmp_path / "basic_auto.nc"
    proc_auto = _run_cli(
        [
            "prepare",
            "--input",
            str(pl_path),
            "--ps-file",
            str(sfc_path),
            "--surface-file",
            str(sfc_path),
            "-T",
            "7",
            "-L",
            "20",
            "--output",
            str(out_auto),
            "--verify",
        ]
    )
    assert proc_auto.returncode == 0, f"STDOUT:\n{proc_auto.stdout}\nSTDERR:\n{proc_auto.stderr}"
    assert "surface_anchors=enabled" in proc_auto.stdout
    assert "Near-surface anchor coverage:" in proc_auto.stdout
    assert "DryLBM.from_netcdf verified: T7L20" in proc_auto.stdout

    # Passing --surface-file WITH --no-surface-anchors disables anchors (and triggers CLI hint on L20).
    out_disabled = tmp_path / "basic_disabled.nc"
    proc_dis = _run_cli(
        [
            "prepare",
            "--input",
            str(pl_path),
            "--ps-file",
            str(sfc_path),
            "--surface-file",
            str(sfc_path),
            "--no-surface-anchors",
            "-T",
            "7",
            "-L",
            "20",
            "--output",
            str(out_disabled),
        ]
    )
    assert proc_dis.returncode == 1
    assert "openlbm prepare --use-surface-anchors" in proc_dis.stderr
    assert not out_disabled.exists()

    # Hybrid dataset preparation via CLI with --vertical-coord hybrid and --hdiff-momentum-mode.
    ds_hyb = reanalysis.make_synthetic_hybrid_dataset(n_lat=37, n_lon=72, use_a_p0=True)
    hyb_path = tmp_path / "hybrid_in.nc"
    ds_hyb.to_netcdf(hyb_path)
    out_hyb = tmp_path / "basic_hyb.nc"
    proc_hyb = _run_cli(
        [
            "prepare",
            "--input",
            str(hyb_path),
            "--vertical-coord",
            "hybrid",
            "--vertical-scheme",
            "arakawa_suarez",
            "--hdiff-momentum-mode",
            "historical_shifted",
            "-T",
            "7",
            "-L",
            "5",
            "--output",
            str(out_hyb),
            "--verify",
        ]
    )
    assert proc_hyb.returncode == 0, f"STDOUT:\n{proc_hyb.stdout}\nSTDERR:\n{proc_hyb.stderr}"
    assert "vertical_coord=hybrid" in proc_hyb.stdout
    assert "scheme=arakawa_suarez" in proc_hyb.stdout


def test_cli_info_synthetic_and_netcdf_file(tmp_path: Path) -> None:
    """openlbm info preserves synthetic summary and inspects NetCDF4 files (text and --json)."""
    # 1. Existing synthetic model summary unchanged
    proc_syn = _run_cli(["info", "-T", "7", "-L", "5"])
    assert proc_syn.returncode == 0, proc_syn.stderr
    assert "OpenLBM v" in proc_syn.stdout
    assert "T7L5" in proc_syn.stdout
    assert "Gaussian grid" in proc_syn.stdout

    # Synthetic model summary with --json
    proc_syn_json = _run_cli(["info", "-T", "7", "-L", "5", "--json"])
    assert proc_syn_json.returncode == 0, proc_syn_json.stderr
    syn_data = json.loads(proc_syn_json.stdout)
    assert syn_data["truncation"] == 7
    assert syn_data["nlev"] == 5
    assert syn_data["memory_bytes"] > 0

    # 2. NetCDF4 basic state with persisted physics
    basic_nc = tmp_path / "basic_t7l5.nc"
    with DryLBM(
        truncation=7,
        nlev=5,
        vertical_scheme="arakawa_suarez",
        hdiff_momentum_mode="historical_shifted",
        damping_preset="experimental_weak_ft",
    ) as model:
        model.to_netcdf(basic_nc)

    proc_nc = _run_cli(["info", str(basic_nc)])
    assert proc_nc.returncode == 0, proc_nc.stderr
    assert "format: NetCDF4" in proc_nc.stdout
    assert "T7 (attribute)" in proc_nc.stdout
    assert "sigma=[" in proc_nc.stdout
    assert "sigma_half=present" in proc_nc.stdout
    assert "vertical_scheme=arakawa_suarez" in proc_nc.stdout
    assert "hdiff_momentum_mode=historical_shifted" in proc_nc.stdout

    # 3. NetCDF4 forcing with non-SI units (K day-1) triggers --convert-units advisory
    forcing_nc = tmp_path / "forcing_non_si.nc"
    with DryLBM(truncation=7, nlev=5) as model:
        heating = np.ones((model.nlev, model.nlat, model.nlon), dtype=np.float64) * 2.0
        write_netcdf(
            forcing_nc,
            {"forcing_T": heating},
            sigma=model.sigma,
            lat=model.lat,
            lon=model.lon,
            var_attrs={
                "forcing_T": {"units": "K day-1", "standard_name": "tendency_of_air_temperature"}
            },
        )

    proc_f_text = _run_cli(["info", str(forcing_nc)])
    assert proc_f_text.returncode == 0, proc_f_text.stderr
    assert "K day-1" in proc_f_text.stdout
    assert "--convert-units" in proc_f_text.stdout

    proc_f_json = _run_cli(["info", str(forcing_nc), "--json"])
    assert proc_f_json.returncode == 0, proc_f_json.stderr
    f_info = json.loads(proc_f_json.stdout)
    assert f_info["format"] == "netcdf4"
    assert f_info["vertical_coord_type"] == "sigma"
    assert f_info["sigma_range"] is not None
    assert len(f_info["non_si_advisories"]) == 1
    assert "--convert-units" in f_info["non_si_advisories"][0]
    assert f_info["variables"][0]["needs_convert_units"] is True

    # 4. Reject incompatible -T or -L sizing flags cleanly when inspecting a file
    for bad_flag in (["-T", "21"], ["-L", "20"]):
        proc_bad = _run_cli(["info", str(basic_nc), *bad_flag])
        assert proc_bad.returncode == 1
        assert "Cannot specify -T/--truncation or -L/--nlev" in proc_bad.stderr


@pytest.mark.grib
def test_cli_info_grib2_file(tmp_path: Path) -> None:
    """openlbm info inspects GRIB2 files in both text and JSON modes."""
    pytest.importorskip("eccodes")
    grib_path = tmp_path / "basic_t7l5.grib2"
    with DryLBM(truncation=7, nlev=5) as model:
        bs = make_zonal_basic_state(model.lat, model.lon, model.sigma)
        write_grib(grib_path, bs, sigma=model.sigma, lat=model.lat, lon=model.lon)

    proc_text = _run_cli(["info", str(grib_path)])
    assert proc_text.returncode == 0, proc_text.stderr
    assert "format: GRIB2" in proc_text.stdout
    assert "sigma=[" in proc_text.stdout
    assert "units=Pa" in proc_text.stdout

    proc_json = _run_cli(["info", str(grib_path), "--json"])
    assert proc_json.returncode == 0, proc_json.stderr
    g_info = json.loads(proc_json.stdout)
    assert g_info["format"] == "grib2"
    assert g_info["grid"]["nlev"] == 5
    assert g_info["sigma_range"] is not None
    var_names = {v["name"] for v in g_info["variables"]}
    assert {"u", "v", "T", "ps"}.issubset(var_names)


def test_cli_solve_and_integrate_convert_units(tmp_path: Path) -> None:
    """openlbm solve and integrate convert non-SI basic state, forcing, and initial state only when --convert-units is passed."""
    with DryLBM(truncation=7, nlev=5) as model:
        bs_si = make_zonal_basic_state(model.lat, model.lon, model.sigma)
        Q_si = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        sigma, sigma_half, lat, lon = model.sigma, model.sigma_half, model.lat, model.lon

    attrs = {
        "truncation": 7,
        "vertical_coord_type": "sigma",
        "vertical_scheme": "simmons_burridge",
        "hdiff_momentum_mode": "shifted",
    }

    bs_si_nc = tmp_path / "bs_si.nc"
    write_netcdf(bs_si_nc, bs_si, sigma=sigma, sigma_half=sigma_half, lat=lat, lon=lon, attrs=attrs)

    bs_non_si_nc = tmp_path / "bs_non_si.nc"
    write_netcdf(
        bs_non_si_nc,
        {
            "u": bs_si["u"] * 3.6,
            "v": bs_si["v"],
            "T": bs_si["T"] - 273.15,
            "ps": bs_si["ps"] / 100.0,
        },
        sigma=sigma,
        sigma_half=sigma_half,
        lat=lat,
        lon=lon,
        attrs=attrs,
        var_attrs={
            "u": {"units": "km h-1"},
            "v": {"units": "m s-1"},
            "T": {"units": "degC", "standard_name": "air_temperature"},
            "ps": {"units": "hPa", "standard_name": "surface_air_pressure"},
        },
    )

    f_si_nc = tmp_path / "forcing_si.nc"
    write_netcdf(f_si_nc, {"forcing_T": Q_si}, sigma=sigma, lat=lat, lon=lon)

    f_non_si_nc = tmp_path / "forcing_non_si.nc"
    write_netcdf(
        f_non_si_nc,
        {"forcing_T": Q_si * 86400.0},
        sigma=sigma,
        lat=lat,
        lon=lon,
        var_attrs={"forcing_T": {"units": "K day-1"}},
    )

    # Without --convert-units, strict SI validation rejects non-SI inputs.
    out_fail = tmp_path / "solve_fail.nc"
    proc_fail = _run_cli(
        [
            "solve",
            "--basic-state",
            str(bs_non_si_nc),
            "--forcing",
            str(f_non_si_nc),
            "--output",
            str(out_fail),
        ]
    )
    assert proc_fail.returncode == 1
    assert not out_fail.exists()

    # With --convert-units, solve succeeds and matches SI reference identically.
    out_solve_si = tmp_path / "solve_si.nc"
    out_solve_conv = tmp_path / "solve_conv.nc"
    proc_si = _run_cli(
        [
            "solve",
            "--basic-state",
            str(bs_si_nc),
            "--forcing",
            str(f_si_nc),
            "--output",
            str(out_solve_si),
            "--tol",
            "1e-8",
            "--max-iter",
            "200",
        ]
    )
    assert proc_si.returncode == 0, proc_si.stderr

    proc_conv = _run_cli(
        [
            "solve",
            "--basic-state",
            str(bs_non_si_nc),
            "--forcing",
            str(f_non_si_nc),
            "--output",
            str(out_solve_conv),
            "--tol",
            "1e-8",
            "--max-iter",
            "200",
            "--convert-units",
        ]
    )
    assert proc_conv.returncode == 0, proc_conv.stderr

    sol_si = read_netcdf(out_solve_si)["fields"]
    sol_conv = read_netcdf(out_solve_conv)["fields"]
    for key in ("u", "v", "T", "ps"):
        np.testing.assert_allclose(sol_conv[key], sol_si[key], rtol=1e-11, atol=1e-11)

    # Non-SI initial state + forcing on `openlbm integrate --convert-units`
    init_si_nc = tmp_path / "init_si.nc"
    init_non_si_nc = tmp_path / "init_non_si.nc"
    t_pert = np.full((len(sigma), len(lat), len(lon)), 0.5, dtype=np.float64)
    ps_pert = np.full((len(lat), len(lon)), 50.0, dtype=np.float64)
    write_netcdf(init_si_nc, {"T": t_pert, "ps": ps_pert}, sigma=sigma, lat=lat, lon=lon)
    write_netcdf(
        init_non_si_nc,
        {"T": t_pert, "ps": ps_pert / 100.0},
        sigma=sigma,
        lat=lat,
        lon=lon,
        var_attrs={"T": {"units": "degC"}, "ps": {"units": "hPa"}},
    )

    out_int_fail = tmp_path / "int_fail.nc"
    proc_int_fail = _run_cli(
        [
            "integrate",
            "--basic-state",
            str(bs_si_nc),
            "--initial-state",
            str(init_non_si_nc),
            "--forcing",
            str(f_non_si_nc),
            "--output",
            str(out_int_fail),
            "--dt",
            "1800",
            "--nsteps",
            "4",
        ]
    )
    assert proc_int_fail.returncode == 1
    assert not out_int_fail.exists()

    out_int_si = tmp_path / "int_si.nc"
    out_int_conv = tmp_path / "int_conv.nc"
    proc_int_si = _run_cli(
        [
            "integrate",
            "--basic-state",
            str(bs_si_nc),
            "--initial-state",
            str(init_si_nc),
            "--forcing",
            str(f_si_nc),
            "--output",
            str(out_int_si),
            "--dt",
            "1800",
            "--nsteps",
            "4",
        ]
    )
    assert proc_int_si.returncode == 0, proc_int_si.stderr

    proc_int_conv = _run_cli(
        [
            "integrate",
            "--basic-state",
            str(bs_non_si_nc),
            "--initial-state",
            str(init_non_si_nc),
            "--forcing",
            str(f_non_si_nc),
            "--output",
            str(out_int_conv),
            "--dt",
            "1800",
            "--nsteps",
            "4",
            "--convert-units",
        ]
    )
    assert proc_int_conv.returncode == 0, proc_int_conv.stderr

    int_si = read_netcdf(out_int_si)["fields"]
    int_conv = read_netcdf(out_int_conv)["fields"]
    for key in ("u", "v", "T", "ps"):
        np.testing.assert_allclose(int_conv[key], int_si[key], rtol=1e-11, atol=1e-11)
